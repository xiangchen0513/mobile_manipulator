"""任务五专项复核与勘误（纯 CPU）：原位搜索、RM4D 过滤隔离、04C/D 同口径对照与 02B 四因子拆解。

针对 20261217_search_budget_vs_base_move_diag_report.md 完成四项严格复核：
1. 04C/04D 在完全相同候选网格下，分别统计四类候选选择口径：
   - rm4d_top1_feasible（RM4D 排序首位可行解）
   - pool_max_ext_neigh（当前候选池最大持物抽出净空解）
   - max_joint_margin（最小关节裕度最大解）
   - online_executed（60 幕日志中 B3/B5 在线实际执行解）
   区分“最大净空上限”与“在线选解/规划效率收益”。
2. 对同一候选池（fine_grid 全量 L1 通过候选）分别开启与关闭 RM4D 过滤，
   严格隔离：网格粒度（coarse40 vs fine_rm4d_top160）、预算截断（top160 vs rm4d_all）、
   与 RM4D 预筛漏检（rm4d_all vs no_rm4d_all）。
3. 对 02B（原位离线多解 vs B3 在线 0/48）进行四因子定量拆解：
   感知几何误差 / 在线障碍聚类包络膨胀 / 候选生成分布 / K=16 截断。
4. 严格区分“限定有限网格与预算下未命中”与“绝对物理不可达”。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.m2b_offline_eval import offline_gt_verify_candidate
from mobile_manipulator.perception.observed_grasp_candidates import (
    EvaluatedCandidate,
    SingleViewGeometryEstimate,
    _make_grasp_from_angles,
)
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    GraspPose6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)
from mobile_manipulator.tasks.rack_dev_scenarios import build_exp04_rack_dev_v01_scenarios

TARGET_CODES = ('01C', '01D', '02B', '02C', '02D', '04C', '04D', '19')
FINE_PITCHES = (30.0, 40.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0)
FINE_AZIMUTHS = tuple(float(a) for a in range(-45, 50, 5))
FINE_Z_FRACS = (0.45, 0.60, 0.75, 0.85)


def _yaw_quat(yaw_deg: float) -> np.ndarray:
    h = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _scene_body_poses_for_spec(cfg, sc):
    poses: dict[str, np.ndarray] = {}
    obj_by_name = {o.name: o for o in cfg.objects}
    for o in cfg.objects:
        leaf = o.prim_path.rsplit('/', 1)[-1]
        if o.name in sc.active_objects:
            ox, oy, oyaw = sc.active_objects[o.name]
            oz = cfg.shelf_floor_height + o.half_height
            poses[leaf] = pose_matrix(np.array([ox, oy, oz]), _yaw_quat(oyaw))
        else:
            poses[leaf] = pose_matrix(np.array(o.park_pos), np.array([1.0, 0.0, 0.0, 0.0]))
    t_spec = obj_by_name[sc.target_object]
    tx, ty, tyaw = sc.active_objects[sc.target_object]
    t_pos = np.array([tx, ty, cfg.shelf_floor_height + t_spec.half_height], dtype=np.float64)
    t_quat = _yaw_quat(tyaw)
    neighbors = []
    for nm, (nx, ny, nyaw) in sc.active_objects.items():
        if nm == sc.target_object:
            continue
        ns = obj_by_name[nm]
        neighbors.append((ns, np.array([nx, ny, cfg.shelf_floor_height + ns.half_height]), _yaw_quat(nyaw)))
    return poses, t_pos, t_quat, neighbors


def _build_candidate_pool(
    cfg, t_spec, t_pos, tyaw, base_pose, planner, rm4d,
    *, pitches, azimuths, z_fracs, est_override: SingleViewGeometryEstimate | None = None,
):
    if est_override is not None:
        est = est_override
    else:
        est = SingleViewGeometryEstimate(
            valid=True,
            failure_reason='diag_gt_grid',
            est_shape=t_spec.shape,
            est_center_w=(float(t_pos[0]), float(t_pos[1]), float(t_pos[2])),
            est_size_xyz=tuple(float(v) for v in t_spec.size),
            est_yaw_rad=math.radians(float(tyaw)),
            center_uncertainty_m=0.0,
            width_uncertainty_m=0.0,
        )
    h = float(est.est_size_xyz[2])
    top_z = cfg.shelf_floor_height + h
    if z_fracs is None:
        z_upper = float(np.clip(top_z - 0.028, cfg.shelf_floor_height + 0.048, top_z - 0.014))
        z_mid = float(np.clip(cfg.shelf_floor_height + 0.58 * h, cfg.shelf_floor_height + 0.048, top_z - 0.016))
        z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
    else:
        z_levels = sorted({
            round(float(np.clip(cfg.shelf_floor_height + f * h, cfg.shelf_floor_height + 0.042, top_z - 0.012)), 4)
            for f in z_fracs
        })

    bx = np.array([[float(base_pose[0])]], dtype=np.float64)
    by = np.array([[float(base_pose[1])]], dtype=np.float64)
    byaw = float(base_pose[2])

    pool = []
    for p_deg in pitches:
        az_list = (0.0,) if p_deg == 0.0 else azimuths
        for a_deg in az_list:
            for gz in z_levels:
                built = _make_grasp_from_angles(
                    est, p_deg, a_deg, gz,
                    retract_mode='shelf_extract',
                    shelf_front_edge_x=cfg.shelf_front_edge_x,
                    table_height_m=cfg.shelf_floor_height,
                )
                if built is None:
                    continue
                grasp, roll_deg, _ = built
                l1_ok, _ = planner.check_geometry_applicable(grasp)
                if not l1_ok:
                    continue
                rm_s = float(rm4d.query_base_scores(
                    np.asarray(grasp.grasp_center_w),
                    np.asarray(grasp.approach_dir_w),
                    bx, by, base_yaw=byaw, mode='comfort',
                )[0, 0])
                pool.append((rm_s, grasp, float(p_deg), float(a_deg), float(roll_deg)))
    # 稳定排序：RM4D 降序（同分按 pitch, abs(az), gz 确定性排序）
    pool.sort(key=lambda x: (-x[0], x[2], abs(x[3]), x[3], -x[1].grasp_center_w[2]))
    return pool


def _summarize_hits(hits: list[dict], n_pool: int, n_checked: int, stage_counts: dict[str, int], elapsed_ms: float) -> dict:
    v2_hits = [h for h in hits if h.get('v2_ok') is True]

    def _pick_summary(lst: list[dict]):
        if not lst:
            return None
        rm_top1 = lst[0]  # 已按 rm4d 降序
        pool_max_ext = max(lst, key=lambda h: (h['v2_ext_neigh_mm'] if h['v2_ext_neigh_mm'] is not None else -1e9, h['min_joint_margin_deg']))
        max_margin = max(lst, key=lambda h: (h['min_joint_margin_deg'], h['v2_ext_neigh_mm'] if h['v2_ext_neigh_mm'] is not None else -1e9))
        return dict(
            rm4d_top1=rm_top1,
            pool_max_ext_neigh=pool_max_ext,
            max_joint_margin=max_margin,
        )

    return dict(
        n_pool_l1_pass=n_pool,
        n_checked=n_checked,
        n_legacy_feasible=len(hits),
        n_v2_and_plan_feasible=len(v2_hits),
        first_feasible_rm4d_rank=(hits[0]['rm4d_rank'] if hits else None),
        first_v2_feasible_rm4d_rank=(v2_hits[0]['rm4d_rank'] if v2_hits else None),
        selection_views_legacy=_pick_summary(hits),
        selection_views_v2=_pick_summary(v2_hits),
        failure_stage_counts=stage_counts,
        elapsed_ms=round(elapsed_ms, 1),
    )


def _evaluate_pool_same_set(
    cfg, t_spec, t_pos, t_quat, neighbors, poses,
    base_pose, pool, gt_val, planner, q_home,
    *, check_rm4d_zero: bool = True,
) -> dict:
    """在完全同一候选池 pool 上一次性评测，返回 rm4d_top160 / rm4d_all / no_rm4d_all 三个精确切片！"""
    t0 = time.perf_counter()
    static_boxes = cfg.static_box_specs()
    T_gt = pose_matrix(t_pos, t_quat)

    n_rm4d_pos = sum(1 for x in pool if x[0] > 0.0)
    n_rm4d_zero = len(pool) - n_rm4d_pos

    # 逐候选规划（若 check_rm4d_zero=False 仅跑 rm4d > 0 部分）
    eval_limit = len(pool) if check_rm4d_zero else n_rm4d_pos
    results_all: list[tuple[int, float, dict | None, str | None]] = []
    for idx, (rm_s, grasp, p_deg, a_deg, roll_deg) in enumerate(pool[:eval_limit]):
        cand = EvaluatedCandidate(
            candidate_id='diag_v2', grasp=grasp, pitch_deg=p_deg, azimuth_deg=a_deg,
            roll_deg=roll_deg, features={}, l1_ok=True, l1_reason='ok',
        )
        ok_leg, rsn_leg = offline_gt_verify_candidate(
            cand, gt_validator=gt_val, planner=planner, q_home=q_home,
            base_pose=base_pose, gt_scene_poses=poses,
            gt_target_spec=t_spec, gt_target_pos=t_pos, gt_target_quat=t_quat,
        )
        if ok_leg:
            plan_gt = planner.plan(
                q_home, grasp, base_pose,
                validator=gt_val, scene_body_poses=poses,
                target_prim_prefix=t_spec.prim_path,
                target_object_spec=t_spec, target_world_pose=T_gt,
                early_exit=True,
            )
            v2_res = evaluate_candidate_compound_geom(
                grasp, target_spec=t_spec, target_pos_w=t_pos, target_quat_wxyz=t_quat,
                neighbor_specs_and_poses=neighbors, static_box_specs=static_boxes,
                flipped_180=bool(plan_gt.flipped_180), legacy_offline_gt_ok=True,
            )
            hit = dict(
                rm4d_rank=idx + 1,
                pitch_deg=p_deg,
                azimuth_deg=a_deg,
                grasp_z_m=round(float(grasp.grasp_center_w[2]), 3),
                rm4d=round(float(rm_s), 4),
                min_joint_margin_deg=round(float(plan_gt.min_joint_margin_deg or 0.0), 2),
                v2_ok=bool(v2_res.geom_eval_v2_ok),
                v2_ext_neigh_mm=v2_res.held_extract_neighbor_clearance_mm,
                v2_preopen_margin_mm=v2_res.preopen_margin_mm,
                v2_reasons=v2_res.geom_eval_v2_reasons,
            )
            results_all.append((idx, rm_s, hit, None))
        else:
            results_all.append((idx, rm_s, None, rsn_leg.split('(')[0]))

    dt_ms = (time.perf_counter() - t0) * 1000.0

    def _slice_view(sub_rows):
        hits = [h for _, _, h, _ in sub_rows if h is not None]
        st: dict[str, int] = {}
        for _, _, h, rsn in sub_rows:
            if h is None and rsn is not None:
                st[rsn] = st.get(rsn, 0) + 1
        return _summarize_hits(hits, len(pool), len(sub_rows), st, dt_ms)

    rm4d_pos_rows = [r for r in results_all if r[1] > 0.0]
    rm4d_gt005_rows = [r for r in results_all if r[1] > 0.05]
    rm4d_band_0_005_rows = [r for r in results_all if 0.0 < r[1] <= 0.05]
    rm4d_zero_rows = [r for r in results_all if r[1] <= 0.0]

    s_005_top16 = _slice_view(rm4d_gt005_rows[:16])
    s_005_top160 = _slice_view(rm4d_gt005_rows[:160])
    s_005_all = _slice_view(rm4d_gt005_rows)
    s_pos_top160 = _slice_view(rm4d_pos_rows[:160])
    s_pos_all = _slice_view(rm4d_pos_rows)
    s_off_all = _slice_view(results_all) if check_rm4d_zero else None

    return dict(
        pool_total_l1_pass=len(pool),
        pool_rm4d_gt_005=len(rm4d_gt005_rows),
        pool_rm4d_band_0_to_005=len(rm4d_band_0_005_rows),
        pool_rm4d_pos=n_rm4d_pos,
        pool_rm4d_zero=n_rm4d_zero,
        rm4d_gt005_top16=s_005_top16,
        rm4d_gt005_top160=s_005_top160,
        rm4d_gt005_all=s_005_all,
        rm4d_on_top160=s_pos_top160,
        rm4d_on_all=s_pos_all,
        rm4d_off_all=s_off_all,
        rm4d_zero_only_hits=sum(1 for _, _, h, _ in rm4d_zero_rows if h is not None),
        rm4d_zero_only_v2_hits=sum(1 for _, _, h, _ in rm4d_zero_rows if h is not None and h.get('v2_ok')),
        rm4d_band_0_to_005_hits=sum(1 for _, _, h, _ in rm4d_band_0_005_rows if h is not None),
        rm4d_band_0_to_005_v2_hits=sum(1 for _, _, h, _ in rm4d_band_0_005_rows if h is not None and h.get('v2_ok')),
        rm4d_gt005_lost_by_top160=s_005_all['n_legacy_feasible'] - s_005_top160['n_legacy_feasible'],
        rm4d_gt005_lost_by_top160_v2=s_005_all['n_v2_and_plan_feasible'] - s_005_top160['n_v2_and_plan_feasible'],
        rm4d_gt005_lost_by_top16=s_005_all['n_legacy_feasible'] - s_005_top16['n_legacy_feasible'],
        rm4d_gt005_lost_by_top16_v2=s_005_all['n_v2_and_plan_feasible'] - s_005_top16['n_v2_and_plan_feasible'],
    )


def _decompose_02b(cfg, sc, gt_val, planner, rm4d, q_home, cand_rows: list[dict]) -> dict:
    """对 02B 原位离线 27 解 vs B3 在线 0/48 进行四因子定量拆解。"""
    obj_by_name = {o.name: o for o in cfg.objects}
    t_spec = obj_by_name[sc.target_object]
    poses, t_pos, t_quat, neighbors = _scene_body_poses_for_spec(cfg, sc)
    T_gt = pose_matrix(t_pos, t_quat)
    static_boxes = cfg.static_box_specs()

    rows_02b = [r for r in cand_rows if 'R02B' in r['experiment_metadata'].get('scenario_id', '') and r['experiment_metadata'].get('policy_name') == 'B3_FixedBase_Adaptive']

    # 1) 统计在线 48 个候选的真实拒绝来源分布
    online_reject_breakdown: dict[str, int] = {}
    rechecked_on_gt_feasible = 0
    rechecked_on_gt_v2_ok = 0
    rechecked_details = []
    per_step_stats = {}

    for r in rows_02b:
        step_i = int(r['experiment_metadata'].get('decision_step', 0))
        rsn = str(r.get('reason') or '')
        if '/Shelf/Ceiling' in rsn:
            cat = 'L3_hit_shelf_ceiling'
        elif '/Observed/Obstacle_cluster' in rsn:
            cat = 'L3_or_L4_hit_online_obstacle_cluster'
        elif r.get('planning_failure_stage') == 'L2_ik_feasible':
            cat = 'L2_ik_no_comfort'
        else:
            cat = f"{r.get('planning_failure_stage')}:{rsn[:24]}"
        online_reject_breakdown[cat] = online_reject_breakdown.get(cat, 0) + 1
        per_step_stats.setdefault(step_i, {'n': 0, 'ceiling': 0, 'obs_cluster': 0, 'l2_ik': 0, 'gt_feasible_if_no_inflation': 0, 'gt_v2_ok': 0})
        per_step_stats[step_i]['n'] += 1
        if cat == 'L3_hit_shelf_ceiling':
            per_step_stats[step_i]['ceiling'] += 1
        elif cat == 'L3_or_L4_hit_online_obstacle_cluster':
            per_step_stats[step_i]['obs_cluster'] += 1
        elif cat == 'L2_ik_no_comfort':
            per_step_stats[step_i]['l2_ik'] += 1

        # 用精确 GT 校验器重跑这个一模一样的在线候选（保持在线估计出的抓取位姿不变，仅去掉在线障碍聚类 AABB 膨胀！）
        gp = r['grasp_pose']
        g_obj = GraspPose6D(
            grasp_center_w=tuple(float(v) for v in gp['grasp_center_w']),
            approach_dir_w=tuple(float(v) for v in gp['approach_dir_w']),
            closing_axis_w=tuple(float(v) for v in gp['closing_axis_w']),
            grasp_width_m=float(gp.get('grasp_width_m', 0.062)),
            pregrasp_opening_m=float(r.get('pregrasp_opening_m') or 0.088),
            tcp_offset_z_m=float(gp.get('tcp_offset_z_m', 0.142)),
            retract_mode=str(gp.get('retract_mode') or 'shelf_extract'),
            extract_clear_x_m=float(gp.get('extract_clear_x_m') or 0.80),
        )
        base_t = tuple(float(v) for v in r['experiment_metadata']['base_pose_task'])
        plan_gt = planner.plan(
            q_home, g_obj, base_t,
            validator=gt_val, scene_body_poses=poses,
            target_prim_prefix=t_spec.prim_path,
            target_object_spec=t_spec, target_world_pose=T_gt,
            early_exit=True,
        )
        if plan_gt.valid:
            rechecked_on_gt_feasible += 1
            per_step_stats[step_i]['gt_feasible_if_no_inflation'] += 1
            v2_r = evaluate_candidate_compound_geom(
                g_obj, target_spec=t_spec, target_pos_w=t_pos, target_quat_wxyz=t_quat,
                neighbor_specs_and_poses=neighbors, static_box_specs=static_boxes,
                flipped_180=bool(plan_gt.flipped_180), legacy_offline_gt_ok=True,
            )
            if v2_r.geom_eval_v2_ok:
                rechecked_on_gt_v2_ok += 1
                per_step_stats[step_i]['gt_v2_ok'] += 1
            rechecked_details.append(dict(
                step=step_i,
                label=gp.get('label'),
                gz=round(float(gp['grasp_center_w'][2]), 3),
                online_reason=rsn,
                gt_margin_deg=round(float(plan_gt.min_joint_margin_deg or 0.0), 2),
                v2_ok=bool(v2_r.geom_eval_v2_ok),
                v2_ext_neigh_mm=v2_r.held_extract_neighbor_clearance_mm,
            ))

    # 2) 用 B3 step=3 实测在线估计尺寸/中心构造 fine_grid，检查“纯感知几何误差”的影响（cE=0.32mm, wE=2.0mm）
    step3_rows = [r for r in rows_02b if int(r['experiment_metadata'].get('decision_step', 0)) == 3]
    sample_gp = step3_rows[0]['grasp_pose'] if step3_rows else rows_02b[0]['grasp_pose']
    est_step3 = SingleViewGeometryEstimate(
        valid=True,
        failure_reason='step3_online_est',
        est_shape=t_spec.shape,
        est_center_w=(float(sample_gp['grasp_center_w'][0]), float(sample_gp['grasp_center_w'][1]), float(t_pos[2])),
        est_size_xyz=(float(sample_gp['grasp_width_m']), float(sample_gp['grasp_width_m']), float(t_spec.size[2])),
        est_yaw_rad=0.0,
        center_uncertainty_m=0.004,
        width_uncertainty_m=0.004,
    )
    pool_est3 = _build_candidate_pool(
        cfg, t_spec, t_pos, 0.0, sc.base_pose, planner, rm4d,
        pitches=FINE_PITCHES, azimuths=FINE_AZIMUTHS, z_fracs=FINE_Z_FRACS,
        est_override=est_step3,
    )
    est3_eval = _evaluate_pool_same_set(
        cfg, t_spec, t_pos, t_quat, neighbors, poses,
        sc.base_pose, pool_est3, gt_val, planner, q_home, check_rm4d_zero=False,
    )

    return dict(
        total_online_b3_candidates=len(rows_02b),
        online_reject_breakdown=online_reject_breakdown,
        per_step_stats=per_step_stats,
        same_48_online_cands_rechecked_on_gt_validator=dict(
            n_gt_plan_feasible=rechecked_on_gt_feasible,
            n_gt_plan_and_v2_ok=rechecked_on_gt_v2_ok,
            examples=rechecked_details[:12],
        ),
        step3_online_geom_on_gt_validator_fine_top160=dict(
            n_legacy_feasible=est3_eval['rm4d_on_top160']['n_legacy_feasible'],
            n_v2_and_plan_feasible=est3_eval['rm4d_on_top160']['n_v2_and_plan_feasible'],
        ),
    )


def main() -> int:
    cfg = get_scene_cfg('exp04_rack35')
    scenarios, metas = build_exp04_rack_dev_v01_scenarios(scene_name='exp04_rack35', task_codes=TARGET_CODES)
    spec_by_code = {metas[s.scenario_id].task_code: s for s in scenarios}
    obj_by_name = {o.name: o for o in cfg.objects}

    cands_rm4d = list((_REPO_ROOT / 'description').rglob('*rm4d*.npz')) + list((_REPO_ROOT / 'generated').rglob('*rm4d*.npz'))
    rm4d = ComfortRM4D.load(str(cands_rm4d[0]))
    planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
    gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg))
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

    base_dir = _REPO_ROOT / 'generated' / 'experiments' / 'exp04_rack_dev' / '20261217_all20_exp04_rack35_oracle'
    ep_rows = [json.loads(l) for l in (base_dir / 'episodes_incremental.jsonl').open('r', encoding='utf-8') if l.strip()]
    cand_rows = [json.loads(l) for l in (base_dir / 'ch3_step_candidates.jsonl').open('r', encoding='utf-8') if l.strip()]
    exec_by_ep = {
        c['experiment_metadata']['episode_uid']: c
        for c in cand_rows if c.get('executed') is True and c.get('experiment_metadata', {}).get('episode_uid')
    }

    report: dict[str, dict] = {}
    print('=== [TASK-5] Search Budget / RM4D Filter / 04CD Selection Views / 02B Decomposition ===', flush=True)

    for tc in TARGET_CODES:
        sc = spec_by_code[tc]
        t_spec = obj_by_name[sc.target_object]
        poses, t_pos, t_quat, neighbors = _scene_body_poses_for_spec(cfg, sc)
        _, _, tyaw = sc.active_objects[sc.target_object]

        # 1) 同一精细网格上：RM4D top-160 / RM4D all / RM4D OFF all
        fine_pool_inplace = _build_candidate_pool(
            cfg, t_spec, t_pos, tyaw, sc.base_pose, planner, rm4d,
            pitches=FINE_PITCHES, azimuths=FINE_AZIMUTHS, z_fracs=FINE_Z_FRACS,
        )
        inplace_same_set = _evaluate_pool_same_set(
            cfg, t_spec, t_pos, t_quat, neighbors, poses,
            sc.base_pose, fine_pool_inplace, gt_val, planner, q_home,
            check_rm4d_zero=True,
        )

        # 2) 若 B5 移动了底盘，在移动后的同一精细网格上做完全同口径评测（尤其针对 04C/04D/01C/01D/02B）
        moved_same_set = None
        b5_ep = next((e for e in ep_rows if e['task_code'] == tc and e['policy_name'] == 'B5_Joint_Greedy'), None)
        if b5_ep is not None and int(b5_ep.get('num_base_moves', 0)) > 0:
            moved_bp = tuple(float(v) for v in b5_ep['final_base_pose'])
            fine_pool_moved = _build_candidate_pool(
                cfg, t_spec, t_pos, tyaw, moved_bp, planner, rm4d,
                pitches=FINE_PITCHES, azimuths=FINE_AZIMUTHS, z_fracs=FINE_Z_FRACS,
            )
            moved_same_set = _evaluate_pool_same_set(
                cfg, t_spec, t_pos, t_quat, neighbors, poses,
                moved_bp, fine_pool_moved, gt_val, planner, q_home,
                check_rm4d_zero=False,
            )
            moved_same_set['base_pose'] = [round(v, 4) for v in moved_bp]

        # 3) 提取在线 B3 / B5 实际执行解的 v2 净空、规划调用与邻物漂移
        online_exec = {}
        static_boxes = cfg.static_box_specs()
        for pol in ('B3_FixedBase_Adaptive', 'B5_Joint_Greedy'):
            ep = next((e for e in ep_rows if e['task_code'] == tc and e['policy_name'] == pol), None)
            if ep is None:
                continue
            ex = exec_by_ep.get(ep['episode_uid'])
            v2_exec = None
            if ex is not None:
                gp = ex['grasp_pose']
                g_obj = GraspPose6D(
                    grasp_center_w=tuple(float(v) for v in gp['grasp_center_w']),
                    approach_dir_w=tuple(float(v) for v in gp['approach_dir_w']),
                    closing_axis_w=tuple(float(v) for v in gp['closing_axis_w']),
                    grasp_width_m=float(gp.get('grasp_width_m', 0.06)),
                    pregrasp_opening_m=float(ex.get('pregrasp_opening_m') or 0.088),
                    tcp_offset_z_m=float(gp.get('tcp_offset_z_m', 0.142)),
                    retract_mode=str(gp.get('retract_mode') or 'shelf_extract'),
                    extract_clear_x_m=float(gp.get('extract_clear_x_m') or 0.80),
                )
                v2r = evaluate_candidate_compound_geom(
                    g_obj, target_spec=t_spec, target_pos_w=t_pos, target_quat_wxyz=t_quat,
                    neighbor_specs_and_poses=neighbors, static_box_specs=static_boxes,
                    flipped_180=bool(ex.get('flipped_180', False)),
                    legacy_offline_gt_ok=ep.get('selected_offline_gt_ok'),
                    actual_physx_success=bool(ep['success']),
                )
                v2_exec = dict(
                    pitch_deg=ep.get('selected_grasp_pitch_deg'),
                    azimuth_deg=ep.get('selected_grasp_azimuth_deg'),
                    v2_ok=bool(v2r.geom_eval_v2_ok),
                    v2_ext_neigh_mm=v2r.held_extract_neighbor_clearance_mm,
                    v2_preopen_margin_mm=v2r.preopen_margin_mm,
                    v2_reasons=v2r.geom_eval_v2_reasons,
                )
            online_exec[pol] = dict(
                success=ep['success'],
                views=ep['num_views'],
                moves=ep['num_base_moves'],
                plan_calls=ep['total_planning_calls'],
                drift_mm=round(float(ep.get('obstacle_max_drift_m') or 0.0) * 1000.0, 2),
                exec_v2=v2_exec,
            )

        extra_02b = _decompose_02b(cfg, sc, gt_val, planner, rm4d, q_home, cand_rows) if tc == '02B' else None
        report[tc] = dict(
            scenario_id=sc.scenario_id,
            init_base_pose=list(sc.base_pose),
            inplace_same_set=inplace_same_set,
            moved_b5_same_set=moved_same_set,
            online_exec=online_exec,
            decomposition_02b=extra_02b,
        )
        i005_16 = inplace_same_set['rm4d_gt005_top16']
        i005_160 = inplace_same_set['rm4d_gt005_top160']
        i005_all = inplace_same_set['rm4d_gt005_all']
        i160 = inplace_same_set['rm4d_on_top160']
        iall = inplace_same_set['rm4d_on_all']
        inoff = inplace_same_set['rm4d_off_all']
        print(
            f"  [{tc}] pool={inplace_same_set['pool_total_l1_pass']} (rm>0.05:{inplace_same_set['pool_rm4d_gt_005']}, (0,0.05]:{inplace_same_set['pool_rm4d_band_0_to_005']}, rm=0:{inplace_same_set['pool_rm4d_zero']}) "
            f"| >0.05 top16={i005_16['n_legacy_feasible']}(v2:{i005_16['n_v2_and_plan_feasible']}) top160={i005_160['n_legacy_feasible']}(v2:{i005_160['n_v2_and_plan_feasible']}) all={i005_all['n_legacy_feasible']}(v2:{i005_all['n_v2_and_plan_feasible']}) "
            f"| >0 all={iall['n_legacy_feasible']}(v2:{iall['n_v2_and_plan_feasible']}) band(0,0.05]={inplace_same_set['rm4d_band_0_to_005_hits']}(v2:{inplace_same_set['rm4d_band_0_to_005_v2_hits']}) "
            f"| no_rm4d={inoff['n_legacy_feasible']}(zero_only={inplace_same_set['rm4d_zero_only_hits']})",
            flush=True,
        )

    out_dir = _REPO_ROOT / 'generated' / 'experiments' / 'exp04_rack_dev' / 'v02_search_vs_move_errata'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / 'search_vs_base_diag_v2.json'
    out_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[TASK-5] Saved -> {out_fp}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
