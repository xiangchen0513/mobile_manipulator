"""第七部分专项诊断（纯 CPU）：原位搜索、补观与底盘移动必要性拆解。

重点分析任务：02B、02C、02D、04C、04D，并以 01C / 01D 作为纵深运动学对照（附带 19 号负对照大网格核查）。
仅使用既有 60 幕日志、候选记录、纯 CPU 运动学/碰撞检查与 v2 复合几何复核，不修改任何在线策略，
严禁将离线真值用于在线决策。

回答的 6 个核心问题：
1. 离线参考搜索（15°粗网格、top-40 截断、单一几何代理）与在线候选（局部细化、观测点云、K=16）的差异；
2. 对 B3 / B5 已物理成功的抓取位姿，同时用同一旧版离线检查器与 v2 复合几何检查器重新核验；
3. 在原位逐步扩大搜索网格与预算（coarse_40 -> fine_5deg_160 -> fine_5deg_all）后，能否在原位恢复真可行抓法；
4. B3 多视补观中，各步几何估计误差（center_err / width_err）与候选可行数变化：究竟改善了几何估计还是仅改变采样；
5. 严格区分“真实运动学极限（L2 不可达）”与“采样网格/候选预算不足”；
6. 对比原位最佳解与底盘移动后解的规划代价、关节裕度与持物抽出净空，界定移动底盘真正带来显著增益的条件。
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


def _yaw_quat(yaw_deg: float) -> np.ndarray:
    h = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _scene_body_poses_for_spec(cfg, sc) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list]:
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


def _grid_search_at_base(
    cfg, sc, gt_val, planner, rm4d, q_home,
    *,
    base_pose: tuple[float, float, float],
    pitches: tuple[float, ...],
    azimuths: tuple[float, ...],
    z_fracs: tuple[float, ...] | None,
    rm4d_thresh: float,
    max_check: int,
    also_check_v2: bool = True,
) -> dict:
    t0 = time.perf_counter()
    obj_by_name = {o.name: o for o in cfg.objects}
    t_spec = obj_by_name[sc.target_object]
    poses, t_pos, t_quat, neighbors = _scene_body_poses_for_spec(cfg, sc)
    _, _, tyaw = sc.active_objects[sc.target_object]
    gt_est = SingleViewGeometryEstimate(
        valid=True,
        failure_reason='diag_gt_grid',
        est_shape=t_spec.shape,
        est_center_w=(float(t_pos[0]), float(t_pos[1]), float(t_pos[2])),
        est_size_xyz=tuple(float(v) for v in t_spec.size),
        est_yaw_rad=math.radians(float(tyaw)),
        center_uncertainty_m=0.0,
        width_uncertainty_m=0.0,
    )
    h = float(t_spec.size[2])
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

    scored = []
    n_l1_pass = 0
    for p_deg in pitches:
        az_list = (0.0,) if p_deg == 0.0 else azimuths
        for a_deg in az_list:
            for gz in z_levels:
                built = _make_grasp_from_angles(
                    gt_est, p_deg, a_deg, gz,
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
                n_l1_pass += 1
                rm_s = float(rm4d.query_base_scores(
                    np.asarray(grasp.grasp_center_w),
                    np.asarray(grasp.approach_dir_w),
                    bx, by, base_yaw=byaw, mode='comfort',
                )[0, 0])
                if rm_s <= rm4d_thresh:
                    continue
                scored.append((rm_s, grasp, p_deg, a_deg, roll_deg))

    scored.sort(key=lambda x: -x[0])
    to_check = scored[:max_check] if max_check > 0 else scored

    legacy_hits: list[dict] = []
    v2_plan_hits: list[dict] = []
    stage_counts: dict[str, int] = {}
    static_boxes = cfg.static_box_specs()
    T_gt = pose_matrix(t_pos, t_quat)

    for rm_s, grasp, p_deg, a_deg, roll_deg in to_check:
        cand = EvaluatedCandidate(
            candidate_id='diag_ref', grasp=grasp, pitch_deg=p_deg, azimuth_deg=a_deg,
            roll_deg=roll_deg, features={}, l1_ok=True, l1_reason='ok',
        )
        ok_leg, rsn_leg = offline_gt_verify_candidate(
            cand, gt_validator=gt_val, planner=planner, q_home=q_home,
            base_pose=base_pose, gt_scene_poses=poses,
            gt_target_spec=t_spec, gt_target_pos=t_pos, gt_target_quat=t_quat,
        )
        key = rsn_leg.split('(')[0]
        if ok_leg:
            # 再跑一次完整规划以获取精确关节裕度与翻转分支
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
            ) if also_check_v2 else None
            hit = dict(
                pitch_deg=float(p_deg),
                azimuth_deg=float(a_deg),
                grasp_z_m=round(float(grasp.grasp_center_w[2]), 3),
                rm4d=round(float(rm_s), 3),
                min_joint_margin_deg=round(float(plan_gt.min_joint_margin_deg or 0.0), 2),
                v2_ok=(v2_res.geom_eval_v2_ok if v2_res else None),
                v2_ext_neigh_mm=(v2_res.held_extract_neighbor_clearance_mm if v2_res else None),
                v2_preopen_margin_mm=(v2_res.preopen_margin_mm if v2_res else None),
            )
            legacy_hits.append(hit)
            if v2_res and v2_res.geom_eval_v2_ok:
                v2_plan_hits.append(hit)
        else:
            stage_counts[key] = stage_counts.get(key, 0) + 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    best_margin = max((h['min_joint_margin_deg'] for h in legacy_hits), default=None)
    best_ext = max((h['v2_ext_neigh_mm'] for h in legacy_hits if h['v2_ext_neigh_mm'] is not None), default=None)
    return dict(
        n_l1_pass=n_l1_pass,
        n_rm4d_pass=len(scored),
        n_checked=len(to_check),
        n_legacy_feasible=len(legacy_hits),
        n_v2_and_plan_feasible=len(v2_plan_hits),
        best_joint_margin_deg=best_margin,
        best_v2_ext_neigh_mm=best_ext,
        top_hits=legacy_hits[:3],
        failure_stage_counts=stage_counts,
        elapsed_ms=round(dt_ms, 1),
    )


def main() -> int:
    cfg = get_scene_cfg('exp04_rack35')
    scenarios, metas = build_exp04_rack_dev_v01_scenarios(scene_name='exp04_rack35', task_codes=TARGET_CODES)
    spec_by_code = {metas[s.scenario_id].task_code: s for s in scenarios}
    obj_by_name = {o.name: o for o in cfg.objects}

    rm4d_path = _REPO_ROOT / 'generated' / 'experiments' / 'exp02_rm4d_comfort_map' / 'xarm6_comfort_rm4d_v1.npz'
    if not rm4d_path.exists():
        # 查找仓库中最新 rm4d 缓存
        cands = list((_REPO_ROOT / 'description').rglob('*rm4d*.npz')) + list((_REPO_ROOT / 'generated').rglob('*rm4d*.npz'))
        rm4d_path = cands[0]
    rm4d = ComfortRM4D.load(str(rm4d_path))
    planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
    gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg))
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

    # 加载 60 幕原始日志与候选
    base_dir = _REPO_ROOT / 'generated' / 'experiments' / 'exp04_rack_dev' / '20261217_all20_exp04_rack35_oracle'
    ep_rows = [json.loads(l) for l in (base_dir / 'episodes_incremental.jsonl').open('r', encoding='utf-8') if l.strip()]
    cand_rows = [json.loads(l) for l in (base_dir / 'ch3_step_candidates.jsonl').open('r', encoding='utf-8') if l.strip()]
    exec_by_ep = {
        c['experiment_metadata']['episode_uid']: c
        for c in cand_rows if c.get('executed') is True and c.get('experiment_metadata', {}).get('episode_uid')
    }
    cands_by_ep: dict[str, list[dict]] = {}
    for c in cand_rows:
        uid = c.get('experiment_metadata', {}).get('episode_uid')
        if uid:
            cands_by_ep.setdefault(uid, []).append(c)

    report: dict[str, dict] = {}
    print('=== [DIAG-7] Search Budget vs Observation vs Base Relocation Diagnostic ===')
    for tc in TARGET_CODES:
        sc = spec_by_code[tc]
        poses, t_pos, t_quat, neighbors = _scene_body_poses_for_spec(cfg, sc)
        t_spec = obj_by_name[sc.target_object]
        T_gt = pose_matrix(t_pos, t_quat)

        # (A) 原位 3 档搜索预算对照：
        #     1) grade_coarse_40 (15°网格, z=2, rm4d>0.02, top-40) -> 复现原离线分级
        #     2) fine_5deg_160  (5°网格 p∈[30..90], a∈[-50..+50], z=4, rm4d>0.0, top-160)
        #     3) fine_5deg_all  (同上全查，检查“完全无 rm4d 截断与预算截断”下的真原位可达上限)
        g_coarse = _grid_search_at_base(
            cfg, sc, gt_val, planner, rm4d, q_home,
            base_pose=sc.base_pose,
            pitches=(0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0),
            azimuths=(-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0),
            z_fracs=None, rm4d_thresh=0.02, max_check=40,
        )
        g_fine160 = _grid_search_at_base(
            cfg, sc, gt_val, planner, rm4d, q_home,
            base_pose=sc.base_pose,
            pitches=(30.0, 40.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0),
            azimuths=tuple(float(a) for a in range(-45, 50, 5)),
            z_fracs=(0.45, 0.60, 0.75, 0.85),
            rm4d_thresh=0.0, max_check=160,
        )
        # 对 coarse=0 且 fine160=0 的任务再做无 RM4D 过滤检查（确认是不是 RM4D 表误滤掉解！）
        g_no_rm4d = None
        if g_fine160['n_legacy_feasible'] == 0:
            g_no_rm4d = _grid_search_at_base(
                cfg, sc, gt_val, planner, rm4d, q_home,
                base_pose=sc.base_pose,
                pitches=(45.0, 55.0, 65.0, 75.0, 85.0, 90.0),
                azimuths=tuple(float(a) for a in range(-40, 45, 10)),
                z_fracs=(0.55, 0.75),
                rm4d_thresh=-1.0, max_check=250,
            )

        # (B) 用同一离线检查器 + v2 精细检查器复验 B3 & B5 实际执行过的抓取姿态，并统计多步观测演化
        ep_details = {}
        for pol in ('B3_FixedBase_Adaptive', 'B5_Joint_Greedy'):
            matches = [e for e in ep_rows if e['task_code'] == tc and e['policy_name'] == pol]
            if not matches:
                continue
            ep = matches[0]
            uid = ep['episode_uid']
            # 按 step 统计 B3 补观前后的估计误差与规划拒绝分布
            steps_summary = []
            step_cands: dict[int, list[dict]] = {}
            for c in cands_by_ep.get(uid, []):
                si = int(c.get('experiment_metadata', {}).get('decision_step_index', 0))
                step_cands.setdefault(si, []).append(c)
            for si in sorted(step_cands):
                sc_list = step_cands[si]
                feas_n = sum(int(bool(x.get('planning_feasible'))) for x in sc_list)
                l2 = sum(int(x.get('planning_failure_stage') == 'L2_ik') for x in sc_list)
                l3 = sum(int(x.get('planning_failure_stage') == 'L3_transit_pregrasp') for x in sc_list)
                l4 = sum(int(x.get('planning_failure_stage') == 'L4_approach_retract') for x in sc_list)
                f0 = sc_list[0].get('features', {})
                steps_summary.append(dict(
                    step=si,
                    n_cands=len(sc_list),
                    n_feas=feas_n,
                    l2=l2, l3=l3, l4=l4,
                    est_w_mm=round(float(f0.get('target_est_width_min_m', 0.0) or 0.0) * 1000.0, 1),
                    mv_views=int(f0.get('mv_num_target_views', 1) or 1),
                ))

            replay_check = None
            ex_c = exec_by_ep.get(uid)
            if ex_c is not None:
                gp = ex_c['grasp_pose']
                preopen = float(ex_c.get('pregrasp_opening_m') or 0.088)
                grasp = GraspPose6D(
                    grasp_center_w=tuple(float(v) for v in gp['grasp_center_w']),
                    approach_dir_w=tuple(float(v) for v in gp['approach_dir_w']),
                    closing_axis_w=tuple(float(v) for v in gp['closing_axis_w']),
                    grasp_width_m=float(gp.get('grasp_width_m', 0.055)),
                    pregrasp_opening_m=preopen,
                    tcp_offset_z_m=float(gp.get('tcp_offset_z_m', 0.142)),
                    retract_mode=str(gp.get('retract_mode', 'shelf_extract')),
                    extract_clear_x_m=float(gp.get('extract_clear_x_m', 0.80)),
                )
                bp_final = tuple(float(x) for x in ep['final_base_pose'])
                dc = EvaluatedCandidate(
                    candidate_id='replay', grasp=grasp,
                    pitch_deg=float(ep.get('selected_grasp_pitch_deg') or 0.0),
                    azimuth_deg=float(ep.get('selected_grasp_azimuth_deg') or 0.0),
                    roll_deg=0.0, features={}, l1_ok=True, l1_reason='ok',
                )
                ok_re, rsn_re = offline_gt_verify_candidate(
                    dc, gt_validator=gt_val, planner=planner, q_home=q_home,
                    base_pose=bp_final, gt_scene_poses=poses,
                    gt_target_spec=t_spec, gt_target_pos=t_pos, gt_target_quat=t_quat,
                )
                v2_re = evaluate_candidate_compound_geom(
                    grasp, target_spec=t_spec, target_pos_w=t_pos, target_quat_wxyz=t_quat,
                    neighbor_specs_and_poses=neighbors, static_box_specs=cfg.static_box_specs(),
                    flipped_180=bool(ex_c.get('flipped_180', False)),
                    legacy_offline_gt_ok=ok_re, actual_physx_success=bool(ep['success']),
                )
                replay_check = dict(
                    final_base_pose=[round(x, 3) for x in bp_final],
                    pitch_deg=round(float(ep.get('selected_grasp_pitch_deg') or 0.0), 1),
                    azimuth_deg=round(float(ep.get('selected_grasp_azimuth_deg') or 0.0), 1),
                    grasp_z_m=round(float(gp['grasp_center_w'][2]), 3),
                    replay_legacy_ok=ok_re,
                    replay_legacy_reason=rsn_re,
                    replay_v2_ok=v2_re.geom_eval_v2_ok,
                    replay_v2_ext_neigh_mm=v2_re.held_extract_neighbor_clearance_mm,
                    replay_v2_preopen_margin_mm=v2_re.preopen_margin_mm,
                    replay_v2_reasons=v2_re.geom_eval_v2_reasons,
                    plan_calls=int(ep['total_planning_calls']),
                    plan_ms=round(float(ep['total_planning_ms']), 1),
                    min_joint_margin_deg=round(float(ex_c.get('features', {}).get('min_joint_margin_deg', 0.0) or 0.0), 2),
                )
            ep_details[pol] = dict(
                success=bool(ep['success']),
                n_views=int(ep['num_views']),
                n_moves=int(ep['num_base_moves']),
                cost=round(float(ep['composite_motion_cost']), 2),
                plan_calls=int(ep['total_planning_calls']),
                obs_drift_mm=round(float(ep.get('obstacle_max_drift_m', 0.0) or 0.0) * 1000.0, 2),
                steps=steps_summary,
                replay_check=replay_check,
            )

        # (C) 对比移动后最优站位（若 B5 发生移动，取其终站位）上的细网格裕度对比
        b5_bp = tuple(float(x) for x in ep_details['B5_Joint_Greedy']['replay_check']['final_base_pose']) if ep_details.get('B5_Joint_Greedy', {}).get('replay_check') else None
        g_moved = None
        if b5_bp is not None and math.hypot(b5_bp[0] - sc.base_pose[0], b5_bp[1] - sc.base_pose[1]) > 0.02:
            g_moved = _grid_search_at_base(
                cfg, sc, gt_val, planner, rm4d, q_home,
                base_pose=b5_bp,
                pitches=(45.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0),
                azimuths=tuple(float(a) for a in range(-40, 45, 10)),
                z_fracs=(0.55, 0.75),
                rm4d_thresh=0.0, max_check=80,
            )

        report[tc] = dict(
            scenario_id=sc.scenario_id,
            init_base_pose=list(sc.base_pose),
            in_place_coarse40=g_coarse,
            in_place_fine160=g_fine160,
            in_place_no_rm4d_filter=g_no_rm4d,
            moved_b5_base_search=g_moved,
            episodes=ep_details,
        )
        b3_ok = ep_details['B3_FixedBase_Adaptive']['success']
        b5_ok = ep_details['B5_Joint_Greedy']['success']
        no_rm_n = g_no_rm4d['n_legacy_feasible'] if g_no_rm4d else '-'
        mov_n = f"{g_moved['n_legacy_feasible']} (m={g_moved['best_joint_margin_deg']}°, ext={g_moved['best_v2_ext_neigh_mm']}mm)" if g_moved else 'same_base'
        print(
            f"[{tc}] coarse40={g_coarse['n_legacy_feasible']:2d} | fine160={g_fine160['n_legacy_feasible']:2d} "
            f"(v2={g_fine160['n_v2_and_plan_feasible']:2d}, m={g_fine160['best_joint_margin_deg']}, ext={g_fine160['best_v2_ext_neigh_mm']}) "
            f"| noRM4D={no_rm_n} | B3={'PASS' if b3_ok else 'FAIL'} B5={'PASS' if b5_ok else 'FAIL'} | moved={mov_n}",
            flush=True,
        )

    out_dir = _REPO_ROOT / 'generated' / 'experiments' / 'exp04_rack_dev' / 'v01_search_vs_move_diag'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'search_vs_base_diag.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    print(f'[DIAG-7] Saved full diagnostic JSON -> {out_dir / "search_vs_base_diag.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
