"""任务 3E：统一离线比较矩阵（区分固定预算 K=16 与原始全池覆盖）+ 分层诊断精选代表候选的 Self / cuRobo 规划打包。

运行环境：`env_curobo`（项目内 `third_party/curobo/` + `GraspPlanner6D` + `VGN` 均可用）。
严格遵守任务单规范：
1. 在 `obs_replay_v1`（同观测、同机器人、同冻结厚指 15 轴 OBB 安全审计、同预算 K=16）下，
   汇总解析 A/C、VGN 原版/前向锥适配、GraspGen-X (MoE/Diff/OBB/DenseSide)、VN-EdgeGraspNet、EdgeGraspNet-std
   的 7 大类评测指标；
2. 明确区分：
   - 固定预算 `K=16`（按模型原生分排序、无 RM4D 过滤）下的实际表现；
   - 原始候选全池覆盖（不截断 Top-16，遍历全部 Stage-2 无碰候选的 IK/完整规划/`offline_v2` 真实覆盖率）；
3. 严禁把全部候选直接送入 cuRobo：仅基于分层离线诊断精选少量代表性货架候选（明确记录选择池 `top16_native` /
   `full_pool_diagnostic` 与选择依据），分别经 `GraspPlanner6D` 与 `CuRoboGraspPlanner` 精确规划并通过
   独立 15 轴 OBB 审计后，打包至 `task3e_physx_bundle.json` 供单实例 Isaac Sim CPU PhysX 验收。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CUROBO_SRC = (ROOT / 'third_party' / 'curobo').resolve()
if str(CUROBO_SRC) not in sys.path:
    sys.path.insert(0, str(CUROBO_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.compound_geom_eval import (
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
)
from mobile_manipulator.perception.grasp_diagnostics import (
    compute_offline_gt_grasp_diagnostics,
    compute_online_grasp_diagnostics,
)
from mobile_manipulator.perception.grasp_interface import (
    GraspCandidateProposal,
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
from mobile_manipulator.planning.curobo_xarm6_model import assert_project_local_curobo
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D


def _grasp_dict(g) -> dict[str, Any]:
    return dict(
        grasp_center_w=[float(x) for x in g.grasp_center_w],
        approach_dir_w=[float(x) for x in g.approach_dir_w],
        closing_axis_w=[float(x) for x in g.closing_axis_w],
        grasp_width_m=float(g.grasp_width_m),
        pregrasp_opening_m=float(g.resolved_pregrasp_opening_m()),
        pregrasp_backoff_m=float(g.pregrasp_backoff_m),
        lift_height_m=float(g.lift_height_m),
        tcp_offset_z_m=float(g.tcp_offset_z_m),
        retract_mode=str(g.retract_mode),
        micro_lift_m=float(g.micro_lift_m),
        shelf_front_edge_x=float(g.shelf_front_edge_x),
        extract_clear_x_m=float(g.extract_clear_x_m),
        extract_step_m=float(g.extract_step_m),
        post_extract_lift_m=float(g.post_extract_lift_m),
        label=str(g.label),
    )


def _self_plan_to_segments(plan, q_start: np.ndarray) -> dict[str, list[list[float]]]:
    def _pts(arr):
        return [[round(float(v), 6) for v in q] for q in arr]
    segs: dict[str, list[list[float]]] = {}
    q0 = np.asarray(q_start, dtype=np.float64)
    if plan.q_transit is not None:
        segs['transit'] = _pts([q0, plan.q_transit])
        segs['pregrasp'] = _pts([plan.q_transit, plan.q_pregrasp])
    else:
        segs['pregrasp'] = _pts([q0, plan.q_pregrasp])
    segs['approach'] = _pts([plan.q_pregrasp, plan.q_grasp])
    if plan.q_micro_lift is not None:
        segs['micro_lift'] = _pts([plan.q_grasp, plan.q_micro_lift])
    if plan.q_extract_waypoints:
        base_q = plan.q_micro_lift if plan.q_micro_lift is not None else plan.q_grasp
        segs['extract'] = _pts([base_q] + list(plan.q_extract_waypoints))
    if plan.q_lift is not None:
        prev_q = plan.q_extract_waypoints[-1] if plan.q_extract_waypoints else (plan.q_micro_lift if plan.q_micro_lift is not None else plan.q_grasp)
        segs['post_lift'] = _pts([prev_q, plan.q_lift])
    return segs


def _curobo_plan_to_segments(cplan) -> dict[str, list[list[float]]]:
    segs: dict[str, list[list[float]]] = {}
    for k, v in getattr(cplan, 'segments', {}).items():
        if v is None or len(v) == 0:
            continue
        arr = np.asarray(v, dtype=np.float64).reshape(-1, 6)
        segs[str(k)] = [[round(float(x), 6) for x in row] for row in arr]
    return segs


def _load_raw_proposals(path: Path, method: str) -> dict[tuple[str, int], list[GraspCandidateProposal]]:
    data = json.loads(path.read_text(encoding='utf-8'))
    out: dict[tuple[str, int], list[GraspCandidateProposal]] = {}
    for rec in data:
        props = []
        for p in rec['proposals']:
            if method == 'graspgenx_moe':
                props.append(GraspCandidateProposal(
                    candidate_id=str(p['candidate_id']),
                    source_method='graspgenx_moe',
                    grasp_center=tuple(float(v) for v in p['ggx_flange_origin_w']),
                    approach_dir=tuple(float(v) for v in p['ggx_approach_dir_w']),
                    closing_dir=tuple(float(v) for v in p['ggx_closing_dir_w']),
                    predicted_width_m=float(p['predicted_width_m']),
                    raw_quality_score=float(p['raw_score']),
                    gripper_convention='graspgenx_xarm_parallel',
                    frame_id='world', units='m',
                    grasp_depth_m=0.142, tcp_offset_z_m=0.142,
                    metadata=dict(
                        source_subbranch=str(p.get('source_subbranch', 'unknown')),
                        raw_rank=int(p.get('raw_rank', 0)),
                    ),
                ))
            else:
                props.append(GraspCandidateProposal(
                    candidate_id=str(p['candidate_id']),
                    source_method=method,
                    grasp_center=tuple(float(v) for v in p['edge_pose_origin_w']),
                    approach_dir=tuple(float(v) for v in p['edge_approach_dir_w']),
                    closing_dir=tuple(float(v) for v in p['edge_closing_dir_w']),
                    predicted_width_m=float(p['predicted_width_m']),
                    raw_quality_score=float(p['raw_score']),
                    gripper_convention='edgegrasp_panda',
                    frame_id='world', units='m',
                    metadata=dict(
                        source_subbranch=method,
                        raw_rank=int(p.get('raw_rank', 0)),
                    ),
                ))
        out[(str(rec['case_id']), int(rec['n_views']))] = props
    return out


def _classify_mug_region(gc_w: np.ndarray, width_m: float, gt_pos_w: np.ndarray) -> str:
    rel = np.asarray(gc_w, dtype=np.float64) - np.asarray(gt_pos_w, dtype=np.float64)
    r_xy = float(math.hypot(rel[0], rel[1]))
    if width_m < 0.035 and rel[2] > 0.005 and 0.018 <= r_xy <= 0.056:
        return 'local_rim_wall'
    if width_m < 0.040 and r_xy > 0.045:
        return 'local_handle_region'
    if width_m >= 0.060:
        return 'whole_body_span'
    return f'local_wall(r={r_xy*1000:.0f}mm,z={rel[2]*1000:+.0f}mm,w={width_m*1000:.0f}mm)'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/task3e')
    ap.add_argument('--k-budget', type=int, default=16)
    args = ap.parse_args()

    t_all = time.perf_counter()
    curobo_file, curobo_ver = assert_project_local_curobo()
    print(f'[Task 3E] Verified project-local cuRobo: {curobo_file} (ver={curobo_ver})', flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载三个新点云生成器的原始候选全池
    raw_pools = {
        'graspgenx_moe': _load_raw_proposals(ROOT / 'generated/experiments/exp06_batch3/graspgenx/graspgenx_moe_raw_proposals.json', 'graspgenx_moe'),
        'vn_edgegrasp': _load_raw_proposals(ROOT / 'generated/experiments/exp06_batch3/edgegrasp/vn_edgegrasp_raw_proposals.json', 'vn_edgegrasp'),
        'edgegrasp_std': _load_raw_proposals(ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json', 'edgegrasp_std'),
    }

    # 读取已有汇总（A, C, VGN_official, VGN_cal50, VGN_front_cone, GGX, EdgeGrasp）
    vgn_ac_sum = json.loads((ROOT / 'generated/experiments/exp05_vgn/task2b_vgn_vs_ac_summary.json').read_text())
    vgn_fc_sum = json.loads((ROOT / 'generated/experiments/exp05_vgn/task2b_vgn_front_cone_adaptation.json').read_text())
    ggx_sum = json.loads((ROOT / 'generated/experiments/exp06_batch3/graspgenx/task3b_graspgenx_replay_summary.json').read_text())
    eg_sum = json.loads((ROOT / 'generated/experiments/exp06_batch3/edgegrasp/task3c_edgegrasp_replay_summary.json').read_text())

    adapter = GripperFrameAdapter()
    case_dirs = sorted([d for d in args.replay_dir.iterdir() if d.is_dir() and (d / 'online_meta.json').exists()])

    # 1) 全池无截断覆盖审计（2v，覆盖全部 10 个场景 × 3 个新点云生成器）
    print('\n=== [Task 3E Part 1] Full-Pool vs Top-16 Coverage Audit (2v, all 10 cases) ===', flush=True)
    full_pool_report: dict[str, dict[str, Any]] = {m: {} for m in raw_pools}
    # 缓存全部可行且 v2=OK 的高质量候选对象以便 Part 2 精选规划
    feasible_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for cdir in case_dirs:
        case = load_online_observation_case(cdir)
        gt = load_offline_gt_case(cdir)
        env = UnifiedLocalEnvironment.from_replay_case(case, n_views=2)
        obs = env.build_grasp_observation(
            target_resolution_m=None, obstacle_resolution_m=0.005,
            max_target_points=None, max_obstacle_points=8000,
            include_est_geometry=False,
        )
        online_val, _, _ = env.build_online_validator(carve_free_space=True)
        planner = GraspPlanner6D(table_height_m=case.floor_z_m)
        held_spec, held_T, held_meta = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=case.floor_z_m)

        cfg_sc = get_scene_cfg(case.scene_name)
        t_spec = cfg_sc.spec(gt.target_object)
        t_geom = load_exact_object_geometry(t_spec)
        T_gt = pose_matrix(gt.gt_target_pos, gt.gt_target_quat)
        neigh_v2, neigh_diag = [], []
        for nm, ninfo in gt.neighbor_objects.items():
            nspec = cfg_sc.spec(nm)
            npos = np.asarray(ninfo['pos_w'], dtype=np.float64)
            nquat = np.asarray(ninfo['quat_wxyz'], dtype=np.float64)
            neigh_v2.append((nspec, npos, nquat))
            neigh_diag.append((load_exact_object_geometry(nspec), pose_matrix(npos, nquat)))
        static_boxes_v2 = cfg_sc.static_box_specs()
        static_boxes_diag = [
            (
                0.5 * (np.asarray(sh['local_min']) + np.asarray(sh['local_max'])),
                np.eye(3),
                0.5 * (np.asarray(sh['local_max']) - np.asarray(sh['local_min'])),
            )
            for sh in case.static_fixture_shapes if 'local_min' in sh
        ]

        for m_name, pool_map in raw_pools.items():
            props = pool_map.get((case.case_id, 2), [])
            s2_list = []
            for p in props:
                ad = adapter.adapt(p, obs, planner=planner)
                if not ad.adapted_ok or not ad.l1_ok or ad.grasp is None:
                    continue
                col = check_adapted_grasp_online_collisions(ad.grasp, obs, allowed_flips=(False, True))
                if not col['ok']:
                    continue
                s2_list.append((float(p.raw_quality_score or 0.0), ad, tuple(col['allowed_flips'])))
            s2_list.sort(key=lambda x: -x[0])

            n_ik_ok = 0
            n_plan_ok_all = 0
            n_v2_ok_all = 0
            n_plan_ok_top16 = 0
            n_v2_ok_top16 = 0
            first_plan_rank = None
            first_v2_rank = None
            v2_items = []
            flip_counts = {'flip0': 0, 'flip180': 0}

            for rk, (sc, ad, aflips) in enumerate(s2_list, 1):
                plan = planner.plan(
                    case.q_start_canon, ad.grasp, case.base_pose_w,
                    validator=online_val, scene_body_poses={}, target_prim_prefix='',
                    target_object_spec=held_spec, target_world_pose=held_T,
                    early_exit=True, allowed_flips=aflips,
                    held_object_proxy_source=str(held_meta.get('source', 'observed_target_pointcloud_aabb')),
                    require_held_object_check=True, check_closing_sweep=True,
                )
                if plan.q_grasp is not None:
                    n_ik_ok += 1
                if plan.valid:
                    n_plan_ok_all += 1
                    flip_counts['flip180' if plan.flipped_180 else 'flip0'] += 1
                    if first_plan_rank is None:
                        first_plan_rank = rk
                    if rk <= args.k_budget:
                        n_plan_ok_top16 += 1
                    v2r = evaluate_candidate_compound_geom(
                        ad.grasp, target_spec=t_spec,
                        target_pos_w=gt.gt_target_pos, target_quat_wxyz=gt.gt_target_quat,
                        neighbor_specs_and_poses=neigh_v2, static_box_specs=static_boxes_v2,
                        flipped_180=bool(plan.flipped_180),
                    )
                    if v2r.geom_eval_v2_ok:
                        n_v2_ok_all += 1
                        if first_v2_rank is None:
                            first_v2_rank = rk
                        if rk <= args.k_budget:
                            n_v2_ok_top16 += 1
                        od = compute_online_grasp_diagnostics(ad.grasp, env, flipped_180=bool(plan.flipped_180))
                        gd = compute_offline_gt_grasp_diagnostics(
                            ad.grasp, gt_target_geom=t_geom, T_world_gt_target=T_gt,
                            floor_z_m=case.floor_z_m, gt_neighbor_geoms_and_poses=neigh_diag,
                            static_box_specs=static_boxes_diag, flipped_180=bool(plan.flipped_180),
                        )
                        mug_reg = (
                            _classify_mug_region(np.asarray(ad.grasp.grasp_center_w), ad.grasp.grasp_width_m, gt.gt_target_pos)
                            if gt.target_object == 'ycb_025_mug' else None
                        )
                        v2_items.append(dict(
                            s2_rank=rk,
                            in_top16=bool(rk <= args.k_budget),
                            candidate_id=ad.proposal.candidate_id,
                            source_subbranch=str(ad.proposal.metadata.get('source_subbranch', m_name)),
                            raw_score=round(sc, 4),
                            grasp_obj=ad.grasp,
                            self_plan=plan,
                            allowed_flips=aflips,
                            mug_region=mug_reg,
                            online_diag=od,
                            offline_gt_diag=gd,
                            v2_f_target_mm=v2r.finger_vs_target_approach_clearance_mm,
                            v2_p_target_mm=v2r.palm_vs_target_clearance_mm,
                            v2_ext_neigh_mm=v2r.held_extract_neighbor_clearance_mm,
                        ))

            feasible_cache[(case.case_id, m_name)] = v2_items
            best_rec = None
            if v2_items:
                b = v2_items[0]
                best_rec = dict(
                    s2_rank=b['s2_rank'], in_top16=b['in_top16'],
                    candidate_id=b['candidate_id'], source_subbranch=b['source_subbranch'],
                    raw_score=b['raw_score'], mug_region=b['mug_region'],
                    gt_eff_depth_mm=b['offline_gt_diag']['effective_clamping_depth_mm'],
                    gt_ecc_xy_mm=b['offline_gt_diag']['eccentricity_xy_mm'],
                    gt_bilat_bal=b['offline_gt_diag']['bilateral_support_balance'],
                    gt_antipodal_err_deg=b['offline_gt_diag']['mean_antipodal_angle_err_deg'],
                    pitch_deg=b['online_diag']['approach_pitch_from_down_deg'],
                )

            full_pool_report[m_name][case.case_id] = dict(
                n_raw=len(props),
                n_s2_pass=len(s2_list),
                n_ik_ok_all=n_ik_ok,
                n_plan_ok_all=n_plan_ok_all,
                n_v2_ok_all=n_v2_ok_all,
                n_plan_ok_top16=n_plan_ok_top16,
                n_v2_ok_top16=n_v2_ok_top16,
                first_plan_s2_rank=first_plan_rank,
                first_v2_s2_rank=first_v2_rank,
                flip_counts=flip_counts,
                best_v2_candidate=best_rec,
            )
            print(
                f'  [{m_name:14s}] {case.case_id:35s} | raw={len(props):3d} s2={len(s2_list):3d} '
                f'ikOK={n_ik_ok:3d} | Top16:plan={n_plan_ok_top16:2d},v2={n_v2_ok_top16:2d} | '
                f'FullPool:plan={n_plan_ok_all:2d},v2={n_v2_ok_all:2d} (1st_v2_rk={first_v2_rank})'
                + (f' [{best_rec["mug_region"] or "box"} d={best_rec["gt_eff_depth_mm"]}mm e={best_rec["gt_ecc_xy_mm"]}mm]' if best_rec else ''),
                flush=True,
            )

    # 2) 聚合 7 大类统一比较总表（2v 主表 + 1v 对照）
    def _agg_ac_or_vgn(nv_key: str, key: str) -> dict[str, Any]:
        runs = vgn_ac_sum['runs'][nv_key]
        raws, l1s, s2s, ents, feas, v2s, gen_ms, plan_ms = [], [], [], [], [], [], [], []
        n_case_feas, n_case_v2 = 0, 0
        for cid, rec in sorted(runs.items()):
            m = rec[key]
            raws.append(m.get('n_raw', m.get('n_stage1a_raw_scene', 0)))
            l1s.append(m.get('n_l1', m.get('n_stage2_l1_pass', 0)))
            s2s.append(m.get('n_prefilter', m.get('n_stage2_col_and_prefilter_pass', 0)))
            ents.append(m.get('n_entered', m.get('n_stage3_entered_plan', 0)))
            f = m.get('n_feasible', m.get('n_stage3_plan_feasible', 0))
            v = m.get('n_v2_ok_among_feas', m.get('n_stage3_offline_v2_ok', 0))
            feas.append(f)
            v2s.append(v)
            if f > 0:
                n_case_feas += 1
            if v > 0:
                n_case_v2 += 1
            tm = m.get('timings_ms', {})
            gen_ms.append(tm.get('gen_ms', tm.get('total_gen_ms', 0.0)))
            plan_ms.append(tm.get('plan_ms', 0.0))
        return dict(
            cases_top16_plan_ok=n_case_feas,
            cases_top16_v2_ok=n_case_v2,
            mean_raw=round(float(np.mean(raws)), 1),
            mean_l1=round(float(np.mean(l1s)), 1),
            mean_s2_pass=round(float(np.mean(s2s)), 1),
            mean_plan_feas_top16=round(float(np.mean(feas)), 2),
            mean_v2_ok_top16=round(float(np.mean(v2s)), 2),
            median_gen_ms=round(float(np.median(gen_ms)), 1),
            median_plan_ms=round(float(np.median(plan_ms)), 1),
        )

    def _agg_vgn_fc(nv_key: str) -> dict[str, Any]:
        rows = [r for r in vgn_fc_sum['rows'] if r['mode'] == nv_key]
        return dict(
            cases_top16_plan_ok=sum(1 for r in rows if r['self_feas'] > 0),
            cases_top16_v2_ok=sum(1 for r in rows if r['self_v2_ok'] > 0),
            cases_curobo_v2_ok=sum(1 for r in rows if r['curobo_v2_ok'] > 0),
            mean_raw=round(float(np.mean([r['n_raw'] for r in rows])), 1),
            mean_tgt=round(float(np.mean([r['n_tgt'] for r in rows])), 1),
            mean_s2_pass=round(float(np.mean([r['n_s2'] for r in rows])), 1),
            median_gen_ms=round(float(np.median([r['infer_ms'] for r in rows])), 1),
        )

    def _agg_ggx(nv_key: str, branch_key: str) -> dict[str, Any]:
        rows = ggx_sum['results'][nv_key]
        raws, s2s, feas, v2s, td, ob, hz = [], [], [], [], [], [], []
        n_case_feas, n_case_v2 = 0, 0
        for r in rows:
            b = r[branch_key]
            raws.append(b['n_stage1_raw'])
            s2s.append(b['n_stage2_prefilter_pass'])
            f = b['n_stage3_plan_feasible']
            feas.append(f)
            if f > 0:
                n_case_feas += 1
            tf = b.get('top_feasible')
            if tf and tf.get('offline_v2_ok'):
                n_case_v2 += 1
                v2s.append(1)
            else:
                v2s.append(0)
            dd = b['direction_diversity']
            td.append(dd['top_down']); ob.append(dd['oblique']); hz.append(dd['horizontal'])
        ms_key = 'infer_moe_ms' if branch_key in ('moe', 'obb_only') else ('infer_diff_only_ms' if branch_key == 'diff_only' else 'infer_dense_side_ms')
        return dict(
            cases_top16_plan_ok=n_case_feas,
            cases_top16_top1_v2_ok=n_case_v2,
            mean_raw=round(float(np.mean(raws)), 1),
            mean_s2_pass=round(float(np.mean(s2s)), 1),
            mean_plan_feas_top16=round(float(np.mean(feas)), 2),
            mean_dir_top_oblique_horiz=[round(float(np.mean(td)), 1), round(float(np.mean(ob)), 1), round(float(np.mean(hz)), 1)],
            median_infer_ms=round(float(np.median([r[ms_key] for r in rows if r.get(ms_key) is not None])), 1),
            peak_vram_mb=round(float(max(r['infer_moe_vram_mb'] for r in rows)), 1),
            load_time_s=ggx_sum['load_time_s'],
        )

    def _agg_edge(nv_key: str, var_key: str) -> dict[str, Any]:
        rows = eg_sum['variants'][var_key]['results'][nv_key]
        raws, s2s, feas, td, ob, hz = [], [], [], [], [], []
        n_case_feas, n_case_v2 = 0, 0
        for r in rows:
            raws.append(r['n_stage1_raw'])
            s2s.append(r['n_stage2_prefilter_pass'])
            f = r['n_stage3_plan_feasible']
            feas.append(f)
            if f > 0:
                n_case_feas += 1
            tf = r.get('top_feasible')
            if tf and tf.get('offline_v2_ok'):
                n_case_v2 += 1
            dd = r['direction_diversity']
            td.append(dd['top_down']); ob.append(dd['oblique']); hz.append(dd['horizontal'])
        return dict(
            cases_top16_plan_ok=n_case_feas,
            cases_top16_top1_v2_ok=n_case_v2,
            mean_raw=round(float(np.mean(raws)), 1),
            mean_s2_pass=round(float(np.mean(s2s)), 1),
            mean_plan_feas_top16=round(float(np.mean(feas)), 2),
            mean_dir_top_oblique_horiz=[round(float(np.mean(td)), 1), round(float(np.mean(ob)), 1), round(float(np.mean(hz)), 1)],
            median_infer_ms=round(float(np.median([r['infer_timings_ms']['total_ms'] for r in rows])), 1),
            peak_vram_mb=round(float(max(r['peak_vram_mb'] for r in rows)), 1),
            load_time_s=eg_sum['variants'][var_key]['load_time_s'],
        )

    unified_matrix = {
        '2v': dict(
            A_centered=_agg_ac_or_vgn('2v', 'A_centered'),
            C_offcenter=_agg_ac_or_vgn('2v', 'C_offcenter'),
            VGN_official=_agg_ac_or_vgn('2v', 'VGN_official_th90_w70'),
            VGN_cal50=_agg_ac_or_vgn('2v', 'VGN_cal_th50_w80'),
            VGN_front_cone=_agg_vgn_fc('2v'),
            GraspGenX_MoE=_agg_ggx('2v', 'moe'),
            GraspGenX_Diff=_agg_ggx('2v', 'diff_only'),
            GraspGenX_OBB=_agg_ggx('2v', 'obb_only'),
            GraspGenX_DenseSide=_agg_ggx('2v', 'moe_dense_side'),
            VN_EdgeGraspNet=_agg_edge('2v', 'vn_edgegrasp'),
            EdgeGraspNet_std=_agg_edge('2v', 'edgegrasp_std'),
        ),
        '1v': dict(
            A_centered=_agg_ac_or_vgn('1v', 'A_centered'),
            C_offcenter=_agg_ac_or_vgn('1v', 'C_offcenter'),
            VGN_official=_agg_ac_or_vgn('1v', 'VGN_official_th90_w70'),
            VGN_cal50=_agg_ac_or_vgn('1v', 'VGN_cal_th50_w80'),
            VGN_front_cone=_agg_vgn_fc('1v'),
            GraspGenX_MoE=_agg_ggx('1v', 'moe'),
            GraspGenX_Diff=_agg_ggx('1v', 'diff_only'),
            GraspGenX_OBB=_agg_ggx('1v', 'obb_only'),
            GraspGenX_DenseSide=_agg_ggx('1v', 'moe_dense_side'),
            VN_EdgeGraspNet=_agg_edge('1v', 'vn_edgegrasp'),
            EdgeGraspNet_std=_agg_edge('1v', 'edgegrasp_std'),
        ),
    }

    # 3) 基于分层离线诊断精选代表性货架候选（全部位于 exp04_rack35_mixed，供单实例 CPU PhysX 验收）
    print('\n=== [Task 3E Part 2] Selecting Representative Shelf Candidates & Planning with Self + cuRobo ===', flush=True)
    # 精选矩阵覆盖全部 4 类货架工况（普通盒 C02、长盒 C04、异形马克杯 C06/C08、邻物干扰 C09/C10）
    # 与全部 3 个新点云生成器（GraspGen-X MoE, VN-EdgeGraspNet, EdgeGraspNet-std）
    selection_specs = [
        # (trial_prefix, case_id, method_name, prefer_top16, include_self_pair, rationale)
        ('E01_C02_GGX',     'C02_shelf_simple_box',               'graspgenx_moe',  False, False, 'C02 货架普通盒：检验 GraspGen-X 原始全池中最高分可行解（原生 Top-16 因无可达筛为 0/16）'),
        ('E02_C02_EGstd',   'C02_shelf_simple_box',               'edgegrasp_std',  True,  False, 'C02 货架普通盒：EdgeGraspNet-std 原生 Top-16 深咬合低偏心首选解'),
        ('E03_C04_GGX',     'C04_shelf_pudding_long_x',           'graspgenx_moe',  True,  True,  'C04 货架长盒：GraspGen-X MoE/Diff 原生 Top-16 深咬合偏心解（Self vs cuRobo 同抓姿对照）'),
        ('E04_C04_VNEG',    'C04_shelf_pudding_long_x',           'vn_edgegrasp',   True,  False, 'C04 货架长盒：VN-EdgeGraspNet 原生 Top-16 偏心解'),
        ('E05_C06_EGstd',   'C06_shelf_mug_handle_side',          'edgegrasp_std',  True,  True,  'C06 货架马克杯(把手朝侧)：首个纯在线局部点云杯沿/杯壁解（Self vs cuRobo 同抓姿对照）'),
        ('E06_C06_GGX',     'C06_shelf_mug_handle_side',          'graspgenx_moe',  False, False, 'C06 货架马克杯(把手朝侧)：检验 GraspGen-X 全池是否含物理可执行的局部马克杯抓姿'),
        ('E07_C08_VNEG',    'C08_shelf_mug_handle_back',          'vn_edgegrasp',   True,  False, 'C08 货架马克杯(把手朝背遮挡)：VN-EdgeGraspNet 原生 Top-16 局部杯沿解'),
        ('E08_C08_EGstd',   'C08_shelf_mug_handle_back',          'edgegrasp_std',  True,  False, 'C08 货架马克杯(把手朝背遮挡)：EdgeGraspNet-std 原生 Top-16 局部杯沿解'),
        ('E09_C08_GGX',     'C08_shelf_mug_handle_back',          'graspgenx_moe',  False, False, 'C08 货架马克杯(把手朝背遮挡)：检验 GraspGen-X 全池局部马克杯候选'),
        ('E10_C09_GGX',     'C09_shelf_pudding_sight_neighbor',   'graspgenx_moe',  True,  False, 'C09 货架视线邻物：GraspGen-X MoE/Diff 原生 Top-16 解'),
        ('E11_C10_GGX',     'C10_shelf_pudding_corridor_neighbor','graspgenx_moe',  False, False, 'C10 货架窄通道邻物（解析 0/18）：检验 GraspGen-X 全池无碰绕指通道解'),
        ('E12_C10_EG',      'C10_shelf_pudding_corridor_neighbor','edgegrasp_std',  False, False, 'C10 货架窄通道邻物：检验 EdgeGraspNet-std 全池无碰解'),
    ]

    cu_planner = CuRoboGraspPlanner(limit_mode='comfort', collision_sphere_buffer=0.002)
    bundle_trials: list[dict[str, Any]] = []
    planning_audit_rows: list[dict[str, Any]] = []
    case_env_cache: dict[str, tuple[Any, Any, Any, Any, Any]] = {}

    for prefix, cid, m_name, prefer_top16, inc_self_pair, rationale in selection_specs:
        cands = feasible_cache.get((cid, m_name), [])
        # C12 fallback to vn_edgegrasp if edgegrasp_std empty on C10
        actual_method = m_name
        if not cands and cid == 'C10_shelf_pudding_corridor_neighbor' and m_name == 'edgegrasp_std':
            cands = feasible_cache.get((cid, 'vn_edgegrasp'), [])
            actual_method = 'vn_edgegrasp'

        if not cands:
            planning_audit_rows.append(dict(
                trial_prefix=prefix, case_id=cid, method=actual_method, selected=False,
                reason='no_v2_ok_candidate_in_full_pool', rationale=rationale,
            ))
            print(f'  [SKIP] {prefix:16s} ({cid} / {actual_method}): 0 v2_ok candidates in full pool', flush=True)
            continue

        # 按“优先原生 Top-16（若存在），同池内取原生高分且具备有效夹持深度与双侧接触的代表候选”选出 1 个
        top16_cands = [c for c in cands if c['in_top16']]
        if prefer_top16 and top16_cands:
            pool_used = top16_cands
            pool_label = 'top16_native'
        elif top16_cands:
            pool_used = top16_cands
            pool_label = 'top16_native'
        else:
            pool_used = cands
            pool_label = 'full_pool_diagnostic'

        # 在选中池内保持按原生分优先，但在纯全池诊断时优先取原生高分前 5 中非极端偏浅者（仍记录精确 s2_rank）
        if pool_label == 'top16_native':
            chosen = pool_used[0]  # 严格取原生最高分 Top-1 可行且 v2=OK 候选
        else:
            top5 = pool_used[:5]
            chosen = max(top5, key=lambda x: (
                1 if (x['offline_gt_diag']['has_bilateral_support'] and (x['offline_gt_diag']['effective_clamping_depth_mm'] or 0) >= 15.0) else 0,
                x['raw_score'],
            ))

        if cid not in case_env_cache:
            cdir = args.replay_dir / cid
            case = load_online_observation_case(cdir)
            env = UnifiedLocalEnvironment.from_replay_case(case, n_views=2)
            obs = env.build_grasp_observation(
                target_resolution_m=None, obstacle_resolution_m=0.005,
                max_target_points=None, max_obstacle_points=8000,
                include_est_geometry=False,
            )
            online_val, _, _ = env.build_online_validator(carve_free_space=True)
            held_spec, held_T, held_meta = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=case.floor_z_m)
            case_env_cache[cid] = (case, online_val, held_spec, held_T, held_meta)

        case, online_val, held_spec, held_T, held_meta = case_env_cache[cid]
        g = chosen['grasp_obj']
        splan = chosen['self_plan']

        t_cu0 = time.perf_counter()
        cplan = cu_planner.plan_grasp(
            case.q_start_canon, g, case.base_pose_w,
            validator=online_val, scene_body_poses={},
            target_object_spec=held_spec, target_world_pose=held_T,
            allowed_flips=chosen['allowed_flips'],
            held_object_proxy_source=str(held_meta.get('source', 'observed_target_pointcloud_aabb')),
            require_held_object_check=True,
            check_closing_sweep=True,
            reload_scene=True,
        )
        cu_ms = round((time.perf_counter() - t_cu0) * 1000.0, 1)
        cu_ok = bool(cplan.valid and cplan.independent_audit_valid)

        audit_row = dict(
            trial_prefix=prefix,
            case_id=cid,
            method=actual_method,
            source_subbranch=chosen['source_subbranch'],
            selection_pool=pool_label,
            s2_rank=chosen['s2_rank'],
            n_v2_in_full_pool=len(cands),
            candidate_id=chosen['candidate_id'],
            raw_score=chosen['raw_score'],
            mug_region=chosen['mug_region'],
            self_valid=bool(splan.valid),
            self_flipped_180=bool(splan.flipped_180),
            self_min_margin_deg=round(float(splan.min_joint_margin_deg), 2),
            curobo_valid=cu_ok,
            curobo_failure_stage=str(cplan.failure_stage or ''),
            curobo_reason=str(cplan.reason or ''),
            curobo_plan_ms=cu_ms,
            curobo_tcp_err_mm=(round(float(cplan.tcp_pos_err_m) * 1000.0, 2) if cplan.tcp_pos_err_m is not None else None),
            curobo_flipped_180=(bool(cplan.flipped_180) if cu_ok else None),
            online_diag_key=dict(
                eff_depth_mm=chosen['online_diag']['effective_clamping_depth_mm'],
                cav_pts=chosen['online_diag']['cavity_target_points'],
                cav_unk=chosen['online_diag']['cavity_unknown_ratio'],
                pitch_deg=chosen['online_diag']['approach_pitch_from_down_deg'],
                ecc_xy_mm=chosen['online_diag']['eccentricity_xy_mm'],
            ),
            offline_gt_diag_key=dict(
                eff_depth_mm=chosen['offline_gt_diag']['effective_clamping_depth_mm'],
                bilat_ok=chosen['offline_gt_diag']['has_bilateral_support'],
                bilat_bal=chosen['offline_gt_diag']['bilateral_support_balance'],
                antipodal_err_deg=chosen['offline_gt_diag']['mean_antipodal_angle_err_deg'],
                ecc_xy_mm=chosen['offline_gt_diag']['eccentricity_xy_mm'],
                palm_clr_mm=chosen['offline_gt_diag']['gt_palm_vs_target_exact_clearance_mm'],
            ),
            rationale=rationale,
        )
        planning_audit_rows.append(audit_row)

        print(
            f'  [PLAN] {prefix:16s} | {actual_method:13s} ({pool_label:20s}, rk={chosen["s2_rank"]:2d}, sc={chosen["raw_score"]:.3f}) '
            f'| Self=OK | cuRobo={"OK" if cu_ok else "FAIL:" + str(cplan.failure_stage)} ({cu_ms:5.0f}ms) '
            f'| d={chosen["offline_gt_diag"]["effective_clamping_depth_mm"]}mm e={chosen["offline_gt_diag"]["eccentricity_xy_mm"]}mm '
            f'ant={chosen["offline_gt_diag"]["mean_antipodal_angle_err_deg"]}deg',
            flush=True,
        )

        # 若需 Self vs cuRobo 配对或 cuRobo 失败回退 Self，则写入对应物理试次
        if inc_self_pair or not cu_ok:
            bundle_trials.append(dict(
                trial_id=f'{prefix}_Self',
                scene_group='shelf',
                case_id=cid,
                source_category='online_algorithm',
                selection_pool=pool_label,
                grasp_source=actual_method,
                planner_name='self_GraspPlanner6D',
                candidate_id=chosen['candidate_id'],
                raw_score=chosen['raw_score'],
                s2_rank=chosen['s2_rank'],
                grasp=_grasp_dict(g),
                segments=_self_plan_to_segments(splan, case.q_start_canon),
                note=f'{rationale} [Self 规划]',
            ))
        if cu_ok:
            bundle_trials.append(dict(
                trial_id=f'{prefix}_cuRobo',
                scene_group='shelf',
                case_id=cid,
                source_category='online_algorithm',
                selection_pool=pool_label,
                grasp_source=actual_method,
                planner_name='curobo_v2_audited',
                candidate_id=chosen['candidate_id'],
                raw_score=chosen['raw_score'],
                s2_rank=chosen['s2_rank'],
                grasp=_grasp_dict(g),
                segments=_curobo_plan_to_segments(cplan),
                note=f'{rationale} [cuRobo 精规划]',
            ))

    comp_out = out_dir / 'task3e_unified_offline_comparison.json'
    comp_out.write_text(
        json.dumps(
            dict(
                wall_s=round(time.perf_counter() - t_all, 2),
                curobo_file=str(curobo_file),
                curobo_version=str(curobo_ver),
                k_budget=int(args.k_budget),
                unified_summary_matrix=unified_matrix,
                full_pool_coverage_2v=full_pool_report,
                representative_planning_audit=planning_audit_rows,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )

    bundle_out = out_dir / 'task3e_physx_bundle.json'
    bundle_out.write_text(
        json.dumps(
            dict(
                created_by='build_task3e_comparison_and_plan_bundle.py',
                n_trials=len(bundle_trials),
                trials=bundle_trials,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )
    print(f'\n[Task 3E] Saved comparison -> {comp_out}', flush=True)
    print(f'[Task 3E] Saved PhysX bundle ({len(bundle_trials)} shelf trials) -> {bundle_out}', flush=True)


if __name__ == '__main__':
    main()
