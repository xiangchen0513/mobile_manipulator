"""任务 3D.1 + 3D.3：构建统一可复用抓取候选库（解耦抓姿本体与底盘站位评价）并导出独立三维交互式 HTML 可视化。

严格遵守任务单规范：
1. 聚合全部在线方法（解析 A/C、VGN 原版 cal50/official、VGN 前向锥适配、GraspGen-X MoE/Diff/OBB、
   VN-EdgeGraspNet、EdgeGraspNet-std）以及严格隔离的离线存在性探针（025_mug 手选杯沿，is_offline_probe=True）；
2. 严禁因当前底盘位姿 IK 失败或路径规划受阻而删除抓姿候选：所有原始候选永久存入
   `candidates_intrinsic.jsonl`，特定底盘站位评估结果独立存入 `base_pose_evaluations.jsonl`；
3. 明确区分全部 8 种状态：
   `intrinsic_geom_infeasible` / `obs_uncertain` / `base_ik_unreachable` / `base_path_blocked` /
   `unplanned` / `planned_ok` / `physx_pass` / `physx_fail`；
4. 导出 5 个代表性场景（C02/C04/C06/C08/C10, 2v）的零 Isaac Sim 依赖独立 3D 交互 HTML + 本地 `plotly.min.js`。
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_YAW_HANDLE_BACK_POS_X_DEG,
    MUG_YAW_HANDLE_SIDE_POS_Y_DEG,
    build_mug_manual_existence_probes,
)
from mobile_manipulator.perception.compound_geom_eval import (
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
)
from mobile_manipulator.perception.grasp_candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
    GraspCandidateStore,
    make_base_pose_key,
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
from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
from mobile_manipulator.perception.task_frame import TaskFrame
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D, GraspPose6D
from mobile_manipulator.viz.grasp_scene_viewer_html import (
    build_scene_viewer_payload,
    write_interactive_grasp_viewer_html,
)


def _load_raw_proposals_index(json_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not json_path.exists():
        print(f'  [WARN] Raw proposal file not found, skipping: {json_path}', flush=True)
        return {}
    data = json.loads(json_path.read_text(encoding='utf-8'))
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in data:
        out[(str(rec['case_id']), int(rec['n_views']))] = rec
    return out


def _proposals_from_graspgenx_dump(rec: dict[str, Any]) -> list[GraspCandidateProposal]:
    out: list[GraspCandidateProposal] = []
    for p in rec.get('proposals', []):
        out.append(GraspCandidateProposal(
            candidate_id=str(p['candidate_id']),
            source_method='graspgenx_moe',
            grasp_center=tuple(float(v) for v in p['ggx_flange_origin_w']),
            approach_dir=tuple(float(v) for v in p['ggx_approach_dir_w']),
            closing_dir=tuple(float(v) for v in p['ggx_closing_dir_w']),
            predicted_width_m=float(p['predicted_width_m']),
            raw_quality_score=float(p['raw_score']),
            gripper_convention='graspgenx_xarm_parallel',
            frame_id='world',
            units='m',
            grasp_depth_m=0.142,
            tcp_offset_z_m=0.142,
            metadata=dict(
                source_subbranch=str(p.get('source_subbranch', 'unknown')),
                raw_rank=int(p.get('raw_rank', 0)),
                online_cavity_target_points=int(p.get('online_cavity_target_points', 0)),
            ),
        ))
    return out


def _proposals_from_edgegrasp_dump(rec: dict[str, Any], method_name: str) -> list[GraspCandidateProposal]:
    out: list[GraspCandidateProposal] = []
    for p in rec.get('proposals', []):
        out.append(GraspCandidateProposal(
            candidate_id=str(p['candidate_id']),
            source_method=method_name,
            grasp_center=tuple(float(v) for v in p['edge_pose_origin_w']),
            approach_dir=tuple(float(v) for v in p['edge_approach_dir_w']),
            closing_dir=tuple(float(v) for v in p['edge_closing_dir_w']),
            predicted_width_m=float(p['predicted_width_m']),
            raw_quality_score=float(p['raw_score']),
            gripper_convention='edgegrasp_panda',
            frame_id='world',
            units='m',
            metadata=dict(
                source_subbranch=method_name,
                raw_rank=int(p.get('raw_rank', 0)),
                raw_logit=p.get('raw_logit'),
            ),
        ))
    return out


def _build_vgn_proposals_for_case(
    vgn_gen,
    case,
    nv: int,
    obs_no_est,
    *,
    infer_fc_fn,
) -> tuple[list[GraspCandidateProposal], list[GraspCandidateProposal]]:
    """在同一观测帧上实时重放 VGN 原仓 (th=0.50, w<=80mm) 与前向锥适配候选（纯在线零真值）。"""
    views_sub = case.views[:nv]
    # 1) 原仓 VGN (cal50 覆盖 official th=0.90/w<=70mm，用 metadata 标注 vgn_official_pass)
    vgn_res = vgn_gen.infer_from_saved_views(
        views_sub, obs_no_est,
        qual_threshold=0.50,
        max_width_m=0.080,
    )
    props_orig: list[GraspCandidateProposal] = []
    for rk, p in enumerate(vgn_res.target_proposals_world, 1):
        md = dict(p.metadata)
        sc = float(p.raw_quality_score or 0.0)
        w_mm = float(p.predicted_width_m) * 1000.0
        md['raw_rank'] = rk
        md['vgn_official_pass'] = bool(sc >= 0.90 and w_mm <= 70.0)
        md['source_subbranch'] = 'vgn_official_sub' if md['vgn_official_pass'] else 'vgn_cal50_only'
        props_orig.append(replace(p, source_method='vgn_orig_cal50', metadata=md))

    # 2) 前向锥适配 VGN
    min_pitch = 30.0 if 'table' in case.scene_name else 35.0
    fc_res = infer_fc_fn(
        vgn_gen, views_sub, obs_no_est,
        base_yaw_rad=float(case.base_pose_w[2]),
        qual_threshold=0.50,
        max_width_m=0.080,
        min_pitch_deg=min_pitch,
        max_abs_az_deg=70.0,
    )
    props_fc: list[GraspCandidateProposal] = []
    for rk, p in enumerate(fc_res['target_proposals'], 1):
        md = dict(p.metadata)
        md['raw_rank'] = rk
        md['source_subbranch'] = 'vgn_front_cone'
        props_fc.append(replace(p, source_method='vgn_front_cone', metadata=md))
    return props_orig, props_fc


def _classify_stage3_failure(plan) -> tuple[str, str, str]:
    """返回 (eval_status, failure_stage, reject_reason)。"""
    if plan.valid:
        return 'planned_ok', 'PASS', ''
    if plan.q_grasp is None:
        return 'base_ik_unreachable', 'L2_ik', str(plan.reason or 'ik_failed')
    if plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
        return 'base_path_blocked', 'L3_transit_pregrasp', str(plan.pregrasp_validation.reason or 'pregrasp_blocked')
    rsn = str((plan.approach_validation.reason if plan.approach_validation and not plan.approach_validation.valid else plan.reason) or '')
    if 'held_object_unchecked' in rsn:
        st = 'L4_held_object_unchecked'
    elif 'closing_sweep' in rsn:
        st = 'L4_closing_neighbor_pinch'
    elif 'micro_lift' in rsn:
        st = 'L4_micro_lift'
    elif 'extract' in rsn:
        st = 'L4_shelf_extract'
    elif 'lift' in rsn:
        st = 'L4_post_lift'
    elif 'approach' in rsn:
        st = 'L4_approach'
    else:
        st = 'L4_path_blocked'
    return 'base_path_blocked', st, rsn


def _ingest_method_proposals(
    store: GraspCandidateStore,
    *,
    method_name: str,
    method_version: str,
    method_params: dict[str, Any],
    proposals: list[GraspCandidateProposal],
    case,
    nv: int,
    env: UnifiedLocalEnvironment,
    obs,
    adapter: GripperFrameAdapter,
    planner: GraspPlanner6D,
    online_val,
    k_budget: int,
    t_spec,
    t_geom,
    gt_pos: np.ndarray,
    gt_quat: np.ndarray,
    T_gt: np.ndarray,
    neigh_v2,
    neigh_diag,
    static_boxes_v2,
    static_boxes_diag,
    max_diag_per_method: int = 24,
    is_offline_probe: bool = False,
) -> dict[str, int]:
    """将单个方法在该场景下的全部候选无损写入 store，并严格分离本体与当前站位评估。"""
    bp_key = make_base_pose_key(case.base_pose_w)
    views_used = [v.view_name for v in case.views[:nv]]
    tf = TaskFrame.identity()

    # 持物代理（与 evaluate_proposals_four_stages 严格一致）
    if obs.est_geometry is not None and obs.est_geometry.valid:
        held_spec = obs.est_geometry.to_estimated_spec('estimated_target')
        held_T = obs.est_geometry.world_pose_matrix()
        held_src = 'est_geometry'
    else:
        held_spec, held_T, pc_meta = build_online_held_proxy_from_points(
            obs.target_points_w, floor_z_m=obs.floor_z_m,
        )
        held_src = str(pc_meta.get('source', 'none_unchecked'))

    # Step 1: 适配 + 碰撞审计（确定每个候选的 intrinsic 状态）
    stage2_feasible: list[tuple[float, int, Any, tuple[bool, ...], dict[str, Any], str]] = []
    intrinsic_entries: list[tuple[int, GraspCandidateProposal, Any, str, list[str], tuple[bool, ...], dict[str, Any]]] = []

    for idx, prop in enumerate(proposals, 1):
        ad = adapter.adapt(prop, obs, planner=planner)
        allowed_flips = tuple(prop.metadata.get('allowed_flips', (False, True)))
        col_audit: dict[str, Any] = {}
        rej: list[str] = []
        istatus = 'feasible'
        if not ad.adapted_ok or ad.grasp is None:
            istatus = 'intrinsic_geom_infeasible'
            rej.append(f'adapt:{ad.reject_reason}')
        elif not ad.l1_ok:
            istatus = 'intrinsic_geom_infeasible'
            rej.append(f'L1:{ad.l1_reason}')
        else:
            col_audit = check_adapted_grasp_online_collisions(ad.grasp, obs, allowed_flips=allowed_flips)
            if not col_audit['ok']:
                istatus = 'intrinsic_geom_infeasible'
                rej.append(str(col_audit['reject_reason']))
            else:
                allowed_flips = tuple(col_audit['allowed_flips'])

        uid = f'{case.case_id}__{nv}v__{method_name}__{prop.candidate_id}'
        intrinsic_entries.append((idx, prop, ad, istatus, rej, allowed_flips, col_audit))
        if istatus == 'feasible':
            rscore = float(prop.raw_quality_score) if prop.raw_quality_score is not None else 0.0
            stage2_feasible.append((rscore, idx, ad, allowed_flips, col_audit, uid))

    # 按方法原生分降序选取 Top-K 送入当前站位规划（绝不删除其余候选！）
    stage2_feasible.sort(key=lambda x: (-x[0], x[1]))
    plan_uids = {x[5] for x in stage2_feasible[:max(0, int(k_budget))]}
    diag_uids = {x[5] for x in stage2_feasible[:max(int(k_budget), int(max_diag_per_method))]}

    # 规划结果缓存
    plan_results: dict[str, tuple[Any, float]] = {}
    for _, _, ad, allowed_flips, _, uid in stage2_feasible[:max(0, int(k_budget))]:
        t0 = time.perf_counter()
        plan = planner.plan(
            case.q_start_canon, ad.grasp, case.base_pose_w,
            validator=online_val,
            scene_body_poses={},
            target_prim_prefix='',
            target_object_spec=held_spec,
            target_world_pose=held_T,
            early_exit=True,
            allowed_flips=allowed_flips,
            held_object_proxy_source=held_src,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        plan_results[uid] = (plan, round((time.perf_counter() - t0) * 1000.0, 2))

    # 额外为前 4 个 intrinsic_geom_infeasible 候选计算诊断，供 3D 可视化查看典型碰撞拒绝细节
    n_rej_diag = 0
    counts = dict(total=0, feasible=0, planned_ok=0, ik_unreach=0, path_blocked=0, unplanned=0, geom_infeas=0, obs_unc=0)

    for idx, prop, ad, istatus, rej, allowed_flips, col_audit in intrinsic_entries:
        uid = f'{case.case_id}__{nv}v__{method_name}__{prop.candidate_id}'
        # 即使 adapted_ok=False 也构造占位 GraspPose6D 保留原始几何位姿，绝不丢弃
        grasp_for_rec = ad.grasp
        if grasp_for_rec is None:
            app_v = np.asarray(prop.approach_dir, dtype=np.float64)
            app_v /= max(float(np.linalg.norm(app_v)), 1e-9)
            cls_v = np.asarray(prop.closing_dir, dtype=np.float64)
            cls_v = cls_v - float(np.dot(cls_v, app_v)) * app_v
            if float(np.linalg.norm(cls_v)) < 1e-6:
                cls_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            else:
                cls_v /= float(np.linalg.norm(cls_v))
            grasp_for_rec = GraspPose6D(
                grasp_center_w=tuple(float(v) for v in prop.grasp_center),
                approach_dir_w=tuple(float(v) for v in app_v),
                closing_axis_w=tuple(float(v) for v in cls_v),
                grasp_width_m=max(0.005, float(prop.predicted_width_m)),
                label=f'{method_name}:{prop.candidate_id}',
            )

        plan_pair = plan_results.get(uid)
        flipped_for_diag = bool(plan_pair[0].flipped_180) if (plan_pair is not None and plan_pair[0].valid) else bool(allowed_flips[0] if allowed_flips else False)

        need_diag = (uid in diag_uids) or (istatus != 'feasible' and n_rej_diag < 4)
        od: dict[str, Any] = {}
        gd: dict[str, Any] = {}
        v2_summary: dict[str, Any] = {}
        if need_diag and ad.grasp is not None:
            if istatus != 'feasible':
                n_rej_diag += 1
            od = compute_online_grasp_diagnostics(ad.grasp, env, flipped_180=flipped_for_diag)
            gd = compute_offline_gt_grasp_diagnostics(
                ad.grasp, gt_target_geom=t_geom, T_world_gt_target=T_gt,
                floor_z_m=case.floor_z_m, gt_neighbor_geoms_and_poses=neigh_diag,
                static_box_specs=static_boxes_diag, flipped_180=flipped_for_diag,
            )
            v2r = evaluate_candidate_compound_geom(
                ad.grasp, target_spec=t_spec,
                target_pos_w=gt_pos,
                target_quat_wxyz=gt_quat,
                neighbor_specs_and_poses=neigh_v2, static_box_specs=static_boxes_v2,
                flipped_180=flipped_for_diag,
            )
            v2_summary = dict(
                offline_v2_ok=bool(v2r.geom_eval_v2_ok),
                offline_v2_reasons=list(v2r.geom_eval_v2_reasons),
                offline_v2_f_target_mm=v2r.finger_vs_target_approach_clearance_mm,
                offline_v2_p_target_mm=v2r.palm_vs_target_clearance_mm,
            )
            # 若在线夹腔内既无观测点云又被高未知空间覆盖，显式区分 obs_uncertain
            if (
                istatus == 'feasible'
                and int(od.get('cavity_target_points', 0)) < 4
                and float(od.get('cavity_unknown_ratio', 0.0) or 0.0) >= 0.40
            ):
                istatus = 'obs_uncertain'
                rej.append('obs:cavity_sparse_and_unknown_ge_0.40')

        rec = GraspCandidateIntrinsicRecord.from_grasp_pose(
            candidate_id=uid,
            method=method_name,
            method_version=method_version,
            method_params=method_params,
            source_subbranch=str(prop.metadata.get('source_subbranch', method_name)),
            case_id=case.case_id,
            scene_name=case.scene_name,
            n_views_used=nv,
            views_used=views_used,
            obs_base_pose_w=list(case.base_pose_w),
            grasp=grasp_for_rec,
            raw_score=prop.raw_quality_score,
            raw_rank=int(prop.metadata.get('raw_rank', idx)),
            grasp_depth_m=prop.grasp_depth_m,
            gripper_convention=prop.gripper_convention,
            allowed_flips=allowed_flips,
            intrinsic_status=istatus,
            intrinsic_reject_reasons=rej,
            is_offline_probe=is_offline_probe,
            task_frame=tf,
            online_diagnostics=od,
            offline_gt_diagnostics={**gd, **v2_summary} if gd else v2_summary,
            extra_metadata=dict(
                orig_candidate_id=prop.candidate_id,
                vgn_official_pass=prop.metadata.get('vgn_official_pass'),
                palm_gap_mm=col_audit.get('palm_gap_mm'),
            ),
        )
        store.add_candidate(rec)

        counts['total'] += 1
        if istatus == 'intrinsic_geom_infeasible':
            counts['geom_infeas'] += 1
            ev_rec = BasePoseEvaluationRecord(
                candidate_id=uid, base_pose_key=bp_key, base_pose_w=list(case.base_pose_w),
                planner_name='self_GraspPlanner6D', eval_status='intrinsic_geom_infeasible',
                failure_stage='Stage2_intrinsic', reject_reason='; '.join(rej),
            )
        elif istatus == 'obs_uncertain':
            counts['obs_unc'] += 1
            ev_rec = BasePoseEvaluationRecord(
                candidate_id=uid, base_pose_key=bp_key, base_pose_w=list(case.base_pose_w),
                planner_name='self_GraspPlanner6D', eval_status='obs_uncertain',
                failure_stage='Stage2_obs_uncertain', reject_reason='; '.join(rej),
            )
        else:
            counts['feasible'] += 1
            if plan_pair is not None:
                plan, p_ms = plan_pair
                ev_st, fst, frsn = _classify_stage3_failure(plan)
                if ev_st == 'planned_ok':
                    counts['planned_ok'] += 1
                elif ev_st == 'base_ik_unreachable':
                    counts['ik_unreach'] += 1
                else:
                    counts['path_blocked'] += 1
                ev_rec = BasePoseEvaluationRecord(
                    candidate_id=uid, base_pose_key=bp_key, base_pose_w=list(case.base_pose_w),
                    planner_name='self_GraspPlanner6D', eval_status=ev_st,
                    failure_stage=fst, reject_reason=frsn,
                    q_start=[round(float(x), 5) for x in case.q_start_canon],
                    ik_feasible=bool(plan.q_grasp is not None),
                    flipped_180=bool(plan.flipped_180) if plan.q_grasp is not None else None,
                    min_joint_margin_deg=(round(float(plan.min_joint_margin_deg), 2) if plan.valid else None),
                    pregrasp_clearance_m=(
                        round(float(plan.pregrasp_validation.min_external_clearance_m), 4)
                        if (plan.pregrasp_validation is not None and plan.pregrasp_validation.min_external_clearance_m is not None) else None
                    ),
                    approach_clearance_m=(
                        round(float(plan.approach_validation.min_external_clearance_m), 4)
                        if (plan.approach_validation is not None and plan.approach_validation.min_external_clearance_m is not None) else None
                    ),
                    held_object_checked=bool(plan.held_object_checked),
                    held_object_proxy_source=str(plan.held_object_proxy_source),
                    plan_time_ms=p_ms,
                )
            else:
                counts['unplanned'] += 1
                ev_rec = BasePoseEvaluationRecord(
                    candidate_id=uid, base_pose_key=bp_key, base_pose_w=list(case.base_pose_w),
                    planner_name='self_GraspPlanner6D', eval_status='unplanned',
                    failure_stage='unplanned', reject_reason='beyond_top_k_budget_preserved_for_multibase',
                )
        store.add_evaluation(ev_rec)

    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1')
    ap.add_argument('--store-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/candidate_store')
    ap.add_argument('--viz-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/visualizations')
    ap.add_argument('--views', type=int, nargs='+', default=[2, 1])
    ap.add_argument('--k-budget', type=int, default=16)
    args = ap.parse_args()

    t_all = time.perf_counter()

    # 预加载已归档的 GraspGen-X 与 EdgeGraspNet 原始候选
    ggx_idx = _load_raw_proposals_index(ROOT / 'generated/experiments/exp06_batch3/graspgenx/graspgenx_moe_raw_proposals.json')
    vn_idx = _load_raw_proposals_index(ROOT / 'generated/experiments/exp06_batch3/edgegrasp/vn_edgegrasp_raw_proposals.json')
    std_idx = _load_raw_proposals_index(ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json')

    # 可选加载 VGN（纯 CPU 即可毫秒级重放，无需抢占 GPU）
    vgn_gen = None
    infer_fc_fn = None
    try:
        from mobile_manipulator.perception.vgn_grasp_generator import VGNPretrainedGraspGenerator
        from launch.experiments.exp05_vgn.test_vgn_front_hemi_adaptation import infer_vgn_front_cone_adapted
        vgn_gen = VGNPretrainedGraspGenerator(device='cpu')
        infer_fc_fn = infer_vgn_front_cone_adapted
        print('[Task 3D] Loaded VGNPretrainedGraspGenerator on CPU cleanly.', flush=True)
    except Exception as exc:
        print(f'[WARN] Could not initialize VGN on CPU ({exc}); VGN will be omitted from live rebuild.', flush=True)

    store = GraspCandidateStore()
    adapter = GripperFrameAdapter()
    case_dirs = sorted([d for d in args.replay_dir.iterdir() if d.is_dir() and (d / 'online_meta.json').exists()])

    viz_targets = {
        'C02_shelf_simple_box',
        'C04_shelf_pudding_long_x',
        'C06_shelf_mug_handle_side',
        'C08_shelf_mug_handle_back',
        'C10_shelf_pudding_corridor_neighbor',
    }
    exported_htmls: list[dict[str, str]] = []

    for nv in args.views:
        print(f'\n=== [Task 3D] Building unified store for n_views={nv} ===', flush=True)
        for cdir in case_dirs:
            case = load_online_observation_case(cdir)
            gt = load_offline_gt_case(cdir)
            env = UnifiedLocalEnvironment.from_replay_case(case, n_views=nv)
            obs_with_est = env.build_grasp_observation(
                target_resolution_m=None, obstacle_resolution_m=0.005,
                max_target_points=None, max_obstacle_points=8000,
                include_est_geometry=True,
            )
            obs_no_est = replace(obs_with_est, est_geometry=None)
            online_val, _, _ = env.build_online_validator(carve_free_space=True)
            planner = GraspPlanner6D(table_height_m=case.floor_z_m)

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

            common_kw = dict(
                case=case, nv=nv, env=env, adapter=adapter, planner=planner,
                online_val=online_val, k_budget=args.k_budget,
                t_spec=t_spec, t_geom=t_geom, gt_pos=gt.gt_target_pos, gt_quat=gt.gt_target_quat, T_gt=T_gt,
                neigh_v2=neigh_v2, neigh_diag=neigh_diag,
                static_boxes_v2=static_boxes_v2, static_boxes_diag=static_boxes_diag,
            )

            # 1) Analytical A & C
            for m_nm in ('centered_analytical', 'offcenter_analytical'):
                gen_ac = make_grasp_generator(m_nm)
                props_ac = gen_ac.generate(obs_with_est)
                _ingest_method_proposals(
                    store, method_name=m_nm, method_version='platform_v1',
                    method_params=dict(rm4d_prefilter=False, k_budget=args.k_budget),
                    proposals=props_ac, obs=obs_with_est, **common_kw,
                )

            # 2) VGN Original & Front-Cone
            if vgn_gen is not None and infer_fc_fn is not None:
                p_vgn_orig, p_vgn_fc = _build_vgn_proposals_for_case(
                    vgn_gen, case, nv, obs_no_est, infer_fc_fn=infer_fc_fn,
                )
                _ingest_method_proposals(
                    store, method_name='vgn_orig_cal50', method_version='vgn_d7af062_vgn_conv',
                    method_params=dict(qual_threshold=0.50, max_width_m=0.080),
                    proposals=p_vgn_orig, obs=obs_no_est, **common_kw,
                )
                _ingest_method_proposals(
                    store, method_name='vgn_front_cone', method_version='vgn_d7af062_front_cone',
                    method_params=dict(qual_threshold=0.50, max_width_m=0.080, max_abs_az_deg=70.0),
                    proposals=p_vgn_fc, obs=obs_no_est, **common_kw,
                )

            # 3) GraspGen-X MoE (diff + obb subbranches preserved!)
            ggx_rec = ggx_idx.get((case.case_id, nv))
            if ggx_rec is not None:
                props_ggx = _proposals_from_graspgenx_dump(ggx_rec)
                _ingest_method_proposals(
                    store, method_name='graspgenx_moe', method_version=str(ggx_rec.get('version', 'graspgenx_1.0')),
                    method_params=dict(mode='graspmoe', gripper='xarm_parallel_frozen', num_grasps=200),
                    proposals=props_ggx, obs=obs_no_est, **common_kw,
                )

            # 4) VN-EdgeGraspNet & EdgeGraspNet-std
            for idx_map, m_nm in ((vn_idx, 'vn_edgegrasp'), (std_idx, 'edgegrasp_std')):
                erec = idx_map.get((case.case_id, nv))
                if erec is not None:
                    props_e = _proposals_from_edgegrasp_dump(erec, m_nm)
                    _ingest_method_proposals(
                        store, method_name=m_nm, method_version=str(erec.get('version', 'edgegrasp_4a38e4a')),
                        method_params=dict(voxel_size_m=0.0045, sample_number=32, max_edges=1500),
                        proposals=props_e, obs=obs_no_est, **common_kw,
                    )

            # 5) 严格隔离的离线存在性探针（仅 025_mug 场景 C05–C08，is_offline_probe=True）
            if gt.target_object == 'ycb_025_mug' and nv == 2:
                yaw_deg = MUG_YAW_HANDLE_SIDE_POS_Y_DEG if 'handle_side' in case.case_id else MUG_YAW_HANDLE_BACK_POS_X_DEG
                probes = build_mug_manual_existence_probes(gt.gt_target_pos, yaw_deg, include_hole_counterexample=False)
                probe_props = []
                for pi, pr in enumerate(probes, 1):
                    g = pr['grasp']
                    probe_props.append(GraspCandidateProposal(
                        candidate_id=str(pr['probe_id']),
                        source_method='offline_mug_rim_probe',
                        grasp_center=g.grasp_center_w,
                        approach_dir=g.approach_dir_w,
                        closing_dir=g.closing_axis_w,
                        predicted_width_m=g.grasp_width_m,
                        raw_quality_score=1.0,
                        gripper_convention='xarm_parallel_internal',
                        frame_id='world',
                        units='m',
                        pregrasp_opening_m=g.resolved_pregrasp_opening_m(),
                        tcp_offset_z_m=g.tcp_offset_z_m,
                        extract_clear_x_m=g.extract_clear_x_m,
                        metadata=dict(source_subbranch='manual_existence_probe', raw_rank=pi),
                    ))
                _ingest_method_proposals(
                    store, method_name='offline_mug_rim_probe', method_version='batch1_existence_probe',
                    method_params=dict(offline_gt_only=True),
                    proposals=probe_props, obs=obs_no_est, is_offline_probe=True, **common_kw,
                )

            # 导出 5 个代表性场景（2v）的独立三维交互式 HTML 可视化
            if nv == 2 and case.case_id in viz_targets:
                cands_case = [
                    rec for rec in store.candidates.values()
                    if rec.case_id == case.case_id and rec.n_views_used == 2
                ]
                # 为防止单个 HTML 过大卡顿浏览器，对每个方法保留全部 planned/evaluated 候选 + Top-32 未规划高分候选 + 代表碰撞拒绝候选
                by_m: dict[str, list[GraspCandidateIntrinsicRecord]] = {}
                for rec in cands_case:
                    by_m.setdefault(rec.method, []).append(rec)
                viz_cands: list[GraspCandidateIntrinsicRecord] = []
                for m_nm, recs in by_m.items():
                    picked_ids = set()
                    # 先保留所有带诊断或已规划/可行/探针的候选
                    for r in sorted(recs, key=lambda x: (x.raw_rank, -(x.raw_score or 0.0))):
                        evs = store.get_evaluations_for_candidate(r.candidate_id)
                        st = evs[0].eval_status if evs else r.intrinsic_status
                        if st in ('planned_ok', 'physx_pass', 'physx_fail', 'base_ik_unreachable', 'base_path_blocked') or r.is_offline_probe:
                            viz_cands.append(r)
                            picked_ids.add(r.candidate_id)
                    # 再补充未规划/不可行的高分样本用于界面筛选演示（每方法最多补 20 个）
                    extra = 0
                    for r in sorted(recs, key=lambda x: (-(x.raw_score or 0.0), x.raw_rank)):
                        if r.candidate_id in picked_ids:
                            continue
                        if extra >= 20:
                            break
                        viz_cands.append(r)
                        picked_ids.add(r.candidate_id)
                        extra += 1
                viz_cids = {r.candidate_id for r in viz_cands}
                viz_evals = [ev for ev in store.evaluations.values() if ev.candidate_id in viz_cids]

                payload = build_scene_viewer_payload(
                    env, viz_cands, viz_evals,
                    title=f'Batch 3 3D Grasp Diagnostics — {case.case_id} (2v)',
                    case_meta=dict(
                        case_id=case.case_id,
                        scene_name=case.scene_name,
                        target_class=case.target_class,
                        n_views=2,
                        total_store_candidates_in_case=len(cands_case),
                        displayed_candidates=len(viz_cands),
                    ),
                )
                out_html = args.viz_dir / f'{case.case_id}_2v_viewer.html'
                write_interactive_grasp_viewer_html(out_html, payload, bundle_local_js=True)
                exported_htmls.append(dict(case_id=case.case_id, file=out_html.name, n_displayed=len(viz_cands), n_total=len(cands_case)))
                print(f'  [3D HTML] Exported {out_html.name} ({len(viz_cands)}/{len(cands_case)} cands)', flush=True)

            print(f'  [{nv}v] {case.case_id:35s} ingested cleanly (store total={len(store.candidates)})', flush=True)

    # 保存统一候选库
    store.save(args.store_dir)
    summary_by_m = store.summary_by_method(exclude_offline_probes=False)
    summary_out = dict(
        wall_s=round(time.perf_counter() - t_all, 2),
        total_candidates=len(store.candidates),
        total_evaluations=len(store.evaluations),
        summary_by_method=summary_by_m,
        exported_html_viewers=exported_htmls,
    )
    (args.store_dir / 'store_build_summary.json').write_text(
        json.dumps(summary_out, indent=2, ensure_ascii=False), encoding='utf-8',
    )

    # 生成可视化总览索引页
    idx_items = '\n'.join(
        f'<li><a href="{h["file"]}">{h["case_id"]} (2v)</a> — 展示 {h["n_displayed"]} / 总库 {h["n_total"]} 候选</li>'
        for h in exported_htmls
    )
    (args.viz_dir / 'index.html').write_text(
        f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>Batch 3 三维交互抓取可视化索引</title>
<style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;max-width:860px;margin:40px auto;padding:0 20px;line-height:1.7}}
a{{color:#38bdf8;text-decoration:none}}a:hover{{text-decoration:underline}}code{{background:#1e293b;padding:2px 6px;border-radius:4px}}</style></head>
<body><h1>Batch 3 · 独立三维交互抓取可视化工具（零 Isaac Sim 依赖）</h1>
<p>全部 HTML 共享本地 <code>plotly.min.js</code>，可直接离线用任意浏览器打开。支持 3D 旋转/缩放、图层切换（高分辨率目标点云、动态障碍点云、货架/桌面静态结构、多视角相机视锥、机器人底盘与臂基、已知/未知/占用体素、全量候选、单个真实冻结夹爪模型与接触点/法向量）以及按方法、评分、方向与失败阶段筛选。</p>
<ul>{idx_items}</ul></body></html>""",
        encoding='utf-8',
    )
    print(f'\n[Task 3D] Done in {summary_out["wall_s"]}s | cands={len(store.candidates)} evals={len(store.evaluations)} -> {args.store_dir}', flush=True)


if __name__ == '__main__':
    main()
