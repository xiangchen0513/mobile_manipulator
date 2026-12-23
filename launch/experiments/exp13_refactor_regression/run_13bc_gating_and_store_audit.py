"""exp13 勘误与补强 · 任务 13B/C：抓姿前筛 9 阶段逐候选明细、失败归因复核与候选库身份隔离审计。

核心目标：
1. 复现并完整拆解 C06 多站位 ctr_0001 反例：区分原始抓姿生成、夹爪适配、L1 几何、在线夹爪/目标/邻物前筛、
   IK 可行、完整规划通过、独立 15 轴 OBB 审计、可提交物理执行与实际物理执行 9 个阶段，严禁把指定索引强送规划器的
   `valid=True` 计入常规可提交统计；
2. 保持原生成器、预算、起点与 80 mm 夹宽上限不变，对 C02/C08/C10 双视回放与 C06/C10 四站位 1–4 视前缀输出
   逐候选明细表，并由明细独立复算汇总表（同时与 `evaluate_proposals_four_stages` 输出逐项核对一致）；
3. 将 C06 ctr_0001 固定四视融合几何、仅变站位并分别固定 `(False, True)` / `(False,)` / `(True,)` 的后端诊断
   单列于独立诊断表，不混入常规送规统计，不调阈值找正例，不宣称底盘收益；
4. 验证 `GraspCandidateStore` 身份不可变与标签防串用（探针/普通、预开口、允许翻转、观测来源、保存重载后
   `physx_pass` 隔离），并只读复核 `exp06_batch3/candidate_store` 历史库兼容性。
"""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.grasping.candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
    GraspCandidateStore,
    make_base_pose_key,
    make_global_candidate_id,
)
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.modules.pipeline import run_configured_pipeline
from mobile_manipulator.perception.online_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.perception.task_frame import TaskFrame
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.grasp_planners import (
    classify_self_plan_failure_stage,
    create_grasp_planner,
)

OBS_V1_ROOT = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
MB_V1_ROOT = ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'
EXP06_CANDIDATE_STORE = ROOT / 'generated/experiments/exp06_batch3/candidate_store'
FIXED_PLAN_FIXTURE = ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json'


def _round_vec(v: Any, digits: int = 5) -> list[float] | None:
    if v is None:
        return None
    return [round(float(x), digits) for x in v]


def _val_ok(v: Any) -> bool | None:
    if v is None:
        return None
    return bool(v.valid)


def _resolve_held_proxy(obs) -> tuple[Any, np.ndarray | None, str]:
    if obs.est_geometry is not None and obs.est_geometry.valid:
        return (
            obs.est_geometry.to_estimated_spec('estimated_target'),
            obs.est_geometry.world_pose_matrix(),
            'est_geometry',
        )
    spec, T_w, meta = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=obs.floor_z_m)
    if spec is not None and T_w is not None:
        return spec, T_w, str(meta['source'])
    return None, None, str(meta.get('reason', 'none_unchecked'))


def recompute_summary_from_details(detail_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """仅从逐候选明细行独立复算 9 阶段统计表与失败归因计数。"""
    s1 = sum(1 for r in detail_rows if r['stage1_raw_generated'])
    s2_adapt = sum(1 for r in detail_rows if r['stage2_adapted_ok'])
    s2_l1 = sum(1 for r in detail_rows if r['stage2_l1_ok'])
    s2_col = sum(1 for r in detail_rows if r['stage2_online_col_ok'])
    s2_pre = sum(1 for r in detail_rows if r['stage2_prefilter_pass'])
    s3_ent = sum(1 for r in detail_rows if r['stage3_entered_plan'])
    s3_ik = sum(1 for r in detail_rows if r['stage3_ik_feasible'] is True)
    s3_plan = sum(1 for r in detail_rows if r['stage3_plan_valid'] is True)
    s3_obb = sum(
        1 for r in detail_rows
        if isinstance(r['stage3_obb_audit'], dict) and r['stage3_obb_audit']['all_four_valid'] is True
    )
    eligible = sum(1 for r in detail_rows if r['eligible_for_physical_submission'] is True)
    phys_exec = sum(1 for r in detail_rows if r['physical_executed'] is True)
    phys_pass = sum(1 for r in detail_rows if r['physical_success'] is True)

    stage2_rej = Counter(
        r['prefilter_reject_reason']
        for r in detail_rows
        if not r['stage2_prefilter_pass'] and r['prefilter_reject_reason']
    )
    stage3_fail = Counter(
        r['stage3_failure_stage']
        for r in detail_rows
        if r['stage3_entered_plan'] and r['stage3_plan_valid'] is False and r['stage3_failure_stage']
    )
    eligible_ids = [r['candidate_id'] for r in detail_rows if r['eligible_for_physical_submission'] is True]

    return {
        'n_stage1_raw_generated': s1,
        'n_stage2_adapted_ok': s2_adapt,
        'n_stage2_l1_pass': s2_l1,
        'n_stage2_online_col_pass': s2_col,
        'n_stage2_prefilter_pass': s2_pre,
        'n_stage3_entered_plan': s3_ent,
        'n_stage3_ik_feasible': s3_ik,
        'n_stage3_plan_valid': s3_plan,
        'n_stage3_independent_obb_audit_pass': s3_obb,
        'n_eligible_for_physical_submission': eligible,
        'n_physical_executed': phys_exec,
        'n_physical_success': phys_pass,
        'stage2_reject_reasons': dict(sorted(stage2_rej.items())),
        'stage3_failure_stages': dict(sorted(stage3_fail.items())),
        'eligible_candidate_ids': eligible_ids,
        'top_eligible_candidate_id': (eligible_ids[0] if eligible_ids else None),
    }


def _audit_regular_case(
    *,
    run_label: str,
    control_role: str,
    obs_source: str,
    case_id: str,
    n_views: int,
    views_used: list[str],
    obs,
    online_validator,
    q_start_canon: np.ndarray,
    method_id: str,
    gen_params: dict[str, Any],
    k_plan_budget: int,
) -> dict[str, Any]:
    """按原始生成器、预算、夹宽上限与常规四阶段流程输出逐候选明细，并与 evaluate_proposals_four_stages 交叉复核。"""
    gen = create_grasp_generator(method_id, **gen_params)
    proposals = gen.generate(obs)
    adapter = GripperFrameAdapter()
    planner_ad = create_grasp_planner('self_grasp_planner_6d', table_height_m=float(obs.floor_z_m))
    planner = planner_ad.planner

    # Reference call to official evaluate_proposals_four_stages (zero change to algorithm!)
    ev_ref = evaluate_proposals_four_stages(
        proposals,
        obs,
        adapter=adapter,
        planner=planner,
        validator=online_validator,
        q_plan_start=q_start_canon,
        k_plan_budget=k_plan_budget,
        rm4d=None,
        rm4d_min_threshold=None,
        use_method_raw_score_order=True,
        enable_online_gripper_target_check=True,
        require_held_object_check=True,
        check_closing_sweep=True,
    )

    # Mirror exact per-candidate pipeline to record EVERY candidate's 9-stage trace
    target_spec, target_T, held_src = _resolve_held_proxy(obs)
    prefilter_pass_items: list[tuple[float, int, Any, tuple[bool, ...], dict[str, Any]]] = []
    rows_by_idx: list[dict[str, Any]] = []

    for raw_idx, prop in enumerate(proposals):
        ad = adapter.adapt(prop, obs, planner=planner)
        prop_flips = tuple(bool(x) for x in prop.metadata.get('allowed_flips', (False, True)))

        # Always compute online collision diagnostics whenever adapted_ok is True (even if L1 failed!)
        # so failure attribution reveals BOTH L1 over-width AND finger/obstacle conflicts transparently.
        col_diag: dict[str, Any] | None = None
        if ad.adapted_ok and ad.grasp is not None:
            col_diag = check_adapted_grasp_online_collisions(ad.grasp, obs, allowed_flips=prop_flips)

        if not ad.adapted_ok:
            pre_pass = False
            pre_rej = str(ad.reject_reason)
            eff_flips: tuple[bool, ...] = ()
        elif not ad.l1_ok:
            pre_pass = False
            rk = str(ad.l1_reason).split('(')[0]
            pre_rej = f'L1:{rk}'
            eff_flips = tuple(col_diag['allowed_flips']) if col_diag is not None else ()
        elif col_diag is None or not col_diag['ok']:
            pre_pass = False
            pre_rej = str(col_diag['reject_reason']) if col_diag is not None else 'col:missing'
            eff_flips = ()
        else:
            pre_pass = True
            pre_rej = None
            eff_flips = tuple(col_diag['allowed_flips'])

        row: dict[str, Any] = {
            'run_label': run_label,
            'obs_source': obs_source,
            'case_id': case_id,
            'n_views': int(n_views),
            'views_used': list(views_used),
            'eval_base_pose_w': _round_vec(obs.base_pose_w, 6),
            'method': method_id,
            'candidate_id': str(prop.candidate_id),
            'raw_index': int(raw_idx),
            'raw_quality_score': (round(float(prop.raw_quality_score), 6) if prop.raw_quality_score is not None else None),
            'world_grasp_center_m': _round_vec(ad.world_grasp_center, 5),
            'world_approach_dir': _round_vec(ad.world_approach_dir, 5),
            'world_closing_dir': _round_vec(ad.world_closing_dir, 5),
            'grasp_width_mm': (round(float(ad.grasp.grasp_width_m) * 1000.0, 3) if ad.grasp is not None else round(float(prop.predicted_width_m) * 1000.0, 3)),
            'pregrasp_opening_mm': (round(float(ad.grasp.resolved_pregrasp_opening_m()) * 1000.0, 3) if ad.grasp is not None else None),
            'proposal_allowed_flips': list(prop_flips),
            'stage1_raw_generated': True,
            'stage2_adapted_ok': bool(ad.adapted_ok),
            'adapt_reject_reason': str(ad.reject_reason),
            'stage2_l1_ok': bool(ad.adapted_ok and ad.l1_ok),
            'l1_reason': str(ad.l1_reason),
            'stage2_online_col_ok': bool(col_diag is not None and col_diag['ok']),
            'online_col_reject_reason': (str(col_diag['reject_reason']) if col_diag is not None else None),
            'online_col_allowed_flips': (list(col_diag['allowed_flips']) if col_diag is not None else []),
            'palm_ok': (bool(col_diag['palm_ok']) if col_diag is not None else None),
            'palm_gap_mm': (col_diag['palm_gap_mm'] if col_diag is not None else None),
            'palm_target_hits': (int(col_diag['palm_target_hits']) if col_diag is not None else None),
            'finger_approach_ok': (bool(col_diag['finger_approach_ok']) if col_diag is not None else None),
            'finger_approach_target_hits': (int(col_diag['finger_approach_target_hits']) if col_diag is not None else None),
            'closing_obs_ok': (bool(col_diag['closing_obs_ok']) if col_diag is not None else None),
            'closing_obs_hits': (int(col_diag['closing_obs_hits']) if col_diag is not None else None),
            'expected_clamping_target_points': (int(col_diag['expected_clamping_target_points']) if col_diag is not None else None),
            'stage2_prefilter_pass': pre_pass,
            'prefilter_reject_reason': pre_rej,
            'pre_rank': None,
            'stage3_entered_plan': False,
            'stage3_ik_feasible': None,
            'stage3_plan_valid': None,
            'stage3_failure_stage': None,
            'stage3_plan_reason': None,
            'selected_flip_180': None,
            'tcp_pos_err_mm': None,
            'tcp_rot_err_deg': None,
            'stage3_obb_audit': None,
            'eligible_for_physical_submission': False,
            'physical_executed': None,
            'physical_success': None,
        }
        rows_by_idx.append(row)
        if pre_pass:
            rank_score = float(prop.raw_quality_score) if prop.raw_quality_score is not None else 0.0
            prefilter_pass_items.append((rank_score, raw_idx, ad, eff_flips, col_diag or {}))

    # Stable descending sort matching evaluate_proposals_four_stages
    prefilter_pass_items.sort(key=lambda x: -x[0])
    for rk, (_, ridx, ad, eff_flips, col_diag) in enumerate(prefilter_pass_items, 1):
        rows_by_idx[ridx]['pre_rank'] = int(rk)
        if rk > int(k_plan_budget):
            continue
        rows_by_idx[ridx]['stage3_entered_plan'] = True
        plan = planner.plan(
            q_start_canon,
            ad.grasp,
            obs.base_pose_w,
            validator=online_validator,
            scene_body_poses={},
            target_prim_prefix='',
            target_object_spec=target_spec,
            target_world_pose=target_T,
            early_exit=True,
            allowed_flips=eff_flips,
            held_object_proxy_source=held_src,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        fstage = classify_self_plan_failure_stage(plan)
        ik_ok = bool(plan.q_grasp is not None)
        pv = _val_ok(plan.pregrasp_validation)
        av = _val_ok(plan.approach_validation)
        cv = _val_ok(plan.closing_validation)
        ev_v = _val_ok(plan.extract_validation)
        all_four_ok = bool(
            plan.valid
            and (pv is not False)
            and (av is not False)
            and (cv is not False)
            and (ev_v is not False)
            and bool(plan.held_object_checked)
        )
        flip_ok = bool(plan.valid and (bool(plan.flipped_180) in eff_flips))
        rows_by_idx[ridx].update({
            'stage3_ik_feasible': ik_ok,
            'stage3_plan_valid': bool(plan.valid),
            'stage3_failure_stage': fstage,
            'stage3_plan_reason': str(plan.reason),
            'selected_flip_180': (bool(plan.flipped_180) if plan.q_grasp is not None else None),
            'tcp_pos_err_mm': (round(float(plan.tcp_pos_err_m) * 1000.0, 3) if plan.q_grasp is not None else None),
            'tcp_rot_err_deg': (round(float(plan.tcp_rot_err_deg), 3) if plan.q_grasp is not None else None),
            'stage3_obb_audit': {
                'pregrasp_valid': pv,
                'approach_valid': av,
                'closing_valid': cv,
                'extract_valid': ev_v,
                'held_object_checked': bool(plan.held_object_checked),
                'held_object_proxy_source': str(plan.held_object_proxy_source),
                'all_four_valid': all_four_ok,
            },
            'eligible_for_physical_submission': bool(
                rows_by_idx[ridx]['stage2_prefilter_pass']
                and plan.valid
                and all_four_ok
                and flip_ok
            ),
        })

    recomputed = recompute_summary_from_details(rows_by_idx)
    # Cross-check exact equality against official evaluate_proposals_four_stages!
    ref_match = (
        recomputed['n_stage1_raw_generated'] == int(ev_ref.n_stage1_raw_proposals)
        and recomputed['n_stage2_adapted_ok'] == int(ev_ref.n_stage2_adapted_ok)
        and recomputed['n_stage2_l1_pass'] == int(ev_ref.n_stage2_l1_pass)
        and recomputed['n_stage2_prefilter_pass'] == int(ev_ref.n_stage2_prefilter_pass)
        and recomputed['n_stage3_entered_plan'] == int(ev_ref.n_stage3_entered_plan)
        and recomputed['n_stage3_plan_valid'] == int(ev_ref.n_stage3_plan_feasible)
        and recomputed['stage2_reject_reasons'] == dict(sorted(ev_ref.stage2_reject_reasons.items()))
        and recomputed['stage3_failure_stages'] == dict(sorted(ev_ref.stage3_failure_stages.items()))
        and recomputed['eligible_candidate_ids'] == [it.adapted.proposal.candidate_id for it in ev_ref.planned_feasible]
    )
    assert ref_match, (
        f'Summary recomputation mismatch on {run_label}: recomputed={recomputed}, '
        f'ev_ref=({ev_ref.n_stage1_raw_proposals}, {ev_ref.n_stage2_adapted_ok}, {ev_ref.n_stage2_l1_pass}, '
        f'{ev_ref.n_stage2_prefilter_pass}, {ev_ref.n_stage3_entered_plan}, {ev_ref.n_stage3_plan_feasible}, '
        f'{ev_ref.stage2_reject_reasons}, {ev_ref.stage3_failure_stages})'
    )

    return {
        'run_label': run_label,
        'control_role': control_role,
        'obs_source': obs_source,
        'case_id': case_id,
        'n_views': int(n_views),
        'views_used': list(views_used),
        'eval_base_pose_w': _round_vec(obs.base_pose_w, 6),
        'method': method_id,
        'k_plan_budget': int(k_plan_budget),
        'summary_recomputed_from_details': recomputed,
        'matches_official_four_stage_eval': bool(ref_match),
        'candidate_details': rows_by_idx,
    }


def _build_multibase_env(case, view_indices: list[int]) -> UnifiedLocalEnvironment:
    env = UnifiedLocalEnvironment(
        static_fixture_shapes=case.static_fixture_shapes,
        floor_z_m=case.floor_z_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
        shelf_clearance_m=case.shelf_clearance_m,
        retract_mode=case.retract_mode,
        target_class=case.target_class,
        task_frame=TaskFrame.identity(),
        initial_base_pose_w=case.views[view_indices[0]].base_pose_w,
    )
    for vi in view_indices:
        vf = case.views[vi]
        env.ingest_view(
            depth_m=vf.depth_m,
            valid_depth=vf.valid_depth,
            K=vf.K,
            T_world_optical=vf.T_world_optical,
            target_mask=vf.target_mask,
            obstacle_mask=vf.obstacle_mask,
            base_pose_w=vf.base_pose_w,
            view_name=vf.view_name,
        )
    return env


def _run_c06_direct_index_backend_diagnostic() -> dict[str, Any]:
    """单列诊断表：固定 C06 四视融合几何，仅变 4 组底盘站位并分别固定翻转，核对后端 valid 与前筛/提交闸门差异。"""
    case = load_online_observation_case(MB_V1_ROOT / 'C06_shelf_mug_handle_side_multibase')
    env_full = _build_multibase_env(case, [0, 1, 2, 3])
    obs_full = env_full.build_grasp_observation()
    val_full, _, _ = env_full.build_online_validator()
    gen = create_grasp_generator('offcenter_analytical')
    props = gen.generate(obs_full)
    assert props and props[0].candidate_id == 'ctr_0001', f'Unexpected first proposal: {props}'

    planner_ad = create_grasp_planner('self_grasp_planner_6d', table_height_m=float(case.floor_z_m))
    ad = GripperFrameAdapter().adapt(props[0], obs_full, planner=planner_ad.planner)
    assert ad.adapted_ok and ad.grasp is not None
    grasp = ad.grasp
    l1_ok, l1_reason = planner_ad.check_geometry_applicable(grasp)
    t_spec, T_t, hsrc = _resolve_held_proxy(obs_full)

    # Evaluate online gripper/target/obstacle collision for BOTH flips and each fixed flip!
    col_both = check_adapted_grasp_online_collisions(grasp, obs_full, allowed_flips=(False, True))
    col_f0 = check_adapted_grasp_online_collisions(grasp, obs_full, allowed_flips=(False,))
    col_f1 = check_adapted_grasp_online_collisions(grasp, obs_full, allowed_flips=(True,))

    matrix_rows: list[dict[str, Any]] = []
    for vi, vf in enumerate(case.views):
        bp = tuple(float(x) for x in vf.base_pose_w)
        for flip_label, flips, col_res in (
            ('both_(False,True)', (False, True), col_both),
            ('fixed_False', (False,), col_f0),
            ('fixed_True', (True,), col_f1),
        ):
            pres = planner_ad.plan_grasp(
                case.q_start_canon,
                grasp,
                bp,
                validator=val_full,
                scene_body_poses={},
                target_object_spec=t_spec,
                target_world_pose=T_t,
                allowed_flips=flips,
                held_object_proxy_source=hsrc,
                require_held_object_check=True,
                check_closing_sweep=True,
            )
            selected_flip_col_ok = bool(pres.valid and (bool(pres.flipped_180) in col_res['allowed_flips']))
            eligible = bool(
                ad.adapted_ok
                and l1_ok
                and col_res['ok']
                and pres.valid
                and pres.independent_audit_valid
                and selected_flip_col_ok
            )
            blockers = []
            if not l1_ok:
                blockers.append(f'l1:{l1_reason}')
            if not col_res['ok']:
                blockers.append(f"online_collision:{col_res['reject_reason']}")
            if not pres.valid:
                blockers.append(f'planner:{pres.failure_stage}')
            matrix_rows.append({
                'view_index': vi,
                'view_name': vf.view_name,
                'base_pose_w': _round_vec(bp, 6),
                'flip_setting': flip_label,
                'allowed_flips_input': list(flips),
                'grasp_width_mm': round(float(grasp.grasp_width_m) * 1000.0, 3),
                'pregrasp_opening_mm': round(float(grasp.resolved_pregrasp_opening_m()) * 1000.0, 3),
                'l1_ok': bool(l1_ok),
                'l1_reason': str(l1_reason),
                'online_col_ok': bool(col_res['ok']),
                'online_col_reject_reason': str(col_res['reject_reason']),
                'online_col_allowed_flips': list(col_res['allowed_flips']),
                'finger_approach_target_hits': int(col_res['finger_approach_target_hits']),
                'backend_plan_valid': bool(pres.valid),
                'backend_failure_stage': str(pres.failure_stage),
                'backend_reason': str(pres.reason),
                'backend_flipped_180': (bool(pres.flipped_180) if pres.trajectory_plan.q_grasp is not None else None),
                'backend_tcp_pos_err_mm': (round(float(pres.tcp_pos_err_m) * 1000.0, 3) if pres.trajectory_plan.q_grasp is not None else None),
                'backend_tcp_rot_err_deg': (round(float(pres.tcp_rot_err_deg), 3) if pres.trajectory_plan.q_grasp is not None else None),
                'independent_obb_audit_valid': bool(pres.independent_audit_valid),
                'eligible_for_physical_submission': eligible,
                'submission_blocking_reasons': blockers,
                'physical_executed': None,
            })

    # Also test pipeline.py full_plan submission gate directly on:
    # 1) C06 multibase direct candidate_index=0 (4v) -> must set eligible_for_physical_submission=False!
    # 2) C02_pos_offcenter fixed fixture -> must set eligible_for_physical_submission=True!
    pipe_c06 = run_configured_pipeline({
        'mode': 'full_plan',
        'obs_replay_dir': str(MB_V1_ROOT),
        'case_id': 'C06_shelf_mug_handle_side_multibase',
        'n_views': 4,
        'candidate_index': 0,
        'grasp_generation': {'method': 'offcenter_analytical', 'params': {}},
        'grasp_planning': {'method': 'self_grasp_planner_6d', 'params': {}},
    })
    pipe_c02_fix = run_configured_pipeline({
        'mode': 'full_plan',
        'plan_case_fixture': str(FIXED_PLAN_FIXTURE),
        'case_tag': 'C02_pos_offcenter',
        'grasp_planning': {'method': 'self_grasp_planner_6d', 'params': {}},
    })
    assert pipe_c06['result']['l1_geometry_ok'] is False
    assert pipe_c06['result']['online_collision_check']['ok'] is False
    assert pipe_c06['result']['eligible_for_physical_submission'] is False
    assert pipe_c06['result']['direct_index_bypassed_prefilter'] is True
    assert pipe_c02_fix['result']['backend_plan_valid'] is True
    assert pipe_c02_fix['result']['l1_geometry_ok'] is True
    assert pipe_c02_fix['result']['online_collision_check']['ok'] is True
    assert pipe_c02_fix['result']['eligible_for_physical_submission'] is True

    return {
        'table_role': 'direct_index_backend_diagnostic_ONLY_excluded_from_regular_submission_counts',
        'case_id': case.case_id,
        'candidate_id': 'ctr_0001',
        'fixed_4view_geometry_center_w': _round_vec(grasp.grasp_center_w, 5),
        'fixed_4view_approach_dir_w': _round_vec(grasp.approach_dir_w, 5),
        'fixed_4view_closing_axis_w': _round_vec(grasp.closing_axis_w, 5),
        'grasp_width_mm': round(float(grasp.grasp_width_m) * 1000.0, 3),
        'l1_limit_mm': 80.0,
        'l1_ok': bool(l1_ok),
        'l1_reason': str(l1_reason),
        'online_collision_both_flips': col_both,
        'base_pose_x_flip_matrix': matrix_rows,
        'pipeline_full_plan_gate_verification': {
            'c06_direct_index_0': {
                'candidate_id': pipe_c06['candidate_id'],
                'backend_plan_valid': pipe_c06['result']['backend_plan_valid'],
                'l1_geometry_ok': pipe_c06['result']['l1_geometry_ok'],
                'l1_geometry_reason': pipe_c06['result']['l1_geometry_reason'],
                'online_collision_ok': pipe_c06['result']['online_collision_check']['ok'],
                'online_collision_reject_reason': pipe_c06['result']['online_collision_check']['reject_reason'],
                'finger_approach_target_hits': pipe_c06['result']['online_collision_check']['finger_approach_target_hits'],
                'eligible_for_physical_submission': pipe_c06['result']['eligible_for_physical_submission'],
                'submission_blocking_reasons': pipe_c06['result']['submission_blocking_reasons'],
                'direct_index_bypassed_prefilter': pipe_c06['result']['direct_index_bypassed_prefilter'],
            },
            'c02_pos_offcenter_fixture': {
                'candidate_id': pipe_c02_fix['candidate_id'],
                'backend_plan_valid': pipe_c02_fix['result']['backend_plan_valid'],
                'l1_geometry_ok': pipe_c02_fix['result']['l1_geometry_ok'],
                'online_collision_ok': pipe_c02_fix['result']['online_collision_check']['ok'],
                'eligible_for_physical_submission': pipe_c02_fix['result']['eligible_for_physical_submission'],
                'submission_blocking_reasons': pipe_c02_fix['result']['submission_blocking_reasons'],
            },
        },
        'root_cause_explanation_zh': (
            '原 run_13c_multibase_and_store.py 与 pipeline.py::_run_full_plan 对显式 candidate_index=0 仅检查了 '
            'GripperFrameAdapter.adapt() 的 adapted_ok=True，未拦截 l1_ok=False（C06 ctr_0001 夹宽 80.833 mm > 80.0 mm）'
            '与在线夹爪-目标前筛失败（col:finger_early_hit_target，进近双指击中目标 4731 点，两种翻转均被拒绝），'
            '直接把候选强送底层 GraspPlanner6D.plan()；而底层规划器假设调用方已完成前筛，在 v1 侧移站位用 flip=True '
            '求得了后端轨迹解（tcp 误差 13.302 mm / 27.557°）。该后端解不能等同于完整抓取可行，更不能计入可提交执行或底盘收益。'
        ),
    }


def _audit_candidate_store_identity_and_legacy() -> dict[str, Any]:
    """验证 GraspCandidateStore 身份防篡改、合法重复评价、physx_pass 隔离（内存+存取往返）及 exp06 历史库兼容。"""
    base_grasp = GraspPose6D(
        grasp_center_w=(1.05, 0.0, 0.56),
        approach_dir_w=(1.0, 0.0, 0.0),
        closing_axis_w=(0.0, 1.0, 0.0),
        grasp_width_m=0.055,
        pregrasp_opening_m=0.088,
        tcp_offset_z_m=0.142,
        pregrasp_backoff_m=0.075,
        extract_clear_x_m=0.84,
    )
    base_rec = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='C02_shelf_simple_box__2v__offcenter__cand0',
        method='offcenter_analytical',
        method_version='v1',
        method_params={},
        source_subbranch='offcenter',
        case_id='C02_shelf_simple_box',
        scene_name='exp04_rack35_mixed',
        n_views_used=2,
        views_used=['SV_front_mid', 'SV_left_oblique'],
        obs_base_pose_w=(0.28, 0.0, 0.0),
        grasp=base_grasp,
        raw_score=0.95,
        raw_rank=1,
        allowed_flips=(False, True),
        is_offline_probe=True,
    )

    mutation_cases = [
        ('toggle_is_offline_probe', dataclasses.replace(base_rec, is_offline_probe=False)),
        ('change_pregrasp_opening_m', dataclasses.replace(base_rec, pregrasp_opening_m=0.084)),
        ('narrow_allowed_flips', dataclasses.replace(base_rec, allowed_flips=[False])),
        ('change_views_used_order', dataclasses.replace(base_rec, views_used=['SV_left_oblique', 'SV_front_mid'])),
        ('change_n_views_used', dataclasses.replace(base_rec, n_views_used=1, views_used=['SV_front_mid'])),
        ('change_obs_base_pose_w', dataclasses.replace(base_rec, obs_base_pose_w=[0.28, -0.14, 0.0])),
        ('change_source_subbranch', dataclasses.replace(base_rec, source_subbranch='center')),
        ('change_scene_name', dataclasses.replace(base_rec, scene_name='exp04_table50_mixed')),
        ('codex_combined_probe_opening_flips', dataclasses.replace(base_rec, is_offline_probe=False, pregrasp_opening_m=0.084, allowed_flips=[False])),
    ]

    mutation_results: list[dict[str, Any]] = []
    for label, mutated in mutation_cases:
        s = GraspCandidateStore()
        s.add_candidate(base_rec)
        rejected = False
        err_msg = None
        try:
            s.add_candidate(mutated)
        except ValueError as exc:
            rejected = True
            err_msg = str(exc)
        assert rejected, f'Mutation {label} was NOT rejected!'
        mutation_results.append({'case': label, 'rejected': rejected, 'error': err_msg})

    # Verify idempotent re-add + legitimate repeated evals + disallowed flip eval rejection
    s_legit = GraspCandidateStore()
    rec_f0 = dataclasses.replace(base_rec, candidate_id='cand_f0_only', allowed_flips=[False], is_offline_probe=False)
    s_legit.add_candidate(rec_f0)
    s_legit.add_candidate(dataclasses.replace(rec_f0))  # exact identical re-add must succeed
    bp_key = make_base_pose_key((0.28, 0.0, 0.0))
    s_legit.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='cand_f0_only', base_pose_w=[0.28, 0.0, 0.0], base_pose_key=bp_key,
        planner_name='self_grasp_planner_6d', eval_status='planned_ok',
        flipped_180=False, branch_id='b0',
    ))
    s_legit.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='cand_f0_only', base_pose_w=[0.28, 0.0, 0.0], base_pose_key=bp_key,
        planner_name='self_grasp_planner_6d', eval_status='planned_ok',
        flipped_180=False, branch_id='b1',
    ))
    assert len(s_legit.get_evaluations_for_candidate('cand_f0_only')) == 2

    disallowed_flip_rejected = False
    disallowed_flip_err = None
    try:
        s_legit.add_evaluation(BasePoseEvaluationRecord(
            candidate_id='cand_f0_only', base_pose_w=[0.28, 0.0, 0.0], base_pose_key=bp_key,
            planner_name='self_grasp_planner_6d', eval_status='physx_pass',
            flipped_180=True, branch_id='b0', physx_executed=True, physx_outcome='pass',
        ))
    except ValueError as exc:
        disallowed_flip_rejected = True
        disallowed_flip_err = str(exc)
    assert disallowed_flip_rejected

    # Synthetic physx_pass isolation across variant_tag + save()/load() roundtrip
    s_iso = GraspCandidateStore()
    gid_probe = make_global_candidate_id('C02_shelf_simple_box', 2, 'offcenter_analytical', 'cand0', variant_tag='probe_o88')
    gid_reg = make_global_candidate_id('C02_shelf_simple_box', 2, 'offcenter_analytical', 'cand0', variant_tag='reg_o84_f0')
    assert gid_probe != gid_reg
    s_iso.add_candidate(dataclasses.replace(base_rec, candidate_id=gid_probe, is_offline_probe=True, pregrasp_opening_m=0.088, allowed_flips=[False, True]))
    s_iso.add_candidate(dataclasses.replace(base_rec, candidate_id=gid_reg, is_offline_probe=False, pregrasp_opening_m=0.084, allowed_flips=[False]))
    s_iso.add_evaluation(BasePoseEvaluationRecord(
        candidate_id=gid_probe, base_pose_w=[0.28, 0.0, 0.0], base_pose_key=bp_key,
        planner_name='self_grasp_planner_6d', eval_status='physx_pass',
        flipped_180=True, branch_id='b1', physx_executed=True, physx_outcome='pass',
    ))
    s_iso.add_evaluation(BasePoseEvaluationRecord(
        candidate_id=gid_reg, base_pose_w=[0.28, 0.0, 0.0], base_pose_key=bp_key,
        planner_name='self_grasp_planner_6d', eval_status='planned_ok',
        flipped_180=False, branch_id='b0',
    ))

    def _check_iso(st: GraspCandidateStore) -> dict[str, Any]:
        default_physx = st.query_candidates(eval_status='physx_pass')  # exclude_offline_probes=True by default!
        all_physx = st.query_candidates(eval_status='physx_pass', exclude_offline_probes=False)
        reg_evals = st.get_evaluations_for_candidate(gid_reg)
        reg_physx = [e for e in reg_evals if e.eval_status == 'physx_pass']
        assert len(default_physx) == 0
        assert len(all_physx) == 1 and all_physx[0].candidate_id == gid_probe
        assert len(reg_evals) == 1 and len(reg_physx) == 0
        return {
            'default_query_physx_pass_count': len(default_physx),
            'include_probe_physx_pass_count': len(all_physx),
            'reg_candidate_eval_statuses': [e.eval_status for e in reg_evals],
            'reg_candidate_physx_pass_count': len(reg_physx),
        }

    iso_mem = _check_iso(s_iso)
    with tempfile.TemporaryDirectory(prefix='exp13_store_rt_') as td:
        s_iso.save(td)
        s_reloaded = GraspCandidateStore.load(td)
        iso_reloaded = _check_iso(s_reloaded)
        # Ensure identity mutation is ALSO rejected after reload!
        post_reload_mut_rej = False
        try:
            s_reloaded.add_candidate(dataclasses.replace(s_reloaded.candidates[gid_probe], is_offline_probe=False))
        except ValueError:
            post_reload_mut_rej = True
        assert post_reload_mut_rej

    # Historical exp06 candidate store read-only compatibility check
    exp06_store = GraspCandidateStore.load(EXP06_CANDIDATE_STORE)
    exp06_by_m = exp06_store.summary_by_method(exclude_offline_probes=False)
    eval_status_counts: dict[str, int] = {}
    for ev in exp06_store.evaluations.values():
        eval_status_counts[ev.eval_status] = eval_status_counts.get(ev.eval_status, 0) + 1

    return {
        'all_passed': True,
        'identity_mutation_counterexamples': mutation_results,
        'identical_readd_and_repeated_eval_preserved': True,
        'disallowed_flip_eval_rejected': disallowed_flip_rejected,
        'disallowed_flip_eval_error': disallowed_flip_err,
        'synthetic_physx_pass_isolation_in_memory': iso_mem,
        'synthetic_physx_pass_isolation_after_save_load': iso_reloaded,
        'post_reload_mutation_rejected': post_reload_mut_rej,
        'legacy_exp06_store_compat': {
            'path': str(EXP06_CANDIDATE_STORE.relative_to(ROOT)),
            'loaded_ok': True,
            'n_candidates': len(exp06_store.candidates),
            'n_evaluations': len(exp06_store.evaluations),
            'n_offline_probe_candidates': sum(1 for r in exp06_store.candidates.values() if r.is_offline_probe),
            'methods': sorted(exp06_by_m.keys()),
            'eval_status_counts': dict(sorted(eval_status_counts.items())),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing audit output: {out_path}')

    regular_runs: list[dict[str, Any]] = []

    # 1) 2-view replays: C02 (pos), C08 cached edgegrasp (pos), C08 offcenter (neg), C10 offcenter (neg)
    for run_label, role, cid, method_id, gparams in (
        ('C02_2v_offcenter_pos', 'positive_control', 'C02_shelf_simple_box', 'offcenter_analytical', {}),
        (
            'C08_2v_edgegrasp_cached_pos',
            'positive_control',
            'C08_shelf_mug_handle_back',
            'cached_proposals_readonly',
            {'cache_path': str(EDGEGRASP_CACHE), 'case_id': 'C08_shelf_mug_handle_back', 'n_views': 2},
        ),
        ('C08_2v_offcenter_neg', 'negative_control', 'C08_shelf_mug_handle_back', 'offcenter_analytical', {}),
        ('C10_2v_offcenter_neg', 'negative_control', 'C10_shelf_pudding_corridor_neighbor', 'offcenter_analytical', {}),
    ):
        case = load_online_observation_case(OBS_V1_ROOT / cid, max_views=2, strict_view_count=True)
        built = build_fusion_and_obs_from_replay(case)
        regular_runs.append(_audit_regular_case(
            run_label=run_label,
            control_role=role,
            obs_source='obs_replay_v1_2v',
            case_id=case.case_id,
            n_views=len(case.views),
            views_used=[v.view_name for v in case.views],
            obs=built['obs'],
            online_validator=built['online_validator'],
            q_start_canon=case.q_start_canon,
            method_id=method_id,
            gen_params=gparams,
            k_plan_budget=16,
        ))

    # 2) 4-base multibase replays: C06 & C10 prefixes 1v..4v (original offcenter_analytical, budget 12)
    for mb_cid in (
        'C06_shelf_mug_handle_side_multibase',
        'C10_shelf_pudding_corridor_neighbor_multibase',
    ):
        case = load_online_observation_case(MB_V1_ROOT / mb_cid)
        for nv in (1, 2, 3, 4):
            vidxs = list(range(nv))
            env = _build_multibase_env(case, vidxs)
            obs = env.build_grasp_observation()
            val, _, _ = env.build_online_validator()
            regular_runs.append(_audit_regular_case(
                run_label=f'{mb_cid}_{nv}v_offcenter',
                control_role='multibase_prefix_audit',
                obs_source=f'multibase_replay_v1_prefix_{nv}v',
                case_id=case.case_id,
                n_views=nv,
                views_used=[case.views[i].view_name for i in vidxs],
                obs=obs,
                online_validator=val,
                q_start_canon=case.q_start_canon,
                method_id='offcenter_analytical',
                gen_params={},
                k_plan_budget=12,
            ))

    # Build compact summary table strictly recomputed from detail rows
    summary_table = []
    for rr in regular_runs:
        s = rr['summary_recomputed_from_details']
        summary_table.append({
            'run_label': rr['run_label'],
            'control_role': rr['control_role'],
            'case_id': rr['case_id'],
            'n_views': rr['n_views'],
            'method': rr['method'],
            'k_plan_budget': rr['k_plan_budget'],
            **s,
            'matches_official_four_stage_eval': rr['matches_official_four_stage_eval'],
        })

    direct_diag = _run_c06_direct_index_backend_diagnostic()
    store_audit = _audit_candidate_store_identity_and_legacy()

    payload = {
        'schema': 'exp13bc_gating_and_store_audit_v1',
        'nine_stage_definitions': [
            '1_raw_generated: 原始抓取候选生成输出',
            '2_adapted_ok: GripperFrameAdapter 坐标系/单位/夹爪约定适配通过',
            '3_l1_geometry_pass: L1 几何适用性通过（含 80.0 mm 安全夹宽上限）',
            '4_online_gripper_target_obstacle_pass: 在线掌部/双指进近目标碰撞与闭合扫掠邻物碰撞通过',
            '5_ik_feasible: 进入规划预算后 6-DoF IK 求得有效 q_grasp',
            '6_full_plan_valid: 完整路径规划（transit/pregrasp/approach/close/micro_lift/extract/post_lift）通过',
            '7_independent_obb_audit_pass: 独立 15 轴 OBB 四段验证（pregrasp/approach/closing/extract + held_object_checked）全通过',
            '8_eligible_for_physical_submission: 1–7 全部通过且选用翻转在在线前筛允许集合内（可提交物理执行）',
            '9_physical_executed_and_success: 实际在物理引擎中执行并通过 7 层成功判据（本纯离线审计均留空 None）',
        ],
        'regular_summary_table_recomputed_from_details': summary_table,
        'regular_runs_with_per_candidate_details': regular_runs,
        'direct_index_backend_diagnostic_separate_table': direct_diag,
        'candidate_store_identity_and_legacy_audit': store_audit,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('=== [13B/C] Regular Summary Table (Recomputed from Per-Candidate Details) ===')
    for row in summary_table:
        print(
            f"  {row['run_label']:46s} | raw={row['n_stage1_raw_generated']:3d} "
            f"adapt={row['n_stage2_adapted_ok']:3d} l1={row['n_stage2_l1_pass']:3d} "
            f"col={row['n_stage2_online_col_pass']:3d} pre={row['n_stage2_prefilter_pass']:3d} "
            f"ent={row['n_stage3_entered_plan']:2d} ik={row['n_stage3_ik_feasible']:2d} "
            f"plan={row['n_stage3_plan_valid']:2d} obb={row['n_stage3_independent_obb_audit_pass']:2d} "
            f"elig={row['n_eligible_for_physical_submission']:2d} | rej={row['stage2_reject_reasons']}"
        )
    print('=== [13B/C] Separate Direct-Index Diagnostic: C06 ctr_0001 (4v fixed geom x 4 bases x flips) ===')
    for m in direct_diag['base_pose_x_flip_matrix']:
        print(
            f"  v{m['view_index']} {m['flip_setting']:18s} | l1={m['l1_ok']} col={m['online_col_ok']} "
            f"backend_valid={m['backend_plan_valid']} stage={m['backend_failure_stage']:18s} "
            f"flip={m['backend_flipped_180']} elig={m['eligible_for_physical_submission']}"
        )
    print(f'[13B/C] CandidateStore mutations rejected: {len(store_audit["identity_mutation_counterexamples"])}/{len(store_audit["identity_mutation_counterexamples"])}')
    print(f'[13B/C] exp06 legacy store loaded: {store_audit["legacy_exp06_store_compat"]["n_candidates"]} cands / {store_audit["legacy_exp06_store_compat"]["n_evaluations"]} evals')
    print(f'[13B/C] Written -> {out_path}')


if __name__ == '__main__':
    main()
