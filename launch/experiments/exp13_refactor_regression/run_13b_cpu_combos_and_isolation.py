"""exp13 任务 13B（CPU 部分）：端到端在线观测传递、同进程状态隔离、在线/真值物理隔离与自研规划器轨迹核查。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import (
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.kinematics.chain import XARM6_COMFORT_LIMITS_DEG, UrdfArmChain
from mobile_manipulator.modules.pipeline import run_configured_pipeline
from mobile_manipulator.modules.spec import ModuleConfigError, UnsupportedCombinationError
from mobile_manipulator.perception.online_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.planning.grasp_planners import create_grasp_planner
from mobile_manipulator.project_paths import KINEMATICS_URDF

CONFIG_DIR = ROOT / 'launch/experiments/exp11_module_check/configs'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'
FIXED_PLAN_FIXTURE = ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json'


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def _strip_timings(d: Any) -> Any:
    if isinstance(d, dict):
        return {
            k: _strip_timings(v)
            for k, v in d.items()
            if k not in ('gen_ms', 'wall_ms', 'solve_ms', 'total_ms', 'timings_ms', 'update_ms', 'fit_ms', 'fusion_total_ms')
        }
    if isinstance(d, list):
        return [_strip_timings(x) for x in d]
    return d


def inspect_planner_trajectory_metrics(
    *,
    plan_result,
    grasp: GraspPose6D,
    base_pose_w: tuple[float, float, float],
    q_start: np.ndarray,
) -> dict[str, Any]:
    """对单次完整规划结果执行分段连续性、关节限位、独立 4 阶段碰撞审计与末端 FK 位姿一致性核查。"""
    comfort_lower = np.deg2rad(XARM6_COMFORT_LIMITS_DEG[:, 0])
    comfort_upper = np.deg2rad(XARM6_COMFORT_LIMITS_DEG[:, 1])
    tp = plan_result.trajectory_plan
    segs = plan_result.segments or {}
    seg_stats: dict[str, Any] = {}
    boundary_jumps_rad: dict[str, float] = {}

    if segs:
        trajectory_repr = 'dense_segments'
        canonical_order = (
            'unfold_from_home',
            'free_to_pregrasp',
            'approach_linear',
            'micro_lift',
            'shelf_extract',
            'post_lift',
        )
        ordered_keys = [k for k in canonical_order if k in segs] + [k for k in segs if k not in canonical_order]
        prev_end: np.ndarray | None = np.asarray(q_start, dtype=np.float64)
        prev_name = 'q_start'
        for sname in ordered_keys:
            arr = np.asarray(segs[sname], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) == 0:
                seg_stats[sname] = {'n_points': 0, 'empty': True}
                continue
            max_step = float(np.max(np.abs(np.diff(arr, axis=0)))) if len(arr) >= 2 else 0.0
            lower_viol = float(np.max(np.maximum(0.0, comfort_lower - arr)))
            upper_viol = float(np.max(np.maximum(0.0, arr - comfort_upper)))
            seg_stats[sname] = {
                'n_points': int(len(arr)),
                'max_internal_step_rad': round(max_step, 6),
                'max_joint_limit_violation_rad': round(max(lower_viol, upper_viol), 8),
                'start_q': [round(float(x), 6) for x in arr[0]],
                'end_q': [round(float(x), 6) for x in arr[-1]],
            }
            if prev_end is not None:
                jump = float(np.max(np.abs(arr[0] - prev_end)))
                boundary_jumps_rad[f'{prev_name}->{sname}'] = round(jump, 6)
            prev_end = arr[-1]
            prev_name = sname
    else:
        trajectory_repr = 'waypoint_chain'
        wp_segments: list[tuple[str, list[np.ndarray]]] = []
        q0 = np.asarray(q_start, dtype=np.float64)
        cur = q0
        if tp.q_transit is not None:
            qt = np.asarray(tp.q_transit, dtype=np.float64)
            wp_segments.append(('transit', [cur, qt]))
            cur = qt
        if tp.q_pregrasp is not None:
            qp = np.asarray(tp.q_pregrasp, dtype=np.float64)
            wp_segments.append(('pregrasp', [cur, qp]))
            cur = qp
        if tp.q_grasp is not None:
            qg = np.asarray(tp.q_grasp, dtype=np.float64)
            wp_segments.append(('approach', [cur, qg]))
            cur = qg
        if tp.retract_mode == 'shelf_extract':
            if tp.q_micro_lift is not None:
                qml = np.asarray(tp.q_micro_lift, dtype=np.float64)
                wp_segments.append(('micro_lift', [cur, qml]))
                cur = qml
            if tp.q_extract_waypoints:
                ext_pts = [cur] + [np.asarray(w, dtype=np.float64) for w in tp.q_extract_waypoints]
                wp_segments.append(('shelf_extract', ext_pts))
                cur = ext_pts[-1]
            if tp.q_lift is not None:
                ql = np.asarray(tp.q_lift, dtype=np.float64)
                wp_segments.append(('post_lift', [cur, ql]))
                cur = ql
        elif tp.q_lift is not None:
            ql = np.asarray(tp.q_lift, dtype=np.float64)
            wp_segments.append(('post_lift', [cur, ql]))
            cur = ql

        prev_end = q0
        prev_name = 'q_start'
        for sname, pts in wp_segments:
            arr = np.asarray(pts, dtype=np.float64)
            max_step = float(np.max(np.abs(np.diff(arr, axis=0)))) if len(arr) >= 2 else 0.0
            # Exclude q_start at index 0 of transit when q_start is q_home (outside comfort limits)
            check_arr = arr[1:] if (sname == 'transit' and len(arr) >= 2) else arr
            lower_viol = float(np.max(np.maximum(0.0, comfort_lower - check_arr)))
            upper_viol = float(np.max(np.maximum(0.0, check_arr - comfort_upper)))
            seg_stats[sname] = {
                'n_waypoints': int(len(arr)),
                'max_waypoint_span_rad': round(max_step, 6),
                'max_joint_limit_violation_rad': round(max(lower_viol, upper_viol), 8),
                'start_q': [round(float(x), 6) for x in arr[0]],
                'end_q': [round(float(x), 6) for x in arr[-1]],
            }
            jump = float(np.max(np.abs(arr[0] - prev_end)))
            boundary_jumps_rad[f'{prev_name}->{sname}'] = round(jump, 6)
            prev_end = arr[-1]
            prev_name = sname

    fk_check: dict[str, Any] = {'checked': False}
    if tp.q_grasp is not None:
        bx, by, byaw = [float(v) for v in base_pose_w]
        c_b, s_b = math.cos(byaw), math.sin(byaw)
        R_wb = np.array([[c_b, -s_b, 0.0], [s_b, c_b, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t_wb = np.array([bx, by, 0.0], dtype=np.float64)
        # UrdfArmChain default root=xarm_link_base; base_footprint -> xarm_link_base offset in kinematics_v02.urdf
        chain_bf = UrdfArmChain(KINEMATICS_URDF, root_link='base_footprint', end_link='xarm_xarm_gripper_base_link')
        p_bf, r_bf, _ = chain_bf.fk_jacobian(np.asarray(tp.q_grasp, dtype=np.float64))
        p_fl_w = t_wb + R_wb @ p_bf
        R_fl_w = R_wb @ r_bf.as_matrix()
        tcp_offset_local = np.array([0.0, 0.0, float(grasp.tcp_offset_z_m)], dtype=np.float64)
        p_tcp_w = p_fl_w + R_fl_w @ tcp_offset_local

        tgt_p = np.asarray(grasp.grasp_center_w, dtype=np.float64)
        tgt_R = grasp.rotation_matrix(flip_180=bool(plan_result.flipped_180))
        pos_err_mm = float(np.linalg.norm(p_tcp_w - tgt_p) * 1000.0)
        from scipy.spatial.transform import Rotation
        rot_err_deg = math.degrees(float(Rotation.from_matrix(R_fl_w.T @ tgt_R).magnitude()))
        fk_check = {
            'checked': True,
            'flipped_180': bool(plan_result.flipped_180),
            'fk_tcp_pos_w': [round(float(x), 6) for x in p_tcp_w],
            'target_grasp_center_w': [round(float(x), 6) for x in tgt_p],
            'fk_pos_err_mm': round(pos_err_mm, 4),
            'fk_rot_err_deg': round(rot_err_deg, 4),
            'planner_reported_pos_err_mm': round(float(plan_result.tcp_pos_err_m) * 1000.0, 4),
            'planner_reported_rot_err_deg': round(float(plan_result.tcp_rot_err_deg), 4),
        }

    stages_audit = {}
    for k, v in (
        ('pregrasp', plan_result.pregrasp_validation),
        ('approach', plan_result.approach_validation),
        ('closing', plan_result.closing_validation),
        ('extract', plan_result.extract_validation),
    ):
        if v is not None:
            stages_audit[k] = {
                'valid': bool(v.valid),
                'min_external_clearance_mm': round(float(v.min_external_clearance_m) * 1000.0, 3),
                'min_self_clearance_mm': round(float(v.min_self_clearance_m) * 1000.0, 3),
                'reason': str(v.reason),
                'closest_external_pair': list(v.closest_external_pair) if v.closest_external_pair else None,
            }
        else:
            stages_audit[k] = None

    max_lim_viol_all = max((s.get('max_joint_limit_violation_rad', 0.0) for s in seg_stats.values()), default=0.0)
    max_lim_viol_no_unfold = max(
        (s.get('max_joint_limit_violation_rad', 0.0) for k, s in seg_stats.items() if k != 'unfold_from_home'),
        default=0.0,
    )
    max_boundary_jump = max(boundary_jumps_rad.values(), default=0.0)
    return {
        'backend_id': str(plan_result.backend_id),
        'internal_ik_backend': str(plan_result.internal_ik_backend),
        'trajectory_representation': trajectory_repr,
        'valid': bool(plan_result.valid),
        'independent_audit_valid': bool(plan_result.independent_audit_valid),
        'failure_stage': str(plan_result.failure_stage),
        'reason': str(plan_result.reason),
        'flipped_180': bool(plan_result.flipped_180),
        'held_object_checked': bool(plan_result.held_object_checked),
        'held_object_proxy_source': str(plan_result.held_object_proxy_source),
        'min_joint_margin_deg': round(float(plan_result.min_joint_margin_deg), 4),
        'max_joint_limit_violation_rad_all': round(max_lim_viol_all, 8),
        'max_joint_limit_violation_rad_excl_unfold': round(max_lim_viol_no_unfold, 8),
        'max_boundary_jump_rad': round(max_boundary_jump, 6),
        'segment_stats': seg_stats,
        'boundary_jumps_rad': boundary_jumps_rad,
        'fk_grasp_consistency': fk_check,
        'four_stage_obb_audit': stages_audit,
    }


def _check_passthrough_for_case(case_id: str, *, gen_method: str, gen_params: dict[str, Any], k_budget: int = 16) -> dict[str, Any]:
    """核对同一在线观测从读入->融合->生成->适配->选择->规划复核的全链路字段一致性。"""
    g_res = run_configured_pipeline(dict(
        mode='grasp_generation',
        case_id=case_id,
        n_views=2,
        include_proposals=True,
        evaluate_four_stages=True,
        k_plan_budget=k_budget,
        rm4d_min_threshold=None,
        reachability=dict(prior='none', params={}),
        grasp_generation=dict(method=gen_method, params=gen_params),
    ))
    fs = g_res['four_stage']
    top = fs['top_feasible']

    out: dict[str, Any] = {
        'case_id': case_id,
        'gen_method': gen_method,
        'source_kind': g_res['source_kind'],
        'actual_n_views': g_res['actual_n_views'],
        'view_names': g_res['view_names'],
        'n_generated': g_res['n_generated'],
        'n_stage2_adapted_ok': fs['n_stage2_adapted_ok'],
        'n_stage2_l1_pass': fs['n_stage2_l1_pass'],
        'n_stage3_entered_plan': fs['n_stage3_entered_plan'],
        'n_stage3_plan_feasible': fs['n_stage3_plan_feasible'],
        'stage3_failure_stages': fs['stage3_failure_stages'],
        'held_object_checked': fs['held_object_checked'],
        'held_object_proxy_source': fs['held_object_proxy_source'],
    }

    if top is not None:
        sel_id = top['candidate_id']
        sel_idx = g_res['candidate_ids'].index(sel_id)
        # Re-run live full_plan on the EXACT selected candidate index and verify bit-for-bit grasp & plan agreement!
        fp = run_configured_pipeline(dict(
            mode='full_plan',
            case_id=case_id,
            n_views=2,
            grasp_generation=dict(method=gen_method, params=gen_params),
            candidate_index=sel_idx,
            grasp_planning=dict(method='self_grasp_planner_6d', params={}),
        ))
        assert fp['candidate_id'] == sel_id
        g_sel = top['grasp']
        g_in = fp['grasp_input']
        center_diff_mm = float(np.linalg.norm(np.array(g_sel['grasp_center_w']) - np.array(g_in['grasp_center_w'])) * 1000.0)
        app_diff = float(np.linalg.norm(np.array(g_sel['approach_dir_w']) - np.array(g_in['approach_dir_w'])))
        cls_diff = float(np.linalg.norm(np.array(g_sel['closing_axis_w']) - np.array(g_in['closing_axis_w'])))
        width_diff_mm = abs(float(g_sel['grasp_width_m']) - float(g_in['grasp_width_m'])) * 1000.0
        tcp_diff_mm = abs(float(g_sel['tcp_offset_z_m']) - float(g_in['tcp_offset_z_m'])) * 1000.0
        pre_open_diff_mm = abs(float(g_sel['pregrasp_opening_m'] or 0.0) - float(g_in['pregrasp_opening_m'] or 0.0)) * 1000.0
        pre_back_diff_mm = abs(float(g_sel['pregrasp_backoff_m']) - float(g_in['pregrasp_backoff_m'])) * 1000.0

        assert center_diff_mm < 1e-9 and app_diff < 1e-9 and cls_diff < 1e-9
        assert width_diff_mm < 1e-9 and tcp_diff_mm < 1e-9 and pre_open_diff_mm < 1e-9 and pre_back_diff_mm < 1e-9
        assert fp['result']['valid'] == top['plan']['valid'] == True
        assert fp['result']['flipped_180'] == top['plan']['flipped_180']
        assert fp['result']['held_object_checked'] == top['plan']['held_object_checked'] == True
        assert fp['result']['held_object_proxy_source'] == top['plan']['held_object_proxy_source']
        q_diff = max(
            float(np.max(np.abs(np.array(fp['result'][k]) - np.array(top['plan'][k]))))
            for k in ('q_transit', 'q_pregrasp', 'q_grasp', 'q_micro_lift', 'q_lift')
            if top['plan'][k] is not None
        )
        assert q_diff < 1e-9

        out['selected_candidate_passthrough'] = {
            'selected_candidate_id': sel_id,
            'selected_candidate_index': sel_idx,
            'exact_candidate_passed_to_planner': True,
            'grasp_center_diff_mm': center_diff_mm,
            'approach_axis_diff': app_diff,
            'closing_axis_diff': cls_diff,
            'width_diff_mm': width_diff_mm,
            'tcp_offset_diff_mm': tcp_diff_mm,
            'pregrasp_opening_diff_mm': pre_open_diff_mm,
            'pregrasp_backoff_diff_mm': pre_back_diff_mm,
            'flipped_180': fp['result']['flipped_180'],
            'held_object_proxy_source': fp['result']['held_object_proxy_source'],
            'plan_q_max_diff_rad': q_diff,
            'full_plan_valid': fp['result']['valid'],
            'independent_audit_valid': fp['result']['independent_audit_valid'],
            'provenance_candidate_source_mode': fp['provenance']['candidate_source_mode'],
            'provenance_selection_mode': fp['provenance']['candidate_selection']['mode'],
        }
    else:
        # Infeasible case: also verify first adapted candidate fails cleanly at an explicit failure stage!
        first_idx = 0
        fp = run_configured_pipeline(dict(
            mode='full_plan',
            case_id=case_id,
            n_views=2,
            grasp_generation=dict(method=gen_method, params=gen_params),
            candidate_index=first_idx,
            grasp_planning=dict(method='self_grasp_planner_6d', params={}),
        ))
        assert not fp['result']['valid']
        out['infeasible_case_passthrough'] = {
            'n_plan_feasible': 0,
            'checked_candidate_id': fp['candidate_id'],
            'full_plan_valid': fp['result']['valid'],
            'failure_stage': fp['result']['failure_stage'],
            'reason': fp['result']['reason'],
            'stage3_failure_stages': fs['stage3_failure_stages'],
        }
    return out


def _check_same_process_state_isolation() -> dict[str, Any]:
    """验证同进程内 A->B->A、换场景、换视角、空结果、单次失败后再运行均零状态残留。"""
    def _run_c02_off(n_views: int = 2) -> dict[str, Any]:
        return _strip_timings(run_configured_pipeline(dict(
            mode='grasp_generation',
            case_id='C02_shelf_simple_box',
            n_views=n_views,
            include_proposals=True,
            evaluate_four_stages=True,
            k_plan_budget=8,
            reachability=dict(prior='none', params={}),
            grasp_generation=dict(method='offcenter_analytical', params={}),
        )))

    # 1) A -> B -> A
    a1 = _run_c02_off(2)
    b_mid = _strip_timings(run_configured_pipeline(dict(
        mode='grasp_generation',
        case_id='C02_shelf_simple_box',
        n_views=2,
        include_proposals=True,
        evaluate_four_stages=True,
        k_plan_budget=8,
        reachability=dict(prior='none', params={}),
        grasp_generation=dict(method='centered_analytical', params={}),
    )))
    a2 = _run_c02_off(2)
    assert _digest(a1) == _digest(a2) and _digest(a1) != _digest(b_mid)

    # 2) Switch scene: C02 -> C10 (infeasible) -> C02
    _ = run_configured_pipeline(dict(
        mode='grasp_generation',
        case_id='C10_shelf_pudding_corridor_neighbor',
        n_views=2,
        evaluate_four_stages=True,
        k_plan_budget=8,
        reachability=dict(prior='none', params={}),
        grasp_generation=dict(method='offcenter_analytical', params={}),
    ))
    a3 = _run_c02_off(2)
    assert _digest(a1) == _digest(a3)

    # 3) Switch views: 2v -> 1v -> 2v
    v1 = _run_c02_off(1)
    a4 = _run_c02_off(2)
    assert v1['actual_n_views'] == 1 and a4['actual_n_views'] == 2
    assert _digest(a1) == _digest(a4)

    # 4) Empty proposals (0 candidates in cached JSON) followed by normal run
    results = {}
    with tempfile.TemporaryDirectory() as td:
        empty_cache = Path(td) / 'empty_props.json'
        c02_meta = json.loads((OBS_REPLAY_DIR / 'C02_shelf_simple_box/online_meta.json').read_text(encoding='utf-8'))
        empty_cache.write_text(json.dumps([dict(
            case_id='C02_shelf_simple_box',
            n_views=2,
            method='empty_stub',
            base_pose_w=c02_meta['base_pose_w'],
            view_names=[v['view_name'] for v in c02_meta['views']],
            proposals=[],
        )]), encoding='utf-8')
        r_empty = run_configured_pipeline(dict(
            mode='grasp_generation',
            case_id='C02_shelf_simple_box',
            n_views=2,
            evaluate_four_stages=True,
            reachability=dict(prior='none', params={}),
            grasp_generation=dict(
                method='cached_proposals_readonly',
                params=dict(cache_path=str(empty_cache)),
            ),
        ))
        assert r_empty['n_generated'] == 0 and r_empty['four_stage']['n_stage3_plan_feasible'] == 0
    a5 = _run_c02_off(2)
    assert _digest(a1) == _digest(a5)

    # 5) Run after explicit errors (ModuleConfigError + UnsupportedCombinationError)
    for bad_cfg in (
        dict(mode='grasp_generation', case_id='C02_shelf_simple_box', n_views=3, grasp_generation=dict(method='offcenter_analytical')),
        dict(mode='full_plan', plan_case_fixture=str(FIXED_PLAN_FIXTURE), case_tag='C02_pos_offcenter', grasp_planning=dict(method='self_grasp_planner_6d', params=dict(ik_backend='curobo_batch_ik'))),
    ):
        try:
            run_configured_pipeline(bad_cfg)
            raise AssertionError('Expected error')
        except (ModuleConfigError, UnsupportedCombinationError):
            pass
    a6 = _run_c02_off(2)
    assert _digest(a1) == _digest(a6)

    return {
        'passed': True,
        'baseline_digest': _digest(a1),
        'a_b_a_exact': True,
        'scene_switch_exact': True,
        'view_switch_exact': True,
        'empty_result_handled_and_isolated': True,
        'post_failure_recovery_exact': True,
    }


def _check_online_gt_isolation_temp_copy() -> dict[str, Any]:
    gt_attempts: list[str] = []

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event == 'open' and args and 'offline_gt' in str(args[0]):
            gt_attempts.append(str(args[0]))
            raise PermissionError(f'Forbidden offline_gt access: {args[0]}')

    results = {}
    with tempfile.TemporaryDirectory() as td:
        for cid in ('C02_shelf_simple_box', 'C08_shelf_mug_handle_back', 'C10_shelf_pudding_corridor_neighbor'):
            dst = Path(td) / cid
            shutil.copytree(OBS_REPLAY_DIR / cid, dst, ignore=shutil.ignore_patterns('offline_gt*'))
        sys.addaudithook(_hook)
        for cid in ('C02_shelf_simple_box', 'C08_shelf_mug_handle_back', 'C10_shelf_pudding_corridor_neighbor'):
            dst = Path(td) / cid
            r = run_configured_pipeline(dict(
                mode='grasp_generation',
                case_id=cid,
                case_dir=str(dst),
                n_views=2,
                evaluate_four_stages=True,
                k_plan_budget=8,
                reachability=dict(prior='none', params={}),
                grasp_generation=dict(method='offcenter_analytical', params={}),
            ))
            results[cid] = {
                'n_generated': r['n_generated'],
                'n_feasible': r['four_stage']['n_stage3_plan_feasible'],
                'top_candidate': (r['four_stage']['top_feasible']['candidate_id'] if r['four_stage']['top_feasible'] else None),
            }
    assert not gt_attempts
    return {'passed': True, 'offline_gt_open_attempts': len(gt_attempts), 'cases': results}


def _check_self_planner_fixed_cases() -> dict[str, Any]:
    rows = json.loads(FIXED_PLAN_FIXTURE.read_text(encoding='utf-8'))
    out = {}
    for fc in rows:
        case = load_online_observation_case(OBS_REPLAY_DIR / fc['case_id'], max_views=2, strict_view_count=True)
        built = build_fusion_and_obs_from_replay(case)
        gd = fc['grasp']
        grasp = GraspPose6D(**{
            k: (tuple(float(x) for x in v) if isinstance(v, list) else v)
            for k, v in gd.items()
        })
        from mobile_manipulator.contracts.online_geometry import EstimatedObjectSpec
        ts = fc.get('target_object_spec')
        t_spec = EstimatedObjectSpec(name=ts['name'], shape=ts['shape'], size=tuple(float(x) for x in ts['size'])) if ts else None
        T_t = np.asarray(fc['target_world_pose'], dtype=np.float64) if fc.get('target_world_pose') is not None else None
        q_start = np.asarray(fc['q_start_canon'], dtype=np.float64)
        base_pose = tuple(float(v) for v in fc['base_pose_w'])
        planner = create_grasp_planner('self_grasp_planner_6d', table_height_m=float(fc['floor_z_m']))
        try:
            res = planner.plan_grasp(
                q_start,
                grasp,
                base_pose,
                validator=built['online_validator'],
                scene_body_poses={},
                target_object_spec=t_spec,
                target_world_pose=T_t,
                allowed_flips=tuple(bool(x) for x in fc['allowed_flips']),
                held_object_proxy_source=str(fc['held_object_proxy_source']),
                require_held_object_check=True,
                check_closing_sweep=True,
            )
            out[fc['tag']] = inspect_planner_trajectory_metrics(
                plan_result=res, grasp=grasp, base_pose_w=base_pose, q_start=q_start
            )
        finally:
            planner.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    report = {
        'python': sys.executable,
        'passthrough_checks': {
            'C02_live_offcenter': _check_passthrough_for_case('C02_shelf_simple_box', gen_method='offcenter_analytical', gen_params={}),
            'C08_cached_edgegrasp_std': _check_passthrough_for_case(
                'C08_shelf_mug_handle_back',
                gen_method='cached_proposals_readonly',
                gen_params=dict(cache_path=str(EDGEGRASP_CACHE)),
                k_budget=32,
            ),
            'C08_live_offcenter': _check_passthrough_for_case('C08_shelf_mug_handle_back', gen_method='offcenter_analytical', gen_params={}),
            'C10_live_offcenter_infeasible': _check_passthrough_for_case('C10_shelf_pudding_corridor_neighbor', gen_method='offcenter_analytical', gen_params={}),
        },
        'same_process_state_isolation': _check_same_process_state_isolation(),
        'self_planner_fixed_cases_trajectory_audit': _check_self_planner_fixed_cases(),
        'online_gt_isolation_audit_hook': _check_online_gt_isolation_temp_copy(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13B-CPU] ALL CHECKS PASSED -> {args.out}')


if __name__ == '__main__':
    main()
