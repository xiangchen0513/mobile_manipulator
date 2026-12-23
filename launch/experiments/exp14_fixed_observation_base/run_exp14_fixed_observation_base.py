"""exp14_fixed_observation_base：固定双视观测与固定前筛候选下，原位多抓法搜索（A）vs 候选优先换站规划（B）小样本离线探索。

研究问题：Q4（候选与瓶颈）、Q7（换位是否改善或退化现有抓法）。
执行边界：
1. 纯 CPU 离线，仅只读消费既有回放（obs_replay_v1、edgegrasp_std_raw_proposals.json）及 multibase_replay_v1
   的纯 SE(2) 站位相对变换，严禁引入 multibase 图像/深度/掩膜或离线真值；
2. 沿用 13B/C 自研 GraspPlanner6D、完整四阶段前筛（含 80 mm 夹宽、掌部/进指/闭合在线检查）、实际翻转核对与
   独立 15 轴 OBB（预抓/进近/闭合扫掠/持物抽出）校验；
3. 先在原站 b0 复核 C02 解析（参考合格 8）与 C08 缓存（参考合格 1），严格一致后才执行 C06/C10 四组主测；
4. 预先固定策略 A（b0 顺序前 16）与策略 B（前 4 候选各试 b0..b3），共享同一规划调用结果（每组最多 28 次唯一调用），
   不按结果选站、换序、补齐或扩大搜索；不宣称底盘可通行、更快或物理抓取成功（物理字段留空）。
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.gripper_geometry import (
    MAX_SAFE_GRASP_WIDTH_M,
    MIN_PREGRASP_OPENING_CLEARANCE_M,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.modules.spec import ModuleConfigError
from mobile_manipulator.perception.online_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.perception.task_frame import BasePose2D
from mobile_manipulator.planning.grasp_planners import (
    classify_self_plan_failure_stage,
    create_grasp_planner,
)

OBS_V1_ROOT = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
MB_V1_ROOT = ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'

K_PLAN_BUDGET = 16
STRATEGY_B_TOP_K_CANDIDATES = 4
BASE_LABELS = ('b0', 'b1', 'b2', 'b3')
SE2_CONVENTION_NOTE = (
    'World/task frame right-handed (+X toward shelf front edge x=0.90m, +Y left, +Z up, yaw CCW around +Z); '
    'SE(2) matrix [[cos(yaw), -sin(yaw), x], [sin(yaw), cos(yaw), y], [0, 0, 1]], '
    'matching BasePose2D.to_matrix(), GraspPlanner6D._world_to_arm(), and UsdCollisionValidator._robot_body_poses().'
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _round_vec(v: Any, digits: int = 6) -> list[float] | None:
    if v is None:
        return None
    return [round(float(x), digits) for x in v]


def _val_ok(v: Any) -> bool | None:
    if v is None:
        return None
    return bool(v.valid)


def _val_summary(v: Any) -> dict[str, Any] | None:
    if v is None:
        return None
    return {
        'valid': bool(v.valid),
        'min_external_clearance_mm': round(float(v.min_external_clearance_m) * 1000.0, 3),
        'min_self_clearance_mm': round(float(v.min_self_clearance_m) * 1000.0, 3),
        'closest_external_pair': list(v.closest_external_pair) if v.closest_external_pair is not None else None,
        'closest_self_pair': list(v.closest_self_pair) if v.closest_self_pair is not None else None,
        'samples_checked': int(v.samples_checked),
        'stage': str(v.stage),
        'reason': str(v.reason),
    }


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


def _git_readonly_info() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str | None:
        try:
            out = subprocess.check_output(cmd, cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except Exception:
            return None

    status_raw = _run(['git', 'status', '--short'])
    status_lines = [ln for ln in (status_raw or '').splitlines() if ln.strip()]
    return {
        'branch': _run(['git', 'branch', '--show-current']),
        'head_short': _run(['git', 'rev-parse', '--short', 'HEAD']),
        'head_full': _run(['git', 'rev-parse', 'HEAD']),
        'working_tree_dirty_entry_count': len(status_lines),
        'note': 'Read-only git query only; uncommitted modular refactor state preserved untouched.',
    }


def _se2_compose_relative(
    b0_pose: tuple[float, float, float],
    v0_pose: tuple[float, float, float],
    vi_pose: tuple[float, float, float],
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """计算 b_i = b0 * inverse(v0) * v_i，返回目标站位与相对变换明细。"""
    T_b0 = BasePose2D(*b0_pose).to_matrix()
    T_v0_inv = BasePose2D(*v0_pose).inv_matrix()
    T_vi = BasePose2D(*vi_pose).to_matrix()

    T_rel = T_v0_inv @ T_vi
    T_bi = T_b0 @ T_rel
    bx, by = float(T_bi[0, 3]), float(T_bi[1, 3])
    byaw = math.atan2(float(T_bi[1, 0]), float(T_bi[0, 0]))
    dx_rel, dy_rel = float(T_rel[0, 3]), float(T_rel[1, 3])
    dyaw_rel = math.atan2(float(T_rel[1, 0]), float(T_rel[0, 0]))

    # Verify inverse consistency: b_i * inv(b0) == T_b0 * T_rel * T_b0^-1 (conjugation check) and T_b0^-1 * T_bi == T_rel
    T_check = BasePose2D(*b0_pose).inv_matrix() @ BasePose2D(bx, by, byaw).to_matrix()
    se2_err = float(np.max(np.abs(T_check - T_rel)))
    assert se2_err < 1e-12, f'SE(2) composition consistency error: {se2_err}'

    return (bx, by, byaw), {
        'rel_from_v0_dx_m': round(dx_rel, 6),
        'rel_from_v0_dy_m': round(dy_rel, 6),
        'rel_from_v0_dyaw_rad': round(dyaw_rel, 6),
        'rel_from_v0_dyaw_deg': round(math.degrees(dyaw_rel), 3),
        'se2_roundtrip_max_err': se2_err,
    }


def _check_base_static_boundary(
    base_pose_w: tuple[float, float, float],
    q_start_canon: np.ndarray,
    online_validator,
    shelf_front_edge_x: float,
) -> dict[str, Any]:
    """核对假设站位 b_i 在已知静态边界（货架+双视观测障碍）下的底盘与起始臂姿净空（仅静态终点，非行驶可达性）。"""
    v_base = online_validator.check_path(
        q_start_canon,
        q_start_canon,
        base_pose_w,
        {},
        stage='base_static_endpoint',
        check_groups=('base',),
        external_clearance_m=0.005,
    )
    v_arm = online_validator.check_path(
        q_start_canon,
        q_start_canon,
        base_pose_w,
        {},
        stage='arm_qstart_endpoint',
        check_groups=('arm', 'gripper'),
        external_clearance_m=0.005,
    )
    poses = online_validator._robot_body_poses(base_pose_w, q_start_canon)
    T_base = poses['base_footprint']
    xs, ys = [], []
    for s in online_validator.robot_shapes:
        if s.get('body') == 'base_footprint':
            lo, hi = s['local_min'], s['local_max']
            for cx in (lo[0], hi[0]):
                for cy in (lo[1], hi[1]):
                    for cz in (lo[2], hi[2]):
                        pw = T_base[:3, :3] @ np.array([cx, cy, cz], dtype=np.float64) + T_base[:3, 3]
                        xs.append(float(pw[0]))
                        ys.append(float(pw[1]))
    chassis_max_x = max(xs)
    return {
        'base_pose_w': [round(float(x), 6) for x in base_pose_w],
        'base_yaw_deg': round(math.degrees(float(base_pose_w[2])), 3),
        'chassis_world_x_range_m': [round(min(xs), 4), round(chassis_max_x, 4)],
        'chassis_world_y_range_m': [round(min(ys), 4), round(max(ys), 4)],
        'front_margin_to_shelf_edge_mm': round((float(shelf_front_edge_x) - chassis_max_x) * 1000.0, 2),
        'base_static_obb_valid': bool(v_base.valid),
        'base_static_min_clearance_mm': round(float(v_base.min_external_clearance_m) * 1000.0, 2),
        'base_static_closest_pair': list(v_base.closest_external_pair) if v_base.closest_external_pair else None,
        'arm_qstart_obb_valid': bool(v_arm.valid),
        'arm_qstart_min_clearance_mm': round(float(v_arm.min_external_clearance_m) * 1000.0, 2),
        'arm_qstart_closest_pair': list(v_arm.closest_external_pair) if v_arm.closest_external_pair else None,
        'endpoint_static_boundary_ok': bool(v_base.valid and v_arm.valid and chassis_max_x < float(shelf_front_edge_x)),
    }


def _construct_bases_for_case(
    obs_case,
    mb_case_id: str | None,
    online_validator,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, Any]]:
    """为单幕构造 b0..b3。仅从 multibase_replay_v1 读取 v0..v3 的 base_pose_w，不读取或融合任何 multibase 视角图像/深度。"""
    b0 = tuple(float(x) for x in obs_case.base_pose_w)
    bases_map: dict[str, tuple[float, float, float]] = {'b0': b0}
    b0_audit = _check_base_static_boundary(b0, obs_case.q_start_canon, online_validator, obs_case.shelf_front_edge_x)

    if mb_case_id is None:
        return bases_map, {
            'mode': 'b0_only_calibration_control',
            'se2_convention': SE2_CONVENTION_NOTE,
            'bases': {
                'b0': {
                    'source': 'obs_replay_v1_case_base_pose_w',
                    'source_view_name': 'obs_replay_b0',
                    **b0_audit,
                }
            },
        }

    mb_dir = MB_V1_ROOT / mb_case_id
    if not mb_dir.is_dir():
        return bases_map, {
            'mode': 'missing_multibase_source',
            'missing_dir': str(mb_dir.relative_to(ROOT)),
            'constructible': False,
        }

    # Strictly read ONLY pose metadata from multibase replay; never ingest any view depth/RGB/mask!
    mb_case = load_online_observation_case(mb_dir)
    mb_meta_raw = json.loads((mb_dir / 'online_meta.json').read_text(encoding='utf-8'))
    assert len(mb_case.views) == 4, f'Expected 4 views in {mb_dir}, got {len(mb_case.views)}'
    v0 = tuple(float(x) for x in mb_case.views[0].base_pose_w)

    q_start_equal = bool(np.allclose(mb_case.q_start_canon, obs_case.q_start_canon, atol=1e-12))
    static_shapes_equal = bool(mb_case.static_fixture_shapes == obs_case.static_fixture_shapes)

    bases_audit: dict[str, Any] = {}
    all_constructible_and_clear = True
    for idx, vf in enumerate(mb_case.views):
        blabel = f'b{idx}'
        vi = tuple(float(x) for x in vf.base_pose_w)
        meta_vi = mb_meta_raw['views'][idx]['base_pose_w']
        npz_vs_meta_diff = float(np.max(np.abs(np.asarray(vi) - np.asarray(meta_vi))))
        bi, rel_info = _se2_compose_relative(b0, v0, vi)
        if idx == 0:
            # Verify b0 == b0 * inv(v0) * v0 identically
            assert max(abs(bi[k] - b0[k]) for k in range(3)) < 1e-12
            bi = b0
        bases_map[blabel] = bi
        static_chk = _check_base_static_boundary(bi, obs_case.q_start_canon, online_validator, obs_case.shelf_front_edge_x)
        all_constructible_and_clear = all_constructible_and_clear and bool(static_chk['endpoint_static_boundary_ok'])
        bases_audit[blabel] = {
            'source_multibase_case_id': mb_case.case_id,
            'source_view_index': int(vf.view_index),
            'source_view_name': str(vf.view_name),
            'source_v0_pose_w': _round_vec(v0, 6),
            'source_vi_pose_w': _round_vec(vi, 6),
            'source_vi_npz_vs_json_max_diff': round(npz_vs_meta_diff, 9),
            'formula': 'b_i = b0 * inverse(v0) * v_i',
            **rel_info,
            **static_chk,
        }

    return bases_map, {
        'mode': 'b0_plus_3_se2_relative_hypothetical_bases',
        'multibase_source_dir': str(mb_dir.relative_to(ROOT)),
        'multibase_online_meta_sha256': _sha256_file(mb_dir / 'online_meta.json'),
        'multibase_images_or_depth_ingested': False,
        'se2_convention': SE2_CONVENTION_NOTE,
        'obs_vs_multibase_q_start_canon_equal': q_start_equal,
        'obs_vs_multibase_static_fixture_shapes_equal': static_shapes_equal,
        'all_four_bases_constructible_and_static_clear': all_constructible_and_clear,
        'bases': bases_audit,
    }


def _check_world_reprojection(
    planner,
    base_pose_w: tuple[float, float, float],
    grasp,
    allowed_flips: tuple[bool, ...],
) -> dict[str, Any]:
    """核验同一世界系抓姿经 _world_to_arm(b_i) 后再回投世界系严格一致（零坐标系漂移）。"""
    bx, by, byaw = base_pose_w
    R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
    arm_p = np.array([float(bx), float(by), 0.0], dtype=np.float64) + R_root @ planner.ik.p_off
    arm_R = R_root @ planner.ik.r_off_mat
    eef_w = grasp.eef_position_w()

    max_pos_err_m = 0.0
    max_rot_err_deg = 0.0
    for fl in allowed_flips:
        R_w = grasp.rotation_matrix(flip_180=bool(fl))
        p_arm, R_arm = planner._world_to_arm(base_pose_w, eef_w, R_w)
        eef_w_rt = arm_p + arm_R @ p_arm
        R_w_rt = arm_R @ R_arm
        pos_err = float(np.linalg.norm(eef_w_rt - eef_w))
        rot_err = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_w @ R_w_rt.T))))
        max_pos_err_m = max(max_pos_err_m, pos_err)
        max_rot_err_deg = max(max_rot_err_deg, rot_err)

    assert max_pos_err_m < 1e-12 and max_rot_err_deg < 1e-10, (
        f'World reprojection drift detected: pos={max_pos_err_m}, rot={max_rot_err_deg}'
    )
    return {
        'world_reproj_max_pos_err_m': max_pos_err_m,
        'world_reproj_max_rot_err_deg': max_rot_err_deg,
        'world_reproj_consistent': True,
    }


def _audit_cache_adapted_consistency(cache_path: Path, case_id: str, n_views: int, props, obs, planner) -> dict[str, Any]:
    """只读对比旧缓存 JSON 内历史 adapted_grasp 字段与当前 GripperFrameAdapter 在 obs_replay_v1 上的实时适配结果。"""
    raw_cache = json.loads(cache_path.read_text(encoding='utf-8'))
    matches = [e for e in raw_cache if e.get('case_id') == case_id and e.get('n_views') == n_views]
    if len(matches) != 1:
        return {'checked': False, 'reason': f'matches={len(matches)}'}
    entry = matches[0]
    adapter = GripperFrameAdapter()
    max_c_mm = 0.0
    max_w_mm = 0.0
    max_pre_mm = 0.0
    max_ext_mm = 0.0
    n_compared = 0
    for prop, raw_p in zip(props, entry.get('proposals', [])):
        ag = raw_p.get('adapted_grasp')
        if not isinstance(ag, dict):
            continue
        ad = adapter.adapt(prop, obs, planner=planner)
        if not ad.adapted_ok or ad.grasp is None:
            continue
        n_compared += 1
        max_c_mm = max(max_c_mm, float(np.linalg.norm(np.array(ad.grasp.grasp_center_w) - np.array(ag['grasp_center_w']))) * 1000.0)
        max_w_mm = max(max_w_mm, abs(float(ad.grasp.grasp_width_m) - float(ag['grasp_width_m'])) * 1000.0)
        max_pre_mm = max(max_pre_mm, abs(float(ad.grasp.pregrasp_opening_m) - float(ag['pregrasp_opening_m'])) * 1000.0)
        max_ext_mm = max(max_ext_mm, abs(float(ad.grasp.extract_clear_x_m) - float(ag['extract_clear_x_m'])) * 1000.0)
    return {
        'checked': True,
        'n_compared': n_compared,
        'max_grasp_center_diff_mm': round(max_c_mm, 4),
        'max_grasp_width_diff_mm': round(max_w_mm, 4),
        'max_pregrasp_opening_diff_mm': round(max_pre_mm, 4),
        'max_extract_clear_x_diff_mm': round(max_ext_mm, 4),
        'note_zh': 'CachedProposalsGenerator 仅读取原始 edge_pose_origin_w/方向/预测宽度，由当前 GripperFrameAdapter 基于 obs_replay_v1 实时适配；上列差值仅用于核实旧缓存确实来自该双视观测。',
    }


def _evaluate_single_plan_call(
    *,
    planner,
    q_start_canon: np.ndarray,
    online_validator,
    target_spec,
    target_T: np.ndarray | None,
    held_src: str,
    qual_item: dict[str, Any],
    base_label: str,
    base_pose_w: tuple[float, float, float],
) -> dict[str, Any]:
    """对同一 (合格候选, 站位) 执行一次完整规划与完整 13B/C 口径审计，并记录尝试的翻转与耗时。"""
    ad = qual_item['adapted_obj']
    eff_flips: tuple[bool, ...] = qual_item['effective_allowed_flips']
    reproj = _check_world_reprojection(planner, base_pose_w, ad.grasp, eff_flips)

    t0 = time.perf_counter()
    plan = planner.plan(
        q_start_canon,
        ad.grasp,
        base_pose_w,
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
    dt_ms = (time.perf_counter() - t0) * 1000.0

    fstage = classify_self_plan_failure_stage(plan)
    ik_ok = bool(plan.q_grasp is not None)
    pv = _val_ok(plan.pregrasp_validation)
    av = _val_ok(plan.approach_validation)
    cv = _val_ok(plan.closing_validation)
    ev = _val_ok(plan.extract_validation)
    all_four_ok = bool(
        plan.valid
        and (pv is not False)
        and (av is not False)
        and (cv is not False)
        and (ev is not False)
        and bool(plan.held_object_checked)
    )
    flip_in_allowed = bool(plan.valid and (bool(plan.flipped_180) in eff_flips))
    eligible = bool(plan.valid and all_four_ok and flip_in_allowed)

    # Verify IK TCP world pose against fixed world grasp pose when IK succeeded
    ik_tcp_world_check = None
    if ik_ok and plan.q_grasp is not None:
        tcp_p, tcp_R = planner.ik.tcp_world_pose(base_pose_w, np.asarray(plan.q_grasp, dtype=np.float64), ad.grasp.tcp_offset_z_m)
        R_des = ad.grasp.rotation_matrix(flip_180=bool(plan.flipped_180))
        ik_pos_err_mm = float(np.linalg.norm(tcp_p - np.asarray(ad.grasp.grasp_center_w, dtype=np.float64))) * 1000.0
        ik_rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_des @ tcp_R.T))))
        ik_tcp_world_check = {
            'recomputed_tcp_pos_err_mm': round(ik_pos_err_mm, 4),
            'recomputed_tcp_rot_err_deg': round(ik_rot_err_deg, 4),
            'matches_planner_tcp_err': bool(
                abs(ik_pos_err_mm - float(plan.tcp_pos_err_m) * 1000.0) < 1e-3
                and abs(ik_rot_err_deg - float(plan.tcp_rot_err_deg)) < 1e-3
            ),
        }

    # Gather available external & self clearances across all checked validation stages
    val_objs = [
        v for v in (plan.pregrasp_validation, plan.approach_validation, plan.closing_validation, plan.extract_validation)
        if v is not None
    ]
    overall_ext_mm = (
        round(min(float(v.min_external_clearance_m) for v in val_objs) * 1000.0, 3)
        if val_objs else None
    )
    overall_self_mm = (
        round(min(float(v.min_self_clearance_m) for v in val_objs) * 1000.0, 3)
        if val_objs else None
    )

    return {
        'pre_rank': int(qual_item['pre_rank']),
        'candidate_id': str(qual_item['candidate_id']),
        'raw_index': int(qual_item['raw_index']),
        'raw_rank': int(qual_item['raw_rank']),
        'raw_quality_score': qual_item['raw_quality_score'],
        'base_label': str(base_label),
        'base_pose_w': _round_vec(base_pose_w, 6),
        'allowed_flips_input': [bool(x) for x in eff_flips],
        # GraspPlanner6D.plan() iterates through every element of allowed_flips without breaking across flips.
        'flips_actually_attempted': [bool(x) for x in eff_flips],
        'world_reprojection_check': reproj,
        'ik_feasible': ik_ok,
        'plan_valid': bool(plan.valid),
        'failure_stage': str(fstage),
        'plan_reason': str(plan.reason),
        'selected_flip_180': (bool(plan.flipped_180) if ik_ok else None),
        'selected_flip_in_allowed': flip_in_allowed if plan.valid else None,
        'tcp_pos_err_mm': (round(float(plan.tcp_pos_err_m) * 1000.0, 3) if ik_ok else None),
        'tcp_rot_err_deg': (round(float(plan.tcp_rot_err_deg), 3) if ik_ok else None),
        'min_joint_margin_deg': (round(float(plan.min_joint_margin_deg), 3) if ik_ok else None),
        'sigma_min_6d': (round(float(plan.sigma_min_6d), 5) if ik_ok else None),
        'ik_tcp_world_check': ik_tcp_world_check,
        'stage_validations': {
            'pregrasp': _val_summary(plan.pregrasp_validation),
            'approach_l4_aggregate': _val_summary(plan.approach_validation),
            'closing_sweep': _val_summary(plan.closing_validation),
            'extract_with_held_object': _val_summary(plan.extract_validation),
        },
        'held_object_checked': bool(plan.held_object_checked),
        'held_object_proxy_source': str(plan.held_object_proxy_source),
        'all_four_obb_checks_valid': all_four_ok,
        'overall_min_external_clearance_mm': overall_ext_mm,
        'overall_min_self_clearance_mm': overall_self_mm,
        'eligible_for_physical_submission': eligible,
        'plan_time_ms': round(dt_ms, 3),
        'physical_executed': None,
        'physical_success': None,
    }


def _summarize_strategy_sequence(
    strategy_name: str,
    seq: list[tuple[int, str]],
    call_cache: dict[tuple[int, str], dict[str, Any]],
    *,
    limit_calls: int | None = None,
) -> dict[str, Any]:
    sub = seq[:limit_calls] if limit_calls is not None else seq
    records = [call_cache[k] for k in sub]
    elig_recs = [r for r in records if r['eligible_for_physical_submission'] is True]
    first_idx = None
    first_rec = None
    for idx, r in enumerate(records, 1):
        if r['eligible_for_physical_submission'] is True:
            first_idx = idx
            first_rec = r
            break

    distinct_cids: list[str] = []
    for r in elig_recs:
        if r['candidate_id'] not in distinct_cids:
            distinct_cids.append(r['candidate_id'])

    fail_counts = Counter(
        r['failure_stage'] for r in records if not r['eligible_for_physical_submission']
    )
    ext_clearances = [r['overall_min_external_clearance_mm'] for r in elig_recs if r['overall_min_external_clearance_mm'] is not None]
    margins = [r['min_joint_margin_deg'] for r in elig_recs if r['min_joint_margin_deg'] is not None]

    return {
        'strategy': strategy_name,
        'n_calls': len(records),
        'found_any_solution': bool(len(elig_recs) > 0),
        'first_solution_call_index': first_idx,
        'first_solution_candidate_id': (first_rec['candidate_id'] if first_rec else None),
        'first_solution_base': (first_rec['base_label'] if first_rec else None),
        'first_solution_selected_flip_180': (first_rec['selected_flip_180'] if first_rec else None),
        'first_solution_min_ext_clearance_mm': (first_rec['overall_min_external_clearance_mm'] if first_rec else None),
        'first_solution_min_joint_margin_deg': (first_rec['min_joint_margin_deg'] if first_rec else None),
        'n_eligible_calls': len(elig_recs),
        'n_distinct_eligible_candidates': len(distinct_cids),
        'eligible_pairs': [
            {
                'call_index': i,
                'pre_rank': r['pre_rank'],
                'candidate_id': r['candidate_id'],
                'base_label': r['base_label'],
                'selected_flip_180': r['selected_flip_180'],
                'overall_min_external_clearance_mm': r['overall_min_external_clearance_mm'],
                'min_joint_margin_deg': r['min_joint_margin_deg'],
                'plan_time_ms': r['plan_time_ms'],
            }
            for i, r in enumerate(records, 1)
            if r['eligible_for_physical_submission'] is True
        ],
        'distinct_eligible_candidate_ids': distinct_cids,
        'best_overall_min_ext_clearance_mm': (max(ext_clearances) if ext_clearances else None),
        'best_min_joint_margin_deg': (max(margins) if margins else None),
        'total_plan_time_ms': round(sum(float(r['plan_time_ms']) for r in records), 3),
        'failure_stage_counts': dict(sorted(fail_counts.items())),
        'physical_executed': None,
        'physical_success': None,
    }


def _build_top4_paired_comparisons(
    top_k_ranks: list[int],
    call_cache: dict[tuple[int, str], dict[str, Any]],
) -> dict[str, Any]:
    """原位 b0 前 4 个合格候选分别与 b1、b2、b3 逐个配对：列新增、丢失、共同可行（区分同抓姿同翻转 vs 仅换翻转）及状态变化。"""
    out: dict[str, Any] = {}
    for blabel in ('b1', 'b2', 'b3'):
        gained_ids: list[str] = []
        lost_ids: list[str] = []
        common_ids: list[str] = []
        common_same_flip_ids: list[str] = []
        common_flip_changed_ids: list[str] = []
        both_infeasible_ids: list[str] = []
        per_candidate_pairs: list[dict[str, Any]] = []

        for rk in top_k_ranks:
            r0 = call_cache[(rk, 'b0')]
            ri = call_cache[(rk, blabel)]
            cid = r0['candidate_id']
            ok0 = bool(r0['eligible_for_physical_submission'])
            oki = bool(ri['eligible_for_physical_submission'])

            if (not ok0) and oki:
                rel_cat = 'gained'
                gained_ids.append(cid)
            elif ok0 and (not oki):
                rel_cat = 'lost'
                lost_ids.append(cid)
            elif ok0 and oki:
                common_ids.append(cid)
                if r0['selected_flip_180'] == ri['selected_flip_180']:
                    rel_cat = 'common_same_grasp_same_flip'
                    common_same_flip_ids.append(cid)
                else:
                    rel_cat = 'common_same_grasp_flip_changed_only'
                    common_flip_changed_ids.append(cid)
            else:
                rel_cat = 'both_infeasible'
                both_infeasible_ids.append(cid)

            delta_ext = (
                round(ri['overall_min_external_clearance_mm'] - r0['overall_min_external_clearance_mm'], 3)
                if (ok0 and oki and r0['overall_min_external_clearance_mm'] is not None and ri['overall_min_external_clearance_mm'] is not None)
                else None
            )
            delta_margin = (
                round(ri['min_joint_margin_deg'] - r0['min_joint_margin_deg'], 3)
                if (ok0 and oki and r0['min_joint_margin_deg'] is not None and ri['min_joint_margin_deg'] is not None)
                else None
            )

            per_candidate_pairs.append({
                'pre_rank': rk,
                'candidate_id': cid,
                'paired_category': rel_cat,
                'b0_eligible': ok0,
                'b0_failure_stage': r0['failure_stage'],
                'b0_selected_flip_180': r0['selected_flip_180'],
                'b0_min_ext_clearance_mm': r0['overall_min_external_clearance_mm'],
                'b0_min_joint_margin_deg': r0['min_joint_margin_deg'],
                'bi_eligible': oki,
                'bi_failure_stage': ri['failure_stage'],
                'bi_plan_reason': ri['plan_reason'],
                'bi_selected_flip_180': ri['selected_flip_180'],
                'bi_min_ext_clearance_mm': ri['overall_min_external_clearance_mm'],
                'bi_min_joint_margin_deg': ri['min_joint_margin_deg'],
                'stage_changed': (r0['failure_stage'] != ri['failure_stage']),
                'ik_status_changed': (r0['ik_feasible'] != ri['ik_feasible']),
                'delta_min_ext_clearance_mm': delta_ext,
                'delta_min_joint_margin_deg': delta_margin,
            })

        out[f'b0_vs_{blabel}'] = {
            'n_paired_candidates': len(top_k_ranks),
            'gained_ids': gained_ids,
            'lost_ids': lost_ids,
            'common_feasible_ids': common_ids,
            'common_same_grasp_same_flip_ids': common_same_flip_ids,
            'common_same_grasp_flip_changed_only_ids': common_flip_changed_ids,
            'both_infeasible_ids': both_infeasible_ids,
            'per_candidate_pairs': per_candidate_pairs,
        }
    return out


def _run_group(
    *,
    group_id: str,
    role: str,
    case_id: str,
    mb_case_id: str | None,
    method_id: str,
    cache_path: Path | None = None,
    expected_cache_method: str | None = None,
    expected_ref_b0_eligible: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """执行单组固定观测实验：返回 (input_audit, full_details, summary)。"""
    case_dir = OBS_V1_ROOT / case_id
    case = load_online_observation_case(case_dir, max_views=2, strict_view_count=True)
    built = build_fusion_and_obs_from_replay(case)
    obs = built['obs']
    online_validator = built['online_validator']
    assert not online_validator.has_dynamic_scene_gt_shapes(), f'GT leak in online_validator for {group_id}'

    views_used = [v.view_name for v in case.views]
    lg_stats = obs.local_grid.summary_stats() if obs.local_grid is not None else None
    obs_shapes_meta = [
        {
            'path': s['path'],
            'local_min': [round(float(x), 4) for x in s['local_min']],
            'local_max': [round(float(x), 4) for x in s['local_max']],
        }
        for s in online_validator.scene_shapes
        if 'Observed' in str(s.get('path', ''))
    ]

    # 1) Input provenance & generator construction
    gen_params: dict[str, Any] = {}
    if method_id == 'cached_proposals_readonly':
        assert cache_path is not None
        gen_params = {
            'cache_path': str(cache_path),
            'case_id': case_id,
            'n_views': 2,
            'expected_method': expected_cache_method,
            'expected_views': views_used,
            'expected_base_pose_w': case.base_pose_w,
        }

    planner_ad = create_grasp_planner('self_grasp_planner_6d', table_height_m=float(obs.floor_z_m))
    planner = planner_ad.planner
    adapter = GripperFrameAdapter()

    cache_meta_audit: dict[str, Any] | None = None
    try:
        gen = create_grasp_generator(method_id, **gen_params)
        t_gen0 = time.perf_counter()
        proposals = gen.generate(obs)
        gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 3)
    except (ModuleConfigError, ValueError, FileNotFoundError) as exc:
        err_msg = str(exc)
        input_audit = {
            'group_id': group_id,
            'role': role,
            'status': 'skipped_source_mismatch',
            'error': err_msg,
        }
        return input_audit, {'group_id': group_id, 'status': 'skipped_source_mismatch', 'error': err_msg}, input_audit

    if hasattr(gen, 'last_entry_meta'):
        lm = dict(gen.last_entry_meta)
        eb = lm.get('base_pose_w')
        dpos = math.hypot(float(eb[0]) - float(case.base_pose_w[0]), float(eb[1]) - float(case.base_pose_w[1])) if eb else None
        dyaw = abs(math.atan2(math.sin(float(eb[2]) - float(case.base_pose_w[2])), math.cos(float(eb[2]) - float(case.base_pose_w[2])))) if eb else None
        cache_meta_audit = {
            'cache_path': str(cache_path.relative_to(ROOT)) if cache_path else None,
            'cache_sha256': _sha256_file(cache_path) if cache_path else None,
            'entry_case_id': lm.get('case_id'),
            'entry_n_views': lm.get('n_views'),
            'entry_method': lm.get('entry_method'),
            'entry_version': lm.get('version'),
            'entry_base_pose_w': _round_vec(eb, 6),
            'base_pose_diff_vs_obs_m': (round(dpos, 9) if dpos is not None else None),
            'base_pose_diff_vs_obs_rad': (round(dyaw, 9) if dyaw is not None else None),
            'n_raw_entries': lm.get('n_raw_entries'),
            'n_returned': lm.get('n_returned'),
            'proposal_frame_ids': sorted({p.frame_id for p in proposals}),
            'proposal_units': sorted({p.units for p in proposals}),
            'gripper_conventions': sorted({p.gripper_convention for p in proposals}),
            'verified_fields': lm.get('verified_fields'),
            'unverifiable_fields': lm.get('unverifiable_fields'),
            'adapted_grasp_consistency_vs_live_adapter': _audit_cache_adapted_consistency(
                cache_path, case_id, 2, proposals, obs, planner
            ) if cache_path else None,
        }

    # 2) Construct hypothetical bases (for main groups) or b0 only (for calibration controls)
    bases_map, bases_audit = _construct_bases_for_case(case, mb_case_id, online_validator)

    input_audit = {
        'group_id': group_id,
        'role': role,
        'status': 'inputs_verified',
        'obs_source': {
            'case_dir': str(case_dir.relative_to(ROOT)),
            'online_meta_sha256': _sha256_file(case_dir / 'online_meta.json'),
            'case_id': case.case_id,
            'scene_name': case.scene_name,
            'scene_version': case.scene_version,
            'seed': int(case.seed),
            'target_class': case.target_class,
            'retract_mode': case.retract_mode,
            'floor_z_m': float(case.floor_z_m),
            'shelf_front_edge_x': float(case.shelf_front_edge_x),
            'shelf_clearance_m': float(case.shelf_clearance_m),
            'mask_source': case.mask_source,
            'depth_unit': case.depth_unit,
            'camera_frame_convention': case.camera_frame_convention,
            'n_views': len(case.views),
            'views_used': views_used,
            'obs_base_pose_w': _round_vec(case.base_pose_w, 6),
            'per_view_base_poses_w': [
                {'view_index': v.view_index, 'view_name': v.view_name, 'base_pose_w': _round_vec(v.base_pose_w, 6)}
                for v in case.views
            ],
            'q_start_canon': _round_vec(case.q_start_canon, 6),
            'obs_unverifiable_fields': list(case.unverifiable_fields),
            'fused_target_points_count': int(len(obs.target_points_w)),
            'fused_obstacle_points_count': int(len(obs.obstacle_points_w)),
            'observed_obstacle_clusters': obs_shapes_meta,
            'local_grid_stats': lg_stats,
            'fusion_timings_ms': built['timings_ms'],
        },
        'proposal_source': {
            'method_id': method_id,
            'resolved_source_methods': sorted({p.source_method for p in proposals}),
            'n_raw_proposals': len(proposals),
            'generation_time_ms': gen_ms,
            'proposal_frame_ids': sorted({p.frame_id for p in proposals}),
            'proposal_units': sorted({p.units for p in proposals}),
            'gripper_conventions': sorted({p.gripper_convention for p in proposals}),
            'cache_audit': cache_meta_audit,
        },
        'base_poses_audit': bases_audit,
    }

    # 3) Official four-stage evaluation at b0 (budget 16) as strict reference cross-check
    ev_ref_b0 = evaluate_proposals_four_stages(
        proposals,
        obs,
        adapter=adapter,
        planner=planner,
        validator=online_validator,
        q_plan_start=case.q_start_canon,
        k_plan_budget=K_PLAN_BUDGET,
        rm4d=None,
        rm4d_min_threshold=None,
        use_method_raw_score_order=True,
        enable_online_gripper_target_check=True,
        require_held_object_check=True,
        check_closing_sweep=True,
    )

    # 4) Fixed single-pass prefilter with full Stage 1 & Stage 2 granularity
    target_spec, target_T, held_src = _resolve_held_proxy(obs)
    candidate_rows: list[dict[str, Any]] = []
    qualified_items: list[tuple[float, int, dict[str, Any]]] = []

    # Sequential funnel counters matching exact gate order:
    # raw -> adapted -> l1_width -> l1_opening -> l1_fingertip_z (= l1_pass)
    # -> online_palm -> online_finger_approach -> online_closing_obs -> prefilter_pass (eff_flips non-empty)
    f_raw = len(proposals)
    f_adapt = 0
    f_l1_width = 0
    f_l1_opening = 0
    f_l1_pass = 0
    f_palm = 0
    f_finger = 0
    f_closing = 0
    f_prefilter = 0
    first_rej_counter: Counter[str] = Counter()

    for raw_idx, prop in enumerate(proposals):
        ad = adapter.adapt(prop, obs, planner=planner)
        prop_flips = tuple(bool(x) for x in prop.metadata.get('allowed_flips', (False, True)))

        # Detailed L1 sub-checks (mirrors GraspPlanner6D.check_geometry_applicable without modifying it)
        l1_width_ok = None
        l1_open_ok = None
        l1_tip_z_ok = None
        col_diag: dict[str, Any] | None = None
        if ad.adapted_ok and ad.grasp is not None:
            f_adapt += 1
            g = ad.grasp
            l1_width_ok = bool(g.grasp_width_m <= MAX_SAFE_GRASP_WIDTH_M)
            pre_open = g.resolved_pregrasp_opening_m()
            l1_open_ok = bool(pre_open >= g.grasp_width_m + MIN_PREGRASP_OPENING_CLEARANCE_M - 1e-6)
            tip_z = float(g.fingertip_center_w()[2])
            l1_tip_z_ok = bool(tip_z >= float(obs.floor_z_m) + 0.006)
            if l1_width_ok:
                f_l1_width += 1
                if l1_open_ok:
                    f_l1_opening += 1
            # Compute online collision diagnostics even if L1 failed for transparent failure visibility
            col_diag = check_adapted_grasp_online_collisions(g, obs, allowed_flips=prop_flips)

        if not ad.adapted_ok:
            pre_pass = False
            first_rej = str(ad.reject_reason)
            eff_flips: tuple[bool, ...] = ()
        elif not ad.l1_ok:
            pre_pass = False
            rk_l1 = str(ad.l1_reason).split('(')[0]
            first_rej = f'L1:{rk_l1}'
            eff_flips = ()
        else:
            f_l1_pass += 1
            assert col_diag is not None
            if col_diag['palm_ok']:
                f_palm += 1
                if col_diag['finger_approach_ok']:
                    f_finger += 1
                    if col_diag['closing_obs_ok']:
                        f_closing += 1
            if col_diag['ok']:
                f_prefilter += 1
                pre_pass = True
                first_rej = None
                eff_flips = tuple(bool(x) for x in col_diag['allowed_flips'])
            else:
                pre_pass = False
                first_rej = str(col_diag['reject_reason'])
                eff_flips = ()

        if not pre_pass and first_rej is not None:
            first_rej_counter[first_rej] += 1

        row = {
            'candidate_id': str(prop.candidate_id),
            'raw_index': int(raw_idx),
            'raw_rank': int(prop.metadata.get('raw_rank', raw_idx + 1)),
            'raw_quality_score': (round(float(prop.raw_quality_score), 6) if prop.raw_quality_score is not None else None),
            'pre_rank': None,
            'world_grasp_center_m': _round_vec(ad.world_grasp_center, 5),
            'world_approach_dir': _round_vec(ad.world_approach_dir, 5),
            'world_closing_dir': _round_vec(ad.world_closing_dir, 5),
            'grasp_width_mm': (
                round(float(ad.grasp.grasp_width_m) * 1000.0, 3)
                if ad.grasp is not None else round(float(prop.predicted_width_m) * 1000.0, 3)
            ),
            'pregrasp_opening_mm': (
                round(float(ad.grasp.resolved_pregrasp_opening_m()) * 1000.0, 3)
                if ad.grasp is not None else None
            ),
            'tcp_offset_z_m': (round(float(ad.grasp.tcp_offset_z_m), 5) if ad.grasp is not None else None),
            'pregrasp_backoff_m': (round(float(ad.grasp.pregrasp_backoff_m), 4) if ad.grasp is not None else None),
            'extract_clear_x_m': (round(float(ad.grasp.extract_clear_x_m), 4) if ad.grasp is not None else None),
            'proposal_allowed_flips': [bool(x) for x in prop_flips],
            'effective_allowed_flips': [bool(x) for x in eff_flips],
            'stage1_raw_generated': True,
            'stage2_adapted_ok': bool(ad.adapted_ok),
            'adapt_reject_reason': str(ad.reject_reason),
            'l1_width_ok': l1_width_ok,
            'l1_pregrasp_opening_ok': l1_open_ok,
            'l1_fingertip_z_ok': l1_tip_z_ok,
            'stage2_l1_ok': bool(ad.adapted_ok and ad.l1_ok),
            'l1_reason': str(ad.l1_reason),
            'online_col_palm_ok': (bool(col_diag['palm_ok']) if col_diag is not None else None),
            'palm_gap_mm': (col_diag['palm_gap_mm'] if col_diag is not None else None),
            'palm_target_hits': (int(col_diag['palm_target_hits']) if col_diag is not None else None),
            'online_col_finger_approach_ok': (bool(col_diag['finger_approach_ok']) if col_diag is not None else None),
            'finger_approach_target_hits': (int(col_diag['finger_approach_target_hits']) if col_diag is not None else None),
            'online_col_closing_obs_ok': (bool(col_diag['closing_obs_ok']) if col_diag is not None else None),
            'closing_obs_hits': (int(col_diag['closing_obs_hits']) if col_diag is not None else None),
            'expected_clamping_target_points': (int(col_diag['expected_clamping_target_points']) if col_diag is not None else None),
            'stage2_online_col_ok': bool(col_diag is not None and col_diag['ok']),
            'online_col_reject_reason': (str(col_diag['reject_reason']) if col_diag is not None else None),
            'stage2_prefilter_pass': pre_pass,
            'first_reject_reason': first_rej,
        }
        candidate_rows.append(row)
        if pre_pass:
            rank_score = float(prop.raw_quality_score) if prop.raw_quality_score is not None else 0.0
            qualified_items.append((
                rank_score,
                raw_idx,
                {
                    'candidate_id': str(prop.candidate_id),
                    'raw_index': int(raw_idx),
                    'raw_rank': int(prop.metadata.get('raw_rank', raw_idx + 1)),
                    'raw_quality_score': row['raw_quality_score'],
                    'adapted_obj': ad,
                    'effective_allowed_flips': eff_flips,
                },
            ))

    # Stable descending sort matching evaluate_proposals_four_stages
    qualified_items.sort(key=lambda x: -x[0])
    qualified_ranked: list[dict[str, Any]] = []
    for rk, (_, ridx, item) in enumerate(qualified_items, 1):
        candidate_rows[ridx]['pre_rank'] = int(rk)
        item['pre_rank'] = int(rk)
        qualified_ranked.append(item)

    # Verify exact match of Stage 1 & Stage 2 counts and reject reasons vs official evaluate_proposals_four_stages
    assert f_raw == int(ev_ref_b0.n_stage1_raw_proposals)
    assert f_adapt == int(ev_ref_b0.n_stage2_adapted_ok)
    assert f_l1_pass == int(ev_ref_b0.n_stage2_l1_pass)
    assert f_prefilter == int(ev_ref_b0.n_stage2_prefilter_pass)
    assert dict(sorted(first_rej_counter.items())) == dict(sorted(ev_ref_b0.stage2_reject_reasons.items())), (
        f'Stage2 reject mismatch on {group_id}: {dict(first_rej_counter)} vs {ev_ref_b0.stage2_reject_reasons}'
    )

    if f_prefilter == 0:
        if f_raw == 0:
            earliest_bottleneck = 'stage1_raw_generation_empty'
        elif f_adapt == 0:
            earliest_bottleneck = 'stage2_adapter_all_rejected'
        elif f_l1_width == 0:
            earliest_bottleneck = 'stage2_l1_width_exceeds_80mm'
        elif f_l1_opening == 0:
            earliest_bottleneck = 'stage2_l1_pregrasp_opening_insufficient'
        elif f_l1_pass == 0:
            earliest_bottleneck = 'stage2_l1_fingertip_z_too_close_to_floor'
        elif f_palm == 0:
            earliest_bottleneck = 'stage2_online_col_palm_hits_target'
        elif f_finger == 0:
            earliest_bottleneck = 'stage2_online_col_finger_early_hit_target'
        elif f_closing == 0:
            earliest_bottleneck = 'stage2_online_col_closing_hits_obstacle'
        else:
            earliest_bottleneck = 'stage2_online_col_combined_flip_conflict'
    else:
        earliest_bottleneck = None

    prefilter_funnel = {
        'n_stage1_raw_generated': f_raw,
        'n_stage2_adapted_ok': f_adapt,
        'n_stage2_l1_width_ok': f_l1_width,
        'n_stage2_l1_opening_ok': f_l1_opening,
        'n_stage2_l1_pass': f_l1_pass,
        'n_stage2_after_l1_palm_ok': f_palm,
        'n_stage2_after_l1_palm_finger_ok': f_finger,
        'n_stage2_after_l1_palm_finger_closing_ok': f_closing,
        'n_stage2_prefilter_pass': f_prefilter,
        'first_reject_reasons': dict(sorted(first_rej_counter.items())),
        'earliest_prefilter_bottleneck': earliest_bottleneck,
        'held_object_proxy_source': held_src,
        'matches_official_four_stage_prefilter': True,
    }

    # 5) Stop immediately if zero qualified candidates!
    if f_prefilter == 0:
        summary = {
            'group_id': group_id,
            'role': role,
            'case_id': case_id,
            'method_id': method_id,
            'comparable': False,
            'status': 'no_qualified_candidates_cannot_compare_bases',
            'prefilter_funnel': prefilter_funnel,
            'unique_plan_calls_executed': 0,
            'strategy_a': None,
            'strategy_b': None,
            'top4_paired_comparisons': None,
            'matches_official_four_stage_b0': (int(ev_ref_b0.n_stage3_entered_plan) == 0 and int(ev_ref_b0.n_stage3_plan_feasible) == 0),
            'physical_executed': None,
            'physical_success': None,
        }
        details = {
            'group_id': group_id,
            'role': role,
            'status': 'no_qualified_candidates_cannot_compare_bases',
            'prefilter_funnel': prefilter_funnel,
            'candidates': candidate_rows,
            'unique_plan_calls': [],
        }
        return input_audit, details, summary

    # 6) Pre-fixed planning sequences (no adaptive selection/reordering/padding!)
    n_qual = len(qualified_ranked)
    seq_a = [(rk, 'b0') for rk in range(1, min(K_PLAN_BUDGET, n_qual) + 1)]
    if role == 'calibration_control':
        seq_b: list[tuple[int, str]] = []
    else:
        assert all(bl in bases_map for bl in BASE_LABELS), f'Missing constructed bases for {group_id}'
        top_k_b = min(STRATEGY_B_TOP_K_CANDIDATES, n_qual)
        seq_b = [(rk, bl) for rk in range(1, top_k_b + 1) for bl in BASE_LABELS]

    # Build deterministic union of unique (pre_rank, base_label) calls
    unique_keys: list[tuple[int, str]] = []
    seen_keys: set[tuple[int, str]] = set()
    for key in (*seq_a, *seq_b):
        if key not in seen_keys:
            seen_keys.add(key)
            unique_keys.append(key)
    assert len(unique_keys) <= 28, f'Exceeded max 28 unique calls on {group_id}: {len(unique_keys)}'

    call_cache: dict[tuple[int, str], dict[str, Any]] = {}
    unique_plan_records: list[dict[str, Any]] = []
    for key in unique_keys:
        rk, blabel = key
        rec = _evaluate_single_plan_call(
            planner=planner,
            q_start_canon=case.q_start_canon,
            online_validator=online_validator,
            target_spec=target_spec,
            target_T=target_T,
            held_src=held_src,
            qual_item=qualified_ranked[rk - 1],
            base_label=blabel,
            base_pose_w=bases_map[blabel],
        )
        call_cache[key] = rec
        unique_plan_records.append(rec)

    # Cross-check Strategy A (b0, budget 16) against official evaluate_proposals_four_stages!
    a_full = _summarize_strategy_sequence('A_inplace_b0_top16', seq_a, call_cache)
    ref_ids = [it.adapted.proposal.candidate_id for it in ev_ref_b0.planned_feasible]
    matches_ref_b0 = (
        a_full['n_calls'] == int(ev_ref_b0.n_stage3_entered_plan)
        and a_full['n_eligible_calls'] == int(ev_ref_b0.n_stage3_plan_feasible)
        and a_full['distinct_eligible_candidate_ids'] == ref_ids
        and a_full['failure_stage_counts'] == dict(sorted(ev_ref_b0.stage3_failure_stages.items()))
    )
    assert matches_ref_b0, (
        f'Strategy A vs official evaluate_proposals_four_stages mismatch on {group_id}: '
        f'a_full={a_full}, ref=({ev_ref_b0.n_stage3_entered_plan}, {ev_ref_b0.n_stage3_plan_feasible}, {ref_ids}, {ev_ref_b0.stage3_failure_stages})'
    )

    if expected_ref_b0_eligible is not None:
        if a_full['n_eligible_calls'] != int(expected_ref_b0_eligible):
            raise RuntimeError(
                f'Calibration mismatch on {group_id}: got eligible={a_full["n_eligible_calls"]}, '
                f'expected reference={expected_ref_b0_eligible}. Stopping without tuning.'
            )

    if role == 'calibration_control':
        summary = {
            'group_id': group_id,
            'role': role,
            'case_id': case_id,
            'method_id': method_id,
            'comparable': False,
            'status': 'calibration_passed',
            'expected_ref_b0_eligible': expected_ref_b0_eligible,
            'actual_b0_eligible': a_full['n_eligible_calls'],
            'prefilter_funnel': prefilter_funnel,
            'unique_plan_calls_executed': len(unique_plan_records),
            'strategy_a_b0_budget16': a_full,
            'matches_official_four_stage_b0': matches_ref_b0,
            'physical_executed': None,
            'physical_success': None,
        }
    else:
        n_a = len(seq_a)
        n_b = len(seq_b)
        n_common = min(n_a, n_b)
        b_full = _summarize_strategy_sequence('B_cand_first_top4_x_4bases', seq_b, call_cache)
        a_common = _summarize_strategy_sequence('A_inplace_b0_top16', seq_a, call_cache, limit_calls=n_common)
        b_common = _summarize_strategy_sequence('B_cand_first_top4_x_4bases', seq_b, call_cache, limit_calls=n_common)
        top_k_ranks = list(range(1, min(STRATEGY_B_TOP_K_CANDIDATES, n_qual) + 1))
        paired = _build_top4_paired_comparisons(top_k_ranks, call_cache)

        summary = {
            'group_id': group_id,
            'role': role,
            'case_id': case_id,
            'method_id': method_id,
            'comparable': True,
            'status': 'compared',
            'prefilter_funnel': prefilter_funnel,
            'unique_plan_calls_executed': len(unique_plan_records),
            'call_counts': {
                'n_qualified_available': n_qual,
                'strategy_a_actual_calls': n_a,
                'strategy_b_actual_calls': n_b,
                'common_calls': n_common,
                'shared_overlap_calls': min(STRATEGY_B_TOP_K_CANDIDATES, n_qual),
                'budget_cap': K_PLAN_BUDGET,
                'shortfall_padded': False,
            },
            'at_common_calls': {
                'n_common_calls': n_common,
                'strategy_a': a_common,
                'strategy_b': b_common,
            },
            'within_full_budget': {
                'strategy_a': a_full,
                'strategy_b': b_full,
            },
            'top4_paired_comparisons': paired,
            'matches_official_four_stage_b0': matches_ref_b0,
            'physical_executed': None,
            'physical_success': None,
        }

    details = {
        'group_id': group_id,
        'role': role,
        'status': summary['status'],
        'prefilter_funnel': prefilter_funnel,
        'strategy_a_sequence': [{'call_index': i, 'pre_rank': r, 'base_label': b} for i, (r, b) in enumerate(seq_a, 1)],
        'strategy_b_sequence': [{'call_index': i, 'pre_rank': r, 'base_label': b} for i, (r, b) in enumerate(seq_b, 1)],
        'candidates': candidate_rows,
        'unique_plan_calls': unique_plan_records,
    }
    return input_audit, details, summary


def main() -> None:
    ap = argparse.ArgumentParser(description='exp14: Fixed-observation in-place search (A) vs multi-base allocation (B)')
    ap.add_argument('--out-dir', type=Path, required=True, help='New output directory (refuses to overwrite existing non-empty dir)')
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    target_files = (
        'exp14_config_and_inputs.json',
        'exp14_candidates_and_plans.json',
        'exp14_summary.json',
        'manifest.sha256',
    )
    existing = [fn for fn in target_files if (out_dir / fn).exists()]
    if existing:
        raise FileExistsError(f'Refusing to overwrite existing output artifacts {existing} in {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all0 = time.perf_counter()
    now_str = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    print(f'[exp14] Start time (Asia/Shanghai): {now_str}')
    print(f'[exp14] Output dir: {out_dir}')

    # Step 1: Calibration controls at b0 (budget 16) — MUST match 8 and 1 before running main groups!
    calibration_specs = [
        dict(
            group_id='cal_C02_2v_offcenter',
            role='calibration_control',
            case_id='C02_shelf_simple_box',
            mb_case_id=None,
            method_id='offcenter_analytical',
            cache_path=None,
            expected_cache_method=None,
            expected_ref_b0_eligible=8,
        ),
        dict(
            group_id='cal_C08_2v_edgegrasp_cached',
            role='calibration_control',
            case_id='C08_shelf_mug_handle_back',
            mb_case_id=None,
            method_id='cached_proposals_readonly',
            cache_path=EDGEGRASP_CACHE,
            expected_cache_method='edgegrasp_std',
            expected_ref_b0_eligible=1,
        ),
    ]

    main_specs = [
        dict(
            group_id='C06_2v_offcenter',
            role='main_comparison',
            case_id='C06_shelf_mug_handle_side',
            mb_case_id='C06_shelf_mug_handle_side_multibase',
            method_id='offcenter_analytical',
            cache_path=None,
            expected_cache_method=None,
            expected_ref_b0_eligible=None,
        ),
        dict(
            group_id='C06_2v_edgegrasp_cached',
            role='main_comparison',
            case_id='C06_shelf_mug_handle_side',
            mb_case_id='C06_shelf_mug_handle_side_multibase',
            method_id='cached_proposals_readonly',
            cache_path=EDGEGRASP_CACHE,
            expected_cache_method='edgegrasp_std',
            expected_ref_b0_eligible=None,
        ),
        dict(
            group_id='C10_2v_offcenter',
            role='main_comparison',
            case_id='C10_shelf_pudding_corridor_neighbor',
            mb_case_id='C10_shelf_pudding_corridor_neighbor_multibase',
            method_id='offcenter_analytical',
            cache_path=None,
            expected_cache_method=None,
            expected_ref_b0_eligible=None,
        ),
        dict(
            group_id='C10_2v_edgegrasp_cached',
            role='main_comparison',
            case_id='C10_shelf_pudding_corridor_neighbor',
            mb_case_id='C10_shelf_pudding_corridor_neighbor_multibase',
            method_id='cached_proposals_readonly',
            cache_path=EDGEGRASP_CACHE,
            expected_cache_method='edgegrasp_std',
            expected_ref_b0_eligible=None,
        ),
    ]

    inputs_by_group: dict[str, Any] = {}
    details_by_group: dict[str, Any] = {}
    cal_summaries: list[dict[str, Any]] = []
    main_summaries: list[dict[str, Any]] = []

    print('[exp14] === Step 1: Running b0 calibration controls (C02 analytical -> 8, C08 edgegrasp cache -> 1) ===')
    for spec in calibration_specs:
        inp, det, summ = _run_group(**spec)
        gid = spec['group_id']
        inputs_by_group[gid] = inp
        details_by_group[gid] = det
        cal_summaries.append(summ)
        pf = summ['prefilter_funnel']
        print(
            f"  [CAL PASS] {gid}: raw={pf['n_stage1_raw_generated']}, adapt={pf['n_stage2_adapted_ok']}, "
            f"l1={pf['n_stage2_l1_pass']}, prefilter={pf['n_stage2_prefilter_pass']}, "
            f"entered={summ['strategy_a_b0_budget16']['n_calls']}, "
            f"eligible={summ['actual_b0_eligible']} (ref={summ['expected_ref_b0_eligible']}), "
            f"ids={summ['strategy_a_b0_budget16']['distinct_eligible_candidate_ids']}"
        )

    print('[exp14] === Step 2: Running C06 & C10 main comparisons (Strategy A vs Strategy B) ===')
    for spec in main_specs:
        inp, det, summ = _run_group(**spec)
        gid = spec['group_id']
        inputs_by_group[gid] = inp
        details_by_group[gid] = det
        main_summaries.append(summ)
        pf = summ['prefilter_funnel']
        if not summ['comparable']:
            print(
                f"  [NO COMPARE] {gid}: raw={pf['n_stage1_raw_generated']}, adapt={pf['n_stage2_adapted_ok']}, "
                f"l1={pf['n_stage2_l1_pass']}, prefilter={pf['n_stage2_prefilter_pass']}, "
                f"bottleneck={pf['earliest_prefilter_bottleneck']}, rej={pf['first_reject_reasons']}"
            )
        else:
            sa = summ['within_full_budget']['strategy_a']
            sb = summ['within_full_budget']['strategy_b']
            print(
                f"  [COMPARED] {gid}: raw={pf['n_stage1_raw_generated']}, adapt={pf['n_stage2_adapted_ok']}, "
                f"l1={pf['n_stage2_l1_pass']}, prefilter={pf['n_stage2_prefilter_pass']}, "
                f"unique_calls={summ['unique_plan_calls_executed']} | "
                f"A({sa['n_calls']}): elig_calls={sa['n_eligible_calls']}, distinct={sa['n_distinct_eligible_candidates']}, "
                f"first={sa['first_solution_call_index']}, dt={sa['total_plan_time_ms']:.1f}ms | "
                f"B({sb['n_calls']}): elig_calls={sb['n_eligible_calls']}, distinct={sb['n_distinct_eligible_candidates']}, "
                f"first={sb['first_solution_call_index']}, dt={sb['total_plan_time_ms']:.1f}ms"
            )
            for pkey, pval in summ['top4_paired_comparisons'].items():
                print(
                    f"      {pkey}: gained={pval['gained_ids']}, lost={pval['lost_ids']}, "
                    f"common_same_flip={pval['common_same_grasp_same_flip_ids']}, "
                    f"common_flip_changed={pval['common_same_grasp_flip_changed_only_ids']}"
                )

    total_wall_s = round(time.perf_counter() - t_all0, 3)
    print(f'[exp14] Completed in {total_wall_s:.3f} s')

    c06_unk = inputs_by_group.get('C06_2v_offcenter', {}).get('obs_source', {}).get('local_grid_stats', {}).get('mv_local_unknown_ratio')
    c10_unk = inputs_by_group.get('C10_2v_offcenter', {}).get('obs_source', {}).get('local_grid_stats', {}).get('mv_local_unknown_ratio')

    config_and_inputs = {
        'schema': 'exp14_config_and_inputs_v1',
        'experiment_id': 'exp14_fixed_observation_base',
        'questions': ['Q4', 'Q7'],
        'study_type': 'small_sample_offline_cpu_exploration',
        'timestamp_shanghai': now_str,
        'git': _git_readonly_info(),
        'runtime_env': {
            'python': sys.version.split()[0],
            'platform': platform.platform(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'mode': 'cpu_offline_no_isaac_no_gpu',
        },
        'protocol': {
            'k_plan_budget': K_PLAN_BUDGET,
            'strategy_a': 'In-place b0: top-16 qualified candidates in original descending raw_quality_score order (no padding if <16).',
            'strategy_b': 'Candidate-first multi-base: top-4 qualified candidates each tried on [b0, b1, b2, b3] in order (<=16 calls, no padding).',
            'shared_call_cache_max_unique': 28,
            'planner': 'self_grasp_planner_6d',
            'planner_flags': {
                'early_exit': True,
                'require_held_object_check': True,
                'check_closing_sweep': True,
                'rm4d': None,
                'use_method_raw_score_order': True,
                'enable_online_gripper_target_check': True,
                'max_safe_grasp_width_m': MAX_SAFE_GRASP_WIDTH_M,
                'min_pregrasp_opening_clearance_m': MIN_PREGRASP_OPENING_CLEARANCE_M,
                'pregrasp_clearance_m': 0.005,
                'approach_clearance_m': 0.003,
                'extract_clearance_m': 0.003,
            },
            'se2_base_construction': 'b_i = b0 * inverse(v0) * v_i using only base_pose_w from multibase_replay_v1; zero multibase RGB/depth/mask ingested.',
        },
        'explicit_limitations': {
            'unknown_space': (
                f'All four base poses share the fixed dual-view obs_replay_v1 reconstruction '
                f'(C06 mv_local_unknown_ratio={c06_unk}, C10 mv_local_unknown_ratio={c10_unk}). '
                'No new observations are taken at b1..b3, and unobserved unknown voxels are NOT modeled as obstacles in online_validator.'
            ),
            'start_configuration': (
                'All four bases reuse the same fixed canonical stowed configuration q_start_canon; '
                'continuous arm transition from end-of-observation pose during base relocation is not modeled.'
            ),
            'base_reachability_and_drivability': (
                'b1..b3 are hypothetical target endpoints constructed via SE(2) relative transforms. '
                'Only endpoint static OBB clearance against known shelf fixtures and dual-view observed obstacles is verified; '
                'continuous floor path drivability, out-of-FOV floor obstacles, wheel slip, and travel time are NOT verified.'
            ),
            'physical_execution_untested': (
                'Offline CPU planning opportunity only. Physical execution, contact stability, slippage, neighbor disturbance, '
                'ineffective back-and-forth loops, and long-tail execution time are NOT tested (physical_executed=null, physical_success=null).'
            ),
        },
        'groups': inputs_by_group,
    }

    candidates_and_plans = {
        'schema': 'exp14_candidates_and_plans_v1',
        'experiment_id': 'exp14_fixed_observation_base',
        'timestamp_shanghai': now_str,
        'groups': details_by_group,
    }

    summary_payload = {
        'schema': 'exp14_summary_v1',
        'experiment_id': 'exp14_fixed_observation_base',
        'questions': ['Q4', 'Q7'],
        'timestamp_shanghai': now_str,
        'total_wall_time_s': total_wall_s,
        'calibration_all_passed': all(s['status'] == 'calibration_passed' for s in cal_summaries),
        'calibration_controls': cal_summaries,
        'main_comparisons': main_summaries,
        'untested_items': [
            'base_continuous_drivability_and_travel_time',
            'unknown_space_hidden_obstacles_at_b1_b3',
            'physical_grasp_execution_and_slippage',
            'neighbor_disturbance',
            'multi_step_ineffective_back_and_forth',
            'long_tail_task_duration',
        ],
    }

    (out_dir / 'exp14_config_and_inputs.json').write_text(
        json.dumps(config_and_inputs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    (out_dir / 'exp14_candidates_and_plans.json').write_text(
        json.dumps(candidates_and_plans, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    (out_dir / 'exp14_summary.json').write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(f'[exp14] Wrote 3 JSON artifacts under {out_dir}')


if __name__ == '__main__':
    main()
