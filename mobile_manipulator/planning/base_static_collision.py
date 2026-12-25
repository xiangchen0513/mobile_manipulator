"""固定底盘外部静态碰撞与机械臂自碰撞分离核验（R3.5 公共能力）。

设计来源与不变量（对齐 exp19D 分离归因设计）：
1. 固定底盘外部静态碰撞检查覆盖全部 6 个已确认 `base_footprint` 外部形状（1 个车体 Cube、
   1 个上部 Xform 合并网格、4 个车轮 Cylinder），使用与 `UsdCollisionValidator` 完全同源的
   15 轴 OBB SAT，不修改原有几何模型与碰撞球布置；
2. 固定底盘外部静态碰撞检查不接收 `q_arm` 或夹爪开度，数学上与机械臂关节状态完全无关；
3. 机械臂/夹爪自碰撞独立检查，双冲突（外碰 + 自碰）时同时完整保留两项失败原因；
4. 底轮与合法支撑地面（`/World/Ground`）的正常支承接触不误判为底盘外部静态碰撞；
5. 空静态结构输入时显式声明 `static_check_scope='no_static_fixtures_provided'`，绝不冒充覆盖
   未知空间、仅 ESDF 障碍或图外未建模障碍；
6. 本模块仅覆盖固定底盘相对已知静态结构；已知未解缺口 `S5`（仅 ESDF 底盘球欠覆盖）与 `S6b`
   （图外未建模障碍）仍明确保留为未覆盖限制。
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from mobile_manipulator.contracts.gripper_geometry import OFFLINE_USD_COLLIDERS_PATH
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)

BASE_WHEEL_SHAPE_PATHS: frozenset[str] = frozenset({
    '/World/Robot/base_footprint/collisions/mesh_1/cylinder',
    '/World/Robot/base_footprint/collisions/mesh_2/cylinder',
    '/World/Robot/base_footprint/collisions/mesh_3/cylinder',
    '/World/Robot/base_footprint/collisions/mesh_4/cylinder',
})

DEFAULT_LEGAL_GROUND_PREFIXES: tuple[str, ...] = ('/World/Ground',)

UNRESOLVED_KNOWN_BASE_COVERAGE_LIMITS: tuple[str, ...] = (
    'S5_esdf_only_base_sphere_undercoverage',
    'S6b_out_of_map_unmodeled_obstacles_no_omnidirectional_sensor',
)


def _base_root_transform(base_pose_w: Sequence[float]) -> np.ndarray:
    bx, by, byaw = float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])
    cy, sy = math.cos(byaw), math.sin(byaw)
    return np.array(
        [
            [cy, -sy, 0.0, bx],
            [sy, cy, 0.0, by],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _is_legal_ground_path(path: str, legal_ground_prefixes: Sequence[str]) -> bool:
    for pref in legal_ground_prefixes:
        p = str(pref).rstrip('/')
        if not p:
            continue
        if path == p or path.startswith(p + '/'):
            return True
    return False


def check_fixed_base_external_static_only(
    *,
    base_pose_w: Sequence[float],
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    static_clearance_m: float = 0.002,
    legal_ground_prefixes: Sequence[str] = DEFAULT_LEGAL_GROUND_PREFIXES,
    validator: UsdCollisionValidator | None = None,
) -> dict[str, Any]:
    """仅检查固定底盘全部 6 个 `base_footprint` 外部形状相对已知静态结构的 15 轴 OBB 净空。

    - 不接收 `q_arm` 与夹爪开度：输出严格与机械臂关节状态无关；
    - 复用 `UsdCollisionValidator.from_observed_scene` 防在线真值泄漏；
    - 自动排除底轮与合法支撑地面（`/World/Ground`）的支承接触，但严格检查底轮对非地面障碍、
      以及底盘车体/上部结构对所有静态结构（含地面）的穿透。
    """
    if len(base_pose_w) != 3:
        raise ValueError(f'Invalid base_pose_w length: {base_pose_w!r}')
    bp = tuple(float(v) for v in base_pose_w)
    if not all(math.isfinite(v) for v in bp):
        raise ValueError(f'Non-finite base_pose_w: {base_pose_w!r}')
    clr_m = float(static_clearance_m)
    if not math.isfinite(clr_m) or clr_m < 0.0:
        raise ValueError(f'static_clearance_m must be finite and >= 0, got {static_clearance_m!r}')

    val = validator if validator is not None else UsdCollisionValidator.from_observed_scene(list(static_fixture_shapes), [])
    T_base = _base_root_transform(bp)
    static_boxes = [(str(s['path']), world_box(s, {})) for s in val.scene_shapes]
    raw_colliders = json.loads(OFFLINE_USD_COLLIDERS_PATH.read_text(encoding='utf-8'))
    meta_by_path = {str(s['path']): s for s in raw_colliders['robot_shapes']}

    per_shape_rows: list[dict[str, Any]] = []
    excluded_wheel_ground_pairs: list[list[str]] = []
    overall_min_m = float('inf')
    overall_closest_pair: list[str] | None = None
    overall_closest_world_pos: list[float] | None = None
    effective_non_ground_count = 0

    for path_r, body_r, grp_r, c_loc, h_loc, _rad_r in val._robot_meta:
        if grp_r != 'base':
            continue
        if body_r != 'base_footprint':
            raise RuntimeError(f'Unexpected base-group body name: {body_r!r}')
        raw_sh = meta_by_path.get(str(path_r), {})
        usd_type = str(raw_sh.get('type', 'unknown'))
        is_wheel = (str(path_r) in BASE_WHEEL_SHAPE_PATHS) or (usd_type == 'Cylinder' and 'base_footprint' in str(path_r))

        center_w = T_base[:3, :3] @ c_loc + T_base[:3, 3]
        box_a = (center_w, T_base[:3, :3], h_loc)
        min_s = float('inf')
        closest_static = None
        for path_b, box_b in static_boxes:
            if is_wheel and _is_legal_ground_path(path_b, legal_ground_prefixes):
                excluded_wheel_ground_pairs.append([str(path_r), str(path_b)])
                continue
            effective_non_ground_count += 1
            sep = float(_fast_box_separation(box_a, box_b))
            if sep < min_s:
                min_s = sep
                closest_static = path_b
        if min_s < overall_min_m:
            overall_min_m = min_s
            overall_closest_pair = [str(path_r), str(closest_static)] if closest_static is not None else None
            overall_closest_world_pos = [round(float(v), 5) for v in center_w]

        if usd_type == 'Cube':
            cons_note = 'USD 原生 Cube 车体，OBB 零参考盒保守性，穿透即真实物理盒穿透'
        elif usd_type == 'Cylinder':
            cons_note = (
                'USD 原生 Cylinder 轮子（R=75.30 mm, 宽 42.0 mm）；局部 OBB 盒角超出真实圆柱 31.71 mm，'
                '且与合法支撑地面 /World/Ground 的支承接触已显式豁免不判碰撞'
            )
        else:
            cons_note = 'USD Xform 合并网格（mid360/mesh + link_base/mesh, convexHull），单 OBB 存在参考盒保守性'

        violated = bool(math.isfinite(min_s) and min_s < clr_m)
        per_shape_rows.append({
            'shape_path': str(path_r),
            'body': str(body_r),
            'group': str(grp_r),
            'usd_type': usd_type,
            'is_wheel_support': is_wheel,
            'approximation': raw_sh.get('approximation'),
            'participated_in_base_external_check': True,
            'min_external_clearance_mm': round(min_s * 1000.0, 4) if math.isfinite(min_s) else None,
            'closest_static_path': closest_static,
            'violated_threshold': violated,
            'conservatism_note': cons_note,
        })

    if len(per_shape_rows) != 6:
        raise RuntimeError(f'Expected exactly 6 enabled base_footprint shapes, got {len(per_shape_rows)}')

    n_viol = sum(1 for r in per_shape_rows if r['violated_threshold'])
    base_ext_ok = bool(n_viol == 0)
    non_ground_fixtures = [p for p, _ in static_boxes if not _is_legal_ground_path(p, legal_ground_prefixes)]

    if len(static_boxes) == 0 or (len(non_ground_fixtures) == 0 and effective_non_ground_count == 0):
        check_scope = 'no_static_fixtures_provided'
        scope_note = (
            '未提供已知非地面静态障碍（n_static_fixtures_checked=0）；'
            'base_external_ok=True 仅表示静态列表中零违规，绝不表示未知空间、仅 ESDF 障碍（S5）或图外未建模障碍（S6b）安全。'
        )
        ext_reason = 'no_static_fixtures_provided_unchecked_unknown_and_esdf'
    else:
        check_scope = 'fixed_base_known_static_fixtures_only'
        scope_note = (
            f'仅在固定底盘位姿下检查全部 6 个 base_footprint 形状对 {len(static_boxes)} 个已声明静态结构的 '
            f'15 轴 OBB 外部净空（门限 {clr_m * 1000.0:.1f} mm，底轮与合法地面接触不判碰撞）；'
            '不覆盖未知空间、仅 ESDF 球欠覆盖（S5）或图外未建模障碍（S6b）。'
        )
        ext_reason = (
            'ok'
            if base_ext_ok
            else f'base_external_static_collision({overall_min_m * 1000.0:.3f}mm:{overall_closest_pair})'
        )

    return {
        'fixed_base_pose_only': True,
        'independent_of_arm_pose': True,
        'static_check_scope': check_scope,
        'covers_unknown_space': False,
        'covers_esdf_only_obstacles': False,
        'covers_unmodeled_obstacles': False,
        'unresolved_known_limits': list(UNRESOLVED_KNOWN_BASE_COVERAGE_LIMITS),
        'scope_note': scope_note,
        'base_pose_w': [round(v, 6) for v in bp],
        'static_clearance_threshold_mm': round(clr_m * 1000.0, 3),
        'n_static_fixtures_checked': len(static_boxes),
        'n_non_ground_static_fixtures': len(non_ground_fixtures),
        'n_base_shapes_checked': len(per_shape_rows),
        'excluded_wheel_ground_pairs': excluded_wheel_ground_pairs,
        'base_external_ok': base_ext_ok,
        'base_external_violation_count': int(n_viol),
        'min_base_external_clearance_mm': round(overall_min_m * 1000.0, 4) if math.isfinite(overall_min_m) else None,
        'closest_base_external_pair': overall_closest_pair,
        'closest_base_external_world_pos': overall_closest_world_pos,
        'base_external_reason': ext_reason,
        'per_shape_participation': per_shape_rows,
    }


def check_arm_self_collision_only(
    *,
    base_pose_w: Sequence[float],
    q_traj_or_single_rad: np.ndarray,
    finger_gap_m: float,
    self_clearance_m: float = 0.003,
) -> dict[str, Any]:
    """独立执行机械臂/夹爪自碰撞检查（空静态场景下调用公开 `UsdCollisionValidator.check_path`）。"""
    if len(base_pose_w) != 3:
        raise ValueError(f'Invalid base_pose_w length: {base_pose_w!r}')
    bp = tuple(float(v) for v in base_pose_w)
    if not all(math.isfinite(v) for v in bp):
        raise ValueError(f'Non-finite base_pose_w: {base_pose_w!r}')
    q_arr = np.asarray(q_traj_or_single_rad, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr.reshape(1, 6)
    if q_arr.ndim != 2 or q_arr.shape[1] != 6 or q_arr.shape[0] < 1 or not np.all(np.isfinite(q_arr)):
        raise ValueError(f'Expected finite q shape (6,) or (N, 6), got {q_arr.shape}')

    validator_empty = UsdCollisionValidator.from_observed_scene([], [])
    segs: list[tuple[np.ndarray, np.ndarray]] = (
        [(q_arr[0], q_arr[0])]
        if len(q_arr) == 1
        else [(q_arr[i], q_arr[i + 1]) for i in range(len(q_arr) - 1)]
    )

    arm_self_ok = True
    min_self_m = float('inf')
    closest_pair: list[str] | None = None
    first_viol_reason: str | None = None
    first_viol_pair: list[str] | None = None
    first_viol_seg: int | None = None
    total_samples = 0

    for seg_i, (qa, qb) in enumerate(segs):
        res = validator_empty.check_path(
            qa,
            qb,
            bp,
            {},
            stage=f'arm_self_seg{seg_i}',
            check_groups=(),
            external_clearance_m=0.002,
            self_clearance_m=float(self_clearance_m),
            finger_gap_m=float(finger_gap_m),
        )
        total_samples += int(res.samples_checked)
        if float(res.min_self_clearance_m) < min_self_m:
            min_self_m = float(res.min_self_clearance_m)
            closest_pair = list(res.closest_self_pair) if res.closest_self_pair else None
        if not res.valid:
            arm_self_ok = False
            if first_viol_reason is None:
                first_viol_reason = str(res.reason)
                first_viol_pair = list(res.closest_self_pair) if res.closest_self_pair else None
                first_viol_seg = int(seg_i)

    return {
        'criterion_source': 'UsdCollisionValidator.check_path(empty_scene_self_collision_only)',
        'self_clearance_threshold_mm': round(float(self_clearance_m) * 1000.0, 3),
        'n_waypoints': int(len(q_arr)),
        'n_segments_checked': int(len(segs)),
        'total_samples_checked': int(total_samples),
        'arm_self_ok': bool(arm_self_ok),
        'min_self_clearance_mm': round(min_self_m * 1000.0, 4) if math.isfinite(min_self_m) else None,
        'closest_self_pair': closest_pair,
        'first_violation_seg_idx': first_viol_seg,
        'first_violation_pair': first_viol_pair,
        'arm_self_reason': 'ok' if arm_self_ok else str(first_viol_reason),
    }


def check_fixed_base_external_and_arm_self(
    *,
    base_pose_w: Sequence[float],
    q_traj_or_single_rad: np.ndarray,
    finger_gap_m: float,
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    static_clearance_m: float = 0.002,
    self_clearance_m: float = 0.003,
    legal_ground_prefixes: Sequence[str] = DEFAULT_LEGAL_GROUND_PREFIXES,
) -> dict[str, Any]:
    """公共分离核验：显式拆分固定底盘外部静障碰撞、机械臂自碰撞与双来源综合否决。"""
    base_ext = check_fixed_base_external_static_only(
        base_pose_w=base_pose_w,
        static_fixture_shapes=static_fixture_shapes,
        static_clearance_m=static_clearance_m,
        legal_ground_prefixes=legal_ground_prefixes,
    )
    arm_self = check_arm_self_collision_only(
        base_pose_w=base_pose_w,
        q_traj_or_single_rad=q_traj_or_single_rad,
        finger_gap_m=finger_gap_m,
        self_clearance_m=self_clearance_m,
    )
    veto_sources: list[str] = []
    if not base_ext['base_external_ok']:
        veto_sources.append('base_external_static_collision')
    if not arm_self['arm_self_ok']:
        veto_sources.append('arm_self_collision')
    combined_ok = bool(base_ext['base_external_ok'] and arm_self['arm_self_ok'])
    return {
        'schema': 'fixed_base_external_and_arm_self_v1',
        'eligible_for_physical_submission': False,
        'base_external': base_ext,
        'arm_self': arm_self,
        'combined_veto': {
            'combined_ok': combined_ok,
            'veto_triggered': not combined_ok,
            'veto_sources': veto_sources,
            'base_external_ok': bool(base_ext['base_external_ok']),
            'arm_self_ok': bool(arm_self['arm_self_ok']),
        },
    }


def merge_verifier_with_base_static_check(
    original_result: Mapping[str, Any],
    sep_check: Mapping[str, Any],
) -> dict[str, Any]:
    """单调否决合并器：INPUT_INVALID 最高优先，绝不升级状态，绝不混淆底盘外碰与自碰归因。"""
    status_input_invalid = 'INPUT_INVALID'
    status_confirmed_conflict = 'CONFIRMED_CONFLICT'
    status_insufficient = 'INSUFFICIENT_EVIDENCE'
    status_limited_pass = 'LIMITED_OFFLINE_PASS'

    orig_status = str(original_result['overall_status'])
    orig_allow = bool(original_result.get('allow_offline_pregrasp_pass', False))
    issue_cats = list(original_result.get('issue_categories') or [])
    ev_subcats = list(original_result.get('evidence_subcategories') or [])
    conf_cats = list(original_result.get('conflict_categories') or [])

    base_ext = sep_check['base_external']
    arm_self = sep_check['arm_self']
    base_ext_ok = bool(base_ext['base_external_ok'])
    arm_self_ok = bool(arm_self['arm_self_ok'])
    veto_sources = list(sep_check['combined_veto']['veto_sources'])

    added_conflict_categories: list[str] = []
    added_evidence_subcategories: list[str] = []

    if orig_status == status_input_invalid:
        merged_status = status_input_invalid
        merged_allow = False
        merge_action = 'preserved_input_invalid_no_upgrade'
    elif (not base_ext_ok) or (not arm_self_ok):
        merged_status = status_confirmed_conflict
        merged_allow = False
        if status_confirmed_conflict not in issue_cats:
            issue_cats.insert(0, status_confirmed_conflict)
        if 'direct_geometric_or_limit_conflict' not in ev_subcats:
            ev_subcats.insert(0, 'direct_geometric_or_limit_conflict')

        if not base_ext_ok:
            if 'base_static_fixture_collision' not in conf_cats:
                conf_cats.append('base_static_fixture_collision')
                added_conflict_categories.append('base_static_fixture_collision')
            if 'base_static_fixture_obb_violation' not in ev_subcats:
                ev_subcats.append('base_static_fixture_obb_violation')
                added_evidence_subcategories.append('base_static_fixture_obb_violation')

        if not arm_self_ok:
            if 'self_collision' not in conf_cats:
                conf_cats.append('self_collision')
                added_conflict_categories.append('self_collision')
            if 'arm_self_collision_obb_violation' not in ev_subcats:
                ev_subcats.append('arm_self_collision_obb_violation')
                added_evidence_subcategories.append('arm_self_collision_obb_violation')

        src_tag = '+'.join(veto_sources)
        merge_action = (
            f'vetoed_to_confirmed_conflict_by_{src_tag}_from_{orig_status.lower()}'
            if orig_status != status_confirmed_conflict
            else f'confirmed_conflict_retained_with_{src_tag}'
        )
    else:
        merged_status = orig_status
        merged_allow = orig_allow
        merge_action = 'preserved_original_verdict'

    # 运行时硬不变量（不用 assert，-O 安全）
    if orig_status in (status_input_invalid, status_confirmed_conflict, status_insufficient):
        if merged_status == status_limited_pass or merged_allow:
            raise RuntimeError(f'Monotonicity violation: orig={orig_status} -> merged={merged_status}')
    if (not orig_allow) and merged_allow:
        raise RuntimeError('Monotonicity violation: allow_offline_pregrasp_pass flipped False->True')
    if base_ext_ok and ('base_static_fixture_collision' in conf_cats):
        raise RuntimeError('Attribution bug: base_static_fixture_collision recorded when base_external_ok=True!')

    return {
        'original_status': orig_status,
        'original_allow_offline_pregrasp_pass': orig_allow,
        'base_external_ok': base_ext_ok,
        'arm_self_ok': arm_self_ok,
        'combined_ok': bool(base_ext_ok and arm_self_ok),
        'veto_sources': veto_sources,
        'min_base_external_clearance_mm': base_ext['min_base_external_clearance_mm'],
        'closest_base_external_pair': base_ext['closest_base_external_pair'],
        'min_self_clearance_mm': arm_self['min_self_clearance_mm'],
        'closest_self_pair': arm_self['closest_self_pair'],
        'merged_status': merged_status,
        'merged_allow_offline_pregrasp_pass': bool(merged_allow),
        'eligible_for_physical_submission': False,
        'merge_action': merge_action,
        'added_conflict_categories': added_conflict_categories,
        'added_evidence_subcategories': added_evidence_subcategories,
        'merged_issue_categories': issue_cats,
        'merged_evidence_subcategories': ev_subcats,
        'merged_conflict_categories': conf_cats,
    }


__all__ = [
    'BASE_WHEEL_SHAPE_PATHS',
    'DEFAULT_LEGAL_GROUND_PREFIXES',
    'UNRESOLVED_KNOWN_BASE_COVERAGE_LIMITS',
    'check_arm_self_collision_only',
    'check_fixed_base_external_and_arm_self',
    'check_fixed_base_external_static_only',
    'merge_verifier_with_base_static_check',
]
