"""自研 6-DoF 抓取与货架持物抽出规划器（原 tasks/grasp_executor_6dof.py::GraspPlanner6D 主实现）。

内部固定绑定 `FastConstrainedIK`（纯 CPU 受限 DLS IK），并调用独立 15 轴 OBB SAT 校验器 `UsdCollisionValidator`。
"""
from __future__ import annotations

import math
import re
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.contracts.grasp_types import (
    GraspPose6D,
    TrajectoryPlan,
    VALID_RETRACT_MODES,
    ValidationResult,
    assess_trajectory_plan_completeness,
)
from mobile_manipulator.contracts.gripper_geometry import (
    MAX_SAFE_GRASP_WIDTH_M,
    MIN_PREGRASP_OPENING_CLEARANCE_M,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec
from mobile_manipulator.kinematics.dls_ik import FastConstrainedIK
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    make_held_object_spec,
)

_SEG_INDEX_RE = re.compile(r'_seg(\d+)\b')

_STAGE_PROGRESS_ORDER: dict[str, int] = {
    'invalid_input': 0,
    'grasp_ik_failed': 1,
    'pregrasp_ik_failed': 2,
    'micro_lift_ik_failed': 3,
    'micro_lift_joint_step_exceeded': 4,
    'extract_ik_failed': 5,
    'extract_joint_step_exceeded': 6,
    'post_lift_ik_failed': 7,
    'post_lift_joint_step_exceeded': 8,
    'tcp_tolerance_exceeded': 9,
    'transit_collision': 10,
    'pregrasp_collision': 11,
    'approach_collision': 12,
    'closing_collision': 13,
    'closing_sweep_skipped': 14,
    'held_object_unchecked': 15,
    'micro_lift_collision': 16,
    'extract_collision': 17,
    'post_lift_collision': 18,
    'unverified_kinematic_only': 19,
    'ok': 20,
}


def _validate_held_object_proxy(target_object_spec: Any, target_world_pose: np.ndarray | None) -> tuple[bool, str]:
    """校验调用方传入的持物代理几何与世界位姿是否完整且数值有限。"""
    if target_object_spec is None and target_world_pose is None:
        return True, 'not_provided'
    if target_object_spec is None or target_world_pose is None:
        return False, 'invalid_held_object_proxy:incomplete_pair'
    try:
        T = np.asarray(target_world_pose, dtype=np.float64)
    except Exception:
        return False, 'invalid_held_object_proxy:non_array_pose'
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False, 'invalid_held_object_proxy:nonfinite_or_bad_shape_pose'
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-2) or abs(float(np.linalg.det(R)) - 1.0) > 5e-2:
        return False, 'invalid_held_object_proxy:invalid_rotation_matrix'
    shape = getattr(target_object_spec, 'shape', None)
    if shape not in ('cuboid', 'cylinder'):
        return False, f'invalid_held_object_proxy:unsupported_shape:{shape}'
    size = getattr(target_object_spec, 'size', None)
    if size is None or len(size) != 3:
        return False, 'invalid_held_object_proxy:missing_size'
    try:
        sz = [float(v) for v in size]
    except Exception:
        return False, 'invalid_held_object_proxy:non_numeric_size'
    if any((not math.isfinite(v) or v <= 0.0) for v in sz):
        return False, 'invalid_held_object_proxy:nonpositive_or_nonfinite_size'
    if shape == 'cylinder':
        rad = getattr(target_object_spec, 'radius', None)
        try:
            rf = float(rad)
        except Exception:
            return False, 'invalid_held_object_proxy:non_numeric_radius'
        if not math.isfinite(rf) or rf <= 0.0:
            return False, 'invalid_held_object_proxy:nonpositive_or_nonfinite_radius'
    return True, 'ok'


def _classify_extract_collision_stage(
    ext_val: ValidationResult,
    *,
    retract_mode: str,
    n_extract_waypoints: int,
    has_distinct_post_lift: bool,
) -> str:
    """按真实分段索引区分微抬 / 抽出 / 架外抬升碰撞，不凭空猜测。"""
    rsn = str(ext_val.reason or '')
    if 'held_object_unchecked' in rsn:
        return 'held_object_unchecked'
    if 'invalid_held_object_proxy' in rsn:
        return 'invalid_input'
    if retract_mode != 'shelf_extract':
        return 'post_lift_collision'
    m = _SEG_INDEX_RE.search(rsn) or _SEG_INDEX_RE.search(str(ext_val.stage or ''))
    if m is not None:
        seg_idx = int(m.group(1))
        if seg_idx == 0:
            return 'micro_lift_collision'
        if has_distinct_post_lift and seg_idx >= n_extract_waypoints + 1:
            return 'post_lift_collision'
        return 'extract_collision'
    if 'micro_lift' in rsn:
        return 'micro_lift_collision'
    if 'post_lift' in rsn:
        return 'post_lift_collision'
    return 'extract_collision'


class GraspPlanner6D:
    """通用 6-DoF 抓取规划器（plan + check_path 接口），支持顶抓/斜抓/侧抓与 180° 平行夹爪对称优化。"""

    def __init__(self, urdf_path=KINEMATICS_URDF, table_height_m: float = 0.50):
        self.ik = FastConstrainedIK(urdf_path=urdf_path)
        self.table_height_m = float(table_height_m)

    def check_geometry_applicable(self, grasp: GraspPose6D) -> tuple[bool, str]:
        """L1 几何适用性筛查：夹持宽度不超开口安全上限、自适应预开口充足、指尖不插入桌面以下。"""
        if grasp.grasp_width_m > MAX_SAFE_GRASP_WIDTH_M:
            return False, f'grasp_width_{grasp.grasp_width_m*1000:.1f}mm_exceeds_{MAX_SAFE_GRASP_WIDTH_M*1000:.0f}mm'
        pre_open = grasp.resolved_pregrasp_opening_m()
        if pre_open < grasp.grasp_width_m + MIN_PREGRASP_OPENING_CLEARANCE_M - 1e-6:
            return (
                False,
                f'pregrasp_opening_{pre_open*1000:.1f}mm_below_width_plus_margin_'
                f'{(grasp.grasp_width_m + MIN_PREGRASP_OPENING_CLEARANCE_M)*1000:.1f}mm',
            )
        tip_z = float(grasp.fingertip_center_w()[2])
        if tip_z < self.table_height_m + 0.006:
            return False, f'fingertip_z_{tip_z:.3f}m_too_close_to_table_{self.table_height_m:.2f}m'
        return True, 'ok'

    def _world_to_arm(self, base_pose: tuple[float, float, float], p_w: np.ndarray, R_w: np.ndarray):
        bx, by, byaw = base_pose
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.ik.p_off
        arm_R = R_root @ self.ik.r_off_mat
        return arm_R.T @ (p_w - arm_p), arm_R.T @ R_w

    def _make_invalid_input_plan(self, reason: str, retract_mode: str) -> TrajectoryPlan:
        return TrajectoryPlan(
            valid=False,
            reason=reason,
            q_transit=None,
            q_pregrasp=None,
            q_grasp=None,
            q_lift=None,
            flipped_180=False,
            tcp_pos_err_m=1.0,
            tcp_rot_err_deg=180.0,
            min_joint_margin_deg=0.0,
            sigma_min_6d=0.0,
            retract_mode=str(retract_mode),
            failure_stage_detail='invalid_input',
            flip_diagnostics=(),
            kinematic_plan_generated=False,
            validations_complete=False,
            validations_passed=False,
            independent_audit_valid=False,
            eligible_for_execution=False,
        )

    def plan(
        self,
        current_q: np.ndarray,
        grasp: GraspPose6D,
        base_pose: tuple[float, float, float],
        *,
        validator: UsdCollisionValidator | None = None,
        scene_body_poses: dict[str, np.ndarray] | None = None,
        target_prim_prefix: str = '',
        target_object_spec=None,
        target_world_pose: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.005,
        approach_clearance_m: float = 0.003,
        extract_clearance_m: float = 0.003,
        early_exit: bool = False,
        allowed_flips: tuple[bool, ...] = (False, True),
        held_object_proxy_source: str | None = None,
        require_held_object_check: bool = False,
        check_closing_sweep: bool = True,
    ) -> TrajectoryPlan:
        """规划 6-DoF 抓取与取出轨迹：
        - retract_mode='vertical'（开放桌面）：transit -> pregrasp -> grasp -> lift
        - retract_mode='shelf_extract'（受限货架）：transit -> pregrasp -> grasp -> micro_lift -> 水平抽出货架 -> 货架外抬升
        若提供 target_object_spec 与 target_world_pose，则在微抬/抽出/抬升全过程校验被抓物体自身扫掠碰撞 + 闭合夹爪宽度。

        纯运动学诊断模式（validator=None 或 scene_body_poses=None）：
        保留全部运动学航点求解与诊断（kinematic_plan_generated=True），但显式标记
        validations_complete=False / independent_audit_valid=False / eligible_for_execution=False / valid=False，
        严禁未核验轨迹冒充独立碰撞核验通过。
        """
        # --- R3.3 输入合法性检查 ---
        if grasp.retract_mode not in VALID_RETRACT_MODES:
            return self._make_invalid_input_plan(
                f'invalid_retract_mode:{grasp.retract_mode}',
                grasp.retract_mode,
            )
        if not allowed_flips:
            return self._make_invalid_input_plan('empty_allowed_flips', grasp.retract_mode)
        try:
            q_cur_arr = np.asarray(current_q, dtype=np.float64)
            bp_arr = np.asarray(base_pose, dtype=np.float64)
            gc_arr = np.asarray(grasp.grasp_center_w, dtype=np.float64)
            app_raw = np.asarray(grasp.approach_dir_w, dtype=np.float64)
            cls_raw = np.asarray(grasp.closing_axis_w, dtype=np.float64)
        except Exception:
            return self._make_invalid_input_plan('invalid_input_non_numeric', grasp.retract_mode)
        if (
            q_cur_arr.shape != (6,) or not np.all(np.isfinite(q_cur_arr))
            or bp_arr.shape != (3,) or not np.all(np.isfinite(bp_arr))
            or gc_arr.shape != (3,) or not np.all(np.isfinite(gc_arr))
            or app_raw.shape != (3,) or not np.all(np.isfinite(app_raw))
            or cls_raw.shape != (3,) or not np.all(np.isfinite(cls_raw))
        ):
            return self._make_invalid_input_plan('invalid_input_nonfinite_or_shape', grasp.retract_mode)
        app_norm = float(np.linalg.norm(app_raw))
        cls_norm = float(np.linalg.norm(cls_raw))
        if app_norm < 1e-8 or cls_norm < 1e-8:
            return self._make_invalid_input_plan('invalid_input_zero_axis', grasp.retract_mode)

        held_proxy_ok, held_proxy_err = _validate_held_object_proxy(target_object_spec, target_world_pose)
        if not held_proxy_ok:
            return self._make_invalid_input_plan(held_proxy_err, grasp.retract_mode)

        app = app_raw / app_norm
        eef_grasp_w = grasp.eef_position_w()
        eef_pre_w = eef_grasp_w - app * float(grasp.pregrasp_backoff_m)
        eef_lift_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.lift_height_m)])

        bx, by, byaw = float(bp_arr[0]), float(bp_arr[1]), float(bp_arr[2])
        R_root = Rotation.from_euler('z', byaw).as_matrix()
        arm_p = np.array([bx, by, 0.0]) + R_root @ self.ik.p_off
        rel = gc_arr - arm_p
        yaw_seed = float(np.clip(
            math.atan2(rel[1], max(rel[0], 0.05)) - byaw,
            self.ik.limits[0, 0] + 0.08, self.ik.limits[0, 1] - 0.08,
        ))
        seeds = (
            np.array([yaw_seed, -0.30, -1.00, 0.0,  1.15, 0.0]),
            np.array([yaw_seed,  0.20, -1.30, 0.0,  1.05, 0.0]),
            np.array([yaw_seed, -0.15, -0.70, 0.0, -0.45, 0.0]),
            np.array([yaw_seed,  0.15, -1.05, 0.0, -0.55, 0.0]),
            np.array([yaw_seed, -0.45, -0.55, 0.0,  0.35, 0.0]),
            np.array([yaw_seed, -0.05, -0.45, 0.0, -0.40, 0.0]),
        )

        best_choice = None
        flip_diagnostics: list[dict[str, Any]] = []
        has_validator = (validator is not None and scene_body_poses is not None)

        for flip in allowed_flips:
            fdiag: dict[str, Any] = {
                'flipped_180': bool(flip),
                'status': 'failed',
                'failure_stage': '',
                'detail': '',
                'grasp_ik_ok': False,
                'pregrasp_ik_ok': False,
                'micro_lift_ik_ok': None,
                'extract_waypoints_ok': None,
                'extract_waypoints_total': None,
                'extract_failed_step_index': None,
                'post_lift_ik_ok': None,
                'max_joint_step_rad': None,
                'tcp_pos_err_m': None,
                'tcp_rot_err_deg': None,
            }
            R_w = grasp.rotation_matrix(flip_180=flip)
            p_g_arm, R_arm = self._world_to_arm(base_pose, eef_grasp_w, R_w)
            p_p_arm, _ = self._world_to_arm(base_pose, eef_pre_w, R_w)

            q_grasp = None
            best_g_score = -1e9
            for sd in seeds:
                q, ok, pe, re_ang = self.ik.solve(p_g_arm, R_arm, sd)
                if not ok:
                    continue
                margin_deg, s6d = self.ik.metrics_at_tcp(q, grasp.tcp_offset_z_m)
                sc = margin_deg + 80.0 * s6d - 0.25 * (abs(math.degrees(q[3])) + abs(math.degrees(q[5])))
                if sc > best_g_score:
                    best_g_score = sc
                    q_grasp = q
            if q_grasp is None:
                fdiag['failure_stage'] = 'grasp_ik_failed'
                fdiag['detail'] = 'no_grasp_ik_solution_across_seeds'
                flip_diagnostics.append(fdiag)
                continue
            fdiag['grasp_ik_ok'] = True

            q_pre = None
            pre_any_ik_ok = False
            pre_min_step = float('inf')
            for sd in (q_grasp, *seeds):
                q, ok, _, _ = self.ik.solve(p_p_arm, R_arm, sd)
                if ok:
                    pre_any_ik_ok = True
                    step = float(np.max(np.abs(q - q_grasp)))
                    pre_min_step = min(pre_min_step, step)
                    if step < 1.3:
                        q_pre = q
                        break
            if q_pre is None:
                fdiag['failure_stage'] = 'pregrasp_ik_failed'
                fdiag['detail'] = (
                    f'pregrasp_joint_step_exceeded(min_step={pre_min_step:.3f}>=1.3)'
                    if pre_any_ik_ok else 'no_pregrasp_ik_solution'
                )
                if math.isfinite(pre_min_step):
                    fdiag['max_joint_step_rad'] = round(pre_min_step, 4)
                flip_diagnostics.append(fdiag)
                continue
            fdiag['pregrasp_ik_ok'] = True

            q_micro = None
            q_extract_list: list[np.ndarray] = []
            q_lift = None
            has_distinct_post_lift = False
            if grasp.retract_mode == 'shelf_extract':
                eef_micro_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.micro_lift_m)])
                p_m_arm, _ = self._world_to_arm(base_pose, eef_micro_w, R_w)
                q_m, ok_m, _, _ = self.ik.solve(p_m_arm, R_arm, q_grasp)
                m_step = float(np.max(np.abs(q_m - q_grasp))) if ok_m else float('nan')
                if not ok_m:
                    fdiag['micro_lift_ik_ok'] = False
                    fdiag['failure_stage'] = 'micro_lift_ik_failed'
                    fdiag['detail'] = 'micro_lift_ik_no_solution'
                    flip_diagnostics.append(fdiag)
                    continue
                if m_step >= 0.8:
                    fdiag['micro_lift_ik_ok'] = False
                    fdiag['max_joint_step_rad'] = round(m_step, 4)
                    fdiag['failure_stage'] = 'micro_lift_joint_step_exceeded'
                    fdiag['detail'] = f'micro_lift_step_{m_step:.3f}_ge_0.8'
                    flip_diagnostics.append(fdiag)
                    continue
                fdiag['micro_lift_ik_ok'] = True
                q_micro = q_m

                cur_tcp_x = float(grasp.grasp_center_w[0])
                target_out_x = min(cur_tcp_x, float(grasp.extract_clear_x_m))
                dx_needed = max(0.0, cur_tcp_x - target_out_x)
                app_xy_norm = math.hypot(float(app[0]), float(app[1]))
                if app_xy_norm > 0.15 and float(app[0]) > 0.10:
                    ux = -float(app[0]) / app_xy_norm
                    uy = -float(app[1]) / app_xy_norm
                    path_len = dx_needed / max(abs(ux), 0.70)
                    ext_vec_total = np.array([ux * path_len, uy * path_len, 0.0], dtype=np.float64)
                else:
                    path_len = dx_needed
                    ext_vec_total = np.array([-dx_needed, 0.0, 0.0], dtype=np.float64)
                n_ext = max(1, int(math.ceil(path_len / max(float(grasp.extract_step_m), 0.005))))
                fdiag['extract_waypoints_total'] = int(n_ext)
                q_prev = q_micro
                ext_ok = True
                ext_fail_stage = ''
                ext_fail_detail = ''
                for k in range(1, n_ext + 1):
                    frac = k / n_ext
                    eef_k_w = eef_micro_w + ext_vec_total * frac
                    p_k_arm, _ = self._world_to_arm(base_pose, eef_k_w, R_w)
                    q_k, ok_k, _, _ = self.ik.solve(p_k_arm, R_arm, q_prev)
                    if not ok_k:
                        ext_ok = False
                        ext_fail_stage = 'extract_ik_failed'
                        ext_fail_detail = f'extract_step_{k}_of_{n_ext}_ik_no_solution'
                        fdiag['extract_failed_step_index'] = int(k)
                        break
                    k_step = float(np.max(np.abs(q_k - q_prev)))
                    if k_step >= 0.45:
                        ext_ok = False
                        ext_fail_stage = 'extract_joint_step_exceeded'
                        ext_fail_detail = f'extract_step_{k}_of_{n_ext}_joint_step_{k_step:.3f}_ge_0.45'
                        fdiag['extract_failed_step_index'] = int(k)
                        fdiag['max_joint_step_rad'] = round(k_step, 4)
                        break
                    q_extract_list.append(q_k)
                    q_prev = q_k
                fdiag['extract_waypoints_ok'] = len(q_extract_list)
                if not ext_ok or not q_extract_list:
                    fdiag['failure_stage'] = ext_fail_stage or 'extract_ik_failed'
                    fdiag['detail'] = ext_fail_detail or 'empty_extract_waypoints'
                    flip_diagnostics.append(fdiag)
                    continue

                if float(grasp.post_extract_lift_m) > float(grasp.micro_lift_m) + 1e-3:
                    has_distinct_post_lift = True
                    eef_post_w = eef_micro_w + ext_vec_total + np.array([
                        0.0,
                        0.0,
                        float(grasp.post_extract_lift_m) - float(grasp.micro_lift_m),
                    ])
                    p_pl_arm, _ = self._world_to_arm(base_pose, eef_post_w, R_w)
                    q_pl, ok_pl, _, _ = self.ik.solve(p_pl_arm, R_arm, q_prev)
                    if not ok_pl:
                        fdiag['post_lift_ik_ok'] = False
                        fdiag['failure_stage'] = 'post_lift_ik_failed'
                        fdiag['detail'] = 'post_extract_lift_ik_no_solution'
                        flip_diagnostics.append(fdiag)
                        continue
                    pl_step = float(np.max(np.abs(q_pl - q_prev)))
                    if pl_step >= 1.0:
                        fdiag['post_lift_ik_ok'] = False
                        fdiag['max_joint_step_rad'] = round(pl_step, 4)
                        fdiag['failure_stage'] = 'post_lift_joint_step_exceeded'
                        fdiag['detail'] = f'post_extract_lift_step_{pl_step:.3f}_ge_1.0'
                        flip_diagnostics.append(fdiag)
                        continue
                    fdiag['post_lift_ik_ok'] = True
                    q_lift = q_pl
                else:
                    fdiag['post_lift_ik_ok'] = True
                    q_lift = q_prev.copy()
            else:
                p_l_arm, _ = self._world_to_arm(base_pose, eef_lift_w, R_w)
                lift_any_ok = False
                lift_min_step = float('inf')
                for sd in (q_grasp, *seeds):
                    q, ok, _, _ = self.ik.solve(p_l_arm, R_arm, sd)
                    if ok:
                        lift_any_ok = True
                        step = float(np.max(np.abs(q - q_grasp)))
                        lift_min_step = min(lift_min_step, step)
                        if step < 1.3:
                            q_lift = q
                            break
                if q_lift is None:
                    fdiag['post_lift_ik_ok'] = False
                    fdiag['failure_stage'] = 'post_lift_ik_failed'
                    fdiag['detail'] = (
                        f'vertical_lift_joint_step_exceeded(min_step={lift_min_step:.3f}>=1.3)'
                        if lift_any_ok else 'vertical_lift_ik_no_solution'
                    )
                    if math.isfinite(lift_min_step):
                        fdiag['max_joint_step_rad'] = round(lift_min_step, 4)
                    flip_diagnostics.append(fdiag)
                    continue
                fdiag['post_lift_ik_ok'] = True

            tcp_p_actual, tcp_R_actual = self.ik.tcp_world_pose(base_pose, q_grasp, grasp.tcp_offset_z_m)
            tcp_pos_err = float(np.linalg.norm(tcp_p_actual - gc_arr))
            tcp_rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_w @ tcp_R_actual.T))))
            margin_deg, s6d = self.ik.metrics_at_tcp(q_grasp, grasp.tcp_offset_z_m)
            fdiag['tcp_pos_err_m'] = round(tcp_pos_err, 6)
            fdiag['tcp_rot_err_deg'] = round(tcp_rot_err_deg, 4)
            if tcp_pos_err > 0.004 or tcp_rot_err_deg > 2.0:
                fdiag['failure_stage'] = 'tcp_tolerance_exceeded'
                fdiag['detail'] = f'tcp_pos_err={tcp_pos_err*1000:.2f}mm,tcp_rot_err={tcp_rot_err_deg:.2f}deg'
                flip_diagnostics.append(fdiag)
                continue

            q2_tr = math.radians(-55.0)
            q3_tr = math.radians(-60.0)
            theta_pre = -(float(q_pre[1]) + float(q_pre[2]) + float(q_pre[4]))
            theta_tr = float(np.clip(theta_pre, 0.0, math.radians(45.0)))
            q5_tr = -(q2_tr + q3_tr) - theta_tr
            q_transit = np.array([
                float(q_pre[0]),
                q2_tr,
                q3_tr,
                0.0,
                q5_tr,
                float(q_pre[5]),
            ])
            q_transit = np.clip(q_transit, self.ik.limits[:, 0] + 0.05, self.ik.limits[:, 1] - 0.05)

            pre_val = None
            app_val = None
            close_val = None
            ext_val = None
            held_checked = False
            held_src = 'none_unchecked'
            cand_stage_detail = 'unverified_kinematic_only'
            cand_reason = 'unverified_kinematic_only'
            pre_finger_gap_m = grasp.resolved_pregrasp_opening_m()

            if has_validator and validator is not None and scene_body_poses is not None:
                v_tr = validator.check_path(
                    q_cur_arr, q_transit, base_pose, scene_body_poses,
                    exclude_scene_prefixes=(), stage='transit',
                    external_clearance_m=pregrasp_clearance_m,
                    finger_gap_m=pre_finger_gap_m,
                )
                if early_exit and not v_tr.valid:
                    pre_val = v_tr
                    cand_stage_detail = 'transit_collision'
                else:
                    v_pre = validator.check_path(
                        q_transit, q_pre, base_pose, scene_body_poses,
                        exclude_scene_prefixes=(), stage='pregrasp',
                        external_clearance_m=pregrasp_clearance_m,
                        finger_gap_m=pre_finger_gap_m,
                    )
                    pre_val = ValidationResult(
                        valid=bool(v_tr.valid and v_pre.valid),
                        min_external_clearance_m=min(v_tr.min_external_clearance_m, v_pre.min_external_clearance_m),
                        min_self_clearance_m=min(v_tr.min_self_clearance_m, v_pre.min_self_clearance_m),
                        closest_external_pair=v_tr.closest_external_pair if v_tr.min_external_clearance_m <= v_pre.min_external_clearance_m else v_pre.closest_external_pair,
                        closest_self_pair=v_tr.closest_self_pair if v_tr.min_self_clearance_m <= v_pre.min_self_clearance_m else v_pre.closest_self_pair,
                        samples_checked=v_tr.samples_checked + v_pre.samples_checked,
                        stage='pregrasp_path',
                        reason='ok' if (v_tr.valid and v_pre.valid) else (v_tr.reason if not v_tr.valid else v_pre.reason),
                    )
                    if not v_tr.valid:
                        cand_stage_detail = 'transit_collision'
                    elif not v_pre.valid:
                        cand_stage_detail = 'pregrasp_collision'

                if not (early_exit and not pre_val.valid):
                    excl = (target_prim_prefix,) if target_prim_prefix else ()
                    v_app = validator.check_path(
                        q_pre, q_grasp, base_pose, scene_body_poses,
                        exclude_scene_prefixes=excl, stage='approach',
                        external_clearance_m=approach_clearance_m,
                        finger_gap_m=pre_finger_gap_m,
                    )

                    if early_exit and not v_app.valid:
                        app_val = v_app
                        if pre_val.valid:
                            cand_stage_detail = 'approach_collision'
                    else:
                        if check_closing_sweep:
                            close_val = validator.check_gripper_closing_sweep(
                                q_grasp, base_pose, scene_body_poses,
                                pregrasp_opening_m=pre_finger_gap_m,
                                exclude_scene_prefixes=excl,
                                external_clearance_m=approach_clearance_m,
                                stage='closing_sweep',
                            )
                        else:
                            # 显式留空：禁止伪造 valid=True 的 closing_sweep_skipped
                            close_val = None

                        if early_exit and close_val is not None and not close_val.valid:
                            app_val = close_val
                            if pre_val.valid:
                                cand_stage_detail = 'closing_collision'
                        else:
                            held_spec = None
                            if target_object_spec is not None and target_world_pose is not None:
                                T_l6 = validator.link6_world_pose(base_pose, q_grasp)
                                held_spec = make_held_object_spec(target_object_spec, T_l6, target_world_pose)
                                held_checked = True
                                held_src = held_object_proxy_source or 'caller_provided'
                            else:
                                held_checked = False
                                held_src = held_object_proxy_source or 'none_unchecked'

                            if grasp.retract_mode == 'shelf_extract':
                                ret_wps = [q_grasp, q_micro, *q_extract_list, q_lift]
                                ext_val = validator.check_waypoint_path(
                                    ret_wps, base_pose, scene_body_poses,
                                    exclude_scene_prefixes=excl,
                                    stage='shelf_extract',
                                    external_clearance_m=extract_clearance_m,
                                    finger_gap_m=grasp.grasp_width_m,
                                    held_object=held_spec,
                                    allow_first_segment_support_contact=True,
                                    early_exit=early_exit,
                                )
                            else:
                                ext_val = validator.check_path(
                                    q_grasp, q_lift, base_pose, scene_body_poses,
                                    exclude_scene_prefixes=excl,
                                    stage='lift',
                                    external_clearance_m=extract_clearance_m,
                                    finger_gap_m=grasp.grasp_width_m if held_spec is not None else None,
                                    held_object=held_spec,
                                    held_allow_start_support_contact=(held_spec is not None),
                                )

                            if require_held_object_check and not held_checked and ext_val.valid:
                                ext_val = ValidationResult(
                                    valid=False,
                                    min_external_clearance_m=ext_val.min_external_clearance_m,
                                    min_self_clearance_m=ext_val.min_self_clearance_m,
                                    closest_external_pair=ext_val.closest_external_pair,
                                    closest_self_pair=ext_val.closest_self_pair,
                                    samples_checked=ext_val.samples_checked,
                                    stage=ext_val.stage,
                                    reason='held_object_unchecked_missing_spec',
                                )

                            vals_l4 = [v_app] + ([close_val] if close_val is not None else []) + [ext_val]
                            worst_ext_v = min(vals_l4, key=lambda x: x.min_external_clearance_m)
                            worst_self_v = min(vals_l4, key=lambda x: x.min_self_clearance_m)
                            first_bad = next((x for x in vals_l4 if not x.valid), None)
                            app_val = ValidationResult(
                                valid=(first_bad is None),
                                min_external_clearance_m=worst_ext_v.min_external_clearance_m,
                                min_self_clearance_m=worst_self_v.min_self_clearance_m,
                                closest_external_pair=worst_ext_v.closest_external_pair,
                                closest_self_pair=worst_self_v.closest_self_pair,
                                samples_checked=sum(x.samples_checked for x in vals_l4),
                                stage='approach_and_extract' if grasp.retract_mode == 'shelf_extract' else 'approach_and_lift',
                                reason='ok' if first_bad is None else first_bad.reason,
                            )
                            if pre_val.valid:
                                if not v_app.valid:
                                    cand_stage_detail = 'approach_collision'
                                elif close_val is not None and not close_val.valid:
                                    cand_stage_detail = 'closing_collision'
                                elif not ext_val.valid:
                                    cand_stage_detail = _classify_extract_collision_stage(
                                        ext_val,
                                        retract_mode=grasp.retract_mode,
                                        n_extract_waypoints=len(q_extract_list),
                                        has_distinct_post_lift=has_distinct_post_lift,
                                    )
                                elif close_val is None:
                                    cand_stage_detail = 'closing_sweep_skipped'
                                elif not held_checked:
                                    cand_stage_detail = 'held_object_unchecked'
                                else:
                                    cand_stage_detail = 'ok'

                # 当 validator 存在时：必须全部必需阶段（含 closing_sweep）完整核验通过才判 valid=True
                vals_ok = bool(
                    pre_val is not None and pre_val.valid
                    and app_val is not None and app_val.valid
                    and close_val is not None and close_val.valid
                    and ext_val is not None and ext_val.valid
                )
                if vals_ok:
                    cand_reason = 'ok'
                elif pre_val is not None and not pre_val.valid:
                    cand_reason = pre_val.reason
                elif app_val is not None and not app_val.valid:
                    cand_reason = app_val.reason
                elif close_val is None:
                    cand_reason = 'closing_sweep_skipped'
                elif ext_val is None:
                    cand_reason = 'extract_validation_missing'
                else:
                    cand_reason = ext_val.reason
            else:
                vals_ok = False
                cand_stage_detail = 'unverified_kinematic_only'
                cand_reason = 'unverified_kinematic_only'

            fdiag['status'] = 'ok' if vals_ok else 'failed'
            fdiag['failure_stage'] = cand_stage_detail
            fdiag['detail'] = cand_reason
            flip_diagnostics.append(fdiag)

            plan_stub = TrajectoryPlan(
                valid=vals_ok,
                reason=cand_reason,
                q_transit=tuple(float(v) for v in q_transit),
                q_pregrasp=tuple(float(v) for v in q_pre),
                q_grasp=tuple(float(v) for v in q_grasp),
                q_lift=tuple(float(v) for v in q_lift),
                flipped_180=flip,
                tcp_pos_err_m=tcp_pos_err,
                tcp_rot_err_deg=tcp_rot_err_deg,
                min_joint_margin_deg=margin_deg,
                sigma_min_6d=s6d,
                pregrasp_validation=pre_val,
                approach_validation=app_val,
                retract_mode=grasp.retract_mode,
                q_micro_lift=tuple(float(v) for v in q_micro) if q_micro is not None else None,
                q_extract_waypoints=tuple(tuple(float(v) for v in qk) for qk in q_extract_list),
                extract_validation=ext_val,
                closing_validation=close_val,
                held_object_checked=held_checked,
                held_object_proxy_source=held_src,
                failure_stage_detail=cand_stage_detail,
            )
            comp = assess_trajectory_plan_completeness(
                plan_stub,
                require_held_object_check=True,
                require_closing_sweep=True,
            )
            plan_cand = TrajectoryPlan(
                valid=vals_ok,
                reason=cand_reason,
                q_transit=plan_stub.q_transit,
                q_pregrasp=plan_stub.q_pregrasp,
                q_grasp=plan_stub.q_grasp,
                q_lift=plan_stub.q_lift,
                flipped_180=plan_stub.flipped_180,
                tcp_pos_err_m=plan_stub.tcp_pos_err_m,
                tcp_rot_err_deg=plan_stub.tcp_rot_err_deg,
                min_joint_margin_deg=plan_stub.min_joint_margin_deg,
                sigma_min_6d=plan_stub.sigma_min_6d,
                pregrasp_validation=plan_stub.pregrasp_validation,
                approach_validation=plan_stub.approach_validation,
                retract_mode=plan_stub.retract_mode,
                q_micro_lift=plan_stub.q_micro_lift,
                q_extract_waypoints=plan_stub.q_extract_waypoints,
                extract_validation=plan_stub.extract_validation,
                closing_validation=plan_stub.closing_validation,
                held_object_checked=plan_stub.held_object_checked,
                held_object_proxy_source=plan_stub.held_object_proxy_source,
                failure_stage_detail=cand_stage_detail,
                flip_diagnostics=tuple(flip_diagnostics),
                kinematic_plan_generated=bool(comp['kinematic_plan_generated']),
                validations_complete=bool(comp['required_validations_complete']),
                validations_passed=bool(comp['required_validations_passed']),
                independent_audit_valid=bool(comp['independent_audit_valid']),
                eligible_for_execution=bool(comp['eligible_for_execution']),
            )
            rank_key = (
                int(plan_cand.valid),
                int(pre_val.valid) if pre_val is not None else 1,
                int(app_val.valid) if app_val is not None else 1,
                margin_deg + 50.0 * s6d,
            )
            if best_choice is None or rank_key > best_choice[0]:
                best_choice = (rank_key, plan_cand)

        final_flips = tuple(flip_diagnostics)
        if best_choice is None:
            best_diag = max(
                final_flips,
                key=lambda d: _STAGE_PROGRESS_ORDER.get(str(d.get('failure_stage', '')), -1),
            ) if final_flips else {'failure_stage': 'grasp_ik_failed'}
            return TrajectoryPlan(
                valid=False,
                reason='ik_no_comfort_solution',
                q_transit=None,
                q_pregrasp=None,
                q_grasp=None,
                q_lift=None,
                flipped_180=False,
                tcp_pos_err_m=1.0,
                tcp_rot_err_deg=180.0,
                min_joint_margin_deg=0.0,
                sigma_min_6d=0.0,
                retract_mode=grasp.retract_mode,
                failure_stage_detail=str(best_diag.get('failure_stage') or 'grasp_ik_failed'),
                flip_diagnostics=final_flips,
                kinematic_plan_generated=False,
                validations_complete=False,
                validations_passed=False,
                independent_audit_valid=False,
                eligible_for_execution=False,
            )
        # 确保获胜规划也携带所有已尝试翻转的完整 flip_diagnostics
        win = best_choice[1]
        if len(win.flip_diagnostics) != len(final_flips):
            return TrajectoryPlan(
                valid=win.valid,
                reason=win.reason,
                q_transit=win.q_transit,
                q_pregrasp=win.q_pregrasp,
                q_grasp=win.q_grasp,
                q_lift=win.q_lift,
                flipped_180=win.flipped_180,
                tcp_pos_err_m=win.tcp_pos_err_m,
                tcp_rot_err_deg=win.tcp_rot_err_deg,
                min_joint_margin_deg=win.min_joint_margin_deg,
                sigma_min_6d=win.sigma_min_6d,
                pregrasp_validation=win.pregrasp_validation,
                approach_validation=win.approach_validation,
                retract_mode=win.retract_mode,
                q_micro_lift=win.q_micro_lift,
                q_extract_waypoints=win.q_extract_waypoints,
                extract_validation=win.extract_validation,
                closing_validation=win.closing_validation,
                held_object_checked=win.held_object_checked,
                held_object_proxy_source=win.held_object_proxy_source,
                failure_stage_detail=win.failure_stage_detail,
                flip_diagnostics=final_flips,
                kinematic_plan_generated=win.kinematic_plan_generated,
                validations_complete=win.validations_complete,
                validations_passed=win.validations_passed,
                independent_audit_valid=win.independent_audit_valid,
                eligible_for_execution=win.eligible_for_execution,
            )
        return win
