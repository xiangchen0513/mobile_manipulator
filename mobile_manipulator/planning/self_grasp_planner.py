"""自研 6-DoF 抓取与货架持物抽出规划器（原 tasks/grasp_executor_6dof.py::GraspPlanner6D 主实现）。

内部固定绑定 `FastConstrainedIK`（纯 CPU 受限 DLS IK），并调用独立 15 轴 OBB SAT 校验器 `UsdCollisionValidator`。
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.contracts.grasp_types import GraspPose6D, TrajectoryPlan, ValidationResult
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
        """
        app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
        app = app / np.linalg.norm(app)
        eef_grasp_w = grasp.eef_position_w()
        eef_pre_w = eef_grasp_w - app * float(grasp.pregrasp_backoff_m)
        eef_lift_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.lift_height_m)])

        bx, by, byaw = base_pose
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.ik.p_off
        rel = np.asarray(grasp.grasp_center_w) - arm_p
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
        for flip in allowed_flips:
            R_w = grasp.rotation_matrix(flip_180=flip)
            p_g_arm, R_arm = self._world_to_arm(base_pose, eef_grasp_w, R_w)
            p_p_arm, _ = self._world_to_arm(base_pose, eef_pre_w, R_w)

            q_grasp = None
            best_g_score = -1e9
            for sd in seeds:
                q, ok, pe, re = self.ik.solve(p_g_arm, R_arm, sd)
                if not ok:
                    continue
                margin_deg, s6d = self.ik.metrics_at_tcp(q, grasp.tcp_offset_z_m)
                sc = margin_deg + 80.0 * s6d - 0.25 * (abs(math.degrees(q[3])) + abs(math.degrees(q[5])))
                if sc > best_g_score:
                    best_g_score = sc
                    q_grasp = q
            if q_grasp is None:
                continue

            q_pre = None
            for sd in (q_grasp, *seeds):
                q, ok, _, _ = self.ik.solve(p_p_arm, R_arm, sd)
                if ok and float(np.max(np.abs(q - q_grasp))) < 1.3:
                    q_pre = q
                    break
            if q_pre is None:
                continue

            q_micro = None
            q_extract_list: list[np.ndarray] = []
            q_lift = None
            if grasp.retract_mode == 'shelf_extract':
                eef_micro_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.micro_lift_m)])
                p_m_arm, _ = self._world_to_arm(base_pose, eef_micro_w, R_w)
                q_m, ok_m, _, _ = self.ik.solve(p_m_arm, R_arm, q_grasp)
                if not ok_m or float(np.max(np.abs(q_m - q_grasp))) >= 0.8:
                    continue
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
                q_prev = q_micro
                ext_ok = True
                for k in range(1, n_ext + 1):
                    frac = k / n_ext
                    eef_k_w = eef_micro_w + ext_vec_total * frac
                    p_k_arm, _ = self._world_to_arm(base_pose, eef_k_w, R_w)
                    q_k, ok_k, _, _ = self.ik.solve(p_k_arm, R_arm, q_prev)
                    if not ok_k or float(np.max(np.abs(q_k - q_prev))) >= 0.45:
                        ext_ok = False
                        break
                    q_extract_list.append(q_k)
                    q_prev = q_k
                if not ext_ok or not q_extract_list:
                    continue

                if float(grasp.post_extract_lift_m) > float(grasp.micro_lift_m) + 1e-3:
                    eef_post_w = eef_micro_w + ext_vec_total + np.array([
                        0.0,
                        0.0,
                        float(grasp.post_extract_lift_m) - float(grasp.micro_lift_m),
                    ])
                    p_pl_arm, _ = self._world_to_arm(base_pose, eef_post_w, R_w)
                    q_pl, ok_pl, _, _ = self.ik.solve(p_pl_arm, R_arm, q_prev)
                    if not ok_pl or float(np.max(np.abs(q_pl - q_prev))) >= 1.0:
                        continue
                    q_lift = q_pl
                else:
                    q_lift = q_prev.copy()
            else:
                p_l_arm, _ = self._world_to_arm(base_pose, eef_lift_w, R_w)
                for sd in (q_grasp, *seeds):
                    q, ok, _, _ = self.ik.solve(p_l_arm, R_arm, sd)
                    if ok and float(np.max(np.abs(q - q_grasp))) < 1.3:
                        q_lift = q
                        break
                if q_lift is None:
                    continue

            tcp_p_actual, tcp_R_actual = self.ik.tcp_world_pose(base_pose, q_grasp, grasp.tcp_offset_z_m)
            tcp_pos_err = float(np.linalg.norm(tcp_p_actual - np.asarray(grasp.grasp_center_w)))
            tcp_rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_w @ tcp_R_actual.T))))
            margin_deg, s6d = self.ik.metrics_at_tcp(q_grasp, grasp.tcp_offset_z_m)
            if tcp_pos_err > 0.004 or tcp_rot_err_deg > 2.0:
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
            pre_finger_gap_m = grasp.resolved_pregrasp_opening_m()
            if validator is not None and scene_body_poses is not None:
                v_tr = validator.check_path(
                    current_q, q_transit, base_pose, scene_body_poses,
                    exclude_scene_prefixes=(), stage='transit',
                    external_clearance_m=pregrasp_clearance_m,
                    finger_gap_m=pre_finger_gap_m,
                )
                if early_exit and not v_tr.valid:
                    pre_val = v_tr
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
                            close_val = ValidationResult(True, 10.0, 10.0, None, None, 0, 'closing_sweep_skipped', 'ok')

                        if early_exit and not close_val.valid:
                            app_val = close_val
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

                            vals_l4 = [v_app, close_val, ext_val]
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

            plan_cand = TrajectoryPlan(
                valid=bool((pre_val is None or pre_val.valid) and (app_val is None or app_val.valid)),
                reason='ok' if ((pre_val is None or pre_val.valid) and (app_val is None or app_val.valid))
                       else (pre_val.reason if (pre_val is not None and not pre_val.valid) else app_val.reason),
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
            )
            rank_key = (
                int(plan_cand.valid),
                int(pre_val.valid) if pre_val is not None else 1,
                int(app_val.valid) if app_val is not None else 1,
                margin_deg + 50.0 * s6d,
            )
            if best_choice is None or rank_key > best_choice[0]:
                best_choice = (rank_key, plan_cand)

        if best_choice is None:
            return TrajectoryPlan(
                valid=False, reason='ik_no_comfort_solution',
                q_transit=None, q_pregrasp=None, q_grasp=None, q_lift=None,
                flipped_180=False, tcp_pos_err_m=1.0, tcp_rot_err_deg=180.0,
                min_joint_margin_deg=0.0, sigma_min_6d=0.0,
                retract_mode=grasp.retract_mode,
            )
        return best_choice[1]
