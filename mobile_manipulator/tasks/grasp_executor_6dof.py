"""M2A+ 6-DoF 物理抓取执行后端与历史公共符号兼容出口。

架构拆分说明（2026-12-22）：
- 基础几何常数、数据结构与 Ch.3 特征白名单主实现已迁至 `mobile_manipulator/contracts/`；
- 纯 CPU 受限 DLS IK (`FastConstrainedIK`) 主实现已迁至 `mobile_manipulator/kinematics/dls_ik.py`；
- 独立 15 轴 OBB SAT 碰撞校验器 (`UsdCollisionValidator`) 主实现已迁至 `mobile_manipulator/scene/usd_collision_validator.py`；
- 自研 6-DoF 抓取规划器 (`GraspPlanner6D`) 主实现已迁至 `mobile_manipulator/planning/self_grasp_planner.py`；
- 本文件保留冻结的 7 层失败漏斗物理执行循环（`_apply_optional_base_hold` / `_move_arm_tracked` / `execute_grasp_6dof`）
  并完整重导出上述全部公开与历史私有符号，确保旧实验脚本与类对象身份 100% 兼容。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.feature_whitelist import (
    OBSERVABLE_CANDIDATE_FEATURE_WHITELIST,
    OBSERVABLE_CANDIDATE_FEATURE_WHITELIST_SET,
    POST_PLAN_ONLY_FEATURE_KEYS,
    POST_PLAN_ONLY_FEATURE_KEY_SET,
    PRE_PLAN_CANDIDATE_FEATURE_WHITELIST,
    PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET,
    build_candidate_evaluation_record,
    validate_observable_features,
    validate_pre_plan_features,
)
from mobile_manipulator.contracts.grasp_types import (
    GraspExecutionReport,
    GraspPose6D,
    HeldObjectSpec,
    TrajectoryPlan,
    ValidationResult,
    object_world_max_x,
)
from mobile_manipulator.contracts.gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGERTIP_Z_FROM_EEF_M,
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    MAX_SAFE_GRASP_WIDTH_M,
    MIN_PREGRASP_OPENING_CLEARANCE_M,
    OFFLINE_USD_COLLIDERS_PATH,
    PARALLEL_FINGER_CENTER_Z_M,
    PARALLEL_FINGER_CLOSED_OFFSET_Y_M,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
    compute_adaptive_pregrasp_opening,
    gripper_command_to_gap,
    gripper_gap_to_command,
)
from mobile_manipulator.contracts.math_utils import (
    _rodrigues_3x3,
    _rotmat_to_rotvec,
    build_grasp_rotation,
)
from mobile_manipulator.kinematics.chain import (
    XARM6_COMFORT_LIMITS_DEG,
    UrdfArmChain,
    _extract_chain_constants,
    load_arm_joint_limits,
)
from mobile_manipulator.kinematics.dls_ik import FastConstrainedIK
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.project_paths import KINEMATICS_URDF, MOBILE_MANIPULATOR_ROOT
from mobile_manipulator.scene.collision_geometry import (
    UrdfBodyPoses,
    box_separation,
    collect_collision_geometry,
    pose_matrix,
    world_box,
)
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
    build_observed_box_shape,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
    make_held_object_spec,
)


def _apply_optional_base_hold(
    runtime,
    base_hold_pose_w: tuple[float, float, float] | None,
    hold_stats: dict[str, float] | None = None,
):
    """若启用电子驻车保持，仅通过冻结 Common Action [vx, vy, wz] 抵消无摩擦轮面因机械臂运动引起的漂移，并可选按步记录峰值/终值误差。"""
    if base_hold_pose_w is None:
        return
    from mobile_manipulator.control.mobile_base_nav import (
        compute_base_hold_velocity_body,
        read_runtime_base_pose_world,
        wrap_angle_rad,
    )
    cur_w = read_runtime_base_pose_world(runtime)
    if hold_stats is not None:
        trans_mm = math.hypot(cur_w[0] - base_hold_pose_w[0], cur_w[1] - base_hold_pose_w[1]) * 1000.0
        yaw_deg = abs(math.degrees(wrap_angle_rad(cur_w[2] - base_hold_pose_w[2])))
        hold_stats['peak_trans_mm'] = max(hold_stats.get('peak_trans_mm', 0.0), trans_mm)
        hold_stats['final_trans_mm'] = trans_mm
        hold_stats['peak_yaw_deg'] = max(hold_stats.get('peak_yaw_deg', 0.0), yaw_deg)
        hold_stats['final_yaw_deg'] = yaw_deg
    cmd = compute_base_hold_velocity_body(cur_w, base_hold_pose_w)
    runtime.base_command = cmd


def _move_arm_tracked(
    runtime,
    q_target,
    *,
    speed: float,
    tol: float = 0.02,
    timeout_s: float = 10.0,
    render: bool = False,
    render_every: int = 1,
    settle_steps: int = 18,
    base_hold_pose_w: tuple[float, float, float] | None = None,
    hold_stats: dict[str, float] | None = None,
):
    """平滑执行关节目标并累计关节运动量（rad）。render_every > 1 时按固定物理步间隔刷新画面，物理仍严格 120 Hz。"""
    q_prev = np.asarray(runtime.actual_arm_q(), dtype=float)
    travel = 0.0
    ticket = runtime.safety_ticket()
    cmd_id = runtime.submit_arm_target(list(q_target), speed=speed, tolerance_rad=tol, timeout_s=timeout_s, ticket=ticket)
    max_steps = int(math.ceil(timeout_s / runtime.dt)) + 30
    stride = max(1, int(render_every))
    for step_i in range(max_steps):
        _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
        do_r = bool(render and (step_i % stride == 0))
        snap = runtime.step(render=do_r)
        if snap is None:
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, 'runtime_stopped', travel
        q_now = np.asarray(runtime.actual_arm_q(), dtype=float)
        travel += float(np.linalg.norm(q_now - q_prev))
        q_prev = q_now
        if runtime.contact_safety.state != 'NORMAL':
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, 'contact_safety_stop', travel
        res = runtime.command_result(cmd_id)
        if res['status'] in ('succeeded', 'target_generated'):
            n_set = max(0, int(settle_steps))
            for j in range(n_set):
                _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
                if runtime.step(render=bool(render and (j % stride == 0 or j == n_set - 1))) is None:
                    if base_hold_pose_w is not None:
                        runtime.stop_base()
                    return False, 'runtime_stopped', travel
                if runtime.contact_safety.state != 'NORMAL':
                    if base_hold_pose_w is not None:
                        runtime.stop_base()
                    return False, 'contact_safety_stop', travel
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return True, 'ok', travel
        if res['status'] in ('cancelled', 'timed_out', 'safety_stopped', 'superseded'):
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, res['status'], travel
    if base_hold_pose_w is not None:
        runtime.stop_base()
    return False, 'timeout', travel


def execute_grasp_6dof(
    runtime,
    planner: GraspPlanner6D,
    validator: UsdCollisionValidator,
    grasp: GraspPose6D,
    *,
    trial_name: str,
    object_name: str,
    angle_label: str,
    base_pose: tuple[float, float, float],
    render: bool = False,
    render_every: int = 1,
    transit_speed: float = 0.85,
    approach_speed: float = 0.35,
    lift_speed: float = 0.35,
    max_obstacle_drift_m: float = 0.03,
    online_planning_mode: bool = False,
    planning_scene_poses: dict[str, np.ndarray] | None = None,
    planning_target_spec=None,
    planning_target_world_pose: np.ndarray | None = None,
    planning_target_prim_prefix: str | None = None,
    precomputed_plan: TrajectoryPlan | None = None,
    hold_base_during_grasp: bool = False,
) -> GraspExecutionReport:
    """在 SimulationRuntime 中按完整 7 层失败漏斗规划并执行真实 PhysX 6-DoF 抓取。

    当 online_planning_mode=True 时严格执行 M2B+ 零真值泄漏隔离：
    - 规划校验器禁止包含任何 /World/Scene/Obj_* 或 /World/Scene/Obs_* 真值 USD 形状；
    - 规划期不读取 runtime.scene.collision_body_poses()、runtime.scene.specs 或 target_obj.data.root_state_w；
    - 真值物体状态仅在物理执行结束后用于客观物理成功率与几何抽出净空评测。
    """
    t_wall0 = time.perf_counter()
    step0 = runtime.steps

    if online_planning_mode and validator.has_dynamic_scene_gt_shapes():
        raise RuntimeError(
            'GT leakage detected: online_planning_mode=True forbids dynamic USD /World/Scene/Obj_* or Obs_* shapes '
            'inside validator. Use UsdCollisionValidator.from_observed_scene(...).'
        )

    # 离线真值基准仅缓存用于物理执行后的客观成败评测（绝不传入在线规划分支）
    target_obj = runtime.scene.objects[object_name]
    eval_target_spec = runtime.scene.specs[object_name]
    target_init = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    other_init = {
        k: obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
        for k, obj in runtime.scene.objects.items()
        if k != object_name and float(obj.data.root_state_w[0, 0]) > -1.0
    }

    pre_open_m = grasp.resolved_pregrasp_opening_m()
    pre_open_cmd = grasp.pregrasp_gripper_command()
    report = GraspExecutionReport(
        trial_name=trial_name,
        object_name=object_name,
        angle_label=angle_label,
        base_pose=tuple(float(v) for v in base_pose),
        target_pos_init=tuple(float(v) for v in target_init),
        pregrasp_opening_m=round(pre_open_m, 5),
        pregrasp_gripper_cmd=round(pre_open_cmd, 4),
        retract_mode=grasp.retract_mode,
    )

    hold_stats: dict[str, float] | None = {} if hold_base_during_grasp else None

    def _finish(
        stage: str,
        reason: str,
        *,
        planning_collision_rejected: bool = False,
        physical_collision: bool = False,
    ) -> GraspExecutionReport:
        report.failure_stage = stage
        report.reason = reason
        report.planning_collision_rejected = bool(planning_collision_rejected)
        if report.executed:
            report.physical_grasp_success = bool(report.success)
            report.physical_collision = bool(physical_collision)
        else:
            report.physical_grasp_success = None
            report.physical_collision = None
        if hold_stats is not None and 'peak_trans_mm' in hold_stats:
            report.base_hold_peak_trans_mm = round(float(hold_stats['peak_trans_mm']), 3)
            report.base_hold_final_trans_mm = round(float(hold_stats['final_trans_mm']), 3)
            report.base_hold_peak_yaw_deg = round(float(hold_stats['peak_yaw_deg']), 3)
            report.base_hold_final_yaw_deg = round(float(hold_stats['final_yaw_deg']), 3)
        report.sim_duration_s = round((runtime.steps - step0) * runtime.dt, 3)
        report.wall_duration_s = round(time.perf_counter() - t_wall0, 3)
        return report

    # === L1: 抓取几何适用性 ===
    l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
    report.L1_geometry_applicable = l1_ok
    if not l1_ok:
        return _finish('L1_geometry_applicable', l1_reason)

    # === L2 / L3 / L4: 精确受限 IK + 碰撞规划（在线模式严格隔离仿真真值） ===
    if precomputed_plan is not None:
        plan = precomputed_plan
    elif online_planning_mode:
        cur_q = np.asarray(runtime.actual_arm_q(), dtype=float)
        plan = planner.plan(
            cur_q, grasp, base_pose,
            validator=validator,
            scene_body_poses=dict(planning_scene_poses or {}),
            target_prim_prefix=planning_target_prim_prefix or '',
            target_object_spec=planning_target_spec,
            target_world_pose=planning_target_world_pose,
        )
    else:
        cur_q = np.asarray(runtime.actual_arm_q(), dtype=float)
        scene_poses = runtime.scene.collision_body_poses()
        target_prefix = eval_target_spec.prim_path
        target_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
        target_world_T = pose_matrix(target_st[:3], target_st[3:7])
        plan = planner.plan(
            cur_q, grasp, base_pose,
            validator=validator,
            scene_body_poses=scene_poses,
            target_prim_prefix=target_prefix,
            target_object_spec=eval_target_spec,
            target_world_pose=target_world_T,
        )
    if plan.q_grasp is None:
        return _finish('L2_ik_feasible', plan.reason)

    report.L2_ik_feasible = True
    report.tcp_offset_z_m = round(float(grasp.tcp_offset_z_m), 5)
    report.flipped_180 = bool(plan.flipped_180)
    report.tcp_ik_pos_err_mm = round(plan.tcp_pos_err_m * 1000.0, 2)
    report.tcp_ik_rot_err_deg = round(plan.tcp_rot_err_deg, 2)
    report.min_joint_margin_deg = round(plan.min_joint_margin_deg, 2)
    report.sigma_min_6d = round(plan.sigma_min_6d, 4)

    if plan.pregrasp_validation is not None:
        report.min_pregrasp_clearance_m = round(plan.pregrasp_validation.min_external_clearance_m, 4)
        report.L3_pregrasp_path_clear = plan.pregrasp_validation.valid
    else:
        report.L3_pregrasp_path_clear = True
    if not report.L3_pregrasp_path_clear:
        return _finish('L3_pregrasp_path_clear', plan.pregrasp_validation.reason, planning_collision_rejected=True)

    if plan.approach_validation is not None:
        report.min_approach_clearance_m = round(plan.approach_validation.min_external_clearance_m, 4)
        report.L4_approach_path_clear = plan.approach_validation.valid
    else:
        report.L4_approach_path_clear = True
    if not report.L4_approach_path_clear:
        return _finish('L4_approach_path_clear', plan.approach_validation.reason, planning_collision_rejected=True)

    report.planning_feasible = True
    report.executed = True

    # === 真实物理执行 ===
    stride = max(1, int(render_every))
    hold_pose = tuple(float(v) for v in base_pose) if hold_base_during_grasp else None

    # 1) 按与候选生成/路径规划严格一致的预开口指令张开夹爪；超时未到位则显式记录执行失败
    runtime.submit_gripper_target(pre_open_cmd)
    pre_open_reached = False
    for step_i in range(150):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0))) is None:
            return _finish('L3_pregrasp_path_clear', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L3_pregrasp_path_clear', 'exec_pregrasp_opening_contact_safety_stop', physical_collision=True)
        if abs(runtime.actual_gripper_opening() - pre_open_cmd) < 0.03:
            pre_open_reached = True
            break
    if not pre_open_reached:
        act_g = float(runtime.actual_gripper_opening())
        return _finish(
            'L3_pregrasp_path_clear',
            f'exec_pregrasp_opening_timeout(actual_g={act_g:.3f},target_g={pre_open_cmd:.3f})',
        )

    # 2) transit -> pregrasp
    ok, reason, tr = _move_arm_tracked(runtime, plan.q_transit, speed=transit_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    report.arm_joint_travel_rad += tr
    if not ok:
        return _finish('L3_pregrasp_path_clear', f'exec_transit_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    ok, reason, tr = _move_arm_tracked(runtime, plan.q_pregrasp, speed=transit_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    report.arm_joint_travel_rad += tr
    if not ok:
        return _finish('L3_pregrasp_path_clear', f'exec_pregrasp_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    # 3) pregrasp -> grasp（慢速接近）
    ok, reason, tr = _move_arm_tracked(runtime, plan.q_grasp, speed=approach_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    report.arm_joint_travel_rad += tr
    if not ok:
        return _finish('L4_approach_path_clear', f'exec_approach_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    # 记录到达抓取位时的真实末端跟踪误差（实际关节 FK vs 目标抓取中心）
    q_arrived = np.asarray(runtime.actual_arm_q(), dtype=float)
    actual_tcp, _ = planner.ik.tcp_world_pose(base_pose, q_arrived, grasp.tcp_offset_z_m)
    report.actual_tcp_tracking_err_mm = round(float(np.linalg.norm(actual_tcp - np.asarray(grasp.grasp_center_w))) * 1000.0, 2)

    # 4) 闭合夹爪并保持 1.5 s 建立稳定摩擦力（L5）
    runtime.submit_gripper_target(0.0)
    for step_i in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0 or step_i == 179))) is None:
            return _finish('L5_contact_established', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L5_contact_established', 'close_contact_safety_stop', physical_collision=True)

    # 检查闭合时夹爪是否实际夹住物体（若闭合至完全闭死 < 0.06 则说明夹空；若目标飞走 > 8cm 则碰飞）
    target_after_close = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    close_drift_xy = float(np.linalg.norm(target_after_close[:2] - target_init[:2]))
    opening_after_close = float(runtime.actual_gripper_opening())
    if close_drift_xy > 0.08:
        return _finish('L5_contact_established', f'target_knocked_during_close(drift={close_drift_xy*1000:.1f}mm)')
    if opening_after_close < 0.06:
        return _finish('L5_contact_established', f'gripper_closed_empty(opening={opening_after_close:.3f})')
    report.L5_contact_established = True

    # 5) 取出与抬升（L6）：开放桌面直接竖直抬升；货架模式执行 微抬 -> 水平抽出货架 -> 货架外抬升
    min_ext_clr = float(grasp.shelf_extract_min_clearance_m)
    if plan.retract_mode == 'shelf_extract' and plan.q_micro_lift is not None and plan.q_extract_waypoints:
        ok, reason, tr = _move_arm_tracked(runtime, plan.q_micro_lift, speed=lift_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish('L6_lift_achieved', f'exec_micro_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))

        # 沿水平抽出航点平滑拉出货架（中间航点短沉降防卡顿，末航点完整沉降）
        n_wp = len(plan.q_extract_waypoints)
        for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
            ok, reason, tr = _move_arm_tracked(
                runtime, q_wp, speed=lift_speed, render=render, render_every=stride,
                settle_steps=18 if wp_i == n_wp - 1 else 4,
                base_hold_pose_w=hold_pose,
                hold_stats=hold_stats,
            )
            report.arm_joint_travel_rad += tr
            if not ok:
                return _finish('L6_lift_achieved', f'exec_extract_{wp_i}_{reason}', physical_collision=(reason == 'contact_safety_stop'))

        # 检查点 1（抽出结束、外抬之前）：按物体实际 3D 姿态与几何包络最远 +X 点检验是否完全离开货架前沿
        ext_state = target_obj.data.root_state_w[0].detach().cpu().numpy().copy()
        ext_max_x = object_world_max_x(eval_target_spec, ext_state[:3], ext_state[3:7])
        ext_clr = float(grasp.shelf_front_edge_x) - ext_max_x
        report.extracted_end_x_m = round(float(ext_state[0]), 4)
        report.extracted_end_max_x_m = round(ext_max_x, 4)
        report.extracted_end_clearance_m = round(ext_clr, 4)
        ext_ok_now = (ext_clr > 0.0) if min_ext_clr <= 0.0 else (ext_clr >= min_ext_clr)
        if not ext_ok_now:
            return _finish(
                'L6_lift_achieved',
                f'not_fully_extracted_at_extract_end(max_x={ext_max_x:.4f}m,clr={ext_clr*1000:+.1f}mm)',
            )

        if plan.q_lift is not None and not np.allclose(plan.q_lift, plan.q_extract_waypoints[-1], atol=1e-3):
            ok, reason, tr = _move_arm_tracked(runtime, plan.q_lift, speed=lift_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
            report.arm_joint_travel_rad += tr
            if not ok:
                return _finish('L6_lift_achieved', f'exec_post_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))
    else:
        ok, reason, tr = _move_arm_tracked(runtime, plan.q_lift, speed=lift_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish('L6_lift_achieved', f'exec_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    target_after_lift = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    lift_dz = float(target_after_lift[2] - target_init[2])
    report.lift_peak_dz_m = round(lift_dz, 4)
    if plan.retract_mode == 'shelf_extract' and float(grasp.post_extract_lift_m) < LIFT_SUCCESS_MIN_DZ_M:
        min_dz_req = max(0.025, float(grasp.micro_lift_m) - 0.01)
    else:
        min_dz_req = LIFT_SUCCESS_MIN_DZ_M
    if lift_dz < min_dz_req:
        return _finish('L6_lift_achieved', f'insufficient_lift(dz={lift_dz*100:.1f}cm<{min_dz_req*100:.1f}cm)')
    report.L6_lift_achieved = True

    # 6) 稳定悬停保持 2.0 s（240 物理步，全程不得滑落低于要求高度）（L7）
    hold_steps = int(round(HOLD_SUCCESS_DURATION_S / runtime.dt))
    min_dz = lift_dz
    for step_i in range(hold_steps):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0 or step_i == hold_steps - 1))) is None:
            return _finish('L7_hold_stable_2s', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L7_hold_stable_2s', 'hold_contact_safety_stop', physical_collision=True)
        cur_z = float(target_obj.data.root_state_w[0, 2].detach().cpu())
        dz = cur_z - float(target_init[2])
        min_dz = min(min_dz, dz)
        report.lift_peak_dz_m = round(max(report.lift_peak_dz_m, dz), 4)
    if hold_pose is not None:
        # 末步结束后补采一次最终驻车相对误差并停止底盘速度指令
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.stop_base()

    final_state = target_obj.data.root_state_w[0].detach().cpu().numpy().copy()
    final_pos = final_state[:3]
    final_dz = float(final_pos[2]) - float(target_init[2])
    report.hold_min_dz_m = round(min_dz, 4)
    report.hold_final_dz_m = round(final_dz, 4)
    report.extracted_final_x_m = round(float(final_pos[0]), 4)

    # 检查点 2（悬停结束）：货架模式下再次按实际 3D 姿态与几何包络最远 +X 点确认未回摆进入货架前沿
    if plan.retract_mode == 'shelf_extract':
        hold_max_x = object_world_max_x(eval_target_spec, final_state[:3], final_state[3:7])
        hold_clr = float(grasp.shelf_front_edge_x) - hold_max_x
        report.hold_end_max_x_m = round(hold_max_x, 4)
        report.hold_end_clearance_m = round(hold_clr, 4)

    # 核查其余非目标物体/障碍物是否被扰动
    max_obs_drift = 0.0
    for k, p0 in other_init.items():
        p1 = runtime.scene.objects[k].data.root_state_w[0, :3].detach().cpu().numpy()
        max_obs_drift = max(max_obs_drift, float(np.linalg.norm(p1 - p0)))
    report.obstacle_max_drift_m = round(max_obs_drift, 4)
    report.arm_joint_travel_rad = round(report.arm_joint_travel_rad, 3)

    if max_obs_drift > max_obstacle_drift_m:
        return _finish('L7_hold_stable_2s', f'obstacle_disturbed({max_obs_drift*1000:.1f}mm)', physical_collision=True)
    if min_dz < min_dz_req:
        return _finish('L7_hold_stable_2s', f'slipped_during_2s_hold(min_dz={min_dz*100:.1f}cm<{min_dz_req*100:.1f}cm)')
    if plan.retract_mode == 'shelf_extract':
        hold_ok_now = (report.hold_end_clearance_m > 0.0) if min_ext_clr <= 0.0 else (report.hold_end_clearance_m >= min_ext_clr)
        if not hold_ok_now:
            return _finish(
                'L7_hold_stable_2s',
                f'not_fully_extracted_at_hold_end(max_x={report.hold_end_max_x_m:.4f}m,clr={report.hold_end_clearance_m*1000:+.1f}mm)',
            )

    report.L7_hold_stable_2s = True
    report.success = True
    return _finish(
        'PASS',
        'full_physics_shelf_extract_2s_hold_success' if plan.retract_mode == 'shelf_extract' else 'full_physics_grasp_2s_hold_success',
    )
