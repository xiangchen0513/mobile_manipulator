"""解耦后的视觉抓取执行与双档评估后端：
- commit_mode='geometry_eval': 毫秒级真实几何代理评估（用于快速 RL 调试与出曲线）；
- commit_mode='full_physics':  完整 PhysX 接近、双指闭合、抬升 5cm+ 与保持 0.5s 验证。

真值只用于评估成败，绝不回流给感知或策略观测。
"""
from __future__ import annotations

import math
import numpy as np
from mobile_manipulator.tasks.graspability import GraspCandidate, GraspabilityEvaluator


def evaluate_geometry_commit(
    candidate: GraspCandidate | None,
    *,
    true_target_pos: np.ndarray,
    true_obstacle_pos: np.ndarray | None,
    true_obstacle_size: np.ndarray | None,
    evaluator: GraspabilityEvaluator,
    xy_tol_m: float = 0.011,
    z_tol_m: float = 0.015,
    min_obstacle_clearance_m: float = 0.010,
) -> dict:
    """用视觉候选的真实抓取位姿对真值物体与真值障碍物做严格几何成败判据。"""
    if candidate is None or candidate.q_grasp is None or candidate.q_pregrasp is None:
        return dict(success=False, collision=False, reason='no_feasible_candidate',
                    center_error_xy_m=None, center_error_z_m=None, true_obstacle_clearance_m=None)

    err_vec = candidate.target_center_m - np.asarray(true_target_pos, dtype=float)
    err_xy = float(np.linalg.norm(err_vec[:2]))
    err_z = float(abs(err_vec[2]))

    # 检查真实障碍物碰撞（在 pregrasp -> grasp 路径上检查夹爪双指与掌部 OBB）
    true_clear = 0.25
    if true_obstacle_pos is not None and true_obstacle_size is not None:
        half = 0.5 * np.asarray(true_obstacle_size, dtype=float)
        obs_min = np.asarray(true_obstacle_pos, dtype=float) - half
        obs_max = np.asarray(true_obstacle_pos, dtype=float) + half
        for alpha in (0.0, 0.35, 0.7, 1.0):
            p_mid = (1.0 - alpha) * candidate.pregrasp_world_p + alpha * candidate.grasp_world_p
            true_clear = min(true_clear, evaluator.gripper_clearance_to_aabb(p_mid, candidate.world_rot, obs_min, obs_max))

    if true_clear < min_obstacle_clearance_m:
        return dict(success=False, collision=True, reason='obstacle_collision',
                    center_error_xy_m=err_xy, center_error_z_m=err_z, true_obstacle_clearance_m=float(true_clear))

    # 平行夹爪张口约 88mm、方块 50mm，单侧裕度约 19mm；考虑误差后 17mm 内稳定闭合夹持
    # 沿夹指闭合方向（local Y）容差稍大，沿指宽方向（local X）略严
    local_err = candidate.world_rot.inv().apply(err_vec)
    aligned_ok = (abs(float(local_err[0])) <= xy_tol_m and abs(float(local_err[1])) <= xy_tol_m + 0.004
                  and err_z <= z_tol_m)
    if not aligned_ok:
        return dict(success=False, collision=False, reason='grasp_miss_bias',
                    center_error_xy_m=err_xy, center_error_z_m=err_z, true_obstacle_clearance_m=float(true_clear))

    return dict(success=True, collision=False, reason='geometry_grasp_success',
                center_error_xy_m=err_xy, center_error_z_m=err_z, true_obstacle_clearance_m=float(true_clear))


def _move_arm(runtime, q, *, speed: float, tol: float = 0.025, timeout_s: float = 8.0, render: bool = False):
    ticket = runtime.safety_ticket()
    cmd_id = runtime.submit_arm_target(list(q), speed=speed, tolerance_rad=tol, timeout_s=timeout_s, ticket=ticket)
    max_steps = int(math.ceil(timeout_s / runtime.dt)) + 20
    for _ in range(max_steps):
        snap = runtime.step(render=render)
        if snap is None:
            return False, 'runtime_stopped'
        if runtime.contact_safety.state != 'NORMAL':
            return False, 'contact_safety_stop'
        res = runtime.command_result(cmd_id)
        if res['status'] in ('succeeded', 'target_generated'):
            # 额外沉降 15 步（0.125s）稳定到位
            for _ in range(15):
                if runtime.step(render=render) is None:
                    return False, 'runtime_stopped'
            return True, 'ok'
        if res['status'] in ('cancelled', 'timed_out', 'safety_stopped', 'superseded'):
            return False, res['status']
    return False, 'timeout'


def execute_full_physics_commit(
    runtime,
    candidate: GraspCandidate | None,
    *,
    transit_speed: float = 0.90,
    approach_speed: float = 0.45,
    render: bool = False,
    max_obstacle_drift_m: float = 0.03,
) -> dict:
    """只使用视觉候选求解出的关节目标，在 PhysX 中执行完整抓取与抬升验证。"""
    if candidate is None or candidate.q_grasp is None or candidate.q_pregrasp is None or candidate.q_lift is None:
        return dict(success=False, collision=False, reason='no_feasible_candidate',
                    lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    def _pos(obj):
        return obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()

    target_init = _pos(runtime.scene.target)
    obs_init = _pos(runtime.scene.occluder) if runtime.scene.occluder is not None else None

    # 1. 张开夹爪
    runtime.submit_gripper_target(1.0)
    for _ in range(90):
        if runtime.step(render=render) is None:
            return dict(success=False, collision=False, reason='runtime_stopped', lift_delta_z_m=0.0, obstacle_drift_m=0.0)
        if abs(runtime.actual_gripper_opening() - 1.0) < 0.05:
            break

    # 2. 先经由高位 q_lift（高出抓取位 10cm，越过 12cm 障碍物顶端）再垂直下探，避免从侧视点横扫蹭到遮挡物
    ok, reason = _move_arm(runtime, candidate.q_lift, speed=transit_speed, render=render)
    if not ok:
        return dict(success=False, collision=(reason == 'contact_safety_stop'), reason=f'high_transit_{reason}',
                    lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    ok, reason = _move_arm(runtime, candidate.q_pregrasp, speed=transit_speed, render=render)
    if not ok:
        return dict(success=False, collision=(reason == 'contact_safety_stop'), reason=f'pregrasp_{reason}',
                    lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    # 3. 下降到 grasp
    ok, reason = _move_arm(runtime, candidate.q_grasp, speed=approach_speed, render=render)
    if not ok:
        return dict(success=False, collision=(reason == 'contact_safety_stop'), reason=f'approach_{reason}',
                    lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    # 4. 闭合夹爪并保持 1.5s 确保夹爪完全收紧建立稳定摩擦力
    runtime.submit_gripper_target(0.0)
    for _ in range(180):
        if runtime.step(render=render) is None:
            return dict(success=False, collision=False, reason='runtime_stopped', lift_delta_z_m=0.0, obstacle_drift_m=0.0)
        if runtime.contact_safety.state != 'NORMAL':
            return dict(success=False, collision=True, reason='close_contact_safety_stop',
                        lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    # 5. 抬升到 lift
    ok, reason = _move_arm(runtime, candidate.q_lift, speed=approach_speed, render=render)
    if not ok:
        return dict(success=False, collision=(reason == 'contact_safety_stop'), reason=f'lift_{reason}',
                    lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    # 6. 悬停保持 0.5s 验证不掉落
    for _ in range(60):
        if runtime.step(render=render) is None:
            return dict(success=False, collision=False, reason='runtime_stopped', lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    target_final = _pos(runtime.scene.target)
    lift_dz = float(target_final[2] - target_init[2])
    obs_drift = float(np.linalg.norm(_pos(runtime.scene.occluder) - obs_init)) if obs_init is not None else 0.0

    if obs_drift > max_obstacle_drift_m:
        return dict(success=False, collision=True, reason='obstacle_disturbed',
                    lift_delta_z_m=lift_dz, obstacle_drift_m=obs_drift)
    if lift_dz < 0.05:
        return dict(success=False, collision=False, reason='grasp_failed_no_lift',
                    lift_delta_z_m=lift_dz, obstacle_drift_m=obs_drift)
    return dict(success=True, collision=False, reason='full_physics_grasp_success',
                lift_delta_z_m=lift_dz, obstacle_drift_m=obs_drift)
