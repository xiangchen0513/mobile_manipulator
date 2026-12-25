"""主动观察 RL 环境提交后端：显式分离几何训练代理评估与完整物理执行提交。

设计原则（严格隔离来源标签，绝不混用在线预测、训练代理与物理验收）：
- `evaluate_geometry_proxy_commit`:
  训练期毫秒级几何代理评估（`evaluation_mode='geometry_proxy_posthoc'`, `source_label='posthoc_ground_truth'`），
  仅用于事后成败打分，绝不回流到在线感知或策略观测，且 `eligible_for_physical_submission=False`。
- `execute_physics_grasp_commit`:
  完整 PhysX 接近、闭合、抬升与悬停提交（`evaluation_mode='full_physics_commit'`, `source_label='sim_physics_feedback'`），
  使用 `sim/commands.py` 的严格回执判定（绝不把 `target_generated` 误判为到位成功）。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from mobile_manipulator.sim.commands import (
    is_command_arrived,
    is_command_terminal_failure,
)
from mobile_manipulator.tasks.graspability import GraspCandidate, GraspabilityEvaluator


def evaluate_geometry_proxy_commit(
    candidate: GraspCandidate | None,
    *,
    true_target_pos: np.ndarray,
    true_obstacle_pos: np.ndarray | None,
    true_obstacle_size: np.ndarray | None,
    evaluator: GraspabilityEvaluator,
    xy_tol_m: float = 0.011,
    z_tol_m: float = 0.015,
    min_obstacle_clearance_m: float = 0.010,
) -> dict[str, Any]:
    """[训练代理 · 事后真值] 对视觉候选抓取位姿执行几何代理评估（不替代完整物理验证）。"""
    base_meta = dict(
        evaluation_mode='geometry_proxy_posthoc',
        source_label='posthoc_ground_truth',
        physical_executed=False,
        eligible_for_physical_submission=False,
    )
    if candidate is None or candidate.q_grasp is None or candidate.q_pregrasp is None:
        return dict(
            **base_meta,
            success=False,
            collision=False,
            reason='no_feasible_candidate',
            center_error_xy_m=None,
            center_error_z_m=None,
            true_obstacle_clearance_m=None,
        )

    err_vec = candidate.target_center_m - np.asarray(true_target_pos, dtype=float)
    err_xy = float(np.linalg.norm(err_vec[:2]))
    err_z = float(abs(err_vec[2]))

    # 在 pregrasp -> grasp 路径上检查夹爪双指与掌部 OBB 到事后真值障碍物的净空
    true_clear = 0.25
    if true_obstacle_pos is not None and true_obstacle_size is not None:
        half = 0.5 * np.asarray(true_obstacle_size, dtype=float)
        obs_min = np.asarray(true_obstacle_pos, dtype=float) - half
        obs_max = np.asarray(true_obstacle_pos, dtype=float) + half
        for alpha in (0.0, 0.35, 0.7, 1.0):
            p_mid = (1.0 - alpha) * candidate.pregrasp_world_p + alpha * candidate.grasp_world_p
            true_clear = min(
                true_clear,
                evaluator.gripper_clearance_to_aabb(p_mid, candidate.world_rot, obs_min, obs_max),
            )

    if true_clear < min_obstacle_clearance_m:
        return dict(
            **base_meta,
            success=False,
            collision=True,
            reason='obstacle_collision',
            center_error_xy_m=err_xy,
            center_error_z_m=err_z,
            true_obstacle_clearance_m=float(true_clear),
        )

    local_err = candidate.world_rot.inv().apply(err_vec)
    aligned_ok = (
        abs(float(local_err[0])) <= xy_tol_m
        and abs(float(local_err[1])) <= xy_tol_m + 0.004
        and err_z <= z_tol_m
    )
    if not aligned_ok:
        return dict(
            **base_meta,
            success=False,
            collision=False,
            reason='grasp_miss_bias',
            center_error_xy_m=err_xy,
            center_error_z_m=err_z,
            true_obstacle_clearance_m=float(true_clear),
        )

    return dict(
        **base_meta,
        success=True,
        collision=False,
        reason='geometry_proxy_grasp_success',
        center_error_xy_m=err_xy,
        center_error_z_m=err_z,
        true_obstacle_clearance_m=float(true_clear),
    )


def _move_arm_checked(
    runtime: Any,
    q: Any,
    *,
    speed: float,
    tol: float = 0.025,
    timeout_s: float = 8.0,
    render: bool = False,
) -> tuple[bool, str]:
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape != (6,) or not np.all(np.isfinite(q_arr)):
        return False, 'invalid_q_target'
    if runtime.contact_safety.state != 'NORMAL':
        return False, 'contact_safety_stop'

    ticket = runtime.safety_ticket()
    cmd_id = runtime.submit_arm_target(
        [float(v) for v in q_arr],
        speed=float(speed),
        tolerance_rad=float(tol),
        timeout_s=float(timeout_s),
        ticket=ticket,
    )
    max_steps = int(math.ceil(float(timeout_s) / float(runtime.dt))) + 20
    last_status = 'executing'
    for _ in range(max_steps):
        snap = runtime.step(render=render)
        if snap is None:
            return False, 'runtime_stopped'
        if runtime.contact_safety.state != 'NORMAL':
            return False, 'contact_safety_stop'
        try:
            res = (
                runtime.safe_command_result(cmd_id)
                if hasattr(runtime, 'safe_command_result')
                else runtime.command_result(cmd_id)
            )
        except KeyError:
            return False, 'missing_receipt'
        if is_command_arrived(res):
            q_now = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
            if q_now.shape != (6,) or not np.all(np.isfinite(q_now)):
                return False, 'nonfinite_arm_feedback'
            if float(np.max(np.abs(q_now - q_arr))) > float(tol) + 1e-6:
                return False, 'feedback_tolerance_mismatch'
            for _ in range(15):
                if runtime.step(render=render) is None:
                    return False, 'runtime_stopped'
                if runtime.contact_safety.state != 'NORMAL':
                    return False, 'contact_safety_stop'
            return True, 'ok'
        failed, st = is_command_terminal_failure(res)
        if failed:
            return False, ('contact_safety_stop' if st == 'safety_stopped' else st)
        last_status = st
    if last_status == 'target_generated':
        return False, 'target_generated_not_arrived'
    return False, 'timeout'


def execute_physics_grasp_commit(
    runtime: Any,
    candidate: GraspCandidate | None,
    *,
    transit_speed: float = 0.90,
    approach_speed: float = 0.45,
    render: bool = False,
    max_obstacle_drift_m: float = 0.03,
) -> dict[str, Any]:
    """[物理提交 · 仿真闭环] 只消费视觉候选关节目标，在 PhysX 中执行接近、闭合与抬升验证。"""
    base_meta = dict(
        evaluation_mode='full_physics_commit',
        source_label='sim_physics_feedback',
        physical_executed=True,
        eligible_for_physical_submission=False,
    )
    if candidate is None or candidate.q_grasp is None or candidate.q_pregrasp is None or candidate.q_lift is None:
        res = dict(base_meta)
        res.update(
            physical_executed=False,
            success=False,
            collision=False,
            reason='no_feasible_candidate',
            lift_delta_z_m=0.0,
            obstacle_drift_m=0.0,
        )
        return res

    def _pos(obj):
        return obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()

    target_init = _pos(runtime.scene.target)
    obs_init = _pos(runtime.scene.occluder) if runtime.scene.occluder is not None else None

    # 1. 张开夹爪
    runtime.submit_gripper_target(1.0)
    for _ in range(90):
        if runtime.step(render=render) is None:
            return dict(**base_meta, success=False, collision=False, reason='runtime_stopped', lift_delta_z_m=0.0, obstacle_drift_m=0.0)
        if abs(runtime.actual_gripper_opening() - 1.0) < 0.05:
            break

    # 2. 高位过渡 -> pregrasp -> approach
    for stage_lbl, q_tgt, spd in (
        ('high_transit', candidate.q_lift, transit_speed),
        ('pregrasp', candidate.q_pregrasp, transit_speed),
        ('approach', candidate.q_grasp, approach_speed),
    ):
        ok, reason = _move_arm_checked(runtime, q_tgt, speed=spd, render=render)
        if not ok:
            return dict(
                **base_meta,
                success=False,
                collision=(reason == 'contact_safety_stop'),
                reason=f'{stage_lbl}_{reason}',
                lift_delta_z_m=0.0,
                obstacle_drift_m=0.0,
            )

    # 3. 闭合夹爪并保持 1.5s 建立稳定摩擦力
    runtime.submit_gripper_target(0.0)
    for _ in range(180):
        if runtime.step(render=render) is None:
            return dict(**base_meta, success=False, collision=False, reason='runtime_stopped', lift_delta_z_m=0.0, obstacle_drift_m=0.0)
        if runtime.contact_safety.state != 'NORMAL':
            return dict(**base_meta, success=False, collision=True, reason='close_contact_safety_stop', lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    # 4. 抬升与悬停保持
    ok, reason = _move_arm_checked(runtime, candidate.q_lift, speed=approach_speed, render=render)
    if not ok:
        return dict(
            **base_meta,
            success=False,
            collision=(reason == 'contact_safety_stop'),
            reason=f'lift_{reason}',
            lift_delta_z_m=0.0,
            obstacle_drift_m=0.0,
        )

    for _ in range(60):
        if runtime.step(render=render) is None:
            return dict(**base_meta, success=False, collision=False, reason='runtime_stopped', lift_delta_z_m=0.0, obstacle_drift_m=0.0)

    target_final = _pos(runtime.scene.target)
    lift_dz = float(target_final[2] - target_init[2])
    obs_drift = float(np.linalg.norm(_pos(runtime.scene.occluder) - obs_init)) if obs_init is not None else 0.0

    if obs_drift > max_obstacle_drift_m:
        return dict(**base_meta, success=False, collision=True, reason='obstacle_disturbed', lift_delta_z_m=lift_dz, obstacle_drift_m=obs_drift)
    if lift_dz < 0.05:
        return dict(**base_meta, success=False, collision=False, reason='grasp_failed_no_lift', lift_delta_z_m=lift_dz, obstacle_drift_m=obs_drift)
    return dict(**base_meta, success=True, collision=False, reason='full_physics_grasp_success', lift_delta_z_m=lift_dz, obstacle_drift_m=obs_drift)


__all__ = [
    'evaluate_geometry_proxy_commit',
    'execute_physics_grasp_commit',
]
