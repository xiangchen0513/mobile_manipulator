"""严格抓取执行入口（R3.4 防误用修正，独立于历史 AST 冻结的 `tasks/grasp_executor_6dof.py`）。

设计边界：
- 保留 `tasks/grasp_executor_6dof.py` 中历史冻结函数 `_apply_optional_base_hold` /
  `_move_arm_tracked` / `execute_grasp_6dof` 字节与 AST 不变，确保历史实验可复现；
- 新研究与严格执行流程调用本模块：
  1. `validate_plan_for_strict_execution`: 执行前强制校验 `plan.valid=True`、完整四段独立核验、
     `held_object_checked=True`、合法 `retract_mode`、货架模式必需航点存在（严禁回退 vertical），
     以及与实际起点 `q_start`、抓姿 FK、允许翻转、预开口的一致性；
  2. `move_arm_tracked_strict`: 严禁把 `target_generated` 误判为成功；对 `stale` / `superseded` /
     `cancelled` / `timed_out` / `rejected` / `safety_stopped` / 回执缺失立即中止；
  3. `execute_grasp_6dof_strict`: 保留原有控制器插值、真实速度上限、ContactSafety 与夹爪持续闭合
     物理语义，不引入瞬移、不解除任何保护。

说明：本模块仅通过纯 CPU 模拟运行时完成单元测试，尚未经过 Isaac Sim 物理复验或实机验证
（`eligible_for_physical_submission = False`, `physical_executed = None`, `physical_success = None`）。
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.contracts.grasp_types import (
    GraspExecutionReport,
    GraspPose6D,
    TrajectoryPlan,
    VALID_RETRACT_MODES,
    assess_trajectory_plan_completeness,
    object_world_max_x,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec, pose_matrix
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.sim.commands import (
    is_command_arrived,
    is_command_terminal_failure,
)
from mobile_manipulator.tasks.grasp_executor_6dof import (
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    _apply_optional_base_hold,
)


def _fetch_receipt(runtime: Any, cmd_id: Any) -> dict | None:
    try:
        if hasattr(runtime, 'safe_command_result'):
            return runtime.safe_command_result(cmd_id)
        return runtime.command_result(cmd_id)
    except KeyError:
        return dict(
            id=cmd_id,
            status='missing_receipt',
            reason='command_receipt_missing_or_evicted',
            trajectory_complete=False,
            actual_at_target=False,
        )


def validate_plan_for_strict_execution(
    plan: TrajectoryPlan | None,
    grasp: GraspPose6D,
    *,
    actual_q_start: Sequence[float] | np.ndarray | None = None,
    expected_q_start: Sequence[float] | np.ndarray | None = None,
    q_start_tol_rad: float = 0.05,
    expected_allowed_flips: Sequence[bool] | None = None,
    expected_pregrasp_opening_m: float | None = None,
    opening_tol_m: float = 0.002,
    ik_solver: Any = None,
    base_pose: tuple[float, float, float] | None = None,
    tcp_pos_tol_m: float = 0.005,
    tcp_rot_tol_deg: float = 2.5,
) -> dict[str, Any]:
    """在执行任何动作之前，对预计算或刚生成的 TrajectoryPlan 执行严格一致性与完整性核验。"""
    reasons: list[str] = []
    if plan is None:
        return {'valid': False, 'blocking_reasons': ['plan_is_none'], 'completeness': None}

    if grasp.retract_mode not in VALID_RETRACT_MODES:
        reasons.append(f'invalid_grasp_retract_mode:{grasp.retract_mode}')
    if plan.retract_mode not in VALID_RETRACT_MODES:
        reasons.append(f'invalid_plan_retract_mode:{plan.retract_mode}')
    elif plan.retract_mode != grasp.retract_mode:
        reasons.append(f'retract_mode_mismatch:plan={plan.retract_mode},grasp={grasp.retract_mode}')

    if not plan.valid:
        reasons.append(f'plan_valid_false:{plan.reason}')

    comp = assess_trajectory_plan_completeness(
        plan,
        require_held_object_check=True,
        require_closing_sweep=True,
    )
    for b in comp['blocking_reasons']:
        if b not in reasons:
            reasons.append(b)
    if not comp['eligible_for_execution'] and 'not_eligible_for_execution' not in reasons:
        reasons.append('not_eligible_for_execution')

    if expected_allowed_flips is not None:
        allowed_set = {bool(x) for x in expected_allowed_flips}
        if not allowed_set or bool(plan.flipped_180) not in allowed_set:
            reasons.append(
                f'flip_mismatch:plan_flipped={bool(plan.flipped_180)},allowed={sorted(allowed_set)}'
            )

    if expected_pregrasp_opening_m is not None:
        exp_open = float(expected_pregrasp_opening_m)
        got_open = float(grasp.resolved_pregrasp_opening_m())
        if not math.isfinite(exp_open) or abs(got_open - exp_open) > float(opening_tol_m):
            reasons.append(
                f'pregrasp_opening_mismatch:grasp={got_open:.4f}m,expected={exp_open:.4f}m'
            )

    if actual_q_start is not None:
        q_act = np.asarray(actual_q_start, dtype=np.float64)
        if q_act.shape != (6,) or not np.all(np.isfinite(q_act)):
            reasons.append('actual_q_start_nonfinite_or_bad_shape')
        elif expected_q_start is not None:
            q_exp = np.asarray(expected_q_start, dtype=np.float64)
            if q_exp.shape != (6,) or not np.all(np.isfinite(q_exp)):
                reasons.append('expected_q_start_nonfinite_or_bad_shape')
            else:
                diff = float(np.max(np.abs(q_act - q_exp)))
                if diff > float(q_start_tol_rad):
                    reasons.append(f'q_start_mismatch:max_diff={diff:.4f}rad>tol={q_start_tol_rad:.4f}rad')

    if ik_solver is not None and base_pose is not None and plan.q_grasp is not None:
        try:
            q_g = np.asarray(plan.q_grasp, dtype=np.float64)
            if q_g.shape == (6,) and np.all(np.isfinite(q_g)):
                p_act, R_act = ik_solver.tcp_world_pose(base_pose, q_g, grasp.tcp_offset_z_m)
                p_exp = np.asarray(grasp.grasp_center_w, dtype=np.float64)
                R_exp = grasp.rotation_matrix(flip_180=bool(plan.flipped_180))
                pos_err = float(np.linalg.norm(p_act - p_exp))
                rot_err = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_exp @ R_act.T))))
                if pos_err > float(tcp_pos_tol_m) or rot_err > float(tcp_rot_tol_deg):
                    reasons.append(
                        f'grasp_fk_mismatch:pos_err={pos_err*1000:.2f}mm,rot_err={rot_err:.2f}deg'
                    )
        except Exception as exc:
            reasons.append(f'grasp_fk_check_error:{exc}')

    return {
        'valid': len(reasons) == 0,
        'blocking_reasons': reasons,
        'completeness': comp,
    }


def _validate_arm_q(q_raw: Any, phase: str) -> tuple[np.ndarray | None, str | None]:
    """严格校验 6 轴关节角形状 (6,) 与全有限性（拒绝 NaN / Inf / bool / 错误维数），错误定位到阶段。"""
    if q_raw is None or isinstance(q_raw, (str, bytes, dict, bool)):
        return None, f'{phase}_invalid_q_type({type(q_raw).__name__})'
    try:
        seq = list(q_raw) if not isinstance(q_raw, np.ndarray) else q_raw
        if isinstance(seq, list) and any(type(v) is bool for v in seq):
            return None, f'{phase}_bool_in_q'
        if isinstance(q_raw, np.ndarray) and q_raw.dtype == np.bool_:
            return None, f'{phase}_bool_array_in_q'
        arr = np.asarray(q_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return None, f'{phase}_invalid_q_value({exc})'
    if arr.shape != (6,):
        return None, f'{phase}_invalid_shape(got={arr.shape},expected=(6,))'
    if not np.all(np.isfinite(arr)):
        has_nan = bool(np.any(np.isnan(arr)))
        has_inf = bool(np.any(np.isinf(arr)))
        return None, f'{phase}_nonfinite_q(nan={has_nan},inf={has_inf})'
    return arr, None


def _cancel_owned_arm_command_if_active(runtime: Any, cmd_id: Any, receipt: dict | None, reason: str) -> None:
    """仅当 cmd_id 仍由本调用持有时取消机械臂命令；绝不取消已被外部接管（superseded/stale）的命令。"""
    st = receipt.get('status') if isinstance(receipt, dict) else None
    if st in ('superseded', 'stale', 'cancelled', 'safety_stopped', 'rejected', 'missing_receipt'):
        return
    if hasattr(runtime, 'cancel_arm_command') and callable(runtime.cancel_arm_command):
        runtime.cancel_arm_command(cmd_id, reason=reason)
        return
    active = getattr(runtime, '_active_commands', None)
    if isinstance(active, dict) and active.get('arm') == cmd_id:
        arm_cmd = getattr(runtime, 'arm_command', None)
        if arm_cmd is not None and hasattr(arm_cmd, 'cancel') and hasattr(arm_cmd, 'command'):
            arm_cmd.cancel(arm_cmd.command)
        if hasattr(runtime, '_cancel_records') and callable(runtime._cancel_records):
            runtime._cancel_records(reason, kinds=('arm',))


def move_arm_tracked_strict(
    runtime,
    q_target,
    *,
    speed: float = 0.55,
    tol: float = 0.025,
    timeout_s: float = 10.0,
    settle_steps: int = 18,
    render: bool = False,
    render_every: int = 1,
    base_hold_pose_w: tuple[float, float, float] | None = None,
    hold_stats: dict[str, float] | None = None,
) -> tuple[bool, str, float]:
    """严格机械臂跟踪执行：全阶段校验形状与有限性、严禁把 target_generated/NaN 判成功、遵守所有权规则。"""
    # 1) 目标与控制参数静态检查（下发前拒绝）
    q_tgt, err = _validate_arm_q(q_target, 'target')
    if err is not None or q_tgt is None:
        return False, err or 'target_invalid_q', 0.0
    if type(speed) is bool or not isinstance(speed, (int, float)) or not math.isfinite(float(speed)) or float(speed) <= 0.0:
        return False, f'target_invalid_speed({speed!r})', 0.0
    if type(tol) is bool or not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or float(tol) <= 0.0:
        return False, f'target_invalid_tol({tol!r})', 0.0
    if type(timeout_s) is bool or not isinstance(timeout_s, (int, float)) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        return False, f'target_invalid_timeout({timeout_s!r})', 0.0
    if type(settle_steps) is not int or settle_steps < 0:
        return False, f'target_invalid_settle_steps({settle_steps!r})', 0.0
    if runtime.contact_safety.state != 'NORMAL':
        return False, 'contact_safety_stop', 0.0

    # 2) 初读实际关节反馈检查（下发前拒绝）
    q_prev, init_err = _validate_arm_q(runtime.actual_arm_q(), 'initial_feedback')
    if init_err is not None or q_prev is None:
        return False, init_err or 'initial_feedback_invalid_q', 0.0

    travel = 0.0
    ticket = runtime.safety_ticket()
    try:
        cmd_id = runtime.submit_arm_target(
            [float(v) for v in q_tgt],
            speed=float(speed),
            tolerance_rad=float(tol),
            timeout_s=float(timeout_s),
            ticket=ticket,
        )
    except Exception as exc:
        return False, f'submit_rejected:{exc}', 0.0

    max_steps = int(math.ceil(float(timeout_s) / float(runtime.dt))) + 30
    stride = max(1, int(render_every))
    last_status = 'executing'
    last_receipt: dict | None = None

    # 3) 运行跟踪循环每拍检查回执所有权、接触安全、反馈形状与有限性
    for step_i in range(max_steps):
        _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0))) is None:
            return False, 'runtime_stopped', travel
        if runtime.contact_safety.state != 'NORMAL':
            return False, 'contact_safety_stop', travel

        res = _fetch_receipt(runtime, cmd_id)
        last_receipt = res
        failed, st = is_command_terminal_failure(res)
        if failed:
            if st == 'safety_stopped':
                return False, 'contact_safety_stop', travel
            # superseded / stale / cancelled / timed_out / rejected / missing_receipt 均直接中止且不干扰外部接管者
            return False, st, travel
        last_status = st

        q_now, track_err = _validate_arm_q(runtime.actual_arm_q(), 'tracking_feedback')
        if track_err is not None or q_now is None:
            _cancel_owned_arm_command_if_active(runtime, cmd_id, res, track_err or 'tracking_feedback_invalid')
            return False, track_err or 'tracking_feedback_invalid', travel
        step_d = float(np.linalg.norm(q_now - q_prev))
        if not math.isfinite(step_d):
            _cancel_owned_arm_command_if_active(runtime, cmd_id, res, 'tracking_feedback_nonfinite_travel')
            return False, 'tracking_feedback_nonfinite_travel', travel
        travel += step_d
        q_prev = q_now

        if is_command_arrived(res):
            actual_err = float(np.max(np.abs(q_now - q_tgt)))
            if not (math.isfinite(actual_err) and actual_err <= float(tol) + 1e-6):
                _cancel_owned_arm_command_if_active(runtime, cmd_id, res, 'tracking_feedback_tolerance_mismatch')
                return False, f'tracking_feedback_tolerance_mismatch(err={actual_err:.4f}>tol={tol:.4f})', travel

            # 4) 判稳期每拍检查安全状态、安全票据、反馈形状、有限性与容差保持
            for s_i in range(int(settle_steps)):
                _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
                if runtime.step(render=bool(render and (s_i % stride == 0 or s_i == settle_steps - 1))) is None:
                    return False, 'runtime_stopped', travel
                if runtime.contact_safety.state != 'NORMAL':
                    return False, 'contact_safety_stop', travel
                if runtime.safety_ticket() != ticket:
                    return False, 'settle_safety_ticket_changed', travel
                res_s = _fetch_receipt(runtime, cmd_id)
                failed_s, st_s = is_command_terminal_failure(res_s)
                if failed_s:
                    if st_s == 'safety_stopped':
                        return False, 'contact_safety_stop', travel
                    return False, f'settle_{st_s}', travel
                q_s, settle_err = _validate_arm_q(runtime.actual_arm_q(), 'settle_feedback')
                if settle_err is not None or q_s is None:
                    return False, settle_err or 'settle_feedback_invalid', travel
                s_err_rad = float(np.max(np.abs(q_s - q_tgt)))
                if not (math.isfinite(s_err_rad) and s_err_rad <= float(tol) + 1e-6):
                    return False, f'settle_feedback_tolerance_mismatch(err={s_err_rad:.4f}>tol={tol:.4f})', travel
                s_d = float(np.linalg.norm(q_s - q_prev))
                if not math.isfinite(s_d):
                    return False, 'settle_feedback_nonfinite_travel', travel
                travel += s_d
                q_prev = q_s
            return True, 'ok', travel

    if last_status == 'target_generated':
        _cancel_owned_arm_command_if_active(runtime, cmd_id, last_receipt, 'target_generated_not_arrived')
        return False, 'target_generated_not_arrived', travel
    _cancel_owned_arm_command_if_active(runtime, cmd_id, last_receipt, 'timeout')
    return False, 'timeout', travel


def wait_gripper_command_strict(
    runtime,
    target_cmd: float,
    *,
    tol: float = 0.03,
    max_steps: int = 150,
    timeout_s: float = 5.0,
    render: bool = False,
    render_every: int = 1,
    base_hold_pose_w: tuple[float, float, float] | None = None,
    hold_stats: dict[str, float] | None = None,
) -> tuple[bool, str]:
    """严格夹爪目标提交与回执监视（不把 target_generated 或非有限反馈误判为成功）。"""
    if type(target_cmd) is bool or not isinstance(target_cmd, (int, float)) or not math.isfinite(float(target_cmd)):
        return False, f'invalid_gripper_target({target_cmd!r})'
    if float(target_cmd) < 0.0 or float(target_cmd) > 1.0:
        return False, f'gripper_target_out_of_range({target_cmd})'
    if runtime.contact_safety.state != 'NORMAL':
        return False, 'contact_safety_stop'
    ticket = runtime.safety_ticket()
    try:
        cmd_id = runtime.submit_gripper_target(
            float(target_cmd),
            tolerance=float(tol),
            timeout_s=float(timeout_s),
            ticket=ticket,
        )
    except Exception as exc:
        return False, f'submit_rejected:{exc}'

    stride = max(1, int(render_every))
    last_status = 'executing'
    for step_i in range(int(max_steps)):
        _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0))) is None:
            return False, 'runtime_stopped'
        if runtime.contact_safety.state != 'NORMAL':
            return False, 'contact_safety_stop'
        res = _fetch_receipt(runtime, cmd_id)
        failed, st = is_command_terminal_failure(res)
        if failed:
            if st == 'safety_stopped':
                return False, 'contact_safety_stop'
            return False, st
        last_status = st
        raw_g = runtime.actual_gripper_opening()
        if type(raw_g) is bool or not isinstance(raw_g, (int, float, np.floating)) or not math.isfinite(float(raw_g)):
            return False, f'nonfinite_gripper_feedback({raw_g!r})'
        actual_g = float(raw_g)
        if is_command_arrived(res) and abs(actual_g - float(target_cmd)) <= float(tol):
            return True, 'ok'
    if last_status == 'target_generated':
        return False, 'target_generated_not_arrived'
    raw_g_end = runtime.actual_gripper_opening()
    act_g_str = f'{float(raw_g_end):.3f}' if isinstance(raw_g_end, (int, float, np.floating)) and not isinstance(raw_g_end, bool) and math.isfinite(float(raw_g_end)) else repr(raw_g_end)
    return False, f'gripper_timeout(actual_g={act_g_str},target_g={float(target_cmd):.3f})'


def execute_grasp_6dof_strict(
    runtime,
    planner: GraspPlanner6D,
    validator,
    target_key: str,
    grasp: GraspPose6D,
    base_pose: tuple[float, float, float],
    *,
    trial_name: str = 'strict_trial',
    transit_speed: float = 0.65,
    approach_speed: float = 0.28,
    lift_speed: float = 0.35,
    render: bool = False,
    render_every: int = 1,
    max_obstacle_drift_m: float = 0.04,
    precomputed_plan: TrajectoryPlan | None = None,
    expected_q_start: Sequence[float] | np.ndarray | None = None,
    expected_allowed_flips: Sequence[bool] | None = None,
    expected_pregrasp_opening_m: float | None = None,
    online_planning_mode: bool = False,
    planning_scene_poses: dict[str, np.ndarray] | None = None,
    planning_target_prim_prefix: str = '',
    planning_target_spec=None,
    planning_target_world_pose: np.ndarray | None = None,
    hold_base_during_grasp: bool = False,
) -> GraspExecutionReport:
    """严格 6-DoF 抓取执行入口：防误用检查 + 严禁未核验/缺段计划执行 + 严禁把 target_generated 当成功。"""
    t_wall0 = time.perf_counter()
    step0 = runtime.steps
    target_obj = runtime.scene.objects[target_key]
    eval_target_spec = next(s for s in runtime.scene.cfg.objects if s.name == target_key)
    target_init = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    other_init = {
        k: obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
        for k, obj in runtime.scene.objects.items()
        if k != target_key
    }
    pre_open_m = grasp.resolved_pregrasp_opening_m()
    pre_open_cmd = grasp.pregrasp_gripper_command()
    report = GraspExecutionReport(
        trial_name=trial_name,
        object_name=target_key,
        angle_label=grasp.label,
        base_pose=tuple(float(v) for v in base_pose),
        target_pos_init=tuple(round(float(v), 4) for v in target_init),
        pregrasp_opening_m=round(float(pre_open_m), 5),
        pregrasp_gripper_cmd=round(float(pre_open_cmd), 4),
        tcp_offset_z_m=round(float(grasp.tcp_offset_z_m), 5),
        retract_mode=grasp.retract_mode,
    )
    hold_stats: dict[str, float] = {'peak_trans_mm': 0.0, 'final_trans_mm': 0.0, 'peak_yaw_deg': 0.0, 'final_yaw_deg': 0.0}

    def _finish(stage: str, reason: str, *, planning_collision_rejected: bool = False, physical_collision: bool | None = None):
        report.failure_stage = stage
        report.reason = reason
        report.planning_collision_rejected = planning_collision_rejected
        if report.executed:
            report.physical_grasp_success = bool(report.success)
            report.physical_collision = bool(physical_collision) if physical_collision is not None else False
        else:
            report.physical_grasp_success = None
            report.physical_collision = None
        if hold_base_during_grasp and report.executed:
            report.base_hold_peak_trans_mm = round(hold_stats['peak_trans_mm'], 3)
            report.base_hold_final_trans_mm = round(hold_stats['final_trans_mm'], 3)
            report.base_hold_peak_yaw_deg = round(hold_stats['peak_yaw_deg'], 3)
            report.base_hold_final_yaw_deg = round(hold_stats['final_yaw_deg'], 3)
        report.sim_duration_s = round((runtime.steps - step0) * runtime.dt, 3)
        report.wall_duration_s = round(time.perf_counter() - t_wall0, 3)
        return report

    # === L1 ===
    if grasp.retract_mode not in VALID_RETRACT_MODES:
        return _finish('L1_geometry_applicable', f'invalid_retract_mode:{grasp.retract_mode}')
    l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
    report.L1_geometry_applicable = l1_ok
    if not l1_ok:
        return _finish('L1_geometry_applicable', l1_reason)

    cur_q = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
    # === L2 / L3 / L4 规划与严格预执行门槛 ===
    if precomputed_plan is not None:
        plan = precomputed_plan
    else:
        if validator is None:
            return _finish('L3_pregrasp_path_clear', 'validator_missing_strict_reject')
        if online_planning_mode:
            plan = planner.plan(
                cur_q, grasp, base_pose,
                validator=validator,
                scene_body_poses=dict(planning_scene_poses or {}),
                target_prim_prefix=planning_target_prim_prefix or '',
                target_object_spec=planning_target_spec,
                target_world_pose=planning_target_world_pose,
                require_held_object_check=True,
                check_closing_sweep=True,
            )
        else:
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
                require_held_object_check=True,
                check_closing_sweep=True,
            )

    pre_exec = validate_plan_for_strict_execution(
        plan,
        grasp,
        actual_q_start=cur_q,
        expected_q_start=expected_q_start,
        expected_allowed_flips=expected_allowed_flips,
        expected_pregrasp_opening_m=expected_pregrasp_opening_m,
        ik_solver=planner.ik,
        base_pose=base_pose,
    )
    if plan.q_grasp is not None:
        report.L2_ik_feasible = True
        report.tcp_offset_z_m = round(float(grasp.tcp_offset_z_m), 5)
        report.flipped_180 = bool(plan.flipped_180)
        report.tcp_ik_pos_err_mm = round(plan.tcp_pos_err_m * 1000.0, 2)
        report.tcp_ik_rot_err_deg = round(plan.tcp_rot_err_deg, 2)
        report.min_joint_margin_deg = round(plan.min_joint_margin_deg, 2)
        report.sigma_min_6d = round(plan.sigma_min_6d, 4)
    if plan.pregrasp_validation is not None:
        report.min_pregrasp_clearance_m = round(plan.pregrasp_validation.min_external_clearance_m, 4)
        report.L3_pregrasp_path_clear = bool(plan.pregrasp_validation.valid)
    if plan.approach_validation is not None:
        report.min_approach_clearance_m = round(plan.approach_validation.min_external_clearance_m, 4)
        report.L4_approach_path_clear = bool(plan.approach_validation.valid)

    if not pre_exec['valid']:
        blocking_str = ';'.join(pre_exec['blocking_reasons'])
        if plan.q_grasp is None:
            return _finish('L2_ik_feasible', f'strict_plan_rejected:{blocking_str}')
        if plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
            return _finish('L3_pregrasp_path_clear', f'strict_plan_rejected:{blocking_str}', planning_collision_rejected=True)
        if plan.approach_validation is not None and not plan.approach_validation.valid:
            return _finish('L4_approach_path_clear', f'strict_plan_rejected:{blocking_str}', planning_collision_rejected=True)
        return _finish('L4_approach_path_clear', f'strict_plan_rejected:{blocking_str}')

    report.planning_feasible = True
    report.executed = True

    stride = max(1, int(render_every))
    hold_pose = tuple(float(v) for v in base_pose) if hold_base_during_grasp else None

    # 1) 严格预开口
    ok_g, rsn_g = wait_gripper_command_strict(
        runtime,
        pre_open_cmd,
        tol=0.03,
        max_steps=150,
        render=render,
        render_every=stride,
        base_hold_pose_w=hold_pose,
        hold_stats=hold_stats,
    )
    if not ok_g:
        return _finish('L3_pregrasp_path_clear', f'exec_pregrasp_opening_{rsn_g}', physical_collision=(rsn_g == 'contact_safety_stop'))

    # 2) transit -> pregrasp -> grasp
    for stage_lbl, q_tgt, spd, fail_l in (
        ('transit', plan.q_transit, transit_speed, 'L3_pregrasp_path_clear'),
        ('pregrasp', plan.q_pregrasp, transit_speed, 'L3_pregrasp_path_clear'),
        ('approach', plan.q_grasp, approach_speed, 'L4_approach_path_clear'),
    ):
        ok, reason, tr = move_arm_tracked_strict(
            runtime, q_tgt, speed=spd, render=render, render_every=stride,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish(fail_l, f'exec_{stage_lbl}_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    q_arrived = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
    actual_tcp, _ = planner.ik.tcp_world_pose(base_pose, q_arrived, grasp.tcp_offset_z_m)
    report.actual_tcp_tracking_err_mm = round(float(np.linalg.norm(actual_tcp - np.asarray(grasp.grasp_center_w))) * 1000.0, 2)

    # 4) 闭合夹爪并保持 1.5 s 建立稳定摩擦力（保留原物理持续闭合与持力语义）
    try:
        close_cmd_id = runtime.submit_gripper_target(0.0, ticket=runtime.safety_ticket())
    except Exception as exc:
        return _finish('L5_contact_established', f'close_submit_rejected:{exc}')
    for step_i in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0 or step_i == 179))) is None:
            return _finish('L5_contact_established', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L5_contact_established', 'close_contact_safety_stop', physical_collision=True)
        res_c = _fetch_receipt(runtime, close_cmd_id)
        failed_c, st_c = is_command_terminal_failure(res_c)
        if failed_c:
            return _finish('L5_contact_established', f'close_command_{st_c}', physical_collision=(st_c == 'safety_stopped'))

    target_after_close = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    close_drift_xy = float(np.linalg.norm(target_after_close[:2] - target_init[:2]))
    opening_after_close = float(runtime.actual_gripper_opening())
    if close_drift_xy > 0.08:
        return _finish('L5_contact_established', f'target_knocked_during_close(drift={close_drift_xy*1000:.1f}mm)')
    if opening_after_close < 0.06:
        return _finish('L5_contact_established', f'gripper_closed_empty(opening={opening_after_close:.3f})')
    report.L5_contact_established = True

    # 5) 严格按 retract_mode 执行（shelf_extract 绝不允许回退到 vertical！）
    min_ext_clr = float(grasp.shelf_extract_min_clearance_m)
    if plan.retract_mode == 'shelf_extract':
        if plan.q_micro_lift is None or not plan.q_extract_waypoints:
            return _finish('L6_lift_achieved', 'strict_shelf_extract_missing_waypoints_no_fallback')
        ok, reason, tr = move_arm_tracked_strict(
            runtime, plan.q_micro_lift, speed=lift_speed, render=render, render_every=stride,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish('L6_lift_achieved', f'exec_micro_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))

        n_wp = len(plan.q_extract_waypoints)
        for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
            ok, reason, tr = move_arm_tracked_strict(
                runtime, q_wp, speed=lift_speed, render=render, render_every=stride,
                settle_steps=18 if wp_i == n_wp - 1 else 4,
                base_hold_pose_w=hold_pose, hold_stats=hold_stats,
            )
            report.arm_joint_travel_rad += tr
            if not ok:
                return _finish('L6_lift_achieved', f'exec_extract_{wp_i}_{reason}', physical_collision=(reason == 'contact_safety_stop'))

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
            ok, reason, tr = move_arm_tracked_strict(
                runtime, plan.q_lift, speed=lift_speed, render=render, render_every=stride,
                base_hold_pose_w=hold_pose, hold_stats=hold_stats,
            )
            report.arm_joint_travel_rad += tr
            if not ok:
                return _finish('L6_lift_achieved', f'exec_post_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))
    elif plan.retract_mode == 'vertical':
        ok, reason, tr = move_arm_tracked_strict(
            runtime, plan.q_lift, speed=lift_speed, render=render, render_every=stride,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish('L6_lift_achieved', f'exec_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))
    else:
        return _finish('L6_lift_achieved', f'invalid_retract_mode:{plan.retract_mode}')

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

    # 6) 稳定悬停保持 2.0 s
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
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.stop_base()

    final_state = target_obj.data.root_state_w[0].detach().cpu().numpy().copy()
    final_pos = final_state[:3]
    final_dz = float(final_pos[2]) - float(target_init[2])
    report.hold_min_dz_m = round(min_dz, 4)
    report.hold_final_dz_m = round(final_dz, 4)
    report.extracted_final_x_m = round(float(final_pos[0]), 4)

    if plan.retract_mode == 'shelf_extract':
        hold_max_x = object_world_max_x(eval_target_spec, final_state[:3], final_state[3:7])
        hold_clr = float(grasp.shelf_front_edge_x) - hold_max_x
        report.hold_end_max_x_m = round(hold_max_x, 4)
        report.hold_end_clearance_m = round(hold_clr, 4)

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
        'strict_shelf_extract_2s_hold_success' if plan.retract_mode == 'shelf_extract' else 'strict_grasp_2s_hold_success',
    )


__all__ = [
    'execute_grasp_6dof_strict',
    'move_arm_tracked_strict',
    'validate_plan_for_strict_execution',
    'wait_gripper_command_strict',
]
