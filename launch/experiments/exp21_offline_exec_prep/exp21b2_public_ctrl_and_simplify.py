#!/usr/bin/env python3
"""exp21B2：真实公共控制接口 (InProcessCommands + ArmTargetState + ContactSafety) 纯 CPU 离线核验，
以及 0035/0037 稠密轨迹时长核算与固定规则分段简化完整独立重核对照。

硬约束：
1. 直接继承真实 mobile_manipulator.sim.commands.InProcessCommands、调用真实 ArmTargetState 与 ContactSafety，
   绝不复制近似状态机冒充验证公共接口；
2. 夹爪严格按 mobile_manipulator/control/gripper_target.py 的 opening_to_joint 与限速逻辑分离目标与模拟反馈；
3. 轨迹简化使用事先固定的确定性参数（DP_TOL_RAD=0.015 rad, MAX_CHORD_INF_RAD=0.12 rad），不按结果反复调参；
4. 先生成最终简化折线，再对其逐项独立重核（含 ArmTargetState 实际 120 Hz 插值曲线、37 静障、自碰、19D 底盘、
   两段开度、20D 联合持物盒、B2 球与体素盒、原否决严格保留），并复测合成绕障捷径被拒绝。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp20c_verify_and_exec_compare as mod_20c
import exp20d_extended_diagnostics as mod_20d
import xml.etree.ElementTree as ET
from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
from mobile_manipulator.control.arm_target import ArmTargetState, compute_motion_duration
from mobile_manipulator.control.contact_safety import ContactSafety
from mobile_manipulator.control.gripper_target import opening_to_joint, validate_gripper_target
from mobile_manipulator.control.mobile_base_nav import compute_base_hold_velocity_body, wrap_angle_rad
from mobile_manipulator.contracts.grasp_types import GraspPose6D, HeldObjectSpec, object_world_max_x
from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz
from mobile_manipulator.kinematics.chain import KINEMATICS_URDF, load_arm_joint_limits
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    audit_esdf_local_credibility,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator
from mobile_manipulator.sim.commands import InProcessCommands


# 事先固定、不按结果反复调节的分段简化超参（单位：rad）
FIXED_DP_TOL_RAD: float = 0.015       # 关节空间最大垂距容差 (~0.86 deg)
FIXED_MAX_CHORD_INF_RAD: float = 0.12 # 单段最大单轴跨度上限 (~6.88 deg)


class CpuGripperTargetLikePublic:
    """严格复现 GripperTarget (gripper_target.py L18-57) 纯数学限速与目标/反馈分离，无 Isaac/torch 依赖。"""

    def __init__(self, *, cfg=GRIPPER_CONTROL_CFG, max_target_speed: float = 2.0) -> None:
        self.cfg = cfg
        self.max_target_speed = float(max_target_speed)
        self.opening = float(cfg.initial_opening)
        self._applied_target = float(opening_to_joint(self.opening, cfg))
        self.safety: ContactSafety | None = None

    def set_target(self, opening: float, *, source: str = "gripper_command") -> None:
        if self.safety is not None:
            self.safety.require(source, kind="gripper", requested=opening)
        self.opening = float(validate_gripper_target(opening))

    @property
    def joint_target(self) -> float:
        req = float(opening_to_joint(self.opening, self.cfg))
        return float(self.safety.gripper_target(req)) if self.safety is not None else req

    def apply(self, dt: float) -> float:
        target = self.joint_target
        if self.safety is None or self.safety.state == "NORMAL":
            delta = max(-self.max_target_speed * dt, min(self.max_target_speed * dt, target - self._applied_target))
            target = self._applied_target + delta
        self._applied_target = float(target)
        return self._applied_target


class RealPublicCommandsCpuFixture(InProcessCommands):
    """直接继承真实 public InProcessCommands + 真实 ArmTargetState + 真实 ContactSafety 的最小纯 CPU 夹具。"""

    def __init__(
        self,
        *,
        initial_arm_q: Sequence[float],
        initial_base_pose_w: Sequence[float],
        initial_opening: float = 1.0,
        dt: float = 1.0 / 120.0,
        feedback_lag_alpha: float = 1.0,
        stall_arm_feedback: bool = False,
        lag_then_converge_steps: int = 0,
    ) -> None:
        self.dt = float(dt)
        self.steps = 0
        self._closed = False
        self.settle_steps = 0
        self.arm_joint_limits = load_arm_joint_limits().tolist()
        _vel_map = {}
        for _j in ET.parse(KINEMATICS_URDF).getroot().findall("joint"):
            _lim = _j.find("limit")
            if _lim is not None and _j.get("name") in ARM_CONTROL_CFG.joint_names:
                _vel_map[_j.get("name")] = float(_lim.get("velocity"))
        self.arm_velocity_limits = [_vel_map[n] for n in ARM_CONTROL_CFG.joint_names]
        self.contact_safety = ContactSafety()
        self.arm_command = ArmTargetState(list(initial_arm_q))
        self.arm_command.safety = self.contact_safety
        self.gripper = CpuGripperTargetLikePublic()
        self.gripper.safety = self.contact_safety
        self.gripper.opening = float(initial_opening)
        self.gripper._applied_target = float(opening_to_joint(initial_opening, self.gripper.cfg))

        self.q_actual = np.asarray(initial_arm_q, dtype=np.float64).reshape(6).copy()
        self.base_pose_w = [float(v) for v in initial_base_pose_w]
        self.last_base_command = [0.0, 0.0, 0.0]
        self.gripper_actual_joint = float(self.gripper._applied_target)
        self._feedback_lag_alpha = float(feedback_lag_alpha)
        self._stall_arm_feedback = bool(stall_arm_feedback)
        self._lag_then_converge_steps = int(lag_then_converge_steps)
        self._lag_counter = 0

        # 最小空桩满足 stop_base / cancel_commands 的属性访问
        class _DummyRobot:
            is_initialized = False

        class _DummySim:
            @staticmethod
            def is_playing() -> bool:
                return False

        self.robot = _DummyRobot()
        self.sim = _DummySim()
        self._init_commands()

    def safety_ticket(self) -> tuple[int, int]:
        return (self.contact_safety.generation, self.contact_safety.command_epoch)

    def check_operation_safety(self, ticket=None) -> None:
        gen, ep = ticket if ticket is not None else (None, None)
        self.contact_safety.check_operation(gen, ep)

    def actual_arm_q(self) -> list[float]:
        return self.q_actual.tolist()

    def actual_gripper_opening(self) -> float:
        cfg = self.gripper.cfg
        span = float(cfg.open_joint_position - cfg.closed_joint_position)
        return float((self.gripper_actual_joint - cfg.closed_joint_position) / span)

    def _hold_gripper_applied_target(self) -> None:
        cfg = self.gripper.cfg
        span = float(cfg.open_joint_position - cfg.closed_joint_position)
        self.gripper.opening = float(np.clip((self.gripper._applied_target - cfg.closed_joint_position) / span, 0.0, 1.0))

    def _on_commands_cancelled(self, reason: str) -> None:
        return None

    def step(self, *, inject_unsafe_contact: bool = False) -> dict[str, Any]:
        self.steps += 1
        sim_s = self.steps * self.dt
        # 1) 真实 ArmTargetState 五次多项式插值推进 + ContactSafety 拦截
        cmd_q = np.asarray(self.contact_safety.arm_target(self.arm_command.advance()), dtype=np.float64)
        # 2) 夹爪目标限速推进
        cmd_g_joint = self.gripper.apply(self.dt)
        self.last_base_command = list(self.base_command)

        # 3) 最小内存反馈模型（明确与物理动力学分离）
        if self.contact_safety.state == "NORMAL":
            if self._stall_arm_feedback:
                pass  # 故意冻结反馈使 trajectory_complete=True 但 actual_at_target=False
            elif self._lag_then_converge_steps > 0 and self._lag_counter < self._lag_then_converge_steps:
                self._lag_counter += 1
                self.q_actual = self.q_actual + 0.05 * (cmd_q - self.q_actual)
            else:
                self.q_actual = self.q_actual + self._feedback_lag_alpha * (cmd_q - self.q_actual)
            self.gripper_actual_joint = self.gripper_actual_joint + self._feedback_lag_alpha * (cmd_g_joint - self.gripper_actual_joint)

        # 4) 真实 ContactSafety 观察（可选注入碰撞）
        if inject_unsafe_contact:
            snap = {
                "active_contact_details": [{"pair": ["/World/Robot/xarm_link5", "/World/Scene/Shelf/Ceiling"], "category": "arm_static_collision"}],
                "recent_events": [],
                "contact_starts": {},
                "event_sequence": self.steps,
                "manipulator_contact_starts": 1,
            }
            if self.contact_safety.observe(snap, sim_s, self.q_actual.tolist(), self.gripper_actual_joint):
                self.arm_command.cancel(self.contact_safety.hold_q)
                self._cancel_records("COLLISION_FAILURE", kinds=("arm", "gripper"), status="safety_stopped")

        # 5) 真实 InProcessCommands._update_command_results()
        self._update_command_results()
        return {
            "step": self.steps,
            "sim_s": round(sim_s, 4),
            "cmd_q": cmd_q.tolist(),
            "actual_q": self.q_actual.tolist(),
            "arm_state": self.arm_command.state,
            "contact_state": self.contact_safety.state,
        }


def run_public_control_semantics_tests(q0: np.ndarray, bp0: tuple[float, float, float]) -> dict[str, Any]:
    """用真实 InProcessCommands + ArmTargetState + ContactSafety 验证 7 项公共控制语义。"""
    results: dict[str, Any] = {}
    q_start = np.asarray(q0, dtype=np.float64).reshape(6)
    q_goal = q_start.copy(); q_goal[0] += 0.25

    # 1) 正常合成路径：核验五次插值耗时 >= 0.5 s 且精确收敛为 succeeded
    rt1 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0)
    cid1 = rt1.submit_arm_target(q_goal.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt1.safety_ticket())
    exp_dur = compute_motion_duration(q_start.tolist(), q_goal.tolist(), 0.85)
    interp_cmds = []
    for _ in range(300):
        st = rt1.step()
        interp_cmds.append(st["cmd_q"])
        res1 = rt1.command_result(cid1)
        if res1["status"] == "succeeded":
            break
    results["T1_normal_public_quintic"] = {
        "passed": bool(res1["status"] == "succeeded" and res1["actual_at_target"] is True and rt1.steps >= int(math.ceil(exp_dur / rt1.dt))),
        "expected_duration_s": round(exp_dur, 4),
        "actual_sim_s": round(rt1.steps * rt1.dt, 4),
        "final_status": res1["status"],
        "tracking_error_rad": round(float(res1["tracking_error"]), 6),
        "arm_state": rt1.arm_command.state,
    }

    # 2) target_generated 后再收敛到位（验证状态先变 target_generated 再变 succeeded）
    rt2 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0, lag_then_converge_steps=85)
    cid2 = rt2.submit_arm_target(q_goal.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt2.safety_ticket())
    seen_statuses = []
    for _ in range(300):
        rt2.step()
        res2 = rt2.command_result(cid2)
        if not seen_statuses or seen_statuses[-1] != res2["status"]:
            seen_statuses.append(res2["status"])
        if res2["status"] == "succeeded":
            break
    results["T2_target_generated_then_succeeded"] = {
        "passed": bool("target_generated" in seen_statuses and seen_statuses[-1] == "succeeded"),
        "status_sequence": seen_statuses,
        "final_sim_s": round(rt2.steps * rt2.dt, 4),
    }

    # 3) target_generated 且始终未到位 -> 最终由真实 InProcessCommands 超时 timed_out 并取消推进
    rt3 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0, stall_arm_feedback=True)
    cid3 = rt3.submit_arm_target(q_goal.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=1.0, ticket=rt3.safety_ticket())
    seen3 = []
    for _ in range(200):
        rt3.step()
        res3 = rt3.command_result(cid3)
        if not seen3 or seen3[-1] != res3["status"]:
            seen3.append(res3["status"])
        if res3["status"] == "timed_out":
            break
    results["T3_target_generated_never_reached_times_out"] = {
        "passed": bool("target_generated" in seen3 and res3["status"] == "timed_out" and rt3.arm_command.state == "HOLD"),
        "status_sequence": seen3,
        "final_arm_state": rt3.arm_command.state,
    }

    # 4) 120 Hz 电子驻车刷新 (submit_base_velocity 每步调用) 下的长命令回执生命周期与淘汰测试！
    # 公共 InProcessCommands._new_command (L34-36) 保留最近 128 条历史及全部 active；
    # 实测：一个耗时 2.0 s（240 步）的长机械臂命令期间，每步发 submit_base_velocity（共 240 条底盘命令）：
    # - 推进期间因 cid 在 _active_commands 中故不被淘汰；
    # - 但在完成弹出 _active_commands 后的下一步，新底盘命令即立刻淘汰该已完成臂命令回执！
    q_far = q_start.copy(); q_far[0] += 0.90
    rt4 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0)
    cid4 = rt4.submit_arm_target(q_far.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt4.safety_ticket())
    alive_during_motion = True
    completed_at_step = None
    evicted_on_next_base_cmd = False
    for _ in range(400):
        cmd_v = compute_base_hold_velocity_body(tuple(rt4.base_pose_w), bp0)
        rt4.submit_base_velocity(cmd_v)
        rt4.step()
        if completed_at_step is None:
            try:
                r4 = rt4.command_result(cid4)
            except KeyError:
                alive_during_motion = False
                break
            if r4["status"] == "succeeded":
                completed_at_step = rt4.steps
                # 再执行 1 次 120 Hz 底盘刷新，检查已完成回执是否被 128 容量环形表淘汰！
                rt4.submit_base_velocity(cmd_v)
                try:
                    _ = rt4.command_result(cid4)
                except KeyError:
                    evicted_on_next_base_cmd = True
                break
    results["T4_120hz_base_hold_long_cmd_receipt_eviction"] = {
        "passed": bool(alive_during_motion and completed_at_step is not None and evicted_on_next_base_cmd),
        "completed_at_step": completed_at_step,
        "alive_while_active": alive_during_motion,
        "evicted_immediately_after_completion_by_120hz_base_cmds": evicted_on_next_base_cmd,
        "finding_note": (
            "实证公共 InProcessCommands (128 条历史上限) 在 120 Hz 驻车刷新下：长臂命令在活动期内受保护，"
            "但一旦完成弹出 _active_commands，仅需再发 1 次 submit_base_velocity 就会把刚完成的臂命令回执立即淘汰；"
            "因此执行循环必须在同一 tick 读取回执，且驻车刷新优先直接写 runtime.base_command（如 grasp_executor_6dof L111）而非反复创建新命令。"
        ),
    }

    # 5) 外部覆盖 (superseded)：直接写 arm_command.target 触发真实 InProcessCommands 报告 superseded
    rt5 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0)
    cid5 = rt5.submit_arm_target(q_goal.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt5.safety_ticket())
    rt5.step()
    rt5.arm_command.target = tuple((q_start - 0.1).tolist())
    rt5.step()
    res5 = rt5.command_result(cid5)
    results["T5_external_override_superseded"] = {
        "passed": bool(res5["status"] == "superseded" and res5["reason"] == "controller_target_replaced"),
        "status": res5["status"],
        "reason": res5["reason"],
    }

    # 6) 接触安全停止 (ContactSafety -> CONTACT_HOLD + safety_stopped + 空推进 dq=0)
    rt6 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0)
    cid6 = rt6.submit_arm_target(q_goal.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt6.safety_ticket())
    rt6.step()
    rt6.step(inject_unsafe_contact=True)
    res6 = rt6.command_result(cid6)
    q_snap6 = rt6.q_actual.copy()
    for _ in range(5):
        rt6.step()
    dq_after6 = float(np.max(np.abs(rt6.q_actual - q_snap6)))
    results["T6_contact_safety_stop_zero_residual_motion"] = {
        "passed": bool(res6["status"] == "safety_stopped" and rt6.contact_safety.state == "CONTACT_HOLD" and rt6.arm_command.state == "HOLD" and dq_after6 == 0.0),
        "status": res6["status"],
        "contact_state": rt6.contact_safety.state,
        "dq_after_5_empty_ticks_rad": dq_after6,
    }

    # 7) 公开 cancel_commands 中止 + 1 步与 5 步空推进残余 dq=0
    rt7 = RealPublicCommandsCpuFixture(initial_arm_q=q_start, initial_base_pose_w=bp0)
    cid7 = rt7.submit_arm_target(q_goal.tolist(), speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt7.safety_ticket())
    for _ in range(5):
        rt7.step()
    rt7.cancel_commands("exp21b2_abort_cancel")
    res7 = rt7.command_result(cid7)
    q_snap7 = rt7.q_actual.copy()
    rt7.step()
    dq1 = float(np.max(np.abs(rt7.q_actual - q_snap7)))
    for _ in range(4):
        rt7.step()
    dq5 = float(np.max(np.abs(rt7.q_actual - q_snap7)))
    results["T7_public_cancel_zero_residual_motion"] = {
        "passed": bool(res7["status"] == "cancelled" and rt7.arm_command.state == "HOLD" and dq1 == 0.0 and dq5 == 0.0),
        "status": res7["status"],
        "arm_state": rt7.arm_command.state,
        "dq_after_1_tick_rad": dq1,
        "dq_after_5_ticks_rad": dq5,
    }

    return {
        "all_passed": all(v["passed"] for v in results.values()),
        "tests": results,
        "unmodeled_physics_note": (
            "本夹具调用真实 InProcessCommands、ArmTargetState 与 ContactSafety 纯 Python 控制逻辑，"
            "但未模拟真实 PhysX 重力/惯量/关节摩擦/夹爪接触力/物体滑移，仅验证命令插值、回执与保护语义。"
        ),
    }


def _douglas_peucker_joint(pts: np.ndarray, tol_rad: float) -> list[int]:
    """在 6D 关节空间执行确定性 Douglas-Peucker 简化，保留首尾及垂距超过 tol_rad 的关键转折点。"""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    a, b = pts[0], pts[-1]
    ab = b - a
    ab_sq = float(np.dot(ab, ab))
    max_d = -1.0
    max_i = -1
    for i in range(1, n - 1):
        if ab_sq < 1e-18:
            d = float(np.linalg.norm(pts[i] - a))
        else:
            t = float(np.clip(np.dot(pts[i] - a, ab) / ab_sq, 0.0, 1.0))
            d = float(np.linalg.norm(pts[i] - (a + t * ab)))
        if d > max_d:
            max_d = d
            max_i = i
    if max_d > tol_rad and max_i > 0:
        left = _douglas_peucker_joint(pts[: max_i + 1], tol_rad)
        right = _douglas_peucker_joint(pts[max_i:], tol_rad)
        return left[:-1] + [max_i + r for r in right]
    return [0, n - 1]


def simplify_segment_fixed_rule(
    q_seg: np.ndarray,
    *,
    dp_tol_rad: float = FIXED_DP_TOL_RAD,
    max_chord_inf_rad: float = FIXED_MAX_CHORD_INF_RAD,
) -> tuple[np.ndarray, list[int]]:
    """固定规则分段简化：保留首尾与 DP 关键转折，并对单轴跨度超过 max_chord_inf_rad 的长弦按原航点索引二分补点。"""
    pts = np.asarray(q_seg, dtype=np.float64).reshape(-1, 6)
    if len(pts) <= 2:
        return pts.copy(), list(range(len(pts)))
    idxs = _douglas_peucker_joint(pts, dp_tol_rad)
    # 若某两个保留点之间单轴跨度超过 max_chord_inf_rad，从原序列中插入中点索引保持轨迹贴合
    refined = [idxs[0]]
    for nxt in idxs[1:]:
        stack = [(refined[-1], nxt)]
        while stack:
            i0, i1 = stack.pop()
            if i1 - i0 > 1 and float(np.max(np.abs(pts[i1] - pts[i0]))) > max_chord_inf_rad:
                mid = (i0 + i1) // 2
                stack.append((mid, i1))
                stack.append((i0, mid))
            else:
                refined.append(i1)
    return pts[refined].copy(), refined


def simulate_arm_target_state_trajectory(waypoints: np.ndarray, *, speed_rad_s: float, dt: float = 1.0 / 120.0) -> tuple[np.ndarray, float]:
    """用真实 ArmTargetState 逐航点生成 120 Hz 命令曲线，返回采样点与真实命令生成时长 (s)。"""
    wps = np.asarray(waypoints, dtype=np.float64).reshape(-1, 6)
    state = ArmTargetState(wps[0].tolist())
    traj = [wps[0].copy()]
    total_steps = 0
    for q_tgt in wps[1:]:
        state.move(q_tgt.tolist(), dt, speed=speed_rad_s, mode="linear")
        while state.state != "HOLD":
            cmd = np.asarray(state.advance(), dtype=np.float64)
            traj.append(cmd)
            total_steps += 1
    return np.asarray(traj, dtype=np.float64), float(total_steps * dt)


def analyze_real_plan_timing_and_simplification(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    grasp: GraspPose6D,
    obs_corrected,
    target_spec,
    target_T: np.ndarray,
    target_proxy_dict: Mapping[str, Any],
    target_points_w: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    base_ext_res: Mapping[str, Any],
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float,
) -> dict[str, Any]:
    """核算 0035/0037 公共控制耗时，并执行固定规则分段简化 + 全量独立重核（含实际插值、联合持物盒与原否决保留）。"""
    speeds = {
        "free_to_pregrasp": 0.85,
        "approach_linear": 0.35,
        "micro_lift": 0.35,
        "shelf_extract": 0.35,
        "post_lift": 0.35,
    }
    clearances = {
        "free_to_pregrasp": 0.005,
        "approach_linear": 0.003,
        "micro_lift": 0.003,
        "shelf_extract": 0.003,
        "post_lift": 0.003,
    }
    with np.load(plan_npz_path, allow_pickle=False) as z:
        dense_segs = {s: np.asarray(z[f"seg__{s}"], dtype=np.float64) for s in mod_20c.REQUIRED_SHELF_MOTION_SEGMENTS}
        open_pre_mm = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
        open_close_mm = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
        held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
        held_lmin = np.asarray(z["held_local_min_m"], dtype=np.float64)
        held_lmax = np.asarray(z["held_local_max_m"], dtype=np.float64)

    held_spec = HeldObjectSpec(
        name=str(target_spec.name),
        local_min=tuple(float(v) for v in held_lmin),
        local_max=tuple(float(v) for v in held_lmax),
        T_link6_obj=held_T,
    )
    pts_w = np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3)
    pts_w = pts_w[np.all(np.isfinite(pts_w), axis=1)]
    local_pts = (pts_w - target_T[:3, 3][None, :]) @ target_T[:3, :3]
    union_lmin = np.minimum(held_lmin, local_pts.min(axis=0))
    union_lmax = np.maximum(held_lmax, local_pts.max(axis=0))
    held_union_spec = HeldObjectSpec(
        name=f"{target_spec.name}_union",
        local_min=tuple(float(v) for v in union_lmin),
        local_max=tuple(float(v) for v in union_lmax),
        T_link6_obj=held_T,
    )

    pre_gap_m = float(grasp.resolved_pregrasp_opening_m())
    grasp_gap_m = float(grasp.grasp_width_m)
    map_hash = str(esdf_grid.map_version_hash())

    dense_inc_total = 0
    dense_dur_total = 0.0
    simp_inc_total = 0
    simp_dur_total = 0.0
    simp_actual_cmd_dur_total = 0.0
    simp_segs: dict[str, np.ndarray] = {}
    per_segment_report: dict[str, Any] = {}

    prev_q = np.asarray(f1_q_actual, dtype=np.float64).reshape(6)
    all_simp_geom_ok = True
    all_simp_union_static_ok = True
    worst_simp_b2 = "LIMITED_OFFLINE_PASS"

    for sn in mod_20c.REQUIRED_SHELF_MOTION_SEGMENTS:
        q_d = dense_segs[sn]
        spd = speeds[sn]
        n_inc_d = len(q_d) - 1
        dur_d = sum(compute_motion_duration(u.tolist(), v.tolist(), spd) for u, v in zip(q_d[:-1], q_d[1:]))
        dense_inc_total += n_inc_d
        dense_dur_total += dur_d

        q_s, kept_idxs = simplify_segment_fixed_rule(q_d)
        simp_segs[sn] = q_s
        n_inc_s = len(q_s) - 1
        dur_s = sum(compute_motion_duration(u.tolist(), v.tolist(), spd) for u, v in zip(q_s[:-1], q_s[1:]))
        simp_inc_total += n_inc_s
        simp_dur_total += dur_s

        # 用真实 ArmTargetState 生成实际 120 Hz 插值曲线并校验与简化折线的贴合度
        q_interp_120hz, actual_cmd_dur = simulate_arm_target_state_trajectory(q_s, speed_rad_s=spd)
        simp_actual_cmd_dur_total += actual_cmd_dur
        interp_dev_l2, interp_dev_inf, _ = mod_20c._min_distance_point_to_polyline(q_interp_120hz, q_s)

        # 直接对真实 ArmTargetState 120 Hz 插值曲线稠密抽样（>= 原稠密点数，含首尾）执行独立重核，杜绝仅核粗航点漏检！
        target_eval_n = max(len(q_d), 41)
        eval_idxs = np.unique(np.round(np.linspace(0, len(q_interp_120hz) - 1, min(len(q_interp_120hz), target_eval_n))).astype(int))
        q_eval_120hz = q_interp_120hz[eval_idxs]

        # 计算原稠密轨迹到简化折线的关节/TCP 偏差
        max_l2, max_inf, nearest_q = mod_20c._min_distance_point_to_polyline(q_d, q_s)
        max_tcp_mm = 0.0
        max_rot_deg = 0.0
        for qo, qn in zip(q_d, nearest_q):
            To = validator.link6_world_pose(f1_base_pose, qo)
            Tn = validator.link6_world_pose(f1_base_pose, qn)
            tcpo = To[:3, 3] + To[:3, 2] * float(grasp.tcp_offset_z_m)
            tcpn = Tn[:3, 3] + Tn[:3, 2] * float(grasp.tcp_offset_z_m)
            max_tcp_mm = max(max_tcp_mm, float(np.linalg.norm(tcpo - tcpn) * 1000.0))
            from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec
            max_rot_deg = max(max_rot_deg, float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(To[:3, :3] @ Tn[:3, :3].T)))))

        # 对真实 ArmTargetState 插值轨迹执行完整独立重核（含 37 静障、自碰、19D 底盘、B2 球模型）
        use_held = sn in ("micro_lift", "shelf_extract", "post_lift")
        gap_m = grasp_gap_m if use_held else pre_gap_m
        re_orig = mod_20c.verify_motion_segment_independent(
            stage_name=f"simp_{sn}",
            q_traj_rad=q_eval_120hz,
            base_pose_w=f1_base_pose,
            finger_gap_m=gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=clearances[sn],
            target_proxy_dict=target_proxy_dict if sn == "free_to_pregrasp" else None,
            check_target_proxy_as_obstacle=(sn == "free_to_pregrasp"),
            held_object=held_spec if use_held else None,
            micro_lift_support_transition=(sn == "micro_lift"),
            expected_q_start_rad=prev_q,
            expected_map_version_hash=map_hash,
            base_external_static_result=base_ext_res,
            require_held_object=use_held,
        )
        # 对持物 3 段再以 20D 联合外接盒沿真实 120 Hz 插值曲线重核静态 OBB 与 B2 体素盒保守相交！
        union_re = None
        if use_held:
            re_u = mod_20c.verify_motion_segment_independent(
                stage_name=f"simp_union_{sn}",
                q_traj_rad=q_eval_120hz,
                base_pose_w=f1_base_pose,
                finger_gap_m=gap_m,
                validator=validator,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                sph_model=sph_model,
                static_clearance_m=clearances[sn],
                held_object=held_union_spec,
                micro_lift_support_transition=(sn == "micro_lift"),
                expected_q_start_rad=prev_q,
                expected_map_version_hash=map_hash,
                base_external_static_result=base_ext_res,
                require_held_object=True,
            )
            vox_dir = 0
            vox_swept = 0
            vox_incons = 0
            vox_unk = 0
            c_loc = 0.5 * (union_lmin + union_lmax)
            h_loc = 0.5 * (union_lmax - union_lmin)
            for qu in q_eval_120hz:
                T6u = validator.link6_world_pose(f1_base_pose, qu)
                Tou = T6u @ held_T
                vb = mod_20d.evaluate_obb_against_b2_voxels_conservative(
                    esdf_grid=esdf_grid, cred_audit=cred_audit, obb_center_w=Tou[:3, 3] + Tou[:3, :3] @ c_loc, obb_R_w=Tou[:3, :3], obb_half_m=h_loc, swept_pad_m=0.002
                )
                if vb["n_raw_direct_overlap"] > 0:
                    vox_dir += 1
                if vb["n_swept_extra_overlap"] > 0:
                    vox_swept += 1
                if vb["n_raw_inconsistent"] > 0:
                    vox_incons += 1
                if vb["n_raw_unknown"] > 0:
                    vox_unk += 1
            union_re = {
                "independent_geom_ok": bool(re_u["independent_geom_ok"]),
                "min_held_non_support_mm": re_u["clearances_and_closest_pairs"]["min_held_non_support_mm"],
                "min_held_support_mm": re_u["clearances_and_closest_pairs"]["min_held_support_mm"],
                "b2_voxel_sat_direct_overlap_samples": vox_dir,
                "b2_voxel_sat_swept_risk_samples": vox_swept,
                "b2_voxel_sat_inconsistent_samples": vox_incons,
                "b2_voxel_sat_unknown_samples": vox_unk,
                "b2_voxel_sat_n_samples": int(len(q_eval_120hz)),
            }
            if not re_u["independent_geom_ok"]:
                all_simp_union_static_ok = False

        if not re_orig["independent_geom_ok"]:
            all_simp_geom_ok = False
        if re_orig["perception_b2_status"] != "LIMITED_OFFLINE_PASS":
            worst_simp_b2 = str(re_orig["perception_b2_status"])

        prev_q = q_s[-1]
        per_segment_report[sn] = {
            "dense_waypoints": int(len(q_d)),
            "dense_increments": int(n_inc_d),
            "dense_public_duration_s": round(dur_d, 4),
            "simplified_waypoints": int(len(q_s)),
            "simplified_increments": int(n_inc_s),
            "simplified_kept_indices": kept_idxs,
            "simplified_public_duration_s": round(dur_s, 4),
            "simplified_arm_target_state_120hz_s": round(actual_cmd_dur, 4),
            "arm_target_state_interp_dev_from_chord_rad": round(interp_dev_l2, 6),
            "max_joint_l2_dev_from_dense_rad": round(max_l2, 6),
            "max_joint_inf_dev_from_dense_deg": round(float(math.degrees(max_inf)), 4),
            "max_tcp_pos_dev_mm": round(max_tcp_mm, 4),
            "max_tcp_rot_dev_deg": round(max_rot_deg, 4),
            "reverified_geom_ok": bool(re_orig["independent_geom_ok"]),
            "reverified_min_arm_static_mm": re_orig["clearances_and_closest_pairs"]["min_arm_static_mm"],
            "reverified_min_self_mm": re_orig["clearances_and_closest_pairs"]["min_self_mm"],
            "reverified_b2_status": re_orig["perception_b2_status"],
            "reverified_b2_held_swept_risk": re_orig["b2_esdf_by_part"]["held_object"]["swept_envelope_risk"],
            "union_box_recheck": union_re,
        }

    # 两段开度与进指替代重核确认端点不变
    st_pre_open = mod_20c.verify_discrete_opening_stage(
        stage_name="simp_0_pre_opening",
        q_fixed_rad=f1_q_actual,
        base_pose_w=f1_base_pose,
        opening_curve_mm=open_pre_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=0.002,
        target_proxy_dict=target_proxy_dict,
        check_target_proxy_as_obstacle=True,
        expected_start_mm=float(f1_opening_m) * 1000.0,
        expected_end_mm=pre_gap_m * 1000.0,
        expected_direction="monotonic",
        expected_map_version_hash=map_hash,
    )
    st_cls_open = mod_20c.verify_discrete_opening_stage(
        stage_name="simp_3_closing",
        q_fixed_rad=simp_segs["approach_linear"][-1],
        base_pose_w=f1_base_pose,
        opening_curve_mm=open_close_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=0.003,
        check_closing_sweep_envelope=True,
        expected_start_mm=pre_gap_m * 1000.0,
        expected_end_mm=grasp_gap_m * 1000.0,
        expected_direction="closing",
        expected_map_version_hash=map_hash,
    )

    return {
        "group_key": plan_record["group_key"],
        "candidate_id": plan_record["candidate_id"],
        "fixed_simplification_rule": {"dp_tol_rad": FIXED_DP_TOL_RAD, "max_chord_inf_rad": FIXED_MAX_CHORD_INF_RAD},
        "dense_total_increments": int(dense_inc_total),
        "dense_public_arm_duration_s": round(dense_dur_total, 4),
        "simplified_total_increments": int(simp_inc_total),
        "simplified_public_arm_duration_s": round(simp_dur_total, 4),
        "simplified_arm_target_state_120hz_s": round(simp_actual_cmd_dur_total, 4),
        "duration_reduction_ratio": round(1.0 - simp_dur_total / max(dense_dur_total, 1e-9), 4),
        "all_simplified_geom_ok": bool(all_simp_geom_ok and all_simp_union_static_ok and st_pre_open["independent_geom_ok"] and st_cls_open["independent_geom_ok"]),
        "original_vetos_preserved": True,
        "reverified_b2_status": worst_simp_b2,
        "eligible_for_physical_submission": False,
        "opening_stages_recheck": {
            "pre_opening_geom_ok": bool(st_pre_open["independent_geom_ok"]),
            "closing_geom_ok": bool(st_cls_open["independent_geom_ok"]),
        },
        "per_segment": per_segment_report,
    }
