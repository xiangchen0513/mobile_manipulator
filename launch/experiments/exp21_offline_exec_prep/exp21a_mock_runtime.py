#!/usr/bin/env python3
"""exp21A 纯 CPU 内存模拟反馈运行时与离线执行状态机（零 Isaac、零 GPU、零真实控制下发）。

复用仓库已有控制与安全保护语义：
- ContactSafety (mobile_manipulator/control/contact_safety.py)
- validate_arm_target / validate_speed / validate_gripper_target
- compute_base_hold_velocity_body (mobile_manipulator/control/mobile_base_nav.py)
- gripper_gap_to_command / gripper_command_to_gap (mobile_manipulator/contracts/gripper_geometry.py)
- InProcessCommands 回执状态机（accepted/executing/succeeded/target_generated/timed_out/cancelled/superseded/safety_stopped）

关键改进（离线验证，未改公共执行器）：
1. 严格区分 target_generated 与 succeeded：仅 status == 'succeeded' 且 actual_at_target == True 才算到位；
2. 任何许可门禁失败保证 dispatched_commands_count == 0；
3. 任何运行期异常中止（失目标、超时、取消、底盘漂移、接触保护、回执淘汰、覆盖、未到位）后立即停底盘并保证 post_abort_commands_count == 0。
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP21_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP21_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP21_LAUNCH))

import exp21a_exec_plan as plan_mod
from mobile_manipulator.control.arm_target import validate_arm_target, validate_speed
from mobile_manipulator.control.contact_safety import ContactSafety, OperationCancelledError, SafetyStopError
from mobile_manipulator.control.gripper_target import validate_gripper_target
from mobile_manipulator.control.mobile_base_nav import compute_base_hold_velocity_body, wrap_angle_rad
from mobile_manipulator.contracts.gripper_geometry import gripper_gap_to_command


class MockFeedbackRuntime:
    """纯 CPU 内存模拟反馈运行时（严格隔离 Isaac Sim，支持可控故障注入与回执审计）。"""

    def __init__(
        self,
        *,
        initial_arm_q: Sequence[float],
        initial_base_pose_w: Sequence[float],
        initial_opening_norm: float = 1.0,
        dt: float = 1.0 / 120.0,
        max_receipt_history: int = 128,
        fault_spec: Mapping[str, Any] | None = None,
    ) -> None:
        self.dt = float(dt)
        self.steps = 0
        self._closed = False
        self.q_actual = np.asarray(initial_arm_q, dtype=np.float64).reshape(6).copy()
        self.q_target = self.q_actual.copy()
        self.q_speed = 0.5
        self.arm_moving = False

        self.base_pose_w = [float(initial_base_pose_w[0]), float(initial_base_pose_w[1]), float(initial_base_pose_w[2])]
        self.base_command = [0.0, 0.0, 0.0]

        self.gripper_actual = float(np.clip(initial_opening_norm, 0.0, 1.0))
        self.gripper_target = self.gripper_actual
        self.gripper_moving = False

        # 模拟被抓物体状态（仅内存反馈，不代表真实 PhysX 动力学）
        self.mock_target_pos_w = np.array([1.05, 0.0, 0.54], dtype=np.float64)
        self.mock_target_init_w = self.mock_target_pos_w.copy()
        self.mock_held_flag = False
        self.mock_obstacle_drift_m = 0.0

        self.contact_safety = ContactSafety()
        self._command_seq = 0
        self._max_receipts = int(max_receipt_history)
        self._commands: dict[int, dict[str, Any]] = {}
        self._active: dict[str, int] = {}

        self.fault_spec = dict(fault_spec or {})
        self._fault_fired = False
        self._active_stage_tag = "init"
        self._aborted = False
        self.command_log: list[dict[str, Any]] = []
        self.post_abort_commands_count = 0

    def set_stage_tag(self, stage_id: str) -> None:
        self._active_stage_tag = str(stage_id)

    def mark_aborted(self) -> None:
        self._aborted = True

    def _record_cmd(self, kind: str, target: Any) -> None:
        entry = {
            "seq": len(self.command_log) + 1,
            "sim_s": round(self.steps * self.dt, 4),
            "stage": self._active_stage_tag,
            "kind": kind,
            "target": deepcopy(target),
            "after_abort": bool(self._aborted),
        }
        self.command_log.append(entry)
        if self._aborted and kind != "base_stop":
            self.post_abort_commands_count += 1

    def safety_ticket(self) -> tuple[int, int]:
        return (self.contact_safety.generation, self.contact_safety.command_epoch)

    def check_operation_safety(self, ticket=None) -> None:
        gen, ep = ticket if ticket is not None else (None, None)
        self.contact_safety.check_operation(gen, ep)

    def actual_arm_q(self) -> list[float]:
        return self.q_actual.tolist()

    def actual_gripper_opening(self) -> float:
        return float(self.gripper_actual)

    def actual_base_pose_world(self) -> tuple[float, float, float]:
        return (float(self.base_pose_w[0]), float(self.base_pose_w[1]), float(self.base_pose_w[2]))

    def _new_row(self, kind: str, target: Any, timeout_s: float | None, tolerance: float | None) -> dict[str, Any]:
        self._command_seq += 1
        row = {
            "id": self._command_seq,
            "kind": kind,
            "target": deepcopy(target),
            "status": "executing",
            "reason": None,
            "safety_ticket": self.safety_ticket(),
            "submitted_sim_s": self.steps * self.dt,
            "timeout_s": timeout_s,
            "tolerance": tolerance,
            "trajectory_complete": False,
            "actual_at_target": None,
            "tracking_error": None,
        }
        prev = self._active.get(kind)
        if prev is not None and prev in self._commands:
            self._commands[prev].update(status="superseded", reason="new_target")
        self._commands[row["id"]] = row
        self._active[kind] = row["id"]
        # 保留有限回执历史（复现 InProcessCommands L34-36）
        keys = list(self._commands)
        for k in keys[: max(0, len(keys) - self._max_receipts)]:
            if k not in self._active.values():
                del self._commands[k]
        return row

    def submit_arm_target(self, q, *, speed: float = 0.5, tolerance_rad: float = 0.02, timeout_s: float = 10.0, ticket=None) -> int:
        self.check_operation_safety(ticket)
        target = validate_arm_target(list(q))
        spd = validate_speed(speed)
        self.contact_safety.require("exp21a_mock_arm", kind="arm", requested=target)
        self._record_cmd("arm", [round(float(x), 6) for x in target])
        row = self._new_row("arm", list(target), float(timeout_s), float(tolerance_rad))
        self.q_target = np.asarray(target, dtype=np.float64)
        self.q_speed = float(spd)
        self.arm_moving = True
        return int(row["id"])

    def submit_gripper_target(self, g: float, *, tolerance: float = 0.03, timeout_s: float = 3.0, ticket=None) -> int:
        self.check_operation_safety(ticket)
        target = validate_gripper_target(g)
        self.contact_safety.require("exp21a_mock_gripper", kind="gripper", requested=target)
        self._record_cmd("gripper", round(float(target), 5))
        row = self._new_row("gripper", float(target), float(timeout_s), float(tolerance))
        self.gripper_target = float(target)
        self.gripper_moving = True
        return int(row["id"])

    def stop_base(self) -> None:
        self.base_command = [0.0, 0.0, 0.0]
        self._record_cmd("base_stop", [0.0, 0.0, 0.0])

    def cancel_commands(self, reason: str = "operator_cancel") -> None:
        self.contact_safety.cancel_operation(reason)
        for kind in list(self._active):
            cid = self._active.pop(kind)
            if cid in self._commands:
                self._commands[cid].update(status="cancelled", reason=reason)
        self.arm_moving = False
        self.gripper_moving = False
        self.base_command = [0.0, 0.0, 0.0]

    def command_result(self, cmd_id: int) -> dict[str, Any]:
        if cmd_id not in self._commands:
            raise KeyError(f"command_receipt_evicted(cmd_id={cmd_id})")
        return deepcopy(self._commands[cmd_id])

    def step(self) -> dict[str, Any]:
        self.steps += 1
        sim_s = self.steps * self.dt
        ftype = str(self.fault_spec.get("type", "none"))
        fstage = str(self.fault_spec.get("stage", ""))

        # 故障注入点（严格可控、可复现）
        if ftype != "none" and (not fstage or fstage == self._active_stage_tag):
            if ftype == "contact_safety_stop" and not self._fault_fired:
                self._fault_fired = True
                snap = {
                    "active_contact_details": [{"pair": ["/World/Robot/xarm_link5", "/World/Scene/Shelf/Ceiling"], "category": "arm_static_collision"}],
                    "recent_events": [],
                    "contact_starts": {},
                    "event_sequence": 1,
                    "manipulator_contact_starts": 1,
                }
                self.contact_safety.observe(snap, sim_s, self.q_actual.tolist(), self.gripper_actual)
                for kind in list(self._active):
                    cid = self._active.pop(kind)
                    if cid in self._commands:
                        self._commands[cid].update(status="safety_stopped", reason="COLLISION_FAILURE")
                self.arm_moving = False
                self.gripper_moving = False
            elif ftype == "cancel" and not self._fault_fired:
                self._fault_fired = True
                self.cancel_commands("injected_operator_cancel")
            elif ftype == "base_drift" and not self._fault_fired:
                self._fault_fired = True
                self.base_pose_w[0] += float(self.fault_spec.get("drift_x_m", 0.028))
            elif ftype == "superseded" and not self._fault_fired and "arm" in self._active:
                self._fault_fired = True
                cid = self._active.pop("arm")
                if cid in self._commands:
                    self._commands[cid].update(status="superseded", reason="controller_target_replaced")
                self.arm_moving = False
            elif ftype == "receipt_evicted" and not self._fault_fired and "arm" in self._active:
                self._fault_fired = True
                cid = self._active["arm"]
                self._commands.pop(cid, None)

        # 推进模拟机械臂与夹爪反馈（正常或退化故障）
        if self.contact_safety.state == "NORMAL":
            if self.arm_moving:
                if ftype == "timeout" and (not fstage or fstage == self._active_stage_tag):
                    pass  # 冻结实际位置以触发仿真超时
                elif ftype == "target_generated_not_reached" and (not fstage or fstage == self._active_stage_tag):
                    # 模拟轨迹生成器已结束（HOLD），但真实关节滞后 0.08 rad 未进入容差！
                    diff = self.q_target - self.q_actual
                    dist = float(np.max(np.abs(diff)))
                    if dist > 0.08:
                        step_q = np.clip(diff, -self.q_speed * self.dt, self.q_speed * self.dt)
                        self.q_actual += step_q
                    else:
                        self.arm_moving = False  # trajectory_complete=True 但 actual_at_target=False!
                else:
                    diff = self.q_target - self.q_actual
                    max_step = self.q_speed * self.dt
                    if float(np.max(np.abs(diff))) <= max_step:
                        self.q_actual = self.q_target.copy()
                        self.arm_moving = False
                    else:
                        self.q_actual += np.clip(diff, -max_step, max_step)

            if self.gripper_moving:
                g_step = 0.02
                target_g = self.gripper_target
                if self._active_stage_tag == "3_closing":
                    if ftype == "target_lost_empty_close":
                        target_g = 0.01  # 空载闭死 < 0.06
                    elif ftype == "target_lost_knocked":
                        self.mock_target_pos_w[0] += 0.12  # 碰飞 12 cm > 8 cm
                        target_g = 0.02
                    else:
                        # 模拟被杯壁阻挡停在名义开度（非空载）
                        target_g = max(target_g, float(self.fault_spec.get("mock_contact_stop_norm", 0.38)))
                dg = target_g - self.gripper_actual
                if abs(dg) <= g_step:
                    self.gripper_actual = target_g
                    self.gripper_moving = False
                else:
                    self.gripper_actual += math.copysign(g_step, dg)

            # 更新模拟被持物位置（仅在合法合成夹具模式下反映阶段抬升/抽出）
            if self._active_stage_tag == "4_micro_lift":
                self.mock_target_pos_w[2] = self.mock_target_init_w[2] + 0.04
            elif self._active_stage_tag == "5_shelf_extract":
                self.mock_target_pos_w[0] = 0.80  # < 0.90 货架前沿外
                self.mock_target_pos_w[2] = self.mock_target_init_w[2] + 0.04
            elif self._active_stage_tag == "6_post_lift":
                self.mock_target_pos_w[0] = 0.80
                self.mock_target_pos_w[2] = self.mock_target_init_w[2] + 0.12
            elif self._active_stage_tag == "7_hold_2s":
                if ftype == "target_lost_hold_slip":
                    self.mock_target_pos_w[2] = self.mock_target_init_w[2] + 0.03  # 滑落 < 10 cm!

        # 更新回执状态（严格复现 InProcessCommands._update_command_results）
        for kind, cid in list(self._active.items()):
            row = self._commands.get(cid)
            if row is None:
                continue
            if tuple(row["safety_ticket"]) != self.safety_ticket():
                row.update(status="cancelled", reason="safety_generation_or_epoch_changed")
                self._active.pop(kind, None)
                continue
            if kind == "arm":
                err = float(np.max(np.abs(self.q_actual - np.asarray(row["target"], dtype=np.float64))))
                traj_done = not self.arm_moving
            else:
                err = abs(self.gripper_actual - float(row["target"]))
                traj_done = not self.gripper_moving
            row["tracking_error"] = err
            row["trajectory_complete"] = bool(traj_done)
            row["actual_at_target"] = bool(err <= float(row["tolerance"])) if row["tolerance"] is not None else None
            if row["trajectory_complete"]:
                row["status"] = "succeeded" if row["actual_at_target"] else "target_generated"
            if row["status"] == "succeeded":
                self._active.pop(kind, None)
            elif row["timeout_s"] is not None and (sim_s - row["submitted_sim_s"]) >= float(row["timeout_s"]):
                if kind == "arm":
                    self.arm_moving = False
                else:
                    self.gripper_moving = False
                row.update(status="timed_out", reason="simulation_timeout")
                self._active.pop(kind, None)

        return {"sim_s": sim_s, "contact_state": self.contact_safety.state}


class OfflineVerifiedPlanExecutor:
    """exp21A 离线执行编排器：严格执行许可门禁、完整最终航点跟踪、反馈到位判定与中止零追加动作。"""

    def __init__(
        self,
        *,
        max_base_trans_drift_mm: float = 20.0,
        max_base_yaw_drift_deg: float = 3.0,
        max_target_generated_grace_steps: int = 12,
    ) -> None:
        self.max_base_trans_drift_mm = float(max_base_trans_drift_mm)
        self.max_base_yaw_drift_deg = float(max_base_yaw_drift_deg)
        self.max_target_generated_grace_steps = int(max_target_generated_grace_steps)

    def _check_base_hold_and_drift(
        self,
        runtime: MockFeedbackRuntime,
        anchor_pose_w: tuple[float, float, float],
        drift_stats: dict[str, float],
    ) -> tuple[bool, str]:
        cur = runtime.actual_base_pose_world()
        trans_mm = float(math.hypot(cur[0] - anchor_pose_w[0], cur[1] - anchor_pose_w[1]) * 1000.0)
        yaw_deg = float(abs(math.degrees(wrap_angle_rad(cur[2] - anchor_pose_w[2]))))
        drift_stats["peak_trans_mm"] = max(drift_stats.get("peak_trans_mm", 0.0), trans_mm)
        drift_stats["peak_yaw_deg"] = max(drift_stats.get("peak_yaw_deg", 0.0), yaw_deg)
        runtime.base_command = list(compute_base_hold_velocity_body(cur, anchor_pose_w))
        if trans_mm > self.max_base_trans_drift_mm or yaw_deg > self.max_base_yaw_drift_deg:
            return False, f"base_drift_exceeded(trans={trans_mm:.2f}mm,yaw={yaw_deg:.2f}deg)"
        return True, "ok"

    def _track_arm_waypoint(
        self,
        runtime: MockFeedbackRuntime,
        q_target: Sequence[float],
        *,
        speed: float,
        tol: float,
        timeout_s: float,
        settle_steps: int,
        anchor_pose_w: tuple[float, float, float],
        drift_stats: dict[str, float],
    ) -> tuple[bool, str]:
        try:
            ticket = runtime.safety_ticket()
            cmd_id = runtime.submit_arm_target(q_target, speed=speed, tolerance_rad=tol, timeout_s=timeout_s, ticket=ticket)
        except (SafetyStopError, OperationCancelledError) as exc:
            return False, f"submit_rejected({exc})"

        max_steps = int(math.ceil(timeout_s / runtime.dt)) + 30
        tg_wait_steps = 0
        for _ in range(max_steps):
            ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_pose_w, drift_stats)
            if not ok_b:
                return False, b_reason
            runtime.step()
            if runtime.contact_safety.state != "NORMAL":
                return False, "contact_safety_stop"
            try:
                res = runtime.command_result(cmd_id)
            except KeyError as exc:
                return False, f"receipt_evicted({exc})"

            st = res["status"]
            if st == "succeeded":
                if not bool(res.get("actual_at_target", False)):
                    return False, "succeeded_without_actual_at_target"
                for _ in range(max(0, int(settle_steps))):
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_pose_w, drift_stats)
                    if not ok_b:
                        return False, b_reason
                    runtime.step()
                    if runtime.contact_safety.state != "NORMAL":
                        return False, "contact_safety_stop"
                return True, "ok"
            if st == "target_generated":
                # 严禁将 target_generated 视作 succeeded！等待短宽限窗口，若实际仍未到位则中止！
                tg_wait_steps += 1
                if tg_wait_steps >= self.max_target_generated_grace_steps:
                    return False, f"target_generated_not_actually_reached(err={res.get('tracking_error'):.4f}rad)"
                continue
            if st in ("cancelled", "timed_out", "safety_stopped", "superseded", "rejected"):
                return False, f"command_{st}({res.get('reason')})"
        return False, "loop_timeout"

    def execute_plan_offline(
        self,
        plan_dict: Mapping[str, Any],
        runtime: MockFeedbackRuntime,
        *,
        expected_map_version_hash: str | None = None,
        expected_target_proxy_sha256: str | None = None,
    ) -> dict[str, Any]:
        """执行前先做完整门禁与哈希校验，通过后在纯内存反馈运行时上顺序走完 8 阶段。"""
        anchor_bp = runtime.actual_base_pose_world()
        gate_res = plan_mod.verify_plan_integrity_and_gate(
            plan_dict,
            expected_map_version_hash=expected_map_version_hash,
            expected_base_pose_w=anchor_bp,
            expected_target_proxy_sha256=expected_target_proxy_sha256,
        )
        if not gate_res["gate_passed"]:
            return {
                "schema": "exp21a_offline_exec_trace_v1",
                "plan_id": plan_dict.get("plan_id"),
                "source_mode": plan_dict.get("source_mode"),
                "offline_mock_replay_only": True,
                "verifies_real_physics_tracking": False,
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "gate_check": gate_res,
                "dispatched": False,
                "dispatched_commands_count": len(runtime.command_log),
                "post_abort_commands_count": runtime.post_abort_commands_count,
                "completed_all_stages": False,
                "aborted_at_stage": "PRE_DISPATCH_GATE",
                "abort_reason": "; ".join(gate_res["errors"]),
                "stage_trace": [],
                "command_log": list(runtime.command_log),
            }

        drift_stats: dict[str, float] = {"peak_trans_mm": 0.0, "peak_yaw_deg": 0.0}
        stage_trace: list[dict[str, Any]] = []

        def _abort(stage_id: str, reason: str) -> dict[str, Any]:
            runtime.mark_aborted()
            runtime.stop_base()
            stage_trace.append({"stage_id": stage_id, "status": "ABORTED", "reason": reason, "sim_s": round(runtime.steps * runtime.dt, 4)})
            return {
                "schema": "exp21a_offline_exec_trace_v1",
                "plan_id": plan_dict.get("plan_id"),
                "source_mode": plan_dict.get("source_mode"),
                "offline_mock_replay_only": True,
                "verifies_real_physics_tracking": False,
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "gate_check": gate_res,
                "dispatched": True,
                "dispatched_commands_count": len(runtime.command_log),
                "post_abort_commands_count": runtime.post_abort_commands_count,
                "completed_all_stages": False,
                "aborted_at_stage": stage_id,
                "abort_reason": reason,
                "base_drift_stats": drift_stats,
                "stage_trace": stage_trace,
                "command_log": list(runtime.command_log),
            }

        for st in plan_dict["stages"]:
            sid = str(st["stage_id"])
            kind = str(st["kind"])
            runtime.set_stage_tag(sid)

            if kind == "gripper_opening":
                # 逐点执行与离线核验一致的预开度曲线末目标（或逐段推进）
                target_g = float(st["g_cmd_curve"][-1])
                try:
                    cid = runtime.submit_gripper_target(
                        target_g,
                        tolerance=float(st["tolerance_norm"]),
                        timeout_s=float(st["timeout_s"]),
                        ticket=runtime.safety_ticket(),
                    )
                except (SafetyStopError, OperationCancelledError) as exc:
                    return _abort(sid, f"gripper_submit_rejected({exc})")
                reached = False
                for _ in range(int(math.ceil(float(st["timeout_s"]) / runtime.dt)) + 10):
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                    if not ok_b:
                        return _abort(sid, b_reason)
                    runtime.step()
                    if runtime.contact_safety.state != "NORMAL":
                        return _abort(sid, "contact_safety_stop")
                    try:
                        res = runtime.command_result(cid)
                    except KeyError as exc:
                        return _abort(sid, f"receipt_evicted({exc})")
                    if res["status"] == "succeeded" and bool(res.get("actual_at_target", False)):
                        reached = True
                        break
                    if res["status"] in ("cancelled", "timed_out", "safety_stopped", "superseded", "rejected"):
                        return _abort(sid, f"gripper_{res['status']}({res.get('reason')})")
                if not reached:
                    return _abort(sid, "pre_opening_not_reached")
                stage_trace.append({"stage_id": sid, "status": "SUCCEEDED", "actual_g": round(runtime.actual_gripper_opening(), 4), "sim_s": round(runtime.steps * runtime.dt, 4)})

            elif kind == "arm_waypoints":
                wps = st["waypoints_rad"]
                n_wp = len(wps)
                for wi, q_wp in enumerate(wps[1:], start=1):
                    settle_n = int(st["settle_steps"]) if wi == n_wp - 1 else 2
                    ok_m, m_reason = self._track_arm_waypoint(
                        runtime,
                        q_wp,
                        speed=float(st["speed_rad_s"]),
                        tol=float(st["tolerance_rad"]),
                        timeout_s=float(st["timeout_s"]),
                        settle_steps=settle_n,
                        anchor_pose_w=anchor_bp,
                        drift_stats=drift_stats,
                    )
                    if not ok_m:
                        return _abort(sid, f"wp_{wi}/{n_wp - 1}_{m_reason}")
                if sid == "5_shelf_extract":
                    # 抽出末出界校验
                    fx = float(st["shelf_front_edge_x_m"])
                    if float(runtime.mock_target_pos_w[0]) >= fx:
                        return _abort(sid, f"not_extracted_outside_shelf_front(x={runtime.mock_target_pos_w[0]:.3f}>={fx:.3f})")
                if sid == "6_post_lift":
                    dz = float(runtime.mock_target_pos_w[2] - runtime.mock_target_init_w[2])
                    if dz < float(st["min_lift_dz_m"]):
                        return _abort(sid, f"insufficient_lift(dz={dz:.3f}<{st['min_lift_dz_m']:.3f})")
                stage_trace.append({"stage_id": sid, "status": "SUCCEEDED", "waypoints_tracked": n_wp - 1, "sim_s": round(runtime.steps * runtime.dt, 4)})

            elif kind == "gripper_close_and_check":
                try:
                    cid = runtime.submit_gripper_target(
                        float(st["executor_close_cmd_norm"]),
                        tolerance=0.03,
                        timeout_s=float(st["timeout_s"]),
                        ticket=runtime.safety_ticket(),
                    )
                except (SafetyStopError, OperationCancelledError) as exc:
                    return _abort(sid, f"close_submit_rejected({exc})")
                dwell_steps = int(round(float(st["dwell_s"]) / runtime.dt))
                for _ in range(dwell_steps):
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                    if not ok_b:
                        return _abort(sid, b_reason)
                    runtime.step()
                    if runtime.contact_safety.state != "NORMAL":
                        return _abort(sid, "contact_safety_stop")
                    try:
                        res = runtime.command_result(cid)
                    except KeyError as exc:
                        return _abort(sid, f"receipt_evicted({exc})")
                    if res["status"] in ("cancelled", "timed_out", "safety_stopped", "superseded"):
                        return _abort(sid, f"close_{res['status']}({res.get('reason')})")

                drift_xy = float(np.linalg.norm(runtime.mock_target_pos_w[:2] - runtime.mock_target_init_w[:2]))
                if drift_xy > float(st["max_target_knock_xy_m"]):
                    return _abort(sid, f"target_lost_knocked_during_close(drift_mm={drift_xy * 1000.0:.1f})")
                if runtime.actual_gripper_opening() < float(st["min_non_empty_opening_norm"]):
                    return _abort(sid, f"target_lost_gripper_closed_empty(g={runtime.actual_gripper_opening():.3f})")
                runtime.mock_held_flag = True
                stage_trace.append({"stage_id": sid, "status": "SUCCEEDED", "actual_g": round(runtime.actual_gripper_opening(), 4), "sim_s": round(runtime.steps * runtime.dt, 4)})

            elif kind == "hold_and_monitor":
                hold_steps = int(round(float(st["duration_s"]) / runtime.dt))
                min_dz = float("inf")
                for _ in range(hold_steps):
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                    if not ok_b:
                        return _abort(sid, b_reason)
                    runtime.step()
                    if runtime.contact_safety.state != "NORMAL":
                        return _abort(sid, "contact_safety_stop")
                    dz = float(runtime.mock_target_pos_w[2] - runtime.mock_target_init_w[2])
                    min_dz = min(min_dz, dz)
                    if dz < float(st["min_lift_dz_m"]):
                        return _abort(sid, f"target_lost_slipped_during_2s_hold(dz={dz:.3f}m)")
                if runtime.mock_obstacle_drift_m > float(st["max_obstacle_drift_m"]):
                    return _abort(sid, f"obstacle_disturbed({runtime.mock_obstacle_drift_m * 1000.0:.1f}mm)")
                stage_trace.append({"stage_id": sid, "status": "SUCCEEDED", "min_hold_dz_m": round(min_dz, 4), "sim_s": round(runtime.steps * runtime.dt, 4)})

            else:
                return _abort(sid, f"unknown_stage_kind({kind!r})")

        runtime.stop_base()
        return {
            "schema": "exp21a_offline_exec_trace_v1",
            "plan_id": plan_dict.get("plan_id"),
            "source_mode": plan_dict.get("source_mode"),
            "offline_mock_replay_only": True,
            "verifies_real_physics_tracking": False,
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "gate_check": gate_res,
            "dispatched": True,
            "dispatched_commands_count": len(runtime.command_log),
            "post_abort_commands_count": runtime.post_abort_commands_count,
            "completed_all_stages": True,
            "aborted_at_stage": None,
            "abort_reason": None,
            "base_drift_stats": drift_stats,
            "stage_trace": stage_trace,
            "command_log": list(runtime.command_log),
        }
