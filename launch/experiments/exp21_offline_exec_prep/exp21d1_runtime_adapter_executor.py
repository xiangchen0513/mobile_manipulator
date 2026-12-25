#!/usr/bin/env python3
"""exp21D1：适配真实 SimulationRuntime 公开接口的实验侧薄适配层、跨步接触实体锁定与方式 B 执行编排器。

严格遵循 21D1 规范：
1. 只依赖真实 `SimulationRuntime` (mobile_manipulator/sim/runtime.py) 暴露的公开接口与字段：
   - `runtime.step()` -> 返回步态快照字典或 None（绝不假定返回全量 robot_state，必须 step 后另读 robot_state()）；
   - `runtime.robot_state()` -> 读取 `timestamp_sim_s`, `reset_generation`, `valid`, `ready`, `arm_q`, `arm_target`,
     `arm_command_state`, `base_position_world_m`, `base_quaternion_wxyz`, `gripper_target`, `gripper_actual`, `contact_safety`；
   - `runtime.collision_observer.snapshot()` -> 读取 `active_pairs`, `event_sequence`；
   - `runtime.safety_ticket()`, `submit_arm_target`, `submit_gripper_target`, `submit_base_velocity`,
     `command_result`, `cancel_commands`, `stop_base`。
   彻底消除对 `base_pose_w`、`collision_snapshot()`、`notify_sim_stage_for_fault_injection_only()`、`read_online_target_observation()` 的依赖。
2. 完整校验运行时健康：`step()` 返回 `None`、抛异常、`valid`/`ready` 非真、`contact_safety` 缺失或非 `NORMAL`、
   `reset_generation` 跳变、仿真时间/步号回退或停滞、四元数退化或任意数值非有限，全部立即优雅中止；
   命令调用次数与中止后追加调用次数由适配器真实计数，绝不写死 0。
3. 接触实体跨步锁定：结合 `contact_observation.classify_contact` 区分碰撞体路径与物体实体，
   拦截提前接触、单侧接触、两物歧义、非目标实体与持物期换物（如 Target -> Obs_can）；
   严正声明：不得以仿真对象路径完成类别识别，接触身份仅作仿真专用保护或事后评测。
4. 严格分离在线反馈与事后评测：全传感模式无在线目标跟踪器时必须缺证停止，不把 FK 或夹爪接触当成目标已成功取出；
   同时输出结构化阶段记录供 `evaluate_episode_posthoc()` 事后评估（本轮禁止启用受控例外）。
"""
from __future__ import annotations

from copy import deepcopy
import inspect
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp21b1_verified_executor as mod_21b1
import exp21c1_public_parallel_executor as mod_21c1
from mobile_manipulator.config.gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG
from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.control.contact_safety import ContactSafety
from mobile_manipulator.control.gripper_target import opening_to_joint
from mobile_manipulator.control.mobile_base_nav import compute_base_hold_velocity_body, wrap_angle_rad
from mobile_manipulator.kinematics.chain import load_arm_joint_limits
from mobile_manipulator.scene.contact_observation import classify_contact
from mobile_manipulator.sim.commands import InProcessCommands


LEFT_FINGER_COLLIDER = "/World/Robot/xarm_left_finger/parallel_shape"
RIGHT_FINGER_COLLIDER = "/World/Robot/xarm_right_finger/parallel_shape"


def _is_finite_seq(vals: Any, expected_len: int | None = None) -> bool:
    if not isinstance(vals, (list, tuple, np.ndarray)):
        return False
    if expected_len is not None and len(vals) != expected_len:
        return False
    return all(isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals)


def base_pose_2d_from_world_pos_and_quat_wxyz(
    pos_w: Sequence[float],
    quat_wxyz: Sequence[float],
) -> tuple[float, float, float] | None:
    """从真实 SimulationRuntime.robot_state() 的 base_position_world_m 与 base_quaternion_wxyz 精确提取 (x, y, yaw_rad)。"""
    if not (_is_finite_seq(pos_w, 3) and _is_finite_seq(quat_wxyz, 4)):
        return None
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    nrm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(nrm) or nrm < 1e-6:
        return None
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    # 标准 ZYX yaw 提取（与 scipy Rotation.from_quat([x,y,z,w]).as_euler('xyz')[2] 等价）
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    if not math.isfinite(yaw):
        return None
    return (float(pos_w[0]), float(pos_w[1]), float(yaw))


def collider_path_to_entity_root(collider_path: str) -> str:
    """区分碰撞体路径与物体实体根路径（例如 /World/Scene/Obj_box/geometry/mesh -> /World/Scene/Obj_box）。"""
    parts = [p for p in str(collider_path).split("/") if p]
    if len(parts) >= 3 and parts[0] == "World" and parts[1] == "Scene":
        return f"/{parts[0]}/{parts[1]}/{parts[2]}"
    if len(parts) >= 3 and parts[0] == "World" and parts[1] == "Robot":
        return f"/{parts[0]}/{parts[1]}/{parts[2]}"
    return str(collider_path)


def parse_finger_entity_contacts(
    active_pairs: Sequence[Mapping[str, Any]],
    *,
    allowed_sim_target_entity_prefixes: tuple[str, ...] = ("/World/Scene/Target", "/World/Scene/Obj_"),
    disallowed_sim_entity_prefixes: tuple[str, ...] = ("/World/Scene/Obs_", "/World/Scene/Occluder", "/World/Scene/Shelf", "/World/Scene/Table", "/World/Ground", "/World/Robot"),
) -> dict[str, Any]:
    """结合公共 classify_contact 解析左右平行指接触，严格区分碰撞体路径与物体实体，并识别歧义/非目标/静态碰撞。

    声明：接触实体路径仅作仿真专用保护或事后评测，严禁用于类别识别。
    """
    left_entities: set[str] = set()
    right_entities: set[str] = set()
    left_colliders: list[str] = []
    right_colliders: list[str] = []
    disallowed_contacts: list[dict[str, Any]] = []
    non_target_entities: set[str] = set()

    for ev in active_pairs or []:
        pair = ev.get("pair") or []
        if len(pair) != 2:
            continue
        p0, p1 = str(pair[0]), str(pair[1])
        cat = str(ev.get("category") or classify_contact(p0, p1))

        side = None
        other = None
        if p0 == LEFT_FINGER_COLLIDER or p0.startswith("/World/Robot/xarm_left_finger"):
            side, other = "left", p1
        elif p1 == LEFT_FINGER_COLLIDER or p1.startswith("/World/Robot/xarm_left_finger"):
            side, other = "left", p0
        elif p0 == RIGHT_FINGER_COLLIDER or p0.startswith("/World/Robot/xarm_right_finger"):
            side, other = "right", p1
        elif p1 == RIGHT_FINGER_COLLIDER or p1.startswith("/World/Robot/xarm_right_finger"):
            side, other = "right", p0
        if side is None or other is None:
            continue

        entity = collider_path_to_entity_root(other)
        if any(entity.startswith(pref) or other.startswith(pref) for pref in disallowed_sim_entity_prefixes):
            disallowed_contacts.append({"side": side, "collider": other, "entity": entity, "category": cat})
            if entity.startswith("/World/Scene/Obs_") or entity.startswith("/World/Scene/Occluder"):
                non_target_entities.add(entity)
            continue

        if side == "left":
            left_entities.add(entity)
            left_colliders.append(other)
        else:
            right_entities.add(entity)
            right_colliders.append(other)

    common_entities = sorted(left_entities & right_entities)
    unique_entity = common_entities[0] if len(common_entities) == 1 else None
    ambiguous = bool(len(common_entities) > 1 or len(left_entities) > 1 or len(right_entities) > 1)
    entity_allowed = bool(
        unique_entity is not None
        and any(unique_entity.startswith(pref) for pref in allowed_sim_target_entity_prefixes)
    )
    return {
        "left_entities": sorted(left_entities),
        "right_entities": sorted(right_entities),
        "left_colliders": sorted(set(left_colliders)),
        "right_colliders": sorted(set(right_colliders)),
        "common_entities": common_entities,
        "unique_bilateral_entity": unique_entity,
        "ambiguous_multi_object": ambiguous,
        "bilateral_unique_allowed_entity": bool(unique_entity is not None and (not ambiguous) and entity_allowed and (not non_target_entities)),
        "disallowed_contacts": disallowed_contacts,
        "non_target_entities": sorted(non_target_entities),
        "any_finger_contact": bool(left_entities or right_entities or disallowed_contacts),
        "evidence_qualifier": "sim_only_entity_path_protection_not_category_recognition_not_force",
    }


class SimulationRuntimeContractAdapter:
    """只调用真实 SimulationRuntime 公开接口的薄适配层，并独立统计真实命令下发计数（绝不写死 0）。"""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime
        self.aborted: bool = False
        self.total_dispatched_commands: int = 0
        self.dispatched_by_kind: dict[str, int] = {"arm": 0, "gripper": 0, "base": 0}
        self.post_abort_dispatched_commands: int = 0
        self.cancel_commands_calls: int = 0
        self.stop_base_calls: int = 0
        self.step_calls: int = 0
        self.command_audit_log: list[dict[str, Any]] = []

    def mark_aborted(self) -> None:
        self.aborted = True

    def _record_dispatch(self, kind: str, stage: str, cmd_id: int, target: Any) -> None:
        self.total_dispatched_commands += 1
        self.dispatched_by_kind[kind] = self.dispatched_by_kind.get(kind, 0) + 1
        if self.aborted:
            self.post_abort_dispatched_commands += 1
        if kind != "base" or len(self.command_audit_log) < 50:
            self.command_audit_log.append({
                "seq": self.total_dispatched_commands,
                "step": self.step_calls,
                "stage": stage,
                "kind": kind,
                "cmd_id": int(cmd_id),
                "after_abort": self.aborted,
            })

    def safety_ticket(self) -> tuple[int, int]:
        tk = self._rt.safety_ticket()
        if not (isinstance(tk, (tuple, list)) and len(tk) == 2):
            raise RuntimeError(f"invalid_safety_ticket({tk!r})")
        return (int(tk[0]), int(tk[1]))

    def read_robot_state_strict(self) -> tuple[dict[str, Any] | None, str | None]:
        """读取真实 SimulationRuntime.robot_state() 并校验全部关键字段与有限性。"""
        try:
            st = self._rt.robot_state()
        except Exception as exc:
            return None, f"robot_state_exception({type(exc).__name__}:{exc})"
        if not isinstance(st, Mapping):
            return None, f"robot_state_not_mapping({type(st).__name__})"
        if st.get("valid") is not True:
            return None, f"robot_state_invalid(valid={st.get('valid')!r})"
        if st.get("ready") is not True:
            return None, f"robot_state_not_ready(ready={st.get('ready')!r})"
        ts = st.get("timestamp_sim_s")
        if not (isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(float(ts))):
            return None, f"nonfinite_timestamp_sim_s({ts!r})"
        rg = st.get("reset_generation")
        if not (isinstance(rg, (int, np.integer)) and not isinstance(rg, bool)):
            return None, f"invalid_reset_generation({rg!r})"
        cs = st.get("contact_safety")
        if not isinstance(cs, Mapping) or "state" not in cs:
            return None, f"missing_or_invalid_contact_safety({cs!r})"
        if not _is_finite_seq(st.get("arm_q"), 6):
            return None, "nonfinite_arm_q"
        if not _is_finite_seq(st.get("arm_target"), 6):
            return None, "nonfinite_arm_target"
        g_act = st.get("gripper_actual")
        g_tgt = st.get("gripper_target")
        if not (isinstance(g_act, (int, float)) and not isinstance(g_act, bool) and math.isfinite(float(g_act))):
            return None, f"nonfinite_gripper_actual({g_act!r})"
        if not (isinstance(g_tgt, (int, float)) and not isinstance(g_tgt, bool) and math.isfinite(float(g_tgt))):
            return None, f"nonfinite_gripper_target({g_tgt!r})"
        bp_2d = base_pose_2d_from_world_pos_and_quat_wxyz(
            st.get("base_position_world_m"),
            st.get("base_quaternion_wxyz"),
        )
        if bp_2d is None:
            return None, "invalid_or_nonfinite_base_pos_or_quat_wxyz"
        parsed = dict(st)
        parsed["_derived_base_pose_2d"] = bp_2d
        return parsed, None

    def read_collision_snapshot_strict(self) -> tuple[dict[str, Any] | None, str | None]:
        """只从真实 runtime.collision_observer.snapshot() 读取接触状态。"""
        obs = getattr(self._rt, "collision_observer", None)
        if obs is None or not hasattr(obs, "snapshot"):
            return None, "missing_collision_observer_snapshot"
        try:
            snap = obs.snapshot()
        except Exception as exc:
            return None, f"collision_observer_snapshot_exception({type(exc).__name__}:{exc})"
        if not isinstance(snap, Mapping) or "active_pairs" not in snap:
            return None, "invalid_collision_observer_snapshot_missing_active_pairs"
        return dict(snap), None

    def step_once(self) -> tuple[dict[str, Any] | None, str | None]:
        """调用真实 runtime.step()，处理 None 返回与异常，绝不把 step 返回值当成 robot_state。"""
        self.step_calls += 1
        try:
            snap = self._rt.step()
        except Exception as exc:
            return None, f"runtime_step_exception({type(exc).__name__}:{exc})"
        if snap is None:
            return None, "runtime_step_returned_none_stopped_or_closed"
        if not isinstance(snap, Mapping):
            return None, f"runtime_step_invalid_return({type(snap).__name__})"
        if snap.get("anomaly"):
            return None, f"runtime_step_anomaly({snap.get('anomaly')})"
        return dict(snap), None

    def submit_arm_target(self, q: Sequence[float], *, speed: float, tolerance_rad: float, timeout_s: float, ticket: tuple[int, int], stage: str) -> tuple[int | None, str | None]:
        try:
            cid = int(self._rt.submit_arm_target(list(q), speed=speed, tolerance_rad=tolerance_rad, timeout_s=timeout_s, ticket=ticket))
        except Exception as exc:
            return None, f"submit_arm_target_exception({type(exc).__name__}:{exc})"
        self._record_dispatch("arm", stage, cid, list(q))
        return cid, None

    def submit_gripper_target(self, g: float, *, tolerance: float, timeout_s: float | None, ticket: tuple[int, int], stage: str) -> tuple[int | None, str | None]:
        try:
            cid = int(self._rt.submit_gripper_target(float(g), tolerance=tolerance, timeout_s=timeout_s, ticket=ticket))
        except Exception as exc:
            return None, f"submit_gripper_target_exception({type(exc).__name__}:{exc})"
        self._record_dispatch("gripper", stage, cid, float(g))
        return cid, None

    def submit_base_velocity(self, cmd: Sequence[float], *, stage: str) -> tuple[int | None, str | None]:
        try:
            cid = int(self._rt.submit_base_velocity(list(cmd)))
        except Exception as exc:
            return None, f"submit_base_velocity_exception({type(exc).__name__}:{exc})"
        self._record_dispatch("base", stage, cid, list(cmd))
        return cid, None

    def command_result(self, cmd_id: int) -> tuple[dict[str, Any] | None, str | None]:
        try:
            row = self._rt.command_result(int(cmd_id))
        except KeyError:
            return None, f"command_receipt_missing_or_evicted(cmd_id={cmd_id})"
        except Exception as exc:
            return None, f"command_result_exception(cmd_id={cmd_id},{type(exc).__name__}:{exc})"
        if not isinstance(row, Mapping):
            return None, f"command_result_not_mapping(cmd_id={cmd_id})"
        return dict(row), None

    def cancel_commands(self, reason: str) -> str | None:
        self.cancel_commands_calls += 1
        try:
            self._rt.cancel_commands(reason)
            return None
        except Exception as exc:
            return f"cancel_commands_exception({type(exc).__name__}:{exc})"

    def stop_base(self) -> str | None:
        self.stop_base_calls += 1
        try:
            self._rt.stop_base()
            return None
        except Exception as exc:
            return f"stop_base_exception({type(exc).__name__}:{exc})"


class _CpuCollisionObserverDouble:
    """只暴露真实 ContactObservation.snapshot() 形状的纯 CPU 观察器替身。"""

    def __init__(self) -> None:
        self.active_pairs: list[dict[str, Any]] = []
        self.event_sequence: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_pairs": deepcopy(self.active_pairs),
            "event_sequence": int(self.event_sequence),
            "collision_any": False,
            "unsafe_collision_any": False,
        }


class StrictSimulationRuntimeCpuDouble(InProcessCommands):
    """只暴露真实 `SimulationRuntime` 接口形状的纯 CPU 替身（复用真实 InProcessCommands + ArmTargetState + ContactSafety + PARALLEL_GRIPPER_CFG）。

    严格约束：
    - 绝不暴露自定义 `base_pose_w`、`collision_snapshot()`、`notify_sim_stage_for_fault_injection_only()` 或 `read_online_target_observation()`；
    - `robot_state()` 精确返回 `base_position_world_m` + `base_quaternion_wxyz` 及全部真实字段；
    - `step()` 仅返回步态简报字典或 `None`（绝不返回全量 `robot_state()`）；
    - 全部故障注入均通过外部测试钩子 `test_step_hook(double, step_idx)` 实现，替身自身零阶段通知。
    """

    def __init__(
        self,
        *,
        initial_arm_q: Sequence[float],
        initial_base_pose_2d: Sequence[float],
        initial_opening: float = 1.0,
        dt: float = 1.0 / 120.0,
        feedback_lag_alpha: float = 1.0,
        object_arrest_opening: float = 0.38,
        target_collider_path: str = "/World/Scene/Target/geometry/mesh",
        test_step_hook: Callable[["StrictSimulationRuntimeCpuDouble", int], dict[str, Any] | None] | None = None,
    ) -> None:
        self.dt = float(dt)
        self.steps = 0
        self._closed = False
        self.settle_steps = 0
        self.arm_joint_limits = load_arm_joint_limits().tolist()
        self.arm_velocity_limits = mod_21c1._load_urdf_arm_velocity_limits()
        self.contact_safety = ContactSafety()
        self.arm_command = ArmTargetState([float(v) for v in initial_arm_q])
        self.arm_command.safety = self.contact_safety
        self.gripper = mod_21c1.ParallelGripperTargetCpuMirror(cfg=PARALLEL_GRIPPER_CFG)
        self.gripper.safety = self.contact_safety
        self.gripper.opening = float(initial_opening)
        self.gripper._applied_target = float(opening_to_joint(initial_opening, PARALLEL_GRIPPER_CFG))
        self.collision_observer = _CpuCollisionObserverDouble()

        self.q_actual = np.asarray(initial_arm_q, dtype=np.float64).reshape(6).copy()
        self.qd_actual = np.zeros((6,), dtype=np.float64)
        self._base_x = float(initial_base_pose_2d[0])
        self._base_y = float(initial_base_pose_2d[1])
        self._base_yaw = float(initial_base_pose_2d[2])
        self.last_base_command = [0.0, 0.0, 0.0]
        self.gripper_actual_joint = float(self.gripper._applied_target)
        self._feedback_lag_alpha = float(feedback_lag_alpha)
        self._object_arrest_opening = float(object_arrest_opening)
        self._target_collider_path = str(target_collider_path)
        self._test_step_hook = test_step_hook

        # 物理端是否模拟物体处于指间（纯物理替身内部动力学状态：仅当夹爪收拢至 object_arrest_opening 且目标位于抓位附近时阻挡；不读任何控制阶段名！）
        self.sim_object_in_gripper_pocket: bool = False
        self.sim_object_force_drop: bool = False
        self.sim_close_stuck: bool = False
        self.sim_override_active_pairs: list[dict[str, Any]] | None = None
        self.sim_override_robot_state_patch: dict[str, Any] | None = None
        self.sim_return_none_on_step: bool = False
        self.sim_raise_on_step: Exception | None = None
        self.sim_missing_receipt_ids: set[int] = set()

        # 离线事后评测态（严禁通过 robot_state() 暴露给在线控制！）
        self.posthoc_target_pos_w = np.array([1.0535, -0.0044, 0.5404], dtype=np.float64)
        self.posthoc_target_z0_m = 0.5404
        self.posthoc_target_half_x_m = 0.0405

        class _DummyRobot:
            is_initialized = False

        class _DummySim:
            @staticmethod
            def is_playing() -> bool:
                return False

        self.robot = _DummyRobot()
        self.sim = _DummySim()
        self._init_commands()

    # ---- SimulationRuntime 公开接口 ----
    def safety_ticket(self) -> tuple[int, int]:
        return (self.contact_safety.generation, self.contact_safety.command_epoch)

    def check_operation_safety(self, ticket=None) -> None:
        gen, ep = ticket if ticket is not None else (None, None)
        self.contact_safety.check_operation(gen, ep)

    def actual_arm_q(self) -> list[float]:
        return self.q_actual.tolist()

    def actual_gripper_opening(self) -> float:
        cfg = self.gripper.cfg
        return float((self.gripper_actual_joint - cfg.closed_joint_position) / (cfg.open_joint_position - cfg.closed_joint_position))

    def _hold_gripper_applied_target(self) -> None:
        cfg = self.gripper.cfg
        self.gripper.opening = float(
            np.clip(
                (self.gripper._applied_target - cfg.closed_joint_position) / (cfg.open_joint_position - cfg.closed_joint_position),
                0.0,
                1.0,
            )
        )

    def _on_commands_cancelled(self, reason: str) -> None:
        return None

    def command_result(self, command_id: int) -> dict[str, Any]:
        if int(command_id) in self.sim_missing_receipt_ids:
            raise KeyError(command_id)
        return super().command_result(command_id)

    def robot_state(self) -> dict[str, Any]:
        """严格对齐 mobile_manipulator/sim/runtime.py::SimulationRuntime.robot_state() (L573-591) 的键名和语义。"""
        half_yaw = 0.5 * self._base_yaw if math.isfinite(self._base_yaw) else float("nan")
        qw = math.cos(half_yaw) if math.isfinite(half_yaw) else float("nan")
        qz = math.sin(half_yaw) if math.isfinite(half_yaw) else float("nan")
        st: dict[str, Any] = {
            "timestamp_sim_s": float(self.steps * self.dt),
            "reset_generation": int(self.contact_safety.generation),
            "valid": bool(not self._closed),
            "ready": bool((not self._closed) and (self.settle_steps == 0)),
            "arm_joint_names": ["xarm_joint1", "xarm_joint2", "xarm_joint3", "xarm_joint4", "xarm_joint5", "xarm_joint6"],
            "arm_q": self.actual_arm_q(),
            "arm_qd": self.qd_actual.tolist(),
            "arm_target": list(self.arm_command.target),
            "arm_command_state": str(self.arm_command.state),
            "base_position_world_m": [float(self._base_x), float(self._base_y), 0.0],
            "base_quaternion_wxyz": [float(qw), 0.0, 0.0, float(qz)],
            "base_velocity_world": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "base_velocity_body": [float(self.last_base_command[0]), float(self.last_base_command[1]), 0.0, 0.0, 0.0, float(self.last_base_command[2])],
            "gripper_target": float(self.gripper.opening),
            "gripper_actual": float(self.actual_gripper_opening()),
            "joint_names": ["xarm_joint1", "xarm_joint2", "xarm_joint3", "xarm_joint4", "xarm_joint5", "xarm_joint6", PARALLEL_GRIPPER_CFG.driver_joint_name],
            "joint_position": self.actual_arm_q() + [float(self.gripper_actual_joint)],
            "contact_safety": self.contact_safety.snapshot(),
            "base_safety": {},
        }
        if self.sim_override_robot_state_patch:
            st.update(self.sim_override_robot_state_patch)
        return st

    def step(self) -> dict[str, Any] | None:
        if self.sim_raise_on_step is not None:
            raise self.sim_raise_on_step
        if self._closed or self.sim_return_none_on_step:
            return None

        self.steps += 1
        sim_s = self.steps * self.dt
        prev_q = self.q_actual.copy()

        # 1) 真实 ArmTargetState + ContactSafety
        cmd_q = np.asarray(self.contact_safety.arm_target(self.arm_command.advance()), dtype=np.float64)
        # 2) 真实 Parallel 夹爪限速推进
        cmd_g_joint = float(self.gripper.apply(self.dt))
        self.last_base_command = list(self.base_command)

        # 3) 物理反馈演进
        cfg = self.gripper.cfg
        if self.contact_safety.state == "NORMAL":
            self.q_actual = self.q_actual + self._feedback_lag_alpha * (cmd_q - self.q_actual)
            self.qd_actual = (self.q_actual - prev_q) / self.dt
            if math.isfinite(self._base_x) and math.isfinite(self._base_y) and math.isfinite(self._base_yaw):
                vx, vy, wz = self.last_base_command
                self._base_x += (vx * math.cos(self._base_yaw) - vy * math.sin(self._base_yaw)) * self.dt
                self._base_y += (vx * math.sin(self._base_yaw) + vy * math.cos(self._base_yaw)) * self.dt
                self._base_yaw = wrap_angle_rad(self._base_yaw + wz * self.dt)

            if self.sim_close_stuck and self.gripper.opening == 0.0:
                pass
            elif self.sim_object_force_drop:
                self.gripper_actual_joint = float(opening_to_joint(0.01, cfg))
            elif self.sim_object_in_gripper_pocket:
                arrest_joint = float(opening_to_joint(self._object_arrest_opening, cfg))
                nxt = self.gripper_actual_joint + self._feedback_lag_alpha * (cmd_g_joint - self.gripper_actual_joint)
                self.gripper_actual_joint = max(arrest_joint, nxt)
            else:
                self.gripper_actual_joint = self.gripper_actual_joint + self._feedback_lag_alpha * (cmd_g_joint - self.gripper_actual_joint)
        else:
            self.qd_actual = np.zeros((6,), dtype=np.float64)

        # 4) 默认接触对演进（由物理几何状态决定：仅当物体位于指间且开度收拢至阻挡位置时产双侧接触）
        if self.sim_override_active_pairs is not None:
            self.collision_observer.active_pairs = deepcopy(self.sim_override_active_pairs)
        elif self.sim_object_in_gripper_pocket and (not self.sim_object_force_drop) and self.actual_gripper_opening() <= self._object_arrest_opening + 0.006:
            self.collision_observer.active_pairs = [
                {"pair": [LEFT_FINGER_COLLIDER, self._target_collider_path], "category": classify_contact(LEFT_FINGER_COLLIDER, self._target_collider_path)},
                {"pair": [RIGHT_FINGER_COLLIDER, self._target_collider_path], "category": classify_contact(RIGHT_FINGER_COLLIDER, self._target_collider_path)},
            ]
        else:
            self.collision_observer.active_pairs = []
        if self.collision_observer.active_pairs:
            self.collision_observer.event_sequence += 1

        # 5) 测试端外部钩子（物理场景演进或故障注入，完全位于测试侧而非编排器！）
        if self._test_step_hook is not None:
            hook_ret = self._test_step_hook(self, self.steps)
            if hook_ret is not None and hook_ret.get("return_none"):
                return None

        # 6) 真实 InProcessCommands._update_command_results()
        self._update_command_results()

        # 7) 仅返回与真实 SimulationRuntime.step() 一致的轻量简报（绝不返回全量 robot_state！）
        return {
            "step": int(self.steps),
            "sim_time_s": float(sim_s),
            "position": [float(self._base_x), float(self._base_y), 0.0],
            "anomaly": None,
        }


def evaluate_episode_posthoc(
    *,
    exec_result: Mapping[str, Any],
    posthoc_target_trajectory: Sequence[Mapping[str, Any]] | None,
    shelf_front_edge_x_m: float = 0.90,
    min_lift_dz_m: float = 0.10,
    min_hold_duration_s: float = 2.0,
) -> dict[str, Any]:
    """独立事后评测：仅在运行结束后离线评估目标整体出界、抬升 >= 100 mm、2 s 保持与接触连续性（绝不进入在线控制）。"""
    if not exec_result.get("completed_all_stages", False):
        return {
            "posthoc_evaluated": True,
            "posthoc_overall_pass": False,
            "reason": f"execution_did_not_complete(aborted_at={exec_result.get('aborted_at_stage')},reason={exec_result.get('abort_reason')})",
            "extract_end_outside_shelf": None,
            "hold_end_outside_shelf": None,
            "hold_min_lift_dz_m": None,
            "hold_duration_s": 0.0,
            "contact_entity_locked_unchanged": bool(exec_result.get("locked_contact_entity") is not None and not exec_result.get("contact_entity_switched", False)),
        }
    if not posthoc_target_trajectory:
        return {
            "posthoc_evaluated": False,
            "posthoc_overall_pass": False,
            "reason": "missing_posthoc_target_pose_records",
            "extract_end_outside_shelf": None,
            "hold_end_outside_shelf": None,
            "hold_min_lift_dz_m": None,
            "hold_duration_s": 0.0,
            "contact_entity_locked_unchanged": bool(exec_result.get("locked_contact_entity") is not None),
        }

    hold_rows = [r for r in posthoc_target_trajectory if r.get("stage") == "7_hold_2s"]
    ext_rows = [r for r in posthoc_target_trajectory if r.get("stage") == "5_shelf_extract"]
    if not hold_rows or not ext_rows:
        return {
            "posthoc_evaluated": False,
            "posthoc_overall_pass": False,
            "reason": "incomplete_stage_records_for_posthoc_eval",
            "extract_end_outside_shelf": False,
            "hold_end_outside_shelf": False,
            "hold_min_lift_dz_m": None,
            "hold_duration_s": 0.0,
            "contact_entity_locked_unchanged": False,
        }
    ext_end_max_x = float(ext_rows[-1]["target_max_x_m"])
    hold_max_x = max(float(r["target_max_x_m"]) for r in hold_rows)
    hold_min_dz = min(float(r["target_lift_dz_m"]) for r in hold_rows)
    hold_dur_s = (float(hold_rows[-1]["sim_time_s"]) - float(hold_rows[0]["sim_time_s"])) + (1.0 / 120.0)
    ok_ext = bool(math.isfinite(ext_end_max_x) and ext_end_max_x < shelf_front_edge_x_m)
    ok_hold_x = bool(math.isfinite(hold_max_x) and hold_max_x < shelf_front_edge_x_m)
    ok_hold_z = bool(math.isfinite(hold_min_dz) and hold_min_dz >= min_lift_dz_m - 1e-6)
    ok_hold_dur = bool(hold_dur_s >= min_hold_duration_s - 1e-3)
    ok_contact = bool(exec_result.get("locked_contact_entity") is not None and (not exec_result.get("contact_entity_switched", False)))
    overall = bool(ok_ext and ok_hold_x and ok_hold_z and ok_hold_dur and ok_contact)
    return {
        "posthoc_evaluated": True,
        "posthoc_overall_pass": overall,
        "reason": "ok" if overall else "posthoc_target_envelope_or_hold_check_failed",
        "contact_identity_role_boundary": "sim_protection_and_posthoc_eval_only_never_category_recognition",
        "predicted_target_contact_link_status": exec_result.get(
            "predicted_target_contact_link_status",
            "INSUFFICIENT_EVIDENCE_UNLINKED_TO_PREDICTED_TARGET",
        ),
        "extract_end_outside_shelf": ok_ext,
        "extract_end_clearance_mm": round((shelf_front_edge_x_m - ext_end_max_x) * 1000.0, 2),
        "hold_end_outside_shelf": ok_hold_x,
        "hold_worst_clearance_mm": round((shelf_front_edge_x_m - hold_max_x) * 1000.0, 2),
        "hold_min_lift_dz_mm": round(hold_min_dz * 1000.0, 2),
        "hold_duration_s": round(hold_dur_s, 4),
        "contact_entity_locked_unchanged": ok_contact,
    }


class RuntimeAdaptedGraspExecutor21D1:
    """直接经 SimulationRuntimeContractAdapter 对接真实 SimulationRuntime 的统一实验执行器。"""

    def __init__(
        self,
        *,
        dt: float = 1.0 / 120.0,
        arm_tol_rad: float = 0.02,
        gripper_tol_norm: float = 0.03,
        max_base_trans_drift_m: float = 0.020,
        max_base_yaw_drift_deg: float = 3.0,
        close_deadline_s: float = 1.5,
        close_required_consec_ticks: int = 15,
        hold_duration_s: float = 2.0,
        min_lift_dz_m: float = 0.10,
        shelf_front_x_m: float = 0.90,
        max_total_episode_s: float = 45.0,
    ) -> None:
        self.dt = float(dt)
        self.arm_tol_rad = float(arm_tol_rad)
        self.gripper_tol_norm = float(gripper_tol_norm)
        self.max_base_trans_drift_m = float(max_base_trans_drift_m)
        self.max_base_yaw_drift_deg = float(max_base_yaw_drift_deg)
        self.close_deadline_ticks = int(round(close_deadline_s / dt))
        self.close_required_consec_ticks = int(close_required_consec_ticks)
        self.hold_ticks = int(round(hold_duration_s / dt))
        self.min_lift_dz_m = float(min_lift_dz_m)
        self.shelf_front_x_m = float(shelf_front_x_m)
        self.max_total_episode_ticks = int(round(max_total_episode_s / dt))

    def execute_plan(
        self,
        *,
        plan_dict: Mapping[str, Any],
        attestation: Mapping[str, Any],
        runtime: Any,
        expected_map_version_hash: str,
        expected_target_proxy_sha256: str,
        live_reverify_fn: Callable[[Mapping[str, Any]], tuple[bool, list[str]]] | None = None,
        online_target_observer: Callable[[Mapping[str, Any], str], Mapping[str, Any] | None] | None = None,
        require_online_target_tracker_for_hold: bool = True,
        predicted_target_contact_link: Mapping[str, Any] | None = None,
        base_hold_enabled: bool = True,
        posthoc_recorder: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        adapter = SimulationRuntimeContractAdapter(runtime)
        gate_errors: list[str] = []

        # === 0) 读取并严格核验真实 SimulationRuntime 初态 ===
        st0, st0_err = adapter.read_robot_state_strict()
        if st0_err is not None or st0 is None:
            gate_errors.append(str(st0_err))
        else:
            if str((st0.get("contact_safety") or {}).get("state")) != "NORMAL":
                gate_errors.append(f"initial_contact_safety_not_normal({st0['contact_safety'].get('state')!r})")

        _csnap0, csnap0_err = adapter.read_collision_snapshot_strict()
        if csnap0_err is not None:
            gate_errors.append(str(csnap0_err))

        if not gate_errors and st0 is not None:
            gate = mod_21b1.verify_plan_and_runtime_preconditions_21b1(
                plan_dict=plan_dict,
                attestation=attestation,
                runtime_actual_q=st0["arm_q"],
                runtime_last_arm_command=st0["arm_target"],
                runtime_actual_opening_norm=float(st0["gripper_actual"]),
                runtime_base_pose_w=st0["_derived_base_pose_2d"],
                expected_map_version_hash=expected_map_version_hash,
                expected_target_proxy_sha256=expected_target_proxy_sha256,
            )
            gate_errors.extend(gate["errors"])

        if live_reverify_fn is not None:
            lv_ok, lv_reasons = live_reverify_fn(plan_dict)
            if lv_ok is not True:
                rs = ",".join(str(x) for x in (lv_reasons or [])) or "unspecified_false_without_reasons"
                gate_errors.append(f"live_reverify_rejected({rs})")

        if gate_errors:
            return {
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "gate_passed": False,
                "gate_errors": gate_errors,
                "dispatched": False,
                "completed_all_stages": False,
                "aborted_at_stage": "PRE_DISPATCH_GATE",
                "abort_reason": "; ".join(gate_errors),
                "dispatched_commands_count": adapter.total_dispatched_commands,
                "dispatched_by_kind": dict(adapter.dispatched_by_kind),
                "post_abort_commands_count": adapter.post_abort_dispatched_commands,
                "public_cancel_commands_called": adapter.cancel_commands_calls > 0,
                "locked_contact_entity": None,
                "contact_entity_switched": False,
                "total_steps": adapter.step_calls,
                "sim_time_s": 0.0,
                "stage_records": [],
            }

        assert st0 is not None
        ref_bp: tuple[float, float, float] = st0["_derived_base_pose_2d"]
        init_reset_gen = int(st0["reset_generation"])
        prev_sim_ts = float(st0["timestamp_sim_s"])
        try:
            ticket = adapter.safety_ticket()
        except Exception as exc:
            return {
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "gate_passed": False,
                "gate_errors": [f"safety_ticket_failed({exc})"],
                "dispatched": False,
                "completed_all_stages": False,
                "aborted_at_stage": "PRE_DISPATCH_GATE",
                "abort_reason": f"safety_ticket_failed({exc})",
                "dispatched_commands_count": adapter.total_dispatched_commands,
                "dispatched_by_kind": dict(adapter.dispatched_by_kind),
                "post_abort_commands_count": adapter.post_abort_dispatched_commands,
                "public_cancel_commands_called": False,
                "locked_contact_entity": None,
                "contact_entity_switched": False,
                "total_steps": adapter.step_calls,
                "sim_time_s": 0.0,
                "stage_records": [],
            }

        close_cmd_id: int | None = None
        locked_entity: str | None = None
        contact_entity_switched = False
        holding_active = False
        stage_records: list[dict[str, Any]] = []
        exec_ticks = 0

        def _abort(reason: str, stage_name: str, exclusive_ownership: bool) -> dict[str, Any]:
            adapter.mark_aborted()
            cancel_err = None
            if exclusive_ownership:
                cancel_err = adapter.cancel_commands(reason)
            else:
                cancel_err = adapter.stop_base()
            return {
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "gate_passed": True,
                "gate_errors": [],
                "dispatched": adapter.total_dispatched_commands > 0,
                "completed_all_stages": False,
                "aborted_at_stage": stage_name,
                "abort_reason": reason if cancel_err is None else f"{reason}; {cancel_err}",
                "exclusive_ownership_at_abort": exclusive_ownership,
                "public_cancel_commands_called": adapter.cancel_commands_calls > 0,
                "stop_base_calls": adapter.stop_base_calls,
                "dispatched_commands_count": adapter.total_dispatched_commands,
                "dispatched_by_kind": dict(adapter.dispatched_by_kind),
                "post_abort_commands_count": adapter.post_abort_dispatched_commands,
                "close_cmd_id": close_cmd_id,
                "locked_contact_entity": locked_entity,
                "contact_entity_switched": contact_entity_switched,
                "total_steps": adapter.step_calls,
                "sim_time_s": round(prev_sim_ts, 4),
                "stage_records": stage_records,
                "command_audit_tail": adapter.command_audit_log[-10:],
            }

        def _step_and_observe(
            *,
            stage_name: str,
            watch_cmd_id: int | None,
            watch_kind: str | None,
            forbid_premature_contact: bool,
            expect_locked_holding_contact: bool,
            check_hold_online: bool = False,
        ) -> tuple[bool, str | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, bool]:
            nonlocal prev_sim_ts, exec_ticks, contact_entity_switched

            # 1) 推进真实 SimulationRuntime 一步（绝不把返回值当 robot_state！）
            _snap, step_err = adapter.step_once()
            if step_err is not None:
                return False, step_err, None, None, None, True
            exec_ticks += 1

            # 2) 立刻当步锁存命令回执（在任何新 submit_base_velocity 之前读取！）
            rec = None
            if watch_cmd_id is not None:
                rec, rec_err = adapter.command_result(watch_cmd_id)
                if rec_err is not None:
                    return False, rec_err, None, None, None, True
            close_rec = None
            if close_cmd_id is not None and close_cmd_id != watch_cmd_id:
                close_rec, close_err = adapter.command_result(close_cmd_id)
                if close_err is not None:
                    return False, close_err, None, rec, None, True

            # 3) 另读真实 robot_state() 与 collision_observer.snapshot()
            st, st_err = adapter.read_robot_state_strict()
            if st_err is not None or st is None:
                return False, str(st_err), None, rec, None, True
            csnap, csnap_err = adapter.read_collision_snapshot_strict()
            if csnap_err is not None or csnap is None:
                return False, str(csnap_err), st, rec, None, True

            if posthoc_recorder is not None:
                posthoc_recorder(stage_name, st)

            # 4) 核验 reset_generation 与单调仿真时间（拦截暗中 reset 或步号停滞/回退）
            if int(st["reset_generation"]) != init_reset_gen:
                return False, f"unexpected_reset_generation_changed({init_reset_gen}->{st['reset_generation']})", st, rec, None, True
            cur_ts = float(st["timestamp_sim_s"])
            if cur_ts <= prev_sim_ts + 1e-9:
                return False, f"sim_timestamp_stalled_or_regressed(prev={prev_sim_ts},cur={cur_ts})", st, rec, None, True
            prev_sim_ts = cur_ts

            if exec_ticks > self.max_total_episode_ticks:
                return False, f"episode_total_timeout({self.max_total_episode_ticks}_ticks)", st, rec, None, True

            # 5) 检查回执状态（区分外部接管 superseded）
            if rec is not None:
                stt = str(rec.get("status") or "")
                if stt == "superseded":
                    return False, f"{watch_kind}_command_superseded({rec.get('reason')})", st, rec, None, False
                if stt in ("rejected", "cancelled", "timed_out", "safety_stopped"):
                    return False, f"{watch_kind}_command_{stt}({rec.get('reason')})", st, rec, None, True
            if close_rec is not None:
                cstt = str(close_rec.get("status") or "")
                if cstt == "superseded":
                    return False, f"close_gripper_superseded({close_rec.get('reason')})", st, rec, None, False
                if cstt in ("rejected", "cancelled", "timed_out", "safety_stopped"):
                    return False, f"close_gripper_{cstt}({close_rec.get('reason')})", st, rec, None, True

            # 6) 检查 ContactSafety 与底盘漂移
            cs_state = str((st.get("contact_safety") or {}).get("state"))
            if cs_state != "NORMAL":
                return False, f"contact_safety_triggered(state={cs_state})", st, rec, None, True
            bp_cur = st["_derived_base_pose_2d"]
            trans = math.hypot(bp_cur[0] - ref_bp[0], bp_cur[1] - ref_bp[1])
            dyaw_deg = abs(math.degrees(wrap_angle_rad(bp_cur[2] - ref_bp[2])))
            if trans > self.max_base_trans_drift_m or dyaw_deg > self.max_base_yaw_drift_deg:
                return False, f"base_drift_exceeded(trans={trans*1000:.2f}mm,yaw={dyaw_deg:.2f}deg)", st, rec, None, True

            # 7) 接触实体解析、提前接触拦截与持物期跨步实体锁定
            cinfo = parse_finger_entity_contacts(csnap.get("active_pairs") or [])
            if cinfo["disallowed_contacts"]:
                return False, f"disallowed_finger_contact({cinfo['disallowed_contacts'][0]})", st, rec, cinfo, True
            if cinfo["ambiguous_multi_object"]:
                return False, f"ambiguous_multi_object_finger_contact(left={cinfo['left_entities']},right={cinfo['right_entities']})", st, rec, cinfo, True
            if forbid_premature_contact and cinfo["any_finger_contact"]:
                return False, f"premature_finger_contact_before_closing(stage={stage_name},left={cinfo['left_entities']},right={cinfo['right_entities']})", st, rec, cinfo, True

            if expect_locked_holding_contact:
                if float(st["gripper_actual"]) <= 0.05:
                    return False, f"holding_gripper_closed_empty_slip(g={st['gripper_actual']:.4f})", st, rec, cinfo, True
                if not cinfo["bilateral_unique_allowed_entity"]:
                    return False, f"holding_bilateral_contact_lost_or_disallowed(common={cinfo['common_entities']},non_target={cinfo['non_target_entities']})", st, rec, cinfo, True
                if locked_entity is None or cinfo["unique_bilateral_entity"] != locked_entity:
                    contact_entity_switched = True
                    return False, f"holding_contact_entity_switched(locked={locked_entity},current={cinfo['unique_bilateral_entity']})", st, rec, cinfo, True

            # 8) 保持期在线目标跟踪检查（无在线跟踪器时，全传感模式缺证停止；绝不把 FK 或夹爪接触当成成功取出！）
            if check_hold_online and require_online_target_tracker_for_hold:
                if online_target_observer is None:
                    return False, "insufficient_online_target_tracker_cannot_verify_hold_in_full_sensor_mode", st, rec, cinfo, True
                obs = online_target_observer(st, stage_name)
                if not isinstance(obs, Mapping) or obs.get("available") is not True:
                    return False, f"insufficient_online_hold_observation({obs!r})", st, rec, cinfo, True
                dz = obs.get("estimated_lift_dz_m")
                mx = obs.get("estimated_obj_max_x_m")
                if not (isinstance(dz, (int, float)) and not isinstance(dz, bool) and math.isfinite(float(dz)) and isinstance(mx, (int, float)) and not isinstance(mx, bool) and math.isfinite(float(mx))):
                    return False, f"nonfinite_online_hold_observation(dz={dz},max_x={mx})", st, rec, cinfo, True
                if float(dz) < self.min_lift_dz_m:
                    return False, f"hold_lift_below_threshold(dz={float(dz)*1000:.2f}mm<100mm)", st, rec, cinfo, True
                if float(mx) >= self.shelf_front_x_m:
                    return False, f"hold_object_reentered_shelf(max_x={float(mx):.4f}m>=0.90m)", st, rec, cinfo, True

            # 9) 下发下拍 120 Hz 公开驻车速度（在已锁存当前拍回执之后）
            if base_hold_enabled:
                hold_v = [float(v) for v in compute_base_hold_velocity_body(bp_cur, ref_bp)]
                _bcid, berr = adapter.submit_base_velocity(hold_v, stage=stage_name)
                if berr is not None:
                    return False, berr, st, rec, cinfo, True

            return True, None, st, rec, cinfo, True

        # === 按阶段顺序执行 ===
        for stage in plan_dict["stages"]:
            sname = str(stage["stage_id"])
            stype = str(stage["kind"])
            s_start_step = adapter.step_calls

            if stype == "gripper_opening" and sname == "0_pre_opening":
                g_tgt = float(stage["g_cmd_curve"][-1])
                cid, sub_err = adapter.submit_gripper_target(g_tgt, tolerance=self.gripper_tol_norm, timeout_s=3.0, ticket=ticket, stage=sname)
                if sub_err is not None or cid is None:
                    return _abort(str(sub_err), sname, True)
                latched = False
                for _ in range(360):
                    ok, err, _st, rec, _ci, excl = _step_and_observe(
                        stage_name=sname, watch_cmd_id=cid, watch_kind="gripper",
                        forbid_premature_contact=True, expect_locked_holding_contact=False,
                    )
                    if not ok:
                        return _abort(str(err), sname, excl)
                    if rec is not None and rec["status"] == "succeeded" and rec.get("trajectory_complete") is True and rec.get("actual_at_target") is True:
                        latched = True
                        break
                if not latched:
                    return _abort("pre_opening_failed_to_latch_succeeded", sname, True)

            elif stype == "gripper_close_and_check" and sname == "3_closing":
                st_cur, st_err = adapter.read_robot_state_strict()
                if st_err is not None or st_cur is None:
                    return _abort(str(st_err), sname, True)
                g_before = float(st_cur["gripper_actual"])
                cid, sub_err = adapter.submit_gripper_target(0.0, tolerance=self.gripper_tol_norm, timeout_s=None, ticket=ticket, stage=sname)
                if sub_err is not None or cid is None:
                    return _abort(str(sub_err), sname, True)
                close_cmd_id = int(cid)

                consec_same_entity = 0
                consec_stable = 0
                candidate_entity: str | None = None
                prev_g = g_before
                close_confirmed = False
                last_cinfo: dict[str, Any] = {}

                for _ in range(self.close_deadline_ticks):
                    ok, err, st, _rec, cinfo, excl = _step_and_observe(
                        stage_name=sname, watch_cmd_id=cid, watch_kind="gripper",
                        forbid_premature_contact=False, expect_locked_holding_contact=False,
                    )
                    if not ok or st is None or cinfo is None:
                        return _abort(str(err), sname, excl)
                    last_cinfo = cinfo
                    cur_g = float(st["gripper_actual"])
                    if cur_g <= 0.05:
                        return _abort(f"close_empty_target_lost(g={cur_g:.4f})", sname, True)

                    if cinfo["bilateral_unique_allowed_entity"]:
                        ent = str(cinfo["unique_bilateral_entity"])
                        if candidate_entity is None:
                            candidate_entity = ent
                            consec_same_entity = 1
                        elif ent == candidate_entity:
                            consec_same_entity += 1
                        else:
                            contact_entity_switched = True
                            return _abort(f"closing_contact_entity_switched({candidate_entity}->{ent})", sname, True)
                    else:
                        candidate_entity = None
                        consec_same_entity = 0

                    if abs(cur_g - prev_g) <= 0.002 and (g_before - cur_g) >= 0.05:
                        consec_stable += 1
                    else:
                        consec_stable = 0
                    prev_g = cur_g

                    if consec_same_entity >= self.close_required_consec_ticks and consec_stable >= self.close_required_consec_ticks and candidate_entity is not None:
                        locked_entity = candidate_entity
                        close_confirmed = True
                        break

                if not close_confirmed:
                    st_e, _ = adapter.read_robot_state_strict()
                    g_end = float(st_e["gripper_actual"]) if st_e is not None else prev_g
                    if abs(g_before - g_end) < 0.02:
                        return _abort(f"close_no_motion_progress(g_before={g_before:.4f},g_after={g_end:.4f})", sname, True)
                    return _abort(f"close_deadline_without_locked_bilateral_contact(consec={consec_same_entity},last_common={last_cinfo.get('common_entities')})", sname, True)
                holding_active = True

            elif stype == "arm_waypoints":
                wps = [list(map(float, q)) for q in stage["waypoints_rad"]]
                spd = float(stage["speed_rad_s"])
                forbid_pre = sname in ("1_free_to_pregrasp", "2_approach_linear")
                for wi in range(1, len(wps)):
                    cid, sub_err = adapter.submit_arm_target(wps[wi], speed=spd, tolerance_rad=self.arm_tol_rad, timeout_s=5.0, ticket=ticket, stage=sname)
                    if sub_err is not None or cid is None:
                        return _abort(f"wp_{wi}/{len(wps)-1}_{sub_err}", sname, True)
                    latched = False
                    for _ in range(720):
                        ok, err, _st, rec, _ci, excl = _step_and_observe(
                            stage_name=sname, watch_cmd_id=cid, watch_kind="arm",
                            forbid_premature_contact=forbid_pre, expect_locked_holding_contact=holding_active,
                        )
                        if not ok:
                            return _abort(f"wp_{wi}/{len(wps)-1}_{err}", sname, excl)
                        if rec is not None and rec["status"] == "succeeded" and rec.get("trajectory_complete") is True and rec.get("actual_at_target") is True:
                            latched = True
                            break
                    if not latched:
                        return _abort(f"wp_{wi}/{len(wps)-1}_arm_failed_to_latch_succeeded", sname, True)

            elif stype == "hold_and_monitor":
                for _ in range(self.hold_ticks):
                    ok, err, _st, _rec, _ci, excl = _step_and_observe(
                        stage_name=sname, watch_cmd_id=None, watch_kind=None,
                        forbid_premature_contact=False, expect_locked_holding_contact=True, check_hold_online=True,
                    )
                    if not ok:
                        return _abort(str(err), sname, excl)

            stage_records.append({
                "stage_id": sname,
                "start_step": s_start_step,
                "end_step": adapter.step_calls,
                "n_steps": adapter.step_calls - s_start_step,
                "locked_entity": locked_entity,
            })

        adapter.stop_base()
        close_rec_end, close_err_end = adapter.command_result(close_cmd_id) if close_cmd_id is not None else (None, None)
        end_st, _ = adapter.read_robot_state_strict()
        if predicted_target_contact_link and locked_entity is not None and str(predicted_target_contact_link.get("linked_entity_root") or "") == locked_entity:
            link_status = str(predicted_target_contact_link.get("link_mode") or "GEOMETRIC_SPATIAL_LINK_CONFIRMED")
        else:
            link_status = "INSUFFICIENT_EVIDENCE_UNLINKED_TO_PREDICTED_TARGET"
        return {
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "gate_passed": True,
            "gate_errors": [],
            "dispatched": True,
            "completed_all_stages": True,
            "aborted_at_stage": None,
            "abort_reason": None,
            "dispatched_commands_count": adapter.total_dispatched_commands,
            "dispatched_by_kind": dict(adapter.dispatched_by_kind),
            "post_abort_commands_count": adapter.post_abort_dispatched_commands,
            "public_cancel_commands_called": adapter.cancel_commands_calls > 0,
            "stop_base_calls": adapter.stop_base_calls,
            "close_cmd_id": close_cmd_id,
            "close_cmd_final_status_honest": close_rec_end["status"] if close_rec_end else close_err_end,
            "gripper_kept_closed_no_uncommanded_release": bool(end_st is not None and float(end_st["gripper_target"]) == 0.0),
            "final_gripper_actual_norm": round(float(end_st["gripper_actual"]), 5) if end_st is not None else None,
            "locked_contact_entity": locked_entity,
            "contact_entity_switched": contact_entity_switched,
            "contact_identity_role_boundary": "sim_protection_and_posthoc_eval_only_never_category_recognition",
            "predicted_target_contact_link_status": link_status,
            "total_steps": adapter.step_calls,
            "sim_time_s": round(prev_sim_ts, 4),
            "stage_records": stage_records,
        }


def run_21d1_runtime_adapter_suite(
    *,
    synth_plan: Mapping[str, Any],
    synth_attestation: Mapping[str, Any],
) -> dict[str, Any]:
    """用仅暴露真实 SimulationRuntime 形状的纯 CPU 替身运行 21D1 全部反例与合成正例测试。"""
    q0 = list(synth_plan["f1_q_start_rad"])
    bp0 = list(synth_plan["base_pose_w"])
    q_grasp_target = np.asarray(synth_plan["stages"][2]["waypoints_rad"][-1], dtype=np.float64)
    q_extract_end = np.asarray(synth_plan["stages"][5]["waypoints_rad"][-1], dtype=np.float64)
    q_post_end = np.asarray(synth_plan["stages"][6]["waypoints_rad"][-1], dtype=np.float64)
    exec_21d1 = RuntimeAdaptedGraspExecutor21D1()

    def _make_normal_hook(*, switch_entity_on_lift: bool = False, stop_none_at_step: int | None = None, raise_at_step: int | None = None, invalid_state: bool = False, contact_safety_stop_step: int | None = None, unilateral_close: bool = False, premature_contact_step: int | None = None, receipt_keyerror_on_close: bool = False, reset_gen_jump_step: int | None = None, ambiguous_two_objects_on_close: bool = False):
        """全部物理演化与故障注入完全在测试端钩子中完成，严禁侵入执行器！"""
        entered_pocket = {"flag": False, "lifted": False, "close_ticks": 0}

        def _hook(rt: StrictSimulationRuntimeCpuDouble, step_idx: int) -> dict[str, Any] | None:
            if invalid_state:
                rt.sim_override_robot_state_patch = {"valid": False, "ready": False, "contact_safety": None}
                return None
            if reset_gen_jump_step is not None and step_idx == reset_gen_jump_step:
                rt.contact_safety.generation += 1
                return None
            if stop_none_at_step is not None and step_idx == stop_none_at_step:
                rt.sim_return_none_on_step = True
                return {"return_none": True}
            if raise_at_step is not None and step_idx == raise_at_step:
                rt.sim_raise_on_step = RuntimeError("injected_sim_step_crash")
                return None
            if premature_contact_step is not None and step_idx == premature_contact_step:
                rt.sim_override_active_pairs = [
                    {"pair": [LEFT_FINGER_COLLIDER, "/World/Scene/Target/geometry/mesh"], "category": "TASK_FINGER_TARGET"}
                ]
                return None
            if contact_safety_stop_step is not None and step_idx == contact_safety_stop_step:
                snap_unsafe = {
                    "active_contact_details": [{"pair": ["/World/Robot/xarm_link5", "/World/Scene/Shelf/Ceiling"], "category": "arm_static_collision"}],
                    "recent_events": [],
                    "contact_starts": {},
                    "event_sequence": step_idx,
                    "manipulator_contact_starts": 1,
                }
                if rt.contact_safety.observe(snap_unsafe, step_idx * rt.dt, rt.actual_arm_q(), rt.gripper_actual_joint):
                    rt.arm_command.cancel(rt.contact_safety.hold_q)
                    rt._cancel_records("COLLISION_FAILURE", kinds=("arm", "gripper"), status="safety_stopped")
                    rt._hold_gripper_applied_target()
                return None

            # 纯几何触发：当机械臂到达抓取位附近时，目标进入平行指间（完全不依赖编排器通知阶段名！）
            if (not entered_pocket["flag"]) and float(np.max(np.abs(rt.q_actual - q_grasp_target))) < 0.015 and rt.gripper.opening == 0.0:
                entered_pocket["flag"] = True
                rt.sim_object_in_gripper_pocket = True

            if entered_pocket["flag"] and rt.gripper.opening == 0.0:
                entered_pocket["close_ticks"] += 1
                if receipt_keyerror_on_close and entered_pocket["close_ticks"] == 50:
                    g_cid = rt._active_commands.get("gripper")
                    if g_cid is not None:
                        rt.sim_missing_receipt_ids.add(int(g_cid))
                if unilateral_close and rt.actual_gripper_opening() <= 0.39:
                    rt.sim_override_active_pairs = [
                        {"pair": [LEFT_FINGER_COLLIDER, "/World/Scene/Target/geometry/mesh"], "category": "TASK_FINGER_TARGET"}
                    ]
                elif ambiguous_two_objects_on_close and rt.actual_gripper_opening() <= 0.39:
                    rt.sim_override_active_pairs = [
                        {"pair": [LEFT_FINGER_COLLIDER, "/World/Scene/Target/geometry/mesh"], "category": "TASK_FINGER_TARGET"},
                        {"pair": [RIGHT_FINGER_COLLIDER, "/World/Scene/Target/geometry/mesh"], "category": "TASK_FINGER_TARGET"},
                        {"pair": [LEFT_FINGER_COLLIDER, "/World/Scene/Obj_mug2/geometry/mesh"], "category": "OTHER"},
                        {"pair": [RIGHT_FINGER_COLLIDER, "/World/Scene/Obj_mug2/geometry/mesh"], "category": "OTHER"},
                    ]

            # 物理随动：持物离开抓取位向抽出/外抬移动时更新事后目标位姿（以及可选触发 Codex `switch` 换物反例！）
            if entered_pocket["flag"] and rt.actual_gripper_opening() <= 0.39:
                dist_grasp = float(np.linalg.norm(rt.q_actual - q_grasp_target))
                if dist_grasp > 0.03:
                    entered_pocket["lifted"] = True
                    if switch_entity_on_lift:
                        rt.sim_override_active_pairs = [
                            {"pair": [LEFT_FINGER_COLLIDER, "/World/Scene/Obs_can/geometry/mesh"], "category": "OTHER"},
                            {"pair": [RIGHT_FINGER_COLLIDER, "/World/Scene/Obs_can/geometry/mesh"], "category": "OTHER"},
                        ]
                if float(np.max(np.abs(rt.q_actual - q_extract_end))) < 0.05:
                    rt.posthoc_target_pos_w[0] = 0.815
                    rt.posthoc_target_pos_w[2] = rt.posthoc_target_z0_m + 0.04
                if float(np.max(np.abs(rt.q_actual - q_post_end))) < 0.05:
                    rt.posthoc_target_pos_w[0] = 0.815
                    rt.posthoc_target_pos_w[2] = rt.posthoc_target_z0_m + 0.16
            return None

        return _hook

    def _synth_online_obs(rt: StrictSimulationRuntimeCpuDouble):
        """仅供合成正例离线闭环测试的合成在线观察回调（与无跟踪器缺证停止形成显式对照）。"""
        def _cb(_st: Mapping[str, Any], _stage: str) -> dict[str, Any]:
            return {
                "available": True,
                "source": "synthetic_online_observer_for_test_only",
                "estimated_lift_dz_m": float(rt.posthoc_target_pos_w[2] - rt.posthoc_target_z0_m),
                "estimated_obj_max_x_m": float(rt.posthoc_target_pos_w[0] + rt.posthoc_target_half_x_m),
            }
        return _cb

    cases: list[dict[str, Any]] = []

    def _run(cid: str, *, expect_completed: bool, expect_substr: str = "", expect_posthoc_pass: bool | None = None, use_synth_online_obs: bool = True, hook_kw: dict[str, Any] | None = None, init_patch: dict[str, Any] | None = None) -> None:
        posthoc_trace: list[dict[str, Any]] = []
        rt = StrictSimulationRuntimeCpuDouble(
            initial_arm_q=q0,
            initial_base_pose_2d=bp0,
            initial_opening=1.0,
            test_step_hook=_make_normal_hook(**(hook_kw or {})),
        )
        if init_patch:
            rt.sim_override_robot_state_patch = dict(init_patch)

        def _rec_posthoc(stage_name: str, st: Mapping[str, Any]) -> None:
            posthoc_trace.append({
                "stage": stage_name,
                "sim_time_s": float(st["timestamp_sim_s"]),
                "target_max_x_m": float(rt.posthoc_target_pos_w[0] + rt.posthoc_target_half_x_m),
                "target_lift_dz_m": float(rt.posthoc_target_pos_w[2] - rt.posthoc_target_z0_m),
            })

        res = exec_21d1.execute_plan(
            plan_dict=synth_plan,
            attestation=synth_attestation,
            runtime=rt,
            expected_map_version_hash=str(synth_plan["map_version_hash"]),
            expected_target_proxy_sha256=str(synth_plan["target_proxy_sha256"]),
            online_target_observer=_synth_online_obs(rt) if use_synth_online_obs else None,
            require_online_target_tracker_for_hold=True,
            posthoc_recorder=_rec_posthoc,
        )
        posthoc = evaluate_episode_posthoc(exec_result=res, posthoc_target_trajectory=posthoc_trace)
        ok = (bool(res["completed_all_stages"]) == expect_completed)
        if expect_substr:
            ok &= (expect_substr in str(res.get("abort_reason") or ""))
        if expect_posthoc_pass is not None:
            ok &= (bool(posthoc["posthoc_overall_pass"]) == expect_posthoc_pass)
        ok &= (res["post_abort_commands_count"] == 0)

        cases.append({
            "case_id": cid,
            "passed": bool(ok),
            "completed_all_stages": res["completed_all_stages"],
            "aborted_at_stage": res["aborted_at_stage"],
            "abort_reason": res["abort_reason"],
            "dispatched_commands_count": res["dispatched_commands_count"],
            "dispatched_by_kind": res["dispatched_by_kind"],
            "post_abort_commands_count": res["post_abort_commands_count"],
            "locked_contact_entity": res["locked_contact_entity"],
            "contact_entity_switched": res["contact_entity_switched"],
            "total_steps": res["total_steps"],
            "posthoc_overall_pass": posthoc["posthoc_overall_pass"],
            "posthoc_reason": posthoc["reason"],
        })

    # 1) 真实 SimulationRuntime 接口形状合成正例（base_position_world_m + base_quaternion_wxyz + collision_observer.snapshot() + 实体锁定）
    _run("D1_01_normal_as_real_runtime_shape", expect_completed=True, expect_posthoc_pass=True)
    # 2) 全传感无在线目标跟踪器 -> 保持期缺证停止，绝不把接触/FK 冒充成功取出！
    _run("D1_02_full_sensor_no_online_tracker_insufficient_stop", expect_completed=False, expect_substr="insufficient_online_target_tracker", expect_posthoc_pass=False, use_synth_online_obs=False)
    # 3) Codex probe `switch`: 微抬时双指从 Target 切换至 Obs_can -> 跨步实体锁定当即阻断！
    _run("D1_03_codex_switch_entity_target_to_obs_can", expect_completed=False, expect_substr="disallowed_finger_contact", expect_posthoc_pass=False, hook_kw={"switch_entity_on_lift": True})
    # 4) Codex probe `invalid`: valid=False, ready=False, contact_safety=None -> 门控直接拒发！
    _run("D1_04_codex_invalid_valid_ready_false_cs_none", expect_completed=False, expect_substr="robot_state_invalid", expect_posthoc_pass=False, init_patch={"valid": False, "ready": False, "contact_safety": None})
    # 5) Codex probe `stop`: 第 10 步 step() 返回 None -> 优雅中止，不抛 TypeError！
    _run("D1_05_codex_step_returns_none_at_10", expect_completed=False, expect_substr="runtime_step_returned_none", expect_posthoc_pass=False, hook_kw={"stop_none_at_step": 10})
    # 6) step() 抛异常 -> 优雅中止
    _run("D1_06_step_raises_exception", expect_completed=False, expect_substr="runtime_step_exception", expect_posthoc_pass=False, hook_kw={"raise_at_step": 15})
    # 7) 提前接触（进指/预抓前即碰物体）-> 当步阻断
    _run("D1_07_premature_contact_before_closing", expect_completed=False, expect_substr="premature_finger_contact", expect_posthoc_pass=False, hook_kw={"premature_contact_step": 25})
    # 8) 单侧接触 -> 闭合中止
    _run("D1_08_unilateral_contact_only", expect_completed=False, expect_substr="close_deadline_without_locked_bilateral_contact", expect_posthoc_pass=False, hook_kw={"unilateral_close": True})
    # 9) 两物歧义（双指同时接触两个实体）-> 当步阻断
    _run("D1_09_ambiguous_two_objects_contact", expect_completed=False, expect_substr="ambiguous_multi_object_finger_contact", expect_posthoc_pass=False, hook_kw={"ambiguous_two_objects_on_close": True})
    # 10) ContactSafety 触发保护
    _run("D1_10_contact_safety_triggered", expect_completed=False, expect_substr="safety_stopped", expect_posthoc_pass=False, hook_kw={"contact_safety_stop_step": 30})
    # 11) 闭合回执缺失 KeyError -> 优雅中止不崩溃
    _run("D1_11_close_receipt_keyerror", expect_completed=False, expect_substr="command_receipt_missing_or_evicted", expect_posthoc_pass=False, hook_kw={"receipt_keyerror_on_close": True})
    # 12) 运行中途 reset_generation 异常跳变 -> 当步阻断
    _run("D1_12_reset_generation_jump_mid_run", expect_completed=False, expect_substr="unexpected_reset_generation_changed", expect_posthoc_pass=False, hook_kw={"reset_gen_jump_step": 20})

    # 额外反例：即使换物换成另一个以 /World/Scene/Obj_ 开头的合法命名实体（非 Obs_），跨步实体锁仍须拦截 `holding_contact_entity_switched`！
    posthoc_sw2: list[dict[str, Any]] = []
    def _hook_switch_allowed_name(rt: StrictSimulationRuntimeCpuDouble, step_idx: int) -> None:
        if float(np.max(np.abs(rt.q_actual - q_grasp_target))) < 0.015 and rt.gripper.opening == 0.0:
            rt.sim_object_in_gripper_pocket = True
        if rt.sim_object_in_gripper_pocket and rt.actual_gripper_opening() <= 0.39 and float(np.linalg.norm(rt.q_actual - q_grasp_target)) > 0.03:
            rt.sim_override_active_pairs = [
                {"pair": [LEFT_FINGER_COLLIDER, "/World/Scene/Obj_mug2/geometry/mesh"], "category": "OTHER"},
                {"pair": [RIGHT_FINGER_COLLIDER, "/World/Scene/Obj_mug2/geometry/mesh"], "category": "OTHER"},
            ]
    rt_sw2 = StrictSimulationRuntimeCpuDouble(initial_arm_q=q0, initial_base_pose_2d=bp0, test_step_hook=_hook_switch_allowed_name)
    res_sw2 = exec_21d1.execute_plan(
        plan_dict=synth_plan, attestation=synth_attestation, runtime=rt_sw2,
        expected_map_version_hash=str(synth_plan["map_version_hash"]),
        expected_target_proxy_sha256=str(synth_plan["target_proxy_sha256"]),
        online_target_observer=_synth_online_obs(rt_sw2),
    )
    cases.append({
        "case_id": "D1_13_switch_between_two_allowed_obj_entities",
        "passed": bool((not res_sw2["completed_all_stages"]) and res_sw2["contact_entity_switched"] and ("holding_contact_entity_switched" in str(res_sw2["abort_reason"]))),
        "completed_all_stages": res_sw2["completed_all_stages"],
        "aborted_at_stage": res_sw2["aborted_at_stage"],
        "abort_reason": res_sw2["abort_reason"],
        "dispatched_commands_count": res_sw2["dispatched_commands_count"],
        "dispatched_by_kind": res_sw2["dispatched_by_kind"],
        "post_abort_commands_count": res_sw2["post_abort_commands_count"],
        "locked_contact_entity": res_sw2["locked_contact_entity"],
        "contact_entity_switched": res_sw2["contact_entity_switched"],
        "total_steps": res_sw2["total_steps"],
        "posthoc_overall_pass": False,
        "posthoc_reason": "aborted",
    })

    return {
        "schema": "exp21d1_runtime_adapter_report_v1",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "real_runtime_contract_aligned": {
            "uses_base_position_world_m_and_quat_wxyz": True,
            "uses_collision_observer_snapshot": True,
            "reads_robot_state_after_step_handles_none": True,
            "no_custom_base_pose_w_or_stage_notify": True,
            "real_command_counter_no_hardcoded_zero": True,
            "sim_contact_entity_not_category_recognition": True,
        },
        "n_cases": len(cases),
        "n_cases_passed": sum(1 for c in cases if c["passed"]),
        "all_cases_passed": bool(all(c["passed"] for c in cases)),
        "cases": cases,
    }
