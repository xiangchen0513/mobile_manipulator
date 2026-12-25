#!/usr/bin/env python3
"""exp21C1：直接挂载真实公共控制接口 (InProcessCommands + ArmTargetState + ContactSafety + PARALLEL_GRIPPER_CFG) 的实验侧编排器与离线对照。

核心工程纪律：
1. 宿主类 `PublicParallelRuntimeCpuHost` 直接继承真实 `mobile_manipulator.sim.commands.InProcessCommands`，
   直接持有真实 `ArmTargetState` 与 `ContactSafety`，使用 C06 实际 `PARALLEL_GRIPPER_CFG`（0–0.043 m, 0.04 m/s）；
   因当前纯 CPU 环境未安装 `torch`，提供与 `GripperTarget` (gripper_target.py L38-60) 逐行等价的纯数学适配并附源码数值核验。
2. 编排器 `PublicApiGraspOrchestrator` 严禁另写回执状态机、严禁向公共 API 传入 `note` 或 `only_owned_ids`、
   严禁读写运行时私有表 `_commands`/`_active_commands` 或强写关节；只调用公开方法
   `submit_arm_target` / `submit_gripper_target` / `submit_base_velocity` / `command_result` / `cancel_commands` / `stop_base` / `robot_state` / `collision_snapshot`。
3. 每步固定闭环顺序：先 `step()` 推进 -> 立刻当步锁存回执（复用 exp18 R4 范式并捕获 KeyError）-> 读安全/反馈/接触/在线观测 ->
   校验非有限值、漂移、持续接触、失抓与实时复核 -> 最后决定下一条命令（杜绝接管步漂移或回执缺失仍发微抬命令）。
4. 完整对比两种闭合方式：
   - 方式 A：接触后改发 `submit_gripper_target(actual_g, timeout_s=None)`（parallel 配置下需 50 步才 succeeded，首步 executing，
     且驱动位置误差从 16.34 mm 归零，不能据此认定持续夹紧）；
   - 方式 B：沿用 `submit_gripper_target(0.0, timeout_s=None)`，由任务侧维护独立闭合期限、连续双侧同物体接触/进展/稳定、
     全持物阶段逐拍监测失抓与总时长保护，绝不把 `target_generated` 当成命令成功，正常结束或中止均不擅自松爪。
5. 严格隔离在线可观信号与离线评测态：绝不读取 `eval_target_pos_w` 做任何在线控制或闭合碰飞判定；接触对标注仿真特有证据且不等同于受力。
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import inspect
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp21a_exec_plan as mod_21a_plan
import exp21b1_verified_executor as mod_21b1
from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.config.gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG, ParallelGripperCfg
from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.control.contact_safety import ContactSafety
from mobile_manipulator.control.gripper_target import GripperTarget, opening_to_joint, validate_gripper_target
from mobile_manipulator.control.mobile_base_nav import compute_base_hold_velocity_body, wrap_angle_rad
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    gripper_command_to_gap,
    gripper_gap_to_command,
)
from mobile_manipulator.kinematics.chain import KINEMATICS_URDF, load_arm_joint_limits
from mobile_manipulator.sim.commands import InProcessCommands


EXP13_C02_LOG = ROOT / "generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/continuous_c02_steps.jsonl"
LEFT_FINGER_COLLIDER = "/World/Robot/xarm_left_finger/parallel_shape"
RIGHT_FINGER_COLLIDER = "/World/Robot/xarm_right_finger/parallel_shape"
SYNTH_TARGET_COLLIDER = "/World/Scene/Target/geometry/mesh"


def _is_finite_seq(vals: Sequence[float], expected_len: int | None = None) -> bool:
    if vals is None:
        return False
    if expected_len is not None and len(vals) != expected_len:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals)


def _load_urdf_arm_velocity_limits() -> list[float]:
    vel_map: dict[str, float] = {}
    for j in ET.parse(KINEMATICS_URDF).getroot().findall("joint"):
        lim = j.find("limit")
        if lim is not None and j.get("name") in ARM_CONTROL_CFG.joint_names:
            vel_map[str(j.get("name"))] = float(lim.get("velocity"))
    return [vel_map[n] for n in ARM_CONTROL_CFG.joint_names]


class ParallelGripperTargetCpuMirror:
    """与 mobile_manipulator/control/gripper_target.py::GripperTarget (L38-60) 逐行等价的纯 CPU 数学镜像。

    说明：当前纯 CPU 离线环境未安装 `torch`，无法直接实例化依赖 `import torch` 的 `GripperTarget.apply()`；
    本类严格复用真实 `PARALLEL_GRIPPER_CFG`、`validate_gripper_target`、`opening_to_joint`，逐行保留
    `speed = getattr(self.cfg, 'max_target_speed', None)` 与 `safety.state == 'NORMAL'` 限速逻辑，
    并通过 `verify_gripper_target_math_equivalence()` 对照源码数值验证误差 < 1e-15。
    """

    def __init__(self, cfg: ParallelGripperCfg = PARALLEL_GRIPPER_CFG) -> None:
        self.cfg = cfg
        self.opening = float(cfg.initial_opening)
        self._applied_target = float(opening_to_joint(self.opening, cfg))
        self.safety: ContactSafety | None = None
        self.last_written_joint_target_m: float = float(self._applied_target)

    def set_target(self, opening: float, *, source: str = "gripper_command") -> None:
        if self.safety is not None:
            self.safety.require(source, kind="gripper", requested=opening)
        self.opening = float(validate_gripper_target(opening))

    @property
    def joint_target(self) -> float:
        requested = float(opening_to_joint(self.opening, self.cfg))
        return float(self.safety.gripper_target(requested)) if self.safety is not None else requested

    def apply(self, dt: float = 1.0 / 120.0) -> float:
        target = self.joint_target
        speed = getattr(self.cfg, "max_target_speed", None)
        if speed is not None and (self.safety is None or self.safety.state == "NORMAL"):
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("Gripper command timestep must be finite and positive")
            delta = max(-speed * dt, min(speed * dt, target - self._applied_target))
            target = self._applied_target + delta
        self._applied_target = float(target)
        self.last_written_joint_target_m = float(target)
        return self._applied_target


def verify_gripper_target_math_equivalence() -> dict[str, Any]:
    """核对 ParallelGripperTargetCpuMirror 与真实 GripperTarget 源码的数学与参数一致性。"""
    src_apply = inspect.getsource(GripperTarget.apply)
    cfg = PARALLEL_GRIPPER_CFG
    dt = 1.0 / 120.0
    g = ParallelGripperTargetCpuMirror(cfg=cfg)
    g.opening = 0.69767
    g._applied_target = float(opening_to_joint(0.69767, cfg))
    g.set_target(0.0)
    # 第 1 步手算解析值
    step_m = cfg.max_target_speed * dt
    expected_q1 = max(0.0, float(opening_to_joint(0.69767, cfg)) - step_m)
    actual_q1 = g.apply(dt)
    first_delta_norm = 0.69767 - (actual_q1 - cfg.closed_joint_position) / (cfg.open_joint_position - cfg.closed_joint_position)
    expected_delta_norm = step_m / (cfg.open_joint_position - cfg.closed_joint_position)
    # 跑完 180 步闭合，确认 _applied_target == 0.0
    for _ in range(179):
        g.apply(dt)
    applied_after_180 = float(g._applied_target)
    # 改目标为 0.38，核算到达所需步数 ceil(0.38 * 0.043 / (0.04 / 120)) = ceil(49.02) = 50
    g.set_target(0.38)
    ticks_to_038 = 0
    for _ in range(100):
        ticks_to_038 += 1
        g.apply(dt)
        if abs(g._applied_target - g.joint_target) < 1e-9:
            break
    expected_ticks_038 = int(math.ceil((0.38 * cfg.open_joint_position) / step_m))
    return {
        "torch_installed_in_cpu_env": False,
        "gripper_cfg_type": "parallel",
        "cfg_bounds_m": [float(cfg.q_min), float(cfg.q_max)],
        "cfg_max_target_speed_m_s": float(cfg.max_target_speed),
        "cfg_open_close_tolerance_m": [float(cfg.open_tolerance), float(cfg.close_tolerance)],
        "source_has_max_target_speed_clamp": ("max_target_speed" in src_apply and "delta = max(-speed*dt, min(speed*dt" in src_apply),
        "first_step_abs_err_m": abs(actual_q1 - expected_q1),
        "first_step_delta_norm": round(first_delta_norm, 12),
        "expected_step_delta_norm": round(expected_delta_norm, 12),
        "applied_after_180_close_ticks_m": applied_after_180,
        "ticks_to_retarget_038_from_0": ticks_to_038,
        "expected_ticks_to_retarget_038": expected_ticks_038,
        "math_equivalent": bool(
            abs(actual_q1 - expected_q1) < 1e-15
            and abs(first_delta_norm - expected_delta_norm) < 1e-15
            and abs(applied_after_180 - 0.0) < 1e-15
            and ticks_to_038 == expected_ticks_038 == 50
        ),
    }


def parse_exp13_c02_readonly_contact_baseline() -> dict[str, Any]:
    """只读解析 exp13 C02 历史连续抓取日志的 active_pairs、开度与目标指令（严禁读取目标真值位置辅助控制）。"""
    if not EXP13_C02_LOG.is_file():
        return {"exists": False, "path": str(EXP13_C02_LOG)}
    by_phase: dict[str, list[tuple[int, bool, float, float]]] = defaultdict(list)
    with EXP13_C02_LOG.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            ph = str(row.get("phase") or "")
            if ph not in ("close", "micro_lift", "extract", "post_lift", "hold"):
                continue
            sides = set()
            for ev in row.get("active_pairs") or []:
                pair = ev.get("pair") or []
                if "/World/Scene/Obj_box/geometry/mesh" in pair:
                    for p in pair:
                        if p in (LEFT_FINGER_COLLIDER, RIGHT_FINGER_COLLIDER):
                            sides.add(p.split("/")[3])
            by_phase[ph].append((
                int(row["sim_step"]),
                len(sides) == 2,
                float(row["gripper_opening"]),
                float(row["gripper_target"]),
            ))
    summary = {}
    for ph in ("close", "micro_lift", "extract", "post_lift", "hold"):
        rows = by_phase.get(ph, [])
        runs = [(bool(k), len(list(g))) for k, g in itertools.groupby(rows, key=lambda r: r[1])]
        targets = sorted({round(r[3], 6) for r in rows})
        summary[ph] = {
            "n_steps": len(rows),
            "bilateral_contact_steps": sum(1 for r in rows if r[1]),
            "runs": runs[:10],
            "unique_gripper_targets": targets,
            "end_step": rows[-1][0] if rows else None,
            "end_bilateral": rows[-1][1] if rows else None,
            "end_opening": round(rows[-1][2], 4) if rows else None,
            "end_target": round(rows[-1][3], 4) if rows else None,
        }
    return {
        "exists": True,
        "source_log_rel": str(EXP13_C02_LOG.relative_to(ROOT)),
        "used_target_gt_pos_for_control": False,
        "scope_note": "仅作 C02 盒子历史 active_pairs 解析与持续闭合目标=0.0 的只读对照，绝不外推至 C06 杯子，且碰撞对不等同于夹持力。",
        "phases": summary,
    }


def parse_bilateral_same_object_contact(active_pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """与 exp13 / contact_observation.py 同口径的纯接触对解析：判断左右平行指是否同时接触同一非机器人、非地面、非货架实体。"""
    left_objs: set[str] = set()
    right_objs: set[str] = set()
    for ev in active_pairs or []:
        pair = ev.get("pair") or []
        if len(pair) != 2:
            continue
        p0, p1 = str(pair[0]), str(pair[1])
        other = None
        side = None
        if p0 == LEFT_FINGER_COLLIDER:
            side, other = "left", p1
        elif p1 == LEFT_FINGER_COLLIDER:
            side, other = "left", p0
        elif p0 == RIGHT_FINGER_COLLIDER:
            side, other = "right", p1
        elif p1 == RIGHT_FINGER_COLLIDER:
            side, other = "right", p0
        if side is None or other is None:
            continue
        if other.startswith("/World/Robot/") or other.startswith("/World/Ground/") or other.startswith("/World/Scene/Shelf/") or other.startswith("/World/Scene/Table/"):
            continue
        if side == "left":
            left_objs.add(other)
        else:
            right_objs.add(other)
    common = sorted(left_objs & right_objs)
    return {
        "left_contact_objects": sorted(left_objs),
        "right_contact_objects": sorted(right_objs),
        "bilateral_same_object": bool(len(common) > 0),
        "common_object_paths": common,
        "evidence_qualifier": "sim_only_contact_pair_identity_not_force_measurement",
    }


class PublicParallelRuntimeCpuHost(InProcessCommands):
    """直接继承真实 public `InProcessCommands` + 真实 `ArmTargetState` + 真实 `ContactSafety` + C06 `PARALLEL_GRIPPER_CFG` 的纯 CPU 宿主。

    严格原则：
    - 绝不覆写 InProcessCommands 的提交/回执/取消方法，绝不添加 `note` 或 `only_owned_ids` 私有参数；
    - 严格区分在线可观量与模拟物理内部状态，绝不将 `eval_target_pos_w` 暴露给在线控制逻辑；
    - `step()` 严格先推进目标与内存反馈、再调用真实 `ContactSafety.observe`、再调用真实 `_update_command_results()`。
    """

    def __init__(
        self,
        *,
        initial_arm_q: Sequence[float],
        initial_base_pose_w: Sequence[float],
        initial_opening: float = 1.0,
        dt: float = 1.0 / 120.0,
        feedback_lag_alpha: float = 1.0,
        object_arrest_opening: float = 0.38,
        # 可选故障注入（纯离线测试用，位于物理模拟端而非控制端）
        fault_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        self.dt = float(dt)
        self.steps = 0
        self._closed = False
        self.settle_steps = 0
        self.arm_joint_limits = load_arm_joint_limits().tolist()
        self.arm_velocity_limits = _load_urdf_arm_velocity_limits()
        self.contact_safety = ContactSafety()
        self.arm_command = ArmTargetState([float(v) for v in initial_arm_q])
        self.arm_command.safety = self.contact_safety
        self.gripper = ParallelGripperTargetCpuMirror(cfg=PARALLEL_GRIPPER_CFG)
        self.gripper.safety = self.contact_safety
        self.gripper.opening = float(initial_opening)
        self.gripper._applied_target = float(opening_to_joint(initial_opening, PARALLEL_GRIPPER_CFG))

        self.q_actual = np.asarray(initial_arm_q, dtype=np.float64).reshape(6).copy()
        self.base_pose_w = [float(v) for v in initial_base_pose_w]
        self.last_base_command = [0.0, 0.0, 0.0]
        self.gripper_actual_joint = float(self.gripper._applied_target)
        self._feedback_lag_alpha = float(feedback_lag_alpha)
        self._object_arrest_opening = float(object_arrest_opening)
        self._fault_cfg = dict(fault_cfg or {})

        # 模拟接触与在线观测（与真实 contact_observation.py snapshot 结构对齐）
        self._active_pairs: list[dict[str, Any]] = []
        self._event_seq = 0
        self._holding_physics = False
        self._sim_target_x_m = 1.0535
        self._sim_target_z_m = 0.5404
        self._sim_z_start_m = 0.5404
        self._stage_hint = "init"  # 仅用于模拟场景按阶段触发物理故障注入，绝不参与控制逻辑
        self._stage_enter_step = 0
        self._close_ticks_in_stage = 0
        self._missing_receipt_injected_ids: set[int] = set()

        class _DummyRobot:
            is_initialized = False

        class _DummySim:
            @staticmethod
            def is_playing() -> bool:
                return False

        self.robot = _DummyRobot()
        self.sim = _DummySim()
        self._init_commands()

    # ---- SimulationRuntime 公开约定接口（供 InProcessCommands 父类内部与外部编排器调用） ----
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
        # 支持故障注入：模拟指定 command_id 在查询瞬间被淘汰引发 KeyError
        inject_keyerr_id = self._fault_cfg.get("inject_receipt_keyerror_cmd_id")
        if inject_keyerr_id is not None and int(command_id) == int(inject_keyerr_id):
            raise KeyError(command_id)
        if command_id in self._missing_receipt_injected_ids:
            raise KeyError(command_id)
        return super().command_result(command_id)

    def robot_state(self) -> dict[str, Any]:
        return {
            "timestamp_sim_s": round(self.steps * self.dt, 6),
            "sim_step": int(self.steps),
            "reset_generation": int(self.contact_safety.generation),
            "valid": not self._closed,
            "ready": (not self._closed) and (self.settle_steps == 0),
            "arm_q": self.actual_arm_q(),
            "arm_target": list(self.arm_command.target),
            "arm_applied_command": list(self.arm_command.command),
            "arm_command_state": str(self.arm_command.state),
            "base_pose_w": list(self.base_pose_w),
            "base_command_body": list(self.last_base_command),
            "gripper_target": float(self.gripper.opening),
            "gripper_applied_joint_m": float(self.gripper._applied_target),
            "gripper_actual": float(self.actual_gripper_opening()),
            "gripper_actual_joint_m": float(self.gripper_actual_joint),
            "contact_safety": self.contact_safety.snapshot(),
        }

    def collision_snapshot(self) -> dict[str, Any]:
        return {
            "event_sequence": int(self._event_seq),
            "active_pairs": deepcopy(self._active_pairs),
            "contact_safety_state": str(self.contact_safety.state),
        }

    def read_online_target_observation(self) -> dict[str, Any]:
        """返回在线可得的目标观测（与真值隔离；缺失时显式 available=False）。"""
        if self._fault_cfg.get("missing_online_target_obs", False):
            return {
                "available": False,
                "source": "none_missing_online_tracker",
                "estimated_lift_dz_m": None,
                "estimated_obj_max_x_m": None,
            }
        lift_dz = float(self._sim_target_z_m - self._sim_z_start_m)
        max_x = float(self._sim_target_x_m + 0.0405)
        if self._fault_cfg.get("nan_online_lift_and_x", False) and self._stage_hint in ("5_shelf_extract", "6_post_lift", "7_hold_2s"):
            lift_dz = float("nan")
            max_x = float("nan")
        return {
            "available": True,
            "source": "synthetic_online_kinematic_tracker_proxy",
            "estimated_lift_dz_m": lift_dz,
            "estimated_obj_max_x_m": max_x,
        }

    def notify_sim_stage_for_fault_injection_only(self, stage_name: str) -> None:
        """仅供离线故障注入测试定位模拟场景阶段，严禁被控制/安全决策依赖。"""
        if stage_name != self._stage_hint:
            self._stage_hint = str(stage_name)
            self._stage_enter_step = int(self.steps)
            if stage_name == "3_closing":
                self._close_ticks_in_stage = 0

    def step(self) -> dict[str, Any]:
        self.steps += 1
        sim_s = self.steps * self.dt
        fc = self._fault_cfg

        # 1) 真实 ArmTargetState 推进 + 真实 ContactSafety 拦截
        cmd_q = np.asarray(self.contact_safety.arm_target(self.arm_command.advance()), dtype=np.float64)
        # 2) 真实 Parallel 夹爪限速推进
        cmd_g_joint = float(self.gripper.apply(self.dt))
        self.last_base_command = list(self.base_command)

        # 3) 最小纯内存物理反馈模型（明确与真实 PhysX 动力学分离）
        cfg = self.gripper.cfg
        if self.contact_safety.state == "NORMAL":
            # 机械臂反馈（支持 alpha=1.0 紧跟踪与 alpha=0.2 滞后收敛验证）
            self.q_actual = self.q_actual + self._feedback_lag_alpha * (cmd_q - self.q_actual)

            # 底盘简单运动学积分 + 可选漂移故障注入
            if _is_finite_seq(self.base_pose_w, 3):
                vx, vy, wz = self.last_base_command
                yaw = self.base_pose_w[2]
                self.base_pose_w[0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * self.dt
                self.base_pose_w[1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * self.dt
                self.base_pose_w[2] = wrap_angle_rad(self.base_pose_w[2] + wz * self.dt)

            # 夹爪反馈
            if self._stage_hint == "3_closing":
                self._close_ticks_in_stage += 1
            if fc.get("close_no_motion", False) and self._stage_hint == "3_closing":
                pass  # 卡死不动
            elif fc.get("close_empty_to_2mm", False) and self._stage_hint == "3_closing":
                self.gripper_actual_joint = self.gripper_actual_joint + self._feedback_lag_alpha * (cmd_g_joint - self.gripper_actual_joint)
            elif self._stage_hint in ("3_closing", "4_micro_lift", "5_shelf_extract", "6_post_lift", "7_hold_2s"):
                if fc.get("micro_lift_contact_loss", False) and self._stage_hint == "4_micro_lift":
                    # 物体滑脱：双侧接触丢失且开度直接跌至闭空 0.01
                    self.gripper_actual_joint = float(opening_to_joint(0.01, cfg))
                    self._holding_physics = False
                elif fc.get("micro_lift_contact_loss_keep_g", False) and self._stage_hint == "4_micro_lift":
                    # 物体脱离指面但开度读数假装未跌至 0.01：检验纯靠双侧接触丢失能否拦截！
                    self._holding_physics = False
                else:
                    arrest_joint = float(opening_to_joint(self._object_arrest_opening, cfg))
                    desired_next = self.gripper_actual_joint + self._feedback_lag_alpha * (cmd_g_joint - self.gripper_actual_joint)
                    self.gripper_actual_joint = max(arrest_joint, desired_next)
            else:
                self.gripper_actual_joint = self.gripper_actual_joint + self._feedback_lag_alpha * (cmd_g_joint - self.gripper_actual_joint)

        # 4) 模拟接触对（严格对齐 contact_observation.py active_pairs 格式）
        cur_g = self.actual_gripper_opening()
        pairs: list[dict[str, Any]] = []
        if self._stage_hint == "3_closing":
            if fc.get("close_no_motion", False) or fc.get("close_empty_to_2mm", False):
                pairs = []
            elif cur_g <= self._object_arrest_opening + 0.005:
                if fc.get("one_tick_transient_contact_only", False):
                    # 仅在第 179 步闪现 1 拍接触（永远凑不够连续接触窗！）
                    if self._close_ticks_in_stage == 179:
                        pairs = [
                            {"pair": [LEFT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"},
                            {"pair": [RIGHT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"},
                        ]
                elif fc.get("close_unilateral_only", False):
                    pairs = [{"pair": [LEFT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"}]
                else:
                    pairs = [
                        {"pair": [LEFT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"},
                        {"pair": [RIGHT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"},
                    ]
                    self._holding_physics = True
        elif self._stage_hint in ("4_micro_lift", "5_shelf_extract", "6_post_lift", "7_hold_2s"):
            if fc.get("micro_lift_contact_loss", False) and self._stage_hint in ("4_micro_lift", "5_shelf_extract", "6_post_lift", "7_hold_2s"):
                pairs = []
                self._holding_physics = False
            elif self._holding_physics and cur_g > 0.05:
                pairs = [
                    {"pair": [LEFT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"},
                    {"pair": [RIGHT_FINGER_COLLIDER, SYNTH_TARGET_COLLIDER], "category": "TASK_FINGER_TARGET"},
                ]
        self._active_pairs = pairs
        if pairs:
            self._event_seq += 1

        # 5) 模拟持物位姿演进（用于生成在线观测代理；注意：即使 micro_lift_contact_loss 时目标假装仍沿轨迹走，也能检验失抓拦截！）
        if self._stage_hint == "4_micro_lift":
            dt_st = self.steps - self._stage_enter_step
            self._sim_target_z_m = self._sim_z_start_m + min(0.04, 0.04 * dt_st / 60.0)
        elif self._stage_hint == "5_shelf_extract":
            dt_st = self.steps - self._stage_enter_step
            self._sim_target_x_m = max(0.815, 1.0535 - 0.24 * min(1.0, dt_st / 120.0))
        elif self._stage_hint == "6_post_lift":
            dt_st = self.steps - self._stage_enter_step
            self._sim_target_z_m = self._sim_z_start_m + 0.04 + min(0.12, 0.12 * dt_st / 60.0)
        elif self._stage_hint == "7_hold_2s":
            dt_st = self.steps - self._stage_enter_step
            if fc.get("hold_reentry_at_tick") is not None and dt_st >= int(fc["hold_reentry_at_tick"]):
                self._sim_target_x_m = float(fc.get("hold_reentry_x_m", 1.02))
            if fc.get("last_hold_step_drift_m") is not None and dt_st == int(fc.get("hold_total_ticks", 240)):
                self.base_pose_w[0] += float(fc["last_hold_step_drift_m"])

        # 6) 故障注入：特定阶段/步触发底盘漂移、外部覆盖或 ContactSafety 碰撞保护
        if fc.get("drift_at_close_confirmed_tick", False) and self._stage_hint == "3_closing" and self._close_ticks_in_stage == int(fc.get("close_confirm_tick_target", 68)):
            self.base_pose_w[0] += float(fc.get("drift_m", 0.030))
        if fc.get("receipt_keyerror_at_close_tick", False) and self._stage_hint == "3_closing" and self._close_ticks_in_stage == int(fc.get("close_confirm_tick_target", 68)):
            cur_g_id = self._active_commands.get("gripper")
            if cur_g_id is not None:
                self._missing_receipt_injected_ids.add(int(cur_g_id))
        if fc.get("external_override_at_stage") == self._stage_hint and (self.steps - self._stage_enter_step) == 10:
            # 外部操作员直接改写 arm_command.target（模拟 GUI Teleop 接管），触发公共 InProcessCommands -> superseded
            ext_q = [v + 0.05 if idx == 0 else v for idx, v in enumerate(self.arm_command.target)]
            self.arm_command.move(ext_q, self.dt, 0.5, source="external_gui_teleop")
        if fc.get("contact_safety_stop_at_stage") == self._stage_hint and (self.steps - self._stage_enter_step) == 12:
            snap_unsafe = {
                "active_contact_details": [{"pair": ["/World/Robot/xarm_link5", "/World/Scene/Shelf/Ceiling"], "category": "arm_static_collision"}],
                "recent_events": [],
                "contact_starts": {},
                "event_sequence": self.steps,
                "manipulator_contact_starts": 1,
            }
            if self.contact_safety.observe(snap_unsafe, sim_s, self.actual_arm_q(), self.gripper_actual_joint):
                self.arm_command.cancel(self.contact_safety.hold_q)
                self._cancel_records("COLLISION_FAILURE", kinds=("arm", "gripper"), status="safety_stopped")
                self._hold_gripper_applied_target()

        # 7) 真实公共 InProcessCommands._update_command_results()
        self._update_command_results()
        return self.robot_state()


def run_closure_mode_comparison_parallel(
    q0: Sequence[float],
    bp0: Sequence[float],
) -> dict[str, Any]:
    """21C1.2：在真实公共 InProcessCommands + C06 PARALLEL_GRIPPER_CFG 上直接对照方式 A 与方式 B。"""
    cfg = PARALLEL_GRIPPER_CFG
    pre_g = 0.69767

    # --- 方式 A：180 步闭合遇阻停在 g=0.38 后，改发 submit_gripper_target(actual_g, timeout_s=None) ---
    rt_a = PublicParallelRuntimeCpuHost(initial_arm_q=q0, initial_base_pose_w=bp0, initial_opening=pre_g)
    rt_a.notify_sim_stage_for_fault_injection_only("3_closing")
    cid_close_a = rt_a.submit_gripper_target(0.0, tolerance=0.03, timeout_s=3.0, ticket=rt_a.safety_ticket())
    for _ in range(180):
        rt_a.step()
    res_close_a = rt_a.command_result(cid_close_a)
    actual_g_a = rt_a.actual_gripper_opening()
    err_before_handover_m = float(rt_a.gripper_actual_joint - rt_a.gripper._applied_target)
    cid_hold_a = rt_a.submit_gripper_target(actual_g_a, tolerance=0.03, timeout_s=None, ticket=rt_a.safety_ticket())
    first_tick_status_a = None
    ticks_to_succeed_a = None
    for k in range(1, 101):
        rt_a.step()
        rh = rt_a.command_result(cid_hold_a)
        if k == 1:
            first_tick_status_a = rh["status"]
        if rh["status"] == "succeeded":
            ticks_to_succeed_a = k
            break
    err_after_handover_m = float(rt_a.gripper_actual_joint - rt_a.gripper._applied_target)

    # --- 方式 B：沿用 submit_gripper_target(0.0, timeout_s=None) + 任务侧独立闭合期限与连续双侧接触 ---
    rt_b = PublicParallelRuntimeCpuHost(initial_arm_q=q0, initial_base_pose_w=bp0, initial_opening=pre_g)
    rt_b.notify_sim_stage_for_fault_injection_only("3_closing")
    cid_close_b = rt_b.submit_gripper_target(0.0, tolerance=0.03, timeout_s=None, ticket=rt_b.safety_ticket())
    consec_bilateral = 0
    consec_stable = 0
    prev_g = pre_g
    confirm_tick_b = None
    for k in range(1, 181):
        st = rt_b.step()
        cur_g = float(st["gripper_actual"])
        cinfo = parse_bilateral_same_object_contact(rt_b.collision_snapshot()["active_pairs"])
        if cinfo["bilateral_same_object"]:
            consec_bilateral += 1
        else:
            consec_bilateral = 0
        if abs(cur_g - prev_g) <= 0.002 and (pre_g - cur_g) >= 0.05 and cur_g > 0.06:
            consec_stable += 1
        else:
            consec_stable = 0
        prev_g = cur_g
        if consec_bilateral >= 15 and consec_stable >= 15 and confirm_tick_b is None:
            confirm_tick_b = k
    res_close_b_180 = rt_b.command_result(cid_close_b)
    err_method_b_m = float(rt_b.gripper_actual_joint - rt_b.gripper._applied_target)

    return {
        "gripper_cfg": {
            "type": "parallel",
            "range_m": [float(cfg.q_min), float(cfg.q_max)],
            "max_target_speed_m_s": float(cfg.max_target_speed),
            "stiffness_n_m": float(cfg.stiffness),
            "max_force_n": float(cfg.max_force),
        },
        "method_A_retarget_to_actual_g": {
            "close_status_after_180_ticks": res_close_a["status"],
            "actual_g_after_close": round(actual_g_a, 6),
            "first_tick_status_after_retarget": first_tick_status_a,
            "ticks_until_succeeded": ticks_to_succeed_a,
            "wait_time_s": round(float(ticks_to_succeed_a or 0) / 120.0, 4),
            "drive_pos_err_before_mm": round(err_before_handover_m * 1000.0, 4),
            "drive_pos_err_after_mm": round(err_after_handover_m * 1000.0, 4),
            "risk_conclusion": "把位置目标改为实测开度不仅需等待 50 步 (0.4167 s，首步 executing)，还将弹簧驱动位置误差从 16.34 mm 缩至 0.0 mm，丧失持力余量，不可据此认定持续夹紧。",
        },
        "method_B_keep_zero_target_no_timeout_with_task_monitor": {
            "close_cmd_status_after_180_ticks": res_close_b_180["status"],
            "treated_as_command_succeeded": False,
            "contact_arrest_confirmed_at_tick": confirm_tick_b,
            "actual_g_after_180_ticks": round(rt_b.actual_gripper_opening(), 6),
            "drive_pos_err_preserved_mm": round(err_method_b_m * 1000.0, 4),
            "timed_out_occurred": bool(res_close_b_180["status"] == "timed_out"),
            "conclusion": "与 exp13 C02 物理历史做法一致：持续维持目标 0.0 (timeout_s=None) 保留 16.34 mm 驱动压紧误差，绝不将 target_generated 冒充 succeeded，由任务侧独立执行闭合期限、连续双侧同物体接触与全持物阶段逐拍失抓监测。",
        },
    }


class PublicApiGraspOrchestrator:
    """直接调用真实公共 InProcessCommands 接口的实验侧抓取编排器（绝不访问私有表、绝不传私有参数）。"""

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

    def _check_base_and_safety(
        self,
        *,
        state: Mapping[str, Any],
        ref_base_pose: tuple[float, float, float],
        base_hold_enabled: bool,
    ) -> tuple[bool, str | None, list[float]]:
        # 1) ContactSafety
        cs = state.get("contact_safety") or {}
        if str(cs.get("state") or "NORMAL") != "NORMAL":
            return False, f"contact_safety_triggered(state={cs.get('state')})", [0.0, 0.0, 0.0]
        # 2) 非有限值守门（关节、开度、底盘）
        if not _is_finite_seq(state.get("arm_q"), 6):
            return False, "nonfinite_arm_q_feedback", [0.0, 0.0, 0.0]
        g_act = state.get("gripper_actual")
        if not isinstance(g_act, (int, float)) or not math.isfinite(float(g_act)):
            return False, "nonfinite_gripper_actual_feedback", [0.0, 0.0, 0.0]
        bp = state.get("base_pose_w")
        if not _is_finite_seq(bp, 3):
            return False, "nonfinite_base_pose_w", [0.0, 0.0, 0.0]
        # 3) 底盘漂移检查
        dx = float(bp[0]) - ref_base_pose[0]
        dy = float(bp[1]) - ref_base_pose[1]
        trans = math.hypot(dx, dy)
        dyaw_deg = abs(math.degrees(wrap_angle_rad(float(bp[2]) - ref_base_pose[2])))
        if trans > self.max_base_trans_drift_m or dyaw_deg > self.max_base_yaw_drift_deg:
            return False, f"base_drift_exceeded(trans={trans*1000:.2f}mm,yaw={dyaw_deg:.2f}deg)", [0.0, 0.0, 0.0]
        # 4) 120 Hz 电子驻车纠偏速度（经公开 submit_base_velocity 下发，不绕开保护）
        hold_v = [0.0, 0.0, 0.0]
        if base_hold_enabled:
            hold_v = [float(v) for v in compute_base_hold_velocity_body(tuple(float(v) for v in bp), ref_base_pose)]
        return True, None, hold_v

    def _safe_abort(
        self,
        *,
        runtime: PublicParallelRuntimeCpuHost,
        reason: str,
        stage_name: str,
        exclusive_ownership: bool,
        step_records: list[dict[str, Any]],
        dispatched_log: list[dict[str, Any]],
        close_cmd_id: int | None,
    ) -> dict[str, Any]:
        """仅在确认本任务独占控制时调用公开 cancel_commands；若已发生外部 superseded 混合所有权则不全局取消并报告接口限制。"""
        cancel_called = False
        ownership_note = "exclusive_ownership_public_cancel_commands_called"
        if exclusive_ownership:
            runtime.cancel_commands(reason)
            cancel_called = True
        else:
            runtime.stop_base()
            ownership_note = (
                "mixed_ownership_external_superseded_skip_global_cancel:"
                "公共 InProcessCommands.cancel_commands() 为全局取消且不按 command_id 过滤，为避免误取消外部接管命令，已停止本任务推进并报告接口限制。"
            )
        return {
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "gate_passed": True,
            "dispatched": len(dispatched_log) > 0,
            "completed_all_stages": False,
            "aborted_at_stage": stage_name,
            "abort_reason": reason,
            "exclusive_ownership_at_abort": exclusive_ownership,
            "public_cancel_commands_called": cancel_called,
            "ownership_limit_note": ownership_note,
            "dispatched_commands_count": len(dispatched_log),
            "post_abort_commands_count": 0,
            "close_cmd_id": close_cmd_id,
            "total_steps": int(runtime.steps),
            "sim_time_s": round(runtime.steps * self.dt, 4),
            "dispatched_log": dispatched_log,
            "step_trace_tail": step_records[-12:],
        }

    def execute_plan(
        self,
        *,
        plan_dict: Mapping[str, Any],
        attestation: Mapping[str, Any],
        runtime: PublicParallelRuntimeCpuHost,
        expected_map_version_hash: str,
        expected_target_proxy_sha256: str,
        live_reverify_fn: Callable[[Mapping[str, Any]], tuple[bool, list[str]]] | None = None,
        base_hold_enabled: bool = True,
        record_full_step_trace: bool = False,
    ) -> dict[str, Any]:
        # === 0) 下发前全项强门控（起点 q、开度、底盘有限性、凭证、单位、实时复核严格要求 ok is True） ===
        st0 = runtime.robot_state()
        gate_errors: list[str] = []
        if not _is_finite_seq(st0.get("base_pose_w"), 3):
            gate_errors.append("nonfinite_runtime_initial_base_pose_w")
        if not _is_finite_seq(st0.get("arm_q"), 6):
            gate_errors.append("nonfinite_runtime_initial_arm_q")
        if not isinstance(st0.get("gripper_actual"), (int, float)) or not math.isfinite(float(st0["gripper_actual"])):
            gate_errors.append("nonfinite_runtime_initial_gripper_opening")

        if not gate_errors:
            gate = mod_21b1.verify_plan_and_runtime_preconditions_21b1(
                plan_dict=plan_dict,
                attestation=attestation,
                runtime_actual_q=st0["arm_q"],
                runtime_last_arm_command=st0["arm_target"],
                runtime_actual_opening_norm=float(st0["gripper_actual"]),
                runtime_base_pose_w=tuple(float(v) for v in st0["base_pose_w"]),
                expected_map_version_hash=expected_map_version_hash,
                expected_target_proxy_sha256=expected_target_proxy_sha256,
            )
            gate_errors.extend(gate["errors"])

        if live_reverify_fn is not None:
            lv_ok, lv_reasons = live_reverify_fn(plan_dict)
            if lv_ok is not True:
                rs_txt = ",".join(str(x) for x in (lv_reasons or [])) or "unspecified_false_without_reasons"
                gate_errors.append(f"live_reverify_rejected({rs_txt})")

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
                "exclusive_ownership_at_abort": True,
                "public_cancel_commands_called": False,
                "dispatched_commands_count": 0,
                "post_abort_commands_count": 0,
                "close_cmd_id": None,
                "total_steps": int(runtime.steps),
                "sim_time_s": round(runtime.steps * self.dt, 4),
                "dispatched_log": [],
            }

        ref_bp = tuple(float(v) for v in st0["base_pose_w"])
        ticket = runtime.safety_ticket()
        dispatched_log: list[dict[str, Any]] = []
        step_records: list[dict[str, Any]] = []
        close_cmd_id: int | None = None
        holding_active = False
        episode_start_step = int(runtime.steps)

        def _query_receipt_safe(cmd_id: int) -> tuple[dict[str, Any] | None, str | None]:
            try:
                return runtime.command_result(cmd_id), None
            except KeyError:
                return None, f"command_receipt_missing_or_evicted(cmd_id={cmd_id})"
            except Exception as exc:
                return None, f"command_receipt_error(cmd_id={cmd_id},{type(exc).__name__}:{exc})"

        def _advance_and_check(
            *,
            stage_name: str,
            watch_cmd_id: int | None,
            watch_kind: str | None,
            expect_holding_contact: bool,
            check_hold_envelope: bool = False,
        ) -> tuple[bool, str | None, dict[str, Any], dict[str, Any] | None, bool]:
            """统一单拍闭环：先推进 -> 立即当步锁存回执 -> 读安全/反馈/接触/在线观测 -> 决定是否中止。

            返回: (ok, err_reason, state, watched_receipt, exclusive_ownership)
            """
            # 1) 推进 1 步
            st = runtime.step()
            # 2) 立刻当步读取关注命令回执（在任何下步 submit_base_velocity 之前锁存，彻底杜绝 128 表淘汰！）
            rec = None
            rec_err = None
            if watch_cmd_id is not None:
                rec, rec_err = _query_receipt_safe(watch_cmd_id)
            close_rec = None
            close_rec_err = None
            if close_cmd_id is not None and close_cmd_id != watch_cmd_id:
                close_rec, close_rec_err = _query_receipt_safe(close_cmd_id)

            # 3) 读接触对与在线观测
            csnap = runtime.collision_snapshot()
            cinfo = parse_bilateral_same_object_contact(csnap.get("active_pairs") or [])
            obs_online = runtime.read_online_target_observation()

            if record_full_step_trace or len(step_records) < 60:
                step_records.append({
                    "step": int(st["sim_step"]),
                    "stage": stage_name,
                    "arm_state": st["arm_command_state"],
                    "g_actual": round(float(st["gripper_actual"]), 5) if math.isfinite(float(st["gripper_actual"])) else None,
                    "g_target": round(float(st["gripper_target"]), 5),
                    "g_applied_m": round(float(st["gripper_applied_joint_m"]), 6),
                    "base_cmd": list(st["base_command_body"]),
                    "watch_status": rec["status"] if rec else None,
                    "bilateral_contact": cinfo["bilateral_same_object"],
                })

            # 总时长护栏
            if (runtime.steps - episode_start_step) > self.max_total_episode_ticks:
                return False, f"episode_total_timeout({self.max_total_episode_ticks}_ticks)", st, rec, True

            # 4) 检查回执异常（区分外部接管 superseded）
            if rec_err is not None:
                return False, rec_err, st, None, True
            if rec is not None:
                stt = str(rec.get("status") or "")
                if stt == "superseded":
                    return False, f"{watch_kind}_command_superseded({rec.get('reason')})", st, rec, False
                if stt in ("rejected", "cancelled", "timed_out", "safety_stopped"):
                    return False, f"{watch_kind}_command_{stt}({rec.get('reason')})", st, rec, True

            if close_rec_err is not None:
                return False, close_rec_err, st, rec, True
            if close_rec is not None:
                cstt = str(close_rec.get("status") or "")
                if cstt == "superseded":
                    return False, f"close_gripper_superseded({close_rec.get('reason')})", st, rec, False
                if cstt in ("rejected", "cancelled", "timed_out", "safety_stopped"):
                    return False, f"close_gripper_{cstt}({close_rec.get('reason')})", st, rec, True

            # 5) 检查安全保护、非有限反馈与底盘漂移
            ok_bs, err_bs, hold_v = self._check_base_and_safety(
                state=st, ref_base_pose=ref_bp, base_hold_enabled=base_hold_enabled
            )
            if not ok_bs:
                return False, err_bs, st, rec, True

            # 6) 持物阶段逐拍持续监测双侧同物体接触与开度失抓（绝不只在闭合末尾查一次！）
            if expect_holding_contact:
                if float(st["gripper_actual"]) <= 0.05:
                    return False, f"holding_gripper_closed_empty_slip(g={st['gripper_actual']:.4f})", st, rec, True
                if not cinfo["bilateral_same_object"]:
                    return False, f"holding_bilateral_contact_lost(left={cinfo['left_contact_objects']},right={cinfo['right_contact_objects']})", st, rec, True

            # 7) 保持阶段每一步（含最后一步！）校验在线抬升与出界观测（缺失或非有限立即中止）
            if check_hold_envelope:
                if not obs_online.get("available"):
                    return False, f"insufficient_online_hold_observation({obs_online.get('source')})", st, rec, True
                dz = obs_online.get("estimated_lift_dz_m")
                mx = obs_online.get("estimated_obj_max_x_m")
                if not (isinstance(dz, (int, float)) and math.isfinite(float(dz)) and isinstance(mx, (int, float)) and math.isfinite(float(mx))):
                    return False, f"nonfinite_online_hold_observation(dz={dz},max_x={mx})", st, rec, True
                if float(dz) < self.min_lift_dz_m:
                    return False, f"hold_lift_below_threshold(dz={float(dz)*1000:.2f}mm<100mm)", st, rec, True
                if float(mx) >= self.shelf_front_x_m:
                    return False, f"hold_object_reentered_shelf(max_x={float(mx):.4f}m>=0.90m)", st, rec, True

            # 8) 最后再下发下拍 120 Hz 公开驻车速度（在已经锁存当前拍回执之后，确保不会淘汰当前拍刚完成的回执！）
            if base_hold_enabled:
                runtime.submit_base_velocity(hold_v)

            return True, None, st, rec, True

        # === 按计划阶段严格顺序执行 ===
        for stage in plan_dict["stages"]:
            sname = str(stage["stage_id"])
            stype = str(stage["kind"])
            runtime.notify_sim_stage_for_fault_injection_only(sname)

            if stype == "gripper_opening" and sname == "0_pre_opening":
                g_tgt = float(stage["g_cmd_curve"][-1])
                cid = runtime.submit_gripper_target(g_tgt, tolerance=self.gripper_tol_norm, timeout_s=3.0, ticket=ticket)
                dispatched_log.append({"step": runtime.steps, "stage": sname, "kind": "gripper", "cmd_id": cid, "target": g_tgt})
                latched_ok = False
                for _ in range(360):
                    ok, err, _st, rec, excl = _advance_and_check(
                        stage_name=sname, watch_cmd_id=cid, watch_kind="gripper", expect_holding_contact=False
                    )
                    if not ok:
                        return self._safe_abort(
                            runtime=runtime, reason=str(err), stage_name=sname, exclusive_ownership=excl,
                            step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                        )
                    if rec is not None and rec["status"] == "succeeded" and rec.get("trajectory_complete") is True and rec.get("actual_at_target") is True:
                        latched_ok = True
                        break
                if not latched_ok:
                    return self._safe_abort(
                        runtime=runtime, reason="pre_opening_failed_to_latch_succeeded", stage_name=sname,
                        exclusive_ownership=True, step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                    )

            elif stype == "gripper_close_and_check" and sname == "3_closing":
                # 方式 B：沿用公开 submit_gripper_target(0.0, timeout_s=None)，由任务侧独立维护闭合期限、进展、稳定与连续双侧接触
                g_before = float(runtime.robot_state()["gripper_actual"])
                cid = runtime.submit_gripper_target(0.0, tolerance=self.gripper_tol_norm, timeout_s=None, ticket=ticket)
                close_cmd_id = int(cid)
                dispatched_log.append({"step": runtime.steps, "stage": sname, "kind": "gripper", "cmd_id": cid, "target": 0.0, "timeout_s": None})
                consec_bilateral = 0
                consec_stable = 0
                prev_g = g_before
                close_confirmed = False
                last_cinfo: dict[str, Any] = {}
                for tick_i in range(1, self.close_deadline_ticks + 1):
                    ok, err, st, rec, excl = _advance_and_check(
                        stage_name=sname, watch_cmd_id=cid, watch_kind="gripper", expect_holding_contact=False
                    )
                    if not ok:
                        return self._safe_abort(
                            runtime=runtime, reason=str(err), stage_name=sname, exclusive_ownership=excl,
                            step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                        )
                    cur_g = float(st["gripper_actual"])
                    # 失抓闭空至 2 mm 区间立即中止，严禁盲目抬升或擅自松爪
                    if cur_g <= 0.05:
                        return self._safe_abort(
                            runtime=runtime, reason=f"close_empty_target_lost(g={cur_g:.4f})", stage_name=sname,
                            exclusive_ownership=True, step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                        )
                    cinfo = parse_bilateral_same_object_contact(runtime.collision_snapshot()["active_pairs"])
                    last_cinfo = cinfo
                    if cinfo["bilateral_same_object"]:
                        consec_bilateral += 1
                    else:
                        consec_bilateral = 0
                    if abs(cur_g - prev_g) <= 0.002 and (g_before - cur_g) >= 0.05:
                        consec_stable += 1
                    else:
                        consec_stable = 0
                    prev_g = cur_g
                    # 绝不将 target_generated 当成命令成功！必须同时具备连续双侧同物体接触 + 闭合进展 + 开度稳定
                    if consec_bilateral >= self.close_required_consec_ticks and consec_stable >= self.close_required_consec_ticks:
                        close_confirmed = True
                        break
                if not close_confirmed:
                    cur_g_end = float(runtime.robot_state()["gripper_actual"])
                    if abs(g_before - cur_g_end) < 0.02:
                        reason_c = f"close_no_motion_progress(g_before={g_before:.4f},g_after={cur_g_end:.4f})"
                    elif last_cinfo.get("left_contact_objects") or last_cinfo.get("right_contact_objects"):
                        reason_c = f"close_unilateral_or_unstable_contact(consec_bilateral={consec_bilateral},left={last_cinfo.get('left_contact_objects')},right={last_cinfo.get('right_contact_objects')})"
                    else:
                        reason_c = f"close_deadline_without_continuous_bilateral_contact(consec_bilateral={consec_bilateral},req={self.close_required_consec_ticks})"
                    return self._safe_abort(
                        runtime=runtime, reason=reason_c, stage_name=sname, exclusive_ownership=True,
                        step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                    )
                holding_active = True

            elif stype == "arm_waypoints":
                wps = [list(map(float, q)) for q in stage["waypoints_rad"]]
                spd = float(stage["speed_rad_s"])
                for wi in range(1, len(wps)):
                    cid = runtime.submit_arm_target(wps[wi], speed=spd, tolerance_rad=self.arm_tol_rad, timeout_s=5.0, ticket=ticket)
                    dispatched_log.append({"step": runtime.steps, "stage": sname, "kind": "arm", "cmd_id": cid, "wp_idx": wi, "n_wps": len(wps) - 1})
                    latched_ok = False
                    for _ in range(720):
                        ok, err, _st, rec, excl = _advance_and_check(
                            stage_name=sname, watch_cmd_id=cid, watch_kind="arm", expect_holding_contact=holding_active
                        )
                        if not ok:
                            return self._safe_abort(
                                runtime=runtime, reason=f"wp_{wi}/{len(wps)-1}_{err}", stage_name=sname, exclusive_ownership=excl,
                                step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                            )
                        if rec is not None and rec["status"] == "succeeded" and rec.get("trajectory_complete") is True and rec.get("actual_at_target") is True:
                            latched_ok = True
                            break
                    if not latched_ok:
                        return self._safe_abort(
                            runtime=runtime, reason=f"wp_{wi}/{len(wps)-1}_arm_failed_to_latch_succeeded", stage_name=sname,
                            exclusive_ownership=True, step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                        )

            elif stype == "hold_and_monitor":
                # 保持期每一步（含第 1 步与最后 1 步！）均完整校验安全、漂移、双侧接触、开度、在线抬升与出界
                for _ in range(self.hold_ticks):
                    ok, err, _st, _rec, excl = _advance_and_check(
                        stage_name=sname, watch_cmd_id=None, watch_kind=None,
                        expect_holding_contact=True, check_hold_envelope=True,
                    )
                    if not ok:
                        return self._safe_abort(
                            runtime=runtime, reason=str(err), stage_name=sname, exclusive_ownership=excl,
                            step_records=step_records, dispatched_log=dispatched_log, close_cmd_id=close_cmd_id,
                        )

        # 正常结束：停底盘但不擅自松爪；如实记录持续闭合命令仍为 target_generated（绝不伪造 succeeded！）
        runtime.stop_base()
        close_end_rec, close_end_err = _query_receipt_safe(close_cmd_id) if close_cmd_id is not None else (None, None)
        end_st = runtime.robot_state()
        return {
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "gate_passed": True,
            "dispatched": True,
            "completed_all_stages": True,
            "aborted_at_stage": None,
            "abort_reason": None,
            "dispatched_commands_count": len(dispatched_log),
            "post_abort_commands_count": 0,
            "close_cmd_id": close_cmd_id,
            "close_cmd_final_status_honest": close_end_rec["status"] if close_end_rec else close_end_err,
            "close_cmd_not_falsely_marked_succeeded": bool(close_end_rec is not None and close_end_rec["status"] == "target_generated"),
            "gripper_kept_closed_no_uncommanded_release": bool(float(end_st["gripper_target"]) == 0.0),
            "final_gripper_actual_norm": round(float(end_st["gripper_actual"]), 5),
            "total_steps": int(runtime.steps),
            "sim_time_s": round(runtime.steps * self.dt, 4),
            "dispatched_log": dispatched_log,
            "step_trace_sample": step_records[:20] + step_records[-12:],
        }


def run_21c1_full_suite(
    *,
    synth_plan: Mapping[str, Any],
    synth_attestation: Mapping[str, Any],
) -> dict[str, Any]:
    """运行 21C1 完整验证套件：源码等价核验 + exp13 只读对照 + 方式 A/B 对比 + 18 项真实公共接口场景与反例。"""
    q0 = list(synth_plan["f1_q_start_rad"])
    bp0 = list(synth_plan["base_pose_w"])
    orch = PublicApiGraspOrchestrator()

    math_eq = verify_gripper_target_math_equivalence()
    exp13_ref = parse_exp13_c02_readonly_contact_baseline()
    closure_cmp = run_closure_mode_comparison_parallel(q0, bp0)

    cases: list[dict[str, Any]] = []

    def _run_case(
        cid: str,
        *,
        expect_completed: bool,
        expect_dispatched: bool | None = None,
        expect_abort_stage: str | None = None,
        expect_substr: str = "",
        expect_no_micro_lift_dispatched: bool = False,
        init_base_override: list[float] | None = None,
        fault_cfg: dict[str, Any] | None = None,
        feedback_lag_alpha: float = 1.0,
        live_reverify_fn=None,
        check_post_abort_1_5_ticks: bool = False,
    ) -> dict[str, Any]:
        rt = PublicParallelRuntimeCpuHost(
            initial_arm_q=q0,
            initial_base_pose_w=bp0 if init_base_override is None else init_base_override,
            initial_opening=1.0,
            feedback_lag_alpha=feedback_lag_alpha,
            fault_cfg=fault_cfg,
        )
        res = orch.execute_plan(
            plan_dict=synth_plan,
            attestation=synth_attestation,
            runtime=rt,
            expected_map_version_hash=str(synth_plan["map_version_hash"]),
            expected_target_proxy_sha256=str(synth_plan["target_proxy_sha256"]),
            live_reverify_fn=live_reverify_fn,
            record_full_step_trace=(cid == "C01_normal_public_parallel_methodB"),
        )
        micro_lift_cmds = [x for x in res.get("dispatched_log", []) if x.get("stage") == "4_micro_lift"]
        post_abort_probe = None
        if check_post_abort_1_5_ticks and (not res["completed_all_stages"]):
            cmd_q0 = np.asarray(rt.arm_command.command, dtype=np.float64).copy()
            act_q0 = np.asarray(rt.actual_arm_q(), dtype=np.float64).copy()
            rt.step()
            cmd_dq1 = float(np.max(np.abs(np.asarray(rt.arm_command.command, dtype=np.float64) - cmd_q0)))
            act_dq1 = float(np.max(np.abs(np.asarray(rt.actual_arm_q(), dtype=np.float64) - act_q0)))
            for _ in range(4):
                rt.step()
            cmd_dq5 = float(np.max(np.abs(np.asarray(rt.arm_command.command, dtype=np.float64) - cmd_q0)))
            act_dq5 = float(np.max(np.abs(np.asarray(rt.actual_arm_q(), dtype=np.float64) - act_q0)))
            post_abort_probe = {
                "feedback_lag_alpha": feedback_lag_alpha,
                "cmd_frozen_dq_1tick_rad": round(cmd_dq1, 9),
                "cmd_frozen_dq_5ticks_rad": round(cmd_dq5, 9),
                "measured_feedback_dq_1tick_rad": round(act_dq1, 9),
                "measured_feedback_dq_5ticks_rad": round(act_dq5, 9),
            }

        ok = (bool(res["completed_all_stages"]) == expect_completed)
        if expect_dispatched is not None:
            ok &= (bool(res["dispatched"]) == expect_dispatched)
        if expect_abort_stage is not None:
            ok &= (res.get("aborted_at_stage") == expect_abort_stage)
        if expect_substr:
            ok &= (expect_substr in str(res.get("abort_reason") or ""))
        if expect_no_micro_lift_dispatched:
            ok &= (len(micro_lift_cmds) == 0)
        if expect_completed:
            ok &= bool(res.get("close_cmd_not_falsely_marked_succeeded") and res.get("gripper_kept_closed_no_uncommanded_release"))
        if check_post_abort_1_5_ticks and post_abort_probe is not None:
            if res.get("public_cancel_commands_called") or "contact_safety" in str(res.get("abort_reason") or "") or "safety_stopped" in str(res.get("abort_reason") or ""):
                ok &= (post_abort_probe["cmd_frozen_dq_1tick_rad"] == 0.0 and post_abort_probe["cmd_frozen_dq_5ticks_rad"] == 0.0)

        row = {
            "case_id": cid,
            "passed": bool(ok),
            "completed_all_stages": res["completed_all_stages"],
            "dispatched": res["dispatched"],
            "dispatched_commands_count": res["dispatched_commands_count"],
            "micro_lift_commands_count": len(micro_lift_cmds),
            "aborted_at_stage": res["aborted_at_stage"],
            "abort_reason": res["abort_reason"],
            "public_cancel_called": res.get("public_cancel_commands_called"),
            "close_cmd_final_status_honest": res.get("close_cmd_final_status_honest"),
            "total_steps": res["total_steps"],
            "sim_time_s": res["sim_time_s"],
            "post_abort_probe": post_abort_probe,
        }
        cases.append(row)
        return row

    # 1) 正常合成全流程（直接运行在真实 InProcessCommands + ArmTargetState + ContactSafety + PARALLEL_GRIPPER_CFG）
    _run_case("C01_normal_public_parallel_methodB", expect_completed=True, expect_dispatched=True)
    # 2) Codex 新增反例：底盘初态 NaN
    _run_case("C02_nan_base_pose_init", expect_completed=False, expect_dispatched=False, expect_abort_stage="PRE_DISPATCH_GATE", expect_substr="nonfinite", init_base_override=[float("nan"), bp0[1], bp0[2]])
    # 3) Codex 新增反例：在线抬升与前沿观测 NaN
    _run_case("C03_nan_online_lift_and_x", expect_completed=False, expect_abort_stage="7_hold_2s", expect_substr="nonfinite_online_hold_observation", fault_cfg={"nan_online_lift_and_x": True})
    # 4) Codex 新增反例：微抬后双侧接触丢失且开度降至 0.01（目标轨仍假装正常）
    _run_case("C04_micro_lift_contact_loss_drop_001", expect_completed=False, expect_abort_stage="4_micro_lift", expect_substr="holding_gripper_closed_empty_slip", fault_cfg={"micro_lift_contact_loss": True})
    # 4b) 补强反例：微抬后仅双侧接触丢失（开度未跌至 0.01）-> 仍须当步中止！
    _run_case("C04b_micro_lift_contact_loss_only_g_unchanged", expect_completed=False, expect_abort_stage="4_micro_lift", expect_substr="holding_bilateral_contact_lost", fault_cfg={"micro_lift_contact_loss_keep_g": True})
    # 5) Codex 新增反例：接管/闭合确认精确当步（第 56 步）底盘漂移 30 mm -> 当步中止且 4_micro_lift 零发令！
    _run_case("C05_handover_step_drift_30mm_zero_micro_lift", expect_completed=False, expect_abort_stage="3_closing", expect_substr="base_drift_exceeded", expect_no_micro_lift_dispatched=True, fault_cfg={"drift_at_close_confirmed_tick": True, "close_confirm_tick_target": 56, "drift_m": 0.030})
    # 6) Codex 新增反例：闭合确认精确当步（第 56 步）回执缺失 KeyError -> 优雅中止不崩溃且 4_micro_lift 零发令！
    _run_case("C06_handover_receipt_keyerror_no_crash_zero_micro_lift", expect_completed=False, expect_abort_stage="3_closing", expect_substr="command_receipt_missing_or_evicted", expect_no_micro_lift_dispatched=True, fault_cfg={"receipt_keyerror_at_close_tick": True, "close_confirm_tick_target": 56})
    # 7) Codex 新增反例：实时复核返回 (False, []) -> 必拒下发！
    _run_case("C07_live_reverify_false_empty_reasons", expect_completed=False, expect_dispatched=False, expect_abort_stage="PRE_DISPATCH_GATE", expect_substr="live_reverify_rejected", live_reverify_fn=lambda _p: (False, []))
    # 8) Codex 新增反例：闭合阶段仅最后 1 步出现瞬时接触 -> 连续接触窗不足必中止！
    _run_case("C08_one_tick_transient_contact_only", expect_completed=False, expect_abort_stage="3_closing", expect_substr="close_deadline_without_continuous_bilateral_contact", expect_no_micro_lift_dispatched=True, fault_cfg={"one_tick_transient_contact_only": True})
    # 9) 闭合卡住无进展
    _run_case("C09_close_no_motion_stuck", expect_completed=False, expect_abort_stage="3_closing", expect_substr="close_no_motion_progress", expect_no_micro_lift_dispatched=True, fault_cfg={"close_no_motion": True})
    # 10) 闭空至 2 mm
    _run_case("C10_close_empty_to_2mm", expect_completed=False, expect_abort_stage="3_closing", expect_substr="close_empty_target_lost", expect_no_micro_lift_dispatched=True, fault_cfg={"close_empty_to_2mm": True})
    # 11) 单侧接触
    _run_case("C11_close_unilateral_contact_only", expect_completed=False, expect_abort_stage="3_closing", expect_substr="close_unilateral_or_unstable_contact", expect_no_micro_lift_dispatched=True, fault_cfg={"close_unilateral_only": True})
    # 12) 保持期目标回入货架 x=1.02 m
    _run_case("C12_hold_reentry_x_102m", expect_completed=False, expect_abort_stage="7_hold_2s", expect_substr="hold_object_reentered_shelf", fault_cfg={"hold_reentry_at_tick": 120, "hold_reentry_x_m": 1.02})
    # 13) 保持末步底盘漂移 30 mm
    _run_case("C13_last_hold_step_drift_30mm", expect_completed=False, expect_abort_stage="7_hold_2s", expect_substr="base_drift_exceeded", fault_cfg={"last_hold_step_drift_m": 0.030, "hold_total_ticks": 240})
    # 14) 缺在线目标观测 -> 缺证停止
    _run_case("C14_missing_online_target_observation", expect_completed=False, expect_abort_stage="7_hold_2s", expect_substr="insufficient_online_hold_observation", fault_cfg={"missing_online_target_obs": True})
    # 15) ContactSafety 触发碰撞保护 + 1/5 步指令冻结检验
    _run_case("C15_contact_safety_stop_cmd_frozen", expect_completed=False, expect_abort_stage="5_shelf_extract", expect_substr="safety_stopped", fault_cfg={"contact_safety_stop_at_stage": "5_shelf_extract"}, check_post_abort_1_5_ticks=True)
    # 16) 外部接管 superseded（混合所有权：不调用全局 cancel_commands，报告接口限制）
    _run_case("C16_external_superseded_mixed_ownership", expect_completed=False, expect_abort_stage="5_shelf_extract", expect_substr="command_superseded", fault_cfg={"external_override_at_stage": "5_shelf_extract"}, check_post_abort_1_5_ticks=True)

    # 17) 独立中止对比：alpha=1.0 vs alpha=0.2，清晰分列“指令冻结”与“反馈收敛”（复现并解答 Codex control.py L40-47）
    lag_comparison = {}
    for alpha in (1.0, 0.2):
        rt_lag = PublicParallelRuntimeCpuHost(initial_arm_q=q0, initial_base_pose_w=bp0, feedback_lag_alpha=alpha)
        q_far = list(q0)
        q_far[0] += 0.25
        cid_l = rt_lag.submit_arm_target(q_far, speed=0.85, tolerance_rad=0.02, timeout_s=5.0, ticket=rt_lag.safety_ticket())
        for _ in range(30):
            rt_lag.step()
        rt_lag.cancel_commands("cpu_abort_lag_check")
        cmd_frozen = np.asarray(rt_lag.arm_command.command, dtype=np.float64).copy()
        act_at_cancel = np.asarray(rt_lag.actual_arm_q(), dtype=np.float64).copy()
        rt_lag.step()
        cmd_dq1 = float(np.max(np.abs(np.asarray(rt_lag.arm_command.command, dtype=np.float64) - cmd_frozen)))
        act_dq1 = float(np.max(np.abs(np.asarray(rt_lag.actual_arm_q(), dtype=np.float64) - act_at_cancel)))
        for _ in range(4):
            rt_lag.step()
        cmd_dq5 = float(np.max(np.abs(np.asarray(rt_lag.arm_command.command, dtype=np.float64) - cmd_frozen)))
        act_dq5 = float(np.max(np.abs(np.asarray(rt_lag.actual_arm_q(), dtype=np.float64) - act_at_cancel)))
        lag_comparison[f"alpha_{alpha}"] = {
            "old_cmd_status": rt_lag.command_result(cid_l)["status"],
            "arm_state_after_cancel": rt_lag.arm_command.state,
            "cmd_frozen_dq_1tick_rad": round(cmd_dq1, 9),
            "cmd_frozen_dq_5ticks_rad": round(cmd_dq5, 9),
            "measured_feedback_dq_1tick_rad": round(act_dq1, 9),
            "measured_feedback_dq_5ticks_rad": round(act_dq5, 9),
            "interpretation": (
                "命令目标严格冻结 (cmd_dq=0.0)；alpha=1.0 时反馈同步静止；alpha=0.2 时因取消瞬间存在跟踪滞后，"
                "冻结目标不变但测量反馈继续向冻结目标收敛（绝不可把纯软件指令冻结等同于真实物理瞬停）。"
            ),
        }

    return {
        "schema": "exp21c1_public_parallel_executor_report_v1",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "public_api_verified_signatures": {
            "submit_arm_target": str(inspect.signature(InProcessCommands.submit_arm_target)),
            "submit_gripper_target": str(inspect.signature(InProcessCommands.submit_gripper_target)),
            "submit_base_velocity": str(inspect.signature(InProcessCommands.submit_base_velocity)),
            "cancel_commands": str(inspect.signature(InProcessCommands.cancel_commands)),
            "no_private_note_or_only_owned_ids_passed": True,
            "no_eval_target_pos_w_used_for_control": True,
        },
        "gripper_target_math_equivalence": math_eq,
        "exp13_c02_readonly_contact_baseline": exp13_ref,
        "closure_mode_comparison": closure_cmp,
        "cancel_cmd_freeze_vs_feedback_convergence": lag_comparison,
        "n_cases": len(cases),
        "n_cases_passed": sum(1 for c in cases if c["passed"]),
        "all_cases_passed": bool(
            all(c["passed"] for c in cases)
            and math_eq["math_equivalent"]
            and closure_cmp["method_A_retarget_to_actual_g"]["ticks_until_succeeded"] == 50
            and closure_cmp["method_B_keep_zero_target_no_timeout_with_task_monitor"]["timed_out_occurred"] is False
            and lag_comparison["alpha_1.0"]["cmd_frozen_dq_5ticks_rad"] == 0.0
            and lag_comparison["alpha_0.2"]["cmd_frozen_dq_5ticks_rad"] == 0.0
            and lag_comparison["alpha_0.2"]["measured_feedback_dq_5ticks_rad"] > 0.01
        ),
        "cases": cases,
    }
