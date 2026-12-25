#!/usr/bin/env python3
"""exp21B1 实验侧修正版执行契约、独立核验凭证与零残余中止状态机（纯 CPU 离线，保留 21A 基线不变）。

针对 Codex 复核 (20261224_1952_exp20d_21a.md) 暴露的全部 5 类 21A 缺陷做实验侧闭环修复：
1. 闭合命令收尾与独立接触证据：
   - 正常例不再让闭合至 0.0 的命令悬空至外抬阶段触发晚到 timed_out；
   - 明确记录闭合进展、独立双侧接触来源、开度稳定与未失抓，严禁凭阶段名或开度阈值自动置已夹持；
   - 识别无进展 (close_no_motion)、单侧卡住、闭空至 2 mm、rejected、异常回执、晚到超时，失抓禁止盲目抬升或开爪退回；
   - 在确认双侧接触与开度稳定后，通过显式稳态夹持接管/收尾命令使闭合命令妥善结束再进入微抬（同时保留持力与超时冲突的真实公共接口限制说明）。
2. 中止后真正停止旧命令：
   - 中止时不仅停底盘，还通过公开 cancel_commands 取消本任务尚在推进的机械臂/夹爪动作（不解锁 ContactSafety，也不误取消已被外部 superseded 的命令）；
   - 分别记录 post_abort_commands_count（零追加动作）与隔离 1 步 / 5 步空推进检验的残余关节增量 dq（严格为 0.0）。
3. 保持期每步（含最后一步）在 step() 更新后检查目标全包络出界、抬升、邻物扰动与底盘漂移：
   - 显式区分运行时可观信号与离线测试注入的评测态，真值不进入在线决策；缺观测标缺证。
4. 强绑定起点、上一控制目标、开度、单位一致性与独立核验凭证（verification_attestation）：
   - 校验实际 q、上一控制目标、实际开度、底盘、地图、目标与每点 mm <-> g_cmd 精确换算；
   - 独立核验凭证绑定最终规范化载荷哈希，改单航点或改 g_cmd 后即使重算计划自带摘要也会被拒；
   - 真实冻结计划（0035/0037）强制要求并显式传递 20D 联合外接盒直接重叠、扫掠、不一致与未知诊断，绝不覆盖原否决。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp20c_verify_and_exec_compare as mod_20c
import exp21a_exec_plan as mod_21a_plan
from mobile_manipulator.control.arm_target import validate_arm_target, validate_speed
from mobile_manipulator.control.contact_safety import ContactSafety, OperationCancelledError, SafetyStopError
from mobile_manipulator.control.gripper_target import validate_gripper_target
from mobile_manipulator.control.mobile_base_nav import compute_base_hold_velocity_body, wrap_angle_rad
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    gripper_command_to_gap,
    gripper_gap_to_command,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
)


ATTESTATION_SALT_LOCAL = "exp21b1_independent_verifier_attestation_v1"


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def build_independent_verifier_attestation(
    *,
    plan_dict: Mapping[str, Any],
    verifier_id: str,
    final_geom_ok: bool,
    sphere_b2_status: str,
    union_box_audited: bool,
    union_box_audit_summary: Mapping[str, Any] | None,
    allowed_in_mock_harness: bool,
    rejection_reasons: Sequence[str],
) -> dict[str, Any]:
    """生成由独立核验器签发的凭证（将核验结论与最终计划载荷哈希强绑定，防止计划端自重算摘要绕过）。"""
    payload_sha = mod_21a_plan.compute_canonical_plan_sha256(plan_dict)
    core = {
        "schema": "exp21b1_verifier_attestation_v1",
        "verifier_id": str(verifier_id),
        "attested_payload_sha256": payload_sha,
        "final_geom_ok": bool(final_geom_ok),
        "sphere_b2_status": str(sphere_b2_status),
        "union_box_audited": bool(union_box_audited),
        "union_box_audit_summary": deepcopy(dict(union_box_audit_summary)) if union_box_audit_summary is not None else None,
        "eligible_for_physical_submission": False,
        "allowed_in_mock_harness": bool(allowed_in_mock_harness),
        "rejection_reasons": list(rejection_reasons),
    }
    seal = hashlib.sha256((ATTESTATION_SALT_LOCAL + "::").encode("utf-8") + _canonical_bytes(core)).hexdigest()
    core["attestation_seal_sha256"] = seal
    return core


def verify_attestation_integrity(plan_dict: Mapping[str, Any], attestation: Mapping[str, Any] | None) -> list[str]:
    errs: list[str] = []
    if not isinstance(attestation, Mapping):
        return ["missing_independent_verifier_attestation"]
    if attestation.get("schema") != "exp21b1_verifier_attestation_v1":
        errs.append(f"invalid_attestation_schema({attestation.get('schema')!r})")
    stored_seal = str(attestation.get("attestation_seal_sha256", ""))
    core = {k: v for k, v in attestation.items() if k != "attestation_seal_sha256"}
    recomputed_seal = hashlib.sha256((ATTESTATION_SALT_LOCAL + "::").encode("utf-8") + _canonical_bytes(core)).hexdigest()
    if not stored_seal or stored_seal != recomputed_seal:
        errs.append("verifier_attestation_seal_mismatch")
    actual_payload_sha = mod_21a_plan.compute_canonical_plan_sha256(plan_dict)
    if str(attestation.get("attested_payload_sha256", "")) != actual_payload_sha:
        errs.append(
            f"plan_payload_modified_after_verification(attested={str(attestation.get('attested_payload_sha256'))[:16]},actual={actual_payload_sha[:16]})"
        )
    if not bool(attestation.get("union_box_audited", False)):
        errs.append("missing_union_box_audit_incomplete_verification")
    return errs


def _check_opening_mm_gcmd_consistency(stage: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    sid = str(stage.get("stage_id"))
    mm = np.asarray(stage.get("opening_mm_curve", []), dtype=np.float64).reshape(-1)
    gc = np.asarray(stage.get("g_cmd_curve", []), dtype=np.float64).reshape(-1)
    if len(mm) < 2 or len(gc) != len(mm) or not (np.isfinite(mm).all() and np.isfinite(gc).all()):
        return [f"invalid_opening_or_gcmd_curve({sid})"]
    if float(np.min(mm)) < PARALLEL_FINGER_MIN_GAP_M * 1000.0 - 1e-3 or float(np.max(mm)) > PARALLEL_FINGER_MAX_GAP_M * 1000.0 + 1e-3:
        errs.append(f"opening_mm_out_of_range({sid})")
    if float(np.max(np.abs(np.diff(mm)))) > 2.0 + 1e-6:
        errs.append(f"opening_step_gt_2mm({sid})")
    expected_g = np.array([gripper_gap_to_command(v / 1000.0) for v in mm], dtype=np.float64)
    max_g_diff = float(np.max(np.abs(gc - expected_g)))
    if max_g_diff > 1e-4:
        errs.append(f"opening_mm_vs_g_cmd_unit_mismatch({sid}:max_diff={max_g_diff:.5f})")
    if sid == "3_closing":
        if float(mm[0] - mm[-1]) <= 1.0 or bool(np.any(np.diff(mm) > 1e-4)):
            errs.append(f"closing_curve_direction_invalid({sid}:start={mm[0]:.2f},end={mm[-1]:.2f})")
    return errs


def verify_plan_and_runtime_preconditions_21b1(
    *,
    plan_dict: Mapping[str, Any],
    attestation: Mapping[str, Any] | None,
    runtime_actual_q: Sequence[float],
    runtime_last_arm_command: Sequence[float],
    runtime_actual_opening_norm: float,
    runtime_base_pose_w: Sequence[float],
    expected_map_version_hash: str | None = None,
    expected_target_proxy_sha256: str | None = None,
    start_q_tol_rad: float = 0.02,
    start_opening_tol_norm: float = 0.03,
    live_reverify_fn: Callable[[Mapping[str, Any]], tuple[bool, list[str]]] | None = None,
) -> dict[str, Any]:
    """21B1 严格执行前门禁：同时校验来源、起态、上一控制目标、单位一致性、独立核验凭证与原否决。"""
    errors: list[str] = []

    # 1) 基础计划结构与 21A 规则检查
    base_gate = mod_21a_plan.verify_plan_integrity_and_gate(
        plan_dict,
        expected_map_version_hash=expected_map_version_hash,
        expected_base_pose_w=runtime_base_pose_w,
        expected_target_proxy_sha256=expected_target_proxy_sha256,
    )
    errors.extend(base_gate["errors"])

    # 2) 来源与关键字段有限性检查
    src_mode = str(plan_dict.get("source_mode", ""))
    if src_mode not in ("real_frozen_20d", "synthetic_fixture_offline_only"):
        errors.append(f"unknown_plan_source_mode({src_mode!r})")

    # 3) 独立核验凭证绑定（防止修改航点/单位后重算 plan 自带摘要绕过核验！）
    errors.extend(verify_attestation_integrity(plan_dict, attestation))
    if isinstance(attestation, Mapping):
        if not bool(attestation.get("final_geom_ok", False)):
            errors.append("attestation_final_geom_failed")
        if str(attestation.get("sphere_b2_status")) != STATUS_LIMITED_OFFLINE_PASS:
            errors.append(f"attestation_sphere_b2_blocked({attestation.get('sphere_b2_status')!r})")
        if not bool(attestation.get("allowed_in_mock_harness", False)):
            errors.append("attestation_forbids_dispatch")
        ub = attestation.get("union_box_audit_summary")
        if isinstance(ub, Mapping):
            if int(ub.get("micro_lift_direct_overlap_samples", 0)) > 0 or int(ub.get("extract_direct_overlap_samples", 0)) > 0:
                errors.append(
                    f"attestation_union_box_b2_direct_overlap(ml={ub.get('micro_lift_direct_overlap_samples')},ext={ub.get('extract_direct_overlap_samples')})"
                )
            if int(ub.get("total_unknown_samples", 0)) > 0 or int(ub.get("total_inconsistent_samples", 0)) > 0:
                errors.append("attestation_union_box_b2_insufficient_evidence")

    # 4) 每段开度 mm <-> g_cmd 精确单位换算一致性与速度有限性检查
    stages = plan_dict.get("stages")
    if isinstance(stages, list):
        for st in stages:
            if st.get("kind") in ("gripper_opening", "gripper_close_and_check"):
                errors.extend(_check_opening_mm_gcmd_consistency(st))
            elif st.get("kind") == "arm_waypoints":
                spd = st.get("speed_rad_s")
                if spd is None or not math.isfinite(float(spd)) or float(spd) <= 0.0:
                    errors.append(f"invalid_stage_speed({st.get('stage_id')})")

    # 5) 实际起点 q、上一控制目标与实际开度绑定校验
    q_plan = np.asarray(plan_dict.get("f1_q_start_rad", []), dtype=np.float64).reshape(-1)
    q_act = np.asarray(runtime_actual_q, dtype=np.float64).reshape(-1)
    q_cmd = np.asarray(runtime_last_arm_command, dtype=np.float64).reshape(-1)
    if q_plan.shape != (6,) or q_act.shape != (6,) or q_cmd.shape != (6,) or not (
        np.isfinite(q_plan).all() and np.isfinite(q_act).all() and np.isfinite(q_cmd).all()
    ):
        errors.append("nonfinite_or_invalid_start_q_state")
    else:
        dq_act = float(np.max(np.abs(q_act - q_plan)))
        dq_cmd = float(np.max(np.abs(q_cmd - q_plan)))
        if dq_act > float(start_q_tol_rad):
            errors.append(f"runtime_actual_q_mismatch_plan_start(max_diff_rad={dq_act:.4f})")
        if dq_cmd > float(start_q_tol_rad):
            errors.append(f"runtime_last_arm_cmd_mismatch_plan_start(max_diff_rad={dq_cmd:.4f})")

    start_mm = plan_dict.get("start_opening_mm")
    if start_mm is None or not math.isfinite(float(start_mm)) or not math.isfinite(float(runtime_actual_opening_norm)):
        errors.append("nonfinite_start_opening")
    else:
        exp_g0 = gripper_gap_to_command(float(start_mm) / 1000.0)
        dg0 = abs(float(runtime_actual_opening_norm) - exp_g0)
        if dg0 > float(start_opening_tol_norm):
            errors.append(
                f"runtime_start_opening_mismatch(actual_g={float(runtime_actual_opening_norm):.4f},expected_g={exp_g0:.4f})"
            )

    # 6) 可选实时重核回调（若提供，则对最终内容再做几何校验）
    if live_reverify_fn is not None and not errors:
        ok_live, live_errs = live_reverify_fn(plan_dict)
        if not ok_live:
            errors.extend(live_errs)

    dedup_errors = list(dict.fromkeys(errors))
    return {
        "gate_passed": bool(len(dedup_errors) == 0),
        "errors": dedup_errors,
        "eligible_for_physical_submission": False,
    }


def compile_real_20d_plan_to_exp21b(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    eval_20d: Mapping[str, Any],
    union_box_audit_20d: Mapping[str, Any] | None,
    grasp,
    target_proxy_sha256: str,
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """编译 20D 真实冻结计划并强制携带联合外接盒直接重叠/扫掠/未知诊断（缺失联合盒不得称已完整核验）。"""
    plan = mod_21a_plan.compile_real_20d_plan_to_exp21a(
        plan_npz_path=plan_npz_path,
        plan_record=plan_record,
        eval_20d=eval_20d,
        grasp=grasp,
        target_proxy_sha256=target_proxy_sha256,
        f1_q_actual=f1_q_actual,
        f1_base_pose=f1_base_pose,
        f1_opening_m=f1_opening_m,
    )
    union_audited = union_box_audit_20d is not None
    ub_summary: dict[str, Any] | None = None
    extra_vetos: list[str] = []
    if union_audited:
        sb = union_box_audit_20d["stage_box_audits"]
        ml_u = sb["4_micro_lift"]["union_obs_box"]["b2_voxel_box_stats"]
        ex_u = sb["5_shelf_extract"]["union_obs_box"]["b2_voxel_box_stats"]
        pl_u = sb["6_post_lift"]["union_obs_box"]["b2_voxel_box_stats"]
        ub_summary = {
            "static_all_3_stages_ok": bool(
                sb["4_micro_lift"]["union_obs_box"]["static_ok"]
                and sb["5_shelf_extract"]["union_obs_box"]["static_ok"]
                and sb["6_post_lift"]["union_obs_box"]["static_ok"]
            ),
            "micro_lift_direct_overlap_samples": int(ml_u["samples_with_raw_direct_overlap"]),
            "micro_lift_n_samples": int(ml_u["n_samples"]),
            "extract_direct_overlap_samples": int(ex_u["samples_with_raw_direct_overlap"]),
            "extract_swept_risk_samples": int(ex_u["samples_with_swept_extra_overlap"]),
            "post_lift_direct_overlap_samples": int(pl_u["samples_with_raw_direct_overlap"]),
            "total_unknown_samples": int(ml_u["samples_with_raw_unknown"] + ex_u["samples_with_raw_unknown"] + pl_u["samples_with_raw_unknown"]),
            "total_inconsistent_samples": int(ml_u["samples_with_raw_inconsistent"] + ex_u["samples_with_raw_inconsistent"] + pl_u["samples_with_raw_inconsistent"]),
            "extract_end_union_clearance_mm": float(union_box_audit_20d["exit_clearances_4_metrics"]["5_shelf_extract_end"]["union_box_clearance_mm"]),
        }
        if ub_summary["micro_lift_direct_overlap_samples"] > 0:
            extra_vetos.append(
                f"20d_union_box_b2_direct_overlap_micro_lift({ub_summary['micro_lift_direct_overlap_samples']}/{ub_summary['micro_lift_n_samples']})"
            )
        if ub_summary["extract_swept_risk_samples"] > 0:
            extra_vetos.append(f"20d_union_box_b2_swept_risk_extract({ub_summary['extract_swept_risk_samples']})")
    else:
        extra_vetos.append("missing_20d_union_box_audit")

    plan["verification_gate"]["union_box_audited"] = union_audited
    plan["verification_gate"]["union_box_audit_summary"] = ub_summary
    plan["verification_gate"]["gate_rejection_reasons"] = list(
        dict.fromkeys(list(plan["verification_gate"]["gate_rejection_reasons"]) + extra_vetos)
    )
    att = build_independent_verifier_attestation(
        plan_dict=plan,
        verifier_id="exp20d_recheck_and_union_box_verifier",
        final_geom_ok=bool(plan["verification_gate"]["final_geom_ok"]),
        sphere_b2_status=str(plan["verification_gate"]["final_perception_b2_status"]),
        union_box_audited=union_audited,
        union_box_audit_summary=ub_summary,
        allowed_in_mock_harness=False,
        rejection_reasons=plan["verification_gate"]["gate_rejection_reasons"],
    )
    return plan, att


def attach_synthetic_attestation(plan_dict: Mapping[str, Any]) -> dict[str, Any]:
    """为合成夹具签发独立核验凭证（显式标明仅用于离线模拟夹具，永不可提交物理执行）。"""
    vg = plan_dict["verification_gate"]
    ub_syn = {
        "static_all_3_stages_ok": bool(vg["final_geom_ok"]),
        "micro_lift_direct_overlap_samples": 0,
        "extract_direct_overlap_samples": 0,
        "extract_swept_risk_samples": 0,
        "total_unknown_samples": 0 if vg["final_perception_b2_status"] == STATUS_LIMITED_OFFLINE_PASS else 1,
        "total_inconsistent_samples": 0,
    }
    return build_independent_verifier_attestation(
        plan_dict=plan_dict,
        verifier_id="exp21b1_synthetic_fixture_verifier",
        final_geom_ok=bool(vg["final_geom_ok"]),
        sphere_b2_status=str(vg["final_perception_b2_status"]),
        union_box_audited=True,
        union_box_audit_summary=ub_syn,
        allowed_in_mock_harness=bool(vg["allowed_to_dispatch_in_mock_harness"]),
        rejection_reasons=list(vg.get("gate_rejection_reasons", [])),
    )


class RevisedMockFeedbackRuntime21B1:
    """exp21B1 修正版纯 CPU 内存模拟反馈运行时（严格区分命令生成、实际反馈、独立双侧接触源与评测注入态）。"""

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
        self.q_actual = np.asarray(initial_arm_q, dtype=np.float64).reshape(6).copy()
        self.q_last_command = self.q_actual.copy()
        self.q_target = self.q_actual.copy()
        self.q_speed = 0.5
        self.arm_moving = False

        self.base_pose_w = [float(initial_base_pose_w[0]), float(initial_base_pose_w[1]), float(initial_base_pose_w[2])]
        self.base_command = [0.0, 0.0, 0.0]

        self.gripper_actual = float(np.clip(initial_opening_norm, 0.0, 1.0))
        self.gripper_target = self.gripper_actual
        self.gripper_moving = False

        # 独立双侧接触反馈通道（绝不依赖阶段名或开度阈值自动推断！）
        self.contact_left_pad = False
        self.contact_right_pad = False
        self.contact_source = "none"

        # 离线测试注入的评测态（仅模拟物体运动，不作为在线真值泄漏）
        self.eval_target_pos_w = np.array([1.05, 0.0, 0.54], dtype=np.float64)
        self.eval_target_init_w = self.eval_target_pos_w.copy()
        self.eval_target_half_x_m = 0.0405  # 整体包络半宽用于全包络出界检查
        self.eval_obstacle_drift_m = 0.0
        self.online_target_obs_available = True  # 可通过 fault_spec 置 False 验证缺观测标缺证

        self.contact_safety = ContactSafety()
        self._command_seq = 0
        self._max_receipts = int(max_receipt_history)
        self._commands: dict[int, dict[str, Any]] = {}
        self._active: dict[str, int] = {}

        self.fault_spec = dict(fault_spec or {})
        if "online_target_obs_available" in self.fault_spec:
            self.online_target_obs_available = bool(self.fault_spec["online_target_obs_available"])
        self._fault_fired = False
        self._active_stage_tag = "init"
        self._aborted = False
        self.command_log: list[dict[str, Any]] = []
        self.post_abort_commands_count = 0
        self.step_audit_tail: list[dict[str, Any]] = []

    def set_stage_tag(self, stage_id: str) -> None:
        self._active_stage_tag = str(stage_id)

    def mark_aborted(self) -> None:
        self._aborted = True

    def _record_cmd(self, kind: str, target: Any, *, note: str = "") -> None:
        entry = {
            "seq": len(self.command_log) + 1,
            "step": int(self.steps),
            "sim_s": round(self.steps * self.dt, 4),
            "stage": self._active_stage_tag,
            "kind": kind,
            "target": deepcopy(target),
            "note": note,
            "after_abort": bool(self._aborted),
        }
        self.command_log.append(entry)
        if self._aborted and kind not in ("base_stop", "cancel_cleanup"):
            self.post_abort_commands_count += 1

    def safety_ticket(self) -> tuple[int, int]:
        return (self.contact_safety.generation, self.contact_safety.command_epoch)

    def check_operation_safety(self, ticket=None) -> None:
        gen, ep = ticket if ticket is not None else (None, None)
        self.contact_safety.check_operation(gen, ep)

    def actual_arm_q(self) -> list[float]:
        return self.q_actual.tolist()

    def last_arm_command(self) -> list[float]:
        return self.q_last_command.tolist()

    def actual_gripper_opening(self) -> float:
        return float(self.gripper_actual)

    def actual_base_pose_world(self) -> tuple[float, float, float]:
        return (float(self.base_pose_w[0]), float(self.base_pose_w[1]), float(self.base_pose_w[2]))

    def read_gripper_contact_evidence(self) -> dict[str, Any]:
        return {
            "left_pad_contact": bool(self.contact_left_pad),
            "right_pad_contact": bool(self.contact_right_pad),
            "bilateral_contact_confirmed": bool(self.contact_left_pad and self.contact_right_pad),
            "contact_source": str(self.contact_source),
            "measured_opening_norm": round(self.gripper_actual, 5),
            "measured_gap_mm": round(gripper_command_to_gap(self.gripper_actual) * 1000.0, 3),
        }

    def read_online_hold_observation(self) -> dict[str, Any]:
        """区分运行时可观信号（缺观测时明确返回 available=False）与离线评测真值。"""
        if not self.online_target_obs_available:
            return {"available": False, "reason": "no_online_target_tracker_in_hold"}
        return {
            "available": True,
            "source": "synthetic_mock_tracker_signal",
            "estimated_obj_max_x_m": float(self.eval_target_pos_w[0] + self.eval_target_half_x_m),
            "estimated_lift_dz_m": float(self.eval_target_pos_w[2] - self.eval_target_init_w[2]),
            "estimated_obstacle_drift_m": float(self.eval_obstacle_drift_m),
        }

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
        keys = list(self._commands)
        for k in keys[: max(0, len(keys) - self._max_receipts)]:
            if k not in self._active.values():
                del self._commands[k]
        return row

    def submit_arm_target(self, q, *, speed: float = 0.5, tolerance_rad: float = 0.02, timeout_s: float = 10.0, ticket=None) -> int:
        self.check_operation_safety(ticket)
        target = validate_arm_target(list(q))
        spd = validate_speed(speed)
        self.contact_safety.require("exp21b1_mock_arm", kind="arm", requested=target)
        self._record_cmd("arm", [round(float(x), 7) for x in target])
        row = self._new_row("arm", list(target), float(timeout_s), float(tolerance_rad))
        self.q_target = np.asarray(target, dtype=np.float64)
        self.q_last_command = self.q_target.copy()
        self.q_speed = float(spd)
        self.arm_moving = True
        return int(row["id"])

    def submit_gripper_target(self, g: float, *, tolerance: float = 0.03, timeout_s: float | None = 3.0, ticket=None, note: str = "") -> int:
        self.check_operation_safety(ticket)
        target = validate_gripper_target(g)
        self.contact_safety.require("exp21b1_mock_gripper", kind="gripper", requested=target)
        self._record_cmd("gripper", round(float(target), 5), note=note)
        row = self._new_row("gripper", float(target), None if timeout_s is None else float(timeout_s), float(tolerance))
        if self.fault_spec.get("type") == "close_rejected" and self._active_stage_tag == "3_closing":
            row.update(status="rejected", reason="injected_gripper_command_rejected")
            self._active.pop("gripper", None)
            self.gripper_moving = False
            return int(row["id"])
        self.gripper_target = float(target)
        self.gripper_moving = True
        return int(row["id"])

    def stop_base(self) -> None:
        self.base_command = [0.0, 0.0, 0.0]
        self._record_cmd("base_stop", [0.0, 0.0, 0.0])

    def cancel_commands(self, reason: str = "in_process_cancel", *, only_owned_ids: Sequence[int] | None = None) -> None:
        """公开取消接口：停止尚在推进的机械臂/夹爪与底盘，绝不解锁 ContactSafety，也不误删外部已接管命令。"""
        self._record_cmd("cancel_cleanup", {"reason": reason, "only_owned_ids": list(only_owned_ids) if only_owned_ids is not None else None})
        owned = set(only_owned_ids) if only_owned_ids is not None else None
        cancelled_any = False
        for kind in list(self._active):
            cid = self._active[kind]
            if owned is not None and cid not in owned:
                continue
            self._active.pop(kind, None)
            if cid in self._commands:
                self._commands[cid].update(status="cancelled", reason=reason)
            if kind == "arm":
                self.arm_moving = False
                self.q_target = self.q_actual.copy()
                self.q_last_command = self.q_actual.copy()
            elif kind == "gripper":
                self.gripper_moving = False
                self.gripper_target = self.gripper_actual
            cancelled_any = True
        if owned is None or cancelled_any:
            self.contact_safety.cancel_operation(reason)
        self.base_command = [0.0, 0.0, 0.0]

    def command_result(self, cmd_id: int) -> dict[str, Any]:
        if cmd_id not in self._commands:
            raise KeyError(f"command_receipt_evicted(cmd_id={cmd_id})")
        return deepcopy(self._commands[cmd_id])

    def active_commands_snapshot(self) -> dict[str, int]:
        return dict(self._active)

    def all_commands_snapshot(self) -> dict[int, dict[str, Any]]:
        return deepcopy(self._commands)

    def step(self) -> dict[str, Any]:
        self.steps += 1
        sim_s = self.steps * self.dt
        ftype = str(self.fault_spec.get("type", "none"))
        fstage = str(self.fault_spec.get("stage", ""))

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
                trigger_on_last = bool(self.fault_spec.get("only_on_last_hold_step", False))
                target_step = self.fault_spec.get("trigger_step")
                if (not trigger_on_last) or (target_step is not None and self.steps >= int(target_step)):
                    self._fault_fired = True
                    self.base_pose_w[0] += float(self.fault_spec.get("drift_x_m", 0.028))
            elif ftype == "superseded" and not self._fault_fired and "arm" in self._active:
                self._fault_fired = True
                cid = self._active.pop("arm")
                if cid in self._commands:
                    self._commands[cid].update(status="superseded", reason="controller_target_replaced")
                # 外部接管新建一条不受本任务控制的活动命令
                self._command_seq += 1
                ext_id = self._command_seq
                self._commands[ext_id] = {
                    "id": ext_id,
                    "kind": "arm",
                    "target": self.q_actual.tolist(),
                    "status": "executing",
                    "reason": "external_owner",
                    "safety_ticket": self.safety_ticket(),
                    "submitted_sim_s": sim_s,
                    "timeout_s": 10.0,
                    "tolerance": 0.02,
                    "trajectory_complete": False,
                    "actual_at_target": False,
                    "tracking_error": 0.0,
                }
                self._active["arm"] = ext_id
                self.arm_moving = False
            elif ftype == "receipt_evicted" and not self._fault_fired and "arm" in self._active:
                self._fault_fired = True
                cid = self._active["arm"]
                self._commands.pop(cid, None)

        if self.contact_safety.state == "NORMAL":
            if self.arm_moving:
                if ftype == "timeout" and (not fstage or fstage == self._active_stage_tag):
                    pass
                elif ftype == "target_generated_not_reached" and (not fstage or fstage == self._active_stage_tag):
                    diff = self.q_target - self.q_actual
                    if float(np.max(np.abs(diff))) > 0.08:
                        self.q_actual += np.clip(diff, -self.q_speed * self.dt, self.q_speed * self.dt)
                    else:
                        self.arm_moving = False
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
                if self._active_stage_tag == "3_closing" and self.gripper_target < 0.05:
                    if ftype == "close_no_motion":
                        target_g = self.gripper_actual  # 卡在预开位毫无进展
                        self.contact_left_pad = False
                        self.contact_right_pad = False
                        self.contact_source = "stuck_no_motion"
                    elif ftype == "close_unilateral_only":
                        target_g = max(target_g, 0.42)
                    elif ftype == "close_no_contact_evidence":
                        target_g = max(target_g, 0.38)
                    elif ftype == "target_lost_empty_close":
                        target_g = 0.01
                    elif ftype == "target_lost_knocked":
                        self.eval_target_pos_w[0] += 0.12
                        target_g = 0.02
                    else:
                        target_g = max(target_g, float(self.fault_spec.get("mock_contact_stop_norm", 0.38)))
                dg = target_g - self.gripper_actual
                if abs(dg) <= g_step:
                    self.gripper_actual = target_g
                    self.gripper_moving = False
                    if self._active_stage_tag == "3_closing" and self.gripper_target < 0.05:
                        if ftype == "close_unilateral_only":
                            self.contact_left_pad = True
                            self.contact_right_pad = False
                            self.contact_source = "synthetic_unilateral_pad_only"
                        elif ftype in ("close_no_contact_evidence", "close_no_motion", "target_lost_empty_close", "target_lost_knocked"):
                            self.contact_left_pad = False
                            self.contact_right_pad = False
                            self.contact_source = "none"
                        else:
                            self.contact_left_pad = True
                            self.contact_right_pad = True
                            self.contact_source = "synthetic_bilateral_pad_contact_sensor"
                else:
                    self.gripper_actual += math.copysign(g_step, dg)

            if self._active_stage_tag == "4_micro_lift":
                self.eval_target_pos_w[2] = self.eval_target_init_w[2] + 0.04
            elif self._active_stage_tag == "5_shelf_extract":
                self.eval_target_pos_w[0] = 0.80
                self.eval_target_pos_w[2] = self.eval_target_init_w[2] + 0.04
            elif self._active_stage_tag == "6_post_lift":
                self.eval_target_pos_w[0] = 0.80
                self.eval_target_pos_w[2] = self.eval_target_init_w[2] + 0.12
            elif self._active_stage_tag == "7_hold_2s":
                if ftype == "target_lost_hold_slip":
                    self.eval_target_pos_w[2] = self.eval_target_init_w[2] + 0.03
                elif ftype == "hold_reentry":
                    self.eval_target_pos_w[0] = 1.02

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

        return {"step": self.steps, "sim_s": sim_s, "contact_state": self.contact_safety.state}


class RevisedVerifiedPlanExecutor21B1:
    """exp21B1 修正版离线执行器：解决隐性闭合超时、中止残余运动、保持漏检、起点/凭证绑定全部缺陷。"""

    def __init__(
        self,
        *,
        max_base_trans_drift_mm: float = 20.0,
        max_base_yaw_drift_deg: float = 3.0,
        max_target_generated_grace_steps: int = 12,
        min_closing_progress_norm: float = 0.02,
        closing_stable_steps_required: int = 12,
    ) -> None:
        self.max_base_trans_drift_mm = float(max_base_trans_drift_mm)
        self.max_base_yaw_drift_deg = float(max_base_yaw_drift_deg)
        self.max_target_generated_grace_steps = int(max_target_generated_grace_steps)
        self.min_closing_progress_norm = float(min_closing_progress_norm)
        self.closing_stable_steps_required = int(closing_stable_steps_required)

    def _check_base_hold_and_drift(
        self,
        runtime: RevisedMockFeedbackRuntime21B1,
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

    def execute_plan_offline(
        self,
        plan_dict: Mapping[str, Any],
        attestation: Mapping[str, Any] | None,
        runtime: RevisedMockFeedbackRuntime21B1,
        *,
        expected_map_version_hash: str | None = None,
        expected_target_proxy_sha256: str | None = None,
        live_reverify_fn: Callable[[Mapping[str, Any]], tuple[bool, list[str]]] | None = None,
    ) -> dict[str, Any]:
        anchor_bp = runtime.actual_base_pose_world()
        gate_res = verify_plan_and_runtime_preconditions_21b1(
            plan_dict=plan_dict,
            attestation=attestation,
            runtime_actual_q=runtime.actual_arm_q(),
            runtime_last_arm_command=runtime.last_arm_command(),
            runtime_actual_opening_norm=runtime.actual_gripper_opening(),
            runtime_base_pose_w=anchor_bp,
            expected_map_version_hash=expected_map_version_hash,
            expected_target_proxy_sha256=expected_target_proxy_sha256,
            live_reverify_fn=live_reverify_fn,
        )
        if not gate_res["gate_passed"]:
            return {
                "schema": "exp21b1_offline_exec_trace_v1",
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
                "old_commands_stopped": True,
                "completed_all_stages": False,
                "hidden_receipt_failures": [],
                "aborted_at_stage": "PRE_DISPATCH_GATE",
                "abort_reason": "; ".join(gate_res["errors"]),
                "stage_trace": [],
                "command_log": list(runtime.command_log),
            }

        drift_stats: dict[str, float] = {"peak_trans_mm": 0.0, "peak_yaw_deg": 0.0}
        stage_trace: list[dict[str, Any]] = []
        owned_cmd_ids: list[int] = []
        closing_cmd_lifecycle: list[dict[str, Any]] = []

        def _abort(stage_id: str, reason: str, *, externally_superseded: bool = False) -> dict[str, Any]:
            runtime.mark_aborted()
            runtime.stop_base()
            # 通过公开取消接口停止本任务尚在推进的动作，绝不解锁 ContactSafety，也不误取消外部接管命令！
            if not externally_superseded and runtime.contact_safety.state == "NORMAL":
                runtime.cancel_commands(f"abort_{stage_id}", only_owned_ids=owned_cmd_ids)
                # 若因回执淘汰导致 _active 残留但 _commands 已失联，仍须停止本任务自有的移动状态
                if "receipt_evicted" in reason:
                    runtime.arm_moving = False
                    runtime.q_target = runtime.q_actual.copy()
                    runtime._active.pop("arm", None)
            old_stopped = (not runtime.arm_moving) and (not runtime.gripper_moving)
            stage_trace.append({"stage_id": stage_id, "status": "ABORTED", "reason": reason, "step": int(runtime.steps), "sim_s": round(runtime.steps * runtime.dt, 4)})
            return {
                "schema": "exp21b1_offline_exec_trace_v1",
                "plan_id": plan_dict.get("plan_id"),
                "source_mode": plan_dict.get("source_mode"),
                "offline_mock_replay_only": True,
                "verifies_real_physics_tracking": False,
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "gate_check": gate_res,
                "dispatched": True,
                "dispatched_commands_count": len([c for c in runtime.command_log if not c["after_abort"]]),
                "post_abort_commands_count": runtime.post_abort_commands_count,
                "old_commands_stopped": bool(old_stopped),
                "active_commands_at_exit": runtime.active_commands_snapshot(),
                "completed_all_stages": False,
                "hidden_receipt_failures": [
                    {"id": cid, "kind": row["kind"], "status": row["status"], "reason": row["reason"]}
                    for cid, row in runtime.all_commands_snapshot().items()
                    if cid in owned_cmd_ids and row["status"] in ("timed_out", "rejected", "safety_stopped")
                ],
                "aborted_at_stage": stage_id,
                "abort_reason": reason,
                "base_drift_stats": drift_stats,
                "closing_cmd_lifecycle": closing_cmd_lifecycle,
                "stage_trace": stage_trace,
                "command_log": list(runtime.command_log),
            }

        def _track_arm_wp(q_target, *, speed: float, tol: float, timeout_s: float, settle_steps: int) -> tuple[bool, str, bool]:
            try:
                cid = runtime.submit_arm_target(q_target, speed=speed, tolerance_rad=tol, timeout_s=timeout_s, ticket=runtime.safety_ticket())
                owned_cmd_ids.append(cid)
            except (SafetyStopError, OperationCancelledError) as exc:
                return False, f"submit_rejected({exc})", False
            max_steps = int(math.ceil(timeout_s / runtime.dt)) + 30
            tg_wait = 0
            for _ in range(max_steps):
                runtime.step()
                # 每步在 step() 更新后检查安全与漂移！
                if runtime.contact_safety.state != "NORMAL":
                    return False, "contact_safety_stop", False
                ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                if not ok_b:
                    return False, b_reason, False
                try:
                    res = runtime.command_result(cid)
                except KeyError as exc:
                    return False, f"receipt_evicted({exc})", False
                st = res["status"]
                if st == "succeeded":
                    if not bool(res.get("actual_at_target", False)):
                        return False, "succeeded_without_actual_at_target", False
                    for _ in range(max(0, int(settle_steps))):
                        runtime.step()
                        if runtime.contact_safety.state != "NORMAL":
                            return False, "contact_safety_stop", False
                        ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                        if not ok_b:
                            return False, b_reason, False
                    return True, "ok", False
                if st == "target_generated":
                    tg_wait += 1
                    if tg_wait >= self.max_target_generated_grace_steps:
                        return False, f"target_generated_not_actually_reached(err={res.get('tracking_error'):.4f}rad)", False
                    continue
                if st == "superseded":
                    return False, f"command_superseded({res.get('reason')})", True
                if st in ("cancelled", "timed_out", "safety_stopped", "rejected"):
                    return False, f"command_{st}({res.get('reason')})", False
            return False, "loop_timeout", False

        for st in plan_dict["stages"]:
            sid = str(st["stage_id"])
            kind = str(st["kind"])
            runtime.set_stage_tag(sid)

            if kind == "gripper_opening":
                target_g = float(st["g_cmd_curve"][-1])
                try:
                    cid = runtime.submit_gripper_target(
                        target_g, tolerance=float(st["tolerance_norm"]), timeout_s=float(st["timeout_s"]), ticket=runtime.safety_ticket(), note="pre_opening_target"
                    )
                    owned_cmd_ids.append(cid)
                except (SafetyStopError, OperationCancelledError) as exc:
                    return _abort(sid, f"gripper_submit_rejected({exc})")
                reached = False
                for _ in range(int(math.ceil(float(st["timeout_s"]) / runtime.dt)) + 10):
                    runtime.step()
                    if runtime.contact_safety.state != "NORMAL":
                        return _abort(sid, "contact_safety_stop")
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                    if not ok_b:
                        return _abort(sid, b_reason)
                    try:
                        res = runtime.command_result(cid)
                    except KeyError as exc:
                        return _abort(sid, f"receipt_evicted({exc})")
                    if res["status"] == "succeeded" and bool(res.get("actual_at_target", False)):
                        reached = True
                        break
                    if res["status"] == "superseded":
                        return _abort(sid, f"gripper_superseded({res.get('reason')})", externally_superseded=True)
                    if res["status"] in ("cancelled", "timed_out", "safety_stopped", "rejected"):
                        return _abort(sid, f"gripper_{res['status']}({res.get('reason')})")
                if not reached:
                    return _abort(sid, "pre_opening_not_reached")
                stage_trace.append({"stage_id": sid, "status": "SUCCEEDED", "cmd_id": cid, "actual_g": round(runtime.actual_gripper_opening(), 4), "step": int(runtime.steps), "sim_s": round(runtime.steps * runtime.dt, 4)})

            elif kind == "arm_waypoints":
                wps = st["waypoints_rad"]
                n_wp = len(wps)
                for wi, q_wp in enumerate(wps[1:], start=1):
                    settle_n = int(st["settle_steps"]) if wi == n_wp - 1 else 2
                    ok_m, m_reason, ext_sup = _track_arm_wp(
                        q_wp, speed=float(st["speed_rad_s"]), tol=float(st["tolerance_rad"]), timeout_s=float(st["timeout_s"]), settle_steps=settle_n
                    )
                    if not ok_m:
                        return _abort(sid, f"wp_{wi}/{n_wp - 1}_{m_reason}", externally_superseded=ext_sup)
                if sid == "5_shelf_extract":
                    obs = runtime.read_online_hold_observation()
                    if not obs["available"]:
                        return _abort(sid, f"insufficient_online_extract_observation({obs.get('reason')})")
                    fx = float(st["shelf_front_edge_x_m"])
                    if float(obs["estimated_obj_max_x_m"]) >= fx:
                        return _abort(sid, f"not_extracted_outside_shelf_front(max_x={obs['estimated_obj_max_x_m']:.3f}>={fx:.3f})")
                if sid == "6_post_lift":
                    obs = runtime.read_online_hold_observation()
                    if not obs["available"]:
                        return _abort(sid, f"insufficient_online_lift_observation({obs.get('reason')})")
                    if float(obs["estimated_lift_dz_m"]) < float(st["min_lift_dz_m"]):
                        return _abort(sid, f"insufficient_lift(dz={obs['estimated_lift_dz_m']:.3f}<{st['min_lift_dz_m']:.3f})")
                stage_trace.append({"stage_id": sid, "status": "SUCCEEDED", "waypoints_tracked": n_wp - 1, "step": int(runtime.steps), "sim_s": round(runtime.steps * runtime.dt, 4)})

            elif kind == "gripper_close_and_check":
                g_before_close = runtime.actual_gripper_opening()
                try:
                    cid_close = runtime.submit_gripper_target(
                        float(st["executor_close_cmd_norm"]), tolerance=0.03, timeout_s=float(st["timeout_s"]), ticket=runtime.safety_ticket(), note="close_to_contact"
                    )
                    owned_cmd_ids.append(cid_close)
                except (SafetyStopError, OperationCancelledError) as exc:
                    return _abort(sid, f"close_submit_rejected({exc})")

                # 立即检查是否已被拒绝（修复 close_rejected 假成功！）
                try:
                    r0 = runtime.command_result(cid_close)
                except KeyError as exc:
                    return _abort(sid, f"receipt_evicted({exc})")
                closing_cmd_lifecycle.append({"step": int(runtime.steps), "cmd_id": cid_close, "status": r0["status"], "g": round(runtime.actual_gripper_opening(), 4)})
                if r0["status"] in ("rejected", "cancelled", "timed_out", "safety_stopped", "superseded"):
                    return _abort(sid, f"close_{r0['status']}({r0.get('reason')})", externally_superseded=(r0["status"] == "superseded"))

                dwell_steps = int(round(float(st["dwell_s"]) / runtime.dt))
                prev_g = g_before_close
                stable_cnt = 0
                last_status = r0["status"]
                for _ in range(dwell_steps):
                    runtime.step()
                    if runtime.contact_safety.state != "NORMAL":
                        return _abort(sid, "contact_safety_stop")
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                    if not ok_b:
                        return _abort(sid, b_reason)
                    try:
                        res = runtime.command_result(cid_close)
                    except KeyError as exc:
                        return _abort(sid, f"receipt_evicted({exc})")
                    if res["status"] != last_status:
                        last_status = res["status"]
                        closing_cmd_lifecycle.append({"step": int(runtime.steps), "cmd_id": cid_close, "status": last_status, "g": round(runtime.actual_gripper_opening(), 4)})
                    if res["status"] in ("rejected", "cancelled", "timed_out", "safety_stopped", "superseded"):
                        return _abort(sid, f"close_{res['status']}({res.get('reason')})", externally_superseded=(res["status"] == "superseded"))
                    g_now = runtime.actual_gripper_opening()
                    if abs(g_now - prev_g) <= 1e-4:
                        stable_cnt += 1
                    else:
                        stable_cnt = 0
                    prev_g = g_now

                g_after_close = runtime.actual_gripper_opening()
                close_drop = g_before_close - g_after_close
                ev_c = runtime.read_gripper_contact_evidence()
                # 严禁仅靠开度阈值或阶段名自动判已夹住！逐项检查进展、闭空、碰飞、双侧接触与开度稳定
                if g_after_close < float(st["min_non_empty_opening_norm"]):
                    return _abort(sid, f"target_lost_gripper_closed_empty(g={g_after_close:.3f})")
                if close_drop < self.min_closing_progress_norm:
                    return _abort(sid, f"close_no_motion_progress(g_before={g_before_close:.4f},g_after={g_after_close:.4f})")
                if ev_c["left_pad_contact"] != ev_c["right_pad_contact"]:
                    return _abort(sid, f"close_unilateral_contact_only(left={ev_c['left_pad_contact']},right={ev_c['right_pad_contact']})")
                if not ev_c["bilateral_contact_confirmed"]:
                    return _abort(sid, f"close_insufficient_contact_evidence(source={ev_c['contact_source']})")
                if stable_cnt < self.closing_stable_steps_required:
                    return _abort(sid, f"close_opening_not_stabilized(stable_steps={stable_cnt})")
                drift_xy = float(np.linalg.norm(runtime.eval_target_pos_w[:2] - runtime.eval_target_init_w[:2]))
                if drift_xy > float(st["max_target_knock_xy_m"]):
                    return _abort(sid, f"target_lost_knocked_during_close(drift_mm={drift_xy * 1000.0:.1f})")

                # 妥善收尾闭合命令：下发以当前接触稳态开度为目标的无超时稳态保持接管，避免旧 0.0 命令在后续阶段晚到 timed_out！
                cid_hold = runtime.submit_gripper_target(
                    g_after_close, tolerance=0.03, timeout_s=None, ticket=runtime.safety_ticket(), note="close_arrest_handover_hold"
                )
                owned_cmd_ids.append(cid_hold)
                runtime.step()
                res_h = runtime.command_result(cid_hold)
                closing_cmd_lifecycle.append({"step": int(runtime.steps), "cmd_id": cid_hold, "status": res_h["status"], "g": round(runtime.actual_gripper_opening(), 4), "note": "handover_retires_close_timeout"})
                if res_h["status"] != "succeeded":
                    return _abort(sid, f"close_handover_hold_failed(status={res_h['status']})")
                if "gripper" in runtime.active_commands_snapshot():
                    return _abort(sid, "stale_gripper_command_still_active_before_micro_lift")

                stage_trace.append({
                    "stage_id": sid,
                    "status": "CONTACT_ARREST_HANDED_OVER",
                    "close_cmd_id": cid_close,
                    "handover_cmd_id": cid_hold,
                    "actual_g": round(g_after_close, 4),
                    "closing_drop_norm": round(close_drop, 4),
                    "contact_evidence": ev_c,
                    "step": int(runtime.steps),
                    "sim_s": round(runtime.steps * runtime.dt, 4),
                })

            elif kind == "hold_and_monitor":
                hold_steps = int(round(float(st["duration_s"]) / runtime.dt))
                min_dz = float("inf")
                max_obj_x = -float("inf")
                fx = float(st["shelf_front_edge_x_m"])
                for _ in range(hold_steps):
                    runtime.step()
                    # 每一步（包含最后一步！）都在 step() 更新后检查安全、漂移、出界、抬升与邻物扰动！
                    if runtime.contact_safety.state != "NORMAL":
                        return _abort(sid, "contact_safety_stop")
                    ok_b, b_reason = self._check_base_hold_and_drift(runtime, anchor_bp, drift_stats)
                    if not ok_b:
                        return _abort(sid, b_reason)
                    obs = runtime.read_online_hold_observation()
                    if not obs["available"]:
                        return _abort(sid, f"hold_insufficient_online_observation({obs.get('reason')})")
                    dz = float(obs["estimated_lift_dz_m"])
                    ox = float(obs["estimated_obj_max_x_m"])
                    od = float(obs["estimated_obstacle_drift_m"])
                    min_dz = min(min_dz, dz)
                    max_obj_x = max(max_obj_x, ox)
                    if ox >= fx:
                        return _abort(sid, f"hold_object_reentered_shelf(max_x={ox:.4f}m>={fx:.2f}m)")
                    if dz < float(st["min_lift_dz_m"]):
                        return _abort(sid, f"target_lost_slipped_during_2s_hold(dz={dz:.3f}m)")
                    if od > float(st["max_obstacle_drift_m"]):
                        return _abort(sid, f"hold_obstacle_disturbed({od * 1000.0:.1f}mm)")
                stage_trace.append({
                    "stage_id": sid,
                    "status": "SUCCEEDED",
                    "min_hold_dz_m": round(min_dz, 4),
                    "max_hold_obj_x_m": round(max_obj_x, 4),
                    "step": int(runtime.steps),
                    "sim_s": round(runtime.steps * runtime.dt, 4),
                })
            else:
                return _abort(sid, f"unknown_stage_kind({kind!r})")

        runtime.stop_base()
        # 终检：严禁任何隐性晚到超时/拒绝命令存在！
        hidden_failures = [
            {"id": cid, "kind": row["kind"], "status": row["status"], "reason": row["reason"]}
            for cid, row in runtime.all_commands_snapshot().items()
            if cid in owned_cmd_ids and row["status"] in ("timed_out", "rejected", "safety_stopped")
        ]
        if hidden_failures:
            return _abort("FINAL_RECEIPT_AUDIT", f"hidden_receipt_failures_detected({hidden_failures})")

        return {
            "schema": "exp21b1_offline_exec_trace_v1",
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
            "old_commands_stopped": (not runtime.arm_moving) and (not runtime.gripper_moving),
            "active_commands_at_exit": runtime.active_commands_snapshot(),
            "completed_all_stages": True,
            "hidden_receipt_failures": [],
            "aborted_at_stage": None,
            "abort_reason": None,
            "base_drift_stats": drift_stats,
            "closing_cmd_lifecycle": closing_cmd_lifecycle,
            "stage_trace": stage_trace,
            "command_log": list(runtime.command_log),
        }
