#!/usr/bin/env python3
"""exp21A 实验侧最小可执行计划契约与路径一致性核验模块（纯 CPU 离线，不修改公共源码）。

核心设计原则：
1. 以完整稠密分段（full dense segments）为基准；若对航点进行压缩，必须先生成最终待执行航点表，
   再对该最终待执行路径重新运行独立 OBB + ESDF 连续细分核验，严禁继承稠密路径的通过标志；
2. 对全部最终待执行航点、开度曲线（含 mm 与归一化 g_cmd 双单位）、插值规则、速度、站位、
   目标代理哈希、地图版本哈希、货架模式（仅允许 shelf_extract，拒绝未知模式且严禁回退 vertical）
   及核验配置计算规范化内容摘要 canonical_payload_sha256；
3. 任何单航点微调、开度替换、地图替换或模式篡改均触发摘要或门禁拒绝，保证零指令下发；
4. 真实冻结计划（0035/0037）因 B2 感知证据不足保持 eligible_for_physical_submission=False 且
   allowed_to_dispatch_in_mock_harness=False（必须在许可门禁处停止，零下发）；
   合成夹具仅用于离线验证状态机、顺序、回执与异常中止，显式标为 synthetic_fixture_offline_only。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP20_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP20_LAUNCH))

import exp20c_verify_and_exec_compare as mod_20c
from mobile_manipulator.contracts.grasp_types import GraspPose6D, HeldObjectSpec
from mobile_manipulator.contracts.gripper_geometry import (
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    gripper_gap_to_command,
)
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


EXPECTED_STAGE_ORDER: tuple[str, ...] = (
    "0_pre_opening",
    "1_free_to_pregrasp",
    "2_approach_linear",
    "3_closing",
    "4_micro_lift",
    "5_shelf_extract",
    "6_post_lift",
    "7_hold_2s",
)

ALLOWED_RETRACT_MODES: tuple[str, ...] = ("shelf_extract",)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_canonical_plan_sha256(plan_dict: Mapping[str, Any]) -> str:
    """对全部待执行关键内容计算规范化 SHA-256（排除易变时间戳与摘要字段自身）。"""
    payload = {
        "schema": plan_dict.get("schema"),
        "plan_id": plan_dict.get("plan_id"),
        "source_mode": plan_dict.get("source_mode"),
        "group_key": plan_dict.get("group_key"),
        "candidate_id": plan_dict.get("candidate_id"),
        "selected_flip_180": plan_dict.get("selected_flip_180"),
        "retract_mode": plan_dict.get("retract_mode"),
        "shelf_front_edge_x_m": plan_dict.get("shelf_front_edge_x_m"),
        "base_pose_w": plan_dict.get("base_pose_w"),
        "f1_q_start_rad": plan_dict.get("f1_q_start_rad"),
        "start_opening_mm": plan_dict.get("start_opening_mm"),
        "target_proxy_sha256": plan_dict.get("target_proxy_sha256"),
        "map_key": plan_dict.get("map_key"),
        "map_version_hash": plan_dict.get("map_version_hash"),
        "path_compilation_mode": plan_dict.get("path_compilation_mode"),
        "verifier_config": plan_dict.get("verifier_config"),
        "stages": plan_dict.get("stages"),
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _verifier_config_snapshot(vcfg: PregraspSafetyVerifierConfig) -> dict[str, Any]:
    return {
        "outside_grid_policy": str(vcfg.outside_grid_policy),
        "collision_sphere_buffer_m": float(vcfg.collision_sphere_buffer_m),
        "max_joint_step_rad": float(vcfg.max_joint_step_rad),
        "max_sphere_step_m": float(vcfg.max_sphere_step_m),
        "pregrasp_static_clearance_m": 0.005,
        "approach_extract_static_clearance_m": 0.003,
        "self_clearance_m": 0.003,
        "base_static_clearance_m": 0.002,
        "held_object_bottom_trim_m": 0.0,
    }


def _round_q_list(q_arr: np.ndarray) -> list[list[float]]:
    arr = np.asarray(q_arr, dtype=np.float64).reshape(-1, 6)
    return [[round(float(x), 7) for x in row] for row in arr]


def _build_stage_entries(
    *,
    open_pre_mm: np.ndarray,
    open_close_mm: np.ndarray,
    segs: Mapping[str, np.ndarray],
    shelf_front_edge_x_m: float,
    transit_speed_rad_s: float = 0.85,
    approach_speed_rad_s: float = 0.35,
    lift_speed_rad_s: float = 0.35,
) -> list[dict[str, Any]]:
    pre_mm = [round(float(v), 4) for v in np.asarray(open_pre_mm, dtype=np.float64).reshape(-1)]
    pre_g = [round(float(gripper_gap_to_command(v / 1000.0)), 5) for v in pre_mm]
    cls_mm = [round(float(v), 4) for v in np.asarray(open_close_mm, dtype=np.float64).reshape(-1)]
    cls_g = [round(float(gripper_gap_to_command(v / 1000.0)), 5) for v in cls_mm]
    return [
        {
            "stage_id": "0_pre_opening",
            "kind": "gripper_opening",
            "opening_mm_curve": pre_mm,
            "g_cmd_curve": pre_g,
            "units": {"opening": "mm", "g_cmd": "normalized_0_closed_1_open"},
            "interpolation": "discrete_curve_step_le_2mm",
            "tolerance_norm": 0.03,
            "timeout_s": 3.0,
        },
        {
            "stage_id": "1_free_to_pregrasp",
            "kind": "arm_waypoints",
            "waypoints_rad": _round_q_list(segs["free_to_pregrasp"]),
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": float(transit_speed_rad_s),
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "settle_steps": 18,
            "active_opening_mm": pre_mm[-1],
        },
        {
            "stage_id": "2_approach_linear",
            "kind": "arm_waypoints",
            "waypoints_rad": _round_q_list(segs["approach_linear"]),
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": float(approach_speed_rad_s),
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "settle_steps": 18,
            "active_opening_mm": pre_mm[-1],
        },
        {
            "stage_id": "3_closing",
            "kind": "gripper_close_and_check",
            "opening_mm_curve": cls_mm,
            "g_cmd_curve": cls_g,
            "units": {"opening": "mm", "g_cmd": "normalized_0_closed_1_open"},
            "nominal_grasp_width_mm": cls_mm[-1],
            "executor_close_cmd_norm": 0.0,
            "min_non_empty_opening_norm": 0.06,
            "max_target_knock_xy_m": 0.08,
            "dwell_s": 1.5,
            "timeout_s": 3.0,
        },
        {
            "stage_id": "4_micro_lift",
            "kind": "arm_waypoints",
            "waypoints_rad": _round_q_list(segs["micro_lift"]),
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": float(lift_speed_rad_s),
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "settle_steps": 18,
            "active_opening_mm": cls_mm[-1],
        },
        {
            "stage_id": "5_shelf_extract",
            "kind": "arm_waypoints",
            "waypoints_rad": _round_q_list(segs["shelf_extract"]),
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": float(lift_speed_rad_s),
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "settle_steps": 18,
            "active_opening_mm": cls_mm[-1],
            "shelf_front_edge_x_m": float(shelf_front_edge_x_m),
        },
        {
            "stage_id": "6_post_lift",
            "kind": "arm_waypoints",
            "waypoints_rad": _round_q_list(segs["post_lift"]),
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": float(lift_speed_rad_s),
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "settle_steps": 18,
            "active_opening_mm": cls_mm[-1],
            "min_lift_dz_m": float(LIFT_SUCCESS_MIN_DZ_M),
        },
        {
            "stage_id": "7_hold_2s",
            "kind": "hold_and_monitor",
            "duration_s": float(HOLD_SUCCESS_DURATION_S),
            "min_lift_dz_m": float(LIFT_SUCCESS_MIN_DZ_M),
            "shelf_front_edge_x_m": float(shelf_front_edge_x_m),
            "max_obstacle_drift_m": 0.03,
            "active_opening_mm": cls_mm[-1],
        },
    ]


def verify_plan_integrity_and_gate(
    plan_dict: Mapping[str, Any],
    *,
    expected_map_version_hash: str | None = None,
    expected_base_pose_w: Sequence[float] | None = None,
    expected_target_proxy_sha256: str | None = None,
) -> dict[str, Any]:
    """执行前强制完整性与许可门禁核验（任何一项失败均禁止下发并保证零命令输出）。"""
    errors: list[str] = []

    if plan_dict.get("schema") != "exp21a_verified_execution_plan_v1":
        errors.append(f"unsupported_schema({plan_dict.get('schema')!r})")

    # 1) 货架退出模式硬门禁（严禁回退 vertical）
    rmode = plan_dict.get("retract_mode")
    if str(rmode) not in ALLOWED_RETRACT_MODES:
        errors.append(f"invalid_retract_mode_refused_no_vertical_fallback({rmode!r})")
    fx = plan_dict.get("shelf_front_edge_x_m")
    if fx is None or not math.isfinite(float(fx)) or abs(float(fx) - 0.90) > 1e-6:
        errors.append(f"invalid_shelf_front_edge_x_m({fx!r},expected=0.90)")

    # 2) 内容哈希一致性校验（防改航点、改开度、改地图或改模式）
    stored_sha = str(plan_dict.get("canonical_payload_sha256", ""))
    recomputed_sha = compute_canonical_plan_sha256(plan_dict)
    if not stored_sha or stored_sha != recomputed_sha:
        errors.append(f"canonical_payload_sha256_mismatch(stored={stored_sha[:16]},actual={recomputed_sha[:16]})")

    # 3) 运行期环境上下文绑定检查
    if expected_map_version_hash is not None and str(plan_dict.get("map_version_hash")) != str(expected_map_version_hash):
        errors.append(
            f"runtime_map_version_hash_mismatch(plan={plan_dict.get('map_version_hash')},runtime={expected_map_version_hash})"
        )
    if expected_target_proxy_sha256 is not None and str(plan_dict.get("target_proxy_sha256")) != str(expected_target_proxy_sha256):
        errors.append(
            f"runtime_target_proxy_mismatch(plan={plan_dict.get('target_proxy_sha256')},runtime={expected_target_proxy_sha256})"
        )
    if expected_base_pose_w is not None:
        bp_plan = np.asarray(plan_dict.get("base_pose_w", []), dtype=np.float64).reshape(-1)
        bp_rt = np.asarray(expected_base_pose_w, dtype=np.float64).reshape(-1)
        if bp_plan.shape != (3,) or bp_rt.shape != (3,) or not np.isfinite(bp_plan).all():
            errors.append("invalid_base_pose_w")
        else:
            d_trans_mm = float(math.hypot(bp_plan[0] - bp_rt[0], bp_plan[1] - bp_rt[1]) * 1000.0)
            d_yaw_deg = float(abs(math.degrees(bp_plan[2] - bp_rt[2])))
            if d_trans_mm > 20.0 or d_yaw_deg > 3.0:
                errors.append(f"base_pose_mismatch_exceeds_limit(trans={d_trans_mm:.2f}mm,yaw={d_yaw_deg:.2f}deg)")

    # 4) 阶段顺序、有限性与连续性基本守卫
    stages = plan_dict.get("stages")
    if not isinstance(stages, list) or tuple(s.get("stage_id") for s in stages) != EXPECTED_STAGE_ORDER:
        errors.append("invalid_or_out_of_order_stage_sequence")
    else:
        q_prev = np.asarray(plan_dict.get("f1_q_start_rad", []), dtype=np.float64).reshape(-1)
        if q_prev.shape != (6,) or not np.isfinite(q_prev).all():
            errors.append("invalid_f1_q_start_rad")
        else:
            for st in stages:
                if st.get("kind") == "arm_waypoints":
                    wps = np.asarray(st.get("waypoints_rad", []), dtype=np.float64)
                    if wps.ndim != 2 or wps.shape[1] != 6 or wps.shape[0] < 2 or not np.isfinite(wps).all():
                        errors.append(f"invalid_arm_waypoints({st['stage_id']})")
                    else:
                        if float(np.max(np.abs(wps[0] - q_prev))) > 1e-3:
                            errors.append(f"stage_start_discontinuity({st['stage_id']})")
                        q_prev = wps[-1]
                elif st.get("kind") in ("gripper_opening", "gripper_close_and_check"):
                    cur = np.asarray(st.get("opening_mm_curve", []), dtype=np.float64).reshape(-1)
                    if len(cur) < 2 or not np.isfinite(cur).all():
                        errors.append(f"invalid_opening_curve({st['stage_id']})")
                    elif float(np.min(cur)) < PARALLEL_FINGER_MIN_GAP_M * 1000.0 - 1e-3 or float(np.max(cur)) > PARALLEL_FINGER_MAX_GAP_M * 1000.0 + 1e-3:
                        errors.append(f"opening_out_of_mechanical_range({st['stage_id']})")
                    elif float(np.max(np.abs(np.diff(cur)))) > 2.0 + 1e-6:
                        errors.append(f"opening_step_gt_2mm({st['stage_id']})")

    # 5) 核验许可门禁（绝不允许把未通过最终核验或真实证据不足的计划放行！）
    vgate = plan_dict.get("verification_gate") if isinstance(plan_dict.get("verification_gate"), Mapping) else {}
    if not bool(vgate.get("verified_on_final_dispatched_waypoints", False)):
        errors.append("final_dispatched_waypoints_not_independently_verified")
    if not bool(vgate.get("final_geom_ok", False)):
        errors.append("final_independent_geometry_audit_failed")
    if str(vgate.get("final_perception_b2_status")) != STATUS_LIMITED_OFFLINE_PASS:
        errors.append(f"perception_gate_blocked(status={vgate.get('final_perception_b2_status')!r})")
    if not bool(vgate.get("allowed_to_dispatch_in_mock_harness", False)):
        errors.append("permission_gate_forbids_dispatch")

    return {
        "gate_passed": bool(len(errors) == 0),
        "recomputed_payload_sha256": recomputed_sha,
        "stored_payload_sha256": stored_sha,
        "errors": errors,
        "eligible_for_physical_submission": False,
    }


def compile_real_20d_plan_to_exp21a(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    eval_20d: Mapping[str, Any],
    grasp: GraspPose6D,
    target_proxy_sha256: str,
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float,
    vcfg: PregraspSafetyVerifierConfig | None = None,
) -> dict[str, Any]:
    """将 20D 已核验的真实冻结完整计划（如 0035/0037）编译为 exp21A 执行计划格式（严格保留许可门禁拒绝！）。"""
    cfg = vcfg if vcfg is not None else PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR)
    with np.load(plan_npz_path, allow_pickle=False) as z:
        open_pre_mm = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
        open_close_mm = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
        segs = {k[len("seg__"):]: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("seg__")}

    stages = _build_stage_entries(
        open_pre_mm=open_pre_mm,
        open_close_mm=open_close_mm,
        segs=segs,
        shelf_front_edge_x_m=float(grasp.shelf_front_edge_x),
    )

    pv = eval_20d["parallel_verdicts"]
    geom_ok = bool(pv["3_independent_untrimmed_geom_audit_ok"])
    b2_st = str(pv["4_perception_b2_safety_status"])
    rej_reasons = []
    if not geom_ok:
        rej_reasons.append("20d_independent_untrimmed_geom_failed")
    if b2_st != STATUS_LIMITED_OFFLINE_PASS:
        rej_reasons.append(f"20d_b2_perception_status_not_pass({b2_st})")
    rej_reasons.append("frozen_f1_offline_plan_ineligible_for_physical_submission")

    plan = {
        "schema": "exp21a_verified_execution_plan_v1",
        "plan_id": f"real20d__{plan_record['group_key']}__{plan_record['candidate_id']}",
        "source_mode": "real_frozen_20d",
        "group_key": str(plan_record["group_key"]),
        "candidate_id": str(plan_record["candidate_id"]),
        "selected_flip_180": bool(plan_record["selected_flip_180"]),
        "retract_mode": str(grasp.retract_mode),
        "shelf_front_edge_x_m": float(grasp.shelf_front_edge_x),
        "base_pose_w": [round(float(v), 6) for v in f1_base_pose],
        "f1_q_start_rad": [round(float(v), 7) for v in f1_q_actual],
        "start_opening_mm": round(float(f1_opening_m) * 1000.0, 4),
        "target_proxy_sha256": str(target_proxy_sha256),
        "map_key": str(plan_record["map_key"]),
        "map_version_hash": str(plan_record["map_version_hash"]),
        "path_compilation_mode": "full_dense_segments",
        "verifier_config": _verifier_config_snapshot(cfg),
        "stages": stages,
        "verification_gate": {
            "source_20d_classification": str(eval_20d.get("candidate_classification")),
            "source_20d_binding_valid": bool(eval_20d.get("input_binding_audit", {}).get("valid", False)),
            "verified_on_final_dispatched_waypoints": True,
            "final_geom_ok": geom_ok,
            "final_perception_b2_status": b2_st,
            "eligible_for_physical_submission": False,
            "allowed_to_dispatch_in_mock_harness": False,  # 真实 0035/0037 必须停在许可检查处，零下发！
            "gate_rejection_reasons": rej_reasons,
        },
        "legacy_summary_comparison": list(eval_20d.get("executor_path_comparisons", [])),
    }
    plan["canonical_payload_sha256"] = compute_canonical_plan_sha256(plan)
    return plan


def compile_synthetic_fixture_plan(
    *,
    plan_id: str,
    base_pose_w: tuple[float, float, float],
    q_start_rad: np.ndarray,
    dense_segs: Mapping[str, np.ndarray],
    open_pre_mm: np.ndarray,
    open_close_mm: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    sph_model: RobotSphereKinematicsModel,
    held_object: HeldObjectSpec | None = None,
    compile_mode: str = "full_dense_segments",
    retract_mode: str = "shelf_extract",
    shelf_front_edge_x_m: float = 0.90,
    target_proxy_sha256: str = "synthetic_fixture_target_proxy_sha256",
) -> dict[str, Any]:
    """构造并独立核验离线合成夹具执行计划（支持先压缩再重核，绝不继承稠密通过标志）。"""
    vcfg = PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR)
    cred = audit_esdf_local_credibility(esdf_grid)
    map_hash = str(esdf_grid.map_version_hash())

    # 若选择压缩模式：先生成最终待执行折线，再对其重新独立核验！
    final_segs: dict[str, np.ndarray] = {}
    dispatch_modes = {
        "free_to_pregrasp": "pregrasp_transit_2seg",
        "approach_linear": "single_linear_endpoints",
        "micro_lift": "single_linear_endpoints",
        "shelf_extract": "extract_downsampled_006",
        "post_lift": "single_linear_endpoints",
    }
    for sn in mod_20c.REQUIRED_SHELF_MOTION_SEGMENTS:
        arr = np.asarray(dense_segs[sn], dtype=np.float64).reshape(-1, 6)
        if compile_mode == "full_dense_segments":
            final_segs[sn] = arr.copy()
        elif compile_mode == "compressed_then_reverified":
            final_segs[sn] = mod_20c.build_executor_dispatched_polyline(arr, mode=dispatch_modes[sn])
        else:
            raise ValueError(f"Unsupported compile_mode={compile_mode!r}")

    # 对最终待执行路径逐段独立核验（绝不复用稠密轨迹通过标志！）
    pre_gap_m = float(open_pre_mm[-1]) / 1000.0
    grasp_gap_m = float(open_close_mm[-1]) / 1000.0
    base_ext = {"base_external_ok": True, "min_base_external_clearance_mm": 500.0, "closest_base_external_pair": None}

    stage_verifs: dict[str, Any] = {}
    prev_q = np.asarray(q_start_rad, dtype=np.float64).reshape(6)
    all_geom_ok = True
    worst_b2 = STATUS_LIMITED_OFFLINE_PASS
    for st_name, sn, gap_m, clr_m, use_held in (
        ("1_free_to_pregrasp", "free_to_pregrasp", pre_gap_m, 0.005, False),
        ("2_approach_linear", "approach_linear", pre_gap_m, 0.003, False),
        ("4_micro_lift", "micro_lift", grasp_gap_m, 0.003, True),
        ("5_shelf_extract", "shelf_extract", grasp_gap_m, 0.003, True),
        ("6_post_lift", "post_lift", grasp_gap_m, 0.003, True),
    ):
        res = mod_20c.verify_motion_segment_independent(
            stage_name=st_name,
            q_traj_rad=final_segs[sn],
            base_pose_w=base_pose_w,
            finger_gap_m=gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred,
            sph_model=sph_model,
            static_clearance_m=clr_m,
            held_object=held_object if use_held else None,
            micro_lift_support_transition=(sn == "micro_lift"),
            expected_q_start_rad=prev_q,
            expected_map_version_hash=map_hash,
            base_external_static_result=base_ext,
        )
        stage_verifs[st_name] = {
            "n_waypoints": int(len(final_segs[sn])),
            "independent_geom_ok": bool(res["independent_geom_ok"]),
            "perception_b2_status": str(res["perception_b2_status"]),
            "first_geom_conflict": res.get("first_geom_conflict"),
        }
        if not res["independent_geom_ok"]:
            all_geom_ok = False
        if res["perception_b2_status"] != STATUS_LIMITED_OFFLINE_PASS:
            worst_b2 = str(res["perception_b2_status"])
        prev_q = final_segs[sn][-1]

    stages = _build_stage_entries(
        open_pre_mm=open_pre_mm,
        open_close_mm=open_close_mm,
        segs=final_segs,
        shelf_front_edge_x_m=shelf_front_edge_x_m,
    )
    allowed_mock = bool(
        all_geom_ok
        and worst_b2 == STATUS_LIMITED_OFFLINE_PASS
        and str(retract_mode) in ALLOWED_RETRACT_MODES
        and abs(float(shelf_front_edge_x_m) - 0.90) <= 1e-6
    )
    rej = []
    if not all_geom_ok:
        rej.append("reverified_final_path_geom_conflict")
    if worst_b2 != STATUS_LIMITED_OFFLINE_PASS:
        rej.append(f"reverified_final_path_b2_status({worst_b2})")
    if str(retract_mode) not in ALLOWED_RETRACT_MODES:
        rej.append(f"invalid_retract_mode({retract_mode!r})")

    plan = {
        "schema": "exp21a_verified_execution_plan_v1",
        "plan_id": plan_id,
        "source_mode": "synthetic_fixture_offline_only",
        "group_key": "synthetic_fixture",
        "candidate_id": plan_id,
        "selected_flip_180": False,
        "retract_mode": str(retract_mode),
        "shelf_front_edge_x_m": float(shelf_front_edge_x_m),
        "base_pose_w": [round(float(v), 6) for v in base_pose_w],
        "f1_q_start_rad": [round(float(v), 7) for v in q_start_rad],
        "start_opening_mm": round(float(open_pre_mm[0]), 4),
        "target_proxy_sha256": str(target_proxy_sha256),
        "map_key": str(esdf_grid.name),
        "map_version_hash": map_hash,
        "path_compilation_mode": compile_mode,
        "verifier_config": _verifier_config_snapshot(cfg=vcfg) if False else _verifier_config_snapshot(vcfg),
        "stages": stages,
        "verification_gate": {
            "verified_on_final_dispatched_waypoints": True,
            "final_geom_ok": all_geom_ok,
            "final_perception_b2_status": worst_b2,
            "eligible_for_physical_submission": False,  # 合成夹具永不可提交物理执行
            "allowed_to_dispatch_in_mock_harness": allowed_mock,
            "gate_rejection_reasons": rej,
            "reverified_stage_summaries": stage_verifs,
        },
        "legacy_summary_comparison": [],
    }
    plan["canonical_payload_sha256"] = compute_canonical_plan_sha256(plan)
    return plan
