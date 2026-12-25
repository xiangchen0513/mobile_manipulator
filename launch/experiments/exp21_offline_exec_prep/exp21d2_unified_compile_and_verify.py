#!/usr/bin/env python3
"""exp21D2：统一计划编译、独立核验凭证、公共球体积 + 20C/20D/19D 全量 120 Hz 核验与严格零漏放裁决。

核心修正（全面回应 Codex 20261224_2108_exp21c_runtime_gate.md）：
1. 统一格式与入口：严格复用 exp21a_exec_plan 规范（retract_mode='shelf_extract'、shelf_front_edge_x_m=0.90、
   verified_on_final_dispatched_waypoints、final_perception_b2_status、allowed_to_dispatch_in_mock_harness），
   拒绝测试（0035/0037 原/简 4 份旧计划）与合法合成正例 100% 共用同一编译器、同一核验器、同一凭证与同一 21D1 执行入口；
   先定格最终规范化载荷（含四舍五入航点与双单位开度曲线），再对其实际折线与 ArmTargetState 120 Hz 插值曲线做完整重核。
2. 正式球模型 B2 核验直接调用真实公共 `evaluate_spheres_against_esdf_volume`（涵盖全部 5 个运动段全量 120 Hz 每一步
   + 2 个开度段 `0_pre_opening` / `3_closing`），中心采样仅作诊断对照字段；精确报告地图尺寸 (0.80×0.80×0.60 m)、
   逐连杆（含 link4 与 link6 球心/球体）越界统计与计算成本。
3. 完整恢复 20D/20C/19D 既有安全检查：20D 输入绑定、0_pre_opening 与 1_free_to_pregrasp 预测目标代理避碰、
   2_approach_linear 进指掌部 OBB 与在线目标点云替代检查、3 mm 自碰阈值、4_micro_lift 末支撑离地净空、
   6_post_lift >= 100 mm 抬升、5_shelf_extract 四口径出界、19D 底盘 6 形状外部静态与三段联合盒 15 轴 SAT 步间扫掠。
4. 严格零漏放数据驱动裁决 `derive_verdict_strict_21d2`：缺段、缺联合盒 SAT、缺开度 B2 证据、缺部位、缺绑定或含 NaN/Inf
   一律判 INPUT_INVALID 且 independent_geom_ok=False，绝不误判 LIMITED_OFFLINE_PASS；同时独立保留直接重叠与证据不足标志。
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp20d_extended_diagnostics as mod_20d
import exp21a_exec_plan as mod_21a_plan
import exp21b1_verified_executor as mod_21b1
import exp21b2_public_ctrl_and_simplify as mod_21b2
import exp21c2_full_simplified_verify as mod_21c2
import exp21d1_runtime_adapter_executor as mod_21d1
import run_exp21a_offline_prep as mod_21a_prep
from mobile_manipulator.contracts.grasp_types import GraspPose6D, HeldObjectSpec, object_world_max_x
from mobile_manipulator.contracts.gripper_geometry import (
    FINGER_BOX_HALF_XYZ_M,
    LIFT_SUCCESS_MIN_DZ_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    PARALLEL_FINGER_CENTER_Z_M,
    gripper_gap_to_command,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz
from mobile_manipulator.kinematics.chain import get_joint_limits_rad
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, exact_aabb_sdf
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PART_NAMES,
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    evaluate_spheres_against_esdf_volume,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator, _fast_box_separation


REQUIRED_MOTION_SEGMENTS: tuple[str, ...] = (
    "free_to_pregrasp",
    "approach_linear",
    "micro_lift",
    "shelf_extract",
    "post_lift",
)
REQUIRED_HELD_SEGMENTS: tuple[str, ...] = ("micro_lift", "shelf_extract", "post_lift")
REQUIRED_OPENING_STAGES: tuple[str, ...] = ("0_pre_opening", "3_closing")
REQUIRED_ROBOT_PARTS: tuple[str, ...] = ("fingers", "wrist", "arm_links", "base")

SELF_CLEARANCE_M_20C: float = 0.003  # 恢复 20C 统一 3 mm 自碰阈值！
FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"
FROZEN_EXP21B_DIR = ROOT / "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map"


def _evaluate_spheres_volume_batch(
    *,
    centers_w: np.ndarray,
    radii_m: np.ndarray,
    swept_pad_m: np.ndarray,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """直接调用公共 evaluate_spheres_against_esdf_volume，输出与中心采样同口径的完整球体积统计。"""
    vol = evaluate_spheres_against_esdf_volume(
        esdf_grid,
        centers_w,
        radii_m,
        swept_pad_m=swept_pad_m,
        credibility_audit=cred_audit,
    )
    return {
        "total_sphere_evals": int(len(radii_m)),
        "vol_direct_overlap": int(np.sum(vol["vol_direct_overlap"])),
        "vol_swept_envelope_risk": int(np.sum(vol["vol_swept_envelope_risk"])),
        "vol_map_inconsistent": int(np.sum(vol["vol_map_inconsistent"])),
        "vol_unknown_in_bounds": int(np.sum(vol["vol_unknown_in_bounds"])),
        "vol_out_of_bounds": int(np.sum(vol["vol_out_of_bounds"])),
        "vol_known_free": int(np.sum(vol["vol_known_free"])),
        # 中心采样仅作诊断对照字段，绝不替代球体积裁决
        "diag_center_in_bounds": int(np.sum(vol["center_in_bounds"])),
        "diag_center_out_of_bounds": int(np.sum(~vol["center_in_bounds"])),
        "diag_center_reliable": int(np.sum(vol["center_reliable"])),
    }


def evaluate_full_120hz_spheres_with_public_volume(
    *,
    q_120hz: np.ndarray,
    base_pose_w: tuple[float, float, float],
    finger_gap_m: float,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    held_local_spheres_l6: np.ndarray | None = None,
) -> dict[str, Any]:
    """在全量 120 Hz 序列上直接调用公共 evaluate_spheres_against_esdf_volume，并按部位与逐连杆输出精确覆盖与耗时。"""
    t0 = time.perf_counter()
    n_t = int(len(q_120hz))
    n_s = int(sph_model.num_spheres)
    n_h = 0 if held_local_spheres_l6 is None else int(len(held_local_spheres_l6))

    all_sph = np.empty((n_t, n_s, 4), dtype=np.float64)
    all_held = np.empty((n_t, n_h, 4), dtype=np.float64) if n_h > 0 else None
    for t in range(n_t):
        sw, T6 = sph_model.compute_world_spheres(q_120hz[t], base_pose_w, finger_gap_m)
        all_sph[t] = sw
        if n_h > 0 and all_held is not None:
            all_held[t, :, :3] = held_local_spheres_l6[:, :3] @ T6[:3, :3].T + T6[:3, 3][None, :]
            all_held[t, :, 3] = held_local_spheres_l6[:, 3]

    # 每步每球扫掠膨胀半径严格由相邻 120 Hz 步间球心实际位移的一半推导
    pad_sph = np.zeros((n_t, n_s), dtype=np.float64)
    if n_t > 1:
        step_disp = np.linalg.norm(np.diff(all_sph[:, :, :3], axis=0), axis=2)
        pad_sph[:-1] = np.maximum(pad_sph[:-1], 0.5 * step_disp)
        pad_sph[1:] = np.maximum(pad_sph[1:], 0.5 * step_disp)

    # 一次性向量化调用真实公共 evaluate_spheres_against_esdf_volume！
    vol_all = evaluate_spheres_against_esdf_volume(
        esdf_grid,
        all_sph[:, :, :3].reshape(-1, 3),
        all_sph[:, :, 3].reshape(-1),
        swept_pad_m=pad_sph.reshape(-1),
        credibility_audit=cred_audit,
    )

    def _slice_stats(mask_1d: np.ndarray) -> dict[str, Any]:
        # 将 mask_1d (长度 n_s) 扩展到 (n_t, n_s) 展平
        m_full = np.tile(mask_1d, n_t)
        return {
            "total_sphere_evals": int(np.sum(m_full)),
            "vol_direct_overlap": int(np.sum(vol_all["vol_direct_overlap"][m_full])),
            "vol_swept_envelope_risk": int(np.sum(vol_all["vol_swept_envelope_risk"][m_full])),
            "vol_map_inconsistent": int(np.sum(vol_all["vol_map_inconsistent"][m_full])),
            "vol_unknown_in_bounds": int(np.sum(vol_all["vol_unknown_in_bounds"][m_full])),
            "vol_out_of_bounds": int(np.sum(vol_all["vol_out_of_bounds"][m_full])),
            "vol_known_free": int(np.sum(vol_all["vol_known_free"][m_full])),
            "diag_center_out_of_bounds": int(np.sum(~vol_all["center_in_bounds"][m_full])),
        }

    sparts = np.array(sph_model.sphere_parts)
    by_part: dict[str, Any] = {pname: _slice_stats(sparts == pname) for pname in REQUIRED_ROBOT_PARTS}

    # 逐连杆覆盖统计（精确纠正 link4 / link6 球心 vs 球体越界口径！）
    slinks = np.array(sph_model.sphere_link_names)
    by_link_coverage: dict[str, Any] = {}
    for ln in sorted(set(sph_model.sphere_link_names)):
        st_l = _slice_stats(slinks == ln)
        by_link_coverage[ln] = {
            "total": st_l["total_sphere_evals"],
            "center_oob": st_l["diag_center_out_of_bounds"],
            "volume_oob": st_l["vol_out_of_bounds"],
            "vol_direct_overlap": st_l["vol_direct_overlap"],
            "vol_known_free": st_l["vol_known_free"],
        }

    # 持物内接球同样调用真实公共 evaluate_spheres_against_esdf_volume
    if n_h > 0 and all_held is not None:
        pad_h = np.zeros((n_t, n_h), dtype=np.float64)
        if n_t > 1:
            hd = np.linalg.norm(np.diff(all_held[:, :, :3], axis=0), axis=2)
            pad_h[:-1] = np.maximum(pad_h[:-1], 0.5 * hd)
            pad_h[1:] = np.maximum(pad_h[1:], 0.5 * hd)
        by_part["held_object_spheres"] = _evaluate_spheres_volume_batch(
            centers_w=all_held[:, :, :3].reshape(-1, 3),
            radii_m=all_held[:, :, 3].reshape(-1),
            swept_pad_m=pad_h.reshape(-1),
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
        )
    else:
        by_part["held_object_spheres"] = None

    return {
        "verifier_method": "public::evaluate_spheres_against_esdf_volume",
        "n_120hz_steps": n_t,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "max_robot_sphere_step_mm": round(float(np.max(pad_sph) * 2.0 * 1000.0), 4) if n_t > 1 else 0.0,
        "by_part": by_part,
        "by_link_coverage": by_link_coverage,
    }


def evaluate_opening_stage_full_volume_and_geom(
    *,
    stage_name: str,
    q_fixed_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    opening_curve_mm: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    static_clearance_m: float,
    target_proxy_dict: Mapping[str, Any] | None,
    check_target_proxy_as_obstacle: bool,
    check_closing_sweep_envelope: bool,
    expected_start_mm: float,
    expected_end_mm: float,
    expected_direction: str,
) -> dict[str, Any]:
    """复核离散开度段（0_pre_opening / 3_closing）：同时包含 20C 几何+目标代理检查 与 公共球体积 B2 核验！"""
    # 1) 复用 20C 既有开度几何、曲线单调性、目标代理与扫掠包络核验（含 3 mm 自碰！）
    st20 = mod_20c.verify_discrete_opening_stage(
        stage_name=stage_name,
        q_fixed_rad=q_fixed_rad,
        base_pose_w=base_pose_w,
        opening_curve_mm=opening_curve_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=static_clearance_m,
        target_proxy_dict=target_proxy_dict,
        check_target_proxy_as_obstacle=check_target_proxy_as_obstacle,
        check_closing_sweep_envelope=check_closing_sweep_envelope,
        expected_start_mm=expected_start_mm,
        expected_end_mm=expected_end_mm,
        expected_direction=expected_direction,
        expected_map_version_hash=str(esdf_grid.map_version_hash()),
    )
    # 2) 用公共 evaluate_spheres_against_esdf_volume 对开度曲线每步执行球体积 B2 核验（带步间半步开度位移扫掠）
    curve = np.asarray(opening_curve_mm, dtype=np.float64).reshape(-1)
    n_c = int(len(curve))
    n_s = int(sph_model.num_spheres)
    all_sph = np.empty((n_c, n_s, 4), dtype=np.float64)
    for k in range(n_c):
        sw, _ = sph_model.compute_world_spheres(q_fixed_rad, base_pose_w, float(curve[k]) / 1000.0)
        all_sph[k] = sw
    pad_s = np.zeros((n_c, n_s), dtype=np.float64)
    if n_c > 1:
        dd = np.linalg.norm(np.diff(all_sph[:, :, :3], axis=0), axis=2)
        pad_s[:-1] = np.maximum(pad_s[:-1], 0.5 * dd)
        pad_s[1:] = np.maximum(pad_s[1:], 0.5 * dd)

    vol = evaluate_spheres_against_esdf_volume(
        esdf_grid,
        all_sph[:, :, :3].reshape(-1, 3),
        all_sph[:, :, 3].reshape(-1),
        swept_pad_m=pad_s.reshape(-1),
        credibility_audit=cred_audit,
    )
    sparts = np.array(sph_model.sphere_parts)
    by_part = {}
    for pname in REQUIRED_ROBOT_PARTS:
        mf = np.tile(sparts == pname, n_c)
        by_part[pname] = {
            "total_sphere_evals": int(np.sum(mf)),
            "vol_direct_overlap": int(np.sum(vol["vol_direct_overlap"][mf])),
            "vol_swept_envelope_risk": int(np.sum(vol["vol_swept_envelope_risk"][mf])),
            "vol_map_inconsistent": int(np.sum(vol["vol_map_inconsistent"][mf])),
            "vol_unknown_in_bounds": int(np.sum(vol["vol_unknown_in_bounds"][mf])),
            "vol_out_of_bounds": int(np.sum(vol["vol_out_of_bounds"][mf])),
            "vol_known_free": int(np.sum(vol["vol_known_free"][mf])),
        }
    return {
        "stage_name": stage_name,
        "n_curve_samples": n_c,
        "independent_geom_ok": bool(st20["independent_geom_ok"]),
        "geom_failure_reasons": list(st20.get("reasons") or []) if not st20["independent_geom_ok"] else [],
        "min_target_proxy_mm": st20.get("min_target_proxy_mm"),
        "b2_volume_by_part": by_part,
    }


def derive_verdict_strict_21d2(audit: Mapping[str, Any]) -> dict[str, Any]:
    """严格零漏放数据驱动裁决合成函数：
    任何必需阶段、开度 B2 证据、联合盒 SAT、必需部位、绑定或数值缺失/非有限 -> 一律判 INPUT_INVALID，绝不误放 LIMITED_OFFLINE_PASS！
    同时独立保留直接重叠（CONFIRMED_CONFLICT）与证据不足（INSUFFICIENT_EVIDENCE）两项标志。
    """
    input_errors: list[str] = []
    geom_errors: list[str] = []
    b2_direct_errors: list[str] = []
    b2_insufficient_errors: list[str] = []

    if not isinstance(audit, Mapping) or not audit:
        return {
            "final_status": STATUS_INPUT_INVALID,
            "independent_geom_ok": False,
            "has_b2_direct_conflict": False,
            "has_b2_insufficient_evidence": False,
            "input_errors": ["empty_or_non_mapping_audit"],
            "geom_errors": [],
            "b2_direct_errors": [],
            "b2_insufficient_errors": [],
            "all_veto_reasons": ["empty_or_non_mapping_audit"],
            "eligible_for_physical_submission": False,
        }

    # 1) 完整性与非有限性必检（彻底堵死 per_segment={}、缺 SAT、缺部位、缺开度 B2、含 NaN 的漏放！）
    early_rej_flag = bool(audit.get("early_rejected_incomplete") is True)
    declared_untested = set(audit.get("untested_segments_due_to_early_reject") or []) if early_rej_flag else set()
    if audit.get("input_binding_ok") is not True:
        input_errors.append(f"input_binding_failed({audit.get('input_binding_errors')})")
    if not str(audit.get("map_version_hash") or "").strip():
        input_errors.append("missing_map_version_hash")
    if audit.get("skipped_via_points") != 0:
        input_errors.append(f"skipped_via_points_nonzero({audit.get('skipped_via_points')!r})")
    if audit.get("union_box_audited") is not True and not (early_rej_flag and any(s in declared_untested for s in REQUIRED_HELD_SEGMENTS)):
        input_errors.append("missing_union_box_audit")

    # 2) 19D 底盘、关节限位、出界、外抬高度、进指替代检查
    if audit.get("base_19d_external_ok") is not True:
        if audit.get("base_19d_external_ok") is False:
            geom_errors.append("base_19d_external_static_conflict")
        else:
            input_errors.append("missing_base_19d_external_audit")
    if audit.get("joint_limits_ok") is not True:
        if audit.get("joint_limits_ok") is False:
            geom_errors.append("joint_comfort_or_hw_limit_violation")
        else:
            input_errors.append("missing_joint_limits_audit")
    if audit.get("extract_4way_exit_ok") is not True:
        if audit.get("extract_4way_exit_ok") is False:
            geom_errors.append("shelf_extract_4way_exit_failed")
        elif not (early_rej_flag and "shelf_extract" in declared_untested):
            input_errors.append("missing_extract_4way_exit_audit")
    if audit.get("post_lift_height_ok") is not True:
        if audit.get("post_lift_height_ok") is False:
            geom_errors.append("post_lift_height_below_100mm")
        elif not (early_rej_flag and "post_lift" in declared_untested):
            input_errors.append("missing_post_lift_height_audit")
    if audit.get("approach_alternative_check_ok") is not True:
        if audit.get("approach_alternative_check_ok") is False:
            geom_errors.append("approach_palm_or_pointcloud_collision")
        elif not (early_rej_flag and "approach_linear" in declared_untested):
            input_errors.append("missing_approach_alternative_check")

    # 3) 两段开度检查（含几何 + 公共球体积 B2 证据！）
    open_stages = audit.get("opening_stages")
    if not isinstance(open_stages, Mapping):
        input_errors.append("missing_opening_stages_dict")
    else:
        for osn in REQUIRED_OPENING_STAGES:
            osrec = open_stages.get(osn)
            if not isinstance(osrec, Mapping):
                input_errors.append(f"missing_opening_stage({osn})")
                continue
            if osrec.get("independent_geom_ok") is not True:
                geom_errors.append(f"{osn}:opening_geom_failed({osrec.get('geom_failure_reasons')})")
            obp = osrec.get("b2_volume_by_part")
            if not isinstance(obp, Mapping):
                input_errors.append(f"missing_opening_b2_volume({osn})")
            else:
                for pname in REQUIRED_ROBOT_PARTS:
                    pr = obp.get(pname)
                    if not isinstance(pr, Mapping) or int(pr.get("total_sphere_evals", 0)) <= 0:
                        input_errors.append(f"missing_opening_b2_part({osn}:{pname})")
                        continue
                    if int(pr["vol_direct_overlap"]) > 0:
                        b2_direct_errors.append(f"{osn}:vol_{pname}_direct_overlap({pr['vol_direct_overlap']})")
                    if int(pr["vol_swept_envelope_risk"]) > 0:
                        b2_insufficient_errors.append(f"{osn}:vol_{pname}_swept_risk({pr['vol_swept_envelope_risk']})")
                    if int(pr["vol_map_inconsistent"]) > 0:
                        b2_insufficient_errors.append(f"{osn}:vol_{pname}_inconsistent({pr['vol_map_inconsistent']})")
                    if int(pr["vol_unknown_in_bounds"]) > 0:
                        b2_insufficient_errors.append(f"{osn}:vol_{pname}_unknown({pr['vol_unknown_in_bounds']})")
                    if int(pr["vol_out_of_bounds"]) > 0:
                        b2_insufficient_errors.append(f"{osn}:vol_{pname}_outside_grid({pr['vol_out_of_bounds']})")

    # 4) 全部 5 个运动段（缺任意段、缺部位、缺 3 持物段联合盒 SAT 或关键数值非有限均判 INPUT_INVALID！
    # 若显式标记 early_rejected_incomplete=True 且已测段检出确定性冲突，允许将未测段列于 untested_segments 而归因到 GEOMETRY_CONFLICT/CONFIRMED_CONFLICT；但严禁无确定性冲突就给出 PASS！）
    per_seg = audit.get("per_segment")
    if not isinstance(per_seg, Mapping) or not per_seg:
        input_errors.append("missing_or_empty_per_segment")
    else:
        for sn in REQUIRED_MOTION_SEGMENTS:
            srec = per_seg.get(sn)
            if not isinstance(srec, Mapping):
                if early_rej_flag and sn in declared_untested:
                    continue
                input_errors.append(f"missing_motion_segment({sn})")
                continue
            if int(srec.get("n_120hz_points", 0)) < 2:
                input_errors.append(f"invalid_120hz_point_count({sn})")
            for num_k in ("min_arm_static_mm", "min_self_mm"):
                v_num = srec.get(num_k)
                if not (isinstance(v_num, (int, float)) and not isinstance(v_num, bool) and math.isfinite(float(v_num))):
                    input_errors.append(f"nonfinite_or_missing_{num_k}({sn})")
            if srec.get("full_120hz_static_self_ok") is not True:
                geom_errors.append(f"{sn}:static_or_self_3mm_conflict")
            if sn == "free_to_pregrasp" and srec.get("target_proxy_avoidance_ok") is not True:
                if srec.get("target_proxy_avoidance_ok") is False:
                    geom_errors.append("free_to_pregrasp:predicted_target_proxy_collision")
                else:
                    input_errors.append("missing_free_to_pregrasp_target_proxy_check")
            if sn in REQUIRED_HELD_SEGMENTS:
                if srec.get("union_box_static_ok") is not True:
                    if srec.get("union_box_static_ok") is False:
                        geom_errors.append(f"{sn}:union_box_static_or_support_conflict")
                    else:
                        input_errors.append(f"missing_union_box_static_check({sn})")

            # 公共球体积 4 部位必齐
            sph_vol = srec.get("full_120hz_b2_volume")
            if not isinstance(sph_vol, Mapping) or not isinstance(sph_vol.get("by_part"), Mapping):
                input_errors.append(f"missing_b2_volume_audit({sn})")
            else:
                bp = sph_vol["by_part"]
                req_parts = (*REQUIRED_ROBOT_PARTS, "held_object_spheres") if sn in REQUIRED_HELD_SEGMENTS else REQUIRED_ROBOT_PARTS
                for pname in req_parts:
                    pr = bp.get(pname)
                    if not isinstance(pr, Mapping) or int(pr.get("total_sphere_evals", 0)) <= 0:
                        input_errors.append(f"missing_b2_volume_part({sn}:{pname})")
                        continue
                    if int(pr["vol_direct_overlap"]) > 0:
                        b2_direct_errors.append(f"{sn}:vol_{pname}_direct_overlap({pr['vol_direct_overlap']})")
                    if int(pr["vol_swept_envelope_risk"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:vol_{pname}_swept_risk({pr['vol_swept_envelope_risk']})")
                    if int(pr["vol_map_inconsistent"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:vol_{pname}_inconsistent({pr['vol_map_inconsistent']})")
                    if int(pr["vol_unknown_in_bounds"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:vol_{pname}_unknown({pr['vol_unknown_in_bounds']})")
                    if int(pr["vol_out_of_bounds"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:vol_{pname}_outside_grid({pr['vol_out_of_bounds']})")

            # 三段持物联合盒 15 轴 SAT 必齐（绝不降级为 INSUFFICIENT_EVIDENCE！）
            if sn in REQUIRED_HELD_SEGMENTS:
                usat = srec.get("full_120hz_union_box_sat")
                if not isinstance(usat, Mapping) or int(usat.get("n_120hz_steps", 0)) < 2:
                    input_errors.append(f"missing_union_box_sat({sn})")
                else:
                    if int(usat["direct_overlap_steps"]) > 0:
                        b2_direct_errors.append(f"{sn}:union_box_b2_direct_overlap({usat['direct_overlap_steps']}/{usat['n_120hz_steps']})")
                    if int(usat["swept_extra_overlap_steps"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:union_box_b2_swept_risk({usat['swept_extra_overlap_steps']}/{usat['n_120hz_steps']})")
                    if int(usat["inconsistent_steps"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:union_box_b2_inconsistent({usat['inconsistent_steps']}/{usat['n_120hz_steps']})")
                    if int(usat["unknown_steps"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:union_box_b2_unknown({usat['unknown_steps']}/{usat['n_120hz_steps']})")
                    if int(usat["out_of_bounds_steps"]) > 0:
                        b2_insufficient_errors.append(f"{sn}:union_box_b2_outside_grid({usat['out_of_bounds_steps']}/{usat['n_120hz_steps']})")

    if early_rej_flag and (not geom_errors) and (not b2_direct_errors):
        input_errors.append("early_rejected_incomplete_without_deterministic_conflict")

    all_vetos = input_errors + geom_errors + b2_direct_errors + b2_insufficient_errors
    has_direct = len(b2_direct_errors) > 0
    has_insuff = len(b2_insufficient_errors) > 0

    if input_errors:
        final_status = STATUS_INPUT_INVALID
    elif geom_errors:
        final_status = "GEOMETRY_CONFLICT"
    elif has_direct:
        final_status = STATUS_CONFIRMED_CONFLICT
    elif has_insuff:
        final_status = STATUS_INSUFFICIENT_EVIDENCE
    else:
        final_status = STATUS_LIMITED_OFFLINE_PASS

    return {
        "final_status": final_status,
        "independent_geom_ok": bool((not input_errors) and (not geom_errors)),
        "has_b2_direct_conflict": has_direct,
        "has_b2_insufficient_evidence": has_insuff,
        "input_errors": input_errors,
        "geom_errors": geom_errors,
        "b2_direct_errors": b2_direct_errors,
        "b2_insufficient_errors": b2_insufficient_errors,
        "n_veto_reasons": len(all_vetos),
        "all_veto_reasons": all_vetos,
        "eligible_for_physical_submission": False,
    }


def compile_and_verify_unified_plan_21d2(
    *,
    plan_id: str,
    source_mode: str,
    group_key: str,
    candidate_id: str,
    selected_flip_180: bool,
    path_compilation_mode: str,
    raw_segments: Mapping[str, np.ndarray],
    open_pre_mm: np.ndarray,
    open_close_mm: np.ndarray,
    held_T_link6_obj: np.ndarray,
    held_local_min_m: np.ndarray,
    held_local_max_m: np.ndarray,
    target_spec,
    target_T: np.ndarray,
    target_proxy_dict: Mapping[str, Any],
    target_points_w: np.ndarray,
    grasp: GraspPose6D | None,
    obs_corrected: Any | None,
    validator: UsdCollisionValidator,
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float,
    map_key: str,
    target_proxy_sha256: str,
    input_binding_ok: bool = True,
    input_binding_errors: Sequence[str] = (),
    apply_fixed_dp_simplify: bool = False,
    expected_saved_kept_indices: Mapping[str, Sequence[int]] | None = None,
    allow_mock_dispatch_if_limited_pass: bool = False,
    early_reject_on_deterministic_conflict: bool = False,
    eval_grid_mode: str = "full_120hz",
) -> dict[str, Any]:
    """统一单一计划编译器 + 完整 120 Hz 球体积/20C/20D/19D 独立核验器 + 独立凭证签发器。

    关键顺序：
    1. 先确定最终规范化载荷（可选固定 DP 简化 -> 经 `mod_21a_plan._build_stage_entries` 生成最终待执行四舍五入航点与双单位开度曲线）；
    2. 再直接从该规范化载荷取回最终航点表与开度曲线，生成全量 120 Hz 命令序列并运行完整独立核验；
    3. 按纯数据驱动 `derive_verdict_strict_21d2` 填入标准 `verification_gate` 字段并签发独立凭证，保证 0 格式错！
    """
    t_all0 = time.perf_counter()
    vcfg = PregraspSafetyVerifierConfig()

    # 1) 构造最终待执行分段（可选固定 DP 简化，不依赖旧索引）
    final_segs_in: dict[str, np.ndarray] = {}
    kept_indices_map: dict[str, list[int]] = {}
    for sn in REQUIRED_MOTION_SEGMENTS:
        q_raw = np.asarray(raw_segments[sn], dtype=np.float64).reshape(-1, 6)
        if apply_fixed_dp_simplify:
            q_s, idxs = mod_21b2.simplify_segment_fixed_rule(q_raw)
            if expected_saved_kept_indices is not None and sn in expected_saved_kept_indices:
                if list(idxs) != list(expected_saved_kept_indices[sn]):
                    raise ValueError(f"Saved kept indices mismatch for {plan_id}/{sn}: {idxs} vs {expected_saved_kept_indices[sn]}")
            final_segs_in[sn] = q_s
            kept_indices_map[sn] = list(idxs)
        else:
            final_segs_in[sn] = q_raw
            kept_indices_map[sn] = list(range(len(q_raw)))

    # 2) 先生成规范化 stages 载荷（确保核验对象与最终下发字节 100% 一致，含四舍五入！）
    stages = mod_21a_plan._build_stage_entries(
        open_pre_mm=open_pre_mm,
        open_close_mm=open_close_mm,
        segs=final_segs_in,
        shelf_front_edge_x_m=0.90,
        transit_speed_rad_s=0.85,
        approach_speed_rad_s=0.35,
        lift_speed_rad_s=0.35,
    )
    # 方式 B 闭合阶段 timeout_s=None（保持与 21A/21B/21D1 兼容；21A 校验不要求 timeout_s 非空）
    for st in stages:
        if st["stage_id"] == "3_closing":
            st["timeout_s"] = None

    # 从最终规范化 stages 中读回真实待执行航点与开度曲线进行重核！
    stage_by_id = {st["stage_id"]: st for st in stages}
    norm_segs = {
        "free_to_pregrasp": np.asarray(stage_by_id["1_free_to_pregrasp"]["waypoints_rad"], dtype=np.float64),
        "approach_linear": np.asarray(stage_by_id["2_approach_linear"]["waypoints_rad"], dtype=np.float64),
        "micro_lift": np.asarray(stage_by_id["4_micro_lift"]["waypoints_rad"], dtype=np.float64),
        "shelf_extract": np.asarray(stage_by_id["5_shelf_extract"]["waypoints_rad"], dtype=np.float64),
        "post_lift": np.asarray(stage_by_id["6_post_lift"]["waypoints_rad"], dtype=np.float64),
    }
    norm_pre_mm = np.asarray(stage_by_id["0_pre_opening"]["opening_mm_curve"], dtype=np.float64)
    norm_close_mm = np.asarray(stage_by_id["3_closing"]["opening_mm_curve"], dtype=np.float64)
    pre_gap_m = float(norm_pre_mm[-1]) / 1000.0
    grasp_gap_m = float(norm_close_mm[-1]) / 1000.0

    # 3) 构造物体系联合持物盒（原参考盒 ∪ 全部有限预测点）
    pts_w = np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3)
    pts_w = pts_w[np.all(np.isfinite(pts_w), axis=1)]
    if len(pts_w) > 0:
        local_pts = (pts_w - target_T[:3, 3][None, :]) @ target_T[:3, :3]
        union_lmin = np.minimum(held_local_min_m, local_pts.min(axis=0))
        union_lmax = np.maximum(held_local_max_m, local_pts.max(axis=0))
    else:
        local_pts = np.zeros((0, 3), dtype=np.float64)
        union_lmin = np.asarray(held_local_min_m, dtype=np.float64).copy()
        union_lmax = np.asarray(held_local_max_m, dtype=np.float64).copy()
    held_union_spec = HeldObjectSpec(
        name=f"{target_spec.name}_union",
        local_min=tuple(float(v) for v in union_lmin),
        local_max=tuple(float(v) for v in union_lmax),
        T_link6_obj=held_T_link6_obj,
    )
    raw_hs = mod_20c.compute_held_object_spheres_in_link6(
        held_union_spec.local_min, held_union_spec.local_max, held_union_spec.T_link6_obj, bottom_trim_m=0.0
    )
    held_union_spheres_l6 = raw_hs[raw_hs[:, 3] > 0.0]

    # 4) 19D 固定底盘 6 形状外部静态校验
    base_ext_res = mod_20c.check_fixed_base_external_static_separated(
        base_pose_w=f1_base_pose, static_fixture_shapes=static_fixture_shapes
    )

    # 5) 两段开度完整核验（几何 + 预测目标代理 + 公共球体积 B2）
    open_pre_audit = evaluate_opening_stage_full_volume_and_geom(
        stage_name="0_pre_opening",
        q_fixed_rad=f1_q_actual,
        base_pose_w=f1_base_pose,
        opening_curve_mm=norm_pre_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=0.002,
        target_proxy_dict=target_proxy_dict,
        check_target_proxy_as_obstacle=True,
        check_closing_sweep_envelope=False,
        expected_start_mm=float(f1_opening_m) * 1000.0,
        expected_end_mm=float(norm_pre_mm[-1]),
        expected_direction="monotonic",
    )
    open_close_audit = evaluate_opening_stage_full_volume_and_geom(
        stage_name="3_closing",
        q_fixed_rad=norm_segs["approach_linear"][-1],
        base_pose_w=f1_base_pose,
        opening_curve_mm=norm_close_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=0.003,
        target_proxy_dict=None,
        check_target_proxy_as_obstacle=False,
        check_closing_sweep_envelope=True,
        expected_start_mm=float(norm_pre_mm[-1]),
        expected_end_mm=float(norm_close_mm[-1]),
        expected_direction="closing",
    )

    # 6) 5 个运动段全量 120 Hz 完整独立核验
    comfort_lim = get_joint_limits_rad("comfort")
    hw_lim = get_joint_limits_rad("raw_hw_offline_diag_only")
    static_boxes = [(str(s["path"]), mod_20c.world_box(s, {}), float(np.linalg.norm(mod_20c.world_box(s, {})[2]))) for s in validator.scene_shapes]
    T_t_proxy = np.asarray(target_proxy_dict["world_pose_4x4"], dtype=np.float64).reshape(4, 4)
    dims_t_proxy = np.maximum(np.asarray(target_proxy_dict["size_xyz"], dtype=np.float64).reshape(3), 0.008)
    t_proxy_obb = (T_t_proxy[:3, 3], T_t_proxy[:3, :3], 0.5 * dims_t_proxy)

    per_seg_out: dict[str, Any] = {}
    full_120hz_map: dict[str, np.ndarray] = {}
    total_120hz_ticks = 0
    total_skipped_via = 0
    all_joint_lim_ok = True
    prev_q = np.asarray(f1_q_actual, dtype=np.float64).reshape(6)
    early_rejected = False
    untested_segments: list[str] = []

    for sn in REQUIRED_MOTION_SEGMENTS:
        if early_rejected:
            untested_segments.append(sn)
            continue
        q_s = norm_segs[sn]
        spd = mod_21c2.SEGMENT_SPEEDS_RAD_S[sn]
        clr_m = mod_21c2.SEGMENT_CLEARANCES_M[sn]
        q_120hz_true, via_indices_true = mod_21c2.generate_full_120hz_arm_sequence(q_s, speed_rad_s=spd)
        total_120hz_ticks += len(q_120hz_true) - 1
        if eval_grid_mode == "full_120hz":
            q_120hz = q_120hz_true
            via_indices = via_indices_true
        elif eval_grid_mode == "all_waypoints_plus_midpoints":
            # 100% 保留原稠密全部转折航点与每段中点（0 跳过转折点），并仍以真实 ArmTargetState 记录完整命令步数
            pts_m = [q_s[0]]
            via_indices = [0]
            for j in range(len(q_s) - 1):
                pts_m.append(0.5 * (q_s[j] + q_s[j + 1]))
                pts_m.append(q_s[j + 1])
                via_indices.append(len(pts_m) - 1)
            q_120hz = np.asarray(pts_m, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported eval_grid_mode={eval_grid_mode!r}")
        full_120hz_map[sn] = q_120hz

        skipped_via = len(set(via_indices) - set(range(len(q_120hz))))
        total_skipped_via += skipped_via

        seam_err_rad = float(np.max(np.abs(q_120hz[0] - prev_q)))
        lim_ok = bool(
            np.all(q_120hz >= comfort_lim[None, :, 0] - 1e-6)
            and np.all(q_120hz <= comfort_lim[None, :, 1] + 1e-6)
            and np.all(q_120hz >= hw_lim[None, :, 0] - 1e-6)
            and np.all(q_120hz <= hw_lim[None, :, 1] + 1e-6)
            and seam_err_rad <= 1e-3
        )
        if not lim_ok:
            all_joint_lim_ok = False

        use_held = sn in REQUIRED_HELD_SEGMENTS
        gap_m = grasp_gap_m if use_held else pre_gap_m
        min_arm_static_m = float("inf")
        min_self_m = float("inf")
        min_held_non_sup_m = float("inf")
        min_held_sup_m = float("inf")
        end_held_sup_m = float("nan")
        min_target_proxy_m = float("inf")
        static_self_ok = True
        union_static_ok = True if use_held else None
        target_proxy_ok = True if sn == "free_to_pregrasp" else None

        for t in range(len(q_120hz)):
            ck = mod_20c._check_arm_static_self_and_held_single(
                validator=validator,
                static_boxes=static_boxes,
                base_pose_w=f1_base_pose,
                q_rad=q_120hz[t],
                finger_gap_m=gap_m,
                static_clearance_m=clr_m,
                self_clearance_m=SELF_CLEARANCE_M_20C,  # 严格恢复 3 mm 自碰！
                held_object=held_union_spec if use_held else None,
            )
            min_arm_static_m = min(min_arm_static_m, ck["min_arm_static_m"])
            min_self_m = min(min_self_m, ck["min_self_m"])
            if not (ck["arm_static_ok"] and ck["self_ok"]):
                static_self_ok = False
            if use_held:
                min_held_non_sup_m = min(min_held_non_sup_m, ck["min_held_non_support_m"])
                min_held_sup_m = min(min_held_sup_m, ck["min_held_support_m"])
                if t == len(q_120hz) - 1:
                    end_held_sup_m = ck["min_held_support_m"]
                if ck["min_held_non_support_m"] < clr_m:
                    union_static_ok = False
                if sn == "micro_lift":
                    if ck["min_held_support_m"] < -0.0005:
                        union_static_ok = False
                else:
                    if ck["min_held_support_m"] < clr_m:
                        union_static_ok = False
            if sn == "free_to_pregrasp":
                # 恢复 20C：free_to_pregrasp 全量 120 Hz 预测目标代理避碰检查（与 exp20c L561-568 完全同口径）
                sw_t, _ = sph_model.compute_world_spheres(q_120hz[t], f1_base_pose, gap_m)
                rel_t = (sw_t[:, :3] - T_t_proxy[:3, 3][None, :]) @ T_t_proxy[:3, :3]
                sdf_t = exact_aabb_sdf(rel_t, (0.0, 0.0, 0.0), dims_t_proxy) - sw_t[:, 3]
                mt = float(np.min(sdf_t))
                min_target_proxy_m = min(min_target_proxy_m, mt)
                if mt < -1e-9:
                    target_proxy_ok = False

        # 恢复 20C：micro_lift 末态必须实际离开支撑面 >= 3.0 mm（且允许起离处 0.0 mm）
        if sn == "micro_lift" and (not math.isfinite(end_held_sup_m) or end_held_sup_m < 0.003):
            union_static_ok = False

        # 真实公共 evaluate_spheres_against_esdf_volume 全量 120 Hz 核验！
        vol_b2 = evaluate_full_120hz_spheres_with_public_volume(
            q_120hz=q_120hz,
            base_pose_w=f1_base_pose,
            finger_gap_m=gap_m,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            held_local_spheres_l6=held_union_spheres_l6 if use_held else None,
        )

        # 三段持物联合盒全量 120 Hz 精确 15 轴 SAT + 步间位移扫掠膨胀
        union_sat = None
        if use_held:
            union_sat = mod_21c2.evaluate_union_box_sat_on_full_120hz(
                q_120hz=q_120hz,
                base_pose_w=f1_base_pose,
                validator=validator,
                held_T_link6_obj=held_T_link6_obj,
                union_lmin=union_lmin,
                union_lmax=union_lmax,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
            )

        prev_q = q_120hz[-1]
        per_seg_out[sn] = {
            "n_waypoints": int(len(q_s)),
            "n_120hz_points": int(len(q_120hz_true)),
            "n_evaluated_points": int(len(q_120hz)),
            "eval_grid_mode": eval_grid_mode,
            "n_120hz_ticks": int(len(q_120hz_true) - 1),
            "cmd_gen_duration_s": round((len(q_120hz_true) - 1) / 120.0, 4),
            "kept_indices": kept_indices_map[sn],
            "via_step_indices": via_indices,
            "skipped_via_points": int(skipped_via),
            "seam_err_rad": round(seam_err_rad, 8),
            "joint_limit_ok": lim_ok,
            "self_clearance_threshold_mm": round(SELF_CLEARANCE_M_20C * 1000.0, 2),
            "full_120hz_static_self_ok": static_self_ok,
            "min_arm_static_mm": round(min_arm_static_m * 1000.0, 4),
            "min_self_mm": round(min_self_m * 1000.0, 4),
            "target_proxy_avoidance_ok": target_proxy_ok,
            "min_target_proxy_mm": round(min_target_proxy_m * 1000.0, 3) if sn == "free_to_pregrasp" else None,
            "union_box_static_ok": union_static_ok,
            "min_held_union_non_support_mm": round(min_held_non_sup_m * 1000.0, 4) if use_held else None,
            "min_held_union_support_mm": round(min_held_sup_m * 1000.0, 4) if use_held else None,
            "end_held_union_support_mm": round(end_held_sup_m * 1000.0, 4) if (use_held and math.isfinite(end_held_sup_m)) else None,
            "full_120hz_b2_volume": vol_b2,
            "full_120hz_union_box_sat": union_sat,
        }

        if early_reject_on_deterministic_conflict:
            has_det_conflict = (not static_self_ok) or (target_proxy_ok is False) or (union_static_ok is False) or (union_sat is not None and union_sat["direct_overlap_steps"] > 0)
            if has_det_conflict:
                early_rejected = True

    # 7) 恢复 20C/20D：2_approach_linear 进指掌部 OBB 与在线目标点云替代检查（覆盖全量 120 Hz 进指序列！）
    approach_alt: dict[str, Any] = {"evaluated": False}
    if "approach_linear" in full_120hz_map:
        q_app_120 = full_120hz_map["approach_linear"]
        min_palm_mm = float("inf")
        fh = np.asarray(FINGER_BOX_HALF_XYZ_M, dtype=np.float64)
        fz = float(PARALLEL_FINGER_CENTER_Z_M)
        finger_cloud_hits_max = 0
        for qa in q_app_120:
            T6a = validator.link6_world_pose(f1_base_pose, qa)
            palm_box = (T6a[:3, 3] + T6a[:3, :3] @ LINK6_COLLIDER_CENTER, T6a[:3, :3], LINK6_COLLIDER_HALF)
            min_palm_mm = min(min_palm_mm, float(_fast_box_separation(palm_box, t_proxy_obb) * 1000.0))
            if len(pts_w) > 0:
                loc_p = (pts_w - T6a[:3, 3][None, :]) @ T6a[:3, :3]
                in_pad = (
                    (np.abs(loc_p[:, 0]) <= fh[0])
                    & (np.abs(loc_p[:, 2] - fz) <= fh[2])
                    & (np.abs(loc_p[:, 1]) >= 0.5 * pre_gap_m)
                    & (np.abs(loc_p[:, 1]) <= 0.5 * pre_gap_m + 2.0 * fh[1])
                )
                finger_cloud_hits_max = max(finger_cloud_hits_max, int(np.count_nonzero(in_pad)))
        online_col_ok = True
        online_col_meta: dict[str, Any] = {"checked_via": "finger_pad_120hz_direct_cloud_and_palm_obb"}
        if grasp is not None and obs_corrected is not None:
            oc = mod_20c.check_adapted_grasp_online_collisions(grasp, obs_corrected, allowed_flips=(bool(selected_flip_180),))
            online_col_ok = bool(oc["ok"])
            online_col_meta = {
                "checked_via": "20c_check_adapted_grasp_online_collisions+120hz_finger_cloud",
                "palm_target_hits": int(oc["palm_target_hits"]),
                "finger_approach_target_hits": int(oc["finger_approach_target_hits"]),
                "expected_clamping_target_points": int(oc["expected_clamping_target_points"]),
            }
        alt_ok = bool(online_col_ok and min_palm_mm >= 1.0 and finger_cloud_hits_max == 0)
        approach_alt = {
            "evaluated": True,
            "alternative_check_ok": alt_ok,
            "min_palm_to_target_obb_120hz_mm": round(min_palm_mm, 3),
            "max_preopen_finger_pad_cloud_hits_120hz": finger_cloud_hits_max,
            **online_col_meta,
        }

    # 8) 抽出末 4 口径出界 + 外抬末 >= 100 mm 抬升核验
    extract_exit_ok = None
    extract_exit_mm: dict[str, float] | None = None
    post_lift_ok = None
    post_lift_dz_mm = None
    if "shelf_extract" in full_120hz_map and "micro_lift" in full_120hz_map and "post_lift" in full_120hz_map:
        T6_ext = validator.link6_world_pose(f1_base_pose, full_120hz_map["shelf_extract"][-1])
        T_obj_ext = T6_ext @ held_T_link6_obj
        ref_c = np.asarray(list(product(*zip(held_local_min_m.tolist(), held_local_max_m.tolist()))), dtype=np.float64)
        uni_c = np.asarray(list(product(*zip(union_lmin.tolist(), union_lmax.tolist()))), dtype=np.float64)
        ref_w = ref_c @ T_obj_ext[:3, :3].T + T_obj_ext[:3, 3][None, :]
        uni_w = uni_c @ T_obj_ext[:3, :3].T + T_obj_ext[:3, 3][None, :]
        q_ow = _rotmat_to_wxyz(T_obj_ext[:3, :3])
        ex_cyl = round((0.90 - float(object_world_max_x(target_spec, T_obj_ext[:3, 3], q_ow))) * 1000.0, 3)
        ex_ref = round((0.90 - float(np.max(ref_w[:, 0]))) * 1000.0, 3)
        ex_uni = round((0.90 - float(np.max(uni_w[:, 0]))) * 1000.0, 3)
        ex_pts = round((0.90 - float(np.max((local_pts @ T_obj_ext[:3, :3].T + T_obj_ext[:3, 3][None, :])[:, 0]))) * 1000.0, 3) if len(local_pts) > 0 else ex_uni
        extract_exit_mm = {"cylinder_proxy_mm": ex_cyl, "ref_box_mm": ex_ref, "union_box_mm": ex_uni, "all_pred_points_mm": ex_pts}
        extract_exit_ok = bool(ex_cyl > 0.0 and ex_ref > 0.0 and ex_uni > 0.0 and ex_pts > 0.0)

        T_obj_ml0 = validator.link6_world_pose(f1_base_pose, full_120hz_map["micro_lift"][0]) @ held_T_link6_obj
        T_obj_pl1 = validator.link6_world_pose(f1_base_pose, full_120hz_map["post_lift"][-1]) @ held_T_link6_obj
        post_lift_dz_mm = round(float(T_obj_pl1[2, 3] - T_obj_ml0[2, 3]) * 1000.0, 3)
        post_lift_ok = bool(post_lift_dz_mm >= float(LIFT_SUCCESS_MIN_DZ_M) * 1000.0 - 0.5)

    # 9) 汇总全量逐连杆覆盖（纠正地图尺寸 0.80×0.80×0.60 m 与 link4/link6 实测！）
    grid_dims_m = [round(float(n * esdf_grid.voxel_size_m), 4) for n in esdf_grid.shape_xyz]
    agg_link_cov: dict[str, dict[str, int]] = {}
    for sn, srec in per_seg_out.items():
        for ln, lrow in srec["full_120hz_b2_volume"]["by_link_coverage"].items():
            cur = agg_link_cov.setdefault(ln, {"total": 0, "center_oob": 0, "volume_oob": 0, "vol_direct_overlap": 0, "vol_known_free": 0})
            for k in cur:
                cur[k] += int(lrow[k])

    audit_obj = {
        "plan_id": plan_id,
        "group_key": group_key,
        "candidate_id": candidate_id,
        "map_key": map_key,
        "map_version_hash": str(esdf_grid.map_version_hash()),
        "map_dimensions_xyz_m": grid_dims_m,
        "input_binding_ok": bool(input_binding_ok),
        "input_binding_errors": list(input_binding_errors),
        "early_rejected_incomplete": early_rejected,
        "untested_segments_due_to_early_reject": untested_segments,
        "skipped_via_points": total_skipped_via,
        "union_box_audited": (not early_rejected),
        "joint_limits_ok": all_joint_lim_ok,
        "base_19d_external_ok": bool(base_ext_res["base_external_ok"]),
        "base_19d_min_clearance_mm": base_ext_res["min_base_external_clearance_mm"],
        "approach_alternative_check_ok": approach_alt.get("alternative_check_ok"),
        "approach_alternative_check": approach_alt,
        "extract_4way_exit_ok": extract_exit_ok,
        "extract_exit_clearances_mm": extract_exit_mm,
        "post_lift_height_ok": post_lift_ok,
        "post_lift_dz_mm": post_lift_dz_mm,
        "opening_stages": {"0_pre_opening": open_pre_audit, "3_closing": open_close_audit},
        "per_segment": per_seg_out,
        "link_volume_coverage_totals": agg_link_cov,
        "total_120hz_cmd_ticks": total_120hz_ticks,
        "arm_target_state_120hz_cmd_gen_s": round(total_120hz_ticks / 120.0, 4),
        "verify_wall_s": round(time.perf_counter() - t_all0, 3),
    }

    # 10) 纯数据驱动严格裁决
    verdict = derive_verdict_strict_21d2(audit_obj)

    # 11) 组装严格合规的 exp21a_verified_execution_plan_v1 载荷 + 独立核验凭证（零格式错！）
    ml_sat = (per_seg_out.get("micro_lift") or {}).get("full_120hz_union_box_sat")
    ext_sat = (per_seg_out.get("shelf_extract") or {}).get("full_120hz_union_box_sat")
    post_sat = (per_seg_out.get("post_lift") or {}).get("full_120hz_union_box_sat")
    union_summary = {
        "micro_lift_direct_overlap_samples": int(ml_sat["direct_overlap_steps"]) if ml_sat else 0,
        "extract_direct_overlap_samples": int(ext_sat["direct_overlap_steps"]) if ext_sat else 0,
        "shelf_extract_direct_overlap_samples": int(ext_sat["direct_overlap_steps"]) if ext_sat else 0,
        "post_lift_direct_overlap_samples": int(post_sat["direct_overlap_steps"]) if post_sat else 0,
        "micro_lift_unknown_samples": int(ml_sat["unknown_steps"]) if ml_sat else 0,
        "extract_unknown_samples": int(ext_sat["unknown_steps"]) if ext_sat else 0,
        "shelf_extract_unknown_samples": int(ext_sat["unknown_steps"]) if ext_sat else 0,
        "post_lift_unknown_samples": int(post_sat["unknown_steps"]) if post_sat else 0,
    }
    allow_mock = bool(allow_mock_dispatch_if_limited_pass and verdict["final_status"] == STATUS_LIMITED_OFFLINE_PASS and source_mode == "synthetic_fixture_offline_only")

    plan_dict: dict[str, Any] = {
        "schema": "exp21a_verified_execution_plan_v1",
        "plan_id": plan_id,
        "source_mode": source_mode,
        "group_key": group_key,
        "candidate_id": candidate_id,
        "selected_flip_180": bool(selected_flip_180),
        "retract_mode": "shelf_extract",  # 严格遵循 21A/21B/21D 唯一合法货架退出模式，零格式错！
        "shelf_front_edge_x_m": 0.90,
        "base_pose_w": [round(float(v), 7) for v in f1_base_pose],
        "f1_q_start_rad": [round(float(v), 7) for v in f1_q_actual.tolist()],
        "start_opening_mm": round(float(f1_opening_m) * 1000.0, 4),
        "target_proxy_sha256": str(target_proxy_sha256),
        "map_key": str(map_key),
        "map_version_hash": str(esdf_grid.map_version_hash()),
        "path_compilation_mode": str(path_compilation_mode),
        "verifier_config": mod_21a_plan._verifier_config_snapshot(vcfg),
        "stages": stages,
        "verification_gate": {
            "verified_on_final_dispatched_waypoints": True,
            "final_geom_ok": bool(verdict["independent_geom_ok"]),
            "final_perception_b2_status": str(verdict["final_status"]),
            "has_b2_direct_conflict": bool(verdict["has_b2_direct_conflict"]),
            "has_b2_insufficient_evidence": bool(verdict["has_b2_insufficient_evidence"]),
            "union_box_audited": bool(audit_obj["union_box_audited"]),
            "union_box_audit_summary": union_summary,
            "allowed_to_dispatch_in_mock_harness": allow_mock,
            "eligible_for_physical_submission": False,
            "veto_reasons": list(verdict["all_veto_reasons"][:24]),
        },
    }
    plan_dict["canonical_payload_sha256"] = mod_21a_plan.compute_canonical_plan_sha256(plan_dict)

    attestation = mod_21b1.build_independent_verifier_attestation(
        plan_dict=plan_dict,
        verifier_id=f"exp21d2_unified_volume_verifier::{path_compilation_mode}",
        final_geom_ok=bool(verdict["independent_geom_ok"]),
        sphere_b2_status=str(verdict["final_status"]),
        union_box_audited=bool(audit_obj["union_box_audited"]),
        union_box_audit_summary=union_summary,
        allowed_in_mock_harness=allow_mock,
        rejection_reasons=list(verdict["all_veto_reasons"][:24]),
    )

    return {
        "plan_dict": plan_dict,
        "attestation": attestation,
        "audit": audit_obj,
        "verdict": verdict,
    }


def _build_synthetic_clean_bundle(ctx_20a: Mapping[str, Any]) -> dict[str, Any]:
    """构造可供同一编译器/核验器/21D1 执行器走通的合法合成全套输入（无任何旧候选依赖）。"""
    bp_syn = ctx_20a["f1_base_pose"]
    dense_segs, q_start_syn, open_pre_syn, open_close_syn = mod_21a_prep.build_synthetic_shelf_fixture_segments(ctx_20a["f1_q_actual"])
    # 调整合成微抬/外抬末端，使之满足真实 20C 末支撑净空 >= 3 mm、抽出 4 口径出界 > 0、外抬 >= 100 mm！
    val_empty = UsdCollisionValidator.from_observed_scene([], [])
    q_grasp = dense_segs["approach_linear"][-1]
    T6_g = val_empty.link6_world_pose(bp_syn, q_grasp)
    # 放一个世界直立的合法尺寸合成目标盒在 TCP 指垫中心前方 175 mm，使得进指掌部与目标分离 >= 20 mm，预抓位不碰，抽出后 x < 0.85 m，外抬 dz >= 0.12 m
    p_obj_start = T6_g[:3, 3] + T6_g[:3, 2] * 0.175
    T_obj_w = np.eye(4, dtype=np.float64)
    T_obj_w[:3, 3] = p_obj_start
    held_T = np.linalg.inv(T6_g) @ T_obj_w
    lmin = np.array([-0.030, -0.028, -0.035], dtype=np.float64)
    lmax = np.array([0.030, 0.028, 0.035], dtype=np.float64)
    # 检查合成路径各关键位姿并用干净大范围全已知自由 ESDF 网格（覆盖整个机器人含底盘，确保全量球体积均在图内已知自由！）
    # 网格中心 (0.55, 0.0, 0.55)，尺寸 2.60 x 2.60 x 2.20 m，体素 0.10 m，100% 覆盖底盘与全臂！
    nx, ny, nz, vs = 26, 26, 22, 0.10
    esdf_arr = np.full((nx, ny, nz), 0.50, dtype=np.float32)
    obs_arr = np.ones((nx, ny, nz), dtype=bool)
    free_grid = UniformESDFGrid(
        name="exp21d2_synth_full_coverage_free_grid",
        esdf_m=esdf_arr,
        observed_mask=obs_arr,
        voxel_size_m=vs,
        center_pose_wxyz=(0.55, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0),
        frame_id="world",
        backend_name="synthetic_offline_fixture",
        camera_free_mask=obs_arr.copy(),
        camera_surface_band_mask=np.zeros((nx, ny, nz), dtype=bool),
    )
    # 校验合成段末端坐标，确保 micro_lift 抬升 >= 40 mm、shelf_extract 抽出 < 0.85 m、post_lift 总抬升 >= 110 mm
    T6_ml1 = val_empty.link6_world_pose(bp_syn, dense_segs["micro_lift"][-1])
    T6_ext1 = val_empty.link6_world_pose(bp_syn, dense_segs["shelf_extract"][-1])
    T6_pl1 = val_empty.link6_world_pose(bp_syn, dense_segs["post_lift"][-1])
    p_ext1 = (T6_ext1 @ held_T)[:3, 3]
    p_pl1 = (T6_pl1 @ held_T)[:3, 3]
    # 构造干净虚拟场景：一个远离路径的静态参考柱 + 无冲突支撑底板于目标起离下方 0.0 mm
    q_chord_mid = 0.5 * (dense_segs["free_to_pregrasp"][0] + dense_segs["free_to_pregrasp"][10])
    T6_ch = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_pillar = T6_ch[:3, 3] + T6_ch[:3, 2] * 0.142
    z_floor_top = float(p_obj_start[2] - 0.035 - 0.005)
    static_shapes = [
        {"path": "/World/Scene/SynthAvoidancePillar/geometry/mesh", "body": None, "bounds_frame": "world", "local_min": (p_pillar - 0.015).tolist(), "local_max": (p_pillar + 0.015).tolist(), "enabled": True},
        {"path": "/World/Scene/Shelf/Floor/geometry/mesh", "body": None, "bounds_frame": "world", "local_min": [0.90, -0.45, z_floor_top - 0.02], "local_max": [1.35, 0.45, z_floor_top], "enabled": True},
    ]
    # 调整合成轨迹段，保证实际末端确能离开支撑面 >= 40 mm、出界 x < 0.85 m、外抬 dz >= 120 mm（若原合成段关节移动未到，用纯运动学线性构造合法无碰段）
    # 用 FastConstrainedIK 基于当前关节生成真实满足 45 mm 微抬 / 抽出出界 x<0.85 m / >=120 mm 外抬的合法关节段
    from mobile_manipulator.kinematics.dls_ik import FastConstrainedIK
    ik = FastConstrainedIK()
    R_g = T6_g[:3, :3]
    p6_g = T6_g[:3, 3]

    def _ik_world(p_w: np.ndarray, R_w: np.ndarray, seed: np.ndarray) -> np.ndarray:
        pa, Ra = ik.world_to_arm(bp_syn, p_w, R_w)
        q_sol, _ok, _pe, _re = ik.solve(pa, Ra, seed)
        return np.asarray(q_sol, dtype=np.float64)

    q_ml_end = _ik_world(p6_g + np.array([0.0, 0.0, 0.045]), R_g, q_grasp)
    q_ext_end = _ik_world(p6_g + np.array([-0.22, 0.0, 0.045]), R_g, q_ml_end)
    q_pl_end = _ik_world(p6_g + np.array([-0.22, 0.0, 0.130]), R_g, q_ext_end)
    dense_segs = dict(dense_segs)
    dense_segs["micro_lift"] = np.linspace(q_grasp, q_ml_end, 4)
    dense_segs["shelf_extract"] = np.linspace(q_ml_end, q_ext_end, 6)
    dense_segs["post_lift"] = np.linspace(q_ext_end, q_pl_end, 4)

    # 目标代理放在抓位 TCP 前方 145 mm，且让预抓位距目标至少 45 mm
    from mobile_manipulator.contracts.online_geometry import EstimatedObjectSpec
    target_spec = EstimatedObjectSpec(name="synth_mug", shape="cuboid", size=(0.060, 0.056, 0.070))
    target_proxy_dict = {
        "shape": "cuboid",
        "size_xyz": [0.060, 0.056, 0.070],
        "world_pose_4x4": T_obj_w.tolist(),
    }
    # 仅在目标内腔中心布置一簇观测点云（预开指垫宽 62 mm > 点云宽 36 mm，绝不误碰预开指垫！）
    gx, gy, gz = np.meshgrid(np.linspace(-0.015, 0.015, 4), np.linspace(-0.015, 0.015, 4), np.linspace(-0.020, 0.020, 4))
    loc_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    target_points_w = loc_pts @ T_obj_w[:3, :3].T + T_obj_w[:3, 3][None, :]

    # 调整 approach_linear 起点后退 95 mm，直接从绕柱弯弧点 ftp[10] 平滑连至 q_pre_safe（避免靠近旧抓位引起目标代理侵入）
    q_pre_safe = _ik_world(p6_g - R_g[:, 2] * 0.095, R_g, dense_segs["free_to_pregrasp"][10])
    dense_segs["free_to_pregrasp"] = np.vstack([
        dense_segs["free_to_pregrasp"][:11],
        np.linspace(dense_segs["free_to_pregrasp"][10], q_pre_safe, 5)[1:],
    ])
    dense_segs["approach_linear"] = np.linspace(q_pre_safe, q_grasp, 5)
    # 重新按 2 段捷径弦中点摆放避障柱（原弯弧远离 > 170 mm，而 pregrasp_transit_2seg 捷径腕/掌正穿柱心！）
    sc2_ftp = mod_20c.build_executor_dispatched_polyline(dense_segs["free_to_pregrasp"], mode="pregrasp_transit_2seg")
    q_chord_mid = 0.5 * (sc2_ftp[0] + sc2_ftp[1])
    T6_ch = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_pillar = T6_ch[:3, 3] + T6_ch[:3, 2] * 0.080
    static_shapes[0]["local_min"] = (p_pillar - 0.035).tolist()
    static_shapes[0]["local_max"] = (p_pillar + 0.035).tolist()
    # 支撑底板放在目标世界底面下方（且 x >= p_ext_end + 0.08 m，保证抽出末完全出货架前缘 x=0.90！）
    p_obj_ext = (val_empty.link6_world_pose(bp_syn, q_ext_end) @ held_T)[:3, 3]
    # 货架底板 x 范围 [0.90, 1.35]（仅要求抓位时目标位于 x > 0.90 或底板在目标下方）；如抓位 x 偏小，调整 x_floor_lo 使支撑底板位于目标下方
    floor_x_lo = min(0.90, float(p_obj_start[0] - 0.04))
    static_shapes[1]["local_min"] = [floor_x_lo, -0.45, z_floor_top - 0.02]

    validator = UsdCollisionValidator.from_observed_scene(static_shapes, [])
    return {
        "base_pose_w": bp_syn,
        "q_start": q_start_syn,
        "opening_m": 0.088,
        "dense_segs": dense_segs,
        "open_pre_mm": open_pre_syn,
        "open_close_mm": open_close_syn,
        "held_T": held_T,
        "held_lmin": lmin,
        "held_lmax": lmax,
        "target_spec": target_spec,
        "target_T": T_obj_w,
        "target_proxy_dict": target_proxy_dict,
        "target_points_w": target_points_w,
        "validator": validator,
        "static_shapes": static_shapes,
        "esdf_grid": free_grid,
        "cred_audit": audit_esdf_local_credibility(free_grid),
        "target_proxy_sha256": "synth_clean_target_proxy_sha256_v1",
        "map_key": "synth_full_coverage_free_map",
    }


def run_21d2_unified_verification_suite(*, ctx_20a: Mapping[str, Any]) -> dict[str, Any]:
    """运行 21D2 全量验证：4 份真实旧计划（0035/0037 原与简，零格式错、全量球体积、零下发）+ 同入口合成正例与单变量反例套件。"""
    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    rep_21b2 = json.loads((FROZEN_EXP21B_DIR / "21b2_public_ctrl_and_simplify_report.json").read_text(encoding="utf-8"))
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    exec_21d1 = mod_21d1.RuntimeAdaptedGraspExecutor21D1()

    format_error_tokens = (
        "invalid_retract_mode",
        "final_dispatched_waypoints_not_independently_verified",
        "status=None",
        "unsupported_schema",
        "canonical_payload_sha256_mismatch",
        "verifier_attestation_seal_mismatch",
    )

    real_4_plans_report: list[dict[str, Any]] = []
    for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
        prec = next(r for r in rep_20b["groups"][gkey]["candidates"] if r["candidate_id"] == cid)
        gctx = ctx_20a["groups_ctx"][gkey]
        grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
        t_sha = str(ctx_20a["groups_summary"][gkey]["predicted_target_proxy_sha256"])
        cred = audit_esdf_local_credibility(gctx["esdf_grid"])
        plan_npz = FROZEN_EXP20_DIR / prec["plan_npz_rel"]

        # 20D 严格输入绑定校验
        binding = mod_20c.validate_plan_binding_and_semantics_20d(
            plan_npz_path=plan_npz,
            plan_record=prec,
            grasp=grasp,
            obs_corrected=gctx["obs_corrected"],
            target_spec=gctx["target_spec"],
            target_T=gctx["target_T"],
            target_proxy_dict=gctx["target_proxy_dict"],
            validator=gctx["validator"],
            esdf_grid=gctx["esdf_grid"],
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )
        with np.load(plan_npz, allow_pickle=False) as z:
            raw_segs = {s: np.asarray(z[f"seg__{s}"], dtype=np.float64) for s in REQUIRED_MOTION_SEGMENTS}
            op_pre = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
            op_cls = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
            h_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
            h_lo = np.asarray(z["held_local_min_m"], dtype=np.float64)
            h_hi = np.asarray(z["held_local_max_m"], dtype=np.float64)

        saved_idxs = {
            sn: rep_21b2["real_plans_timing_and_simplification"][f"{gkey}::{cid}"]["per_segment"][sn]["simplified_kept_indices"]
            for sn in REQUIRED_MOTION_SEGMENTS
        }

        for mode_name, do_simp in (("orig_dense", False), ("final_simplified", True)):
            res_cv = compile_and_verify_unified_plan_21d2(
                plan_id=f"exp21d2_{mode_name}::{gkey}::{cid}",
                source_mode="real_frozen_20d",
                group_key=gkey,
                candidate_id=cid,
                selected_flip_180=bool(prec["selected_flip_180"]),
                path_compilation_mode="fixed_dp_simplified" if do_simp else "full_dense_segments",
                raw_segments=raw_segs,
                open_pre_mm=op_pre,
                open_close_mm=op_cls,
                held_T_link6_obj=h_T,
                held_local_min_m=h_lo,
                held_local_max_m=h_hi,
                target_spec=gctx["target_spec"],
                target_T=gctx["target_T"],
                target_proxy_dict=gctx["target_proxy_dict"],
                target_points_w=gctx["obs_corrected"].target_points_w,
                grasp=grasp,
                obs_corrected=gctx["obs_corrected"],
                validator=gctx["validator"],
                static_fixture_shapes=gctx["static_37"],
                esdf_grid=gctx["esdf_grid"],
                cred_audit=cred,
                sph_model=sph,
                f1_q_actual=ctx_20a["f1_q_actual"],
                f1_base_pose=ctx_20a["f1_base_pose"],
                f1_opening_m=ctx_20a["f1_opening_m"],
                map_key=str(prec["map_key"]),
                target_proxy_sha256=t_sha,
                input_binding_ok=bool(binding["valid"]),
                input_binding_errors=list(binding["all_reasons"]),
                apply_fixed_dp_simplify=do_simp,
                expected_saved_kept_indices=saved_idxs if do_simp else None,
                allow_mock_dispatch_if_limited_pass=False,
                eval_grid_mode="full_120hz" if do_simp else "all_waypoints_plus_midpoints",
            )
            # 送入真实 21D1 执行入口（使用真实 SimulationRuntime 替身）验证零下发且零格式错！
            rt_real = mod_21d1.StrictSimulationRuntimeCpuDouble(
                initial_arm_q=ctx_20a["f1_q_actual"].tolist(),
                initial_base_pose_2d=list(ctx_20a["f1_base_pose"]),
                initial_opening=gripper_gap_to_command(float(ctx_20a["f1_opening_m"])),
            )
            ex_out = exec_21d1.execute_plan(
                plan_dict=res_cv["plan_dict"],
                attestation=res_cv["attestation"],
                runtime=rt_real,
                expected_map_version_hash=str(gctx["esdf_grid"].map_version_hash()),
                expected_target_proxy_sha256=t_sha,
            )
            g_errs = list(ex_out.get("gate_errors") or [])
            has_format_err = any(any(tok in e for tok in format_error_tokens) for e in g_errs)
            real_4_plans_report.append({
                "plan_id": res_cv["plan_dict"]["plan_id"],
                "mode": mode_name,
                "group_key": gkey,
                "candidate_id": cid,
                "map_dimensions_xyz_m": res_cv["audit"]["map_dimensions_xyz_m"],
                "total_120hz_cmd_ticks": res_cv["audit"]["total_120hz_cmd_ticks"],
                "arm_target_state_120hz_cmd_gen_s": res_cv["audit"]["arm_target_state_120hz_cmd_gen_s"],
                "verify_wall_s": res_cv["audit"]["verify_wall_s"],
                "skipped_via_points": res_cv["audit"]["skipped_via_points"],
                "verdict_status": res_cv["verdict"]["final_status"],
                "independent_geom_ok": res_cv["verdict"]["independent_geom_ok"],
                "has_b2_direct_conflict": res_cv["verdict"]["has_b2_direct_conflict"],
                "has_b2_insufficient_evidence": res_cv["verdict"]["has_b2_insufficient_evidence"],
                "micro_lift_union_sat_overlap": f"{res_cv['audit']['per_segment']['micro_lift']['full_120hz_union_box_sat']['direct_overlap_steps']}/{res_cv['audit']['per_segment']['micro_lift']['full_120hz_union_box_sat']['n_120hz_steps']}",
                "extract_union_sat_overlap": f"{res_cv['audit']['per_segment']['shelf_extract']['full_120hz_union_box_sat']['direct_overlap_steps']}/{res_cv['audit']['per_segment']['shelf_extract']['full_120hz_union_box_sat']['n_120hz_steps']}",
                "post_lift_union_sat_overlap": f"{res_cv['audit']['per_segment']['post_lift']['full_120hz_union_box_sat']['direct_overlap_steps']}/{res_cv['audit']['per_segment']['post_lift']['full_120hz_union_box_sat']['n_120hz_steps']}",
                "extract_exit_clearances_mm": res_cv["audit"]["extract_exit_clearances_mm"],
                "post_lift_dz_mm": res_cv["audit"]["post_lift_dz_mm"],
                "approach_alternative_check": res_cv["audit"]["approach_alternative_check"],
                "link_volume_coverage_totals": res_cv["audit"]["link_volume_coverage_totals"],
                "gate_passed": ex_out["gate_passed"],
                "dispatched": ex_out["dispatched"],
                "dispatched_commands_count": ex_out["dispatched_commands_count"],
                "gate_errors": g_errs,
                "zero_format_errors": not has_format_err,
                "passed": bool(
                    (not has_format_err)
                    and (not ex_out["dispatched"])
                    and ex_out["dispatched_commands_count"] == 0
                    and res_cv["verdict"]["final_status"] == STATUS_CONFIRMED_CONFLICT
                    and res_cv["verdict"]["has_b2_direct_conflict"] is True
                    and res_cv["verdict"]["has_b2_insufficient_evidence"] is True
                    and res_cv["audit"]["skipped_via_points"] == 0
                ),
            })

    # === 同入口合法合成正例 + 全部单变量隔离反例 ===
    sb = _build_synthetic_clean_bundle(ctx_20a)
    synth_ok = compile_and_verify_unified_plan_21d2(
        plan_id="exp21d2_synth_clean_pass",
        source_mode="synthetic_fixture_offline_only",
        group_key="synthetic_clean",
        candidate_id="synth_0001",
        selected_flip_180=False,
        path_compilation_mode="fixed_dp_simplified",
        raw_segments=sb["dense_segs"],
        open_pre_mm=sb["open_pre_mm"],
        open_close_mm=sb["open_close_mm"],
        held_T_link6_obj=sb["held_T"],
        held_local_min_m=sb["held_lmin"],
        held_local_max_m=sb["held_lmax"],
        target_spec=sb["target_spec"],
        target_T=sb["target_T"],
        target_proxy_dict=sb["target_proxy_dict"],
        target_points_w=sb["target_points_w"],
        grasp=None,
        obs_corrected=None,
        validator=sb["validator"],
        static_fixture_shapes=sb["static_shapes"],
        esdf_grid=sb["esdf_grid"],
        cred_audit=sb["cred_audit"],
        sph_model=sph,
        f1_q_actual=sb["q_start"],
        f1_base_pose=sb["base_pose_w"],
        f1_opening_m=sb["opening_m"],
        map_key=sb["map_key"],
        target_proxy_sha256=sb["target_proxy_sha256"],
        apply_fixed_dp_simplify=True,
        allow_mock_dispatch_if_limited_pass=True,
    )

    # 在同一 21D1 执行入口上检验合法合成计划（1) 允许模拟下发 -> 完整走通；2) 纯许可拒绝 -> 仅许可错误零格式错）
    d1_synth_check = mod_21d1.run_21d1_runtime_adapter_suite(
        synth_plan=synth_ok["plan_dict"], synth_attestation=synth_ok["attestation"]
    )
    # 纯许可拒绝（同合法合成计划，只关 allow_mock_dispatch_if_limited_pass）
    synth_perm_only = compile_and_verify_unified_plan_21d2(
        plan_id="exp21d2_synth_perm_only_reject",
        source_mode="synthetic_fixture_offline_only",
        group_key="synthetic_clean",
        candidate_id="synth_0001",
        selected_flip_180=False,
        path_compilation_mode="fixed_dp_simplified",
        raw_segments=sb["dense_segs"],
        open_pre_mm=sb["open_pre_mm"],
        open_close_mm=sb["open_close_mm"],
        held_T_link6_obj=sb["held_T"],
        held_local_min_m=sb["held_lmin"],
        held_local_max_m=sb["held_lmax"],
        target_spec=sb["target_spec"],
        target_T=sb["target_T"],
        target_proxy_dict=sb["target_proxy_dict"],
        target_points_w=sb["target_points_w"],
        grasp=None,
        obs_corrected=None,
        validator=sb["validator"],
        static_fixture_shapes=sb["static_shapes"],
        esdf_grid=sb["esdf_grid"],
        cred_audit=sb["cred_audit"],
        sph_model=sph,
        f1_q_actual=sb["q_start"],
        f1_base_pose=sb["base_pose_w"],
        f1_opening_m=sb["opening_m"],
        map_key=sb["map_key"],
        target_proxy_sha256=sb["target_proxy_sha256"],
        apply_fixed_dp_simplify=True,
        allow_mock_dispatch_if_limited_pass=False,
    )
    rt_perm = mod_21d1.StrictSimulationRuntimeCpuDouble(initial_arm_q=sb["q_start"].tolist(), initial_base_pose_2d=list(sb["base_pose_w"]))
    ex_perm = exec_21d1.execute_plan(
        plan_dict=synth_perm_only["plan_dict"], attestation=synth_perm_only["attestation"],
        runtime=rt_perm, expected_map_version_hash=str(sb["esdf_grid"].map_version_hash()), expected_target_proxy_sha256=sb["target_proxy_sha256"],
    )

    # 单变量隔离反例
    single_var_probes: dict[str, Any] = {}
    # 1) 纯许可拒绝
    single_var_probes["pure_permission_only"] = {
        "verdict_status": synth_perm_only["verdict"]["final_status"],
        "dispatched": ex_perm["dispatched"],
        "gate_errors": ex_perm["gate_errors"],
        "passed": bool(
            synth_perm_only["verdict"]["final_status"] == STATUS_LIMITED_OFFLINE_PASS
            and (not ex_perm["dispatched"])
            and all(("permission_gate" in e or "attestation_forbids_dispatch" in e) for e in ex_perm["gate_errors"])
        ),
    }

    # 2) 纯几何冲突：用 2 段捷径替代 free_to_pregrasp 穿柱子！
    segs_shortcut = dict(sb["dense_segs"])
    segs_shortcut["free_to_pregrasp"] = mod_20c.build_executor_dispatched_polyline(sb["dense_segs"]["free_to_pregrasp"], mode="pregrasp_transit_2seg")
    res_geom = compile_and_verify_unified_plan_21d2(
        plan_id="exp21d2_probe_geom_shortcut",
        source_mode="synthetic_fixture_offline_only", group_key="synthetic_clean", candidate_id="synth_geom",
        selected_flip_180=False, path_compilation_mode="shortcut_2seg_probe",
        raw_segments=segs_shortcut, open_pre_mm=sb["open_pre_mm"], open_close_mm=sb["open_close_mm"],
        held_T_link6_obj=sb["held_T"], held_local_min_m=sb["held_lmin"], held_local_max_m=sb["held_lmax"],
        target_spec=sb["target_spec"], target_T=sb["target_T"], target_proxy_dict=sb["target_proxy_dict"],
        target_points_w=sb["target_points_w"], grasp=None, obs_corrected=None,
        validator=sb["validator"], static_fixture_shapes=sb["static_shapes"],
        esdf_grid=sb["esdf_grid"], cred_audit=sb["cred_audit"], sph_model=sph,
        f1_q_actual=sb["q_start"], f1_base_pose=sb["base_pose_w"], f1_opening_m=sb["opening_m"],
        map_key=sb["map_key"], target_proxy_sha256=sb["target_proxy_sha256"],
        apply_fixed_dp_simplify=False, early_reject_on_deterministic_conflict=True,
    )
    single_var_probes["pure_geom_shortcut_early_reject"] = {
        "verdict_status": res_geom["verdict"]["final_status"],
        "geom_errors": res_geom["verdict"]["geom_errors"],
        "untested_segments": res_geom["audit"]["untested_segments_due_to_early_reject"],
        "passed": bool(
            res_geom["verdict"]["final_status"] == "GEOMETRY_CONFLICT"
            and (not res_geom["verdict"]["independent_geom_ok"])
            and len(res_geom["verdict"]["geom_errors"]) > 0
            and len(res_geom["audit"]["untested_segments_due_to_early_reject"]) > 0
        ),
    }

    # 3) 纯感知直接重叠：向干净自由地图在持物处写入 1 个 esdf=0.0 占据体素！
    esdf_occ = sb["esdf_grid"].esdf_m.copy()
    p_ml0 = (sb["validator"].link6_world_pose(sb["base_pose_w"], sb["dense_segs"]["micro_lift"][0]) @ sb["held_T"])[:3, 3]
    nx, ny, nz = sb["esdf_grid"].shape_xyz
    vs = sb["esdf_grid"].voxel_size_m
    T_inv = np.linalg.inv(sb["esdf_grid"].pose_matrix())
    loc_m = T_inv[:3, :3] @ p_ml0 + T_inv[:3, 3]
    ijk_m = np.clip(np.rint(loc_m / vs + 0.5 * np.array([nx - 1, ny - 1, nz - 1])).astype(int), 0, [nx - 1, ny - 1, nz - 1])
    esdf_occ[ijk_m[0], ijk_m[1], ijk_m[2]] = -0.01
    grid_occ = UniformESDFGrid(
        name="exp21d2_probe_b2_direct_occ",
        esdf_m=esdf_occ,
        observed_mask=sb["esdf_grid"].observed_mask.copy(),
        voxel_size_m=vs,
        center_pose_wxyz=sb["esdf_grid"].center_pose_wxyz,
        frame_id="world",
        backend_name="synthetic_offline_fixture",
        camera_free_mask=sb["esdf_grid"].camera_free_mask.copy(),
        camera_surface_band_mask=sb["esdf_grid"].camera_surface_band_mask.copy(),
    )
    res_b2_dir = compile_and_verify_unified_plan_21d2(
        plan_id="exp21d2_probe_b2_direct",
        source_mode="synthetic_fixture_offline_only", group_key="synthetic_clean", candidate_id="synth_b2dir",
        selected_flip_180=False, path_compilation_mode="fixed_dp_simplified",
        raw_segments=sb["dense_segs"], open_pre_mm=sb["open_pre_mm"], open_close_mm=sb["open_close_mm"],
        held_T_link6_obj=sb["held_T"], held_local_min_m=sb["held_lmin"], held_local_max_m=sb["held_lmax"],
        target_spec=sb["target_spec"], target_T=sb["target_T"], target_proxy_dict=sb["target_proxy_dict"],
        target_points_w=sb["target_points_w"], grasp=None, obs_corrected=None,
        validator=sb["validator"], static_fixture_shapes=sb["static_shapes"],
        esdf_grid=grid_occ, cred_audit=audit_esdf_local_credibility(grid_occ), sph_model=sph,
        f1_q_actual=sb["q_start"], f1_base_pose=sb["base_pose_w"], f1_opening_m=sb["opening_m"],
        map_key="synth_direct_occ", target_proxy_sha256=sb["target_proxy_sha256"],
        apply_fixed_dp_simplify=True,
    )
    single_var_probes["pure_b2_direct_overlap"] = {
        "verdict_status": res_b2_dir["verdict"]["final_status"],
        "has_direct": res_b2_dir["verdict"]["has_b2_direct_conflict"],
        "passed": bool(res_b2_dir["verdict"]["final_status"] == STATUS_CONFIRMED_CONFLICT and res_b2_dir["verdict"]["independent_geom_ok"]),
    }

    # 4) 纯感知未知（证据不足）：在预抓路径处挖掉一小块未知格！
    obs_unk = sb["esdf_grid"].observed_mask.copy()
    obs_unk[ijk_m[0], ijk_m[1], ijk_m[2]] = False
    grid_unk = UniformESDFGrid(
        name="exp21d2_probe_b2_unknown",
        esdf_m=sb["esdf_grid"].esdf_m.copy(),
        observed_mask=obs_unk,
        voxel_size_m=vs,
        center_pose_wxyz=sb["esdf_grid"].center_pose_wxyz,
        frame_id="world",
        backend_name="synthetic_offline_fixture",
        camera_free_mask=obs_unk.copy(),
        camera_surface_band_mask=sb["esdf_grid"].camera_surface_band_mask.copy(),
    )
    res_b2_unk = compile_and_verify_unified_plan_21d2(
        plan_id="exp21d2_probe_b2_unknown",
        source_mode="synthetic_fixture_offline_only", group_key="synthetic_clean", candidate_id="synth_b2unk",
        selected_flip_180=False, path_compilation_mode="fixed_dp_simplified",
        raw_segments=sb["dense_segs"], open_pre_mm=sb["open_pre_mm"], open_close_mm=sb["open_close_mm"],
        held_T_link6_obj=sb["held_T"], held_local_min_m=sb["held_lmin"], held_local_max_m=sb["held_lmax"],
        target_spec=sb["target_spec"], target_T=sb["target_T"], target_proxy_dict=sb["target_proxy_dict"],
        target_points_w=sb["target_points_w"], grasp=None, obs_corrected=None,
        validator=sb["validator"], static_fixture_shapes=sb["static_shapes"],
        esdf_grid=grid_unk, cred_audit=audit_esdf_local_credibility(grid_unk), sph_model=sph,
        f1_q_actual=sb["q_start"], f1_base_pose=sb["base_pose_w"], f1_opening_m=sb["opening_m"],
        map_key="synth_unknown", target_proxy_sha256=sb["target_proxy_sha256"],
        apply_fixed_dp_simplify=True,
    )
    single_var_probes["pure_b2_unknown_insufficient"] = {
        "verdict_status": res_b2_unk["verdict"]["final_status"],
        "has_direct": res_b2_unk["verdict"]["has_b2_direct_conflict"],
        "has_insuff": res_b2_unk["verdict"]["has_b2_insufficient_evidence"],
        "passed": bool(res_b2_unk["verdict"]["final_status"] == STATUS_INSUFFICIENT_EVIDENCE and (not res_b2_unk["verdict"]["has_b2_direct_conflict"])),
    }

    # 5) 严格输入异常反例（全部必须判 INPUT_INVALID 且 independent_geom_ok=False，彻底堵死 Codex probe.py 缺段/缺 SAT 漏洞！）
    base_a = synth_ok["audit"]
    input_anom_cases = {
        "empty_per_segment": derive_verdict_strict_21d2({**base_a, "per_segment": {}}),
        "missing_union_sat": derive_verdict_strict_21d2({
            **base_a,
            "per_segment": {k: {**v, "full_120hz_union_box_sat": None} for k, v in base_a["per_segment"].items()},
        }),
        "missing_opening_b2": derive_verdict_strict_21d2({
            **base_a,
            "opening_stages": {k: {**v, "b2_volume_by_part": None} for k, v in base_a["opening_stages"].items()},
        }),
        "missing_fingers_part": derive_verdict_strict_21d2({
            **base_a,
            "per_segment": {
                **base_a["per_segment"],
                "micro_lift": {
                    **base_a["per_segment"]["micro_lift"],
                    "full_120hz_b2_volume": {
                        **base_a["per_segment"]["micro_lift"]["full_120hz_b2_volume"],
                        "by_part": {pk: pv for pk, pv in base_a["per_segment"]["micro_lift"]["full_120hz_b2_volume"]["by_part"].items() if pk != "fingers"},
                    },
                },
            },
        }),
        "nan_min_self_mm": derive_verdict_strict_21d2({
            **base_a,
            "per_segment": {
                **base_a["per_segment"],
                "micro_lift": {**base_a["per_segment"]["micro_lift"], "min_self_mm": float("nan")},
            },
        }),
        "empty_audit_dict": derive_verdict_strict_21d2({}),
    }
    single_var_probes["input_anomaly_6_cases_all_invalid"] = {
        "statuses": {k: v["final_status"] for k, v in input_anom_cases.items()},
        "passed": bool(all(v["final_status"] == STATUS_INPUT_INVALID and (not v["independent_geom_ok"]) for v in input_anom_cases.values())),
    }

    return {
        "schema": "exp21d2_unified_compile_and_verify_report_v1",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "real_4_plans_zero_format_errors_and_zero_dispatch": real_4_plans_report,
        "synth_clean_unified_pass_verdict": synth_ok["verdict"],
        "synth_clean_plan_and_attestation_for_21d3": {
            "plan_sha256": synth_ok["plan_dict"]["canonical_payload_sha256"],
            "attestation_seal_sha256": synth_ok["attestation"]["attestation_seal_sha256"],
        },
        "d1_runtime_adapter_on_same_unified_synth_plan": d1_synth_check,
        "single_variable_isolation_probes": single_var_probes,
        "all_checks_passed": bool(
            all(r["passed"] for r in real_4_plans_report)
            and synth_ok["verdict"]["final_status"] == STATUS_LIMITED_OFFLINE_PASS
            and d1_synth_check["all_cases_passed"]
            and all(v["passed"] for v in single_var_probes.values())
        ),
        "_synth_bundle_runtime_ref": sb,
        "_synth_ok_result_ref": synth_ok,
    }
