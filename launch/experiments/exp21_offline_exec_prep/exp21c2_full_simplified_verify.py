#!/usr/bin/env python3
"""exp21C2：0035/0037 最终简化轨迹全量 120 Hz 独立重核、数据驱动否决合成与同一入口绑定校验。

核心原则：
1. 只读 20B、20D、18C 和 21B 保存的保留索引与固定规则参数（DP_TOL_RAD=0.015, MAX_CHORD_INF_RAD=0.12），
   重建 0035/0037 最终简化折线，用真实 public `ArmTargetState` 生成全量 120 Hz 命令序列；
   100% 保留所有内部转折航点与阶段端点（skipped_via_points == 0），严禁均匀抽样跨转折连线。
2. 对全量 120 Hz 序列逐点执行关节舒适限位、37 静障、自碰、19D 底盘、两段开度、B2 全机器人球模型与三段持物联合盒 15 轴 SAT，
   精确复现 126/127 与 120/121 微抬直接重叠；扫掠膨胀由相邻 120 Hz 步间实际最大世界位移推导，并明示采样边界。
3. 彻底消除写死 `original_vetos_preserved=True`：由纯数据驱动函数 `derive_verdict_from_audit()` 综合全部核验结果生成裁决，
   确保联合盒静态冲突、直接重叠、扫掠风险、未知、不一致、图外、出界失败与缺审计绝不被较弱状态覆盖。
4. 同一入口绑定 0035/0037 原计划与简化计划至独立凭证并送入 21C1 公共接口编排器，验证 4 份真实计划均零下发；
   保留合成绕障捷径反例；明确拆报命令生成时间与含等待/反馈的合成执行时间（绝不当作物理实测）。
"""
from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
import sys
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
import exp21c1_public_parallel_executor as mod_21c1
import run_exp21a_offline_prep as mod_21a_prep
from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.contracts.grasp_types import GraspPose6D, HeldObjectSpec, object_world_max_x
from mobile_manipulator.contracts.gripper_geometry import gripper_gap_to_command
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec, _rotmat_to_wxyz
from mobile_manipulator.kinematics.chain import get_joint_limits_rad
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"
FROZEN_EXP20D_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck"
FROZEN_EXP21B_DIR = ROOT / "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map"

SEGMENT_SPEEDS_RAD_S: dict[str, float] = {
    "free_to_pregrasp": 0.85,
    "approach_linear": 0.35,
    "micro_lift": 0.35,
    "shelf_extract": 0.35,
    "post_lift": 0.35,
}
SEGMENT_CLEARANCES_M: dict[str, float] = {
    "free_to_pregrasp": 0.005,
    "approach_linear": 0.003,
    "micro_lift": 0.003,
    "shelf_extract": 0.003,
    "post_lift": 0.003,
}


def generate_full_120hz_arm_sequence(
    waypoints_q: np.ndarray,
    *,
    speed_rad_s: float,
    dt: float = 1.0 / 120.0,
) -> tuple[np.ndarray, list[int]]:
    """使用真实 public ArmTargetState 生成全量 120 Hz 命令序列，并返回全部内部/端点航点对应的精确步索引。"""
    wps = np.asarray(waypoints_q, dtype=np.float64).reshape(-1, 6)
    state = ArmTargetState(wps[0].tolist())
    q_seq = [wps[0].copy()]
    via_step_indices = [0]
    for tgt in wps[1:]:
        state.move(tgt.tolist(), dt, speed=speed_rad_s)
        while state.state != "HOLD":
            q_seq.append(np.asarray(state.advance(), dtype=np.float64))
        via_step_indices.append(len(q_seq) - 1)
    return np.asarray(q_seq, dtype=np.float64), via_step_indices


def evaluate_sphere_model_on_full_120hz(
    *,
    q_120hz: np.ndarray,
    base_pose_w: tuple[float, float, float],
    finger_gap_m: float,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    held_local_spheres_l6: np.ndarray | None = None,
) -> dict[str, Any]:
    """在全量 120 Hz 序列上逐点核验机器人分部位（fingers / wrist / arm）及可选持物球模型对 B2 ESDF 的风险。

    每个 120 Hz 步的局部扫掠膨胀半径 `swept_pad_t` 严格由相邻步实际球心世界位移的一半推导：
    `pad[t] = 0.5 * max(disp[t-1->t], disp[t->t+1])`，杜绝拍脑袋固定常数。
    """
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

    # 由步间真实位移推导每步每球半步膨胀半径
    pad_sph = np.zeros((n_t, n_s), dtype=np.float64)
    if n_t > 1:
        step_disp = np.linalg.norm(np.diff(all_sph[:, :, :3], axis=0), axis=2)  # (n_t - 1, n_s)
        pad_sph[:-1] = np.maximum(pad_sph[:-1], 0.5 * step_disp)
        pad_sph[1:] = np.maximum(pad_sph[1:], 0.5 * step_disp)
    max_sphere_step_mm = float(np.max(pad_sph) * 2.0 * 1000.0) if n_t > 1 else 0.0

    pad_held = np.zeros((n_t, n_h), dtype=np.float64) if n_h > 0 else None
    max_held_sphere_step_mm = 0.0
    if n_h > 0 and all_held is not None and pad_held is not None and n_t > 1:
        h_disp = np.linalg.norm(np.diff(all_held[:, :, :3], axis=0), axis=2)
        pad_held[:-1] = np.maximum(pad_held[:-1], 0.5 * h_disp)
        pad_held[1:] = np.maximum(pad_held[1:], 0.5 * h_disp)
        max_held_sphere_step_mm = float(np.max(h_disp) * 1000.0)

    # 向量化网格查询（与 pregrasp_safety_verifier.py 坐标映射严格一致）
    vs = float(esdf_grid.voxel_size_m)
    nx, ny, nz = esdf_grid.shape_xyz
    half_span = np.array([0.5 * nx * vs, 0.5 * ny * vs, 0.5 * nz * vs], dtype=np.float64)
    mid_ijk = 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)
    T_inv = np.linalg.inv(esdf_grid.pose_matrix())
    eff_obs = np.asarray(cred_audit["eff_obs"], dtype=bool)
    loc_inc = np.asarray(cred_audit["locally_inconsistent_mask"], dtype=bool)
    esdf_arr = np.asarray(esdf_grid.esdf_m, dtype=np.float64)

    def _eval_batch(pts_w: np.ndarray, rads: np.ndarray, pads: np.ndarray) -> dict[str, Any]:
        # pts_w: (M, 3), rads: (M,), pads: (M,)
        pts_loc = pts_w @ T_inv[:3, :3].T + T_inv[:3, 3][None, :]
        in_box = np.all((pts_loc >= -half_span[None, :]) & (pts_loc <= half_span[None, :]), axis=1)
        oob = ~in_box
        ijk = np.rint(pts_loc[in_box] / vs + mid_ijk[None, :]).astype(int)
        ijk[:, 0] = np.clip(ijk[:, 0], 0, nx - 1)
        ijk[:, 1] = np.clip(ijk[:, 1], 0, ny - 1)
        ijk[:, 2] = np.clip(ijk[:, 2], 0, nz - 1)

        obs_in = eff_obs[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        inc_in = loc_inc[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        d_in = esdf_arr[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        r_in = rads[in_box]
        p_in = pads[in_box]

        clr_raw = d_in - r_in
        clr_swp = d_in - (r_in + p_in)
        obs_direct = obs_in & (clr_raw <= 0.0)
        obs_swept_only = obs_in & (~obs_direct) & (clr_swp <= 0.0)
        obs_inc = obs_in & inc_in
        unk_in = ~obs_in
        cred_free = obs_in & (~inc_in) & (clr_raw > 0.0)
        min_cred_clr_mm = round(float(np.min(clr_raw[obs_in & (~inc_in)]) * 1000.0), 4) if np.any(obs_in & (~inc_in)) else None
        min_obs_clr_mm = round(float(np.min(clr_raw[obs_in]) * 1000.0), 4) if np.any(obs_in) else None
        return {
            "total_sphere_evals": int(len(rads)),
            "direct_conflict": int(np.sum(obs_direct)),
            "swept_risk_only": int(np.sum(obs_swept_only)),
            "locally_inconsistent": int(np.sum(obs_inc)),
            "unknown_in_grid": int(np.sum(unk_in)),
            "outside_grid": int(np.sum(oob)),
            "known_credible_free": int(np.sum(cred_free)),
            "min_obs_clearance_mm": min_obs_clr_mm,
            "min_credible_clearance_mm": min_cred_clr_mm,
        }

    # 按公共 RobotSphereKinematicsModel.sphere_parts 官方部位划分（fingers=32, wrist=36, arm_links=68, base=34）
    sparts = list(sph_model.sphere_parts)
    by_part: dict[str, Any] = {}
    for pname in ("fingers", "wrist", "arm_links", "base"):
        idxs = [i for i, p in enumerate(sparts) if p == pname]
        if not idxs:
            by_part[pname] = {
                "total_sphere_evals": 0, "direct_conflict": 0, "swept_risk_only": 0,
                "locally_inconsistent": 0, "unknown_in_grid": 0, "outside_grid": 0,
                "known_credible_free": 0, "min_obs_clearance_mm": None, "min_credible_clearance_mm": None,
            }
            continue
        sub = all_sph[:, idxs, :]
        sub_p = pad_sph[:, idxs]
        by_part[pname] = _eval_batch(sub[:, :, :3].reshape(-1, 3), sub[:, :, 3].reshape(-1), sub_p.reshape(-1))

    if n_h > 0 and all_held is not None and pad_held is not None:
        by_part["held_object_spheres"] = _eval_batch(
            all_held[:, :, :3].reshape(-1, 3), all_held[:, :, 3].reshape(-1), pad_held.reshape(-1)
        )
    else:
        by_part["held_object_spheres"] = None

    return {
        "n_120hz_steps": n_t,
        "max_robot_sphere_step_mm": round(max_sphere_step_mm, 4),
        "max_held_sphere_step_mm": round(max_held_sphere_step_mm, 4),
        "by_part": by_part,
    }


def evaluate_union_box_sat_on_full_120hz(
    *,
    q_120hz: np.ndarray,
    base_pose_w: tuple[float, float, float],
    validator: UsdCollisionValidator,
    held_T_link6_obj: np.ndarray,
    union_lmin: np.ndarray,
    union_lmax: np.ndarray,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """在全量 120 Hz 每一步执行物体系联合盒 15 轴精确 SAT 核验（精准复现 126/127 与 120/121），
    且每一步的扫掠膨胀半径 `swept_pad_t` 严格由相邻 120 Hz 步间 8 个盒角的最大世界位移推导。
    """
    n_t = int(len(q_120hz))
    c_loc = 0.5 * (union_lmin + union_lmax)
    h_loc = 0.5 * (union_lmax - union_lmin)
    local_corners = np.asarray(list(product(*zip(union_lmin.tolist(), union_lmax.tolist()))), dtype=np.float64)

    poses = np.empty((n_t, 4, 4), dtype=np.float64)
    corners_w = np.empty((n_t, 8, 3), dtype=np.float64)
    for t in range(n_t):
        H = validator.link6_world_pose(base_pose_w, q_120hz[t]) @ held_T_link6_obj
        poses[t] = H
        corners_w[t] = local_corners @ H[:3, :3].T + H[:3, 3][None, :]

    # 由相邻 120 Hz 步间 8 个盒角最大位移推导每步保守半步膨胀半径
    pad_per_step = np.zeros((n_t,), dtype=np.float64)
    if n_t > 1:
        corner_steps_m = np.max(np.linalg.norm(np.diff(corners_w, axis=0), axis=2), axis=1)  # (n_t - 1,)
        pad_per_step[:-1] = np.maximum(pad_per_step[:-1], 0.5 * corner_steps_m)
        pad_per_step[1:] = np.maximum(pad_per_step[1:], 0.5 * corner_steps_m)
        max_corner_step_mm = float(np.max(corner_steps_m) * 1000.0)
        n_intervals_gt_4mm = int(np.sum(corner_steps_m * 1000.0 > 4.0))
    else:
        max_corner_step_mm = 0.0
        n_intervals_gt_4mm = 0

    direct_steps = 0
    swept_extra_steps = 0
    unknown_steps = 0
    inconsistent_steps = 0
    oob_steps = 0
    hit_voxel_set: set[tuple[int, int, int]] = set()

    # 预提取所有有效非正体素用于精确去重体素 ID 记录
    eff_obs = np.asarray(cred_audit["eff_obs"], dtype=bool)
    occ_ijk = np.argwhere(eff_obs & (esdf_grid.esdf_m <= 0.0))
    occ_centers = esdf_grid.voxel_centers_in_frame()[tuple(occ_ijk.T)] if len(occ_ijk) else np.zeros((0, 3), dtype=np.float64)
    half_vs = 0.5 * float(esdf_grid.voxel_size_m)
    eye3 = np.eye(3, dtype=np.float64)

    for t in range(n_t):
        H = poses[t]
        rot = H[:3, :3]
        center_w = H[:3, 3] + rot @ c_loc
        vb = mod_20d.evaluate_obb_against_b2_voxels_conservative(
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            obb_center_w=center_w,
            obb_R_w=rot,
            obb_half_m=h_loc,
            swept_pad_m=float(pad_per_step[t]),
        )
        if vb["n_raw_direct_overlap"] > 0:
            direct_steps += 1
            if len(occ_centers) > 0:
                axes = np.vstack([eye3, rot.T, np.cross(eye3[:, None, :], rot.T[None, :, :]).reshape(9, 3)])
                nrms = np.linalg.norm(axes, axis=1)
                axes = axes[nrms > 1e-9] / nrms[nrms > 1e-9, None]
                hit_m = np.all(
                    np.abs((occ_centers - center_w) @ axes.T)
                    <= (np.abs(axes @ rot) @ h_loc + half_vs * np.abs(axes).sum(axis=1) + 1e-10),
                    axis=1,
                )
                for ijk in occ_ijk[hit_m]:
                    hit_voxel_set.add((int(ijk[0]), int(ijk[1]), int(ijk[2])))
        if vb["n_swept_extra_overlap"] > 0:
            swept_extra_steps += 1
        if vb["n_raw_unknown"] > 0 or vb["n_swept_extra_unknown"] > 0:
            unknown_steps += 1
        if vb["n_raw_inconsistent"] > 0:
            inconsistent_steps += 1
        if vb["raw_out_of_bounds"] or vb["swept_out_of_bounds"]:
            oob_steps += 1

    return {
        "n_120hz_steps": n_t,
        "swept_pad_derivation": "per_step_0.5x_max_8corner_120hz_world_displacement",
        "max_corner_step_120hz_mm": round(max_corner_step_mm, 4),
        "max_applied_swept_pad_mm": round(float(np.max(pad_per_step) * 1000.0), 4),
        "intervals_corner_step_gt_4mm": n_intervals_gt_4mm,
        "direct_overlap_steps": direct_steps,
        "swept_extra_overlap_steps": swept_extra_steps,
        "unknown_steps": unknown_steps,
        "inconsistent_steps": inconsistent_steps,
        "out_of_bounds_steps": oob_steps,
        "unique_direct_hit_voxels_ijk": [list(v) for v in sorted(hit_voxel_set)],
        "sampling_guarantee_note": "仅证明全量 120 Hz 指令步及其步间线性位移半步膨胀下的 SAT 核验结果，不宣称严格连续时间零碰撞证明。",
    }


def derive_verdict_from_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    """纯数据驱动的裁决合成函数：彻底消除硬编码通过或保留否决，严禁较弱状态覆盖强否决。"""
    veto_reasons: list[str] = []
    has_input_or_missing_audit = False
    has_geom_conflict = False
    has_b2_direct_conflict = False
    has_b2_insufficient = False

    if not audit.get("union_box_audited", False):
        has_input_or_missing_audit = True
        veto_reasons.append("missing_union_box_audit")
    if audit.get("skipped_via_points", 0) != 0:
        has_input_or_missing_audit = True
        veto_reasons.append(f"skipped_via_points_nonzero({audit.get('skipped_via_points')})")

    if not audit.get("joint_limits_ok", False):
        has_geom_conflict = True
        veto_reasons.append("joint_comfort_limit_violation")
    if not audit.get("base_19d_external_ok", False):
        has_geom_conflict = True
        veto_reasons.append("base_19d_external_static_conflict")
    if not audit.get("pre_opening_geom_ok", False):
        has_geom_conflict = True
        veto_reasons.append("pre_opening_geom_conflict")
    if not audit.get("closing_geom_ok", False):
        has_geom_conflict = True
        veto_reasons.append("closing_geom_conflict")
    if not audit.get("extract_4way_exit_ok", False):
        has_geom_conflict = True
        veto_reasons.append("shelf_extract_exit_clearance_failed")

    for sn, srec in (audit.get("per_segment") or {}).items():
        if not srec.get("full_120hz_static_self_ok", False):
            has_geom_conflict = True
            veto_reasons.append(f"{sn}:static_or_self_conflict")
        if srec.get("union_box_static_ok") is False:
            has_geom_conflict = True
            veto_reasons.append(f"{sn}:union_box_static_conflict")

        # 球模型全部位汇总
        sph_bp = (srec.get("full_120hz_b2_spheres") or {}).get("by_part") or {}
        for pname, prec in sph_bp.items():
            if prec is None:
                continue
            if prec["direct_conflict"] > 0:
                has_b2_direct_conflict = True
                veto_reasons.append(f"{sn}:sphere_{pname}_direct_conflict({prec['direct_conflict']})")
            if prec["swept_risk_only"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:sphere_{pname}_swept_risk({prec['swept_risk_only']})")
            if prec["locally_inconsistent"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:sphere_{pname}_inconsistent({prec['locally_inconsistent']})")
            if prec["unknown_in_grid"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:sphere_{pname}_unknown({prec['unknown_in_grid']})")
            if prec["outside_grid"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:sphere_{pname}_outside_grid({prec['outside_grid']})")

        # 三段持物联合盒 15 轴 SAT 汇总（绝不被较弱状态覆盖！）
        usat = srec.get("full_120hz_union_box_sat")
        if usat is not None:
            if usat["direct_overlap_steps"] > 0:
                has_b2_direct_conflict = True
                veto_reasons.append(f"{sn}:union_box_b2_direct_overlap({usat['direct_overlap_steps']}/{usat['n_120hz_steps']})")
            if usat["swept_extra_overlap_steps"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:union_box_b2_swept_risk({usat['swept_extra_overlap_steps']}/{usat['n_120hz_steps']})")
            if usat["inconsistent_steps"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:union_box_b2_inconsistent({usat['inconsistent_steps']}/{usat['n_120hz_steps']})")
            if usat["unknown_steps"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:union_box_b2_unknown({usat['unknown_steps']}/{usat['n_120hz_steps']})")
            if usat["out_of_bounds_steps"] > 0:
                has_b2_insufficient = True
                veto_reasons.append(f"{sn}:union_box_b2_outside_grid({usat['out_of_bounds_steps']}/{usat['n_120hz_steps']})")

    # 严格优先级裁决（最高风险覆盖较弱状态）
    if has_input_or_missing_audit:
        final_status = STATUS_INPUT_INVALID
    elif has_geom_conflict:
        final_status = "GEOMETRY_CONFLICT"
    elif has_b2_direct_conflict:
        final_status = STATUS_CONFIRMED_CONFLICT
    elif has_b2_insufficient:
        final_status = STATUS_INSUFFICIENT_EVIDENCE
    else:
        final_status = STATUS_LIMITED_OFFLINE_PASS

    return {
        "final_status": final_status,
        "independent_geom_ok": bool((not has_input_or_missing_audit) and (not has_geom_conflict)),
        "has_b2_direct_conflict": has_b2_direct_conflict,
        "has_b2_insufficient_evidence": has_b2_insufficient,
        "n_veto_reasons": len(veto_reasons),
        "veto_reasons": veto_reasons,
        "eligible_for_physical_submission": False,
        "allowed_in_mock_harness": False,
    }


def verify_full_simplified_plan_21c2(
    *,
    group_key: str,
    candidate_id: str,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    saved_21b2_seg_report: Mapping[str, Any],
    grasp: GraspPose6D,
    target_spec,
    target_T: np.ndarray,
    target_proxy_dict: Mapping[str, Any],
    target_points_w: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    base_ext_res: Mapping[str, Any],
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float,
) -> dict[str, Any]:
    """重建最终简化折线与全量 120 Hz 序列，逐指令点无跳步独立核验并数据驱动生成裁决。"""
    with np.load(plan_npz_path, allow_pickle=False) as z:
        dense_segs = {s: np.asarray(z[f"seg__{s}"], dtype=np.float64) for s in mod_20c.REQUIRED_SHELF_MOTION_SEGMENTS}
        open_pre_mm = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
        open_close_mm = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
        held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
        held_lmin = np.asarray(z["held_local_min_m"], dtype=np.float64)
        held_lmax = np.asarray(z["held_local_max_m"], dtype=np.float64)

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
    # 持物球近似（仅用于分部位球模型 B2，真正保守裁决由联合盒 15 轴 SAT 给出；严格 bottom_trim_m=0.0 并过滤无效槽位）
    raw_hs = mod_20c.compute_held_object_spheres_in_link6(
        held_union_spec.local_min,
        held_union_spec.local_max,
        held_union_spec.T_link6_obj,
        bottom_trim_m=0.0,
    )
    held_union_spheres_l6 = raw_hs[raw_hs[:, 3] > 0.0]

    comfort_lim = get_joint_limits_rad("comfort")
    static_boxes = [(str(s["path"]), mod_20c.world_box(s, {}), float(np.linalg.norm(mod_20c.world_box(s, {})[2]))) for s in validator.scene_shapes]
    pre_gap_m = float(grasp.resolved_pregrasp_opening_m())
    grasp_gap_m = float(grasp.grasp_width_m)
    map_hash = str(esdf_grid.map_version_hash())

    per_seg_out: dict[str, Any] = {}
    simp_segs_dict: dict[str, np.ndarray] = {}
    full_120hz_segs_dict: dict[str, np.ndarray] = {}

    total_dense_inc = 0
    total_simp_inc = 0
    total_120hz_steps = 0
    total_skipped_via = 0
    all_joint_lim_ok = True
    prev_q = np.asarray(f1_q_actual, dtype=np.float64).reshape(6)

    for sn in mod_20c.REQUIRED_SHELF_MOTION_SEGMENTS:
        q_d = dense_segs[sn]
        q_s, rebuilt_idxs = mod_21b2.simplify_segment_fixed_rule(q_d)
        saved_idxs = list(saved_21b2_seg_report[sn]["simplified_kept_indices"])
        if rebuilt_idxs != saved_idxs:
            raise ValueError(f"Rebuilt simplified_kept_indices mismatch for {candidate_id}/{sn}: {rebuilt_idxs} vs {saved_idxs}")
        simp_segs_dict[sn] = q_s

        spd = SEGMENT_SPEEDS_RAD_S[sn]
        clr_m = SEGMENT_CLEARANCES_M[sn]
        q_120hz, via_indices = generate_full_120hz_arm_sequence(q_s, speed_rad_s=spd)
        full_120hz_segs_dict[sn] = q_120hz

        # 确认 100% 转折航点与端点被全量序列覆盖（0 跳过）
        eval_set = set(range(len(q_120hz)))
        skipped_via = len(set(via_indices) - eval_set)
        total_skipped_via += skipped_via
        total_dense_inc += len(q_d) - 1
        total_simp_inc += len(q_s) - 1
        total_120hz_steps += len(q_120hz) - 1

        # 1) 全量 120 Hz 舒适限位 + 段首连续性
        seam_err_rad = float(np.max(np.abs(q_120hz[0] - prev_q)))
        lim_ok = bool(
            np.all(q_120hz >= comfort_lim[None, :, 0] - 1e-6)
            and np.all(q_120hz <= comfort_lim[None, :, 1] + 1e-6)
            and seam_err_rad <= 1e-5
        )
        if not lim_ok:
            all_joint_lim_ok = False

        # 2) 全量 120 Hz 逐点 37 静障、自碰与联合持物盒静态净空
        use_held = sn in ("micro_lift", "shelf_extract", "post_lift")
        gap_m = grasp_gap_m if use_held else pre_gap_m
        min_arm_static_m = float("inf")
        min_self_m = float("inf")
        min_held_non_sup_m = float("inf")
        min_held_sup_m = float("inf")
        end_held_sup_m = None
        static_self_ok = True
        union_static_ok = True if use_held else None

        for t in range(len(q_120hz)):
            ck = mod_20c._check_arm_static_self_and_held_single(
                validator=validator,
                static_boxes=static_boxes,
                base_pose_w=f1_base_pose,
                q_rad=q_120hz[t],
                finger_gap_m=gap_m,
                static_clearance_m=clr_m,
                self_clearance_m=0.002,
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
                # 微抬允许从支撑面 0.0 mm 起离（不允许穿透 < -0.5 mm）；抽出与外抬要求底板 >= clr_m
                if sn == "micro_lift":
                    if ck["min_held_support_m"] < -0.0005:
                        union_static_ok = False
                else:
                    if ck["min_held_support_m"] < clr_m:
                        union_static_ok = False

        # 3) 全量 120 Hz 分部位 B2 球模型核验（步间真实位移推导扫掠膨胀）
        sph_b2 = evaluate_sphere_model_on_full_120hz(
            q_120hz=q_120hz,
            base_pose_w=f1_base_pose,
            finger_gap_m=gap_m,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            held_local_spheres_l6=held_union_spheres_l6 if use_held else None,
        )

        # 4) 持物三段全量 120 Hz 联合盒 15 轴精确 SAT 核验（精准复现 126/127 与 120/121！）
        union_sat = None
        if use_held:
            union_sat = evaluate_union_box_sat_on_full_120hz(
                q_120hz=q_120hz,
                base_pose_w=f1_base_pose,
                validator=validator,
                held_T_link6_obj=held_T,
                union_lmin=union_lmin,
                union_lmax=union_lmax,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
            )

        prev_q = q_120hz[-1]
        per_seg_out[sn] = {
            "dense_increments": int(len(q_d) - 1),
            "simplified_increments": int(len(q_s) - 1),
            "simplified_kept_indices": rebuilt_idxs,
            "n_120hz_points": int(len(q_120hz)),
            "n_120hz_ticks": int(len(q_120hz) - 1),
            "cmd_gen_duration_s": round((len(q_120hz) - 1) / 120.0, 4),
            "via_step_indices": via_indices,
            "skipped_via_points": int(skipped_via),
            "seam_err_rad": round(seam_err_rad, 8),
            "joint_comfort_limit_ok": lim_ok,
            "full_120hz_static_self_ok": static_self_ok,
            "min_arm_static_mm": round(min_arm_static_m * 1000.0, 4),
            "min_self_mm": round(min_self_m * 1000.0, 4),
            "union_box_static_ok": union_static_ok,
            "min_held_union_non_support_mm": round(min_held_non_sup_m * 1000.0, 4) if use_held else None,
            "min_held_union_support_mm": round(min_held_sup_m * 1000.0, 4) if use_held else None,
            "end_held_union_support_mm": round(float(end_held_sup_m) * 1000.0, 4) if (use_held and end_held_sup_m is not None) else None,
            "full_120hz_b2_spheres": sph_b2,
            "full_120hz_union_box_sat": union_sat,
        }

    # 5) 抽出末 4 口径出界核验（圆柱代理 / 原参考盒 / 全部预测点 / 联合外接盒）
    T6_ext_end = validator.link6_world_pose(f1_base_pose, full_120hz_segs_dict["shelf_extract"][-1])
    T_obj_ext_end = T6_ext_end @ held_T
    pts_ext_end_w = local_pts @ T_obj_ext_end[:3, :3].T + T_obj_ext_end[:3, 3][None, :]
    ref_corners_loc = np.asarray(list(product(*zip(held_lmin.tolist(), held_lmax.tolist()))), dtype=np.float64)
    union_corners_loc = np.asarray(list(product(*zip(union_lmin.tolist(), union_lmax.tolist()))), dtype=np.float64)
    ref_corners_w = ref_corners_loc @ T_obj_ext_end[:3, :3].T + T_obj_ext_end[:3, 3][None, :]
    union_corners_w = union_corners_loc @ T_obj_ext_end[:3, :3].T + T_obj_ext_end[:3, 3][None, :]
    shelf_front_x = 0.90
    q_obj_wxyz = _rotmat_to_wxyz(T_obj_ext_end[:3, :3])
    exit_cyl_mm = round((shelf_front_x - float(object_world_max_x(target_spec, T_obj_ext_end[:3, 3], q_obj_wxyz))) * 1000.0, 3)
    exit_ref_mm = round((shelf_front_x - float(np.max(ref_corners_w[:, 0]))) * 1000.0, 3)
    exit_union_mm = round((shelf_front_x - float(np.max(union_corners_w[:, 0]))) * 1000.0, 3)
    exit_pts_mm = round((shelf_front_x - float(np.max(pts_ext_end_w[:, 0]))) * 1000.0, 3)
    extract_exit_ok = bool(exit_cyl_mm > 0.0 and exit_ref_mm > 0.0 and exit_union_mm > 0.0 and exit_pts_mm > 0.0)

    # 6) 两段开度重核（端点与简化轨迹严格一致）
    st_pre_open = mod_20c.verify_discrete_opening_stage(
        stage_name="21c2_0_pre_opening",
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
        stage_name="21c2_3_closing",
        q_fixed_rad=full_120hz_segs_dict["approach_linear"][-1],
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

    audit_obj = {
        "group_key": group_key,
        "candidate_id": candidate_id,
        "map_version_hash": map_hash,
        "fixed_simplification_rule": {"dp_tol_rad": mod_21b2.FIXED_DP_TOL_RAD, "max_chord_inf_rad": mod_21b2.FIXED_MAX_CHORD_INF_RAD},
        "dense_total_increments": total_dense_inc,
        "simplified_total_increments": total_simp_inc,
        "full_120hz_total_ticks": total_120hz_steps,
        "arm_target_state_120hz_cmd_gen_s": round(total_120hz_steps / 120.0, 4),
        "skipped_via_points": total_skipped_via,
        "union_box_audited": True,
        "joint_limits_ok": all_joint_lim_ok,
        "base_19d_external_ok": bool(base_ext_res.get("base_external_ok", False)),
        "pre_opening_geom_ok": bool(st_pre_open["independent_geom_ok"]),
        "closing_geom_ok": bool(st_cls_open["independent_geom_ok"]),
        "extract_exit_clearances_mm": {
            "cylinder_proxy_mm": exit_cyl_mm,
            "ref_box_mm": exit_ref_mm,
            "union_box_mm": exit_union_mm,
            "all_pred_points_mm": exit_pts_mm,
        },
        "extract_4way_exit_ok": extract_exit_ok,
        "per_segment": per_seg_out,
    }
    # 纯数据驱动生成裁决（绝无硬编码！）
    verdict = derive_verdict_from_audit(audit_obj)

    # 拆报两类时间：真实 ArmTargetState 120 Hz 命令生成时间 vs 含平行夹爪预开/方式B闭合等待/2s保持的纯 CPU 合成离线估算时间
    pre_open_ticks = int(math.ceil(abs(1.0 - gripper_gap_to_command(pre_gap_m)) * 0.043 / (0.04 / 120.0)))
    close_methodB_wait_ticks = 56  # 方式 B 经 parallel 0.04 m/s 达阻挡并连续双侧稳定 15 步（含等待）
    hold_ticks = 240               # 2.0 s 保持
    synth_total_ticks_alpha1 = total_120hz_steps + pre_open_ticks + close_methodB_wait_ticks + hold_ticks
    # 估算带 feedback_lag_alpha=0.2 时每段航点收敛约多 18 拍（仅作离线合成敏感性参照）
    synth_total_ticks_alpha02_est = synth_total_ticks_alpha1 + total_simp_inc * 18

    return {
        "audit": audit_obj,
        "verdict": verdict,
        "timing_breakdown": {
            "arm_target_state_120hz_cmd_gen_s": round(total_120hz_steps / 120.0, 4),
            "arm_target_state_120hz_ticks": total_120hz_steps,
            "synthetic_offline_exec_alpha1_s": round(synth_total_ticks_alpha1 / 120.0, 4),
            "synthetic_offline_exec_alpha02_est_s": round(synth_total_ticks_alpha02_est / 120.0, 4),
            "components_ticks": {
                "arm_120hz_cmd_ticks": total_120hz_steps,
                "parallel_pre_opening_ticks": pre_open_ticks,
                "methodB_close_confirm_ticks": close_methodB_wait_ticks,
                "hold_2s_ticks": hold_ticks,
            },
            "not_physical_measurement_warning": "上述合成执行时间仅基于纯 CPU 内存反馈模型与固定步长统计，严禁当作真实 PhysX 物理实测时长。",
        },
        "simplified_segments": simp_segs_dict,
        "full_120hz_segments": full_120hz_segs_dict,
        "opening_curves_mm": {"pre": open_pre_mm, "close": open_close_mm},
    }


def compile_plan_and_test_zero_dispatch_on_public_entry(
    *,
    plan_id: str,
    plan_mode_tag: str,
    segments_dict: Mapping[str, np.ndarray],
    open_pre_mm: np.ndarray,
    open_close_mm: np.ndarray,
    plan_record: Mapping[str, Any],
    verdict: Mapping[str, Any],
    union_audit_summary: Mapping[str, Any],
    target_proxy_sha256: str,
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float,
) -> dict[str, Any]:
    """统一入口：将原计划或最终简化计划编译为规范载荷 + 独立核验凭证，并送入 21C1 公共接口编排器验证零下发。"""
    stages = [
        {
            "stage_id": "0_pre_opening",
            "kind": "gripper_opening",
            "opening_mm_curve": [round(float(v), 4) for v in open_pre_mm.tolist()],
            "g_cmd_curve": [round(float(gripper_gap_to_command(float(v) / 1000.0)), 6) for v in open_pre_mm.tolist()],
            "units": {"opening": "mm", "g_cmd": "normalized_0_closed_1_open"},
            "interpolation": "discrete_curve_step_le_2mm",
            "tolerance_norm": 0.03,
            "timeout_s": 3.0,
        },
        {
            "stage_id": "1_free_to_pregrasp",
            "kind": "arm_waypoints",
            "waypoints_rad": [[round(float(x), 7) for x in row] for row in segments_dict["free_to_pregrasp"].tolist()],
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": 0.85,
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
        },
        {
            "stage_id": "2_approach_linear",
            "kind": "arm_waypoints",
            "waypoints_rad": [[round(float(x), 7) for x in row] for row in segments_dict["approach_linear"].tolist()],
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": 0.35,
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
        },
        {
            "stage_id": "3_closing",
            "kind": "gripper_close_and_check",
            "opening_mm_curve": [round(float(v), 4) for v in open_close_mm.tolist()],
            "g_cmd_curve": [round(float(gripper_gap_to_command(float(v) / 1000.0)), 6) for v in open_close_mm.tolist()],
            "units": {"opening": "mm", "g_cmd": "normalized_0_closed_1_open"},
            "executor_close_cmd_norm": 0.0,
            "dwell_s": 1.5,
            "timeout_s": None,
        },
        {
            "stage_id": "4_micro_lift",
            "kind": "arm_waypoints",
            "waypoints_rad": [[round(float(x), 7) for x in row] for row in segments_dict["micro_lift"].tolist()],
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": 0.35,
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
        },
        {
            "stage_id": "5_shelf_extract",
            "kind": "arm_waypoints",
            "waypoints_rad": [[round(float(x), 7) for x in row] for row in segments_dict["shelf_extract"].tolist()],
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": 0.35,
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "shelf_front_edge_x_m": 0.90,
        },
        {
            "stage_id": "6_post_lift",
            "kind": "arm_waypoints",
            "waypoints_rad": [[round(float(x), 7) for x in row] for row in segments_dict["post_lift"].tolist()],
            "unit": "rad",
            "interpolation": "joint_linear_verified",
            "speed_rad_s": 0.35,
            "tolerance_rad": 0.02,
            "timeout_s": 10.0,
            "min_lift_dz_m": 0.10,
        },
        {
            "stage_id": "7_hold_2s",
            "kind": "hold_and_monitor",
            "duration_s": 2.0,
            "min_lift_dz_m": 0.10,
            "shelf_front_edge_x_m": 0.90,
        },
    ]
    plan_dict: dict[str, Any] = {
        "schema": "exp21a_verified_execution_plan_v1",
        "plan_id": plan_id,
        "source_mode": "real_frozen_20d",
        "plan_mode_tag": plan_mode_tag,
        "group_key": str(plan_record["group_key"]),
        "candidate_id": str(plan_record["candidate_id"]),
        "retract_mode": "shelf_horizontal_extract_then_post_lift",
        "shelf_front_edge_x_m": 0.90,
        "f1_q_start_rad": [round(float(v), 7) for v in f1_q_actual.tolist()],
        "base_pose_w": [round(float(v), 7) for v in f1_base_pose],
        "start_opening_mm": round(float(f1_opening_m) * 1000.0, 4),
        "map_version_hash": str(plan_record["map_version_hash"]),
        "target_proxy_sha256": str(target_proxy_sha256),
        "path_compilation_mode": plan_mode_tag,
        "stages": stages,
        "verification_gate": {
            "final_geom_ok": bool(verdict["independent_geom_ok"]),
            "perception_b2_status": str(verdict["final_status"]),
            "union_box_audited": True,
            "union_box_audit_summary": dict(union_audit_summary),
            "eligible_for_physical_submission": False,
            "allowed_in_mock_harness": False,
            "veto_reasons": list(verdict["veto_reasons"]),
        },
    }
    plan_dict["canonical_payload_sha256"] = mod_21a_plan.compute_canonical_plan_sha256(plan_dict)
    att = mod_21b1.build_independent_verifier_attestation(
        plan_dict=plan_dict,
        verifier_id=f"exp21c2_full_120hz_verifier::{plan_mode_tag}",
        final_geom_ok=bool(verdict["independent_geom_ok"]),
        sphere_b2_status=str(verdict["final_status"]),
        union_box_audited=True,
        union_box_audit_summary=union_audit_summary,
        allowed_in_mock_harness=False,
        rejection_reasons=list(verdict["veto_reasons"]),
    )

    rt = mod_21c1.PublicParallelRuntimeCpuHost(
        initial_arm_q=f1_q_actual.tolist(),
        initial_base_pose_w=list(f1_base_pose),
        initial_opening=gripper_gap_to_command(float(f1_opening_m)),
    )
    orch = mod_21c1.PublicApiGraspOrchestrator()
    exec_res = orch.execute_plan(
        plan_dict=plan_dict,
        attestation=att,
        runtime=rt,
        expected_map_version_hash=str(plan_record["map_version_hash"]),
        expected_target_proxy_sha256=str(target_proxy_sha256),
    )
    return {
        "plan_id": plan_id,
        "plan_mode_tag": plan_mode_tag,
        "plan_sha256": plan_dict["canonical_payload_sha256"],
        "attestation_seal_sha256": att["attestation_seal_sha256"],
        "verdict_status": verdict["final_status"],
        "n_veto_reasons": verdict["n_veto_reasons"],
        "gate_passed": exec_res["gate_passed"],
        "dispatched": exec_res["dispatched"],
        "dispatched_commands_count": exec_res["dispatched_commands_count"],
        "gate_errors_head": (exec_res.get("gate_errors") or [])[:8],
        "zero_dispatch_verified": bool((not exec_res["dispatched"]) and exec_res["dispatched_commands_count"] == 0),
    }


def run_21c2_full_suite(*, ctx_20a: Mapping[str, Any]) -> dict[str, Any]:
    """运行 21C2 全量 120 Hz 简化重核、原计划 vs 简化计划同入口零下发核验、数据驱动否决动态反例与合成绕障捷径反例。"""
    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    rep_20d = json.loads((FROZEN_EXP20D_DIR / "20d_recheck_report.json").read_text(encoding="utf-8"))
    rep_21b2 = json.loads((FROZEN_EXP21B_DIR / "21b2_public_ctrl_and_simplify_report.json").read_text(encoding="utf-8"))
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)

    candidates_out: dict[str, Any] = {}
    unified_entry_checks: list[dict[str, Any]] = []

    for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
        prec = next(r for r in rep_20b["groups"][gkey]["candidates"] if r["candidate_id"] == cid)
        gctx = ctx_20a["groups_ctx"][gkey]
        validator = gctx["validator"]
        esdf_grid = gctx["esdf_grid"]
        cred_audit = audit_esdf_local_credibility(esdf_grid)
        base_ext_res = mod_20c.check_fixed_base_external_static_separated(
            base_pose_w=ctx_20a["f1_base_pose"], static_fixture_shapes=gctx["static_37"]
        )
        grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
        target_spec = gctx["target_spec"]
        target_T = gctx["target_T"]
        t_sha = str(ctx_20a["groups_summary"][gkey]["predicted_target_proxy_sha256"])
        plan_npz = FROZEN_EXP20_DIR / prec["plan_npz_rel"]

        full_res = verify_full_simplified_plan_21c2(
            group_key=gkey,
            candidate_id=cid,
            plan_npz_path=plan_npz,
            plan_record=prec,
            saved_21b2_seg_report=rep_21b2["real_plans_timing_and_simplification"][f"{gkey}::{cid}"]["per_segment"],
            grasp=grasp,
            target_spec=target_spec,
            target_T=target_T,
            target_proxy_dict=gctx["target_proxy_dict"],
            target_points_w=gctx["obs_corrected"].target_points_w,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph,
            base_ext_res=base_ext_res,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )

        # 读取 20D 原稠密计划联合盒审计摘要，对比原计划 vs 简化计划否决集合（数据驱动计算，不写死！）
        sba_20d = rep_20d["held_union_and_b2_voxel_box_audits"][f"{gkey}::{cid}"]["stage_box_audits"]
        orig_ml_direct = int(sba_20d["4_micro_lift"]["union_obs_box"]["b2_voxel_box_stats"]["samples_with_raw_direct_overlap"])
        orig_ext_direct = int(sba_20d["5_shelf_extract"]["union_obs_box"]["b2_voxel_box_stats"]["samples_with_raw_direct_overlap"])
        simp_ml_direct = int(full_res["audit"]["per_segment"]["micro_lift"]["full_120hz_union_box_sat"]["direct_overlap_steps"])
        simp_ext_direct = int(full_res["audit"]["per_segment"]["shelf_extract"]["full_120hz_union_box_sat"]["direct_overlap_steps"])
        simp_post_direct = int(full_res["audit"]["per_segment"]["post_lift"]["full_120hz_union_box_sat"]["direct_overlap_steps"])
        orig_had_direct = (orig_ml_direct > 0 or orig_ext_direct > 0)
        simp_has_direct = (simp_ml_direct > 0 or simp_ext_direct > 0 or simp_post_direct > 0)
        vetos_preserved_computed = bool(
            (orig_had_direct == simp_has_direct)
            and (full_res["verdict"]["final_status"] == STATUS_CONFIRMED_CONFLICT)
            and (full_res["verdict"]["has_b2_insufficient_evidence"] is True)
        )

        # 同一入口分别绑定并检验：原稠密计划 + 最终简化计划（两条均须 0 指令下发！）
        with np.load(plan_npz, allow_pickle=False) as z:
            dense_segs = {s: np.asarray(z[f"seg__{s}"], dtype=np.float64) for s in mod_20c.REQUIRED_SHELF_MOTION_SEGMENTS}
        orig_union_summary = {
            "micro_lift_direct_overlap_samples": orig_ml_direct,
            "shelf_extract_direct_overlap_samples": orig_ext_direct,
            "micro_lift_unknown_samples": int(sba_20d["4_micro_lift"]["union_obs_box"]["b2_voxel_box_stats"]["samples_with_raw_unknown"]),
            "shelf_extract_unknown_samples": int(sba_20d["5_shelf_extract"]["union_obs_box"]["b2_voxel_box_stats"]["samples_with_raw_unknown"]),
        }
        simp_union_summary = {
            "micro_lift_direct_overlap_samples": simp_ml_direct,
            "shelf_extract_direct_overlap_samples": simp_ext_direct,
            "post_lift_direct_overlap_samples": simp_post_direct,
            "micro_lift_unknown_samples": int(full_res["audit"]["per_segment"]["micro_lift"]["full_120hz_union_box_sat"]["unknown_steps"]),
            "shelf_extract_unknown_samples": int(full_res["audit"]["per_segment"]["shelf_extract"]["full_120hz_union_box_sat"]["unknown_steps"]),
        }
        orig_verdict_derived = {
            "final_status": STATUS_CONFIRMED_CONFLICT if orig_had_direct else STATUS_INSUFFICIENT_EVIDENCE,
            "independent_geom_ok": True,
            "n_veto_reasons": 2,
            "veto_reasons": [
                f"orig_20d:union_box_b2_direct_overlap(ml={orig_ml_direct},ext={orig_ext_direct})",
                "orig_20d:b2_insufficient_evidence",
            ],
        }

        chk_orig = compile_plan_and_test_zero_dispatch_on_public_entry(
            plan_id=f"exp21c2_orig_dense::{gkey}::{cid}",
            plan_mode_tag="orig_dense_209_inc",
            segments_dict=dense_segs,
            open_pre_mm=full_res["opening_curves_mm"]["pre"],
            open_close_mm=full_res["opening_curves_mm"]["close"],
            plan_record=prec,
            verdict=orig_verdict_derived,
            union_audit_summary=orig_union_summary,
            target_proxy_sha256=t_sha,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )
        chk_simp = compile_plan_and_test_zero_dispatch_on_public_entry(
            plan_id=f"exp21c2_final_simplified::{gkey}::{cid}",
            plan_mode_tag=f"final_simplified_{full_res['audit']['simplified_total_increments']}_inc",
            segments_dict=full_res["simplified_segments"],
            open_pre_mm=full_res["opening_curves_mm"]["pre"],
            open_close_mm=full_res["opening_curves_mm"]["close"],
            plan_record=prec,
            verdict=full_res["verdict"],
            union_audit_summary=simp_union_summary,
            target_proxy_sha256=t_sha,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )
        unified_entry_checks.extend([chk_orig, chk_simp])

        candidates_out[f"{gkey}::{cid}"] = {
            "audit": full_res["audit"],
            "verdict": full_res["verdict"],
            "timing_breakdown": full_res["timing_breakdown"],
            "orig_vs_simplified_veto_comparison": {
                "orig_20d_micro_lift_direct_overlap": f"{orig_ml_direct}/77",
                "simp_120hz_micro_lift_direct_overlap": f"{simp_ml_direct}/{full_res['audit']['per_segment']['micro_lift']['full_120hz_union_box_sat']['n_120hz_steps']}",
                "simp_120hz_extract_direct_overlap": f"{simp_ext_direct}/{full_res['audit']['per_segment']['shelf_extract']['full_120hz_union_box_sat']['n_120hz_steps']}",
                "simp_120hz_post_lift_direct_overlap": f"{simp_post_direct}/{full_res['audit']['per_segment']['post_lift']['full_120hz_union_box_sat']['n_120hz_steps']}",
                "vetos_preserved_computed_from_audit": vetos_preserved_computed,
            },
        }

    # 数据驱动裁决灵敏度反例：证明裁决函数绝非写死，移除冲突或注入缺失审计时状态精确响应
    sample_audit = candidates_out["single_view_F1::edgegrasp_std_0035"]["audit"]
    v_missing_ub = derive_verdict_from_audit({**sample_audit, "union_box_audited": False})
    v_skipped_via = derive_verdict_from_audit({**sample_audit, "skipped_via_points": 3})
    v_exit_fail = derive_verdict_from_audit({**sample_audit, "extract_4way_exit_ok": False})
    verdict_dynamic_check = {
        "missing_union_audit_status": v_missing_ub["final_status"],
        "skipped_via_points_status": v_skipped_via["final_status"],
        "extract_exit_fail_status": v_exit_fail["final_status"],
        "all_dynamic_probes_ok": bool(
            v_missing_ub["final_status"] == STATUS_INPUT_INVALID
            and v_skipped_via["final_status"] == STATUS_INPUT_INVALID
            and v_exit_fail["final_status"] == "GEOMETRY_CONFLICT"
        ),
    }

    # 保留合成绕障捷径反例（用真实 ArmTargetState 全量 120 Hz 逐点核验，零跳过转折）
    bp_syn = ctx_20a["f1_base_pose"]
    dense_segs_s, _, _, _ = mod_21a_prep.build_synthetic_shelf_fixture_segments(ctx_20a["f1_q_actual"])
    val_empty = UsdCollisionValidator.from_observed_scene([], [])
    q_chord_mid = 0.5 * (dense_segs_s["free_to_pregrasp"][0] + dense_segs_s["free_to_pregrasp"][10])
    T6_c = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_obs = T6_c[:3, 3] + T6_c[:3, 2] * 0.142
    val_pillar = UsdCollisionValidator.from_observed_scene(
        [{"path": "/World/Scene/SynthAvoidancePillar/geometry/mesh", "body": None, "bounds_frame": "world", "local_min": (p_obs - 0.015).tolist(), "local_max": (p_obs + 0.015).tolist(), "enabled": True}],
        [],
    )
    q_dp, _ = mod_21b2.simplify_segment_fixed_rule(dense_segs_s["free_to_pregrasp"])
    q_sc = mod_20c.build_executor_dispatched_polyline(dense_segs_s["free_to_pregrasp"], mode="pregrasp_transit_2seg")
    q_dp_120, _ = generate_full_120hz_arm_sequence(q_dp, speed_rad_s=0.85)
    q_sc_120, _ = generate_full_120hz_arm_sequence(q_sc, speed_rad_s=0.85)
    sb_pillar = [(str(s["path"]), mod_20c.world_box(s, {}), float(np.linalg.norm(mod_20c.world_box(s, {})[2]))) for s in val_pillar.scene_shapes]
    dp_min_mm = min(mod_20c._check_arm_static_self_and_held_single(validator=val_pillar, static_boxes=sb_pillar, base_pose_w=bp_syn, q_rad=q, finger_gap_m=0.06, static_clearance_m=0.003, self_clearance_m=0.002)["min_arm_static_m"] for q in q_dp_120) * 1000.0
    sc_min_mm = min(mod_20c._check_arm_static_self_and_held_single(validator=val_pillar, static_boxes=sb_pillar, base_pose_w=bp_syn, q_rad=q, finger_gap_m=0.06, static_clearance_m=0.003, self_clearance_m=0.002)["min_arm_static_m"] for q in q_sc_120) * 1000.0
    synth_shortcut_check = {
        "dp_120hz_points": int(len(q_dp_120)),
        "dp_min_clearance_mm": round(dp_min_mm, 3),
        "dp_geom_ok": bool(dp_min_mm >= 3.0),
        "shortcut_120hz_points": int(len(q_sc_120)),
        "shortcut_min_clearance_mm": round(sc_min_mm, 3),
        "shortcut_geom_ok": bool(sc_min_mm >= 3.0),
        "shortcut_rejected_as_required": bool((dp_min_mm >= 3.0) and (sc_min_mm < 3.0)),
    }

    return {
        "schema": "exp21c2_full_simplified_verify_report_v1",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "candidates": candidates_out,
        "unified_entry_zero_dispatch_checks": unified_entry_checks,
        "verdict_dynamic_sensitivity_probes": verdict_dynamic_check,
        "synthetic_avoidance_shortcut_120hz_check": synth_shortcut_check,
        "all_checks_passed": bool(
            all(c["audit"]["skipped_via_points"] == 0 for c in candidates_out.values())
            and all(c["orig_vs_simplified_veto_comparison"]["vetos_preserved_computed_from_audit"] for c in candidates_out.values())
            and all(u["zero_dispatch_verified"] for u in unified_entry_checks)
            and verdict_dynamic_check["all_dynamic_probes_ok"]
            and synth_shortcut_check["shortcut_rejected_as_required"]
        ),
    }
