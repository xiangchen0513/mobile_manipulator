#!/usr/bin/env python3
"""exp20D 扩展独立诊断模块（纯 CPU，不修改公共源码与历史归档）。

覆盖任务书 20D 第 3、4、5 项核心能力：
1. 持物参考盒与全部有限预测目标点的物体系联合外接盒（Union OBB）连续细分静态核验与出界净空对照；
2. 27 个内接球角部外露量核算 + 保守 B2 体素盒 vs 持物盒精确 15 轴 SAT 相交诊断（严禁将 27 内接球称为全包络）；
3. 0037 水平抽出段零基区间 11、球 24 的局部加密对照（保留 mult=1 原判风险与变化原因）；
4. 到达抓取位 4 条轨迹的进指逐航点指体复查、指垫内腔点云 Y 分布、旧执行器开度/闭合语义差异与失抓继续闭合至 2 mm 机械最小间隙诊断；
5. 完整 20D 负例套件（同时覆盖候选入口 evaluate_full_plan_candidate_20c 与上层回放入口 run_exp20_pipeline）。
"""
from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP20_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP20_LAUNCH))

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import run_exp20_full_chain as mod_run
from mobile_manipulator.contracts.grasp_types import GraspPose6D, HeldObjectSpec, object_world_max_x
from mobile_manipulator.contracts.gripper_geometry import (
    FINGER_BOX_HALF_XYZ_M,
    PARALLEL_FINGER_CENTER_Z_M,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    gripper_command_to_gap,
    gripper_gap_to_command,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.planning.curobo.xarm6_model import (
    ATTACHED_OBJECT_MAX_SPHERES,
    compute_held_object_spheres_in_link6,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    evaluate_spheres_against_esdf_volume,
)
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator, _fast_box_separation


def _obb_corners_world(center: np.ndarray, R: np.ndarray, half: np.ndarray) -> np.ndarray:
    signs = np.array(list(product((-1.0, 1.0), repeat=3)), dtype=np.float64)
    return center[None, :] + (signs * half[None, :]) @ R.T


def _obb_intersects_axis_aligned_voxels_sat(
    obb_center_local: np.ndarray,
    obb_R_local: np.ndarray,
    obb_half: np.ndarray,
    voxel_centers_local: np.ndarray,
    voxel_half: float,
    eps: float = 1e-9,
) -> np.ndarray:
    """向量化精确 15 轴 SAT：判断旋转 OBB 是否与一组世界对齐体素立方体相交（在网格局部坐标系下）。"""
    # voxel_centers_local: (M, 3), obb_center_local: (3,), obb_R_local: (3, 3) 列向量为 OBB 三轴
    if len(voxel_centers_local) == 0:
        return np.zeros((0,), dtype=bool)
    t_world = voxel_centers_local - obb_center_local[None, :]  # (M, 3)
    R = obb_R_local
    absR = np.abs(R) + eps
    ea = obb_half  # (3,)
    eb = float(voxel_half)

    # 1) 3 个网格坐标轴（体素轴）
    ra_world = absR @ ea  # (3,)
    mask = np.all(np.abs(t_world) <= (ra_world[None, :] + eb + eps), axis=1)
    if not mask.any():
        return mask

    # 2) 3 个 OBB 自身轴
    t_obb = t_world[mask] @ R  # (K, 3)
    rb_obb = np.sum(absR, axis=0) * eb  # (3,)
    sub_ok = np.all(np.abs(t_obb) <= (ea[None, :] + rb_obb[None, :] + eps), axis=1)
    idx_active = np.flatnonzero(mask)
    mask[idx_active[~sub_ok]] = False
    if not mask.any():
        return mask

    # 3) 9 个叉积轴：e_i(world) x u_j(obb)
    t_act = t_world[mask]
    idx_active = np.flatnonzero(mask)
    alive = np.ones((len(idx_active),), dtype=bool)
    eye3 = np.eye(3, dtype=np.float64)
    for i in range(3):
        ei = eye3[i]
        for j in range(3):
            axis = np.cross(ei, R[:, j])
            nrm = float(np.linalg.norm(axis))
            if nrm < 1e-8:
                continue
            axis = axis / nrm
            proj_t = np.abs(t_act @ axis)
            ra_p = float(np.sum(np.abs(R.T @ axis) * ea))
            rb_p = float(np.sum(np.abs(axis)) * eb)
            alive &= proj_t <= (ra_p + rb_p + eps)
            if not alive.any():
                mask[idx_active] = False
                return mask
    mask[idx_active[~alive]] = False
    return mask


def evaluate_obb_against_b2_voxels_conservative(
    *,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    obb_center_w: np.ndarray,
    obb_R_w: np.ndarray,
    obb_half_m: np.ndarray,
    swept_pad_m: float = 0.0,
) -> dict[str, Any]:
    """保守 B2 体素盒 vs 旋转持物盒精确 15 轴 SAT 诊断（区分直接重叠、扫掠膨胀风险、未知、不一致与图外）。"""
    vs = float(esdf_grid.voxel_size_m)
    half_vs = 0.5 * vs
    nx, ny, nz = esdf_grid.shape_xyz
    T_inv = np.linalg.inv(esdf_grid.pose_matrix())

    # 变换到 B2 网格中心坐标系（与 pregrasp_safety_verifier.py L491-501 严格一致）
    c_loc = T_inv[:3, :3] @ np.asarray(obb_center_w, dtype=np.float64) + T_inv[:3, 3]
    R_loc = T_inv[:3, :3] @ np.asarray(obb_R_w, dtype=np.float64)
    half_raw = np.asarray(obb_half_m, dtype=np.float64)
    pad = max(0.0, float(swept_pad_m))
    half_swp = half_raw + pad

    half_span = np.array([0.5 * nx * vs, 0.5 * ny * vs, 0.5 * nz * vs], dtype=np.float64)
    aabb_raw_half = np.abs(R_loc) @ half_raw
    aabb_swp_half = np.abs(R_loc) @ half_swp
    raw_oob = bool(np.any(c_loc - aabb_raw_half < -half_span - 1e-9) or np.any(c_loc + aabb_raw_half > half_span + 1e-9))
    swp_oob = bool(np.any(c_loc - aabb_swp_half < -half_span - 1e-9) or np.any(c_loc + aabb_swp_half > half_span + 1e-9))

    mid_ijk = 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)
    f_lo = (c_loc - aabb_swp_half) / vs + mid_ijk - 0.5
    f_hi = (c_loc + aabb_swp_half) / vs + mid_ijk + 0.5
    lo_idx = np.maximum(np.floor(f_lo).astype(int), 0)
    hi_idx = np.minimum(np.ceil(f_hi).astype(int), np.array([nx - 1, ny - 1, nz - 1], dtype=int))
    if np.any(lo_idx > hi_idx):
        return {
            "raw_out_of_bounds": True,
            "swept_out_of_bounds": True,
            "n_raw_voxels": 0,
            "n_raw_direct_overlap": 0,
            "n_raw_unknown": 0,
            "n_raw_inconsistent": 0,
            "n_raw_known_free": 0,
            "n_swept_extra_overlap": 0,
            "n_swept_extra_unknown": 0,
        }

    ix = np.arange(lo_idx[0], hi_idx[0] + 1)
    iy = np.arange(lo_idx[1], hi_idx[1] + 1)
    iz = np.arange(lo_idx[2], hi_idx[2] + 1)
    cx_sub = (ix.astype(np.float64) - 0.5 * (nx - 1)) * vs
    cy_sub = (iy.astype(np.float64) - 0.5 * (ny - 1)) * vs
    cz_sub = (iz.astype(np.float64) - 0.5 * (nz - 1)) * vs
    gx, gy, gz = np.meshgrid(cx_sub, cy_sub, cz_sub, indexing="ij")
    v_centers = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    hit_swp = _obb_intersects_axis_aligned_voxels_sat(c_loc, R_loc, half_swp, v_centers, half_vs)
    if not hit_swp.any():
        return {
            "raw_out_of_bounds": raw_oob,
            "swept_out_of_bounds": swp_oob,
            "n_raw_voxels": 0,
            "n_raw_direct_overlap": 0,
            "n_raw_unknown": 0,
            "n_raw_inconsistent": 0,
            "n_raw_known_free": 0,
            "n_swept_extra_overlap": 0,
            "n_swept_extra_unknown": 0,
        }

    if pad > 1e-9:
        hit_raw = np.zeros_like(hit_swp)
        hit_raw[hit_swp] = _obb_intersects_axis_aligned_voxels_sat(c_loc, R_loc, half_raw, v_centers[hit_swp], half_vs)
    else:
        hit_raw = hit_swp

    eff_obs = np.asarray(cred_audit["eff_obs"], dtype=bool)
    loc_inc = np.asarray(cred_audit["locally_inconsistent_mask"], dtype=bool)
    esdf_sub = esdf_grid.esdf_m[lo_idx[0] : hi_idx[0] + 1, lo_idx[1] : hi_idx[1] + 1, lo_idx[2] : hi_idx[2] + 1].reshape(-1)
    obs_sub = eff_obs[lo_idx[0] : hi_idx[0] + 1, lo_idx[1] : hi_idx[1] + 1, lo_idx[2] : hi_idx[2] + 1].reshape(-1)
    inc_sub = loc_inc[lo_idx[0] : hi_idx[0] + 1, lo_idx[1] : hi_idx[1] + 1, lo_idx[2] : hi_idx[2] + 1].reshape(-1)

    raw_obs = hit_raw & obs_sub
    raw_unk = hit_raw & (~obs_sub)
    raw_dir = raw_obs & (esdf_sub <= 0.0)
    raw_inc = raw_obs & inc_sub
    raw_free = raw_obs & (esdf_sub > 0.0) & (~inc_sub)

    extra_swp = hit_swp & (~hit_raw)
    swp_extra_dir = extra_swp & obs_sub & (esdf_sub <= 0.0)
    swp_extra_unk = extra_swp & (~obs_sub)

    return {
        "raw_out_of_bounds": raw_oob,
        "swept_out_of_bounds": swp_oob,
        "n_raw_voxels": int(hit_raw.sum()),
        "n_raw_direct_overlap": int(raw_dir.sum()),
        "n_raw_unknown": int(raw_unk.sum()),
        "n_raw_inconsistent": int(raw_inc.sum()),
        "n_raw_known_free": int(raw_free.sum()),
        "n_swept_extra_overlap": int(swp_extra_dir.sum()),
        "n_swept_extra_unknown": int(swp_extra_unk.sum()),
    }


def audit_held_union_and_b2_voxel_box(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    grasp: GraspPose6D,
    target_spec,
    target_T: np.ndarray,
    target_points_w: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    f1_base_pose: tuple[float, float, float],
) -> dict[str, Any]:
    """对完整 5 段计划（0030/0035/0037）执行原参考盒 vs 联合外接盒静态连续核验、出界净空与保守 B2 体素盒相交诊断。"""
    with np.load(plan_npz_path, allow_pickle=False) as z:
        segs = {k[len("seg__"):]: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("seg__")}
        held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
        held_lmin = np.asarray(z["held_local_min_m"], dtype=np.float64)
        held_lmax = np.asarray(z["held_local_max_m"], dtype=np.float64)

    pts_w = np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3)
    finite_mask = np.all(np.isfinite(pts_w), axis=1)
    pts_finite = pts_w[finite_mask]

    # 在预测目标物体系下计算点云相对坐标与越界突出点（不静默删除任何点！）
    T0 = np.asarray(target_T, dtype=np.float64).reshape(4, 4)
    local_pts = (pts_finite - T0[:3, 3][None, :]) @ T0[:3, :3]
    over_lo = np.maximum(held_lmin[None, :] - local_pts, 0.0)
    over_hi = np.maximum(local_pts - held_lmax[None, :], 0.0)
    excess_per_axis = np.maximum(over_lo, over_hi)
    max_excess_pt_mm = np.max(excess_per_axis, axis=1) * 1000.0
    n_exceed_1mm = int(np.sum(max_excess_pt_mm > 1.0))
    exceed_per_axis_1mm = [int(np.sum(excess_per_axis[:, ax] > 0.001)) for ax in range(3)]

    union_lmin = np.minimum(held_lmin, local_pts.min(axis=0))
    union_lmax = np.maximum(held_lmax, local_pts.max(axis=0))

    # 27 个内接球角部外露量核查（不把 27 球称为全包络）
    sph_orig_l6 = compute_held_object_spheres_in_link6(
        held_lmin, held_lmax, held_T, max_spheres=ATTACHED_OBJECT_MAX_SPHERES, bottom_trim_m=0.0
    ).astype(np.float64)
    active_orig = sph_orig_l6[sph_orig_l6[:, 3] > 0.0]
    corners_orig_l6 = np.array(list(product(*zip(held_lmin, held_lmax))), dtype=np.float64) @ held_T[:3, :3].T + held_T[:3, 3][None, :]
    orig_corner_miss_mm = float(
        np.max(np.min(np.linalg.norm(corners_orig_l6[:, None, :] - active_orig[None, :, :3], axis=2) - active_orig[None, :, 3], axis=1)) * 1000.0
    )

    sph_union_l6 = compute_held_object_spheres_in_link6(
        union_lmin, union_lmax, held_T, max_spheres=ATTACHED_OBJECT_MAX_SPHERES, bottom_trim_m=0.0
    ).astype(np.float64)
    active_union = sph_union_l6[sph_union_l6[:, 3] > 0.0]
    corners_union_l6 = np.array(list(product(*zip(union_lmin, union_lmax))), dtype=np.float64) @ held_T[:3, :3].T + held_T[:3, 3][None, :]
    union_corner_miss_mm = float(
        np.max(np.min(np.linalg.norm(corners_union_l6[:, None, :] - active_union[None, :, :3], axis=2) - active_union[None, :, 3], axis=1)) * 1000.0
    )

    static_boxes = [(str(s["path"]), world_box(s, {})) for s in validator.scene_shapes]
    vcfg = PregraspSafetyVerifierConfig()
    grasp_gap_m = float(grasp.grasp_width_m)

    # 复核 4_micro_lift / 5_shelf_extract / 6_post_lift 连续细分下的原参考盒 vs 联合外接盒静态碰撞 + B2 体素盒相交
    box_defs = {
        "proxy_ref_box": (held_lmin, held_lmax, active_orig),
        "union_obs_box": (union_lmin, union_lmax, active_union),
    }
    stage_box_audits: dict[str, Any] = {}
    for st_key, seg_key, is_ml in (
        ("4_micro_lift", "micro_lift", True),
        ("5_shelf_extract", "shelf_extract", False),
        ("6_post_lift", "post_lift", False),
    ):
        q_seg = segs[seg_key]
        samples = mod_20c._build_continuous_samples_with_held(
            sph_model, q_seg, f1_base_pose, grasp_gap_m, vcfg, held_local_spheres_l6=active_orig
        )
        per_box: dict[str, Any] = {}
        for bname, (bmin, bmax, _) in box_defs.items():
            c_loc = 0.5 * (bmin + bmax)
            h_loc = 0.5 * (bmax - bmin)

            min_floor_mm = float("inf")
            min_non_floor_mm = float("inf")
            closest_non_floor_pair = None
            floor_start_mm = None
            floor_end_mm = None
            static_non_floor_viols = 0
            static_floor_pen_viols = 0
            static_floor_end_viols = 0

            b2_vox_summary = {
                "n_samples": len(samples),
                "samples_with_raw_direct_overlap": 0,
                "samples_with_swept_extra_overlap": 0,
                "samples_with_raw_unknown": 0,
                "samples_with_raw_inconsistent": 0,
                "samples_with_raw_oob": 0,
                "samples_known_free_all_voxels": 0,
                "total_raw_voxels": 0,
                "total_raw_direct_overlap_voxels": 0,
                "total_swept_extra_overlap_voxels": 0,
                "total_raw_unknown_voxels": 0,
                "total_raw_inconsistent_voxels": 0,
                "max_swept_corner_pad_mm": 0.0,
            }

            # 计算每个连续采样对应的两端端点用于半步角点扫掠包络膨胀
            n_s = len(samples)
            for si, samp in enumerate(samples):
                q_s = samp["q_rad"]
                T6_s = validator.link6_world_pose(f1_base_pose, q_s)
                T_obj_s = T6_s @ held_T
                c_w = T_obj_s[:3, 3] + T_obj_s[:3, :3] @ c_loc
                R_w = T_obj_s[:3, :3]
                obb_w = (c_w, R_w, h_loc)

                # 静态货架 37 盒 OBB 核验
                cur_floor_mm = float("inf")
                for spath, sbox in static_boxes:
                    sep_mm = float(_fast_box_separation(obb_w, sbox) * 1000.0)
                    if "/Floor/" in spath:
                        cur_floor_mm = min(cur_floor_mm, sep_mm)
                        min_floor_mm = min(min_floor_mm, sep_mm)
                    else:
                        if sep_mm < min_non_floor_mm:
                            min_non_floor_mm = sep_mm
                            closest_non_floor_pair = [f"/HeldObject/{bname}", spath]
                        if sep_mm < 3.0:
                            static_non_floor_viols += 1

                if si == 0:
                    floor_start_mm = round(cur_floor_mm, 3)
                if si == n_s - 1:
                    floor_end_mm = round(cur_floor_mm, 3)
                if is_ml:
                    if cur_floor_mm < -2.0:
                        static_floor_pen_viols += 1
                    if si == n_s - 1 and cur_floor_mm < 3.0:
                        static_floor_end_viols += 1
                else:
                    if cur_floor_mm < 3.0:
                        static_floor_pen_viols += 1

                # 计算相邻采样半步角点最大位移作为 OBB 扫掠膨胀量
                swept_pad_m = 0.0
                if n_s >= 2:
                    corners_mid = _obb_corners_world(c_w, R_w, h_loc)
                    for nb in (si - 1, si + 1):
                        if 0 <= nb < n_s:
                            T6_nb = validator.link6_world_pose(f1_base_pose, samples[nb]["q_rad"])
                            T_obj_nb = T6_nb @ held_T
                            c_nb = T_obj_nb[:3, 3] + T_obj_nb[:3, :3] @ c_loc
                            corners_nb = _obb_corners_world(c_nb, T_obj_nb[:3, :3], h_loc)
                            swept_pad_m = max(swept_pad_m, 0.5 * float(np.max(np.linalg.norm(corners_nb - corners_mid, axis=1))))
                b2_vox_summary["max_swept_corner_pad_mm"] = round(max(b2_vox_summary["max_swept_corner_pad_mm"], swept_pad_m * 1000.0), 3)

                vb = evaluate_obb_against_b2_voxels_conservative(
                    esdf_grid=esdf_grid,
                    cred_audit=cred_audit,
                    obb_center_w=c_w,
                    obb_R_w=R_w,
                    obb_half_m=h_loc,
                    swept_pad_m=swept_pad_m,
                )
                b2_vox_summary["total_raw_voxels"] += vb["n_raw_voxels"]
                b2_vox_summary["total_raw_direct_overlap_voxels"] += vb["n_raw_direct_overlap"]
                b2_vox_summary["total_swept_extra_overlap_voxels"] += vb["n_swept_extra_overlap"]
                b2_vox_summary["total_raw_unknown_voxels"] += vb["n_raw_unknown"]
                b2_vox_summary["total_raw_inconsistent_voxels"] += vb["n_raw_inconsistent"]
                if vb["n_raw_direct_overlap"] > 0:
                    b2_vox_summary["samples_with_raw_direct_overlap"] += 1
                if vb["n_swept_extra_overlap"] > 0:
                    b2_vox_summary["samples_with_swept_extra_overlap"] += 1
                if vb["n_raw_unknown"] > 0:
                    b2_vox_summary["samples_with_raw_unknown"] += 1
                if vb["n_raw_inconsistent"] > 0:
                    b2_vox_summary["samples_with_raw_inconsistent"] += 1
                if vb["raw_out_of_bounds"]:
                    b2_vox_summary["samples_with_raw_oob"] += 1
                if (
                    vb["n_raw_voxels"] > 0
                    and vb["n_raw_direct_overlap"] == 0
                    and vb["n_swept_extra_overlap"] == 0
                    and vb["n_raw_unknown"] == 0
                    and vb["n_raw_inconsistent"] == 0
                    and not vb["raw_out_of_bounds"]
                ):
                    b2_vox_summary["samples_known_free_all_voxels"] += 1

            if b2_vox_summary["samples_with_raw_direct_overlap"] > 0:
                b2_vox_status = STATUS_CONFIRMED_CONFLICT
            elif (
                b2_vox_summary["samples_with_raw_unknown"] > 0
                or b2_vox_summary["samples_with_raw_inconsistent"] > 0
                or b2_vox_summary["samples_with_raw_oob"] > 0
                or b2_vox_summary["samples_with_swept_extra_overlap"] > 0
            ):
                b2_vox_status = STATUS_INSUFFICIENT_EVIDENCE
            else:
                b2_vox_status = STATUS_LIMITED_OFFLINE_PASS

            per_box[bname] = {
                "static_ok": bool(static_non_floor_viols == 0 and static_floor_pen_viols == 0 and static_floor_end_viols == 0),
                "min_floor_mm": round(min_floor_mm, 3),
                "floor_start_mm": floor_start_mm,
                "floor_end_mm": floor_end_mm,
                "min_non_floor_mm": round(min_non_floor_mm, 3),
                "closest_non_floor_pair": closest_non_floor_pair,
                "static_non_floor_violations": int(static_non_floor_viols),
                "static_floor_penetration_violations": int(static_floor_pen_viols),
                "static_floor_end_violations": int(static_floor_end_viols),
                "b2_voxel_box_conservative_status": b2_vox_status,
                "b2_voxel_box_stats": b2_vox_summary,
            }
        stage_box_audits[st_key] = per_box

    # 出界净空四口径对照（圆柱代理 / 原未裁剪参考盒 / 刚性随动全部预测点 / 联合外接盒）
    T6_grasp = validator.link6_world_pose(f1_base_pose, segs["approach_linear"][-1])
    exit_checks: dict[str, Any] = {}
    for st_key, seg_key in (("5_shelf_extract_end", "shelf_extract"), ("6_post_lift_end", "post_lift")):
        T6_end = validator.link6_world_pose(f1_base_pose, segs[seg_key][-1])
        T_obj_end = T6_end @ held_T
        q_wxyz = _rotmat_to_wxyz(T_obj_end[:3, :3])
        cyl_max_x = float(object_world_max_x(target_spec, T_obj_end[:3, 3], q_wxyz))

        c_orig = _obb_corners_world(
            T_obj_end[:3, 3] + T_obj_end[:3, :3] @ (0.5 * (held_lmin + held_lmax)),
            T_obj_end[:3, :3],
            0.5 * (held_lmax - held_lmin),
        )
        orig_obb_max_x = float(np.max(c_orig[:, 0]))

        c_union = _obb_corners_world(
            T_obj_end[:3, 3] + T_obj_end[:3, :3] @ (0.5 * (union_lmin + union_lmax)),
            T_obj_end[:3, :3],
            0.5 * (union_lmax - union_lmin),
        )
        union_obb_max_x = float(np.max(c_union[:, 0]))

        T_rel_w = T6_end @ np.linalg.inv(T6_grasp)
        moved_pts = pts_finite @ T_rel_w[:3, :3].T + T_rel_w[:3, 3][None, :]
        pts_max_x = float(np.max(moved_pts[:, 0]))
        fx = float(grasp.shelf_front_edge_x)
        dz_mm = float((T_obj_end[2, 3] - T0[2, 3]) * 1000.0)
        exit_checks[st_key] = {
            "shelf_front_edge_x_m": fx,
            "cylinder_proxy_clearance_mm": round((fx - cyl_max_x) * 1000.0, 3),
            "untrimmed_ref_box_clearance_mm": round((fx - orig_obb_max_x) * 1000.0, 3),
            "all_predicted_points_clearance_mm": round((fx - pts_max_x) * 1000.0, 3),
            "union_box_clearance_mm": round((fx - union_obb_max_x) * 1000.0, 3),
            "lift_dz_mm": round(dz_mm, 3),
            "all_four_outside_shelf_front": bool(
                (fx - cyl_max_x) > 0.0 and (fx - orig_obb_max_x) > 0.0 and (fx - pts_max_x) > 0.0 and (fx - union_obb_max_x) > 0.0
            ),
        }

    return {
        "candidate_id": plan_record["candidate_id"],
        "group_key": plan_record["group_key"],
        "predicted_points_vs_ref_box": {
            "total_finite_target_points": int(len(pts_finite)),
            "points_exceeding_ref_box_gt_1mm": n_exceed_1mm,
            "points_exceeding_ratio": round(float(n_exceed_1mm) / max(1, len(pts_finite)), 5),
            "exceed_gt_1mm_by_axis_xyz": exceed_per_axis_1mm,
            "max_excess_mm": round(float(np.max(max_excess_pt_mm)), 3),
            "ref_box_local_min_mm": [round(float(v * 1000.0), 3) for v in held_lmin],
            "ref_box_local_max_mm": [round(float(v * 1000.0), 3) for v in held_lmax],
            "obs_pts_local_min_mm": [round(float(v * 1000.0), 3) for v in local_pts.min(axis=0)],
            "obs_pts_local_max_mm": [round(float(v * 1000.0), 3) for v in local_pts.max(axis=0)],
            "union_box_local_min_mm": [round(float(v * 1000.0), 3) for v in union_lmin],
            "union_box_local_max_mm": [round(float(v * 1000.0), 3) for v in union_lmax],
            "uncertainty_distinction_note": (
                "超出原参考盒 >1 mm 的点主要沿物体系 ±Y 延伸，可能包含可见杯把/杯壁外缘及潜在分割掩膜外扩误差；"
                "未使用仿真真值故无法裁定归属，且未观测背面仍缺乏直接传感证据。本核验保留全部有限点构造联合外接盒，严禁静默删点。"
            ),
        },
        "inscribed_27_spheres_coverage_gap": {
            "proxy_ref_active_spheres": int(len(active_orig)),
            "proxy_ref_worst_obb_corner_exposure_mm": round(orig_corner_miss_mm, 3),
            "union_box_active_spheres": int(len(active_union)),
            "union_box_worst_obb_corner_exposure_mm": round(union_corner_miss_mm, 3),
            "caveat_note": (
                "cuRobo 附着持物模型采用 <=27 个内接球近似参考盒，即使 bottom_trim_m=0.0 仍存在约 "
                f"{orig_corner_miss_mm:.2f} mm 盒角外露；因此不可将 27 内接球视为完整 OBB 包络，须配合完整 OBB 静态核验与保守体素盒相交诊断。"
            ),
        },
        "stage_box_audits": stage_box_audits,
        "exit_clearances_4_metrics": exit_checks,
    }


def audit_0037_interval11_refinement(
    *,
    plan_npz_path: Path,
    grasp: GraspPose6D,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    f1_base_pose: tuple[float, float, float],
    multipliers: Sequence[int] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """对 0037 抽出段零基区间 11（球 24）做局部加密对照，明确保留 mult=1 原判风险。"""
    with np.load(plan_npz_path, allow_pickle=False) as z:
        q_ext = np.asarray(z["seg__shelf_extract"], dtype=np.float64)
        held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
        held_lmin = np.asarray(z["held_local_min_m"], dtype=np.float64)
        held_lmax = np.asarray(z["held_local_max_m"], dtype=np.float64)

    gg = float(grasp.grasp_width_m)
    H = compute_held_object_spheres_in_link6(held_lmin, held_lmax, held_T, max_spheres=ATTACHED_OBJECT_MAX_SPHERES, bottom_trim_m=0.0)
    H = H[H[:, 3] > 0.0].astype(np.float64)
    n_h = len(H)

    def _centers(q: np.ndarray) -> np.ndarray:
        S, T6 = sph_model.compute_world_spheres(q, f1_base_pose, gg)
        return np.vstack((S[:, :3], H[:, :3] @ T6[:3, :3].T + T6[:3, 3][None, :]))

    rows = []
    for mult in multipliers:
        full_direct = 0
        full_risk = 0
        full_unknown = 0
        risk_events = []
        interval11_detail = []
        for i in range(len(q_ext) - 1):
            a, b = q_ext[i], q_ext[i + 1]
            L = _centers(a)
            R1 = _centers(b)
            base_n = int(math.ceil(max(1.0, float(np.max(np.abs(b - a))) / 0.025, float(np.max(np.linalg.norm(L - R1, axis=1))) / 0.005)))
            n_sub = int(mult) * base_n
            prev_c = L
            for k in range(n_sub):
                mid = _centers(a + (b - a) * (k + 0.5) / n_sub)
                nxt = _centers(a + (b - a) * (k + 1.0) / n_sub)
                pad_h = np.maximum(np.linalg.norm(mid - prev_c, axis=1), np.linalg.norm(mid - nxt, axis=1))[-n_h:]
                prev_c = nxt
                ev = evaluate_spheres_against_esdf_volume(esdf_grid, mid[-n_h:], H[:, 3], swept_pad_m=pad_h, credibility_audit=cred_audit)
                d_cnt = int(ev["vol_direct_overlap"].sum())
                r_cnt = int(ev["vol_swept_envelope_risk"].sum())
                u_cnt = int(ev["vol_unknown_in_bounds"].sum())
                full_direct += d_cnt
                full_risk += r_cnt
                full_unknown += u_cnt
                for h_idx in np.flatnonzero(ev["vol_swept_envelope_risk"]):
                    risk_events.append({
                        "interval": int(i),
                        "subindex": int(k),
                        "n_sub": int(n_sub),
                        "sphere_idx": int(h_idx),
                        "swept_pad_mm": round(float(pad_h[h_idx] * 1000.0), 3),
                        "min_raw_esdf_mm": round(float(ev["vol_min_raw_esdf_m"][h_idx] * 1000.0), 3),
                        "source": str(ev["swept_risk_evidence_source"][h_idx]),
                    })
                if i == 11:
                    interval11_detail.append({
                        "subindex": int(k),
                        "n_sub": int(n_sub),
                        "sphere24_pad_mm": round(float(pad_h[24] * 1000.0), 3),
                        "sphere24_direct": bool(ev["vol_direct_overlap"][24]),
                        "sphere24_swept_risk": bool(ev["vol_swept_envelope_risk"][24]),
                        "sphere24_unknown": bool(ev["vol_unknown_in_bounds"][24]),
                        "sphere24_min_raw_esdf_mm": round(float(ev["vol_min_raw_esdf_m"][24] * 1000.0), 3),
                    })
        rows.append({
            "refinement_multiplier": int(mult),
            "full_extract_direct_overlap_count": full_direct,
            "full_extract_swept_risk_count": full_risk,
            "full_extract_unknown_count": full_unknown,
            "risk_events": risk_events,
            "interval11_sphere24_subsamples": interval11_detail,
        })

    return {
        "candidate_id": "edgegrasp_std_0037",
        "stage": "5_shelf_extract",
        "target_interval_zero_based": 11,
        "target_sphere_idx": 24,
        "original_mult1_risk_preserved": True,
        "waived_by_refinement": False,
        "refinement_sweep": rows,
        "explanation": (
            "在默认细分倍率 mult=1 下，零基区间 11 的三等分中段（subindex=1/3）球 24 因半步扫掠膨胀约 1.667 mm "
            "触发 1 次 swept_envelope_risk（无直接几何交叠）；当加密至 mult=4（膨胀量缩至 ~0.417 mm）时中点扫掠风险消失，"
            "说明该风险来源于离散半步扫掠保守膨胀逼近近表面体素，但仍存在未知体素，故严格保留原 mult=1 风险记录，不凭换采样规则放行。"
        ),
    }


def audit_approach_contact_and_miss_grasp(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    grasp: GraspPose6D,
    target_points_w: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    f1_base_pose: tuple[float, float, float],
) -> dict[str, Any]:
    """对到达抓取位的 4 条轨迹执行进指逐航点指体复查、两侧指垫点云分布、执行器开度语义对照及失抓闭合至 2 mm 诊断。"""
    with np.load(plan_npz_path, allow_pickle=False) as z:
        q_app = np.asarray(z["seg__approach_linear"], dtype=np.float64)
        open_pre_mm = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
        open_close_mm = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)

    pts_w = np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3)
    pts_w = pts_w[np.all(np.isfinite(pts_w), axis=1)]
    pre_m = float(grasp.resolved_pregrasp_opening_m())
    nom_m = float(grasp.grasp_width_m)
    fh = np.asarray(FINGER_BOX_HALF_XYZ_M, dtype=np.float64)
    fz = float(PARALLEL_FINGER_CENTER_Z_M)

    # 1) 进指全部原始航点 FK 逐点检查预开指体是否直接命中观测点云
    per_wp_hits = []
    for wi, qw in enumerate(q_app):
        T6 = validator.link6_world_pose(f1_base_pose, qw)
        loc = (pts_w - T6[:3, 3][None, :]) @ T6[:3, :3]
        in_pad = (
            (np.abs(loc[:, 0]) <= fh[0])
            & (np.abs(loc[:, 2] - fz) <= fh[2])
            & (np.abs(loc[:, 1]) >= 0.5 * pre_m)
            & (np.abs(loc[:, 1]) <= 0.5 * pre_m + 2.0 * fh[1])
        )
        per_wp_hits.append(int(np.count_nonzero(in_pad)))

    # 2) 抓取末态 FK 下的指垫 (x, z) 投影内腔观测目标点 Y 分布（pad=0 mm 与 pad=1 mm）
    T6_end = validator.link6_world_pose(f1_base_pose, q_app[-1])
    loc_end = (pts_w - T6_end[:3, 3][None, :]) @ T6_end[:3, :3]
    half_nom_mm = 0.5 * nom_m * 1000.0
    pad_distributions: dict[str, Any] = {}
    for pad_m in (0.0, 0.001):
        in_cav = (
            (np.abs(loc_end[:, 0]) <= fh[0] + pad_m)
            & (np.abs(loc_end[:, 2] - fz) <= fh[2] + pad_m)
            & (np.abs(loc_end[:, 1]) <= 0.5 * pre_m)
        )
        y_mm = loc_end[in_cav, 1] * 1000.0
        n_y = int(len(y_mm))
        if n_y > 0:
            y_min = float(np.min(y_mm))
            y_max = float(np.max(y_mm))
            n_neg_beyond = int(np.sum(y_mm <= -half_nom_mm))
            n_pos_beyond = int(np.sum(y_mm >= +half_nom_mm))
            gap_neg_mm = float(y_min - (-half_nom_mm))  # >0 表示尚未触及 -width/2 平面
            gap_pos_mm = float(half_nom_mm - y_max)     # >0 表示尚未触及 +width/2 平面
        else:
            y_min = y_max = gap_neg_mm = gap_pos_mm = float("nan")
            n_neg_beyond = n_pos_beyond = 0
        pad_distributions[f"pad_{int(round(pad_m * 1000))}mm"] = {
            "n_observed_cavity_points": n_y,
            "local_y_min_mm": round(y_min, 3) if math.isfinite(y_min) else None,
            "local_y_max_mm": round(y_max, 3) if math.isfinite(y_max) else None,
            "nominal_contact_planes_mm": [round(-half_nom_mm, 3), round(+half_nom_mm, 3)],
            "n_points_at_or_beyond_neg_plane": n_neg_beyond,
            "n_points_at_or_beyond_pos_plane": n_pos_beyond,
            "gap_to_neg_plane_mm": round(gap_neg_mm, 3) if math.isfinite(gap_neg_mm) else None,
            "gap_to_pos_plane_mm": round(gap_pos_mm, 3) if math.isfinite(gap_pos_mm) else None,
            "bilateral_contact_proven_by_observed_cloud": bool(n_neg_beyond > 0 and n_pos_beyond > 0),
        }

    # 3) 失抓分支诊断：假设未夹住物体，从名义夹宽继续闭合至机构最小间隙 2.0 mm（步长 <= 2.0 mm）
    min_gap_mm = float(PARALLEL_FINGER_MIN_GAP_M) * 1000.0
    nom_mm = nom_m * 1000.0
    n_miss = max(2, int(math.ceil((nom_mm - min_gap_mm) / 2.0)) + 1)
    miss_curve_mm = np.linspace(nom_mm, min_gap_mm, n_miss)
    miss_audit = mod_20c.verify_discrete_opening_stage(
        stage_name="miss_grasp_unloaded_closing_to_2mm_diag",
        q_fixed_rad=q_app[-1],
        base_pose_w=f1_base_pose,
        opening_curve_mm=miss_curve_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=0.003,
        target_proxy_dict=None,
        check_target_proxy_as_obstacle=False,
        check_closing_sweep_envelope=False,
        expected_start_mm=nom_mm,
        expected_end_mm=min_gap_mm,
        expected_direction="closing",
        expected_map_version_hash=str(esdf_grid.map_version_hash()),
    )

    pre_cmd_norm = gripper_gap_to_command(pre_m)
    nom_cmd_norm = gripper_gap_to_command(nom_m)
    return {
        "group_key": plan_record["group_key"],
        "candidate_id": plan_record["candidate_id"],
        "approach_raw_waypoints_finger_pad_hit_check": {
            "n_waypoints": int(len(q_app)),
            "max_observed_points_inside_preopen_pads": int(max(per_wp_hits)) if per_wp_hits else 0,
            "zero_direct_hits_all_waypoints": bool(all(h == 0 for h in per_wp_hits)),
        },
        "grasp_cavity_point_distribution": pad_distributions,
        "four_level_contact_distinction": {
            "level_1_preopen_cavity_observed_points": pad_distributions["pad_0mm"]["n_observed_cavity_points"],
            "level_2_nominal_predicted_contact_width_mm": round(nom_mm, 3),
            "level_3_observed_bilateral_contact_proven": pad_distributions["pad_0mm"]["bilateral_contact_proven_by_observed_cloud"],
            "level_4_stable_physical_grasp": "UNVERIFIED_OFFLINE",
            "non_air_grasp_caution": (
                "当前前视/斜视观测点云单侧缺失不能直接判为空抓（未观测背面杯壁及继续闭合均可能建立双侧接触）；"
                "但亦不能据此认定在名义夹宽处已建立双侧实测接触或稳定夹持。"
            ),
        },
        "executor_vs_offline_opening_semantics": {
            "offline_pre_opening_curve_mm": [round(float(open_pre_mm[0]), 3), round(float(open_pre_mm[-1]), 3)],
            "legacy_executor_pre_open_cmd_norm": round(pre_cmd_norm, 4),
            "legacy_executor_pre_open_note": "execute_grasp_6dof (L332) 单步下发 submit_gripper_target(pre_open_cmd)，未按离线 <=2 mm 曲线逐点跟踪。",
            "offline_closing_curve_mm": [round(float(open_close_mm[0]), 3), round(float(open_close_mm[-1]), 3)],
            "nominal_grasp_width_cmd_norm": round(nom_cmd_norm, 4),
            "legacy_executor_close_cmd_norm": 0.0,
            "legacy_executor_close_unloaded_gap_mm": round(gripper_command_to_gap(0.0) * 1000.0, 3),
            "legacy_executor_empty_close_threshold_norm": 0.06,
            "legacy_executor_empty_close_threshold_gap_mm": round(gripper_command_to_gap(0.06) * 1000.0, 3),
            "semantic_gap_note": (
                f"旧执行器闭合指令请求 0.0（空载最小间隙 2.0 mm），而 20C 核验停在名义夹宽 {nom_mm:.2f} mm；"
                "真实闭合受物体阻挡停止的位置与失抓时继续闭合至 2.0 mm 的扫掠需明确分列。"
            ),
        },
        "miss_grasp_unloaded_closing_diagnostic_only": {
            "diagnostic_scope": "miss_grasp_unloaded_closing_only_does_not_assume_object_crushed_or_grasped",
            "scan_range_mm": [round(nom_mm, 3), round(min_gap_mm, 3)],
            "n_samples": int(len(miss_curve_mm)),
            "max_step_mm": round(float(np.max(np.abs(np.diff(miss_curve_mm)))), 4),
            "independent_geom_ok": bool(miss_audit["independent_geom_ok"]),
            "min_gripper_static_mm": miss_audit.get("min_gripper_static_mm"),
            "min_gripper_self_mm": miss_audit.get("min_gripper_self_mm"),
            "perception_b2_status": miss_audit.get("perception_b2_status"),
            "b2_esdf_fingers": miss_audit.get("b2_esdf_fingers"),
        },
    }


def run_20d_counterexample_suite(
    *,
    frozen_exp20_dir: Path,
    ctx_20a: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """运行全部 20D 必须覆盖的反例（含 Codex 两项误判的哈希不符/重算哈希双变体及上层回放入口）。"""
    rep_20b = json.loads((frozen_exp20_dir / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    sph = mod_20c.get_cached_sphere_model(0.002)
    g1 = ctx_20a["groups_ctx"]["single_view_F1"]
    g2 = ctx_20a["groups_ctx"]["dual_view_O_F1"]
    cred1 = mod_20c.audit_esdf_local_credibility(g1["esdf_grid"])
    base_ext1 = mod_20c.check_fixed_base_external_static_separated(
        base_pose_w=ctx_20a["f1_base_pose"], static_fixture_shapes=g1["static_37"]
    )
    rec_0035 = rep_20b["groups"]["single_view_F1"]["candidates"][3]
    rec_0030 = rep_20b["groups"]["single_view_F1"]["candidates"][2]
    rec_0022 = rep_20b["groups"]["single_view_F1"]["candidates"][0]
    gr_0035 = next(g for cid, g, _ in g1["grasps"] if cid == "edgegrasp_std_0035")
    gr_0022 = next(g for cid, g, _ in g1["grasps"] if cid == "edgegrasp_std_0022")

    def _eval_case(npz_path: Path, rec: Mapping[str, Any], *, grasp=gr_0035, esdf=g1["esdf_grid"], cred=cred1) -> dict[str, Any]:
        return mod_20c.evaluate_full_plan_candidate_20c(
            plan_npz_path=npz_path,
            plan_record=rec,
            grasp=grasp,
            obs_corrected=g1["obs_corrected"],
            target_spec=g1["target_spec"],
            target_T=g1["target_T"],
            target_proxy_dict=g1["target_proxy_dict"],
            validator=g1["validator"],
            esdf_grid=esdf,
            cred_audit=cred,
            sph_model=sph,
            base_ext_res=base_ext1,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )

    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_0035_z = dict(np.load(frozen_exp20_dir / rec_0035["plan_npz_rel"], allow_pickle=False))

        def _write_variant(name: str, z_mod: dict[str, Any], rec_mod: dict[str, Any], regen_hash: bool) -> tuple[Path, dict[str, Any]]:
            p = td_p / f"{name}.npz"
            np.savez(p, **z_mod)
            r = json.loads(json.dumps(rec_mod))
            if regen_hash:
                r["plan_npz_sha256"] = mod_20a.sha256_file(p)
            return p, r

        # 1-2. Codex 误判 1：held_T_link6_obj = NaN（未重算摘要 vs 重算摘要）
        for regen in (False, True):
            z1 = {k: v.copy() for k, v in base_0035_z.items()}
            z1["held_T_link6_obj"] = np.full_like(z1["held_T_link6_obj"], np.nan)
            p, r = _write_variant(f"ce01_held_nan_regen{int(regen)}", z1, rec_0035, regen)
            out = _eval_case(p, r)
            cases.append({
                "case_id": f"CE01_{'regen_hash' if regen else 'orig_hash'}_held_T_nan",
                "entry": "evaluate_full_plan_candidate_20c",
                "mutation": "0035 held_T_link6_obj 全置 NaN" + (" + 重算 plan_npz_sha256" if regen else "（保留原摘要）"),
                "expected": "INPUT_INVALID & independent_geom_ok=False",
                "passed": bool(out["candidate_classification"] == STATUS_INPUT_INVALID and not out["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
                "file_hash_valid": out["input_binding_audit"]["file_hash_valid"],
                "content_valid": out["input_binding_audit"]["content_valid"],
                "classification": out["candidate_classification"],
                "first_blocker": out["first_blocker"],
            })

        # 3-4. Codex 误判 2：opening_curve_close_mm 固定 63.24 mm 未闭合（未重算摘要 vs 重算摘要）
        for regen in (False, True):
            z2 = {k: v.copy() for k, v in base_0035_z.items()}
            z2["opening_curve_close_mm"] = np.full_like(z2["opening_curve_close_mm"], z2["opening_curve_close_mm"][0])
            p, r = _write_variant(f"ce02_close_const_regen{int(regen)}", z2, rec_0035, regen)
            out = _eval_case(p, r)
            cases.append({
                "case_id": f"CE02_{'regen_hash' if regen else 'orig_hash'}_closing_const_63_24",
                "entry": "evaluate_full_plan_candidate_20c",
                "mutation": "0035 opening_curve_close_mm 全程固定 63.24 mm 未闭合" + (" + 重算 plan_npz_sha256" if regen else "（保留原摘要）"),
                "expected": "INPUT_INVALID & independent_geom_ok=False",
                "passed": bool(out["candidate_classification"] == STATUS_INPUT_INVALID and not out["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
                "file_hash_valid": out["input_binding_audit"]["file_hash_valid"],
                "content_valid": out["input_binding_audit"]["content_valid"],
                "classification": out["candidate_classification"],
                "first_blocker": out["first_blocker"],
            })

        # 5. 上层回放入口 run_exp20_pipeline 同时复核上述两项篡改（含重算摘要）
        fake_20b_dir = td_p / "fake_20b_replay"
        shutil.copytree(frozen_exp20_dir / "20b", fake_20b_dir / "20b")
        rep_fake = json.loads((fake_20b_dir / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
        # 篡改 single_view 0035 (held_T=NaN, 重算摘要) 与 dual_view 0037 (closing 固定不闭合, 重算摘要)
        p35 = fake_20b_dir / rep_fake["groups"]["single_view_F1"]["candidates"][3]["plan_npz_rel"]
        z35 = dict(np.load(p35, allow_pickle=False))
        z35["held_T_link6_obj"] = np.full_like(z35["held_T_link6_obj"], np.nan)
        np.savez(p35, **z35)
        rep_fake["groups"]["single_view_F1"]["candidates"][3]["plan_npz_sha256"] = mod_20a.sha256_file(p35)

        p37 = fake_20b_dir / rep_fake["groups"]["dual_view_O_F1"]["candidates"][2]["plan_npz_rel"]
        z37 = dict(np.load(p37, allow_pickle=False))
        z37["opening_curve_close_mm"] = np.full_like(z37["opening_curve_close_mm"], z37["opening_curve_close_mm"][0])
        np.savez(p37, **z37)
        rep_fake["groups"]["dual_view_O_F1"]["candidates"][2]["plan_npz_sha256"] = mod_20a.sha256_file(p37)
        (fake_20b_dir / "20b/20b_full_plan_report.json").write_text(json.dumps(rep_fake, indent=2, ensure_ascii=False), encoding="utf-8")

        out_replay = td_p / "upper_replay_out"
        up_res = mod_run.run_exp20_pipeline(out_dir=out_replay, run_gpu_20b=False, existing_20b_report_dir=fake_20b_dir)
        up_35 = up_res["rep_20c"]["groups"]["single_view_F1"]["candidates"][3]
        up_37 = up_res["rep_20c"]["groups"]["dual_view_O_F1"]["candidates"][2]
        cases.append({
            "case_id": "CE03_upper_replay_entry_both_probes_regen_hash",
            "entry": "run_exp20_pipeline(existing_20b_report_dir=...)",
            "mutation": "上层回放入口输入中 1v:0035 置 held_T=NaN 且重算摘要，2v:0037 置闭合恒定且重算摘要",
            "expected": "两条均返回 INPUT_INVALID 且 n_independent_untrimmed_geom_ok == 0",
            "passed": bool(
                up_35["candidate_classification"] == STATUS_INPUT_INVALID
                and up_37["candidate_classification"] == STATUS_INPUT_INVALID
                and not up_35["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]
                and not up_37["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]
                and up_res["rep_20c"]["groups"]["single_view_F1"]["n_independent_untrimmed_geom_ok"] == 0
                and up_res["rep_20c"]["groups"]["dual_view_O_F1"]["n_independent_untrimmed_geom_ok"] == 0
            ),
            "classification": {"1v_0035": up_35["candidate_classification"], "2v_0037": up_37["candidate_classification"]},
            "first_blocker": {"1v_0035": up_35["first_blocker"], "2v_0037": up_37["first_blocker"]},
        })

        # 6. 错图（把 B2_2v 喂给 single_view_F1 0035）
        cred2 = mod_20c.audit_esdf_local_credibility(g2["esdf_grid"])
        out_map = _eval_case(frozen_exp20_dir / rec_0035["plan_npz_rel"], rec_0035, esdf=g2["esdf_grid"], cred=cred2)
        cases.append({
            "case_id": "CE04_wrong_map_B2_2v_for_1v_0035",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "将 B2_2v_O_F1 地图传入 single_view_F1 0035 核验入口",
            "expected": "INPUT_INVALID (map_version_hash_mismatch)",
            "passed": bool(out_map["candidate_classification"] == STATUS_INPUT_INVALID and not out_map["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_map["candidate_classification"],
            "first_blocker": out_map["first_blocker"],
        })

        # 7. 跨候选（把 0030 NPZ 喂给 0035 record/grasp，即使重算摘要！）
        rec_swap = json.loads(json.dumps(rec_0035))
        rec_swap["plan_npz_sha256"] = rec_0030["plan_npz_sha256"]
        out_swap = _eval_case(frozen_exp20_dir / rec_0030["plan_npz_rel"], rec_swap)
        cases.append({
            "case_id": "CE05_cross_candidate_0030_npz_to_0035_record",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "将 0030 NPZ 替换到 0035 记录并同步更新 plan_npz_sha256",
            "expected": "INPUT_INVALID (record_vs_npz_mismatch)",
            "passed": bool(out_swap["candidate_classification"] == STATUS_INPUT_INVALID and not out_swap["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_swap["candidate_classification"],
            "first_blocker": out_swap["first_blocker"],
        })

        # 8. 有限但错误的持物变换（平移偏移 +25 mm + 重算摘要）
        z_shift = {k: v.copy() for k, v in base_0035_z.items()}
        z_shift["held_T_link6_obj"][0, 3] += 0.025
        p, r = _write_variant("ce06_held_T_shifted_25mm", z_shift, rec_0035, True)
        out_sh = _eval_case(p, r)
        cases.append({
            "case_id": "CE06_finite_wrong_held_T_shifted_25mm",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "0035 held_T_link6_obj X 平移篡改 +25 mm 并重算摘要",
            "expected": "INPUT_INVALID (held_T_link6_obj_mismatch_derived_fk)",
            "passed": bool(out_sh["candidate_classification"] == STATUS_INPUT_INVALID and not out_sh["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_sh["candidate_classification"],
            "first_blocker": out_sh["first_blocker"],
        })

        # 9. 缩小持物代理包络（局部半尺寸缩半 + 重算摘要）
        z_shr = {k: v.copy() for k, v in base_0035_z.items()}
        z_shr["held_local_min_m"] = z_shr["held_local_min_m"] * 0.5
        z_shr["held_local_max_m"] = z_shr["held_local_max_m"] * 0.5
        p, r = _write_variant("ce07_shrunk_held_proxy", z_shr, rec_0035, True)
        out_shr = _eval_case(p, r)
        cases.append({
            "case_id": "CE07_shrunk_held_proxy_50pct",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "0035 held_local_min/max_m 缩小至 50% 并重算摘要",
            "expected": "INPUT_INVALID (shrunk_held_local_proxy_box)",
            "passed": bool(out_shr["candidate_classification"] == STATUS_INPUT_INVALID and not out_shr["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_shr["candidate_classification"],
            "first_blocker": out_shr["first_blocker"],
        })

        # 10. 闭合方向反转（39.34 -> 63.24 mm 越张越开 + 重算摘要）
        z_rev = {k: v.copy() for k, v in base_0035_z.items()}
        z_rev["opening_curve_close_mm"] = z_rev["opening_curve_close_mm"][::-1].copy()
        p, r = _write_variant("ce08_closing_reversed_dir", z_rev, rec_0035, True)
        out_rev = _eval_case(p, r)
        cases.append({
            "case_id": "CE08_closing_reversed_direction",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "0035 opening_curve_close_mm 反转方向（39.34->63.24 mm）并重算摘要",
            "expected": "INPUT_INVALID (closing_curve_wrong_direction + endpoint mismatch)",
            "passed": bool(out_rev["candidate_classification"] == STATUS_INPUT_INVALID and not out_rev["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_rev["candidate_classification"],
            "first_blocker": out_rev["first_blocker"],
        })

        # 11. 缺水平抽出（删除 seg__shelf_extract 并重算摘要）
        z_noext = {k: v.copy() for k, v in base_0035_z.items() if k != "seg__shelf_extract"}
        p, r = _write_variant("ce09_missing_shelf_extract", z_noext, rec_0035, True)
        out_noext = _eval_case(p, r)
        cases.append({
            "case_id": "CE09_missing_shelf_extract_segment",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "删除 0035 的 seg__shelf_extract 保留 post_lift 并重算摘要",
            "expected": "INPUT_INVALID (non_prefix_segment + missing_segments)",
            "passed": bool(out_noext["candidate_classification"] == STATUS_INPUT_INVALID and not out_noext["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_noext["candidate_classification"],
            "first_blocker": out_noext["first_blocker"],
        })

        # 12. 段间断裂（shelf_extract 起点 J1 跳变 +0.12 rad + 重算摘要）
        z_disc = {k: v.copy() for k, v in base_0035_z.items()}
        z_disc["seg__shelf_extract"][0, 0] += 0.12
        p, r = _write_variant("ce10_segment_seam_break", z_disc, rec_0035, True)
        out_disc = _eval_case(p, r)
        cases.append({
            "case_id": "CE10_segment_seam_discontinuity_012rad",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "0035 seg__shelf_extract 首点 J1 注入 +0.12 rad 断层并重算摘要",
            "expected": "INPUT_INVALID (segment_seam_discontinuity)",
            "passed": bool(out_disc["candidate_classification"] == STATUS_INPUT_INVALID and not out_disc["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "classification": out_disc["candidate_classification"],
            "first_blocker": out_disc["first_blocker"],
        })

        # 13. 正常规划失败缺段保护（0022 原版 0/5 段、held=NaN 不得被误判为文件损坏！）
        out_0022 = _eval_case(frozen_exp20_dir / rec_0022["plan_npz_rel"], rec_0022, grasp=gr_0022)
        cases.append({
            "case_id": "CE11_legit_planner_fail_0022_not_misflagged_corrupt",
            "entry": "evaluate_full_plan_candidate_20c",
            "mutation": "原版冻结 0022（L3_transit_pregrasp 规划失败，0/5 段，held 数组为合法 NaN）",
            "expected": "PLANNER_GENERATION_FAILED（不得误判为 INPUT_INVALID）",
            "passed": bool(
                out_0022["candidate_classification"] == "PLANNER_GENERATION_FAILED"
                and out_0022["input_binding_audit"]["valid"] is True
                and out_0022["input_binding_audit"]["held_binding_state"] == "legitimately_not_generated_planner_failed"
            ),
            "classification": out_0022["candidate_classification"],
            "first_blocker": out_0022["first_blocker"],
        })

    return cases
