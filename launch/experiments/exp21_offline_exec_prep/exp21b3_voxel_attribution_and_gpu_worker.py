#!/usr/bin/env python3
"""exp21B3：B2 微抬残余体素 [40,46,11] 与 [42,45,11] 精确归因、env_nvblox 8图离线 GPU 对照及合成贴边障碍误删负例。

核心纪律：
1. 先显式勘误 20D 两处表述偏差：
   - 18C B2 建图实际排除了逐帧有效预测分割掩膜（F1=27044 px, O=14122 px）与机器人本体掩膜，绝非“仅按圆柱代理排除”；
   - 微抬阶段底板净空自 0.0 mm（支撑面起离）升至 40.0 mm，绝非全程 >= 40 mm。
2. 聚焦 [40,46,11] 与 [42,45,11]，逐项核查体素中心与 8 角点投影、掩膜边界像素距、有效深度、5x5 邻域、截断距离与观测/可信掩膜，
   严格区分 ESDF=-0.0 mm 与严格负值 -22.36 mm、仅盒角相交与格心进入，绝不把 76 次相交当作 76 个独立障碍。
3. GPU 仅执行一次 <= 8 张图的隔离 env_nvblox 批次：
   - 原参数 4 图：orig_F1、orig_O、orig_O_to_F1、orig_F1_to_O（先与冻结 B2_1v / B2_2v 对齐复现！）
   - 归因专用掩膜外扩 4 图：dilate1px_F1、dilate2px_F1、dilate1px_O_to_F1、dilate2px_O_to_F1
   外扩仅用于定位残余体素来源，绝不作为默认策略，绝不将转未知计为自由或据此放行。
4. 独立 CPU 合成贴边邻物负例量化 +1 px / +2 px 外扩对 2–20 mm 贴边障碍的误删比例。
"""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import product
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[3]
EXP15_LAUNCH = ROOT / "launch/experiments/exp15_rgbd_mapping"
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
for _p in (str(ROOT), str(EXP15_LAUNCH), str(EXP20_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common_15b import (
    COMMON_EXTENT_XYZ_M,
    COMMON_GRID_CENTER_W,
    COMMON_VOXEL_SIZE_M,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    load_esdf_grid_npz,
    save_esdf_grid_npz,
)
from mobile_manipulator.perception.robot_body_filter import (
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import verify_bound_frame_decision
from mobile_manipulator.planning.pregrasp_safety_verifier import audit_esdf_local_credibility
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


EXP18_R4_DIR = ROOT / "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete"
FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"

TARGET_VOXELS: tuple[tuple[int, int, int], ...] = (
    (40, 46, 11),
    (42, 45, 11),
)

GPU_8_MAP_SPECS: tuple[dict[str, Any], ...] = (
    {"map_name": "orig_F1", "views": ["F1"], "dilate_px": 0, "group": "orig_params"},
    {"map_name": "orig_O", "views": ["O"], "dilate_px": 0, "group": "orig_params"},
    {"map_name": "orig_O_to_F1", "views": ["O", "F1"], "dilate_px": 0, "group": "orig_params"},
    {"map_name": "orig_F1_to_O", "views": ["F1", "O"], "dilate_px": 0, "group": "orig_params"},
    {"map_name": "dilate1px_F1", "views": ["F1"], "dilate_px": 1, "group": "attribution_dilation_only"},
    {"map_name": "dilate2px_F1", "views": ["F1"], "dilate_px": 2, "group": "attribution_dilation_only"},
    {"map_name": "dilate1px_O_to_F1", "views": ["O", "F1"], "dilate_px": 1, "group": "attribution_dilation_only"},
    {"map_name": "dilate2px_O_to_F1", "views": ["O", "F1"], "dilate_px": 2, "group": "attribution_dilation_only"},
)


def _dilate_mask_euclid(mask: np.ndarray, radius_px: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0:
        return m.copy()
    return np.asarray(distance_transform_edt(~m) <= float(radius_px) + 1e-9, dtype=bool)


def _load_o_and_f1_bound_frames() -> dict[str, dict[str, Any]]:
    """严格读取 exp18 第四轮冻结的 O 与 F1 帧（排除 F0）及 18C 绑定校验与本体过滤。"""
    bound_doc = json.loads((EXP18_R4_DIR / "18c/bound_perception_decisions.json").read_text(encoding="utf-8"))
    fspecs = bound_doc["map_build_jobs"]["B2_2v_O_F1_filtered"]["frames_in_order"]
    out: dict[str, dict[str, Any]] = {}
    for fspec in fspecs:
        tag = str(fspec["tag"])
        if tag not in ("O", "F1"):
            raise ValueError(f"Unexpected frame tag in B2_2v job (F0 forbidden): {tag}")
        raw_p = EXP18_R4_DIR / (fspec.get("raw_frame_rel") or fspec["raw_frame_path"])
        pred_p = EXP18_R4_DIR / (fspec.get("fresh_pred_npz_rel") or fspec["fresh_pred_npz_path"])
        fr = load_replay_frame_readonly(
            raw_p, view_name=str(fspec["view_name"]), frame_id=str(fspec["frame_id"]), require_synchronized_frame=True
        )
        pred = load_prediction_npz_readonly(pred_p)
        gstate = fr["derived_gripper_capture_state"]
        rf_cfg = RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False)
        rf_res = filter_robot_body_depth(
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            base_pose_w=fr["base_pose_w"],
            q_arm_rad=fr["q_view_actual"],
            gripper_state=gstate,
            pred_target_mask=pred.get("pred_target_mask"),
            config=rf_cfg,
        )
        ver = verify_bound_frame_decision(
            fspec["bound_record"],
            expected_frame_id=str(fspec["frame_id"]),
            expected_target_class="mug",
            expected_match_mode="broad",
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            pred_target_mask=pred.get("pred_target_mask"),
            pred_meta=pred.get("pred_meta"),
            expected_source_file=str(fspec["expected_source_file"]),
            pred_file_path=pred.get("file_path"),
            robot_filter_result=rf_res,
            raise_on_mismatch=True,
        )
        out[tag] = {
            "tag": tag,
            "fspec": fspec,
            "frame": fr,
            "pred": pred,
            "rf_res": rf_res,
            "exclude_mask_orig": np.asarray(ver["recomputed"]["exclude_mask"], dtype=bool),
            "robot_mask": np.asarray(rf_res["robot_confirmed_mask"], dtype=bool),
        }
    return out


def compute_voxel_detailed_attribution_cpu(
    *,
    grid_1v: UniformESDFGrid,
    grid_2v: UniformESDFGrid,
    frames_data: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """对 [40,46,11] 与 [42,45,11] 两格做纯 CPU 精确投影、角点、邻域深度、掩膜边界与可信掩膜归因。"""
    vs = float(grid_2v.voxel_size_m)
    half_vs = 0.5 * vs
    trunc_m = 3.0 * vs
    centers_all = grid_2v.voxel_centers_in_frame()
    cred_1v = audit_esdf_local_credibility(grid_1v)
    cred_2v = audit_esdf_local_credibility(grid_2v)

    voxels_out: dict[str, Any] = {}
    for v_ijk in TARGET_VOXELS:
        v_key = f"[{v_ijk[0]},{v_ijk[1]},{v_ijk[2]}]"
        vc = np.asarray(centers_all[v_ijk], dtype=np.float64)
        corners = vc[None, :] + np.array(list(product((-half_vs, half_vs), repeat=3)), dtype=np.float64)

        per_grid = {}
        for gname, gobj, gc in (("B2_1v_F1_frozen", grid_1v, cred_1v), ("B2_2v_O_F1_frozen", grid_2v, cred_2v)):
            esdf_mm = float(gobj.esdf_m[v_ijk]) * 1000.0
            per_grid[gname] = {
                "esdf_mm": round(esdf_mm, 4),
                "is_strictly_negative": bool(esdf_mm < -1e-4),
                "is_zero_surface": bool(abs(esdf_mm) <= 1e-4),
                "observed_mask": bool(gobj.observed_mask[v_ijk]),
                "eff_obs": bool(gc["eff_obs"][v_ijk]),
                "locally_credible": bool(gc["locally_credible_mask"][v_ijk]),
                "locally_inconsistent": bool(gc["locally_inconsistent_mask"][v_ijk]),
                "camera_free": bool(gobj.camera_free_mask[v_ijk]) if gobj.camera_free_mask is not None else None,
                "camera_surface_band": bool(gobj.camera_surface_band_mask[v_ijk]) if gobj.camera_surface_band_mask is not None else None,
            }

        per_view = {}
        for tag in ("F1", "O"):
            fd = frames_data[tag]
            fr = fd["frame"]
            T = np.asarray(fr["T_world_optical"], dtype=np.float64)
            K = np.asarray(fr["K"], dtype=np.float64)
            dep = np.asarray(fr["depth_m"], dtype=np.float64)
            valid = np.asarray(fr["valid_depth"], dtype=bool) & np.isfinite(dep) & (dep >= 0.05) & (dep <= 2.50)
            tmask = fd["exclude_mask_orig"]
            rmask = fd["robot_mask"]
            H_img, W_img = dep.shape
            signed_dist_px = distance_transform_edt(~tmask) - distance_transform_edt(tmask)

            # 中心投影
            pc = (vc - T[:3, 3]) @ T[:3, :3]
            uv_f = (K @ pc)[:2] / pc[2]
            u, vv = int(round(uv_f[0])), int(round(uv_f[1]))
            in_img = 0 <= u < W_img and 0 <= vv < H_img
            # 5x5 邻域统计（有效非掩膜像素、深度与体素 Z 差值、是否落入 30 mm 截断带）
            nb_nonmask_in_trunc = 0
            nb_nonmask_total = 0
            nb_min_abs_dz_mm = None
            nb_target_px = 0
            if in_img:
                v0, v1 = max(0, vv - 2), min(H_img, vv + 3)
                u0, u1 = max(0, u - 2), min(W_img, u + 3)
                sub_val = valid[v0:v1, u0:u1]
                sub_tm = tmask[v0:v1, u0:u1]
                sub_rm = rmask[v0:v1, u0:u1]
                sub_dep = dep[v0:v1, u0:u1]
                sub_int = sub_val & (~sub_tm) & (~sub_rm)
                nb_target_px = int(sub_tm.sum())
                nb_nonmask_total = int(sub_int.sum())
                if nb_nonmask_total > 0:
                    dz_arr = np.abs(sub_dep[sub_int] - pc[2])
                    nb_nonmask_in_trunc = int(np.sum(dz_arr <= trunc_m))
                    nb_min_abs_dz_mm = round(float(np.min(dz_arr) * 1000.0), 3)

            # 8 个体素角点投影
            corner_in_target = 0
            corner_outside_target = 0
            corner_outside_in_trunc = 0
            corner_min_edge_px = float("inf")
            corner_max_edge_px = -float("inf")
            for cp in corners:
                cpc = (cp - T[:3, 3]) @ T[:3, :3]
                cuv = np.rint((K @ cpc)[:2] / cpc[2]).astype(int)
                cu, cv = int(cuv[0]), int(cuv[1])
                if 0 <= cu < W_img and 0 <= cv < H_img:
                    ed = float(signed_dist_px[cv, cu])
                    corner_min_edge_px = min(corner_min_edge_px, ed)
                    corner_max_edge_px = max(corner_max_edge_px, ed)
                    if tmask[cv, cu]:
                        corner_in_target += 1
                    else:
                        corner_outside_target += 1
                        if valid[cv, cu] and (not rmask[cv, cu]) and abs(dep[cv, cu] - cpc[2]) <= trunc_m:
                            corner_outside_in_trunc += 1

            per_view[tag] = {
                "center_uv_float": [round(float(uv_f[0]), 2), round(float(uv_f[1]), 2)],
                "center_uv_int": [u, vv],
                "center_cam_z_mm": round(float(pc[2] * 1000.0), 2),
                "center_in_target_mask": bool(tmask[vv, u]) if in_img else None,
                "center_in_robot_mask": bool(rmask[vv, u]) if in_img else None,
                "center_signed_edge_dist_px": round(float(signed_dist_px[vv, u]), 2) if in_img else None,
                "center_valid_depth": bool(valid[vv, u]) if in_img else None,
                "center_depth_minus_z_mm": round(float((dep[vv, u] - pc[2]) * 1000.0), 2) if (in_img and valid[vv, u]) else None,
                "center_within_trunc_30mm": bool(abs(dep[vv, u] - pc[2]) <= trunc_m) if (in_img and valid[vv, u]) else None,
                "nb_5x5_target_pixels": nb_target_px,
                "nb_5x5_integrated_nonmask_pixels": nb_nonmask_total,
                "nb_5x5_nonmask_within_trunc_30mm": nb_nonmask_in_trunc,
                "nb_5x5_min_abs_dz_mm": nb_min_abs_dz_mm,
                "corners_8_in_target_mask": corner_in_target,
                "corners_8_outside_target_mask": corner_outside_target,
                "corners_8_outside_integrated_within_trunc_30mm": corner_outside_in_trunc,
                "corners_8_edge_dist_px_range": [round(corner_min_edge_px, 2), round(corner_max_edge_px, 2)],
            }

        voxels_out[v_key] = {
            "ijk": list(v_ijk),
            "world_center_mm": [round(float(v * 1000.0), 2) for v in vc],
            "voxel_size_mm": round(vs * 1000.0, 2),
            "truncation_distance_mm": round(trunc_m * 1000.0, 2),
            "frozen_grids": per_grid,
            "per_view_projection": per_view,
        }

    return {
        "errata_declared": [
            "勘误 1：exp18C B2 建图实际排除了逐帧有效预测分割掩膜（F1=27044 px, O=14122 px）与机器人本体掩膜，并非“仅按圆柱代理排除”。",
            "勘误 2：0035/0037 微抬段底板净空自 0.0 mm（起离支撑面）升至 40.0 mm，并非全程 >= 40 mm。",
            "说明 3：微抬 76/77 采样相交对应的去重体素仅为 1 个（单视 [40,46,11]，ESDF=-0.0 mm，仅盒角相交 0/77 格心进入）或 2 个（双视新增 [42,45,11]，ESDF=-22.36 mm，59/77 格心进入），绝不可当作 76 个独立障碍。",
        ],
        "voxels": voxels_out,
    }


def evaluate_grid_on_micro_lift_union_box(
    *,
    grid: UniformESDFGrid,
    cid: str,
    group_key: str,
    validator: UsdCollisionValidator,
    bp: np.ndarray,
    target_T: np.ndarray,
    pts_w: np.ndarray,
) -> dict[str, Any]:
    """用与 Codex map_check.py 及 20D 严格一致的 15 轴 SAT 统计指定地图上微抬联合盒与占据体素的相交情况。"""
    plan_p = FROZEN_EXP20_DIR / f"20b/plans/exp20b__{group_key}__edgegrasp_std_{cid}__full_plan.npz"
    with np.load(plan_p, allow_pickle=False) as z:
        q = np.asarray(z["seg__micro_lift"], dtype=np.float64)
        held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
        hmin = np.asarray(z["held_local_min_m"], dtype=np.float64)
        hmax = np.asarray(z["held_local_max_m"], dtype=np.float64)

    local = (pts_w - target_T[:3, 3]) @ target_T[:3, :3]
    lo = np.minimum(local.min(0), hmin)
    hi = np.maximum(local.max(0), hmax)
    half_box = 0.5 * (hi - lo)
    cen_loc = 0.5 * (hi + lo)

    ad = audit_esdf_local_credibility(grid)
    occ_idx = np.argwhere(ad["eff_obs"] & (grid.esdf_m <= 0.0))
    vc_all = grid.voxel_centers_in_frame()
    vc = vc_all[tuple(occ_idx.T)] if len(occ_idx) > 0 else np.zeros((0, 3), dtype=np.float64)
    half_vs = 0.5 * float(grid.voxel_size_m)

    qs = np.empty((len(q) * 2 - 1, 6), dtype=np.float64)
    qs[0::2] = q
    qs[1::2] = 0.5 * (q[:-1] + q[1:])

    sat_samples = 0
    center_in_samples = 0
    unique_hit_mask = np.zeros((len(occ_idx),), dtype=bool)
    for qi in qs:
        if len(vc) == 0:
            break
        H = validator.link6_world_pose(bp, qi) @ held_T
        rot = H[:3, :3]
        center = H[:3, 3] + rot @ cen_loc
        axes = np.vstack([np.eye(3), rot.T, np.cross(np.eye(3)[:, None, :], rot.T[None, :, :]).reshape(9, 3)])
        nrms = np.linalg.norm(axes, axis=1)
        axes = axes[nrms > 1e-9] / nrms[nrms > 1e-9, None]
        hit = (np.abs((vc - center) @ axes.T) <= (np.abs(axes @ rot) @ half_box + half_vs * np.abs(axes).sum(1) + 1e-10)).all(axis=1)
        cin = (np.abs((vc - center) @ rot) <= half_box).all(axis=1)
        if hit.any():
            sat_samples += 1
            unique_hit_mask |= hit
        if cin.any():
            center_in_samples += 1

    hit_ijks = [occ_idx[i].tolist() for i in np.flatnonzero(unique_hit_mask)]
    v_states = {}
    for v_ijk in TARGET_VOXELS:
        vk = f"[{v_ijk[0]},{v_ijk[1]},{v_ijk[2]}]"
        v_states[vk] = {
            "esdf_mm": round(float(grid.esdf_m[v_ijk]) * 1000.0, 4),
            "eff_obs": bool(ad["eff_obs"][v_ijk]),
            "locally_credible": bool(ad["locally_credible_mask"][v_ijk]),
            "locally_inconsistent": bool(ad["locally_inconsistent_mask"][v_ijk]),
        }

    return {
        "n_samples": int(len(qs)),
        "sat_overlap_samples": int(sat_samples),
        "center_inside_samples": int(center_in_samples),
        "unique_hit_voxels_count": int(len(hit_ijks)),
        "unique_hit_voxels_ijk": hit_ijks[:10],
        "target_voxels_state": v_states,
    }


def run_synthetic_adjacent_obstacle_dilation_loss_cpu(frames_data: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """独立 CPU 合成贴边障碍负例：量化掩膜外扩 +1 px / +2 px 在 C06 实际相机参数与典型深度下误删真实邻物像素的风险。"""
    rows = []
    # 包含 F1 实测深度 (~0.34 m)、O 实测深度 (~0.49 m) 以及货架前常规观察距离 (0.80 m，沿用 F1 真实内参 K)
    cam_configs: list[tuple[str, str, float | None]] = [
        ("F1", "F1", None),
        ("O", "O", None),
        ("shelf_front_0.80m_K_F1", "F1", 0.80),
    ]
    for label, tag, z_override in cam_configs:
        fr = frames_data[tag]["frame"]
        K = np.asarray(fr["K"], dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        H_img, W_img = fr["depth_m"].shape
        T = np.asarray(fr["T_world_optical"], dtype=np.float64)
        p_obj_w = np.array([1.0535, -0.0044, 0.5404], dtype=np.float64)
        z_obj_m = float(z_override) if z_override is not None else float(((p_obj_w - T[:3, 3]) @ T[:3, :3])[2])
        mm_per_px = (z_obj_m / fx) * 1000.0

        # 目标矩形掩膜（宽 81 mm、高 81 mm），右缘最后一个 True 像素列为 x_right_t - 1
        cx, cy = W_img // 2, H_img // 2
        w_t_px = max(2, int(round((0.081 / z_obj_m) * fx)))
        h_t_px = max(2, int(round((0.081 / z_obj_m) * fy)))
        tmask = np.zeros((H_img, W_img), dtype=bool)
        x_right_t = cx + w_t_px // 2
        tmask[cy - h_t_px // 2 : cy + h_t_px // 2, cx - w_t_px // 2 : x_right_t] = True
        d1 = _dilate_mask_euclid(tmask, 1)
        d2 = _dilate_mask_euclid(tmask, 2)

        # 12 mm 厚薄侧壁/贴边邻物前沿带；gap_mm=0.0 表示在图像轮廓紧邻/遮挡背衬（无空隙像素，障碍前沿列 = x_right_t，距目标边缘 1 px）
        obs_w_px = max(2, int(round((0.012 / z_obj_m) * fx)))
        obs_h_px = h_t_px
        for gap_mm in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
            # 障碍前沿列与目标最右像素 (x_right_t - 1) 之间的纯间隙像素数（floor 使真实 <1 px 间隙落在 0 px 紧邻处）
            gap_empty_px = int(math.floor((gap_mm / 1000.0 / z_obj_m) * fx + 1e-9))
            omask = np.zeros((H_img, W_img), dtype=bool)
            ox0 = x_right_t + gap_empty_px
            ox1 = min(W_img, ox0 + obs_w_px)
            omask[cy - obs_h_px // 2 : cy + obs_h_px // 2, ox0:ox1] = True
            n_obs = int(omask.sum())
            del1 = int((omask & d1).sum())
            del2 = int((omask & d2).sum())
            front_col = np.zeros_like(omask)
            if ox0 < W_img:
                front_col[cy - obs_h_px // 2 : cy + obs_h_px // 2, ox0] = True
            front_del1 = float((front_col & d1).sum()) / max(1, int(front_col.sum()))
            front_del2 = float((front_col & d2).sum()) / max(1, int(front_col.sum()))
            rows.append({
                "camera_view": label,
                "z_obj_m": round(z_obj_m, 3),
                "mm_per_px": round(mm_per_px, 3),
                "gap_mm": gap_mm,
                "gap_empty_px": gap_empty_px,
                "obs_total_px": n_obs,
                "dilate1px_deleted_ratio": round(del1 / max(1, n_obs), 4),
                "dilate2px_deleted_ratio": round(del2 / max(1, n_obs), 4),
                "dilate1px_front_edge_deleted_ratio": round(front_del1, 4),
                "dilate2px_front_edge_deleted_ratio": round(front_del2, 4),
            })
    return {
        "purpose": "量化掩膜外扩对紧邻/遮挡背衬及贴边邻物（12 mm 薄侧壁前沿）像素与近侧表面的误删风险，证明外扩不可作为默认安全策略。",
        "cases": rows,
    }


def run_gpu_8_map_ablation_worker(*, out_dir: Path) -> dict[str, Any]:
    """在隔离 env_nvblox 环境下执行一次 <= 8 张图的离线 GPU 建图对照（不修改公共源码与历史归档）。"""
    import torch
    from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper

    maps_dir = out_dir / "b3_gpu_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    frames_data = _load_o_and_f1_bound_frames()

    frozen_1v = load_esdf_grid_npz(EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_1v_F1_filtered.npz")
    frozen_2v = load_esdf_grid_npz(EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_2v_O_F1_filtered.npz")

    torch.cuda.reset_peak_memory_stats()
    t_all0 = time.perf_counter()
    built_records: dict[str, Any] = {}

    for spec in GPU_8_MAP_SPECS:
        mname = spec["map_name"]
        views = spec["views"]
        dpx = int(spec["dilate_px"])

        mapper = NvbloxTorchVolumetricMapper(
            grid_center_w=COMMON_GRID_CENTER_W,
            extent_meters_xyz=COMMON_EXTENT_XYZ_M,
            voxel_size_m=COMMON_VOXEL_SIZE_M,
            esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
            truncation_distance_vox=3.0,
            depth_min_m=0.05,
            depth_max_m=2.50,
            data_source=f"exp21b3_ablation::{mname}",
        )
        per_frame_extra = []
        for tag in views:
            fd = frames_data[tag]
            fr = fd["frame"]
            orig_excl = fd["exclude_mask_orig"]
            dil_excl = _dilate_mask_euclid(orig_excl, dpx)
            rmask = fd["robot_mask"]
            dep = np.asarray(fr["depth_m"], dtype=np.float64)
            valid = np.asarray(fr["valid_depth"], dtype=bool) & np.isfinite(dep) & (dep >= 0.05) & (dep <= 2.50)

            extra_mask = valid & (~rmask) & dil_excl & (~orig_excl)
            extra_depths_mm = (dep[extra_mask] * 1000.0) if extra_mask.any() else np.array([], dtype=np.float64)
            # 区分被额外排除像素落于目标深度带 (z < 0.75 m，近似杯缘) vs 远背景/货架背板与底板 (z >= 0.75 m)
            T = np.asarray(fr["T_world_optical"], dtype=np.float64)
            K = np.asarray(fr["K"], dtype=np.float64)
            n_near_shelf_floor_or_bg = 0
            n_near_mug_z = 0
            if extra_mask.any():
                ev, eu = np.where(extra_mask)
                pw = (np.stack([eu, ev, np.ones(len(eu))], 1) @ np.linalg.inv(K).T * dep[ev, eu, None]) @ T[:3, :3].T + T[:3, 3]
                # 货架底板 z <= 0.505 m 或超出目标 X>1.12 m（背板/远处）均属明确非目标表面损失
                non_target_surf = (pw[:, 2] <= 0.505) | (pw[:, 0] >= 1.12) | (pw[:, 0] <= 0.98)
                n_near_shelf_floor_or_bg = int(non_target_surf.sum())
                n_near_mug_z = int((~non_target_surf).sum())

            integ = mapper.integrate_frame(
                depth_m=fr["depth_m"],
                K=fr["K"],
                T_world_optical=fr["T_world_optical"],
                valid_depth=fr["valid_depth"],
                exclude_mask=dil_excl,
                robot_exclude_mask=rmask,
                robot_filter_meta=fd["rf_res"]["summary"],
                rgb=fr["rgb"],
                view_name=f"{tag}_{fd['fspec']['view_name']}",
                robot_mask_applied=True,
            )
            per_frame_extra.append({
                "tag": tag,
                "dilate_px": dpx,
                "orig_excluded_px": int(orig_excl.sum()),
                "dilated_excluded_px": int(dil_excl.sum()),
                "extra_valid_depth_px_excluded": int(extra_mask.sum()),
                "extra_px_near_mug_volume": n_near_mug_z,
                "extra_px_non_target_shelf_or_bg": n_near_shelf_floor_or_bg,
                "extra_depth_min_max_mm": [round(float(extra_depths_mm.min()), 1), round(float(extra_depths_mm.max()), 1)] if len(extra_depths_mm) else None,
                "integrate_ms": integ["integrate_ms"],
            })

        grid, diag = mapper.compute_esdf_grid(name=f"exp21b3_{mname}")
        gpath = save_esdf_grid_npz(grid, maps_dir / f"{mname}.npz")

        align_check = None
        if mname == "orig_F1":
            diff_m = float(np.max(np.abs(grid.esdf_m - frozen_1v.esdf_m)))
            align_check = {
                "reference": "B2_1v_F1_filtered.npz",
                "hash_exact_match": bool(grid.map_version_hash() == frozen_1v.map_version_hash()),
                "max_abs_esdf_diff_mm": round(diff_m * 1000.0, 5),
                "obs_mask_exact_match": bool(np.array_equal(grid.observed_mask, frozen_1v.observed_mask)),
            }
        elif mname == "orig_O_to_F1":
            diff_m = float(np.max(np.abs(grid.esdf_m - frozen_2v.esdf_m)))
            align_check = {
                "reference": "B2_2v_O_F1_filtered.npz",
                "hash_exact_match": bool(grid.map_version_hash() == frozen_2v.map_version_hash()),
                "max_abs_esdf_diff_mm": round(diff_m * 1000.0, 5),
                "obs_mask_exact_match": bool(np.array_equal(grid.observed_mask, frozen_2v.observed_mask)),
            }

        ad = audit_esdf_local_credibility(grid)
        v_states = {}
        for v_ijk in TARGET_VOXELS:
            vk = f"[{v_ijk[0]},{v_ijk[1]},{v_ijk[2]}]"
            v_states[vk] = {
                "esdf_mm": round(float(grid.esdf_m[v_ijk]) * 1000.0, 4),
                "observed": bool(grid.observed_mask[v_ijk]),
                "eff_obs": bool(ad["eff_obs"][v_ijk]),
                "locally_credible": bool(ad["locally_credible_mask"][v_ijk]),
                "locally_inconsistent": bool(ad["locally_inconsistent_mask"][v_ijk]),
                "camera_free": bool(grid.camera_free_mask[v_ijk]) if grid.camera_free_mask is not None else None,
                "camera_surface_band": bool(grid.camera_surface_band_mask[v_ijk]) if grid.camera_surface_band_mask is not None else None,
            }

        built_records[mname] = {
            "map_name": mname,
            "group": spec["group"],
            "views": views,
            "dilate_px": dpx,
            "attribution_only_not_default_policy": bool(dpx > 0),
            "grid_file_rel": str(gpath.relative_to(out_dir)),
            "map_version_hash": grid.map_version_hash(),
            "summary_stats": grid.summary_stats(),
            "align_vs_frozen_18c": align_check,
            "target_voxels": v_states,
            "per_frame_extra_exclusion": per_frame_extra,
            "esdf_compute_ms": diag["esdf_compute_ms"],
        }
        print(
            f"[21B3-GPU] {mname:18s} | views={views} | dil={dpx}px | "
            f"[40,46,11]={v_states['[40,46,11]']['esdf_mm']}mm(obs={v_states['[40,46,11]']['eff_obs']}) | "
            f"[42,45,11]={v_states['[42,45,11]']['esdf_mm']}mm(obs={v_states['[42,45,11]']['eff_obs']}) | "
            f"align={align_check['max_abs_esdf_diff_mm'] if align_check else '-'}mm",
            flush=True,
        )

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    gpu_summary = {
        "schema": "exp21b3_gpu_8map_ablation_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "total_maps_built": len(built_records),
        "max_budget_maps": 8,
        "peak_vram_mb": peak_vram_mb,
        "total_wall_s": round(time.perf_counter() - t_all0, 3),
        "dilation_policy_warning": "外扩仅用于残余体素归因诊断，严禁作为默认策略，严禁将转未知计为自由或据此放行。",
        "maps": built_records,
    }
    (out_dir / "b3_gpu_8map_raw_report.json").write_text(json.dumps(gpu_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21B3-GPU] Done {len(built_records)}/8 maps peak_vram={peak_vram_mb}MB wall={gpu_summary['total_wall_s']}s", flush=True)
    return gpu_summary


def main() -> int:
    ap = argparse.ArgumentParser(description="exp21B3 env_nvblox 8-map GPU ablation worker")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_gpu_8_map_ablation_worker(out_dir=out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
