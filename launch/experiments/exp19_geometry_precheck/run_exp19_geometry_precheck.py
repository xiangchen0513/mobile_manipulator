#!/usr/bin/env python3
"""exp19_geometry_precheck: 全机器人碰撞球几何精度与局部图外安全证据离线预检（纯 CPU）。

严格约束：
1. 只读冻结 URDF、USD 碰撞缓存、现有 CPU 几何实现及 exp17 冻结 17b 产物（主样本 C06 0038 B2）；
2. 零 exp18 数据读取、零 exp18 脚本导入、零 Isaac Sim、零 GPU、零共享源码修改；
3. 不修复发现的几何或覆盖缺口，仅忠实输出可复现反例、原始数值、图表与输入/输出清单；
4. 全程保持 eligible_for_physical_submission = False。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import (
    OFFLINE_USD_COLLIDERS_PATH,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    compute_target_proxy_sha256,
)
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    load_esdf_grid_npz,
)
from mobile_manipulator.planning.curobo.xarm6_model import (
    ATTACHED_OBJECT_MAX_SPHERES,
    build_curobo_robot_config_dict,
    build_xarm6_collision_spheres_from_usd_cache,
    compute_parallel_finger_spheres_in_link6,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    OUTSIDE_GRID_POLICY_STATIC_DECLARED,
    PART_NAMES,
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    audit_esdf_local_credibility,
    evaluate_spheres_against_esdf_volume,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import box_separation, world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)


EXP17_ROOT = ROOT / "generated/experiments/exp17_fresh_replan/20261224_110500_exp17_fresh_replan"
EXP17_17B = EXP17_ROOT / "17b"
TRAJ_0038_B2_PATH = EXP17_17B / "trajectories/C06_fresh__edgegrasp_std__edgegrasp_std_0038__b2_nvblox_filtered.npz"
MAP_C06_B2_PATH = EXP17_17B / "maps/b2_nvblox/C06_fresh_robot_filtered.npz"
MAP_C06_B2_META_PATH = EXP17_17B / "maps/b2_nvblox/C06_fresh_robot_filtered.meta.json"
PRED_INPUT_C06_PATH = EXP17_17B / "inputs/C06_mug_1view_front_mid_fresh_pred_input.json"
EXP17_VERIFY_REPORT_PATH = EXP17_17B / "17b_unified_verification_report.json"

LINK_ORDER: tuple[str, ...] = (
    "base_footprint",
    "xarm_link1",
    "xarm_link2",
    "xarm_link3",
    "xarm_link4",
    "xarm_link5",
    "xarm_link6",
    "xarm_left_finger",
    "xarm_right_finger",
)

CODEX_PROBE_REF = {
    "waypoint_idx": 0,
    "finger_gap_mm": 57.45,
    "total_active_spheres": 170,
    "codex_finger_gap_mm": 5.84,
    "codex_wrist_gap_mm": 9.91,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_sha256_manifest(manifest_path: Path) -> dict[str, Any]:
    base_dir = manifest_path.parent
    checked = 0
    mismatches: list[str] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hex, rel = line.split("  ", 1)
        fp = base_dir / rel
        if not fp.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        actual_hex = sha256_file(fp)
        checked += 1
        if actual_hex != expected_hex:
            mismatches.append(f"hash_mismatch:{rel}")
    if mismatches:
        raise RuntimeError(f"Manifest verification failed for {manifest_path}: {mismatches[:5]}")
    rel_mp = str(manifest_path.relative_to(ROOT)) if manifest_path.is_relative_to(ROOT) else str(manifest_path)
    return {"manifest_path": rel_mp, "files_checked": checked, "ok": True}


def exact_obb_intersection_volume_m3(
    box_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    box_b: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """用 12 个半空间精确求两 3D OBB 交集凸多面体体积（m^3），零网格离散误差。"""
    normals: list[np.ndarray] = []
    offsets: list[float] = []
    for c, R, h in (box_a, box_b):
        c = np.asarray(c, dtype=np.float64).reshape(3)
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        h = np.asarray(h, dtype=np.float64).reshape(3)
        for ax in range(3):
            u = R[:, ax]
            # +u . (x - c) <= h[ax]  =>  u . x <= u . c + h[ax]
            normals.append(u)
            offsets.append(float(u @ c + h[ax]))
            # -u . (x - c) <= h[ax]  => -u . x <= -u . c + h[ax]
            normals.append(-u)
            offsets.append(float(-(u @ c) + h[ax]))
    A = np.asarray(normals, dtype=np.float64)  # (12, 3)
    b = np.asarray(offsets, dtype=np.float64)  # (12,)

    pts: list[np.ndarray] = []
    for i, j, k in itertools.combinations(range(12), 3):
        M = A[[i, j, k], :]
        det = float(np.linalg.det(M))
        if abs(det) < 1e-10:
            continue
        x = np.linalg.solve(M, b[[i, j, k]])
        if float(np.max(A @ x - b)) <= 1e-9:
            pts.append(x)
    if len(pts) < 4:
        return 0.0
    P = np.asarray(pts, dtype=np.float64)
    # 去重避免奇异单纯形
    P_round = np.round(P, 9)
    _, uniq_idx = np.unique(P_round, axis=0, return_index=True)
    P_uniq = P[uniq_idx]
    if len(P_uniq) < 4:
        return 0.0
    try:
        hull = ConvexHull(P_uniq)
        return float(max(0.0, hull.volume))
    except Exception:
        return 0.0


def min_spheres_to_obb_clearance_m(
    spheres_w: np.ndarray,
    obb: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[float, int]:
    """返回所有球到世界系 OBB 的精确最小欧氏净空（m，负值表示球与 OBB 相交）及最接近球索引。"""
    c_obb, R_obb, h_obb = obb
    rel = (spheres_w[:, :3] - c_obb[None, :]) @ R_obb
    dims = 2.0 * np.asarray(h_obb, dtype=np.float64)
    sd = exact_aabb_sdf(rel, (0.0, 0.0, 0.0), dims) - spheres_w[:, 3]
    idx = int(np.argmin(sd))
    return float(sd[idx]), idx


def min_dist_points_to_spheres(pts_w: np.ndarray, sph_w: np.ndarray) -> np.ndarray:
    """计算一组点到球并集的有符号外距离 min_i (||p - c_i|| - r_i)（正值表示位于全部球外部）。"""
    # 分块避免大点集内存峰值
    n = int(len(pts_w))
    out = np.empty((n,), dtype=np.float64)
    c = sph_w[:, :3]
    r = sph_w[:, 3]
    chunk = 4096
    for i0 in range(0, n, chunk):
        p = pts_w[i0 : i0 + chunk]
        diff = p[:, None, :] - c[None, :, :]
        d = np.sqrt(np.sum(diff * diff, axis=2)) - r[None, :]
        out[i0 : i0 + chunk] = np.min(d, axis=1)
    return out


def deterministic_obb_surface_audit(
    obb: tuple[np.ndarray, np.ndarray, np.ndarray],
    sph_w: np.ndarray,
    *,
    h_edge_m: float = 0.001,
    h_face_m: float = 0.002,
    bnb_tol_m: float = 2e-5,
) -> dict[str, Any]:
    """对单个参考 OBB 做确定性角点/棱/面覆盖审计，并给出 1-Lipschitz 严格连续上界。"""
    c_obb, R_obb, h_obb = obb
    c_obb = np.asarray(c_obb, dtype=np.float64)
    R_obb = np.asarray(R_obb, dtype=np.float64)
    h_obb = np.asarray(h_obb, dtype=np.float64)

    # 1) 8 个角点（精确无离散误差）
    corner_signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)), dtype=np.float64)
    corners_loc = corner_signs * h_obb[None, :]
    corners_w = corners_loc @ R_obb.T + c_obb[None, :]
    d_corners = min_dist_points_to_spheres(corners_w, sph_w)
    pos_corners = np.maximum(d_corners, 0.0)
    worst_corner_i = int(np.argmax(d_corners))

    # 2) 12 条棱（确定性均匀采样，步长 <= h_edge_m）
    edge_pts_list: list[np.ndarray] = []
    max_edge_step_m = 0.0
    for vary_ax in range(3):
        fixed_axes = [ax for ax in range(3) if ax != vary_ax]
        length = 2.0 * float(h_obb[vary_ax])
        n_seg = max(2, int(math.ceil(length / float(h_edge_m))))
        step = length / float(n_seg)
        max_edge_step_m = max(max_edge_step_m, step)
        ts = np.linspace(-h_obb[vary_ax], +h_obb[vary_ax], n_seg + 1)
        for s0, s1 in itertools.product((-1.0, 1.0), repeat=2):
            pts = np.zeros((len(ts), 3), dtype=np.float64)
            pts[:, vary_ax] = ts
            pts[:, fixed_axes[0]] = s0 * h_obb[fixed_axes[0]]
            pts[:, fixed_axes[1]] = s1 * h_obb[fixed_axes[1]]
            edge_pts_list.append(pts)
    edge_loc = np.concatenate(edge_pts_list, axis=0)
    edge_w = edge_loc @ R_obb.T + c_obb[None, :]
    d_edges = min_dist_points_to_spheres(edge_w, sph_w)
    pos_edges = np.maximum(d_edges, 0.0)
    edge_max_m = float(np.max(pos_edges))
    edge_lip_ub_m = edge_max_m + 0.5 * max_edge_step_m

    # 3) 6 个面（确定性均匀网格，步长 <= h_face_m）
    face_pts_list: list[np.ndarray] = []
    max_face_half_diag_m = 0.0
    for fix_ax in range(3):
        u_ax, v_ax = [ax for ax in range(3) if ax != fix_ax]
        lu, lv = 2.0 * float(h_obb[u_ax]), 2.0 * float(h_obb[v_ax])
        nu = max(2, int(math.ceil(lu / float(h_face_m))))
        nv = max(2, int(math.ceil(lv / float(h_face_m))))
        du, dv = lu / float(nu), lv / float(nv)
        max_face_half_diag_m = max(max_face_half_diag_m, 0.5 * math.hypot(du, dv))
        us = np.linspace(-h_obb[u_ax], +h_obb[u_ax], nu + 1)
        vs = np.linspace(-h_obb[v_ax], +h_obb[v_ax], nv + 1)
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        for side in (-1.0, 1.0):
            pts = np.zeros((uu.size, 3), dtype=np.float64)
            pts[:, fix_ax] = side * h_obb[fix_ax]
            pts[:, u_ax] = uu.ravel()
            pts[:, v_ax] = vv.ravel()
            face_pts_list.append(pts)
    face_loc = np.concatenate(face_pts_list, axis=0)
    face_w = face_loc @ R_obb.T + c_obb[None, :]
    d_faces = min_dist_points_to_spheres(face_w, sph_w)
    pos_faces = np.maximum(d_faces, 0.0)
    worst_face_i = int(np.argmax(d_faces))
    face_max_m = float(np.max(pos_faces))
    face_grid_lip_ub_m = face_max_m + max_face_half_diag_m

    # 4) 1-Lipschitz 确定性分支定界（严格证明全表面连续上确界，精度 <= bnb_tol_m）
    # 初始化 6 个面（每面用 [u_lo, u_hi, v_lo, v_hi] 表示）
    best_lb = max(float(np.max(pos_corners)), edge_max_m, face_max_m)
    best_pt_w = (
        corners_w[worst_corner_i].copy()
        if float(pos_corners[worst_corner_i]) >= face_max_m
        else face_w[worst_face_i].copy()
    )
    # 按面分组并行细化
    global_ub = best_lb
    for fix_ax in range(3):
        u_ax, v_ax = [ax for ax in range(3) if ax != fix_ax]
        for side in (-1.0, 1.0):
            rects = np.array([[-h_obb[u_ax], h_obb[u_ax], -h_obb[v_ax], h_obb[v_ax]]], dtype=np.float64)
            face_ub = float("inf")
            for _it in range(28):
                uc = 0.5 * (rects[:, 0] + rects[:, 1])
                vc = 0.5 * (rects[:, 2] + rects[:, 3])
                half_diag = 0.5 * np.hypot(rects[:, 1] - rects[:, 0], rects[:, 3] - rects[:, 2])
                pts_loc = np.zeros((len(rects), 3), dtype=np.float64)
                pts_loc[:, fix_ax] = side * h_obb[fix_ax]
                pts_loc[:, u_ax] = uc
                pts_loc[:, v_ax] = vc
                pts_w = pts_loc @ R_obb.T + c_obb[None, :]
                vals = np.maximum(min_dist_points_to_spheres(pts_w, sph_w), 0.0)
                idx_max = int(np.argmax(vals))
                if float(vals[idx_max]) > best_lb:
                    best_lb = float(vals[idx_max])
                    best_pt_w = pts_w[idx_max].copy()
                ubs = vals + half_diag
                face_ub = float(np.max(ubs))
                keep = ubs > (best_lb + bnb_tol_m)
                if not np.any(keep):
                    break
                r_keep = rects[keep]
                if float(np.max(half_diag[keep])) <= bnb_tol_m:
                    break
                # 均分为 4 个子矩形
                u0, u1, v0, v1 = r_keep[:, 0], r_keep[:, 1], r_keep[:, 2], r_keep[:, 3]
                um = 0.5 * (u0 + u1)
                vm = 0.5 * (v0 + v1)
                rects = np.concatenate(
                    [
                        np.stack([u0, um, v0, vm], axis=1),
                        np.stack([um, u1, v0, vm], axis=1),
                        np.stack([u0, um, vm, v1], axis=1),
                        np.stack([um, u1, vm, v1], axis=1),
                    ],
                    axis=0,
                )
            global_ub = max(global_ub, face_ub)

    strict_ub_m = max(best_lb, global_ub)

    # 球相对本 OBB 的最大向外溢出量（检查球是否超出参考 OBB 面）
    sph_rel = (sph_w[:, :3] - c_obb[None, :]) @ R_obb
    overrun_lo = (-h_obb[None, :]) - (sph_rel - sph_w[:, 3:4])
    overrun_hi = (sph_rel + sph_w[:, 3:4]) - (+h_obb[None, :])
    max_sphere_protrusion_m = float(max(0.0, float(np.max(overrun_lo)), float(np.max(overrun_hi))))

    return {
        "sampling": {
            "n_corners": 8,
            "h_edge_target_mm": round(h_edge_m * 1000.0, 3),
            "h_edge_actual_max_mm": round(max_edge_step_m * 1000.0, 4),
            "n_edge_points": int(len(edge_w)),
            "h_face_target_mm": round(h_face_m * 1000.0, 3),
            "face_grid_half_diag_mm": round(max_face_half_diag_m * 1000.0, 4),
            "n_face_points": int(len(face_w)),
            "bnb_tol_mm": round(bnb_tol_m * 1000.0, 4),
        },
        "corner_max_gap_mm": round(float(np.max(pos_corners)) * 1000.0, 4),
        "corner_uncovered_count": int(np.sum(d_corners > 1e-9)),
        "worst_corner_sign": [int(v) for v in corner_signs[worst_corner_i]],
        "worst_corner_world_m": [round(float(v), 6) for v in corners_w[worst_corner_i]],
        "edge_discrete_max_gap_mm": round(edge_max_m * 1000.0, 4),
        "edge_1lip_upper_bound_mm": round(edge_lip_ub_m * 1000.0, 4),
        "edge_uncovered_fraction": round(float(np.mean(d_edges > 1e-9)), 6),
        "face_discrete_max_gap_mm": round(face_max_m * 1000.0, 4),
        "face_grid_1lip_upper_bound_mm": round(face_grid_lip_ub_m * 1000.0, 4),
        "face_median_gap_mm": round(float(np.median(pos_faces)) * 1000.0, 4),
        "face_p95_gap_mm": round(float(np.percentile(pos_faces, 95)) * 1000.0, 4),
        "face_uncovered_fraction": round(float(np.mean(d_faces > 1e-9)), 6),
        "overall_discrete_max_gap_mm": round(best_lb * 1000.0, 4),
        "strict_continuous_upper_bound_mm": round(strict_ub_m * 1000.0, 4),
        "worst_point_world_m": [round(float(v), 6) for v in best_pt_w],
        "max_sphere_protrusion_outside_obb_mm": round(max_sphere_protrusion_m * 1000.0, 4),
    }


def deterministic_wheel_cylinder_surface_audit(
    shape_dict: Mapping[str, Any],
    T_w_base: np.ndarray,
    own_sph_w: np.ndarray,
    all_sph_w: np.ndarray,
    *,
    h_mm: float = 2.0,
) -> dict[str, Any]:
    """对底盘轮子真实圆柱表面做确定性覆盖审计，区分 OBB 盒角保守性与真实圆柱轮缘缺口。

    collision_geometry.py 对 Cylinder 导出 local_min/local_max 时使用了外接 32 边形
    radius_32gon = R_true / cos(pi/32)（沿 Y 轴为轮宽，X/Z 为圆截面）。
    """
    lo = np.asarray(shape_dict["local_min"], dtype=np.float64)
    hi = np.asarray(shape_dict["local_max"], dtype=np.float64)
    c_loc = 0.5 * (lo + hi)
    h_loc = 0.5 * (hi - lo)
    r_32gon = 0.5 * (h_loc[0] + h_loc[2])
    r_true = r_32gon * math.cos(math.pi / 32.0)
    half_width_y = float(h_loc[1])

    # 圆柱侧面（theta × y）与两个圆形端面（r × theta）
    n_theta = max(72, int(math.ceil(2.0 * math.pi * r_true / (h_mm * 1e-3))))
    n_y = max(4, int(math.ceil(2.0 * half_width_y / (h_mm * 1e-3))))
    n_r = max(8, int(math.ceil(r_true / (h_mm * 1e-3))))
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ys = np.linspace(-half_width_y, +half_width_y, n_y + 1)
    rs = np.linspace(0.0, r_true, n_r + 1)

    pts_list = []
    # 侧面
    tt, yy = np.meshgrid(thetas, ys, indexing="ij")
    barrel = np.stack(
        [
            c_loc[0] + r_true * np.cos(tt.ravel()),
            c_loc[1] + yy.ravel(),
            c_loc[2] + r_true * np.sin(tt.ravel()),
        ],
        axis=1,
    )
    pts_list.append(barrel)
    # 两个圆端面
    tt2, rr2 = np.meshgrid(thetas, rs, indexing="ij")
    for sy in (-1.0, 1.0):
        cap = np.stack(
            [
                c_loc[0] + rr2.ravel() * np.cos(tt2.ravel()),
                np.full(rr2.size, c_loc[1] + sy * half_width_y, dtype=np.float64),
                c_loc[2] + rr2.ravel() * np.sin(tt2.ravel()),
            ],
            axis=1,
        )
        pts_list.append(cap)

    pts_loc = np.concatenate(pts_list, axis=0)
    pts_w = pts_loc @ T_w_base[:3, :3].T + T_w_base[:3, 3][None, :]
    d_own = min_dist_points_to_spheres(pts_w, own_sph_w)
    d_all = min_dist_points_to_spheres(pts_w, all_sph_w)

    # 球超出真实圆柱的径向/轴向溢出量
    own_loc = (own_sph_w[:, :3] - T_w_base[:3, 3][None, :]) @ T_w_base[:3, :3]
    dx = own_loc[:, 0] - c_loc[0]
    dz = own_loc[:, 2] - c_loc[2]
    dy = np.abs(own_loc[:, 1] - c_loc[1])
    radial_dist = np.hypot(dx, dz)
    # 到真实圆柱表面的有符号距离（球心在圆柱外时为正）
    dr_out = np.maximum(radial_dist - r_true, 0.0)
    dy_out = np.maximum(dy - half_width_y, 0.0)
    sph_protr_outside_cyl = np.hypot(dr_out, dy_out) + own_sph_w[:, 3]
    # 若球心在圆柱内，则溢出量为 max(radial_dist + r - r_true, dy + r - half_width_y, 0)
    inside_mask = (radial_dist <= r_true) & (dy <= half_width_y)
    sph_protr = np.where(
        inside_mask,
        np.maximum(0.0, np.maximum(radial_dist + own_sph_w[:, 3] - r_true, dy + own_sph_w[:, 3] - half_width_y)),
        sph_protr_outside_cyl,
    )

    step_arc = 2.0 * math.pi * r_true / n_theta
    step_y = 2.0 * half_width_y / n_y
    step_r = r_true / n_r
    half_diag_max = 0.5 * max(math.hypot(step_arc, step_y), math.hypot(step_arc, step_r))

    return {
        "inferred_true_cylinder_radius_mm": round(r_true * 1000.0, 3),
        "cache_32gon_half_extent_mm": round(r_32gon * 1000.0, 3),
        "cylinder_width_y_mm": round(2.0 * half_width_y * 1000.0, 3),
        "obb_corner_empty_air_beyond_cylinder_mm": round((math.sqrt(2.0) * r_32gon - r_true) * 1000.0, 3),
        "n_cylinder_surface_points": int(len(pts_w)),
        "own_spheres_discrete_max_gap_mm": round(float(np.max(np.maximum(d_own, 0.0))) * 1000.0, 4),
        "own_spheres_1lip_upper_bound_mm": round((float(np.max(np.maximum(d_own, 0.0))) + half_diag_max) * 1000.0, 4),
        "own_spheres_uncovered_fraction": round(float(np.mean(d_own > 1e-9)), 6),
        "all_170_spheres_discrete_max_gap_mm": round(float(np.max(np.maximum(d_all, 0.0))) * 1000.0, 4),
        "all_170_spheres_1lip_upper_bound_mm": round((float(np.max(np.maximum(d_all, 0.0))) + half_diag_max) * 1000.0, 4),
        "all_170_spheres_uncovered_fraction": round(float(np.mean(d_all > 1e-9)), 6),
        "own_spheres_max_protrusion_outside_true_cylinder_mm": round(float(np.max(sph_protr)) * 1000.0, 3),
    }


def make_world_aabb_shape(path: str, lo_w: Sequence[float], hi_w: Sequence[float]) -> dict[str, Any]:
    return {
        "path": str(path),
        "type": "Cube",
        "enabled": True,
        "body": None,
        "body_path": None,
        "group": None,
        "local_min": [float(v) for v in lo_w],
        "local_max": [float(v) for v in hi_w],
        "bounds_frame": "world",
    }


def build_synthetic_esdf_grid(
    *,
    center_w: Sequence[float],
    shape_xyz: tuple[int, int, int] = (80, 80, 60),
    voxel_size_m: float = 0.01,
    obstacle_aabbs_w: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    name: str = "exp19_analytical_esdf",
) -> UniformESDFGrid:
    """构造完全已知、精确解析 1-Lipschitz 的世界系局部 ESDF 网格（仅用于最小解析对照）。"""
    nx, ny, nz = shape_xyz
    vs = float(voxel_size_m)
    cw = np.asarray(center_w, dtype=np.float64)
    dims = np.array([nx * vs, ny * vs, nz * vs], dtype=np.float64)
    half = 0.5 * dims
    xs = cw[0] - half[0] + (np.arange(nx, dtype=np.float64) + 0.5) * vs
    ys = cw[1] - half[1] + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    zs = cw[2] - half[2] + (np.arange(nz, dtype=np.float64) + 0.5) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    if obstacle_aabbs_w:
        sdf = np.full((len(pts),), 10.0, dtype=np.float64)
        for lo_w, hi_w in obstacle_aabbs_w:
            lo_a = np.asarray(lo_w, dtype=np.float64)
            hi_a = np.asarray(hi_w, dtype=np.float64)
            c_a = 0.5 * (lo_a + hi_a)
            d_a = hi_a - lo_a
            sdf = np.minimum(sdf, exact_aabb_sdf(pts, c_a, d_a))
        esdf_arr = sdf.reshape(nx, ny, nz).astype(np.float32)
    else:
        esdf_arr = np.full((nx, ny, nz), 0.50, dtype=np.float32)

    obs_mask = np.ones((nx, ny, nz), dtype=bool)
    return UniformESDFGrid(
        name=name,
        esdf_m=esdf_arr,
        observed_mask=obs_mask,
        voxel_size_m=vs,
        center_pose_wxyz=(float(cw[0]), float(cw[1]), float(cw[2]), 1.0, 0.0, 0.0, 0.0),
        frame_id="world",
        backend_name="exp19_analytical_exact_aabb_sdf",
        backend_version="analytical_v1",
        data_source="exp19_synthetic_control",
        view_names_order=("analytical_synthetic",),
        unknown_policy="all_observed_analytical",
        metadata={"robot_body_mask_applied": True, "analytical_control": True},
    )


def construct_corner_world_aabb(
    corner_w: np.ndarray,
    nearest_sph_center_w: np.ndarray,
    penetration_along_diag_m: float,
    box_size_m: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """在 OBB 暴露角点沿体对角线向内侵入 penetration_along_diag_m 构造世界系 AABB。

    保证 AABB 的全部 8 个顶点落在相对于最近球心的同一外象限内，使得 AABB 到最近球心的
    精确欧氏距离即在侵入点 p_in 处取得：||p_in - c_sph|| = ||corner_w - c_sph|| - d_in。
    """
    vec_out = corner_w - nearest_sph_center_w
    dist = float(np.linalg.norm(vec_out))
    u_out = vec_out / dist
    p_in = corner_w - float(penetration_along_diag_m) * u_out
    diff_in = p_in - nearest_sph_center_w
    lo = np.zeros(3, dtype=np.float64)
    hi = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        L = float(box_size_m[ax])
        if diff_in[ax] >= 0.0:
            lo[ax] = p_in[ax]
            hi[ax] = p_in[ax] + L
        else:
            hi[ax] = p_in[ax]
            lo[ax] = p_in[ax] - L
    return lo, hi


def build_exact_continuous_samples(
    sph_model: RobotSphereKinematicsModel,
    q_arr: np.ndarray,
    base_pose_w: tuple[float, float, float],
    gap_m: float,
    cfg: PregraspSafetyVerifierConfig,
) -> list[dict[str, Any]]:
    """严格复现 verify_pregrasp_trajectory 的连续细分与弧偏扫掠样本序列。"""
    n_wp = int(len(q_arr))
    wp_spheres = [sph_model.compute_world_spheres(q_arr[i], base_pose_w, gap_m)[0] for i in range(n_wp)]
    samples: list[dict[str, Any]] = [
        {
            "sample_idx": 0,
            "seg_idx": 0,
            "wp_from": 0,
            "wp_to": 0,
            "alpha": 0.0,
            "is_waypoint": True,
            "waypoint_idx": 0,
            "q_rad": q_arr[0],
            "spheres_w": wp_spheres[0],
            "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
        }
    ]
    for seg_i in range(n_wp - 1):
        qa, qb = q_arr[seg_i], q_arr[seg_i + 1]
        dq = float(np.max(np.abs(qb - qa)))
        raw_disp = float(np.max(np.linalg.norm(wp_spheres[seg_i + 1][:, :3] - wp_spheres[seg_i][:, :3], axis=1)))
        if cfg.enable_continuous_subdivision:
            n_sub = max(
                1,
                int(math.ceil(raw_disp / float(cfg.max_sphere_step_m))),
                int(math.ceil(dq / float(cfg.max_joint_step_rad))),
            )
        else:
            n_sub = 1
        prev_q = qa
        prev_sph = wp_spheres[seg_i]
        for sub_k in range(1, n_sub + 1):
            alpha = float(sub_k) / float(n_sub)
            is_wp_end = sub_k == n_sub
            q_cur = qb if is_wp_end else ((1.0 - alpha) * qa + alpha * qb)
            sph_cur = wp_spheres[seg_i + 1] if is_wp_end else sph_model.compute_world_spheres(q_cur, base_pose_w, gap_m)[0]
            if cfg.apply_swept_half_step_pad:
                q_mid = 0.5 * (prev_q + q_cur)
                sph_fk_mid = sph_model.compute_world_spheres(q_mid, base_pose_w, gap_m)[0]
                d_prev = np.linalg.norm(sph_fk_mid[:, :3] - prev_sph[:, :3], axis=1)
                d_cur = np.linalg.norm(sph_fk_mid[:, :3] - sph_cur[:, :3], axis=1)
                pad_vec = np.maximum(d_prev, d_cur)
                samples.append(
                    {
                        "sample_idx": len(samples),
                        "seg_idx": seg_i,
                        "wp_from": seg_i,
                        "wp_to": seg_i + 1,
                        "alpha": round(alpha - 0.5 / float(n_sub), 6),
                        "is_waypoint": False,
                        "waypoint_idx": None,
                        "q_rad": q_mid,
                        "spheres_w": sph_fk_mid,
                        "swept_pad_m": pad_vec,
                    }
                )
                if is_wp_end:
                    samples.append(
                        {
                            "sample_idx": len(samples),
                            "seg_idx": seg_i,
                            "wp_from": seg_i,
                            "wp_to": seg_i + 1,
                            "alpha": 1.0,
                            "is_waypoint": True,
                            "waypoint_idx": seg_i + 1,
                            "q_rad": q_cur,
                            "spheres_w": sph_cur,
                            "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
                        }
                    )
            else:
                samples.append(
                    {
                        "sample_idx": len(samples),
                        "seg_idx": seg_i,
                        "wp_from": seg_i,
                        "wp_to": seg_i + 1,
                        "alpha": round(alpha, 6),
                        "is_waypoint": is_wp_end,
                        "waypoint_idx": (seg_i + 1) if is_wp_end else None,
                        "q_rad": q_cur,
                        "spheres_w": sph_cur,
                        "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
                    }
                )
            prev_q = q_cur
            prev_sph = sph_cur
    return samples


def load_and_verify_frozen_inputs() -> dict[str, Any]:
    """核对 exp17 清单、地图版本哈希、起点、开度、目标代理与坐标系。"""
    exp17_manifest = verify_sha256_manifest(EXP17_ROOT / "manifest.sha256")
    z_traj = np.load(TRAJ_0038_B2_PATH, allow_pickle=True)
    traj_prov = json.loads(str(z_traj["provenance_json"]))
    q_traj_rad = np.asarray(z_traj["q_traj_rad"], dtype=np.float64)
    q_start_rad = np.asarray(z_traj["q_start_rad"], dtype=np.float64)
    base_pose_w = tuple(float(v) for v in np.asarray(z_traj["base_pose_w"], dtype=np.float64))
    pregrasp_opening_m = float(z_traj["pregrasp_opening_m"])

    esdf_grid = load_esdf_grid_npz(MAP_C06_B2_PATH)
    pred_input = json.loads(PRED_INPUT_C06_PATH.read_text(encoding="utf-8"))
    exp17_ver_report = json.loads(EXP17_VERIFY_REPORT_PATH.read_text(encoding="utf-8"))
    colliders_raw = json.loads(OFFLINE_USD_COLLIDERS_PATH.read_text(encoding="utf-8"))

    # 显式运行时检查（-O 安全，绝不使用 assert）
    actual_map_hash = esdf_grid.map_version_hash()
    expected_map_hash = str(traj_prov["esdf_map_version_hash"])
    if actual_map_hash != expected_map_hash:
        raise RuntimeError(f"Map version hash mismatch: actual={actual_map_hash} vs traj={expected_map_hash}")
    if esdf_grid.frame_id != "world" or esdf_grid.units != "m" or esdf_grid.axis_order != "xyz":
        raise RuntimeError(f"Unexpected ESDF contract: frame={esdf_grid.frame_id}, units={esdf_grid.units}")
    if q_traj_rad.shape != (61, 6):
        raise RuntimeError(f"Expected 61x6 trajectory, got {q_traj_rad.shape}")
    q_traj0_diff_rad = float(np.max(np.abs(q_traj_rad[0] - q_start_rad)))
    if q_traj0_diff_rad > 1e-6:
        raise RuntimeError(f"q_traj_rad[0] differs from q_start_rad by {q_traj0_diff_rad}")
    pred_q_start = np.asarray(pred_input["start_q_view_actual_check"]["q_rad"], dtype=np.float64)
    if float(np.max(np.abs(q_start_rad - pred_q_start))) > 1e-6:
        raise RuntimeError(f"q_start mismatch vs pred_input: {np.max(np.abs(q_start_rad - pred_q_start))}")
    pred_bp = tuple(float(v) for v in pred_input["start_base_pose_w"])
    if max(abs(a - b) for a, b in zip(base_pose_w, pred_bp)) > 1e-6:
        raise RuntimeError(f"base_pose_w mismatch: traj={base_pose_w} vs pred_input={pred_bp}")
    if abs(pregrasp_opening_m - 0.05745) > 1e-9:
        raise RuntimeError(f"Unexpected pregrasp_opening_m={pregrasp_opening_m}")
    proxy_sha = compute_target_proxy_sha256(pred_input["predicted_target_proxy"])
    if proxy_sha != str(traj_prov["predicted_target_proxy_sha256"]):
        raise RuntimeError(f"predicted_target_proxy sha mismatch: {proxy_sha} vs {traj_prov['predicted_target_proxy_sha256']}")
    if proxy_sha != str(pred_input["predicted_target_proxy_sha256"]):
        raise RuntimeError(f"predicted_target_proxy sha mismatch vs pred_input: {proxy_sha}")

    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()

    input_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        TRAJ_0038_B2_PATH,
        MAP_C06_B2_PATH,
        MAP_C06_B2_META_PATH,
        PRED_INPUT_C06_PATH,
        EXP17_VERIFY_REPORT_PATH,
        ROOT / "mobile_manipulator/planning/curobo/xarm6_model.py",
        ROOT / "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        ROOT / "mobile_manipulator/scene/usd_collision_validator.py",
        ROOT / "mobile_manipulator/scene/collision_geometry.py",
    ]
    input_manifest = {
        "schema": "exp19_geometry_precheck_input_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "git_branch": git_branch,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "exp17_manifest_check": exp17_manifest,
        "exp18_isolation_declared": {
            "reads_exp18_data": False,
            "imports_exp18_code": False,
        },
        "locked_sample_checks": {
            "candidate_id": str(traj_prov["candidate_id"]),
            "map_backend": str(esdf_grid.backend_name),
            "map_version_hash": actual_map_hash,
            "frame_id": str(esdf_grid.frame_id),
            "units": str(esdf_grid.units),
            "grid_shape_xyz": list(esdf_grid.shape_xyz),
            "grid_voxel_size_m": float(esdf_grid.voxel_size_m),
            "grid_center_w_m": [float(v) for v in esdf_grid.center_pose_wxyz[:3]],
            "grid_bounds_w_m": {
                "x": [round(float(esdf_grid.center_pose_wxyz[0] - 0.5 * esdf_grid.shape_xyz[0] * esdf_grid.voxel_size_m), 4),
                      round(float(esdf_grid.center_pose_wxyz[0] + 0.5 * esdf_grid.shape_xyz[0] * esdf_grid.voxel_size_m), 4)],
                "y": [round(float(esdf_grid.center_pose_wxyz[1] - 0.5 * esdf_grid.shape_xyz[1] * esdf_grid.voxel_size_m), 4),
                      round(float(esdf_grid.center_pose_wxyz[1] + 0.5 * esdf_grid.shape_xyz[1] * esdf_grid.voxel_size_m), 4)],
                "z": [round(float(esdf_grid.center_pose_wxyz[2] - 0.5 * esdf_grid.shape_xyz[2] * esdf_grid.voxel_size_m), 4),
                      round(float(esdf_grid.center_pose_wxyz[2] + 0.5 * esdf_grid.shape_xyz[2] * esdf_grid.voxel_size_m), 4)],
            },
            "n_waypoints": int(len(q_traj_rad)),
            "q_start_rad": [round(float(v), 7) for v in q_start_rad],
            "base_pose_w": [round(float(v), 6) for v in base_pose_w],
            "pregrasp_opening_m": pregrasp_opening_m,
            "pregrasp_opening_mm": round(pregrasp_opening_m * 1000.0, 3),
            "n_static_fixture_shapes": int(len(pred_input["static_fixture_shapes"])),
            "predicted_target_proxy_sha256": proxy_sha,
            "all_provenance_checks_passed": True,
        },
        "input_files": [
            {
                "path": str(p.relative_to(ROOT)),
                "sha256": sha256_file(p),
                "size_bytes": int(p.stat().st_size),
            }
            for p in input_files
        ],
    }

    return {
        "input_manifest": input_manifest,
        "q_traj_rad": q_traj_rad,
        "q_start_rad": q_start_rad,
        "base_pose_w": base_pose_w,
        "pregrasp_opening_m": pregrasp_opening_m,
        "traj_prov": traj_prov,
        "esdf_grid": esdf_grid,
        "pred_input": pred_input,
        "exp17_ver_report": exp17_ver_report,
        "colliders_raw": colliders_raw,
    }


def run_exp19a_collision_sphere_audit(ctx: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """exp19A: 全机器人碰撞球几何精度、底盘子形状差异与最小可重放漏碰反例审计。"""
    cfg = PregraspSafetyVerifierConfig()
    sph_model = get_cached_sphere_model(cfg.collision_sphere_buffer_m)
    raw_spheres_map, raw_fidelity_audit = build_xarm6_collision_spheres_from_usd_cache(
        finger_gap_m=ctx["pregrasp_opening_m"]
    )
    validator = UsdCollisionValidator.from_observed_scene(list(ctx["pred_input"]["static_fixture_shapes"]), [])
    colliders_raw = ctx["colliders_raw"]
    enabled_robot_shapes = [sh for sh in colliders_raw["robot_shapes"] if sh.get("enabled") and "local_min" in sh]

    # 1) 登记有效球总数、各部位半径缓冲与禁用持物槽位
    if sph_model.num_spheres != 170:
        raise RuntimeError(f"Expected 170 active verifier spheres, got {sph_model.num_spheres}")
    part_counts = {p: int(sum(1 for x in sph_model.sphere_parts if x == p)) for p in PART_NAMES}
    link_counts = {l: int(sum(1 for x in sph_model.sphere_link_names if x == l)) for l in LINK_ORDER}
    attached_disabled = int(len(raw_spheres_map.get("attached_object", [])))
    if attached_disabled != ATTACHED_OBJECT_MAX_SPHERES:
        raise RuntimeError(f"Unexpected attached_object slots: {attached_disabled}")

    # 验证各部位缓冲（非手指 +2.0 mm vs 手指 0.0 mm）
    sph_w0, _ = sph_model.compute_world_spheres(ctx["q_traj_rad"][0], ctx["base_pose_w"], ctx["pregrasp_opening_m"])
    buffer_by_link: dict[str, dict[str, Any]] = {}
    for lname in LINK_ORDER:
        idxs = [i for i, x in enumerate(sph_model.sphere_link_names) if x == lname]
        raw_r = np.array([float(s["radius"]) for s in raw_spheres_map[lname]], dtype=np.float64)
        eff_r = sph_w0[idxs, 3]
        diff_mm = (eff_r - raw_r) * 1000.0
        buffer_by_link[lname] = {
            "n_spheres": len(idxs),
            "raw_inscribed_radius_min_mm": round(float(np.min(raw_r)) * 1000.0, 4),
            "raw_inscribed_radius_max_mm": round(float(np.max(raw_r)) * 1000.0, 4),
            "verifier_radius_min_mm": round(float(np.min(eff_r)) * 1000.0, 4),
            "verifier_radius_max_mm": round(float(np.max(eff_r)) * 1000.0, 4),
            "applied_verifier_buffer_min_mm": round(float(np.min(diff_mm)), 4),
            "applied_verifier_buffer_max_mm": round(float(np.max(diff_mm)), 4),
        }

    # 核对底盘 6 个启用子形状的精确球索引切片（严格按 build_xarm6_collision_spheres_from_usd_cache 顺序）
    base_subshapes_meta: list[dict[str, Any]] = []
    base_cursor = 0
    for sh in enabled_robot_shapes:
        if sh["body"] != "base_footprint":
            continue
        p = str(sh["path"])
        lo = np.asarray(sh["local_min"], dtype=np.float64)
        hi = np.asarray(sh["local_max"], dtype=np.float64)
        dims = hi - lo
        if p.endswith("/box"):
            gxyz = (4, 3, 1)
            approx_note = "USD 原生 Cube 刚体；参考 OBB 与物理盒零保守偏差，未覆盖区全为球模型近似误差"
        elif p.endswith("/cylinder"):
            gxyz = (2, 1, 2)
            approx_note = (
                "USD 原生 Cylinder（轮子，轴沿 Y）；USD 缓存按外接 32 边形导出 local_min/local_max 盒，"
                "四个 XZ 盒角在真实圆柱外部属盒近似保守区，但同时球体在 45° 方向溢出圆柱且 0°/90° 轮缘仍有大面积未覆盖"
            )
        else:
            gxyz = (3, 1, 2)
            approx_note = (
                "USD Xform 合并网格（mid360/mesh + link_base/mesh，convexHull）；"
                "参考 OBB 将两个分离零件包成单个长方体，存在明显盒保守性"
            )
        cnt = int(gxyz[0] * gxyz[1] * gxyz[2])
        sub_idxs = list(range(base_cursor, base_cursor + cnt))
        base_cursor += cnt
        raw_r = float(raw_spheres_map["base_footprint"][sub_idxs[0]]["radius"])
        eff_r = float(sph_w0[sub_idxs[0], 3])
        base_subshapes_meta.append(
            {
                "path": p,
                "usd_type": sh["type"],
                "approximation": sh["approximation"],
                "merged_meshes": list(sh["merged_meshes"]),
                "group": sh["group"],
                "grid_xyz": list(gxyz),
                "sphere_indices": sub_idxs,
                "n_spheres": cnt,
                "obb_size_mm": [round(float(v) * 1000.0, 3) for v in dims],
                "raw_inscribed_radius_mm": round(raw_r * 1000.0, 4),
                "verifier_effective_radius_mm": round(eff_r * 1000.0, 4),
                "geometry_approximation_note": approx_note,
            }
        )
    if base_cursor != link_counts["base_footprint"]:
        raise RuntimeError(f"Base subshape sphere count mismatch: {base_cursor} vs {link_counts['base_footprint']}")

    # 2) 在 0038 的首/中/末三个航点（0, 30, 60）× 三个合法开度（57.45, 2.0, 88.0 mm）核对变换与确定性覆盖
    waypoints = [0, 30, 60]
    openings_m = [
        ("archived_pregrasp_57.45mm", ctx["pregrasp_opening_m"]),
        ("min_legal_2.00mm", float(PARALLEL_FINGER_MIN_GAP_M)),
        ("max_legal_88.00mm", float(PARALLEL_FINGER_MAX_GAP_M)),
    ]

    fk_alignment_checks: list[dict[str, Any]] = []
    wp_gap_matrix: dict[str, Any] = {}
    primary_shape_details: list[dict[str, Any]] = []
    wheel_cylinder_audits: list[dict[str, Any]] = []

    for wp in waypoints:
        q = ctx["q_traj_rad"][wp]
        for gap_label, gap_m in openings_m:
            sph_w, T_w_l6_sph = sph_model.compute_world_spheres(q, ctx["base_pose_w"], gap_m)
            poses = validator._robot_body_poses(ctx["base_pose_w"], q, finger_gap_m=gap_m)
            T_w_l6_val = poses["xarm_link6"]
            pos_diff_mm = float(np.linalg.norm(T_w_l6_sph[:3, 3] - T_w_l6_val[:3, 3])) * 1000.0
            rot_diff_fro = float(np.linalg.norm(T_w_l6_sph[:3, :3] - T_w_l6_val[:3, :3]))
            # 额外核对左/右指球中心均值与 UsdCollisionValidator 盒中心一致性
            lf_idxs = [i for i, l in enumerate(sph_model.sphere_link_names) if l == "xarm_left_finger"]
            rf_idxs = [i for i, l in enumerate(sph_model.sphere_link_names) if l == "xarm_right_finger"]
            lf_box_c = poses["xarm_left_finger"][:3, 3]
            rf_box_c = poses["xarm_right_finger"][:3, 3]
            lf_sph_mean_diff_mm = float(np.linalg.norm(np.mean(sph_w[lf_idxs, :3], axis=0) - lf_box_c)) * 1000.0
            rf_sph_mean_diff_mm = float(np.linalg.norm(np.mean(sph_w[rf_idxs, :3], axis=0) - rf_box_c)) * 1000.0
            fk_alignment_checks.append(
                {
                    "waypoint_idx": wp,
                    "gap_label": gap_label,
                    "gap_mm": round(gap_m * 1000.0, 3),
                    "link6_pos_diff_mm": round(pos_diff_mm, 8),
                    "link6_rot_fro_diff": round(rot_diff_fro, 10),
                    "left_finger_center_diff_mm": round(lf_sph_mean_diff_mm, 6),
                    "right_finger_center_diff_mm": round(rf_sph_mean_diff_mm, 6),
                }
            )
            if pos_diff_mm > 1e-6 or rot_diff_fro > 1e-9 or lf_sph_mean_diff_mm > 1e-3 or rf_sph_mean_diff_mm > 1e-3:
                raise RuntimeError(f"FK alignment failed at wp={wp}, gap={gap_label}")

            # 完整确定性审计：主配置 (wp=0, 57.45mm) 做全部 14 个子形状详细审计；
            # 其余 8 个 (wp, gap) 组合同样执行全部 14 个子形状确定性角点/棱/面审计以验证刚体不变性与邻连杆耦合变化！
            key = f"wp{wp}__{gap_label}"
            per_shape_rows: list[dict[str, Any]] = []
            base_idx_map = {m["path"]: m["sphere_indices"] for m in base_subshapes_meta}
            for sh in enabled_robot_shapes:
                body = str(sh["body"])
                path = str(sh["path"])
                obb = world_box(sh, poses)
                same_link_idxs = [i for i, l in enumerate(sph_model.sphere_link_names) if l == body]
                same_link_audit = deterministic_obb_surface_audit(obb, sph_w[same_link_idxs])
                all_170_audit = deterministic_obb_surface_audit(obb, sph_w)

                row: dict[str, Any] = {
                    "path": path,
                    "body": body,
                    "group": str(sh["group"]),
                    "usd_type": str(sh["type"]),
                    "approximation": sh["approximation"],
                    "obb_size_mm": [round(float(v) * 2000.0, 3) for v in obb[2]],
                    "same_link_spheres": same_link_audit,
                    "all_170_spheres": all_170_audit,
                    "neighbor_link_reduction_at_max_mm": round(
                        same_link_audit["overall_discrete_max_gap_mm"] - all_170_audit["overall_discrete_max_gap_mm"],
                        4,
                    ),
                }
                if body == "base_footprint":
                    own_sub_idxs = base_idx_map[path]
                    row["same_subshape_spheres"] = deterministic_obb_surface_audit(obb, sph_w[own_sub_idxs])
                    if wp == 0 and gap_label == "archived_pregrasp_57.45mm" and path.endswith("/cylinder"):
                        cyl_aud = deterministic_wheel_cylinder_surface_audit(
                            sh, poses["base_footprint"], sph_w[own_sub_idxs], sph_w
                        )
                        cyl_aud["path"] = path
                        wheel_cylinder_audits.append(cyl_aud)
                per_shape_rows.append(row)

            # 汇总表摘要（按部位/连杆）
            wp_gap_matrix[key] = {
                "waypoint_idx": wp,
                "gap_label": gap_label,
                "gap_mm": round(gap_m * 1000.0, 3),
                "by_shape_summary": [
                    {
                        "path": r["path"],
                        "body": r["body"],
                        "same_link_max_mm": r["same_link_spheres"]["overall_discrete_max_gap_mm"],
                        "same_link_ub_mm": r["same_link_spheres"]["strict_continuous_upper_bound_mm"],
                        "same_link_face_uncov": r["same_link_spheres"]["face_uncovered_fraction"],
                        "all_170_max_mm": r["all_170_spheres"]["overall_discrete_max_gap_mm"],
                        "all_170_ub_mm": r["all_170_spheres"]["strict_continuous_upper_bound_mm"],
                        "all_170_face_uncov": r["all_170_spheres"]["face_uncovered_fraction"],
                        "all_170_corner_max_mm": r["all_170_spheres"]["corner_max_gap_mm"],
                    }
                    for r in per_shape_rows
                ],
            }
            if wp == 0 and gap_label == "archived_pregrasp_57.45mm":
                primary_shape_details = per_shape_rows

    # 3) 独立复算 Codex 先验探针（wp=0, 57.45 mm, 默认配置, 170 球）
    primary_by_body = {r["body"]: r for r in primary_shape_details if r["body"] != "base_footprint"}
    lf_gap_all = primary_by_body["xarm_left_finger"]["all_170_spheres"]["corner_max_gap_mm"]
    rf_gap_all = primary_by_body["xarm_right_finger"]["all_170_spheres"]["corner_max_gap_mm"]
    lf_gap_same = primary_by_body["xarm_left_finger"]["same_link_spheres"]["corner_max_gap_mm"]
    rf_gap_same = primary_by_body["xarm_right_finger"]["same_link_spheres"]["corner_max_gap_mm"]
    wrist_gap_all = primary_by_body["xarm_link6"]["all_170_spheres"]["corner_max_gap_mm"]
    wrist_gap_same = primary_by_body["xarm_link6"]["same_link_spheres"]["corner_max_gap_mm"]

    # 精确解析公式核验（说明坐标/缓存/精度来源）
    r_f_analytic = 0.5 * (0.03192934 / 2.0)  # 7.982335 mm
    r_f_float32 = float(compute_parallel_finger_spheres_in_link6(ctx["pregrasp_opening_m"])[0][0, 3])
    finger_exact_formula_mm = (math.sqrt(3.0) - 1.0) * r_f_analytic * 1000.0
    l6_sh = next(sh for sh in enabled_robot_shapes if sh["body"] == "xarm_link6")
    l6_size = np.asarray(l6_sh["local_max"]) - np.asarray(l6_sh["local_min"])
    r_l6_inscribed = 0.5 * min(l6_size[0] / 3.0, l6_size[1] / 3.0, l6_size[2] / 4.0)
    wrist_exact_formula_mm = (math.sqrt(3.0) * r_l6_inscribed - (r_l6_inscribed + cfg.collision_sphere_buffer_m)) * 1000.0

    # 检查 cuRobo 配置字典中的默认全局 collision_sphere_buffer（纯只读反射，绝不写入 generated/curobo_models！）
    import inspect
    curobo_global_buffer_m = float(
        inspect.signature(build_curobo_robot_config_dict).parameters["collision_sphere_buffer"].default
    )

    codex_probe_repro = {
        "reference_probe": CODEX_PROBE_REF,
        "reproduced_wp0_57p45mm": {
            "active_spheres": sph_model.num_spheres,
            "left_finger_corner_gap_all_170_mm": lf_gap_all,
            "right_finger_corner_gap_all_170_mm": rf_gap_all,
            "left_finger_corner_gap_same_link_mm": lf_gap_same,
            "right_finger_corner_gap_same_link_mm": rf_gap_same,
            "wrist_link6_corner_gap_all_170_mm": wrist_gap_all,
            "wrist_link6_corner_gap_same_link_mm": wrist_gap_same,
            "diff_left_finger_vs_codex_mm": round(lf_gap_all - CODEX_PROBE_REF["codex_finger_gap_mm"], 4),
            "diff_right_finger_vs_codex_mm": round(rf_gap_all - CODEX_PROBE_REF["codex_finger_gap_mm"], 4),
            "diff_wrist_vs_codex_mm": round(wrist_gap_all - CODEX_PROBE_REF["codex_wrist_gap_mm"], 4),
            "analytic_formula_finger_mm": round(finger_exact_formula_mm, 4),
            "analytic_formula_wrist_with_2mm_buf_mm": round(wrist_exact_formula_mm, 4),
            "finger_sphere_radius_float32_mm": round(r_f_float32 * 1000.0, 6),
            "wrist_inscribed_radius_mm": round(r_l6_inscribed * 1000.0, 6),
            "wrist_verifier_radius_with_2mm_buf_mm": round((r_l6_inscribed + cfg.collision_sphere_buffer_m) * 1000.0, 6),
            "curobo_config_global_buffer_mm": round(curobo_global_buffer_m * 1000.0, 3),
            "explanation_of_sources": (
                "独立复算与 Codex 先验探针在 0.01 mm 内一致（左右指 5.8435 mm vs 5.84 mm，腕部 9.9102 mm vs 9.91 mm）。"
                "原因：RobotSphereKinematicsModel 对非手指连杆加 +2.0 mm 缓冲（xarm_link6 内接球半径 16.2684 mm -> 18.2684 mm，"
                "角点距最近球心 sqrt(3)*16.2684 = 28.1777 mm -> 外露 9.9093 mm；浮点舍入 round(r,6) 导致微差 < 0.001 mm），"
                "而平行双指在 pregrasp_safety_verifier.py:223-229 直接采用 compute_parallel_finger_spheres_in_link6 的 float32 原始半径 "
                "7.982 mm（0.0 mm 缓冲，外露 (sqrt(3)-1)*7.982 = 5.8435 mm）。此外注意 build_curobo_robot_config_dict 设置了全局 "
                "collision_sphere_buffer=2.0 mm，与纯 CPU 核验器对手指采用 0.0 mm 缓冲存在配置差异。"
            ),
        },
    }

    # 4) 构造最小可重放反例 + 明确相交对照 + 明确分离对照（全部基于 wp=0, gap=57.45 mm）
    q0 = ctx["q_traj_rad"][0]
    bp = ctx["base_pose_w"]
    gap_m = ctx["pregrasp_opening_m"]
    poses0 = validator._robot_body_poses(bp, q0, finger_gap_m=gap_m)
    sph0, _ = sph_model.compute_world_spheres(q0, bp, gap_m)

    # 预先定位各目标连杆在 wp=0 下的最暴露角点及最近球心
    def _find_worst_corner(body_name: str, shape_path_suffix: str | None = None):
        sh = next(
            s
            for s in enabled_robot_shapes
            if s["body"] == body_name and (shape_path_suffix is None or str(s["path"]).endswith(shape_path_suffix))
        )
        obb = world_box(sh, poses0)
        c_obb, R_obb, h_obb = obb
        corners_loc = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)), dtype=np.float64) * h_obb[None, :]
        corners_w = corners_loc @ R_obb.T + c_obb[None, :]
        d_all = min_dist_points_to_spheres(corners_w, sph0)
        wi = int(np.argmax(d_all))
        cw = corners_w[wi]
        dists_to_sph = np.linalg.norm(sph0[:, :3] - cw[None, :], axis=1) - sph0[:, 3]
        si = int(np.argmin(dists_to_sph))
        return sh, obb, cw, sph0[si, :3].copy(), float(sph0[si, 3]), si, float(d_all[wi])

    lf_sh, lf_obb, lf_cw, lf_sc, lf_sr, lf_si, lf_cgap = _find_worst_corner("xarm_left_finger")
    l6_sh, l6_obb, l6_cw, l6_sc, l6_sr, l6_si, l6_cgap = _find_worst_corner("xarm_link6")
    base_sh, base_obb, base_cw, base_sc, base_sr, base_si, base_cgap = _find_worst_corner("base_footprint", "/box")

    # 构造 5 个确定性解析案例，并用完整 verify_pregrasp_trajectory 分别测试 ESDF-only 动态障碍 vs Static-Fixture OBB
    q_static_2wp = np.vstack([q0, q0])

    def _eval_19a_case(
        case_id: str,
        role: str,
        target_body: str,
        target_shape: Mapping[str, Any],
        target_obb: tuple[np.ndarray, np.ndarray, np.ndarray],
        lo_w: np.ndarray,
        hi_w: np.ndarray,
        esdf_center_w: Sequence[float],
        note: str,
        esdf_shape_xyz: tuple[int, int, int] = (80, 80, 60),
        esdf_voxel_size_m: float = 0.01,
    ) -> dict[str, Any]:
        obs_shape = make_world_aabb_shape(f"/World/Scene/Exp19A/{case_id}/geometry/mesh", lo_w, hi_w)
        obs_obb = world_box(obs_shape, {})
        vol_m3 = exact_obb_intersection_volume_m3(target_obb, obs_obb)
        sat_sep_m = float(_fast_box_separation(target_obb, obs_obb))
        sat_sep_ref_m = float(box_separation(target_obb, obs_obb))
        min_sph_clr_m, closest_sph_i = min_spheres_to_obb_clearance_m(sph0, obs_obb)

        # 用精确解析 ESDF（单障碍物，全观测，零未知）核验完整核验器两种通道：
        # 通道 1: 障碍仅存在于 ESDF（代表 RGB-D 感知到的动态邻物/薄片，未入 static_fixture_shapes）
        # 通道 2: 同一障碍作为 static_fixture_shapes 传入（走 UsdCollisionValidator 15 轴 OBB SAT）
        syn_esdf = build_synthetic_esdf_grid(
            center_w=esdf_center_w,
            shape_xyz=esdf_shape_xyz,
            voxel_size_m=esdf_voxel_size_m,
            obstacle_aabbs_w=[(lo_w, hi_w)],
            name=f"exp19a_{case_id}_esdf",
        )
        # 为观察任务区裁决，同时给 static_fixture_only_declared（避免非本案例相关后臂图外掩盖 ESDF 球模型裁决）
        # 以及默认 require_sensor_evidence 两种策略的完整输出！
        ver_cfg_req = PregraspSafetyVerifierConfig(
            outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            require_target_proxy=False,
        )
        ver_cfg_decl = PregraspSafetyVerifierConfig(
            outside_grid_policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            require_target_proxy=False,
        )
        res_esdf_only_req = verify_pregrasp_trajectory(
            q_traj_rad=q_static_2wp,
            base_pose_w=bp,
            pregrasp_opening_m=gap_m,
            esdf_grid=syn_esdf,
            static_fixture_shapes=[],
            predicted_target_proxy=None,
            config=ver_cfg_req,
        )
        res_esdf_only_decl = verify_pregrasp_trajectory(
            q_traj_rad=q_static_2wp,
            base_pose_w=bp,
            pregrasp_opening_m=gap_m,
            esdf_grid=syn_esdf,
            static_fixture_shapes=[],
            predicted_target_proxy=None,
            config=ver_cfg_decl,
        )
        res_static_decl = verify_pregrasp_trajectory(
            q_traj_rad=q_static_2wp,
            base_pose_w=bp,
            pregrasp_opening_m=gap_m,
            esdf_grid=syn_esdf,
            static_fixture_shapes=[obs_shape],
            predicted_target_proxy=None,
            config=ver_cfg_decl,
        )
        return {
            "case_id": case_id,
            "role": role,
            "target_body": target_body,
            "target_shape_path": str(target_shape["path"]),
            "target_usd_type": str(target_shape["type"]),
            "target_approximation": target_shape["approximation"],
            "reference_box_conservatism_note": (
                "exact_cube_zero_box_conservatism"
                if str(target_shape["type"]) == "Cube"
                else "convexHull_mesh_obb_may_contain_empty_corner_air"
            ),
            "robot_config": {
                "waypoint_idx": 0,
                "q_rad": [round(float(v), 7) for v in q0],
                "base_pose_w": [round(float(v), 6) for v in bp],
                "finger_gap_mm": round(gap_m * 1000.0, 3),
            },
            "obstacle_world_aabb": {
                "local_min_m": [round(float(v), 6) for v in lo_w],
                "local_max_m": [round(float(v), 6) for v in hi_w],
                "size_mm": [round(float(v) * 1000.0, 3) for v in (hi_w - lo_w)],
                "center_m": [round(float(v), 6) for v in (0.5 * (lo_w + hi_w))],
            },
            "geometry_metrics": {
                "exact_obb_overlap_volume_mm3": round(vol_m3 * 1e9, 4),
                "obb_sat_separation_mm": round(sat_sep_m * 1000.0, 4),
                "obb_sat_separation_cross_check_mm": round(sat_sep_ref_m * 1000.0, 4),
                "all_170_spheres_min_clearance_mm": round(min_sph_clr_m * 1000.0, 4),
                "closest_sphere_idx": closest_sph_i,
                "closest_sphere_link": sph_model.sphere_link_names[closest_sph_i],
                "closest_sphere_radius_mm": round(float(sph0[closest_sph_i, 3]) * 1000.0, 4),
            },
            "full_verifier_verdicts": {
                "esdf_only_dynamic_obstacle__require_sensor": {
                    "overall_status": res_esdf_only_req["overall_status"],
                    "allow_offline_pregrasp_pass": res_esdf_only_req["allow_offline_pregrasp_pass"],
                    "esdf_confirmed_collision_spheres": res_esdf_only_req["conflicts_summary"]["esdf_confirmed_collision_spheres"],
                    "evidence_subcategories": res_esdf_only_req["evidence_subcategories"],
                },
                "esdf_only_dynamic_obstacle__static_declared": {
                    "overall_status": res_esdf_only_decl["overall_status"],
                    "allow_offline_pregrasp_pass": res_esdf_only_decl["allow_offline_pregrasp_pass"],
                    "esdf_confirmed_collision_spheres": res_esdf_only_decl["conflicts_summary"]["esdf_confirmed_collision_spheres"],
                    "evidence_subcategories": res_esdf_only_decl["evidence_subcategories"],
                },
                "same_obstacle_as_static_fixture__static_declared": {
                    "overall_status": res_static_decl["overall_status"],
                    "allow_offline_pregrasp_pass": res_static_decl["allow_offline_pregrasp_pass"],
                    "static_fixture_violations": res_static_decl["conflicts_summary"]["static_fixture_violations"],
                    "min_static_clearance_mm": res_static_decl["clearances_and_margins"]["min_static_fixture_clearance_mm"],
                    "esdf_confirmed_collision_spheres": res_static_decl["conflicts_summary"]["esdf_confirmed_collision_spheres"],
                    "conflict_categories": res_static_decl["conflict_categories"],
                },
            },
            "note": note,
        }

    # 案例 1: 左夹指暴露角点薄片/小邻物反例（沿体对角线向内侵入 2.8 mm，尺寸 4×22×22 mm 薄片）
    lo_f_miss, hi_f_miss = construct_corner_world_aabb(lf_cw, lf_sc, 0.0028, (0.022, 0.004, 0.022))
    # 案例 2: 腕部 xarm_link6 暴露角点小邻物反例（沿体对角线向内侵入 5.0 mm，尺寸 22×22×22 mm）
    lo_w_miss, hi_w_miss = construct_corner_world_aabb(l6_cw, l6_sc, 0.0050, (0.022, 0.022, 0.022))
    # 案例 3: 底盘原生 Cube (mesh_0/box) 暴露角点反例（零盒保守性！沿体对角线向内侵入 10.0 mm，尺寸 40×40×40 mm，避开相邻轮子球）
    lo_b_miss, hi_b_miss = construct_corner_world_aabb(base_cw, base_sc, 0.0100, (0.040, 0.040, 0.040))
    # 案例 4: 明确相交对照（左夹指同方向进一步深入至侵入球体内部：沿对角线侵入 10.0 mm -> 穿透球体 > 4 mm）
    lo_f_hit, hi_f_hit = construct_corner_world_aabb(lf_cw, lf_sc, 0.0100, (0.022, 0.022, 0.022))
    # 案例 5: 明确分离对照（左夹指角点向外推离 20.0 mm -> 盒与球均大净空）
    lo_f_sep, hi_f_sep = construct_corner_world_aabb(lf_cw, lf_sc, -0.0200, (0.022, 0.022, 0.022))

    c06_grid_center = ctx["esdf_grid"].center_pose_wxyz[:3]
    full_robot_grid_center = (0.55, 0.0, 0.45)

    counterexamples = [
        _eval_19a_case(
            "finger_corner_thin_plate_miss",
            "miss_collision_counterexample",
            "xarm_left_finger",
            lf_sh,
            lf_obb,
            lo_f_miss,
            hi_f_miss,
            c06_grid_center,
            "薄片(22x4x22 mm)侵入左夹指参考 OBB 外角，参考 OBB 有正体积交叠且 15 轴 SAT < 0，但全机器人 170 球仍有正净空；"
            "仅入 ESDF 时完整核验器(static_declared)放行 LIMITED_OFFLINE_PASS，入 static_fixture 时 OBB 拦截为 CONFIRMED_CONFLICT。"
            "需注意 parallel_shape 为 convexHull 网格，盒角处是否真实打到物理指尖仍受参考盒保守性影响。",
        ),
        _eval_19a_case(
            "wrist_corner_neighbor_miss",
            "miss_collision_counterexample",
            "xarm_link6",
            l6_sh,
            l6_obb,
            lo_w_miss,
            hi_w_miss,
            c06_grid_center,
            "小型邻物(22x22x22 mm)侵入腕部 link6 参考 OBB 外角，正体积交叠且 SAT < 0，但含 +2 mm 缓冲的 170 球仍有正净空；"
            "仅入 ESDF 时球模型漏检，入 static_fixture 时 OBB 拦截。需注意 link6 合并了法兰/D435 支架/掌基网格，外角含显著参考盒保守性。",
        ),
        _eval_19a_case(
            "base_exact_cube_corner_miss",
            "miss_collision_counterexample_exact_cube",
            "base_footprint",
            base_sh,
            base_obb,
            lo_b_miss,
            hi_b_miss,
            full_robot_grid_center,
            "障碍侵入底盘原生 Cube (mesh_0/box) 外角，零参考盒保守性（OBB 即真实物理长方体），正体积交叠 > 1500 mm^3 且 SAT < -5 mm，"
            "但 170 球全部保持正净空；在覆盖全机器人的解析 ESDF 下，即使将同一障碍作为 static_fixture 传入，因静态循环跳过 group='base'，"
            "ESDF 与静态 OBB 两条分支均漏检并返回 LIMITED_OFFLINE_PASS！",
            esdf_shape_xyz=(80, 60, 60),
            esdf_voxel_size_m=0.02,
        ),
        _eval_19a_case(
            "finger_clearly_intersecting_control",
            "positive_control_clearly_intersecting",
            "xarm_left_finger",
            lf_sh,
            lf_obb,
            lo_f_hit,
            hi_f_hit,
            c06_grid_center,
            "明确相交对照：障碍深入左夹指，参考 OBB 与球体均显著穿透，ESDF-only 与 static_fixture 两条通路均裁决 CONFIRMED_CONFLICT。",
        ),
        _eval_19a_case(
            "finger_clearly_separated_control",
            "negative_control_clearly_separated",
            "xarm_left_finger",
            lf_sh,
            lf_obb,
            lo_f_sep,
            hi_f_sep,
            c06_grid_center,
            "明确分离对照：障碍在左夹指外 20 mm 处，参考 OBB 交叠体积为 0，170 球与静态 OBB 均大净空，ESDF 碰撞数为 0。",
        ),
    ]

    # 运行时硬自检（-O 安全）
    c_f_miss = counterexamples[0]
    if not (
        c_f_miss["geometry_metrics"]["exact_obb_overlap_volume_mm3"] > 0.0
        and c_f_miss["geometry_metrics"]["obb_sat_separation_mm"] < 0.0
        and c_f_miss["geometry_metrics"]["all_170_spheres_min_clearance_mm"] > 0.0
    ):
        raise RuntimeError(f"Finger miss counterexample invariants failed: {c_f_miss['geometry_metrics']}")

    c_w_miss = counterexamples[1]
    if not (
        c_w_miss["geometry_metrics"]["exact_obb_overlap_volume_mm3"] > 0.0
        and c_w_miss["geometry_metrics"]["obb_sat_separation_mm"] < 0.0
        and c_w_miss["geometry_metrics"]["all_170_spheres_min_clearance_mm"] > 0.0
    ):
        raise RuntimeError(f"Wrist miss counterexample invariants failed: {c_w_miss['geometry_metrics']}")

    c_b_miss = counterexamples[2]
    if not (
        c_b_miss["geometry_metrics"]["exact_obb_overlap_volume_mm3"] > 0.0
        and c_b_miss["geometry_metrics"]["obb_sat_separation_mm"] < 0.0
        and c_b_miss["geometry_metrics"]["all_170_spheres_min_clearance_mm"] > 0.0
    ):
        raise RuntimeError(f"Base exact cube miss counterexample invariants failed: {c_b_miss['geometry_metrics']}")

    c_f_hit = counterexamples[3]
    if not (
        c_f_hit["geometry_metrics"]["exact_obb_overlap_volume_mm3"] > 0.0
        and c_f_hit["geometry_metrics"]["all_170_spheres_min_clearance_mm"] < 0.0
        and c_f_hit["full_verifier_verdicts"]["esdf_only_dynamic_obstacle__static_declared"]["overall_status"] == "CONFIRMED_CONFLICT"
    ):
        raise RuntimeError(f"Intersecting control failed: {c_f_hit}")

    c_f_sep = counterexamples[4]
    if not (
        c_f_sep["geometry_metrics"]["exact_obb_overlap_volume_mm3"] == 0.0
        and c_f_sep["geometry_metrics"]["obb_sat_separation_mm"] > 10.0
        and c_f_sep["geometry_metrics"]["all_170_spheres_min_clearance_mm"] > 10.0
    ):
        raise RuntimeError(f"Separated control failed: {c_f_sep}")

    report_19a = {
        "schema": "exp19a_collision_sphere_fidelity_v1",
        "eligible_for_physical_submission": False,
        "sphere_model_inventory": {
            "total_active_robot_spheres": sph_model.num_spheres,
            "excluded_disabled_attached_object_slots": attached_disabled,
            "part_sphere_counts": part_counts,
            "link_sphere_counts": link_counts,
            "verifier_default_collision_sphere_buffer_mm": round(cfg.collision_sphere_buffer_m * 1000.0, 3),
            "buffer_by_link": buffer_by_link,
            "base_footprint_enabled_subshapes": base_subshapes_meta,
            "raw_xarm6_model_random_audit_reference": raw_fidelity_audit,
        },
        "fk_alignment_checks_3wp_x_3gap": fk_alignment_checks,
        "codex_prior_probe_reproduction": codex_probe_repro,
        "primary_wp0_57p45mm_per_shape_audit": primary_shape_details,
        "base_wheel_true_cylinder_vs_obb_audit": wheel_cylinder_audits,
        "waypoint_opening_matrix_summary": wp_gap_matrix,
    }
    ce_19a = {
        "schema": "exp19a_miss_collision_counterexamples_v1",
        "eligible_for_physical_submission": False,
        "counterexamples_and_controls": counterexamples,
    }
    return report_19a, ce_19a


def run_exp19b_outside_grid_audit(ctx: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """exp19B: 局部地图外机械臂及底盘安全证据审计、双策略核查与最小解析对照。"""
    q_traj = ctx["q_traj_rad"]
    bp = ctx["base_pose_w"]
    gap_m = ctx["pregrasp_opening_m"]
    esdf_grid: UniformESDFGrid = ctx["esdf_grid"]
    pred_input = ctx["pred_input"]
    static_shapes = list(pred_input["static_fixture_shapes"])
    target_proxy = pred_input["predicted_target_proxy"]
    bound_rec = pred_input["per_frame_report"]["bound_record"]

    cfg_req = PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR)
    cfg_decl = PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED)

    # 1) 双策略直接运行完整 verify_pregrasp_trajectory
    ver_req = verify_pregrasp_trajectory(
        q_traj_rad=q_traj,
        base_pose_w=bp,
        pregrasp_opening_m=gap_m,
        esdf_grid=esdf_grid,
        static_fixture_shapes=static_shapes,
        predicted_target_proxy=target_proxy,
        q_start_expected_rad=ctx["q_start_rad"],
        joint_names=ARM_CONTROL_CFG.joint_names,
        bound_perception_record=bound_rec,
        expected_map_version_hash=esdf_grid.map_version_hash(),
        config=cfg_req,
    )
    ver_decl = verify_pregrasp_trajectory(
        q_traj_rad=q_traj,
        base_pose_w=bp,
        pregrasp_opening_m=gap_m,
        esdf_grid=esdf_grid,
        static_fixture_shapes=static_shapes,
        predicted_target_proxy=target_proxy,
        q_start_expected_rad=ctx["q_start_rad"],
        joint_names=ARM_CONTROL_CFG.joint_names,
        bound_perception_record=bound_rec,
        expected_map_version_hash=esdf_grid.map_version_hash(),
        config=cfg_decl,
    )

    # 2) 按连杆与部位拆解全部连续细分样本（严格区分球心在图外 / 球心在图内但原始球越界 / 仅扫掠膨胀越界 / 图内未知 / 不一致）
    sph_model = get_cached_sphere_model(cfg_req.collision_sphere_buffer_m)
    cred_audit = audit_esdf_local_credibility(esdf_grid)
    samples = build_exact_continuous_samples(sph_model, q_traj, bp, gap_m, cfg_req)
    n_samples = len(samples)
    if n_samples != int(ver_req["trajectory_and_sampling"]["n_continuous_samples_checked"]):
        raise RuntimeError(
            f"Continuous sample count mismatch: {n_samples} vs {ver_req['trajectory_and_sampling']['n_continuous_samples_checked']}"
        )

    center_w = np.asarray(esdf_grid.center_pose_wxyz[:3], dtype=np.float64)
    half_span = 0.5 * np.asarray(esdf_grid.shape_xyz, dtype=np.float64) * float(esdf_grid.voxel_size_m)
    axis_names = ("x", "y", "z")

    link_indices = {
        lname: np.array([i for i, x in enumerate(sph_model.sphere_link_names) if x == lname], dtype=np.int32)
        for lname in LINK_ORDER
    }
    part_indices = {
        pname: np.array([i for i, x in enumerate(sph_model.sphere_parts) if x == pname], dtype=np.int32)
        for pname in PART_NAMES
    }

    def _init_bucket(idxs: np.ndarray) -> dict[str, Any]:
        return {
            "n_spheres": int(len(idxs)),
            "n_checks_total": 0,
            "center_out_of_bounds": 0,
            "center_in_bounds_raw_sphere_overhang_oob": 0,
            "swept_pad_only_overhang_oob": 0,
            "vol_out_of_bounds_total": 0,
            "vol_unknown_in_bounds": 0,
            "vol_map_inconsistent": 0,
            "vol_direct_overlap": 0,
            "vol_swept_envelope_risk": 0,
            "vol_known_free": 0,
            # 重叠计数（不合并图外与图内未知！）
            "overlap_oob_and_unknown_in_bounds": 0,
            "overlap_oob_and_inconsistent": 0,
            "overlap_unknown_and_inconsistent": 0,
            "oob_only_without_in_bounds_gap": 0,
            # 独立球集合
            "_u_oob": set(),
            "_u_center_oob": set(),
            "_u_raw_overhang": set(),
            "_u_swept_only": set(),
            "_u_unknown": set(),
            "_u_inconsistent": set(),
            # 首个受影响位置与最大越界距离
            "first_oob": None,
            "first_center_oob": None,
            "first_raw_overhang_oob": None,
            "first_swept_only_oob": None,
            "first_unknown_in_bounds": None,
            "max_center_oob_dist_mm": 0.0,
            "max_raw_overhang_mm": 0.0,
            "max_swept_overhang_mm": 0.0,
            "max_overhang_event": None,
        }

    by_link = {lname: _init_bucket(link_indices[lname]) for lname in LINK_ORDER}
    by_part = {pname: _init_bucket(part_indices[pname]) for pname in PART_NAMES}
    whole_robot = _init_bucket(np.arange(sph_model.num_spheres, dtype=np.int32))

    def _event_record(samp: Mapping[str, Any], s_idx: int, local_xyz: np.ndarray, r_raw: float, r_swp: float, pad: float) -> dict[str, Any]:
        ex_lo = np.maximum((-half_span) - (local_xyz - r_swp), 0.0)
        ex_hi = np.maximum((local_xyz + r_swp) - (+half_span), 0.0)
        ex_axis = np.maximum(ex_lo, ex_hi)
        exceeded = []
        for ax_i in range(3):
            if ex_lo[ax_i] > 1e-9:
                exceeded.append(f"-{axis_names[ax_i]}:{round(float(ex_lo[ax_i])*1000.0, 3)}mm")
            if ex_hi[ax_i] > 1e-9:
                exceeded.append(f"+{axis_names[ax_i]}:{round(float(ex_hi[ax_i])*1000.0, 3)}mm")
        return {
            "sample_idx": int(samp["sample_idx"]),
            "seg_idx": int(samp["seg_idx"]),
            "waypoint_idx": samp["waypoint_idx"],
            "alpha": float(samp["alpha"]),
            "link": sph_model.sphere_link_names[s_idx],
            "part": sph_model.sphere_parts[s_idx],
            "sphere_idx": int(s_idx),
            "world_pos_m": [round(float(v), 5) for v in samp["spheres_w"][s_idx, :3]],
            "r_raw_mm": round(r_raw * 1000.0, 3),
            "swept_pad_mm": round(pad * 1000.0, 3),
            "swept_overhang_mm": round(float(np.max(ex_axis)) * 1000.0, 3),
            "exceeded_axes": exceeded,
        }

    for samp in samples:
        sph_w = samp["spheres_w"]
        pad_m = samp["swept_pad_m"]
        r_raw = sph_w[:, 3]
        r_swp = r_raw + pad_m
        ev = evaluate_spheres_against_esdf_volume(
            esdf_grid,
            sph_w[:, :3],
            r_raw,
            swept_pad_m=pad_m,
            min_clearance_m=cfg_req.env_esdf_clearance_m,
            credibility_audit=cred_audit,
        )
        local = sph_w[:, :3] - center_w[None, :]
        c_inb = ev["center_in_bounds"]
        center_oob = ~c_inb
        raw_exceed = (
            np.any((local - r_raw[:, None]) < (-half_span[None, :] - 1e-9), axis=1)
            | np.any((local + r_raw[:, None]) > (+half_span[None, :] + 1e-9), axis=1)
        )
        vol_oob = ev["vol_out_of_bounds"]
        raw_overhang_only = c_inb & raw_exceed
        swept_only_oob = c_inb & (~raw_exceed) & vol_oob

        # 三类 OOB 严格互斥且之和 == vol_oob
        if not np.array_equal(center_oob | raw_overhang_only | swept_only_oob, vol_oob):
            raise RuntimeError("OOB partition mismatch vs vol_out_of_bounds")
        if np.any(center_oob & raw_overhang_only) or np.any(center_oob & swept_only_oob) or np.any(raw_overhang_only & swept_only_oob):
            raise RuntimeError("OOB partition not mutually exclusive")

        unk = ev["vol_unknown_in_bounds"]
        inc = ev["vol_map_inconsistent"]
        col = ev["vol_direct_overlap"]
        swp_risk = ev["vol_swept_envelope_risk"]
        free = ev["vol_known_free"]

        center_ex = np.max(np.maximum(np.abs(local) - half_span[None, :], 0.0), axis=1)
        raw_ex = np.max(
            np.maximum(
                np.maximum((-half_span[None, :]) - (local - r_raw[:, None]), 0.0),
                np.maximum((local + r_raw[:, None]) - (+half_span[None, :]), 0.0),
            ),
            axis=1,
        )
        swp_ex = np.max(
            np.maximum(
                np.maximum((-half_span[None, :]) - (local - r_swp[:, None]), 0.0),
                np.maximum((local + r_swp[:, None]) - (+half_span[None, :]), 0.0),
            ),
            axis=1,
        )

        def _accum(bucket: dict[str, Any], idxs: np.ndarray) -> None:
            bucket["n_checks_total"] += int(len(idxs))
            bucket["center_out_of_bounds"] += int(center_oob[idxs].sum())
            bucket["center_in_bounds_raw_sphere_overhang_oob"] += int(raw_overhang_only[idxs].sum())
            bucket["swept_pad_only_overhang_oob"] += int(swept_only_oob[idxs].sum())
            bucket["vol_out_of_bounds_total"] += int(vol_oob[idxs].sum())
            bucket["vol_unknown_in_bounds"] += int(unk[idxs].sum())
            bucket["vol_map_inconsistent"] += int(inc[idxs].sum())
            bucket["vol_direct_overlap"] += int(col[idxs].sum())
            bucket["vol_swept_envelope_risk"] += int(swp_risk[idxs].sum())
            bucket["vol_known_free"] += int(free[idxs].sum())
            bucket["overlap_oob_and_unknown_in_bounds"] += int((vol_oob[idxs] & unk[idxs]).sum())
            bucket["overlap_oob_and_inconsistent"] += int((vol_oob[idxs] & inc[idxs]).sum())
            bucket["overlap_unknown_and_inconsistent"] += int((unk[idxs] & inc[idxs]).sum())
            bucket["oob_only_without_in_bounds_gap"] += int((vol_oob[idxs] & (~unk[idxs]) & (~inc[idxs])).sum())

            for ii in idxs[vol_oob[idxs]]:
                bucket["_u_oob"].add(int(ii))
            for ii in idxs[center_oob[idxs]]:
                bucket["_u_center_oob"].add(int(ii))
            for ii in idxs[raw_overhang_only[idxs]]:
                bucket["_u_raw_overhang"].add(int(ii))
            for ii in idxs[swept_only_oob[idxs]]:
                bucket["_u_swept_only"].add(int(ii))
            for ii in idxs[unk[idxs]]:
                bucket["_u_unknown"].add(int(ii))
            for ii in idxs[inc[idxs]]:
                bucket["_u_inconsistent"].add(int(ii))

            if bucket["first_oob"] is None and vol_oob[idxs].any():
                s0 = int(idxs[vol_oob[idxs]][0])
                bucket["first_oob"] = _event_record(samp, s0, local[s0], float(r_raw[s0]), float(r_swp[s0]), float(pad_m[s0]))
            if bucket["first_center_oob"] is None and center_oob[idxs].any():
                s0 = int(idxs[center_oob[idxs]][0])
                bucket["first_center_oob"] = _event_record(samp, s0, local[s0], float(r_raw[s0]), float(r_swp[s0]), float(pad_m[s0]))
            if bucket["first_raw_overhang_oob"] is None and raw_overhang_only[idxs].any():
                s0 = int(idxs[raw_overhang_only[idxs]][0])
                bucket["first_raw_overhang_oob"] = _event_record(samp, s0, local[s0], float(r_raw[s0]), float(r_swp[s0]), float(pad_m[s0]))
            if bucket["first_swept_only_oob"] is None and swept_only_oob[idxs].any():
                s0 = int(idxs[swept_only_oob[idxs]][0])
                bucket["first_swept_only_oob"] = _event_record(samp, s0, local[s0], float(r_raw[s0]), float(r_swp[s0]), float(pad_m[s0]))
            if bucket["first_unknown_in_bounds"] is None and unk[idxs].any():
                s0 = int(idxs[unk[idxs]][0])
                bucket["first_unknown_in_bounds"] = _event_record(samp, s0, local[s0], float(r_raw[s0]), float(r_swp[s0]), float(pad_m[s0]))

            c_mm = float(np.max(center_ex[idxs])) * 1000.0
            r_mm = float(np.max(raw_ex[idxs])) * 1000.0
            s_max_i = int(idxs[int(np.argmax(swp_ex[idxs]))])
            s_mm = float(swp_ex[s_max_i]) * 1000.0
            if c_mm > bucket["max_center_oob_dist_mm"]:
                bucket["max_center_oob_dist_mm"] = round(c_mm, 3)
            if r_mm > bucket["max_raw_overhang_mm"]:
                bucket["max_raw_overhang_mm"] = round(r_mm, 3)
            if s_mm > bucket["max_swept_overhang_mm"]:
                bucket["max_swept_overhang_mm"] = round(s_mm, 3)
                bucket["max_overhang_event"] = _event_record(
                    samp, s_max_i, local[s_max_i], float(r_raw[s_max_i]), float(r_swp[s_max_i]), float(pad_m[s_max_i])
                )

        for lname in LINK_ORDER:
            _accum(by_link[lname], link_indices[lname])
        for pname in PART_NAMES:
            _accum(by_part[pname], part_indices[pname])
        _accum(whole_robot, np.arange(sph_model.num_spheres, dtype=np.int32))

    def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in b.items() if not k.startswith("_u_")}
        out["unique_spheres_oob"] = len(b["_u_oob"])
        out["unique_spheres_center_oob"] = len(b["_u_center_oob"])
        out["unique_spheres_raw_overhang_oob"] = len(b["_u_raw_overhang"])
        out["unique_spheres_swept_only_oob"] = len(b["_u_swept_only"])
        out["unique_spheres_unknown_in_bounds"] = len(b["_u_unknown"])
        out["unique_spheres_inconsistent"] = len(b["_u_inconsistent"])
        return out

    by_link_clean = {k: _finalize_bucket(v) for k, v in by_link.items()}
    by_part_clean = {k: _finalize_bucket(v) for k, v in by_part.items()}
    whole_clean = _finalize_bucket(whole_robot)

    # 校验与 verify_pregrasp_trajectory 的 by_part_continuous 逐项完全一致
    for pname in PART_NAMES:
        v_ps = ver_req["by_part_continuous"][pname]
        b_ps = by_part_clean[pname]
        for fk, bk in (
            ("n_checks_total", "n_checks_total"),
            ("center_out_of_bounds", "center_out_of_bounds"),
            ("vol_out_of_bounds", "vol_out_of_bounds_total"),
            ("vol_unknown_in_bounds", "vol_unknown_in_bounds"),
            ("vol_map_inconsistent", "vol_map_inconsistent"),
            ("vol_known_free", "vol_known_free"),
        ):
            if int(v_ps[fk]) != int(b_ps[bk]):
                raise RuntimeError(f"Part {pname} mismatch on {fk}: verifier={v_ps[fk]} vs audit={b_ps[bk]}")

    # 3) 真实检查范围矩阵（直接核对代码中的 group 过滤与自碰配对表！）
    validator = UsdCollisionValidator.from_observed_scene(static_shapes, [])
    robot_groups_by_body: dict[str, list[str]] = {}
    for _path_r, body_r, grp_r, *_ in validator._robot_meta:
        robot_groups_by_body.setdefault(str(body_r), []).append(str(grp_r))

    # 36 对无序连杆对的自碰检查白名单核验（严格按 pregrasp_safety_verifier.py:926-938）
    self_checked_pairs: list[list[str]] = []
    self_ignored_pairs: list[list[str]] = []
    for i, a in enumerate(LINK_ORDER):
        for b in LINK_ORDER[i + 1 :]:
            def _is_pair_checked(x: str, y: str) -> bool:
                is_tool = x in ("xarm_link6", "xarm_left_finger", "xarm_right_finger")
                is_mid = x in ("xarm_link3", "xarm_link4", "xarm_link5")
                return (
                    (is_tool and y in ("base_footprint", "xarm_link1", "xarm_link2", "xarm_link3"))
                    or (is_mid and y == "base_footprint")
                )
            if _is_pair_checked(a, b) or _is_pair_checked(b, a):
                self_checked_pairs.append([a, b])
            else:
                self_ignored_pairs.append([a, b])

    coverage_matrix = {
        "static_fixture_obb": {
            "source_code_ref": "mobile_manipulator/planning/pregrasp_safety_verifier.py:906-908 & usd_collision_validator.py:420,467-469",
            "group_filter": "grp_a in ('arm', 'gripper')",
            "robot_groups_registered": {b: sorted(set(gs)) for b, gs in sorted(robot_groups_by_body.items())},
            "base": "NOT_CHECKED（base_footprint 全部 6 个子形状的 group=='base'，被静态结构循环显式跳过！）",
            "arm_links": "CHECKED（xarm_link1..5, group=='arm', 15 轴 OBB SAT，要求净空 >= 2.0 mm）",
            "wrist": "CHECKED（xarm_link6, group=='arm', 15 轴 OBB SAT，要求净空 >= 2.0 mm）",
            "fingers": "CHECKED（xarm_left/right_finger, group=='gripper', 15 轴 OBB SAT，要求净空 >= 2.0 mm）",
        },
        "self_collision_obb": {
            "source_code_ref": "mobile_manipulator/planning/pregrasp_safety_verifier.py:926-938",
            "checked_unordered_pairs_count": len(self_checked_pairs),
            "ignored_unordered_pairs_count": len(self_ignored_pairs),
            "checked_unordered_pairs": self_checked_pairs,
            "ignored_unordered_pairs": self_ignored_pairs,
            "base": "PARTIAL（仅作为被检对象与 link3..6、left/right_finger 配对，不检 base vs link1/link2）",
            "arm_links": "PARTIAL（link3..5 仅检 vs base；link1..3 仅检 vs link6/fingers；不检 link1/2 vs link3..5 或 link3..5 之间）",
            "wrist": "PARTIAL（link6 仅检 vs base/link1..3，不检 vs link4/link5）",
            "fingers": "PARTIAL（left/right_finger 仅检 vs base/link1..3，不检 vs link4/5/6 及双指互碰）",
        },
        "predicted_target_proxy": {
            "source_code_ref": "mobile_manipulator/planning/pregrasp_safety_verifier.py:966-991, 1486-1510",
            "geometry_approximation": "所有 170 球(含 +2mm 非指缓冲/0mm 指缓冲与 swept_pad) vs 目标代理 AABB（cylinder 被转成 [2r, 2r, h] 立方盒）",
            "base": "CHECKED（34 球 vs 目标代理盒）",
            "arm_links": "CHECKED（68 球 vs 目标代理盒）",
            "wrist": "CHECKED（36 球 vs 目标代理盒）",
            "fingers": "CHECKED（32 球 vs 目标代理盒）",
        },
        "local_esdf_volume": {
            "source_code_ref": "mobile_manipulator/planning/pregrasp_safety_verifier.py:562-748, 1513-1521",
            "spatial_scope": "仅覆盖世界系 0.80x0.80x0.60 m 局部盒 [0.65..1.45, -0.40..0.40, 0.42..1.02] m 内且已观测自洽体素",
            "base": "OUT_OF_GRID（0/34 球在图内，34/34 球 100% 位于图外，无任何腕部相机传感证据）",
            "arm_links": "PARTIAL_OUT_OF_GRID（link1/link2 100% 球心在图外；link3 多数越界；link4/link5 部分入图但存在越界与图内未知）",
            "wrist": "IN_GRID_WITH_UNKNOWN（0 越界，全部在图内但受单视遮挡存在图内未知与局部不一致体素）",
            "fingers": "IN_GRID_WITH_UNKNOWN（0 越界，全部在图内但受单视遮挡存在图内未知与局部不一致体素）",
        },
        "joint_limits": {
            "source_code_ref": "mobile_manipulator/planning/pregrasp_safety_verifier.py:1388-1429",
            "base": "NOT_APPLICABLE（固定底盘假设，仅核对 base_pose_w 有限性）",
            "arm_links": "CHECKED（6 关节舒适限位与 URDF 硬限位）",
            "wrist": "CHECKED（关节 5/6 舒适限位与硬限位）",
            "fingers": "CHECKED（仅前置核对 pregrasp_opening_m in [2.0, 88.0] mm）",
        },
        "policy_semantics_warning": (
            "static_fixture_only_declared 策略将 arm_links 与 base 的图外越界(has_rear_oob)从 has_insufficient 中豁免，"
            "并在 outside_grid_evidence.covered_by_independent_evidence 中将 static_fixture_obb_verified 标为 True（只要 arm/gripper 零违规）；"
            "但实际上 static_fixture_obb 循环跳过了 group=='base'，因此底盘既无局部 ESDF 传感证据、也无静态结构 OBB 检查！"
        ),
    }

    # 4) 最小解析对照（固定构型 wp=0, [q0, q0]，固定局部图边界 [0.65..1.45, -0.40..0.40, 0.42..1.02] m）
    q0 = q_traj[0]
    q_static_2wp = np.vstack([q0, q0])
    poses0 = validator._robot_body_poses(bp, q0, finger_gap_m=gap_m)

    # 定位 base_footprint/mesh_0/box 与 xarm_link2 在 wp=0 的精确世界位置（均在局部图外 x < 0.65！）
    colliders_raw = ctx["colliders_raw"]
    enabled_robot_shapes = [sh for sh in colliders_raw["robot_shapes"] if sh.get("enabled") and "local_min" in sh]
    base_box_sh = next(s for s in enabled_robot_shapes if str(s["path"]).endswith("/base_footprint/collisions/mesh_0/box"))
    link2_sh = next(s for s in enabled_robot_shapes if str(s["body"]) == "xarm_link2")
    base_obb0 = world_box(base_box_sh, poses0)
    link2_obb0 = world_box(link2_sh, poses0)

    # 障碍 1：已知静态障碍，位于局部图外且直接穿透底盘车体 (x in [0.08, 0.24], y in [-0.10, 0.10], z in [0.04, 0.14])
    # 距离局部图最小 X=0.65 达 410 mm、最小 Z=0.42 达 280 mm，且远离 xarm_link1..6！
    obs_base_lo = np.array([0.08, -0.10, 0.04], dtype=np.float64)
    obs_base_hi = np.array([0.24, 0.10, 0.14], dtype=np.float64)
    obs_base_shape = make_world_aabb_shape("/World/Scene/Exp19B/StaticNearBaseOOB/geometry/mesh", obs_base_lo, obs_base_hi)
    obs_base_obb = world_box(obs_base_shape, {})

    # 障碍 2：已知静态障碍，位于局部图外且直接穿透后臂 xarm_link2（以 link2 OBB 中心建 100x100x100 mm 盒，并核对完全在 x < 0.65！）
    l2_c = link2_obb0[0]
    obs_arm_lo = np.array([l2_c[0] - 0.05, l2_c[1] - 0.05, l2_c[2] - 0.05], dtype=np.float64)
    obs_arm_hi = np.array([l2_c[0] + 0.05, l2_c[1] + 0.05, l2_c[2] + 0.05], dtype=np.float64)
    if float(obs_arm_hi[0]) >= 0.64:
        raise RuntimeError(f"Rear arm obstacle not outside local ESDF x<0.65: hi_x={obs_arm_hi[0]}")
    obs_arm_shape = make_world_aabb_shape("/World/Scene/Exp19B/StaticNearRearArmOOB/geometry/mesh", obs_arm_lo, obs_arm_hi)
    obs_arm_obb = world_box(obs_arm_shape, {})

    # 障碍 3：已知静态障碍，位于图外远处（无任何碰撞）
    obs_far_lo = np.array([-1.60, 1.40, 0.20], dtype=np.float64)
    obs_far_hi = np.array([-1.40, 1.60, 0.40], dtype=np.float64)
    obs_far_shape = make_world_aabb_shape("/World/Scene/Exp19B/StaticFarAwayOOB/geometry/mesh", obs_far_lo, obs_far_hi)
    obs_far_obb = world_box(obs_far_shape, {})

    # 仅评估端真值检查工具（绝不传入在线 verify_pregrasp_trajectory！）
    def _eval_only_oracle_clearance(obs_obb: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
        by_grp: dict[str, float] = {"base": float("inf"), "arm": float("inf"), "gripper": float("inf")}
        closest_body_all = None
        min_all = float("inf")
        for sh in enabled_robot_shapes:
            grp = str(sh["group"])
            r_obb = world_box(sh, poses0)
            sep = float(_fast_box_separation(r_obb, obs_obb))
            if sep < by_grp[grp]:
                by_grp[grp] = sep
            if sep < min_all:
                min_all = sep
                closest_body_all = str(sh["path"])
        return {
            "eval_only_not_used_online": True,
            "oracle_min_base_obb_sep_mm": round(by_grp["base"] * 1000.0, 3),
            "oracle_min_arm_obb_sep_mm": round(by_grp["arm"] * 1000.0, 3),
            "oracle_min_gripper_obb_sep_mm": round(by_grp["gripper"] * 1000.0, 3),
            "oracle_min_any_robot_sep_mm": round(min_all * 1000.0, 3),
            "oracle_closest_robot_shape": closest_body_all,
            "oracle_true_physical_collision": bool(min_all < 0.0),
        }

    # 核对障碍 1 确实穿透 base 且远离 arm/gripper
    or_base = _eval_only_oracle_clearance(obs_base_obb)
    if not (or_base["oracle_min_base_obb_sep_mm"] < -20.0 and or_base["oracle_min_arm_obb_sep_mm"] > 20.0):
        raise RuntimeError(f"Base OOB obstacle did not cleanly isolate base: {or_base}")
    or_arm = _eval_only_oracle_clearance(obs_arm_obb)
    if not (or_arm["oracle_min_arm_obb_sep_mm"] < -20.0):
        raise RuntimeError(f"Rear arm OOB obstacle did not hit rear arm: {or_arm}")
    or_far = _eval_only_oracle_clearance(obs_far_obb)
    if not (or_far["oracle_min_any_robot_sep_mm"] > 1000.0):
        raise RuntimeError(f"Far OOB obstacle not far enough: {or_far}")

    # 两套背景 ESDF：
    # (1) 冻结真实 B2 图（保留真实图内未知与不一致，展示“未知项主导总裁决时如何分列各分支”）
    # (2) 相同几何边界的解析全已知自由局部图（零图内未知，孤立检验双策略在图外障碍下的实际放行/拦截差异）
    clean_local_esdf = build_synthetic_esdf_grid(
        center_w=esdf_grid.center_pose_wxyz[:3],
        shape_xyz=tuple(int(v) for v in esdf_grid.shape_xyz),
        voxel_size_m=float(esdf_grid.voxel_size_m),
        obstacle_aabbs_w=[],
        name="exp19b_clean_known_free_c06_local_grid",
    )

    control_specs = [
        {
            "control_id": "C1_known_static_near_base_oob",
            "description": "局部图外已知静态障碍直接穿透底盘车体(mesh_0/box)，远离臂身/夹指；已传入 static_fixture_shapes",
            "online_static_shapes": static_shapes + [obs_base_shape],
            "eval_only_obstacle_obb": obs_base_obb,
            "obstacle_in_static_fixtures": True,
            "obstacle_world_aabb_m": {"min": obs_base_lo.tolist(), "max": obs_base_hi.tolist()},
        },
        {
            "control_id": "C2_known_static_near_rear_arm_oob",
            "description": "局部图外已知静态障碍直接穿透后臂 xarm_link2；已传入 static_fixture_shapes",
            "online_static_shapes": static_shapes + [obs_arm_shape],
            "eval_only_obstacle_obb": obs_arm_obb,
            "obstacle_in_static_fixtures": True,
            "obstacle_world_aabb_m": {"min": obs_arm_lo.tolist(), "max": obs_arm_hi.tolist()},
        },
        {
            "control_id": "C3_known_static_far_away_oob",
            "description": "局部图外远处已知静态障碍（距全机器人 > 1.5 m，无物理冲突）；已传入 static_fixture_shapes",
            "online_static_shapes": static_shapes + [obs_far_shape],
            "eval_only_obstacle_obb": obs_far_obb,
            "obstacle_in_static_fixtures": True,
            "obstacle_world_aabb_m": {"min": obs_far_lo.tolist(), "max": obs_far_hi.tolist()},
        },
        {
            "control_id": "C4_unmodeled_near_rear_arm_eval_only_oob",
            "description": "局部图外未建模障碍穿透后臂 xarm_link2，仅评估端可见，绝不传入 static_fixture_shapes 或 ESDF（在线输入与基线 C3 去掉远障后完全一致，这里在线侧仅传原 static_shapes + obs_far_shape 使其在线输入哈希与 C3 逐字节一致！）",
            "online_static_shapes": static_shapes + [obs_far_shape],
            "eval_only_obstacle_obb": obs_arm_obb,
            "obstacle_in_static_fixtures": False,
            "obstacle_world_aabb_m": {"min": obs_arm_lo.tolist(), "max": obs_arm_hi.tolist()},
        },
        {
            "control_id": "C5_unmodeled_near_base_eval_only_oob",
            "description": "局部图外未建模障碍穿透底盘，仅评估端可见，绝不传入在线分支（在线输入哈希与 C3 逐字节一致）",
            "online_static_shapes": static_shapes + [obs_far_shape],
            "eval_only_obstacle_obb": obs_base_obb,
            "obstacle_in_static_fixtures": False,
            "obstacle_world_aabb_m": {"min": obs_base_lo.tolist(), "max": obs_base_hi.tolist()},
        },
    ]

    esdf_backgrounds = [
        ("real_b2_map_with_in_bounds_unknown", esdf_grid, target_proxy, bound_rec, esdf_grid.map_version_hash()),
        ("clean_synthetic_known_free_local_grid", clean_local_esdf, target_proxy, bound_rec, clean_local_esdf.map_version_hash()),
    ]

    analytical_control_rows: list[dict[str, Any]] = []
    for bg_name, bg_grid, t_proxy, b_rec, exp_hash in esdf_backgrounds:
        for spec in control_specs:
            online_input_sha = sha256_json_canonical(
                {
                    "bg_map_hash": exp_hash,
                    "static_fixture_shapes": spec["online_static_shapes"],
                    "q_traj": np.round(q_static_2wp, 9).tolist(),
                    "base_pose_w": list(bp),
                    "gap_m": gap_m,
                }
            )
            oracle_info = _eval_only_oracle_clearance(spec["eval_only_obstacle_obb"])
            policy_results: dict[str, Any] = {}
            for pol_name in (OUTSIDE_GRID_POLICY_REQUIRE_SENSOR, OUTSIDE_GRID_POLICY_STATIC_DECLARED):
                r = verify_pregrasp_trajectory(
                    q_traj_rad=q_static_2wp,
                    base_pose_w=bp,
                    pregrasp_opening_m=gap_m,
                    esdf_grid=bg_grid,
                    static_fixture_shapes=spec["online_static_shapes"],
                    predicted_target_proxy=t_proxy,
                    q_start_expected_rad=q0,
                    joint_names=ARM_CONTROL_CFG.joint_names,
                    bound_perception_record=b_rec,
                    expected_map_version_hash=exp_hash,
                    config=PregraspSafetyVerifierConfig(outside_grid_policy=pol_name),
                )
                policy_results[pol_name] = {
                    "overall_status": r["overall_status"],
                    "allow_offline_pregrasp_pass": r["allow_offline_pregrasp_pass"],
                    "eligible_for_physical_submission": r["eligible_for_physical_submission"],
                    "issue_categories": r["issue_categories"],
                    "evidence_subcategories": r["evidence_subcategories"],
                    "conflict_categories": r["conflict_categories"],
                    "branches": {
                        "static_fixture_violations": r["conflicts_summary"]["static_fixture_violations"],
                        "min_static_clearance_mm": r["clearances_and_margins"]["min_static_fixture_clearance_mm"],
                        "closest_static_pair": r["clearances_and_margins"]["closest_static_pair"],
                        "self_collision_violations": r["conflicts_summary"]["self_collision_violations"],
                        "target_proxy_violations": r["conflicts_summary"]["target_proxy_violations"],
                        "esdf_confirmed_collision_samples": r["conflicts_summary"]["esdf_confirmed_collision_samples"],
                        "samples_with_any_in_bounds_unknown": r["evidence_gaps_summary"]["samples_with_any_in_bounds_unknown"],
                        "samples_with_any_map_inconsistency": r["evidence_gaps_summary"]["samples_with_any_map_inconsistency"],
                        "samples_with_oob_no_sensor": r["evidence_gaps_summary"]["samples_with_oob_no_sensor"],
                        "base_vol_out_of_bounds": r["by_part_continuous"]["base"]["vol_out_of_bounds"],
                        "arm_links_vol_out_of_bounds": r["by_part_continuous"]["arm_links"]["vol_out_of_bounds"],
                    },
                    "outside_grid_evidence": r["outside_grid_evidence"],
                }
            analytical_control_rows.append(
                {
                    "esdf_background": bg_name,
                    "control_id": spec["control_id"],
                    "description": spec["description"],
                    "obstacle_in_static_fixtures": spec["obstacle_in_static_fixtures"],
                    "obstacle_world_aabb_m": spec["obstacle_world_aabb_m"],
                    "online_input_sha256": online_input_sha,
                    "eval_only_oracle": oracle_info,
                    "online_policy_results": policy_results,
                }
            )

    # 运行时硬校验关键发现（-O 安全）
    def _find_ctrl(bg: str, cid: str) -> dict[str, Any]:
        return next(x for x in analytical_control_rows if x["esdf_background"] == bg and x["control_id"] == cid)

    c1_clean = _find_ctrl("clean_synthetic_known_free_local_grid", "C1_known_static_near_base_oob")
    c2_clean = _find_ctrl("clean_synthetic_known_free_local_grid", "C2_known_static_near_rear_arm_oob")
    c3_clean = _find_ctrl("clean_synthetic_known_free_local_grid", "C3_known_static_far_away_oob")
    c4_clean = _find_ctrl("clean_synthetic_known_free_local_grid", "C4_unmodeled_near_rear_arm_eval_only_oob")

    # 校验 C1: 底盘静态障碍穿透被 static_fixture_obb 跳过 -> clean 图下 static_declared 误放 LIMITED_OFFLINE_PASS！
    if c1_clean["online_policy_results"][OUTSIDE_GRID_POLICY_STATIC_DECLARED]["branches"]["static_fixture_violations"] != 0:
        raise RuntimeError("Expected base static obstacle to be skipped by static_fixture loop!")
    if c1_clean["online_policy_results"][OUTSIDE_GRID_POLICY_STATIC_DECLARED]["overall_status"] != "LIMITED_OFFLINE_PASS":
        raise RuntimeError(f"Expected LIMITED_OFFLINE_PASS on clean grid C1 static_declared, got {c1_clean['online_policy_results']}")
    # 校验 C2: 后臂静态障碍穿透被 static_fixture_obb 成功拦截！
    if c2_clean["online_policy_results"][OUTSIDE_GRID_POLICY_REQUIRE_SENSOR]["overall_status"] != "CONFIRMED_CONFLICT":
        raise RuntimeError("Expected CONFIRMED_CONFLICT on C2 require_sensor")
    if c2_clean["online_policy_results"][OUTSIDE_GRID_POLICY_STATIC_DECLARED]["overall_status"] != "CONFIRMED_CONFLICT":
        raise RuntimeError("Expected CONFIRMED_CONFLICT on C2 static_declared")
    # 校验 C4 与 C3 在线输入逐字节相同且输出完全一致（不可区分）
    if c4_clean["online_input_sha256"] != c3_clean["online_input_sha256"]:
        raise RuntimeError("C4 online input hash must match C3 exactly!")
    if c4_clean["online_policy_results"] != c3_clean["online_policy_results"]:
        raise RuntimeError("C4 online outputs must equal C3 exactly (eval oracle leaked!)")

    policy_comparison_0038 = {
        "require_sensor_evidence": {
            "overall_status": ver_req["overall_status"],
            "allow_offline_pregrasp_pass": ver_req["allow_offline_pregrasp_pass"],
            "eligible_for_physical_submission": ver_req["eligible_for_physical_submission"],
            "issue_categories": ver_req["issue_categories"],
            "evidence_subcategories": ver_req["evidence_subcategories"],
            "conflicts_summary": ver_req["conflicts_summary"],
            "evidence_gaps_summary": ver_req["evidence_gaps_summary"],
            "clearances_and_margins": ver_req["clearances_and_margins"],
            "first_insufficient_evidence": ver_req["first_insufficient_evidence"],
            "first_task_zone_insufficient_evidence": ver_req["first_task_zone_insufficient_evidence"],
            "outside_grid_evidence": ver_req["outside_grid_evidence"],
        },
        "static_fixture_only_declared": {
            "overall_status": ver_decl["overall_status"],
            "allow_offline_pregrasp_pass": ver_decl["allow_offline_pregrasp_pass"],
            "eligible_for_physical_submission": ver_decl["eligible_for_physical_submission"],
            "issue_categories": ver_decl["issue_categories"],
            "evidence_subcategories": ver_decl["evidence_subcategories"],
            "conflicts_summary": ver_decl["conflicts_summary"],
            "evidence_gaps_summary": ver_decl["evidence_gaps_summary"],
            "clearances_and_margins": ver_decl["clearances_and_margins"],
            "first_insufficient_evidence": ver_decl["first_insufficient_evidence"],
            "first_task_zone_insufficient_evidence": ver_decl["first_task_zone_insufficient_evidence"],
            "outside_grid_evidence": ver_decl["outside_grid_evidence"],
        },
    }

    report_19b = {
        "schema": "exp19b_outside_grid_safety_audit_v1",
        "eligible_for_physical_submission": False,
        "trajectory_and_sampling": ver_req["trajectory_and_sampling"],
        "local_grid_bounds_w_m": ctx["input_manifest"]["locked_sample_checks"]["grid_bounds_w_m"],
        "whole_robot_breakdown": whole_clean,
        "by_part_breakdown": by_part_clean,
        "by_link_breakdown": by_link_clean,
        "dual_policy_comparison_0038_b2": policy_comparison_0038,
        "true_check_coverage_matrix": coverage_matrix,
    }
    controls_19b = {
        "schema": "exp19b_analytical_controls_v1",
        "eligible_for_physical_submission": False,
        "fixed_config": {
            "waypoint_idx": 0,
            "q_rad": [round(float(v), 7) for v in q0],
            "base_pose_w": [round(float(v), 6) for v in bp],
            "pregrasp_opening_mm": round(gap_m * 1000.0, 3),
            "local_grid_bounds_w_m": ctx["input_manifest"]["locked_sample_checks"]["grid_bounds_w_m"],
        },
        "controls": analytical_control_rows,
    }
    return report_19b, controls_19b


def generate_exp19_figure(
    out_png: Path,
    report_19a: Mapping[str, Any],
    ce_19a: Mapping[str, Any],
    report_19b: Mapping[str, Any],
    controls_19b: Mapping[str, Any],
) -> None:
    """生成 4 联图：19A 碰撞球间隙、19A 角点漏碰反例切片、19B 逐连杆图外/未知分布、19B 图外解析对照。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "AR PL UMing CN", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 11.4), dpi=160)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.915, bottom=0.075, wspace=0.26, hspace=0.34)
    fig.suptitle(
        "exp19 离线预检：全机器人碰撞球几何缺口（19A）与局部图外安全证据审计（19B）",
        fontsize=14,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel A: 各连杆/子形状最大正间隙（同连杆球 vs 全 170 球，区分底盘轮子真实圆柱） ---
    ax = axes[0, 0]
    shapes = report_19a["primary_wp0_57p45mm_per_shape_audit"]
    # 为清晰呈现，合并 4 个完全对称的轮子为 1 项并标注 "(×4)"，共 11 项
    display_rows = []
    wheel_added = False
    short_names = {
        "/World/Robot/base_footprint/collisions": "base:合并盒\n(mid360+基座)",
        "/World/Robot/base_footprint/collisions/mesh_0/box": "base:底盘盒\n(原生Cube)",
        "/World/Robot/xarm_link1/collisions": "link1",
        "/World/Robot/xarm_link2/collisions": "link2",
        "/World/Robot/xarm_link3/collisions": "link3",
        "/World/Robot/xarm_link4/collisions": "link4",
        "/World/Robot/xarm_link5/collisions": "link5",
        "/World/Robot/xarm_link6/collisions": "link6\n(腕部+D435)",
        "/World/Robot/xarm_left_finger/parallel_shape": "左夹指\n(0mm缓冲)",
        "/World/Robot/xarm_right_finger/parallel_shape": "右夹指\n(0mm缓冲)",
    }
    for r in shapes:
        p = r["path"]
        if p.endswith("/cylinder"):
            if wheel_added:
                continue
            wheel_added = True
            display_rows.append(("base:轮子×4\n(缓存OBB)", r["same_subshape_spheres"]["overall_discrete_max_gap_mm"], r["all_170_spheres"]["overall_discrete_max_gap_mm"], r["all_170_spheres"]["strict_continuous_upper_bound_mm"]))
        else:
            lbl = short_names.get(p, r["body"])
            same_v = r["same_subshape_spheres"]["overall_discrete_max_gap_mm"] if r["body"] == "base_footprint" else r["same_link_spheres"]["overall_discrete_max_gap_mm"]
            display_rows.append((lbl, same_v, r["all_170_spheres"]["overall_discrete_max_gap_mm"], r["all_170_spheres"]["strict_continuous_upper_bound_mm"]))

    # 追加轮子真实圆柱对照条目
    cyl0 = report_19a["base_wheel_true_cylinder_vs_obb_audit"][0]
    display_rows.insert(3, ("base:轮子×4\n(真实圆柱)", cyl0["own_spheres_discrete_max_gap_mm"], cyl0["all_170_spheres_discrete_max_gap_mm"], cyl0["all_170_spheres_1lip_upper_bound_mm"]))

    labels_a = [x[0] for x in display_rows]
    same_vals = np.array([x[1] for x in display_rows])
    all_vals = np.array([x[2] for x in display_rows])
    y_pos = np.arange(len(labels_a))
    h_bar = 0.36
    ax.barh(y_pos - h_bar / 2, same_vals, height=h_bar, color="#8faadc", label="仅同连杆/子形状球")
    ax.barh(y_pos + h_bar / 2, all_vals, height=h_bar, color="#2f5597", label="全机器人 170 球")
    for i, (sv, av) in enumerate(zip(same_vals, all_vals)):
        ax.text(max(sv, av) + 1.0, i, f"{av:.2f} mm", va="center", ha="left", fontsize=8.0, color="#1f3864")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("表面距最近球面的最大正间隙 (mm)", fontsize=9.5)
    ax.set_title("A. 19A 碰撞球未覆盖最大正间隙（0038 首航点, 开度 57.45 mm）", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, float(np.max(same_vals)) * 1.24)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    # --- Panel B: 左夹指角点漏碰反例几何截面（夹指局部 X-Z 投影，穿过最外层球心平面 y = y_c + hy - r） ---
    ax = axes[0, 1]
    hx, hy, hz = 16.0, 15.96467, 33.46467
    r_f = 7.982
    # 画夹指参考 OBB 的 X-Z 截面 [-hx, hx] x [-hz, hz]
    ax.add_patch(Rectangle((-hx, -hz), 2 * hx, 2 * hz, facecolor="#dce6f1", edgecolor="#1f4e79", linewidth=2.0, label="左夹指参考 OBB (32.0×66.9 mm)"))
    # 画最外层 y 平面（y = y_off + hy - r_f）上的 2x4 = 8 个内接球截面（在球心平面处半径为满半径 r_f）
    xs_f = np.linspace(-hx + r_f, hx - r_f, 2)
    zs_f = np.linspace(-hz + r_f, hz - r_f, 4)
    first_sph = True
    for xf in xs_f:
        for zf in zs_f:
            ax.add_patch(
                Circle(
                    (xf, zf),
                    r_f,
                    facecolor="#70ad47",
                    edgecolor="#385723",
                    alpha=0.42,
                    linewidth=1.2,
                    label="内接球截面 (r=7.98 mm, 0 mm缓冲)" if first_sph else None,
                )
            )
            first_sph = False
    # 标出 3D 角点外露几何与薄片反例（3D 体对角线向内 2.8 mm -> X/Z 投影约 2.8/sqrt(3) = 1.62 mm）
    d_proj = 2.8 / math.sqrt(3.0)
    ax.add_patch(
        Rectangle(
            (hx - d_proj, hz - d_proj),
            12.0,
            12.0,
            facecolor="#c00000",
            edgecolor="#7f0000",
            alpha=0.55,
            linewidth=1.5,
            hatch="///",
            label="角点薄片反例（OBB 正交叠，170 球净空 > 0）",
        )
    )
    ax.plot([hx - r_f, hx], [hz - r_f, hz], color="#7f0000", linestyle=":", linewidth=1.6)
    ax.scatter([hx], [hz], color="#c00000", s=38, zorder=6)

    # 读取真实 3D 反例数值写入信息框
    ce_rows = ce_19a["counterexamples_and_controls"]
    ce_f = ce_rows[0]
    ce_w = ce_rows[1]
    ce_b = ce_rows[2]
    ce_hit = ce_rows[3]
    info_txt = (
        f"3D 确定性复算 (wp=0, 57.45 mm):\n"
        f"• 左指外角间隙: {report_19a['codex_prior_probe_reproduction']['reproduced_wp0_57p45mm']['left_finger_corner_gap_all_170_mm']:.2f} mm (Codex 5.84)\n"
        f"• 左指全表面最大: 6.17 mm (棱中点)\n"
        f"• 腕部外角间隙: {report_19a['codex_prior_probe_reproduction']['reproduced_wp0_57p45mm']['wrist_link6_corner_gap_all_170_mm']:.2f} mm (Codex 9.91)\n"
        f"• 腕部全表面最大: 13.88 mm (面鞍点)\n"
        f"• 指尖薄片反例: 交叠 {ce_f['geometry_metrics']['exact_obb_overlap_volume_mm3']:.1f} mm³,\n"
        f"  SAT {ce_f['geometry_metrics']['obb_sat_separation_mm']:.2f} mm, 球净空 +{ce_f['geometry_metrics']['all_170_spheres_min_clearance_mm']:.2f} mm\n"
        f"• 腕部邻物反例: 交叠 {ce_w['geometry_metrics']['exact_obb_overlap_volume_mm3']:.1f} mm³,\n"
        f"  SAT {ce_w['geometry_metrics']['obb_sat_separation_mm']:.2f} mm, 球净空 +{ce_w['geometry_metrics']['all_170_spheres_min_clearance_mm']:.2f} mm\n"
        f"• 底盘Cube反例: 交叠 {ce_b['geometry_metrics']['exact_obb_overlap_volume_mm3']:.0f} mm³,\n"
        f"  SAT {ce_b['geometry_metrics']['obb_sat_separation_mm']:.1f} mm, 球净空 +{ce_b['geometry_metrics']['all_170_spheres_min_clearance_mm']:.1f} mm\n"
        f"• 明确相交对照: 球净空 {ce_hit['geometry_metrics']['all_170_spheres_min_clearance_mm']:.2f} mm"
    )
    ax.text(
        0.43,
        0.05,
        info_txt,
        transform=ax.transAxes,
        fontsize=7.5,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fffdf5", edgecolor="#bfa15f", alpha=0.96),
    )
    ax.set_xlim(-26, 118)
    ax.set_ylim(-44, 54)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("左夹指局部 X (mm)", fontsize=9.5)
    ax.set_ylabel("左夹指局部 Z (mm)", fontsize=9.5)
    ax.set_title("B. 19A 夹指外角几何截面与 3D 漏碰反例数值", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    # --- Panel C: 19B 0038 轨迹逐连杆局部图外与图内证据状态分布（严格不合并图外与图内未知！） ---
    ax = axes[1, 0]
    byl = report_19b["by_link_breakdown"]
    l_labels = ["base\n(34球)", "link1\n(12球)", "link2\n(20球)", "link3\n(12球)", "link4\n(12球)", "link5\n(12球)", "link6\n(36球)", "左指\n(16球)", "右指\n(16球)"]
    x_c = np.arange(len(LINK_ORDER))
    # 堆叠百分比（互斥分解）：
    # 1) 球心在图外; 2) 球心在图内但原始球越界; 3) 仅扫掠膨胀越界;
    # 4) 纯图内未知/不一致(未越界); 5) 已知自由
    p_cen_oob = []
    p_raw_oob = []
    p_swp_oob = []
    p_in_unk_inc = []
    p_free = []
    for ln in LINK_ORDER:
        row = byl[ln]
        tot = max(1, int(row["n_checks_total"]))
        c_oob = int(row["center_out_of_bounds"])
        r_oob = int(row["center_in_bounds_raw_sphere_overhang_oob"])
        s_oob = int(row["swept_pad_only_overhang_oob"])
        oob_tot = int(row["vol_out_of_bounds_total"])
        free_n = int(row["vol_known_free"])
        in_gap_only = max(0, tot - oob_tot - free_n)
        p_cen_oob.append(100.0 * c_oob / tot)
        p_raw_oob.append(100.0 * r_oob / tot)
        p_swp_oob.append(100.0 * s_oob / tot)
        p_in_unk_inc.append(100.0 * in_gap_only / tot)
        p_free.append(100.0 * free_n / tot)

    p_cen_oob = np.array(p_cen_oob)
    p_raw_oob = np.array(p_raw_oob)
    p_swp_oob = np.array(p_swp_oob)
    p_in_unk_inc = np.array(p_in_unk_inc)
    p_free = np.array(p_free)

    ax.bar(x_c, p_cen_oob, color="#c00000", label="图外：球心在图外")
    ax.bar(x_c, p_raw_oob, bottom=p_cen_oob, color="#ed7d31", label="图外：球心在图内但球体越界")
    ax.bar(x_c, p_swp_oob, bottom=p_cen_oob + p_raw_oob, color="#ffc000", label="图外：仅扫掠膨胀越界")
    ax.bar(x_c, p_in_unk_inc, bottom=p_cen_oob + p_raw_oob + p_swp_oob, color="#7030a0", alpha=0.82, label="图内：未知/不一致(未越界)")
    ax.bar(x_c, p_free, bottom=p_cen_oob + p_raw_oob + p_swp_oob + p_in_unk_inc, color="#70ad47", alpha=0.85, label="图内：已知自由")

    # 标注越界最大距离与独立越界球数
    for i, ln in enumerate(LINK_ORDER):
        row = byl[ln]
        uo = int(row["unique_spheres_oob"])
        ns = int(row["n_spheres"])
        if uo > 0:
            ax.text(i, 102.0, f"{uo}/{ns}球\n{row['max_swept_overhang_mm']:.0f}mm", ha="center", va="bottom", fontsize=7.2, color="#900000")
        else:
            ax.text(i, 102.0, "0越界", ha="center", va="bottom", fontsize=7.2, color="#2e75b6")

    ax.set_xticks(x_c)
    ax.set_xticklabels(l_labels, fontsize=8.0)
    ax.set_ylim(0, 128)
    ax.set_ylabel("连续检查占比 (%)", fontsize=9.5)
    ax.set_title("C. 19B 轨迹 0038（B2 图）逐连杆图外与图内状态拆分（顶标：独立越界球/最大越界）", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.92)

    # --- Panel D: 19B 局部图外最小解析对照（揭示 base 跳过静态检查与未建模障碍证据缺口） ---
    ax = axes[1, 1]
    ctrl_list = controls_19b["controls"]
    c_ids = [
        ("C1_known_static_near_base_oob", "C1 已知静态障\n穿透底盘(图外)"),
        ("C2_known_static_near_rear_arm_oob", "C2 已知静态障\n穿透后臂(图外)"),
        ("C3_known_static_far_away_oob", "C3 已知静态障\n远离对照(图外)"),
        ("C4_unmodeled_near_rear_arm_eval_only_oob", "C4 未建模障\n穿透后臂(仅评估)"),
        ("C5_unmodeled_near_base_eval_only_oob", "C5 未建模障\n穿透底盘(仅评估)"),
    ]
    cols = [
        ("真实物理\n(评估真值)", None, None),
        ("静态OBB\n违规数", "clean_synthetic_known_free_local_grid", "static_viol"),
        ("清洁局部图\nrequire_sensor", "clean_synthetic_known_free_local_grid", OUTSIDE_GRID_POLICY_REQUIRE_SENSOR),
        ("清洁局部图\nstatic_declared", "clean_synthetic_known_free_local_grid", OUTSIDE_GRID_POLICY_STATIC_DECLARED),
        ("真实B2图\nstatic_declared", "real_b2_map_with_in_bounds_unknown", OUTSIDE_GRID_POLICY_STATIC_DECLARED),
    ]
    n_rows = len(c_ids)
    n_cols = len(cols)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.invert_yaxis()

    status_short = {
        "CONFIRMED_CONFLICT": ("确认冲突\n(拦截)", "#f4b183", "#833c0c"),
        "INSUFFICIENT_EVIDENCE": ("证据不足\n(拒放)", "#ffe699", "#7f6000"),
        "LIMITED_OFFLINE_PASS": ("离线通过\n(放行!)", "#c5e0b4", "#385723"),
    }

    for ri, (cid, rlabel) in enumerate(c_ids):
        for ci, (_clabel, bg_key, mode) in enumerate(cols):
            if ci == 0:
                row_obj = next(x for x in ctrl_list if x["esdf_background"] == "clean_synthetic_known_free_local_grid" and x["control_id"] == cid)
                hit = bool(row_obj["eval_only_oracle"]["oracle_true_physical_collision"])
                sep = float(row_obj["eval_only_oracle"]["oracle_min_any_robot_sep_mm"])
                txt = f"物理碰撞\n({sep:.0f}mm)" if hit else f"物理无碰\n(+{sep:.0f}mm)"
                fc = "#f8cbad" if hit else "#e2efda"
                tc = "#9c0006" if hit else "#274e13"
            elif mode == "static_viol":
                row_obj = next(x for x in ctrl_list if x["esdf_background"] == bg_key and x["control_id"] == cid)
                sv = int(row_obj["online_policy_results"][OUTSIDE_GRID_POLICY_STATIC_DECLARED]["branches"]["static_fixture_violations"])
                hit = bool(row_obj["eval_only_oracle"]["oracle_true_physical_collision"])
                if sv > 0:
                    txt, fc, tc = f"检出 ({sv}/3)", "#c5e0b4", "#274e13"
                elif cid == "C1_known_static_near_base_oob":
                    txt, fc, tc = "0/3 漏检!\n(跳过base)", "#ff9999", "#9c0006"
                elif hit:
                    txt, fc, tc = "0/3\n(未建模)", "#d9d9d9", "#404040"
                else:
                    txt, fc, tc = "0/3\n(无碰)", "#ededed", "#333333"
            else:
                row_obj = next(x for x in ctrl_list if x["esdf_background"] == bg_key and x["control_id"] == cid)
                st = str(row_obj["online_policy_results"][mode]["overall_status"])
                hit = bool(row_obj["eval_only_oracle"]["oracle_true_physical_collision"])
                txt, fc, tc = status_short[st]
                # 对“真实物理碰撞却离线通过”高亮红色告警！
                if hit and st == "LIMITED_OFFLINE_PASS":
                    txt = "误放行!\n(真碰未拦)"
                    fc = "#ff6666"
                    tc = "#ffffff"
            ax.add_patch(Rectangle((ci + 0.04, ri + 0.08), 0.92, 0.84, facecolor=fc, edgecolor="#666666", linewidth=0.9))
            ax.text(ci + 0.50, ri + 0.50, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)

    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels([c[0] for c in cols], fontsize=8.2)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([c[1] for c in c_ids], fontsize=8.0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("D. 19B 局部图外最小解析对照矩阵（红格=真实物理碰撞但被 static_declared 误放）", fontsize=10.0, fontweight="bold", pad=28)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def write_output_manifest_and_sha256(out_dir: Path, input_manifest: Mapping[str, Any]) -> dict[str, Any]:
    files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json")
    )
    out_manifest = {
        "schema": "exp19_geometry_precheck_output_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "git_head": input_manifest["git_head"],
        "output_dir": (str(out_dir.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(out_dir)),
        "files": [
            {
                "path": p.relative_to(out_dir).as_posix(),
                "sha256": sha256_file(p),
                "size_bytes": int(p.stat().st_size),
            }
            for p in files
        ],
    }
    (out_dir / "output_manifest.json").write_text(
        json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    all_files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "manifest.sha256")
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in all_files]
    (out_dir / "manifest.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    verify_sha256_manifest(out_dir / "manifest.sha256")
    return out_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="exp19 全机器人碰撞球几何精度与局部图外安全证据离线预检（纯 CPU）")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="输出目录（默认自动创建 generated/experiments/exp19_geometry_precheck/<YYYYMMDD_HHMMSS>_exp19_geometry_precheck）",
    )
    args = parser.parse_args()
    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (ROOT / out_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "generated/experiments/exp19_geometry_precheck" / f"{ts}_exp19_geometry_precheck"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing non-empty output directory: {out_dir}. "
            "Pass a new directory or omit --out-dir to auto-create a fresh timestamped directory."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_and_verify_frozen_inputs()
    (out_dir / "input_manifest.json").write_text(
        json.dumps(ctx["input_manifest"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report_19a, ce_19a = run_exp19a_collision_sphere_audit(ctx)
    (out_dir / "19a_collision_sphere_fidelity.json").write_text(
        json.dumps(report_19a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "19a_miss_collision_counterexamples.json").write_text(
        json.dumps(ce_19a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report_19b, controls_19b = run_exp19b_outside_grid_audit(ctx)
    (out_dir / "19b_outside_grid_safety_audit.json").write_text(
        json.dumps(report_19b, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "19b_analytical_controls.json").write_text(
        json.dumps(controls_19b, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    viz_png = out_dir / "viz/exp19_geometry_and_oob_precheck.png"
    generate_exp19_figure(viz_png, report_19a, ce_19a, report_19b, controls_19b)

    out_manifest = write_output_manifest_and_sha256(out_dir, ctx["input_manifest"])
    print(f"EXP19_PRECHECK_OK out_dir={out_dir} files={len(out_manifest['files']) + 1}")
    probe = report_19a["codex_prior_probe_reproduction"]["reproduced_wp0_57p45mm"]
    print(
        f"  19A probe: active={probe['active_spheres']} left_finger={probe['left_finger_corner_gap_all_170_mm']}mm "
        f"right_finger={probe['right_finger_corner_gap_all_170_mm']}mm wrist={probe['wrist_link6_corner_gap_all_170_mm']}mm"
    )
    for c in ce_19a["counterexamples_and_controls"]:
        gm = c["geometry_metrics"]
        fv = c["full_verifier_verdicts"]
        print(
            f"  19A {c['case_id']}: vol={gm['exact_obb_overlap_volume_mm3']}mm3 sat={gm['obb_sat_separation_mm']}mm "
            f"sph_clr={gm['all_170_spheres_min_clearance_mm']}mm esdf_decl={fv['esdf_only_dynamic_obstacle__static_declared']['overall_status']} "
            f"static_decl={fv['same_obstacle_as_static_fixture__static_declared']['overall_status']}"
        )
    wb = report_19b["whole_robot_breakdown"]
    print(
        f"  19B whole_robot: checks={wb['n_checks_total']} cen_oob={wb['center_out_of_bounds']} "
        f"raw_ovh={wb['center_in_bounds_raw_sphere_overhang_oob']} swp_only={wb['swept_pad_only_overhang_oob']} "
        f"unk={wb['vol_unknown_in_bounds']} inc={wb['vol_map_inconsistent']} free={wb['vol_known_free']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
