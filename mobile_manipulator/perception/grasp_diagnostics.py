"""任务 3D.2：独立抓取质量分层诊断指标模块（纯观测统计，不修改默认筛选逻辑，不设 15 mm 统一硬阈值）。

核心原则：
1. 严格区分两套评价来源：
   - `compute_online_grasp_diagnostics(...)`：仅使用 `UnifiedLocalEnvironment` 中的高分辨率观测点云、
     非目标障碍点云与分离式 3D 占据栅格，严禁读取动态物体三维真值；且绝不将未观测背面直接视为空闲。
   - `compute_offline_gt_grasp_diagnostics(...)`：仅使用离线真实复合/扫描几何 `ExactObjectGeometry`
     与真值位姿，供事后归因分析与解释真实 PhysX 成败，严禁回流在线流程。
2. 覆盖任务单要求的全部 9 类独立诊断量：
   (1) 有效夹持深度（指尖探过目标前沿深度 + 夹腔内目标轴向跨度）；
   (2) 两侧指面潜在接触支撑（左右指接触点数、二维贴合面积、对称平衡度与中心偏置）；
   (3) 夹持区域点云覆盖（腔内原始点数、体密度、指面 4 mm 栅格覆盖率）；
   (4) 接触位置与表面法向量（左右接触点坐标、局部 PCA 表面法向量、对置夹角）；
   (5) 指尖与目标相对位置（指尖相对前沿/后沿/支撑面/目标顶面的高度差）；
   (6) 掌部净空（xarm_link6 OBB 到目标与障碍的最小有向净空）；
   (7) 偏心程度（3D 与水平 XY 距目标质心偏距、相对物体半径归一化偏心率）；
   (8) 接近及闭合空间（进近扫掠指体碰撞点数与净空、闭合扫掠邻物碰撞点数与净空）；
   (9) 夹持区域与进近走廊中的未知空间比例（严格保留未知语义，不把未知当自由）。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from mobile_manipulator.perception.compound_geom_eval import (
    ExactObjectGeometry,
    FINGER_BOX_HALF_XYZ_M,
    _open_finger_boxes,
    _points_to_box_signed_distance,
    signed_distance_box_to_geom,
)
from mobile_manipulator.perception.multiview_fusion import (
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
)
from mobile_manipulator.perception.unified_local_env import (
    VOXEL_OCC_STATIC,
    UnifiedLocalEnvironment,
)
from mobile_manipulator.tasks.grasp_executor_6dof import (
    FINGERTIP_Z_FROM_EEF_M,
    GraspPose6D,
    PARALLEL_FINGER_CENTER_Z_M,
    _fast_box_separation,
)

PALM_FRONT_Z_M = float(LINK6_COLLIDER_LOCAL_MAX[2])        # 0.10315 m
FINGER_BACK_Z_M = float(PARALLEL_FINGER_CENTER_Z_M - FINGER_BOX_HALF_XYZ_M[2])  # 0.09504 m
FINGER_TIP_Z_M = float(PARALLEL_FINGER_CENTER_Z_M + FINGER_BOX_HALF_XYZ_M[2])   # 0.16197 m
USABLE_FINGER_DEPTH_M = float(FINGER_TIP_Z_M - PALM_FRONT_Z_M)                   # 0.05882 m
FINGER_HALF_X_M = float(FINGER_BOX_HALF_XYZ_M[0])          # 0.01600 m
FINGER_HALF_Y_M = float(FINGER_BOX_HALF_XYZ_M[1])          # 0.015965 m


def _estimate_local_normal(
    all_pts_w: np.ndarray,
    query_center_w: np.ndarray,
    *,
    viewpoint_w: np.ndarray | None = None,
    outward_from_w: np.ndarray | None = None,
    k: int = 16,
    radius_m: float = 0.018,
) -> np.ndarray | None:
    """利用局部 kNN PCA 估计接触点处的单位表面法向量（可按相机视点或物体中心定向）。"""
    if len(all_pts_w) < 6:
        return None
    tree = cKDTree(all_pts_w)
    kk = min(int(k), len(all_pts_w))
    dists, idxs = tree.query(query_center_w, k=kk)
    dists = np.atleast_1d(dists)
    idxs = np.atleast_1d(idxs)
    nbrs = all_pts_w[idxs[dists <= max(radius_m, float(np.median(dists)) * 1.8)]]
    if len(nbrs) < 5:
        nbrs = all_pts_w[idxs[: min(8, len(idxs))]]
    if len(nbrs) < 4:
        return None
    cov = np.cov((nbrs - nbrs.mean(axis=0)).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    n = np.asarray(eigvecs[:, 0], dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-9:
        return None
    n /= norm
    if viewpoint_w is not None:
        if float(np.dot(n, viewpoint_w - query_center_w)) < 0.0:
            n = -n
    elif outward_from_w is not None:
        if float(np.dot(n, query_center_w - outward_from_w)) < 0.0:
            n = -n
    return n


def _xz_patch_area_mm2(pts_eef: np.ndarray, cell_m: float = 0.0025) -> float:
    """计算指面 (x, z) 投影的去重贴合有效面积 (mm²)。"""
    if len(pts_eef) == 0:
        return 0.0
    ix = np.floor(pts_eef[:, 0] / cell_m).astype(np.int32)
    iz = np.floor(pts_eef[:, 2] / cell_m).astype(np.int32)
    keys = np.unique(np.column_stack([ix, iz]), axis=0)
    return float(len(keys)) * ((cell_m * 1000.0) ** 2)


def _compute_common_surface_metrics(
    grasp: GraspPose6D,
    target_pts_w: np.ndarray,
    obstacle_pts_w: np.ndarray,
    *,
    floor_z_m: float,
    flipped_180: bool = False,
    target_com_w: np.ndarray | None = None,
    viewpoint_w: np.ndarray | None = None,
    static_box_specs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = (),
    contact_band_m: float = 0.006,
) -> dict[str, Any]:
    """在统一夹爪坐标系（+Z=approach, +Y=closing, 原点=xarm_link6）下计算 1~8 项几何诊断指标。"""
    R_eef = grasp.rotation_matrix(flip_180=bool(flipped_180))
    eef_w = grasp.eef_position_w()
    app_w = R_eef[:, 2]
    cls_w = R_eef[:, 1]
    gc_w = np.asarray(grasp.grasp_center_w, dtype=np.float64)
    tip_w = eef_w + app_w * FINGER_TIP_Z_M

    pre_open = float(grasp.resolved_pregrasp_opening_m())
    y_inner = 0.5 * pre_open
    y_outer = y_inner + 2.0 * FINGER_HALF_Y_M
    backoff = float(grasp.pregrasp_backoff_m)

    t_pts = np.asarray(target_pts_w, dtype=np.float64).reshape(-1, 3) if len(target_pts_w) else np.empty((0, 3))
    o_pts = np.asarray(obstacle_pts_w, dtype=np.float64).reshape(-1, 3) if len(obstacle_pts_w) else np.empty((0, 3))

    # 掌部 OBB
    palm_box = (eef_w + R_eef @ LINK6_COLLIDER_CENTER, R_eef, LINK6_COLLIDER_HALF)
    palm_vs_target_mm = (
        round(float(_points_to_box_signed_distance(t_pts, *palm_box)) * 1000.0, 2)
        if len(t_pts) > 0 else None
    )
    palm_vs_obs_mm = (
        round(float(_points_to_box_signed_distance(o_pts, *palm_box)) * 1000.0, 2)
        if len(o_pts) > 0 else None
    )
    palm_vs_static_mm = (
        round(min(float(_fast_box_separation(palm_box, sb)) for sb in static_box_specs) * 1000.0, 2)
        if static_box_specs else None
    )

    # 目标点转换到夹爪系
    if len(t_pts) > 0:
        rel_t = (t_pts - eef_w[None, :]) @ R_eef
    else:
        rel_t = np.empty((0, 3), dtype=np.float64)

    # 夹持内腔：位于掌前到指尖之间、|x|<=指半宽、|y|<=预开口半宽
    in_cav = (
        (np.abs(rel_t[:, 0]) <= FINGER_HALF_X_M + 0.001)
        & (np.abs(rel_t[:, 1]) <= y_inner + 0.001)
        & (rel_t[:, 2] >= PALM_FRONT_Z_M - 0.001)
        & (rel_t[:, 2] <= FINGER_TIP_Z_M + 0.001)
    ) if len(rel_t) > 0 else np.zeros((0,), dtype=bool)
    cav_eef = rel_t[in_cav]
    cav_w = t_pts[in_cav]

    # (1) 有效夹持深度 & (3) 夹持区域点云覆盖
    cavity_vol_cm3 = max(1e-6, (2.0 * FINGER_HALF_X_M) * pre_open * USABLE_FINGER_DEPTH_M * 1e6)
    pad_total_area_mm2 = (2.0 * FINGER_HALF_X_M * 1000.0) * (USABLE_FINGER_DEPTH_M * 1000.0)
    if len(cav_eef) >= 2:
        z_front = float(np.percentile(cav_eef[:, 2], 5))
        z_back = float(np.percentile(cav_eef[:, 2], 95))
        # 指尖超过夹腔内目标最前端表面的插入深度（物理有效夹持深度）
        fingertip_insertion_depth_mm = float(np.clip((FINGER_TIP_Z_M - z_front) * 1000.0, 0.0, USABLE_FINGER_DEPTH_M * 1000.0))
        cavity_target_z_span_mm = max(0.0, (z_back - z_front) * 1000.0)
        # 沿接近轴（相对于 grasp_center）的前后覆盖
        z_rel_gc_min_mm = (z_front - float(grasp.tcp_offset_z_m)) * 1000.0
        z_rel_gc_max_mm = (z_back - float(grasp.tcp_offset_z_m)) * 1000.0
        cav_xz_area = _xz_patch_area_mm2(cav_eef, cell_m=0.004)
        cav_xz_coverage_ratio = min(1.0, cav_xz_area / max(pad_total_area_mm2, 1.0))
    else:
        fingertip_insertion_depth_mm = 0.0
        cavity_target_z_span_mm = 0.0
        z_rel_gc_min_mm = None
        z_rel_gc_max_mm = None
        cav_xz_coverage_ratio = 0.0

    # (2) 两侧指面潜在接触支撑 & (4) 接触位置与表面法向量
    if len(cav_eef) >= 4:
        y_min = float(np.percentile(cav_eef[:, 1], 2))
        y_max = float(np.percentile(cav_eef[:, 1], 98))
        y_mid = 0.5 * (y_min + y_max)
        clamped_span_mm = max(0.0, (y_max - y_min) * 1000.0)
        lateral_offset_mm = y_mid * 1000.0

        # 左指 (+Y 侧) 贴合接触带 & 右指 (-Y 侧) 贴合接触带
        left_mask = (cav_eef[:, 1] >= max(y_max - contact_band_m, y_mid))
        right_mask = (cav_eef[:, 1] <= min(y_min + contact_band_m, y_mid))
        # 对极薄结构（如 5 mm 马克杯杯沿），允许 y_max - y_min < contact_band_m 时按中线拆两侧
        if clamped_span_mm < contact_band_m * 1000.0:
            left_mask = cav_eef[:, 1] >= y_mid
            right_mask = cav_eef[:, 1] <= y_mid

        left_eef, left_w = cav_eef[left_mask], cav_w[left_mask]
        right_eef, right_w = cav_eef[right_mask], cav_w[right_mask]

        # 对称闭合中心覆盖检查：物体是否跨过或临近夹爪对称中面 y=0（若全偏一侧且距 y=0 较远易推倒）
        crosses_symmetry_plane = bool(y_min <= 0.005 and y_max >= -0.005)
        left_area_mm2 = _xz_patch_area_mm2(left_eef, cell_m=0.0025)
        right_area_mm2 = _xz_patch_area_mm2(right_eef, cell_m=0.0025)
        bilateral_balance = float(min(left_area_mm2, right_area_mm2) / max(left_area_mm2, right_area_mm2, 1e-6))
        bilateral_z_overlap_mm = 0.0
        if len(left_eef) > 0 and len(right_eef) > 0:
            z_ov_lo = max(float(left_eef[:, 2].min()), float(right_eef[:, 2].min()))
            z_ov_hi = min(float(left_eef[:, 2].max()), float(right_eef[:, 2].max()))
            bilateral_z_overlap_mm = max(0.0, (z_ov_hi - z_ov_lo) * 1000.0)

        # 接触点中心与局部法向量
        left_pos_w = left_w.mean(axis=0) if len(left_w) > 0 else None
        right_pos_w = right_w.mean(axis=0) if len(right_w) > 0 else None
        com_ref = target_com_w if target_com_w is not None else (t_pts.mean(axis=0) if len(t_pts) > 0 else None)
        n_left = (
            _estimate_local_normal(t_pts, left_pos_w, viewpoint_w=viewpoint_w, outward_from_w=com_ref)
            if left_pos_w is not None else None
        )
        n_right = (
            _estimate_local_normal(t_pts, right_pos_w, viewpoint_w=viewpoint_w, outward_from_w=com_ref)
            if right_pos_w is not None else None
        )
        left_cos = abs(float(np.dot(n_left, cls_w))) if n_left is not None else None
        right_cos = abs(float(np.dot(n_right, cls_w))) if n_right is not None else None
        antipodal_angles = [
            math.degrees(math.acos(float(np.clip(c, 0.0, 1.0))))
            for c in (left_cos, right_cos) if c is not None
        ]
        mean_antipodal_err_deg = round(float(np.mean(antipodal_angles)), 2) if antipodal_angles else None
        has_bilateral_support = bool(len(left_eef) >= 3 and len(right_eef) >= 3 and clamped_span_mm >= 1.5)
    else:
        clamped_span_mm = 0.0
        lateral_offset_mm = None
        crosses_symmetry_plane = False
        left_eef = np.empty((0, 3))
        right_eef = np.empty((0, 3))
        left_area_mm2 = 0.0
        right_area_mm2 = 0.0
        bilateral_balance = 0.0
        bilateral_z_overlap_mm = 0.0
        left_pos_w = None
        right_pos_w = None
        n_left = None
        n_right = None
        left_cos = None
        right_cos = None
        mean_antipodal_err_deg = None
        has_bilateral_support = False

    # (5) 指尖与目标相对位置
    tip_above_floor_mm = round((float(tip_w[2]) - float(floor_z_m)) * 1000.0, 2)
    if len(t_pts) > 0:
        t_z_min_eef = float(np.percentile(rel_t[:, 2], 2))
        t_z_max_eef = float(np.percentile(rel_t[:, 2], 98))
        tip_past_global_front_mm = round((FINGER_TIP_Z_M - t_z_min_eef) * 1000.0, 2)
        tip_past_global_back_mm = round((FINGER_TIP_Z_M - t_z_max_eef) * 1000.0, 2)
        target_top_z_w = float(np.percentile(t_pts[:, 2], 99))
        tip_below_target_top_mm = round((target_top_z_w - float(tip_w[2])) * 1000.0, 2)
        gc_height_above_floor_mm = round((float(gc_w[2]) - float(floor_z_m)) * 1000.0, 2)
    else:
        tip_past_global_front_mm = None
        tip_past_global_back_mm = None
        tip_below_target_top_mm = None
        gc_height_above_floor_mm = round((float(gc_w[2]) - float(floor_z_m)) * 1000.0, 2)

    # (7) 偏心程度（相对目标质心/中心）
    ref_center = target_com_w if target_com_w is not None else (np.median(t_pts, axis=0) if len(t_pts) > 0 else None)
    if ref_center is not None and len(t_pts) > 0:
        diff_c = gc_w - ref_center
        ecc_3d_mm = round(float(np.linalg.norm(diff_c)) * 1000.0, 2)
        ecc_xy_mm = round(float(math.hypot(float(diff_c[0]), float(diff_c[1]))) * 1000.0, 2)
        ecc_z_mm = round(float(diff_c[2]) * 1000.0, 2)
        obj_rad = max(0.015, float(np.percentile(np.linalg.norm(t_pts - ref_center[None, :], axis=1), 95)))
        ecc_norm = round(float(np.linalg.norm(diff_c)) / obj_rad, 3)
    else:
        ecc_3d_mm = None
        ecc_xy_mm = None
        ecc_z_mm = None
        ecc_norm = None

    # (8) 接近与闭合空间碰撞诊断（不截断、全部量化）
    approach_finger_target_hits = 0
    approach_finger_obs_hits = 0
    approach_min_finger_target_mm = None
    approach_min_finger_obs_mm = None
    approach_min_finger_static_mm = None
    for frac in np.linspace(1.0, 0.0, 5):
        eef_s = eef_w - float(frac) * backoff * app_w
        f_l, f_r = _open_finger_boxes(eef_s, R_eef, pre_open)
        if len(t_pts) > 0:
            rel_s = (t_pts - eef_s[None, :]) @ R_eef
            in_fb = (
                (np.abs(rel_s[:, 0]) <= FINGER_HALF_X_M + 0.001)
                & (rel_s[:, 2] >= FINGER_BACK_Z_M - 0.001) & (rel_s[:, 2] <= FINGER_TIP_Z_M + 0.001)
                & (np.abs(rel_s[:, 1]) >= y_inner + 0.001) & (np.abs(rel_s[:, 1]) <= y_outer + 0.001)
            )
            approach_finger_target_hits = max(approach_finger_target_hits, int(in_fb.sum()))
            d_ft = min(
                float(_points_to_box_signed_distance(t_pts, *f_l)),
                float(_points_to_box_signed_distance(t_pts, *f_r)),
            ) * 1000.0
            approach_min_finger_target_mm = d_ft if approach_min_finger_target_mm is None else min(approach_min_finger_target_mm, d_ft)
        if len(o_pts) > 0:
            rel_so = (o_pts - eef_s[None, :]) @ R_eef
            in_fbo = (
                (np.abs(rel_so[:, 0]) <= FINGER_HALF_X_M + 0.001)
                & (rel_so[:, 2] >= FINGER_BACK_Z_M - 0.001) & (rel_so[:, 2] <= FINGER_TIP_Z_M + 0.001)
                & (np.abs(rel_so[:, 1]) >= y_inner + 0.001) & (np.abs(rel_so[:, 1]) <= y_outer + 0.001)
            )
            approach_finger_obs_hits = max(approach_finger_obs_hits, int(in_fbo.sum()))
            d_fo = min(
                float(_points_to_box_signed_distance(o_pts, *f_l)),
                float(_points_to_box_signed_distance(o_pts, *f_r)),
            ) * 1000.0
            approach_min_finger_obs_mm = d_fo if approach_min_finger_obs_mm is None else min(approach_min_finger_obs_mm, d_fo)
        if static_box_specs:
            d_fs = min(
                min(float(_fast_box_separation(f_l, sb)), float(_fast_box_separation(f_r, sb)))
                for sb in static_box_specs
            ) * 1000.0
            approach_min_finger_static_mm = d_fs if approach_min_finger_static_mm is None else min(approach_min_finger_static_mm, d_fs)

    # 闭合扫掠空间内非目标障碍物点数与最小净空
    closing_box = (
        eef_w + R_eef @ np.array([0.0, 0.0, PARALLEL_FINGER_CENTER_Z_M], dtype=np.float64),
        R_eef,
        np.array([FINGER_HALF_X_M, y_outer, FINGER_BOX_HALF_XYZ_M[2]], dtype=np.float64),
    )
    closing_obs_hits = 0
    closing_obs_min_clearance_mm = None
    if len(o_pts) > 0:
        rel_o = (o_pts - eef_w[None, :]) @ R_eef
        in_cl_o = (
            (np.abs(rel_o[:, 0]) <= FINGER_HALF_X_M + 0.002)
            & (rel_o[:, 2] >= FINGER_BACK_Z_M - 0.002) & (rel_o[:, 2] <= FINGER_TIP_Z_M + 0.002)
            & (np.abs(rel_o[:, 1]) <= y_outer + 0.002)
        )
        closing_obs_hits = int(in_cl_o.sum())
        closing_obs_min_clearance_mm = round(float(_points_to_box_signed_distance(o_pts, *closing_box)) * 1000.0, 2)

    return dict(
        # 1. 有效夹持深度
        effective_clamping_depth_mm=round(fingertip_insertion_depth_mm, 2),
        cavity_target_z_span_mm=round(cavity_target_z_span_mm, 2),
        cavity_z_rel_gc_min_mm=(round(z_rel_gc_min_mm, 2) if z_rel_gc_min_mm is not None else None),
        cavity_z_rel_gc_max_mm=(round(z_rel_gc_max_mm, 2) if z_rel_gc_max_mm is not None else None),
        # 2. 两侧指面潜在接触支撑
        has_bilateral_support=has_bilateral_support,
        clamped_span_width_mm=round(clamped_span_mm, 2),
        lateral_center_offset_mm=(round(lateral_offset_mm, 2) if lateral_offset_mm is not None else None),
        crosses_symmetry_plane=crosses_symmetry_plane,
        left_contact_points=int(len(left_eef)),
        right_contact_points=int(len(right_eef)),
        left_contact_area_mm2=round(left_area_mm2, 1),
        right_contact_area_mm2=round(right_area_mm2, 1),
        bilateral_support_balance=round(bilateral_balance, 3),
        bilateral_z_overlap_mm=round(bilateral_z_overlap_mm, 2),
        # 3. 夹持区域点云覆盖
        cavity_target_points=int(len(cav_eef)),
        cavity_point_density_per_cm3=round(float(len(cav_eef)) / cavity_vol_cm3, 2),
        cavity_pad_xz_coverage_ratio=round(cav_xz_coverage_ratio, 3),
        # 4. 接触位置与表面法向量
        left_contact_pos_w=([round(float(v), 5) for v in left_pos_w] if left_pos_w is not None else None),
        right_contact_pos_w=([round(float(v), 5) for v in right_pos_w] if right_pos_w is not None else None),
        left_normal_w=([round(float(v), 4) for v in n_left] if n_left is not None else None),
        right_normal_w=([round(float(v), 4) for v in n_right] if n_right is not None else None),
        left_antipodal_cos=(round(left_cos, 3) if left_cos is not None else None),
        right_antipodal_cos=(round(right_cos, 3) if right_cos is not None else None),
        mean_antipodal_angle_err_deg=mean_antipodal_err_deg,
        # 5. 指尖与目标相对位置
        fingertip_above_floor_mm=tip_above_floor_mm,
        fingertip_past_global_front_mm=tip_past_global_front_mm,
        fingertip_past_global_back_mm=tip_past_global_back_mm,
        fingertip_below_target_top_mm=tip_below_target_top_mm,
        grasp_center_above_floor_mm=gc_height_above_floor_mm,
        # 6. 掌部净空
        palm_vs_target_clearance_mm=palm_vs_target_mm,
        palm_vs_obstacle_clearance_mm=palm_vs_obs_mm,
        palm_vs_static_clearance_mm=palm_vs_static_mm,
        # 7. 偏心程度
        eccentricity_3d_mm=ecc_3d_mm,
        eccentricity_xy_mm=ecc_xy_mm,
        eccentricity_z_mm=ecc_z_mm,
        eccentricity_normalized=ecc_norm,
        # 8. 接近与闭合空间
        approach_finger_target_hits=int(approach_finger_target_hits),
        approach_finger_obstacle_hits=int(approach_finger_obs_hits),
        approach_min_finger_target_clearance_mm=(
            round(approach_min_finger_target_mm, 2) if approach_min_finger_target_mm is not None else None
        ),
        approach_min_finger_obstacle_clearance_mm=(
            round(approach_min_finger_obs_mm, 2) if approach_min_finger_obs_mm is not None else None
        ),
        approach_min_finger_static_clearance_mm=(
            round(approach_min_finger_static_mm, 2) if approach_min_finger_static_mm is not None else None
        ),
        closing_sweep_obstacle_hits=int(closing_obs_hits),
        closing_sweep_obstacle_clearance_mm=closing_obs_min_clearance_mm,
        # 补充姿态角（供直观归因：俯仰角/接近仰角）
        approach_pitch_from_down_deg=round(math.degrees(math.acos(float(np.clip(-app_w[2], -1.0, 1.0)))), 2),
        approach_horizontal_cos=round(float(math.hypot(float(app_w[0]), float(app_w[1]))), 3),
    )


def compute_online_grasp_diagnostics(
    grasp: GraspPose6D,
    env: UnifiedLocalEnvironment,
    *,
    flipped_180: bool = False,
) -> dict[str, Any]:
    """严格纯在线诊断（使用高分辨率观测点云 + 分离式 3D 占据栅格，绝不将未观测面当自由空间）。"""
    t_pts_w = env.get_target_points(frame='world', resolution_m=None)
    o_pts_w = env.get_obstacle_points(frame='world', resolution_m=None, carve_free_space=True)
    cam_pos = env.view_records[-1].T_world_optical[:3, 3] if env.view_records else None

    static_boxes = []
    for sh in env.static_fixture_shapes:
        if 'local_min' in sh and 'local_max' in sh:
            lo = np.asarray(sh['local_min'], dtype=np.float64)
            hi = np.asarray(sh['local_max'], dtype=np.float64)
            static_boxes.append((0.5 * (lo + hi), np.eye(3, dtype=np.float64), 0.5 * (hi - lo)))

    diag = _compute_common_surface_metrics(
        grasp,
        t_pts_w,
        o_pts_w,
        floor_z_m=env.floor_z_m,
        flipped_180=flipped_180,
        target_com_w=None,
        viewpoint_w=cam_pos,
        static_box_specs=static_boxes,
    )
    diag['diagnostic_source'] = 'online_observable'

    # (9) 夹持区域、进近走廊与掌部区域的未知空间比例（基于分离式五态占据栅格）
    R_eef = grasp.rotation_matrix(flip_180=bool(flipped_180))
    eef_w = grasp.eef_position_w()
    pre_open = float(grasp.resolved_pregrasp_opening_m())
    y_inner = 0.5 * pre_open

    # 在夹持内腔均匀采样 5×7×7 = 245 点
    xs = np.linspace(-FINGER_HALF_X_M, FINGER_HALF_X_M, 5)
    ys = np.linspace(-y_inner, y_inner, 7)
    zs = np.linspace(PALM_FRONT_Z_M, FINGER_TIP_Z_M, 7)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    cav_local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    cav_world = eef_w[None, :] + cav_local @ R_eef.T
    st_cav = env.query_occupancy(cav_world, frame='world', detailed=True)

    # 进近走廊采样（从 pregrasp 到 grasp 的指体外部及内腔）
    app_zs = np.linspace(PALM_FRONT_Z_M - float(grasp.pregrasp_backoff_m), FINGER_TIP_Z_M, 8)
    app_ys = np.linspace(-(y_inner + 2.0 * FINGER_HALF_Y_M), +(y_inner + 2.0 * FINGER_HALF_Y_M), 7)
    ax, ay, az = np.meshgrid(xs, app_ys, app_zs, indexing='ij')
    app_local = np.column_stack([ax.ravel(), ay.ravel(), az.ravel()])
    app_world = eef_w[None, :] + app_local @ R_eef.T
    st_app = env.query_occupancy(app_world, frame='world', detailed=True)

    # 掌部占据采样
    px = np.linspace(float(LINK6_COLLIDER_CENTER[0] - LINK6_COLLIDER_HALF[0]), float(LINK6_COLLIDER_CENTER[0] + LINK6_COLLIDER_HALF[0]), 4)
    py = np.linspace(float(LINK6_COLLIDER_CENTER[1] - LINK6_COLLIDER_HALF[1]), float(LINK6_COLLIDER_CENTER[1] + LINK6_COLLIDER_HALF[1]), 4)
    pz = np.linspace(float(LINK6_COLLIDER_CENTER[2] - LINK6_COLLIDER_HALF[2]), float(LINK6_COLLIDER_CENTER[2] + LINK6_COLLIDER_HALF[2]), 4)
    ppx, ppy, ppz = np.meshgrid(px, py, pz, indexing='ij')
    palm_world = eef_w[None, :] + np.column_stack([ppx.ravel(), ppy.ravel(), ppz.ravel()]) @ R_eef.T
    st_palm = env.query_occupancy(palm_world, frame='world', detailed=True)

    # 区分夹腔左侧 (+Y) 与右侧 (-Y) 未知比例，显式标出“单侧未观测≠不存在”
    cav_left_st = st_cav[cav_local[:, 1] > 0.002]
    cav_right_st = st_cav[cav_local[:, 1] < -0.002]

    def _ratio(arr: np.ndarray, val: np.uint8) -> float:
        return round(float((arr == val).sum()) / max(1, len(arr)), 4)

    diag.update(dict(
        cavity_unknown_ratio=_ratio(st_cav, VOXEL_UNKNOWN),
        cavity_known_free_ratio=_ratio(st_cav, VOXEL_FREE),
        cavity_occ_target_ratio=_ratio(st_cav, VOXEL_OCC_TARGET),
        cavity_occ_dynamic_obs_ratio=_ratio(st_cav, VOXEL_OCC_OBSTACLE),
        cavity_occ_static_ratio=_ratio(st_cav, VOXEL_OCC_STATIC),
        cavity_left_unknown_ratio=_ratio(cav_left_st, VOXEL_UNKNOWN),
        cavity_right_unknown_ratio=_ratio(cav_right_st, VOXEL_UNKNOWN),
        approach_corridor_unknown_ratio=_ratio(st_app, VOXEL_UNKNOWN),
        approach_corridor_known_free_ratio=_ratio(st_app, VOXEL_FREE),
        approach_corridor_dynamic_obs_ratio=_ratio(st_app, VOXEL_OCC_OBSTACLE),
        approach_corridor_static_ratio=_ratio(st_app, VOXEL_OCC_STATIC),
        palm_zone_unknown_ratio=_ratio(st_palm, VOXEL_UNKNOWN),
        observation_uncertainty_note=(
            'high_cavity_unknown_do_not_assume_empty'
            if _ratio(st_cav, VOXEL_UNKNOWN) >= 0.35
            else 'moderate_or_low_cavity_unknown'
        ),
    ))
    return diag


def compute_offline_gt_grasp_diagnostics(
    grasp: GraspPose6D,
    *,
    gt_target_geom: ExactObjectGeometry,
    T_world_gt_target: np.ndarray,
    floor_z_m: float,
    gt_neighbor_geoms_and_poses: Sequence[tuple[ExactObjectGeometry, np.ndarray]] = (),
    static_box_specs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = (),
    flipped_180: bool = False,
) -> dict[str, Any]:
    """严格离线真值诊断（基于精确扫描网格/复合原语与真值位姿，仅用于事后分析，严禁在线回流）。"""
    R_o = T_world_gt_target[:3, :3]
    p_o = T_world_gt_target[:3, 3]
    gt_pts_w = gt_target_geom.surface_points @ R_o.T + p_o[None, :]
    com_w = p_o + R_o @ (0.5 * (gt_target_geom.aabb_min + gt_target_geom.aabb_max))

    obs_chunks = []
    for ng, nT in gt_neighbor_geoms_and_poses:
        obs_chunks.append(ng.surface_points @ nT[:3, :3].T + nT[:3, 3][None, :])
    obs_pts_w = np.vstack(obs_chunks) if obs_chunks else np.empty((0, 3), dtype=np.float64)

    diag = _compute_common_surface_metrics(
        grasp,
        gt_pts_w,
        obs_pts_w,
        floor_z_m=floor_z_m,
        flipped_180=flipped_180,
        target_com_w=com_w,
        viewpoint_w=None,
        static_box_specs=static_box_specs,
    )
    # 补充精确有向距离（掌部/指体到真实复合几何体）
    R_eef = grasp.rotation_matrix(flip_180=bool(flipped_180))
    eef_w = grasp.eef_position_w()
    palm_box = (eef_w + R_eef @ LINK6_COLLIDER_CENTER, R_eef, LINK6_COLLIDER_HALF)
    diag['gt_palm_vs_target_exact_clearance_mm'] = round(
        float(signed_distance_box_to_geom(palm_box, gt_target_geom, T_world_gt_target)) * 1000.0, 2
    )
    diag['diagnostic_source'] = 'offline_gt_exact_geom'
    diag['gt_geom_kind'] = str(gt_target_geom.geom_kind)
    return diag
