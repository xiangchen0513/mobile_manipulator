"""单帧/多视角纯在线点云清理、障碍体聚类、圆柱/长方体几何拟合与有限指长有效宽度计算。

主实现拆自原 `perception/observed_grasp_candidates.py`，与抓取候选生成和规划解耦，零 `tasks` 反向依赖。
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import label as cc_label
from scipy.spatial import ConvexHull

from mobile_manipulator.contracts.gripper_geometry import (
    FINGER_PAD_BACK_Z_M,
    FINGER_PAD_HALF_WIDTH_X_M,
    FINGERTIP_Z_FROM_EEF_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
    LINK6_COLLIDER_LOCAL_MIN,
)
from mobile_manipulator.contracts.math_utils import build_grasp_rotation, pose_matrix
from mobile_manipulator.contracts.online_geometry import (
    EstimatedObjectSpec,
    SingleViewGeometryEstimate,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import target_class_to_shape_family
from mobile_manipulator.scene.usd_collision_validator import (
    _fast_box_separation,
    build_observed_box_shape,
)

# 预生成 3x3x3 = 27 个 link6 局部采样点（用于单帧射线三态可见性分类）
_G3 = np.linspace(-0.85, 0.85, 3)
_PALM_SAMPLE_GRID_LOCAL = np.array(
    [[LINK6_COLLIDER_CENTER[0] + sx * LINK6_COLLIDER_HALF[0],
      LINK6_COLLIDER_CENTER[1] + sy * LINK6_COLLIDER_HALF[1],
      LINK6_COLLIDER_CENTER[2] + sz * LINK6_COLLIDER_HALF[2]]
     for sx in _G3 for sy in _G3 for sz in _G3],
    dtype=np.float64,
)


def extract_m2b1_instance_masks(
    frame,
    target_prim_prefix: str,
    *,
    robot_prefix: str = '/World/Robot',
    fixture_prefixes: tuple[str, ...] = ('/World/Scene/Table', '/World/Scene/ShelfTop', '/World/Scene/Shelf', '/World/Ground'),
) -> tuple[np.ndarray, np.ndarray]:
    """从 M2B-1 RGBDFrame 的 instance_id_segmentation_fast 中提取：
    - target_mask (H, W) bool：目标实例像素掩膜
    - obstacle_mask (H, W) bool：非目标、非机器人、非已知静态固定结构的其他前景物体像素掩膜
    注意：仅返回 2D 像素掩膜，绝不暴露任何 3D 位姿或物体尺寸。
    """
    if frame.instance_id_mask is None or frame.instance_id_to_labels is None:
        raise RuntimeError(
            'RGBDFrame missing instance_id_mask/instance_id_to_labels; enable '
            'extra_data_types=("instance_id_segmentation_fast",) in WristCameraConfig for M2B-1.'
        )
    seg = frame.instance_id_mask
    id_map = frame.instance_id_to_labels
    target_ids: list[int] = []
    obstacle_ids: list[int] = []
    for seg_id, label_path in id_map.items():
        if not label_path or label_path in ('BACKGROUND', 'UNLABELLED', 'INVALID'):
            continue
        if label_path.startswith(target_prim_prefix):
            target_ids.append(seg_id)
        elif label_path.startswith(robot_prefix) or any(label_path.startswith(fp) for fp in fixture_prefixes):
            continue
        elif label_path.startswith('/World/Scene/'):
            obstacle_ids.append(seg_id)

    target_mask = np.isin(seg, target_ids) if target_ids else np.zeros(seg.shape, dtype=bool)
    obstacle_mask = np.isin(seg, obstacle_ids) if obstacle_ids else np.zeros(seg.shape, dtype=bool)
    return target_mask, obstacle_mask


# ---------------------------------------------------------------------------
# 2. 点云清洗与障碍物聚类重建（纯 CPU NumPy/SciPy）
# ---------------------------------------------------------------------------

def _clean_workspace_points(
    points_w: np.ndarray,
    *,
    table_height_m: float = 0.50,
    z_min_offset_m: float = 0.004,
    roi_min: tuple[float, float, float] = (0.82, -0.55, 0.49),
    roi_max: tuple[float, float, float] = (1.42, 0.55, 0.92),
    max_points: int = 2500,
) -> np.ndarray:
    if points_w.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    pts = np.asarray(points_w, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        return pts
    lo = np.array([roi_min[0], roi_min[1], max(roi_min[2], table_height_m + z_min_offset_m)], dtype=np.float64)
    hi = np.asarray(roi_max, dtype=np.float64)
    keep = ((pts >= lo) & (pts <= hi)).all(axis=1)
    pts = pts[keep]
    if len(pts) < 8:
        return pts
    # 轻量 MAD 离群飞点剔除（抑制深度边界毛刺）
    med = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - med, axis=1)
    mad = float(np.median(np.abs(dist - np.median(dist))))
    thresh = max(0.06, float(np.median(dist)) + 3.5 * max(mad, 0.008))
    pts = pts[dist <= thresh]
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
        pts = pts[idx]
    return pts


def cluster_observed_obstacles(
    obstacle_points_w: np.ndarray,
    *,
    table_height_m: float = 0.50,
    cell_m: float = 0.015,
    min_cluster_points: int = 25,
    padding_xy_m: float = 0.006,
    padding_z_top_m: float = 0.006,
) -> list[dict]:
    """仅从观测到的非目标前景点云聚类重建障碍物 AABB 列表（无任何真值障碍位姿/尺寸）。"""
    pts = _clean_workspace_points(
        obstacle_points_w,
        table_height_m=table_height_m,
        z_min_offset_m=0.012,
        max_points=4000,
    )
    if len(pts) < min_cluster_points:
        return []

    xy_min = pts[:, :2].min(axis=0)
    ij = np.floor((pts[:, :2] - xy_min) / cell_m).astype(np.int32)
    nx = int(ij[:, 0].max()) + 1
    ny = int(ij[:, 1].max()) + 1
    if nx <= 0 or ny <= 0 or nx * ny > 250000:
        return []
    occ = np.zeros((nx, ny), dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    labels_grid, n_comp = cc_label(occ)
    pt_comp = labels_grid[ij[:, 0], ij[:, 1]]

    shapes: list[dict] = []
    for cid in range(1, n_comp + 1):
        sub = pts[pt_comp == cid]
        if len(sub) < min_cluster_points:
            continue
        lo = np.percentile(sub, 2, axis=0)
        hi = np.percentile(sub, 98, axis=0)
        lo_box = (float(lo[0] - padding_xy_m), float(lo[1] - padding_xy_m), float(table_height_m))
        hi_box = (float(hi[0] + padding_xy_m), float(hi[1] + padding_xy_m), float(max(hi[2] + padding_z_top_m, table_height_m + 0.02)))
        shapes.append(build_observed_box_shape(f'cluster_{len(shapes)}', lo_box, hi_box))
    return shapes


# ---------------------------------------------------------------------------
# 3. 规则刚体单帧几何拟合（圆柱圆弧拟合 + 长方体多面/OBB 拟合）
# ---------------------------------------------------------------------------

def _algebraic_circle_fit(xy: np.ndarray) -> tuple[float, float, float] | None:
    """最小二乘 2D 圆拟合：x^2 + y^2 + a x + b y + c = 0 -> (cx, cy, r)。"""
    if len(xy) < 3:
        return None
    mu = xy.mean(axis=0)
    p = xy - mu
    A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p), dtype=np.float64)])
    b = -(p[:, 0] ** 2 + p[:, 1] ** 2)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3 or not np.isfinite(sol).all():
        return None
    cx = -0.5 * float(sol[0])
    cy = -0.5 * float(sol[1])
    r2 = cx * cx + cy * cy - float(sol[2])
    if r2 <= 1e-8 or not math.isfinite(r2):
        return None
    return cx + float(mu[0]), cy + float(mu[1]), math.sqrt(r2)


def _refine_circle_gn(xy: np.ndarray, cx: float, cy: float, r: float, *, iters: int = 12) -> tuple[float, float, float]:
    """几何距离最小化 Gauss-Newton 2D 圆精修（Huber 加权抗边界离群点）。"""
    c = np.array([cx, cy], dtype=np.float64)
    rad = float(r)
    for _ in range(iters):
        diff = xy - c
        d = np.linalg.norm(diff, axis=1)
        valid = d > 1e-7
        if valid.sum() < 5:
            break
        diff = diff[valid]
        d = d[valid]
        res = d - rad
        # Huber 权重（delta = 3 mm）
        delta = 0.003
        w = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-9))
        J = np.column_stack([-diff[:, 0] / d, -diff[:, 1] / d, -np.ones(len(d), dtype=np.float64)])
        JW = J * w[:, None]
        H = JW.T @ J + 1e-7 * np.eye(3)
        g = JW.T @ res
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        c += step[:2]
        rad = float(np.clip(rad + step[2], 0.010, 0.100))
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return float(c[0]), float(c[1]), float(rad)


def _angular_arc_span_deg(xy: np.ndarray, cx: float, cy: float) -> float:
    """计算点集围绕圆心 (cx, cy) 的真实连续圆弧覆盖跨度（度，= 360° - 最大空隙角）。"""
    if len(xy) < 2:
        return 0.0
    ang = np.sort(np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx))
    diffs = np.diff(ang)
    wrap_gap = (2.0 * math.pi) - float(ang[-1] - ang[0])
    max_gap = max(float(np.max(diffs)), wrap_gap)
    return float(np.clip(math.degrees(2.0 * math.pi - max_gap), 0.0, 360.0))


def _fit_cylinder_single_view(
    pts: np.ndarray,
    cam_pos_w: np.ndarray,
    *,
    table_height_m: float,
    base_meta: dict,
) -> SingleViewGeometryEstimate:
    z_top = float(np.percentile(pts[:, 2], 98))
    z_bot = float(np.percentile(pts[:, 2], 2))
    est_h = max(0.020, z_top - table_height_m)
    bottom_vis = float(np.clip(1.0 - (z_bot - table_height_m) / max(est_h, 0.02), 0.0, 1.0))

    top_pts = pts[pts[:, 2] >= z_top - 0.008]
    side_pts = pts[(pts[:, 2] >= table_height_m + 0.010) & (pts[:, 2] <= z_top - 0.008)]
    top_visible = len(top_pts) >= 18 and float(np.linalg.norm(top_pts[:, :2].max(0) - top_pts[:, :2].min(0))) >= 0.020

    # 若低平/全侧面视角无顶面，或仅见极少侧面点时做好显式降级
    fit_pts_xy = side_pts[:, :2] if len(side_pts) >= 20 else pts[:, :2]
    if len(fit_pts_xy) < 20:
        return SingleViewGeometryEstimate(
            valid=False, failure_reason='insufficient_cylinder_points', est_shape='cylinder',
            top_face_visible=top_visible, bottom_visible_ratio=bottom_vis, **base_meta,
        )

    # 先按角度/空间均匀子采样最多 400 点供 RANSAC 快速拟合
    if len(fit_pts_xy) > 400:
        sub = fit_pts_xy[np.linspace(0, len(fit_pts_xy) - 1, 400, dtype=np.int64)]
    else:
        sub = fit_pts_xy

    rng = np.random.default_rng(0)
    arc_mid = np.median(sub, axis=0)
    ray_xy = arc_mid - cam_pos_w[:2]
    ray_norm = float(np.linalg.norm(ray_xy))
    ray_dir = ray_xy / ray_norm if ray_norm > 1e-6 else np.array([1.0, 0.0])

    # 数值合理性边界（仅防病态圆弧发散，非真实物体尺寸先验）
    R_MIN_M, R_MAX_M = 0.014, 0.065
    INLIER_TOL_M = 0.0035

    best_model = None
    best_score = -1.0
    n_sub = len(sub)
    # 1) 初始全量代数拟合候选
    init_cands = []
    alg = _algebraic_circle_fit(sub)
    if alg is not None:
        init_cands.append(alg)
    # 2) RANSAC 3 点圆拟合（抗局部边缘/遮挡飞点）
    for _ in range(90):
        idx = rng.choice(n_sub, size=3, replace=False)
        cand = _algebraic_circle_fit(sub[idx])
        if cand is not None:
            init_cands.append(cand)

    for cx, cy, r in init_cands:
        if not (R_MIN_M <= r <= R_MAX_M):
            continue
        # 相机射线一致性：圆柱中心必须在可见前表面的相机背侧（允许俯视顶面中心接近 arc_mid）
        if float(np.dot(np.array([cx, cy]) - arc_mid, ray_dir)) < -0.010:
            continue
        d = np.abs(np.linalg.norm(sub - np.array([cx, cy]), axis=1) - r)
        inl = d <= INLIER_TOL_M
        n_inl = int(inl.sum())
        if n_inl < 12:
            continue
        rms = float(np.sqrt(np.mean(d[inl] ** 2)))
        score = n_inl - 120.0 * rms
        if score > best_score:
            best_score = score
            best_model = (cx, cy, r, inl)

    if best_model is None:
        # 尝试用顶面圆盘边界恢复（例如近正上方仅见圆盖时）
        if top_visible and len(top_pts) >= 20:
            t_lo = np.percentile(top_pts[:, :2], 3, axis=0)
            t_hi = np.percentile(top_pts[:, :2], 97, axis=0)
            t_ext = t_hi - t_lo
            if min(t_ext) >= 0.025 and max(t_ext) <= 0.12:
                cx, cy = 0.5 * (t_lo + t_hi)
                r = 0.25 * float(t_ext[0] + t_ext[1])
                diam = 2.0 * r
                return SingleViewGeometryEstimate(
                    valid=True, failure_reason='ok_top_cap_fallback', est_shape='cylinder',
                    est_center_w=(float(cx), float(cy), float(table_height_m + 0.5 * est_h)),
                    est_size_xyz=(float(diam), float(diam), float(est_h)),
                    est_yaw_rad=0.0,
                    visible_face_count=1,
                    top_face_visible=True,
                    arc_span_deg=360.0,
                    fit_residual_mm=3.5,
                    inlier_ratio=0.80,
                    bottom_visible_ratio=bottom_vis,
                    geometry_uncertain=True,
                    center_uncertainty_m=0.012,
                    width_uncertainty_m=0.010,
                    **base_meta,
                )
        return SingleViewGeometryEstimate(
            valid=False, failure_reason='cylinder_fit_failed', est_shape='cylinder',
            top_face_visible=top_visible, bottom_visible_ratio=bottom_vis, **base_meta,
        )

    cx0, cy0, r0, inl0 = best_model
    cx, cy, r = _refine_circle_gn(sub[inl0], cx0, cy0, r0)
    # 若精修后发散，退回 RANSAC 最佳初值
    if not (R_MIN_M <= r <= R_MAX_M) or float(np.dot(np.array([cx, cy]) - arc_mid, ray_dir)) < -0.012:
        cx, cy, r = cx0, cy0, r0

    # 用全部侧面点评估真实拟合残差、内点率与圆弧跨度
    d_all = np.abs(np.linalg.norm(fit_pts_xy - np.array([cx, cy]), axis=1) - r)
    inl_all = d_all <= 0.004
    inlier_ratio = float(inl_all.mean())
    rms_mm = float(np.sqrt(np.mean(d_all[inl_all] ** 2)) * 1000.0) if inl_all.any() else 99.0
    arc_span_deg = _angular_arc_span_deg(fit_pts_xy[inl_all] if inl_all.sum() >= 6 else fit_pts_xy, cx, cy)

    # 显式识别极窄圆弧（例如被前置挡板遮到只剩一条细缝）：拒绝强行编造完整圆柱！
    if arc_span_deg < 28.0:
        return SingleViewGeometryEstimate(
            valid=False, failure_reason=f'cylinder_arc_too_narrow({arc_span_deg:.1f}deg)',
            est_shape='cylinder',
            visible_face_count=int(len(side_pts) >= 20) + int(top_visible),
            top_face_visible=top_visible,
            arc_span_deg=round(arc_span_deg, 1),
            fit_residual_mm=round(rms_mm, 2),
            inlier_ratio=round(inlier_ratio, 3),
            bottom_visible_ratio=round(bottom_vis, 3),
            geometry_uncertain=True,
            center_uncertainty_m=0.050,
            width_uncertainty_m=0.035,
            **base_meta,
        )

    # 若同时看到顶面，用顶面质心轻度交叉检验/抑制狭窄圆弧半径漂移
    if top_visible and len(top_pts) >= 20:
        t_lo = np.percentile(top_pts[:, :2], 5, axis=0)
        t_hi = np.percentile(top_pts[:, :2], 95, axis=0)
        t_span = float(max(t_hi - t_lo))
        if arc_span_deg < 70.0 and 0.025 <= t_span <= 0.11:
            # 窄弧时顶面跨度可作为半径合理性约束
            r = float(np.clip(r, 0.35 * t_span, 0.70 * t_span))

    # 几何不确定度建模（圆弧越窄、残差越大、底部遮挡越严重，不确定度越高）
    near_bound = (r <= R_MIN_M + 0.002) or (r >= R_MAX_M - 0.003)
    uncertain = bool(arc_span_deg < 70.0 or inlier_ratio < 0.60 or rms_mm > 2.8 or near_bound or base_meta['mask_touches_border'])
    arc_factor = max(0.0, (110.0 - arc_span_deg) / 110.0)
    center_unc = float(np.clip(0.003 + 0.024 * arc_factor + 0.002 * rms_mm, 0.003, 0.050))
    width_unc = float(np.clip(0.003 + 0.022 * arc_factor + 0.002 * rms_mm, 0.003, 0.040))
    diam = 2.0 * r

    return SingleViewGeometryEstimate(
        valid=True,
        failure_reason='ok',
        est_shape='cylinder',
        est_center_w=(float(cx), float(cy), float(table_height_m + 0.5 * est_h)),
        est_size_xyz=(float(diam), float(diam), float(est_h)),
        est_yaw_rad=0.0,
        visible_face_count=int(len(side_pts) >= 20) + int(top_visible),
        top_face_visible=top_visible,
        arc_span_deg=round(arc_span_deg, 1),
        fit_residual_mm=round(rms_mm, 2),
        inlier_ratio=round(inlier_ratio, 3),
        bottom_visible_ratio=round(bottom_vis, 3),
        geometry_uncertain=uncertain,
        center_uncertainty_m=round(center_unc, 4),
        width_uncertainty_m=round(width_unc, 4),
        **base_meta,
    )


def _ransac_line_2d(xy: np.ndarray, tol_m: float = 0.0035, n_iter: int = 80):
    """2D RANSAC 直线提取：返回 (normal_2d, offset_d, inlier_mask, span_m)。"""
    if len(xy) < 12:
        return None
    rng = np.random.default_rng(1)
    n = len(xy)
    best = None
    best_cnt = 0
    for _ in range(n_iter):
        i, j = rng.choice(n, size=2, replace=False)
        v = xy[j] - xy[i]
        lv = float(np.linalg.norm(v))
        if lv < 0.010:
            continue
        t = v / lv
        nrm = np.array([-t[1], t[0]], dtype=np.float64)
        d0 = float(np.dot(nrm, xy[i]))
        dist = np.abs(xy @ nrm - d0)
        inl = dist <= tol_m
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best = (nrm, d0, inl)
    if best is None or best_cnt < 12:
        return None
    # PCA 精修内点直线
    in_pts = xy[best[2]]
    mu = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - mu, full_matrices=False)
    t_dir = vt[0]
    nrm = np.array([-t_dir[1], t_dir[0]], dtype=np.float64)
    d0 = float(np.dot(nrm, mu))
    dist = np.abs(xy @ nrm - d0)
    inl = dist <= tol_m
    proj = (xy[inl] - mu) @ t_dir
    span = float(np.percentile(proj, 98) - np.percentile(proj, 2)) if inl.sum() >= 4 else 0.0
    return nrm, d0, inl, span


def _min_area_rect_2d(xy: np.ndarray) -> tuple[float, np.ndarray, float, float]:
    """2D 凸包旋转卡壳求最小面积外接矩形：返回 (yaw_rad, center_xy, dx, dy)。"""
    if len(xy) < 4:
        mu = xy.mean(axis=0)
        ext = xy.max(axis=0) - xy.min(axis=0)
        return 0.0, mu, float(ext[0]), float(ext[1])
    try:
        hull = ConvexHull(xy)
        hp = xy[hull.vertices]
    except Exception:
        mu = xy.mean(axis=0)
        ext = np.percentile(xy, 98, axis=0) - np.percentile(xy, 2, axis=0)
        return 0.0, mu, float(ext[0]), float(ext[1])

    best_area = float('inf')
    best = (0.0, xy.mean(axis=0), 0.01, 0.01)
    m = len(hp)
    for i in range(m):
        edge = hp[(i + 1) % m] - hp[i]
        el = float(np.linalg.norm(edge))
        if el < 1e-6:
            continue
        yaw = math.atan2(float(edge[1]), float(edge[0]))
        c, s = math.cos(-yaw), math.sin(-yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        rot = hp @ R.T
        lo = rot.min(axis=0)
        hi = rot.max(axis=0)
        dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        area = dx * dy
        if area < best_area:
            best_area = area
            mid_rot = 0.5 * (lo + hi)
            c2, s2 = math.cos(yaw), math.sin(yaw)
            center = np.array([c2 * mid_rot[0] - s2 * mid_rot[1], s2 * mid_rot[0] + c2 * mid_rot[1]], dtype=np.float64)
            best = (yaw, center, dx, dy)
    return best


def _fit_cuboid_single_view(
    pts: np.ndarray,
    cam_pos_w: np.ndarray,
    *,
    table_height_m: float,
    base_meta: dict,
) -> SingleViewGeometryEstimate:
    z_top = float(np.percentile(pts[:, 2], 98))
    z_bot = float(np.percentile(pts[:, 2], 2))
    est_h = max(0.020, z_top - table_height_m)
    bottom_vis = float(np.clip(1.0 - (z_bot - table_height_m) / max(est_h, 0.02), 0.0, 1.0))

    top_pts = pts[pts[:, 2] >= z_top - 0.008]
    side_pts = pts[(pts[:, 2] >= table_height_m + 0.010) & (pts[:, 2] <= z_top - 0.008)]

    top_visible = False
    if len(top_pts) >= 20:
        _, _, t_dx, t_dy = _min_area_rect_2d(top_pts[:, :2])
        if min(t_dx, t_dy) >= 0.018 and t_dx * t_dy >= 0.0008:
            top_visible = True

    # 提取侧面竖直平面（1 个或 2 个正交面）
    n_vert_faces = 0
    dom_yaw = None
    line_inlier_count = 0
    line_res_sq = []
    if len(side_pts) >= 18:
        side_xy = side_pts[:, :2]
        if len(side_xy) > 600:
            side_xy = side_xy[np.linspace(0, len(side_xy) - 1, 600, dtype=np.int64)]
        l1 = _ransac_line_2d(side_xy, tol_m=0.0035)
        if l1 is not None and l1[3] >= 0.018:
            n1, d1, inl1, _ = l1
            n_vert_faces = 1
            dom_yaw = math.atan2(float(n1[1]), float(n1[0]))
            line_inlier_count += int(inl1.sum())
            line_res_sq.append((side_xy[inl1] @ n1 - d1) ** 2)
            rem = side_xy[~inl1]
            if len(rem) >= 16:
                l2 = _ransac_line_2d(rem, tol_m=0.004)
                if l2 is not None and l2[3] >= 0.018 and abs(float(np.dot(n1, l2[0]))) < 0.30:
                    n2, d2, inl2, _ = l2
                    n_vert_faces = 2
                    line_inlier_count += int(inl2.sum())
                    line_res_sq.append((rem[inl2] @ n2 - d2) ** 2)

    visible_face_count = n_vert_faces + int(top_visible)

    # 确定 OBB 偏航角：优先用检测到的侧面法向，其次用全点集 2D 最小面积外接矩形
    all_xy = pts[:, :2]
    if dom_yaw is not None:
        yaw = dom_yaw
    else:
        yaw, _, _, _ = _min_area_rect_2d(all_xy)

    # 规范化 yaw 到 (-pi/2, pi/2]
    while yaw <= -0.5 * math.pi:
        yaw += math.pi
    while yaw > 0.5 * math.pi:
        yaw -= math.pi

    c, s = math.cos(-yaw), math.sin(-yaw)
    R_inv = np.array([[c, -s], [s, c]], dtype=np.float64)
    rot_xy = all_xy @ R_inv.T
    lo_uv = np.percentile(rot_xy, 2, axis=0)
    hi_uv = np.percentile(rot_xy, 98, axis=0)
    dx = float(hi_uv[0] - lo_uv[0])
    dy = float(hi_uv[1] - lo_uv[1])
    mid_uv = 0.5 * (lo_uv + hi_uv)
    c2, s2 = math.cos(yaw), math.sin(yaw)
    center_xy = np.array([c2 * mid_uv[0] - s2 * mid_uv[1], s2 * mid_uv[0] + c2 * mid_uv[1]], dtype=np.float64)

    # 计算点到估计 OBB 表面的拟合残差（仅与可见面对比）
    inlier_ratio = float(line_inlier_count / max(1, min(len(side_pts), 600))) if len(side_pts) >= 18 else (0.85 if top_visible else 0.0)
    if line_res_sq:
        all_sq = np.concatenate(line_res_sq)
        rms_mm = float(np.sqrt(np.mean(all_sq)) * 1000.0)
    elif top_visible:
        rms_mm = float(np.std(top_pts[:, 2]) * 1000.0)
    else:
        rms_mm = 99.0

    # 关键诚实判据（Req 3）：若仅见单竖直面且未见顶面导致沿射线厚度完全不可观测（< 15 mm），显式报告估计失败，严禁编造厚度！
    if min(dx, dy) < 0.015:
        return SingleViewGeometryEstimate(
            valid=False,
            failure_reason=f'cuboid_depth_unobservable_single_face(ext={dx*1000:.1f}x{dy*1000:.1f}mm)',
            est_shape='cuboid',
            visible_face_count=visible_face_count,
            top_face_visible=top_visible,
            fit_residual_mm=round(rms_mm, 2),
            inlier_ratio=round(inlier_ratio, 3),
            bottom_visible_ratio=round(bottom_vis, 3),
            geometry_uncertain=True,
            depth_unobservable=True,
            center_uncertainty_m=0.045,
            width_uncertainty_m=0.030,
            **base_meta,
        )

    # 若可见面仅 1~2 个或最小跨度偏窄（可能仅见局部被遮挡棱角），标记不确定度
    uncertain = bool(
        visible_face_count < 2
        or min(dx, dy) < 0.030
        or rms_mm > 3.0
        or base_meta['mask_touches_border']
        or (not top_visible and n_vert_faces < 2)
    )
    face_penalty = max(0.0, (2.5 - visible_face_count) / 2.5)
    center_unc = float(np.clip(0.004 + 0.018 * face_penalty + 0.002 * rms_mm, 0.004, 0.045))
    width_unc = float(np.clip(0.004 + 0.015 * face_penalty + 0.002 * rms_mm, 0.004, 0.035))

    return SingleViewGeometryEstimate(
        valid=True,
        failure_reason='ok',
        est_shape='cuboid',
        est_center_w=(float(center_xy[0]), float(center_xy[1]), float(table_height_m + 0.5 * est_h)),
        est_size_xyz=(float(dx), float(dy), float(est_h)),
        est_yaw_rad=float(yaw),
        visible_face_count=visible_face_count,
        top_face_visible=top_visible,
        arc_span_deg=None,
        fit_residual_mm=round(rms_mm, 2),
        inlier_ratio=round(float(np.clip(inlier_ratio, 0.0, 1.0)), 3),
        bottom_visible_ratio=round(bottom_vis, 3),
        geometry_uncertain=uncertain,
        depth_unobservable=False,
        center_uncertainty_m=round(center_unc, 4),
        width_uncertainty_m=round(width_unc, 4),
        **base_meta,
    )


def fit_single_view_geometry(
    target_points_w: np.ndarray,
    camera_pos_w: np.ndarray,
    *,
    target_mask: np.ndarray | None = None,
    valid_depth_mask: np.ndarray | None = None,
    table_height_m: float = 0.50,
    shape_family_hint: str | None = None,   # 'cylinder' | 'cuboid' | None（仅类别几何家族，不含真值尺寸）
) -> SingleViewGeometryEstimate:
    """从单帧局部点云估计规则刚体几何与完整观测质量特征（零真值尺寸/位姿输入）。"""
    mask_pixels = int(target_mask.sum()) if target_mask is not None else len(target_points_w)
    if target_mask is not None and valid_depth_mask is not None:
        valid_depth_pixels = int((target_mask & valid_depth_mask).sum())
    else:
        valid_depth_pixels = len(target_points_w)
    valid_depth_ratio = float(valid_depth_pixels / mask_pixels) if mask_pixels > 0 else 0.0

    touches_border = False
    if target_mask is not None and target_mask.any():
        touches_border = bool(
            target_mask[0, :].any() or target_mask[-1, :].any()
            or target_mask[:, 0].any() or target_mask[:, -1].any()
        )

    pts = _clean_workspace_points(target_points_w, table_height_m=table_height_m)
    aabb_min = tuple(round(float(v), 4) for v in pts.min(axis=0)) if len(pts) > 0 else None
    aabb_max = tuple(round(float(v), 4) for v in pts.max(axis=0)) if len(pts) > 0 else None
    base_meta = dict(
        mask_pixels=mask_pixels,
        valid_depth_pixels=valid_depth_pixels,
        valid_depth_ratio=round(valid_depth_ratio, 3),
        valid_points=int(len(pts)),
        mask_touches_border=touches_border,
        observed_aabb_min=aabb_min,
        observed_aabb_max=aabb_max,
    )
    if len(pts) < 25:
        return SingleViewGeometryEstimate(
            valid=False, failure_reason=f'insufficient_points({len(pts)}<25)',
            est_shape=shape_family_hint or 'unknown', **base_meta,
        )

    cam_pos = np.asarray(camera_pos_w, dtype=np.float64)
    if shape_family_hint == 'cylinder':
        return _fit_cylinder_single_view(pts, cam_pos, table_height_m=table_height_m, base_meta=base_meta)
    if shape_family_hint == 'cuboid':
        return _fit_cuboid_single_view(pts, cam_pos, table_height_m=table_height_m, base_meta=base_meta)

    # 若未给定几何家族提示，则分别拟合圆柱与长方体，按有效性与残差择优
    est_cyl = _fit_cylinder_single_view(pts, cam_pos, table_height_m=table_height_m, base_meta=base_meta)
    est_box = _fit_cuboid_single_view(pts, cam_pos, table_height_m=table_height_m, base_meta=base_meta)
    if est_cyl.valid and not est_box.valid:
        return est_cyl
    if est_box.valid and not est_cyl.valid:
        return est_box
    if not est_cyl.valid and not est_box.valid:
        return est_cyl if est_cyl.valid_points >= est_box.valid_points else est_box
    return est_cyl if est_cyl.fit_residual_mm <= est_box.fit_residual_mm else est_box


# ---------------------------------------------------------------------------
# 4. 单帧三态可见性分类（已知空闲 / 已知占用 / 未知空间）与掌部防推挤校验
# ---------------------------------------------------------------------------

def classify_points_single_frame_visibility(
    points_w: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    T_world_optical: np.ndarray,
    *,
    target_mask: np.ndarray | None = None,
    obstacle_mask: np.ndarray | None = None,
    free_eps_m: float = 0.008,
    occ_eps_m: float = 0.012,
) -> dict[str, float]:
    """将 3D 世界查询点投影至当前单帧深度图，严格区分已知空闲、已知占用（目标/障碍）与未知空间。"""
    pts = np.asarray(points_w, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return dict(
            known_free_ratio=0.0,
            known_occupied_target_ratio=0.0,
            known_occupied_obs_ratio=0.0,
            known_occupied_other_ratio=0.0,
            unknown_ratio=1.0,
        )

    H, W = depth_m.shape
    R_wo = np.asarray(T_world_optical[:3, :3], dtype=np.float64)
    t_wo = np.asarray(T_world_optical[:3, 3], dtype=np.float64)
    pts_c = (pts - t_wo) @ R_wo  # T_optical_world = [R^T, -R^T t]

    zc = pts_c[:, 2]
    in_front = zc > 0.02
    u = np.full(n, -1, dtype=np.int32)
    v = np.full(n, -1, dtype=np.int32)
    if in_front.any():
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        u[in_front] = np.round(fx * pts_c[in_front, 0] / zc[in_front] + cx).astype(np.int32)
        v[in_front] = np.round(fy * pts_c[in_front, 1] / zc[in_front] + cy).astype(np.int32)

    in_fov = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d_obs = np.full(n, np.nan, dtype=np.float64)
    if in_fov.any():
        d_obs[in_fov] = depth_m[v[in_fov], u[in_fov]]
    valid_ray = in_fov & np.isfinite(d_obs) & (d_obs > 0.02)

    # 严格互斥三态判定（占用优先，保证 is_free / is_occ / is_unknown 构成完备划分，无重叠计数）：
    # 1) |z_c - d_obs| <= occ_eps_m                    -> 落在已观测实表面邻域 -> KNOWN_OCCUPIED
    # 2) (~is_occ) & (z_c < d_obs - free_eps_m)        -> 相机射线严格穿过抵达更远表面 -> KNOWN_FREE
    # 3) 视场外 / 无效深度 / 保护带 / 遮挡背面         -> UNKNOWN
    is_occ = valid_ray & (np.abs(zc - d_obs) <= occ_eps_m)
    is_free = valid_ray & (~is_occ) & (zc < d_obs - free_eps_m)
    is_unknown = ~(is_free | is_occ)

    occ_target = np.zeros(n, dtype=bool)
    occ_obs = np.zeros(n, dtype=bool)
    if is_occ.any():
        idx = np.nonzero(is_occ)[0]
        if target_mask is not None:
            occ_target[idx] = target_mask[v[idx], u[idx]]
        if obstacle_mask is not None:
            occ_obs[idx] = obstacle_mask[v[idx], u[idx]] & (~occ_target[idx])
    occ_other = is_occ & (~occ_target) & (~occ_obs)

    inv_n = 1.0 / float(n)
    return dict(
        known_free_ratio=round(float(is_free.sum()) * inv_n, 4),
        known_occupied_target_ratio=round(float(occ_target.sum()) * inv_n, 4),
        known_occupied_obs_ratio=round(float(occ_obs.sum()) * inv_n, 4),
        known_occupied_other_ratio=round(float(occ_other.sum()) * inv_n, 4),
        unknown_ratio=round(float(is_unknown.sum()) * inv_n, 4),
    )


def _palm_clearance_and_visibility(
    grasp: GraspPose6D,
    est: SingleViewGeometryEstimate,
    target_points_w: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    T_world_optical: np.ndarray,
    target_mask: np.ndarray | None,
    obstacle_mask: np.ndarray | None,
    *,
    flip_180: bool = False,
) -> dict[str, float]:
    """评估抓取位姿（含实际 180° 翻转分支）下夹爪掌部/D435 支架（xarm_link6）相对估计目标的防推挤净空与单帧三态可见性。"""
    R_w = grasp.rotation_matrix(flip_180=flip_180)
    eef_w = grasp.eef_position_w()

    # 1) 掌部 OBB vs 估计目标 OBB 精确分离距离（计入 link6/D435 支架沿 +X_eef 的非对称突出，严格对应 flip_180 分支）
    palm_box = (eef_w + R_w @ LINK6_COLLIDER_CENTER, R_w, LINK6_COLLIDER_HALF)
    T_est = est.world_pose_matrix()
    est_half = 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64)
    est_box = (T_est[:3, 3], T_est[:3, :3], est_half)
    palm_vs_est_gap_m = float(_fast_box_separation(palm_box, est_box))

    # 2) 直接统计有多少观测到的目标实测点落入当前翻转分支下的 xarm_link6 碰撞盒内
    if len(target_points_w) > 0:
        rel_pts = (target_points_w - eef_w) @ R_w  # 变换到 link6 局部系
        inside_palm = (
            (rel_pts[:, 0] >= LINK6_COLLIDER_LOCAL_MIN[0] - 0.002)
            & (rel_pts[:, 0] <= LINK6_COLLIDER_LOCAL_MAX[0] + 0.002)
            & (rel_pts[:, 1] >= LINK6_COLLIDER_LOCAL_MIN[1] - 0.002)
            & (rel_pts[:, 1] <= LINK6_COLLIDER_LOCAL_MAX[1] + 0.002)
            & (rel_pts[:, 2] >= LINK6_COLLIDER_LOCAL_MIN[2] - 0.002)
            & (rel_pts[:, 2] <= LINK6_COLLIDER_LOCAL_MAX[2] + 0.002)
        )
        palm_obs_target_hits = int(inside_palm.sum())
    else:
        palm_obs_target_hits = 0

    # 3) 掌部 27 采样点在当前翻转分支与单帧深度图中的互斥三态空间分布
    palm_pts_w = _PALM_SAMPLE_GRID_LOCAL @ R_w.T + eef_w
    palm_vis = classify_points_single_frame_visibility(
        palm_pts_w, depth_m, K, T_world_optical,
        target_mask=target_mask, obstacle_mask=obstacle_mask,
    )

    # 4) 预抓取接近走廊（pregrasp -> grasp）三态空间分布
    app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
    app /= np.linalg.norm(app)
    closing_raw = -np.asarray(grasp.closing_axis_w, dtype=np.float64) if flip_180 else np.asarray(grasp.closing_axis_w, dtype=np.float64)
    closing = closing_raw - float(np.dot(closing_raw, app)) * app
    closing /= max(float(np.linalg.norm(closing)), 1e-9)
    half_open = 0.5 * grasp.resolved_pregrasp_opening_m() + 0.016  # 含半指厚
    gc = np.asarray(grasp.grasp_center_w, dtype=np.float64)
    corr_pts = []
    for s_back in (0.02, 0.045, 0.075):
        base_pt = gc - app * s_back
        for lat in (-half_open, 0.0, half_open):
            corr_pts.append(base_pt + closing * lat)
    corr_vis = classify_points_single_frame_visibility(
        np.asarray(corr_pts, dtype=np.float64), depth_m, K, T_world_optical,
        target_mask=target_mask, obstacle_mask=obstacle_mask,
    )

    # 5) 左右夹持接触区观测点覆盖率（判断双侧接触面是否已被看到）
    half_w = 0.5 * float(grasp.grasp_width_m)
    left_c = gc + closing * half_w
    right_c = gc - closing * half_w
    if len(target_points_w) > 0:
        d_left = np.linalg.norm(target_points_w - left_c, axis=1)
        d_right = np.linalg.norm(target_points_w - right_c, axis=1)
        left_pts = int((d_left <= 0.022).sum())
        right_pts = int((d_right <= 0.022).sum())
    else:
        left_pts, right_pts = 0, 0
    contact_left_vis = min(1.0, left_pts / 15.0)
    contact_right_vis = min(1.0, right_pts / 15.0)
    contact_bilateral_vis = 0.5 * (contact_left_vis + contact_right_vis)

    return dict(
        palm_vs_est_target_gap_m=round(palm_vs_est_gap_m, 4),
        palm_obs_target_hits=palm_obs_target_hits,
        palm_known_free_ratio=palm_vis['known_free_ratio'],
        palm_known_occupied_target_ratio=palm_vis['known_occupied_target_ratio'],
        palm_known_occupied_obs_ratio=palm_vis['known_occupied_obs_ratio'],
        palm_unknown_ratio=palm_vis['unknown_ratio'],
        corridor_known_free_ratio=corr_vis['known_free_ratio'],
        corridor_known_occupied_obs_ratio=corr_vis['known_occupied_obs_ratio'],
        corridor_unknown_ratio=corr_vis['unknown_ratio'],
        contact_left_vis=round(contact_left_vis, 3),
        contact_right_vis=round(contact_right_vis, 3),
        contact_bilateral_vis=round(contact_bilateral_vis, 3),
    )


# ---------------------------------------------------------------------------
# 5. 统一有限指长局部有效夹持宽度与连续 6-DoF 抓取空间采样管线
# ---------------------------------------------------------------------------

def _clip_polygon_halfspace(verts: np.ndarray, axis: int, bound: float, keep_le: bool) -> np.ndarray:
    """Sutherland-Hodgman 单半空间精确裁剪（支持 2D 或 3D 凸多边形）。"""
    n = len(verts)
    if n == 0:
        return verts
    out: list[np.ndarray] = []
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        da = (a[axis] - bound) if keep_le else (bound - a[axis])
        db = (b[axis] - bound) if keep_le else (bound - b[axis])
        in_a = da <= 1e-12
        in_b = db <= 1e-12
        if in_a:
            out.append(a)
        if in_a != in_b:
            denom = da - db
            if abs(denom) > 1e-15:
                out.append(a + (da / denom) * (b - a))
    return np.asarray(out, dtype=np.float64) if out else np.empty((0, verts.shape[1]), dtype=np.float64)


def compute_local_effective_grasp_width(
    obj_shape: str,
    obj_center_w: np.ndarray,
    R_obj: np.ndarray,
    obj_size_xyz: tuple[float, float, float] | np.ndarray,
    eef_pos_w: np.ndarray,
    R_eef: np.ndarray,
    *,
    finger_half_x_m: float = FINGER_PAD_HALF_WIDTH_X_M,
    finger_pad_back_z_m: float = FINGER_PAD_BACK_Z_M,
    fingertip_z_m: float = FINGERTIP_Z_FROM_EEF_M,
    pregrasp_backoff_m: float = 0.075,
) -> tuple[float, float, float, bool]:
    """统一物理夹持宽度定义（在线候选生成与离线 GT 复核共用同一函数）：

    计算平行夹爪在有限指宽（|x_eef| <= 16 mm）与有限指长（从预抓取后退至抓取位指尖 z_eef <= 162 mm）
    线性接近扫掠走廊内，物体局部被夹持/扫过截面的精确有效宽度：
      - local_span_width_m：扫掠走廊内物体沿闭合轴 Y_eef 的实际厚度 (y_max - y_min)；
      - local_sym_width_m ：对称平行夹爪（以 y_eef=0 为中心）无碰包络该局部截面所需的最小内净空
                            2 * max(|y_min|, |y_max|)（若抓取中心相对物体偏置或因倾角偏移，精确计入）；
      - full_3d_proj_width_m：整个物体 3D 包络沿闭合轴的保守投影宽（保留作对比特征，避免盲目过滤）；
      - has_contact_slice：抓取到位时（z_eef ∈ [finger_pad_back_z, fingertip_z]）指面是否实际覆盖物体。
    """
    c_obj = np.asarray(obj_center_w, dtype=np.float64)
    R_o = np.asarray(R_obj, dtype=np.float64)
    sz = np.asarray(obj_size_xyz, dtype=np.float64)
    eef = np.asarray(eef_pos_w, dtype=np.float64)
    R_e = np.asarray(R_eef, dtype=np.float64)
    closing = R_e[:, 1]
    z_swept_back = float(finger_pad_back_z_m) - float(pregrasp_backoff_m)

    if obj_shape == 'cuboid':
        dx, dy, dz = float(sz[0]), float(sz[1]), float(sz[2])
        hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
        full_3d_w = (
            abs(float(np.dot(closing, R_o[:, 0]))) * dx
            + abs(float(np.dot(closing, R_o[:, 1]))) * dy
            + abs(float(np.dot(closing, R_o[:, 2]))) * dz
        )
        faces_loc = (
            ((-hx, -hy, -hz), ( hx, -hy, -hz), ( hx,  hy, -hz), (-hx,  hy, -hz)),
            ((-hx, -hy,  hz), ( hx, -hy,  hz), ( hx,  hy,  hz), (-hx,  hy,  hz)),
            ((-hx, -hy, -hz), ( hx, -hy, -hz), ( hx, -hy,  hz), (-hx, -hy,  hz)),
            ((-hx,  hy, -hz), ( hx,  hy, -hz), ( hx,  hy,  hz), (-hx,  hy,  hz)),
            ((-hx, -hy, -hz), (-hx,  hy, -hz), (-hx,  hy,  hz), (-hx, -hy,  hz)),
            (( hx, -hy, -hz), ( hx,  hy, -hz), ( hx,  hy,  hz), ( hx, -hy,  hz)),
        )
        swept_pts: list[np.ndarray] = []
        has_contact = False
        for face in faces_loc:
            pts_w = np.asarray(face, dtype=np.float64) @ R_o.T + c_obj
            pts_e = (pts_w - eef) @ R_e  # 变换至 EEF 局部系 (x=指侧宽, y=闭合轴, z=接近轴)
            poly = _clip_polygon_halfspace(pts_e, 0,  finger_half_x_m, True)
            poly = _clip_polygon_halfspace(poly,  0, -finger_half_x_m, False)
            poly = _clip_polygon_halfspace(poly,  2,  fingertip_z_m, True)
            if len(poly) == 0:
                continue
            swept = _clip_polygon_halfspace(poly, 2, z_swept_back, False)
            if len(swept) > 0:
                swept_pts.append(swept)
                if not has_contact:
                    pad_slice = _clip_polygon_halfspace(swept, 2, finger_pad_back_z_m, False)
                    if len(pad_slice) > 0:
                        has_contact = True
        if not swept_pts:
            return 0.0, 0.0, float(full_3d_w), False
        P = np.vstack(swept_pts)
        y_min = float(P[:, 1].min())
        y_max = float(P[:, 1].max())
        return float(y_max - y_min), float(2.0 * max(abs(y_min), abs(y_max))), float(full_3d_w), bool(has_contact)

    if obj_shape == 'cylinder':
        r = 0.5 * float(sz[0])
        hz = 0.5 * float(sz[2])
        a_cyl = R_o[:, 2]
        c_ax = abs(float(np.dot(closing, a_cyl)))
        full_3d_w = 2.0 * (c_ax * hz + r * math.sqrt(max(0.0, 1.0 - c_ax * c_ax)))
        if c_ax < 1e-6:
            # 闭合轴与圆柱轴正交：在 (x_eef, z_eef) 平面内将圆柱正投影矩形裁剪到夹指扫掠走廊，解析求精确截圆宽
            p_c = (c_obj - eef) @ R_e
            d_ax = a_cyl @ R_e
            d_xz = np.array([d_ax[0], d_ax[2]], dtype=np.float64)
            dn = float(np.linalg.norm(d_xz))
            if dn < 1e-9:
                return 0.0, 0.0, float(full_3d_w), False
            d_xz /= dn
            u_xz = np.array([-d_xz[1], d_xz[0]], dtype=np.float64)
            pc_xz = np.array([p_c[0], p_c[2]], dtype=np.float64)
            rect = np.array([
                pc_xz - hz * d_xz - r * u_xz,
                pc_xz + hz * d_xz - r * u_xz,
                pc_xz + hz * d_xz + r * u_xz,
                pc_xz - hz * d_xz + r * u_xz,
            ], dtype=np.float64)
            poly = _clip_polygon_halfspace(rect, 0,  finger_half_x_m, True)
            poly = _clip_polygon_halfspace(poly, 0, -finger_half_x_m, False)
            poly = _clip_polygon_halfspace(poly, 1,  fingertip_z_m, True)
            swept = _clip_polygon_halfspace(poly, 1, z_swept_back, False)
            if len(swept) == 0:
                return 0.0, 0.0, float(full_3d_w), False
            pad_slice = _clip_polygon_halfspace(swept, 1, finger_pad_back_z_m, False)
            has_contact = len(pad_slice) > 0
            t_vals = (swept - pc_xz) @ u_xz
            t_min, t_max = float(t_vals.min()), float(t_vals.max())
            t_abs_min = 0.0 if (t_min <= 0.0 <= t_max) else min(abs(t_min), abs(t_max))
            r_eff = math.sqrt(max(0.0, r * r - t_abs_min * t_abs_min))
            y_c = float(p_c[1])
            return float(2.0 * r_eff), float(2.0 * (abs(y_c) + r_eff)), float(full_3d_w), bool(has_contact)

        # 通用斜轴圆柱回退：24 棱柱精确半空间裁剪
        n_seg = 24
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        r_poly = r / math.cos(math.pi / n_seg)
        ring_bot = np.column_stack([r_poly * np.cos(ang), r_poly * np.sin(ang), np.full(n_seg, -hz)])
        ring_top = np.column_stack([r_poly * np.cos(ang), r_poly * np.sin(ang), np.full(n_seg,  hz)])
        faces = [ring_bot, ring_top]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            faces.append(np.array([ring_bot[i], ring_bot[j], ring_top[j], ring_top[i]], dtype=np.float64))
        swept_pts = []
        has_contact = False
        for face in faces:
            pts_w = face @ R_o.T + c_obj
            pts_e = (pts_w - eef) @ R_e
            poly = _clip_polygon_halfspace(pts_e, 0,  finger_half_x_m, True)
            poly = _clip_polygon_halfspace(poly,  0, -finger_half_x_m, False)
            poly = _clip_polygon_halfspace(poly,  2,  fingertip_z_m, True)
            if len(poly) == 0:
                continue
            swept = _clip_polygon_halfspace(poly, 2, z_swept_back, False)
            if len(swept) > 0:
                swept_pts.append(swept)
                if not has_contact and len(_clip_polygon_halfspace(swept, 2, finger_pad_back_z_m, False)) > 0:
                    has_contact = True
        if not swept_pts:
            return 0.0, 0.0, float(full_3d_w), False
        P = np.vstack(swept_pts)
        y_min, y_max = float(P[:, 1].min()), float(P[:, 1].max())
        return float(y_max - y_min), float(2.0 * max(abs(y_min), abs(y_max))), float(full_3d_w), bool(has_contact)

    raise ValueError(f'Unsupported shape {obj_shape!r}')


