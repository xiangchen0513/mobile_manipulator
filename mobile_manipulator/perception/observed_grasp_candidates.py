"""M2B 单帧 RGB-D 局部点云几何拟合与连续自适应 6-DoF 抓取候选生成（纯 CPU NumPy/SciPy，零仿真真值泄漏）。

设计契约：
1. 输入仅包含单帧腕部 RGB-D、相机内参与外参（来自机器人 FK + 手眼标定）、目标像素掩膜、
   非目标动态前景点云，以及已知支撑面高度与静态环境结构（Table / ShelfTop）。
   绝不读取任何动态物体的真实位姿、真实尺寸或真实 USD 碰撞体。
2. 针对规则刚体（圆柱类 can/bottle、长方体类 box）提供显式几何拟合，同时保留完整观测质量特征
   （可见面数、圆弧跨度、拟合残差、内点率、有效点数、底部可见比、边框截断、几何不确定度等），
   允许显式估计失败（如仅见单竖直面无法观测厚度、或圆弧跨度过窄），绝不强行编造完整几何。
3. 掌部防推挤与接近走廊校验显式区分三态空间（已知占用 / 已知空闲 / 未知空间）：
   M2B-1 采用单帧深度射线可见性判定（保留未知空间特征，不把未知空间当成空闲），为 M2C 完整 3D 栅格留好平滑接口。
4. 候选生成采用“连续 6-DoF 抓取空间 + 几何约束粗采样 + 局部连续细化 + 自适应预开口单一参数源”，
   并通过固定规划预算 K_plan 产出候选特征 f_g 与规划结果（配合 build_candidate_evaluation_record 落盘）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
import numpy as np
from scipy.ndimage import label as cc_label
from scipy.spatial import ConvexHull

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import target_class_to_shape_family
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGERTIP_Z_FROM_EEF_M,
    MAX_SAFE_GRASP_WIDTH_M,
    PARALLEL_FINGER_MAX_GAP_M,
    GraspPlanner6D,
    GraspPose6D,
    TrajectoryPlan,
    UsdCollisionValidator,
    _fast_box_separation,
    build_grasp_rotation,
    build_observed_box_shape,
    compute_adaptive_pregrasp_opening,
)

# 精确匹配 parallel_gripper_usd_colliders.json 中 xarm_link6/collisions 局部 OBB（腕部+D435 支架+夹爪基座）
LINK6_COLLIDER_LOCAL_MIN = np.array([-0.03773577, -0.05200000, -0.02700000], dtype=np.float64)
LINK6_COLLIDER_LOCAL_MAX = np.array([ 0.08044605,  0.05106933,  0.10314745], dtype=np.float64)
LINK6_COLLIDER_CENTER = 0.5 * (LINK6_COLLIDER_LOCAL_MIN + LINK6_COLLIDER_LOCAL_MAX)
LINK6_COLLIDER_HALF = 0.5 * (LINK6_COLLIDER_LOCAL_MAX - LINK6_COLLIDER_LOCAL_MIN)

# 精确匹配 parallel_gripper_usd_colliders.json 中平行夹指有效扫掠包络：
# 指面沿 EEF X（侧宽）半宽 16.0 mm，沿 EEF Z（接近轴）覆盖 [0.1285 - 0.033465, 0.1285 + 0.033465] = [0.095035, 0.161965] m
FINGER_PAD_HALF_WIDTH_X_M = 0.016
FINGER_PAD_BACK_Z_M = 0.095035

# 预生成 3x3x3 = 27 个 link6 局部采样点（用于单帧射线三态可见性分类）
_G3 = np.linspace(-0.85, 0.85, 3)
_PALM_SAMPLE_GRID_LOCAL = np.array(
    [[LINK6_COLLIDER_CENTER[0] + sx * LINK6_COLLIDER_HALF[0],
      LINK6_COLLIDER_CENTER[1] + sy * LINK6_COLLIDER_HALF[1],
      LINK6_COLLIDER_CENTER[2] + sz * LINK6_COLLIDER_HALF[2]]
     for sx in _G3 for sy in _G3 for sz in _G3],
    dtype=np.float64,
)


@dataclass(frozen=True)
class EstimatedObjectSpec:
    """与 make_held_object_spec 兼容的纯观测估计物体规格（不含任何真值尺寸）。"""
    name: str
    shape: str                              # 'cuboid' | 'cylinder'
    size: tuple[float, float, float]        # cuboid: (dx, dy, dz); cylinder: (diameter, diameter, height)

    @property
    def radius(self) -> float:
        return 0.5 * float(self.size[0])

    @property
    def half_height(self) -> float:
        return 0.5 * float(self.size[2])


@dataclass
class SingleViewGeometryEstimate:
    """单帧局部点云几何拟合结果与完整观测质量特征（供 Ch.3 学习型可执行性评价使用）。"""
    valid: bool
    failure_reason: str = 'ok'
    est_shape: str = 'unknown'              # 'cylinder' | 'cuboid' | 'unknown'
    est_center_w: tuple[float, float, float] | None = None
    est_size_xyz: tuple[float, float, float] | None = None  # local (dx, dy, dz) or (diam, diam, h)
    est_yaw_rad: float = 0.0
    # 观测质量与不确定度特征
    mask_pixels: int = 0
    valid_depth_pixels: int = 0
    valid_depth_ratio: float = 0.0
    valid_points: int = 0
    visible_face_count: int = 0             # cuboid: 可见竖直面+顶面数 (0..3); cylinder: 侧面+顶面 (0..2)
    top_face_visible: bool = False
    arc_span_deg: float | None = None       # cylinder 实际观测圆弧角跨度（度）
    fit_residual_mm: float = 999.0          # RMS 几何拟合残差 (mm)
    inlier_ratio: float = 0.0
    bottom_visible_ratio: float = 0.0       # 底部可见比例 [0, 1]（反映前置低位遮挡程度）
    mask_touches_border: bool = False
    geometry_uncertain: bool = True
    depth_unobservable: bool = False
    center_uncertainty_m: float = 0.08
    width_uncertainty_m: float = 0.04
    observed_aabb_min: tuple[float, float, float] | None = None
    observed_aabb_max: tuple[float, float, float] | None = None

    def to_estimated_spec(self, name: str = 'estimated_target') -> EstimatedObjectSpec | None:
        if not self.valid or self.est_size_xyz is None or self.est_shape not in ('cuboid', 'cylinder'):
            return None
        return EstimatedObjectSpec(name=name, shape=self.est_shape, size=self.est_size_xyz)

    def world_pose_matrix(self) -> np.ndarray | None:
        if not self.valid or self.est_center_w is None:
            return None
        c, s = math.cos(self.est_yaw_rad), math.sin(self.est_yaw_rad)
        T = np.eye(4, dtype=np.float64)
        T[0, 0], T[0, 1] = c, -s
        T[1, 0], T[1, 1] = s, c
        T[:3, 3] = np.asarray(self.est_center_w, dtype=np.float64)
        return T

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvaluatedCandidate:
    """单个经过在线特征提取与（可选）规划评估的 6-DoF 候选抓取。"""
    candidate_id: str
    grasp: GraspPose6D
    pitch_deg: float
    azimuth_deg: float
    roll_deg: float
    features: dict
    l1_ok: bool
    l1_reason: str
    plan: TrajectoryPlan | None = None
    fast_score: float = -1e9
    pre_plan_rank: int = -1
    online_score: float = -1e9
    rank: int = -1
    pre_plan_features: dict = field(default_factory=dict)
    in_online_plan_budget: bool = True


@dataclass
class ObservedCandidatePipelineResult:
    """单帧观测到在线 6-DoF 抓取候选排序的完整输出。"""
    estimate: SingleViewGeometryEstimate
    observed_obstacle_shapes: list[dict]
    observed_target_points: np.ndarray
    observed_obstacle_points: np.ndarray
    candidates: list[EvaluatedCandidate]
    selected: EvaluatedCandidate | None
    timings_ms: dict[str, float]
    num_coarse_generated: int = 0
    num_palm_rejected: int = 0
    num_planned: int = 0
    num_planning_feasible: int = 0
    num_l2_ik_rejected: int = 0
    num_l3_collision_rejected: int = 0
    num_l4_collision_rejected: int = 0
    unbudgeted_planned_candidates: list[EvaluatedCandidate] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. 实例掩膜提取（M2B-1 理想实例掩膜接口，隔离真值位姿/尺寸）
# ---------------------------------------------------------------------------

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


def _make_grasp_from_angles(
    est: SingleViewGeometryEstimate,
    pitch_deg: float,
    azimuth_deg: float,
    grasp_z_m: float,
    *,
    retract_mode: str = 'vertical',
    shelf_front_edge_x: float = 0.90,
    table_height_m: float = 0.50,
    pregrasp_margin_m: float = 0.022,
    tcp_offset_z_m: float = DEFAULT_TCP_OFFSET_Z_M,
) -> tuple[GraspPose6D, float, dict[str, float]] | None:
    """根据估计物体几何和连续角度 (pitch, azimuth, gz) 构造 GraspPose6D（统一有限指长局部有效夹持宽度 + 自适应预开口）。"""
    cx, cy, _ = est.est_center_w
    dx, dy, dz = est.est_size_xyz
    pr = math.radians(pitch_deg)
    az = math.radians(azimuth_deg)
    sp, cp = math.sin(pr), math.cos(pr)
    ca, sa = math.cos(az), math.sin(az)

    # 接近方向：pitch=0° -> (0,0,-1)；pitch=90° -> (cos(az), sin(az), 0)
    app = np.array([sp * ca, sp * sa, -cp], dtype=np.float64)
    backoff_m = 0.075

    # 先计算自适应防掌部推挤 TCP 深度（仅依赖 app、gc 与估计 OBB，不依赖闭合轴）：
    # 平行夹爪指尖在 z=0.162m、掌部 link6 止于 z=0.10315m；
    # 目标留出 5 mm 掌部间隙，受限于最大 TCP 偏移 155 mm（保证指尖探过抓取中心 >=7 mm）；
    # 最终候选硬筛选阈值为 palm_min_gap_m=1.0 mm。
    T_est = est.world_pose_matrix()
    R_est = T_est[:3, :3]
    est_half = 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64)
    gc_arr = np.array([float(cx), float(cy), float(grasp_z_m)], dtype=np.float64)
    back_dir = -app
    c_rel = T_est[:3, 3] - gc_arr
    protrusion_back = (
        float(np.dot(c_rel, back_dir))
        + abs(float(np.dot(R_est[:, 0], back_dir))) * float(est_half[0])
        + abs(float(np.dot(R_est[:, 1], back_dir))) * float(est_half[1])
        + abs(float(np.dot(R_est[:, 2], back_dir))) * float(est_half[2])
    )
    palm_front_z = float(LINK6_COLLIDER_LOCAL_MAX[2])  # 0.10315 m
    req_tcp_z = palm_front_z + protrusion_back + 0.005  # 目标间隙 5 mm（受 155 mm 上限截断）
    eff_tcp_z = float(np.clip(max(float(tcp_offset_z_m), req_tcp_z), float(tcp_offset_z_m), 0.155))
    eef_pos = gc_arr - app * eff_tcp_z

    if est.est_shape == 'cylinder':
        # 圆柱几何约束：闭合轴沿水平切向 (-sin(az), cos(az), 0)，天然与接近轴和圆柱竖直轴正交
        closing = np.array([-sa, ca, 0.0], dtype=np.float64)
        R_eef = build_grasp_rotation(app, closing)
        w_span, w_sym, w_full3d, has_contact = compute_local_effective_grasp_width(
            'cylinder', T_est[:3, 3], R_est, est.est_size_xyz, eef_pos, R_eef,
            pregrasp_backoff_m=backoff_m,
        )
        if not has_contact:
            return None
        pinch_width = float(w_sym)
        roll_deg = 0.0
        obj_half_x = 0.5 * float(dx)
    else:
        # 长方体几何约束：沿两个水平主轴投影闭合轴，使用统一有限指长局部扫掠宽度择优（完整包含竖直倾角贡献，避免全 3D 过度保守）
        u_ax = R_est[:, 0]
        v_ax = R_est[:, 1]
        best_c = None
        for axis_vec in (v_ax, u_ax):
            proj_c = axis_vec - float(np.dot(axis_vec, app)) * app
            n_pc = float(np.linalg.norm(proj_c))
            if n_pc < 0.80:
                continue  # 接近方向与该夹持轴几乎共线，无法沿该面夹持
            proj_c /= n_pc
            R_eef = build_grasp_rotation(app, proj_c)
            w_span, w_sym, w_full3d, has_contact = compute_local_effective_grasp_width(
                'cuboid', T_est[:3, 3], R_est, est.est_size_xyz, eef_pos, R_eef,
                pregrasp_backoff_m=backoff_m,
            )
            if not has_contact:
                continue
            if best_c is None or w_sym < best_c[0]:
                best_c = (w_sym, w_span, w_full3d, proj_c)
        if best_c is None:
            return None
        pinch_width, w_span, w_full3d, closing = best_c
        # 计算绕接近轴相对默认水平闭合轴的 Roll 角（供特征记录）
        ref_c = np.array([-sa, ca, 0.0], dtype=np.float64)
        roll_deg = math.degrees(math.acos(float(np.clip(abs(np.dot(closing, ref_c)), 0.0, 1.0))))
        obj_half_x = 0.5 * (abs(math.cos(est.est_yaw_rad)) * dx + abs(math.sin(est.est_yaw_rad)) * dy)

    # 自适应预开口：基于统一有限指长局部对称宽度 pinch_width 与宽度不确定度设定
    dyn_margin = pregrasp_margin_m + 0.5 * float(est.width_uncertainty_m)
    pre_open_m = compute_adaptive_pregrasp_opening(pinch_width, margin_m=dyn_margin, max_opening_m=PARALLEL_FINGER_MAX_GAP_M)

    # 货架抽出目标：保证估计物体后缘留足 >= 4.5 cm 抽出裕度（抗重力追踪下垂与轻度偏置）
    extract_clear_x = float(shelf_front_edge_x - obj_half_x - 0.045)

    grasp = GraspPose6D(
        grasp_center_w=(float(cx), float(cy), float(grasp_z_m)),
        approach_dir_w=(float(app[0]), float(app[1]), float(app[2])),
        closing_axis_w=(float(closing[0]), float(closing[1]), float(closing[2])),
        grasp_width_m=float(pinch_width),
        label=f'{est.est_shape}_p{pitch_deg:.1f}_a{azimuth_deg:+.1f}',
        pregrasp_opening_m=float(pre_open_m),
        pregrasp_backoff_m=backoff_m,
        lift_height_m=0.13,
        tcp_offset_z_m=eff_tcp_z,
        retract_mode=retract_mode,
        micro_lift_m=0.04,
        shelf_front_edge_x=float(shelf_front_edge_x),
        extract_clear_x_m=extract_clear_x,
        extract_step_m=0.03,
        post_extract_lift_m=0.12,
    )
    width_meta = dict(
        est_local_span_width_m=round(float(w_span), 4),
        est_local_sym_width_m=round(float(pinch_width), 4),
        est_full_3d_proj_width_m=round(float(w_full3d), 4),
        tcp_offset_z_m=round(float(eff_tcp_z), 5),
    )
    return grasp, float(roll_deg), width_meta


def generate_and_plan_observed_candidates(
    frame,
    target_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    *,
    base_pose: tuple[float, float, float],
    q_plan_start: np.ndarray,
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    static_fixture_shapes: list[dict],
    table_height_m: float = 0.50,
    retract_mode: str = 'vertical',
    shelf_front_edge_x: float = 0.90,
    shape_family_hint: str | None = None,
    target_class: str | None = None,
    target_found: bool = True,
    seg_target_confidence: float | None = None,
    k_plan_budget: int = 16,
    palm_min_gap_m: float = 0.001,
) -> ObservedCandidatePipelineResult:
    """M2B 端到端纯在线感知 -> 几何拟合 -> 连续自适应 6-DoF 候选生成 -> 零真值规划管线。"""
    t0 = time.perf_counter()

    # 若未显式传入 shape_family_hint，则仅根据任务目标类别映射几何家族先验（绝不读取场景真值）
    if shape_family_hint is None and target_class is not None:
        shape_family_hint = target_class_to_shape_family(target_class)

    # 1) 反投影目标与障碍物局部点云
    t_bp0 = time.perf_counter()
    valid_d = frame.valid_depth & (frame.depth_m < 2.2)
    t_pts_opt = backproject(frame.depth_m, frame.K, target_mask & valid_d) if target_found else np.empty((0, 3))
    o_pts_opt = backproject(frame.depth_m, frame.K, obstacle_mask & valid_d)
    t_pts_w = transform_points(t_pts_opt, frame.T_world_optical) if len(t_pts_opt) else np.empty((0, 3))
    o_pts_w = transform_points(o_pts_opt, frame.T_world_optical) if len(o_pts_opt) else np.empty((0, 3))
    t_bp_ms = (time.perf_counter() - t_bp0) * 1000.0

    # 1b) 若前端分割明确报告目标未检出，立即安全退出（仍保留障碍物聚类信息，严禁强行拟合或规划）
    if not target_found:
        t_obs0 = time.perf_counter()
        obs_shapes = cluster_observed_obstacles(o_pts_w, table_height_m=table_height_m)
        t_obs_ms = (time.perf_counter() - t_obs0) * 1000.0
        est_nf = SingleViewGeometryEstimate(
            valid=False,
            failure_reason='target_not_found',
            est_shape=shape_family_hint or 'unknown',
            mask_pixels=int(np.asarray(target_mask, dtype=bool).sum()),
            valid_depth_pixels=0,
            valid_depth_ratio=0.0,
            valid_points=0,
            geometry_uncertain=True,
        )
        return ObservedCandidatePipelineResult(
            estimate=est_nf,
            observed_obstacle_shapes=obs_shapes,
            observed_target_points=np.empty((0, 3), dtype=np.float64),
            observed_obstacle_points=_clean_workspace_points(o_pts_w, table_height_m=table_height_m, z_min_offset_m=0.012),
            candidates=[],
            selected=None,
            timings_ms=dict(
                backproject_ms=round(t_bp_ms, 2),
                geometry_fit_ms=0.0,
                obstacle_cluster_ms=round(t_obs_ms, 2),
                coarse_refine_vis_ms=0.0,
                online_planning_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
        )

    # 2) 单帧规则刚体几何拟合（含完整观测质量特征与显式失败判定）
    t_fit0 = time.perf_counter()
    cam_pos_w = np.asarray(frame.T_world_optical[:3, 3], dtype=np.float64)
    est = fit_single_view_geometry(
        t_pts_w, cam_pos_w,
        target_mask=target_mask,
        valid_depth_mask=valid_d,
        table_height_m=table_height_m,
        shape_family_hint=shape_family_hint,
    )
    t_fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    # 3) 观测障碍物聚类重建 + 零真值泄漏校验器构造
    t_obs0 = time.perf_counter()
    obs_shapes = cluster_observed_obstacles(o_pts_w, table_height_m=table_height_m)
    online_validator = UsdCollisionValidator.from_observed_scene(static_fixture_shapes, obs_shapes)
    t_obs_ms = (time.perf_counter() - t_obs0) * 1000.0

    if not est.valid or est.est_center_w is None or est.est_size_xyz is None:
        return ObservedCandidatePipelineResult(
            estimate=est,
            observed_obstacle_shapes=obs_shapes,
            observed_target_points=_clean_workspace_points(t_pts_w, table_height_m=table_height_m),
            observed_obstacle_points=_clean_workspace_points(o_pts_w, table_height_m=table_height_m, z_min_offset_m=0.012),
            candidates=[],
            selected=None,
            timings_ms=dict(
                backproject_ms=round(t_bp_ms, 2),
                geometry_fit_ms=round(t_fit_ms, 2),
                obstacle_cluster_ms=round(t_obs_ms, 2),
                coarse_refine_vis_ms=0.0,
                online_planning_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
        )

    cleaned_t_pts = _clean_workspace_points(t_pts_w, table_height_m=table_height_m)
    cleaned_o_pts = _clean_workspace_points(o_pts_w, table_height_m=table_height_m, z_min_offset_m=0.012)

    # 4) 连续 6-DoF 粗采样 + 掌部防推挤/三态可见性 + 局部连续细化
    t_cand0 = time.perf_counter()
    est_h = float(est.est_size_xyz[2])
    top_z = table_height_m + est_h
    # 自适应抓取高度：偏上（利于顶/斜抓避掌部推挤）、中上（稳重心），对高物体（如带瓶肩水瓶/高盒）追加瓶身中下位
    z_upper = float(np.clip(top_z - 0.028, table_height_m + 0.048, top_z - 0.014))
    z_mid = float(np.clip(table_height_m + 0.58 * est_h, table_height_m + 0.048, top_z - 0.016))
    z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
    if est_h >= 0.130:
        z_body = float(np.clip(table_height_m + 0.40 * est_h, table_height_m + 0.048, z_mid - 0.012))
        if all(abs(z_body - zl) >= 0.012 for zl in z_levels):
            z_levels.append(z_body)

    coarse_pitches = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
    if est.est_shape == 'cylinder':
        coarse_azimuths = (-40.0, -20.0, 0.0, 20.0, 40.0)
    else:
        # 围绕长方体估计法向生成候选接近方位（限制在机器人前方 [-55°, +55°] 可接近半空间）
        yaw_deg = math.degrees(est.est_yaw_rad)
        base_az = []
        for k in range(-2, 3):
            a = yaw_deg + 90.0 * k
            while a <= -180.0:
                a += 360.0
            while a > 180.0:
                a -= 360.0
            if -55.0 <= a <= 55.0:
                base_az.append(a)
        if not base_az:
            base_az = [0.0]
        az_set = set()
        for a in base_az:
            for da in (-15.0, 0.0, 15.0):
                aa = float(np.clip(a + da, -55.0, 55.0))
                az_set.add(round(aa, 1))
        coarse_azimuths = tuple(sorted(az_set))

    bx_arr = np.array([[float(base_pose[0])]], dtype=np.float64)
    by_arr = np.array([[float(base_pose[1])]], dtype=np.float64)
    byaw = float(base_pose[2])

    def _evaluate_raw(pitch_deg: float, az_deg: float, gz_m: float):
        built = _make_grasp_from_angles(
            est, pitch_deg, az_deg, gz_m,
            retract_mode=retract_mode,
            shelf_front_edge_x=shelf_front_edge_x,
            table_height_m=table_height_m,
        )
        if built is None:
            return None
        grasp, roll_deg, width_meta = built
        l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
        if not l1_ok:
            return dict(
                grasp=grasp, pitch_deg=pitch_deg, azimuth_deg=az_deg, roll_deg=roll_deg,
                l1_ok=False, l1_reason=l1_reason, palm_ok=False, fast_score=-1e6, feats={},
            )
        rm_score = float(rm4d.query_base_scores(
            np.asarray(grasp.grasp_center_w),
            np.asarray(grasp.approach_dir_w),
            bx_arr, by_arr,
            base_yaw=byaw,
            mode='comfort',
        )[0, 0])
        # 同时检查 flip_180=False 与 flip_180=True 两个腕部翻转分支（因 D435 支架沿 +X_eef 非对称突出），
        # 仅放行通过确定性掌部防推挤筛查的翻转分支进入后续 IK/碰撞规划；规划完成后再按最终 plan.flipped_180 重算特征。
        pv_by_flip = {
            fl: _palm_clearance_and_visibility(
                grasp, est, cleaned_t_pts, frame.depth_m, frame.K, frame.T_world_optical,
                target_mask, obstacle_mask, flip_180=fl,
            )
            for fl in (False, True)
        }
        palm_ok_by_flip = {
            fl: (pv_by_flip[fl]['palm_vs_est_target_gap_m'] >= palm_min_gap_m)
            and (pv_by_flip[fl]['palm_obs_target_hits'] <= 2)
            for fl in (False, True)
        }
        allowed_flips = tuple(fl for fl in (False, True) if palm_ok_by_flip[fl])
        palm_ok = len(allowed_flips) > 0
        # 预筛打分选取可行分支中掌部净空更优者（无可行分支时取 flip=False）
        if allowed_flips:
            best_pre_flip = max(allowed_flips, key=lambda fl: pv_by_flip[fl]['palm_vs_est_target_gap_m'])
        else:
            best_pre_flip = False
        pv = pv_by_flip[best_pre_flip]
        feats = dict(
            pitch_deg=round(pitch_deg, 2),
            azimuth_deg=round(az_deg, 2),
            roll_deg=round(roll_deg, 2),
            grasp_z_m=round(gz_m, 4),
            est_grasp_width_m=round(grasp.grasp_width_m, 4),
            pregrasp_opening_m=round(grasp.resolved_pregrasp_opening_m(), 4),
            **width_meta,
            rm4d_score=round(rm_score, 4),
            palm_clear_deterministic=bool(palm_ok),
            **pv,
            # 融合单帧观测质量特征（为 Ch.3 MLP 数据集统一准备）
            obs_valid_points=est.valid_points,
            obs_visible_face_count=est.visible_face_count,
            obs_arc_span_deg=est.arc_span_deg,
            obs_fit_residual_mm=est.fit_residual_mm,
            obs_inlier_ratio=est.inlier_ratio,
            obs_bottom_visible_ratio=est.bottom_visible_ratio,
            obs_geometry_uncertain=bool(est.geometry_uncertain),
            obs_center_uncertainty_m=est.center_uncertainty_m,
            obs_width_uncertainty_m=est.width_uncertainty_m,
        )
        if seg_target_confidence is not None:
            feats['seg_target_confidence'] = round(float(seg_target_confidence), 4)
        # 快速先验排序（仅用于从粗采样挑出局部细化与 K_plan 规划候选）
        fast_score = (
            2.2 * rm_score
            + 1.0 * pv['corridor_known_free_ratio']
            + 0.6 * pv['palm_known_free_ratio']
            + 0.7 * pv['contact_bilateral_vis']
            - 1.2 * pv['corridor_known_occupied_obs_ratio']
            - 1.0 * pv['palm_known_occupied_obs_ratio']
            - 0.35 * pv['corridor_unknown_ratio']
            - 0.25 * pv['palm_unknown_ratio']
            + 12.0 * min(pv['palm_vs_est_target_gap_m'], 0.025)
            - (0.0 if palm_ok else 3.0)
        )
        return dict(
            grasp=grasp, pitch_deg=pitch_deg, azimuth_deg=az_deg, roll_deg=roll_deg,
            l1_ok=True, l1_reason='ok', palm_ok=palm_ok, allowed_flips=allowed_flips,
            pv_by_flip=pv_by_flip, palm_ok_by_flip=palm_ok_by_flip,
            fast_score=fast_score, feats=feats,
        )

    coarse_items = []
    n_palm_rej = 0
    for p_deg in coarse_pitches:
        az_list = (0.0,) if p_deg == 0.0 else coarse_azimuths
        for a_deg in az_list:
            for gz in z_levels:
                item = _evaluate_raw(p_deg, a_deg, gz)
                if item is None:
                    continue
                if item['l1_ok']:
                    if not item['palm_ok']:
                        n_palm_rej += 1
                    coarse_items.append(item)

    # 选择多样性粗种子做局部连续细化（非均匀连续倾角/方位角，避免锁死 0/45/90 离散格）
    viable_coarse = [x for x in coarse_items if x['palm_ok'] and x['feats']['rm4d_score'] > 0.05]
    viable_coarse.sort(key=lambda x: -x['fast_score'])
    seeds_for_refine = []
    for item in viable_coarse:
        if all(
            abs(item['pitch_deg'] - s['pitch_deg']) > 12.0 or abs(item['azimuth_deg'] - s['azimuth_deg']) > 14.0
            for s in seeds_for_refine
        ):
            seeds_for_refine.append(item)
        if len(seeds_for_refine) >= 6:
            break

    refined_items = list(viable_coarse)
    for sd in seeds_for_refine:
        for dp in (-7.5, 7.5):
            np_deg = float(np.clip(sd['pitch_deg'] + dp, 0.0, 90.0))
            for da in (-8.0, 0.0, 8.0):
                if np_deg == 0.0 and da != 0.0:
                    continue
                na_deg = float(np.clip(sd['azimuth_deg'] + da, -55.0, 55.0))
                it = _evaluate_raw(np_deg, na_deg, sd['grasp'].grasp_center_w[2])
                if it is not None and it['l1_ok'] and it['palm_ok'] and it['feats']['rm4d_score'] > 0.05:
                    refined_items.append(it)

    # 多样性去重并按固定计算预算 k_plan_budget 挑出进入完整在线规划的候选集合
    refined_items.sort(key=lambda x: -x['fast_score'])
    to_plan = []
    for item in refined_items:
        if all(
            abs(item['pitch_deg'] - p['pitch_deg']) > 6.0
            or abs(item['azimuth_deg'] - p['azimuth_deg']) > 7.5
            or abs(item['grasp'].grasp_center_w[2] - p['grasp'].grasp_center_w[2]) > 0.012
            for p in to_plan
        ):
            to_plan.append(item)
        if len(to_plan) >= k_plan_budget:
            break
    t_cand_ms = (time.perf_counter() - t_cand0) * 1000.0

    # 5) 严格零真值在线规划（仅用静态固定结构 + 观测障碍物 AABB + 估计目标 HeldObjectSpec）
    t_plan0 = time.perf_counter()
    est_spec = est.to_estimated_spec('estimated_target')
    est_world_T = est.world_pose_matrix()
    evaluated: list[EvaluatedCandidate] = []
    for idx, item in enumerate(to_plan):
        grasp = item['grasp']
        plan = planner.plan(
            q_plan_start, grasp, base_pose,
            validator=online_validator,
            scene_body_poses={},
            target_prim_prefix='',
            target_object_spec=est_spec,
            target_world_pose=est_world_T,
            early_exit=True,
            allowed_flips=item['allowed_flips'],
        )
        feats = dict(item['feats'])
        # 按实际规划选中的翻转分支更新掌部净空与三态可见性特征，确保特征与最终评分严格匹配真实腕部姿态
        if plan.q_grasp is not None:
            actual_flip = bool(plan.flipped_180)
            pv_final = item['pv_by_flip'][actual_flip]
            feats.update(pv_final)
            feats['palm_clear_deterministic'] = bool(item['palm_ok_by_flip'][actual_flip])
        feats['fast_score'] = round(float(item['fast_score']), 4)
        feats['pre_plan_rank'] = int(idx + 1)
        feats['ik_feasible'] = bool(plan.q_grasp is not None)
        feats['flipped_180'] = bool(plan.flipped_180) if plan.q_grasp is not None else None
        feats['min_joint_margin_deg'] = round(float(plan.min_joint_margin_deg), 2) if plan.q_grasp is not None else 0.0
        feats['sigma_min_6d'] = round(float(plan.sigma_min_6d), 4) if plan.q_grasp is not None else 0.0
        pre_clr = float(plan.pregrasp_validation.min_external_clearance_m) if plan.pregrasp_validation is not None else -1.0
        app_clr = float(plan.approach_validation.min_external_clearance_m) if plan.approach_validation is not None else -1.0
        feats['online_pregrasp_clearance_m'] = round(pre_clr, 4) if plan.pregrasp_validation is not None else None
        feats['online_approach_clearance_m'] = round(app_clr, 4) if plan.approach_validation is not None else None

        if plan.valid:
            min_clr = min(pre_clr, app_clr)
            online_score = (
                0.04 * float(plan.min_joint_margin_deg)
                + 25.0 * min(min_clr, 0.040)
                + 12.0 * min(feats['palm_vs_est_target_gap_m'], 0.025)
                + 1.0 * feats['corridor_known_free_ratio']
                + 0.7 * feats['contact_bilateral_vis']
                - 0.45 * feats['corridor_unknown_ratio']
                - 0.30 * feats['palm_unknown_ratio']
                - 1.5 * feats['corridor_known_occupied_obs_ratio']
            )
        else:
            online_score = -100.0 + float(item['fast_score'])

        evaluated.append(EvaluatedCandidate(
            candidate_id=f'cand_{idx:02d}',
            grasp=grasp,
            pitch_deg=float(item['pitch_deg']),
            azimuth_deg=float(item['azimuth_deg']),
            roll_deg=float(item['roll_deg']),
            features=feats,
            l1_ok=True,
            l1_reason='ok',
            plan=plan,
            fast_score=round(float(item['fast_score']), 4),
            pre_plan_rank=int(idx + 1),
            online_score=round(float(online_score), 4),
        ))

    evaluated.sort(key=lambda c: (int(c.plan is not None and c.plan.valid), c.online_score), reverse=True)
    for r_i, cand in enumerate(evaluated, 1):
        cand.rank = r_i
    feasible = [c for c in evaluated if c.plan is not None and c.plan.valid]
    n_l2 = sum(1 for c in evaluated if c.plan is not None and c.plan.q_grasp is None)
    n_l3 = sum(
        1 for c in evaluated
        if c.plan is not None and c.plan.q_grasp is not None
        and c.plan.pregrasp_validation is not None and not c.plan.pregrasp_validation.valid
    )
    n_l4 = sum(
        1 for c in evaluated
        if c.plan is not None and c.plan.q_grasp is not None
        and (c.plan.pregrasp_validation is None or c.plan.pregrasp_validation.valid)
        and c.plan.approach_validation is not None and not c.plan.approach_validation.valid
    )
    selected = feasible[0] if feasible else None
    t_plan_ms = (time.perf_counter() - t_plan0) * 1000.0

    return ObservedCandidatePipelineResult(
        estimate=est,
        observed_obstacle_shapes=obs_shapes,
        observed_target_points=cleaned_t_pts,
        observed_obstacle_points=cleaned_o_pts,
        candidates=evaluated,
        selected=selected,
        timings_ms=dict(
            backproject_ms=round(t_bp_ms, 2),
            geometry_fit_ms=round(t_fit_ms, 2),
            obstacle_cluster_ms=round(t_obs_ms, 2),
            coarse_refine_vis_ms=round(t_cand_ms, 2),
            online_planning_ms=round(t_plan_ms, 2),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
        num_coarse_generated=len(coarse_items),
        num_palm_rejected=n_palm_rej,
        num_planned=len(evaluated),
        num_planning_feasible=len(feasible),
        num_l2_ik_rejected=n_l2,
        num_l3_collision_rejected=n_l3,
        num_l4_collision_rejected=n_l4,
    )
