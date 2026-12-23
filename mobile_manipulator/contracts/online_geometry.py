"""纯在线可观测几何估计与代理物体规格数据结构（严禁含动态物体真值）。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np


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
