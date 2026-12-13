"""多视角 RGB-D 目标/障碍物估计器；纯 NumPy，零仿真真值依赖。"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from mobile_manipulator.perception.rgbd import PerceptionConfig, VoxelAccumulator, perceive


@dataclass(frozen=True)
class EstimatorConfig:
    table_height_m: float = 0.50
    nominal_target_size_m: float = 0.05
    voxel_m: float = 0.005
    obstacle_padding_m: float = 0.008
    perception: PerceptionConfig = PerceptionConfig(
        reference_roi=((0.86, -0.35, 0.49), (1.28, 0.35, 0.78)),
        min_component_pixels=8,
        min_depth_pixels=8,
    )


class MultiViewEstimator:
    """跨视点累加目标与障碍物点云，并输出带表面偏置修正的 3D 估计与不确定度。"""

    def __init__(self, cfg: EstimatorConfig = EstimatorConfig()):
        self.cfg = cfg
        self.target_acc = VoxelAccumulator(cfg.voxel_m)
        self.obstacle_acc = VoxelAccumulator(cfg.voxel_m)
        self.camera_positions: list[np.ndarray] = []
        self.last_frame_stats: dict = {}

    def reset(self, generation=None):
        self.target_acc.reset(generation)
        self.obstacle_acc.reset(generation)
        self.camera_positions = []
        self.last_frame_stats = {}

    def update(self, frame, *, view_id: str) -> dict:
        measured = perceive(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical, self.cfg.perception)
        t_fuse = self.target_acc.add(measured['target_points'], view_id=view_id, generation=frame.reset_generation)
        o_fuse = self.obstacle_acc.add(measured['obstacle_points'], view_id=view_id, generation=frame.reset_generation)
        self.camera_positions.append(np.asarray(frame.T_world_optical[:3, 3], dtype=float).copy())
        self.last_frame_stats = dict(
            view_id=view_id,
            target_pixels=int(measured['target']['visible_pixels']),
            target_valid_depth_ratio=float(measured['target']['valid_depth_ratio']),
            obstacle_pixels=int(measured['obstacle']['visible_pixels']),
            new_target_voxels=int(t_fuse['new_voxels']),
            new_obstacle_voxels=int(o_fuse['new_voxels']),
            measured=measured,
        )
        return self.summary()

    def estimate_target(self) -> dict:
        pts = self.target_acc.points
        size = self.cfg.nominal_target_size_m
        half = 0.5 * size
        if len(pts) < 6:
            return dict(
                seen=False,
                voxel_count=int(len(pts)),
                center_m=None,
                extent_m=np.zeros(3, dtype=float),
                coverage=0.0,
                uncertainty_m=0.08,
                aabb_min=None,
                aabb_max=None,
            )

        # 用 5%-95% 分位数抗边缘飞点
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        extent = np.maximum(hi - lo, 0.0)
        mid = 0.5 * (lo + hi)

        # Z 方向：桌面高度 + 半高先验更稳，兼顾顶部观测
        z_est = self.cfg.table_height_m + half
        if hi[2] > self.cfg.table_height_m + 0.02:
            z_est = float(np.clip(hi[2] - half, self.cfg.table_height_m + 0.015, self.cfg.table_height_m + size))

        # XY 方向表面偏置修正：如果某轴可见跨度远小于名义边长，沿平均观测射线方向向内部回推半个未见厚度
        mean_cam = np.mean(self.camera_positions, axis=0) if self.camera_positions else np.array([0.75, 0.0, 0.68])
        ray_xy = mid[:2] - mean_cam[:2]
        ray_norm = float(np.linalg.norm(ray_xy))
        ray_dir = ray_xy / ray_norm if ray_norm > 1e-6 else np.array([1.0, 0.0])

        xy_est = mid[:2].copy()
        for axis in (0, 1):
            missing = max(0.0, size - float(extent[axis]))
            # 只有看到完整宽度的比例越高，回推修正越小
            xy_est[axis] += 0.45 * missing * float(np.sign(ray_dir[axis])) * min(1.0, abs(float(ray_dir[axis])) + 0.25)

        center = np.array([xy_est[0], xy_est[1], z_est], dtype=float)

        # 几何完整度 coverage in [0, 1]：同时看 XY/Z 跨度覆盖与体素数量
        span_x = min(1.0, float(extent[0]) / (0.85 * size))
        span_y = min(1.0, float(extent[1]) / (0.85 * size))
        span_z = min(1.0, float(extent[2]) / (0.75 * size))
        # 多视角看到足够多体素（5cm 立方体 2-3 个面在 5mm 体素下约 120-260 个体素）
        density = min(1.0, float(len(pts)) / 100.0)
        coverage = float(np.clip(0.30 * span_x + 0.30 * span_y + 0.15 * span_z + 0.25 * density, 0.0, 1.0))

        # 估计不确定度（米）：覆盖越低，中心偏差风险越大
        missing_xy = max(0.0, size - float(extent[0])) + max(0.0, size - float(extent[1]))
        uncertainty = float(np.clip(0.005 + 0.35 * missing_xy + 0.025 * (1.0 - density), 0.005, 0.08))

        return dict(
            seen=True,
            voxel_count=int(len(pts)),
            center_m=center,
            extent_m=extent,
            coverage=coverage,
            uncertainty_m=uncertainty,
            aabb_min=lo,
            aabb_max=hi,
        )

    def estimate_obstacle(self) -> dict:
        pts = self.obstacle_acc.points
        if len(pts) < 10:
            return dict(
                seen=False,
                voxel_count=int(len(pts)),
                center_m=None,
                aabb_min=None,
                aabb_max=None,
                size_m=np.zeros(3, dtype=float),
            )
        lo = np.percentile(pts, 3, axis=0) - self.cfg.obstacle_padding_m
        hi = np.percentile(pts, 97, axis=0) + self.cfg.obstacle_padding_m
        lo[2] = min(lo[2], self.cfg.table_height_m)
        center = 0.5 * (lo + hi)
        return dict(
            seen=True,
            voxel_count=int(len(pts)),
            center_m=center,
            aabb_min=lo,
            aabb_max=hi,
            size_m=np.maximum(hi - lo, 0.0),
        )

    def summary(self) -> dict:
        return dict(
            target=self.estimate_target(),
            obstacle=self.estimate_obstacle(),
            last_frame=self.last_frame_stats,
            num_views=len(self.camera_positions),
        )
