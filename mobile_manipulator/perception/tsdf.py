"""纯在线 40³ 窄带 TSDF 积分器（与 Open3D UniformTSDFVolume 对齐，零真值、零 ROS 依赖）。"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np


class NumpyUniformTSDFVolume:
    """与 Open3D `UniformTSDFVolume` + `vgn/perception.py::TSDFVolume` 数学对齐的纯 NumPy 40³ TSDF 积分器。

    对齐细节：
    - 体积尺寸 `size = 0.30 m`，分辨率 `resolution = 40`，`voxel_size = 0.0075 m`，`sdf_trunc = 4 * voxel_size = 0.030 m`；
    - 体素中心位于 `((i + 0.5) * vs, (j + 0.5) * vs, (k + 0.5) * vs)`，原点在立方体最小角 `[0, 0, 0]`；
    - 外参约定与 Open3D / `vgn/perception.py` 一致：`T_cam_tsdf`（从 TSDF 系变换到 ROS optical 相机系）；
    - 输出 `(1, 40, 40, 40) float32`：未观测体素为 `0.0`，已观测体素按 Open3D `extract_voxel_point_cloud`
      编码 `(tsdf + 1.0) / 2.0 ∈ (0, 1]`（表面外自由空间 `> 0.5`，表面零交叉 `= 0.5`，表面内 `(0, 0.5)`）。
    """

    def __init__(self, size: float = 0.30, resolution: int = 40, depth_trunc: float = 2.0):
        self.size = float(size)
        self.resolution = int(resolution)
        self.voxel_size = self.size / self.resolution
        self.sdf_trunc = 4.0 * self.voxel_size
        self.depth_trunc = float(depth_trunc)

        # 预计算 (N, 3) 体素中心坐标（N = 40^3 = 64000）
        coords = (np.arange(self.resolution, dtype=np.float32) + 0.5) * np.float32(self.voxel_size)
        gx, gy, gz = np.meshgrid(coords, coords, coords, indexing='ij')
        self._centers = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (64000, 3)
        self._tsdf = np.zeros(self._centers.shape[0], dtype=np.float32)
        self._weight = np.zeros(self._centers.shape[0], dtype=np.float32)

    def integrate(
        self,
        depth_m: np.ndarray,
        K: np.ndarray,
        T_cam_tsdf: np.ndarray,
        valid_depth: np.ndarray | None = None,
    ) -> None:
        depth = np.asarray(depth_m, dtype=np.float32)
        H, W = depth.shape
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        R = np.asarray(T_cam_tsdf[:3, :3], dtype=np.float32)
        t = np.asarray(T_cam_tsdf[:3, 3], dtype=np.float32)

        pts_c = self._centers @ R.T + t[None, :]
        z = pts_c[:, 2]
        in_front = z > 0.02
        if not np.any(in_front):
            return

        u = np.floor(fx * pts_c[:, 0] / np.where(in_front, z, 1.0) + cx + 0.5).astype(np.int32)
        v = np.floor(fy * pts_c[:, 1] / np.where(in_front, z, 1.0) + cy + 0.5).astype(np.int32)
        in_img = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(in_img)[0]
        if idx.size == 0:
            return

        uu = u[idx]
        vv = v[idx]
        d_val = depth[vv, uu]
        ok = np.isfinite(d_val) & (d_val > 0.02) & (d_val <= self.depth_trunc)
        if valid_depth is not None:
            ok &= np.asarray(valid_depth, dtype=bool)[vv, uu]
        idx = idx[ok]
        if idx.size == 0:
            return
        uu = uu[ok]
        vv = vv[ok]
        d_ok = d_val[ok]

        # 与 Open3D UniformTSDFVolume::IntegrateWithDepthToCameraDistanceMultiplier 逐行一致
        ray_mult = np.sqrt(((uu.astype(np.float32) - cx) / fx) ** 2 + ((vv.astype(np.float32) - cy) / fy) ** 2 + 1.0)
        sdf = (d_ok - z[idx]) * ray_mult
        keep = sdf > -self.sdf_trunc
        idx = idx[keep]
        if idx.size == 0:
            return

        tsdf_obs = np.minimum(1.0, sdf[keep] / np.float32(self.sdf_trunc)).astype(np.float32)
        w_old = self._weight[idx]
        w_new = w_old + 1.0
        self._tsdf[idx] = (self._tsdf[idx] * w_old + tsdf_obs) / w_new
        self._weight[idx] = w_new

    def get_grid(self) -> np.ndarray:
        out = np.zeros_like(self._tsdf, dtype=np.float32)
        # 与 Open3D UniformTSDFVolume::ExtractVoxelPointCloud() 逐行一致：
        # 仅提取窄带 (weight != 0 && -0.98 <= tsdf < 0.98)，远离表面的空区保持 0.0！
        band = (self._weight > 0.0) & (self._tsdf < 0.98) & (self._tsdf >= -0.98)
        out[band] = 0.5 * (self._tsdf[band] + 1.0)
        return out.reshape(1, self.resolution, self.resolution, self.resolution)

    def stats(self) -> dict[str, Any]:
        grid = self.get_grid()[0]
        n_obs = int((self._weight > 0).sum())
        n_out = int((grid > 0.5).sum())
        n_in = int(((grid > 1e-3) & (grid < 0.5)).sum())
        n_near = int(((grid >= 0.35) & (grid <= 0.65)).sum())
        return dict(
            resolution=self.resolution,
            size_m=self.size,
            voxel_size_m=self.voxel_size,
            n_observed_voxels=n_obs,
            n_outside_voxels=n_out,
            n_inside_voxels=n_in,
            n_near_surface_voxels=n_near,
        )


def build_tsdf_from_saved_views(
    views: Sequence[Any],
    target_points_w: np.ndarray,
    floor_z_m: float,
    *,
    tsdf_size_m: float = 0.30,
    resolution: int = 40,
    table_height_in_tsdf_m: float = 0.05,
    use_open3d_if_available: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """根据纯在线多视角深度图与目标点云锚点构建 VGN 40³ TSDF 体积（严禁读取三维真值）。

    返回:
        tsdf_grid: (1, 40, 40, 40) float32
        tsdf_origin_w: (3,) float64，TSDF 立方体最小角在世界系中的位置（TSDF 轴与世界轴平行）
        meta: 体素框放置、裁切与观测统计
    """
    t0 = time.perf_counter()
    pts = np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) >= 10:
        # 用在线观测目标点云的水平包络中点作为锚点，避免单面点云向相机侧偏置过大
        lo_xy = np.percentile(pts[:, :2], 2.0, axis=0)
        hi_xy = np.percentile(pts[:, :2], 98.0, axis=0)
        anchor_xy = 0.5 * (lo_xy + hi_xy)
    elif len(pts) > 0:
        anchor_xy = np.mean(pts[:, :2], axis=0)
    else:
        raise ValueError('Cannot place VGN TSDF volume without online target_points_w')

    origin_w = np.array([
        float(anchor_xy[0]) - 0.5 * tsdf_size_m,
        float(anchor_xy[1]) - 0.5 * tsdf_size_m,
        float(floor_z_m) - float(table_height_in_tsdf_m),
    ], dtype=np.float64)

    T_world_tsdf = np.eye(4, dtype=np.float64)
    T_world_tsdf[:3, 3] = origin_w

    backend_used = 'numpy_curless_levoy'
    if use_open3d_if_available:
        try:
            import open3d as o3d  # noqa: F401
            from vgn.perception import CameraIntrinsic, TSDFVolume
            from vgn.utils.transform import Transform

            vol = TSDFVolume(tsdf_size_m, resolution)
            for vf in views:
                H, W = vf.depth_m.shape
                K = np.asarray(vf.K, dtype=np.float64)
                intr = CameraIntrinsic(W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
                T_cam_tsdf = np.linalg.inv(np.asarray(vf.T_world_optical, dtype=np.float64)) @ T_world_tsdf
                d_clean = np.where(np.asarray(vf.valid_depth, dtype=bool), np.asarray(vf.depth_m, dtype=np.float32), 0.0).astype(np.float32)
                vol.integrate(d_clean, intr, Transform.from_matrix(T_cam_tsdf))
            grid = vol.get_grid()
            backend_used = 'open3d_official'
            v_stats = dict(
                resolution=resolution,
                size_m=tsdf_size_m,
                voxel_size_m=tsdf_size_m / resolution,
                n_observed_voxels=int((grid > 0.0).sum()),
                n_outside_voxels=int((grid > 0.5).sum()),
                n_inside_voxels=int(((grid > 1e-3) & (grid < 0.5)).sum()),
                n_near_surface_voxels=int(((grid >= 0.35) & (grid <= 0.65)).sum()),
            )
        except ImportError:
            use_open3d_if_available = False

    if not use_open3d_if_available:
        vol_np = NumpyUniformTSDFVolume(size=tsdf_size_m, resolution=resolution, depth_trunc=2.0)
        for vf in views:
            T_cam_tsdf = np.linalg.inv(np.asarray(vf.T_world_optical, dtype=np.float64)) @ T_world_tsdf
            vol_np.integrate(vf.depth_m, vf.K, T_cam_tsdf, valid_depth=vf.valid_depth)
        grid = vol_np.get_grid()
        v_stats = vol_np.stats()

    in_box = (
        (pts[:, 0] >= origin_w[0]) & (pts[:, 0] <= origin_w[0] + tsdf_size_m)
        & (pts[:, 1] >= origin_w[1]) & (pts[:, 1] <= origin_w[1] + tsdf_size_m)
        & (pts[:, 2] >= origin_w[2]) & (pts[:, 2] <= origin_w[2] + tsdf_size_m)
    )
    meta = dict(
        tsdf_backend=backend_used,
        tsdf_origin_w=[round(float(x), 5) for x in origin_w],
        tsdf_max_w=[round(float(x + tsdf_size_m), 5) for x in origin_w],
        anchor_xy_online=[round(float(x), 5) for x in anchor_xy],
        table_height_in_tsdf_m=float(table_height_in_tsdf_m),
        n_views_integrated=len(views),
        target_points_in_tsdf_ratio=round(float(in_box.mean()), 4) if len(pts) > 0 else 0.0,
        tsdf_build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        **v_stats,
    )
    return grid, origin_w, meta


