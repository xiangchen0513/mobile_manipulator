"""统一三维欧氏距离场（UniformESDFGrid）数据契约、坐标变换、跨进程序列化与解析基准工具。

核心对齐约定（B1 cuRobo V2 Mapper 与 B2 nvblox_torch 强制共同遵守）：
1. 轴序（axis_order='xyz'）：三维张量形状严格为 `(nx, ny, nz)`（X 最慢，Z 最快），
   展平索引 `idx = ix * ny * nz + iy * nz + iz`，与 cuRobo V2 `VoxelGrid.feature_tensor`
   和 `data_voxel.py` Warp 碰撞核内存布局 1:1 对齐；
2. 体素中心公式（网格局部系，以网格几何中心为原点）：
     local_x(ix) = (ix - (nx - 1) / 2.0) * voxel_size_m
     local_y(iy) = (iy - (ny - 1) / 2.0) * voxel_size_m
     local_z(iz) = (iz - (nz - 1) / 2.0) * voxel_size_m
   与 cuRobo V2 `MapperCfg.voxel_to_world`、`builder_esdf.py::_esdf_to_tsdf_voxel_coords`
   和 `test_motion_planner_esdf.py` 完全一致；
3. 单位与符号约定：
   - 单位：`m`（米）；
   - 符号（`sign_convention='negative_inside_positive_outside'`）：障碍内部 `< 0`，表面 `= 0`，外部空闲 `> 0`；
   - 未知区域：显式以独立布尔掩膜 `observed_mask`（True=有观测支撑，False=未观测/未知）记录，
     并显式记录 `unknown_fill_value_m` 与 `unknown_policy`，绝不隐式把未知当成空闲；
4. 规划坐标系变换：
   - 建图始终在固定任务/世界系（`frame_id='world'` 或 `'task'`）维护；
   - 规划站位变更至 `base_pose_w = (bx, by, byaw)` 时，通过刚体变换
     `T_base_grid = inverse(T_world_base) @ T_world_grid` 仅更新网格位姿 `pose_wxyz`，
     不重采样、不把旧视角重新锚定到新底盘；
5. 完整溯源元数据：强制记录 `frame_id`、`units`、`axis_order`、`sign_convention`、
   `view_names_order`、`data_source`、`backend_name`、`backend_version` 与内容哈希 `map_version_hash`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz, _se2_world_to_base


CANONICAL_AXIS_ORDER = 'xyz'
CANONICAL_UNITS = 'm'
CANONICAL_SIGN_CONVENTION = 'negative_inside_positive_outside'


@dataclass
class UniformESDFGrid:
    """跨建图后端与规划适配器的统一三维 ESDF 网格容器。"""

    name: str
    esdf_m: np.ndarray                          # (nx, ny, nz) float32, meters, <0 inside, >0 outside
    observed_mask: np.ndarray                   # (nx, ny, nz) bool, True=observed, False=unknown
    voxel_size_m: float
    center_pose_wxyz: tuple[float, float, float, float, float, float, float]  # [cx, cy, cz, qw, qx, qy, qz]
    frame_id: str = 'world'
    units: str = CANONICAL_UNITS
    axis_order: str = CANONICAL_AXIS_ORDER
    sign_convention: str = CANONICAL_SIGN_CONVENTION
    unknown_policy: str = 'explicit_mask'       # e.g. 'curobo_optimistic_edt' | 'nvblox_kIgnore' | 'nvblox_kFree' | 'nvblox_kOccupied'
    unknown_fill_value_m: float = 100.0
    backend_name: str = 'unknown'
    backend_version: str = 'unknown'
    data_source: str = 'unknown'
    view_names_order: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    # 15D/15I 分离式证据掩膜（可选，向后兼容历史 v1/v2 .npz）：
    # - backend_known_mask: 建图后端原生已知/有效区域（如 nvblox 非未知哨兵 / cuRobo 有效距离场）
    # - camera_observed_mask: 历史累计传感器深度视锥观测区（camera_free_mask | camera_surface_band_mask）
    # - camera_free_mask: 历史累计空闲证据（曾观测到 depth_min < zc < d_obs - trunc）
    # - camera_surface_band_mask: 历史累计表面截断带证据（曾观测到 |zc - d_obs| <= trunc）
    # - camera_current_free_mask: 最近一次有效观测为明确空闲的体素（与 current_surface_band 互斥，无深度帧不误清）
    # - camera_current_surface_band_mask: 最近一次有效观测为表面截断带的体素（与 current_free 互斥，无深度帧不误清）
    backend_known_mask: np.ndarray | None = None
    camera_observed_mask: np.ndarray | None = None
    camera_free_mask: np.ndarray | None = None
    camera_surface_band_mask: np.ndarray | None = None
    camera_current_free_mask: np.ndarray | None = None
    camera_current_surface_band_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.esdf_m = np.ascontiguousarray(self.esdf_m, dtype=np.float32)
        self.observed_mask = np.ascontiguousarray(self.observed_mask, dtype=bool)
        if self.esdf_m.ndim != 3:
            raise ValueError(f'esdf_m must be 3D (nx, ny, nz), got shape {self.esdf_m.shape}')
        if self.observed_mask.shape != self.esdf_m.shape:
            raise ValueError(
                f'observed_mask shape {self.observed_mask.shape} != esdf_m shape {self.esdf_m.shape}'
            )
        for attr in (
            'backend_known_mask',
            'camera_observed_mask',
            'camera_free_mask',
            'camera_surface_band_mask',
            'camera_current_free_mask',
            'camera_current_surface_band_mask',
        ):
            val = getattr(self, attr)
            if val is not None:
                arr = np.ascontiguousarray(val, dtype=bool)
                if arr.shape != self.esdf_m.shape:
                    raise ValueError(f'{attr} shape {arr.shape} != esdf_m shape {self.esdf_m.shape}')
                setattr(self, attr, arr)
        self.voxel_size_m = float(self.voxel_size_m)
        if self.voxel_size_m <= 0.0:
            raise ValueError(f'voxel_size_m must be positive, got {self.voxel_size_m}')
        if len(self.center_pose_wxyz) != 7:
            raise ValueError(f'center_pose_wxyz must have 7 values [x,y,z,qw,qx,qy,qz], got {len(self.center_pose_wxyz)}')
        self.center_pose_wxyz = tuple(float(v) for v in self.center_pose_wxyz)
        if self.units != CANONICAL_UNITS:
            raise ValueError(f'Only units={CANONICAL_UNITS!r} supported, got {self.units!r}')
        if self.axis_order != CANONICAL_AXIS_ORDER:
            raise ValueError(f'Only axis_order={CANONICAL_AXIS_ORDER!r} supported, got {self.axis_order!r}')
        if self.sign_convention != CANONICAL_SIGN_CONVENTION:
            raise ValueError(
                f'Only sign_convention={CANONICAL_SIGN_CONVENTION!r} supported, got {self.sign_convention!r}'
            )
        self.view_names_order = tuple(str(v) for v in self.view_names_order)

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        return (int(self.esdf_m.shape[0]), int(self.esdf_m.shape[1]), int(self.esdf_m.shape[2]))

    @property
    def dims_m(self) -> tuple[float, float, float]:
        nx, ny, nz = self.shape_xyz
        vs = self.voxel_size_m
        return (nx * vs, ny * vs, nz * vs)

    @property
    def center_xyz(self) -> np.ndarray:
        return np.asarray(self.center_pose_wxyz[:3], dtype=np.float64)

    @property
    def quat_wxyz(self) -> np.ndarray:
        return np.asarray(self.center_pose_wxyz[3:7], dtype=np.float64)

    def pose_matrix(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        qw, qx, qy, qz = self.center_pose_wxyz[3:7]
        T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        T[:3, 3] = self.center_xyz
        return T

    def map_version_hash(self) -> str:
        """内容+位姿+分辨率确定性 SHA-256 签名（用于规划器缓存防陈旧）。"""
        h = hashlib.sha256()
        h.update(f'{self.name}|{self.frame_id}|{self.voxel_size_m:.6f}|{self.shape_xyz}|'.encode('utf-8'))
        h.update(f'{self.center_pose_wxyz}|{self.unknown_policy}|{self.backend_name}|'.encode('utf-8'))
        h.update(self.esdf_m.tobytes())
        h.update(self.observed_mask.tobytes())
        # 仅当存在扩展证据掩膜时纳入哈希，保持与历史 v1/v2 .npz 校验完全兼容
        for attr in (
            'backend_known_mask',
            'camera_observed_mask',
            'camera_free_mask',
            'camera_surface_band_mask',
            'camera_current_free_mask',
            'camera_current_surface_band_mask',
        ):
            arr = getattr(self, attr)
            if arr is not None:
                h.update(f'|{attr}:'.encode('utf-8'))
                h.update(arr.tobytes())
        return h.hexdigest()[:16]

    def voxel_centers_local(self) -> np.ndarray:
        """返回网格局部系全部体素中心 (nx, ny, nz, 3) float64。"""
        nx, ny, nz = self.shape_xyz
        vs = self.voxel_size_m
        xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
        ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
        zs = (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        return np.stack([gx, gy, gz], axis=-1)

    def voxel_centers_in_frame(self) -> np.ndarray:
        """返回当前 frame_id 下全部体素中心 (nx, ny, nz, 3) float64。"""
        local = self.voxel_centers_local().reshape(-1, 3)
        T = self.pose_matrix()
        pts = local @ T[:3, :3].T + T[:3, 3]
        return pts.reshape(*self.shape_xyz, 3)

    def _effective_voxel_observed_mask(self) -> np.ndarray:
        """返回严格用于 CPU 插值可信度判定的体素有效观测掩膜（排除非有限值与分离掩膜未支撑格）。"""
        eff = self.observed_mask & np.isfinite(self.esdf_m)
        if self.backend_known_mask is not None:
            eff = eff & self.backend_known_mask
        if self.camera_observed_mask is not None:
            eff = eff & self.camera_observed_mask
        return eff

    def _query_trilinear_core(
        self,
        points: np.ndarray,
        *,
        out_of_bounds_value: float = float('nan'),
        weight_eps: float = 1e-7,
    ) -> dict[str, Any]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        if n == 0:
            empty_f = np.empty((0,), dtype=np.float32)
            empty_b = np.empty((0,), dtype=bool)
            empty_i = np.empty((0,), dtype=np.int32)
            return {
                'distances_m': empty_f,
                'raw_distances_m': empty_f,
                'in_bounds': empty_b,
                'out_of_bounds': empty_b,
                'observed': empty_b,
                'reliable': empty_b,
                'nearest_observed': empty_b,
                'unknown_in_bounds': empty_b,
                'has_unknown_nonzero_corner': empty_b,
                'n_nonzero_weight_corners': empty_i,
                'n_nonzero_observed_corners': empty_i,
                'n_nonzero_backend_known_corners': empty_i if self.backend_known_mask is not None else None,
                'n_nonzero_camera_observed_corners': empty_i if self.camera_observed_mask is not None else None,
                'backend_known': empty_b if self.backend_known_mask is not None else None,
                'camera_observed': empty_b if self.camera_observed_mask is not None else None,
                'camera_free': empty_b if self.camera_free_mask is not None else None,
                'camera_surface_band': empty_b if self.camera_surface_band_mask is not None else None,
                'camera_current_free': empty_b if self.camera_current_free_mask is not None else None,
                'camera_current_surface_band': empty_b if self.camera_current_surface_band_mask is not None else None,
            }

        T_inv = np.linalg.inv(self.pose_matrix())
        local = pts @ T_inv[:3, :3].T + T_inv[:3, 3]
        nx, ny, nz = self.shape_xyz
        vs = self.voxel_size_m

        fx = local[:, 0] / vs + 0.5 * (nx - 1)
        fy = local[:, 1] / vs + 0.5 * (ny - 1)
        fz = local[:, 2] / vs + 0.5 * (nz - 1)

        in_bounds = (
            (fx >= 0.0) & (fx <= nx - 1)
            & (fy >= 0.0) & (fy <= ny - 1)
            & (fz >= 0.0) & (fz <= nz - 1)
        )
        raw_d = np.full((n,), float(out_of_bounds_value), dtype=np.float32)
        rel_d = np.full((n,), float(out_of_bounds_value), dtype=np.float32)
        strict_obs = np.zeros((n,), dtype=bool)
        nearest_obs = np.zeros((n,), dtype=bool)
        has_unk_corner = np.zeros((n,), dtype=bool)
        n_nz_corners = np.zeros((n,), dtype=np.int32)
        n_nz_obs = np.zeros((n,), dtype=np.int32)
        n_nz_bk = np.zeros((n,), dtype=np.int32) if self.backend_known_mask is not None else None
        n_nz_cam = np.zeros((n,), dtype=np.int32) if self.camera_observed_mask is not None else None

        idx_ok = np.nonzero(in_bounds)[0]
        if len(idx_ok):
            fx_ok, fy_ok, fz_ok = fx[idx_ok], fy[idx_ok], fz[idx_ok]
            x0 = np.clip(np.floor(fx_ok).astype(np.int32), 0, nx - 1)
            y0 = np.clip(np.floor(fy_ok).astype(np.int32), 0, ny - 1)
            z0 = np.clip(np.floor(fz_ok).astype(np.int32), 0, nz - 1)
            x1 = np.minimum(x0 + 1, nx - 1)
            y1 = np.minimum(y0 + 1, ny - 1)
            z1 = np.minimum(z0 + 1, nz - 1)

            wx = (fx_ok - x0).astype(np.float64)
            wy = (fy_ok - y0).astype(np.float64)
            wz = (fz_ok - z0).astype(np.float64)
            wx0, wy0, wz0 = 1.0 - wx, 1.0 - wy, 1.0 - wz

            corner_coords = (
                (x0, y0, z0, wx0 * wy0 * wz0),
                (x0, y0, z1, wx0 * wy0 * wz),
                (x0, y1, z0, wx0 * wy * wz0),
                (x0, y1, z1, wx0 * wy * wz),
                (x1, y0, z0, wx * wy0 * wz0),
                (x1, y0, z1, wx * wy0 * wz),
                (x1, y1, z0, wx * wy * wz0),
                (x1, y1, z1, wx * wy * wz),
            )
            eff_obs_grid = self._effective_voxel_observed_mask()
            val = np.zeros((len(idx_ok),), dtype=np.float64)
            cnt_nz = np.zeros((len(idx_ok),), dtype=np.int32)
            cnt_obs = np.zeros((len(idx_ok),), dtype=np.int32)
            cnt_bk = np.zeros((len(idx_ok),), dtype=np.int32) if n_nz_bk is not None else None
            cnt_cam = np.zeros((len(idx_ok),), dtype=np.int32) if n_nz_cam is not None else None

            for cx, cy, cz, w_c in corner_coords:
                val += self.esdf_m[cx, cy, cz].astype(np.float64) * w_c
                nz_w = w_c > float(weight_eps)
                cnt_nz += nz_w.astype(np.int32)
                cnt_obs += (nz_w & eff_obs_grid[cx, cy, cz]).astype(np.int32)
                if cnt_bk is not None and self.backend_known_mask is not None:
                    cnt_bk += (nz_w & self.backend_known_mask[cx, cy, cz]).astype(np.int32)
                if cnt_cam is not None and self.camera_observed_mask is not None:
                    cnt_cam += (nz_w & self.camera_observed_mask[cx, cy, cz]).astype(np.int32)

            all_ok = (cnt_nz > 0) & (cnt_obs == cnt_nz)
            raw_d[idx_ok] = val.astype(np.float32)
            rel_d[idx_ok] = np.where(all_ok, val, float(out_of_bounds_value)).astype(np.float32)
            strict_obs[idx_ok] = all_ok
            has_unk_corner[idx_ok] = cnt_obs < cnt_nz
            n_nz_corners[idx_ok] = cnt_nz
            n_nz_obs[idx_ok] = cnt_obs
            if n_nz_bk is not None and cnt_bk is not None:
                n_nz_bk[idx_ok] = cnt_bk
            if n_nz_cam is not None and cnt_cam is not None:
                n_nz_cam[idx_ok] = cnt_cam

            rx = np.clip(np.rint(fx_ok).astype(np.int32), 0, nx - 1)
            ry = np.clip(np.rint(fy_ok).astype(np.int32), 0, ny - 1)
            rz = np.clip(np.rint(fz_ok).astype(np.int32), 0, nz - 1)
            nearest_obs[idx_ok] = eff_obs_grid[rx, ry, rz]
        else:
            rx = ry = rz = np.empty((0,), dtype=np.int32)

        def _sample_opt_nearest(mask: np.ndarray | None) -> np.ndarray | None:
            if mask is None:
                return None
            out_m = np.zeros((n,), dtype=bool)
            if len(idx_ok):
                out_m[idx_ok] = mask[rx, ry, rz]
            return out_m

        return {
            'distances_m': rel_d,
            'raw_distances_m': raw_d,
            'in_bounds': in_bounds,
            'out_of_bounds': ~in_bounds,
            'observed': strict_obs,
            'reliable': strict_obs,
            'nearest_observed': nearest_obs,
            'unknown_in_bounds': in_bounds & (~strict_obs),
            'has_unknown_nonzero_corner': has_unk_corner,
            'n_nonzero_weight_corners': n_nz_corners,
            'n_nonzero_observed_corners': n_nz_obs,
            'n_nonzero_backend_known_corners': n_nz_bk,
            'n_nonzero_camera_observed_corners': n_nz_cam,
            'backend_known': _sample_opt_nearest(self.backend_known_mask),
            'camera_observed': _sample_opt_nearest(self.camera_observed_mask),
            'camera_free': _sample_opt_nearest(self.camera_free_mask),
            'camera_surface_band': _sample_opt_nearest(self.camera_surface_band_mask),
            'camera_current_free': _sample_opt_nearest(self.camera_current_free_mask),
            'camera_current_surface_band': _sample_opt_nearest(self.camera_current_surface_band_mask),
        }

    def query_points_trilinear(
        self,
        points: np.ndarray,
        *,
        out_of_bounds_value: float = float('nan'),
        return_raw_when_unknown: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """在当前 frame_id 下用严格三线性插值查询任意 3D 点集合的 ESDF 值与有效观测标志。

        15I 严格规则：
        - 仅当所有非零插值权重（`w > 1e-7`）的角点同时满足有效观测时，才判 `observed_flags=True`
          并返回插值距离；零权重邻角为未知时不影响有效格点判定；
        - 若任一非零权重角点未知（例如邻近未知哨兵 +10 m），`observed_flags=False`，且默认返回
          `out_of_bounds_value`（NaN），严禁将未知哨兵插值结果当作可靠自由距离（仅当显式传
          `return_raw_when_unknown=True` 时在距离数组中保留未过滤原始插值值供诊断）。
        """
        core = self._query_trilinear_core(points, out_of_bounds_value=out_of_bounds_value)
        d = core['raw_distances_m'] if return_raw_when_unknown else core['distances_m']
        return d, core['observed']

    def query_points_detailed(
        self,
        points: np.ndarray,
        *,
        out_of_bounds_value: float = float('nan'),
    ) -> dict[str, Any]:
        """详细查询 3D 点在网格内的严格可靠 ESDF、原始未过滤插值、可用性、未知角点与各类分离证据标记。"""
        return self._query_trilinear_core(points, out_of_bounds_value=out_of_bounds_value)

    def transform_to_base_frame(self, base_pose_w: tuple[float, float, float]) -> 'UniformESDFGrid':
        """将世界系 ESDF 网格刚体变换至规划站位 `base_footprint` 系（不重采样体素张量）。"""
        if self.frame_id not in ('world', 'task'):
            raise ValueError(
                f'transform_to_base_frame expects world/task frame grid, got frame_id={self.frame_id!r}'
            )
        T_bw = _se2_world_to_base(base_pose_w)
        T_wg = self.pose_matrix()
        T_bg = T_bw @ T_wg
        c_b = T_bg[:3, 3]
        q_b = _rotmat_to_wxyz(T_bg[:3, :3])
        if q_b[0] < 0.0:
            q_b = -q_b
        new_meta = dict(self.metadata)
        new_meta['transformed_from_frame'] = self.frame_id
        new_meta['planning_base_pose_w'] = [round(float(v), 6) for v in base_pose_w]
        return UniformESDFGrid(
            name=self.name,
            esdf_m=self.esdf_m.copy(),
            observed_mask=self.observed_mask.copy(),
            voxel_size_m=self.voxel_size_m,
            center_pose_wxyz=(
                float(c_b[0]), float(c_b[1]), float(c_b[2]),
                float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3]),
            ),
            frame_id='base_footprint',
            units=self.units,
            axis_order=self.axis_order,
            sign_convention=self.sign_convention,
            unknown_policy=self.unknown_policy,
            unknown_fill_value_m=self.unknown_fill_value_m,
            backend_name=self.backend_name,
            backend_version=self.backend_version,
            data_source=self.data_source,
            view_names_order=self.view_names_order,
            metadata=new_meta,
            backend_known_mask=(self.backend_known_mask.copy() if self.backend_known_mask is not None else None),
            camera_observed_mask=(self.camera_observed_mask.copy() if self.camera_observed_mask is not None else None),
            camera_free_mask=(self.camera_free_mask.copy() if self.camera_free_mask is not None else None),
            camera_surface_band_mask=(self.camera_surface_band_mask.copy() if self.camera_surface_band_mask is not None else None),
            camera_current_free_mask=(self.camera_current_free_mask.copy() if self.camera_current_free_mask is not None else None),
            camera_current_surface_band_mask=(self.camera_current_surface_band_mask.copy() if self.camera_current_surface_band_mask is not None else None),
        )

    def to_curobo_voxel_grid(
        self,
        *,
        device: str = 'cuda:0',
        unknown_as_occupied: bool = False,
        unknown_occupied_value_m: float = -0.005,
        unknown_free_value_m: float = 10.0,
    ):
        """转换为 cuRobo V2 `VoxelGrid`（(nx, ny, nz) float16，直接对接 MotionPlanner/SceneCollision）。"""
        import torch
        from curobo.scene import VoxelGrid

        arr = self.esdf_m.copy()
        if unknown_as_occupied:
            arr[~self.observed_mask] = float(unknown_occupied_value_m)
        else:
            # 替换任何 NaN/Inf 保证 Warp 核数值安全
            bad = ~np.isfinite(arr)
            if bad.any():
                arr[bad] = float(unknown_free_value_m)
        # 裁剪到 float16 安全范围（避免 1e4/Inf 溢出）
        arr = np.clip(arr, -50.0, 50.0)
        feat = torch.as_tensor(arr, device=device, dtype=torch.float16).contiguous()
        # 规避 cuRobo V2 data_voxel.py 中 float32(dims) / float32(voxel_size) 浮点下舍入缺陷
        # （例如 float32(0.6) / float32(0.01) = 59.999996 -> wp.int32 截断为 59 导致三维步长错位）：
        # 逐轴向上微调 1~2 ULP（~1e-7 m），确保 int(float32(dim)/float32(vs)) == n 且 round(dim/vs) == n。
        vs_f32 = np.float32(self.voxel_size_m)
        dims_safe: list[float] = []
        for n in self.shape_xyz:
            d_f32 = np.float32(float(n) * float(self.voxel_size_m))
            while int(d_f32 / vs_f32) < int(n):
                d_f32 = np.nextafter(d_f32, np.float32(np.inf))
            dims_safe.append(float(d_f32))
        return VoxelGrid(
            name=self.name,
            pose=list(self.center_pose_wxyz),
            dims=dims_safe,
            voxel_size=float(self.voxel_size_m),
            feature_tensor=feat,
            feature_dtype=torch.float16,
        )

    def summary_stats(self) -> dict[str, Any]:
        total = int(self.esdf_m.size)
        obs = self.observed_mask
        n_obs = int(obs.sum())
        n_unk = total - n_obs
        obs_vals = self.esdf_m[obs]
        finite_obs = obs_vals[np.isfinite(obs_vals)]
        n_inside = int((finite_obs < 0.0).sum())
        n_surface = int((np.abs(finite_obs) <= self.voxel_size_m).sum())
        stats = {
            'name': self.name,
            'frame_id': self.frame_id,
            'units': self.units,
            'axis_order': self.axis_order,
            'sign_convention': self.sign_convention,
            'voxel_size_m': self.voxel_size_m,
            'shape_xyz': list(self.shape_xyz),
            'dims_m': [round(v, 5) for v in self.dims_m],
            'center_pose_wxyz': [round(v, 6) for v in self.center_pose_wxyz],
            'total_voxels': total,
            'observed_voxels': n_obs,
            'unknown_voxels': n_unk,
            'unknown_ratio': round(float(n_unk) / max(1, total), 5),
            'observed_inside_voxels': n_inside,
            'observed_near_surface_voxels': n_surface,
            'observed_esdf_min_m': round(float(finite_obs.min()), 5) if len(finite_obs) else None,
            'observed_esdf_max_m': round(float(finite_obs.max()), 5) if len(finite_obs) else None,
            'unknown_policy': self.unknown_policy,
            'backend_name': self.backend_name,
            'backend_version': self.backend_version,
            'data_source': self.data_source,
            'view_names_order': list(self.view_names_order),
            'map_version_hash': self.map_version_hash(),
        }
        if self.backend_known_mask is not None:
            stats['backend_known_voxels'] = int(self.backend_known_mask.sum())
        if self.camera_observed_mask is not None:
            stats['camera_observed_voxels'] = int(self.camera_observed_mask.sum())
        if self.camera_free_mask is not None:
            stats['camera_free_voxels'] = int(self.camera_free_mask.sum())
        if self.camera_surface_band_mask is not None:
            stats['camera_surface_band_voxels'] = int(self.camera_surface_band_mask.sum())
        if self.camera_free_mask is not None and self.camera_surface_band_mask is not None:
            stats['camera_hist_free_surface_overlap_voxels'] = int(
                (self.camera_free_mask & self.camera_surface_band_mask).sum()
            )
        if self.camera_current_free_mask is not None:
            stats['camera_current_free_voxels'] = int(self.camera_current_free_mask.sum())
        if self.camera_current_surface_band_mask is not None:
            stats['camera_current_surface_band_voxels'] = int(self.camera_current_surface_band_mask.sum())
        if self.camera_current_free_mask is not None and self.camera_current_surface_band_mask is not None:
            stats['camera_current_free_surface_overlap_voxels'] = int(
                (self.camera_current_free_mask & self.camera_current_surface_band_mask).sum()
            )
        if self.backend_known_mask is not None and self.camera_observed_mask is not None:
            stats['backend_only_voxels'] = int((self.backend_known_mask & (~self.camera_observed_mask)).sum())
            stats['camera_only_voxels'] = int(((~self.backend_known_mask) & self.camera_observed_mask).sum())
        return stats


def update_frustum_evidence_masks(
    *,
    camera_observed_mask: np.ndarray,
    camera_free_mask: np.ndarray,
    camera_surface_band_mask: np.ndarray,
    voxel_centers_w: np.ndarray,
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
    T_world_optical: np.ndarray,
    depth_min_m: float,
    depth_max_m: float,
    truncation_distance_m: float,
    camera_current_free_mask: np.ndarray | None = None,
    camera_current_surface_band_mask: np.ndarray | None = None,
) -> tuple[int, float, dict[str, int]]:
    """统一更新单帧相机深度视锥证据掩膜（B1/B2 严格共用同一定义）。

    15I 显式分离“历史累计观测”与“最近有效观测当前态”：
    - 历史累计：
      * `camera_free_mask`: 历史上曾观测到明确空闲（depth_min < zc < d_obs - trunc）；
      * `camera_surface_band_mask`: 历史上曾观测到表面截断带（|zc - d_obs| <= trunc）；
      * `camera_observed_mask`: 历史曾观测到的并集（depth_min < zc <= d_obs + trunc）。
    - 最近有效当前态（若传入 `camera_current_free_mask` / `camera_current_surface_band_mask`）：
      * 仅更新本帧有效射线实际覆盖到的体素（空闲与表面带互斥覆盖）；
      * 未被本帧有效射线覆盖的体素（含无有效深度帧、被遮挡区、视野外与被排除像素）一律维持原状不误清。
    """
    t0 = time.perf_counter()
    H, W = depth_m.shape
    T_opt_w = np.linalg.inv(np.asarray(T_world_optical, dtype=np.float64))
    R = T_opt_w[:3, :3]
    t = T_opt_w[:3, 3]

    pts_w = voxel_centers_w.reshape(-1, 3)
    pts_c = pts_w @ R.T + t
    zc = pts_c[:, 2]
    in_z = (zc > float(depth_min_m)) & (zc < float(depth_max_m))
    if not in_z.any():
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return 0, dt_ms, {'frame_free_voxels': 0, 'frame_surface_band_voxels': 0, 'frame_observed_voxels': 0}

    idx_z = np.nonzero(in_z)[0]
    pc = pts_c[idx_z]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = np.rint(fx * (pc[:, 0] / pc[:, 2]) + cx).astype(np.int32)
    v = np.rint(fy * (pc[:, 1] / pc[:, 2]) + cy).astype(np.int32)
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not in_img.any():
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return 0, dt_ms, {'frame_free_voxels': 0, 'frame_surface_band_voxels': 0, 'frame_observed_voxels': 0}

    idx_v = idx_z[in_img]
    u = u[in_img]
    v = v[in_img]
    zc_v = pc[in_img, 2]

    vm = valid_mask[v, u]
    if not vm.any():
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return 0, dt_ms, {'frame_free_voxels': 0, 'frame_surface_band_voxels': 0, 'frame_observed_voxels': 0}

    idx_v = idx_v[vm]
    d_obs = depth_m[v[vm], u[vm]].astype(np.float64)
    zc_v = zc_v[vm]
    d_ok = (d_obs >= float(depth_min_m)) & (d_obs <= float(depth_max_m))
    if not d_ok.any():
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return 0, dt_ms, {'frame_free_voxels': 0, 'frame_surface_band_voxels': 0, 'frame_observed_voxels': 0}

    idx_v = idx_v[d_ok]
    d_obs = d_obs[d_ok]
    zc_v = zc_v[d_ok]
    trunc = float(truncation_distance_m)

    is_free = zc_v < (d_obs - trunc)
    is_band = np.abs(zc_v - d_obs) <= trunc
    is_seen = is_free | is_band

    flat_obs = camera_observed_mask.ravel()
    flat_free = camera_free_mask.ravel()
    flat_band = camera_surface_band_mask.ravel()
    before = int(flat_obs.sum())
    if is_free.any():
        flat_free[idx_v[is_free]] = True
    if is_band.any():
        flat_band[idx_v[is_band]] = True
    if is_seen.any():
        flat_obs[idx_v[is_seen]] = True
    if camera_current_free_mask is not None and camera_current_surface_band_mask is not None:
        flat_cur_free = camera_current_free_mask.ravel()
        flat_cur_band = camera_current_surface_band_mask.ravel()
        # 仅在有效射线明确覆盖到空闲或表面带时互斥更新最近有效状态；未观测体素保持原状不误清
        if is_free.any():
            idx_f = idx_v[is_free]
            flat_cur_free[idx_f] = True
            flat_cur_band[idx_f] = False
        if is_band.any():
            idx_b = idx_v[is_band]
            flat_cur_band[idx_b] = True
            flat_cur_free[idx_b] = False
    newly = int(flat_obs.sum()) - before
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return newly, dt_ms, {
        'frame_free_voxels': int(is_free.sum()),
        'frame_surface_band_voxels': int(is_band.sum()),
        'frame_observed_voxels': int(is_seen.sum()),
    }


def save_esdf_grid_npz(grid: UniformESDFGrid, path: str | Path) -> Path:
    """无损序列化 UniformESDFGrid 至 `.npz` + 同名 `.meta.json`（供跨 conda 环境安全交换）。"""
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    has_aux = any(
        getattr(grid, attr) is not None
        for attr in (
            'backend_known_mask',
            'camera_observed_mask',
            'camera_free_mask',
            'camera_surface_band_mask',
            'camera_current_free_mask',
            'camera_current_surface_band_mask',
        )
    )
    has_cur = (
        grid.camera_current_free_mask is not None
        or grid.camera_current_surface_band_mask is not None
    )
    meta = {
        'schema': (
            'uniform_esdf_grid_v3' if has_cur
            else ('uniform_esdf_grid_v2' if has_aux else 'uniform_esdf_grid_v1')
        ),
        'name': grid.name,
        'voxel_size_m': grid.voxel_size_m,
        'shape_xyz': list(grid.shape_xyz),
        'dims_m': list(grid.dims_m),
        'center_pose_wxyz': list(grid.center_pose_wxyz),
        'frame_id': grid.frame_id,
        'units': grid.units,
        'axis_order': grid.axis_order,
        'sign_convention': grid.sign_convention,
        'unknown_policy': grid.unknown_policy,
        'unknown_fill_value_m': grid.unknown_fill_value_m,
        'backend_name': grid.backend_name,
        'backend_version': grid.backend_version,
        'data_source': grid.data_source,
        'view_names_order': list(grid.view_names_order),
        'map_version_hash': grid.map_version_hash(),
        'has_auxiliary_masks': bool(has_aux),
        'metadata': grid.metadata,
    }
    meta_json = json.dumps(meta, indent=2, ensure_ascii=False)
    arrays: dict[str, Any] = {
        'esdf_m': grid.esdf_m.astype(np.float32),
        'observed_mask': grid.observed_mask.astype(bool),
        'meta_json': np.array(meta_json),
    }
    for attr in (
        'backend_known_mask',
        'camera_observed_mask',
        'camera_free_mask',
        'camera_surface_band_mask',
        'camera_current_free_mask',
        'camera_current_surface_band_mask',
    ):
        arr = getattr(grid, attr)
        if arr is not None:
            arrays[attr] = arr.astype(bool)
    np.savez_compressed(out, **arrays)
    meta_sidecar = out.with_suffix('.meta.json')
    meta_sidecar.write_text(meta_json + '\n', encoding='utf-8')
    return out


def load_esdf_grid_npz(path: str | Path) -> UniformESDFGrid:
    """从 `.npz` 反序列化 UniformESDFGrid 并校验哈希与字段完整性（兼容 v1/v2）。"""
    p = Path(path).resolve()
    with np.load(p, allow_pickle=False) as data:
        esdf_m = np.asarray(data['esdf_m'], dtype=np.float32)
        obs_mask = np.asarray(data['observed_mask'], dtype=bool)
        meta = json.loads(str(data['meta_json'].item()))
        aux = {
            attr: (np.asarray(data[attr], dtype=bool) if attr in data.files else None)
            for attr in (
                'backend_known_mask',
                'camera_observed_mask',
                'camera_free_mask',
                'camera_surface_band_mask',
                'camera_current_free_mask',
                'camera_current_surface_band_mask',
            )
        }
    grid = UniformESDFGrid(
        name=str(meta['name']),
        esdf_m=esdf_m,
        observed_mask=obs_mask,
        voxel_size_m=float(meta['voxel_size_m']),
        center_pose_wxyz=tuple(float(v) for v in meta['center_pose_wxyz']),
        frame_id=str(meta['frame_id']),
        units=str(meta['units']),
        axis_order=str(meta['axis_order']),
        sign_convention=str(meta['sign_convention']),
        unknown_policy=str(meta['unknown_policy']),
        unknown_fill_value_m=float(meta['unknown_fill_value_m']),
        backend_name=str(meta['backend_name']),
        backend_version=str(meta['backend_version']),
        data_source=str(meta['data_source']),
        view_names_order=tuple(meta.get('view_names_order', ())),
        metadata=dict(meta.get('metadata', {})),
        backend_known_mask=aux['backend_known_mask'],
        camera_observed_mask=aux['camera_observed_mask'],
        camera_free_mask=aux['camera_free_mask'],
        camera_surface_band_mask=aux['camera_surface_band_mask'],
        camera_current_free_mask=aux['camera_current_free_mask'],
        camera_current_surface_band_mask=aux['camera_current_surface_band_mask'],
    )
    expected_hash = meta.get('map_version_hash')
    if expected_hash and grid.map_version_hash() != expected_hash:
        raise ValueError(
            f'ESDF grid hash mismatch loading {p}: expected {expected_hash}, got {grid.map_version_hash()}'
        )
    return grid


# ---------------------------------------------------------------------------
# 解析盒体 / 薄板精确有符号距离与合成深度图生成（供 B1/B2 统一解析校验）
# ---------------------------------------------------------------------------

def exact_aabb_sdf(
    points_w: np.ndarray,
    box_center_w: Sequence[float],
    box_size_xyz: Sequence[float],
) -> np.ndarray:
    """精确轴对齐长方体有符号欧氏距离（内部 < 0，表面 = 0，外部 > 0，单位 m）。"""
    pts = np.asarray(points_w, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(box_center_w, dtype=np.float64).reshape(1, 3)
    h = 0.5 * np.asarray(box_size_xyz, dtype=np.float64).reshape(1, 3)
    q = np.abs(pts - c) - h
    out_d = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    in_d = np.minimum(np.max(q, axis=1), 0.0)
    return (out_d + in_d).astype(np.float64)


def render_analytical_boxes_depth(
    *,
    boxes: Sequence[tuple[Sequence[float], Sequence[float]]],
    K: np.ndarray,
    T_world_optical: np.ndarray,
    image_hw: tuple[int, int] = (240, 320),
    z_min_m: float = 0.10,
    z_max_m: float = 3.00,
) -> tuple[np.ndarray, np.ndarray]:
    """用精确射线-AABB 相交生成无噪针孔深度图（ROS 光学系 +Z 朝前，单位 m）。"""
    H, W = int(image_hw[0]), int(image_hw[1])
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    # 光学系方向向量（z_c = 1，故射线参数 t 精确等于深度 z_c！）
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    R_wc = np.asarray(T_world_optical[:3, :3], dtype=np.float64)
    o_w = np.asarray(T_world_optical[:3, 3], dtype=np.float64)
    dirs_w = dirs_c @ R_wc.T  # (N, 3), ||d|| != 1, parameter t == depth_z_c!

    best_t = np.full((H * W,), np.inf, dtype=np.float64)
    for center, size in boxes:
        c = np.asarray(center, dtype=np.float64)
        h = 0.5 * np.asarray(size, dtype=np.float64)
        bmin, bmax = c - h, c + h
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_d = np.where(np.abs(dirs_w) > 1e-12, 1.0 / dirs_w, np.inf)
            t1 = (bmin[None, :] - o_w[None, :]) * inv_d
            t2 = (bmax[None, :] - o_w[None, :]) * inv_d
        # 对于平行于某轴的射线，检查原点是否落在该轴区间内
        parallel = np.abs(dirs_w) <= 1e-12
        inside_slab = (o_w[None, :] >= bmin[None, :]) & (o_w[None, :] <= bmax[None, :])
        tmin_axis = np.where(parallel, np.where(inside_slab, -np.inf, np.inf), np.minimum(t1, t2))
        tmax_axis = np.where(parallel, np.where(inside_slab, np.inf, -np.inf), np.maximum(t1, t2))
        t_enter = np.max(tmin_axis, axis=1)
        t_exit = np.min(tmax_axis, axis=1)
        hit = (t_exit >= np.maximum(t_enter, z_min_m)) & (t_enter >= z_min_m) & (t_enter <= z_max_m)
        best_t = np.where(hit & (t_enter < best_t), t_enter, best_t)

    valid = np.isfinite(best_t)
    depth_m = np.where(valid, best_t, 0.0).reshape(H, W).astype(np.float32)
    return depth_m, valid.reshape(H, W)


__all__ = [
    'CANONICAL_AXIS_ORDER',
    'CANONICAL_SIGN_CONVENTION',
    'CANONICAL_UNITS',
    'UniformESDFGrid',
    'exact_aabb_sdf',
    'load_esdf_grid_npz',
    'render_analytical_boxes_depth',
    'save_esdf_grid_npz',
    'update_frustum_evidence_masks',
]
