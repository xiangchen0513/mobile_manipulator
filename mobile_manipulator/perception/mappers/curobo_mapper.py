"""15B 方案 B1：项目本地 cuRobo V2 原生块稀疏 TSDF/ESDF 建图适配器。

设计要点：
1. 强制校验 cuRobo 来自项目内 `third_party/curobo`（commit 78fd485），零外部路径混用；
2. 严格遵守 `UniformESDFGrid` 统一契约：`(nx, ny, nz)` 轴序、单位 `m`、内部 `<0` / 外部 `>0`；
3. 目标/无效像素排除安全规则：将 `exclude_mask` 或无效深度像素置为 `0.0`（低于 `depth_minimum_distance`），
   使 projective TSDF 积分直接跳过这些射线，既不把被排除目标写入障碍，也绝不把目标后方或未观测区域雕刻成空闲；
4. 显式追踪多帧相机视锥投影观测掩膜 `observed_mask`（仅在有效未排除射线 `depth_min < zc <= d_obs + trunc`
   范围内的体素记为 observed，其余保留为未知），弥补 cuRobo ESDF 乐观外推（将未观测区置正距离）的盲区。
"""
from __future__ import annotations

import importlib.util
import math
import time
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz
from mobile_manipulator.modules.spec import ModuleDependencyError
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    update_frustum_evidence_masks,
)


def _update_frustum_observed_mask(
    observed_mask: np.ndarray,
    voxel_centers_w: np.ndarray,
    *,
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
    T_world_optical: np.ndarray,
    depth_min_m: float,
    depth_max_m: float,
    truncation_distance_m: float,
) -> int:
    """将单帧有效未排除深度射线的可见体素（含表面截断带内）标记为已观测，绝不把被排除或后方区域标为空闲。"""
    H, W = depth_m.shape
    T_opt_w = np.linalg.inv(np.asarray(T_world_optical, dtype=np.float64))
    R = T_opt_w[:3, :3]
    t = T_opt_w[:3, 3]

    pts_w = voxel_centers_w.reshape(-1, 3)
    pts_c = pts_w @ R.T + t
    zc = pts_c[:, 2]
    in_z = (zc > float(depth_min_m)) & (zc < float(depth_max_m))
    if not in_z.any():
        return 0

    idx_z = np.nonzero(in_z)[0]
    pc = pts_c[idx_z]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = np.rint(fx * (pc[:, 0] / pc[:, 2]) + cx).astype(np.int32)
    v = np.rint(fy * (pc[:, 1] / pc[:, 2]) + cy).astype(np.int32)
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not in_img.any():
        return 0

    idx_v = idx_z[in_img]
    u = u[in_img]
    v = v[in_img]
    zc_v = pc[in_img, 2]

    vm = valid_mask[v, u]
    if not vm.any():
        return 0

    idx_v = idx_v[vm]
    d_obs = depth_m[v[vm], u[vm]].astype(np.float64)
    zc_v = zc_v[vm]
    # 仅射线到达表面及截断带内（zc <= d_obs + trunc）视为已观测；表面后方一律维持未知
    seen = (d_obs >= float(depth_min_m)) & (d_obs <= float(depth_max_m)) & (zc_v <= d_obs + float(truncation_distance_m))
    if not seen.any():
        return 0

    flat_obs = observed_mask.ravel()
    before = int(flat_obs.sum())
    flat_obs[idx_v[seen]] = True
    return int(flat_obs.sum()) - before


class CuRoboV2VolumetricMapper:
    """基于本地 `third_party/curobo` V2 原生 `Mapper` 的多视角 TSDF->ESDF 建图器。"""

    backend_name: str = 'curobo_v2_mapper'

    def __init__(
        self,
        *,
        grid_center_w: Sequence[float] = (1.05, 0.0, 0.72),
        extent_meters_xyz: Sequence[float] = (1.0, 1.0, 0.70),
        tsdf_voxel_size_m: float = 0.010,
        esdf_voxel_size_m: float = 0.010,
        truncation_distance_m: float = 0.030,
        image_hw: tuple[int, int] = (480, 640),
        depth_min_m: float = 0.05,
        depth_max_m: float = 2.50,
        frustum_decay_factor: float = 1.0,
        decay_factor: float = 1.0,
        minimum_tsdf_weight: float = 0.1,
        device: str = 'cuda:0',
        data_source: str = 'unknown',
    ):
        if importlib.util.find_spec('torch') is None or importlib.util.find_spec('curobo') is None:
            raise ModuleDependencyError(
                'Mapper "curobo_v2_mapper" requires PyTorch and project-local third_party/curobo '
                '(recommended environment: env_curobo). Silent fallback is forbidden.'
            )

        from mobile_manipulator.planning.curobo.xarm6_model import assert_project_local_curobo
        self.curobo_path, self.curobo_version = assert_project_local_curobo()

        import torch
        from curobo.perception import Mapper, MapperCfg
        from curobo._src.types.camera import CameraObservation
        from curobo._src.types.pose import Pose

        if not torch.cuda.is_available():
            raise ModuleDependencyError('CuRoboV2VolumetricMapper requires a CUDA GPU.')

        self._torch = torch
        self._CameraObservation = CameraObservation
        self._Pose = Pose
        self.device = str(device)
        self.data_source = str(data_source)

        self.grid_center_w = tuple(float(v) for v in grid_center_w)
        self.extent_meters_xyz = tuple(float(v) for v in extent_meters_xyz)
        self.tsdf_voxel_size_m = float(tsdf_voxel_size_m)
        self.esdf_voxel_size_m = float(esdf_voxel_size_m)
        self.truncation_distance_m = float(truncation_distance_m)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)

        # 确保 ESDF 网格尺寸为 esdf_voxel_size_m 的精确整数倍，消除舍入偏移
        self.esdf_shape_xyz = (
            int(round(self.extent_meters_xyz[0] / self.esdf_voxel_size_m)),
            int(round(self.extent_meters_xyz[1] / self.esdf_voxel_size_m)),
            int(round(self.extent_meters_xyz[2] / self.esdf_voxel_size_m)),
        )
        exact_extent_esdf = (
            self.esdf_shape_xyz[0] * self.esdf_voxel_size_m,
            self.esdf_shape_xyz[1] * self.esdf_voxel_size_m,
            self.esdf_shape_xyz[2] * self.esdf_voxel_size_m,
        )
        # TSDF 网格略宽于 ESDF 边界以提供完整边界截断支撑
        tsdf_extent = (
            max(exact_extent_esdf[0] + 0.16, exact_extent_esdf[0]),
            max(exact_extent_esdf[1] + 0.16, exact_extent_esdf[1]),
            max(exact_extent_esdf[2] + 0.16, exact_extent_esdf[2]),
        )

        torch.cuda.reset_peak_memory_stats()
        t_init0 = time.perf_counter()
        cfg = MapperCfg(
            extent_meters_xyz=tsdf_extent,
            voxel_size=self.tsdf_voxel_size_m,
            extent_esdf_meters_xyz=exact_extent_esdf,
            esdf_voxel_size=self.esdf_voxel_size_m,
            grid_center=torch.tensor(self.grid_center_w, dtype=torch.float32, device=self.device),
            truncation_distance=self.truncation_distance_m,
            depth_minimum_distance=self.depth_min_m,
            depth_maximum_distance=self.depth_max_m,
            frustum_decay_factor=float(frustum_decay_factor),
            decay_factor=float(decay_factor),
            minimum_tsdf_weight=float(minimum_tsdf_weight),
            num_cameras=1,
            image_height=self.image_hw[0],
            image_width=self.image_hw[1],
            device=self.device,
        )
        self.mapper = Mapper(cfg)
        torch.cuda.synchronize()
        self.init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

        # 预计算 ESDF 体素世界坐标用于视锥观测追踪
        nx, ny, nz = self.esdf_shape_xyz
        vs = self.esdf_voxel_size_m
        xs = self.grid_center_w[0] + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
        ys = self.grid_center_w[1] + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
        zs = self.grid_center_w[2] + (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        self._esdf_centers_w = np.stack([gx, gy, gz], axis=-1)
        self._observed_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_free_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_surface_band_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_current_free_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_current_surface_band_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._view_names: list[str] = []
        self._integrate_timings_ms: list[float] = []
        self._obs_mask_timings_ms: list[float] = []
        self._dummy_rgb = torch.zeros((1, self.image_hw[0], self.image_hw[1], 3), dtype=torch.uint8, device=self.device)
        self._robot_mask_applied_any: bool = False
        self._robot_excluded_pixels_total: int = 0
        self._robot_filter_records: list[dict[str, Any]] = []

    def integrate_frame(
        self,
        *,
        depth_m: np.ndarray,
        K: np.ndarray,
        T_world_optical: np.ndarray,
        valid_depth: np.ndarray | None = None,
        exclude_mask: np.ndarray | None = None,
        robot_exclude_mask: np.ndarray | None = None,
        robot_filter_meta: dict[str, Any] | None = None,
        rgb: np.ndarray | None = None,
        view_name: str = '',
        robot_mask_applied: bool = False,
    ) -> dict[str, Any]:
        """积分单帧深度图至块稀疏 TSDF（目标/本体排除掩膜像素直接置 0 跳过，不雕刻空闲）。"""
        d = np.asarray(depth_m, dtype=np.float32).copy()
        if d.shape != self.image_hw:
            raise ValueError(f'Expected depth shape {self.image_hw}, got {d.shape}')
        if robot_mask_applied and robot_exclude_mask is None and robot_filter_meta is None:
            raise ValueError(
                'Refusing robot_mask_applied=True without actual robot_exclude_mask or robot_filter_meta evidence.'
            )

        vm = np.isfinite(d) & (d >= self.depth_min_m) & (d <= self.depth_max_m)
        if valid_depth is not None:
            vm &= np.asarray(valid_depth, dtype=bool)
        if exclude_mask is not None:
            vm &= (~np.asarray(exclude_mask, dtype=bool))
        n_robot_excl = 0
        if robot_exclude_mask is not None:
            rm = np.asarray(robot_exclude_mask, dtype=bool)
            if rm.shape != self.image_hw:
                raise ValueError(f'Expected robot_exclude_mask shape {self.image_hw}, got {rm.shape}')
            n_robot_excl = int((vm & rm).sum())
            vm &= (~rm)
        d_clean = np.where(vm, d, 0.0).astype(np.float32)

        T_wo = np.asarray(T_world_optical, dtype=np.float64)
        pos = T_wo[:3, 3]
        quat_wxyz = _rotmat_to_wxyz(T_wo[:3, :3])
        if quat_wxyz[0] < 0.0:
            quat_wxyz = -quat_wxyz

        if rgb is not None:
            rgb_t = self._torch.as_tensor(
                np.asarray(rgb[:, :, :3], dtype=np.uint8)[None, ...],
                device=self.device,
                dtype=self._torch.uint8,
            ).contiguous()
        else:
            rgb_t = self._dummy_rgb

        depth_t = self._torch.as_tensor(d_clean[None, ...], device=self.device, dtype=self._torch.float32).contiguous()
        K_t = self._torch.as_tensor(np.asarray(K, dtype=np.float32)[None, ...], device=self.device, dtype=self._torch.float32).contiguous()
        pose_obj = self._Pose(
            position=self._torch.tensor([[float(pos[0]), float(pos[1]), float(pos[2])]], device=self.device, dtype=self._torch.float32),
            quaternion=self._torch.tensor(
                [[float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])]],
                device=self.device,
                dtype=self._torch.float32,
            ),
        )
        obs = self._CameraObservation(
            rgb_image=rgb_t,
            depth_image=depth_t,
            intrinsics=K_t,
            pose=pose_obj,
            resolution=[self.image_hw[0], self.image_hw[1]],
            depth_to_meter=1.0,
        )

        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.mapper.integrate(camera_observation=obs)
        self._torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        newly_seen, obs_mask_ms, frame_ev = update_frustum_evidence_masks(
            camera_observed_mask=self._observed_mask,
            camera_free_mask=self._camera_free_mask,
            camera_surface_band_mask=self._camera_surface_band_mask,
            camera_current_free_mask=self._camera_current_free_mask,
            camera_current_surface_band_mask=self._camera_current_surface_band_mask,
            voxel_centers_w=self._esdf_centers_w,
            depth_m=d_clean,
            valid_mask=vm,
            K=np.asarray(K, dtype=np.float64),
            T_world_optical=T_wo,
            depth_min_m=self.depth_min_m,
            depth_max_m=self.depth_max_m,
            truncation_distance_m=self.truncation_distance_m,
        )
        vname = str(view_name or f'view_{len(self._view_names)}')
        self._view_names.append(vname)
        self._integrate_timings_ms.append(dt_ms)
        self._obs_mask_timings_ms.append(obs_mask_ms)
        has_robot_ev = (robot_exclude_mask is not None) or (robot_filter_meta is not None)
        eff_robot_applied = bool(robot_mask_applied or has_robot_ev)
        self._robot_mask_applied_any = self._robot_mask_applied_any or eff_robot_applied
        self._robot_excluded_pixels_total += int(n_robot_excl)
        if eff_robot_applied:
            self._robot_filter_records.append({
                'view_name': vname,
                'robot_excluded_pixels': int(n_robot_excl),
                'robot_filter_meta': dict(robot_filter_meta) if isinstance(robot_filter_meta, dict) else None,
            })
        return {
            'view_name': vname,
            'integrate_ms': dt_ms,
            'obs_mask_ms': obs_mask_ms,
            'valid_pixels': int(vm.sum()),
            'excluded_pixels': int(np.asarray(exclude_mask, dtype=bool).sum()) if exclude_mask is not None else 0,
            'robot_excluded_pixels': int(n_robot_excl),
            'robot_mask_applied': eff_robot_applied,
            'newly_observed_esdf_voxels': int(newly_seen),
            'total_observed_esdf_voxels': int(self._observed_mask.sum()),
            'total_camera_free_voxels': int(self._camera_free_mask.sum()),
            'total_camera_surface_band_voxels': int(self._camera_surface_band_mask.sum()),
            'total_camera_current_free_voxels': int(self._camera_current_free_mask.sum()),
            'total_camera_current_surface_band_voxels': int(self._camera_current_surface_band_mask.sum()),
            **frame_ev,
        }

    def compute_esdf_grid(self, *, name: str = 'curobo_v2_esdf') -> tuple[UniformESDFGrid, dict[str, Any]]:
        """执行 GPU ESDF 求解并导出标准化 `UniformESDFGrid`（分存后端有效区与相机视锥证据）。"""
        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        vg = self.mapper.compute_esdf()
        self._torch.cuda.synchronize()
        esdf_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        peak_vram_mb = round(float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

        t_tr0 = time.perf_counter()
        feat = vg.feature_tensor.detach().to(dtype=self._torch.float32).cpu().numpy()
        readout_transfer_ms = round((time.perf_counter() - t_tr0) * 1000.0, 3)
        if feat.ndim == 4 and feat.shape[-1] == 1:
            feat = feat[..., 0]
        if tuple(feat.shape) != self.esdf_shape_xyz:
            raise RuntimeError(
                f'cuRobo compute_esdf returned shape {tuple(feat.shape)}, expected {self.esdf_shape_xyz}'
            )

        # cuRobo 原生 ESDF 有效区：非 NaN 且低于空图大默认值（10000.0）
        backend_known_mask = np.isfinite(feat) & (feat < 9000.0) & (feat > -9000.0)
        camera_obs = self._observed_mask.copy()
        common_obs = backend_known_mask & camera_obs

        pose_list = [float(v) for v in vg.pose]
        grid = UniformESDFGrid(
            name=str(name),
            esdf_m=feat.astype(np.float32),
            observed_mask=common_obs,
            voxel_size_m=float(vg.voxel_size),
            center_pose_wxyz=tuple(pose_list),
            frame_id='world',
            unknown_policy='common_backend_and_camera_frustum_mask',
            unknown_fill_value_m=10000.0,
            backend_name=self.backend_name,
            backend_version=f'curobo@{self.curobo_version} ({self.curobo_path.parent.parent.name})',
            data_source=self.data_source,
            view_names_order=tuple(self._view_names),
            backend_known_mask=backend_known_mask,
            camera_observed_mask=camera_obs,
            camera_free_mask=self._camera_free_mask.copy(),
            camera_surface_band_mask=self._camera_surface_band_mask.copy(),
            camera_current_free_mask=self._camera_current_free_mask.copy(),
            camera_current_surface_band_mask=self._camera_current_surface_band_mask.copy(),
            metadata={
                'tsdf_voxel_size_m': self.tsdf_voxel_size_m,
                'esdf_voxel_size_m': self.esdf_voxel_size_m,
                'truncation_distance_m': self.truncation_distance_m,
                'depth_range_m': [self.depth_min_m, self.depth_max_m],
                'backend_known_voxels': int(backend_known_mask.sum()),
                'camera_observed_voxels': int(camera_obs.sum()),
                'camera_free_voxels': int(self._camera_free_mask.sum()),
                'camera_surface_band_voxels': int(self._camera_surface_band_mask.sum()),
                'camera_current_free_voxels': int(self._camera_current_free_mask.sum()),
                'camera_current_surface_band_voxels': int(self._camera_current_surface_band_mask.sum()),
                'common_observed_voxels': int(common_obs.sum()),
                'backend_only_voxels': int((backend_known_mask & (~camera_obs)).sum()),
                'camera_only_voxels': int(((~backend_known_mask) & camera_obs).sum()),
                'init_ms': self.init_ms,
                'integrate_timings_ms': list(self._integrate_timings_ms),
                'obs_mask_timings_ms': list(self._obs_mask_timings_ms),
                'esdf_compute_ms': esdf_ms,
                'readout_transfer_ms': readout_transfer_ms,
                'peak_vram_mb': peak_vram_mb,
                'robot_body_mask_applied': self._robot_mask_applied_any,
                'robot_excluded_pixels_total': int(self._robot_excluded_pixels_total),
                'robot_filter_records': list(self._robot_filter_records),
                'curobo_source_path': str(self.curobo_path),
            },
        )
        diag = {
            'backend_name': self.backend_name,
            'init_ms': self.init_ms,
            'mean_integrate_ms': round(float(np.mean(self._integrate_timings_ms)), 3) if self._integrate_timings_ms else 0.0,
            'mean_obs_mask_ms': round(float(np.mean(self._obs_mask_timings_ms)), 3) if self._obs_mask_timings_ms else 0.0,
            'esdf_compute_ms': esdf_ms,
            'readout_transfer_ms': readout_transfer_ms,
            'peak_vram_mb': peak_vram_mb,
            'summary': grid.summary_stats(),
        }
        return grid, diag

    def clear(self) -> None:
        self.mapper.integrator.reset()
        self._observed_mask[:] = False
        self._camera_free_mask[:] = False
        self._camera_surface_band_mask[:] = False
        self._camera_current_free_mask[:] = False
        self._camera_current_surface_band_mask[:] = False
        self._view_names.clear()
        self._integrate_timings_ms.clear()
        self._obs_mask_timings_ms.clear()
        self._robot_mask_applied_any = False
        self._robot_excluded_pixels_total = 0
        self._robot_filter_records.clear()


__all__ = ['CuRoboV2VolumetricMapper']
