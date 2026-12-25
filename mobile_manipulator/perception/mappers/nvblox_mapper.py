"""15B 方案 B2：NVIDIA `nvblox_torch` 多视角 TSDF/ESDF 建图适配器（独立隔离环境运行）。

设计要点：
1. 懒加载重依赖：模块导入期零 torch / nvblox_torch 导入，在无 nvblox_torch 环境下显式抛 `ModuleDependencyError`；
2. 精确对齐 `UniformESDFGrid` 契约：
   - 查询网格中心公式与 B1 cuRobo V2 Mapper 1:1 完全一致：`center + (i - (n - 1) / 2) * voxel_size`；
   - 轴序严格为 `(nx, ny, nz)`，单位 `m`，符号约定内部 `< 0` / 外部 `> 0`；
   - 支持 `mask_frame`（1=积分，0=排除）跳过目标与无效像素，绝不把被排除目标或后方区域标记为空闲；
   - 原生识别 `nvblox_torch.constants.esdf_unknown_distance()` 未知哨兵值，显式记录于 `observed_mask`
     （并与视锥观测信息同步记录，禁止静默涂改未知区）。
"""
from __future__ import annotations

import importlib.util
import time
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.modules.spec import ModuleDependencyError
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    update_frustum_evidence_masks,
)


class NvbloxTorchVolumetricMapper:
    """基于 NVIDIA `nvblox_torch` 的多视角 TSDF->ESDF 建图器。"""

    backend_name: str = 'nvblox_torch_mapper'

    def __init__(
        self,
        *,
        grid_center_w: Sequence[float] = (1.05, 0.0, 0.72),
        extent_meters_xyz: Sequence[float] = (1.0, 1.0, 0.70),
        voxel_size_m: float = 0.010,
        esdf_voxel_size_m: float | None = None,
        truncation_distance_vox: float = 3.0,
        depth_min_m: float = 0.05,
        depth_max_m: float = 2.50,
        esdf_max_distance_m: float = 2.0,
        device: str = 'cuda:0',
        data_source: str = 'unknown',
    ):
        if importlib.util.find_spec('torch') is None or importlib.util.find_spec('nvblox_torch') is None:
            raise ModuleDependencyError(
                'Mapper "nvblox_torch_mapper" requires PyTorch and nvblox_torch '
                '(recommended isolated environment: env_nvblox). Silent fallback is forbidden.'
            )

        import torch
        import nvblox_torch
        from nvblox_torch.constants import constants as nvblox_constants
        from nvblox_torch.mapper import Mapper, QueryType
        from nvblox_torch.mapper_params import (
            EsdfIntegratorParams,
            MapperParams,
            ProjectiveIntegratorParams,
        )
        from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType
        from nvblox_torch.sensor import Sensor

        if not torch.cuda.is_available():
            raise ModuleDependencyError('NvbloxTorchVolumetricMapper requires a CUDA GPU.')

        self._torch = torch
        self._QueryType = QueryType
        self._Sensor = Sensor
        self._unknown_sentinel = float(nvblox_constants.esdf_unknown_distance())
        self.nvblox_version = str(getattr(nvblox_torch, '__version__', '0.0.10'))
        self.torch_version = str(getattr(torch, '__version__', 'unknown'))
        self.device = str(device)
        self.data_source = str(data_source)

        self.grid_center_w = tuple(float(v) for v in grid_center_w)
        self.extent_meters_xyz = tuple(float(v) for v in extent_meters_xyz)
        self.voxel_size_m = float(voxel_size_m)
        self.esdf_voxel_size_m = float(esdf_voxel_size_m if esdf_voxel_size_m is not None else voxel_size_m)
        self.truncation_distance_vox = float(truncation_distance_vox)
        self.truncation_distance_m = self.truncation_distance_vox * self.voxel_size_m
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.esdf_max_distance_m = float(esdf_max_distance_m)

        self.esdf_shape_xyz = (
            int(round(self.extent_meters_xyz[0] / self.esdf_voxel_size_m)),
            int(round(self.extent_meters_xyz[1] / self.esdf_voxel_size_m)),
            int(round(self.extent_meters_xyz[2] / self.esdf_voxel_size_m)),
        )

        torch.cuda.reset_peak_memory_stats()
        t_init0 = time.perf_counter()
        proj_params = ProjectiveIntegratorParams()
        proj_params.projective_integrator_max_integration_distance_m = float(self.depth_max_m)
        proj_params.projective_integrator_truncation_distance_vox = float(self.truncation_distance_vox)

        esdf_params = EsdfIntegratorParams()
        esdf_params.esdf_integrator_max_distance_m = float(self.esdf_max_distance_m)
        esdf_params.esdf_integrator_min_weight = 0.1
        # 必须保持 nvblox 官方默认 max_site_distance_vox=1.0（仅表面 1 体素为 0 距离站点），
        # 若将其调大到 truncation_distance_vox，则会把整个内部负 TSDF 全部压成 0 站点而丢失内部负距离！
        esdf_params.esdf_integrator_max_site_distance_vox = 1.0

        m_params = MapperParams()
        m_params.set_projective_integrator_params(proj_params)
        m_params.set_esdf_integrator_params(esdf_params)

        self.mapper = Mapper(
            voxel_sizes_m=[self.voxel_size_m],
            integrator_types=[ProjectiveIntegratorType.TSDF],
            mapper_parameters=m_params,
        )
        torch.cuda.synchronize()
        self.init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

        nx, ny, nz = self.esdf_shape_xyz
        vs = self.esdf_voxel_size_m
        xs = self.grid_center_w[0] + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
        ys = self.grid_center_w[1] + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
        zs = self.grid_center_w[2] + (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        self._esdf_centers_w = np.stack([gx, gy, gz], axis=-1)
        self._frustum_observed_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_free_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_surface_band_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_current_free_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._camera_current_surface_band_mask = np.zeros(self.esdf_shape_xyz, dtype=bool)
        self._view_names: list[str] = []
        self._integrate_timings_ms: list[float] = []
        self._obs_mask_timings_ms: list[float] = []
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
        """积分单帧深度图至 nvblox_torch TSDF（通过 mask_frame 排除目标、本体与无效深度像素）。"""
        d = np.asarray(depth_m, dtype=np.float32).copy()
        H, W = d.shape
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
            if rm.shape != (H, W):
                raise ValueError(f'Expected robot_exclude_mask shape {(H, W)}, got {rm.shape}')
            n_robot_excl = int((vm & rm).sum())
            vm &= (~rm)
        d_clean = np.where(vm, d, 0.0).astype(np.float32)

        depth_t = self._torch.as_tensor(d_clean, device=self.device, dtype=self._torch.float32).contiguous()
        # nvblox_torch 的 pose (t_w_c) 必须位于 CPU float32 (4, 4)
        pose_t = self._torch.as_tensor(np.asarray(T_world_optical, dtype=np.float32), device='cpu', dtype=self._torch.float32).contiguous()
        sensor = self._Sensor.from_camera(
            fu=float(K[0, 0]),
            fv=float(K[1, 1]),
            cu=float(K[0, 2]),
            cv=float(K[1, 2]),
            width=int(W),
            height=int(H),
        )
        # nvblox_torch mask_frame: uint8 1=积分, 0=屏蔽
        mask_t = self._torch.as_tensor(vm.astype(np.uint8), device=self.device, dtype=self._torch.uint8).contiguous()

        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.mapper.add_depth_frame(
            depth_frame=depth_t,
            t_w_c=pose_t,
            sensor=sensor,
            mask_frame=mask_t,
        )
        self._torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        newly_seen, obs_mask_ms, frame_ev = update_frustum_evidence_masks(
            camera_observed_mask=self._frustum_observed_mask,
            camera_free_mask=self._camera_free_mask,
            camera_surface_band_mask=self._camera_surface_band_mask,
            camera_current_free_mask=self._camera_current_free_mask,
            camera_current_surface_band_mask=self._camera_current_surface_band_mask,
            voxel_centers_w=self._esdf_centers_w,
            depth_m=d_clean,
            valid_mask=vm,
            K=np.asarray(K, dtype=np.float64),
            T_world_optical=np.asarray(T_world_optical, dtype=np.float64),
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
            'total_frustum_observed_voxels': int(self._frustum_observed_mask.sum()),
            'total_camera_free_voxels': int(self._camera_free_mask.sum()),
            'total_camera_surface_band_voxels': int(self._camera_surface_band_mask.sum()),
            'total_camera_current_free_voxels': int(self._camera_current_free_mask.sum()),
            'total_camera_current_surface_band_voxels': int(self._camera_current_surface_band_mask.sum()),
            **frame_ev,
        }

    def compute_esdf_grid(self, *, name: str = 'nvblox_torch_esdf') -> tuple[UniformESDFGrid, dict[str, Any]]:
        """更新 nvblox 3D ESDF 并在与 B1 完全一致的体素中心网格上批量查询导出 `UniformESDFGrid`。"""
        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.mapper.update_esdf()
        self._torch.cuda.synchronize()
        update_esdf_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        pts_flat = self._esdf_centers_w.reshape(-1, 3).astype(np.float32)
        n_total = len(pts_flat)
        out_flat = np.empty((n_total,), dtype=np.float32)

        t_q_gpu_s = 0.0
        t_tr_s = 0.0
        chunk = 262144
        for start in range(0, n_total, chunk):
            end = min(n_total, start + chunk)
            # nvblox_torch v0.0.10 query_layer(QueryType.ESDF) 接收 (N, 4) [x, y, z, radius=0.0]
            t_tr0 = time.perf_counter()
            q_xyz = self._torch.as_tensor(pts_flat[start:end], device=self.device, dtype=self._torch.float32)
            q_xyr = self._torch.cat(
                [q_xyz, self._torch.zeros((end - start, 1), device=self.device, dtype=self._torch.float32)],
                dim=1,
            )
            self._torch.cuda.synchronize()
            t_tr_s += time.perf_counter() - t_tr0

            t_q0 = time.perf_counter()
            q_res = self.mapper.query_layer(self._QueryType.ESDF, q_xyr)
            self._torch.cuda.synchronize()
            t_q_gpu_s += time.perf_counter() - t_q0

            t_tr1 = time.perf_counter()
            out_flat[start:end] = q_res.detach().cpu().numpy().reshape(-1)
            t_tr_s += time.perf_counter() - t_tr1

        query_ms = round(t_q_gpu_s * 1000.0, 3)
        readout_transfer_ms = round(t_tr_s * 1000.0, 3)
        peak_vram_mb = round(float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

        esdf_3d = out_flat.reshape(self.esdf_shape_xyz)
        # nvblox 原生未知哨兵判定（实测 esdf_unknown_distance() == +100.0）
        nvblox_known_mask = (
            np.isfinite(esdf_3d)
            & (np.abs(esdf_3d - self._unknown_sentinel) > 1e-2)
            & (esdf_3d < 90.0)
            & (esdf_3d > -90.0)
        )
        # 为防止未知哨兵值误影响外部距离上限，未知体素统一记为 +unknown_fill_value_m，
        # 同时通过分离掩膜完整保留原生后端已知区与相机视锥证据（绝不把未知解释为自由空间）
        unknown_fill = 10.0
        esdf_clean = np.where(nvblox_known_mask, esdf_3d, unknown_fill).astype(np.float32)

        # 15D：分开记录后端原生已知（backend_known_mask）、传感器视锥观测（camera_observed_mask）、
        # 明确空闲证据（camera_free_mask）与表面截断带（camera_surface_band_mask）；
        # 用于双后端共同比较的 observed_mask 严格取后端已知与传感器观测的交集。
        # 17A：显式统计并记录达到 ±esdf_max_distance_m 截断/未传播上限的体素（保留原始 esdf_m 不篡改，
        # 由下游局部几何可信度审计防止将其误作精确净空或精确物理穿透）。
        sat_tol = 1e-3
        sat_pos_mask = nvblox_known_mask & (esdf_3d >= (self.esdf_max_distance_m - sat_tol))
        sat_neg_mask = nvblox_known_mask & (esdf_3d <= (-self.esdf_max_distance_m + sat_tol))
        camera_obs = self._frustum_observed_mask.copy()
        common_obs = nvblox_known_mask & camera_obs

        pose7 = (
            float(self.grid_center_w[0]),
            float(self.grid_center_w[1]),
            float(self.grid_center_w[2]),
            1.0, 0.0, 0.0, 0.0,
        )
        grid = UniformESDFGrid(
            name=str(name),
            esdf_m=esdf_clean,
            observed_mask=common_obs,
            voxel_size_m=self.esdf_voxel_size_m,
            center_pose_wxyz=pose7,
            frame_id='world',
            unknown_policy='common_backend_and_camera_frustum_mask',
            unknown_fill_value_m=unknown_fill,
            backend_name=self.backend_name,
            backend_version=f'nvblox_torch=={self.nvblox_version} (torch=={self.torch_version})',
            data_source=self.data_source,
            view_names_order=tuple(self._view_names),
            backend_known_mask=nvblox_known_mask,
            camera_observed_mask=camera_obs,
            camera_free_mask=self._camera_free_mask.copy(),
            camera_surface_band_mask=self._camera_surface_band_mask.copy(),
            camera_current_free_mask=self._camera_current_free_mask.copy(),
            camera_current_surface_band_mask=self._camera_current_surface_band_mask.copy(),
            metadata={
                'tsdf_voxel_size_m': self.voxel_size_m,
                'esdf_voxel_size_m': self.esdf_voxel_size_m,
                'esdf_max_distance_m': self.esdf_max_distance_m,
                'esdf_max_site_distance_vox': 1.0,
                'truncation_distance_vox': self.truncation_distance_vox,
                'truncation_distance_m': self.truncation_distance_m,
                'depth_range_m': [self.depth_min_m, self.depth_max_m],
                'nvblox_unknown_sentinel_m': self._unknown_sentinel,
                'nvblox_saturated_pos_max_dist_voxels': int(sat_pos_mask.sum()),
                'nvblox_saturated_neg_max_dist_voxels': int(sat_neg_mask.sum()),
                'nvblox_saturated_obs_pos_voxels': int((sat_pos_mask & common_obs).sum()),
                'nvblox_saturated_obs_neg_voxels': int((sat_neg_mask & common_obs).sum()),
                'nvblox_native_known_voxels': int(nvblox_known_mask.sum()),
                'backend_known_voxels': int(nvblox_known_mask.sum()),
                'frustum_observed_voxels': int(camera_obs.sum()),
                'camera_observed_voxels': int(camera_obs.sum()),
                'camera_free_voxels': int(self._camera_free_mask.sum()),
                'camera_surface_band_voxels': int(self._camera_surface_band_mask.sum()),
                'camera_current_free_voxels': int(self._camera_current_free_mask.sum()),
                'camera_current_surface_band_voxels': int(self._camera_current_surface_band_mask.sum()),
                'common_observed_voxels': int(common_obs.sum()),
                'backend_only_voxels': int((nvblox_known_mask & (~camera_obs)).sum()),
                'camera_only_voxels': int(((~nvblox_known_mask) & camera_obs).sum()),
                'init_ms': self.init_ms,
                'integrate_timings_ms': list(self._integrate_timings_ms),
                'obs_mask_timings_ms': list(self._obs_mask_timings_ms),
                'esdf_update_ms': update_esdf_ms,
                'esdf_query_ms': query_ms,
                'esdf_compute_ms': round(update_esdf_ms + query_ms, 3),
                'readout_transfer_ms': readout_transfer_ms,
                'peak_vram_mb': peak_vram_mb,
                'robot_body_mask_applied': self._robot_mask_applied_any,
                'robot_excluded_pixels_total': int(self._robot_excluded_pixels_total),
                'robot_filter_records': list(self._robot_filter_records),
            },
        )
        diag = {
            'backend_name': self.backend_name,
            'init_ms': self.init_ms,
            'mean_integrate_ms': round(float(np.mean(self._integrate_timings_ms)), 3) if self._integrate_timings_ms else 0.0,
            'mean_obs_mask_ms': round(float(np.mean(self._obs_mask_timings_ms)), 3) if self._obs_mask_timings_ms else 0.0,
            'esdf_update_ms': update_esdf_ms,
            'esdf_query_ms': query_ms,
            'esdf_compute_ms': round(update_esdf_ms + query_ms, 3),
            'readout_transfer_ms': readout_transfer_ms,
            'peak_vram_mb': peak_vram_mb,
            'summary': grid.summary_stats(),
        }
        return grid, diag


__all__ = ['NvbloxTorchVolumetricMapper']
