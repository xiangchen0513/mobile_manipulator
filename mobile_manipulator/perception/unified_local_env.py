"""任务 3A：统一局部环境建模与多视角数据接口（复用既有模块，禁止以重写替代演进）。

核心设计原则：
1. 单一数据源、多表达视图：所有下游模块（解析抓取 A/C、VGN TSDF、GraspGen-X 点云、
   EdgeGraspNet 局部点云、自研规划器 UsdCollisionValidator、cuRobo Cuboid 世界）
   均从同一组已摄入的原始 RGB-D 观测及其位姿历史衍生，杜绝各自重读/重复投影导致的坐标漂移。
2. 保留高分辨率原始几何：完整保存每帧原始 RGB-D、相机内外参、每帧底盘位姿与未量化全分辨率
   反投影点云；按需体素降采样，绝不强制将所有抓取生成器压入同一张 10 mm 低分辨率体素栅格。
3. 严格区分静态结构与动态障碍：在向后兼容既有 `LocalOccupancyGrid3D`（0=未知, 1=自由,
   2=目标占用, 3=障碍/环境占用）的同时，单独记录动态障碍命中与静态结构命中，提供五态精细查询
   （0=未知, 1=自由, 2=目标, 3=动态障碍, 4=已知静态结构）。
4. 正确支持底盘平移与偏航变化：每帧独立记录 `base_pose_w` 与 `T_world_optical`，所有融合在
   固定 `task_frame` 与世界系之间无损双向映射，不将底盘位姿冻死在首帧。
5. 严格零在线三维真值泄漏：所有在线导出方法绝不访问动态物体真值位姿或资产 ID。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from mobile_manipulator.perception.grasp_interface import GraspObservationInput
from mobile_manipulator.perception.multiview_fusion import (
    LocalOccupancyGrid3D,
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
    WorkspaceBEV25D,
    _voxel_downsample,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    SingleViewGeometryEstimate,
    cluster_observed_obstacles,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import target_class_to_shape_family
from mobile_manipulator.perception.task_frame import BasePose2D, TaskFrame
from mobile_manipulator.perception.vgn_grasp_generator import NumpyUniformTSDFVolume
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.tasks.grasp_executor_6dof import UsdCollisionValidator

# 扩展五态体素标签（0..3 与 LocalOccupancyGrid3D 完全兼容，新增 4 区分静态固定结构）
VOXEL_OCC_STATIC: np.uint8 = np.uint8(4)


def _filter_roi_points_no_downsample(
    pts_task: np.ndarray,
    *,
    floor_z_m: float,
    z_min_offset_m: float = 0.002,
    z_max_offset_m: float = 0.55,
    roi_min: tuple[float, float] = (0.35, -0.65),
    roi_max: tuple[float, float] = (1.65, 0.65),
) -> np.ndarray:
    """保留全分辨率的 ROI/支撑面裁剪（仅剔除非有限值与越界背景，不做体素量化或上限截断）。"""
    if pts_task is None or len(pts_task) == 0:
        return np.empty((0, 3), dtype=np.float64)
    p = np.asarray(pts_task, dtype=np.float64).reshape(-1, 3)
    ok = (
        np.isfinite(p).all(axis=1)
        & (p[:, 0] >= float(roi_min[0]))
        & (p[:, 0] <= float(roi_max[0]))
        & (p[:, 1] >= float(roi_min[1]))
        & (p[:, 1] <= float(roi_max[1]))
        & (p[:, 2] >= float(floor_z_m) + float(z_min_offset_m))
        & (p[:, 2] <= float(floor_z_m) + float(z_max_offset_m))
    )
    return p[ok].copy()


def _se2_world_to_base(base_pose: tuple[float, float, float]) -> np.ndarray:
    bx, by, byaw = float(base_pose[0]), float(base_pose[1]), float(base_pose[2])
    c, s = math.cos(byaw), math.sin(byaw)
    T_wb = np.eye(4, dtype=np.float64)
    T_wb[0, 0], T_wb[0, 1], T_wb[0, 3] = c, -s, bx
    T_wb[1, 0], T_wb[1, 1], T_wb[1, 3] = s, c, by
    return np.linalg.inv(T_wb)


def _rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def voxel_downsample_points(
    pts: np.ndarray,
    *,
    voxel_size_m: float | None = None,
    max_points: int | None = None,
) -> np.ndarray:
    """按需确定性体素下采样（voxel_size_m=None 时保持原始全分辨率）。"""
    if pts is None or len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if voxel_size_m is not None and float(voxel_size_m) > 0.0:
        cap = int(max_points) if max_points is not None else max(len(arr), 1)
        arr = _voxel_downsample(arr, voxel_size_m=float(voxel_size_m), max_points=cap)
    elif max_points is not None and len(arr) > int(max_points):
        idx = np.linspace(0, len(arr) - 1, int(max_points), dtype=np.int64)
        arr = arr[idx]
    return arr.copy()


class SeparatedLocalOccupancyGrid3D(LocalOccupancyGrid3D):
    """向后兼容 LocalOccupancyGrid3D，同时将动态障碍占用与静态结构占用解耦存储。"""

    def __init__(
        self,
        anchor_xyz_task: tuple[float, float, float],
        *,
        extent_m: float = 0.50,
        voxel_size_m: float = 0.010,
        occ_eps_m: float = 0.012,
        free_eps_m: float = 0.010,
    ):
        super().__init__(
            anchor_xyz_task,
            extent_m=extent_m,
            voxel_size_m=voxel_size_m,
            occ_eps_m=occ_eps_m,
            free_eps_m=free_eps_m,
        )
        shape = (self.grid_n, self.grid_n, self.grid_n)
        self.occ_dyn_obs_hits = np.zeros(shape, dtype=np.float32)
        self.occ_static_env_hits = np.zeros(shape, dtype=np.float32)

    def update_from_frame(
        self,
        depth_m: np.ndarray,
        valid_depth: np.ndarray,
        K: np.ndarray,
        T_task_optical: np.ndarray,
        target_mask: np.ndarray,
        obstacle_mask: np.ndarray,
        *,
        z_max_m: float = 2.2,
    ) -> float:
        """向量化深度射线更新全部视锥体素，同时分离写入动态障碍与静态结构计数。"""
        prev_known = self.state_grid() != VOXEL_UNKNOWN
        H, W = depth_m.shape
        T_opt_task = np.linalg.inv(np.asarray(T_task_optical, dtype=np.float64))
        R = T_opt_task[:3, :3]
        t = T_opt_task[:3, 3]

        pts_t = self.voxel_centers_task()
        pts_c = pts_t @ R.T + t
        zc = pts_c[:, 2]
        in_z = (zc > 0.06) & (zc < float(z_max_m))
        if not in_z.any():
            return 0.0

        idx_z = np.nonzero(in_z)[0]
        pc = pts_c[idx_z]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        u = np.rint(fx * (pc[:, 0] / pc[:, 2]) + cx).astype(np.int32)
        v = np.rint(fy * (pc[:, 1] / pc[:, 2]) + cy).astype(np.int32)
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not in_img.any():
            return 0.0

        idx_v = idx_z[in_img]
        u = u[in_img]
        v = v[in_img]
        zc_v = pc[in_img, 2]

        vd = valid_depth[v, u]
        if not vd.any():
            return 0.0
        idx_v = idx_v[vd]
        u = u[vd]
        v = v[vd]
        zc_v = zc_v[vd]
        d_obs = depth_m[v, u].astype(np.float64)

        is_occ = np.abs(zc_v - d_obs) <= self.occ_eps_m
        is_free = (~is_occ) & (zc_v < d_obs - self.free_eps_m)

        flat_free = self.free_hits.ravel()
        flat_occ_t = self.occ_target_hits.ravel()
        flat_occ_o = self.occ_obs_hits.ravel()
        flat_occ_dyn = self.occ_dyn_obs_hits.ravel()
        flat_occ_sta = self.occ_static_env_hits.ravel()

        if is_free.any():
            flat_free[idx_v[is_free]] += 1.0
        if is_occ.any():
            occ_idx = idx_v[is_occ]
            occ_u = u[is_occ]
            occ_v = v[is_occ]
            is_t = target_mask[occ_v, occ_u]
            is_o = (~is_t) & obstacle_mask[occ_v, occ_u]
            is_env = (~is_t) & (~is_o)
            if is_t.any():
                flat_occ_t[occ_idx[is_t]] += 1.0
            if is_o.any():
                flat_occ_o[occ_idx[is_o]] += 1.0
                flat_occ_dyn[occ_idx[is_o]] += 1.0
            if is_env.any():
                flat_occ_o[occ_idx[is_env]] += 0.8
                flat_occ_sta[occ_idx[is_env]] += 1.0

        now_known = self.state_grid() != VOXEL_UNKNOWN
        newly_resolved = int((now_known & (~prev_known)).sum())
        return float(newly_resolved) / float(self.total_voxels)

    def stamp_points(self, pts_task: np.ndarray, *, is_target: bool):
        super().stamp_points(pts_task, is_target=is_target)
        if not is_target and len(pts_task) > 0:
            ijk = np.floor((np.asarray(pts_task, dtype=np.float64) - self.origin_xyz[None, :]) / self.voxel_size_m).astype(np.int32)
            ok = ((ijk >= 0) & (ijk < self.grid_n)).all(axis=1)
            if ok.any():
                ijk = ijk[ok]
                self.occ_dyn_obs_hits[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.maximum(
                    self.occ_dyn_obs_hits[ijk[:, 0], ijk[:, 1], ijk[:, 2]], 1.0
                )

    def detailed_state_grid(self) -> np.ndarray:
        """返回五态互斥三维数组 (N,N,N) uint8: 0=未知, 1=自由, 2=目标, 3=动态障碍, 4=静态结构。"""
        states = np.full(self.free_hits.shape, VOXEL_UNKNOWN, dtype=np.uint8)
        occ_t = (
            (self.occ_target_hits >= 1.0)
            & (self.occ_target_hits >= self.occ_dyn_obs_hits)
            & (self.occ_target_hits >= self.occ_static_env_hits)
            & (self.occ_target_hits >= 0.45 * self.free_hits)
        )
        occ_dyn = (
            (~occ_t)
            & (self.occ_dyn_obs_hits >= 1.0)
            & (self.occ_dyn_obs_hits >= self.occ_static_env_hits)
            & (self.occ_dyn_obs_hits >= 0.45 * self.free_hits)
        )
        occ_sta = (
            (~occ_t)
            & (~occ_dyn)
            & (self.occ_static_env_hits >= 1.0)
            & (self.occ_static_env_hits >= 0.45 * self.free_hits)
        )
        free_m = (~occ_t) & (~occ_dyn) & (~occ_sta) & (self.free_hits >= 1.0)
        states[free_m] = VOXEL_FREE
        states[occ_t] = VOXEL_OCC_TARGET
        states[occ_dyn] = VOXEL_OCC_OBSTACLE
        states[occ_sta] = VOXEL_OCC_STATIC
        return states

    def query_detailed_points(
        self,
        points_task: np.ndarray,
        *,
        cached_detailed_states: np.ndarray | None = None,
    ) -> np.ndarray:
        pts = np.asarray(points_task, dtype=np.float64).reshape(-1, 3)
        states = cached_detailed_states if cached_detailed_states is not None else self.detailed_state_grid()
        out = np.full((len(pts),), VOXEL_UNKNOWN, dtype=np.uint8)
        if len(pts) == 0:
            return out
        ijk = np.floor((pts - self.origin_xyz[None, :]) / self.voxel_size_m).astype(np.int32)
        ok = ((ijk >= 0) & (ijk < self.grid_n)).all(axis=1)
        if ok.any():
            v = ijk[ok]
            out[ok] = states[v[:, 0], v[:, 1], v[:, 2]]
        return out

    def detailed_summary_stats(
        self,
        *,
        z_min_task: float | None = None,
        z_max_task: float | None = None,
    ) -> dict[str, float]:
        states = self.detailed_state_grid()
        if z_min_task is not None or z_max_task is not None:
            zs = self.origin_xyz[2] + (np.arange(self.grid_n) + 0.5) * self.voxel_size_m
            z_ok = np.ones(self.grid_n, dtype=bool)
            if z_min_task is not None:
                z_ok &= zs >= float(z_min_task)
            if z_max_task is not None:
                z_ok &= zs <= float(z_max_task)
            sub = states[:, :, z_ok]
        else:
            sub = states
        n = max(1, int(sub.size))
        return dict(
            unknown_ratio=round(float((sub == VOXEL_UNKNOWN).sum()) / n, 4),
            known_free_ratio=round(float((sub == VOXEL_FREE).sum()) / n, 4),
            occ_target_ratio=round(float((sub == VOXEL_OCC_TARGET).sum()) / n, 4),
            occ_dynamic_obstacle_ratio=round(float((sub == VOXEL_OCC_OBSTACLE).sum()) / n, 4),
            occ_static_env_ratio=round(float((sub == VOXEL_OCC_STATIC).sum()) / n, 4),
            total_voxels_in_slice=int(sub.size),
        )


@dataclass
class ViewObservationRecord:
    """单帧观测完整记录（含原始 RGB-D、相机内外参、当帧底盘位姿与未量化反投影点云）。"""
    view_idx: int
    view_name: str
    depth_m: np.ndarray                 # (H, W) float32
    valid_depth: np.ndarray             # (H, W) bool
    K: np.ndarray                       # (3, 3) float64
    T_world_optical: np.ndarray         # (4, 4) float64 (ROS optical: +X right, +Y down, +Z forward)
    T_task_optical: np.ndarray          # (4, 4) float64
    target_mask: np.ndarray             # (H, W) bool
    obstacle_mask: np.ndarray           # (H, W) bool
    base_pose_w: tuple[float, float, float]
    base_pose_task: tuple[float, float, float]
    rgb: np.ndarray | None = None       # (H, W, 3) uint8
    q_view_actual: np.ndarray | None = None
    mask_source: str = 'oracle_instance_seg_controlled'
    target_confidence: float = 1.0
    # 全分辨率 ROI 裁剪后点云（task_frame，未经任何体素降采样）
    raw_target_points_task: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    raw_obstacle_points_task: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    raw_scene_points_task: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))


class UnifiedLocalEnvironment:
    """统一局部环境模型：同一组多视角 RGB-D 观测的权威存储与按需多表达导出器。"""

    def __init__(
        self,
        *,
        task_frame: TaskFrame | None = None,
        static_fixture_shapes: Sequence[dict[str, Any]] = (),
        floor_z_m: float = 0.50,
        shelf_front_edge_x: float = 0.90,
        shelf_clearance_m: float = 0.35,
        retract_mode: str = 'shelf_extract',
        target_class: str = 'unknown',
        local_extent_m: float = 0.50,
        local_voxel_m: float = 0.010,
        depth_max_m: float = 2.2,
        roi_min_task: tuple[float, float] = (0.35, -0.65),
        roi_max_task: tuple[float, float] = (1.65, 0.65),
        initial_base_pose_w: tuple[float, float, float] = (0.28, 0.0, 0.0),
    ):
        self.task_frame = task_frame if task_frame is not None else TaskFrame()
        self.static_fixture_shapes: list[dict[str, Any]] = [dict(s) for s in static_fixture_shapes]
        self.floor_z_m = float(floor_z_m)
        self.shelf_front_edge_x = float(shelf_front_edge_x)
        self.shelf_clearance_m = float(shelf_clearance_m)
        self.retract_mode = str(retract_mode)
        self.target_class = str(target_class)
        self.local_extent_m = float(local_extent_m)
        self.local_voxel_m = float(local_voxel_m)
        self.depth_max_m = float(depth_max_m)
        self.roi_min_task = (float(roi_min_task[0]), float(roi_min_task[1]))
        self.roi_max_task = (float(roi_max_task[0]), float(roi_max_task[1]))
        self.latest_base_pose_w: tuple[float, float, float] = tuple(float(v) for v in initial_base_pose_w)

        self.view_records: list[ViewObservationRecord] = []
        self.local_grid: SeparatedLocalOccupancyGrid3D | None = None
        self.bev = WorkspaceBEV25D(
            floor_z_m=self.floor_z_m,
            clearance_z_m=self.shelf_clearance_m,
        )
        if self.static_fixture_shapes:
            self.bev.stamp_static_fixtures(self.static_fixture_shapes, self.task_frame)

        # 全分辨率累积缓存（按视角增量拼接，绝不强制降采样）
        self._raw_target_chunks_task: list[np.ndarray] = []
        self._raw_obstacle_chunks_task: list[np.ndarray] = []
        self._raw_scene_chunks_task: list[np.ndarray] = []
        self._cached_raw_target_task: np.ndarray | None = None
        self._cached_raw_obstacle_task: np.ndarray | None = None
        self._cached_raw_scene_task: np.ndarray | None = None
        self.ingest_timings_ms: list[float] = []
        self.unknown_ratio_history: list[float] = []

    def _invalidate_pc_caches(self) -> None:
        self._cached_raw_target_task = None
        self._cached_raw_obstacle_task = None
        self._cached_raw_scene_task = None

    @property
    def num_views(self) -> int:
        return len(self.view_records)

    def camera_poses_world(self) -> tuple[np.ndarray, ...]:
        return tuple(v.T_world_optical.copy() for v in self.view_records)

    def camera_poses_task(self) -> tuple[np.ndarray, ...]:
        return tuple(v.T_task_optical.copy() for v in self.view_records)

    def base_poses_world(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(v.base_pose_w for v in self.view_records)

    def base_poses_task(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(v.base_pose_task for v in self.view_records)

    def ingest_view(
        self,
        *,
        depth_m: np.ndarray,
        valid_depth: np.ndarray,
        K: np.ndarray,
        T_world_optical: np.ndarray,
        target_mask: np.ndarray,
        obstacle_mask: np.ndarray,
        base_pose_w: tuple[float, float, float] | None = None,
        rgb: np.ndarray | None = None,
        q_view_actual: np.ndarray | None = None,
        view_name: str = '',
        mask_source: str = 'oracle_instance_seg_controlled',
        target_confidence: float = 1.0,
    ) -> dict[str, Any]:
        """摄入单帧 RGB-D 观测并同步更新全分辨率点云、分离式 3D 占据栅格与 2.5D BEV。"""
        t0 = time.perf_counter()
        bp_w = tuple(float(v) for v in (base_pose_w if base_pose_w is not None else self.latest_base_pose_w))
        self.latest_base_pose_w = bp_w
        bp_t_obj = self.task_frame.base_pose_world_to_task(bp_w)
        bp_t = (float(bp_t_obj.x), float(bp_t_obj.y), float(bp_t_obj.yaw))

        T_wo = np.asarray(T_world_optical, dtype=np.float64).copy()
        T_to = self.task_frame.world_to_task_pose(T_wo)

        d_arr = np.asarray(depth_m, dtype=np.float32)
        vd = np.asarray(valid_depth, dtype=bool) & np.isfinite(d_arr) & (d_arr > 0.05) & (d_arr < self.depth_max_m)
        t_m = np.asarray(target_mask, dtype=bool)
        o_m = np.asarray(obstacle_mask, dtype=bool) & (~t_m)
        K_arr = np.asarray(K, dtype=np.float64).copy()

        # 1) 全分辨率反投影（不做任何体素量化或点数上限截断）
        t_opt = backproject(d_arr, K_arr, t_m & vd)
        o_opt = backproject(d_arr, K_arr, o_m & vd)
        s_opt = backproject(d_arr, K_arr, vd)

        t_task = _filter_roi_points_no_downsample(
            transform_points(t_opt, T_to) if len(t_opt) else np.empty((0, 3)),
            floor_z_m=self.floor_z_m,
            z_min_offset_m=0.002,
            roi_min=self.roi_min_task,
            roi_max=self.roi_max_task,
        )
        o_task = _filter_roi_points_no_downsample(
            transform_points(o_opt, T_to) if len(o_opt) else np.empty((0, 3)),
            floor_z_m=self.floor_z_m,
            z_min_offset_m=0.010,
            roi_min=self.roi_min_task,
            roi_max=self.roi_max_task,
        )
        s_task = _filter_roi_points_no_downsample(
            transform_points(s_opt, T_to) if len(s_opt) else np.empty((0, 3)),
            floor_z_m=self.floor_z_m,
            z_min_offset_m=-0.020,
            roi_min=self.roi_min_task,
            roi_max=self.roi_max_task,
        )

        rec = ViewObservationRecord(
            view_idx=len(self.view_records),
            view_name=str(view_name or f'view_{len(self.view_records)}'),
            depth_m=d_arr.copy(),
            valid_depth=vd.copy(),
            K=K_arr,
            T_world_optical=T_wo,
            T_task_optical=T_to,
            target_mask=t_m.copy(),
            obstacle_mask=o_m.copy(),
            base_pose_w=bp_w,
            base_pose_task=bp_t,
            rgb=np.asarray(rgb, dtype=np.uint8).copy() if rgb is not None else None,
            q_view_actual=np.asarray(q_view_actual, dtype=np.float64).copy() if q_view_actual is not None else None,
            mask_source=str(mask_source),
            target_confidence=float(target_confidence),
            raw_target_points_task=t_task,
            raw_obstacle_points_task=o_task,
            raw_scene_points_task=s_task,
        )
        self.view_records.append(rec)
        if len(t_task) > 0:
            self._raw_target_chunks_task.append(t_task)
        if len(o_task) > 0:
            self._raw_obstacle_chunks_task.append(o_task)
        if len(s_task) > 0:
            self._raw_scene_chunks_task.append(s_task)
        self._invalidate_pc_caches()

        # 2) 局部 3D 占据栅格（首次发现足够目标点时锚定并回放此前所有帧，确保历史自由空间不丢）
        all_t_raw = self.get_target_points(frame='task', resolution_m=None)
        gain = 0.0
        if self.local_grid is None and len(all_t_raw) >= 15:
            med_xy = np.median(all_t_raw[:, :2], axis=0)
            anchor = (float(med_xy[0]), float(med_xy[1]), float(self.floor_z_m + 0.18))
            self.local_grid = SeparatedLocalOccupancyGrid3D(
                anchor,
                extent_m=self.local_extent_m,
                voxel_size_m=self.local_voxel_m,
            )
            for past in self.view_records:
                gain = self.local_grid.update_from_frame(
                    past.depth_m, past.valid_depth, past.K, past.T_task_optical,
                    past.target_mask, past.obstacle_mask, z_max_m=self.depth_max_m,
                )
                self.local_grid.stamp_points(past.raw_target_points_task, is_target=True)
                self.local_grid.stamp_points(past.raw_obstacle_points_task, is_target=False)
        elif self.local_grid is not None:
            gain = self.local_grid.update_from_frame(
                rec.depth_m, rec.valid_depth, rec.K, rec.T_task_optical,
                rec.target_mask, rec.obstacle_mask, z_max_m=self.depth_max_m,
            )
            self.local_grid.stamp_points(t_task, is_target=True)
            self.local_grid.stamp_points(o_task, is_target=False)

        # 3) 同步刷新工作区 2.5D BEV（使用统一融合结果）
        obs_ds_task = self.get_obstacle_points(frame='task', resolution_m=0.005, max_points=8000)
        tgt_ds_task = self.get_target_points(frame='task', resolution_m=0.004, max_points=6000)
        est_anchor = (
            tuple(float(v) for v in np.median(tgt_ds_task, axis=0))
            if len(tgt_ds_task) >= 15 else None
        )
        self.bev.update_from_points_and_grid(
            tgt_ds_task,
            obs_ds_task,
            self.local_grid,
            rm4d=None,
            est_target_center_task=est_anchor,
        )

        occ_stats = self.occupancy_summary(detailed=True)
        self.unknown_ratio_history.append(float(occ_stats['unknown_ratio']))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.ingest_timings_ms.append(round(dt_ms, 2))
        return dict(
            view_idx=rec.view_idx,
            view_name=rec.view_name,
            base_pose_w=list(bp_w),
            raw_target_points=int(len(t_task)),
            raw_obstacle_points=int(len(o_task)),
            raw_scene_points=int(len(s_task)),
            voxel_coverage_gain=round(float(gain), 4),
            unknown_ratio=occ_stats['unknown_ratio'],
            ingest_ms=round(dt_ms, 2),
        )

    # ------------------------------------------------------------------
    # 点云访问接口（高分辨率保留 + 按需降采样）
    # ------------------------------------------------------------------

    def _raw_target_task(self) -> np.ndarray:
        if self._cached_raw_target_task is None:
            self._cached_raw_target_task = (
                np.vstack(self._raw_target_chunks_task)
                if self._raw_target_chunks_task else np.empty((0, 3), dtype=np.float64)
            )
        return self._cached_raw_target_task

    def _raw_obstacle_task(self) -> np.ndarray:
        if self._cached_raw_obstacle_task is None:
            self._cached_raw_obstacle_task = (
                np.vstack(self._raw_obstacle_chunks_task)
                if self._raw_obstacle_chunks_task else np.empty((0, 3), dtype=np.float64)
            )
        return self._cached_raw_obstacle_task

    def _raw_scene_task(self) -> np.ndarray:
        if self._cached_raw_scene_task is None:
            self._cached_raw_scene_task = (
                np.vstack(self._raw_scene_chunks_task)
                if self._raw_scene_chunks_task else np.empty((0, 3), dtype=np.float64)
            )
        return self._cached_raw_scene_task

    def _convert_frame(self, pts_task: np.ndarray, frame: str) -> np.ndarray:
        if len(pts_task) == 0:
            return np.empty((0, 3), dtype=np.float64)
        if frame == 'task':
            return pts_task.copy()
        if frame == 'world':
            return self.task_frame.task_to_world_points(pts_task)
        raise ValueError(f'Unsupported frame={frame!r}; expected "world" or "task"')

    def get_target_points(
        self,
        *,
        frame: str = 'world',
        resolution_m: float | None = None,
        max_points: int | None = None,
    ) -> np.ndarray:
        pts_t = voxel_downsample_points(
            self._raw_target_task(), voxel_size_m=resolution_m, max_points=max_points,
        )
        return self._convert_frame(pts_t, frame)

    def get_obstacle_points(
        self,
        *,
        frame: str = 'world',
        resolution_m: float | None = None,
        max_points: int | None = None,
        carve_free_space: bool = False,
    ) -> np.ndarray:
        pts_t = self._raw_obstacle_task()
        if carve_free_space and self.num_views >= 2 and self.local_grid is not None and len(pts_t) > 0:
            st = self.local_grid.state_grid()
            q = self.local_grid.query_points(pts_t, cached_states=st)
            pts_t = pts_t[q != VOXEL_FREE]
        pts_t = voxel_downsample_points(pts_t, voxel_size_m=resolution_m, max_points=max_points)
        return self._convert_frame(pts_t, frame)

    def get_scene_points(
        self,
        *,
        frame: str = 'world',
        resolution_m: float | None = None,
        max_points: int | None = None,
    ) -> np.ndarray:
        pts_t = voxel_downsample_points(
            self._raw_scene_task(), voxel_size_m=resolution_m, max_points=max_points,
        )
        return self._convert_frame(pts_t, frame)

    def get_per_view_target_points(self, *, frame: str = 'world') -> list[np.ndarray]:
        return [self._convert_frame(v.raw_target_points_task, frame) for v in self.view_records]

    # ------------------------------------------------------------------
    # 占据空间查询与汇总
    # ------------------------------------------------------------------

    def query_occupancy(
        self,
        points: np.ndarray,
        *,
        frame: str = 'world',
        detailed: bool = True,
    ) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.local_grid is None or len(pts) == 0:
            return np.full((len(pts),), VOXEL_UNKNOWN, dtype=np.uint8)
        pts_t = self.task_frame.world_to_task_points(pts) if frame == 'world' else pts
        if detailed:
            return self.local_grid.query_detailed_points(pts_t)
        return self.local_grid.query_points(pts_t)

    def occupancy_summary(self, *, detailed: bool = True) -> dict[str, float]:
        if self.local_grid is None:
            return dict(
                unknown_ratio=1.0,
                known_free_ratio=0.0,
                occ_target_ratio=0.0,
                occ_dynamic_obstacle_ratio=0.0,
                occ_static_env_ratio=0.0,
                total_voxels_in_slice=0,
            )
        z_lo = self.floor_z_m + 0.005
        z_hi = self.floor_z_m + self.shelf_clearance_m - 0.005
        if detailed:
            return self.local_grid.detailed_summary_stats(z_min_task=z_lo, z_max_task=z_hi)
        return self.local_grid.summary_stats(z_min_task=z_lo, z_max_task=z_hi)

    # ------------------------------------------------------------------
    # 按需生成 TSDF（直接复用 NumpyUniformTSDFVolume，单一权威数据源）
    # ------------------------------------------------------------------

    def build_tsdf(
        self,
        *,
        size_m: float = 0.30,
        resolution: int = 40,
        origin_world: np.ndarray | None = None,
        depth_trunc_m: float = 2.0,
    ) -> tuple[NumpyUniformTSDFVolume, np.ndarray, dict[str, Any]]:
        """按需从统一已摄入观测构建局部 TSDF（不改变高分辨率原始点云）。"""
        t0 = time.perf_counter()
        if origin_world is None:
            t_pts_w = self.get_target_points(frame='world', resolution_m=0.004, max_points=6000)
            if len(t_pts_w) > 0:
                cx = float(np.median(t_pts_w[:, 0]))
                cy = float(np.median(t_pts_w[:, 1]))
            else:
                cx, cy = 1.05, 0.0
            # 与 VGN 锚定约定对齐：z_origin = floor_z_m - 0.05
            origin_w = np.array([cx - 0.5 * size_m, cy - 0.5 * size_m, self.floor_z_m - 0.05], dtype=np.float64)
        else:
            origin_w = np.asarray(origin_world, dtype=np.float64).reshape(3).copy()

        T_world_tsdf = np.eye(4, dtype=np.float64)
        T_world_tsdf[:3, 3] = origin_w

        vol = NumpyUniformTSDFVolume(size=float(size_m), resolution=int(resolution), depth_trunc=float(depth_trunc_m))
        for rec in self.view_records:
            T_cam_tsdf = np.linalg.inv(rec.T_world_optical) @ T_world_tsdf
            vol.integrate(rec.depth_m, rec.K, T_cam_tsdf, valid_depth=rec.valid_depth)

        st = vol.stats()
        st['build_ms'] = round((time.perf_counter() - t0) * 1000.0, 2)
        st['origin_world'] = [round(float(v), 5) for v in origin_w]
        st['n_views_integrated'] = len(self.view_records)
        return vol, origin_w, st

    # ------------------------------------------------------------------
    # 在线碰撞检测、cuRobo 环境代理与抓取生成器统一输入导出
    # ------------------------------------------------------------------

    def estimate_target_geometry(self, *, target_resolution_m: float = 0.004) -> SingleViewGeometryEstimate:
        t_pts_w = self.get_target_points(frame='world', resolution_m=target_resolution_m, max_points=6000)
        cam_pos_w = (
            self.view_records[-1].T_world_optical[:3, 3]
            if self.view_records else np.array([0.45, 0.0, 0.72], dtype=np.float64)
        )
        return fit_single_view_geometry(
            t_pts_w,
            cam_pos_w,
            table_height_m=self.floor_z_m,
            shape_family_hint=target_class_to_shape_family(self.target_class),
        )

    def build_online_validator(
        self,
        *,
        carve_free_space: bool = True,
        obs_padding_xy_m: float | None = None,
    ) -> tuple[UsdCollisionValidator, list[dict[str, Any]], np.ndarray]:
        """构造与自研规划器/cuRobo 完全一致的零真值在线碰撞校验器。"""
        obs_pts_w = self.get_obstacle_points(
            frame='world', resolution_m=0.005, max_points=8000, carve_free_space=carve_free_space,
        )
        pad = float(obs_padding_xy_m) if obs_padding_xy_m is not None else (0.0035 if self.num_views >= 2 else 0.006)
        obs_shapes = cluster_observed_obstacles(obs_pts_w, table_height_m=self.floor_z_m, padding_xy_m=pad)
        validator = UsdCollisionValidator.from_observed_scene(self.static_fixture_shapes, obs_shapes)
        return validator, obs_shapes, obs_pts_w

    def export_curobo_cuboids(
        self,
        *,
        base_pose_w: tuple[float, float, float] | None = None,
        carve_free_space: bool = True,
        obs_padding_xy_m: float | None = None,
        include_online_target_proxy: bool = False,
        online_target_spec: Any = None,
        online_target_world_pose: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """将当前统一局部环境中的已知静态结构与在线观测障碍物导出为 cuRobo base_footprint 系 Cuboid 列表。"""
        bp = tuple(float(v) for v in (base_pose_w if base_pose_w is not None else self.latest_base_pose_w))
        validator, _, _ = self.build_online_validator(
            carve_free_space=carve_free_space, obs_padding_xy_m=obs_padding_xy_m,
        )
        T_bw = _se2_world_to_base(bp)
        R_bw, t_bw = T_bw[:3, :3], T_bw[:3, 3]
        out: list[dict[str, Any]] = []
        for idx, sh in enumerate(validator.scene_shapes):
            if 'local_min' not in sh:
                continue
            c_w, R_w, h_w = world_box(sh, {})
            c_b = R_bw @ c_w + t_bw
            q_b = _rotmat_to_wxyz(R_bw @ R_w)
            dims = [max(0.004, float(2.0 * h)) for h in h_w]
            out.append(dict(
                name=f's_{idx:03d}',
                source_path=str(sh.get('path', f'obs_{idx}')),
                source_group=str(sh.get('group', 'static_or_obs')),
                dims=dims,
                pose_wxyz=[float(c_b[0]), float(c_b[1]), float(c_b[2]), float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])],
                world_center=[float(v) for v in c_w],
                world_half_extents=[float(v) for v in h_w],
            ))
        if include_online_target_proxy and online_target_spec is not None and online_target_world_pose is not None:
            T_t = np.asarray(online_target_world_pose, dtype=np.float64)
            if online_target_spec.shape == 'cuboid':
                dims_t = [max(0.008, float(v)) for v in online_target_spec.size]
            elif online_target_spec.shape == 'cylinder':
                d_c = max(0.008, float(2.0 * online_target_spec.radius))
                dims_t = [d_c, d_c, max(0.008, float(online_target_spec.size[2]))]
            else:
                dims_t = [0.05, 0.05, 0.05]
            c_b = R_bw @ T_t[:3, 3] + t_bw
            q_b = _rotmat_to_wxyz(R_bw @ T_t[:3, :3])
            out.append(dict(
                name='online_target_proxy',
                source_path='online_target_proxy',
                source_group='target_proxy',
                dims=dims_t,
                pose_wxyz=[float(c_b[0]), float(c_b[1]), float(c_b[2]), float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])],
                world_center=[float(v) for v in T_t[:3, 3]],
                world_half_extents=[0.5 * d for d in dims_t],
            ))
        return out

    def build_grasp_observation(
        self,
        *,
        base_pose_w: tuple[float, float, float] | None = None,
        target_resolution_m: float | None = None,
        obstacle_resolution_m: float | None = 0.005,
        max_target_points: int | None = None,
        max_obstacle_points: int | None = 8000,
        carve_obstacle_free_space: bool = True,
        include_est_geometry: bool = True,
    ) -> GraspObservationInput:
        """从统一局部环境生成 `GraspObservationInput`（默认保留高分辨率目标点云）。"""
        bp = tuple(float(v) for v in (base_pose_w if base_pose_w is not None else self.latest_base_pose_w))
        t_pts_w = self.get_target_points(
            frame='world', resolution_m=target_resolution_m, max_points=max_target_points,
        )
        o_pts_w = self.get_obstacle_points(
            frame='world',
            resolution_m=obstacle_resolution_m,
            max_points=max_obstacle_points,
            carve_free_space=carve_obstacle_free_space,
        )
        est = self.estimate_target_geometry() if include_est_geometry else None
        vf_hist = tuple(
            dict(
                view_name=v.view_name,
                depth_m=v.depth_m,
                valid_depth=v.valid_depth,
                K=v.K,
                T_world_optical=v.T_world_optical,
                T_task_optical=v.T_task_optical,
                target_mask=v.target_mask,
                obstacle_mask=v.obstacle_mask,
                base_pose_w=v.base_pose_w,
            )
            for v in self.view_records
        )
        return GraspObservationInput(
            target_points_w=t_pts_w,
            obstacle_points_w=o_pts_w,
            base_pose_w=bp,
            camera_poses_w=self.camera_poses_world(),
            floor_z_m=self.floor_z_m,
            shelf_front_edge_x=self.shelf_front_edge_x,
            shelf_clearance_m=self.shelf_clearance_m,
            retract_mode=self.retract_mode,
            target_class=self.target_class,
            est_geometry=est,
            local_grid=self.local_grid,
            view_frames_history=vf_hist,
            task_frame=self.task_frame,
            T_world_camera_latest=(self.view_records[-1].T_world_optical.copy() if self.view_records else None),
        )

    # ------------------------------------------------------------------
    # 3A.3 多视角融合与坐标一致性诊断（支持在线互检与可选离线真值核验）
    # ------------------------------------------------------------------

    def evaluate_multiview_consistency(
        self,
        *,
        gt_surface_points_w: np.ndarray | None = None,
        ghost_threshold_m: float = 0.015,
    ) -> dict[str, Any]:
        """定量评估多视角融合后的表面重合度、几何尺度、重影率、未知空间消解及（可选离线）真值误差。"""
        per_view = self.get_per_view_target_points(frame='world')
        non_empty = [(i, p) for i, p in enumerate(per_view) if len(p) >= 10]
        base_poses = [list(v.base_pose_w) for v in self.view_records]
        base_disp_xy_mm = 0.0
        base_disp_yaw_deg = 0.0
        if len(self.view_records) >= 2:
            b0 = self.view_records[0].base_pose_w
            for vr in self.view_records[1:]:
                dxy = math.hypot(vr.base_pose_w[0] - b0[0], vr.base_pose_w[1] - b0[1]) * 1000.0
                dyaw = abs(math.degrees((vr.base_pose_w[2] - b0[2] + math.pi) % (2.0 * math.pi) - math.pi))
                base_disp_xy_mm = max(base_disp_xy_mm, dxy)
                base_disp_yaw_deg = max(base_disp_yaw_deg, dyaw)

        # 逐视角互检（在重叠区域测表面重合误差，防止因视角互补误判为漂移）
        pairwise: list[dict[str, Any]] = []
        centroids = [np.median(p, axis=0) for _, p in non_empty]
        centroid_disp_mm = 0.0
        if len(centroids) >= 2:
            arr_c = np.stack(centroids, axis=0)
            mu = arr_c.mean(axis=0)
            centroid_disp_mm = float(np.max(np.linalg.norm(arr_c - mu[None, :], axis=1)) * 1000.0)

        for idx_a in range(len(non_empty)):
            for idx_b in range(idx_a + 1, len(non_empty)):
                ia, pa = non_empty[idx_a]
                ib, pb = non_empty[idx_b]
                ta, tb = cKDTree(pa), cKDTree(pb)
                d_ab, _ = tb.query(pa, k=1)
                d_ba, _ = ta.query(pb, k=1)
                # 重叠表面点（互近距 <= 20 mm）用于精确衡量配准重合误差，避免把视角新看到的背面算成漂移
                ov_ab = d_ab[d_ab <= 0.020]
                ov_ba = d_ba[d_ba <= 0.020]
                ov_all = np.concatenate([ov_ab, ov_ba]) if (len(ov_ab) + len(ov_ba)) > 0 else np.array([float('nan')])
                sym_all = np.concatenate([d_ab, d_ba])
                pairwise.append(dict(
                    view_a=self.view_records[ia].view_name,
                    view_b=self.view_records[ib].view_name,
                    n_pts_a=int(len(pa)),
                    n_pts_b=int(len(pb)),
                    overlap_ratio=round(float(len(ov_ab) + len(ov_ba)) / max(1, len(sym_all)), 4),
                    overlap_median_mm=round(float(np.nanmedian(ov_all)) * 1000.0, 3),
                    overlap_mean_mm=round(float(np.nanmean(ov_all)) * 1000.0, 3),
                    overlap_p90_mm=round(float(np.nanpercentile(ov_all, 90)) * 1000.0, 3) if np.isfinite(ov_all).any() else None,
                    full_chamfer_mean_mm=round(float(np.mean(sym_all)) * 1000.0, 3),
                    full_p90_mm=round(float(np.percentile(sym_all, 90)) * 1000.0, 3),
                ))

        fused_w = self.get_target_points(frame='world', resolution_m=None)
        fused_extent_mm = (
            [round(float(v) * 1000.0, 2) for v in (np.percentile(fused_w, 99, axis=0) - np.percentile(fused_w, 1, axis=0))]
            if len(fused_w) >= 10 else [0.0, 0.0, 0.0]
        )

        # 重影检测（基于自由空间雕刻：融合目标点中落入后续视角已观测自由空间的比例）
        ghost_in_free_ratio = 0.0
        if self.local_grid is not None and len(fused_w) > 0:
            st_pts = self.query_occupancy(fused_w, frame='world', detailed=False)
            ghost_in_free_ratio = round(float((st_pts == VOXEL_FREE).sum()) / len(fused_w), 4)

        out: dict[str, Any] = dict(
            num_views=self.num_views,
            base_poses_w=base_poses,
            max_base_translation_mm=round(base_disp_xy_mm, 2),
            max_base_yaw_delta_deg=round(base_disp_yaw_deg, 2),
            fused_raw_target_points=int(len(fused_w)),
            fused_raw_obstacle_points=int(len(self._raw_obstacle_task())),
            fused_extent_p01_p99_mm=fused_extent_mm,
            per_view_centroid_dispersion_mm=round(centroid_disp_mm, 2),
            ghost_target_in_free_voxel_ratio=ghost_in_free_ratio,
            unknown_ratio_progression=[round(float(x), 4) for x in self.unknown_ratio_history],
            occupancy_summary=self.occupancy_summary(detailed=True),
            pairwise_overlap_alignment=pairwise,
        )

        # 可选离线真值核验（仅在显式提供 gt_surface_points_w 时计算，严禁在线使用）
        if gt_surface_points_w is not None and len(gt_surface_points_w) > 0 and len(fused_w) > 0:
            gt_pts = np.asarray(gt_surface_points_w, dtype=np.float64).reshape(-1, 3)
            gt_tree = cKDTree(gt_pts)
            d_to_gt, _ = gt_tree.query(fused_w, k=1)
            per_view_gt = []
            for idx, p in non_empty:
                dv, _ = gt_tree.query(p, k=1)
                per_view_gt.append(dict(
                    view_name=self.view_records[idx].view_name,
                    median_err_mm=round(float(np.median(dv)) * 1000.0, 3),
                    mean_err_mm=round(float(np.mean(dv)) * 1000.0, 3),
                    p95_err_mm=round(float(np.percentile(dv, 95)) * 1000.0, 3),
                    outlier_gt_15mm_ratio=round(float((dv > ghost_threshold_m).mean()), 4),
                ))
            gt_extent_mm = [round(float(v) * 1000.0, 2) for v in (gt_pts.max(axis=0) - gt_pts.min(axis=0))]
            out['offline_gt_verification'] = dict(
                fused_to_gt_median_mm=round(float(np.median(d_to_gt)) * 1000.0, 3),
                fused_to_gt_mean_mm=round(float(np.mean(d_to_gt)) * 1000.0, 3),
                fused_to_gt_p95_mm=round(float(np.percentile(d_to_gt, 95)) * 1000.0, 3),
                fused_outlier_gt_15mm_ratio=round(float((d_to_gt > ghost_threshold_m).mean()), 4),
                gt_extent_mm=gt_extent_mm,
                per_view_gt_errors=per_view_gt,
            )
        return out

    # ------------------------------------------------------------------
    # 便捷工厂：从 obs_replay_v1 或 m2c_obs_cache 零重复加载
    # ------------------------------------------------------------------

    @classmethod
    def from_replay_case(
        cls,
        case,
        *,
        n_views: int | None = None,
        local_voxel_m: float = 0.010,
        local_extent_m: float = 0.50,
    ) -> 'UnifiedLocalEnvironment':
        env = cls(
            task_frame=TaskFrame(),
            static_fixture_shapes=case.static_fixture_shapes,
            floor_z_m=case.floor_z_m,
            shelf_front_edge_x=case.shelf_front_edge_x,
            shelf_clearance_m=case.shelf_clearance_m,
            retract_mode=case.retract_mode,
            target_class=case.target_class,
            local_voxel_m=local_voxel_m,
            local_extent_m=local_extent_m,
            initial_base_pose_w=case.base_pose_w,
        )
        views = case.views if n_views is None else case.views[: int(n_views)]
        for v in views:
            env.ingest_view(
                depth_m=v.depth_m,
                valid_depth=v.valid_depth,
                K=v.K,
                T_world_optical=v.T_world_optical,
                target_mask=v.target_mask,
                obstacle_mask=v.obstacle_mask,
                base_pose_w=v.base_pose_w,
                rgb=v.rgb,
                q_view_actual=v.q_view_actual,
                view_name=v.view_name,
                mask_source=case.mask_source,
            )
        return env

    @classmethod
    def from_m2c_cache_dir(
        cls,
        cache_dir: str | Path,
        *,
        n_views: int | None = None,
        local_voxel_m: float = 0.010,
    ) -> tuple['UnifiedLocalEnvironment', dict[str, Any]]:
        cdir = Path(cache_dir)
        meta = json.loads((cdir / 'meta.json').read_text(encoding='utf-8'))
        env = cls(
            task_frame=TaskFrame(),
            static_fixture_shapes=meta.get('static_fixture_shapes', []),
            floor_z_m=float(meta.get('floor_z_m', 0.50)),
            shelf_front_edge_x=float(meta.get('shelf_front_edge_x', 0.90)),
            shelf_clearance_m=float(meta.get('shelf_clearance_m', 0.35)),
            retract_mode=str(meta.get('retract_mode', 'shelf_extract')),
            target_class=str(meta.get('target_class', 'unknown')),
            local_voxel_m=local_voxel_m,
            initial_base_pose_w=tuple(float(v) for v in meta.get('base_pose_w', meta.get('base_pose', (0.28, 0.0, 0.0)))),
        )
        view_files = sorted(cdir.glob('view_*.npz'))
        if n_views is not None:
            view_files = view_files[: int(n_views)]
        for vf in view_files:
            z = np.load(vf)
            bp = tuple(float(v) for v in z['base_pose_w']) if 'base_pose_w' in z.files else env.latest_base_pose_w
            t_mask = z['target_mask'] if 'target_mask' in z.files else z['oracle_target_mask']
            o_mask = z['obstacle_mask'] if 'obstacle_mask' in z.files else z['oracle_obstacle_mask']
            env.ingest_view(
                depth_m=z['depth_m'],
                valid_depth=z['valid_depth'],
                K=z['K'],
                T_world_optical=z['T_world_optical'],
                target_mask=t_mask,
                obstacle_mask=o_mask,
                base_pose_w=bp,
                rgb=z['rgb'] if 'rgb' in z.files else None,
                q_view_actual=z['q_view_actual'] if 'q_view_actual' in z.files else None,
                view_name=vf.stem,
                mask_source=str(meta.get('mask_source', 'm2c_cache')),
            )
        return env, meta
