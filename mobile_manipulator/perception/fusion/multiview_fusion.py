"""M2C 静止底盘多视角 FK 融合、双轨空间表达（工作区 2.5D BEV + 目标局部 3D 三态占据栅格）与多视角候选评估。

核心设计（严格零真值泄漏、纯 CPU NumPy/SciPy 实时运行）：
1. 统一坐标系：所有单帧 RGB-D 点云与深度射线均通过 TaskFrame + BasePoseProvider（首版理想位姿）
   与腕部相机外参变换至固定局部 task_frame；静止底盘多视角完全由机械臂 FK 与手眼外参对齐，不引入 ICP。
2. 双轨空间表达：
   - 轨道 A — 目标局部 3D 三态占据栅格（LocalOccupancyGrid3D，`50×50×50 cm @ 10 mm`，`50³=125,000` 体素）：
     采用占用优先的严格互斥四标签（UNKNOWN / KNOWN_FREE / KNOWN_OCCUPIED_TARGET / KNOWN_OCCUPIED_OBSTACLE），
     每帧向量化投影 125K 体素至相机视锥完成射线可见性融合（单帧 <10 ms），直接服务掌部防推挤、
     接近走廊避障与双侧接触面可见性判断；
   - 轨道 B — 工作区 2.5D BEV 地图（WorkspaceBEV25D，`32×32`，约 `3.75 cm/格`）：
     6 通道轻量化张量（静态货架结构 / 动态障碍最大高度 / 目标占据密度 / 已知空闲比例 / 未知比例 / RM4D 舒适可达性），
     供 M2D 与 Ch.4 策略进行高层观察与底盘决策。
3. 目标未检出语义（M2C 起正式生效）：
   - 当某帧 `target_found=False` 时，仍融合该帧观察到的自由空间与障碍物，绝不终止任务；
   - 仅当累计仍未发现目标（`num_target_views == 0`）时禁止当前抓取（`can_grasp_now=False`），保留继续观察与移动决策权。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import numpy as np

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.gripper_geometry import (
    FINGERTIP_Z_FROM_EEF_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
    LINK6_COLLIDER_LOCAL_MIN,
)
from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
from mobile_manipulator.grasping.observed_pipeline import (
    EvaluatedCandidate,
    ObservedCandidatePipelineResult,
    _make_grasp_from_angles,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.geometry_fit import (
    _PALM_SAMPLE_GRID_LOCAL,
    _clean_workspace_points,
    cluster_observed_obstacles,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import SegmentationResult, target_class_to_shape_family
from mobile_manipulator.perception.task_frame import (
    BasePose2D,
    BasePoseProvider,
    TaskFrame,
    compute_robot_relative_features,
)
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)

# 目标局部 3D 栅格严格互斥体素状态常量
VOXEL_UNKNOWN: np.uint8 = np.uint8(0)
VOXEL_FREE: np.uint8 = np.uint8(1)
VOXEL_OCC_TARGET: np.uint8 = np.uint8(2)
VOXEL_OCC_OBSTACLE: np.uint8 = np.uint8(3)


def _voxel_downsample(pts: np.ndarray, voxel_size_m: float = 0.004, max_points: int = 6000) -> np.ndarray:
    """纯 NumPy 体素均值下采样（保持高几何拟合精度同时防止多视角点数无限膨胀）。"""
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    keys = np.floor(p / float(voxel_size_m)).astype(np.int64)
    # 使用结构化字节视图做快速去重并保留体素首点/均值
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    out = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(out, inv, p)
    out /= counts[:, None]
    if len(out) > max_points:
        idx = np.linspace(0, len(out) - 1, max_points, dtype=np.int64)
        out = out[idx]
    return out


class LocalOccupancyGrid3D:
    """目标周围局部 3D 三态占据栅格（默认 50×50×50 cm @ 10 mm = 50³ 体素，纯 CPU 向量化融合）。"""

    def __init__(
        self,
        anchor_xyz_task: tuple[float, float, float],
        *,
        extent_m: float = 0.50,
        voxel_size_m: float = 0.010,
        occ_eps_m: float = 0.012,
        free_eps_m: float = 0.010,
    ):
        self.voxel_size_m = float(voxel_size_m)
        self.grid_n = int(round(float(extent_m) / self.voxel_size_m))
        self.extent_m = self.grid_n * self.voxel_size_m
        self.occ_eps_m = float(occ_eps_m)
        self.free_eps_m = float(free_eps_m)
        self.anchor_xyz = np.asarray(anchor_xyz_task, dtype=np.float64).copy()
        self.origin_xyz = self.anchor_xyz - 0.5 * self.extent_m

        shape = (self.grid_n, self.grid_n, self.grid_n)
        self.free_hits = np.zeros(shape, dtype=np.float32)
        self.occ_target_hits = np.zeros(shape, dtype=np.float32)
        self.occ_obs_hits = np.zeros(shape, dtype=np.float32)

        # 预计算局部体素中心偏移表 (N^3, 3)，加速每次视锥投影融合
        lin = (np.arange(self.grid_n, dtype=np.float64) + 0.5) * self.voxel_size_m
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing='ij')
        self._local_centers = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (N^3, 3)

    @property
    def total_voxels(self) -> int:
        return int(self.grid_n ** 3)

    def voxel_centers_task(self) -> np.ndarray:
        return self._local_centers + self.origin_xyz[None, :]

    def state_grid(self) -> np.ndarray:
        """返回严格互斥的体素状态三维数组 (N, N, N) uint8（占用优先，杜绝同时空闲与占用）。"""
        states = np.full(self.free_hits.shape, VOXEL_UNKNOWN, dtype=np.uint8)
        occ_t = (
            (self.occ_target_hits >= 1.0)
            & (self.occ_target_hits >= self.occ_obs_hits)
            & (self.occ_target_hits >= 0.45 * self.free_hits)
        )
        occ_o = (
            (~occ_t)
            & (self.occ_obs_hits >= 1.0)
            & (self.occ_obs_hits >= 0.45 * self.free_hits)
        )
        free_m = (~occ_t) & (~occ_o) & (self.free_hits >= 1.0)
        states[free_m] = VOXEL_FREE
        states[occ_t] = VOXEL_OCC_TARGET
        states[occ_o] = VOXEL_OCC_OBSTACLE
        return states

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
        """向量化深度射线更新全部视锥内体素，返回本帧新消解的未知体素比例（voxel_coverage_gain）。"""
        prev_known = self.state_grid() != VOXEL_UNKNOWN
        H, W = depth_m.shape
        T_opt_task = np.linalg.inv(np.asarray(T_task_optical, dtype=np.float64))
        R = T_opt_task[:3, :3]
        t = T_opt_task[:3, 3]

        pts_t = self.voxel_centers_task()
        pts_c = pts_t @ R.T + t  # (M, 3)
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

        # 严格占用优先互斥划分（与 M2B-1 审计修正一致）
        is_occ = np.abs(zc_v - d_obs) <= self.occ_eps_m
        is_free = (~is_occ) & (zc_v < d_obs - self.free_eps_m)

        # 写入证据计数
        flat_free = self.free_hits.ravel()
        flat_occ_t = self.occ_target_hits.ravel()
        flat_occ_o = self.occ_obs_hits.ravel()

        if is_free.any():
            flat_free[idx_v[is_free]] += 1.0
        if is_occ.any():
            occ_idx = idx_v[is_occ]
            occ_u = u[is_occ]
            occ_v = v[is_occ]
            is_t = target_mask[occ_v, occ_u]
            is_o = (~is_t) & obstacle_mask[occ_v, occ_u]
            # 非目标亦非动态障碍的实测表面（如货架底板/顶板/侧壁/背板）同样记为环境占用
            is_env = (~is_t) & (~is_o)
            if is_t.any():
                flat_occ_t[occ_idx[is_t]] += 1.0
            if is_o.any():
                flat_occ_o[occ_idx[is_o]] += 1.0
            if is_env.any():
                flat_occ_o[occ_idx[is_env]] += 0.8

        now_known = self.state_grid() != VOXEL_UNKNOWN
        newly_resolved = int((now_known & (~prev_known)).sum())
        return float(newly_resolved) / float(self.total_voxels)

    def stamp_points(self, pts_task: np.ndarray, *, is_target: bool):
        """将已清洗的 3D 表面点直接补写入体素证据（保障薄壁/细瓶颈不被体素中心偏移漏记）。"""
        if len(pts_task) == 0:
            return
        ijk = np.floor((np.asarray(pts_task, dtype=np.float64) - self.origin_xyz[None, :]) / self.voxel_size_m).astype(np.int32)
        ok = ((ijk >= 0) & (ijk < self.grid_n)).all(axis=1)
        if not ok.any():
            return
        ijk = ijk[ok]
        grid = self.occ_target_hits if is_target else self.occ_obs_hits
        grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.maximum(grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]], 1.0)

    def query_points(self, points_task: np.ndarray, *, cached_states: np.ndarray | None = None) -> np.ndarray:
        """批量查询 task_frame 中 3D 点的严格互斥体素状态；超界点返回 VOXEL_UNKNOWN。"""
        pts = np.asarray(points_task, dtype=np.float64).reshape(-1, 3)
        states = cached_states if cached_states is not None else self.state_grid()
        out = np.full((len(pts),), VOXEL_UNKNOWN, dtype=np.uint8)
        if len(pts) == 0:
            return out
        ijk = np.floor((pts - self.origin_xyz[None, :]) / self.voxel_size_m).astype(np.int32)
        ok = ((ijk >= 0) & (ijk < self.grid_n)).all(axis=1)
        if ok.any():
            v = ijk[ok]
            out[ok] = states[v[:, 0], v[:, 1], v[:, 2]]
        return out

    def summary_stats(self, *, z_min_task: float | None = None, z_max_task: float | None = None) -> dict[str, float]:
        """统计有效操作高度区间内未知/空闲/目标占用/障碍占用比例。"""
        states = self.state_grid()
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
            mv_local_unknown_ratio=round(float((sub == VOXEL_UNKNOWN).sum()) / n, 4),
            mv_local_known_free_ratio=round(float((sub == VOXEL_FREE).sum()) / n, 4),
            mv_local_occ_target_ratio=round(float((sub == VOXEL_OCC_TARGET).sum()) / n, 4),
            mv_local_occ_obs_ratio=round(float((sub == VOXEL_OCC_OBSTACLE).sum()) / n, 4),
        )


class WorkspaceBEV25D:
    """工作区 2.5D BEV 轻量栅格（32×32，6 通道，供 M2D 与 Ch.4 策略使用）。"""

    def __init__(
        self,
        *,
        grid_size: int = 32,
        x_range: tuple[float, float] = (0.18, 1.38),
        y_range: tuple[float, float] = (-0.60, 0.60),
        floor_z_m: float = 0.50,
        clearance_z_m: float = 0.35,
    ):
        self.grid_size = int(grid_size)
        self.x_min, self.x_max = float(x_range[0]), float(x_range[1])
        self.y_min, self.y_max = float(y_range[0]), float(y_range[1])
        self.cell_x = (self.x_max - self.x_min) / self.grid_size
        self.cell_y = (self.y_max - self.y_min) / self.grid_size
        self.floor_z_m = float(floor_z_m)
        self.clearance_z_m = float(clearance_z_m)

        # 6 通道: [0] 静态货架占据, [1] 动态障碍归一化最大高度, [2] 目标占据密度,
        #         [3] 已知可见/空闲比例, [4] 未知比例, [5] RM4D 底盘可达性切片
        self.channels = np.zeros((6, self.grid_size, self.grid_size), dtype=np.float32)
        self.channels[4, :, :] = 1.0  # 初始全未知

        xs = self.x_min + (np.arange(self.grid_size, dtype=np.float64) + 0.5) * self.cell_x
        ys = self.y_min + (np.arange(self.grid_size, dtype=np.float64) + 0.5) * self.cell_y
        self.grid_x, self.grid_y = np.meshgrid(xs, ys, indexing='ij')

    def stamp_static_fixtures(self, static_fixture_shapes: list[dict], task_frame: TaskFrame):
        """将已知静态货架/桌板平面投影写入 ch0（仅已知静态结构，零动态真值）。"""
        self.channels[0].fill(0.0)
        for sh in static_fixture_shapes:
            lo = np.asarray(sh['local_min'], dtype=np.float64)
            hi = np.asarray(sh['local_max'], dtype=np.float64)
            corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]], dtype=np.float64)
            ct = task_frame.world_to_task_points(corners)
            x0, x1 = float(ct[:, 0].min()), float(ct[:, 0].max())
            y0, y1 = float(ct[:, 1].min()), float(ct[:, 1].max())
            mask = (self.grid_x >= x0) & (self.grid_x <= x1) & (self.grid_y >= y0) & (self.grid_y <= y1)
            self.channels[0, mask] = 1.0

    def update_from_points_and_grid(
        self,
        target_pts_task: np.ndarray,
        obs_pts_task: np.ndarray,
        local_grid: LocalOccupancyGrid3D | None,
        *,
        rm4d: ComfortRM4D | None = None,
        est_target_center_task: tuple[float, float, float] | None = None,
    ):
        # ch1: 动态障碍归一化最大高度
        self.channels[1].fill(0.0)
        if len(obs_pts_task) > 0:
            ix = np.floor((obs_pts_task[:, 0] - self.x_min) / self.cell_x).astype(np.int32)
            iy = np.floor((obs_pts_task[:, 1] - self.y_min) / self.cell_y).astype(np.int32)
            ok = (ix >= 0) & (ix < self.grid_size) & (iy >= 0) & (iy < self.grid_size)
            if ok.any():
                h_norm = np.clip((obs_pts_task[ok, 2] - self.floor_z_m) / max(0.10, self.clearance_z_m), 0.0, 1.0)
                np.maximum.at(self.channels[1], (ix[ok], iy[ok]), h_norm.astype(np.float32))

        # ch2: 目标占据密度
        self.channels[2].fill(0.0)
        if len(target_pts_task) > 0:
            ix = np.floor((target_pts_task[:, 0] - self.x_min) / self.cell_x).astype(np.int32)
            iy = np.floor((target_pts_task[:, 1] - self.y_min) / self.cell_y).astype(np.int32)
            ok = (ix >= 0) & (ix < self.grid_size) & (iy >= 0) & (iy < self.grid_size)
            if ok.any():
                cnt = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
                np.add.at(cnt, (ix[ok], iy[ok]), 1.0)
                self.channels[2] = np.clip(cnt / 25.0, 0.0, 1.0)

        # ch3/ch4: 从局部 3D 栅格投射工作区可见空闲/未知比例
        if local_grid is not None:
            st = local_grid.state_grid()
            zs = local_grid.origin_xyz[2] + (np.arange(local_grid.grid_n) + 0.5) * local_grid.voxel_size_m
            z_ok = (zs >= self.floor_z_m + 0.01) & (zs <= self.floor_z_m + self.clearance_z_m - 0.01)
            sub = st[:, :, z_ok] if z_ok.any() else st
            free_col = (sub == VOXEL_FREE).mean(axis=2)
            unk_col = (sub == VOXEL_UNKNOWN).mean(axis=2)
            xs_l = local_grid.origin_xyz[0] + (np.arange(local_grid.grid_n) + 0.5) * local_grid.voxel_size_m
            ys_l = local_grid.origin_xyz[1] + (np.arange(local_grid.grid_n) + 0.5) * local_grid.voxel_size_m
            ix = np.floor((xs_l - self.x_min) / self.cell_x).astype(np.int32)
            iy = np.floor((ys_l - self.y_min) / self.cell_y).astype(np.int32)
            vx = (ix >= 0) & (ix < self.grid_size)
            vy = (iy >= 0) & (iy < self.grid_size)
            if vx.any() and vy.any():
                ii, jj = np.meshgrid(ix[vx], iy[vy], indexing='ij')
                np.maximum.at(self.channels[3], (ii.ravel(), jj.ravel()), free_col[np.ix_(vx, vy)].ravel().astype(np.float32))
                np.minimum.at(self.channels[4], (ii.ravel(), jj.ravel()), unk_col[np.ix_(vx, vy)].ravel().astype(np.float32))

        # ch5: Comfort RM4D 舒适底盘站位先验（按代表性 60° 半水平接近查询）
        if rm4d is not None and est_target_center_task is not None:
            app_60 = np.array([math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))], dtype=np.float64)
            scores = rm4d.query_base_scores(
                np.asarray(est_target_center_task, dtype=np.float64),
                app_60,
                self.grid_x,
                self.grid_y,
                base_yaw=0.0,
                mode='comfort',
            )
            self.channels[5] = np.clip(scores.astype(np.float32), 0.0, 1.0)


@dataclass
class MultiViewUpdateSummary:
    """单次观测融合到多视角地图后的在线可观测摘要。"""
    num_views: int
    num_target_views: int
    latest_target_found: bool
    target_ever_found: bool
    can_grasp_now: bool
    latest_target_confidence: float
    voxel_coverage_gain: float
    mv_features: dict[str, float]
    update_ms: float
    latest_target_mask_pixels: int = 0
    latest_target_raw_pixels: int | None = None


class MultiViewSceneFusion:
    """M2C 静止底盘（及 M2D 移动底盘复用）多视角 3D 点云 + 双轨地图融合引擎。"""

    def __init__(
        self,
        *,
        pose_provider: BasePoseProvider,
        static_fixture_shapes: list[dict],
        rm4d: ComfortRM4D | None = None,
        floor_z_m: float = 0.50,
        shelf_clearance_m: float = 0.35,
        shelf_front_edge_x: float = 0.90,
        local_extent_m: float = 0.50,
        local_voxel_m: float = 0.010,
        roi_min_task: tuple[float, float, float] = (0.86, -0.50, 0.49),
        roi_max_task: tuple[float, float, float] = (1.38, 0.50, 0.90),
    ):
        self.pose_provider = pose_provider
        self.task_frame: TaskFrame = pose_provider.task_frame
        self.static_fixture_shapes = list(static_fixture_shapes)
        self.rm4d = rm4d
        self.floor_z_m = float(floor_z_m)
        self.shelf_clearance_m = float(shelf_clearance_m)
        self.shelf_front_edge_x = float(shelf_front_edge_x)
        self.local_extent_m = float(local_extent_m)
        self.local_voxel_m = float(local_voxel_m)
        self.roi_min_task = tuple(float(v) for v in roi_min_task)
        self.roi_max_task = tuple(float(v) for v in roi_max_task)

        self.bev = WorkspaceBEV25D(
            floor_z_m=self.floor_z_m,
            clearance_z_m=self.shelf_clearance_m,
        )
        self.bev.stamp_static_fixtures(self.static_fixture_shapes, self.task_frame)

        self.local_grid: LocalOccupancyGrid3D | None = None
        self.fused_target_points_task: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.fused_obstacle_points_task: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.view_camera_positions_task: list[np.ndarray] = []
        self.view_target_camera_positions_task: list[np.ndarray] = []
        self.view_target_centroids_task: list[np.ndarray] = []
        self.view_target_confidences: list[float] = []
        self.view_frames_history: list[dict] = []  # 供局部栅格延迟锚定时重放已采视角
        self.num_views: int = 0
        self.num_target_views: int = 0
        self.last_voxel_coverage_gain: float = 0.0
        self.last_target_mask_touches_border: bool = False
        self.total_target_mask_pixels: int = 0
        self.total_target_valid_depth_pixels: int = 0

    @property
    def target_ever_found(self) -> bool:
        return self.num_target_views > 0 and len(self.fused_target_points_task) >= 25

    @property
    def mean_target_confidence(self) -> float:
        return float(np.mean(self.view_target_confidences)) if self.view_target_confidences else 0.0

    def target_center_dispersion_mm(self) -> float:
        if len(self.view_target_centroids_task) < 2:
            return 0.0
        arr = np.stack(self.view_target_centroids_task, axis=0)
        mu = arr.mean(axis=0)
        dists = np.linalg.norm(arr - mu[None, :], axis=1)
        return float(np.max(dists) * 1000.0)

    def clear_fine_local_map(self):
        """[预留后期可选消融] 仅清空局部精细 3D 地图与精细点云，保留工作区粗 BEV 历史。"""
        self.local_grid = None
        self.fused_target_points_task = np.empty((0, 3), dtype=np.float64)
        self.fused_obstacle_points_task = np.empty((0, 3), dtype=np.float64)
        self.view_target_camera_positions_task.clear()
        self.view_target_centroids_task.clear()
        self.view_target_confidences.clear()
        self.view_frames_history.clear()
        self.num_target_views = 0

    def update(self, frame, seg_result: SegmentationResult) -> MultiViewUpdateSummary:
        """融合一帧新腕部 RGB-D 观测与 2D 分割结果到 task_frame 多视角地图。"""
        t0 = time.perf_counter()
        self.num_views += 1

        T_task_opt = self.pose_provider.camera_pose_in_task(frame.T_world_optical)
        cam_pos_task = T_task_opt[:3, 3].copy()
        self.view_camera_positions_task.append(cam_pos_task)

        depth_f64 = np.asarray(frame.depth_m, dtype=np.float64)
        valid_d = (
            np.asarray(frame.valid_depth, dtype=bool)
            & np.isfinite(depth_f64)
            & (depth_f64 > 0.05)
            & (depth_f64 < 2.2)
        )
        t_mask = np.asarray(seg_result.target_mask, dtype=bool) if seg_result.target_found else np.zeros_like(valid_d, dtype=bool)
        o_mask = np.asarray(seg_result.obstacle_mask, dtype=bool)

        t_pts_opt = backproject(frame.depth_m, frame.K, t_mask & valid_d) if seg_result.target_found else np.empty((0, 3))
        o_pts_opt = backproject(frame.depth_m, frame.K, o_mask & valid_d)
        t_pts_t = transform_points(t_pts_opt, T_task_opt) if len(t_pts_opt) else np.empty((0, 3))
        o_pts_t = transform_points(o_pts_opt, T_task_opt) if len(o_pts_opt) else np.empty((0, 3))

        cleaned_t = _clean_workspace_points(
            t_pts_t, table_height_m=self.floor_z_m,
            roi_min=self.roi_min_task, roi_max=self.roi_max_task, max_points=3000,
        )
        cleaned_o = _clean_workspace_points(
            o_pts_t, table_height_m=self.floor_z_m, z_min_offset_m=0.012,
            roi_min=self.roi_min_task, roi_max=self.roi_max_task, max_points=4000,
        )

        # 始终融合障碍物点云（即使当前视角目标未检出，依然更新对遮挡物与空闲空间的认知！）
        if len(cleaned_o) > 0:
            merged_o = np.vstack([self.fused_obstacle_points_task, cleaned_o]) if len(self.fused_obstacle_points_task) else cleaned_o
            self.fused_obstacle_points_task = _voxel_downsample(merged_o, voxel_size_m=0.005, max_points=8000)

        if seg_result.target_found and len(cleaned_t) >= 15:
            self.num_target_views += 1
            self.view_target_camera_positions_task.append(cam_pos_task.copy())
            self.view_target_centroids_task.append(np.median(cleaned_t, axis=0))
            self.view_target_confidences.append(float(seg_result.target_confidence))
            self.total_target_mask_pixels += int(t_mask.sum())
            self.total_target_valid_depth_pixels += int((t_mask & valid_d).sum())
            touches = bool(t_mask[0, :].any() or t_mask[-1, :].any() or t_mask[:, 0].any() or t_mask[:, -1].any())
            self.last_target_mask_touches_border = touches
            merged_t = np.vstack([self.fused_target_points_task, cleaned_t]) if len(self.fused_target_points_task) else cleaned_t
            self.fused_target_points_task = _voxel_downsample(merged_t, voxel_size_m=0.004, max_points=6000)

        frame_rec = dict(
            depth_m=np.asarray(frame.depth_m, dtype=np.float32),
            valid_depth=valid_d.copy(),
            K=np.asarray(frame.K, dtype=np.float64).copy(),
            T_task_optical=T_task_opt.copy(),
            target_mask=t_mask.copy(),
            obstacle_mask=o_mask.copy(),
            cleaned_t=cleaned_t.copy(),
            cleaned_o=cleaned_o.copy(),
        )
        self.view_frames_history.append(frame_rec)

        # 局部 3D 栅格锚定与更新：首次发现目标时自动锚定并回放全部先前视角（含先前 target_found=False 的自由空间射线！）
        gain = 0.0
        if self.local_grid is None and len(self.fused_target_points_task) >= 15:
            med_xy = np.median(self.fused_target_points_task[:, :2], axis=0)
            anchor = (float(med_xy[0]), float(med_xy[1]), float(self.floor_z_m + 0.18))
            self.local_grid = LocalOccupancyGrid3D(
                anchor,
                extent_m=self.local_extent_m,
                voxel_size_m=self.local_voxel_m,
            )
            for rec in self.view_frames_history:
                gain = self.local_grid.update_from_frame(
                    rec['depth_m'], rec['valid_depth'], rec['K'], rec['T_task_optical'],
                    rec['target_mask'], rec['obstacle_mask'],
                )
                self.local_grid.stamp_points(rec['cleaned_t'], is_target=True)
                self.local_grid.stamp_points(rec['cleaned_o'], is_target=False)
        elif self.local_grid is not None:
            gain = self.local_grid.update_from_frame(
                frame_rec['depth_m'], frame_rec['valid_depth'], frame_rec['K'], frame_rec['T_task_optical'],
                frame_rec['target_mask'], frame_rec['obstacle_mask'],
            )
            self.local_grid.stamp_points(cleaned_t, is_target=True)
            self.local_grid.stamp_points(cleaned_o, is_target=False)

        self.last_voxel_coverage_gain = float(gain)

        est_anchor_center = (
            tuple(float(v) for v in np.median(self.fused_target_points_task, axis=0))
            if len(self.fused_target_points_task) >= 15 else None
        )
        self.bev.update_from_points_and_grid(
            self.fused_target_points_task,
            self.fused_obstacle_points_task,
            self.local_grid,
            rm4d=self.rm4d,
            est_target_center_task=est_anchor_center,
        )

        mv_feats = self.observable_multiview_features()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        seg_meta = seg_result.segmentation_metadata or {}
        raw_px = seg_meta.get('raw_target_pixels')
        return MultiViewUpdateSummary(
            num_views=self.num_views,
            num_target_views=self.num_target_views,
            latest_target_found=bool(seg_result.target_found),
            target_ever_found=self.target_ever_found,
            can_grasp_now=self.target_ever_found,
            latest_target_confidence=float(seg_result.target_confidence),
            voxel_coverage_gain=round(gain, 4),
            mv_features=mv_feats,
            update_ms=round(dt_ms, 2),
            latest_target_mask_pixels=int(t_mask.sum()),
            latest_target_raw_pixels=int(raw_px) if raw_px is not None else None,
        )

    def observable_multiview_features(self) -> dict[str, float]:
        """返回严格在线可观测的多视角融合与局部 3D 栅格质量特征（全部在白名单内）。"""
        if self.local_grid is not None:
            g_stats = self.local_grid.summary_stats(
                z_min_task=self.floor_z_m + 0.005,
                z_max_task=self.floor_z_m + self.shelf_clearance_m - 0.005,
            )
        else:
            g_stats = dict(
                mv_local_unknown_ratio=1.0,
                mv_local_known_free_ratio=0.0,
                mv_local_occ_target_ratio=0.0,
                mv_local_occ_obs_ratio=0.0,
            )
        return dict(
            mv_num_views=int(self.num_views),
            mv_num_target_views=int(self.num_target_views),
            mv_target_center_dispersion_mm=round(self.target_center_dispersion_mm(), 2),
            mv_local_unknown_ratio=g_stats['mv_local_unknown_ratio'],
            mv_local_known_free_ratio=g_stats['mv_local_known_free_ratio'],
            mv_local_occ_obs_ratio=g_stats['mv_local_occ_obs_ratio'],
            mv_voxel_coverage_gain=round(self.last_voxel_coverage_gain, 4),
        )

    def build_online_validator(self) -> tuple[UsdCollisionValidator, list[dict], np.ndarray]:
        """基于多视角融合障碍点云（含 3D 自由空间雕刻）与已知静态货架构造零真值在线碰撞校验器。"""
        obs_pts_task = self.fused_obstacle_points_task
        if self.num_views >= 2 and self.local_grid is not None and len(obs_pts_task) > 0:
            st_now = self.local_grid.state_grid()
            vox_st = self.local_grid.query_points(obs_pts_task, cached_states=st_now)
            obs_pts_task = obs_pts_task[vox_st != VOXEL_FREE]
        obs_pts_w = self.task_frame.task_to_world_points(obs_pts_task)
        obs_pad = 0.0035 if self.num_views >= 2 else 0.006
        obs_shapes = cluster_observed_obstacles(obs_pts_w, table_height_m=self.floor_z_m, padding_xy_m=obs_pad)
        online_validator = UsdCollisionValidator.from_observed_scene(self.static_fixture_shapes, obs_shapes)
        return online_validator, obs_shapes, obs_pts_w


def _palm_and_corridor_from_3d_grid(
    grasp: GraspPose6D,
    est: SingleViewGeometryEstimate,
    target_pts_task: np.ndarray,
    local_grid: LocalOccupancyGrid3D,
    cached_states: np.ndarray,
    *,
    flip_180: bool = False,
    palm_min_gap_m: float = 0.001,
) -> tuple[bool, dict]:
    """基于多视角融合后的 3D 三态占据栅格校验掌部防推挤、接近走廊与双侧接触可见性（严格按 flip_180 对齐）。"""
    R_eef = grasp.rotation_matrix(flip_180=flip_180)
    eef_pos = grasp.eef_position_w()
    app = R_eef[:, 2]
    closing = R_eef[:, 1]

    # 1) 确定性掌部 OBB vs 融合估计目标 OBB 间隙
    T_est = est.world_pose_matrix()
    palm_box = (eef_pos + R_eef @ LINK6_COLLIDER_CENTER, R_eef, LINK6_COLLIDER_HALF)
    obj_box = (T_est[:3, 3], T_est[:3, :3], 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64))
    palm_gap_m = _fast_box_separation(palm_box, obj_box)

    # 2) 确定性掌部 OBB vs 融合实测目标点云侵入计数
    palm_obs_hits = 0
    if len(target_pts_task) > 0:
        rel = (target_pts_task - eef_pos[None, :]) @ R_eef
        in_p = (
            (rel[:, 0] >= LINK6_COLLIDER_LOCAL_MIN[0] - 0.001) & (rel[:, 0] <= LINK6_COLLIDER_LOCAL_MAX[0] + 0.001)
            & (rel[:, 1] >= LINK6_COLLIDER_LOCAL_MIN[1] - 0.001) & (rel[:, 1] <= LINK6_COLLIDER_LOCAL_MAX[1] + 0.001)
            & (rel[:, 2] >= LINK6_COLLIDER_LOCAL_MIN[2] - 0.001) & (rel[:, 2] <= LINK6_COLLIDER_LOCAL_MAX[2] + 0.001)
        )
        palm_obs_hits = int(in_p.sum())

    # 3) 掌部 27 采样点查询多视角 3D 栅格状态
    palm_pts = eef_pos[None, :] + _PALM_SAMPLE_GRID_LOCAL @ R_eef.T
    p_st = local_grid.query_points(palm_pts, cached_states=cached_states)
    n_p = max(1, len(p_st))
    p_free = float((p_st == VOXEL_FREE).sum()) / n_p
    p_occ_t = float((p_st == VOXEL_OCC_TARGET).sum()) / n_p
    p_occ_o = float((p_st == VOXEL_OCC_OBSTACLE).sum()) / n_p
    p_unk = float((p_st == VOXEL_UNKNOWN).sum()) / n_p

    # 4) 预抓取 -> 抓取接近走廊 3D 采样点（考虑自适应预开口宽度）查询多视角 3D 栅格状态
    pre_open_half = 0.5 * grasp.resolved_pregrasp_opening_m() + 0.014
    gc = np.asarray(grasp.grasp_center_w, dtype=np.float64)
    corridor_pts = []
    for s in np.linspace(0.025, float(grasp.pregrasp_backoff_m) + 0.02, 5):
        base_pt = gc - app * s
        for sy in (-pre_open_half, 0.0, pre_open_half):
            for sx in (-0.014, 0.014):
                corridor_pts.append(base_pt + closing * sy + R_eef[:, 0] * sx)
    c_st = local_grid.query_points(np.asarray(corridor_pts, dtype=np.float64), cached_states=cached_states)
    n_c = max(1, len(c_st))
    c_free = float((c_st == VOXEL_FREE).sum()) / n_c
    c_occ_o = float((c_st == VOXEL_OCC_OBSTACLE).sum()) / n_c
    c_unk = float((c_st == VOXEL_UNKNOWN).sum()) / n_c

    # 5) 双侧指面接触区可见性：查询抓取中心左右两侧半宽表面附近体素是否被确认为已知目标占用
    half_w = 0.5 * float(grasp.grasp_width_m)
    left_pts = np.array([
        gc + closing * (half_w + d_off) + app * dz
        for d_off in (-0.008, 0.0, 0.008)
        for dz in (-0.010, 0.0, 0.010)
    ], dtype=np.float64)
    right_pts = np.array([
        gc - closing * (half_w + d_off) + app * dz
        for d_off in (-0.008, 0.0, 0.008)
        for dz in (-0.010, 0.0, 0.010)
    ], dtype=np.float64)
    l_st = local_grid.query_points(left_pts, cached_states=cached_states)
    r_st = local_grid.query_points(right_pts, cached_states=cached_states)
    # 接触侧只要命中目标表面或邻接体素确认为已知空闲（非盲区/非障碍遮挡）即计入可见度
    l_vis = float(((l_st == VOXEL_OCC_TARGET) | (l_st == VOXEL_FREE)).mean())
    r_vis = float(((r_st == VOXEL_OCC_TARGET) | (r_st == VOXEL_FREE)).mean())

    palm_ok = bool(palm_gap_m >= palm_min_gap_m and palm_obs_hits <= 3 and p_occ_o <= 0.15)
    feats = dict(
        palm_vs_est_target_gap_m=round(float(palm_gap_m), 4),
        palm_obs_target_hits=int(palm_obs_hits),
        palm_known_free_ratio=round(p_free, 3),
        palm_known_occupied_target_ratio=round(p_occ_t, 3),
        palm_known_occupied_obs_ratio=round(p_occ_o, 3),
        palm_unknown_ratio=round(p_unk, 3),
        corridor_known_free_ratio=round(c_free, 3),
        corridor_known_occupied_obs_ratio=round(c_occ_o, 3),
        corridor_unknown_ratio=round(c_unk, 3),
        contact_left_vis=round(l_vis, 3),
        contact_right_vis=round(r_vis, 3),
        contact_bilateral_vis=round(min(l_vis, r_vis), 3),
    )
    return palm_ok, feats


def generate_and_plan_multiview_candidates(
    fusion: MultiViewSceneFusion,
    *,
    q_plan_start: np.ndarray,
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    target_class: str,
    retract_mode: str = 'shelf_extract',
    k_plan_budget: int = 16,
    palm_min_gap_m: float = 0.001,
    extra_unbudgeted_plan_sample: int = 0,
) -> ObservedCandidatePipelineResult:
    """M2C 端到端多视角融合几何拟合 -> 局部 3D 栅格评估 -> 零真值在线规划管线。

    说明：
    - 若目标尚未在任何视角中被检出（fusion.target_ever_found=False），安全返回空候选并标注
      `target_not_found`（仅禁止当前抓取，绝不强制终止多步任务）；
    - 所有输出候选特征均严格落在 OBSERVABLE_CANDIDATE_FEATURE_WHITELIST 内，且目标/抓取位姿
      仅以机器人底盘相对坐标表达，不暴露世界绝对坐标。
    """
    t0 = time.perf_counter()
    shape_family_hint = target_class_to_shape_family(target_class)
    base_pose_task: BasePose2D = fusion.pose_provider.get_base_pose_task()
    base_pose_w = fusion.pose_provider.get_base_pose_world()
    mv_feats = fusion.observable_multiview_features()

    t_obs0 = time.perf_counter()
    online_validator, obs_shapes, obs_pts_w = fusion.build_online_validator()
    t_obs_ms = (time.perf_counter() - t_obs0) * 1000.0

    if not fusion.target_ever_found or fusion.local_grid is None:
        est_nf = SingleViewGeometryEstimate(
            valid=False,
            failure_reason='target_not_found',
            est_shape=shape_family_hint or 'unknown',
            mask_pixels=fusion.total_target_mask_pixels,
            valid_depth_pixels=fusion.total_target_valid_depth_pixels,
            valid_depth_ratio=0.0,
            valid_points=int(len(fusion.fused_target_points_task)),
            geometry_uncertain=True,
        )
        return ObservedCandidatePipelineResult(
            estimate=est_nf,
            observed_obstacle_shapes=obs_shapes,
            observed_target_points=fusion.fused_target_points_task.copy(),
            observed_obstacle_points=fusion.fused_obstacle_points_task.copy(),
            candidates=[],
            selected=None,
            timings_ms=dict(
                backproject_ms=0.0,
                geometry_fit_ms=0.0,
                obstacle_cluster_ms=round(t_obs_ms, 2),
                coarse_refine_vis_ms=0.0,
                online_planning_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
        )

    # 1) 在多视角融合后的目标点云上执行几何拟合（优先采用实际检出目标视角的平均相机位置作为参考射线方向）
    t_fit0 = time.perf_counter()
    cam_list = fusion.view_target_camera_positions_task or fusion.view_camera_positions_task
    mean_cam_t = np.mean(np.stack(cam_list, axis=0), axis=0)
    t_pts_w = fusion.task_frame.task_to_world_points(fusion.fused_target_points_task)
    cam_pos_w = fusion.task_frame.task_to_world_points(mean_cam_t[None, :])[0]
    est = fit_single_view_geometry(
        t_pts_w,
        cam_pos_w,
        target_mask=None,
        valid_depth_mask=None,
        table_height_m=fusion.floor_z_m,
        shape_family_hint=shape_family_hint,
    )
    est.mask_pixels = fusion.total_target_mask_pixels
    est.valid_depth_pixels = fusion.total_target_valid_depth_pixels
    est.valid_depth_ratio = round(
        float(fusion.total_target_valid_depth_pixels) / max(1, fusion.total_target_mask_pixels), 3,
    )
    est.mask_touches_border = bool(fusion.last_target_mask_touches_border)
    t_fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    if not est.valid or est.est_center_w is None or est.est_size_xyz is None:
        return ObservedCandidatePipelineResult(
            estimate=est,
            observed_obstacle_shapes=obs_shapes,
            observed_target_points=t_pts_w,
            observed_obstacle_points=obs_pts_w,
            candidates=[],
            selected=None,
            timings_ms=dict(
                backproject_ms=0.0,
                geometry_fit_ms=round(t_fit_ms, 2),
                obstacle_cluster_ms=round(t_obs_ms, 2),
                coarse_refine_vis_ms=0.0,
                online_planning_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
        )

    # 2) 连续 6-DoF 候选生成 + 多视角 3D 栅格掌部/走廊/双侧接触评估
    t_cand0 = time.perf_counter()
    cached_states = fusion.local_grid.state_grid()
    est_h = float(est.est_size_xyz[2])
    top_z = fusion.floor_z_m + est_h
    z_upper = float(np.clip(top_z - 0.028, fusion.floor_z_m + 0.048, top_z - 0.014))
    z_mid = float(np.clip(fusion.floor_z_m + 0.58 * est_h, fusion.floor_z_m + 0.048, top_z - 0.016))
    z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
    if est_h >= 0.130:
        z_body = float(np.clip(fusion.floor_z_m + 0.40 * est_h, fusion.floor_z_m + 0.048, z_mid - 0.012))
        if all(abs(z_body - zl) >= 0.012 for zl in z_levels):
            z_levels.append(z_body)

    coarse_pitches = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
    if retract_mode == 'shelf_extract':
        # 已知静态货架顶板约束下（零真值先验）：优先在 45°–90° 密采样并分配候选预算，避免把 K=16 浪费在必撞顶板的 0°–30° 顶抓上
        coarse_pitches = (45.0, 55.0, 65.0, 75.0, 82.5, 90.0)
    if est.est_shape == 'cylinder':
        coarse_azimuths = (-40.0, -25.0, -12.0, 0.0, 12.0, 25.0, 40.0)
    else:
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
                az_set.add(round(float(np.clip(a + da, -55.0, 55.0)), 1))
        coarse_azimuths = tuple(sorted(az_set))

    bx_arr = np.array([[float(base_pose_w[0])]], dtype=np.float64)
    by_arr = np.array([[float(base_pose_w[1])]], dtype=np.float64)
    byaw = float(base_pose_w[2])
    est_center_task = tuple(float(v) for v in fusion.task_frame.world_to_task_points(np.asarray([est.est_center_w]))[0])
    seg_conf_mean = fusion.mean_target_confidence

    def _evaluate_raw(pitch_deg: float, az_deg: float, gz_m: float):
        built = _make_grasp_from_angles(
            est, pitch_deg, az_deg, gz_m,
            retract_mode=retract_mode,
            shelf_front_edge_x=fusion.shelf_front_edge_x,
            table_height_m=fusion.floor_z_m,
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

        # 双翻转分支 3D 栅格掌部/走廊校验（严格遵守 flip_180 D435 支架非对称修正）
        pv_by_flip = {}
        palm_ok_by_flip = {}
        for fl in (False, True):
            ok_fl, pv_fl = _palm_and_corridor_from_3d_grid(
                grasp, est, fusion.fused_target_points_task, fusion.local_grid, cached_states,
                flip_180=fl, palm_min_gap_m=palm_min_gap_m,
            )
            palm_ok_by_flip[fl] = ok_fl
            pv_by_flip[fl] = pv_fl
        allowed_flips = tuple(fl for fl in (False, True) if palm_ok_by_flip[fl])
        palm_ok = bool(len(allowed_flips) > 0)
        best_fl = max(
            allowed_flips if palm_ok else (False, True),
            key=lambda fl: pv_by_flip[fl]['palm_vs_est_target_gap_m'],
        )
        pv = pv_by_flip[best_fl]

        grasp_center_task = tuple(
            float(v) for v in fusion.task_frame.world_to_task_points(np.asarray([grasp.grasp_center_w]))[0]
        )
        rel_feats = compute_robot_relative_features(
            base_pose_task, est_center_task, est.est_size_xyz, grasp_center_task,
        )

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
            obs_valid_points=est.valid_points,
            obs_visible_face_count=est.visible_face_count,
            obs_arc_span_deg=est.arc_span_deg,
            obs_fit_residual_mm=est.fit_residual_mm,
            obs_inlier_ratio=est.inlier_ratio,
            obs_bottom_visible_ratio=est.bottom_visible_ratio,
            obs_geometry_uncertain=bool(est.geometry_uncertain),
            obs_center_uncertainty_m=est.center_uncertainty_m,
            obs_width_uncertainty_m=est.width_uncertainty_m,
            seg_target_confidence=round(seg_conf_mean, 4),
            **mv_feats,
            **rel_feats,
        )
        # 已知静态货架顶板高度预筛（仅使用已知静态货架净空，零动态真值）：预抓取退后点腕部顶高逼近顶板时提前降权
        ceiling_pen = 0.0
        ceil_headroom = 0.50
        if retract_mode == 'shelf_extract':
            ceil_z = fusion.floor_z_m + fusion.shelf_clearance_m
            pre_eef_z = float(grasp.eef_position_w()[2] - grasp.approach_dir_w[2] * grasp.pregrasp_backoff_m)
            ceil_headroom = ceil_z - (pre_eef_z + 0.065)  # 预留 link6+D435 支架半高约 65 mm
            if ceil_headroom < 0.0:
                ceiling_pen = 2.5 + 25.0 * abs(ceil_headroom)
            elif ceil_headroom < 0.04:
                ceiling_pen = 15.0 * (0.04 - ceil_headroom)

        feats['ceiling_headroom_m'] = round(float(ceil_headroom), 4)
        feats['pre_plan_both_flips_clear'] = bool(len(allowed_flips) == 2)

        fast_score = (
            2.2 * rm_score
            + 1.0 * pv['corridor_known_free_ratio']
            + 0.6 * pv['palm_known_free_ratio']
            + 0.7 * pv['contact_bilateral_vis']
            - 1.5 * pv['corridor_known_occupied_obs_ratio']
            - 1.0 * pv['palm_known_occupied_obs_ratio']
            - 0.40 * pv['corridor_unknown_ratio']
            - 0.25 * pv['palm_unknown_ratio']
            + 12.0 * min(pv['palm_vs_est_target_gap_m'], 0.025)
            - ceiling_pen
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

    refined_items.sort(key=lambda x: -x['fast_score'])
    dedup_items = []
    for item in refined_items:
        if all(
            abs(item['pitch_deg'] - p['pitch_deg']) > 6.0
            or abs(item['azimuth_deg'] - p['azimuth_deg']) > 7.5
            or abs(item['grasp'].grasp_center_w[2] - p['grasp'].grasp_center_w[2]) > 0.012
            for p in dedup_items
        ):
            dedup_items.append(item)
    to_plan = dedup_items[:k_plan_budget]
    unbudgeted_pool = dedup_items[k_plan_budget:]
    t_cand_ms = (time.perf_counter() - t_cand0) * 1000.0

    # 3) 严格零真值在线规划（静态一体化货架 + 多视角融合障碍物聚类 + 估计目标 HeldObjectSpec）
    t_plan0 = time.perf_counter()
    est_spec = est.to_estimated_spec('estimated_target')
    est_world_T = est.world_pose_matrix()

    def _plan_single_item(item: dict, pre_rank_1based: int, cand_id: str, *, in_budget: bool) -> EvaluatedCandidate:
        grasp = item['grasp']
        # 在调用 planner.plan(...) 之前冻结不可变的规划前特征快照（绝不经规划后 flipped_180 覆写）
        pre_plan_feats = dict(item['feats'])
        pre_plan_feats['fast_score'] = round(float(item['fast_score']), 4)
        pre_plan_feats['pre_plan_rank'] = int(pre_rank_1based)

        plan = planner.plan(
            q_plan_start, grasp, base_pose_w,
            validator=online_validator,
            scene_body_poses={},
            target_prim_prefix='',
            target_object_spec=est_spec,
            target_world_pose=est_world_T,
            early_exit=True,
            allowed_flips=item['allowed_flips'],
        )
        feats = dict(pre_plan_feats)
        if plan.q_grasp is not None:
            actual_flip = bool(plan.flipped_180)
            feats.update(item['pv_by_flip'][actual_flip])
            feats['palm_clear_deterministic'] = bool(item['palm_ok_by_flip'][actual_flip])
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
                - 1.8 * feats['corridor_known_occupied_obs_ratio']
            )
        else:
            online_score = -100.0 + float(item['fast_score'])

        return EvaluatedCandidate(
            candidate_id=cand_id,
            grasp=grasp,
            pitch_deg=float(item['pitch_deg']),
            azimuth_deg=float(item['azimuth_deg']),
            roll_deg=float(item['roll_deg']),
            features=feats,
            pre_plan_features=pre_plan_feats,
            in_online_plan_budget=in_budget,
            l1_ok=True,
            l1_reason='ok',
            plan=plan,
            fast_score=round(float(item['fast_score']), 4),
            pre_plan_rank=int(pre_rank_1based),
            online_score=round(float(online_score), 4),
        )

    evaluated: list[EvaluatedCandidate] = [
        _plan_single_item(item, idx + 1, f'cand_{idx:02d}', in_budget=True)
        for idx, item in enumerate(to_plan)
    ]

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

    # 可选：对未进入在线 Top-K 预算的候补池做均匀抽样规划（仅存入 unbudgeted_planned_candidates 供 Ch.3 离线分析，绝不影响在线排序或执行）
    unbudgeted_evaluated: list[EvaluatedCandidate] = []
    if int(extra_unbudgeted_plan_sample) > 0 and unbudgeted_pool:
        n_extra = min(int(extra_unbudgeted_plan_sample), len(unbudgeted_pool))
        sample_idx = np.linspace(0, len(unbudgeted_pool) - 1, n_extra, dtype=int)
        for j, u_i in enumerate(sample_idx):
            pre_rk = k_plan_budget + int(u_i) + 1
            unbudgeted_evaluated.append(
                _plan_single_item(unbudgeted_pool[int(u_i)], pre_rk, f'unb_{j:02d}_r{pre_rk:02d}', in_budget=False)
            )

    return ObservedCandidatePipelineResult(
        estimate=est,
        observed_obstacle_shapes=obs_shapes,
        observed_target_points=t_pts_w,
        observed_obstacle_points=obs_pts_w,
        candidates=evaluated,
        selected=selected,
        timings_ms=dict(
            backproject_ms=0.0,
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
        unbudgeted_planned_candidates=unbudgeted_evaluated,
    )
