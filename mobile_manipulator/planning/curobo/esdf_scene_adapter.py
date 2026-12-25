"""15B 规划场景适配器：将统一 ESDF（B1 cuRobo Mapper / B2 nvblox_torch）与静态 Cuboid 同步接入 xArm6 cuRobo V2 规划器。

核心安全与验证保证：
1. 混合碰撞层：在同一个 xArm6 cuRobo V2 `MotionPlanner` 实例中同时启用 `Cuboid`（已知货架/静态框体）
   与 `VoxelGrid`（三维 ESDF），既可切换 B1/B2 ESDF 后端，也可只加载 Cuboid 基线进行同构对比；
2. 完整缓存签名防陈旧：签名同时包含 `base_pose_w`、所有 Cuboid 的尺寸/平移/规范化四元数旋转、
   以及 `UniformESDFGrid.map_version_hash()` 与未知区域策略，彻底杜绝原地旋转或地图内容变更漏更新；
3. 站位变更刚体同步：底盘移动到任意 `base_pose_w = (bx, by, byaw)` 时，对静态 Cuboid 与世界系 ESDF
   同步施加 `T_base_world`，不重采样体素也不重锚定旧视角；
4. 直接查询规划器活体碰撞核：暴露 `query_xarm6_collision(q_batch)`，直接用 `MotionPlanner.compute_kinematics`
   + `MotionPlanner.scene_collision_checker.get_sphere_distance` 查询真实 xArm6 机械臂碰撞球在当前
   更新后地图上的穿透深度与碰撞判定，拒绝用可视化代替规划端验证。
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz, _se2_world_to_base
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, exact_aabb_sdf
from mobile_manipulator.planning.curobo.grasp_planner import (
    _canonicalize_quat_wxyz,
    compute_cuboid_scene_signature,
)
from mobile_manipulator.planning.curobo.xarm6_model import (
    assert_project_local_curobo,
    build_curobo_robot_config_dict,
    compute_parallel_finger_spheres_in_link6,
    get_joint_limits_rad,
)
from mobile_manipulator.scene.collision_geometry import world_box


def _resolve_esdf_grid_for_base_pose(
    esdf_grid: UniformESDFGrid,
    base_pose_w: tuple[float, float, float],
    *,
    pos_tol_m: float = 1e-4,
    yaw_tol_rad: float = 1e-4,
) -> UniformESDFGrid:
    """严格校验 ESDF 网格坐标系与底盘站位一致性，禁止静默复用旧站位或未知坐标系网格。

    规则：
    - `frame_id in ('world', 'task')`: 随当前 `base_pose_w` 刚体变换至 `base_footprint`；
    - `frame_id == 'base_footprint'`: 必须携带明确的 `transformed_from_frame in ('world', 'task')`
      与 `planning_base_pose_w` 溯源元数据，且与当前 `base_pose_w` 精确匹配（平移<=0.1 mm，偏航<=0.1 mrad），
      否则一律拒绝并抛出 `ValueError`；
    - 其他任意未知 `frame_id`（如 `'other_camera'` 等）一律拒绝并抛出 `ValueError`。
    """
    bp = tuple(float(v) for v in base_pose_w)
    if len(bp) != 3 or not all(math.isfinite(v) for v in bp):
        raise ValueError(f'base_pose_w must be 3 finite floats (x, y, yaw), got {base_pose_w!r}')

    fid = str(esdf_grid.frame_id).strip()
    if fid in ('world', 'task'):
        return esdf_grid.transform_to_base_frame(bp)

    if fid == 'base_footprint':
        meta = esdf_grid.metadata if isinstance(esdf_grid.metadata, dict) else {}
        src_frame = meta.get('transformed_from_frame')
        src_bp = meta.get('planning_base_pose_w')
        if src_frame not in ('world', 'task') or src_bp is None:
            raise ValueError(
                f'Refusing base_footprint ESDF grid {esdf_grid.name!r} without verified world/task provenance '
                f'(transformed_from_frame={src_frame!r}, planning_base_pose_w={src_bp!r}).'
            )
        try:
            src_bp_t = tuple(float(v) for v in src_bp)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f'Malformed planning_base_pose_w metadata on base_footprint ESDF grid: {src_bp!r}'
            ) from exc
        if len(src_bp_t) != 3 or not all(math.isfinite(v) for v in src_bp_t):
            raise ValueError(f'Invalid planning_base_pose_w metadata: {src_bp_t!r}')
        dxy = math.hypot(bp[0] - src_bp_t[0], bp[1] - src_bp_t[1])
        dyaw = abs(math.atan2(math.sin(bp[2] - src_bp_t[2]), math.cos(bp[2] - src_bp_t[2])))
        if dxy > float(pos_tol_m) or dyaw > float(yaw_tol_rad):
            raise ValueError(
                f'Stale base_footprint ESDF grid {esdf_grid.name!r}: grid was transformed for '
                f'base_pose_w={src_bp_t}, but current planning base_pose_w={bp} '
                f'(dxy={dxy*1000.0:.3f}mm, dyaw={math.degrees(dyaw):.4f}deg). '
                f'Pass the world/task-frame grid instead.'
            )
        return esdf_grid

    raise ValueError(
        f'Unsupported ESDF grid frame_id={esdf_grid.frame_id!r} for grid {esdf_grid.name!r}; '
        f"only 'world', 'task', or provenance-verified 'base_footprint' are accepted."
    )


class CuRoboHybridSceneAdapter:
    """面向 xArm6 的 cuRobo V2 `VoxelGrid (ESDF) + Cuboid` 混合规划场景适配器。"""

    def __init__(
        self,
        *,
        limit_mode: str = 'comfort',
        max_cuboids: int = 80,
        max_voxel_dims_m: tuple[float, float, float] = (1.2, 1.2, 0.8),
        min_voxel_size_m: float = 0.01,
        collision_sphere_buffer: float = 0.002,
        optimizer_collision_activation_distance: float = 0.008,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = math.radians(2.0),
        num_ik_seeds: int = 24,
        num_trajopt_seeds: int = 4,
        interpolation_dt: float = 0.025,
        use_cuda_graph: bool = False,
        warmup_iterations: int = 2,
    ):
        self.curobo_path, self.curobo_version = assert_project_local_curobo()
        self.limit_mode = str(limit_mode)
        self.limits_rad = get_joint_limits_rad(limit_mode=self.limit_mode)

        import torch
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo._src.geom.types import Cuboid, SceneCfg, VoxelGrid
        from curobo._src.motion.motion_planner import MotionPlanner
        from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
        from curobo._src.state.state_joint import JointState
        from curobo._src.types.device_cfg import DeviceCfg
        from curobo._src.types.tool_pose import GoalToolPose

        self._torch = torch
        self._CollisionBuffer = CollisionBuffer
        self._Cuboid = Cuboid
        self._SceneCfg = SceneCfg
        self._VoxelGrid = VoxelGrid
        self._JointState = JointState
        self._GoalToolPose = GoalToolPose
        self._device_cfg = DeviceCfg(device=torch.device('cuda:0'), dtype=torch.float32)

        torch.cuda.reset_peak_memory_stats()
        t_build0 = time.perf_counter()
        robot_dict, urdf_path, fidelity_audit = build_curobo_robot_config_dict(
            limit_mode=self.limit_mode,
            tool_frames=['xarm_link6'],
            collision_sphere_buffer=collision_sphere_buffer,
        )
        self.urdf_path = urdf_path
        self.fidelity_audit = fidelity_audit

        # 预分配足够容量的占位 VoxelGrid 与远距 Cuboid，保证后续任意分辨率 B1/B2 地图均可在原 buffer 内更新
        nx = int(round(max_voxel_dims_m[0] / min_voxel_size_m))
        ny = int(round(max_voxel_dims_m[1] / min_voxel_size_m))
        nz = int(round(max_voxel_dims_m[2] / min_voxel_size_m))
        self.voxel_buffer_capacity = int(nx * ny * nz)
        dummy_feat = torch.full((nx, ny, nz), 10.0, dtype=torch.float16, device='cuda:0')
        dummy_voxel = VoxelGrid(
            name='__dummy_esdf__',
            pose=[0.6, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0],
            dims=[nx * min_voxel_size_m, ny * min_voxel_size_m, nz * min_voxel_size_m],
            voxel_size=float(min_voxel_size_m),
            feature_tensor=dummy_feat,
            feature_dtype=torch.float16,
        )
        dummy_cuboid = Cuboid(
            name='__dummy_far__',
            dims=[0.05, 0.05, 0.05],
            pose=[0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0],
        )
        init_scene = SceneCfg(cuboid=[dummy_cuboid], voxel=[dummy_voxel])

        mp_cfg = MotionPlannerCfg.create(
            robot=robot_dict,
            scene_model=init_scene,
            collision_cache={'cuboid': int(max_cuboids)},
            self_collision_check=True,
            num_ik_seeds=int(num_ik_seeds),
            num_trajopt_seeds=int(num_trajopt_seeds),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            use_cuda_graph=bool(use_cuda_graph),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            interpolation_dt=float(interpolation_dt),
            interpolation_buffer_size=400,
        )
        self.planner = MotionPlanner(mp_cfg)
        torch.cuda.synchronize()
        self.build_time_s = round(time.perf_counter() - t_build0, 3)

        t_warm0 = time.perf_counter()
        if warmup_iterations > 0:
            self.planner.warmup(enable_graph=True, num_warmup_iterations=int(warmup_iterations))
            torch.cuda.synchronize()
        self.warmup_time_s = round(time.perf_counter() - t_warm0, 3)
        self.init_peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

        self._scene_signature: str | None = None
        self.reload_count: int = 0
        self.cache_hit_count: int = 0
        self.last_update_ms: float = 0.0
        self.last_transfer_ms: float = 0.0
        self.last_loaded_meta: dict[str, Any] = {}
        self._loaded_cuboids_base: list[dict[str, Any]] = []
        self._loaded_esdf_base: UniformESDFGrid | None = None
        self._loaded_base_pose_w: tuple[float, float, float] | None = None
        self._current_finger_gap_m: float | None = None

    def destroy(self) -> None:
        if getattr(self, 'planner', None) is not None:
            self.planner.destroy()
            self.planner = None

    def set_finger_gap(self, finger_gap_m: float) -> float:
        """原地更新 GPU 上平行双指碰撞球位置（与 CuRoboGraspPlanner._set_finger_gap 严格一致）。"""
        gap = float(finger_gap_m)
        lf, rf = compute_parallel_finger_spheres_in_link6(gap)
        kcfg = self.planner.kinematics.config.kinematics_config
        kcfg.update_link_spheres('xarm_left_finger', self._torch.as_tensor(lf, device='cuda:0', dtype=self._torch.float32))
        kcfg.update_link_spheres('xarm_right_finger', self._torch.as_tensor(rf, device='cuda:0', dtype=self._torch.float32))
        self._current_finger_gap_m = gap
        return gap

    def check_q_within_limits(self, q_rad: np.ndarray, *, tol_rad: float = 1e-4) -> dict[str, Any]:
        """显式核验给定关节角是否处于当前规划器限位内（禁止静默裁剪或偷换姿态）。"""
        q = np.asarray(q_rad, dtype=np.float64).reshape(6)
        lo = self.limits_rad[:, 0]
        hi = self.limits_rad[:, 1]
        viol_lo = np.maximum(0.0, lo - q)
        viol_hi = np.maximum(0.0, q - hi)
        viol = np.maximum(viol_lo, viol_hi)
        margins = np.minimum(q - lo, hi - q)
        violated_joints = []
        for idx in range(6):
            if viol[idx] > float(tol_rad):
                violated_joints.append({
                    'joint_index_1based': idx + 1,
                    'q_deg': round(float(np.rad2deg(q[idx])), 3),
                    'limit_deg': [round(float(np.rad2deg(lo[idx])), 2), round(float(np.rad2deg(hi[idx])), 2)],
                    'violation_deg': round(float(np.rad2deg(viol[idx])), 3),
                })
        return {
            'within_limits': len(violated_joints) == 0,
            'limit_mode': self.limit_mode,
            'min_margin_deg': round(float(np.rad2deg(np.min(margins))), 3),
            'max_violation_deg': round(float(np.rad2deg(np.max(viol))), 3),
            'violated_joints': violated_joints,
        }

    def load_hybrid_scene(
        self,
        *,
        base_pose_w: tuple[float, float, float],
        esdf_grid_world: UniformESDFGrid | None = None,
        cuboid_shapes_world: Sequence[dict[str, Any]] = (),
        scene_body_poses: dict[str, np.ndarray] | None = None,
        exclude_prefixes: tuple[str, ...] = (),
        online_target_spec: Any = None,
        online_target_world_pose: np.ndarray | None = None,
        unknown_as_occupied: bool = False,
        unknown_occupied_value_m: float = -0.005,
        unknown_free_value_m: float = 10.0,
        force: bool = False,
        simulate_legacy_signature_no_rotation: bool = False,
    ) -> dict[str, Any]:
        """将世界系静态/动态 Cuboid（含可选预测目标代理）与统一 ESDF 同步变换到 `base_footprint` 并写入规划器。

        安全保证（15D）：
        - 拒绝不明坐标系、缺少世界系溯源或站位不符的 `base_footprint` 网格；
        - 缓存签名覆盖实际生效的未知区填充值（`unknown_as_occupied` 与实际填充值），改变参数必刷新；
        - `simulate_legacy_signature_no_rotation=True` 仅用于对比复现 exp13/14 遗留旋转签名漏洞，正常规划严禁开启。
        """
        bp = tuple(float(v) for v in base_pose_w)
        if len(bp) != 3 or not all(math.isfinite(v) for v in bp):
            raise ValueError(f'base_pose_w must be 3 finite floats, got {base_pose_w!r}')

        T_bw = _se2_world_to_base(bp)
        R_bw, t_bw = T_bw[:3, :3], T_bw[:3, 3]
        body_poses = scene_body_poses or {}

        cuboids = []
        cuboid_boxes_base: list[dict[str, Any]] = []
        sig_entries: list[tuple[str, list[float], list[float]]] = []
        for idx, sh in enumerate(cuboid_shapes_world):
            p_str = str(sh.get('path', f'obs_{idx}'))
            if any(p_str.startswith(pref) for pref in exclude_prefixes):
                continue
            if 'local_min' not in sh:
                continue
            c_w, R_w, h_w = world_box(sh, body_poses)
            c_b = R_bw @ c_w + t_bw
            R_b = R_bw @ R_w
            q_b = _canonicalize_quat_wxyz(_rotmat_to_wxyz(R_b))
            dims = [max(0.004, float(2.0 * h)) for h in h_w]
            cname = f'c_{idx:03d}'
            pose7 = [float(c_b[0]), float(c_b[1]), float(c_b[2]), float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]
            cuboids.append(self._Cuboid(name=cname, dims=dims, pose=pose7))
            cuboid_boxes_base.append({'name': cname, 'path': p_str, 'center_b': c_b.copy(), 'R_b': R_b.copy(), 'dims': list(dims)})
            sig_entries.append((cname, dims, pose7))

        if online_target_spec is not None and online_target_world_pose is not None:
            T_t = np.asarray(online_target_world_pose, dtype=np.float64)
            if getattr(online_target_spec, 'shape', '') == 'cuboid':
                dims_t = [max(0.008, float(v)) for v in online_target_spec.size]
            elif getattr(online_target_spec, 'shape', '') == 'cylinder':
                d_cyl = max(0.008, float(2.0 * online_target_spec.radius))
                dims_t = [d_cyl, d_cyl, max(0.008, float(online_target_spec.size[2]))]
            else:
                dims_t = [0.05, 0.05, 0.05]
            c_b = R_bw @ T_t[:3, 3] + t_bw
            R_b = R_bw @ T_t[:3, :3]
            q_b = _canonicalize_quat_wxyz(_rotmat_to_wxyz(R_b))
            tname = 'online_target_proxy'
            pose7 = [float(c_b[0]), float(c_b[1]), float(c_b[2]), float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]
            cuboids.append(self._Cuboid(name=tname, dims=dims_t, pose=pose7))
            cuboid_boxes_base.append({'name': tname, 'path': tname, 'center_b': c_b.copy(), 'R_b': R_b.copy(), 'dims': list(dims_t)})
            sig_entries.append((tname, dims_t, pose7))

        if not cuboids:
            cuboids.append(
                self._Cuboid(name='__dummy_far__', dims=[0.05, 0.05, 0.05], pose=[0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0])
            )

        esdf_base: UniformESDFGrid | None = None
        esdf_sig = 'no_esdf'
        esdf_meta: dict[str, Any] = {'present': False}
        eff_unk_occ = bool(unknown_as_occupied)
        eff_unk_fill = float(np.clip(unknown_occupied_value_m if eff_unk_occ else unknown_free_value_m, -50.0, 50.0))

        if esdf_grid_world is not None:
            esdf_base = _resolve_esdf_grid_for_base_pose(esdf_grid_world, bp)
            n_vox = int(esdf_base.esdf_m.size)
            if n_vox > self.voxel_buffer_capacity:
                raise ValueError(
                    f'ESDF grid has {n_vox} voxels, exceeding pre-allocated planner buffer capacity '
                    f'{self.voxel_buffer_capacity}.'
                )
            esdf_sig = (
                f'{esdf_base.map_version_hash()}|unk_occ={int(eff_unk_occ)}'
                f'|unk_val={eff_unk_fill:.6f}'
            )
            esdf_meta = {
                'present': True,
                'name': esdf_base.name,
                'backend_name': esdf_base.backend_name,
                'map_version_hash': esdf_base.map_version_hash(),
                'center_pose_base_wxyz': [round(v, 6) for v in esdf_base.center_pose_wxyz],
                'shape_xyz': list(esdf_base.shape_xyz),
                'voxel_size_m': esdf_base.voxel_size_m,
                'unknown_as_occupied': eff_unk_occ,
                'effective_unknown_fill_value_m': round(eff_unk_fill, 6),
            }

        cuboid_sig = compute_cuboid_scene_signature(
            bp,
            sig_entries,
            include_rotation=(not simulate_legacy_signature_no_rotation),
        )
        full_sig = f'{cuboid_sig}||ESDF:{esdf_sig}'

        if not force and full_sig == self._scene_signature:
            self.cache_hit_count += 1
            return {
                'reloaded': False,
                'cache_hit': True,
                'n_cuboids': len(cuboids),
                'n_voxels': 1 if esdf_base is not None else 0,
                'transfer_ms': 0.0,
                'update_ms': 0.0,
                'scene_signature_prefix': full_sig[:64],
                'esdf': esdf_meta,
                'reload_count': self.reload_count,
                'cache_hit_count': self.cache_hit_count,
            }

        voxels = []
        transfer_ms = 0.0
        if esdf_base is not None:
            self._torch.cuda.synchronize()
            t_tr0 = time.perf_counter()
            vg = esdf_base.to_curobo_voxel_grid(
                device='cuda:0',
                unknown_as_occupied=eff_unk_occ,
                unknown_occupied_value_m=float(unknown_occupied_value_m),
                unknown_free_value_m=float(unknown_free_value_m),
            )
            self._torch.cuda.synchronize()
            transfer_ms = round((time.perf_counter() - t_tr0) * 1000.0, 3)
            voxels.append(vg)

        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.planner.clear_scene_cache()
        self.planner.update_world(self._SceneCfg(cuboid=cuboids, voxel=voxels if voxels else None))
        self._torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self._scene_signature = full_sig
        self.reload_count += 1
        self.last_update_ms = dt_ms
        self.last_transfer_ms = transfer_ms
        self._loaded_cuboids_base = cuboid_boxes_base
        self._loaded_esdf_base = esdf_base
        self._loaded_base_pose_w = bp
        self.last_loaded_meta = {
            'base_pose_w': [round(float(v), 6) for v in bp],
            'n_cuboids': len(cuboids),
            'n_voxels': len(voxels),
            'esdf': esdf_meta,
            'collision_types': dict(self.planner.scene_collision_checker.collision_types),
            'obstacle_names': list(self.planner.scene_collision_checker.get_obstacle_names(env_idx=0)),
        }
        return {
            'reloaded': True,
            'cache_hit': False,
            'n_cuboids': len(cuboids),
            'n_voxels': len(voxels),
            'transfer_ms': transfer_ms,
            'update_ms': dt_ms,
            'scene_signature_prefix': full_sig[:64],
            'esdf': esdf_meta,
            'collision_types': dict(self.planner.scene_collision_checker.collision_types),
            'obstacle_names': list(self.planner.scene_collision_checker.get_obstacle_names(env_idx=0)),
            'reload_count': self.reload_count,
            'cache_hit_count': self.cache_hit_count,
        }

    def audit_spheres_base(
        self,
        spheres_base_xyzr: np.ndarray,
    ) -> dict[str, Any]:
        """对 base_footprint 系球集 (M, 4) 计算精确解析 Cuboid 净空与 ESDF 覆盖/可靠净空统计。

        严格遵守：碰撞代价为零不代表正净空；仅在体素处于图内且已观测时报告可靠 ESDF 净空，
        并分别统计已观测、图内未知与越界球数。
        """
        sph = np.asarray(spheres_base_xyzr, dtype=np.float64).reshape(-1, 4)
        active = sph[:, 3] > 1e-6
        sph = sph[active]
        m = int(len(sph))
        if m == 0:
            return {
                'n_active_spheres': 0,
                'min_cuboid_clearance_m': None,
                'closest_cuboid_name': None,
                'esdf_present': self._loaded_esdf_base is not None,
                'n_spheres_observed': 0,
                'n_spheres_unknown_in_bounds': 0,
                'n_spheres_out_of_bounds': 0,
                'min_observed_esdf_clearance_m': None,
                'reliable_min_clearance_m': None,
            }

        centers = sph[:, :3]
        radii = sph[:, 3]

        min_cub_clr: float | None = None
        closest_cub: str | None = None
        for box in self._loaded_cuboids_base:
            rel = (centers - box['center_b'][None, :]) @ box['R_b']
            sd = exact_aabb_sdf(rel, (0.0, 0.0, 0.0), box['dims']) - radii
            v = float(np.min(sd))
            if min_cub_clr is None or v < min_cub_clr:
                min_cub_clr = v
                closest_cub = str(box['name'])

        esdf_grid = self._loaded_esdf_base
        if esdf_grid is None:
            return {
                'n_active_spheres': m,
                'min_cuboid_clearance_m': round(min_cub_clr, 5) if min_cub_clr is not None else None,
                'closest_cuboid_name': closest_cub,
                'esdf_present': False,
                'n_spheres_observed': 0,
                'n_spheres_unknown_in_bounds': 0,
                'n_spheres_out_of_bounds': 0,
                'min_observed_esdf_clearance_m': None,
                'reliable_min_clearance_m': round(min_cub_clr, 5) if min_cub_clr is not None else None,
            }

        det = esdf_grid.query_points_detailed(centers)
        obs = det['observed']
        nearest_obs = det['nearest_observed']
        unk = det['unknown_in_bounds']
        oob = det['out_of_bounds']
        d_vals = det['distances_m'].astype(np.float64)
        obs_fin = obs & np.isfinite(d_vals)
        min_obs_esdf_clr: float | None = (
            float(np.min(d_vals[obs_fin] - radii[obs_fin])) if obs_fin.any() else None
        )
        # 仅当全部球心均位于图内且全部非零权重角点有效观测时，给出球心级联合下界；绝不把未知/图外算作正净空
        reliable_clr: float | None = None
        if min_obs_esdf_clr is not None and int(unk.sum()) == 0 and int(oob.sum()) == 0:
            reliable_clr = min(min_obs_esdf_clr, min_cub_clr) if min_cub_clr is not None else min_obs_esdf_clr
        return {
            'n_active_spheres': m,
            'coverage_scope': 'sphere_centers_all_nonzero_trilinear_corners',
            'min_cuboid_clearance_m': round(min_cub_clr, 5) if min_cub_clr is not None else None,
            'closest_cuboid_name': closest_cub,
            'esdf_present': True,
            'n_spheres_observed': int(obs.sum()),
            'n_spheres_nearest_observed': int(nearest_obs.sum()),
            'n_spheres_nearest_obs_but_trilinear_unknown': int((nearest_obs & (~obs)).sum()),
            'n_spheres_unknown_in_bounds': int(unk.sum()),
            'n_spheres_out_of_bounds': int(oob.sum()),
            'min_observed_esdf_clearance_m': round(min_obs_esdf_clr, 5) if min_obs_esdf_clr is not None else None,
            'reliable_min_clearance_m': round(reliable_clr, 5) if reliable_clr is not None else None,
        }

    def query_world_spheres_collision(
        self,
        spheres_world_xyzr: np.ndarray,
        base_pose_w: tuple[float, float, float],
        *,
        activation_distance_m: float = 0.0,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        """直接用规划器当前活体 `scene_collision_checker` 查询任意世界系已知半径球探针。"""
        sph_w = np.asarray(spheres_world_xyzr, dtype=np.float64).reshape(-1, 4)
        n = int(len(sph_w))
        T_bw = _se2_world_to_base(base_pose_w)
        pts_b = sph_w[:, :3] @ T_bw[:3, :3].T + T_bw[:3, 3]
        sph_b = np.column_stack([pts_b, sph_w[:, 3]]).astype(np.float32)

        sph_t = self._torch.as_tensor(sph_b[None, None, :, :], device='cuda:0', dtype=self._torch.float32)
        buf = self._CollisionBuffer.from_shape(sph_t.shape, self._device_cfg)
        w_t = self._torch.tensor([float(weight)], device='cuda:0', dtype=self._torch.float32)
        act_t = self._torch.tensor([float(activation_distance_m)], device='cuda:0', dtype=self._torch.float32)

        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        dist = self.planner.scene_collision_checker.get_sphere_distance_raw(
            query_spheres=sph_t,
            collision_buffer=buf,
            weight=w_t,
            activation_distance=act_t,
        )
        self._torch.cuda.synchronize()
        query_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        costs = dist.detach().cpu().numpy().reshape(n)
        per_sphere_audits = [self.audit_spheres_base(sph_b[i : i + 1]) for i in range(n)]
        return {
            'n_spheres': n,
            'activation_distance_m': float(activation_distance_m),
            'query_ms': query_ms,
            'in_collision': [bool(c > 1e-6) for c in costs],
            'sphere_cost_m': [round(float(c), 6) for c in costs],
            'sphere_audits': per_sphere_audits,
        }

    def query_xarm6_collision(
        self,
        q_batch_rad: np.ndarray,
        *,
        activation_distance_m: float = 0.0,
        weight: float = 1.0,
        include_sphere_audit: bool = False,
    ) -> dict[str, Any]:
        """直接调用规划器当前活体 `scene_collision_checker` 查询一批 xArm6 关节角碰撞球距离/穿透。

        返回每条构型的：
        - `max_sphere_cost`：最大单球碰撞代价（当 `activation_distance_m=0, weight=1` 时精确等于最大穿透深度 m，>0 即碰撞）；
        - `sum_sphere_cost`：全部碰撞球累计碰撞代价；
        - `n_colliding_spheres`：触发碰撞代价 > 1e-6 的机械臂碰撞球数量；
        - `in_collision`：布尔判定；
        - `eef_pos_base`：对应末端 `xarm_link6` 在 `base_footprint` 系位置；
        - `eef_quat_base_wxyz`：对应末端 `xarm_link6` 在 `base_footprint` 系四元数；
        - 当 `include_sphere_audit=True` 时，逐构型返回精确 Cuboid 净空、观测 ESDF 净空与未知/图外球覆盖统计。
        """
        q_np = np.asarray(q_batch_rad, dtype=np.float32).reshape(-1, 6)
        B = int(q_np.shape[0])
        q_t = self._torch.as_tensor(q_np, device='cuda:0', dtype=self._torch.float32)
        js = self._JointState.from_position(q_t, joint_names=list(self.planner.joint_names))

        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        kin_state = self.planner.compute_kinematics(js)
        spheres = kin_state.robot_spheres
        # 兼容 (B, S, 4) 或 (B, H, S, 4)
        if spheres.ndim == 3:
            spheres_4d = spheres.unsqueeze(1)
        else:
            spheres_4d = spheres
        buf = self._CollisionBuffer.from_shape(spheres_4d.shape, self._device_cfg)
        w_t = self._torch.tensor([float(weight)], device='cuda:0', dtype=self._torch.float32)
        act_t = self._torch.tensor([float(activation_distance_m)], device='cuda:0', dtype=self._torch.float32)
        dist = self.planner.scene_collision_checker.get_sphere_distance_raw(
            query_spheres=spheres_4d,
            collision_buffer=buf,
            weight=w_t,
            activation_distance=act_t,
        )
        self._torch.cuda.synchronize()
        query_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # dist shape: (B, 1, num_spheres)
        dist_np = dist.detach().cpu().numpy().reshape(B, -1)
        max_cost = dist_np.max(axis=1)
        sum_cost = dist_np.sum(axis=1)
        n_col_sph = (dist_np > 1e-6).sum(axis=1)
        in_col = max_cost > 1e-6

        tp = kin_state.tool_poses.to_dict()['xarm_link6']
        eef_pos = tp.position.detach().cpu().numpy().reshape(B, 3)
        eef_quat = tp.quaternion.detach().cpu().numpy().reshape(B, 4)

        out: dict[str, Any] = {
            'batch_size': B,
            'num_robot_spheres': int(dist_np.shape[1]),
            'activation_distance_m': float(activation_distance_m),
            'query_ms': query_ms,
            'in_collision': [bool(v) for v in in_col],
            'n_in_collision': int(in_col.sum()),
            'max_sphere_cost': [round(float(v), 6) for v in max_cost],
            'sum_sphere_cost': [round(float(v), 6) for v in sum_cost],
            'n_colliding_spheres': [int(v) for v in n_col_sph],
            'eef_pos_base': [[round(float(c), 5) for c in row] for row in eef_pos],
            'eef_quat_base_wxyz': [[round(float(c), 6) for c in row] for row in eef_quat],
        }
        if include_sphere_audit:
            sph_np = spheres_4d.detach().cpu().numpy().reshape(B, -1, 4)
            out['per_config_sphere_audit'] = [self.audit_spheres_base(sph_np[i]) for i in range(B)]
        return out

    def solve_ik_world(
        self,
        *,
        eef_pos_w: np.ndarray,
        eef_R_w: np.ndarray,
        base_pose_w: tuple[float, float, float],
        q_seed_rad: np.ndarray | None = None,
        return_seeds: int = 16,
    ) -> dict[str, Any]:
        """在当前已加载混合场景上直接调用 cuRobo GPU IK 求解，返回成功标志、解数与末端误差。"""
        T_bw = _se2_world_to_base(base_pose_w)
        p_b = T_bw[:3, :3] @ np.asarray(eef_pos_w, dtype=np.float64) + T_bw[:3, 3]
        R_b = T_bw[:3, :3] @ np.asarray(eef_R_w, dtype=np.float64)
        q_b = _canonicalize_quat_wxyz(_rotmat_to_wxyz(R_b))
        goal = self._GoalToolPose(
            tool_frames=['xarm_link6'],
            position=self._torch.tensor([[[[[float(p_b[0]), float(p_b[1]), float(p_b[2])]]]]], device='cuda:0', dtype=self._torch.float32),
            quaternion=self._torch.tensor([[[[[float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]]]]], device='cuda:0', dtype=self._torch.float32),
        )
        cur_js = None
        if q_seed_rad is not None:
            q_t = self._torch.as_tensor(np.asarray(q_seed_rad, dtype=np.float32).reshape(1, 6), device='cuda:0', dtype=self._torch.float32)
            cur_js = self._JointState.from_position(q_t, joint_names=list(self.planner.joint_names))

        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.planner.ik_solver.solve_pose(goal, return_seeds=int(return_seeds), current_state=cur_js)
        self._torch.cuda.synchronize()
        ik_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        succ = res.success.view(-1).detach().cpu().numpy().astype(bool)
        n_succ = int(succ.sum())
        out: dict[str, Any] = {
            'ik_success': n_succ > 0,
            'ik_n_solutions': n_succ,
            'ik_ms': ik_ms,
            'goal_pos_base': [round(float(v), 5) for v in p_b],
        }
        if n_succ > 0:
            sols = res.solution.view(-1, 6).detach().cpu().numpy().astype(np.float64)[succ]
            q0 = sols[0]
            chk = self.query_xarm6_collision(q0[None, :], activation_distance_m=0.0, include_sphere_audit=True)
            pos_err_mm = float(np.linalg.norm(np.asarray(chk['eef_pos_base'][0]) - p_b) * 1000.0)
            q_end = chk['eef_quat_base_wxyz'][0]
            R_end = Rotation.from_quat([q_end[1], q_end[2], q_end[3], q_end[0]]).as_matrix()
            tr = float(np.clip((np.trace(R_end.T @ R_b) - 1.0) * 0.5, -1.0, 1.0))
            rot_err_deg = float(math.degrees(math.acos(tr)))
            out['best_q_rad'] = [round(float(v), 6) for v in q0]
            out['best_eef_pos_err_mm'] = round(pos_err_mm, 3)
            out['best_eef_rot_err_deg'] = round(rot_err_deg, 3)
            out['best_in_collision'] = bool(chk['in_collision'][0])
            out['best_max_sphere_cost_m'] = float(chk['max_sphere_cost'][0])
            out['best_sphere_audit'] = chk['per_config_sphere_audit'][0]
        return out

    def plan_pose_world(
        self,
        *,
        q_start_rad: np.ndarray,
        eef_pos_w: np.ndarray,
        eef_R_w: np.ndarray,
        base_pose_w: tuple[float, float, float],
        max_attempts: int = 4,
        enable_graph_attempt: int = 1,
        enforce_start_limits: bool = True,
        return_trajectory_array: bool = False,
        include_waypoint_sphere_audit: bool = False,
    ) -> dict[str, Any]:
        """在当前已加载混合场景上执行真实 xArm6 轨迹规划，并对输出轨迹逐点复核碰撞与误差。"""
        T_bw = _se2_world_to_base(base_pose_w)
        p_b = T_bw[:3, :3] @ np.asarray(eef_pos_w, dtype=np.float64) + T_bw[:3, 3]
        R_b = T_bw[:3, :3] @ np.asarray(eef_R_w, dtype=np.float64)
        q_b = _canonicalize_quat_wxyz(_rotmat_to_wxyz(R_b))

        q_start_arr = np.asarray(q_start_rad, dtype=np.float64).reshape(6)
        lim_chk = self.check_q_within_limits(q_start_arr)
        start_col = self.query_xarm6_collision(
            q_start_arr[None, :],
            activation_distance_m=0.0,
            include_sphere_audit=bool(include_waypoint_sphere_audit),
        )
        out: dict[str, Any] = {
            'success': False,
            'plan_attempted': False,
            'plan_ms': 0.0,
            'goal_pos_base': [round(float(v), 5) for v in p_b],
            'goal_quat_base_wxyz': [round(float(v), 6) for v in q_b],
            'start_limit_check': lim_chk,
            'start_in_collision': bool(start_col['in_collision'][0]),
            'start_max_collision_cost_m': float(start_col['max_sphere_cost'][0]),
        }
        if include_waypoint_sphere_audit:
            out['start_sphere_audit'] = start_col['per_config_sphere_audit'][0]

        if enforce_start_limits and not lim_chk['within_limits']:
            out['blocked_reason'] = 'start_joint_limit_violation'
            return out

        goal = self._GoalToolPose(
            tool_frames=['xarm_link6'],
            position=self._torch.tensor([[[[[float(p_b[0]), float(p_b[1]), float(p_b[2])]]]]], device='cuda:0', dtype=self._torch.float32),
            quaternion=self._torch.tensor([[[[[float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])]]]]], device='cuda:0', dtype=self._torch.float32),
        )
        q_t = self._torch.as_tensor(q_start_arr.astype(np.float32).reshape(1, 6), device='cuda:0', dtype=self._torch.float32)
        js = self._JointState.from_position(q_t, joint_names=list(self.planner.joint_names))

        out['plan_attempted'] = True
        self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.planner.plan_pose(
            goal_tool_poses=goal,
            current_state=js,
            use_implicit_goal=True,
            max_attempts=int(max_attempts),
            enable_graph_attempt=int(enable_graph_attempt),
        )
        self._torch.cuda.synchronize()
        plan_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ok = bool(res is not None and res.success is not None and res.success.any())
        out['success'] = ok
        out['plan_ms'] = plan_ms
        if ok:
            traj = res.interpolated_trajectory
            if traj is None:
                traj = res.js_solution
            pos_t = traj.position
            while pos_t.ndim > 2:
                pos_t = pos_t[0]
            last_t = getattr(res, 'interpolated_last_tstep', None)
            if last_t is not None and res.interpolated_trajectory is not None:
                n_steps = int(last_t.view(-1)[0].item())
                if 0 < n_steps <= pos_t.shape[0]:
                    pos_t = pos_t[:n_steps]
            q_traj = pos_t.detach().cpu().numpy().astype(np.float64).reshape(-1, 6)
            chk = self.query_xarm6_collision(
                q_traj,
                activation_distance_m=0.0,
                include_sphere_audit=bool(include_waypoint_sphere_audit),
            )
            eef_end_pos = np.asarray(chk['eef_pos_base'][-1], dtype=np.float64)
            q_end_wxyz = chk['eef_quat_base_wxyz'][-1]
            R_end = Rotation.from_quat([q_end_wxyz[1], q_end_wxyz[2], q_end_wxyz[3], q_end_wxyz[0]]).as_matrix()
            pos_err_mm = float(np.linalg.norm(eef_end_pos - p_b) * 1000.0)
            tr = float(np.clip((np.trace(R_end.T @ R_b) - 1.0) * 0.5, -1.0, 1.0))
            rot_err_deg = float(math.degrees(math.acos(tr)))

            out['n_waypoints'] = int(len(q_traj))
            out['traj_max_collision_cost'] = float(max(chk['max_sphere_cost'])) if chk['max_sphere_cost'] else 0.0
            out['traj_n_colliding_waypoints'] = int(chk['n_in_collision'])
            out['traj_collision_free'] = bool(chk['n_in_collision'] == 0)
            out['q_start_actual_diff_max_rad'] = round(float(np.max(np.abs(q_traj[0] - q_start_arr))), 6)
            out['q_end_rad'] = [round(float(v), 6) for v in q_traj[-1]]
            out['eef_end_base'] = chk['eef_pos_base'][-1]
            out['eef_pos_err_mm'] = round(pos_err_mm, 3)
            out['eef_rot_err_deg'] = round(rot_err_deg, 3)
            out['per_waypoint_max_collision_cost_m'] = chk['max_sphere_cost']
            if include_waypoint_sphere_audit:
                audits = chk['per_config_sphere_audit']
                out['per_waypoint_sphere_audit'] = audits
                cub_vals = [a['min_cuboid_clearance_m'] for a in audits if a['min_cuboid_clearance_m'] is not None]
                esdf_obs_vals = [a['min_observed_esdf_clearance_m'] for a in audits if a['min_observed_esdf_clearance_m'] is not None]
                rel_vals = [a['reliable_min_clearance_m'] for a in audits if a['reliable_min_clearance_m'] is not None]
                out['traj_min_cuboid_clearance_m'] = min(cub_vals) if cub_vals else None
                out['traj_min_observed_esdf_clearance_m'] = min(esdf_obs_vals) if esdf_obs_vals else None
                out['traj_reliable_min_clearance_m'] = (
                    min(rel_vals) if len(rel_vals) == len(audits) and rel_vals else None
                )
                out['traj_max_unknown_spheres_per_wp'] = max((a['n_spheres_unknown_in_bounds'] for a in audits), default=0)
                out['traj_max_oob_spheres_per_wp'] = max((a['n_spheres_out_of_bounds'] for a in audits), default=0)
                out['traj_total_observed_sphere_checks'] = sum(a['n_spheres_observed'] for a in audits)
                out['traj_total_unknown_sphere_checks'] = sum(a['n_spheres_unknown_in_bounds'] for a in audits)
                out['traj_total_oob_sphere_checks'] = sum(a['n_spheres_out_of_bounds'] for a in audits)
            if return_trajectory_array:
                out['q_traj_rad'] = q_traj
        return out


__all__ = ['CuRoboHybridSceneAdapter', '_resolve_esdf_grid_for_base_pose']
