"""共享场景物理构建层：EmptyScene、WorkcellScene 与运行时统一装配入口。

设计边界：
- 渲染与物理碰撞严格消费同一份 `cfg.static_part_specs()` 静态结构描述；
- 灯光节点严格挂于 `/World/Scene/Lights`，与碰撞体完全分离；
- 正式运行时默认空场使用轻量 `EmptyScene`，绝不无条件导入历史 `TabletopScene` / `MultiObjectTableScene`；
- 仅在调用方显式传入历史场景配置时，才按需延迟导入 `scene.legacy` 构建器。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from mobile_manipulator.scene.object_specs import ShelfObjectSpec


def _validate_pose_7d(name: str, pose: Any) -> list[float]:
    """校验 3D 位置或 7D [x,y,z,qw,qx,qy,qz] 位姿：拒绝非数值/bool/NaN/Inf/零范数四元数并归一化四元数。"""
    if isinstance(pose, (str, bytes)) or not isinstance(pose, (Sequence, np.ndarray)):
        raise ValueError(f'Pose for {name!r} must be a 3D or 7D numeric sequence, got {type(pose).__name__}.')
    raw = list(pose)
    if len(raw) not in (3, 7):
        raise ValueError(f'Expected 3D pos or 7D [x,y,z,qw,qx,qy,qz] for {name!r}, got len={len(raw)}.')
    vals: list[float] = []
    for idx, v in enumerate(raw):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(
                f'Pose element {name!r}[{idx}] must be a finite number (not bool/str), got {type(v).__name__} ({v!r}).'
            )
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f'Pose element {name!r}[{idx}] must be finite, got {v!r}.')
        vals.append(fv)
    if len(vals) == 3:
        return [vals[0], vals[1], vals[2], 1.0, 0.0, 0.0, 0.0]
    qw, qx, qy, qz = vals[3], vals[4], vals[5], vals[6]
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError(
            f'Invalid near-zero quaternion for {name!r}: {[qw, qx, qy, qz]!r} (norm={norm}).'
        )
    return [vals[0], vals[1], vals[2], qw / norm, qx / norm, qy / norm, qz / norm]


class EmptyScene:
    """空白调试场景：严格保持 stage 原样，零历史桌面类依赖。"""

    def __init__(self, stage: Any = None, cfg: Any = None):
        self.stage = stage
        self.cfg = None
        self.objects: dict[str, Any] = {}
        self.specs: dict[str, Any] = {}
        self.target = None
        self.occluder = None

    def reset(self, **kwargs: Any) -> None:
        return None

    def update(self, dt: float) -> None:
        return None

    def collision_body_poses(self) -> dict[str, np.ndarray]:
        return {}


class WorkcellScene:
    """面向开放桌面与受限货架的共享 Isaac Sim 舞台构建器（单一结构描述驱动渲染与碰撞）。"""

    def __init__(self, stage: Any, cfg: Any):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom

        self.cfg = cfg
        self.stage = stage
        self.objects: dict[str, RigidObject] = {}
        self.specs: dict[str, ShelfObjectSpec] = {s.name: s for s in cfg.objects}
        self.active_target_name: str = cfg.default_target_name

        root_path = getattr(cfg, 'root_path', getattr(cfg, 'shelf_path', '/World/Scene/Shelf'))
        UsdGeom.Xform.Define(stage, '/World/Scene')
        UsdGeom.Xform.Define(stage, root_path)

        phys_mat = sim_utils.RigidBodyMaterialCfg(
            static_friction=cfg.static_friction,
            dynamic_friction=cfg.dynamic_friction,
            restitution=cfg.restitution,
        )
        panel_vis_mat = sim_utils.PreviewSurfaceCfg(
            diffuse_color=cfg.shelf_color,
            roughness=0.62,
            metallic=0.06,
        )
        frame_vis_mat = sim_utils.PreviewSurfaceCfg(
            diffuse_color=cfg.frame_color,
            roughness=0.40,
            metallic=0.36,
        )

        # 1) 按单一结构描述生成全部静态碰撞部件（与规划/碰撞校验严格一致）
        for prim_path, size_xyz, center_xyz, mat_role in cfg.static_part_specs():
            box_cfg = sim_utils.CuboidCfg(
                size=size_xyz,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=phys_mat,
                visual_material=frame_vis_mat if mat_role == 'frame' else panel_vis_mat,
            )
            box_cfg.func(prim_path, box_cfg, translation=center_xyz)

        # 2) 灯光独立挂于 /World/Scene/Lights（纯视觉照明，与碰撞结构分离）
        enable_indoor = bool(getattr(cfg, 'enable_indoor_lighting', False))
        enable_led = bool(getattr(cfg, 'enable_shelf_led_strip', False))
        if enable_indoor or enable_led:
            UsdGeom.Xform.Define(stage, '/World/Scene/Lights')
        if enable_indoor:
            dome_cfg = sim_utils.DomeLightCfg(intensity=480.0, color=(0.95, 0.97, 1.0))
            dome_cfg.func('/World/Scene/Lights/IndoorDome', dome_cfg)
            aisle_cfg = sim_utils.DistantLightCfg(intensity=1350.0, angle=8.0, color=(1.0, 0.98, 0.95))
            aisle_cfg.func(
                '/World/Scene/Lights/AisleFillLight',
                aisle_cfg,
                orientation=(0.9063078, 0.0, -0.4226183, 0.0),
            )
        if enable_led and getattr(cfg, 'include_ceiling', False) and getattr(cfg, 'rack_style', '') != 'open_table':
            led_vis_mat = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.99, 0.95),
                emissive_color=(1.0, 0.97, 0.90),
                roughness=0.2,
            )
            inner_w = float(getattr(cfg, 'width_m', cfg.shelf_inner_width))
            front_x = float(getattr(cfg, 'front_edge_x_m', cfg.shelf_front_edge_x))
            center_y = float(getattr(cfg, 'center_y_m', cfg.shelf_center_y))
            support_h = float(getattr(cfg, 'support_height_m', cfg.shelf_floor_height))
            pt = float(getattr(cfg, 'panel_thickness_m', cfg.panel_thickness))
            t3_clr = float(getattr(cfg, 'tier3_clearance_m', 0.38))

            led_len = max(0.40, inner_w - 0.14)
            led_x = front_x + 0.075
            led_tiers: list[tuple[str, float]] = [('Tier2', cfg.ceiling_bottom_z)]
            if getattr(cfg, 'rack_style', '') == 'three_tier_warehouse':
                led_tiers.insert(0, ('Tier1', support_h - pt))
                led_tiers.append(('Tier3', cfg.ceiling_top_z + t3_clr))
            quat_align_y = (0.7071068, 0.0, 0.0, 0.7071068)
            for tier_tag, ceil_z in led_tiers:
                bar_cfg = sim_utils.CuboidCfg(size=(0.022, led_len, 0.004), visual_material=led_vis_mat)
                bar_cfg.func(
                    f'{root_path}/{tier_tag}_LedBarVisual',
                    bar_cfg,
                    translation=(led_x, center_y, ceil_z - 0.002),
                )
                strip_cfg = sim_utils.CylinderLightCfg(
                    length=led_len,
                    radius=0.008,
                    intensity=6500.0,
                    color=(1.0, 0.97, 0.92),
                    normalize=False,
                )
                strip_cfg.func(
                    f'/World/Scene/Lights/{tier_tag}_LedStrip',
                    strip_cfg,
                    translation=(led_x, center_y, ceil_z - 0.014),
                    orientation=quat_align_y,
                )

        # 3) 生成全部动态刚体实例（复合 USD 资产与原语刚体）
        for spec in cfg.objects:
            if spec.usd_path is not None:
                spawn_cfg = sim_utils.UsdFileCfg(
                    usd_path=spec.usd_path,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        rigid_body_enabled=True,
                        kinematic_enabled=False,
                        disable_gravity=False,
                    ),
                    mass_props=sim_utils.MassPropertiesCfg(mass=spec.mass),
                )
            else:
                obj_mat = sim_utils.RigidBodyMaterialCfg(
                    static_friction=spec.static_friction,
                    dynamic_friction=spec.dynamic_friction,
                    restitution=spec.restitution,
                )
                rigid_props = sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True,
                    kinematic_enabled=False,
                    disable_gravity=False,
                )
                mass_props = sim_utils.MassPropertiesCfg(mass=spec.mass)
                col_props = sim_utils.CollisionPropertiesCfg()
                vis_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color, roughness=0.45)

                if spec.shape == 'cuboid':
                    spawn_cfg = sim_utils.CuboidCfg(
                        size=spec.size,
                        rigid_props=rigid_props,
                        mass_props=mass_props,
                        collision_props=col_props,
                        physics_material=obj_mat,
                        visual_material=vis_mat,
                    )
                elif spec.shape == 'cylinder':
                    spawn_cfg = sim_utils.CylinderCfg(
                        radius=spec.radius,
                        height=spec.size[2],
                        axis='Z',
                        rigid_props=rigid_props,
                        mass_props=mass_props,
                        collision_props=col_props,
                        physics_material=obj_mat,
                        visual_material=vis_mat,
                    )
                else:
                    raise ValueError(f'Unsupported shape {spec.shape!r} for {spec.name}')

            self.objects[spec.name] = RigidObject(RigidObjectCfg(
                prim_path=spec.prim_path,
                spawn=spawn_cfg,
                init_state=RigidObjectCfg.InitialStateCfg(pos=spec.park_pos),
            ))

    @property
    def target(self):
        return self.objects[self.active_target_name]

    @property
    def occluder(self):
        return self.objects.get('barrier_tall')

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        st = self.objects[name].data.root_state_w[0].detach().cpu().numpy()
        return st[:3].copy(), st[3:7].copy()

    def resting_z(self, name: str) -> float:
        spec = self.specs[name]
        support_h = float(getattr(self.cfg, 'support_height_m', self.cfg.shelf_floor_height))
        return float(support_h + spec.half_height + self.cfg.spawn_clearance_m)

    def reset(
        self,
        *,
        target_pose=None,
        occluder_pose=None,
        active_target: str | None = None,
        object_poses: dict[str, tuple] | None = None,
    ):
        """事务式重置全部刚体：先完整校验全部名称与位姿合法性，任何错误均在首次写入与目标切换前拒绝；未指定对象自动停放。"""
        # --- 阶段 1：全量无副作用校验（绝不提前修改 active_target_name 或写入任何刚体） ---
        next_active_target = self.active_target_name
        if active_target is not None:
            if not isinstance(active_target, str) or active_target not in self.objects:
                raise KeyError(f'Unknown active_target {active_target!r}; available: {sorted(self.objects)}')
            next_active_target = active_target

        pose_map: dict[str, Any] = {}
        if object_poses is not None:
            if not isinstance(object_poses, Mapping):
                raise ValueError(f'object_poses must be a mapping, got {type(object_poses).__name__}.')
            unknown_names = [k for k in object_poses.keys() if not isinstance(k, str) or k not in self.objects]
            if unknown_names:
                raise ValueError(
                    f'Unknown object name(s) in object_poses: {unknown_names!r}; available: {sorted(self.objects)}.'
                )
            pose_map.update(object_poses)

        if target_pose is not None:
            pose_map[next_active_target] = target_pose
        if occluder_pose is not None:
            if 'barrier_tall' not in self.objects:
                raise ValueError(
                    f"occluder_pose was provided but scene has no 'barrier_tall' object; available: {sorted(self.objects)}."
                )
            pose_map['barrier_tall'] = occluder_pose

        validated_poses: dict[str, list[float]] = {}
        for name in self.objects:
            raw_pose = pose_map.get(name, self.specs[name].park_pos)
            validated_poses[name] = _validate_pose_7d(name, raw_pose)

        # --- 阶段 2：全量校验通过后再统一提交状态 ---
        self.active_target_name = next_active_target
        for name, obj in self.objects.items():
            state = obj.data.default_root_state.clone()
            state[:, :7] = state.new_tensor([validated_poses[name]])
            state[:, 7:] = 0.0
            obj.write_root_state_to_sim(state)
            obj.reset()
            obj.update(0.0)

    def update(self, dt: float) -> None:
        for obj in self.objects.values():
            obj.update(dt)

    def collision_body_poses(self) -> dict[str, np.ndarray]:
        from mobile_manipulator.scene.collision_geometry import pose_matrix

        poses = {}
        for obj in self.objects.values():
            st = obj.data.root_state_w[0].detach().cpu().numpy()
            prim_name = obj.cfg.prim_path.rsplit('/', 1)[-1]
            poses[prim_name] = pose_matrix(st[:3], st[3:7])
        return poses


def build_scene_for_runtime(stage: Any, scene_cfg: Any):
    """按场景配置类型构造运行时场景对象：正式路径零历史 TabletopScene/MultiObjectTableScene 依赖。"""
    if scene_cfg is None:
        return EmptyScene(stage, None)
    if hasattr(scene_cfg, 'static_part_specs') and hasattr(scene_cfg, 'objects'):
        return WorkcellScene(stage, scene_cfg)
    # 仅在显式传入历史回放配置对象时，按需延迟加载 scene.legacy 构建器
    cfg_type = type(scene_cfg).__name__
    if cfg_type == 'MultiObjectTableSceneCfg':
        from mobile_manipulator.scene.legacy.multi_object_scene import MultiObjectTableScene
        return MultiObjectTableScene(stage, scene_cfg)
    if cfg_type == 'TabletopSceneCfg':
        from mobile_manipulator.scene.legacy.tabletop_scene import TabletopScene
        return TabletopScene(stage, scene_cfg)
    raise TypeError(f'Unsupported scene config type: {cfg_type}')


def reset_scene_for_runtime(
    scene: Any,
    *,
    target_pose=None,
    occluder_pose=None,
    active_target=None,
    object_poses=None,
) -> None:
    """统一场景重置分发（无需在 SimulationRuntime 中导入历史场景类做 isinstance 判断）。"""
    if isinstance(scene, EmptyScene) or getattr(scene, 'cfg', None) is None:
        scene.reset()
        return
    if hasattr(scene, 'objects') and isinstance(scene.objects, dict):
        scene.reset(
            target_pose=target_pose,
            occluder_pose=occluder_pose,
            active_target=active_target,
            object_poses=object_poses,
        )
        return
    scene.reset(target_pose=target_pose, occluder_pose=occluder_pose)


__all__ = [
    'EmptyScene',
    'WorkcellScene',
    'build_scene_for_runtime',
    'reset_scene_for_runtime',
]
