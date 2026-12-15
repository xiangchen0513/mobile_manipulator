"""M2+ 多物体 50 cm 桌面场景（支持纸盒、圆柱罐头、非透明水瓶及可选遮挡物与场景 B 顶板）。

与现有 TabletopScene 完全解耦，不修改 M0 任何历史预设；
遵循与 TabletopScene 一致的 reset() / update() / collision_body_poses() / entity_roles 契约，
可直接被 SimulationRuntime 加载。
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SceneObjectSpec:
    """场景内可抓取或遮挡刚体的几何与物理规格（SI 单位）。"""
    name: str
    shape: str                              # 'cuboid' | 'cylinder'
    size: tuple[float, float, float]        # cuboid: (dx, dy, dz); cylinder: (diameter, diameter, height)
    mass: float
    color: tuple[float, float, float]
    park_pos: tuple[float, float, float]    # 非激活时的停放位置（远离桌面操作区）
    static_friction: float = 0.85
    dynamic_friction: float = 0.80
    restitution: float = 0.0
    is_obstacle: bool = False

    @property
    def prim_path(self) -> str:
        prefix = 'Obs' if self.is_obstacle else 'Obj'
        return f'/World/Scene/{prefix}_{self.name}'

    @property
    def half_height(self) -> float:
        return 0.5 * self.size[2]

    @property
    def radius(self) -> float:
        return 0.5 * self.size[0]


# M2A 第一阶段 3 种标准刚体（适配平行夹爪 88 mm 开口与 10 N 驱动力）+ 1 个可移动遮挡块
EXP03A_DEFAULT_OBJECTS: tuple[SceneObjectSpec, ...] = (
    SceneObjectSpec(
        name='box',
        shape='cuboid',
        size=(0.076, 0.056, 0.090),   # 深 7.6 cm (X), 窄夹持宽 5.6 cm (Y), 高 9.0 cm (Z)
        mass=0.12,
        color=(0.76, 0.58, 0.36),     # 瓦楞纸盒色
        park_pos=(1.42, -0.68, 0.547),
    ),
    SceneObjectSpec(
        name='can',
        shape='cylinder',
        size=(0.062, 0.062, 0.105),   # 直径 6.2 cm, 高 10.5 cm
        mass=0.14,
        color=(0.82, 0.18, 0.16),     # 红色罐头
        park_pos=(1.42, -0.56, 0.555),
    ),
    SceneObjectSpec(
        name='bottle',
        shape='cylinder',
        size=(0.058, 0.058, 0.165),   # 直径 5.8 cm, 高 16.5 cm（高重心水瓶）
        mass=0.16,
        color=(0.12, 0.55, 0.72),     # 蓝绿色不透明水瓶
        park_pos=(1.42, -0.44, 0.585),
    ),
    SceneObjectSpec(
        name='barrier',
        shape='cuboid',
        size=(0.050, 0.090, 0.160),   # 16 cm 高遮挡挡板（测试简单遮挡绕障）
        mass=0.35,
        color=(0.28, 0.32, 0.42),
        park_pos=(1.42, 0.68, 0.582),
        is_obstacle=True,
    ),
)


@dataclass(frozen=True)
class MultiObjectTableSceneCfg:
    """50 cm 桌面多物体场景配置（与 experiment1_table50 桌板/桌腿尺寸完全一致）。"""
    table_height: float = 0.50
    table_width: float = 1.60
    table_depth: float = 0.60
    tabletop_thickness: float = 0.02
    table_front_edge_x: float = 0.90
    table_center_y: float = 0.0
    leg_width: float = 0.04
    leg_inset: float = 0.04
    static_friction: float = 0.75
    dynamic_friction: float = 0.70
    restitution: float = 0.0
    table_path: str = '/World/Scene/Table'
    objects: tuple[SceneObjectSpec, ...] = EXP03A_DEFAULT_OBJECTS
    default_target_name: str = 'box'
    shelf_clearance_m: float | None = None  # 预留场景 B 上方顶板净空（M2A 为 None）
    shelf_thickness_m: float = 0.02
    spawn_clearance_m: float = 0.002

    @property
    def target_path(self) -> str:
        return self.spec(self.default_target_name).prim_path

    @property
    def table_center(self) -> tuple[float, float, float]:
        return (
            self.table_front_edge_x + self.table_depth / 2.0,
            self.table_center_y,
            self.table_height - self.tabletop_thickness / 2.0,
        )

    def spec(self, name: str) -> SceneObjectSpec:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(f'Unknown object {name!r}; available: {[o.name for o in self.objects]}')

    @property
    def entity_roles(self) -> tuple[tuple[str, str], ...]:
        entries = [(self.table_path, 'Fixture')]
        if self.shelf_clearance_m is not None:
            entries.append(('/World/Scene/ShelfTop', 'Fixture'))
        for spec in self.objects:
            entries.append((spec.prim_path, 'Object'))
        return tuple(entries)


class MultiObjectTableScene:
    """在 Isaac Sim stage 上生成 50 cm 桌面 + 多刚体（Cuboid/Cylinder），支持按名称动态切换激活目标。"""

    def __init__(self, stage, cfg: MultiObjectTableSceneCfg):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom

        self.cfg = cfg
        self.objects: dict[str, RigidObject] = {}
        self.specs: dict[str, SceneObjectSpec] = {s.name: s for s in cfg.objects}
        self.active_target_name: str = cfg.default_target_name

        UsdGeom.Xform.Define(stage, '/World/Scene')
        UsdGeom.Xform.Define(stage, cfg.table_path)
        table_mat = sim_utils.RigidBodyMaterialCfg(
            static_friction=cfg.static_friction,
            dynamic_friction=cfg.dynamic_friction,
            restitution=cfg.restitution,
        )

        def static_box(path, size, position, color=(0.48, 0.32, 0.18)):
            box = sim_utils.CuboidCfg(
                size=size,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=table_mat,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            box.func(path, box, translation=position)

        # 50 cm 桌板与四根桌腿
        static_box(
            cfg.table_path + '/Top',
            (cfg.table_depth, cfg.table_width, cfg.tabletop_thickness),
            cfg.table_center,
        )
        leg_height = cfg.table_height - cfg.tabletop_thickness
        offset = cfg.leg_inset + cfg.leg_width / 2.0
        for i, x in enumerate((
            cfg.table_front_edge_x + offset,
            cfg.table_front_edge_x + cfg.table_depth - offset,
        )):
            for j, y in enumerate((
                cfg.table_center_y - cfg.table_width / 2.0 + offset,
                cfg.table_center_y + cfg.table_width / 2.0 - offset,
            )):
                static_box(
                    f'{cfg.table_path}/Leg_{i}_{j}',
                    (cfg.leg_width, cfg.leg_width, leg_height),
                    (x, y, leg_height / 2.0),
                )

        # 可选场景 B 顶板（M2A 不启用）
        if cfg.shelf_clearance_m is not None:
            shelf_z = cfg.table_height + cfg.shelf_clearance_m + cfg.shelf_thickness_m / 2.0
            static_box(
                '/World/Scene/ShelfTop',
                (cfg.table_depth, cfg.table_width, cfg.shelf_thickness_m),
                (cfg.table_center[0], cfg.table_center_y, shelf_z),
                color=(0.55, 0.55, 0.58),
            )

        # 生成全部多形状刚体
        for spec in cfg.objects:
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
            vis_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color)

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
        return self.objects.get('barrier')

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """返回刚体世界位置 (3,) 与四元数 wxyz (4,)。"""
        st = self.objects[name].data.root_state_w[0].detach().cpu().numpy()
        return st[:3].copy(), st[3:7].copy()

    def resting_z(self, name: str) -> float:
        spec = self.specs[name]
        return float(self.cfg.table_height + spec.half_height + self.cfg.spawn_clearance_m)

    def reset(
        self,
        *,
        target_pose=None,
        occluder_pose=None,
        active_target: str | None = None,
        object_poses: dict[str, tuple] | None = None,
    ):
        """重置所有物体：未指定位姿的物体自动停放至 park_pos，避免干扰当前测试。"""
        if active_target is not None:
            if active_target not in self.objects:
                raise KeyError(f'Unknown active_target {active_target!r}')
            self.active_target_name = active_target

        pose_map = dict(object_poses or {})
        if target_pose is not None:
            pose_map[self.active_target_name] = target_pose
        if occluder_pose is not None and 'barrier' in self.objects:
            pose_map['barrier'] = occluder_pose

        for name, obj in self.objects.items():
            state = obj.data.default_root_state.clone()
            pose = pose_map.get(name, self.specs[name].park_pos)
            vals = list(pose)
            if len(vals) == 3:
                state[:, :3] = state.new_tensor([vals])
                state[:, 3:7] = state.new_tensor([[1.0, 0.0, 0.0, 0.0]])
            elif len(vals) == 7:
                state[:, :7] = state.new_tensor([vals])
            else:
                raise ValueError(f'Expected 3D pos or 7D [x,y,z,qw,qx,qy,qz] for {name}, got len={len(vals)}')
            state[:, 7:] = 0.0
            obj.write_root_state_to_sim(state)
            obj.reset()
            obj.update(0.0)

    def update(self, dt: float):
        for obj in self.objects.values():
            obj.update(dt)

    def collision_body_poses(self) -> dict[str, np.ndarray]:
        from .collision_geometry import pose_matrix
        poses = {}
        for obj in self.objects.values():
            st = obj.data.root_state_w[0].detach().cpu().numpy()
            prim_name = obj.cfg.prim_path.rsplit('/', 1)[-1]
            poses[prim_name] = pose_matrix(st[:3], st[3:7])
        return poses
