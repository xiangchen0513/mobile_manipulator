"""M2C+ 独立一体化同色受限货架场景与丰富物体资产库（与旧开放桌面及 M2A.5 临时货架完全独立）。

设计目标：
1. 一体化同色独立货架结构（不再在旧木桌上加悬空板）：
   - 统一中性浅灰哑光材质（diffuse_color 一致），包含操作层底板（50 cm）、顶板（35 cm 主净空 / 30 cm 压力层）、
     可配置左右侧壁、背板、四根立柱及后下横梁；
   - 货架底部前侧完全净空（0..48 cm，立柱间距 ~1.00 m >> 底盘轮宽 0.52 m），保证底盘可安全接近至 x<=0.635 m；
   - 通过 static_box_specs() 作为单一几何参数源，同时驱动 USD 舞台生成与 UsdCollisionValidator 静态碰撞体构造。
2. 丰富物体实例库（支持“保同物体新布局/新深度/新遮挡、争同类别新实例”）：
   - bottle 类别：带真实瓶肩/瓶颈/瓶盖的复合刚体水瓶（shouldered_bottle.usda）+ 细长圆柱水瓶 bottle_slim；
   - box 类别：标准纸盒 box + 窄高纸盒 box_tall；
   - can 类别：标准罐头 can + 宽矮罐头 can_wide；
   - barrier 障碍物类别：高挡板 barrier_tall + 宽挡板 barrier_wide（且任意非目标物体亦可作为真实日常杂物遮挡）。
3. 闲置非激活物体严格停放于机器人后方（x = -2.50 m 地面），100% 移出腕部相机视锥，杜绝画面边缘污染。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from mobile_manipulator.scene.multi_object_scene import SceneObjectSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
SHOULDERED_BOTTLE_USD = _REPO_ROOT / 'description' / 'objects' / 'shouldered_bottle.usda'


@dataclass(frozen=True)
class ShelfObjectSpec(SceneObjectSpec):
    """扩展刚体规格：支持语义类别映射（同类多实例）与可选复合 USD 资产路径（如带瓶肩水瓶）。"""
    semantic_class: str = ''                # 'box' | 'can' | 'bottle' | 'barrier'
    usd_path: str | None = None             # 非 None 时通过 UsdFileCfg 加载复合刚体资产

    @property
    def resolved_semantic_class(self) -> str:
        if self.semantic_class:
            return self.semantic_class
        return 'barrier' if self.is_obstacle else self.name.split('_', 1)[0]


# M2C+ 8 实例丰富物体目录（全部闲置物体停放于 x=-2.50 m 机器人后方地面，完全不可见）
EXP03C_DEFAULT_OBJECTS: tuple[ShelfObjectSpec, ...] = (
    # 1) 带真实瓶肩/瓶颈/瓶盖水瓶（bottle 类主实例）
    ShelfObjectSpec(
        name='bottle',
        shape='cylinder',
        size=(0.058, 0.058, 0.165),
        mass=0.16,
        color=(0.14, 0.52, 0.72),
        park_pos=(-2.50, -1.20, 0.085),
        semantic_class='bottle',
        usd_path=str(SHOULDERED_BOTTLE_USD),
    ),
    # 2) 细长圆柱水瓶（bottle 类同类别新实例）
    ShelfObjectSpec(
        name='bottle_slim',
        shape='cylinder',
        size=(0.054, 0.054, 0.170),
        mass=0.15,
        color=(0.16, 0.62, 0.56),
        park_pos=(-2.50, -0.85, 0.088),
        semantic_class='bottle',
    ),
    # 3) 标准纸盒（box 类主实例）
    ShelfObjectSpec(
        name='box',
        shape='cuboid',
        size=(0.076, 0.056, 0.095),
        mass=0.12,
        color=(0.76, 0.58, 0.36),
        park_pos=(-2.50, -0.50, 0.050),
        semantic_class='box',
    ),
    # 4) 窄高纸盒（box 类同类别新实例）
    ShelfObjectSpec(
        name='box_tall',
        shape='cuboid',
        size=(0.066, 0.052, 0.135),
        mass=0.14,
        color=(0.80, 0.64, 0.30),
        park_pos=(-2.50, -0.15, 0.070),
        semantic_class='box',
    ),
    # 5) 标准罐头（can 类主实例）
    ShelfObjectSpec(
        name='can',
        shape='cylinder',
        size=(0.062, 0.062, 0.108),
        mass=0.14,
        color=(0.82, 0.20, 0.18),
        park_pos=(-2.50, 0.20, 0.056),
        semantic_class='can',
    ),
    # 6) 宽矮罐头（can 类同类别新实例）
    ShelfObjectSpec(
        name='can_wide',
        shape='cylinder',
        size=(0.068, 0.068, 0.088),
        mass=0.15,
        color=(0.86, 0.38, 0.16),
        park_pos=(-2.50, 0.55, 0.046),
        semantic_class='can',
    ),
    # 7) 高遮挡块（barrier 类）
    ShelfObjectSpec(
        name='barrier_tall',
        shape='cuboid',
        size=(0.050, 0.095, 0.170),
        mass=0.40,
        color=(0.26, 0.30, 0.38),
        park_pos=(-2.50, 0.90, 0.088),
        is_obstacle=True,
        semantic_class='barrier',
    ),
    # 8) 宽中位遮挡块（barrier 类）
    ShelfObjectSpec(
        name='barrier_wide',
        shape='cuboid',
        size=(0.048, 0.145, 0.125),
        mass=0.45,
        color=(0.32, 0.35, 0.41),
        park_pos=(-2.50, 1.25, 0.065),
        is_obstacle=True,
        semantic_class='barrier',
    ),
)


@dataclass(frozen=True)
class UnifiedShelfSceneCfg:
    """独立一体化同色货架配置（SI 单位）。"""
    shelf_floor_height: float = 0.50         # 操作层底板上表面高度（与 M1/M2A.5 一致）
    shelf_clearance_m: float = 0.35          # 操作层内部净空（0.35 m 主场景 / 0.30 m 压力层）
    shelf_inner_width: float = 0.96          # 内部可用宽度 Y ∈ [-0.48, +0.48] m
    shelf_depth: float = 0.45                # 货架深度 X ∈ [0.90, 1.35] m
    shelf_front_edge_x: float = 0.90         # 货架前沿 X
    shelf_center_y: float = 0.0
    panel_thickness: float = 0.02            # 底板/顶板/侧壁/背板统一板厚
    post_width: float = 0.035                # 四角立柱截面边长
    include_side_walls: bool = True          # 可配置左右侧壁（关闭时可用于无侧壁消融）
    include_back_wall: bool = True           # 可配置背板
    shelf_color: tuple[float, float, float] = (0.74, 0.75, 0.77)  # 统一中性浅灰哑光工业货架色
    static_friction: float = 0.75
    dynamic_friction: float = 0.70
    restitution: float = 0.0
    shelf_path: str = '/World/Scene/Shelf'
    objects: tuple[ShelfObjectSpec, ...] = EXP03C_DEFAULT_OBJECTS
    default_target_name: str = 'bottle'
    spawn_clearance_m: float = 0.002

    # 兼容 SimulationRuntime 与现有工具的只读属性别名
    @property
    def table_height(self) -> float:
        return self.shelf_floor_height

    @property
    def table_front_edge_x(self) -> float:
        return self.shelf_front_edge_x

    @property
    def table_depth(self) -> float:
        return self.shelf_depth

    @property
    def table_width(self) -> float:
        return self.shelf_inner_width + 2.0 * self.panel_thickness

    @property
    def table_center_y(self) -> float:
        return self.shelf_center_y

    @property
    def table_path(self) -> str:
        return self.shelf_path

    @property
    def target_path(self) -> str:
        return self.spec(self.default_target_name).prim_path

    @property
    def ceiling_bottom_z(self) -> float:
        return self.shelf_floor_height + self.shelf_clearance_m

    @property
    def ceiling_top_z(self) -> float:
        return self.ceiling_bottom_z + self.panel_thickness

    @property
    def shelf_back_x(self) -> float:
        return self.shelf_front_edge_x + self.shelf_depth

    def spec(self, name: str) -> ShelfObjectSpec:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(f'Unknown object {name!r}; available: {[o.name for o in self.objects]}')

    def static_box_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...]:
        """单一几何参数源：返回货架全部静态部件 (prim_path, size_xyz, center_xyz)。"""
        cx = self.shelf_front_edge_x + 0.5 * self.shelf_depth
        cy = self.shelf_center_y
        pt = self.panel_thickness
        outer_w = self.shelf_inner_width + 2.0 * pt
        floor_cz = self.shelf_floor_height - 0.5 * pt
        ceil_cz = self.ceiling_bottom_z + 0.5 * pt
        parts: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
            # 操作层底板与顶板
            (f'{self.shelf_path}/Floor', (self.shelf_depth, outer_w, pt), (cx, cy, floor_cz)),
            (f'{self.shelf_path}/Ceiling', (self.shelf_depth, outer_w, pt), (cx, cy, ceil_cz)),
        ]

        # 可配置左右侧壁（夹在底板与顶板之间，与货架完全一体同色）
        if self.include_side_walls:
            wall_h = self.shelf_clearance_m
            wall_cz = self.shelf_floor_height + 0.5 * wall_h
            for side_name, sign in (('LeftWall', +1.0), ('RightWall', -1.0)):
                wy = cy + sign * (0.5 * self.shelf_inner_width + 0.5 * pt)
                parts.append((
                    f'{self.shelf_path}/{side_name}',
                    (self.shelf_depth, pt, wall_h),
                    (cx, wy, wall_cz),
                ))

        # 可配置背板（封住货架后侧，防止物体掉落并提供一致视觉背景）
        if self.include_back_wall:
            back_h = self.shelf_clearance_m + 2.0 * pt
            back_cz = self.shelf_floor_height - pt + 0.5 * back_h
            back_x = self.shelf_back_x + 0.5 * pt
            parts.append((
                f'{self.shelf_path}/BackWall',
                (pt, outer_w, back_h),
                (back_x, cy, back_cz),
            ))

        # 四根一体化立柱（从地面 z=0 贯穿至底板下方，保证货架立于地面且下前部留足轮距空间）
        leg_h = self.shelf_floor_height - pt
        pw = self.post_width
        post_x_front = self.shelf_front_edge_x + 0.5 * pw
        post_x_back = self.shelf_back_x - 0.5 * pw
        post_y_half = 0.5 * outer_w - 0.5 * pw
        for tag, px, py in (
            ('Post_FL', post_x_front, cy + post_y_half),
            ('Post_FR', post_x_front, cy - post_y_half),
            ('Post_BL', post_x_back, cy + post_y_half),
            ('Post_BR', post_x_back, cy - post_y_half),
        ):
            parts.append((f'{self.shelf_path}/{tag}', (pw, pw, leg_h), (px, py, 0.5 * leg_h)))

        # 后下横梁（增强独立货架整体结构感，位于 x=1.33m 绝不干涉机器人底盘）
        parts.append((
            f'{self.shelf_path}/LowerRearTie',
            (pw, outer_w - 2.0 * pw, pw),
            (post_x_back, cy, 0.14),
        ))
        # 左右下侧横梁（进一步增强一体化货架外观，位于 y=±0.48 m 远离底盘）
        for tag, sign in (('LowerLeftTie', +1.0), ('LowerRightTie', -1.0)):
            parts.append((
                f'{self.shelf_path}/{tag}',
                (self.shelf_depth - 2.0 * pw, pw, pw),
                (cx, cy + sign * post_y_half, 0.14),
            ))
        return tuple(parts)

    @property
    def entity_roles(self) -> tuple[tuple[str, str], ...]:
        entries = [(self.shelf_path, 'Fixture')]
        for spec in self.objects:
            entries.append((spec.prim_path, 'Object'))
        return tuple(entries)


class UnifiedShelfScene:
    """在 Isaac Sim stage 上生成独立一体化同色货架与多实例刚体（支持复合 USD 资产与原语刚体）。"""

    def __init__(self, stage, cfg: UnifiedShelfSceneCfg):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom

        self.cfg = cfg
        self.stage = stage
        self.objects: dict[str, RigidObject] = {}
        self.specs: dict[str, ShelfObjectSpec] = {s.name: s for s in cfg.objects}
        self.active_target_name: str = cfg.default_target_name

        UsdGeom.Xform.Define(stage, '/World/Scene')
        UsdGeom.Xform.Define(stage, cfg.shelf_path)

        shelf_phys_mat = sim_utils.RigidBodyMaterialCfg(
            static_friction=cfg.static_friction,
            dynamic_friction=cfg.dynamic_friction,
            restitution=cfg.restitution,
        )
        shelf_vis_mat = sim_utils.PreviewSurfaceCfg(
            diffuse_color=cfg.shelf_color,
            roughness=0.65,
            metallic=0.05,
        )

        # 按单一几何源生成一体化同色货架全部部件
        for prim_path, size_xyz, center_xyz in cfg.static_box_specs():
            box_cfg = sim_utils.CuboidCfg(
                size=size_xyz,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=shelf_phys_mat,
                visual_material=shelf_vis_mat,
            )
            box_cfg.func(prim_path, box_cfg, translation=center_xyz)

        # 生成全部丰富物体实例（支持复合 USD 资产与原语刚体）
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
        return float(self.cfg.shelf_floor_height + spec.half_height + self.cfg.spawn_clearance_m)

    def reset(
        self,
        *,
        target_pose=None,
        occluder_pose=None,
        active_target: str | None = None,
        object_poses: dict[str, tuple] | None = None,
    ):
        """重置全部刚体：未指定位姿的物体自动停放至机器人后方地面（100% 移出视野）。"""
        if active_target is not None:
            if active_target not in self.objects:
                raise KeyError(f'Unknown active_target {active_target!r}')
            self.active_target_name = active_target

        pose_map = dict(object_poses or {})
        if target_pose is not None:
            pose_map[self.active_target_name] = target_pose
        if occluder_pose is not None and 'barrier_tall' in self.objects:
            pose_map['barrier_tall'] = occluder_pose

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
