"""Deterministic scene presets. SI units; no task or controller parameters."""
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class OccluderCfg:
    # x depth, y width, z height; position 为原有落桌布局，spawn 加微小净空。
    size: tuple[float, float, float] = (.045, .08, .12)
    position: tuple[float, float, float] = (.95, .04, .46)
    path: str = '/World/Scene/Occluder'
    diffuse_color: tuple[float, float, float] = (.08, .25, .65)
    density_kg_m3: float = 500.  # 轻木材等效密度假设，非实物标定；现有尺寸为 0.216 kg。
    initial_clearance: float = .002

    @property
    def mass(self):
        return math.prod(self.size) * self.density_kg_m3

    @property
    def spawn_position(self):
        return (*self.position[:2], self.position[2] + self.initial_clearance)


@dataclass(frozen=True)
class TabletopSceneCfg:
    # Only top height is frozen. Remaining geometry/materials are PROVISIONAL.
    table_height: float = .40  # upper surface above ground, NOT center height
    table_width: float = .80  # y
    table_depth: float = .60  # physical x extent, NOT target workspace depth
    tabletop_thickness: float = .04
    table_front_edge_x: float = .90
    table_center_y: float = 0.
    leg_width: float = .04
    leg_inset: float = .04  # outer leg face inset from tabletop perimeter
    target_size: tuple[float, float, float] = (.05, .05, .05)
    target_mass: float = .10
    target_depth_from_front_edge: float = .10  # target CENTER from front edge
    target_y_offset: float = 0.
    target_clearance: float = .002
    static_friction: float = .5
    dynamic_friction: float = .5
    restitution: float = 0.
    table_path: str = '/World/Scene/Table'
    target_path: str = '/World/Scene/Target'
    occluder: OccluderCfg | None = None
    # 仅 wide preset 提供中央任务几何 metadata；不自动限制 action/episode。
    task_region_y_min: float | None = None
    task_region_y_max: float | None = None

    @property
    def entity_roles(self):
        """任务语义声明；遮挡物为 Object，角色与颜色/动力学无关。"""
        entries = [(self.table_path, 'Fixture'), (self.target_path, 'Object')]
        if self.occluder is not None:
            entries.append((self.occluder.path, 'Object'))
        return tuple(entries)

    @property
    def table_center(self):
        return (self.table_front_edge_x + self.table_depth / 2,
                self.table_center_y, self.table_height - self.tabletop_thickness / 2)

    @property
    def target_position(self):
        return (self.table_front_edge_x + self.target_depth_from_front_edge,
                self.table_center_y + self.target_y_offset,
                self.table_height + self.target_size[2] / 2 + self.target_clearance)


SCENE_NAMES = ('empty', 'tabletop40', 'occlusion40', 'tabletop40_wide', 'occlusion40_wide',
               'experiment1_table50', 'exp03a_table50',
               'exp03a5_shelf25', 'exp03a5_shelf30', 'exp03a5_shelf35', 'exp03a5_shelf40', 'exp03a5_shelf45',
               'exp03c_shelf35', 'exp03c_shelf30', 'exp03c_shelf35_open',
               'exp04_rack35', 'exp04_rack30',
               'exp04_rack35_ycb', 'exp04_rack30_ycb', 'exp04_table50_ycb', 'exp04_rack35_mixed', 'exp04_table50_mixed')


def get_scene_cfg(name):
    if name in ('exp04_rack35_ycb', 'exp04_rack30_ycb', 'exp04_table50_ycb', 'exp04_rack35_mixed', 'exp04_table50_mixed'):
        from mobile_manipulator.assets.ycb_registry import build_ycb_shelf_object_specs
        from mobile_manipulator.scene.unified_shelf_scene import EXP03C_DEFAULT_OBJECTS, UnifiedShelfSceneCfg

        ycb_objs = build_ycb_shelf_object_specs(require_converted_usd=True)
        if name in ('exp04_table50_ycb', 'exp04_table50_mixed'):
            objs = (EXP03C_DEFAULT_OBJECTS + ycb_objs) if name == 'exp04_table50_mixed' else ycb_objs
            return UnifiedShelfSceneCfg(
                shelf_clearance_m=0.35,
                include_side_walls=False,
                include_back_wall=False,
                include_ceiling=False,
                rack_style='open_table',
                shelf_color=(0.76, 0.78, 0.80),
                frame_color=(0.24, 0.27, 0.31),
                enable_indoor_lighting=True,
                enable_shelf_led_strip=False,
                objects=objs,
                default_target_name=ycb_objs[0].name,
            )
        clr = 0.30 if name == 'exp04_rack30_ycb' else 0.35
        objs = (EXP03C_DEFAULT_OBJECTS + ycb_objs) if name == 'exp04_rack35_mixed' else ycb_objs
        return UnifiedShelfSceneCfg(
            shelf_clearance_m=clr,
            include_side_walls=True,
            include_back_wall=True,
            include_ceiling=True,
            rack_style='three_tier_warehouse',
            shelf_color=(0.76, 0.78, 0.80),
            frame_color=(0.24, 0.27, 0.31),
            enable_indoor_lighting=True,
            enable_shelf_led_strip=True,
            objects=objs,
            default_target_name=ycb_objs[0].name,
        )
    if name == 'exp04_rack35':
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
        return UnifiedShelfSceneCfg(
            shelf_clearance_m=0.35,
            include_side_walls=True,
            include_back_wall=True,
            rack_style='three_tier_warehouse',
            shelf_color=(0.76, 0.78, 0.80),
            frame_color=(0.24, 0.27, 0.31),
            enable_indoor_lighting=True,
            enable_shelf_led_strip=True,
        )
    if name == 'exp04_rack30':
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
        return UnifiedShelfSceneCfg(
            shelf_clearance_m=0.30,
            include_side_walls=True,
            include_back_wall=True,
            rack_style='three_tier_warehouse',
            shelf_color=(0.76, 0.78, 0.80),
            frame_color=(0.24, 0.27, 0.31),
            enable_indoor_lighting=True,
            enable_shelf_led_strip=True,
        )
    if name == 'exp03c_shelf35':
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
        return UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=True, include_back_wall=True)
    if name == 'exp03c_shelf30':
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
        return UnifiedShelfSceneCfg(shelf_clearance_m=0.30, include_side_walls=True, include_back_wall=True)
    if name == 'exp03c_shelf35_open':
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
        return UnifiedShelfSceneCfg(shelf_clearance_m=0.35, include_side_walls=False, include_back_wall=True)
    if name == 'exp03a_table50':
        from mobile_manipulator.scene.multi_object_scene import MultiObjectTableSceneCfg
        return MultiObjectTableSceneCfg()
    if name.startswith('exp03a5_shelf') and name[len('exp03a5_shelf'):].isdigit():
        from mobile_manipulator.scene.multi_object_scene import MultiObjectTableSceneCfg
        clr_cm = int(name[len('exp03a5_shelf'):])
        return MultiObjectTableSceneCfg(shelf_clearance_m=clr_cm / 100.0)
    if name == 'experiment1_table50':
        # 独立 immutable preset；50 表示桌板上表面高度，复用 wide 构造逻辑。
        cfg = replace(get_scene_cfg('occlusion40_wide'), table_height=.50, tabletop_thickness=.02)
        obstacle = cfg.occluder
        return replace(cfg, occluder=replace(obstacle, position=(
            *obstacle.position[:2], cfg.table_height + obstacle.size[2] / 2)))
    if name == 'empty':
        return None
    if name == 'tabletop40':
        return TabletopSceneCfg()
    if name == 'occlusion40':
        return TabletopSceneCfg(occluder=OccluderCfg())
    if name in ('tabletop40_wide', 'occlusion40_wide'):
        return TabletopSceneCfg(table_width=1.60,
            occluder=OccluderCfg() if name == 'occlusion40_wide' else None,
            task_region_y_min=-.30, task_region_y_max=.30)
    raise ValueError(f'Unknown scene {name!r}; choose from {SCENE_NAMES}')
