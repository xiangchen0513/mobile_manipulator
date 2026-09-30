"""Deterministic scene presets. SI units; no task or controller parameters."""
from dataclasses import dataclass


@dataclass(frozen=True)
class OccluderCfg:
    # x depth, y width, z height; only occlusion40 adds this fixed collider.
    size: tuple[float, float, float] = (.045, .08, .12)
    position: tuple[float, float, float] = (.95, .04, .46)
    path: str = '/World/Scene/Occluder'
    diffuse_color: tuple[float, float, float] = (.08, .25, .65)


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

    @property
    def table_center(self):
        return (self.table_front_edge_x + self.table_depth / 2,
                self.table_center_y, self.table_height - self.tabletop_thickness / 2)

    @property
    def target_position(self):
        return (self.table_front_edge_x + self.target_depth_from_front_edge,
                self.table_center_y + self.target_y_offset,
                self.table_height + self.target_size[2] / 2 + self.target_clearance)


SCENE_NAMES = ('empty', 'tabletop40', 'occlusion40')


def get_scene_cfg(name):
    if name == 'empty':
        return None
    if name == 'tabletop40':
        return TabletopSceneCfg()
    if name == 'occlusion40':
        return TabletopSceneCfg(occluder=OccluderCfg())
    raise ValueError(f'Unknown scene {name!r}; choose from {SCENE_NAMES}')
