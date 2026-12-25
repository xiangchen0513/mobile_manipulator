"""历史单层货架与兼容一体化货架配置（权威正式两族实现已拆分为 `scene/open_table/` 与 `scene/constrained_shelf/`）。

说明：
- 内置 8 实例物体清单权威来源已迁移至 `scene/shared/assets.py::BUILTIN_OBJECT_SPECS`；
  本模块保留 `EXP03C_DEFAULT_OBJECTS` 仅作历史脚本兼容别名；
- `UnifiedShelfSceneCfg` 保留对历史 M2C/M2D `single_tier_legacy`（`exp03c_shelf*`）的逐毫米复现能力，
  同时执行严格输入校验（拒绝未知 `rack_style`、拒绝三层货架 `include_ceiling=False`、拒绝非法尺寸/字符串布尔/缺失目标），
  并将 `open_table` 与 `three_tier_warehouse` 静态几何委派至两族唯一几何生成器，绝不维护第二套重复盒计算；
- `UnifiedShelfScene` 直接复用 `scene/shared/builder.py::WorkcellScene`。
"""
from __future__ import annotations

from dataclasses import dataclass

from mobile_manipulator.scene.constrained_shelf.geometry import build_constrained_shelf_static_parts
from mobile_manipulator.scene.object_specs import SceneObjectSpec, ShelfObjectSpec
from mobile_manipulator.scene.open_table.geometry import build_open_table_static_parts
from mobile_manipulator.scene.shared.assets import BUILTIN_OBJECT_SPECS, SHOULDERED_BOTTLE_USD
from mobile_manipulator.scene.shared.builder import WorkcellScene
from mobile_manipulator.scene.shared.workcell import (
    WorkcellGeometry,
    validate_color_rgb,
    validate_nonneg_finite,
    validate_objects_and_default_target,
    validate_positive_finite,
    validate_prim_path,
    validate_strict_bool,
)
from mobile_manipulator.scene.shared.workspace import MappingWorkspaceSpec, derive_mapping_workspace_from_scene

# 兼容别名：权威定义位于 mobile_manipulator/scene/shared/assets.py::BUILTIN_OBJECT_SPECS
EXP03C_DEFAULT_OBJECTS: tuple[ShelfObjectSpec, ...] = BUILTIN_OBJECT_SPECS

VALID_RACK_STYLES: frozenset[str] = frozenset({
    'single_tier_legacy',
    'three_tier_warehouse',
    'open_table',
})


@dataclass(frozen=True)
class UnifiedShelfSceneCfg:
    """独立一体化货架配置（SI 单位；支持历史单层 `single_tier_legacy` 及受校验的正式两族结构）。"""

    shelf_floor_height: float = 0.50
    shelf_clearance_m: float = 0.35
    shelf_inner_width: float = 0.96
    shelf_depth: float = 0.45
    shelf_front_edge_x: float = 0.90
    shelf_center_y: float = 0.0
    panel_thickness: float = 0.02
    post_width: float = 0.035
    include_side_walls: bool = True
    include_back_wall: bool = True
    include_ceiling: bool = True
    rack_style: str = 'single_tier_legacy'
    tier1_floor_height: float = 0.10
    tier1_front_recess_m: float = 0.012
    tier3_clearance_m: float = 0.38
    shelf_color: tuple[float, float, float] = (0.74, 0.75, 0.77)
    frame_color: tuple[float, float, float] = (0.24, 0.27, 0.31)
    enable_indoor_lighting: bool = False
    enable_shelf_led_strip: bool = False
    static_friction: float = 0.75
    dynamic_friction: float = 0.70
    restitution: float = 0.0
    shelf_path: str = '/World/Scene/Shelf'
    objects: tuple[ShelfObjectSpec, ...] = BUILTIN_OBJECT_SPECS
    default_target_name: str = 'bottle'
    spawn_clearance_m: float = 0.002

    def __post_init__(self) -> None:
        if not isinstance(self.rack_style, str) or self.rack_style not in VALID_RACK_STYLES:
            raise ValueError(
                f'Invalid rack_style {self.rack_style!r}; valid choices: {sorted(VALID_RACK_STYLES)}. '
                'Unknown rack_style is strictly rejected (no fallback to single_tier_legacy).'
            )
        geom = self.workcell_geometry
        validate_positive_finite(self.shelf_clearance_m, 'shelf_clearance_m')
        validate_strict_bool(self.include_side_walls, 'include_side_walls')
        validate_strict_bool(self.include_back_wall, 'include_back_wall')
        inc_ceil = validate_strict_bool(self.include_ceiling, 'include_ceiling')
        validate_strict_bool(self.enable_indoor_lighting, 'enable_indoor_lighting')
        validate_strict_bool(self.enable_shelf_led_strip, 'enable_shelf_led_strip')
        validate_color_rgb(self.shelf_color, 'shelf_color')
        validate_color_rgb(self.frame_color, 'frame_color')
        validate_nonneg_finite(self.static_friction, 'static_friction')
        validate_nonneg_finite(self.dynamic_friction, 'dynamic_friction')
        validate_nonneg_finite(self.restitution, 'restitution')
        validate_nonneg_finite(self.spawn_clearance_m, 'spawn_clearance_m')
        validate_prim_path(self.shelf_path, 'shelf_path')
        validate_objects_and_default_target(self.objects, self.default_target_name)
        if self.rack_style == 'three_tier_warehouse':
            if not inc_ceil:
                raise ValueError(
                    "rack_style='three_tier_warehouse' rejects include_ceiling=False because the Tier-2 Ceiling "
                    "structurally supports Tier 3. Use 'open_table_50' when no ceiling is desired."
                )
            _ = build_constrained_shelf_static_parts(
                geom,
                clearance_m=self.shelf_clearance_m,
                include_side_walls=self.include_side_walls,
                include_back_wall=self.include_back_wall,
                include_ceiling=self.include_ceiling,
                tier1_floor_height_m=self.tier1_floor_height,
                tier1_front_recess_m=self.tier1_front_recess_m,
                tier3_clearance_m=self.tier3_clearance_m,
                root_path=self.shelf_path,
            )

    @property
    def workcell_geometry(self) -> WorkcellGeometry:
        return WorkcellGeometry(
            support_height_m=self.shelf_floor_height,
            width_m=self.shelf_inner_width,
            depth_m=self.shelf_depth,
            front_edge_x_m=self.shelf_front_edge_x,
            center_y_m=self.shelf_center_y,
            panel_thickness_m=self.panel_thickness,
            post_width_m=self.post_width,
        )

    # 中性工作区只读别名
    @property
    def support_height_m(self) -> float:
        return self.shelf_floor_height

    @property
    def width_m(self) -> float:
        return self.shelf_inner_width

    @property
    def depth_m(self) -> float:
        return self.shelf_depth

    @property
    def front_edge_x_m(self) -> float:
        return self.shelf_front_edge_x

    @property
    def center_y_m(self) -> float:
        return self.shelf_center_y

    @property
    def clearance_m(self) -> float | None:
        return None if self.rack_style == 'open_table' else self.shelf_clearance_m

    @property
    def root_path(self) -> str:
        return self.shelf_path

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

    def static_part_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], str], ...]:
        """单一几何与材质角色源：返回全部带碰撞体的静态部件 (prim_path, size_xyz, center_xyz, mat_role)。"""
        if self.rack_style == 'open_table':
            return tuple(
                p.as_part_tuple()
                for p in build_open_table_static_parts(self.workcell_geometry, root_path=self.shelf_path)
            )
        if self.rack_style == 'three_tier_warehouse':
            return tuple(
                p.as_part_tuple()
                for p in build_constrained_shelf_static_parts(
                    self.workcell_geometry,
                    clearance_m=self.shelf_clearance_m,
                    include_side_walls=self.include_side_walls,
                    include_back_wall=self.include_back_wall,
                    include_ceiling=self.include_ceiling,
                    tier1_floor_height_m=self.tier1_floor_height,
                    tier1_front_recess_m=self.tier1_front_recess_m,
                    tier3_clearance_m=self.tier3_clearance_m,
                    root_path=self.shelf_path,
                )
            )
        if self.rack_style != 'single_tier_legacy':
            raise ValueError(f'Unsupported rack_style {self.rack_style!r}')

        # 历史 M2C/M2D single_tier_legacy（与冻结版本逐毫米一致）
        cx = self.shelf_front_edge_x + 0.5 * self.shelf_depth
        cy = self.shelf_center_y
        pt = self.panel_thickness
        outer_w = self.shelf_inner_width + 2.0 * pt
        floor_cz = self.shelf_floor_height - 0.5 * pt
        ceil_cz = self.ceiling_bottom_z + 0.5 * pt
        parts: list[tuple[str, tuple[float, float, float], tuple[float, float, float], str]] = [
            (f'{self.shelf_path}/Floor', (self.shelf_depth, outer_w, pt), (cx, cy, floor_cz), 'panel'),
            (f'{self.shelf_path}/Ceiling', (self.shelf_depth, outer_w, pt), (cx, cy, ceil_cz), 'panel'),
        ]
        if self.include_side_walls:
            wall_h = self.shelf_clearance_m
            wall_cz = self.shelf_floor_height + 0.5 * wall_h
            for side_name, sign in (('LeftWall', +1.0), ('RightWall', -1.0)):
                wy = cy + sign * (0.5 * self.shelf_inner_width + 0.5 * pt)
                parts.append((
                    f'{self.shelf_path}/{side_name}',
                    (self.shelf_depth, pt, wall_h),
                    (cx, wy, wall_cz),
                    'panel',
                ))
        if self.include_back_wall:
            back_h = self.shelf_clearance_m + 2.0 * pt
            back_cz = self.shelf_floor_height - pt + 0.5 * back_h
            back_x = self.shelf_back_x + 0.5 * pt
            parts.append((
                f'{self.shelf_path}/BackWall',
                (pt, outer_w, back_h),
                (back_x, cy, back_cz),
                'panel',
            ))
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
            parts.append((f'{self.shelf_path}/{tag}', (pw, pw, leg_h), (px, py, 0.5 * leg_h), 'panel'))
        parts.append((
            f'{self.shelf_path}/LowerRearTie',
            (pw, outer_w - 2.0 * pw, pw),
            (post_x_back, cy, 0.14),
            'panel',
        ))
        for tag, sign in (('LowerLeftTie', +1.0), ('LowerRightTie', -1.0)):
            parts.append((
                f'{self.shelf_path}/{tag}',
                (self.shelf_depth - 2.0 * pw, pw, pw),
                (cx, cy + sign * post_y_half, 0.14),
                'panel',
            ))
        return tuple(parts)

    def static_box_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...]:
        """单一几何参数源：返回货架全部静态碰撞部件 (prim_path, size_xyz, center_xyz)。"""
        return tuple((p, sz, ctr) for p, sz, ctr, _ in self.static_part_specs())

    @property
    def entity_roles(self) -> tuple[tuple[str, str], ...]:
        entries = [(self.shelf_path, 'Fixture')]
        for spec in self.objects:
            entries.append((spec.prim_path, 'Object'))
        return tuple(entries)

    def mapping_workspace(self) -> MappingWorkspaceSpec:
        return derive_mapping_workspace_from_scene(self, scene_id=self.rack_style)


# 单一实现复用
UnifiedShelfScene = WorkcellScene

__all__ = [
    'BUILTIN_OBJECT_SPECS',
    'EXP03C_DEFAULT_OBJECTS',
    'SHOULDERED_BOTTLE_USD',
    'SceneObjectSpec',
    'ShelfObjectSpec',
    'UnifiedShelfScene',
    'UnifiedShelfSceneCfg',
    'VALID_RACK_STYLES',
]
