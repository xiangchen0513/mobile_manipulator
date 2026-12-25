"""正式研究环境 2：50 cm 操作层受限货架配置类与工厂（35 cm 主净空 / 30 cm 压力层参数化）。"""
from __future__ import annotations

from dataclasses import dataclass

from mobile_manipulator.scene.constrained_shelf.geometry import build_constrained_shelf_static_parts
from mobile_manipulator.scene.object_specs import ShelfObjectSpec
from mobile_manipulator.scene.shared.assets import (
    AssetPackName,
    BUILTIN_OBJECT_SPECS,
    resolve_asset_pack,
)
from mobile_manipulator.scene.shared.workcell import (
    StaticPartSpec,
    WorkcellGeometry,
    validate_asset_pack_metadata,
    validate_color_rgb,
    validate_nonneg_finite,
    validate_objects_and_default_target,
    validate_positive_finite,
    validate_prim_path,
    validate_scene_id_for_family,
    validate_strict_bool,
)
from mobile_manipulator.scene.shared.workspace import (
    MappingWorkspaceSpec,
    derive_mapping_workspace_from_scene,
)


@dataclass(frozen=True)
class ConstrainedShelfSceneCfg:
    """正式研究环境 2：50 cm 操作层三层受限货架配置（SI 单位，严格结构与参数校验）。"""

    support_height_m: float = 0.50
    clearance_m: float = 0.35
    width_m: float = 0.96
    depth_m: float = 0.45
    front_edge_x_m: float = 0.90
    center_y_m: float = 0.0
    panel_thickness_m: float = 0.02
    post_width_m: float = 0.035
    include_side_walls: bool = True
    include_back_wall: bool = True
    include_ceiling: bool = True
    rack_style: str = 'three_tier_warehouse'
    tier1_floor_height_m: float = 0.10
    tier1_front_recess_m: float = 0.012
    tier3_clearance_m: float = 0.38
    panel_color: tuple[float, float, float] = (0.76, 0.78, 0.80)
    frame_color: tuple[float, float, float] = (0.24, 0.27, 0.31)
    enable_indoor_lighting: bool = True
    enable_shelf_led_strip: bool = True
    static_friction: float = 0.75
    dynamic_friction: float = 0.70
    restitution: float = 0.0
    root_path: str = '/World/Scene/Shelf'
    objects: tuple[ShelfObjectSpec, ...] = BUILTIN_OBJECT_SPECS
    default_target_name: str = 'bottle'
    spawn_clearance_m: float = 0.002
    asset_pack: str = 'builtin'
    scene_id: str = 'constrained_shelf_35'

    def __post_init__(self) -> None:
        if self.rack_style != 'three_tier_warehouse':
            raise ValueError(
                f"ConstrainedShelfSceneCfg only supports rack_style='three_tier_warehouse', got {self.rack_style!r}. "
                'Unknown rack styles are strictly rejected (no fallback to legacy single-tier structure).'
            )
        geom = self.workcell_geometry
        validate_positive_finite(self.clearance_m, 'clearance_m')
        validate_strict_bool(self.include_side_walls, 'include_side_walls')
        validate_strict_bool(self.include_back_wall, 'include_back_wall')
        inc_ceil = validate_strict_bool(self.include_ceiling, 'include_ceiling')
        if not inc_ceil:
            raise ValueError(
                "Three-tier constrained shelf rejects include_ceiling=False because the Tier-2 Ceiling "
                "structurally supports Tier 3. Use 'open_table_50' when no ceiling is desired."
            )
        validate_strict_bool(self.enable_indoor_lighting, 'enable_indoor_lighting')
        validate_strict_bool(self.enable_shelf_led_strip, 'enable_shelf_led_strip')
        validate_color_rgb(self.panel_color, 'panel_color')
        validate_color_rgb(self.frame_color, 'frame_color')
        validate_nonneg_finite(self.static_friction, 'static_friction')
        validate_nonneg_finite(self.dynamic_friction, 'dynamic_friction')
        validate_nonneg_finite(self.restitution, 'restitution')
        validate_nonneg_finite(self.spawn_clearance_m, 'spawn_clearance_m')
        validate_prim_path(self.root_path, 'root_path')
        validate_objects_and_default_target(self.objects, self.default_target_name)
        validate_asset_pack_metadata(self.asset_pack, self.objects)
        validate_scene_id_for_family(self.scene_id, self.scene_family)
        # 立即触发完整几何合法性校验（含 tier1 / tier3 / 立柱尺寸关系）
        _ = build_constrained_shelf_static_parts(
            geom,
            clearance_m=self.clearance_m,
            include_side_walls=self.include_side_walls,
            include_back_wall=self.include_back_wall,
            include_ceiling=self.include_ceiling,
            tier1_floor_height_m=self.tier1_floor_height_m,
            tier1_front_recess_m=self.tier1_front_recess_m,
            tier3_clearance_m=self.tier3_clearance_m,
            root_path=self.root_path,
        )

    @property
    def workcell_geometry(self) -> WorkcellGeometry:
        return WorkcellGeometry(
            support_height_m=self.support_height_m,
            width_m=self.width_m,
            depth_m=self.depth_m,
            front_edge_x_m=self.front_edge_x_m,
            center_y_m=self.center_y_m,
            panel_thickness_m=self.panel_thickness_m,
            post_width_m=self.post_width_m,
        )

    @property
    def scene_family(self) -> str:
        return 'constrained_shelf'

    # --- 统一运行时/碰撞/历史读取兼容只读属性 ---
    @property
    def shelf_floor_height(self) -> float:
        return self.support_height_m

    @property
    def table_height(self) -> float:
        return self.support_height_m

    @property
    def shelf_clearance_m(self) -> float:
        return self.clearance_m

    @property
    def shelf_inner_width(self) -> float:
        return self.width_m

    @property
    def table_width(self) -> float:
        return self.width_m + 2.0 * self.panel_thickness_m

    @property
    def shelf_depth(self) -> float:
        return self.depth_m

    @property
    def table_depth(self) -> float:
        return self.depth_m

    @property
    def shelf_front_edge_x(self) -> float:
        return self.front_edge_x_m

    @property
    def table_front_edge_x(self) -> float:
        return self.front_edge_x_m

    @property
    def shelf_center_y(self) -> float:
        return self.center_y_m

    @property
    def table_center_y(self) -> float:
        return self.center_y_m

    @property
    def panel_thickness(self) -> float:
        return self.panel_thickness_m

    @property
    def post_width(self) -> float:
        return self.post_width_m

    @property
    def tier1_floor_height(self) -> float:
        return self.tier1_floor_height_m

    @property
    def shelf_color(self) -> tuple[float, float, float]:
        return self.panel_color

    @property
    def table_path(self) -> str:
        return self.root_path

    @property
    def shelf_path(self) -> str:
        return self.root_path

    @property
    def target_path(self) -> str:
        return self.spec(self.default_target_name).prim_path

    @property
    def ceiling_bottom_z(self) -> float:
        return self.support_height_m + self.clearance_m

    @property
    def ceiling_top_z(self) -> float:
        return self.ceiling_bottom_z + self.panel_thickness_m

    @property
    def shelf_back_x(self) -> float:
        return self.front_edge_x_m + self.depth_m

    def spec(self, name: str) -> ShelfObjectSpec:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(f'Unknown object {name!r}; available: {[o.name for o in self.objects]}')

    def static_part_objects(self) -> tuple[StaticPartSpec, ...]:
        return build_constrained_shelf_static_parts(
            self.workcell_geometry,
            clearance_m=self.clearance_m,
            include_side_walls=self.include_side_walls,
            include_back_wall=self.include_back_wall,
            include_ceiling=self.include_ceiling,
            tier1_floor_height_m=self.tier1_floor_height_m,
            tier1_front_recess_m=self.tier1_front_recess_m,
            tier3_clearance_m=self.tier3_clearance_m,
            root_path=self.root_path,
        )

    def static_part_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], str], ...]:
        """单一几何源：返回全部静态货架部件 (prim_path, size_xyz, center_xyz, mat_role)。"""
        return tuple(p.as_part_tuple() for p in self.static_part_objects())

    def static_box_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...]:
        """单一几何源：返回全部静态碰撞盒 (prim_path, size_xyz, center_xyz)。"""
        return tuple(p.as_box_tuple() for p in self.static_part_objects())

    @property
    def entity_roles(self) -> tuple[tuple[str, str], ...]:
        entries = [(self.root_path, 'Fixture')]
        for spec in self.objects:
            entries.append((spec.prim_path, 'Object'))
        return tuple(entries)

    def mapping_workspace(self) -> MappingWorkspaceSpec:
        """推导受限货架世界坐标建图工作区（显式跟随货架几何与平移，绝不静默沿用 C06 默认值）。"""
        return derive_mapping_workspace_from_scene(self, scene_id=self.scene_id)


def _resolve_neutral_or_legacy(
    neutral_val,
    legacy_val,
    *,
    default_val: float,
    neutral_name: str,
    legacy_name: str,
) -> float:
    if neutral_val is not None and legacy_val is not None:
        if neutral_val != legacy_val:
            raise ValueError(
                f'Conflicting arguments {neutral_name}={neutral_val!r} and legacy alias {legacy_name}={legacy_val!r}.'
            )
        return neutral_val
    if neutral_val is not None:
        return neutral_val
    if legacy_val is not None:
        return legacy_val
    return default_val


def build_constrained_shelf_scene_cfg(
    *,
    clearance_m: float = 0.35,
    asset_pack: AssetPackName = 'mixed',
    support_height_m: float | None = None,
    width_m: float | None = None,
    depth_m: float | None = None,
    front_edge_x_m: float | None = None,
    center_y_m: float = 0.0,
    include_side_walls: bool = True,
    include_back_wall: bool = True,
    include_ceiling: bool = True,
    enable_indoor_lighting: bool = True,
    enable_shelf_led_strip: bool = True,
    default_target_name: str | None = None,
    require_converted_usd: bool = True,
    # 历史兼容关键字别名（新代码请使用中性命名 support_height_m / width_m / depth_m / front_edge_x_m）
    shelf_floor_height_m: float | None = None,
    shelf_inner_width_m: float | None = None,
    shelf_depth_m: float | None = None,
    shelf_front_edge_x_m: float | None = None,
) -> ConstrainedShelfSceneCfg:
    """构造正式研究环境 2：50 cm 操作层三层受限货架（默认 mixed 20 实例、37 静态盒、净空 0.35 m）。"""
    sh = _resolve_neutral_or_legacy(
        support_height_m, shelf_floor_height_m, default_val=0.50,
        neutral_name='support_height_m', legacy_name='shelf_floor_height_m',
    )
    w = _resolve_neutral_or_legacy(
        width_m, shelf_inner_width_m, default_val=0.96,
        neutral_name='width_m', legacy_name='shelf_inner_width_m',
    )
    d = _resolve_neutral_or_legacy(
        depth_m, shelf_depth_m, default_val=0.45,
        neutral_name='depth_m', legacy_name='shelf_depth_m',
    )
    fx = _resolve_neutral_or_legacy(
        front_edge_x_m, shelf_front_edge_x_m, default_val=0.90,
        neutral_name='front_edge_x_m', legacy_name='shelf_front_edge_x_m',
    )
    validate_strict_bool(include_side_walls, 'include_side_walls')
    validate_strict_bool(include_back_wall, 'include_back_wall')
    validate_strict_bool(include_ceiling, 'include_ceiling')
    validate_strict_bool(enable_indoor_lighting, 'enable_indoor_lighting')
    validate_strict_bool(enable_shelf_led_strip, 'enable_shelf_led_strip')
    objs, auto_default = resolve_asset_pack(asset_pack, require_converted_usd=require_converted_usd)
    return ConstrainedShelfSceneCfg(
        support_height_m=sh,
        clearance_m=clearance_m,
        width_m=w,
        depth_m=d,
        front_edge_x_m=fx,
        center_y_m=center_y_m,
        include_side_walls=include_side_walls,
        include_back_wall=include_back_wall,
        include_ceiling=include_ceiling,
        enable_indoor_lighting=enable_indoor_lighting,
        enable_shelf_led_strip=enable_shelf_led_strip,
        objects=objs,
        default_target_name=auto_default if default_target_name is None else default_target_name,
        asset_pack=str(asset_pack).strip().lower(),
        scene_id='constrained_shelf_35',
    )


__all__ = [
    'ConstrainedShelfSceneCfg',
    'build_constrained_shelf_scene_cfg',
]
