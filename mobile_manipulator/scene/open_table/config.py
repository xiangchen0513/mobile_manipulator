"""正式研究环境 1：50 cm 开放桌面配置类与工厂（中性工作区命名，不含货架专有开关）。"""
from __future__ import annotations

from dataclasses import dataclass

from mobile_manipulator.scene.object_specs import ShelfObjectSpec
from mobile_manipulator.scene.open_table.geometry import build_open_table_static_parts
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
    validate_prim_path,
    validate_scene_id_for_family,
    validate_strict_bool,
)
from mobile_manipulator.scene.shared.workspace import (
    MappingWorkspaceSpec,
    derive_mapping_workspace_from_scene,
)


@dataclass(frozen=True)
class OpenTableSceneCfg:
    """正式研究环境 1：50 cm 开放桌面配置（SI 单位，严格参数校验）。"""

    support_height_m: float = 0.50
    width_m: float = 0.96
    depth_m: float = 0.45
    front_edge_x_m: float = 0.90
    center_y_m: float = 0.0
    panel_thickness_m: float = 0.02
    post_width_m: float = 0.035
    panel_color: tuple[float, float, float] = (0.76, 0.78, 0.80)
    frame_color: tuple[float, float, float] = (0.24, 0.27, 0.31)
    enable_indoor_lighting: bool = True
    static_friction: float = 0.75
    dynamic_friction: float = 0.70
    restitution: float = 0.0
    root_path: str = '/World/Scene/Shelf'
    objects: tuple[ShelfObjectSpec, ...] = BUILTIN_OBJECT_SPECS
    default_target_name: str = 'bottle'
    spawn_clearance_m: float = 0.002
    asset_pack: str = 'builtin'
    scene_id: str = 'open_table_50'

    def __post_init__(self) -> None:
        # 构造 WorkcellGeometry 执行全部正数/有限性/结构关系校验
        _ = self.workcell_geometry
        validate_color_rgb(self.panel_color, 'panel_color')
        validate_color_rgb(self.frame_color, 'frame_color')
        validate_strict_bool(self.enable_indoor_lighting, 'enable_indoor_lighting')
        validate_nonneg_finite(self.static_friction, 'static_friction')
        validate_nonneg_finite(self.dynamic_friction, 'dynamic_friction')
        validate_nonneg_finite(self.restitution, 'restitution')
        validate_nonneg_finite(self.spawn_clearance_m, 'spawn_clearance_m')
        validate_prim_path(self.root_path, 'root_path')
        validate_objects_and_default_target(self.objects, self.default_target_name)
        validate_asset_pack_metadata(self.asset_pack, self.objects)
        validate_scene_id_for_family(self.scene_id, self.scene_family)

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
        return 'open_table'

    @property
    def rack_style(self) -> str:
        return 'open_table'

    # --- 统一运行时/碰撞/历史读取兼容只读属性 ---
    @property
    def table_height(self) -> float:
        return self.support_height_m

    @property
    def shelf_floor_height(self) -> float:
        return self.support_height_m

    @property
    def table_front_edge_x(self) -> float:
        return self.front_edge_x_m

    @property
    def shelf_front_edge_x(self) -> float:
        return self.front_edge_x_m

    @property
    def table_depth(self) -> float:
        return self.depth_m

    @property
    def shelf_depth(self) -> float:
        return self.depth_m

    @property
    def shelf_inner_width(self) -> float:
        return self.width_m

    @property
    def table_width(self) -> float:
        return self.width_m + 2.0 * self.panel_thickness_m

    @property
    def table_center_y(self) -> float:
        return self.center_y_m

    @property
    def shelf_center_y(self) -> float:
        return self.center_y_m

    @property
    def panel_thickness(self) -> float:
        return self.panel_thickness_m

    @property
    def post_width(self) -> float:
        return self.post_width_m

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
    def include_side_walls(self) -> bool:
        return False

    @property
    def include_back_wall(self) -> bool:
        return False

    @property
    def include_ceiling(self) -> bool:
        return False

    @property
    def enable_shelf_led_strip(self) -> bool:
        return False

    @property
    def shelf_back_x(self) -> float:
        return self.front_edge_x_m + self.depth_m

    def spec(self, name: str) -> ShelfObjectSpec:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(f'Unknown object {name!r}; available: {[o.name for o in self.objects]}')

    def static_part_objects(self) -> tuple[StaticPartSpec, ...]:
        return build_open_table_static_parts(self.workcell_geometry, root_path=self.root_path)

    def static_part_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], str], ...]:
        """单一几何源：返回全部 5 个静态碰撞部件 (prim_path, size_xyz, center_xyz, mat_role)。"""
        return tuple(p.as_part_tuple() for p in self.static_part_objects())

    def static_box_specs(self) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...]:
        """单一几何源：返回全部 5 个静态碰撞盒 (prim_path, size_xyz, center_xyz)。"""
        return tuple(p.as_box_tuple() for p in self.static_part_objects())

    @property
    def entity_roles(self) -> tuple[tuple[str, str], ...]:
        entries = [(self.root_path, 'Fixture')]
        for spec in self.objects:
            entries.append((spec.prim_path, 'Object'))
        return tuple(entries)

    def mapping_workspace(self) -> MappingWorkspaceSpec:
        """推导开放桌面世界坐标建图工作区（显式跟随支撑面位置，绝不沿用 C06 默认值）。"""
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


def build_open_table_scene_cfg(
    *,
    asset_pack: AssetPackName = 'mixed',
    support_height_m: float | None = None,
    width_m: float | None = None,
    depth_m: float | None = None,
    front_edge_x_m: float | None = None,
    center_y_m: float = 0.0,
    enable_indoor_lighting: bool = True,
    default_target_name: str | None = None,
    require_converted_usd: bool = True,
    # 历史兼容关键字别名（新代码请使用中性命名 support_height_m / width_m / depth_m / front_edge_x_m）
    table_height_m: float | None = None,
    shelf_inner_width_m: float | None = None,
    shelf_depth_m: float | None = None,
    shelf_front_edge_x_m: float | None = None,
) -> OpenTableSceneCfg:
    """构造正式研究环境 1：50 cm 开放桌面（默认 mixed 20 实例、5 静态盒、支撑面 0.50 m）。"""
    sh = _resolve_neutral_or_legacy(
        support_height_m, table_height_m, default_val=0.50,
        neutral_name='support_height_m', legacy_name='table_height_m',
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
    validate_strict_bool(enable_indoor_lighting, 'enable_indoor_lighting')
    objs, auto_default = resolve_asset_pack(asset_pack, require_converted_usd=require_converted_usd)
    return OpenTableSceneCfg(
        support_height_m=sh,
        width_m=w,
        depth_m=d,
        front_edge_x_m=fx,
        center_y_m=center_y_m,
        enable_indoor_lighting=enable_indoor_lighting,
        objects=objs,
        default_target_name=auto_default if default_target_name is None else default_target_name,
        asset_pack=str(asset_pack).strip().lower(),
        scene_id='open_table_50',
    )


__all__ = [
    'OpenTableSceneCfg',
    'build_open_table_scene_cfg',
]
