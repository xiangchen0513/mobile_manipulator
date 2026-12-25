"""公共工作区几何描述、静态碰撞部件契约与严格参数校验（零 Isaac 依赖）。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from mobile_manipulator.scene.object_specs import ShelfObjectSpec


def validate_strict_bool(value: Any, field_name: str) -> bool:
    """严格布尔校验，拒绝字符串 'false'/'true' 或整数隐式转换。"""
    if type(value) is not bool:
        raise ValueError(
            f'{field_name} must be a strict bool (True/False), got {type(value).__name__} ({value!r}).'
        )
    return value


def validate_finite(value: Any, field_name: str) -> float:
    """校验有限实数（拒绝 bool / str / NaN / Inf）。"""
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(
            f'{field_name} must be a finite number (not bool/str), got {type(value).__name__} ({value!r}).'
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f'{field_name} must be finite, got {value!r}.')
    return fval


def validate_positive_finite(value: Any, field_name: str) -> float:
    """校验严格正有限实数 (> 0)。"""
    fval = validate_finite(value, field_name)
    if fval <= 0.0:
        raise ValueError(f'{field_name} must be > 0, got {fval}.')
    return fval


def validate_nonneg_finite(value: Any, field_name: str) -> float:
    """校验非负有限实数 (>= 0)。"""
    fval = validate_finite(value, field_name)
    if fval < 0.0:
        raise ValueError(f'{field_name} must be >= 0, got {fval}.')
    return fval


def validate_color_rgb(color: Any, field_name: str) -> tuple[float, float, float]:
    """校验 RGB 三元组，各分量位于 [0, 1]。"""
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        raise ValueError(f'{field_name} must be a 3-element RGB tuple, got {color!r}.')
    out: list[float] = []
    for idx, c in enumerate(color):
        v = validate_finite(c, f'{field_name}[{idx}]')
        if v < 0.0 or v > 1.0:
            raise ValueError(f'{field_name}[{idx}] must be in [0, 1], got {v}.')
        out.append(v)
    return (out[0], out[1], out[2])


def validate_prim_path(path: Any, field_name: str) -> str:
    """校验规范 USD Prim 路径（必须以 '/' 开头、不以 '/' 结尾、不含空段或 '..'）。"""
    if not isinstance(path, str) or not path.startswith('/') or path.endswith('/'):
        raise ValueError(f'{field_name} must be a valid USD prim path, got {path!r}.')
    segs = path.split('/')[1:]
    if not segs or any(s in ('', '.', '..') for s in segs):
        raise ValueError(f'{field_name} contains invalid path segments: {path!r}.')
    return path


def validate_objects_and_default_target(
    objects: Sequence[ShelfObjectSpec],
    default_target_name: Any,
) -> tuple[tuple[ShelfObjectSpec, ...], str]:
    """校验物体清单非空、名称唯一且 default_target_name 存在于物体清单中。"""
    if not isinstance(objects, (tuple, list)) or len(objects) == 0:
        raise ValueError('Scene objects must be a non-empty tuple of ShelfObjectSpec.')
    objs = tuple(objects)
    names = [o.name for o in objs]
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate object names in scene config: {names}')
    if not isinstance(default_target_name, str) or not default_target_name.strip():
        raise ValueError(f'default_target_name must be a non-empty string, got {default_target_name!r}.')
    if default_target_name != default_target_name.strip():
        raise ValueError(
            f'default_target_name must not contain leading or trailing whitespace, got {default_target_name!r}.'
        )
    if default_target_name not in set(names):
        raise ValueError(
            f'default_target_name {default_target_name!r} is not in scene objects; available: {names}.'
        )
    return objs, default_target_name


def validate_asset_pack_metadata(
    asset_pack: Any,
    objects: Sequence[ShelfObjectSpec],
) -> str:
    """校验 asset_pack 枚举合法且与实际 objects 清单构成严格一致。"""
    if not isinstance(asset_pack, str) or asset_pack != asset_pack.strip() or asset_pack not in ('builtin', 'ycb', 'mixed'):
        raise ValueError(
            f"asset_pack must be one of ('builtin', 'ycb', 'mixed') without extra whitespace, got {asset_pack!r}."
        )
    has_ycb = any(o.name.startswith('ycb_') for o in objects)
    has_non_ycb = any(not o.name.startswith('ycb_') for o in objects)
    if asset_pack == 'builtin' and has_ycb:
        raise ValueError(
            "asset_pack='builtin' is inconsistent with YCB objects in scene; use 'mixed' or 'ycb'."
        )
    if asset_pack == 'ycb' and has_non_ycb:
        raise ValueError(
            "asset_pack='ycb' is inconsistent with non-YCB objects in scene; use 'mixed' or 'builtin'."
        )
    if asset_pack == 'mixed' and not (has_ycb and has_non_ycb):
        raise ValueError(
            "asset_pack='mixed' requires both builtin objects and YCB objects "
            "(use build_open_table_scene_cfg / build_constrained_shelf_scene_cfg for 'mixed', or asset_pack='builtin' for raw class construction)."
        )
    return asset_pack


def validate_scene_id_for_family(scene_id: Any, expected_family: str) -> str:
    """校验 scene_id 非空、无首尾空白，且归属与当前配置类所属场景族一致。"""
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise ValueError(f'scene_id must be a non-empty string, got {scene_id!r}.')
    if scene_id != scene_id.strip():
        raise ValueError(f'scene_id must not contain leading or trailing whitespace, got {scene_id!r}.')
    if expected_family == 'open_table' and not scene_id.startswith('open_table'):
        raise ValueError(
            f"OpenTableSceneCfg requires scene_id in family 'open_table' (e.g. 'open_table_50'), got {scene_id!r}."
        )
    if expected_family == 'constrained_shelf' and not scene_id.startswith('constrained_shelf'):
        raise ValueError(
            f"ConstrainedShelfSceneCfg requires scene_id in family 'constrained_shelf' (e.g. 'constrained_shelf_35'), got {scene_id!r}."
        )
    return scene_id


@dataclass(frozen=True)
class StaticPartSpec:
    """单个静态结构部件的权威描述（渲染、PhysX 碰撞与规划 OBB 严格共用同一份）。"""

    prim_path: str
    size_xyz: tuple[float, float, float]
    center_xyz: tuple[float, float, float]
    mat_role: str = 'panel'  # 'panel' | 'frame'

    def __post_init__(self) -> None:
        validate_prim_path(self.prim_path, 'StaticPartSpec.prim_path')
        for idx, s in enumerate(self.size_xyz):
            validate_positive_finite(s, f'{self.prim_path}.size_xyz[{idx}]')
        for idx, c in enumerate(self.center_xyz):
            validate_finite(c, f'{self.prim_path}.center_xyz[{idx}]')
        if self.mat_role not in ('panel', 'frame'):
            raise ValueError(f'Invalid mat_role {self.mat_role!r}; expected panel or frame.')

    def as_part_tuple(self) -> tuple[str, tuple[float, float, float], tuple[float, float, float], str]:
        return (self.prim_path, self.size_xyz, self.center_xyz, self.mat_role)

    def as_box_tuple(self) -> tuple[str, tuple[float, float, float], tuple[float, float, float]]:
        return (self.prim_path, self.size_xyz, self.center_xyz)


@dataclass(frozen=True)
class WorkcellGeometry:
    """两类正式研究场景共享的中性工作区物理几何（SI 单位：米）。"""

    support_height_m: float = 0.50
    width_m: float = 0.96
    depth_m: float = 0.45
    front_edge_x_m: float = 0.90
    center_y_m: float = 0.0
    panel_thickness_m: float = 0.02
    post_width_m: float = 0.035

    def __post_init__(self) -> None:
        sh = validate_positive_finite(self.support_height_m, 'support_height_m')
        validate_positive_finite(self.width_m, 'width_m')
        d = validate_positive_finite(self.depth_m, 'depth_m')
        validate_finite(self.front_edge_x_m, 'front_edge_x_m')
        validate_finite(self.center_y_m, 'center_y_m')
        pt = validate_positive_finite(self.panel_thickness_m, 'panel_thickness_m')
        pw = validate_positive_finite(self.post_width_m, 'post_width_m')
        if pt >= sh:
            raise ValueError(
                f'panel_thickness_m ({pt}) must be strictly < support_height_m ({sh}).'
            )
        if 2.0 * pw >= d:
            raise ValueError(
                f'2 * post_width_m ({2.0 * pw}) must be strictly < depth_m ({d}).'
            )

    @property
    def outer_width_m(self) -> float:
        return self.width_m + 2.0 * self.panel_thickness_m

    @property
    def center_x_m(self) -> float:
        return self.front_edge_x_m + 0.5 * self.depth_m

    @property
    def back_x_m(self) -> float:
        return self.front_edge_x_m + self.depth_m


__all__ = [
    'StaticPartSpec',
    'WorkcellGeometry',
    'validate_asset_pack_metadata',
    'validate_color_rgb',
    'validate_finite',
    'validate_nonneg_finite',
    'validate_objects_and_default_target',
    'validate_positive_finite',
    'validate_prim_path',
    'validate_scene_id_for_family',
    'validate_strict_bool',
]
