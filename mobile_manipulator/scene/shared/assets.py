"""内置基础/复合刚体物体目录与正式资产包解析（脱离 exp03C 历史命名）。

闲置非激活物体统一停放于机器人后方（x = -2.50 m 地面），100% 移出腕部相机视锥。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from mobile_manipulator.scene.object_specs import ShelfObjectSpec

AssetPackName = Literal['mixed', 'ycb', 'builtin']
VALID_ASSET_PACKS: tuple[str, ...] = ('mixed', 'ycb', 'builtin')

_REPO_ROOT = Path(__file__).resolve().parents[3]
SHOULDERED_BOTTLE_USD = _REPO_ROOT / 'description' / 'objects' / 'shouldered_bottle.usda'

# 8 实例内置日用品/遮挡刚体目录（权威唯一来源；旧 unified_shelf_scene.EXP03C_DEFAULT_OBJECTS 仅作兼容别名）
BUILTIN_OBJECT_SPECS: tuple[ShelfObjectSpec, ...] = (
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


def resolve_asset_pack(
    asset_pack: AssetPackName = 'mixed',
    *,
    require_converted_usd: bool = True,
) -> tuple[tuple[ShelfObjectSpec, ...], str]:
    """按资产包名称解析物体规格目录与默认目标名（显式区分物体资产与物理环境结构）。"""
    if not isinstance(asset_pack, str):
        raise ValueError(f'asset_pack must be a string, got {type(asset_pack).__name__} ({asset_pack!r}).')
    pack = asset_pack.strip().lower()
    if pack not in VALID_ASSET_PACKS:
        raise ValueError(f'Unknown asset_pack={asset_pack!r}; valid options: {VALID_ASSET_PACKS}')
    if type(require_converted_usd) is not bool:
        raise ValueError(f'require_converted_usd must be strict bool, got {require_converted_usd!r}.')

    if pack == 'builtin':
        return BUILTIN_OBJECT_SPECS, BUILTIN_OBJECT_SPECS[0].name

    from mobile_manipulator.assets.ycb_registry import build_ycb_shelf_object_specs

    ycb_objs = build_ycb_shelf_object_specs(require_converted_usd=require_converted_usd)
    if pack == 'ycb':
        return ycb_objs, ycb_objs[0].name
    # mixed = 内置 8 实例 + YCB 真实扫描物体（共 20 实例，默认目标为 YCB 首项以与既有基线一致）
    return (BUILTIN_OBJECT_SPECS + ycb_objs), ycb_objs[0].name


__all__ = [
    'AssetPackName',
    'BUILTIN_OBJECT_SPECS',
    'SHOULDERED_BOTTLE_USD',
    'VALID_ASSET_PACKS',
    'resolve_asset_pack',
]
