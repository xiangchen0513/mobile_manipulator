"""正式研究场景兼容重导出门面（权威实现已收敛至 `scene/catalog.py`、`open_table/`、`constrained_shelf/`、`shared/`）。"""
from __future__ import annotations

from mobile_manipulator.scene.catalog import (
    ConstrainedShelfSceneCfg,
    DEBUG_SCENE_NAMES,
    FORMAL_SCENE_ALIASES,
    FORMAL_SCENE_IDS,
    FORMAL_SCENE_NAMES,
    HISTORICAL_ALL_SCENE_NAMES,
    HISTORICAL_VARIANT_BUILDERS,
    OpenTableSceneCfg,
    PUBLIC_SCENE_NAMES,
    SCENE_FAMILIES,
    SCENE_PRESET_REGISTRY,
    ScenePresetInfo,
    SceneStatus,
    VALID_ASSET_PACKS,
    build_constrained_shelf_scene_cfg,
    build_open_table_scene_cfg,
    get_formal_scene_cfg,
    get_scene_cfg,
    get_scene_preset_info,
    list_scene_presets,
    render_scene_presets_markdown,
    resolve_legacy_scene_cfg,
    resolve_scene_name,
)
from mobile_manipulator.scene.shared.assets import (
    AssetPackName,
    BUILTIN_OBJECT_SPECS,
    resolve_asset_pack,
)


def build_formal_or_active_scene_cfg(name: str):
    """兼容旧调用：解析正式主场景或历史 exp04_* 变体。"""
    key = str(name).strip()
    if key in PUBLIC_SCENE_NAMES:
        return get_formal_scene_cfg(key)
    if key in HISTORICAL_VARIANT_BUILDERS:
        return resolve_legacy_scene_cfg(key)
    raise ValueError(f'Not a formal/active scene preset: {name!r}')


__all__ = [
    'AssetPackName',
    'BUILTIN_OBJECT_SPECS',
    'ConstrainedShelfSceneCfg',
    'DEBUG_SCENE_NAMES',
    'FORMAL_SCENE_ALIASES',
    'FORMAL_SCENE_IDS',
    'FORMAL_SCENE_NAMES',
    'HISTORICAL_ALL_SCENE_NAMES',
    'HISTORICAL_VARIANT_BUILDERS',
    'OpenTableSceneCfg',
    'PUBLIC_SCENE_NAMES',
    'SCENE_FAMILIES',
    'SCENE_PRESET_REGISTRY',
    'ScenePresetInfo',
    'SceneStatus',
    'VALID_ASSET_PACKS',
    'build_constrained_shelf_scene_cfg',
    'build_formal_or_active_scene_cfg',
    'build_open_table_scene_cfg',
    'get_formal_scene_cfg',
    'get_scene_cfg',
    'get_scene_preset_info',
    'list_scene_presets',
    'render_scene_presets_markdown',
    'resolve_asset_pack',
    'resolve_legacy_scene_cfg',
    'resolve_scene_name',
]
