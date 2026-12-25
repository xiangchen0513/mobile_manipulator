"""统一场景配置公共入口（对外仅收敛为 `empty` + 两类正式场景 `open_table_50` / `constrained_shelf_35`）。

- 正式场景注册表与两族实现：`mobile_manipulator/scene/catalog.py`、`open_table/`、`constrained_shelf/`、`shared/`；
- 历史场景回读：`resolve_legacy_scene_cfg()` 与 `mobile_manipulator/scene/legacy/`（不在 `SCENE_NAMES` 中展示）；
- 30 cm 压力净空与资产包（`mixed` / `ycb` / `builtin`）通过参数显式指定。
"""
from __future__ import annotations

from mobile_manipulator.scene.catalog import (
    ConstrainedShelfSceneCfg,
    DEBUG_SCENE_NAMES,
    FORMAL_SCENE_ALIASES,
    FORMAL_SCENE_IDS,
    FORMAL_SCENE_NAMES,
    HISTORICAL_ALL_SCENE_NAMES,
    HISTORICAL_VARIANT_BUILDERS,
    LEGACY_SCENE_NAMES,
    OpenTableSceneCfg,
    PUBLIC_SCENE_NAMES,
    SCENE_FAMILIES,
    SCENE_PRESET_REGISTRY,
    ScenePresetInfo,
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
from mobile_manipulator.scene.legacy.presets import (
    OccluderCfg,
    TabletopSceneCfg,
)
from mobile_manipulator.scene.shared.assets import (
    BUILTIN_OBJECT_SPECS,
    resolve_asset_pack,
)

# 公开场景列表（GUI / CLI / 正式入口严格一致：默认 empty 调试空场 + 两类正式研究场景）
SCENE_NAMES: tuple[str, ...] = PUBLIC_SCENE_NAMES

__all__ = [
    'BUILTIN_OBJECT_SPECS',
    'ConstrainedShelfSceneCfg',
    'DEBUG_SCENE_NAMES',
    'FORMAL_SCENE_ALIASES',
    'FORMAL_SCENE_IDS',
    'FORMAL_SCENE_NAMES',
    'HISTORICAL_ALL_SCENE_NAMES',
    'HISTORICAL_VARIANT_BUILDERS',
    'LEGACY_SCENE_NAMES',
    'OccluderCfg',
    'OpenTableSceneCfg',
    'PUBLIC_SCENE_NAMES',
    'SCENE_FAMILIES',
    'SCENE_NAMES',
    'SCENE_PRESET_REGISTRY',
    'ScenePresetInfo',
    'TabletopSceneCfg',
    'VALID_ASSET_PACKS',
    'build_constrained_shelf_scene_cfg',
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
