"""Deterministic scene presets facade. SI units; no task or controller parameters.

结构划分：
- 正式研究主场景与参数化构造器：`mobile_manipulator/scene/formal_scenes.py`
  （`open_table_50` / `exp04_table50_mixed` 与 `constrained_shelf_35` / `exp04_rack35_mixed`，另保留 `empty` 调试环境）；
- 历史场景配置与实现：`mobile_manipulator/scene/legacy/`
  （`tabletop40` / `occlusion40` / `wide` / `experiment1_table50` / `exp03a_*` / `exp03a5_*` / `exp03c_*`）。

本模块严格保留原有 `SCENE_NAMES`（全部 22 个 ID）、`get_scene_cfg()`、`TabletopSceneCfg` 与 `OccluderCfg`
接口及原有行为，同时支持通过正式别名 `open_table_50` / `constrained_shelf_35` 或参数化工厂直接调用。
"""
from __future__ import annotations

from mobile_manipulator.scene.formal_scenes import (
    FORMAL_SCENE_ALIASES,
    FORMAL_SCENE_IDS,
    SCENE_PRESET_REGISTRY,
    ScenePresetInfo,
    VALID_ASSET_PACKS,
    build_constrained_shelf_scene_cfg,
    build_formal_or_active_scene_cfg,
    build_open_table_scene_cfg,
    get_scene_preset_info,
    list_scene_presets,
    render_scene_presets_markdown,
    resolve_asset_pack,
    resolve_scene_name,
)
from mobile_manipulator.scene.legacy.presets import (
    LEGACY_SCENE_NAMES,
    OccluderCfg,
    TabletopSceneCfg,
    build_legacy_scene_cfg,
)

# 完整保留原有 22 个注册场景 ID 及顺序（兼容 launch/mobile_manipulator_gui.py 与历史测试）
SCENE_NAMES = (
    'empty',
    'tabletop40', 'occlusion40', 'tabletop40_wide', 'occlusion40_wide',
    'experiment1_table50', 'exp03a_table50',
    'exp03a5_shelf25', 'exp03a5_shelf30', 'exp03a5_shelf35', 'exp03a5_shelf40', 'exp03a5_shelf45',
    'exp03c_shelf35', 'exp03c_shelf30', 'exp03c_shelf35_open',
    'exp04_rack35', 'exp04_rack30',
    'exp04_rack35_ycb', 'exp04_rack30_ycb', 'exp04_table50_ycb', 'exp04_rack35_mixed', 'exp04_table50_mixed',
)

_FORMAL_AND_ACTIVE_NAMES = frozenset({
    'exp04_rack35',
    'exp04_rack30',
    'exp04_rack35_ycb',
    'exp04_rack30_ycb',
    'exp04_table50_ycb',
    'exp04_rack35_mixed',
    'exp04_table50_mixed',
})


def get_scene_cfg(name: str):
    """按场景 ID（全部 22 个既有 ID 或正式别名 `open_table_50` / `constrained_shelf_35`）返回不可变场景配置。"""
    resolved = resolve_scene_name(name)
    if resolved == 'empty':
        return None
    if resolved in _FORMAL_AND_ACTIVE_NAMES:
        return build_formal_or_active_scene_cfg(resolved)
    if resolved in LEGACY_SCENE_NAMES:
        return build_legacy_scene_cfg(resolved)
    raise ValueError(f'Unknown scene {name!r}; choose from {SCENE_NAMES} or formal aliases {tuple(FORMAL_SCENE_ALIASES.keys())}')


__all__ = [
    'FORMAL_SCENE_ALIASES',
    'FORMAL_SCENE_IDS',
    'LEGACY_SCENE_NAMES',
    'OccluderCfg',
    'SCENE_NAMES',
    'SCENE_PRESET_REGISTRY',
    'ScenePresetInfo',
    'TabletopSceneCfg',
    'VALID_ASSET_PACKS',
    'build_constrained_shelf_scene_cfg',
    'build_open_table_scene_cfg',
    'get_scene_cfg',
    'get_scene_preset_info',
    'list_scene_presets',
    'render_scene_presets_markdown',
    'resolve_asset_pack',
    'resolve_scene_name',
]
