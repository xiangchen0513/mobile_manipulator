"""单一权威场景注册表：仅对外暴露两类正式研究场景 + empty 调试环境，历史 ID 隔离供回放读取。

正式研究场景（公开入口 / GUI / CLI / 工厂）：
- `open_table_50`         : 50 cm 开放桌面（默认 mixed 20 物体、5 静态盒）
- `constrained_shelf_35`  : 50 cm 操作层 / 35 cm 主净空三层受限货架（默认 mixed 20 物体、37 静态盒）
- `empty`                 : 调试空场（默认启动选项，避免意外建场）

30 cm 压力净空（`clearance_m=0.30`）、资产包（`asset_pack='mixed'|'ycb'|'builtin'`）及合法结构开关
（`include_side_walls` / `include_back_wall`）均通过参数显式选择，不再各占一个公开场景 ID。
历史实验场景 ID（`exp04_*` / `exp03c_*` / `exp03a5_*` / `exp03a_*` / `experiment1_table50` / `tabletop40*` /
`occlusion40*`）仅由隔离读取函数 `resolve_legacy_scene_cfg()` 供历史脚本或归档回放，不列为正式场景。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from mobile_manipulator.scene.constrained_shelf import (
    ConstrainedShelfSceneCfg,
    build_constrained_shelf_scene_cfg,
)
from mobile_manipulator.scene.legacy.presets import LEGACY_SCENE_NAMES, build_legacy_scene_cfg
from mobile_manipulator.scene.open_table import (
    OpenTableSceneCfg,
    build_open_table_scene_cfg,
)
from mobile_manipulator.scene.shared.assets import VALID_ASSET_PACKS

SceneStatus = Literal['formal', 'debug', 'historical_variant', 'legacy']

SCENE_FAMILIES: tuple[str, ...] = ('open_table', 'constrained_shelf')

# 正式研究主场景（公开暴露，仅此两项）
FORMAL_SCENE_NAMES: tuple[str, ...] = (
    'open_table_50',
    'constrained_shelf_35',
)

# 调试空场（保留默认安全空场语义）
DEBUG_SCENE_NAMES: tuple[str, ...] = ('empty',)

# GUI / CLI 公开可选场景列表（仅 empty + 两类正式场景）
PUBLIC_SCENE_NAMES: tuple[str, ...] = (
    'empty',
    'open_table_50',
    'constrained_shelf_35',
)

# 兼容旧符号名：FORMAL_SCENE_IDS 现指向规范正式名称；历史 exp04_* 仅作为回读别名
FORMAL_SCENE_IDS: tuple[str, ...] = FORMAL_SCENE_NAMES

FORMAL_SCENE_ALIASES: dict[str, str] = {
    'open_table_50': 'open_table_50',
    'constrained_shelf_35': 'constrained_shelf_35',
    'exp04_table50_mixed': 'open_table_50',
    'exp04_rack35_mixed': 'constrained_shelf_35',
}

# 历史参数变体别名（仅供历史脚本/存档回读，不在公开列表展示）
HISTORICAL_VARIANT_BUILDERS: dict[str, tuple[str, dict[str, Any]]] = {
    'exp04_table50_mixed': ('open_table_50', {'asset_pack': 'mixed'}),
    'exp04_table50_ycb': ('open_table_50', {'asset_pack': 'ycb'}),
    'exp04_rack35_mixed': ('constrained_shelf_35', {'clearance_m': 0.35, 'asset_pack': 'mixed'}),
    'exp04_rack35_ycb': ('constrained_shelf_35', {'clearance_m': 0.35, 'asset_pack': 'ycb'}),
    'exp04_rack30_ycb': ('constrained_shelf_35', {'clearance_m': 0.30, 'asset_pack': 'ycb'}),
    'exp04_rack35': ('constrained_shelf_35', {'clearance_m': 0.35, 'asset_pack': 'builtin'}),
    'exp04_rack30': ('constrained_shelf_35', {'clearance_m': 0.30, 'asset_pack': 'builtin'}),
}

# 完整 22 个历史预设名称（仅用于历史等价审计与存档回读，不作为公开 GUI/CLI 选项）
HISTORICAL_ALL_SCENE_NAMES: tuple[str, ...] = (
    'empty',
    'tabletop40', 'occlusion40', 'tabletop40_wide', 'occlusion40_wide',
    'experiment1_table50', 'exp03a_table50',
    'exp03a5_shelf25', 'exp03a5_shelf30', 'exp03a5_shelf35', 'exp03a5_shelf40', 'exp03a5_shelf45',
    'exp03c_shelf35', 'exp03c_shelf30', 'exp03c_shelf35_open',
    'exp04_rack35', 'exp04_rack30',
    'exp04_rack35_ycb', 'exp04_rack30_ycb', 'exp04_table50_ycb', 'exp04_rack35_mixed', 'exp04_table50_mixed',
)


@dataclass(frozen=True)
class ScenePresetInfo:
    """场景目录条目元数据（区分正式主场景、调试空场与历史只读回放项）。"""

    scene_id: str
    status: SceneStatus
    scene_family: str                       # 'open_table' | 'constrained_shelf' | 'empty' | 'legacy_*'
    structure_kind: str
    support_height_m: float | None
    clearance_m: float | None
    asset_pack: str
    impl_class: str
    purpose_zh: str
    disposition: str                        # '保留' | '改名' | '迁移' | '历史回读' | '退役'
    formal_replacement: str = ''
    historical_aliases: tuple[str, ...] = ()

    @property
    def floor_height_m(self) -> float | None:
        return self.support_height_m


SCENE_PRESET_REGISTRY: tuple[ScenePresetInfo, ...] = (
    # --- 正式研究场景（2 个）---
    ScenePresetInfo(
        scene_id='open_table_50',
        status='formal',
        scene_family='open_table',
        structure_kind='open_table_50',
        support_height_m=0.50,
        clearance_m=None,
        asset_pack='mixed',
        impl_class='OpenTableSceneCfg (scene/open_table/config.py)',
        purpose_zh='正式主环境 1：50 cm 开放桌面 + mixed 资产包（内置 8 物体 + YCB 12 物体，5 个静态碰撞盒）。',
        disposition='保留',
        historical_aliases=('exp04_table50_mixed',),
    ),
    ScenePresetInfo(
        scene_id='constrained_shelf_35',
        status='formal',
        scene_family='constrained_shelf',
        structure_kind='constrained_shelf',
        support_height_m=0.50,
        clearance_m=0.35,
        asset_pack='mixed',
        impl_class='ConstrainedShelfSceneCfg (scene/constrained_shelf/config.py)',
        purpose_zh='正式主环境 2：50 cm 操作层 / 35 cm 主净空三层受限货架 + mixed 资产包（37 个静态碰撞盒）；30 cm 净空与资产包通过参数选择。',
        disposition='保留',
        historical_aliases=('exp04_rack35_mixed',),
    ),
    # --- 调试空场（1 个）---
    ScenePresetInfo(
        scene_id='empty',
        status='debug',
        scene_family='empty',
        structure_kind='empty',
        support_height_m=None,
        clearance_m=None,
        asset_pack='none',
        impl_class='None / EmptyScene (scene/shared/builder.py)',
        purpose_zh='无场景物体的调试空场，保留为默认安全启动项，避免意外生成静态障碍物。',
        disposition='保留',
    ),
    # --- 历史参数变体别名（5 个，不公开列举，仅隔离回读）---
    ScenePresetInfo(
        scene_id='exp04_table50_ycb',
        status='historical_variant',
        scene_family='open_table',
        structure_kind='open_table_50',
        support_height_m=0.50,
        clearance_m=None,
        asset_pack='ycb',
        impl_class='OpenTableSceneCfg',
        purpose_zh='历史别名：50 cm 开放桌面纯 YCB 变体。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('open_table_50', asset_pack='ycb')",
    ),
    ScenePresetInfo(
        scene_id='exp04_rack35_ycb',
        status='historical_variant',
        scene_family='constrained_shelf',
        structure_kind='constrained_shelf',
        support_height_m=0.50,
        clearance_m=0.35,
        asset_pack='ycb',
        impl_class='ConstrainedShelfSceneCfg',
        purpose_zh='历史别名：35 cm 三层货架纯 YCB 变体。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('constrained_shelf_35', asset_pack='ycb')",
    ),
    ScenePresetInfo(
        scene_id='exp04_rack30_ycb',
        status='historical_variant',
        scene_family='constrained_shelf',
        structure_kind='constrained_shelf',
        support_height_m=0.50,
        clearance_m=0.30,
        asset_pack='ycb',
        impl_class='ConstrainedShelfSceneCfg',
        purpose_zh='历史别名：30 cm 压力层三层货架纯 YCB 变体。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('constrained_shelf_35', clearance_m=0.30, asset_pack='ycb')",
    ),
    ScenePresetInfo(
        scene_id='exp04_rack35',
        status='historical_variant',
        scene_family='constrained_shelf',
        structure_kind='constrained_shelf',
        support_height_m=0.50,
        clearance_m=0.35,
        asset_pack='builtin',
        impl_class='ConstrainedShelfSceneCfg',
        purpose_zh='历史别名：35 cm 三层货架内置 8 物体变体（exp04_rack_dev）。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('constrained_shelf_35', asset_pack='builtin')",
    ),
    ScenePresetInfo(
        scene_id='exp04_rack30',
        status='historical_variant',
        scene_family='constrained_shelf',
        structure_kind='constrained_shelf',
        support_height_m=0.50,
        clearance_m=0.30,
        asset_pack='builtin',
        impl_class='ConstrainedShelfSceneCfg',
        purpose_zh='历史别名：30 cm 压力层三层货架内置 8 物体变体。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('constrained_shelf_35', clearance_m=0.30, asset_pack='builtin')",
    ),
    # --- 历史归档结构（14 个，隔离于 scene/legacy/ 供旧实验回放）---
    ScenePresetInfo(
        scene_id='exp03c_shelf35',
        status='legacy',
        scene_family='legacy_shelf_single',
        structure_kind='legacy_shelf_single',
        support_height_m=0.50,
        clearance_m=0.35,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (single_tier_legacy)',
        purpose_zh='[历史 M2C/M2D] 单层 35 cm 货架（S1–S7 / 封存 H1–H4 / B5 基线）。',
        disposition='历史回读',
        formal_replacement='constrained_shelf_35',
    ),
    ScenePresetInfo(
        scene_id='exp03c_shelf30',
        status='legacy',
        scene_family='legacy_shelf_single',
        structure_kind='legacy_shelf_single',
        support_height_m=0.50,
        clearance_m=0.30,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (single_tier_legacy)',
        purpose_zh='[历史 M2C/M2D] 单层 30 cm 压力货架。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('constrained_shelf_35', clearance_m=0.30)",
    ),
    ScenePresetInfo(
        scene_id='exp03c_shelf35_open',
        status='legacy',
        scene_family='legacy_shelf_single',
        structure_kind='legacy_shelf_single',
        support_height_m=0.50,
        clearance_m=0.35,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (single_tier_legacy, no side walls)',
        purpose_zh='[历史 M2C] 无侧壁消融单层货架。',
        disposition='历史回读',
        formal_replacement="get_formal_scene_cfg('constrained_shelf_35', include_side_walls=False)",
    ),
    ScenePresetInfo(
        scene_id='exp03a_table50',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=None,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A/M2B] 50 cm 早期四物体木桌。',
        disposition='历史回读',
        formal_replacement='open_table_50',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf25',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=0.25,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg',
        purpose_zh='[历史 M2A.5] 50 cm 木桌 + 25 cm 悬空顶板扫描预设。',
        disposition='历史回读',
        formal_replacement='constrained_shelf_35',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf30',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=0.30,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg',
        purpose_zh='[历史 M2A.5] 50 cm 木桌 + 30 cm 悬空顶板扫描预设。',
        disposition='历史回读',
        formal_replacement='constrained_shelf_35',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf35',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=0.35,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg',
        purpose_zh='[历史 M2A.5/M2B] 50 cm 木桌 + 35 cm 悬空顶板预设。',
        disposition='历史回读',
        formal_replacement='constrained_shelf_35',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf40',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=0.40,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg',
        purpose_zh='[历史 M2A.5] 50 cm 木桌 + 40 cm 悬空顶板扫描预设。',
        disposition='历史回读',
        formal_replacement='constrained_shelf_35',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf45',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=0.45,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg',
        purpose_zh='[历史 M2A.5] 50 cm 木桌 + 45 cm 悬空顶板扫描预设。',
        disposition='历史回读',
        formal_replacement='constrained_shelf_35',
    ),
    ScenePresetInfo(
        scene_id='experiment1_table50',
        status='legacy',
        scene_family='legacy_table50',
        structure_kind='legacy_table50',
        support_height_m=0.50,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M1/RL-1] 早期 50 cm 宽木桌单红方块 + 蓝遮挡块。',
        disposition='历史回读',
        formal_replacement='open_table_50',
    ),
    ScenePresetInfo(
        scene_id='tabletop40',
        status='legacy',
        scene_family='legacy_table40',
        structure_kind='legacy_table40',
        support_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0，已退出正式入口] 40 cm 单红方块木桌，仅保留底层旧测试回读。',
        disposition='退役',
        formal_replacement='open_table_50',
    ),
    ScenePresetInfo(
        scene_id='occlusion40',
        status='legacy',
        scene_family='legacy_table40',
        structure_kind='legacy_table40',
        support_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0，已退出正式入口] 40 cm 固定遮挡演示桌，仅保留 Safety 底层测试回读。',
        disposition='退役',
        formal_replacement='open_table_50',
    ),
    ScenePresetInfo(
        scene_id='tabletop40_wide',
        status='legacy',
        scene_family='legacy_table40',
        structure_kind='legacy_table40',
        support_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0，已退出正式入口] 1.60 m 宽 40 cm 单方块桌。',
        disposition='退役',
        formal_replacement='open_table_50',
    ),
    ScenePresetInfo(
        scene_id='occlusion40_wide',
        status='legacy',
        scene_family='legacy_table40',
        structure_kind='legacy_table40',
        support_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0，已退出正式入口] 1.60 m 宽 40 cm 遮挡桌。',
        disposition='退役',
        formal_replacement='open_table_50',
    ),
)

_PRESET_BY_ID: dict[str, ScenePresetInfo] = {p.scene_id: p for p in SCENE_PRESET_REGISTRY}
for _p in SCENE_PRESET_REGISTRY:
    for _alias in _p.historical_aliases:
        _PRESET_BY_ID[_alias] = _p


def resolve_scene_name(name: str) -> str:
    """将规范正式名或历史别名解析为统一场景标识（保留非别名输入原样）。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'Scene name must be a non-empty string, got {name!r}.')
    key = name.strip()
    return FORMAL_SCENE_ALIASES.get(key, key)


def get_formal_scene_cfg(name: str, **kwargs: Any) -> OpenTableSceneCfg | ConstrainedShelfSceneCfg | None:
    """正式研究场景唯一公开工厂：仅接受 'open_table_50'、'constrained_shelf_35' 与 'empty'。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'Scene name must be a non-empty string, got {name!r}.')
    key = name.strip()
    if key == 'empty':
        if kwargs:
            raise ValueError(f"Debug scene 'empty' accepts no parameters, got {sorted(kwargs)}.")
        return None
    if key == 'open_table_50':
        return build_open_table_scene_cfg(**kwargs)
    if key == 'constrained_shelf_35':
        return build_constrained_shelf_scene_cfg(**kwargs)
    raise ValueError(
        f'Unknown or non-formal scene {name!r}; public choices: {PUBLIC_SCENE_NAMES}. '
        'For archived historical replay IDs, call resolve_legacy_scene_cfg() explicitly.'
    )


def resolve_legacy_scene_cfg(name: str):
    """隔离的历史场景回读入口：解析历史 exp04_* 变体与 M0/M1/M2 归档 ID（不作为正式入口展示）。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'Legacy scene name must be a non-empty string, got {name!r}.')
    key = name.strip()
    if key in HISTORICAL_VARIANT_BUILDERS:
        formal_name, params = HISTORICAL_VARIANT_BUILDERS[key]
        return get_formal_scene_cfg(formal_name, **params)
    if key in LEGACY_SCENE_NAMES:
        return build_legacy_scene_cfg(key)
    raise ValueError(
        f'Unknown legacy scene {name!r}; formal choices: {PUBLIC_SCENE_NAMES}, '
        f'historical replay IDs: {sorted(set(HISTORICAL_VARIANT_BUILDERS) | set(LEGACY_SCENE_NAMES))}.'
    )


def get_scene_cfg(name: str, **kwargs: Any):
    """统一场景加载入口：优先解析公开正式场景（empty / open_table_50 / constrained_shelf_35），
    仅当无额外覆盖参数时允许向下委派隔离的历史回读层，未知值严格报错。
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'Scene name must be a non-empty string, got {name!r}.')
    key = name.strip()
    if key in PUBLIC_SCENE_NAMES:
        return get_formal_scene_cfg(key, **kwargs)
    if not kwargs and (key in HISTORICAL_VARIANT_BUILDERS or key in LEGACY_SCENE_NAMES):
        return resolve_legacy_scene_cfg(key)
    raise ValueError(
        f'Unknown scene {name!r}; public formal scenes: {PUBLIC_SCENE_NAMES} '
        '(use build_open_table_scene_cfg / build_constrained_shelf_scene_cfg for custom clearance/asset_pack).'
    )


def list_scene_presets(*, status: SceneStatus | None = None, include_historical: bool = False) -> list[ScenePresetInfo]:
    """查询场景目录：默认仅返回公开的正式主场景与调试空场（include_historical=True 返回全量审计表）。"""
    if status is not None:
        return [p for p in SCENE_PRESET_REGISTRY if p.status == status]
    if include_historical:
        return list(SCENE_PRESET_REGISTRY)
    return [p for p in SCENE_PRESET_REGISTRY if p.status in ('formal', 'debug')]


def get_scene_preset_info(name: str) -> ScenePresetInfo:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'Scene preset name must be non-empty string, got {name!r}.')
    key = name.strip()
    if key not in _PRESET_BY_ID:
        raise ValueError(f'Unknown scene preset {name!r}; public choices: {PUBLIC_SCENE_NAMES}.')
    return _PRESET_BY_ID[key]


def render_scene_presets_markdown(*, include_historical: bool = True) -> str:
    """导出正式场景与历史处置对照表（Markdown）。"""
    status_zh = {
        'formal': '正式研究场景',
        'debug': '调试空场',
        'historical_variant': '历史参数别名（仅回读）',
        'legacy': '历史归档（仅回读）',
    }
    rows = list_scene_presets(include_historical=include_historical)
    lines = [
        '| 场景 ID | 状态 | 处置 | 支撑面 / 净空 | 资产包 | 底层类 | 说明与推荐替代 |',
        '|---|---|---|---|---|---|---|',
    ]
    for p in rows:
        h_str = f'{int(round(p.support_height_m * 100))} cm' if p.support_height_m is not None else '无'
        c_str = f' / {int(round(p.clearance_m * 100))} cm' if p.clearance_m is not None else ''
        rep = f' 替代：`{p.formal_replacement}`' if p.formal_replacement else ''
        aliases = f'（历史别名：{", ".join(f"`{a}`" for a in p.historical_aliases)}）' if p.historical_aliases else ''
        lines.append(
            f'| `{p.scene_id}` | {status_zh[p.status]} | {p.disposition} | {h_str}{c_str} | `{p.asset_pack}` | `{p.impl_class}` | {p.purpose_zh}{aliases}{rep} |'
        )
    return '\n'.join(lines) + '\n'


__all__ = [
    'ConstrainedShelfSceneCfg',
    'DEBUG_SCENE_NAMES',
    'FORMAL_SCENE_ALIASES',
    'FORMAL_SCENE_IDS',
    'FORMAL_SCENE_NAMES',
    'HISTORICAL_ALL_SCENE_NAMES',
    'HISTORICAL_VARIANT_BUILDERS',
    'LEGACY_SCENE_NAMES',
    'OpenTableSceneCfg',
    'PUBLIC_SCENE_NAMES',
    'SCENE_FAMILIES',
    'SCENE_PRESET_REGISTRY',
    'ScenePresetInfo',
    'SceneStatus',
    'VALID_ASSET_PACKS',
    'build_constrained_shelf_scene_cfg',
    'build_open_table_scene_cfg',
    'get_formal_scene_cfg',
    'get_scene_cfg',
    'get_scene_preset_info',
    'list_scene_presets',
    'render_scene_presets_markdown',
    'resolve_legacy_scene_cfg',
    'resolve_scene_name',
]
