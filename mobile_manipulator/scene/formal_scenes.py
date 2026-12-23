"""正式研究场景配置主入口、参数化工厂与全量场景预设目录。

四层概念边界（贯穿全仓代码、配置与报告）：
1. Scene（物理环境结构）：静态物理结构（50 cm 开放桌面 / 50 cm 底板 35 cm 主净空三层受限货架）、
   照明与可用物体资产库；不包含具体任务目标位姿或算法参数；
2. Scenario（任务布局）：在指定 Scene 上激活的具体目标物体、邻物布局、遮挡构型、初始底盘位姿与视点序列
   （如 C01–C10、exp04 开发诊断 20 任务、随机货架开发集、封存未见集 H1–H4）；
3. Experiment（实验协议）：具体算法模块组合、YAML 切换配置、评测指标与对照协议（`launch/experiments/exp02..exp11`）；
4. Episode（单次回合）：单个 Scenario 在给定 Experiment 协议下的一次实际运行轨迹、接触审计与结果记录。

当前正式研究仅聚焦两类基础物理环境（均基于 `UnifiedShelfSceneCfg`）+ `empty` 基础调试环境：
- 开放桌面主入口：`open_table_50`（等价于 `exp04_table50_mixed`，`build_open_table_scene_cfg()`）；
- 受限货架主入口：`constrained_shelf_35`（等价于 `exp04_rack35_mixed`，`build_constrained_shelf_scene_cfg()`）；
- 资产选择（`mixed` / `ycb` / `builtin`）与货架空间参数（如 `clearance_m=0.35 / 0.30`）均作为显式参数解耦。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mobile_manipulator.scene.object_specs import ShelfObjectSpec

AssetPackName = Literal['mixed', 'ycb', 'builtin']
SceneStatus = Literal['formal', 'debug', 'active_variant', 'legacy']

FORMAL_SCENE_IDS: tuple[str, ...] = (
    'exp04_table50_mixed',
    'exp04_rack35_mixed',
)

FORMAL_SCENE_ALIASES: dict[str, str] = {
    'open_table_50': 'exp04_table50_mixed',
    'constrained_shelf_35': 'exp04_rack35_mixed',
}

VALID_ASSET_PACKS: tuple[str, ...] = ('mixed', 'ycb', 'builtin')


@dataclass(frozen=True)
class ScenePresetInfo:
    """单个场景 ID 的结构化元数据（用于统一查询、文档导出与依赖审计）。"""
    scene_id: str
    status: SceneStatus                     # 'formal' | 'debug' | 'active_variant' | 'legacy'
    structure_kind: str                     # 'empty' | 'open_table_50' | 'constrained_shelf' | 'legacy_table40' | 'legacy_table50' | 'legacy_shelf_single'
    floor_height_m: float | None
    clearance_m: float | None
    asset_pack: str                         # 'none' | 'mixed' | 'ycb' | 'builtin_8' | 'legacy_4' | 'single_cube'
    impl_class: str
    purpose_zh: str
    main_dependents_zh: str
    formal_replacement: str = ''
    formal_alias: str = ''


def resolve_asset_pack(
    asset_pack: AssetPackName = 'mixed',
    *,
    require_converted_usd: bool = True,
) -> tuple[tuple[ShelfObjectSpec, ...], str]:
    """按资产包名称解析物体规格目录与默认目标名（显式区分物体资产与物理环境结构）。"""
    pack = str(asset_pack).strip().lower()
    if pack not in VALID_ASSET_PACKS:
        raise ValueError(f'Unknown asset_pack={asset_pack!r}; valid options: {VALID_ASSET_PACKS}')

    from mobile_manipulator.scene.unified_shelf_scene import EXP03C_DEFAULT_OBJECTS

    if pack == 'builtin':
        return EXP03C_DEFAULT_OBJECTS, EXP03C_DEFAULT_OBJECTS[0].name

    from mobile_manipulator.assets.ycb_registry import build_ycb_shelf_object_specs
    ycb_objs = build_ycb_shelf_object_specs(require_converted_usd=require_converted_usd)
    if pack == 'ycb':
        return ycb_objs, ycb_objs[0].name
    # mixed = 内置 8 实例（含复合瓶肩水瓶/标准盒罐/挡板）+ YCB 真实扫描物体
    return (EXP03C_DEFAULT_OBJECTS + ycb_objs), ycb_objs[0].name


def build_open_table_scene_cfg(
    *,
    asset_pack: AssetPackName = 'mixed',
    table_height_m: float = 0.50,
    shelf_inner_width_m: float = 0.96,
    shelf_depth_m: float = 0.45,
    shelf_front_edge_x_m: float = 0.90,
    enable_indoor_lighting: bool = True,
    default_target_name: str | None = None,
    require_converted_usd: bool = True,
):
    """构造正式研究环境 1：50 cm 高开放桌面（默认参数与 `exp04_table50_mixed` 逐字段一致）。"""
    from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg

    objs, auto_default = resolve_asset_pack(asset_pack, require_converted_usd=require_converted_usd)
    return UnifiedShelfSceneCfg(
        shelf_floor_height=float(table_height_m),
        shelf_clearance_m=0.35,
        shelf_inner_width=float(shelf_inner_width_m),
        shelf_depth=float(shelf_depth_m),
        shelf_front_edge_x=float(shelf_front_edge_x_m),
        include_side_walls=False,
        include_back_wall=False,
        include_ceiling=False,
        rack_style='open_table',
        shelf_color=(0.76, 0.78, 0.80),
        frame_color=(0.24, 0.27, 0.31),
        enable_indoor_lighting=bool(enable_indoor_lighting),
        enable_shelf_led_strip=False,
        objects=objs,
        default_target_name=default_target_name or auto_default,
    )


def build_constrained_shelf_scene_cfg(
    *,
    clearance_m: float = 0.35,
    asset_pack: AssetPackName = 'mixed',
    shelf_floor_height_m: float = 0.50,
    shelf_inner_width_m: float = 0.96,
    shelf_depth_m: float = 0.45,
    shelf_front_edge_x_m: float = 0.90,
    include_side_walls: bool = True,
    include_back_wall: bool = True,
    include_ceiling: bool = True,
    enable_indoor_lighting: bool = True,
    enable_shelf_led_strip: bool = True,
    default_target_name: str | None = None,
    require_converted_usd: bool = True,
):
    """构造正式研究环境 2：50 cm 操作层三层受限货架（默认参数与 `exp04_rack35_mixed` 逐字段一致）。"""
    from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg

    objs, auto_default = resolve_asset_pack(asset_pack, require_converted_usd=require_converted_usd)
    return UnifiedShelfSceneCfg(
        shelf_floor_height=float(shelf_floor_height_m),
        shelf_clearance_m=float(clearance_m),
        shelf_inner_width=float(shelf_inner_width_m),
        shelf_depth=float(shelf_depth_m),
        shelf_front_edge_x=float(shelf_front_edge_x_m),
        include_side_walls=bool(include_side_walls),
        include_back_wall=bool(include_back_wall),
        include_ceiling=bool(include_ceiling),
        rack_style='three_tier_warehouse',
        shelf_color=(0.76, 0.78, 0.80),
        frame_color=(0.24, 0.27, 0.31),
        enable_indoor_lighting=bool(enable_indoor_lighting),
        enable_shelf_led_strip=bool(enable_shelf_led_strip),
        objects=objs,
        default_target_name=default_target_name or auto_default,
    )


def resolve_scene_name(name: str) -> str:
    """将正式语义别名（`open_table_50` / `constrained_shelf_35`）解析为规范场景 ID，其他原样返回。"""
    key = str(name).strip()
    return FORMAL_SCENE_ALIASES.get(key, key)


def build_formal_or_active_scene_cfg(name: str):
    """构造正式研究主场景及其当前在用资产/净空变体（与重构前逐字段等价）。"""
    resolved = resolve_scene_name(name)
    if resolved == 'exp04_table50_mixed':
        return build_open_table_scene_cfg(asset_pack='mixed')
    if resolved == 'exp04_table50_ycb':
        return build_open_table_scene_cfg(asset_pack='ycb')
    if resolved == 'exp04_rack35_mixed':
        return build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='mixed')
    if resolved == 'exp04_rack35_ycb':
        return build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='ycb')
    if resolved == 'exp04_rack30_ycb':
        return build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='ycb')
    if resolved == 'exp04_rack35':
        return build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='builtin')
    if resolved == 'exp04_rack30':
        return build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='builtin')
    raise ValueError(f'Not a formal/active scene preset: {name!r}')


SCENE_PRESET_REGISTRY: tuple[ScenePresetInfo, ...] = (
    # --- 正式研究主场景（2 个）---
    ScenePresetInfo(
        scene_id='exp04_table50_mixed',
        status='formal',
        structure_kind='open_table_50',
        floor_height_m=0.50,
        clearance_m=None,
        asset_pack='mixed',
        impl_class='UnifiedShelfSceneCfg (rack_style=open_table)',
        purpose_zh='正式主环境 1：50 cm 高开放桌面 + 混合资产库（内置 8 物体 + YCB 扫描物体），用于开放桌面抓取基线与跨场景对照。',
        main_dependents_zh='Batch 1–7 C01/C03 桌面用例（exp04_batch1_diag/batch1_scenarios.py）、tests/grasping/test_collision_audit_and_replay.py',
        formal_alias='open_table_50',
    ),
    ScenePresetInfo(
        scene_id='exp04_rack35_mixed',
        status='formal',
        structure_kind='constrained_shelf',
        floor_height_m=0.50,
        clearance_m=0.35,
        asset_pack='mixed',
        impl_class='UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)',
        purpose_zh='正式主环境 2：50 cm 操作层 / 35 cm 主净空三层受限货架 + 混合资产库，为受限操作环境抓取与规划核心主战场。',
        main_dependents_zh='Batch 1–7 C02/C04–C10 货架用例、random_shelf_dev_v01/v02_mixed36.json、exp04_random_dev、tests/scenes/test_randomized_shelf_scenarios.py',
        formal_alias='constrained_shelf_35',
    ),
    # --- 基础调试环境（1 个）---
    ScenePresetInfo(
        scene_id='empty',
        status='debug',
        structure_kind='empty',
        floor_height_m=None,
        clearance_m=None,
        asset_pack='none',
        impl_class='None (empty stage)',
        purpose_zh='无场景物体的空白调试环境，用于自由空间底盘/机械臂/夹爪基础标定与视觉自检。',
        main_dependents_zh='sim/runtime.py 默认值、launch/mobile_manipulator_gui.py、tools/diagnostics/check_{wheel_visuals,wrist_camera}.py、exp08_batch5/local_mesh.py',
    ),
    # --- 正式架构的资产/净空参数变体（5 个）---
    ScenePresetInfo(
        scene_id='exp04_rack35_ycb',
        status='active_variant',
        structure_kind='constrained_shelf',
        floor_height_m=0.50,
        clearance_m=0.35,
        asset_pack='ycb',
        impl_class='UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)',
        purpose_zh='35 cm 三层货架纯 YCB 扫描资产变体（等价 build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack="ycb")）。',
        main_dependents_zh='random_shelf_dev_v01/v02_ycb36.json、launch/experiments/exp04_ycb_assets/*、tasks/randomized_shelf_scenarios.py',
        formal_replacement='build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack="ycb")',
    ),
    ScenePresetInfo(
        scene_id='exp04_rack30_ycb',
        status='active_variant',
        structure_kind='constrained_shelf',
        floor_height_m=0.50,
        clearance_m=0.30,
        asset_pack='ycb',
        impl_class='UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)',
        purpose_zh='30 cm 低净空压力层三层货架 + 纯 YCB 资产变体。',
        main_dependents_zh='scene_cfg.py 预设注册（压力层预留）',
        formal_replacement='build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack="ycb")',
    ),
    ScenePresetInfo(
        scene_id='exp04_table50_ycb',
        status='active_variant',
        structure_kind='open_table_50',
        floor_height_m=0.50,
        clearance_m=None,
        asset_pack='ycb',
        impl_class='UnifiedShelfSceneCfg (rack_style=open_table)',
        purpose_zh='50 cm 开放桌面 + 纯 YCB 资产变体。',
        main_dependents_zh='launch/experiments/exp04_ycb_assets/run_ycb_single_and_degraded_exp.py',
        formal_replacement='build_open_table_scene_cfg(asset_pack="ycb")',
    ),
    ScenePresetInfo(
        scene_id='exp04_rack35',
        status='active_variant',
        structure_kind='constrained_shelf',
        floor_height_m=0.50,
        clearance_m=0.35,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)',
        purpose_zh='35 cm 三层货架 + 内置 8 基础/复合刚体（用于 exp04 20 任务开发诊断集）。',
        main_dependents_zh='tasks/rack_dev_scenarios.py、launch/experiments/exp04_rack_dev/*、tests/scenes/test_exp04_runner_and_scenarios.py、tests/grasping/test_ycb_and_compound_geom.py',
        formal_replacement='build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack="builtin")',
    ),
    ScenePresetInfo(
        scene_id='exp04_rack30',
        status='active_variant',
        structure_kind='constrained_shelf',
        floor_height_m=0.50,
        clearance_m=0.30,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)',
        purpose_zh='30 cm 压力层三层货架 + 内置 8 基础/复合刚体。',
        main_dependents_zh='tasks/rack_dev_scenarios.py、launch/experiments/exp04_rack_dev/{grade,preview,run}_*.py',
        formal_replacement='build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack="builtin")',
    ),
    # --- 历史预设（14 个，归档管理并保持兼容）---
    ScenePresetInfo(
        scene_id='exp03c_shelf35',
        status='legacy',
        structure_kind='legacy_shelf_single',
        floor_height_m=0.50,
        clearance_m=0.35,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (rack_style=single_tier_legacy)',
        purpose_zh='[历史 M2C/M2D] 单层一体化 35 cm 货架（含 S1–S7 与封存未见测试集 H1–H4、正式冻结 B5）。',
        main_dependents_zh='tasks/shelf_scenarios.py（S1–S7, H1–H4）、launch/experiments/exp03c_*、exp03d_*（历史 B5 冻结基线）',
        formal_replacement='exp04_rack35_mixed',
    ),
    ScenePresetInfo(
        scene_id='exp03c_shelf30',
        status='legacy',
        structure_kind='legacy_shelf_single',
        floor_height_m=0.50,
        clearance_m=0.30,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (rack_style=single_tier_legacy)',
        purpose_zh='[历史 M2C/M2D] 单层一体化 30 cm 压力货架（含 S3b/H4 压力用例）。',
        main_dependents_zh='tasks/shelf_scenarios.py、launch/experiments/exp03c_*、exp03d_*',
        formal_replacement='build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack="mixed")',
    ),
    ScenePresetInfo(
        scene_id='exp03c_shelf35_open',
        status='legacy',
        structure_kind='legacy_shelf_single',
        floor_height_m=0.50,
        clearance_m=0.35,
        asset_pack='builtin',
        impl_class='UnifiedShelfSceneCfg (rack_style=single_tier_legacy, no side walls)',
        purpose_zh='[历史 M2C] 无侧壁消融单层货架预设。',
        main_dependents_zh='仅 scene_cfg.py 注册保留',
        formal_replacement='build_constrained_shelf_scene_cfg(include_side_walls=False)',
    ),
    ScenePresetInfo(
        scene_id='exp03a_table50',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=None,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A/M2B] 50 cm 早期四物体木桌（box/can/bottle/barrier），用于 M2A 多角度抓取与 M2B 感知退化实验。',
        main_dependents_zh='launch/experiments/exp03a_multiangle_grasp/*、exp03b_observed_grasp_candidates/*',
        formal_replacement='exp04_table50_mixed',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf25',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=0.25,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A.5] 50 cm 木桌加 25 cm 悬空顶板可达性扫描预设。',
        main_dependents_zh='launch/experiments/exp03a5_shelf_reachability/*',
        formal_replacement='exp04_rack35_mixed',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf30',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=0.30,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A.5] 50 cm 木桌加 30 cm 悬空顶板可达性扫描预设。',
        main_dependents_zh='launch/experiments/exp03a5_shelf_reachability/*',
        formal_replacement='exp04_rack35_mixed',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf35',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=0.35,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A.5/M2B] 50 cm 木桌加 35 cm 悬空顶板预设（M2B 合成数据采集与单帧评估）。',
        main_dependents_zh='launch/experiments/exp03a5_shelf_reachability/*、exp03b_observed_grasp_candidates/*',
        formal_replacement='exp04_rack35_mixed',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf40',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=0.40,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A.5] 50 cm 木桌加 40 cm 悬空顶板可达性扫描预设。',
        main_dependents_zh='launch/experiments/exp03a5_shelf_reachability/*',
        formal_replacement='exp04_rack35_mixed',
    ),
    ScenePresetInfo(
        scene_id='exp03a5_shelf45',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=0.45,
        asset_pack='legacy_4',
        impl_class='MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)',
        purpose_zh='[历史 M2A.5] 50 cm 木桌加 45 cm 悬空顶板可达性扫描预设。',
        main_dependents_zh='launch/experiments/exp03a5_shelf_reachability/*',
        formal_replacement='exp04_rack35_mixed',
    ),
    ScenePresetInfo(
        scene_id='experiment1_table50',
        status='legacy',
        structure_kind='legacy_table50',
        floor_height_m=0.50,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M1/RL-1] 早期 50 cm 宽木桌单红方块 + 蓝遮挡块预设（早期主动观察/PPO 原型）。',
        main_dependents_zh='tasks/active_view/config.py、launch/experiments/{active_view_preview,train_active_view_ppo}.py、tests/legacy/test_experiment1_scene.py、tests/foundation/test_dynamic_occluder.py',
        formal_replacement='exp04_table50_mixed',
    ),
    ScenePresetInfo(
        scene_id='tabletop40',
        status='legacy',
        structure_kind='legacy_table40',
        floor_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0/平台基线] 早期 40 cm 单红方块木桌，支撑早期真值抓取演示与大量底层碰撞/相机诊断工具。',
        main_dependents_zh='launch/missions/01..02_*.py、tools/diagnostics/check_{base_table_safety,collision_workspace,contact_semantics,ground_truth_grasp,parallel_gripper,runtime_collision_safety,tabletop_scene,training_scene,wrist_camera}.py',
        formal_replacement='exp04_table50_mixed',
    ),
    ScenePresetInfo(
        scene_id='occlusion40',
        status='legacy',
        structure_kind='legacy_table40',
        floor_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0/安全基线] 40 cm 木桌 + 固定蓝色遮挡块，保留为 Safety-1/Safety-2A 接触策略基础测试依赖。',
        main_dependents_zh='tests/foundation/test_contact_{safety,policy}.py、launch/missions/03_occlusion_scene.py、tasks/legacy/occlusion_scene.py、tools/diagnostics/check_{collision_workspace,occlusion_scene,runtime_collision_safety}.py',
        formal_replacement='exp04_table50_mixed',
    ),
    ScenePresetInfo(
        scene_id='tabletop40_wide',
        status='legacy',
        structure_kind='legacy_table40',
        floor_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0] 1.60 m 宽 40 cm 单方块桌面预设（用于早期训练桌宽验证）。',
        main_dependents_zh='tests/foundation/test_dynamic_occluder.py、tests/legacy/test_experiment1_scene.py、tools/diagnostics/check_training_scene.py',
        formal_replacement='exp04_table50_mixed',
    ),
    ScenePresetInfo(
        scene_id='occlusion40_wide',
        status='legacy',
        structure_kind='legacy_table40',
        floor_height_m=0.40,
        clearance_m=None,
        asset_pack='single_cube',
        impl_class='TabletopSceneCfg (scene/legacy/presets.py)',
        purpose_zh='[历史 M0] 1.60 m 宽 40 cm 遮挡桌面预设（experiment1_table50 的几何前身）。',
        main_dependents_zh='tasks/legacy/occlusion_scene.py、tests/legacy/test_experiment1_scene.py、tools/diagnostics/check_arm_cartesian_teleop.py',
        formal_replacement='exp04_table50_mixed',
    ),
)

_PRESET_BY_ID: dict[str, ScenePresetInfo] = {p.scene_id: p for p in SCENE_PRESET_REGISTRY}


def list_scene_presets(*, status: SceneStatus | None = None) -> list[ScenePresetInfo]:
    """按状态筛选场景预设（'formal' | 'debug' | 'active_variant' | 'legacy' | None）。"""
    if status is None:
        return list(SCENE_PRESET_REGISTRY)
    return [p for p in SCENE_PRESET_REGISTRY if p.status == status]


def get_scene_preset_info(name: str) -> ScenePresetInfo:
    """按场景 ID 或正式别名查询结构化元数据。"""
    resolved = resolve_scene_name(name)
    if resolved not in _PRESET_BY_ID:
        raise ValueError(f'Unknown scene preset {name!r}; available: {sorted(_PRESET_BY_ID.keys())}')
    return _PRESET_BY_ID[resolved]


def render_scene_presets_markdown() -> str:
    """生成全部 22 个场景 ID 的中文结构/状态/依赖对照表。"""
    status_zh = {
        'formal': '正式研究主环境',
        'debug': '基础调试环境',
        'active_variant': '正式架构参数变体',
        'legacy': '历史归档（保留兼容）',
    }
    lines = [
        '| 场景 ID | 正式别名/推荐替代 | 状态 | 物理结构与参数 | 物体资产 | 底层配置类 | 用途与主要依赖 |',
        '|---|---|---|---|---|---|---|',
    ]
    for p in SCENE_PRESET_REGISTRY:
        alias_or_rep = f'`{p.formal_alias}`' if p.formal_alias else (f'推荐 `{p.formal_replacement}`' if p.formal_replacement else '—')
        h_str = f'底板 {int(round(p.floor_height_m * 100))} cm' if p.floor_height_m is not None else '无物理物体'
        c_str = f' / 净高 {int(round(p.clearance_m * 100))} cm' if p.clearance_m is not None else ''
        lines.append(
            f'| `{p.scene_id}` | {alias_or_rep} | {status_zh[p.status]} | {p.structure_kind} ({h_str}{c_str}) | `{p.asset_pack}` | `{p.impl_class}` | {p.purpose_zh} 主要依赖：{p.main_dependents_zh} |'
        )
    return '\n'.join(lines) + '\n'


__all__ = [
    'AssetPackName',
    'FORMAL_SCENE_ALIASES',
    'FORMAL_SCENE_IDS',
    'SCENE_PRESET_REGISTRY',
    'ScenePresetInfo',
    'SceneStatus',
    'VALID_ASSET_PACKS',
    'build_constrained_shelf_scene_cfg',
    'build_formal_or_active_scene_cfg',
    'build_open_table_scene_cfg',
    'get_scene_preset_info',
    'list_scene_presets',
    'render_scene_presets_markdown',
    'resolve_asset_pack',
    'resolve_scene_name',
]
