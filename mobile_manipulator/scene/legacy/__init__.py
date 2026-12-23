"""历史场景归档包（保留原行为与调用兼容，供历史实验复现与早期基础安全测试使用）。"""
from mobile_manipulator.scene.legacy.presets import (
    LEGACY_SCENE_NAMES,
    OccluderCfg,
    TabletopSceneCfg,
    build_legacy_scene_cfg,
)

__all__ = [
    'LEGACY_SCENE_NAMES',
    'OccluderCfg',
    'TabletopSceneCfg',
    'build_legacy_scene_cfg',
]
