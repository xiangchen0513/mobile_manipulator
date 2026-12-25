"""正式研究环境 1：50 cm 开放桌面包入口。"""
from mobile_manipulator.scene.open_table.config import (
    OpenTableSceneCfg,
    build_open_table_scene_cfg,
)
from mobile_manipulator.scene.open_table.geometry import build_open_table_static_parts

__all__ = [
    'OpenTableSceneCfg',
    'build_open_table_scene_cfg',
    'build_open_table_static_parts',
]
