"""任务布局与场景实例目录（固定基准任务、开发诊断集、随机布局集与数据隔离）。

数据文件保留单一来源 `mobile_manipulator/tasks/data/*.json`；
所有封存未见样本（如 H1–H4）仅用于独立评测，严禁用于调参。
采用按需延迟导出，避免子模块之间（如 `shelf_scenarios` 与 `mobile_active_actions` /
`randomized_shelf_scenarios`）发生包初始化期循环导入。
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    'AssetSlotCatalog': ('mobile_manipulator.tasks.scenarios.rack_dev_scenarios', 'AssetSlotCatalog'),
    'DEFAULT_RACK_ASSET_CATALOG': ('mobile_manipulator.tasks.scenarios.rack_dev_scenarios', 'DEFAULT_RACK_ASSET_CATALOG'),
    'RackDevTaskMeta': ('mobile_manipulator.tasks.scenarios.rack_dev_scenarios', 'RackDevTaskMeta'),
    'build_exp04_rack_dev_v01_scenarios': ('mobile_manipulator.tasks.scenarios.rack_dev_scenarios', 'build_exp04_rack_dev_v01_scenarios'),
    'RandomScenarioMeta': ('mobile_manipulator.tasks.scenarios.randomized_shelf_scenarios', 'RandomScenarioMeta'),
    'RandomShelfGenConfig': ('mobile_manipulator.tasks.scenarios.randomized_shelf_scenarios', 'RandomShelfGenConfig'),
    'load_randomized_scenarios_json': ('mobile_manipulator.tasks.scenarios.randomized_shelf_scenarios', 'load_randomized_scenarios_json'),
    'SHELF_COMFORT_VIA_Q_RAD': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'SHELF_COMFORT_VIA_Q_RAD'),
    'SHELF_VIEWPOINTS_COMFORT_Q_RAD': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'SHELF_VIEWPOINTS_COMFORT_Q_RAD'),
    'SHELF_VIEWPOINTS_Q_RAD': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'SHELF_VIEWPOINTS_Q_RAD'),
    'SHELF_VIEWPOINT_PROFILES': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'SHELF_VIEWPOINT_PROFILES'),
    'ShelfScenarioSpec': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'ShelfScenarioSpec'),
    'build_m2c_s1_s7_scenarios': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'build_m2c_s1_s7_scenarios'),
    'build_m2d_benchmark_scenarios': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'build_m2d_benchmark_scenarios'),
    'build_m2d_heldout_unseen_scenarios': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'build_m2d_heldout_unseen_scenarios'),
    'get_shelf_viewpoints': ('mobile_manipulator.tasks.scenarios.shelf_scenarios', 'get_shelf_viewpoints'),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
