"""兼容重导出入口：任务布局实现已归入 `mobile_manipulator.tasks.scenarios.randomized_shelf_scenarios`。"""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module('mobile_manipulator.tasks.scenarios.randomized_shelf_scenarios')
_sys.modules[__name__] = _impl
