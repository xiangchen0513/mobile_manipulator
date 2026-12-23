"""兼容重导出入口：主实现已迁移至 `mobile_manipulator.planning.curobo.grasp_planner`。

使用规范模块别名以保持单一模块对象、类对象身份及 unittest.mock.patch.object 兼容性。
"""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module('mobile_manipulator.planning.curobo.grasp_planner')
_sys.modules[__name__] = _impl
