"""兼容重导出入口：主实现已迁移至 `mobile_manipulator.perception.real.real_offline_intake`。

使用规范模块别名以保持单一模块对象、类对象身份及历史脚本 100% 兼容。
"""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module('mobile_manipulator.perception.real.real_offline_intake')
if __name__ == '__main__':
    raise SystemExit(_impl.main())
_sys.modules[__name__] = _impl
