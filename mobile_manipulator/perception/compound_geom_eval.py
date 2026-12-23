"""兼容入口：主实现已物理隔离迁移至 `mobile_manipulator.evaluation.compound_geom_eval`。"""
import sys as _sys
from mobile_manipulator.evaluation import compound_geom_eval as _impl

_sys.modules[__name__] = _impl
