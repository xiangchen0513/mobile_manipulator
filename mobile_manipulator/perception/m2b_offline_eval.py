"""兼容入口：主实现已物理隔离迁移至 `mobile_manipulator.evaluation.legacy_m2b_eval`。"""
import sys as _sys
from mobile_manipulator.evaluation import legacy_m2b_eval as _impl

_sys.modules[__name__] = _impl
