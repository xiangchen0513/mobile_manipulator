"""兼容入口：历史 M0/M1 桌面场景实现已归档至 `mobile_manipulator.scene.legacy.tabletop_scene`。"""
import sys as _sys
from mobile_manipulator.scene.legacy import tabletop_scene as _impl

_sys.modules[__name__] = _impl
