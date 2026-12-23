"""兼容入口：历史 M2A/M2A.5 多物体桌面场景实现已归档至 `mobile_manipulator.scene.legacy.multi_object_scene`。"""
import sys as _sys
from mobile_manipulator.scene.legacy import multi_object_scene as _impl

_sys.modules[__name__] = _impl
