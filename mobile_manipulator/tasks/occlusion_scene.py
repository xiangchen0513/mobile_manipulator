"""兼容入口：历史 M0 固定遮挡演示任务已归档至 `mobile_manipulator.tasks.legacy.occlusion_scene`。"""
import sys as _sys
from mobile_manipulator.tasks.legacy import occlusion_scene as _impl

_sys.modules[__name__] = _impl
