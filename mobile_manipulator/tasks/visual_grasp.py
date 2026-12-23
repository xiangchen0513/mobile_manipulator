"""兼容入口：早期 RL-2 视觉抓取辅助任务已归档至 `mobile_manipulator.tasks.legacy.visual_grasp`。"""
import sys as _sys
from mobile_manipulator.tasks.legacy import visual_grasp as _impl

_sys.modules[__name__] = _impl
