"""兼容入口：历史 M0 RGB-D 真值抓取演示任务已归档至 `mobile_manipulator.tasks.legacy.ground_truth_grasp_rgbd`。"""
import sys as _sys
from mobile_manipulator.tasks.legacy import ground_truth_grasp_rgbd as _impl

_sys.modules[__name__] = _impl
