"""完整 6-DoF 抓取运动规划包（自研 GraspPlanner6D、cuRobo v2 子包与统一可切换规划接口）。

说明：保持延迟加载，不在此处导入 `torch` 或 `curobo`。
"""
from .grasp_planners import (
    GRASP_PLANNING_CATEGORY,
    BaseGraspPlanner,
    CuRoboGraspPlannerAdapter,
    SelfGraspPlannerAdapter,
    UnifiedGraspPlanResult,
    classify_self_plan_failure_stage,
    create_grasp_planner,
)
from .self_grasp_planner import GraspPlanner6D

__all__ = [
    'GraspPlanner6D',
    'UnifiedGraspPlanResult',
    'BaseGraspPlanner',
    'SelfGraspPlannerAdapter',
    'CuRoboGraspPlannerAdapter',
    'classify_self_plan_failure_stage',
    'create_grasp_planner',
    'GRASP_PLANNING_CATEGORY',
]
