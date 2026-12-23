"""独立于仿真器的纯 NumPy 运动学、独立 IK 与可达性先验模块（chain / DLS IK / 统一切换 IK / RM4D）。"""
from .chain import (
    XARM6_COMFORT_LIMITS_DEG,
    UrdfArmChain,
    extract_chain_constants,
    get_joint_limits_rad,
    load_arm_joint_limits,
)
from .dls_ik import FastConstrainedIK
from .ik import (
    IK_CATEGORY,
    BaseIKSolver,
    CuRoboBatchIKAdapter,
    FastConstrainedIKAdapter,
    IKBranchSolution,
    IKPoseRequest,
    IKPoseResult,
    create_ik_solver,
)
from .reachability import REACHABILITY_CATEGORY, create_reachability_prior
from .rm4d import (
    ComfortRM4D,
    RM4DConfig,
    TableEnvelope50,
)

__all__ = [
    'XARM6_COMFORT_LIMITS_DEG',
    'UrdfArmChain',
    'extract_chain_constants',
    'get_joint_limits_rad',
    'load_arm_joint_limits',
    'FastConstrainedIK',
    'BaseIKSolver',
    'FastConstrainedIKAdapter',
    'CuRoboBatchIKAdapter',
    'IKBranchSolution',
    'IKPoseRequest',
    'IKPoseResult',
    'create_ik_solver',
    'IK_CATEGORY',
    'create_reachability_prior',
    'REACHABILITY_CATEGORY',
    'RM4DConfig',
    'TableEnvelope50',
    'ComfortRM4D',
]
