"""兼容重导出入口：在线诊断已迁至 `grasping/online_diagnostics.py`，离线真值诊断已隔离至 `evaluation/offline_diagnostics.py`。

新代码请分别导入：
- 在线路径：`mobile_manipulator.grasping.online_diagnostics.compute_online_grasp_diagnostics`（零 evaluation 依赖）；
- 离线评测：`mobile_manipulator.evaluation.offline_diagnostics.compute_offline_gt_grasp_diagnostics`。
"""
from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.gripper_geometry import (
    FINGER_BACK_Z_M,
    FINGER_BOX_HALF_XYZ_M,
    FINGER_HALF_X_M,
    FINGER_HALF_Y_M,
    FINGER_TIP_Z_M,
    FINGERTIP_Z_FROM_EEF_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    PALM_FRONT_Z_M,
    PARALLEL_FINGER_CENTER_Z_M,
    USABLE_FINGER_DEPTH_M,
    _open_finger_boxes,
)
from mobile_manipulator.contracts.math_utils import _points_to_box_signed_distance
from mobile_manipulator.evaluation.compound_geom_eval import (
    ExactObjectGeometry,
    signed_distance_box_to_geom,
)
from mobile_manipulator.evaluation.offline_diagnostics import compute_offline_gt_grasp_diagnostics
from mobile_manipulator.grasping.online_diagnostics import (
    _compute_common_surface_metrics,
    _estimate_local_normal,
    _xz_patch_area_mm2,
    compute_online_grasp_diagnostics,
)
from mobile_manipulator.perception.multiview_fusion import (
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
)
from mobile_manipulator.perception.unified_local_env import (
    VOXEL_OCC_STATIC,
    UnifiedLocalEnvironment,
)
from mobile_manipulator.scene.usd_collision_validator import _fast_box_separation

__all__ = [
    'ExactObjectGeometry',
    'FINGER_BACK_Z_M',
    'FINGER_BOX_HALF_XYZ_M',
    'FINGER_HALF_X_M',
    'FINGER_HALF_Y_M',
    'FINGER_TIP_Z_M',
    'FINGERTIP_Z_FROM_EEF_M',
    'GraspPose6D',
    'LINK6_COLLIDER_CENTER',
    'LINK6_COLLIDER_HALF',
    'PALM_FRONT_Z_M',
    'PARALLEL_FINGER_CENTER_Z_M',
    'USABLE_FINGER_DEPTH_M',
    'UnifiedLocalEnvironment',
    'VOXEL_FREE',
    'VOXEL_OCC_OBSTACLE',
    'VOXEL_OCC_STATIC',
    'VOXEL_OCC_TARGET',
    'VOXEL_UNKNOWN',
    '_compute_common_surface_metrics',
    '_estimate_local_normal',
    '_fast_box_separation',
    '_open_finger_boxes',
    '_points_to_box_signed_distance',
    '_xz_patch_area_mm2',
    'compute_offline_gt_grasp_diagnostics',
    'compute_online_grasp_diagnostics',
    'signed_distance_box_to_geom',
]
