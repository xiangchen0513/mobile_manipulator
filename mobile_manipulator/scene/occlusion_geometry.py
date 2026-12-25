"""场景遮挡射线求交与历史夹爪走廊参考保护（从已退役的 M0 occlusion_scene 抽离的独立几何职责）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
from mobile_manipulator.project_paths import GRASP_CORRIDOR_REFERENCE_PATH

LEGACY_PREGRASP_CLEARANCE_M = 0.08


def ray_box_entry_distance(
    origin: np.ndarray,
    rays: np.ndarray,
    position: Any,
    quaternion_wxyz: Any,
    size: Any,
) -> np.ndarray:
    """按有向包围盒（OBB）精确姿态求每条射线进入盒体的最近正向距离（无交点返回 inf）。"""
    rotation = Rotation.from_quat(np.asarray(quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]).as_matrix()
    local_origin = (np.asarray(origin, dtype=np.float64) - np.asarray(position, dtype=np.float64)) @ rotation
    local_rays = np.asarray(rays, dtype=np.float64) @ rotation
    half = np.asarray(size, dtype=np.float64) / 2.0
    parallel = np.abs(local_rays) < 1e-12
    safe_rays = np.where(parallel, 1.0, local_rays)
    a = (-half - local_origin) / safe_rays
    b = (half - local_origin) / safe_rays
    near_axis = np.where(parallel, -np.inf, np.minimum(a, b))
    far_axis = np.where(parallel, np.inf, np.maximum(a, b))
    outside = np.any(parallel & (np.abs(local_origin) > half), axis=-1)
    near, far = near_axis.max(axis=-1), far_axis.min(axis=-1)
    return np.where(~outside & (far >= near) & (far > 0.0), np.maximum(near, 0.0), np.inf)


def check_legacy_g1_corridor_obstruction(demo: Any, root: Path) -> dict[str, Any]:
    """校验历史 legacy_g1 夹爪走廊参考数据不可被误用于平行夹爪（禁止跨夹爪复用旧几何证据）。"""
    if demo.gripper.cfg.driver_joint_name != GRIPPER_CONTROL_CFG.driver_joint_name:
        raise RuntimeError(
            'C3 corridor reference contains legacy_g1 finger geometry/poses; '
            "set selection.type: legacy_g1 in config/values/gripper.yaml for this diagnostic. "
            'Parallel gripper corridor reference is not validated.'
        )
    reference_path = GRASP_CORRIDOR_REFERENCE_PATH
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    if not reference.get('pass_test'):
        raise RuntimeError('C3 requires a passed C2 geometry reference')
    from mobile_manipulator.tasks.legacy.occlusion_scene import direct_grasp_obstruction
    return direct_grasp_obstruction(demo, root)


__all__ = [
    'LEGACY_PREGRASP_CLEARANCE_M',
    'check_legacy_g1_corridor_obstruction',
    'ray_box_entry_distance',
]
