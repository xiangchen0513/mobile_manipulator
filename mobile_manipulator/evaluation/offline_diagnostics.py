"""严格离线真值抓取诊断模块（严禁任何在线感知/规划/决策模块导入）。

拆自原 `perception/grasp_diagnostics.py` 的离线真值部分；复用 `grasping/online_diagnostics.py` 中的
纯表面几何度量函数 `_compute_common_surface_metrics`，结合 `evaluation/compound_geom_eval.py` 的
精确扫描网格/复合原语进行事后分析。
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.gripper_geometry import (
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
)
from mobile_manipulator.evaluation.compound_geom_eval import (
    ExactObjectGeometry,
    signed_distance_box_to_geom,
)
from mobile_manipulator.grasping.online_diagnostics import _compute_common_surface_metrics


def compute_offline_gt_grasp_diagnostics(
    grasp: GraspPose6D,
    *,
    gt_target_geom: ExactObjectGeometry,
    T_world_gt_target: np.ndarray,
    floor_z_m: float,
    gt_neighbor_geoms_and_poses: Sequence[tuple[ExactObjectGeometry, np.ndarray]] = (),
    static_box_specs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = (),
    flipped_180: bool = False,
) -> dict[str, Any]:
    """严格离线真值诊断（基于精确扫描网格/复合原语与真值位姿，仅用于事后分析，严禁在线回流）。"""
    R_o = T_world_gt_target[:3, :3]
    p_o = T_world_gt_target[:3, 3]
    gt_pts_w = gt_target_geom.surface_points @ R_o.T + p_o[None, :]
    com_w = p_o + R_o @ (0.5 * (gt_target_geom.aabb_min + gt_target_geom.aabb_max))

    obs_chunks = []
    for ng, nT in gt_neighbor_geoms_and_poses:
        obs_chunks.append(ng.surface_points @ nT[:3, :3].T + nT[:3, 3][None, :])
    obs_pts_w = np.vstack(obs_chunks) if obs_chunks else np.empty((0, 3), dtype=np.float64)

    diag = _compute_common_surface_metrics(
        grasp,
        gt_pts_w,
        obs_pts_w,
        floor_z_m=floor_z_m,
        flipped_180=flipped_180,
        target_com_w=com_w,
        viewpoint_w=None,
        static_box_specs=static_box_specs,
    )
    # 补充精确有向距离（掌部/指体到真实复合几何体）
    R_eef = grasp.rotation_matrix(flip_180=bool(flipped_180))
    eef_w = grasp.eef_position_w()
    palm_box = (eef_w + R_eef @ LINK6_COLLIDER_CENTER, R_eef, LINK6_COLLIDER_HALF)
    diag['gt_palm_vs_target_exact_clearance_mm'] = round(
        float(signed_distance_box_to_geom(palm_box, gt_target_geom, T_world_gt_target)) * 1000.0, 2
    )
    diag['diagnostic_source'] = 'offline_gt_exact_geom'
    diag['gt_geom_kind'] = str(gt_target_geom.geom_kind)
    return diag


__all__ = ['compute_offline_gt_grasp_diagnostics']
