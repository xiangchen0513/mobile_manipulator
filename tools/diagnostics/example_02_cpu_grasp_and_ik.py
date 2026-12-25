#!/usr/bin/env python3
"""示例二（纯 CPU，无 Isaac Sim / 无 GPU）：加载 cpu_baseline profile，在合成目标上生成抓姿并求解预抓/抓取 IK。

运行方式：
  PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_02_cpu_grasp_and_ik.py
"""
from __future__ import annotations

import json
import numpy as np

from mobile_manipulator.grasping.interface import (
    GraspObservationInput,
    GripperFrameAdapter,
)
from mobile_manipulator.kinematics.ik import IKPoseRequest
from mobile_manipulator.modules import load_infrastructure
from mobile_manipulator.perception.geometry.geometry_fit import fit_single_view_geometry


def _make_synthetic_box_points() -> np.ndarray:
    xs = np.linspace(1.012, 1.088, 7)
    ys = np.linspace(-0.028, 0.028, 7)
    zs = np.linspace(0.502, 0.595, 7)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)


def main() -> int:
    infra = load_infrastructure(profile='cpu_baseline')
    generator = infra.create('grasp_generation')
    ik_solver = infra.create('ik')
    planner = infra.create('grasp_planning')

    base_pose = (0.28, 0.0, 0.0)
    target_pts = _make_synthetic_box_points()
    est = fit_single_view_geometry(
        target_pts,
        camera_pos_w=np.array([0.74, 0.0, 0.63]),
        table_height_m=0.50,
        shape_family_hint='cuboid',
    )
    obs = GraspObservationInput(
        target_points_w=target_pts,
        obstacle_points_w=np.empty((0, 3), dtype=np.float64),
        base_pose_w=base_pose,
        est_geometry=est,
        floor_z_m=0.50,
        shelf_front_edge_x=0.90,
        target_class='box',
    )
    proposals = generator.generate(obs)
    adapter = GripperFrameAdapter()
    adapted = [adapter.adapt(p, obs, planner=planner.planner) for p in proposals]
    valid_adapted = [a for a in adapted if a.adapted_ok and a.l1_ok and a.grasp is not None]

    ik_summary = []
    n_both_feasible = 0
    try:
        for item in valid_adapted[:12]:
            g = item.grasp
            if g is None:
                continue
            flips = tuple(item.proposal.metadata.get('allowed_flips', (False, True)))
            g_ok = False
            p_ok = False
            for fl in flips:
                sols = ik_solver.solve_batch([
                    IKPoseRequest.from_grasp_pose(f'{item.proposal.candidate_id}/g/{fl}', base_pose, g, pregrasp=False, flip_180=fl),
                    IKPoseRequest.from_grasp_pose(f'{item.proposal.candidate_id}/p/{fl}', base_pose, g, pregrasp=True, flip_180=fl),
                ])
                if sols[0].any_feasible and sols[1].any_feasible:
                    g_ok = True
                    p_ok = True
                    break
                g_ok = g_ok or bool(sols[0].any_feasible)
                p_ok = p_ok or bool(sols[1].any_feasible)
            if g_ok and p_ok:
                n_both_feasible += 1
            if len(ik_summary) < 5 or (g_ok and p_ok and len(ik_summary) < 8):
                ik_summary.append({
                    'candidate_id': item.proposal.candidate_id,
                    'grasp_ik_ok': g_ok,
                    'pregrasp_ik_ok': p_ok,
                })
    finally:
        ik_solver.close()

    report = {
        'example': 'example_02_cpu_grasp_and_ik',
        'profile': 'cpu_baseline',
        'actual_algorithms_called': [
            'fit_single_view_geometry',
            f'grasp_generation:{infra.selected_method("grasp_generation")}',
            'GripperFrameAdapter',
            f'ik:{infra.selected_method("ik")}',
        ],
        'data_kind': 'synthetic_cuboid_pointcloud_no_sim',
        'external_weights_or_env_required': 'none (base Python CPU only; segmentation/mapping explicitly disabled)',
        'collision_checked': False,
        'collision_note': '本示例仅演示纯运动学抓取生成与预抓/抓取 IK，未执行场景 OBB 或 ESDF 碰撞核验。',
        'eligible_for_physical_submission': False,
        'physical_executed': None,
        'physical_success': None,
        'n_raw_proposals': len(proposals),
        'n_adapted_l1_pass': len(valid_adapted),
        'n_checked_for_ik': min(12, len(valid_adapted)),
        'n_grasp_and_pregrasp_ik_feasible': n_both_feasible,
        'sample_ik_results': ik_summary,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
