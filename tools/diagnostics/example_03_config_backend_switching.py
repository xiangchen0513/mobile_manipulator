#!/usr/bin/env python3
"""示例三（纯 CPU，无 Isaac Sim / 无 GPU）：仅通过配置切换抓取生成器与可达性先验。

对比：
- centered_analytical vs offcenter_analytical
- reachability: none vs comfort_rm4d（若本地存在冻结 RM4D 地图则实算得分，否则显式标注资源缺失）

运行方式：
  PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_03_config_backend_switching.py
"""
from __future__ import annotations

import json
import numpy as np

from mobile_manipulator.grasping.interface import GraspObservationInput, GripperFrameAdapter
from mobile_manipulator.modules import load_infrastructure
from mobile_manipulator.perception.geometry.geometry_fit import fit_single_view_geometry


def _synthetic_obs() -> GraspObservationInput:
    xs = np.linspace(1.02, 1.09, 6)
    ys = np.linspace(-0.025, 0.025, 6)
    zs = np.linspace(0.502, 0.590, 6)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    est = fit_single_view_geometry(
        pts, camera_pos_w=np.array([0.74, 0.0, 0.63]), table_height_m=0.50, shape_family_hint='cuboid',
    )
    return GraspObservationInput(
        target_points_w=pts,
        obstacle_points_w=np.empty((0, 3), dtype=np.float64),
        base_pose_w=(0.28, 0.0, 0.0),
        est_geometry=est,
        floor_z_m=0.50,
        shelf_front_edge_x=0.90,
        target_class='box',
    )


def main() -> int:
    obs = _synthetic_obs()
    adapter = GripperFrameAdapter()
    base_infra = load_infrastructure(profile='cpu_baseline')

    gen_comparison = {}
    for g_method in ('centered_analytical', 'offcenter_analytical'):
        cfg_g = base_infra.with_overrides(overrides={'grasp_generation': g_method})
        gen = cfg_g.create('grasp_generation')
        props = gen.generate(obs)
        gen_comparison[g_method] = {
            'method_source': cfg_g.provenance()['categories']['grasp_generation']['method_source'],
            'n_proposals': len(props),
            'sample_ids': [p.candidate_id for p in props[:3]],
        }

    # 通过配置切换 reachability: none -> comfort_rm4d
    infra_none = base_infra.with_overrides(overrides={'reachability': 'none'})
    prior_none = infra_none.create('reachability')

    infra_rm4d = base_infra.with_overrides(overrides={'reachability': 'comfort_rm4d'})
    rm4d_health = infra_rm4d.inspect_health()['categories']['reachability']
    rm4d_demo: dict[str, object] = {
        'config_valid': rm4d_health['config_valid'],
        'backend_available': rm4d_health['backend_available'],
        'missing_resources': rm4d_health['missing_resources'],
        'sample_score': None,
    }
    if rm4d_health['backend_available']:
        rm4d = infra_rm4d.create('reachability')
        gen_off = base_infra.create('grasp_generation')
        props = gen_off.generate(obs)
        if props:
            ad = adapter.adapt(props[0], obs)
            if ad.grasp is not None:
                sc = float(rm4d.query_base_scores(
                    np.asarray(ad.grasp.grasp_center_w),
                    np.asarray(ad.grasp.approach_dir_w),
                    np.array([[0.28]]), np.array([[0.0]]), base_yaw=0.0, mode='comfort',
                )[0, 0])
                rm4d_demo['sample_score'] = round(sc, 4)

    report = {
        'example': 'example_03_config_backend_switching',
        'actual_algorithms_called': ['centered_analytical', 'offcenter_analytical', 'comfort_rm4d(if_map_present)'],
        'data_kind': 'synthetic_cuboid_pointcloud_no_sim',
        'external_weights_or_env_required': 'comfort_rm4d requires prebuilt NPZ map generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
        'collision_checked': False,
        'eligible_for_physical_submission': False,
        'physical_executed': None,
        'physical_success': None,
        'grasp_generation_switching': gen_comparison,
        'reachability_switching': {
            'none_created_object_is_none': prior_none is None,
            'comfort_rm4d': rm4d_demo,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
