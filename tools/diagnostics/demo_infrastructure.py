"""纯 CPU 接口示例。从合成盒体观测生成候选并检查预抓端点 IK，不连接机器人。"""
import argparse
import json

import numpy as np

from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
from mobile_manipulator.grasping.interface import GraspObservationInput, GripperFrameAdapter
from mobile_manipulator.kinematics.ik import IKPoseRequest
from mobile_manipulator.modules import load_infrastructure
from mobile_manipulator.modules.infrastructure import DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--generator', default='offcenter_analytical',
                        choices=('centered_analytical', 'offcenter_analytical', 'offcenter_pos_only'))
    args = parser.parse_args()
    profile = load_infrastructure(args.config, overrides={
        'grasp_generation': args.generator, 'ik': 'dls_constrained_ik',
    })
    generator = profile.create('grasp_generation')
    solver = profile.create('ik')
    # 直接提供合成几何估计，跳过分割、地图、碰撞检查和轨迹执行。
    obs = GraspObservationInput(
        target_points_w=np.empty((0, 3)), obstacle_points_w=np.empty((0, 3)),
        base_pose_w=(0.28, 0.0, 0.0), target_class='box',
        est_geometry=SingleViewGeometryEstimate(
            valid=True, est_shape='cuboid', est_center_w=(1.01, 0.0, 0.55),
            est_size_xyz=(0.06, 0.045, 0.10), width_uncertainty_m=0.0,
        ),
    )
    adapter = GripperFrameAdapter()
    proposals = generator.generate(obs)
    requests = []
    for proposal in proposals:
        result = adapter.adapt(proposal, obs)
        if result.adapted_ok and result.l1_ok:
            for flip in proposal.metadata.get('allowed_flips', (False, True)):
                requests.append(IKPoseRequest.from_grasp_pose(
                    f'{proposal.candidate_id}/{flip}', obs.base_pose_w, result.grasp,
                    pregrasp=True, flip_180=flip,
                ))
    try:
        solutions = solver.solve_batch(requests)
    finally:
        solver.close()
    print(json.dumps(dict(
        input='synthetic_box', generator=generator.name, ik=solver.backend_id,
        proposals=len(proposals), pregrasp_queries=len(requests),
        reachable_endpoints=sum(s.any_feasible for s in solutions),
        collision_checked=False, physical_execution=False,
    ), indent=2))
    return 0 if solutions else 1


if __name__ == '__main__':
    raise SystemExit(main())
