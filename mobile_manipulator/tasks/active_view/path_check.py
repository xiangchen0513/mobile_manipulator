"""固定场景的保守 OBB/FK 路径筛查；不是通用规划器或连续碰撞证明。"""
import numpy as np
from scipy.spatial.transform import Rotation
from mobile_manipulator.scene.collision_geometry import (
    UrdfBodyPoses, collect_collision_geometry, pose_matrix, world_box, box_separation)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.config import ARM_CONTROL_CFG


class PathRejected(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(f'conservative path rejected (OBB overlap is not proof of mesh collision): {report}')


class FixedScenePathCheck:
    def __init__(self, runtime, cfg):
        self.runtime, self.cfg = runtime, cfg
        self.fk = UrdfBodyPoses(KINEMATICS_URDF)
        states = runtime.robot.data.body_state_w[0].detach().cpu().numpy()
        self.actual = {name: pose_matrix(s[:3], s[3:7]) for name, s in zip(runtime.robot.body_names, states)}
        self.root = self.actual['base_footprint']
        self.joints = dict(zip(runtime.robot.joint_names, runtime.robot.data.joint_pos[0].cpu().tolist()))
        # New parallel fingers are NOT the old URDF rotational finger chain.
        # Gripper remains at this measured open displacement throughout this task.
        self.finger_offsets = {n: np.linalg.inv(self.actual['xarm_link6']) @ self.actual[n]
                               for n in ('xarm_left_finger', 'xarm_right_finger')}
        self.scene_poses = runtime.scene.collision_body_poses()
        rows = [s for s in collect_collision_geometry(runtime.sim.stage) if s['enabled'] and 'local_min' in s]
        self.robot_shapes = [s for s in rows if s['path'].startswith('/World/Robot/')]
        self.scene_shapes = [s for s in rows if s['path'].startswith('/World/Scene/')]
        if not self.robot_shapes or not self.scene_shapes:
            raise ValueError('missing geometry for path screening')
        # Include mounted camera/decoration visible envelope in addition to physical colliders.
        lo, hi = runtime.body_local_bounds['xarm_link6']
        self.robot_shapes.append(dict(path='camera_and_tool_visual_envelope', body='xarm_link6',
                                      local_min=lo, local_max=hi))
        predicted = self.bodies(runtime.actual_arm_q())
        self.fk_errors = {n: float(np.linalg.norm(predicted[n][:3, 3]-T[:3, 3])) for n, T in self.actual.items()}
        self.fk_rotation_error = max(float(Rotation.from_matrix(predicted[n][:3, :3].T @ T[:3, :3]).magnitude())
                                     for n, T in self.actual.items())
        if max(self.fk_errors.values()) > .002 or self.fk_rotation_error > .005:
            raise ValueError(f'FK/runtime mismatch: {self.fk_errors}, rotation={self.fk_rotation_error}')

    def bodies(self, q):
        joints = {**self.joints, **dict(zip(ARM_CONTROL_CFG.joint_names, q))}
        poses = self.fk.evaluate(self.root, joints)
        for name, offset in self.finger_offsets.items():
            poses[name] = poses['xarm_link6'] @ offset
        return {**poses, **self.scene_poses}

    def check(self, start, end):
        start, end = np.asarray(start), np.asarray(end)
        limits = np.asarray(self.runtime.arm_joint_limits)
        if not np.isfinite([start, end]).all() or ((np.minimum(start, end) < limits[:, 0]) |
                                                   (np.maximum(start, end) > limits[:, 1])).any():
            raise ValueError('path violates joint position limits')
        if self.cfg.speed_rad_s > min(self.runtime.arm_velocity_limits):
            raise ValueError('path speed exceeds actuator velocity limits')
        count = max(2, int(np.ceil(np.max(abs(end-start))/self.cfg.path_sample_rad))+1)
        external_min, self_min, pair = float('inf'), float('inf'), None
        self_pair = self_sample = self_q = None
        for sample, q in enumerate(np.linspace(start, end, count)):
            poses = self.bodies(q)
            boxes = [(s, world_box(s, poses)) for s in self.robot_shapes]
            for a, box in boxes:
                for b in self.scene_shapes:
                    gap = box_separation(box, world_box(b, poses))
                    if gap < external_min:
                        external_min, pair = gap, [a['path'], b['path']]
                # Selected nonadjacent pairs for this folded-arm corridor only.
                for b, other in boxes:
                    tool = a['body'] in ('xarm_link6', 'xarm_left_finger', 'xarm_right_finger')
                    other_arm = a['body'] in ('xarm_link3', 'xarm_link4', 'xarm_link5')
                    selected = ((tool and b['body'] in ('base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3')) or
                                (other_arm and b['body'] == 'base_footprint'))
                    if selected:
                        gap = box_separation(box, other)
                        if gap < self_min:
                            self_min, self_pair = gap, [a['path'], b['path']]
                            self_sample, self_q = sample, q.tolist()
        row = dict(samples=count, max_sample_delta_rad=self.cfg.path_sample_rad,
                   external_clearance_lower_bound_m=external_min, selected_self_clearance_m=self_min,
                   closest_external_pair=pair, closest_self_pair=self_pair,
                   self_min_sample=self_sample, self_min_q_rad=self_q, speed_rad_s=self.cfg.speed_rad_s,
                   general_self_collision='NOT COVERED: only selected nonadjacent pairs')
        if external_min < self.cfg.clearance_m or self_min < self.cfg.self_clearance_m:
            raise PathRejected(row)
        return row

    def camera_pose(self, q):
        return self.bodies(q)['xarm_camera_color_optical_frame']
