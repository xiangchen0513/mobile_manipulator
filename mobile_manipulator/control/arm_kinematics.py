"""共享已验证的 URDF arm-base FK/Jacobian；IK 由 Isaac Lab 提供。"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG


def _rpy(values):
    return Rotation.from_euler('xyz', values)


class UrdfArmChain:
    """Small fixed-chain FK and geometric Jacobian for this one URDF arm path."""
    def __init__(self, urdf_path, root_link='xarm_link_base', end_link='xarm_xarm_gripper_base_link'):
        xml = ET.parse(urdf_path).getroot()
        joints = {}
        for joint in xml.findall('joint'):
            parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            axis = joint.find('axis')
            joints[child] = (parent, joint.get('name'), joint.get('type'), xyz, rpy,
                             np.fromstring(axis.get('xyz', '1 0 0'), sep=' ') if axis is not None else np.array([1.,0.,0.]))
        self.joints_by_child = joints
        self.root_link = root_link
        path, cursor = [], end_link
        while cursor != root_link:
            if cursor not in joints:
                raise ValueError(f'URDF has no chain {root_link} -> {end_link}; missing {cursor}')
            entry = joints[cursor]
            path.append((cursor, *entry))
            cursor = entry[0]
        self.path = list(reversed(path))
        self.arm_joint_names = tuple(name for _, _, name, kind, *_ in self.path if kind != 'fixed')
        if self.arm_joint_names != ARM_CONTROL_CFG.joint_names:
            raise ValueError(f'Unexpected arm chain order: {self.arm_joint_names}')

    def fixed_transform(self, root_link, end_link):
        path, cursor = [], end_link
        while cursor != root_link:
            if cursor not in self.joints_by_child:
                raise ValueError(f'URDF has no fixed chain {root_link} -> {end_link}')
            entry = self.joints_by_child[cursor]
            if entry[2] != 'fixed': raise ValueError(f'{cursor} is not a fixed-link chain')
            path.append(entry); cursor = entry[0]
        p, r = np.zeros(3), Rotation.identity()
        for parent, name, kind, xyz, rpy, axis in reversed(path):
            p += r.apply(xyz); r = r * _rpy(rpy)
        return p, r

    def fk_jacobian(self, q):
        p, rot = np.zeros(3), Rotation.identity()
        axes, origins = [], []
        for _, _, name, kind, xyz, rpy, axis in self.path:
            p = p + rot.apply(xyz)
            rot = rot * _rpy(rpy)
            if kind != 'fixed':
                origins.append(p.copy())
                axes.append(rot.apply(axis / np.linalg.norm(axis)))
                index = len(axes) - 1
                rot = rot * Rotation.from_rotvec(axis / np.linalg.norm(axis) * float(q[index]))
        jac = np.zeros((6, 6))
        for i, (origin, axis) in enumerate(zip(origins, axes)):
            jac[:3, i] = np.cross(axis, p - origin)
            jac[3:, i] = axis
        return p, rot, jac


