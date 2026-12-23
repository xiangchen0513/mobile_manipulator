"""xArm6 运动学链、URDF 关节限位与冻结舒适保护限位（单一真源，纯 NumPy/SciPy）。"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.project_paths import KINEMATICS_URDF

# 覆盖 0° 顶抓、45° 斜抓与 90° 货架侧抓的实机舒适及防线束缠绕软限位（度）
XARM6_COMFORT_LIMITS_DEG = np.array([
    [-65.0,  65.0],   # q1: 前向自然偏航（查询时依据底盘朝向施加）
    [-75.0,  60.0],   # q2: 拒绝后仰奇异分支
    [-165.0, -15.0],  # q3: 标准肘上构型
    [-60.0,  60.0],   # q4: 禁止小臂大幅拧麻花
    [-65.0, 150.0],   # q5: 兼顾顶抓 (+60°~+120°) 与水平侧抓 (-45°~+10°)
    [-120.0, 120.0],  # q6: 保护腕部 D435i 线束
], dtype=float)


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
            joints[child] = (
                parent,
                joint.get('name'),
                joint.get('type'),
                xyz,
                rpy,
                np.fromstring(axis.get('xyz', '1 0 0'), sep=' ') if axis is not None else np.array([1.0, 0.0, 0.0]),
            )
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
            if entry[2] != 'fixed':
                raise ValueError(f'{cursor} is not a fixed-link chain')
            path.append(entry)
            cursor = entry[0]
        p, r = np.zeros(3), Rotation.identity()
        for parent, name, kind, xyz, rpy, axis in reversed(path):
            p += r.apply(xyz)
            r = r * _rpy(rpy)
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


def load_arm_joint_limits(urdf_path=KINEMATICS_URDF) -> np.ndarray:
    """从冻结 URDF 读取 xArm6 6 轴硬件关节弧度限位 (6, 2)。"""
    xml = ET.parse(urdf_path).getroot()
    found = {}
    for joint in xml.findall('joint'):
        lim = joint.find('limit')
        if lim is not None and joint.get('name') in ARM_CONTROL_CFG.joint_names:
            found[joint.get('name')] = (float(lim.get('lower')), float(lim.get('upper')))
    return np.array([found[name] for name in ARM_CONTROL_CFG.joint_names], dtype=float)


def get_joint_limits_rad(limit_mode: str = 'comfort', urdf_path=KINEMATICS_URDF) -> np.ndarray:
    """返回 (6, 2) 关节弧度限位：'comfort' 为冻结舒适限位；'raw_hw_offline_diag_only' 仅限离线诊断。"""
    raw = load_arm_joint_limits(urdf_path)
    if limit_mode == 'comfort':
        comf = np.deg2rad(np.asarray(XARM6_COMFORT_LIMITS_DEG, dtype=np.float64))
        return np.column_stack([
            np.maximum(raw[:, 0], comf[:, 0]),
            np.minimum(raw[:, 1], comf[:, 1]),
        ])
    if limit_mode == 'raw_hw_offline_diag_only':
        return raw.astype(np.float64)
    raise ValueError(f"Unsupported limit_mode={limit_mode!r}; expected 'comfort' or 'raw_hw_offline_diag_only'")


def extract_chain_constants(urdf_path=KINEMATICS_URDF):
    """提取 URDF 中 xArm6 各关节固定偏移与旋转矩阵，供纯 NumPy FK/Jacobian 与 DLS IK 复用。"""
    chain = UrdfArmChain(urdf_path, end_link='xarm_xarm_gripper_base_link')
    base_p_off, base_r_off = chain.fixed_transform('base_footprint', 'xarm_link_base')
    steps = []
    for child, parent, name, kind, xyz, rpy, axis in chain.path:
        R_fixed = Rotation.from_euler('xyz', rpy).as_matrix()
        steps.append((kind != 'fixed', np.asarray(xyz, dtype=np.float64), R_fixed, np.asarray(axis, dtype=np.float64)))
    return steps, np.asarray(base_p_off, dtype=np.float64), base_r_off.as_matrix()


_extract_chain_constants = extract_chain_constants
