"""高精度纯 NumPy 受限 DLS IK（原 tasks/grasp_executor_6dof.py::FastConstrainedIK 主实现）。"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec
from mobile_manipulator.kinematics.chain import (
    XARM6_COMFORT_LIMITS_DEG,
    _extract_chain_constants,
    load_arm_joint_limits,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF


class FastConstrainedIK:
    """高精度纯 NumPy 受限 DLS IK（与 UrdfArmChain 双精度等价，直接在 TCP 处校验误差）。"""

    def __init__(self, urdf_path=KINEMATICS_URDF, comfort_limits_deg=XARM6_COMFORT_LIMITS_DEG):
        self.steps, self.p_off, self.r_off_mat = _extract_chain_constants(urdf_path)
        raw = load_arm_joint_limits(urdf_path)
        comf = np.deg2rad(np.asarray(comfort_limits_deg, dtype=float))
        self.limits = np.column_stack([
            np.maximum(raw[:, 0], comf[:, 0]),
            np.minimum(raw[:, 1], comf[:, 1]),
        ])
        self.max_shoulder_to_eef_m = 0.775

    def fk_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.zeros(3, dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        origins = np.empty((6, 3), dtype=np.float64)
        axes = np.empty((6, 3), dtype=np.float64)
        j = 0
        for is_rev, xyz, Rf, _ in self.steps:
            p = p + R @ xyz
            R = R @ Rf
            if is_rev:
                origins[j] = p
                axes[j] = R[:, 2]
                c, s = math.cos(float(q[j])), math.sin(float(q[j]))
                R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                j += 1
        jac = np.empty((6, 6), dtype=np.float64)
        for i in range(6):
            ax = axes[i]
            d = p - origins[i]
            jac[0, i] = ax[1] * d[2] - ax[2] * d[1]
            jac[1, i] = ax[2] * d[0] - ax[0] * d[2]
            jac[2, i] = ax[0] * d[1] - ax[1] * d[0]
            jac[3:, i] = ax
        return p, R, jac

    def tcp_world_pose(self, base_pose: tuple[float, float, float], q: np.ndarray, tcp_offset_z: float) -> tuple[np.ndarray, np.ndarray]:
        """计算给定底盘与关节角下真实 TCP 世界位置与旋转矩阵。"""
        bx, by, byaw = base_pose
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.p_off
        arm_R = R_root @ self.r_off_mat
        p_eef, R_eef, _ = self.fk_jac(q)
        p_w = arm_p + arm_R @ (p_eef + R_eef[:, 2] * float(tcp_offset_z))
        R_w = arm_R @ R_eef
        return p_w, R_w

    def world_to_arm(self, base_pose: tuple[float, float, float], p_w: np.ndarray, R_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """将世界系末端法兰位姿转换到机械臂基座坐标系（与 GraspPlanner6D._world_to_arm 严格一致）。"""
        bx, by, byaw = base_pose
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.p_off
        arm_R = R_root @ self.r_off_mat
        return arm_R.T @ (np.asarray(p_w, dtype=np.float64) - arm_p), arm_R.T @ np.asarray(R_w, dtype=np.float64)

    def solve(
        self,
        goal_p_arm: np.ndarray,
        goal_R_arm: np.ndarray,
        seed: np.ndarray,
        *,
        max_iter: int = 180,
        damping: float = 0.04,
        pos_tol: float = 0.0025,
        rot_tol: float = math.radians(1.2),
    ):
        dx = float(goal_p_arm[0])
        dy = float(goal_p_arm[1])
        dz = float(goal_p_arm[2]) - 0.267
        if dx * dx + dy * dy + dz * dz > self.max_shoulder_to_eef_m ** 2:
            return seed, False, math.sqrt(dx * dx + dy * dy + dz * dz), math.pi

        q = np.clip(np.asarray(seed, dtype=np.float64).copy(), self.limits[:, 0] + 0.02, self.limits[:, 1] - 0.02)
        lo = self.limits[:, 0] + 0.02
        hi = self.limits[:, 1] - 0.02
        lam2_I = (damping * damping) * np.eye(6, dtype=np.float64)
        best_err = 1e9
        stale = 0
        for it in range(max_iter):
            p, R, jac = self.fk_jac(q)
            ep = goal_p_arm - p
            er = _rotmat_to_rotvec(goal_R_arm @ R.T)
            pe = float(math.sqrt(ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]))
            re = float(math.sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]))
            if pe <= pos_tol and re <= rot_tol:
                return q, True, pe, re
            tot = pe + 0.15 * re
            if tot < best_err - 1e-4:
                best_err = tot
                stale = 0
            else:
                stale += 1
                if stale >= 22 and it >= 35:
                    return q, False, pe, re
            err = np.array([ep[0], ep[1], ep[2], er[0], er[1], er[2]], dtype=np.float64)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2_I, err)
            scale = min(1.0, 0.25 / max(float(np.max(np.abs(dq))), 1e-12))
            q = np.clip(q + 0.72 * scale * dq, lo, hi)
        p, R, _ = self.fk_jac(q)
        ep = goal_p_arm - p
        er = _rotmat_to_rotvec(goal_R_arm @ R.T)
        return q, False, float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def metrics_at_tcp(self, q: np.ndarray, tcp_offset_z: float) -> tuple[float, float]:
        """返回最小舒适关节裕度（度）与归一化 6D TCP 雅可比最小奇异值。"""
        margins = np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q)
        min_margin_deg = float(np.rad2deg(np.min(margins)))
        _, R, jac = self.fk_jac(q)
        r_vec = R[:, 2] * float(tcp_offset_z)
        jac_tcp = jac.copy()
        for i in range(6):
            jac_tcp[:3, i] = jac[:3, i] + np.cross(jac[3:, i], r_vec)
        jac_6d = jac_tcp.copy()
        jac_6d[3:, :] *= 0.25
        sv = np.linalg.svd(jac_6d, compute_uv=False)
        return min_margin_deg, float(sv[-1])
