"""基础刚体变换、旋转向量、SE(2) 底盘变换与点到 OBB 有向距离纯数学工具。"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(position, quaternion_wxyz) -> np.ndarray:
    """将位置与 (w, x, y, z) 四元数转为 4x4 齐次变换矩阵。"""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_wxyz)[[1, 2, 3, 0]]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """SO(3) 旋转矩阵转紧凑轴角向量（与历史 _rotmat_to_rotvec 数值等价）。"""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_t)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-6:
        return 0.5 * w
    if abs(math.pi - theta) < 1e-4:
        return Rotation.from_matrix(R).as_rotvec()
    return (0.5 * theta / math.sin(theta)) * w


def build_grasp_rotation(approach_dir_w: np.ndarray, closing_axis_w: np.ndarray) -> np.ndarray:
    """构造工具系 3x3 旋转矩阵 R_world_eef（+Z 沿接近方向，+Y 沿双指闭合方向）。"""
    z = np.asarray(approach_dir_w, dtype=np.float64)
    z_norm = float(np.linalg.norm(z))
    if z_norm < 1e-6:
        raise ValueError('approach_dir_w must be non-zero')
    z = z / z_norm

    y_raw = np.asarray(closing_axis_w, dtype=np.float64)
    y = y_raw - float(np.dot(y_raw, z)) * z
    y_norm = float(np.linalg.norm(y))
    if y_norm < 1e-6:
        ref = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y = np.cross(z, ref)
        y /= np.linalg.norm(y)
    else:
        y = y / y_norm
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, y, z])


def rodrigues_3x3(axis: np.ndarray, angle: float) -> np.ndarray:
    """单位轴 axis 与角度 angle (rad) 构造 3x3 旋转矩阵。"""
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array([
        [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def se2_world_to_base(base_pose: tuple[float, float, float]) -> np.ndarray:
    """返回从世界系到平面底盘 base_footprint 系的 4x4 逆变换矩阵。"""
    bx, by, byaw = float(base_pose[0]), float(base_pose[1]), float(base_pose[2])
    c, s = math.cos(byaw), math.sin(byaw)
    T_wb = np.eye(4, dtype=np.float64)
    T_wb[0, 0], T_wb[0, 1], T_wb[0, 3] = c, -s, bx
    T_wb[1, 0], T_wb[1, 1], T_wb[1, 3] = s, c, by
    return np.linalg.inv(T_wb)


def rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵转 (w, x, y, z) 单位四元数。"""
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def points_to_box_signed_distance(
    pts_w: np.ndarray,
    box_center: np.ndarray,
    box_R: np.ndarray,
    box_half: np.ndarray,
) -> float:
    """点集到定向长方体 (OBB) 的最小有向距离（正=外部净空，负=侵入深度，m）。"""
    if len(pts_w) == 0:
        return 1.0
    local = (pts_w - box_center[None, :]) @ box_R
    q = np.abs(local) - box_half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return float(np.min(outside + inside))


# 私有别名（供历史模块兼容引用）
_rotmat_to_rotvec = rotmat_to_rotvec
_rodrigues_3x3 = rodrigues_3x3
_se2_world_to_base = se2_world_to_base
_rotmat_to_wxyz = rotmat_to_wxyz
_points_to_box_signed_distance = points_to_box_signed_distance
