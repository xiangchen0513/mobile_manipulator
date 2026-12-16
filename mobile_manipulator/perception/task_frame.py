"""M2C+ 局部任务坐标系（task_frame）与统一底盘位姿接口（BasePoseProvider）。

研究边界与设计契约（2026-12-16 正式收敛）：
1. 本硕士课题以仿真为主，假设机器人已抵达预设操作区域，底盘局部位姿、机械臂关节状态、
   相机内外参与手眼标定已知；不引入 ICP、SLAM 或定位网络。
2. M2C 首版仅实现仿真理想位姿（IdealSimBasePoseProvider）：
   - 静止底盘多视角点云经机械臂 FK 与相机外参统一到 task_frame；
   - M2D 开放底盘移动后，同一接口直接叠加底盘在 task_frame 中的相对位姿变换；
   - 后期若做可选定位噪声鲁棒性消融，可平滑派生子类，不影响主方法训练。
3. 策略网络与 Ch.3 评价特征一律使用本模块提供的机器人相对状态变换（base-relative），
   严禁直接向学习模型输入世界绝对坐标。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class BasePose2D:
    """平面移动底盘在 task_frame 中的 2D 位姿 (x, y, yaw_rad)。"""
    x: float
    y: float
    yaw: float = 0.0

    def as_tuple(self) -> tuple[float, float, float]:
        return (float(self.x), float(self.y), float(self.yaw))

    def to_matrix(self) -> np.ndarray:
        """返回 4x4 齐次变换矩阵 T_task_base。"""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        T = np.eye(4, dtype=np.float64)
        T[0, 0], T[0, 1] = c, -s
        T[1, 0], T[1, 1] = s, c
        T[0, 3], T[1, 3] = float(self.x), float(self.y)
        return T

    def inv_matrix(self) -> np.ndarray:
        """返回 4x4 逆变换 T_base_task。"""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        R_t = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t = np.array([float(self.x), float(self.y), 0.0], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_t
        T[:3, 3] = -(R_t @ t)
        return T

    def point_to_base_frame(self, p_task: np.ndarray) -> np.ndarray:
        """将 task_frame 中的 3D 点转换至底盘自身坐标系（消除世界绝对坐标依赖）。"""
        p = np.asarray(p_task, dtype=np.float64)
        dx = p[0] - self.x
        dy = p[1] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * dx + s * dy, -s * dx + c * dy, p[2]], dtype=np.float64)


class TaskFrame:
    """抓取任务固定局部坐标系 task_frame（在任务开始时锚定，支持任意原点/朝向偏移）。"""

    def __init__(
        self,
        origin_world_xy: tuple[float, float] = (0.0, 0.0),
        yaw_world_rad: float = 0.0,
        z_world_m: float = 0.0,
    ):
        self.origin_world_xy = (float(origin_world_xy[0]), float(origin_world_xy[1]))
        self.yaw_world_rad = float(yaw_world_rad)
        self.z_world_m = float(z_world_m)

        c, s = math.cos(self.yaw_world_rad), math.sin(self.yaw_world_rad)
        self.T_world_task = np.eye(4, dtype=np.float64)
        self.T_world_task[0, 0], self.T_world_task[0, 1] = c, -s
        self.T_world_task[1, 0], self.T_world_task[1, 1] = s, c
        self.T_world_task[0, 3] = self.origin_world_xy[0]
        self.T_world_task[1, 3] = self.origin_world_xy[1]
        self.T_world_task[2, 3] = self.z_world_m

        R_t = self.T_world_task[:3, :3].T
        self.T_task_world = np.eye(4, dtype=np.float64)
        self.T_task_world[:3, :3] = R_t
        self.T_task_world[:3, 3] = -(R_t @ self.T_world_task[:3, 3])

    @classmethod
    def identity(cls) -> 'TaskFrame':
        """与仿真世界系重合的默认局部任务系（便于与历史 M1/M2A/M2B 坐标无缝对齐）。"""
        return cls((0.0, 0.0), 0.0, 0.0)

    def world_to_task_pose(self, T_world_obj: np.ndarray) -> np.ndarray:
        return self.T_task_world @ np.asarray(T_world_obj, dtype=np.float64)

    def task_to_world_pose(self, T_task_obj: np.ndarray) -> np.ndarray:
        return self.T_world_task @ np.asarray(T_task_obj, dtype=np.float64)

    def world_to_task_points(self, pts_w: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_w, dtype=np.float64)
        if pts.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        R = self.T_task_world[:3, :3]
        t = self.T_task_world[:3, 3]
        return pts.reshape(-1, 3) @ R.T + t

    def task_to_world_points(self, pts_t: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_t, dtype=np.float64)
        if pts.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        R = self.T_world_task[:3, :3]
        t = self.T_world_task[:3, 3]
        return pts.reshape(-1, 3) @ R.T + t

    def base_pose_world_to_task(self, base_pose_w: tuple[float, float, float]) -> BasePose2D:
        bx, by, byaw = float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])
        p_t = self.world_to_task_points(np.array([[bx, by, self.z_world_m]], dtype=np.float64))[0]
        yaw_t = math.atan2(math.sin(byaw - self.yaw_world_rad), math.cos(byaw - self.yaw_world_rad))
        return BasePose2D(x=float(p_t[0]), y=float(p_t[1]), yaw=float(yaw_t))

    def base_pose_task_to_world(self, base_pose_t: BasePose2D) -> tuple[float, float, float]:
        p_w = self.task_to_world_points(np.array([[base_pose_t.x, base_pose_t.y, 0.0]], dtype=np.float64))[0]
        yaw_w = math.atan2(
            math.sin(base_pose_t.yaw + self.yaw_world_rad),
            math.cos(base_pose_t.yaw + self.yaw_world_rad),
        )
        return (float(p_w[0]), float(p_w[1]), float(yaw_w))


class BasePoseProvider(ABC):
    """统一底盘位姿提供接口（M2C 首版仅实现仿真理想位姿，M2D 直接复用）。"""

    mode_name: str = 'abstract'

    def __init__(self, task_frame: TaskFrame | None = None):
        self.task_frame: TaskFrame = task_frame or TaskFrame.identity()

    @abstractmethod
    def get_base_pose_task(self) -> BasePose2D:
        """返回当前底盘在 task_frame 中的 2D 位姿。"""

    def get_base_pose_world(self) -> tuple[float, float, float]:
        return self.task_frame.base_pose_task_to_world(self.get_base_pose_task())

    def camera_pose_in_task(self, T_world_optical: np.ndarray) -> np.ndarray:
        """将当前帧光学相机外参统一变换至 task_frame：T_task_optical = T_task_world @ T_world_optical。"""
        return self.task_frame.world_to_task_pose(T_world_optical)


class IdealSimBasePoseProvider(BasePoseProvider):
    """M2C 首版：仿真理想底盘位姿提供器（可绑定实时 SimulationRuntime 或离线缓存静态位姿）。"""

    mode_name: str = 'ideal_sim'

    def __init__(
        self,
        *,
        runtime=None,
        static_base_pose_world: tuple[float, float, float] | None = None,
        task_frame: TaskFrame | None = None,
    ):
        super().__init__(task_frame=task_frame)
        if runtime is None and static_base_pose_world is None:
            raise ValueError('Provide either runtime or static_base_pose_world')
        self._runtime = runtime
        self._static_pose_w = tuple(float(v) for v in static_base_pose_world) if static_base_pose_world is not None else None

    def set_static_pose_world(self, base_pose_world: tuple[float, float, float]):
        self._static_pose_w = tuple(float(v) for v in base_pose_world)

    def get_base_pose_task(self) -> BasePose2D:
        if self._runtime is not None:
            root = self._runtime.robot.data.root_state_w[0].detach().cpu().numpy()
            bx, by = float(root[0]), float(root[1])
            qw, qx, qy, qz = float(root[3]), float(root[4]), float(root[5]), float(root[6])
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            return self.task_frame.base_pose_world_to_task((bx, by, yaw))
        assert self._static_pose_w is not None
        return self.task_frame.base_pose_world_to_task(self._static_pose_w)


def compute_robot_relative_features(
    base_pose_task: BasePose2D,
    est_center_task: tuple[float, float, float],
    est_size_xyz: tuple[float, float, float],
    grasp_center_task: tuple[float, float, float],
) -> dict[str, float]:
    """生成严格基于机器人当前底盘的相对状态特征（杜绝世界绝对坐标泄漏入 Ch.3/Ch.4 策略）。"""
    rel_t = base_pose_task.point_to_base_frame(np.asarray(est_center_task, dtype=np.float64))
    rel_g = base_pose_task.point_to_base_frame(np.asarray(grasp_center_task, dtype=np.float64))
    dx, dy, dz = float(est_size_xyz[0]), float(est_size_xyz[1]), float(est_size_xyz[2])
    w_min = min(dx, dy)
    aspect = dz / max(w_min, 0.015)
    return dict(
        rel_target_dx_m=round(float(rel_t[0]), 4),
        rel_target_dy_m=round(float(rel_t[1]), 4),
        rel_target_dist_m=round(float(math.hypot(rel_t[0], rel_t[1])), 4),
        grasp_rel_base_dx_m=round(float(rel_g[0]), 4),
        grasp_rel_base_dy_m=round(float(rel_g[1]), 4),
        grasp_rel_base_dist_m=round(float(math.hypot(rel_g[0], rel_g[1])), 4),
        target_est_height_m=round(dz, 4),
        target_est_width_min_m=round(w_min, 4),
        target_est_aspect_ratio=round(float(aspect), 3),
    )
