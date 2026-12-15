"""xArm6 移动机械臂舒适约束扩展可操作度 RM4D（4D 可达与逆可达图）。

理论依据：
- Rudorfer (ICRA 2025), *RM4D: A Combined Reachability and Inverse Reachability Map
  for Common 6-/7-Axis Robot Arms by Dimensionality Reduction to 4D*
- Vahrenkamp et al. (ICRA 2013), 扩展可操作度（融合雅可比奇异值与关节限位裕度）

本模块针对课题实机约束做出两项核心增强：
1. 在 4D 网格中同时构建传统二值 RM4D（原始硬件限位）与「舒适约束扩展可操作度 RM4D」
   （严格前向肘上 + 保护腕部 D435i 线束软限位 + 关节裕度×雅可比可操作度评分）；
2. 在线查询支持叠加 50 cm 桌面桌底净空与底盘/臂柱包络过滤，直接输出底盘站位舒适度热图，
   纯 NumPy 向量化实现，零 Isaac/CUDA 依赖，适配实车无独显 Intel NUC 微秒级查表。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.tasks.graspability import (
    FINGER_TARGET_CENTER_OFFSET_M,
    load_arm_joint_limits,
)

# 覆盖 0° 顶抓、45° 斜抓与 90° 货架侧抓的实机舒适及防线束缠绕软限位（度）
# 注：
# - q5 下界取 -65°（硬件下限 -97°），以完整覆盖自然肘上水平侧抓（典型 q5 ≈ -35° ~ -45°）；
# - 平行夹爪具 180° 对称性，|q6| <= 120°（240° 行程）仍完整覆盖任意绕接近轴滚转角。
XARM6_COMFORT_LIMITS_DEG = np.array([
    [-65.0,  65.0],   # q1: 前向自然偏航（查询时依据底盘朝向施加）
    [-75.0,  60.0],   # q2: 拒绝后仰奇异分支
    [-165.0, -15.0],  # q3: 标准肘上构型
    [-60.0,  60.0],   # q4: 禁止小臂大幅拧麻花
    [-65.0, 150.0],   # q5: 兼顾顶抓 (+60°~+120°) 与水平侧抓 (-45°~+10°)
    [-120.0, 120.0],  # q6: 保护腕部 D435i 线束
], dtype=float)


@dataclass(frozen=True)
class RM4DConfig:
    """4D 规范空间 (z_tcp, alpha_tilt, x_star, y_star) 离散化配置。"""
    z_min: float = 0.10
    z_max: float = 1.10
    z_step: float = 0.04            # 25 bins
    alpha_min_deg: float = 0.0      # 0° = 垂直顶抓 (approach = [0, 0, -1])
    alpha_max_deg: float = 120.0    # 90° = 水平侧抓, 120° = 略微仰抓
    alpha_step_deg: float = 5.0     # 24 bins
    xy_min: float = -0.90
    xy_max: float = 0.90
    xy_step: float = 0.04           # 45 x 45 bins
    tcp_offset_z: float = FINGER_TARGET_CENTER_OFFSET_M  # 0.155 m (夹爪指尖中心)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        nz = int(round((self.z_max - self.z_min) / self.z_step))
        na = int(round((self.alpha_max_deg - self.alpha_min_deg) / self.alpha_step_deg))
        nxy = int(round((self.xy_max - self.xy_min) / self.xy_step))
        return (nz, na, nxy, nxy)


@dataclass(frozen=True)
class TableEnvelope50:
    """50 cm 桌面 + 实测完整车体含车轮外缘（0.523 x 0.520 m）及 xArm6 臂柱的保守平面避碰包络。"""
    table_front_edge_x: float = 0.90
    table_depth: float = 0.60
    table_width: float = 1.60
    table_center_y: float = 0.0
    table_height: float = 0.50
    tabletop_thickness: float = 0.02     # 桌板下表面 z = 0.48 m，底盘高 ~0.18 m 可安全探入
    leg_width: float = 0.04
    leg_inset: float = 0.04
    chassis_half_x: float = 0.262        # 含前后轮外缘 (wheelbase/2 + wheel_r = 0.186 + 0.0753)
    chassis_half_y: float = 0.260        # 含左右麦轮外缘 (outside_wheel_width/2 = 0.520/2)
    arm_column_clearance_x: float = 0.15 # xarm_link1/2 肩部距桌前沿安全裕度（含 3 cm 缓冲）
    leg_margin: float = 0.03             # 底盘/车轮与桌腿间水平安全裕度

    def valid_base_mask(
        self,
        base_x: np.ndarray,
        base_y: np.ndarray,
        base_yaw: float,
        arm_base_offset_xy: tuple[float, float] = (0.051, 0.0),
    ) -> np.ndarray:
        """评估平面网格上底盘位姿 (base_x, base_y, base_yaw) 是否满足 50 cm 桌沿与桌腿无碰约束。"""
        bx = np.asarray(base_x, dtype=float)
        by = np.asarray(base_y, dtype=float)
        c, s = math.cos(base_yaw), math.sin(base_yaw)

        # 1) xArm6 臂柱/肩部会高于桌板下表面 (0.48 m)，不得侵入桌面投影区域
        ax = bx + c * arm_base_offset_xy[0] - s * arm_base_offset_xy[1]
        ay = by + s * arm_base_offset_xy[0] + c * arm_base_offset_xy[1]
        in_table_y = np.abs(ay - self.table_center_y) <= (0.5 * self.table_width + self.arm_column_clearance_x)
        arm_hits_table = (
            in_table_y
            & (ax >= self.table_front_edge_x - self.arm_column_clearance_x)
            & (ax <= self.table_front_edge_x + self.table_depth + self.arm_column_clearance_x)
        )

        # 2) 底盘高度远低于 0.48 m，可探入桌底，但不得碰撞四根桌腿（按旋转后底盘 AABB 保守检查）
        eff_hx = abs(c) * self.chassis_half_x + abs(s) * self.chassis_half_y + self.leg_margin
        eff_hy = abs(s) * self.chassis_half_x + abs(c) * self.chassis_half_y + self.leg_margin
        leg_half = 0.5 * self.leg_width
        leg_xs = (
            self.table_front_edge_x + self.leg_inset + leg_half,
            self.table_front_edge_x + self.table_depth - self.leg_inset - leg_half,
        )
        leg_ys = (
            self.table_center_y - 0.5 * self.table_width + self.leg_inset + leg_half,
            self.table_center_y + 0.5 * self.table_width - self.leg_inset - leg_half,
        )
        hits_leg = np.zeros(bx.shape, dtype=bool)
        for lx in leg_xs:
            for ly in leg_ys:
                hits_leg |= (np.abs(bx - lx) < (eff_hx + leg_half)) & (np.abs(by - ly) < (eff_hy + leg_half))

        return ~(arm_hits_table | hits_leg)


def _rot_z(theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros(theta.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def _extract_chain_constants(urdf_path=KINEMATICS_URDF):
    """提取 URDF 中 xArm6 各关节固定偏移与旋转矩阵，用于纯 NumPy 批量向量化 FK/Jacobian。"""
    chain = UrdfArmChain(urdf_path, end_link='xarm_xarm_gripper_base_link')
    base_p_off, base_r_off = chain.fixed_transform('base_footprint', 'xarm_link_base')
    steps = []
    for child, parent, name, kind, xyz, rpy, axis in chain.path:
        R_fixed = Rotation.from_euler('xyz', rpy).as_matrix()
        steps.append((kind != 'fixed', np.asarray(xyz, dtype=np.float64), R_fixed, np.asarray(axis, dtype=np.float64)))
    return steps, np.asarray(base_p_off, dtype=np.float64), base_r_off.as_matrix()


def batch_xarm6_fk_and_manip(
    q_batch: np.ndarray,
    steps: list,
    tcp_offset_z: float,
    arm_base_z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """批量向量化计算 xArm6 TCP 位姿、关键连杆高度、平移雅可比可操作度。

    参数:
        q_batch: (N, 6) 关节角 (rad)，通常 q[:, 0] = 0（利用绕 Z 轴旋转对称性）
    返回:
        tcp_p:   (N, 3) 世界高度对齐（+arm_base_z）的 arm-base 系 TCP 坐标
        approach:(N, 3) 末端接近单位向量 (+Z_eef)
        min_z:   (N,)   肘/腕/指尖关键点最低高度（用于地碰过滤）
        wrist_p: (N, 3) 腕部中心（用于机体近区自碰过滤）
        manip:   (N,)   归一化平移可操作度评分 [0, 1]
    """
    N = q_batch.shape[0]
    p = np.zeros((N, 3), dtype=np.float64)
    R = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy()

    origins = np.empty((6, N, 3), dtype=np.float64)
    axes = np.empty((6, N, 3), dtype=np.float64)
    key_zs = []
    wrist_p = None
    j_idx = 0

    for is_rev, xyz, R_fixed, axis in steps:
        p = p + np.einsum('nij,j->ni', R, xyz)
        R = np.einsum('nij,jk->nik', R, R_fixed)
        if is_rev:
            origins[j_idx] = p
            # xArm6 所有旋转关节均绕局部 +Z 轴，仍按通用 axis 处理
            ax = axis / np.linalg.norm(axis)
            axes[j_idx] = np.einsum('nij,j->ni', R, ax)
            if np.allclose(ax, [0.0, 0.0, 1.0]):
                R = np.einsum('nij,njk->nik', R, _rot_z(q_batch[:, j_idx]))
            else:
                # 兜底分支（xArm6 不会走到这里）
                rots = Rotation.from_rotvec(q_batch[:, j_idx, None] * ax[None, :]).as_matrix()
                R = np.einsum('nij,njk->nik', R, rots)
            if j_idx in (2, 4):  # link3(肘部)、link5(腕部)
                key_zs.append(p[:, 2] + arm_base_z)
            if j_idx == 4:
                wrist_p = p.copy()
            j_idx += 1

    approach = R[:, :, 2]  # 夹爪 +Z 指向指尖
    tcp_local = p + approach * float(tcp_offset_z)
    palm_z = p[:, 2] + arm_base_z
    tcp_z = tcp_local[:, 2] + arm_base_z
    min_z = np.minimum(np.minimum(palm_z, tcp_z), np.minimum(key_zs[0], key_zs[1]))

    # 平移雅可比 J_v (N, 3, 6) 对 TCP 点求导: J_v[:, :, i] = axis_i x (tcp_local - origin_i)
    Jv = np.empty((N, 3, 6), dtype=np.float64)
    for i in range(6):
        Jv[:, :, i] = np.cross(axes[i], tcp_local - origins[i])

    # 3x3 Gram 矩阵 A = J_v @ J_v^T，批量特征值极快（比 3x6 SVD 快 5x）
    A = np.einsum('nik,njk->nij', Jv, Jv)
    eigvals = np.maximum(np.linalg.eigvalsh(A), 0.0)  # 升序 (N, 3)
    sigma_min = np.sqrt(eigvals[:, 0])
    yoshikawa = np.sqrt(eigvals[:, 0] * eigvals[:, 1] * eigvals[:, 2])

    s_min_score = np.clip(sigma_min / 0.11, 0.0, 1.0)
    yosh_score = np.clip(yoshikawa / 0.055, 0.0, 1.0)
    manip = 0.5 * s_min_score + 0.5 * yosh_score

    tcp_p = tcp_local.copy()
    tcp_p[:, 2] += arm_base_z
    wrist_out = wrist_p.copy()
    wrist_out[:, 2] += arm_base_z
    return tcp_p, approach, min_z, wrist_out, manip


def compute_joint_comfort_weight(q_batch: np.ndarray, limits_rad: np.ndarray) -> np.ndarray:
    """基于 Vahrenkamp (ICRA 2013) 思想的关节限位舒适度加权（评估有效 4 自由度 q2..q5）。"""
    q = q_batch[:, 1:5]
    lo = limits_rad[1:5, 0][None, :]
    hi = limits_rad[1:5, 1][None, :]
    span = np.maximum(hi - lo, 1e-6)
    # 抛物线归一化距离：限位处为 0，中点为 1
    d = np.clip(4.0 * (q - lo) * (hi - q) / (span * span), 0.0, 1.0)
    min_d = np.min(d, axis=1)
    mean_d = np.mean(d, axis=1)
    return (min_d ** 0.35) * (mean_d ** 0.35)


class ComfortRM4D:
    """双层 4D 可达/逆可达图：同时保存传统二值 RM4D 与舒适约束扩展可操作度 RM4D。"""

    def __init__(
        self,
        cfg: RM4DConfig | None = None,
        *,
        arm_base_offset: np.ndarray | None = None,
        comfort_limits_deg: np.ndarray = XARM6_COMFORT_LIMITS_DEG,
        urdf_path=KINEMATICS_URDF,
    ):
        self.cfg = cfg or RM4DConfig()
        self.urdf_path = Path(urdf_path)
        self.comfort_limits_rad = np.deg2rad(np.asarray(comfort_limits_deg, dtype=float))
        if arm_base_offset is None:
            _, p_off, _ = _extract_chain_constants(self.urdf_path)
            self.arm_base_offset = p_off
        else:
            self.arm_base_offset = np.asarray(arm_base_offset, dtype=float)

        shape = self.cfg.shape
        self.binary_map = np.zeros(shape, dtype=np.uint8)       # 传统 RM4D (原始限位 0/1)
        self.comfort_map = np.zeros(shape, dtype=np.float32)    # 舒适约束扩展可操作度 [0, 1]
        self.comfort_hits = np.zeros(shape, dtype=np.uint16)    # 落入该格点的舒适构型计数（IK 密度）
        self.metadata: dict = {}

    @property
    def memory_mb(self) -> float:
        """单层 comfort_map (float32) 内存占用（MiB）。"""
        return float(self.comfort_map.nbytes) / (1024.0 * 1024.0)

    @property
    def total_memory_mb(self) -> float:
        """三层数组（binary_map + comfort_map + comfort_hits）总内存占用（MiB）。"""
        total = self.binary_map.nbytes + self.comfort_map.nbytes + self.comfort_hits.nbytes
        return float(total) / (1024.0 * 1024.0)

    def _project_to_4d_indices(
        self,
        tcp_p: np.ndarray,
        approach: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """将 arm-base 系 TCP (p, approach) 投影到 4D 离散网格索引 (iz, ia, ix, iy)。"""
        cfg = self.cfg
        nz, na, nx, ny = cfg.shape

        # 接近倾角 alpha = arccos(-a_z): 0° 为垂直顶抓，90° 为水平侧抓
        alpha_deg = np.rad2deg(np.arccos(np.clip(-approach[:, 2], -1.0, 1.0)))

        # 规范 2D 框架：以 grasp XY 为原点，+X* 沿接近向量水平投影方向
        a_xy_norm = np.hypot(approach[:, 0], approach[:, 1])
        # 当近似垂直顶抓 (a_xy_norm < 1e-3) 时，按臂基座指向目标的径向定义参考方位，使 x*=-r, y*=0
        psi_a = np.where(
            a_xy_norm > 1e-3,
            np.arctan2(approach[:, 1], approach[:, 0]),
            np.arctan2(tcp_p[:, 1], tcp_p[:, 0]),
        )
        c, s = np.cos(psi_a), np.sin(psi_a)
        # arm_base 在 grasp 系下的向量为 (-tcp_x, -tcp_y)，旋转 -psi_a
        dx, dy = -tcp_p[:, 0], -tcp_p[:, 1]
        x_star = c * dx + s * dy
        y_star = -s * dx + c * dy

        iz = np.floor((tcp_p[:, 2] - cfg.z_min) / cfg.z_step).astype(np.int64)
        ia = np.floor((alpha_deg - cfg.alpha_min_deg) / cfg.alpha_step_deg).astype(np.int64)
        ix = np.floor((x_star - cfg.xy_min) / cfg.xy_step).astype(np.int64)
        iy = np.floor((y_star - cfg.xy_min) / cfg.xy_step).astype(np.int64)

        valid = (
            (iz >= 0) & (iz < nz)
            & (ia >= 0) & (ia < na)
            & (ix >= 0) & (ix < nx)
            & (iy >= 0) & (iy < ny)
        )
        return iz, ia, ix, iy, valid

    def _symmetrize_top_down_bin(self):
        """对 alpha=0°（纯垂直顶抓，bin 0）沿径向对称补全，消除水平投影退化造成的方位缺口。"""
        cfg = self.cfg
        nz, _, nx, ny = cfg.shape
        xs = cfg.xy_min + (np.arange(nx) + 0.5) * cfg.xy_step
        ys = cfg.xy_min + (np.arange(ny) + 0.5) * cfg.xy_step
        XX, YY = np.meshgrid(xs, ys, indexing='ij')
        R_grid = np.hypot(XX, YY)
        r_bins = np.floor(R_grid / cfg.xy_step).astype(np.int64)
        max_r_bin = int(r_bins.max()) + 1

        for iz in range(nz):
            # 二值层径向最大化
            b_slice = self.binary_map[iz, 0]
            if b_slice.any():
                rb = np.zeros(max_r_bin, dtype=np.uint8)
                np.maximum.at(rb, r_bins.ravel(), b_slice.ravel())
                self.binary_map[iz, 0] = rb[r_bins]
            # 舒适度层径向最大化
            c_slice = self.comfort_map[iz, 0]
            if c_slice.max() > 0:
                rc = np.zeros(max_r_bin, dtype=np.float32)
                np.maximum.at(rc, r_bins.ravel(), c_slice.ravel())
                self.comfort_map[iz, 0] = rc[r_bins]
            # 命中密度层径向平均/最大
            h_slice = self.comfort_hits[iz, 0]
            if h_slice.max() > 0:
                rh = np.zeros(max_r_bin, dtype=np.uint16)
                np.maximum.at(rh, r_bins.ravel(), h_slice.ravel())
                self.comfort_hits[iz, 0] = rh[r_bins]

    def build(
        self,
        *,
        n_samples_binary: int = 800_000,
        n_samples_comfort: int = 1_200_000,
        batch_size: int = 100_000,
        seed: int = 42,
    ) -> dict:
        """离线采样构建二值 RM4D（原始硬件限位）与舒适约束扩展可操作度 RM4D。"""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        steps, p_off, _ = _extract_chain_constants(self.urdf_path)
        self.arm_base_offset = p_off
        arm_base_z = float(p_off[2])

        raw_limits = load_arm_joint_limits(self.urdf_path)
        comfort_limits = np.column_stack([
            np.maximum(raw_limits[:, 0], self.comfort_limits_rad[:, 0]),
            np.minimum(raw_limits[:, 1], self.comfort_limits_rad[:, 1]),
        ])

        self.binary_map.fill(0)
        self.comfort_map.fill(0.0)
        self.comfort_hits.fill(0)

        # 1) 构建传统二值 RM4D（在完整 URDF 限位内采样；固定 q1=0 与 q6=0，利用双旋转对称性将采样压缩至 4D，覆盖密度提升 10x）
        bin_kept = 0
        for start in range(0, n_samples_binary, batch_size):
            bs = min(batch_size, n_samples_binary - start)
            q = np.zeros((bs, 6), dtype=np.float64)
            q[:, 1:5] = rng.uniform(raw_limits[1:5, 0], raw_limits[1:5, 1], size=(bs, 4))
            tcp_p, approach, min_z, wrist_p, _ = batch_xarm6_fk_and_manip(
                q, steps, self.cfg.tcp_offset_z, arm_base_z
            )
            r_tcp = np.hypot(tcp_p[:, 0], tcp_p[:, 1])
            r_wrist = np.hypot(wrist_p[:, 0], wrist_p[:, 1])
            ok_phys = (
                (min_z >= 0.08)
                & ~((r_tcp < 0.16) & (tcp_p[:, 2] < 0.42))
                & ~((r_wrist < 0.15) & (wrist_p[:, 2] < 0.42))
            )
            iz, ia, ix, iy, in_grid = self._project_to_4d_indices(tcp_p, approach)
            m = ok_phys & in_grid
            if m.any():
                self.binary_map[iz[m], ia[m], ix[m], iy[m]] = 1
                bin_kept += int(m.sum())

        # 2) 构建舒适约束扩展可操作度 RM4D（在严格肘上/线束安全限位内做 4D 致密采样）
        comf_kept = 0
        for start in range(0, n_samples_comfort, batch_size):
            bs = min(batch_size, n_samples_comfort - start)
            q = np.zeros((bs, 6), dtype=np.float64)
            q[:, 1:5] = rng.uniform(comfort_limits[1:5, 0], comfort_limits[1:5, 1], size=(bs, 4))
            tcp_p, approach, min_z, wrist_p, manip = batch_xarm6_fk_and_manip(
                q, steps, self.cfg.tcp_offset_z, arm_base_z
            )
            r_tcp = np.hypot(tcp_p[:, 0], tcp_p[:, 1])
            r_wrist = np.hypot(wrist_p[:, 0], wrist_p[:, 1])
            ok_phys = (
                (min_z >= 0.10)
                & ~((r_tcp < 0.18) & (tcp_p[:, 2] < 0.44))
                & ~((r_wrist < 0.16) & (wrist_p[:, 2] < 0.44))
            )
            iz, ia, ix, iy, in_grid = self._project_to_4d_indices(tcp_p, approach)
            m = ok_phys & in_grid
            if not m.any():
                continue

            j_weight = compute_joint_comfort_weight(q[m], comfort_limits)
            score = ((manip[m] ** 0.55) * (j_weight ** 0.45)).astype(np.float32)

            iz_m, ia_m, ix_m, iy_m = iz[m], ia[m], ix[m], iy[m]
            np.maximum.at(self.comfort_map, (iz_m, ia_m, ix_m, iy_m), score)
            self.binary_map[iz_m, ia_m, ix_m, iy_m] = 1
            # 饱和计数避免 uint16 溢出
            flat_idx = np.ravel_multi_index((iz_m, ia_m, ix_m, iy_m), self.cfg.shape)
            uniq, counts = np.unique(flat_idx, return_counts=True)
            flat_hits = self.comfort_hits.ravel()
            flat_hits[uniq] = np.minimum(flat_hits[uniq].astype(np.int64) + counts, 65535).astype(np.uint16)
            comf_kept += int(m.sum())

        self._symmetrize_top_down_bin()
        # xArm6 各连杆均无侧向 Y 偏移且 q4 限位对称，沿 y* 镜像取最大严格满足运动学对称性并消除零星采样空洞
        self.binary_map = np.maximum(self.binary_map, self.binary_map[:, :, :, ::-1])
        self.comfort_map = np.maximum(self.comfort_map, self.comfort_map[:, :, :, ::-1])
        self.comfort_hits = np.maximum(self.comfort_hits, self.comfort_hits[:, :, :, ::-1])
        elapsed = time.perf_counter() - t0

        self.metadata = dict(
            build_time_s=round(elapsed, 3),
            n_samples_binary=int(n_samples_binary),
            n_samples_comfort=int(n_samples_comfort),
            binary_kept_samples=int(bin_kept),
            comfort_kept_samples=int(comf_kept),
            grid_shape=list(self.cfg.shape),
            total_cells=int(np.prod(self.cfg.shape)),
            binary_occupied_cells=int(np.count_nonzero(self.binary_map)),
            comfort_occupied_cells=int(np.count_nonzero(self.comfort_map > 0.0)),
            comfort_mean_nonzero=float(self.comfort_map[self.comfort_map > 0.0].mean())
            if np.any(self.comfort_map > 0.0) else 0.0,
            comfort_max=float(self.comfort_map.max()),
            comfort_map_memory_mb=round(self.memory_mb, 3),
            total_memory_mb=round(self.total_memory_mb, 3),
            arm_base_offset=self.arm_base_offset.tolist(),
        )
        return dict(self.metadata)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            binary_map=self.binary_map,
            comfort_map=self.comfort_map,
            comfort_hits=self.comfort_hits,
            arm_base_offset=self.arm_base_offset,
            comfort_limits_rad=self.comfort_limits_rad,
            cfg_json=json.dumps(asdict(self.cfg)),
            metadata_json=json.dumps(self.metadata),
        )

    @classmethod
    def load(cls, path: str | Path) -> 'ComfortRM4D':
        data = np.load(path, allow_pickle=False)
        cfg = RM4DConfig(**json.loads(str(data['cfg_json'])))
        obj = cls(
            cfg=cfg,
            arm_base_offset=data['arm_base_offset'],
            comfort_limits_deg=np.rad2deg(data['comfort_limits_rad']),
        )
        obj.binary_map = data['binary_map']
        obj.comfort_map = data['comfort_map']
        obj.comfort_hits = data['comfort_hits']
        obj.metadata = json.loads(str(data['metadata_json']))
        return obj

    def query_base_scores(
        self,
        grasp_pos_w: np.ndarray,
        approach_dir_w: np.ndarray,
        base_x: np.ndarray,
        base_y: np.ndarray,
        *,
        base_yaw: float = 0.0,
        mode: str = 'comfort',
        apply_q1_limit: bool = True,
        table_env: TableEnvelope50 | None = None,
    ) -> np.ndarray:
        """向量化查询给定世界抓取位姿 (grasp_pos_w, approach_dir_w) 下任意底盘网格的得分。

        注意：本方法提供的是基于 4D 离散网格的**快速运动学先验与候选排序分**，
        存在体素边界乐观估计，最终动作执行前必须经由受限精确 IK 与碰撞规划校验。

        参数:
            grasp_pos_w:    (3,) 目标抓取点（指尖中心 TCP）世界坐标 [x, y, z]
            approach_dir_w: (3,) 夹爪接近方向非零向量（指向物体，顶抓为 [0, 0, -1]）
            base_x, base_y: 同形任意维度数组（标量、1D 候选集或 2D 网格）
            base_yaw:       底盘朝向角 (rad)
            mode:           'binary'（原始限位 RM4D）、'comfort_binary'（同舒适支撑域 0/1 消融）
                            或 'comfort'（舒适约束扩展可操作度连续分）
            apply_q1_limit: 是否施加相对于臂基座的 TCP 前向扇区偏好过滤（|bearing_TCP| <= 65°；
                            注：当 q4 != 0 时 bearing_TCP != q1，该项代表前向工作扇区约束而非精确 q1 限位）
            table_env:      若传入 TableEnvelope50，则自动屏蔽撞桌沿/撞桌腿站位
        """
        if mode not in ('binary', 'comfort_binary', 'comfort'):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'binary', 'comfort_binary', or 'comfort'")
        cfg = self.cfg
        nz, na, nx, ny = cfg.shape
        gp = np.asarray(grasp_pos_w, dtype=np.float64)
        a = np.asarray(approach_dir_w, dtype=np.float64)
        if gp.shape != (3,) or not np.all(np.isfinite(gp)):
            raise ValueError(f'grasp_pos_w must be a finite 3-vector, got {grasp_pos_w!r}')
        if a.shape != (3,) or not np.all(np.isfinite(a)):
            raise ValueError(f'approach_dir_w must be a finite 3-vector, got {approach_dir_w!r}')
        a_norm = float(np.linalg.norm(a))
        if a_norm < 1e-6:
            raise ValueError(f'approach_dir_w must be non-zero (norm >= 1e-6), got norm={a_norm:.3e}')
        if not math.isfinite(float(base_yaw)):
            raise ValueError(f'base_yaw must be finite, got {base_yaw!r}')
        a = a / a_norm

        bx = np.asarray(base_x, dtype=np.float64)
        by = np.asarray(base_y, dtype=np.float64)
        if not (np.all(np.isfinite(bx)) and np.all(np.isfinite(by))):
            raise ValueError('base_x and base_y must contain only finite values')
        out_shape = np.broadcast_shapes(bx.shape, by.shape)
        bx = np.broadcast_to(bx, out_shape)
        by = np.broadcast_to(by, out_shape)

        # 世界高度与接近倾角索引（对整张网格是常数，O(1)）
        iz = int(math.floor((gp[2] - cfg.z_min) / cfg.z_step))
        alpha_deg = math.degrees(math.acos(float(np.clip(-a[2], -1.0, 1.0))))
        ia = int(math.floor((alpha_deg - cfg.alpha_min_deg) / cfg.alpha_step_deg))
        if not (0 <= iz < nz and 0 <= ia < na):
            return np.zeros(out_shape, dtype=np.float32)

        # 底盘 base_footprint -> xarm_link_base 坐标转换
        cy, sy = math.cos(base_yaw), math.sin(base_yaw)
        ax = bx + cy * self.arm_base_offset[0] - sy * self.arm_base_offset[1]
        ay = by + sy * self.arm_base_offset[0] + cy * self.arm_base_offset[1]

        dx = ax - gp[0]
        dy = ay - gp[1]
        a_xy_norm = math.hypot(a[0], a[1])
        if a_xy_norm > 1e-3:
            psi_a = math.atan2(a[1], a[0])
            ca, sa = math.cos(psi_a), math.sin(psi_a)
            x_star = ca * dx + sa * dy
            y_star = -sa * dx + ca * dy
        else:
            # 垂直顶抓：径向对称，映射到 (-r, 0)
            x_star = -np.hypot(dx, dy)
            y_star = np.zeros_like(dx)

        ix = np.floor((x_star - cfg.xy_min) / cfg.xy_step).astype(np.int64)
        iy = np.floor((y_star - cfg.xy_min) / cfg.xy_step).astype(np.int64)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

        scores = np.zeros(out_shape, dtype=np.float32)
        if valid.any():
            if mode == 'comfort':
                scores[valid] = self.comfort_map[iz, ia, ix[valid], iy[valid]].astype(np.float32)
            elif mode == 'comfort_binary':
                scores[valid] = (self.comfort_map[iz, ia, ix[valid], iy[valid]] > 0.0).astype(np.float32)
            else:
                scores[valid] = self.binary_map[iz, ia, ix[valid], iy[valid]].astype(np.float32)

        # 施加相对于臂基座的 TCP 前向工作扇区约束（非精确 q1 限制；comfort_binary 保持同扇区掩膜以保证消融公平）
        if apply_q1_limit and mode in ('comfort', 'comfort_binary'):
            sector_max = float(self.comfort_limits_rad[0, 1])
            bearing = np.arctan2(gp[1] - ay, gp[0] - ax) - base_yaw
            bearing = np.arctan2(np.sin(bearing), np.cos(bearing))
            abs_b = np.abs(bearing)
            if mode == 'comfort':
                sector_weight = np.where(
                    abs_b <= sector_max,
                    np.clip(1.0 - 0.45 * (abs_b / max(sector_max, 1e-6)) ** 2, 0.0, 1.0),
                    0.0,
                ).astype(np.float32)
            else:
                sector_weight = (abs_b <= sector_max).astype(np.float32)
            scores *= sector_weight

        if table_env is not None:
            t_mask = table_env.valid_base_mask(
                bx, by, base_yaw, (float(self.arm_base_offset[0]), float(self.arm_base_offset[1]))
            )
            scores *= t_mask.astype(np.float32)

        return scores

    def best_base_xy(
        self,
        grasp_pos_w: np.ndarray,
        approach_dir_w: np.ndarray,
        *,
        x_range: tuple[float, float] = (0.15, 0.85),
        y_range: tuple[float, float] = (-0.55, 0.55),
        grid_step: float = 0.02,
        base_yaw: float = 0.0,
        mode: str = 'comfort',
        table_env: TableEnvelope50 | None = None,
    ) -> dict:
        """在指定工作平面网格上检索最优底盘站位 (x*, y*) 及其完整热图。"""
        xs = np.arange(x_range[0], x_range[1] + 1e-9, grid_step)
        ys = np.arange(y_range[0], y_range[1] + 1e-9, grid_step)
        XX, YY = np.meshgrid(xs, ys, indexing='ij')
        scores = self.query_base_scores(
            grasp_pos_w, approach_dir_w, XX, YY,
            base_yaw=base_yaw, mode=mode,
            apply_q1_limit=(mode in ('comfort', 'comfort_binary')),
            table_env=table_env,
        )
        if not np.any(scores > 0.0):
            return dict(
                valid=False,
                best_x=None,
                best_y=None,
                best_score=0.0,
                xs=xs,
                ys=ys,
                heatmap=scores,
            )
        best_flat = int(np.argmax(scores))
        bi, bj = np.unravel_index(best_flat, scores.shape)
        return dict(
            valid=True,
            best_x=float(XX[bi, bj]),
            best_y=float(YY[bi, bj]),
            best_score=float(scores[bi, bj]),
            xs=xs,
            ys=ys,
            heatmap=scores,
        )
