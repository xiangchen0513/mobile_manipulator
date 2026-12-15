"""M1.5 专项诊断实验（exp02_5_rm4d_diagnostics）：
严格量化评估 M1 Comfort-RM4D 的近似边界、误差来源、分辨率权衡（4 cm vs 2 cm）与 Top-K 筛选价值。

验证矩阵（对齐对抗评审 P0 / P1 清单）：
  Test 0 : Bug 修复回归测试（全零地图 valid=False、非法零向量/NaN 拒绝、三层总内存统计）
  Test 1 [P0]: 深度极限对照（Fixed 0.50 / Mobile Outside <=0.666 / Mobile Under-table <=0.690）
               对比 RM4D 4cm/5°、RM4D 2cm/5° 与精确多初值受限 IK 的边界乐观误差
  Test 2 [P0]: 桌面任务空间分层精确度与边界假阳性审计（Zero / Low / Mid / High / Boundary / Strict 0°）
  Test 3 [P1]: 已知舒适关节解 FK 反向查询漏检拆解（原始地图 / TCP 前向扇区 / 分数阈值，按倾角与 |q4| 统计）
  Test 4 [P1]: Top-1/3/5/10 候选保留率 + 严格三层公平消融（Random / Raw Binary / Comfort Binary / Comfort 4cm / Comfort 2cm）
               逐层统计：Layer1 精确受限 IK -> Layer2 全臂/夹爪桌板无碰 -> Layer3 8cm 预抓取接近可行 + 完整 6D 雅可比质量
  Test 5 [P1]: 固定底盘 x=0.50m 在不同目标深度下对 0°/45°/90° 多抓角的真实交集审计

纯 CPU 离线运行，不启动 Isaac Sim。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.kinematics.rm4d import (
    ComfortRM4D,
    RM4DConfig,
    TableEnvelope50,
    XARM6_COMFORT_LIMITS_DEG,
    _extract_chain_constants,
    batch_xarm6_fk_and_manip,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import UrdfBodyPoses, box_separation
from mobile_manipulator.tasks.graspability import (
    FINGER_TARGET_CENTER_OFFSET_M as TCP_OFFSET,
    PREGRASP_CLEARANCE_M,
    load_arm_joint_limits,
    solve_dls_ik,
)

# 50 cm 桌面碰撞 OBB（与 TabletopSceneCfg experiment1_table50 保持一致）
TABLE50_BOX = (np.array([1.20, 0.0, 0.49]), np.eye(3), np.array([0.30, 0.80, 0.01]))
LINK_CHECK_RADIUS_BOXES = {
    'xarm_link2': np.array([0.05, 0.05, 0.05]),
    'xarm_link3': np.array([0.05, 0.05, 0.05]),
    'xarm_link4': np.array([0.045, 0.045, 0.045]),
    'xarm_link5': np.array([0.045, 0.045, 0.045]),
    'xarm_link6': np.array([0.045, 0.045, 0.045]),
}


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """精确 3x3 旋转矩阵对数映射 -> 旋转向量（纯 NumPy，避免 SciPy 对象分配）。"""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_t)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-6:
        return 0.5 * w
    if abs(math.pi - theta) < 1e-4:
        # 接近 180° 退化分支回退 SciPy
        return Rotation.from_matrix(R).as_rotvec()
    return (0.5 * theta / math.sin(theta)) * w


class FastArmIK:
    """与 UrdfArmChain 数学完全等价的纯 NumPy 3x3 矩阵 FK/Jacobian + 早停 DLS IK（提速 ~15x）。"""

    def __init__(self, urdf_path=KINEMATICS_URDF):
        self.steps, self.p_off, self.r_off_mat = _extract_chain_constants(urdf_path)
        # xArm6 肩到法兰最大严格物理臂长上界：0.2895 + 0.3512 + 0.1232 = 0.7639 m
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
                Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                R = R @ Rz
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

    def solve(
        self,
        goal_p: np.ndarray,
        goal_R: np.ndarray,
        seed: np.ndarray,
        limits: np.ndarray,
        *,
        max_iter: int = 120,
        damping: float = 0.05,
        pos_tol: float = 0.006,
        rot_tol: float = math.radians(2.0),
    ):
        # 严格几何臂长预检：肩原点 (0, 0, 0.267) 到法兰超过物理臂长直接无解
        dx = float(goal_p[0])
        dy = float(goal_p[1])
        dz = float(goal_p[2]) - 0.267
        if dx * dx + dy * dy + dz * dz > self.max_shoulder_to_eef_m ** 2:
            return seed, False, math.sqrt(dx * dx + dy * dy + dz * dz), math.pi

        q = np.asarray(seed, dtype=np.float64).copy()
        lo = limits[:, 0] + 0.02
        hi = limits[:, 1] - 0.02
        lam2_I = (damping * damping) * np.eye(6, dtype=np.float64)
        best_err = 1e9
        stale = 0
        for it in range(max_iter):
            p, R, jac = self.fk_jac(q)
            ep = goal_p - p
            er = _rotmat_to_rotvec(goal_R @ R.T)
            pe = float(math.sqrt(ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]))
            re = float(math.sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]))
            if pe <= pos_tol and re <= rot_tol:
                return q, True, pe, re
            tot = pe + 0.15 * re
            if tot < best_err - 2e-4:
                best_err = tot
                stale = 0
            else:
                stale += 1
                if stale >= 18 and it >= 30:
                    return q, False, pe, re
            err = np.array([ep[0], ep[1], ep[2], er[0], er[1], er[2]], dtype=np.float64)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2_I, err)
            max_dq = float(np.max(np.abs(dq)))
            scale = min(1.0, 0.25 / max(max_dq, 1e-12))
            q = np.clip(q + 0.7 * scale * dq, lo, hi)
        p, R, _ = self.fk_jac(q)
        ep = goal_p - p
        er = _rotmat_to_rotvec(goal_R @ R.T)
        return q, False, float(np.linalg.norm(ep)), float(np.linalg.norm(er))


class ExactGraspVerifier:
    """基于真实 URDF 的多初值受限 DLS IK + 全臂/夹爪 50cm 桌板碰撞 + 预抓取接近 + 6D 雅可比校验器。"""

    def __init__(self, urdf_path=KINEMATICS_URDF):
        self.chain = UrdfArmChain(urdf_path, end_link='xarm_xarm_gripper_base_link')
        self.fast_ik = FastArmIK(urdf_path)
        self.body_fk = UrdfBodyPoses(urdf_path)
        self.p_off, self.r_off = self.chain.fixed_transform('base_footprint', 'xarm_link_base')
        self.r_off_mat = self.r_off.as_matrix()
        raw = load_arm_joint_limits(urdf_path)
        comf = np.deg2rad(XARM6_COMFORT_LIMITS_DEG)
        self.comfort_limits = np.column_stack([
            np.maximum(raw[:, 0], comf[:, 0]),
            np.minimum(raw[:, 1], comf[:, 1]),
        ])
        self.raw_limits = raw

    @staticmethod
    def approach_frame(approach_dir: np.ndarray, roll_rad: float = 0.0) -> Rotation:
        z = np.asarray(approach_dir, dtype=float)
        z = z / np.linalg.norm(z)
        ref = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = np.cross(ref, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return Rotation.from_matrix(np.column_stack([x, y, z])) * Rotation.from_euler('z', roll_rad)

    def arm_table_clearance(self, base_xy: tuple[float, float], base_yaw: float, q: np.ndarray) -> float:
        """检查连杆 link2..link6 及夹爪掌部/张开双指与 50cm 桌板的最小 OBB 分离距离（m）。"""
        T_root = np.eye(4)
        T_root[:3, :3] = Rotation.from_euler('z', base_yaw).as_matrix()
        T_root[:3, 3] = [float(base_xy[0]), float(base_xy[1]), 0.0]
        poses = self.body_fk.evaluate(T_root, dict(zip(ARM_CONTROL_CFG.joint_names, q)))
        min_clr = 10.0
        for name, half_ext in LINK_CHECK_RADIUS_BOXES.items():
            if name in poses:
                T = poses[name]
                min_clr = min(min_clr, box_separation((T[:3, 3], T[:3, :3], half_ext), TABLE50_BOX))
        T_eef = poses['xarm_xarm_gripper_base_link']
        p, R = T_eef[:3, 3], T_eef[:3, :3]
        gripper_boxes = (
            (p + R @ np.array([0.0, 0.0, 0.045]), R, np.array([0.028, 0.055, 0.040])),
            (p + R @ np.array([0.0, 0.060, 0.1285]), R, np.array([0.016, 0.016, 0.0335])),
            (p + R @ np.array([0.0, -0.060, 0.1285]), R, np.array([0.016, 0.016, 0.0335])),
        )
        for gb in gripper_boxes:
            min_clr = min(min_clr, box_separation(gb, TABLE50_BOX))
        return float(min_clr)

    def kinematic_metrics(self, q: np.ndarray) -> dict:
        """计算真实达成构型的最小舒适关节裕度、平移与归一化 6D 雅可比最小奇异值、腕部拧转量。"""
        margins = np.minimum(q - self.comfort_limits[:, 0], self.comfort_limits[:, 1] - q)
        min_margin_deg = float(np.rad2deg(np.min(margins)))
        _, R, jac = self.fast_ik.fk_jac(q)
        # 转换为 TCP 点处的 6x6 雅可比: v_tcp = v_eef + w x r_offset
        r_tcp_vec = R[:, 2] * TCP_OFFSET
        jac_tcp = jac.copy()
        for i in range(6):
            jac_tcp[:3, i] = jac[:3, i] + np.cross(jac[3:, i], r_tcp_vec)
        sv_trans = np.linalg.svd(jac_tcp[:3, :], compute_uv=False)
        # 6D 雅可比量纲归一化（旋转行乘以特征臂长 L_char = 0.25 m，使平移 m 与旋转 rad*0.25m 同量纲）
        jac_6d_norm = jac_tcp.copy()
        jac_6d_norm[3:, :] *= 0.25
        sv_6d = np.linalg.svd(jac_6d_norm, compute_uv=False)
        wrist_twist_deg = float(abs(math.degrees(q[3])) + abs(math.degrees(q[5])))
        return dict(
            min_margin_deg=min_margin_deg,
            sigma_min_trans=float(sv_trans[-1]),
            sigma_min_6d=float(sv_6d[-1]),
            wrist_twist_deg=wrist_twist_deg,
        )

    def check_grasp(
        self,
        gp: np.ndarray,
        app: np.ndarray,
        base_xy: tuple[float, float],
        *,
        base_yaw: float = 0.0,
        rolls_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
        check_table_clearance: bool = True,
        check_pregrasp: bool = True,
        min_table_clearance_m: float = 0.005,
        use_comfort_limits: bool = True,
    ) -> dict:
        """多层精确验证：Layer1 受限 IK -> Layer2 全臂/夹爪桌板无碰 -> Layer3 8cm 预抓取接近可行。"""
        limits = self.comfort_limits if use_comfort_limits else self.raw_limits
        app = np.asarray(app, dtype=float)
        app = app / np.linalg.norm(app)
        eef_w = np.asarray(gp, dtype=float) - app * TCP_OFFSET
        pre_eef_w = eef_w - app * PREGRASP_CLEARANCE_M

        root_r = Rotation.from_euler('z', base_yaw)
        arm_p = np.array([base_xy[0], base_xy[1], 0.0]) + root_r.apply(self.p_off)
        arm_r = root_r * self.r_off
        p_goal = arm_r.inv().apply(eef_w - arm_p)
        p_pre = arm_r.inv().apply(pre_eef_w - arm_p)

        rel = np.asarray(gp) - arm_p
        yaw_seed = float(np.clip(
            math.atan2(rel[1], rel[0]) - base_yaw,
            limits[0, 0] + 0.05, limits[0, 1] - 0.05,
        ))
        seeds = (
            np.array([yaw_seed, -0.35, -1.00, 0.0,  1.10, 0.0]),
            np.array([yaw_seed,  0.20, -1.30, 0.0,  1.00, 0.0]),
            np.array([yaw_seed, -0.15, -0.75, 0.0, -0.45, 0.0]),
            np.array([yaw_seed,  0.15, -1.05, 0.0, -0.55, 0.0]),
            np.array([yaw_seed, -0.50, -0.55, 0.0,  0.40, 0.0]),
        )

        # 平行夹爪具 180° 对称性，对每个 roll 测试 roll 与 roll+180° 两个等价腕角以保护 q6 限位
        arm_r_inv_mat = arm_r.inv().as_matrix()
        best_res = dict(ik_ok=False, table_ok=False, pregrasp_ok=False, q=None, metrics=None, table_clr=-1.0)
        for roll_d in rolls_deg:
            for sym_shift in (0.0, 180.0):
                rot_w_mat = self.approach_frame(app, math.radians(roll_d + sym_shift)).as_matrix()
                r_goal_mat = arm_r_inv_mat @ rot_w_mat
                for sd in seeds:
                    q, ok, _, _ = self.fast_ik.solve(p_goal, r_goal_mat, sd, limits, max_iter=120)
                    if not ok:
                        continue
                    t_clr = self.arm_table_clearance(base_xy, base_yaw, q) if check_table_clearance else 1.0
                    t_ok = bool(t_clr >= min_table_clearance_m)
                    p_ok = False
                    if check_pregrasp and t_ok:
                        q_pre, ok_pre, _, _ = self.fast_ik.solve(p_pre, r_goal_mat, q, limits, max_iter=90)
                        if ok_pre:
                            # 线性检查 pregrasp -> grasp 中点与起点的桌板净空
                            c_pre = self.arm_table_clearance(base_xy, base_yaw, q_pre)
                            c_mid = self.arm_table_clearance(base_xy, base_yaw, 0.5 * (q + q_pre))
                            p_ok = bool(min(c_pre, c_mid) >= min_table_clearance_m)
                    rank_new = (int(p_ok), int(t_ok), 1, t_clr)
                    rank_old = (int(best_res['pregrasp_ok']), int(best_res['table_ok']), int(best_res['ik_ok']), best_res['table_clr'])
                    if rank_new > rank_old:
                        best_res = dict(
                            ik_ok=True,
                            table_ok=t_ok,
                            pregrasp_ok=p_ok,
                            q=q,
                            metrics=self.kinematic_metrics(q),
                            table_clr=t_clr,
                        )
                    if best_res['pregrasp_ok'] or (not check_pregrasp and best_res['table_ok']):
                        return best_res
        return best_res


def run_test0_bug_regression(rm4cm: ComfortRM4D, table_env: TableEnvelope50, verifier: ExactGraspVerifier) -> dict:
    """Test 0: 验证两个已修复 Bug、FastArmIK 精度及三层总内存统计。"""
    rng = np.random.default_rng(7)
    max_fk_diff = 0.0
    for q in rng.uniform(verifier.comfort_limits[:, 0], verifier.comfort_limits[:, 1], size=(32, 6)):
        p1, r1, j1 = verifier.chain.fk_jacobian(q)
        p2, R2, j2 = verifier.fast_ik.fk_jac(q)
        max_fk_diff = max(max_fk_diff, float(np.linalg.norm(p1 - p2)),
                          float(np.max(np.abs(r1.as_matrix() - R2))), float(np.max(np.abs(j1 - j2))))
    assert max_fk_diff < 1e-12, f'FastArmIK mismatch: {max_fk_diff}'

    res_unreach = rm4cm.best_base_xy(np.array([2.5, 0.0, 0.53]), np.array([0.0, 0.0, -1.0]), table_env=table_env)
    assert res_unreach['valid'] is False and res_unreach['best_x'] is None and res_unreach['best_y'] is None

    zero_rejected = False
    try:
        rm4cm.query_base_scores(np.array([1.08, 0.0, 0.53]), np.array([0.0, 0.0, 0.0]), np.array([0.50]), np.array([0.0]))
    except ValueError:
        zero_rejected = True
    assert zero_rejected

    nan_rejected = False
    try:
        rm4cm.query_base_scores(np.array([1.08, np.nan, 0.53]), np.array([0.0, 0.0, -1.0]), np.array([0.50]), np.array([0.0]))
    except ValueError:
        nan_rejected = True
    assert nan_rejected

    return dict(
        fast_fk_jac_max_diff=float(f'{max_fk_diff:.3e}'),
        all_zero_returns_invalid=True,
        zero_approach_rejected=True,
        nan_input_rejected=True,
        memory_mib=dict(
            binary_map=round(rm4cm.binary_map.nbytes / 2**20, 3),
            comfort_map=round(rm4cm.comfort_map.nbytes / 2**20, 3),
            comfort_hits=round(rm4cm.comfort_hits.nbytes / 2**20, 3),
            total=round(rm4cm.total_memory_mb, 3),
        ),
    )


def run_test1_depth_sweep(
    rm4cm: ComfortRM4D,
    rm2cm: ComfortRM4D,
    verifier: ExactGraspVerifier,
    table_env: TableEnvelope50,
) -> dict:
    """Test 1 [P0]: 对比 Fixed(0.50) / Mobile Outside(<=0.666) / Mobile Under-table(<=0.690)
    的 RM4D 4cm/2cm 查表极限与真实精确 IK 极限，直接量化边界乐观误差。"""
    target_xs = np.round(np.arange(0.96, 1.38 + 1e-9, 0.02), 3)
    angles = [
        ('0deg_top',   0.525, np.array([0.0, 0.0, -1.0])),
        ('45deg_obl',  0.555, np.array([0.7071, 0.0, -0.7071])),
        ('90deg_side', 0.585, np.array([1.0, 0.0, 0.0])),
    ]
    groups = [
        ('fixed_0.50',      np.array([0.50])),
        ('mobile_outside',  np.round(np.arange(0.20, 0.666 + 1e-9, 0.02), 3)),
        ('mobile_under50',  np.round(np.arange(0.20, 0.690 + 1e-9, 0.02), 3)),
    ]

    results = {}
    for aname, tz, app in angles:
        results[aname] = {}
        for gname, bxs in groups:
            ys = np.zeros_like(bxs)
            rm4_max, rm2_max, ik_ok_list, pre_ok_list = [], [], [], []
            for tx in target_xs:
                gp = np.array([tx, 0.0, tz])
                s4 = rm4cm.query_base_scores(gp, app, bxs, ys, base_yaw=0.0, mode='comfort', table_env=table_env)
                s2 = rm2cm.query_base_scores(gp, app, bxs, ys, base_yaw=0.0, mode='comfort', table_env=table_env)
                rm4_max.append(float(s4.max()))
                rm2_max.append(float(s2.max()))

                # 精确 IK：优先测试最大允许前探位、RM4D 最高分位和若干均匀采样位，确保不错过真实可达解
                test_bxs = [float(bxs[-1]), float(bxs[int(np.argmax(s2))]), float(bxs[int(np.argmax(s4))])]
                if len(bxs) > 4:
                    test_bxs.extend([float(bxs[len(bxs)//2]), float(bxs[0])])
                seen_bx = []
                for bx in test_bxs:
                    if not any(abs(bx - v) < 1e-4 for v in seen_bx):
                        seen_bx.append(bx)
                any_ik = False
                any_pre = False
                for bx in seen_bx:
                    chk = verifier.check_grasp(gp, app, (bx, 0.0), check_table_clearance=True, check_pregrasp=True)
                    any_ik = any_ik or chk['ik_ok']
                    any_pre = any_pre or chk['pregrasp_ok']
                    if any_pre:
                        break
                ik_ok_list.append(int(any_ik))
                pre_ok_list.append(int(any_pre))

            def _max_x(flags):
                xs_ok = [float(x) for x, f in zip(target_xs, flags) if f]
                return round(max(xs_ok), 3) if xs_ok else None

            x_rm4 = _max_x([v > 0.0 for v in rm4_max])
            x_rm2 = _max_x([v > 0.0 for v in rm2_max])
            x_ik = _max_x(ik_ok_list)
            x_pre = _max_x(pre_ok_list)
            results[aname][gname] = dict(
                target_xs=target_xs.tolist(),
                rm4_scores=[round(v, 4) for v in rm4_max],
                rm2_scores=[round(v, 4) for v in rm2_max],
                ik_ok=ik_ok_list,
                pregrasp_ok=pre_ok_list,
                max_x_rm4_m=x_rm4,
                max_x_rm2_m=x_rm2,
                max_x_exact_ik_m=x_ik,
                max_x_exact_pregrasp_m=x_pre,
                rm4_overshoot_cm=round((x_rm4 - x_ik) * 100.0, 1) if (x_rm4 and x_ik) else None,
                rm2_overshoot_cm=round((x_rm2 - x_ik) * 100.0, 1) if (x_rm2 and x_ik) else None,
            )
    return results


def run_test2_stratified_precision(
    rm4cm: ComfortRM4D,
    rm2cm: ComfortRM4D,
    verifier: ExactGraspVerifier,
    table_env: TableEnvelope50,
    *,
    n_queries: int = 360,
    seed: int = 101,
) -> dict:
    """Test 2 [P0]: 任务空间分层精确度与边界假阳性审计（4 cm vs 2 cm）。"""
    rng = np.random.default_rng(seed)
    tilt_choices = (0.0, 30.0, 45.0, 60.0, 75.0, 90.0)
    queries = []
    # 生成覆盖全倾角、含边界与严格 0° 顶抓的桌面合法站位查询
    while len(queries) < n_queries:
        bx = float(rng.uniform(0.20, 0.69))
        by = float(rng.uniform(-0.42, 0.42))
        if not bool(table_env.valid_base_mask(np.array([bx]), np.array([by]), 0.0)[0]):
            continue
        tx = float(rng.uniform(0.95, 1.32))
        ty = float(rng.uniform(-0.28, 0.28))
        tilt_deg = float(tilt_choices[len(queries) % len(tilt_choices)])
        tz = 0.525 if tilt_deg == 0.0 else float(rng.uniform(0.53, 0.63))
        az = float(rng.uniform(-math.radians(25.0), math.radians(25.0)))
        t_rad = math.radians(tilt_deg)
        app = np.array([math.sin(t_rad) * math.cos(az), math.sin(t_rad) * math.sin(az), -math.cos(t_rad)])
        gp = np.array([tx, ty, tz])
        queries.append((gp, app, (bx, by), tilt_deg))

    # 预先用精确 IK 评估一次，两个分辨率共享同一套真值标签以保证严格配对对比
    truth = []
    for gp, app, bxy, tilt_deg in queries:
        chk = verifier.check_grasp(gp, app, bxy, check_table_clearance=True, check_pregrasp=False)
        truth.append((chk['ik_ok'], chk['table_ok']))

    out = {}
    for label, rm in (('rm4d_4cm', rm4cm), ('rm4d_2cm', rm2cm)):
        step = rm.cfg.xy_step
        buckets = {k: [] for k in ('zero', 'low_0_0.5', 'mid_0.5_0.85', 'high_ge_0.85', 'boundary_pos', 'strict_0deg_high')}
        for (gp, app, bxy, tilt_deg), (ik_ok, tbl_ok) in zip(queries, truth):
            bx, by = bxy
            # 同时查询中心及 4 邻域判断是否为“边界格”
            nb_x = np.array([bx, bx + step, bx - step, bx, bx])
            nb_y = np.array([by, by, by, by + step, by - step])
            sc = rm.query_base_scores(gp, app, nb_x, nb_y, base_yaw=0.0, mode='comfort', table_env=None)
            s0 = float(sc[0])
            is_boundary = (s0 > 0.0) and (float(sc[1:].min()) == 0.0)
            row = (int(ik_ok), int(tbl_ok))
            if s0 == 0.0:
                buckets['zero'].append(row)
            elif s0 < 0.50:
                buckets['low_0_0.5'].append(row)
            elif s0 < 0.85:
                buckets['mid_0.5_0.85'].append(row)
            else:
                buckets['high_ge_0.85'].append(row)
            if is_boundary:
                buckets['boundary_pos'].append(row)
            if tilt_deg == 0.0 and s0 >= 0.80:
                buckets['strict_0deg_high'].append(row)

        summary = {}
        for k, rows in buckets.items():
            n = len(rows)
            ik_rate = float(np.mean([r[0] for r in rows])) if n else None
            tbl_rate = float(np.mean([r[1] for r in rows])) if n else None
            summary[k] = dict(
                n=n,
                ik_feasible_rate=round(ik_rate, 4) if ik_rate is not None else None,
                table_clear_ik_rate=round(tbl_rate, 4) if tbl_rate is not None else None,
                false_positive_rate=round(1.0 - ik_rate, 4) if (ik_rate is not None and k != 'zero') else None,
            )
        out[label] = summary
    return out


def run_test3_fk_reverse_query(rm4cm: ComfortRM4D, rm2cm: ComfortRM4D, *, n_samples: int = 200_000, seed: int = 202) -> dict:
    """Test 3 [P1]: 已知舒适关节解 FK 反向查询，精确拆解原始地图/前向扇区/阈值漏检率（无 IK 误差干扰）。"""
    rng = np.random.default_rng(seed)
    steps, p_off, _ = _extract_chain_constants(KINEMATICS_URDF)
    raw = load_arm_joint_limits(KINEMATICS_URDF)
    comf = np.column_stack([
        np.maximum(raw[:, 0], np.deg2rad(XARM6_COMFORT_LIMITS_DEG[:, 0])),
        np.minimum(raw[:, 1], np.deg2rad(XARM6_COMFORT_LIMITS_DEG[:, 1])),
    ])

    q = rng.uniform(comf[:, 0], comf[:, 1], size=(n_samples, 6))
    tcp_p, app, min_z, wrist_p, _ = batch_xarm6_fk_and_manip(q, steps, TCP_OFFSET, float(p_off[2]))
    r_tcp = np.hypot(tcp_p[:, 0], tcp_p[:, 1])
    r_wrist = np.hypot(wrist_p[:, 0], wrist_p[:, 1])
    alpha_deg = np.rad2deg(np.arccos(np.clip(-app[:, 2], -1.0, 1.0)))

    # 筛选桌面工作区物理有效样本（z in [0.50, 0.68], alpha <= 95°, 非自碰）
    base_phys = (
        (min_z >= 0.10)
        & ~((r_tcp < 0.18) & (tcp_p[:, 2] < 0.44))
        & ~((r_wrist < 0.16) & (wrist_p[:, 2] < 0.44))
        & (tcp_p[:, 2] >= 0.50) & (tcp_p[:, 2] <= 0.68)
        & (alpha_deg <= 95.0)
    )

    out = {}
    for label, rm in (('rm4d_4cm', rm4cm), ('rm4d_2cm', rm2cm)):
        by_base = {}
        for bx in (0.50, 0.57, 0.666, 0.69):
            ax = bx + float(p_off[0])
            x_w = tcp_p[:, 0] + ax
            y_w = tcp_p[:, 1]
            m = base_phys & (x_w >= 0.90) & (x_w <= 1.50) & (np.abs(y_w) <= 0.70)
            if not m.any():
                continue
            p_m = tcp_p[m]
            a_m = app[m]
            q4_abs = np.abs(np.rad2deg(q[m, 3]))
            al_m = alpha_deg[m]

            # 直接用 RM4D 的 4D 投影公式批量查询（与 query_base_scores 数学完全一致）
            iz, ia, ix, iy, in_g = rm._project_to_4d_indices(p_m, a_m)
            raw_s = np.zeros(len(p_m), dtype=np.float32)
            raw_s[in_g] = rm.comfort_map[iz[in_g], ia[in_g], ix[in_g], iy[in_g]]

            bearing_deg = np.abs(np.rad2deg(np.arctan2(p_m[:, 1], p_m[:, 0])))
            sector_ok = bearing_deg <= 65.0
            sector_w = np.where(sector_ok, np.clip(1.0 - 0.45 * (bearing_deg / 65.0) ** 2, 0.0, 1.0), 0.0)
            final_s = raw_s * sector_w

            n = len(p_m)
            miss_map = float(np.mean(raw_s == 0.0))
            miss_sector_extra = float(np.mean((raw_s > 0.0) & (~sector_ok)))
            miss_thr03_extra = float(np.mean((raw_s > 0.0) & sector_ok & (final_s < 0.30)))
            miss_thr05_extra = float(np.mean((raw_s > 0.0) & sector_ok & (final_s < 0.50)))

            # 按 |q4| 拆解扇区额外漏检
            q4_bins = {}
            for qlo, qhi in ((0, 20), (20, 40), (40, 60)):
                qm = (q4_abs >= qlo) & (q4_abs < qhi + 0.01)
                if qm.any():
                    q4_bins[f'|q4|[{qlo},{qhi}]'] = round(float(np.mean((raw_s[qm] > 0.0) & (~sector_ok[qm]))), 5)

            # 按倾角拆解原始地图漏检
            al_bins = {}
            for alo, ahi in ((0, 15), (15, 45), (45, 75), (75, 95)):
                am = (al_m >= alo) & (al_m < ahi + 0.01)
                if am.any():
                    al_bins[f'alpha[{alo},{ahi}]'] = round(float(np.mean(raw_s[am] == 0.0)), 5)

            by_base[f'base_x={bx:.3f}'] = dict(
                n_valid_fk=int(n),
                miss_raw_map_rate=round(miss_map, 5),
                miss_sector_extra_rate=round(miss_sector_extra, 5),
                miss_thr03_extra_rate=round(miss_thr03_extra, 5),
                miss_thr05_extra_rate=round(miss_thr05_extra, 5),
                sector_miss_by_q4=q4_bins,
                raw_miss_by_alpha=al_bins,
            )
        out[label] = by_base
    return out


def run_test4_topk_and_ablation(
    rm4cm: ComfortRM4D,
    rm2cm: ComfortRM4D,
    verifier: ExactGraspVerifier,
    table_env: TableEnvelope50,
    *,
    n_tasks: int = 50,
    n_candidates: int = 100,
    seed: int = 303,
) -> dict:
    """Test 4 [P1]: Top-1/3/5/10 保留率 + 严格三层公平消融（Random / Raw Binary / Comfort Binary / Comfort 4cm / Comfort 2cm）。"""
    rng = np.random.default_rng(seed)
    tilts = (0.0, 30.0, 45.0, 60.0, 90.0)

    # 构造 50 个多样化桌面抓取任务（包含深桌位与偏侧目标）
    tasks = []
    for idx in range(n_tasks):
        tilt_d = tilts[idx % len(tilts)]
        tx = float(rng.uniform(0.98, 1.30))
        ty = float(rng.uniform(-0.24, 0.24))
        tz = 0.525 if tilt_d == 0.0 else float(rng.uniform(0.54, 0.62))
        az = float(rng.uniform(-math.radians(25.0), math.radians(25.0)))
        tr = math.radians(tilt_d)
        app = np.array([math.sin(tr) * math.cos(az), math.sin(tr) * math.sin(az), -math.cos(tr)])
        # 每任务生成 100 个桌沿合法候选底盘站位
        cands = []
        while len(cands) < n_candidates:
            bx = float(rng.uniform(0.20, 0.69))
            by = float(rng.uniform(-0.48, 0.48))
            if bool(table_env.valid_base_mask(np.array([bx]), np.array([by]), 0.0)[0]):
                cands.append((bx, by))
        tasks.append((np.array([tx, ty, tz]), app, np.asarray(cands), tilt_d))

    methods = (
        ('random_legal',      None,  None),
        ('raw_binary_4cm',    rm4cm, 'binary'),
        ('comfort_binary_4cm', rm4cm, 'comfort_binary'),
        ('comfort_cont_4cm',  rm4cm, 'comfort'),
        ('comfort_cont_2cm',  rm2cm, 'comfort'),
    )
    ks = (1, 3, 5, 10)
    stats = {
        m[0]: {
            f'top{k}': dict(ik=[], table=[], pregrasp=[]) for k in ks
        } | dict(
            achieved_margin_deg=[], achieved_sigma_trans=[], achieved_sigma_6d=[], achieved_twist_deg=[],
            top1_margin_deg=[], top1_sigma_trans=[], top1_sigma_6d=[],
        )
        for m in methods
    }

    for t_idx, (gp, app, cands, _) in enumerate(tasks):
        bxs, bys = cands[:, 0], cands[:, 1]
        ik_cache = {}

        def _eval_cand(ci: int) -> dict:
            if ci not in ik_cache:
                ik_cache[ci] = verifier.check_grasp(
                    gp, app, (float(bxs[ci]), float(bys[ci])),
                    check_table_clearance=True, check_pregrasp=True,
                )
            return ik_cache[ci]

        for mname, rm, mode in methods:
            if rm is None:
                order = rng.permutation(n_candidates)
            else:
                sc = rm.query_base_scores(
                    gp, app, bxs, bys, base_yaw=0.0, mode=mode,
                    apply_q1_limit=(mode in ('comfort', 'comfort_binary')),
                    table_env=table_env,
                )
                # 对同分（如 binary 地图全为 1.0）施加确定性随机打破平局，避免按坐标顺序引入偏差
                tie = rng.uniform(0.0, 1e-6, size=n_candidates)
                # 只排正分，正分在前、零分在后
                order = np.argsort(-(sc + tie))

            top10 = [_eval_cand(int(ci)) for ci in order[:10]]
            for k in ks:
                sub = top10[:k]
                stats[mname][f'top{k}']['ik'].append(int(any(r['ik_ok'] for r in sub)))
                stats[mname][f'top{k}']['table'].append(int(any(r['table_ok'] for r in sub)))
                stats[mname][f'top{k}']['pregrasp'].append(int(any(r['pregrasp_ok'] for r in sub)))

            # 记录 Top-1（若可执行）和 Top-5 内首个可执行解的真实运动学质量
            if top10[0]['pregrasp_ok'] and top10[0]['metrics'] is not None:
                mt = top10[0]['metrics']
                stats[mname]['top1_margin_deg'].append(mt['min_margin_deg'])
                stats[mname]['top1_sigma_trans'].append(mt['sigma_min_trans'])
                stats[mname]['top1_sigma_6d'].append(mt['sigma_min_6d'])
            for r in top10[:5]:
                if r['pregrasp_ok'] and r['metrics'] is not None:
                    mt = r['metrics']
                    stats[mname]['achieved_margin_deg'].append(mt['min_margin_deg'])
                    stats[mname]['achieved_sigma_trans'].append(mt['sigma_min_trans'])
                    stats[mname]['achieved_sigma_6d'].append(mt['sigma_min_6d'])
                    stats[mname]['achieved_twist_deg'].append(mt['wrist_twist_deg'])
                    break

    summary = {}
    for mname, d in stats.items():
        row = {}
        for k in ks:
            row[f'top{k}_ik'] = round(float(np.mean(d[f'top{k}']['ik'])), 4)
            row[f'top{k}_table'] = round(float(np.mean(d[f'top{k}']['table'])), 4)
            row[f'top{k}_pregrasp'] = round(float(np.mean(d[f'top{k}']['pregrasp'])), 4)
        for qk in ('achieved_margin_deg', 'achieved_sigma_trans', 'achieved_sigma_6d', 'achieved_twist_deg',
                   'top1_margin_deg', 'top1_sigma_trans', 'top1_sigma_6d'):
            vals = d[qk]
            row[qk] = round(float(np.mean(vals)), 4) if vals else None
        row['n_top5_valid'] = len(d['achieved_margin_deg'])
        summary[mname] = row
    return summary


def run_test5_multiangle_intersection(verifier: ExactGraspVerifier) -> list[dict]:
    """Test 5 [P1]: 在固定底盘 x=0.50m 下扫描目标深度，真实受限 IK + 桌板无碰 + 预抓取检验 0°/45°/90° 交集。"""
    rows = []
    specs = (
        ('0deg',  0.525, np.array([0.0, 0.0, -1.0])),
        ('45deg', 0.555, np.array([0.7071, 0.0, -0.7071])),
        ('90deg', 0.585, np.array([1.0, 0.0, 0.0])),
    )
    for tx in np.round(np.arange(0.96, 1.32 + 1e-9, 0.04), 2):
        entry = {'target_x_m': float(tx)}
        all_ok = True
        for name, tz, app in specs:
            chk = verifier.check_grasp(np.array([tx, 0.0, tz]), app, (0.50, 0.0), check_table_clearance=True, check_pregrasp=True)
            entry[f'{name}_ik'] = bool(chk['ik_ok'])
            entry[f'{name}_pregrasp'] = bool(chk['pregrasp_ok'])
            all_ok = all_ok and chk['pregrasp_ok']
        entry['all3_feasible_at_fixed_0.50'] = all_ok
        rows.append(entry)
    return rows


def plot_fig1_depth(test1: dict, out_path: Path):
    """图 1：Exact IK vs RM4D 4cm/2cm 深度对照曲线（清晰暴露边界乐观误差与三组真实深度收益）。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    titles = [
        ('0deg_top',   '0° Top-Down (z=0.525 m)'),
        ('45deg_obl',  '45° Oblique (z=0.555 m)'),
        ('90deg_side', '90° Side / Shelf (z=0.585 m)'),
    ]
    g_styles = [
        ('fixed_0.50',     'Fixed x=0.50m',           '#ef4444'),
        ('mobile_outside', 'Mobile Outside (x<=0.666)', '#2563eb'),
        ('mobile_under50', 'Mobile Under-50 (x<=0.690)', '#16a34a'),
    ]
    for ax, (key, title) in zip(axes, titles):
        for gname, glabel, color in g_styles:
            d = test1[key][gname]
            xs = d['target_xs']
            ax.plot(xs, d['rm4_scores'], color=color, linestyle=':', linewidth=1.6, alpha=0.8, label=f'{glabel} RM4D-4cm')
            ax.plot(xs, d['rm2_scores'], color=color, linestyle='--', linewidth=1.6, alpha=0.9, label=f'{glabel} RM4D-2cm')
            # 在 y 轴上方阶梯标出真实精确 IK+Pregrasp 可达边界
            offset = {'fixed_0.50': 0.03, 'mobile_outside': 0.06, 'mobile_under50': 0.09}[gname]
            ok_xs = [x for x, f in zip(xs, d['pregrasp_ok']) if f]
            fail_xs = [x for x, f in zip(xs, d['pregrasp_ok']) if not f]
            if ok_xs:
                ax.scatter(ok_xs, [1.0 + offset] * len(ok_xs), color=color, s=22, marker='s', zorder=6)
            if fail_xs:
                ax.scatter(fail_xs, [1.0 + offset] * len(fail_xs), color=color, s=22, marker='x', alpha=0.45, zorder=6)
            if d['max_x_exact_ik_m'] is not None:
                ax.axvline(d['max_x_exact_ik_m'], color=color, linestyle='-', linewidth=1.2, alpha=0.55)

        ax.axhline(1.0, color='#94a3b8', linewidth=0.8)
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.set_xlabel('Target World X (m)', fontsize=10)
        ax.set_ylabel('RM4D Score  |  Top squares = Exact IK+Pregrasp OK', fontsize=9)
        ax.set_ylim(-0.03, 1.15)
        ax.grid(alpha=0.22)
    axes[0].legend(fontsize=7.2, loc='lower left', framealpha=0.9)
    fig.suptitle('M1.5 [P0]: RM4D (4cm vs 2cm) Boundary Optimism vs. Exact Constrained IK & Pregrasp Limits',
                 fontsize=13, fontweight='bold')
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fig2_precision_and_topk(test2: dict, test4: dict, out_path: Path):
    """图 2：3 联图（分层假阳性率对比 / Top-K 多层保留率 / 公平三层消融达成质量）。"""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Stratified Exact-IK Feasibility Rate (4cm vs 2cm)
    strata = ['zero', 'low_0_0.5', 'mid_0.5_0.85', 'high_ge_0.85', 'boundary_pos', 'strict_0deg_high']
    s_labels = ['Zero\n(FN)', 'Low\n(0-0.5)', 'Mid\n(.5-.85)', 'High\n(>=.85)', 'Boundary\nPos', 'Strict 0°\n(>=.80)']
    x = np.arange(len(strata))
    w = 0.36
    v4 = [(test2['rm4d_4cm'][s]['ik_feasible_rate'] or 0.0) * 100.0 for s in strata]
    v2 = [(test2['rm4d_2cm'][s]['ik_feasible_rate'] or 0.0) * 100.0 for s in strata]
    ax1.bar(x - w/2, v4, w, label='RM4D 4cm/5°', color='#3b82f6')
    ax1.bar(x + w/2, v2, w, label='RM4D 2cm/5°', color='#10b981')
    for i, (a, b) in enumerate(zip(v4, v2)):
        ax1.text(i - w/2, a + 1.5, f'{a:.0f}%', ha='center', fontsize=7.5)
        ax1.text(i + w/2, b + 1.5, f'{b:.0f}%', ha='center', fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=8.5)
    ax1.set_ylabel('Exact Constrained IK Feasible Rate (%)', fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_title('A. Stratified IK Precision & Boundary Optimism', fontsize=10.5, fontweight='bold')
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.25)

    # Panel B: Top-K Pregrasp-Feasible Retention Rate across 5 methods
    ks = [1, 3, 5, 10]
    m_specs = [
        ('random_legal',       'Random Legal',       '#94a3b8', '--'),
        ('raw_binary_4cm',     'Raw Binary (4cm)',   '#f97316', '-.'),
        ('comfort_binary_4cm', 'Comfort Binary (4cm)', '#eab308', ':'),
        ('comfort_cont_4cm',   'Comfort Cont. (4cm)', '#2563eb', '-'),
        ('comfort_cont_2cm',   'Comfort Cont. (2cm)', '#16a34a', '-'),
    ]
    for mkey, mlabel, color, ls in m_specs:
        ys = [test4[mkey][f'top{k}_pregrasp'] * 100.0 for k in ks]
        ax2.plot(ks, ys, marker='o', linewidth=2.2, linestyle=ls, color=color, label=mlabel)
    ax2.set_xticks(ks)
    ax2.set_xlabel('Top-K Ranked Base Candidates (from 100 legal)', fontsize=9.5)
    ax2.set_ylabel('Tasks with >=1 Table-Clear Pregrasp IK (%)', fontsize=9.5)
    ax2.set_ylim(0, 106)
    ax2.set_title('B. Top-K Executable Candidate Retention', fontsize=10.5, fontweight='bold')
    ax2.legend(fontsize=8, loc='lower right')
    ax2.grid(alpha=0.25)

    # Panel C: Fair Ablation — Real Achieved Kinematic Quality (Top-5 valid solution)
    abl_keys = ['raw_binary_4cm', 'comfort_binary_4cm', 'comfort_cont_4cm', 'comfort_cont_2cm']
    abl_labels = ['Raw\nBinary', 'Comfort\nBinary', 'Comfort\n4cm', 'Comfort\n2cm']
    margins = [test4[k]['achieved_margin_deg'] or 0.0 for k in abl_keys]
    s_trans = [(test4[k]['achieved_sigma_trans'] or 0.0) * 100.0 for k in abl_keys]
    s_6d = [(test4[k]['achieved_sigma_6d'] or 0.0) * 100.0 for k in abl_keys]
    xa = np.arange(len(abl_keys))
    wa = 0.26
    ax3.bar(xa - wa, margins, wa, label='Min Joint Margin (deg)', color='#6366f1')
    ax3.bar(xa,      s_trans, wa, label='100x σ_min(J_trans)',    color='#0ea5e9')
    ax3.bar(xa + wa, s_6d,    wa, label='100x σ_min(J_6D_norm)',  color='#14b8a6')
    for i in range(len(abl_keys)):
        ax3.text(i - wa, margins[i] + 0.6, f'{margins[i]:.1f}', ha='center', fontsize=7.5)
        ax3.text(i,      s_trans[i] + 0.6, f'{s_trans[i]:.1f}', ha='center', fontsize=7.5)
        ax3.text(i + wa, s_6d[i] + 0.6,    f'{s_6d[i]:.1f}',    ha='center', fontsize=7.5)
    ax3.set_xticks(xa)
    ax3.set_xticklabels(abl_labels, fontsize=8.5)
    ax3.set_ylabel('Achieved Kinematic Quality (Higher = Better)', fontsize=9.5)
    ax3.set_title('C. Fair Ablation: Achieved Quality of Top-5 Solution', fontsize=10.5, fontweight='bold')
    ax3.legend(fontsize=7.8, loc='upper left')
    ax3.grid(axis='y', alpha=0.25)

    fig.suptitle('M1.5 Diagnostics: Stratified Precision, Top-K Screening Value & Fair 3-Way Ablation',
                 fontsize=13, fontweight='bold')
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='M1.5 rigorous diagnostics for Comfort-RM4D.')
    parser.add_argument('--rm4d-4cm', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--samples-2cm', type=int, default=3_000_000)
    parser.add_argument('--n-stratified', type=int, default=360)
    parser.add_argument('--n-fk-reverse', type=int, default=200_000)
    parser.add_argument('--n-topk-tasks', type=int, default=50)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_root = ROOT / 'generated/experiments/exp02_5_rm4d_diagnostics'
    out_dir = args.out or (exp_root / f'{ts}_m1_5')
    out_dir.mkdir(parents=True, exist_ok=True)

    table_env = TableEnvelope50()
    verifier = ExactGraspVerifier()

    print(f'[M1.5] Loading existing 4cm/5° RM4D: {args.rm4d_4cm}', flush=True)
    rm4cm = ComfortRM4D.load(args.rm4d_4cm)

    print(f'[M1.5] Building candidate 2cm/5° RM4D ({args.samples_2cm:,} comfort samples) for resolution comparison...', flush=True)
    cfg_2cm = RM4DConfig(z_step=0.02, xy_step=0.02, alpha_step_deg=5.0)
    rm2cm = ComfortRM4D(cfg_2cm)
    meta_2cm = rm2cm.build(n_samples_binary=1_000_000, n_samples_comfort=args.samples_2cm, seed=42)
    # 测速 2cm 查询延迟
    xs = np.linspace(0.20, 0.85, 32)
    ys = np.linspace(-0.50, 0.50, 32)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    gp0, app0 = np.array([1.08, 0.0, 0.55]), np.array([0.7071, 0.0, -0.7071])
    t_lat = {}
    for lname, rm in (('4cm', rm4cm), ('2cm', rm2cm)):
        for _ in range(10):
            rm.query_base_scores(gp0, app0, XX, YY, table_env=table_env)
        ms = []
        for _ in range(300):
            t0 = time.perf_counter()
            rm.query_base_scores(gp0, app0, XX, YY, table_env=table_env)
            ms.append((time.perf_counter() - t0) * 1000.0)
        t_lat[lname] = dict(mean_ms=round(float(np.mean(ms)), 4), p95_ms=round(float(np.percentile(ms, 95)), 4),
                            total_mib=round(rm.total_memory_mb, 3))
    print(f"       2cm built in {meta_2cm['build_time_s']} s | total_mem={rm2cm.total_memory_mb:.2f} MiB | "
          f"query 32x32: 4cm={t_lat['4cm']['mean_ms']:.3f}ms, 2cm={t_lat['2cm']['mean_ms']:.3f}ms", flush=True)

    print('[M1.5] Test 0: Bug regression, FastArmIK bit-exactness & memory audit...', flush=True)
    t0_res = run_test0_bug_regression(rm4cm, table_env, verifier)
    print('      ', t0_res, flush=True)

    print('[M1.5] Test 1 [P0]: Exact IK vs RM4D depth sweep (Fixed / Mobile Outside / Mobile Under-50)...', flush=True)
    t1_res = run_test1_depth_sweep(rm4cm, rm2cm, verifier, table_env)
    for aname, gdict in t1_res.items():
        print(f'   -- {aname} --', flush=True)
        for gname, d in gdict.items():
            print(f"      {gname:16s}: exact_IK={d['max_x_exact_ik_m']} exact_Pre={d['max_x_exact_pregrasp_m']} | "
                  f"RM4D_4cm={d['max_x_rm4_m']} (over {d['rm4_overshoot_cm']} cm) | "
                  f"RM4D_2cm={d['max_x_rm2_m']} (over {d['rm2_overshoot_cm']} cm)", flush=True)

    print(f'[M1.5] Test 2 [P0]: Stratified precision & boundary false-positive audit ({args.n_stratified} queries)...', flush=True)
    t2_res = run_test2_stratified_precision(rm4cm, rm2cm, verifier, table_env, n_queries=args.n_stratified)
    for lname in ('rm4d_4cm', 'rm4d_2cm'):
        print(f'   -- {lname} --', flush=True)
        for k, v in t2_res[lname].items():
            print(f'      {k:18s}: {v}', flush=True)

    print(f'[M1.5] Test 3 [P1]: Known-reachable FK reverse-query miss decomposition ({args.n_fk_reverse:,} samples)...', flush=True)
    t3_res = run_test3_fk_reverse_query(rm4cm, rm2cm, n_samples=args.n_fk_reverse)
    for lname in ('rm4d_4cm', 'rm4d_2cm'):
        print(f'   -- {lname} --', flush=True)
        for bk, v in t3_res[lname].items():
            print(f"      {bk}: N={v['n_valid_fk']} | raw_map_miss={v['miss_raw_map_rate']*100:.2f}% | "
                  f"sector_extra={v['miss_sector_extra_rate']*100:.2f}% | thr0.3={v['miss_thr03_extra_rate']*100:.2f}% | "
                  f"by_q4={v['sector_miss_by_q4']}", flush=True)

    print(f'[M1.5] Test 4 [P1]: Top-K candidate retention & fair 3-way ablation ({args.n_topk_tasks} tasks x 100 cands)...', flush=True)
    t4_res = run_test4_topk_and_ablation(rm4cm, rm2cm, verifier, table_env, n_tasks=args.n_topk_tasks)
    for mname, r in t4_res.items():
        print(f"      {mname:19s} | Top1(IK/Pre)={r['top1_ik']*100:5.1f}/{r['top1_pregrasp']*100:5.1f}% "
              f"| Top3={r['top3_pregrasp']*100:5.1f}% | Top5={r['top5_pregrasp']*100:5.1f}% "
              f"| Top10={r['top10_pregrasp']*100:5.1f}% | margin={r['achieved_margin_deg']}° "
              f"σ_t={r['achieved_sigma_trans']} σ_6d={r['achieved_sigma_6d']}", flush=True)

    print('[M1.5] Test 5 [P1]: Multi-angle intersection at fixed base x=0.50 m...', flush=True)
    t5_res = run_test5_multiangle_intersection(verifier)
    for row in t5_res:
        print('     ', row, flush=True)

    fig1 = out_dir / 'fig1_m1_5_exact_ik_vs_rm4d_depth.png'
    fig2 = out_dir / 'fig2_m1_5_topk_and_ablation.png'
    plot_fig1_depth(t1_res, fig1)
    plot_fig2_precision_and_topk(t2_res, t4_res, fig2)

    summary = dict(
        timestamp=ts,
        out_dir=str(out_dir),
        resolution_comparison_meta=dict(rm4d_4cm=rm4cm.metadata, rm4d_2cm=meta_2cm, cpu_latency=t_lat),
        test0_bug_regression=t0_res,
        test1_depth_sweep=t1_res,
        test2_stratified_precision=t2_res,
        test3_fk_reverse_query=t3_res,
        test4_topk_and_ablation=t4_res,
        test5_multiangle_intersection=t5_res,
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'[M1.5 DONE] Results and figures saved to: {out_dir}', flush=True)


if __name__ == '__main__':
    main()
