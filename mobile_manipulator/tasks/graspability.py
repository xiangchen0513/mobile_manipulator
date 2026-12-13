"""参数化抓取候选生成与可抓取性（Graspability）评估模块。
纯 NumPy/SciPy，不依赖 Isaac Sim 或 cuRobo，可用于仿真训练及实车推理。

可抓取性定义:
    G_k(s_t) = P_vis(M_t) * Q_geo(g_k | M_t) * F_kin+col(g_k; b_t, M_t)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import UrdfBodyPoses, box_separation

# parallel 夹爪指尖在 xarm_link6 下方 0.162m；取 0.155m 使指尖距 50cm 桌面约 1.8cm、吃进 5cm 方块 3.2cm
FINGER_TARGET_CENTER_OFFSET_M = 0.155
PREGRASP_CLEARANCE_M = 0.08
LIFT_DISTANCE_M = 0.10


def load_arm_joint_limits(urdf_path=KINEMATICS_URDF) -> np.ndarray:
    xml = ET.parse(urdf_path).getroot()
    found = {}
    for joint in xml.findall('joint'):
        lim = joint.find('limit')
        if lim is not None and joint.get('name') in ARM_CONTROL_CFG.joint_names:
            found[joint.get('name')] = (float(lim.get('lower')), float(lim.get('upper')))
    return np.array([found[name] for name in ARM_CONTROL_CFG.joint_names], dtype=float)


def top_down_orientation(yaw_rad: float = 0.0) -> Rotation:
    """工具 +Z 垂直向下、夹爪闭合轴为局部 Y（水平旋转 yaw_rad）。"""
    base_r = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return Rotation.from_euler('z', yaw_rad) * Rotation.from_matrix(base_r)


def solve_dls_ik(
    chain: UrdfArmChain,
    goal_p: np.ndarray,
    goal_r: Rotation,
    seed: np.ndarray,
    limits: np.ndarray,
    *,
    max_iter: int = 160,
    damping: float = 0.05,
    pos_tol: float = 0.006,
    rot_tol: float = math.radians(2.0),
):
    q = np.asarray(seed, dtype=float).copy()
    lo = limits[:, 0] + 0.02
    hi = limits[:, 1] - 0.02
    lam2 = damping * damping
    for _ in range(max_iter):
        p, rot, jac = chain.fk_jacobian(q)
        ep = goal_p - p
        er = (goal_r * rot.inv()).as_rotvec()
        pe = float(np.linalg.norm(ep))
        re = float(np.linalg.norm(er))
        if pe <= pos_tol and re <= rot_tol:
            return q, True, pe, re
        err = np.concatenate([ep, er])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(6), err)
        scale = min(1.0, 0.25 / max(float(np.max(np.abs(dq))), 1e-12))
        q = np.clip(q + 0.7 * scale * dq, lo, hi)
    p, rot, _ = chain.fk_jacobian(q)
    return q, False, float(np.linalg.norm(goal_p - p)), float(np.linalg.norm((goal_r * rot.inv()).as_rotvec()))


@dataclass(frozen=True)
class GraspCandidate:
    index: int
    yaw_rad: float
    target_center_m: np.ndarray
    grasp_world_p: np.ndarray
    pregrasp_world_p: np.ndarray
    lift_world_p: np.ndarray
    world_rot: Rotation
    q_pregrasp: np.ndarray | None
    q_grasp: np.ndarray | None
    q_lift: np.ndarray | None
    p_vis: float
    q_geo: float
    f_kin_col: float
    score: float
    obstacle_clearance_m: float
    feasible: bool


class GraspabilityEvaluator:
    """生成 K 个参数化顶抓候选并计算感知×几何×运动学碰撞可抓取性。"""

    def __init__(
        self,
        *,
        table_height_m: float = 0.50,
        candidate_yaws_deg: tuple[float, ...] = (0.0, 45.0, 90.0, -45.0),
        urdf_path=KINEMATICS_URDF,
    ):
        self.table_height_m = float(table_height_m)
        self.candidate_yaws_rad = tuple(math.radians(d) for d in candidate_yaws_deg)
        self.chain = UrdfArmChain(urdf_path, end_link='xarm_xarm_gripper_base_link')
        self.body_fk = UrdfBodyPoses(urdf_path)
        raw_limits = load_arm_joint_limits(urdf_path)
        # 实机舒适与防线束缠绕软限位：保证前向肘上自然构型（拒绝扭曲奇异解）
        comfort = np.deg2rad([
            [-65.0,  65.0],   # q1
            [-75.0,  60.0],   # q2
            [-165.0, -15.0],  # q3 (肘上)
            [-60.0,  60.0],   # q4 (防小臂大角度拧转)
            [ 10.0, 150.0],   # q5
            [-120.0, 120.0],  # q6 (保护腕部 D435 线束)
        ])
        self.limits = np.column_stack([
            np.maximum(raw_limits[:, 0], comfort[:, 0]),
            np.minimum(raw_limits[:, 1], comfort[:, 1]),
        ])
        self.base_p_off, self.base_r_off = self.chain.fixed_transform('base_footprint', 'xarm_link_base')

    def _finger_and_palm_boxes(self, eef_p: np.ndarray, eef_rot: Rotation):
        """匹配 gripper.yaml 中 parallel 夹爪实测尺寸的掌部 + 张开双指 OBB 列表。"""
        R = eef_rot.as_matrix()
        # 掌部在 z in [0.005, 0.085]；双指尺寸 [0.032, 0.032, 0.067]，中心在 z=0.1285，张开内缘 y=±0.044
        palm = (eef_p + R @ np.array([0.0, 0.0, 0.045]), R, np.array([0.028, 0.055, 0.040]))
        left_f = (eef_p + R @ np.array([0.0, 0.060, 0.1285]), R, np.array([0.016, 0.016, 0.0335]))
        right_f = (eef_p + R @ np.array([0.0, -0.060, 0.1285]), R, np.array([0.016, 0.016, 0.0335]))
        return (palm, left_f, right_f)

    def gripper_clearance_to_aabb(self, eef_p: np.ndarray, eef_rot: Rotation, aabb_min: np.ndarray, aabb_max: np.ndarray) -> float:
        obs_box = (0.5 * (aabb_min + aabb_max), np.eye(3), 0.5 * (aabb_max - aabb_min))
        return min(box_separation(b, obs_box) for b in self._finger_and_palm_boxes(eef_p, eef_rot))

    def _solve_triplet_ik(self, base_pose, pre_w, grasp_w, lift_w, world_rot):
        bx, by, byaw = base_pose
        root_r = Rotation.from_euler('z', float(byaw))
        root_p = np.array([float(bx), float(by), 0.0])
        arm_base_p = root_p + root_r.apply(self.base_p_off)
        arm_base_r = root_r * self.base_r_off
        r_goal = arm_base_r.inv() * world_rot

        rel = grasp_w - arm_base_p
        yaw_seed = math.atan2(rel[1], max(rel[0], 0.05))
        seeds = [
            np.array([yaw_seed, -0.25, -0.95, 0.0, 1.2, 0.0]),
            np.array([yaw_seed, 0.20, -1.25, 0.0, 1.05, 0.0]),
            np.array([yaw_seed, 0.45, -1.55, 0.0, 1.10, 0.0]),
        ]
        solved = {}
        prev_q = None
        for name, pt_w in (('pregrasp', pre_w), ('grasp', grasp_w), ('lift', lift_w)):
            p_goal = arm_base_r.inv().apply(pt_w - arm_base_p)
            cand_seeds = ([prev_q] + seeds) if prev_q is not None else seeds
            ok_q = None
            for sd in cand_seeds:
                q, conv, _, _ = solve_dls_ik(self.chain, p_goal, r_goal, sd, self.limits)
                if conv:
                    ok_q = q
                    break
            if ok_q is None:
                return None
            solved[name] = ok_q
            prev_q = ok_q
        return solved

    def evaluate(self, target_est: dict, obstacle_est: dict, *, base_pose=(0.52, 0.0, 0.0)) -> dict:
        if not target_est.get('seen') or target_est.get('center_m') is None:
            return dict(
                candidates=[],
                best=None,
                best_score=0.0,
                feasible_ratio=0.0,
                per_candidate_scores=[0.0] * len(self.candidate_yaws_rad),
                per_candidate_feasible=[0.0] * len(self.candidate_yaws_rad),
            )

        center = np.asarray(target_est['center_m'], dtype=float)
        # 1) 感知可靠性 P_vis: 结合几何覆盖度与不确定度
        coverage = float(target_est['coverage'])
        uncertainty = float(target_est['uncertainty_m'])
        unc_factor = float(np.clip(1.0 - (uncertainty - 0.008) / 0.045, 0.0, 1.0))
        p_vis = float(np.clip(0.65 * coverage + 0.35 * unc_factor, 0.0, 1.0))

        obs_seen = bool(obstacle_est.get('seen') and obstacle_est.get('aabb_min') is not None)
        obs_min = np.asarray(obstacle_est['aabb_min'], dtype=float) if obs_seen else None
        obs_max = np.asarray(obstacle_est['aabb_max'], dtype=float) if obs_seen else None

        candidates: list[GraspCandidate] = []
        for idx, yaw in enumerate(self.candidate_yaws_rad):
            rot = top_down_orientation(yaw)
            grasp_w = center + np.array([0.0, 0.0, FINGER_TARGET_CENTER_OFFSET_M])
            pre_w = grasp_w + np.array([0.0, 0.0, PREGRASP_CLEARANCE_M])
            lift_w = grasp_w + np.array([0.0, 0.0, LIFT_DISTANCE_M])

            # 2) 几何走廊净空与法向对准 Q_geo（沿 pregrasp -> grasp 检查双指与掌部对已观测障碍物的净空）
            min_obs_clear = 0.20
            if obs_seen:
                for alpha in (0.0, 0.5, 1.0):
                    p_mid = (1.0 - alpha) * pre_w + alpha * grasp_w
                    min_obs_clear = min(min_obs_clear, self.gripper_clearance_to_aabb(p_mid, rot, obs_min, obs_max))
            if min_obs_clear <= 0.006:
                q_geo = 0.0
            else:
                clear_score = float(np.clip((min_obs_clear - 0.006) / 0.035, 0.20, 1.0))
                # 立方体平行面抓取（0°/90°）明显优于 45° 对角捏棱角（防物理打滑弹飞）
                align_score = 0.45 + 0.55 * abs(math.cos(2.0 * yaw))
                q_geo = float(clear_score * align_score)

            # 3) 运动学可达性 + 关节裕度 F_kin+col
            ik = self._solve_triplet_ik(base_pose, pre_w, grasp_w, lift_w, rot) if q_geo > 0.0 else None
            if ik is None:
                f_kin_col = 0.0
                q_pre = q_grasp = q_lift = None
            else:
                q_pre, q_grasp, q_lift = ik['pregrasp'], ik['grasp'], ik['lift']
                margins = np.minimum(q_grasp - self.limits[:, 0], self.limits[:, 1] - q_grasp)
                min_margin = float(np.min(margins))
                margin_score = float(np.clip(min_margin / 0.35, 0.2, 1.0))
                # 可操作度轻量加权
                _, _, jac = self.chain.fk_jacobian(q_grasp)
                sv = np.linalg.svd(jac[:3, :], compute_uv=False)
                manip = float(np.clip(sv[-1] / 0.08, 0.2, 1.0))
                f_kin_col = float(np.clip(0.5 * margin_score + 0.5 * manip, 0.0, 1.0))

            score = float(p_vis * q_geo * f_kin_col)
            feasible = bool(ik is not None and q_geo > 0.0 and p_vis >= 0.25)
            candidates.append(GraspCandidate(
                index=idx,
                yaw_rad=yaw,
                target_center_m=center.copy(),
                grasp_world_p=grasp_w,
                pregrasp_world_p=pre_w,
                lift_world_p=lift_w,
                world_rot=rot,
                q_pregrasp=q_pre,
                q_grasp=q_grasp,
                q_lift=q_lift,
                p_vis=p_vis,
                q_geo=q_geo,
                f_kin_col=f_kin_col,
                score=score,
                obstacle_clearance_m=float(min_obs_clear),
                feasible=feasible,
            ))

        best = max(candidates, key=lambda c: c.score) if candidates else None
        feasible_ratio = float(sum(1 for c in candidates if c.feasible) / max(1, len(candidates)))
        return dict(
            candidates=candidates,
            best=best,
            best_score=float(best.score) if best is not None else 0.0,
            feasible_ratio=feasible_ratio,
            per_candidate_scores=[float(c.score) for c in candidates],
            per_candidate_feasible=[1.0 if c.feasible else 0.0 for c in candidates],
        )
