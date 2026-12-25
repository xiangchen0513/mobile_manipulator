"""M2D+ 共享动态候选动作空间生成器（服务 M2D 五组基线、动作顺序诊断与未来 Ch.4 Masked PPO）。

核心设计（严格零真值泄漏、纯在线可观测、机器人相对特征表达）：
1. 统一动态候选动作集 A_t = A_t^view ∪ A_t^base ∪ A_t^grasp：
   - view 候选：适配任意底盘位姿 (x, y, yaw) 的安全腕部观察视点（初始经典位姿优先复用 M2C 已校验视角，
     移动底盘后通过精确 URDF 外参 T_link6_optical 求解面向目标/货架内部的安全 Look-At IK，并经真实 USD 校验）；
     在线采用 32×24 观测障碍深度缓冲加速计算 3D 遮挡感知预期信息增益；
   - base 候选：基于 Comfort RM4D 舒适度热图 + 侧向绕障探索站位动态生成无碰平面底盘目标 (x, y, yaw)
     （支持前进/后退、横移与偏航旋转），严格通过 validate_base_pose_and_path 校验连续路径安全，
     并计算 RM4D 增益与预期视线解遮挡增益；
   - grasp 候选：直接复用 M2C 多视角 3D 融合零真值规划管线（generate_and_plan_multiview_candidates）
     输出的前 Top-M 可执行 6-DoF 抓取；当 target_ever_found=False 时严格掩蔽为空，仅禁抓不终止任务。
2. 所有候选特征均为机器人相对状态与在线可观测统计量，不含世界绝对坐标或场景真值。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import numpy as np

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.mobile_base_nav import (
    BaseMotionConfig,
    validate_base_pose_and_path,
    wrap_angle_rad,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.multiview_fusion import (
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
    MultiViewSceneFusion,
    generate_and_plan_multiview_candidates,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    EvaluatedCandidate,
    ObservedCandidatePipelineResult,
)
from mobile_manipulator.perception.task_frame import BasePose2D
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import UrdfBodyPoses
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    _move_arm_tracked,
)
from mobile_manipulator.tasks.scenarios.shelf_scenarios import (
    SHELF_COMFORT_VIA_Q_RAD,
    SHELF_VIEWPOINTS_Q_RAD,
    get_shelf_viewpoints,
)

# 与仿真 D435 针孔近似一致的标称相机内参（用于在线纯 CPU 视锥可见性预测）
_NOMINAL_K = np.array([
    [610.507, 0.0, 320.0],
    [0.0, 610.507, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
_NOMINAL_W = 640
_NOMINAL_H = 480

_CACHED_T_LINK6_OPT: np.ndarray | None = None

VIEWPOINT_NAMES: tuple[str, ...] = (
    'SV_front_mid',
    'SV_front_high',
    'SV_front_low',
    'SV_left_oblique',
    'SV_right_oblique',
)


def get_link6_to_optical_transform(urdf_path=KINEMATICS_URDF) -> np.ndarray:
    """从 kinematics URDF 精确提取固定外参 T_link6_optical（仅计算一次并缓存）。"""
    global _CACHED_T_LINK6_OPT
    if _CACHED_T_LINK6_OPT is None:
        poses = UrdfBodyPoses(urdf_path).evaluate(np.eye(4, dtype=np.float64), {})
        T_l6 = poses['xarm_link6']
        T_opt = poses['xarm_camera_color_optical_frame']
        _CACHED_T_LINK6_OPT = np.linalg.inv(T_l6) @ T_opt
    return _CACHED_T_LINK6_OPT.copy()


def _look_at_optical_matrix(cam_pos_w: np.ndarray, look_at_w: np.ndarray) -> np.ndarray:
    """构造 ROS 光学系（+X 右, +Y 下, +Z 视线前向）4×4 世界位姿矩阵 T_world_optical。"""
    p_c = np.asarray(cam_pos_w, dtype=np.float64)
    p_t = np.asarray(look_at_w, dtype=np.float64)
    z_opt = p_t - p_c
    zn = float(np.linalg.norm(z_opt))
    if zn < 1e-4:
        z_opt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        z_opt = z_opt / zn
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_opt = np.cross(z_opt, up)
    xn = float(np.linalg.norm(x_opt))
    if xn < 1e-4:
        x_opt = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        x_opt = x_opt / xn
    y_opt = np.cross(z_opt, x_opt)
    y_opt /= max(float(np.linalg.norm(y_opt)), 1e-9)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_opt
    T[:3, 1] = y_opt
    T[:3, 2] = z_opt
    T[:3, 3] = p_c
    return T


def _estimate_camera_unblock_gain(
    T_task_opt: np.ndarray,
    fusion: MultiViewSceneFusion,
    *,
    cached_grid_states: np.ndarray | None = None,
    max_unknown_samples: int = 2400,
) -> tuple[float, float]:
    """纯 CPU 遮挡感知预期信息增益估计（< 1.5 ms，零真值）。

    使用 32×24 粗深度 Z-Buffer 过滤被已知障碍物遮挡的视线，返回:
    - expected_unknown_ratio_gain: 候选相机可直接看清且不被已知障碍遮挡的未知体素比例；
    - expected_corridor_unknown_gain: 目标前方 [-X 抽出走廊] 区域内可消解的未知比例。
    """
    T_opt_task = np.linalg.inv(np.asarray(T_task_opt, dtype=np.float64))
    R = T_opt_task[:3, :3]
    t = T_opt_task[:3, 3]
    fx, fy, cx, cy = float(_NOMINAL_K[0, 0]), float(_NOMINAL_K[1, 1]), float(_NOMINAL_K[0, 2]), float(_NOMINAL_K[1, 2])

    # 1) 构造 32×24 粗障碍深度图（仅使用在线已观测障碍点云或 3D 栅格障碍体素）
    bw, bh = 32, 24
    obs_zbuf = np.full((bh, bw), np.inf, dtype=np.float64)
    obs_pts = fusion.fused_obstacle_points_task
    if len(obs_pts) > 0:
        op_c = obs_pts @ R.T + t
        ok_o = (op_c[:, 2] > 0.08) & (op_c[:, 2] < 1.6)
        if ok_o.any():
            opc = op_c[ok_o]
            ou = np.floor((fx * (opc[:, 0] / opc[:, 2]) + cx) / (_NOMINAL_W / bw)).astype(np.int32)
            ov = np.floor((fy * (opc[:, 1] / opc[:, 2]) + cy) / (_NOMINAL_H / bh)).astype(np.int32)
            in_b = (ou >= 0) & (ou < bw) & (ov >= 0) & (ov < bh)
            if in_b.any():
                np.minimum.at(obs_zbuf, (ov[in_b], ou[in_b]), opc[in_b, 2])

    # 2) 采样当前仍处于 UNKNOWN 状态的空间点（有局部 3D 栅格时用真实未知体素；未找到目标时用货架操作区采样网格）
    z_lo = fusion.floor_z_m + 0.015
    z_hi = fusion.floor_z_m + fusion.shelf_clearance_m - 0.015
    if fusion.local_grid is not None:
        grid = fusion.local_grid
        st = cached_grid_states if cached_grid_states is not None else grid.state_grid()
        zs = grid.origin_xyz[2] + (np.arange(grid.grid_n) + 0.5) * grid.voxel_size_m
        z_ok = (zs >= z_lo) & (zs <= z_hi)
        unk_mask = (st == VOXEL_UNKNOWN) & z_ok[None, None, :]
        unk_flat = np.nonzero(unk_mask.ravel())[0]
        total_roi = max(1, int(grid.grid_n * grid.grid_n * int(z_ok.sum())))
        if len(unk_flat) == 0:
            return 0.0, 0.0
        if len(unk_flat) > max_unknown_samples:
            step = max(1, len(unk_flat) // max_unknown_samples)
            unk_idx = unk_flat[::step]
            scale = float(len(unk_flat)) / float(len(unk_idx))
        else:
            unk_idx = unk_flat
            scale = 1.0
        pts_t = grid.voxel_centers_task()[unk_idx]
        anchor = grid.anchor_xyz
        in_corridor = (
            (pts_t[:, 0] >= anchor[0] - 0.16)
            & (pts_t[:, 0] <= anchor[0] + 0.04)
            & (np.abs(pts_t[:, 1] - anchor[1]) <= 0.11)
        )
    else:
        # 尚未发现目标：在已知静态货架操作区内采样 3D 网格，排除此前视锥已观测到障碍后方/近处区域
        xs = np.linspace(fusion.shelf_front_edge_x + 0.04, fusion.shelf_front_edge_x + 0.36, 9)
        ys = np.linspace(-0.34, 0.34, 15)
        zs = np.linspace(z_lo + 0.02, min(z_hi - 0.02, fusion.floor_z_m + 0.20), 5)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        pts_t = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        # 剔除已被先前任一视角无障碍直视扫过的货架点，保留仍未看清的盲区
        unseen = np.ones(len(pts_t), dtype=bool)
        for rec in fusion.view_frames_history:
            T_oi = np.linalg.inv(rec['T_task_optical'])
            pc_i = pts_t @ T_oi[:3, :3].T + T_oi[:3, 3]
            zi = pc_i[:, 2]
            ok_i = (zi > 0.10) & (zi < 1.8)
            if not ok_i.any():
                continue
            Ki = rec['K']
            ui = np.rint(Ki[0, 0] * (pc_i[ok_i, 0] / zi[ok_i]) + Ki[0, 2]).astype(np.int32)
            vi = np.rint(Ki[1, 1] * (pc_i[ok_i, 1] / zi[ok_i]) + Ki[1, 2]).astype(np.int32)
            H_i, W_i = rec['depth_m'].shape
            in_i = (ui >= 0) & (ui < W_i) & (vi >= 0) & (vi < H_i)
            idx_ok = np.nonzero(ok_i)[0][in_i]
            if len(idx_ok) == 0:
                continue
            ui = ui[in_i]
            vi = vi[in_i]
            vd = rec['valid_depth'][vi, ui]
            idx_ok = idx_ok[vd]
            if len(idx_ok) == 0:
                continue
            d_obs = rec['depth_m'][vi[vd], ui[vd]]
            # 若点比实测表面更近或贴近表面（非障碍后方阴影区），则视为已被先前视角观测
            seen_now = pc_i[idx_ok, 2] <= d_obs + 0.015
            unseen[idx_ok[seen_now]] = False
        total_roi = max(1, len(pts_t))
        pts_t = pts_t[unseen]
        if len(pts_t) == 0:
            return 0.0, 0.0
        scale = 1.0
        in_corridor = np.ones(len(pts_t), dtype=bool)

    pc = pts_t @ R.T + t
    zc = pc[:, 2]
    ok = (zc > 0.12) & (zc < 1.55)
    if not ok.any():
        return 0.0, 0.0
    idx_ok = np.nonzero(ok)[0]
    pc = pc[ok]
    zc = zc[ok]
    u = fx * (pc[:, 0] / zc) + cx
    v = fy * (pc[:, 1] / zc) + cy
    in_img = (u >= 20.0) & (u < _NOMINAL_W - 20.0) & (v >= 16.0) & (v < _NOMINAL_H - 16.0)
    if not in_img.any():
        return 0.0, 0.0
    idx_ok = idx_ok[in_img]
    u = u[in_img]
    v = v[in_img]
    zc = zc[in_img]

    bu = np.clip((u / (_NOMINAL_W / bw)).astype(np.int32), 0, bw - 1)
    bv = np.clip((v / (_NOMINAL_H / bh)).astype(np.int32), 0, bh - 1)
    unoccluded = zc < (obs_zbuf[bv, bu] + 0.015)
    n_vis = float(unoccluded.sum()) * scale
    gain_total = float(np.clip(n_vis / float(total_roi), 0.0, 1.0))

    corr_tot = max(1, int(in_corridor.sum()))
    n_corr_vis = float(unoccluded[in_corridor[idx_ok]].sum())
    gain_corr = float(np.clip(n_corr_vis / float(corr_tot), 0.0, 1.0))
    return gain_total, gain_corr


@dataclass
class ResolvedViewpoint:
    """针对当前底盘位姿求解并通过 USD 碰撞检验的腕部安全观察视点。"""
    view_name: str
    q_target: np.ndarray
    via_home: bool
    T_task_optical: np.ndarray
    arm_joint_cost_rad: float
    min_path_clearance_m: float
    camera_parallax_m: float
    expected_unknown_gain: float
    expected_corridor_gain: float
    already_visited: bool
    source: str  # 'canonical_init' | 'adaptive_ik'


def _verify_view_transition(
    q_cur: np.ndarray,
    q_goal: np.ndarray,
    base_pose_w: tuple[float, float, float],
    validator: UsdCollisionValidator,
    *,
    q_home: np.ndarray,
    clearance_m: float = 0.010,
) -> tuple[bool, bool, float, float]:
    """验证从 q_cur 到 q_goal 的机械臂路径安全；直连受阻时自动检查经 q_home 过渡路径。"""
    v_dir = validator.check_path(
        q_cur, q_goal, base_pose_w, {},
        stage='view_direct', external_clearance_m=clearance_m, self_clearance_m=0.002,
    )
    if v_dir.valid:
        return True, False, float(v_dir.min_external_clearance_m), float(np.linalg.norm(q_goal - q_cur))
    v1 = validator.check_path(
        q_cur, q_home, base_pose_w, {},
        stage='view_to_home', external_clearance_m=clearance_m, self_clearance_m=0.002,
    )
    if not v1.valid:
        return False, True, float(v1.min_external_clearance_m), 1e9
    v2 = validator.check_path(
        q_home, q_goal, base_pose_w, {},
        stage='view_from_home', external_clearance_m=clearance_m, self_clearance_m=0.002,
    )
    if v2.valid:
        cost = float(np.linalg.norm(q_home - q_cur) + np.linalg.norm(q_goal - q_home))
        return True, True, float(min(v1.min_external_clearance_m, v2.min_external_clearance_m)), cost
    return False, True, float(v2.min_external_clearance_m), 1e9


def resolve_safe_viewpoints(
    fusion: MultiViewSceneFusion,
    *,
    q_cur: np.ndarray,
    planner: GraspPlanner6D,
    online_validator: UsdCollisionValidator,
    est_center_task: tuple[float, float, float] | None = None,
    view_names: tuple[str, ...] = VIEWPOINT_NAMES,
    prefer_canonical_at_init: bool = True,
    viewpoint_profile: str = 'classic',
) -> list[ResolvedViewpoint]:
    """在当前底盘位姿 (bx, by, byaw) 下动态求解并校验全部安全腕部观察视点。

    `viewpoint_profile`:
    - `'classic'`（默认，历史兼容）：沿用 M2C/M2D 经典视点库；
    - `'comfort'`（R3.7 正式推荐）：使用 exp15G/exp18 验证的舒适限位内视点库与舒适过渡位姿，
      保证观察、生成、IK 与规划起点全程统一于 `XARM6_COMFORT_LIMITS_DEG`。
    """
    vp_table = get_shelf_viewpoints(viewpoint_profile)
    use_comfort = (str(viewpoint_profile).strip().lower() == 'comfort')
    base_t = fusion.pose_provider.get_base_pose_task()
    base_w = fusion.pose_provider.get_base_pose_world()
    q_home = (
        np.asarray(SHELF_COMFORT_VIA_Q_RAD, dtype=np.float64)
        if use_comfort else np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    )
    q_cur_arr = np.asarray(q_cur, dtype=np.float64)
    T_l6_opt = get_link6_to_optical_transform()
    T_opt_l6 = np.linalg.inv(T_l6_opt)

    bx, by, byaw = base_w
    near_init_base = (math.hypot(bx - 0.32, by) <= 0.04 and abs(wrap_angle_rad(byaw)) <= 0.06)

    # 在线估计注视中心（若已找到目标则对准融合目标质心，否则对准当前底盘前方货架操作区）
    if est_center_task is not None:
        look_t = np.array([
            float(np.clip(est_center_task[0], fusion.shelf_front_edge_x + 0.04, fusion.shelf_front_edge_x + 0.36)),
            float(np.clip(est_center_task[1], -0.36, 0.36)),
            float(np.clip(est_center_task[2], fusion.floor_z_m + 0.06, fusion.floor_z_m + 0.16)),
        ], dtype=np.float64)
    elif len(fusion.fused_target_points_task) >= 15:
        med = np.median(fusion.fused_target_points_task, axis=0)
        look_t = np.array([
            float(np.clip(med[0], fusion.shelf_front_edge_x + 0.04, fusion.shelf_front_edge_x + 0.36)),
            float(np.clip(med[1], -0.36, 0.36)),
            float(np.clip(med[2], fusion.floor_z_m + 0.06, fusion.floor_z_m + 0.16)),
        ], dtype=np.float64)
    else:
        look_y = float(np.clip(base_t.y + 0.55 * math.sin(base_t.yaw), -0.32, 0.32))
        look_t = np.array([fusion.shelf_front_edge_x + 0.18, look_y, fusion.floor_z_m + 0.11], dtype=np.float64)
    look_w = fusion.task_frame.task_to_world_points(look_t[None, :])[0]

    # 相对当前底盘体坐标定义 5 类安全外部观察相机模板（始终保证相机停在货架口 x <= shelf_front - 0.14 m 之外）
    z_ceil = fusion.floor_z_m + fusion.shelf_clearance_m
    z_high = min(z_ceil - 0.125, fusion.floor_z_m + 0.22)
    z_mid = fusion.floor_z_m + 0.14
    z_low = fusion.floor_z_m + 0.09
    z_oblique = min(z_ceil - 0.13, fusion.floor_z_m + 0.20)
    cam_x_cap = fusion.shelf_front_edge_x - 0.14

    c_y, s_y = math.cos(byaw), math.sin(byaw)
    fwd_w = np.array([c_y, s_y], dtype=np.float64)
    left_w = np.array([-s_y, c_y], dtype=np.float64)
    arm_xy = np.array([bx, by], dtype=np.float64) + fwd_w * float(planner.ik.p_off[0])

    # 前伸距离随底盘离货架远近自适应收缩，防止底盘靠近货架时腕部探入顶板/前方障碍
    avail_front = max(0.18, cam_x_cap - float(arm_xy[0]))
    r_front = float(np.clip(avail_front, 0.22, 0.38))
    r_high = float(np.clip(avail_front - 0.02, 0.20, 0.35))
    r_obl_x = float(np.clip(avail_front - 0.04, 0.18, 0.32))
    r_obl_y = 0.24

    templates: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
    p_mid_xy = arm_xy + fwd_w * r_front
    p_mid_xy[0] = min(p_mid_xy[0], cam_x_cap)
    p_mid_xy[1] = float(np.clip(0.65 * p_mid_xy[1] + 0.35 * look_w[1], -0.36, 0.36))
    templates['SV_front_mid'] = (
        np.array([p_mid_xy[0], p_mid_xy[1], z_mid]),
        [
            np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64),
            np.array([0.0, -0.55, -0.55, 0.0, -0.40, 0.0]),
            np.array([0.0, -0.95, -0.30, 0.0, 0.15, 0.0]),
        ],
    )

    p_hi_xy = arm_xy + fwd_w * r_high
    p_hi_xy[0] = min(p_hi_xy[0], cam_x_cap - 0.02)
    p_hi_xy[1] = float(np.clip(0.65 * p_hi_xy[1] + 0.35 * look_w[1], -0.36, 0.36))
    templates['SV_front_high'] = (
        np.array([p_hi_xy[0], p_hi_xy[1], z_high]),
        [
            np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_high'], dtype=np.float64),
            np.array([0.0, -0.75, -0.65, 0.0, 0.25, 0.0]),
            np.array([0.0, -1.05, -0.35, 0.0, 0.45, 0.0]),
        ],
    )

    p_lo_xy = arm_xy + fwd_w * r_front
    p_lo_xy[0] = min(p_lo_xy[0], cam_x_cap)
    p_lo_xy[1] = float(np.clip(0.65 * p_lo_xy[1] + 0.35 * look_w[1], -0.36, 0.36))
    templates['SV_front_low'] = (
        np.array([p_lo_xy[0], p_lo_xy[1], z_low]),
        [
            np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_low'], dtype=np.float64),
            np.array([0.0, -0.40, -0.65, 0.0, -0.55, 0.0]),
            np.array([0.0, -0.70, -0.45, 0.0, -0.45, 0.0]),
        ],
    )

    p_left_xy = arm_xy + fwd_w * r_obl_x + left_w * r_obl_y
    p_left_xy[0] = min(p_left_xy[0], cam_x_cap - 0.02)
    p_left_xy[1] = float(np.clip(p_left_xy[1], -0.38, 0.38))
    templates['SV_left_oblique'] = (
        np.array([p_left_xy[0], p_left_xy[1], z_oblique]),
        [
            np.asarray(vp_table['SV_left_oblique'], dtype=np.float64),
            np.array([0.75, -0.35, -1.15, -0.95, 1.35, 1.10]),
            np.array([0.55, -0.55, -0.85, -0.55, 0.40, 0.55]),
        ],
    )

    p_right_xy = arm_xy + fwd_w * r_obl_x - left_w * r_obl_y
    p_right_xy[0] = min(p_right_xy[0], cam_x_cap - 0.02)
    p_right_xy[1] = float(np.clip(p_right_xy[1], -0.38, 0.38))
    templates['SV_right_oblique'] = (
        np.array([p_right_xy[0], p_right_xy[1], z_oblique]),
        [
            np.asarray(vp_table['SV_right_oblique'], dtype=np.float64),
            np.array([-0.75, -0.35, -1.15, 0.95, 1.35, -1.10]),
            np.array([-0.55, -0.55, -0.85, 0.55, 0.40, -0.55]),
        ],
    )

    cached_states = fusion.local_grid.state_grid() if fusion.local_grid is not None else None
    visited_cams = fusion.view_camera_positions_task
    results: list[ResolvedViewpoint] = []

    for vname in view_names:
        q_sol = None
        via_home = False
        min_clr = -1.0
        arm_cost = 1e9
        T_w_opt_sol = None
        source = 'adaptive_ik'

        # 1) 静止于初始站位时优先复用选定档位的规范视点（classic 保持 M2C 兼容，comfort 全程处于舒适限位内）
        if prefer_canonical_at_init and near_init_base and vname in vp_table:
            q_cand = np.asarray(vp_table[vname], dtype=np.float64)
            ok_tr, vh, clr, cost = _verify_view_transition(
                q_cur_arr, q_cand, base_w, online_validator, q_home=q_home, clearance_m=0.010,
            )
            if ok_tr:
                q_sol = q_cand
                via_home = vh
                min_clr = clr
                arm_cost = cost
                T_w_opt_sol = online_validator.link6_world_pose(base_w, q_sol) @ T_l6_opt
                source = 'canonical_comfort_init' if use_comfort else 'canonical_init'

        # 2) 移动底盘后（或经典视点受阻时）：通过精确 Look-At IK 在当前底盘下动态求解安全观察位姿
        if q_sol is None and vname in templates:
            p_cam_des, seeds = templates[vname]
            # 依次尝试标称相机位姿与稍退后 6 cm 备选位姿，提升近货架站位下的视点求解率
            for backoff in (0.0, 0.06, 0.11):
                p_try = p_cam_des.copy()
                p_try[0] = max(float(arm_xy[0]) + 0.14, p_try[0] - backoff)
                T_w_opt_des = _look_at_optical_matrix(p_try, look_w)
                T_w_eef_des = T_w_opt_des @ T_opt_l6
                p_arm, R_arm = planner._world_to_arm(base_w, T_w_eef_des[:3, 3], T_w_eef_des[:3, :3])
                best_local = None
                for sd in seeds:
                    q_ik, ok_ik, pe, re = planner.ik.solve(
                        p_arm, R_arm, sd,
                        max_iter=120, pos_tol=0.012, rot_tol=math.radians(5.0),
                    )
                    if not ok_ik:
                        continue
                    ok_tr, vh, clr, cost = _verify_view_transition(
                        q_cur_arr, q_ik, base_w, online_validator, q_home=q_home, clearance_m=0.010,
                    )
                    if not ok_tr:
                        continue
                    score_q = clr * 10.0 - 0.15 * cost
                    if best_local is None or score_q > best_local[0]:
                        best_local = (score_q, q_ik, vh, clr, cost)
                if best_local is not None:
                    _, q_sol, via_home, min_clr, arm_cost = best_local
                    T_w_opt_sol = online_validator.link6_world_pose(base_w, q_sol) @ T_l6_opt
                    source = 'adaptive_ik'
                    break

        # 3) 若自适应 Look-At IK 未收敛（例如较远底盘站位下斜视模板超出局部迭代半径），
        #    在保证 USD 路径碰撞净空 >= 10 mm 的前提下回退检查经典关节角视点，避免斜视视点缺失。
        if q_sol is None and vname in vp_table and bx <= 0.44:
            q_cand = np.asarray(vp_table[vname], dtype=np.float64)
            ok_tr, vh, clr, cost = _verify_view_transition(
                q_cur_arr, q_cand, base_w, online_validator, q_home=q_home, clearance_m=0.010,
            )
            if ok_tr:
                q_sol = q_cand
                via_home = vh
                min_clr = clr
                arm_cost = cost
                T_w_opt_sol = online_validator.link6_world_pose(base_w, q_sol) @ T_l6_opt
                source = 'canonical_comfort_fallback' if use_comfort else 'canonical_fallback'

        if q_sol is None or T_w_opt_sol is None:
            continue

        T_task_opt = fusion.task_frame.world_to_task_pose(T_w_opt_sol)
        cam_pos_t = T_task_opt[:3, 3]
        if visited_cams:
            parallax = float(min(np.linalg.norm(cam_pos_t - vc) for vc in visited_cams))
            already_visited = bool(parallax < 0.055)
        else:
            parallax = 0.45
            already_visited = False

        unk_gain, corr_gain = _estimate_camera_unblock_gain(
            T_task_opt, fusion, cached_grid_states=cached_states,
        )
        results.append(ResolvedViewpoint(
            view_name=vname,
            q_target=q_sol,
            via_home=via_home,
            T_task_optical=T_task_opt,
            arm_joint_cost_rad=round(arm_cost, 3),
            min_path_clearance_m=round(min_clr, 4),
            camera_parallax_m=round(parallax, 4),
            expected_unknown_gain=round(unk_gain, 4),
            expected_corridor_gain=round(corr_gain, 4),
            already_visited=already_visited,
            source=source,
        ))

    return results


def execute_viewpoint_capture(
    runtime,
    vp: ResolvedViewpoint,
    *,
    speed: float = 0.85,
    render: bool = False,
    render_every: int = 2,
    base_hold_pose_w: tuple[float, float, float] | None = None,
) -> tuple[bool, object, float, str]:
    """平滑驱动机械臂到达安全视点并采集一帧新鲜腕部 RGB-D。"""
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    total_travel = 0.0
    if vp.via_home:
        ok_h, r_h, tr_h = _move_arm_tracked(
            runtime, q_home, speed=speed, tol=0.03, timeout_s=8.0,
            render=render, render_every=render_every, settle_steps=4,
            base_hold_pose_w=base_hold_pose_w,
        )
        total_travel += tr_h
        if not ok_h:
            return False, None, total_travel, f'view_via_home_failed:{r_h}'

    ok_v, r_v, tr_v = _move_arm_tracked(
        runtime, vp.q_target, speed=speed, tol=0.025, timeout_s=10.0,
        render=render, render_every=render_every, settle_steps=10,
        base_hold_pose_w=base_hold_pose_w,
    )
    total_travel += tr_v
    if not ok_v:
        return False, None, total_travel, f'view_move_failed:{r_v}'

    frame = runtime.capture_rgbd(max_render_steps=10)
    if frame is None or frame.rgb is None:
        return False, None, total_travel, 'camera_capture_failed'
    return True, frame, total_travel, 'ok'


@dataclass
class BaseStanceCandidate:
    """动态生成的无碰平面底盘候选站位（严格采用机器人相对特征，零世界绝对坐标泄漏入策略特征）。"""
    candidate_id: str
    goal_pose_task: BasePose2D
    source: str  # 'rm4d_grasp' | 'explore_unblock'
    features: dict[str, float | bool]


def _query_shelf_rm4d_best(
    rm4d: ComfortRM4D,
    target_center_w: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    byaw: float,
    *,
    shelf_front_edge_x: float = 0.90,
    preferred_az_sign: float = 0.0,
) -> np.ndarray:
    """在货架典型安全倾角 (65°/80°/90°) 上联合评估抓取点与水平抽出终点的 Comfort RM4D 几何均值。

    说明：纯单点抓取 RM4D 会低估货架向后水平抽出（至 shelf_front - 0.10 m）时的近身奇异/自碰约束；
    采用 sqrt(RM4D_grasp * RM4D_extract) 仅利用已知静态货架前沿与在线目标估计，零真值且直接锁定抓取+抽出双优站位。
    """
    best = np.zeros(np.broadcast_shapes(np.asarray(bx).shape, np.asarray(by).shape), dtype=np.float32)
    ext_w = np.asarray(target_center_w, dtype=np.float64).copy()
    ext_w[0] = min(float(ext_w[0]), float(shelf_front_edge_x) - 0.10)
    ext_w[2] = float(ext_w[2]) + 0.04
    az_list = (-28.0, 0.0, 28.0)
    for pitch_deg in (65.0, 80.0, 90.0):
        pr = math.radians(pitch_deg)
        sp, cp = math.sin(pr), math.cos(pr)
        for az_deg in az_list:
            ar = math.radians(az_deg)
            app = np.array([sp * math.cos(ar), sp * math.sin(ar), -cp], dtype=np.float64)
            sc_g = rm4d.query_base_scores(target_center_w, app, bx, by, base_yaw=byaw, mode='comfort')
            sc_e = rm4d.query_base_scores(ext_w, app, bx, by, base_yaw=byaw, mode='comfort')
            sc = np.sqrt(np.maximum(sc_g, 0.0) * np.maximum(sc_e, 0.0)).astype(np.float32)
            if preferred_az_sign != 0.0 and az_deg * preferred_az_sign < 0.0:
                sc = sc * 0.85
            best = np.maximum(best, sc)
    return best


def generate_base_candidates(
    fusion: MultiViewSceneFusion,
    *,
    rm4d: ComfortRM4D,
    online_validator: UsdCollisionValidator,
    est_center_task: tuple[float, float, float] | None = None,
    base_cfg: BaseMotionConfig = BaseMotionConfig(),
    max_candidates: int = 7,
    num_base_moves_so_far: int = 0,
) -> list[BaseStanceCandidate]:
    """联合生成 RM4D 抓取导向 + 视线解遮挡探索两类无碰平面底盘候选 (x, y, yaw)。"""
    cur_t = fusion.pose_provider.get_base_pose_task()
    cur_w = fusion.pose_provider.get_base_pose_world()
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    cached_states = fusion.local_grid.state_grid() if fusion.local_grid is not None else None
    mv_feats = fusion.observable_multiview_features()

    raw_proposals: list[tuple[float, str, BasePose2D, float, float]] = []  # (priority, src, pose_t, cur_rm, cand_rm)

    # 估计当前底盘在货架典型抓法下的 RM4D 基准分
    target_w = None
    cur_rm4d = 0.0
    preferred_az_sign = 0.0
    if est_center_task is not None:
        target_w = fusion.task_frame.task_to_world_points(np.asarray([est_center_task], dtype=np.float64))[0]
        # 若观测到前侧障碍物偏于目标某一侧，略微倾向绕开该侧（纯在线观测点云统计）
        if len(fusion.fused_obstacle_points_task) >= 20:
            obs = fusion.fused_obstacle_points_task
            front_obs = obs[obs[:, 0] < est_center_task[0] - 0.02]
            if len(front_obs) >= 15:
                dy_obs = float(np.median(front_obs[:, 1]) - est_center_task[1])
                if abs(dy_obs) > 0.04:
                    # 障碍在 +Y 侧 -> 倾向从 -Y 侧进入 (+Y 方向接近 az > 0)；反之亦然
                    preferred_az_sign = 1.0 if dy_obs > 0.0 else -1.0
        cur_rm4d = float(_query_shelf_rm4d_best(
            rm4d, target_w, np.array([[cur_w[0]]]), np.array([[cur_w[1]]]), cur_w[2],
            shelf_front_edge_x=fusion.shelf_front_edge_x,
            preferred_az_sign=preferred_az_sign,
        )[0, 0])

        # Pool A: RM4D 3-DoF (x, y, yaw) 网格检索最优抓取+抽出双优站位
        xs = np.linspace(0.20, 0.54, 10)
        ys = np.linspace(-0.34, 0.34, 11)
        XX, YY = np.meshgrid(xs, ys, indexing='ij')
        scored_grid: list[tuple[float, float, float, float, float]] = []
        for yaw_deg in (-18.0, 0.0, 18.0):
            yaw_rad = math.radians(yaw_deg)
            sc_map = _query_shelf_rm4d_best(
                rm4d, target_w, XX, YY, yaw_rad,
                shelf_front_edge_x=fusion.shelf_front_edge_x,
                preferred_az_sign=preferred_az_sign,
            )
            # 按移动代价轻微正则，避免 RM4D 平坦高台随机选远端站位
            dist_grid = np.hypot(XX - cur_w[0], YY - cur_w[1]) + 0.30 * abs(wrap_angle_rad(yaw_rad - cur_w[2]))
            rank_map = sc_map - 0.18 * dist_grid
            flat_order = np.argsort(-rank_map.ravel())[:18]
            for idx in flat_order:
                bi, bj = np.unravel_index(int(idx), sc_map.shape)
                sc_val = float(sc_map[bi, bj])
                if sc_val <= 0.10:
                    continue
                scored_grid.append((float(rank_map[bi, bj]), float(XX[bi, bj]), float(YY[bi, bj]), yaw_rad, sc_val))
        scored_grid.sort(key=lambda x: -x[0])
        for rk, gx, gy, gyaw, sc_val in scored_grid:
            pt = fusion.task_frame.base_pose_world_to_task((gx, gy, gyaw))
            raw_proposals.append((rk, 'rm4d_grasp', pt, cur_rm4d, sc_val))

    # Pool B: 探索/解遮挡关键站位（含前后、左右横移与偏航转向；目标未检出时依然全部可用！）
    bx_t, by_t = cur_t.x, cur_t.y
    explore_poses = [
        BasePose2D(float(np.clip(bx_t + 0.16, 0.22, 0.56)), by_t, 0.0),                        # 前进深入货架
        BasePose2D(float(np.clip(bx_t - 0.12, 0.20, 0.54)), by_t, 0.0),                        # 后退留足侧抓空间
        BasePose2D(float(np.clip(bx_t + 0.08, 0.24, 0.52)), float(np.clip(by_t + 0.26, -0.34, 0.34)), math.radians(-16.0)),  # 左移右转绕障
        BasePose2D(float(np.clip(bx_t + 0.08, 0.24, 0.52)), float(np.clip(by_t - 0.26, -0.34, 0.34)), math.radians(16.0)),   # 右移左转绕障
        BasePose2D(float(np.clip(bx_t + 0.14, 0.26, 0.54)), float(np.clip(by_t + 0.24, -0.34, 0.34)), 0.0),                  # 前左横移
        BasePose2D(float(np.clip(bx_t + 0.14, 0.26, 0.54)), float(np.clip(by_t - 0.24, -0.34, 0.34)), 0.0),                  # 前右横移
    ]
    for ep in explore_poses:
        ep_w = fusion.task_frame.base_pose_task_to_world(ep)
        sc_val = (
            float(_query_shelf_rm4d_best(
                rm4d, target_w, np.array([[ep_w[0]]]), np.array([[ep_w[1]]]), ep_w[2],
                shelf_front_edge_x=fusion.shelf_front_edge_x,
                preferred_az_sign=preferred_az_sign,
            )[0, 0])
            if target_w is not None else 0.0
        )
        raw_proposals.append((sc_val, 'explore_unblock', ep, cur_rm4d, sc_val))

    # 筛选空间去重且通过完整 USD 连续路径碰撞校验的候选，并评估每个站位预期的新视线解遮挡增益
    look_t = (
        np.asarray(est_center_task, dtype=np.float64)
        if est_center_task is not None
        else np.array([fusion.shelf_front_edge_x + 0.18, 0.0, fusion.floor_z_m + 0.11], dtype=np.float64)
    )

    def _approx_cam_gain_at_base(bp_t: BasePose2D) -> tuple[float, float]:
        # 固定货架前观察深度 x=0.72 m 评估横向/旋转绕障视差，消除单纯后退“拉远广角视锥”造成的虚假信息增益
        c_b, s_b = math.cos(bp_t.yaw), math.sin(bp_t.yaw)
        cam_x = float(np.clip(bp_t.x + 0.36 * c_b, fusion.shelf_front_edge_x - 0.22, fusion.shelf_front_edge_x - 0.15))
        cam_y = float(np.clip(bp_t.y + 0.36 * s_b, -0.36, 0.36))
        cam_z = fusion.floor_z_m + 0.15
        T_t_opt = _look_at_optical_matrix(np.array([cam_x, cam_y, cam_z]), look_t)
        return _estimate_camera_unblock_gain(T_t_opt, fusion, cached_grid_states=cached_states)

    cur_unblock, cur_corr_unblock = _approx_cam_gain_at_base(cur_t)

    selected: list[BaseStanceCandidate] = []
    chosen_poses: list[BasePose2D] = []

    # 分别保证 RM4D 顶峰候选与探索绕障候选均进入评估池（避免单一类型挤占配额）
    rm4d_pool = [p for p in raw_proposals if p[1] == 'rm4d_grasp']
    exp_pool = [p for p in raw_proposals if p[1] == 'explore_unblock']
    interleaved = []
    max_len = max(len(rm4d_pool), len(exp_pool))
    for i in range(max_len):
        if i < len(rm4d_pool):
            interleaved.append(rm4d_pool[i])
        if i < len(exp_pool):
            interleaved.append(exp_pool[i])

    for _, src, cand_t, c_rm, g_rm in interleaved:
        if len(selected) >= max_candidates:
            break
        # 过滤与当前站位几乎重合的无效微小移动
        d_cur = math.hypot(cand_t.x - cur_t.x, cand_t.y - cur_t.y)
        dyaw_cur = abs(wrap_angle_rad(cand_t.yaw - cur_t.yaw))
        if d_cur < 0.055 and dyaw_cur < math.radians(8.0):
            continue
        # 候选间空间去重
        if any(
            math.hypot(cand_t.x - prev.x, cand_t.y - prev.y) < 0.10
            and abs(wrap_angle_rad(cand_t.yaw - prev.yaw)) < math.radians(12.0)
            for prev in chosen_poses
        ):
            continue

        cand_w = fusion.task_frame.base_pose_task_to_world(cand_t)
        ok_p, min_clr, _, _ = validate_base_pose_and_path(
            cur_w, cand_w, q_home, online_validator, {}, cfg=base_cfg,
        )
        if not ok_p:
            continue

        cand_unblock, cand_corr_unblock = _approx_cam_gain_at_base(cand_t)
        # 严格转换至当前底盘本体相对坐标 (rel_dx, rel_dy, rel_dyaw)
        rel_p = cur_t.point_to_base_frame(np.array([cand_t.x, cand_t.y, 0.0], dtype=np.float64))
        rel_dyaw = wrap_angle_rad(cand_t.yaw - cur_t.yaw)
        move_cost = float(d_cur + 0.35 * abs(rel_dyaw))

        feats = dict(
            rel_dx_m=round(float(rel_p[0]), 4),
            rel_dy_m=round(float(rel_p[1]), 4),
            rel_dyaw_rad=round(float(rel_dyaw), 4),
            move_dist_m=round(float(d_cur), 4),
            base_move_cost=round(move_cost, 4),
            cur_rm4d_best=round(float(c_rm), 4),
            cand_rm4d_best=round(float(g_rm), 4),
            expected_rm4d_gain=round(float(g_rm - c_rm), 4),
            expected_unblock_gain=round(float(cand_unblock), 4),
            expected_unblock_delta=round(float(cand_unblock - cur_unblock), 4),
            expected_corridor_unblock_gain=round(float(cand_corr_unblock), 4),
            path_min_clearance_m=round(float(min_clr), 4),
            target_ever_found=bool(fusion.target_ever_found),
            mv_local_unknown_ratio=float(mv_feats['mv_local_unknown_ratio']),
            num_base_moves_so_far=int(num_base_moves_so_far),
        )
        selected.append(BaseStanceCandidate(
            candidate_id=f'base_{len(selected):02d}_{src[:3]}',
            goal_pose_task=cand_t,
            source=src,
            features=feats,
        ))
        chosen_poses.append(cand_t)

    return selected


@dataclass
class ActionCandidate:
    """统一动态候选动作封装（view / base / grasp 三类动作共用，直通 Ch.4 Masked PPO）。"""
    action_id: str
    kind: str  # 'view' | 'base' | 'grasp'
    features: dict[str, float | int | bool | None]
    viewpoint: ResolvedViewpoint | None = None
    base_stance: BaseStanceCandidate | None = None
    grasp_candidate: EvaluatedCandidate | None = None


@dataclass
class DynamicActionSet:
    """单决策步生成的完整候选动作集与本步在线规划结果。"""
    step_index: int
    base_pose_task: BasePose2D
    target_ever_found: bool
    can_grasp_now: bool
    pipeline_result: ObservedCandidatePipelineResult
    online_validator: UsdCollisionValidator
    view_actions: list[ActionCandidate] = field(default_factory=list)
    base_actions: list[ActionCandidate] = field(default_factory=list)
    grasp_actions: list[ActionCandidate] = field(default_factory=list)
    build_ms: float = 0.0

    @property
    def all_actions(self) -> list[ActionCandidate]:
        return [*self.view_actions, *self.base_actions, *self.grasp_actions]


def build_dynamic_action_set(
    fusion: MultiViewSceneFusion,
    *,
    step_index: int,
    q_cur: np.ndarray,
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    target_class: str,
    retract_mode: str = 'shelf_extract',
    k_plan_budget: int = 16,
    max_grasp_actions: int = 4,
    max_base_actions: int = 7,
    allow_base_actions: bool = True,
    num_base_moves_so_far: int = 0,
    base_cfg: BaseMotionConfig = BaseMotionConfig(),
    extra_unbudgeted_plan_sample: int = 0,
    viewpoint_profile: str = 'classic',
) -> DynamicActionSet:
    """构建当前步完整动态候选动作集 A_t = A_t^view ∪ A_t^base ∪ A_t^grasp（零真值泄漏）。"""
    t0 = time.perf_counter()
    base_t = fusion.pose_provider.get_base_pose_task()
    use_comfort = (str(viewpoint_profile).strip().lower() == 'comfort')
    q_home = (
        np.asarray(SHELF_COMFORT_VIA_Q_RAD, dtype=np.float64)
        if use_comfort else np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    )

    # 1) 在当前融合地图与当前底盘位姿下执行零真值 6-DoF 候选生成与规划
    #    使用规范起始构型 q_home 规划抓取，确保不同观察视点不因机械臂起始构型差异引入混杂偏差
    pipe_res = generate_and_plan_multiview_candidates(
        fusion,
        q_plan_start=q_home,
        rm4d=rm4d,
        planner=planner,
        target_class=target_class,
        retract_mode=retract_mode,
        k_plan_budget=k_plan_budget,
        extra_unbudgeted_plan_sample=extra_unbudgeted_plan_sample,
    )
    online_validator, _, _ = fusion.build_online_validator()

    est_center_task = None
    if pipe_res.estimate.valid and pipe_res.estimate.est_center_w is not None:
        est_center_task = tuple(
            float(v) for v in fusion.task_frame.world_to_task_points(np.asarray([pipe_res.estimate.est_center_w]))[0]
        )

    # 2) 生成当前底盘可达的安全观察视点动作
    vps = resolve_safe_viewpoints(
        fusion,
        q_cur=q_cur,
        planner=planner,
        online_validator=online_validator,
        est_center_task=est_center_task,
        viewpoint_profile=viewpoint_profile,
    )
    mv_feats = fusion.observable_multiview_features()
    view_actions: list[ActionCandidate] = []
    for vp in vps:
        cam_rel = base_t.point_to_base_frame(vp.T_task_optical[:3, 3])
        view_actions.append(ActionCandidate(
            action_id=f'view:{vp.view_name}',
            kind='view',
            viewpoint=vp,
            features=dict(
                cam_rel_dx_m=round(float(cam_rel[0]), 4),
                cam_rel_dy_m=round(float(cam_rel[1]), 4),
                cam_rel_dz_m=round(float(cam_rel[2]), 4),
                expected_unknown_gain=vp.expected_unknown_gain,
                expected_corridor_gain=vp.expected_corridor_gain,
                camera_parallax_m=vp.camera_parallax_m,
                arm_joint_cost_rad=vp.arm_joint_cost_rad,
                min_path_clearance_m=vp.min_path_clearance_m,
                already_visited=bool(vp.already_visited),
                target_ever_found=bool(fusion.target_ever_found),
                mv_num_views=int(mv_feats['mv_num_views']),
                mv_local_unknown_ratio=float(mv_feats['mv_local_unknown_ratio']),
            ),
        ))

    # 3) 生成无碰平面底盘移动候选动作（固定底盘基线通过 allow_base_actions=False 关闭）
    base_actions: list[ActionCandidate] = []
    if allow_base_actions:
        stances = generate_base_candidates(
            fusion,
            rm4d=rm4d,
            online_validator=online_validator,
            est_center_task=est_center_task,
            base_cfg=base_cfg,
            max_candidates=max_base_actions,
            num_base_moves_so_far=num_base_moves_so_far,
        )
        for st in stances:
            base_actions.append(ActionCandidate(
                action_id=f'base:{st.candidate_id}',
                kind='base',
                base_stance=st,
                features=dict(st.features),
            ))

    # 4) 生成可执行抓取候选动作（target_ever_found=False 或无通过规划候选时严格为空列表，不终止任务）
    grasp_actions: list[ActionCandidate] = []
    if fusion.target_ever_found:
        feasible = [c for c in pipe_res.candidates if c.plan is not None and c.plan.valid]
        for c in feasible[:max_grasp_actions]:
            grasp_actions.append(ActionCandidate(
                action_id=f'grasp:{c.candidate_id}',
                kind='grasp',
                grasp_candidate=c,
                features=dict(c.features),
            ))

    return DynamicActionSet(
        step_index=step_index,
        base_pose_task=base_t,
        target_ever_found=bool(fusion.target_ever_found),
        can_grasp_now=bool(len(grasp_actions) > 0),
        pipeline_result=pipe_res,
        online_validator=online_validator,
        view_actions=view_actions,
        base_actions=base_actions,
        grasp_actions=grasp_actions,
        build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
