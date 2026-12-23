"""独立可切换的传统解析几何抓取基线：居中基线（A）与非居中几何抓取原型（B/C）。

定位与边界：
- 作为后续学术界学习型抓取方法（Contact-GraspNet / GraspNet / VGN / GIGA / AnyGrasp 等）的
  **传统解析几何对照基线**，通过 `GraspGeneratorProtocol` 统一接入 `GripperFrameAdapter` 与 `GraspPlanner6D`；
- 完全保留原居中解析几何抓取方法（`CenteredAnalyticalGraspGenerator`）原封不动、可完整复现；
- 第一阶段面向长方体与近似长方体（`est_shape == 'cuboid'`，圆柱体沿用标准居中采样），解耦物体几何中心与抓取中心：
  1. 保留原始居中抓法（`offset_front = 0, offset_lat = 0`）；
  2. 沿物体局部长轴向接近前侧偏移（前偏捏持，避免长盒半深超 `50.85 mm` 触发掌部碰撞）；
  3. 沿可接触宽面提供适度横向偏移及面向横置薄盒的通用斜顶前入采样（`pitch ∈ {25, 35, 45}°`）；
  4. 严格校验有限夹指接触长度、插入深度、局部有效对称宽、确定性 `palm_gap >= 1.0 mm`（严禁关闭掌筛）
     与双侧对称接触支持；
  5. 严格不读取任何动态物体真实尺寸、位姿或资产 ID；不针对任何 YCB 资产写特判规则；
  6. 显式提供 `use_offcenter_extract_geom` 开关以支持控制变量对照：
     - `B` (`use_offcenter_extract_geom=False`)：仅改变抓取位置，沿用旧居中抽出距离；
     - `C` (`use_offcenter_extract_geom=True`)：同步按估计物体相对偏心抓取点的完整后尾重算 `extract_clear_x_m`。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from mobile_manipulator.contracts.gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGER_PAD_BACK_Z_M,
    FINGER_PAD_HALF_WIDTH_X_M,
    FINGERTIP_Z_FROM_EEF_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
    PARALLEL_FINGER_MAX_GAP_M,
    compute_adaptive_pregrasp_opening,
)
from mobile_manipulator.contracts.math_utils import build_grasp_rotation
from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
from mobile_manipulator.grasping.interface import (
    GraspCandidateProposal,
    GraspObservationInput,
)
from mobile_manipulator.grasping.observed_pipeline import _make_grasp_from_angles
from mobile_manipulator.perception.geometry_fit import (
    _clip_polygon_halfspace,
    compute_local_effective_grasp_width,
)
from mobile_manipulator.scene.usd_collision_validator import _fast_box_separation


# ---------------------------------------------------------------------------
# 1. 通用几何校验辅助函数（有限指面接触长度、双侧接触支持、确定性掌部净空）
# ---------------------------------------------------------------------------

def _cuboid_z_levels(est: SingleViewGeometryEstimate, floor_z_m: float) -> list[float]:
    est_h = float(est.est_size_xyz[2])
    top_z = floor_z_m + est_h
    z_upper = float(np.clip(top_z - 0.028, floor_z_m + 0.048, top_z - 0.014))
    z_mid = float(np.clip(floor_z_m + 0.58 * est_h, floor_z_m + 0.048, top_z - 0.016))
    z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
    if est_h >= 0.130:
        z_body = float(np.clip(floor_z_m + 0.40 * est_h, floor_z_m + 0.048, z_mid - 0.012))
        if all(abs(z_body - zl) >= 0.012 for zl in z_levels):
            z_levels.append(z_body)
    return z_levels


def _default_azimuths_for_est(est: SingleViewGeometryEstimate) -> tuple[float, ...]:
    if est.est_shape == 'cylinder':
        return (-40.0, -25.0, -12.0, 0.0, 12.0, 25.0, 40.0)
    yaw_deg = math.degrees(est.est_yaw_rad)
    base_az = []
    for k in range(-2, 3):
        a = yaw_deg + 90.0 * k
        while a <= -180.0:
            a += 360.0
        while a > 180.0:
            a -= 360.0
        if -55.0 <= a <= 55.0:
            base_az.append(a)
    if not base_az:
        base_az = [0.0]
    az_set = set()
    for a in base_az:
        for da in (-15.0, 0.0, 15.0):
            az_set.add(round(float(np.clip(a + da, -55.0, 55.0)), 1))
    return tuple(sorted(az_set))


def check_cuboid_pad_contact_support(
    T_est: np.ndarray,
    est_size_xyz: tuple[float, float, float] | np.ndarray,
    eef_pos_w: np.ndarray,
    R_eef: np.ndarray,
    *,
    finger_half_x_m: float = FINGER_PAD_HALF_WIDTH_X_M,
    finger_pad_back_z_m: float = FINGER_PAD_BACK_Z_M,
    fingertip_z_m: float = FINGERTIP_Z_FROM_EEF_M,
) -> dict[str, float | bool]:
    """在有限夹指指面窗口内（|x_eef|<=16mm, z_eef∈[118,162]mm）精确分析长方体接触长度与双侧支持。"""
    c_obj = T_est[:3, 3]
    R_o = T_est[:3, :3]
    dx, dy, dz = float(est_size_xyz[0]), float(est_size_xyz[1]), float(est_size_xyz[2])
    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    faces_loc = (
        ((-hx, -hy, -hz), ( hx, -hy, -hz), ( hx,  hy, -hz), (-hx,  hy, -hz)),
        ((-hx, -hy,  hz), ( hx, -hy,  hz), ( hx,  hy,  hz), (-hx,  hy,  hz)),
        ((-hx, -hy, -hz), ( hx, -hy, -hz), ( hx, -hy,  hz), (-hx, -hy,  hz)),
        ((-hx,  hy, -hz), ( hx,  hy, -hz), ( hx,  hy,  hz), (-hx,  hy,  hz)),
        ((-hx, -hy, -hz), (-hx,  hy, -hz), (-hx,  hy,  hz), (-hx, -hy,  hz)),
        (( hx, -hy, -hz), ( hx,  hy, -hz), ( hx,  hy,  hz), ( hx, -hy,  hz)),
    )
    pad_pts: list[np.ndarray] = []
    for face in faces_loc:
        pts_w = np.asarray(face, dtype=np.float64) @ R_o.T + c_obj
        pts_e = (pts_w - eef_pos_w) @ R_eef
        poly = _clip_polygon_halfspace(pts_e, 0, finger_half_x_m, True)
        poly = _clip_polygon_halfspace(poly, 0, -finger_half_x_m, False)
        poly = _clip_polygon_halfspace(poly, 2, fingertip_z_m, True)
        poly = _clip_polygon_halfspace(poly, 2, finger_pad_back_z_m, False)
        if len(poly) > 0:
            pad_pts.append(poly)
    if not pad_pts:
        return dict(
            has_pad_contact=False,
            contact_length_z_m=0.0,
            pad_y_min_m=0.0,
            pad_y_max_m=0.0,
            bilateral_ok=False,
            bilateral_balance=0.0,
        )
    P = np.vstack(pad_pts)
    z_span = float(P[:, 2].max() - P[:, 2].min())
    y_min = float(P[:, 1].min())
    y_max = float(P[:, 1].max())
    # 双侧接触支持：指面窗口内物体必须跨越夹爪闭合中心面 y_eef = 0 两侧（各 >= 3 mm）
    neg_span = max(0.0, -y_min)
    pos_span = max(0.0, y_max)
    max_side = max(neg_span, pos_span, 1e-9)
    balance = min(neg_span, pos_span) / max_side
    bilateral_ok = bool(neg_span >= 0.003 and pos_span >= 0.003 and balance >= 0.35)
    return dict(
        has_pad_contact=True,
        contact_length_z_m=z_span,
        pad_y_min_m=y_min,
        pad_y_max_m=y_max,
        bilateral_ok=bilateral_ok,
        bilateral_balance=balance,
    )


def _deterministic_palm_check_for_pose(
    gc_w: np.ndarray,
    app_w: np.ndarray,
    closing_w: np.ndarray,
    tcp_offset_z_m: float,
    est: SingleViewGeometryEstimate,
    target_pts_w: np.ndarray | None,
    *,
    palm_min_gap_m: float = 0.001,
) -> tuple[bool, tuple[bool, ...], float]:
    """严格按双翻转分支校验 link6 掌部 OBB 与估计目标 OBB 间隙及点云侵入（绝不关闭掌筛）。"""
    T_est = est.world_pose_matrix()
    obj_box = (T_est[:3, 3], T_est[:3, :3], 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64))
    eef_pos = gc_w - app_w * float(tcp_offset_z_m)
    allowed: list[bool] = []
    best_gap = -1e9
    for fl in (False, True):
        cls_fl = -closing_w if fl else closing_w
        R_eef = build_grasp_rotation(app_w, cls_fl)
        palm_box = (eef_pos + R_eef @ LINK6_COLLIDER_CENTER, R_eef, LINK6_COLLIDER_HALF)
        gap_m = float(_fast_box_separation(palm_box, obj_box))
        obs_hits = 0
        if target_pts_w is not None and len(target_pts_w) > 0:
            rel = (target_pts_w - eef_pos[None, :]) @ R_eef
            in_p = (
                (rel[:, 0] >= -LINK6_COLLIDER_HALF[0] + LINK6_COLLIDER_CENTER[0] - 0.001)
                & (rel[:, 0] <= LINK6_COLLIDER_HALF[0] + LINK6_COLLIDER_CENTER[0] + 0.001)
                & (rel[:, 1] >= -LINK6_COLLIDER_HALF[1] + LINK6_COLLIDER_CENTER[1] - 0.001)
                & (rel[:, 1] <= LINK6_COLLIDER_HALF[1] + LINK6_COLLIDER_CENTER[1] + 0.001)
                & (rel[:, 2] >= -LINK6_COLLIDER_HALF[2] + LINK6_COLLIDER_CENTER[2] - 0.001)
                & (rel[:, 2] <= LINK6_COLLIDER_HALF[2] + LINK6_COLLIDER_CENTER[2] + 0.001)
            )
            obs_hits = int(in_p.sum())
        if gap_m >= palm_min_gap_m and obs_hits <= 3:
            allowed.append(fl)
        if gap_m > best_gap:
            best_gap = gap_m
    return bool(len(allowed) > 0), tuple(allowed), best_gap


# ---------------------------------------------------------------------------
# 2. 原始居中解析几何基线包装器（A：原封不动复现历史行为）
# ---------------------------------------------------------------------------

class CenteredAnalyticalGraspGenerator:
    """原居中解析几何抓取候选生成器（严格等价于历史 `_make_grasp_from_angles` 采样网格）。"""
    name = 'centered_analytical'

    def __init__(self, *, palm_min_gap_m: float = 0.001):
        self.palm_min_gap_m = float(palm_min_gap_m)

    def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
        est = obs.est_geometry
        if est is None or not est.valid or est.est_center_w is None or est.est_size_xyz is None:
            return []
        z_levels = _cuboid_z_levels(est, obs.floor_z_m)
        pitches = (45.0, 55.0, 65.0, 75.0, 82.5, 90.0) if obs.retract_mode == 'shelf_extract' else (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
        azimuths = _default_azimuths_for_est(est)

        proposals: list[GraspCandidateProposal] = []
        cid = 0
        for p_deg in pitches:
            az_list = (0.0,) if p_deg == 0.0 else azimuths
            for a_deg in az_list:
                for gz in z_levels:
                    built = _make_grasp_from_angles(
                        est, p_deg, a_deg, gz,
                        retract_mode=obs.retract_mode,
                        shelf_front_edge_x=obs.shelf_front_edge_x,
                        table_height_m=obs.floor_z_m,
                    )
                    if built is None:
                        continue
                    g, roll_deg, width_meta = built
                    gc = np.asarray(g.grasp_center_w, dtype=np.float64)
                    app = np.asarray(g.approach_dir_w, dtype=np.float64)
                    cls = np.asarray(g.closing_axis_w, dtype=np.float64)
                    palm_ok, allowed_flips, palm_gap_m = _deterministic_palm_check_for_pose(
                        gc, app, cls, g.tcp_offset_z_m, est, obs.target_points_w,
                        palm_min_gap_m=self.palm_min_gap_m,
                    )
                    if not palm_ok:
                        continue
                    cid += 1
                    # 原始几何得分：偏好更佳掌部余量与贴近货架侧入舒适角
                    ceil_z = obs.floor_z_m + obs.shelf_clearance_m
                    pre_eef_z = float(g.eef_position_w()[2] - app[2] * g.pregrasp_backoff_m)
                    ceil_head = ceil_z - (pre_eef_z + 0.065)
                    raw_score = 1.0 + 8.0 * min(palm_gap_m, 0.025) - (2.0 * abs(ceil_head) if ceil_head < 0 else 0.0)
                    proposals.append(GraspCandidateProposal(
                        candidate_id=f'ctr_{cid:04d}',
                        source_method=self.name,
                        grasp_center=g.grasp_center_w,
                        approach_dir=g.approach_dir_w,
                        closing_dir=g.closing_axis_w,
                        predicted_width_m=g.grasp_width_m,
                        frame_id='world',
                        units='m',
                        raw_quality_score=round(raw_score, 4),
                        gripper_convention='xarm_parallel_internal',
                        pregrasp_opening_m=g.pregrasp_opening_m,
                        tcp_offset_z_m=g.tcp_offset_z_m,
                        extract_clear_x_m=g.extract_clear_x_m,
                        metadata=dict(
                            grasp_mode='centered',
                            pitch_deg=p_deg,
                            azimuth_deg=a_deg,
                            roll_deg=round(roll_deg, 2),
                            grasp_z_m=round(gz, 4),
                            eccentric_offset_xy_mm=0.0,
                            palm_gap_mm=round(palm_gap_m * 1000.0, 2),
                            allowed_flips=allowed_flips,
                            **width_meta,
                        ),
                    ))
        return proposals


# ---------------------------------------------------------------------------
# 3. 独立非居中解析几何抓取原型（B: 仅改抓点 / C: 偏心抓点 + 对应持物退出几何）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OffCenterGraspConfig:
    """通用、可解释的非居中解析几何采样配置（严禁针对特定 YCB 物体设规则）。"""
    enable_front_offset: bool = True
    enable_lateral_offset: bool = True
    enable_broadside_top_oblique: bool = True
    use_offcenter_extract_geom: bool = True  # False=对照 B（沿用居中抽出距）；True=对照 C（按完整后尾重算）
    palm_min_gap_m: float = 0.001            # 硬约束：绝不关闭掌部净空筛选！
    target_palm_gap_m: float = 0.005
    min_insertion_depth_m: float = 0.024     # 距前沿最小插入深度，保证足够夹持包络
    min_contact_length_z_m: float = 0.014    # 有限指面窗口内最小沿指接触长度
    extract_safety_margin_m: float = 0.045
    pregrasp_margin_m: float = 0.022
    max_tcp_offset_z_m: float = 0.155
    eccentric_score_penalty_per_cm: float = 0.08  # 轻微偏好较小偏心距（同可达条件下优先居中稳定抓）


class OffCenterAnalyticalGraspGenerator:
    """面向长方体与近似长方体的独立非居中解析几何抓取基线（第一阶段）。"""

    def __init__(self, cfg: OffCenterGraspConfig | None = None, *, name: str | None = None):
        self.cfg = cfg or OffCenterGraspConfig()
        self.name = name or ('offcenter_analytical' if self.cfg.use_offcenter_extract_geom else 'offcenter_pos_only')

    def _build_cuboid_candidate(
        self,
        est: SingleViewGeometryEstimate,
        gc_w: np.ndarray,
        app_w: np.ndarray,
        closing_axis_raw: np.ndarray,
        pitch_deg: float,
        azimuth_deg: float,
        obs: GraspObservationInput,
        *,
        grasp_mode: str,
        front_shift_m: float,
        lateral_shift_m: float,
        cid: int,
    ) -> GraspCandidateProposal | None:
        T_est = est.world_pose_matrix()
        R_est = T_est[:3, :3]
        est_half = 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64)
        backoff_m = 0.075

        # 1) 计算相对偏心抓取点 gc_w 的物体后伸量（朝向掌部 -app_w）与自适应 TCP 偏移
        back_dir = -app_w
        c_rel = T_est[:3, 3] - gc_w
        protrusion_back = (
            float(np.dot(c_rel, back_dir))
            + abs(float(np.dot(R_est[:, 0], back_dir))) * float(est_half[0])
            + abs(float(np.dot(R_est[:, 1], back_dir))) * float(est_half[1])
            + abs(float(np.dot(R_est[:, 2], back_dir))) * float(est_half[2])
        )
        palm_front_z = float(LINK6_COLLIDER_LOCAL_MAX[2])  # 0.10315 m
        req_tcp_z = palm_front_z + protrusion_back + self.cfg.target_palm_gap_m
        eff_tcp_z = float(np.clip(max(DEFAULT_TCP_OFFSET_Z_M, req_tcp_z), DEFAULT_TCP_OFFSET_Z_M, self.cfg.max_tcp_offset_z_m))
        eef_pos = gc_w - app_w * eff_tcp_z

        # 2) 闭合轴正交化与有限指长局部对称有效宽度检查
        proj_c = closing_axis_raw - float(np.dot(closing_axis_raw, app_w)) * app_w
        n_pc = float(np.linalg.norm(proj_c))
        if n_pc < 0.45:
            return None
        closing = proj_c / n_pc
        R_eef = build_grasp_rotation(app_w, closing)

        w_span, w_sym, w_full3d, has_contact = compute_local_effective_grasp_width(
            'cuboid', T_est[:3, 3], R_est, est.est_size_xyz, eef_pos, R_eef,
            pregrasp_backoff_m=backoff_m,
        )
        if not has_contact or w_sym <= 0.004 or w_sym > obs.gripper_max_safe_width_m:
            return None

        # 3) 显式检验有限指面接触长度、插入深度与双侧接触支持
        pad_info = check_cuboid_pad_contact_support(T_est, est.est_size_xyz, eef_pos, R_eef)
        if not pad_info['has_pad_contact'] or not pad_info['bilateral_ok']:
            return None
        if float(pad_info['contact_length_z_m']) < self.cfg.min_contact_length_z_m:
            return None

        # 4) 确定性掌部防碰撞校验（严禁放开 palm_min_gap_m！）
        palm_ok, allowed_flips, palm_gap_m = _deterministic_palm_check_for_pose(
            gc_w, app_w, closing, eff_tcp_z, est, obs.target_points_w,
            palm_min_gap_m=self.cfg.palm_min_gap_m,
        )
        if not palm_ok:
            return None

        # 5) 预开口、双指尖最低高度安全校验与抽出距离计算（严格区分对照 B vs 对照 C！）
        dyn_margin = self.cfg.pregrasp_margin_m + 0.5 * float(est.width_uncertainty_m)
        pre_open_m = compute_adaptive_pregrasp_opening(w_sym, margin_m=dyn_margin, max_opening_m=obs.gripper_max_opening_m)
        tip_center_z = float((eef_pos + app_w * FINGERTIP_Z_FROM_EEF_M)[2])
        lower_tip_z = tip_center_z - 0.5 * pre_open_m * abs(float(closing[2]))
        if lower_tip_z < obs.floor_z_m + 0.006:
            return None

        dx, dy, _ = est.est_size_xyz
        obj_half_x = 0.5 * (abs(math.cos(est.est_yaw_rad)) * float(dx) + abs(math.sin(est.est_yaw_rad)) * float(dy))
        est_max_x = float(est.est_center_w[0]) + obj_half_x
        if self.cfg.use_offcenter_extract_geom:
            # 对照 C：完整计入偏心抓取点后方的真实估计盒尾长度 (est_max_x - gc_w[0])
            rear_tail_x = max(obj_half_x * 0.5, est_max_x - float(gc_w[0]))
            extract_clear_x = float(obs.shelf_front_edge_x - rear_tail_x - self.cfg.extract_safety_margin_m)
        else:
            # 对照 B：故意保留旧版居中抽出距离公式，量化未联动更新抽出几何的后果
            extract_clear_x = float(obs.shelf_front_edge_x - obj_half_x - self.cfg.extract_safety_margin_m)

        ecc_xy_m = float(math.hypot(float(gc_w[0]) - float(est.est_center_w[0]), float(gc_w[1]) - float(est.est_center_w[1])))
        ceil_z = obs.floor_z_m + obs.shelf_clearance_m
        pre_eef_z = float(eef_pos[2] - app_w[2] * backoff_m)
        ceil_head = ceil_z - (pre_eef_z + 0.065)

        ref_c = np.array([-math.sin(math.radians(azimuth_deg)), math.cos(math.radians(azimuth_deg)), 0.0], dtype=np.float64)
        roll_deg = math.degrees(math.acos(float(np.clip(abs(float(np.dot(closing, ref_c))), 0.0, 1.0))))

        # 通用几何质量分：掌部净空 + 接触长度 + 双侧均衡 - 顶板碰撞罚 - 轻微偏心罚
        raw_score = (
            1.0
            + 8.0 * min(palm_gap_m, 0.025)
            + 6.0 * min(float(pad_info['contact_length_z_m']), 0.044)
            + 0.30 * float(pad_info['bilateral_balance'])
            - self.cfg.eccentric_score_penalty_per_cm * (ecc_xy_m * 100.0)
            - (2.5 + 20.0 * abs(ceil_head) if ceil_head < 0.0 else (10.0 * (0.04 - ceil_head) if ceil_head < 0.04 else 0.0))
        )

        return GraspCandidateProposal(
            candidate_id=f'off_{cid:04d}',
            source_method=self.name,
            grasp_center=(float(gc_w[0]), float(gc_w[1]), float(gc_w[2])),
            approach_dir=(float(app_w[0]), float(app_w[1]), float(app_w[2])),
            closing_dir=(float(closing[0]), float(closing[1]), float(closing[2])),
            predicted_width_m=float(w_sym),
            frame_id='world',
            units='m',
            raw_quality_score=round(raw_score, 4),
            gripper_convention='xarm_parallel_internal',
            pregrasp_opening_m=float(pre_open_m),
            tcp_offset_z_m=float(eff_tcp_z),
            extract_clear_x_m=float(extract_clear_x),
            metadata=dict(
                grasp_mode=grasp_mode,
                pitch_deg=round(pitch_deg, 1),
                azimuth_deg=round(azimuth_deg, 1),
                roll_deg=round(roll_deg, 2),
                grasp_z_m=round(float(gc_w[2]), 4),
                front_shift_mm=round(front_shift_m * 1000.0, 2),
                lateral_shift_mm=round(lateral_shift_m * 1000.0, 2),
                eccentric_offset_xy_mm=round(ecc_xy_m * 1000.0, 2),
                protrusion_back_mm=round(protrusion_back * 1000.0, 2),
                contact_length_z_mm=round(float(pad_info['contact_length_z_m']) * 1000.0, 2),
                bilateral_balance=round(float(pad_info['bilateral_balance']), 3),
                palm_gap_mm=round(palm_gap_m * 1000.0, 2),
                ceiling_headroom_m=round(ceil_head, 4),
                est_local_span_width_m=round(float(w_span), 4),
                est_local_sym_width_m=round(float(w_sym), 4),
                est_full_3d_proj_width_m=round(float(w_full3d), 4),
                use_offcenter_extract_geom=bool(self.cfg.use_offcenter_extract_geom),
                allowed_flips=allowed_flips,
            ),
        )

    def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
        est = obs.est_geometry
        if est is None or not est.valid or est.est_center_w is None or est.est_size_xyz is None:
            return []

        # 圆柱体直接委托给标准居中生成器（第一阶段聚焦长方体/近似长方体）
        if est.est_shape == 'cylinder':
            base_gen = CenteredAnalyticalGraspGenerator(palm_min_gap_m=self.cfg.palm_min_gap_m)
            props = base_gen.generate(obs)
            return [
                GraspCandidateProposal(
                    candidate_id=p.candidate_id,
                    source_method=self.name,
                    grasp_center=p.grasp_center,
                    approach_dir=p.approach_dir,
                    closing_dir=p.closing_dir,
                    predicted_width_m=p.predicted_width_m,
                    frame_id=p.frame_id,
                    units=p.units,
                    raw_quality_score=p.raw_quality_score,
                    gripper_convention=p.gripper_convention,
                    pregrasp_opening_m=p.pregrasp_opening_m,
                    tcp_offset_z_m=p.tcp_offset_z_m,
                    extract_clear_x_m=p.extract_clear_x_m,
                    metadata=p.metadata,
                )
                for p in props
            ]

        T_est = est.world_pose_matrix()
        R_est = T_est[:3, :3]
        u_ax = R_est[:, 0].copy()  # 局部 X 主轴（长度 dx）
        v_ax = R_est[:, 1].copy()  # 局部 Y 主轴（长度 dy）
        dx, dy, dz = float(est.est_size_xyz[0]), float(est.est_size_xyz[1]), float(est.est_size_xyz[2])
        cx, cy, _ = est.est_center_w
        z_levels = _cuboid_z_levels(est, obs.floor_z_m)

        # 确定局部两个水平主轴各自对应的法向（闭合轴）与长度
        axes_pairs = [
            # (closing_axis, along_axis, pinch_dim, along_dim)
            (v_ax, u_ax, dy, dx),
            (u_ax, v_ax, dx, dy),
        ]
        # 优先仅针对厚度 <= max_safe_width + 5 mm 裕度的可夹持轴对生成候选
        viable_pairs = [ap for ap in axes_pairs if ap[2] <= obs.gripper_max_safe_width_m + 0.008]
        if not viable_pairs:
            viable_pairs = axes_pairs

        side_pitches = (45.0, 55.0, 65.0, 75.0, 82.5, 90.0) if obs.retract_mode == 'shelf_extract' else (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
        # 通用几何方位角：沿每个可夹持主轴（pinch_dim <= 80 mm）对应的正交进给轴方向生成货架前向锥 [-60°, +60°] 内的方位角，
        # 避免横置薄盒（|yaw| ∈ (55°, 80°]）因进给主轴刚超 55° 而被完全丢弃、只剩不可夹持宽轴。
        az_set = set(_default_azimuths_for_est(est))
        for _cls_ax, _along_ax, _pinch_dim, _along_dim in viable_pairs:
            if _pinch_dim > obs.gripper_max_safe_width_m:
                continue
            into = _along_ax if float(_along_ax[0]) >= 0.0 else -_along_ax
            al_az = math.degrees(math.atan2(float(into[1]), float(into[0])))
            clamped_az = float(np.clip(al_az, -60.0, 60.0))
            for da in (-15.0, 0.0, 15.0):
                az_set.add(round(float(np.clip(clamped_az + da, -60.0, 60.0)), 1))
        azimuths = tuple(sorted(az_set))

        proposals: list[GraspCandidateProposal] = []
        cid = 0

        # ---- 1) 标准侧入/斜入：保留居中 (offset=0) + 沿物体局部长轴向接近前侧偏移（前偏捏持）----
        for p_deg in side_pitches:
            pr = math.radians(p_deg)
            sp, cp = math.sin(pr), math.cos(pr)
            az_list = (0.0,) if p_deg == 0.0 else azimuths
            for a_deg in az_list:
                az = math.radians(a_deg)
                app = np.array([sp * math.cos(az), sp * math.sin(az), -cp], dtype=np.float64)
                app /= np.linalg.norm(app)
                back_dir = -app

                for gz in z_levels:
                    gc_center = np.array([float(cx), float(cy), float(gz)], dtype=np.float64)
                    for cls_ax, along_ax, pinch_dim, along_dim in viable_pairs:
                        # 允许斜入角度下的窄面投影（n_pc >= 0.55，实际宽度由有限指长局部扫掠严格把关）
                        if float(np.linalg.norm(cls_ax - float(np.dot(cls_ax, app)) * app)) < 0.55:
                            continue

                        # (1a) 保留原始居中抓法 (shift = 0)
                        cid += 1
                        p0 = self._build_cuboid_candidate(
                            est, gc_center, app, cls_ax, p_deg, a_deg, obs,
                            grasp_mode='centered', front_shift_m=0.0, lateral_shift_m=0.0, cid=cid,
                        )
                        if p0 is not None:
                            proposals.append(p0)

                        # (1b) 通用前偏捏持：沿指向接近前方的局部轴 (+along_front) 偏移，使掌部留空 >= 5 mm
                        if self.cfg.enable_front_offset:
                            dot_al = float(np.dot(along_ax, back_dir))
                            if abs(dot_al) >= 0.45:
                                along_front = along_ax if dot_al > 0.0 else -along_ax
                                cos_align = abs(dot_al)
                                half_along = 0.5 * along_dim
                                # 居中时从 gc_center 到物体背向(掌部侧)的投影伸出量
                                est_half = 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64)
                                c_rel = T_est[:3, 3] - gc_center
                                prot0 = (
                                    float(np.dot(c_rel, back_dir))
                                    + abs(float(np.dot(R_est[:, 0], back_dir))) * float(est_half[0])
                                    + abs(float(np.dot(R_est[:, 1], back_dir))) * float(est_half[1])
                                    + abs(float(np.dot(R_est[:, 2], back_dir))) * float(est_half[2])
                                )
                                max_safe_prot = self.cfg.max_tcp_offset_z_m - float(LINK6_COLLIDER_LOCAL_MAX[2]) - self.cfg.target_palm_gap_m  # 46.85 mm
                                max_shift = max(0.0, half_along - self.cfg.min_insertion_depth_m)
                                if max_shift >= 0.008 and (prot0 > max_safe_prot - 0.006 or along_dim >= 0.085):
                                    # 采样 2 档合理插入深度：刚好清掌（prot=42mm）与更靠前稳定捏持（prot=34mm）
                                    shift_targets = []
                                    for tgt_prot in (0.042, 0.034):
                                        s_req = (prot0 - tgt_prot) / cos_align
                                        s_clamped = float(np.clip(s_req, 0.008, max_shift))
                                        if all(abs(s_clamped - prev) >= 0.007 for prev in shift_targets):
                                            shift_targets.append(s_clamped)
                                    for s_front in shift_targets:
                                        gc_shift = gc_center + along_front * s_front
                                        cid += 1
                                        ps = self._build_cuboid_candidate(
                                            est, gc_shift, app, cls_ax, p_deg, a_deg, obs,
                                            grasp_mode='front_offset', front_shift_m=s_front, lateral_shift_m=0.0, cid=cid,
                                        )
                                        if ps is not None:
                                            proposals.append(ps)

        # ---- 2) 面向横置薄长方体（长轴近似沿 Y、窄面近似沿 X）的通用斜顶前入采样 + 适度横向偏移 ----
        if self.cfg.enable_broadside_top_oblique:
            top_z = obs.floor_z_m + dz
            # 斜顶抓取点靠上端，确保指尖不撞底板且腕部在 35 cm 顶板之下
            gz_top = float(np.clip(top_z - 0.022, obs.floor_z_m + 0.042, top_z - 0.012))
            for cls_ax, along_ax, pinch_dim, along_dim in viable_pairs:
                if pinch_dim > obs.gripper_max_safe_width_m:
                    continue
                # 仅当窄夹持轴明显朝向货架前后（|cls_ax_x| >= 0.50，即传统纯水平侧抓会撞窄轴共线）时启用斜顶前入
                if abs(float(cls_ax[0])) < 0.50:
                    continue
                # 朝向窄面法向的前入方位角（限制在货架开口 [-45, +45]°）
                face_az = math.degrees(math.atan2(float(cls_ax[1]), float(cls_ax[0])))
                if face_az > 90.0:
                    face_az -= 180.0
                elif face_az < -90.0:
                    face_az += 180.0
                az_cands = sorted({round(float(np.clip(face_az + da, -45.0, 45.0)), 1) for da in (-12.0, 0.0, 12.0)})
                lat_shifts = [0.0]
                if self.cfg.enable_lateral_offset and along_dim >= 0.085:
                    s_lat = min(0.028, 0.25 * along_dim)
                    lat_shifts.extend([-s_lat, +s_lat])

                for p_deg in (25.0, 35.0, 45.0):
                    pr = math.radians(p_deg)
                    sp, cp = math.sin(pr), math.cos(pr)
                    for a_deg in az_cands:
                        az = math.radians(a_deg)
                        app = np.array([sp * math.cos(az), sp * math.sin(az), -cp], dtype=np.float64)
                        app /= np.linalg.norm(app)
                        for s_lat in lat_shifts:
                            gc_lat = np.array([float(cx), float(cy), gz_top], dtype=np.float64) + along_ax * s_lat
                            cid += 1
                            pt = self._build_cuboid_candidate(
                                est, gc_lat, app, cls_ax, p_deg, a_deg, obs,
                                grasp_mode=('broadside_top_oblique' if abs(s_lat) < 1e-6 else 'broadside_top_lateral'),
                                front_shift_m=0.0, lateral_shift_m=s_lat, cid=cid,
                            )
                            if pt is not None:
                                proposals.append(pt)

        # 去重（按位置 10 mm + 角度 6°/8°）并按原始质量分降序
        proposals.sort(key=lambda p: -(p.raw_quality_score or 0.0))
        dedup: list[GraspCandidateProposal] = []
        for p in proposals:
            gc = np.asarray(p.grasp_center, dtype=np.float64)
            md = p.metadata
            if all(
                float(np.linalg.norm(gc - np.asarray(q.grasp_center, dtype=np.float64))) > 0.010
                or abs(float(md.get('pitch_deg', 0)) - float(q.metadata.get('pitch_deg', 0))) > 6.0
                or abs(float(md.get('azimuth_deg', 0)) - float(q.metadata.get('azimuth_deg', 0))) > 7.5
                for q in dedup
            ):
                dedup.append(p)
        return dedup


def make_grasp_generator(method_name: str, **kwargs: Any):
    """按名称构造可插拔传统解析几何抓取生成器（后续可直接扩展注册外部学习网络适配器）。"""
    if method_name == 'centered_analytical':
        return CenteredAnalyticalGraspGenerator(**kwargs)
    if method_name == 'offcenter_pos_only':
        cfg = OffCenterGraspConfig(use_offcenter_extract_geom=False, **kwargs)
        return OffCenterAnalyticalGraspGenerator(cfg=cfg, name='offcenter_pos_only')
    if method_name == 'offcenter_analytical':
        cfg = OffCenterGraspConfig(use_offcenter_extract_geom=True, **kwargs)
        return OffCenterAnalyticalGraspGenerator(cfg=cfg, name='offcenter_analytical')
    raise ValueError(f'Unknown grasp generator: {method_name!r}')
