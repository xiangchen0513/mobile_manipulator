"""单帧观测到连续 6-DoF 抓取候选构造与规划管线（拆自原 perception/observed_grasp_candidates.py）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import numpy as np

from mobile_manipulator.contracts.grasp_types import GraspPose6D, TrajectoryPlan
from mobile_manipulator.contracts.gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGER_PAD_BACK_Z_M,
    FINGER_PAD_HALF_WIDTH_X_M,
    FINGERTIP_Z_FROM_EEF_M,
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    LINK6_COLLIDER_LOCAL_MAX,
    LINK6_COLLIDER_LOCAL_MIN,
    MAX_SAFE_GRASP_WIDTH_M,
    PARALLEL_FINGER_MAX_GAP_M,
    compute_adaptive_pregrasp_opening,
)
from mobile_manipulator.contracts.math_utils import build_grasp_rotation
from mobile_manipulator.contracts.online_geometry import (
    EstimatedObjectSpec,
    SingleViewGeometryEstimate,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.geometry_fit import (
    _PALM_SAMPLE_GRID_LOCAL,
    _clean_workspace_points,
    _clip_polygon_halfspace,
    _palm_clearance_and_visibility,
    classify_points_single_frame_visibility,
    cluster_observed_obstacles,
    compute_local_effective_grasp_width,
    extract_m2b1_instance_masks,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import target_class_to_shape_family
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
    build_observed_box_shape,
)


@dataclass
class EvaluatedCandidate:
    """单个经过在线特征提取与（可选）规划评估的 6-DoF 候选抓取。"""
    candidate_id: str
    grasp: GraspPose6D
    pitch_deg: float
    azimuth_deg: float
    roll_deg: float
    features: dict
    l1_ok: bool
    l1_reason: str
    plan: TrajectoryPlan | None = None
    fast_score: float = -1e9
    pre_plan_rank: int = -1
    online_score: float = -1e9
    rank: int = -1
    pre_plan_features: dict = field(default_factory=dict)
    in_online_plan_budget: bool = True


@dataclass
class ObservedCandidatePipelineResult:
    """单帧观测到在线 6-DoF 抓取候选排序的完整输出。"""
    estimate: SingleViewGeometryEstimate
    observed_obstacle_shapes: list[dict]
    observed_target_points: np.ndarray
    observed_obstacle_points: np.ndarray
    candidates: list[EvaluatedCandidate]
    selected: EvaluatedCandidate | None
    timings_ms: dict[str, float]
    num_coarse_generated: int = 0
    num_palm_rejected: int = 0
    num_planned: int = 0
    num_planning_feasible: int = 0
    num_l2_ik_rejected: int = 0
    num_l3_collision_rejected: int = 0
    num_l4_collision_rejected: int = 0
    unbudgeted_planned_candidates: list[EvaluatedCandidate] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. 实例掩膜提取（M2B-1 理想实例掩膜接口，隔离真值位姿/尺寸）
# ---------------------------------------------------------------------------



def _make_grasp_from_angles(
    est: SingleViewGeometryEstimate,
    pitch_deg: float,
    azimuth_deg: float,
    grasp_z_m: float,
    *,
    retract_mode: str = 'vertical',
    shelf_front_edge_x: float = 0.90,
    table_height_m: float = 0.50,
    pregrasp_margin_m: float = 0.022,
    tcp_offset_z_m: float = DEFAULT_TCP_OFFSET_Z_M,
) -> tuple[GraspPose6D, float, dict[str, float]] | None:
    """根据估计物体几何和连续角度 (pitch, azimuth, gz) 构造 GraspPose6D（统一有限指长局部有效夹持宽度 + 自适应预开口）。"""
    cx, cy, _ = est.est_center_w
    dx, dy, dz = est.est_size_xyz
    pr = math.radians(pitch_deg)
    az = math.radians(azimuth_deg)
    sp, cp = math.sin(pr), math.cos(pr)
    ca, sa = math.cos(az), math.sin(az)

    # 接近方向：pitch=0° -> (0,0,-1)；pitch=90° -> (cos(az), sin(az), 0)
    app = np.array([sp * ca, sp * sa, -cp], dtype=np.float64)
    backoff_m = 0.075

    # 先计算自适应防掌部推挤 TCP 深度（仅依赖 app、gc 与估计 OBB，不依赖闭合轴）：
    # 平行夹爪指尖在 z=0.162m、掌部 link6 止于 z=0.10315m；
    # 目标留出 5 mm 掌部间隙，受限于最大 TCP 偏移 155 mm（保证指尖探过抓取中心 >=7 mm）；
    # 最终候选硬筛选阈值为 palm_min_gap_m=1.0 mm。
    T_est = est.world_pose_matrix()
    R_est = T_est[:3, :3]
    est_half = 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64)
    gc_arr = np.array([float(cx), float(cy), float(grasp_z_m)], dtype=np.float64)
    back_dir = -app
    c_rel = T_est[:3, 3] - gc_arr
    protrusion_back = (
        float(np.dot(c_rel, back_dir))
        + abs(float(np.dot(R_est[:, 0], back_dir))) * float(est_half[0])
        + abs(float(np.dot(R_est[:, 1], back_dir))) * float(est_half[1])
        + abs(float(np.dot(R_est[:, 2], back_dir))) * float(est_half[2])
    )
    palm_front_z = float(LINK6_COLLIDER_LOCAL_MAX[2])  # 0.10315 m
    req_tcp_z = palm_front_z + protrusion_back + 0.005  # 目标间隙 5 mm（受 155 mm 上限截断）
    eff_tcp_z = float(np.clip(max(float(tcp_offset_z_m), req_tcp_z), float(tcp_offset_z_m), 0.155))
    eef_pos = gc_arr - app * eff_tcp_z

    if est.est_shape == 'cylinder':
        # 圆柱几何约束：闭合轴沿水平切向 (-sin(az), cos(az), 0)，天然与接近轴和圆柱竖直轴正交
        closing = np.array([-sa, ca, 0.0], dtype=np.float64)
        R_eef = build_grasp_rotation(app, closing)
        w_span, w_sym, w_full3d, has_contact = compute_local_effective_grasp_width(
            'cylinder', T_est[:3, 3], R_est, est.est_size_xyz, eef_pos, R_eef,
            pregrasp_backoff_m=backoff_m,
        )
        if not has_contact:
            return None
        pinch_width = float(w_sym)
        roll_deg = 0.0
        obj_half_x = 0.5 * float(dx)
    else:
        # 长方体几何约束：沿两个水平主轴投影闭合轴，使用统一有限指长局部扫掠宽度择优（完整包含竖直倾角贡献，避免全 3D 过度保守）
        u_ax = R_est[:, 0]
        v_ax = R_est[:, 1]
        best_c = None
        for axis_vec in (v_ax, u_ax):
            proj_c = axis_vec - float(np.dot(axis_vec, app)) * app
            n_pc = float(np.linalg.norm(proj_c))
            if n_pc < 0.80:
                continue  # 接近方向与该夹持轴几乎共线，无法沿该面夹持
            proj_c /= n_pc
            R_eef = build_grasp_rotation(app, proj_c)
            w_span, w_sym, w_full3d, has_contact = compute_local_effective_grasp_width(
                'cuboid', T_est[:3, 3], R_est, est.est_size_xyz, eef_pos, R_eef,
                pregrasp_backoff_m=backoff_m,
            )
            if not has_contact:
                continue
            if best_c is None or w_sym < best_c[0]:
                best_c = (w_sym, w_span, w_full3d, proj_c)
        if best_c is None:
            return None
        pinch_width, w_span, w_full3d, closing = best_c
        # 计算绕接近轴相对默认水平闭合轴的 Roll 角（供特征记录）
        ref_c = np.array([-sa, ca, 0.0], dtype=np.float64)
        roll_deg = math.degrees(math.acos(float(np.clip(abs(np.dot(closing, ref_c)), 0.0, 1.0))))
        obj_half_x = 0.5 * (abs(math.cos(est.est_yaw_rad)) * dx + abs(math.sin(est.est_yaw_rad)) * dy)

    # 自适应预开口：基于统一有限指长局部对称宽度 pinch_width 与宽度不确定度设定
    dyn_margin = pregrasp_margin_m + 0.5 * float(est.width_uncertainty_m)
    pre_open_m = compute_adaptive_pregrasp_opening(pinch_width, margin_m=dyn_margin, max_opening_m=PARALLEL_FINGER_MAX_GAP_M)

    # 货架抽出目标：保证估计物体后缘留足 >= 4.5 cm 抽出裕度（抗重力追踪下垂与轻度偏置）
    extract_clear_x = float(shelf_front_edge_x - obj_half_x - 0.045)

    grasp = GraspPose6D(
        grasp_center_w=(float(cx), float(cy), float(grasp_z_m)),
        approach_dir_w=(float(app[0]), float(app[1]), float(app[2])),
        closing_axis_w=(float(closing[0]), float(closing[1]), float(closing[2])),
        grasp_width_m=float(pinch_width),
        label=f'{est.est_shape}_p{pitch_deg:.1f}_a{azimuth_deg:+.1f}',
        pregrasp_opening_m=float(pre_open_m),
        pregrasp_backoff_m=backoff_m,
        lift_height_m=0.13,
        tcp_offset_z_m=eff_tcp_z,
        retract_mode=retract_mode,
        micro_lift_m=0.04,
        shelf_front_edge_x=float(shelf_front_edge_x),
        extract_clear_x_m=extract_clear_x,
        extract_step_m=0.03,
        post_extract_lift_m=0.12,
    )
    width_meta = dict(
        est_local_span_width_m=round(float(w_span), 4),
        est_local_sym_width_m=round(float(pinch_width), 4),
        est_full_3d_proj_width_m=round(float(w_full3d), 4),
        tcp_offset_z_m=round(float(eff_tcp_z), 5),
    )
    return grasp, float(roll_deg), width_meta


def generate_and_plan_observed_candidates(
    frame,
    target_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    *,
    base_pose: tuple[float, float, float],
    q_plan_start: np.ndarray,
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    static_fixture_shapes: list[dict],
    table_height_m: float = 0.50,
    retract_mode: str = 'vertical',
    shelf_front_edge_x: float = 0.90,
    shape_family_hint: str | None = None,
    target_class: str | None = None,
    target_found: bool = True,
    seg_target_confidence: float | None = None,
    k_plan_budget: int = 16,
    palm_min_gap_m: float = 0.001,
) -> ObservedCandidatePipelineResult:
    """M2B 端到端纯在线感知 -> 几何拟合 -> 连续自适应 6-DoF 候选生成 -> 零真值规划管线。"""
    t0 = time.perf_counter()

    # 若未显式传入 shape_family_hint，则仅根据任务目标类别映射几何家族先验（绝不读取场景真值）
    if shape_family_hint is None and target_class is not None:
        shape_family_hint = target_class_to_shape_family(target_class)

    # 1) 反投影目标与障碍物局部点云
    t_bp0 = time.perf_counter()
    valid_d = frame.valid_depth & (frame.depth_m < 2.2)
    t_pts_opt = backproject(frame.depth_m, frame.K, target_mask & valid_d) if target_found else np.empty((0, 3))
    o_pts_opt = backproject(frame.depth_m, frame.K, obstacle_mask & valid_d)
    t_pts_w = transform_points(t_pts_opt, frame.T_world_optical) if len(t_pts_opt) else np.empty((0, 3))
    o_pts_w = transform_points(o_pts_opt, frame.T_world_optical) if len(o_pts_opt) else np.empty((0, 3))
    t_bp_ms = (time.perf_counter() - t_bp0) * 1000.0

    # 1b) 若前端分割明确报告目标未检出，立即安全退出（仍保留障碍物聚类信息，严禁强行拟合或规划）
    if not target_found:
        t_obs0 = time.perf_counter()
        obs_shapes = cluster_observed_obstacles(o_pts_w, table_height_m=table_height_m)
        t_obs_ms = (time.perf_counter() - t_obs0) * 1000.0
        est_nf = SingleViewGeometryEstimate(
            valid=False,
            failure_reason='target_not_found',
            est_shape=shape_family_hint or 'unknown',
            mask_pixels=int(np.asarray(target_mask, dtype=bool).sum()),
            valid_depth_pixels=0,
            valid_depth_ratio=0.0,
            valid_points=0,
            geometry_uncertain=True,
        )
        return ObservedCandidatePipelineResult(
            estimate=est_nf,
            observed_obstacle_shapes=obs_shapes,
            observed_target_points=np.empty((0, 3), dtype=np.float64),
            observed_obstacle_points=_clean_workspace_points(o_pts_w, table_height_m=table_height_m, z_min_offset_m=0.012),
            candidates=[],
            selected=None,
            timings_ms=dict(
                backproject_ms=round(t_bp_ms, 2),
                geometry_fit_ms=0.0,
                obstacle_cluster_ms=round(t_obs_ms, 2),
                coarse_refine_vis_ms=0.0,
                online_planning_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
        )

    # 2) 单帧规则刚体几何拟合（含完整观测质量特征与显式失败判定）
    t_fit0 = time.perf_counter()
    cam_pos_w = np.asarray(frame.T_world_optical[:3, 3], dtype=np.float64)
    est = fit_single_view_geometry(
        t_pts_w, cam_pos_w,
        target_mask=target_mask,
        valid_depth_mask=valid_d,
        table_height_m=table_height_m,
        shape_family_hint=shape_family_hint,
    )
    t_fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    # 3) 观测障碍物聚类重建 + 零真值泄漏校验器构造
    t_obs0 = time.perf_counter()
    obs_shapes = cluster_observed_obstacles(o_pts_w, table_height_m=table_height_m)
    online_validator = UsdCollisionValidator.from_observed_scene(static_fixture_shapes, obs_shapes)
    t_obs_ms = (time.perf_counter() - t_obs0) * 1000.0

    if not est.valid or est.est_center_w is None or est.est_size_xyz is None:
        return ObservedCandidatePipelineResult(
            estimate=est,
            observed_obstacle_shapes=obs_shapes,
            observed_target_points=_clean_workspace_points(t_pts_w, table_height_m=table_height_m),
            observed_obstacle_points=_clean_workspace_points(o_pts_w, table_height_m=table_height_m, z_min_offset_m=0.012),
            candidates=[],
            selected=None,
            timings_ms=dict(
                backproject_ms=round(t_bp_ms, 2),
                geometry_fit_ms=round(t_fit_ms, 2),
                obstacle_cluster_ms=round(t_obs_ms, 2),
                coarse_refine_vis_ms=0.0,
                online_planning_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ),
        )

    cleaned_t_pts = _clean_workspace_points(t_pts_w, table_height_m=table_height_m)
    cleaned_o_pts = _clean_workspace_points(o_pts_w, table_height_m=table_height_m, z_min_offset_m=0.012)

    # 4) 连续 6-DoF 粗采样 + 掌部防推挤/三态可见性 + 局部连续细化
    t_cand0 = time.perf_counter()
    est_h = float(est.est_size_xyz[2])
    top_z = table_height_m + est_h
    # 自适应抓取高度：偏上（利于顶/斜抓避掌部推挤）、中上（稳重心），对高物体（如带瓶肩水瓶/高盒）追加瓶身中下位
    z_upper = float(np.clip(top_z - 0.028, table_height_m + 0.048, top_z - 0.014))
    z_mid = float(np.clip(table_height_m + 0.58 * est_h, table_height_m + 0.048, top_z - 0.016))
    z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
    if est_h >= 0.130:
        z_body = float(np.clip(table_height_m + 0.40 * est_h, table_height_m + 0.048, z_mid - 0.012))
        if all(abs(z_body - zl) >= 0.012 for zl in z_levels):
            z_levels.append(z_body)

    coarse_pitches = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
    if est.est_shape == 'cylinder':
        coarse_azimuths = (-40.0, -20.0, 0.0, 20.0, 40.0)
    else:
        # 围绕长方体估计法向生成候选接近方位（限制在机器人前方 [-55°, +55°] 可接近半空间）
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
                aa = float(np.clip(a + da, -55.0, 55.0))
                az_set.add(round(aa, 1))
        coarse_azimuths = tuple(sorted(az_set))

    bx_arr = np.array([[float(base_pose[0])]], dtype=np.float64)
    by_arr = np.array([[float(base_pose[1])]], dtype=np.float64)
    byaw = float(base_pose[2])

    def _evaluate_raw(pitch_deg: float, az_deg: float, gz_m: float):
        built = _make_grasp_from_angles(
            est, pitch_deg, az_deg, gz_m,
            retract_mode=retract_mode,
            shelf_front_edge_x=shelf_front_edge_x,
            table_height_m=table_height_m,
        )
        if built is None:
            return None
        grasp, roll_deg, width_meta = built
        l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
        if not l1_ok:
            return dict(
                grasp=grasp, pitch_deg=pitch_deg, azimuth_deg=az_deg, roll_deg=roll_deg,
                l1_ok=False, l1_reason=l1_reason, palm_ok=False, fast_score=-1e6, feats={},
            )
        rm_score = float(rm4d.query_base_scores(
            np.asarray(grasp.grasp_center_w),
            np.asarray(grasp.approach_dir_w),
            bx_arr, by_arr,
            base_yaw=byaw,
            mode='comfort',
        )[0, 0])
        # 同时检查 flip_180=False 与 flip_180=True 两个腕部翻转分支（因 D435 支架沿 +X_eef 非对称突出），
        # 仅放行通过确定性掌部防推挤筛查的翻转分支进入后续 IK/碰撞规划；规划完成后再按最终 plan.flipped_180 重算特征。
        pv_by_flip = {
            fl: _palm_clearance_and_visibility(
                grasp, est, cleaned_t_pts, frame.depth_m, frame.K, frame.T_world_optical,
                target_mask, obstacle_mask, flip_180=fl,
            )
            for fl in (False, True)
        }
        palm_ok_by_flip = {
            fl: (pv_by_flip[fl]['palm_vs_est_target_gap_m'] >= palm_min_gap_m)
            and (pv_by_flip[fl]['palm_obs_target_hits'] <= 2)
            for fl in (False, True)
        }
        allowed_flips = tuple(fl for fl in (False, True) if palm_ok_by_flip[fl])
        palm_ok = len(allowed_flips) > 0
        # 预筛打分选取可行分支中掌部净空更优者（无可行分支时取 flip=False）
        if allowed_flips:
            best_pre_flip = max(allowed_flips, key=lambda fl: pv_by_flip[fl]['palm_vs_est_target_gap_m'])
        else:
            best_pre_flip = False
        pv = pv_by_flip[best_pre_flip]
        feats = dict(
            pitch_deg=round(pitch_deg, 2),
            azimuth_deg=round(az_deg, 2),
            roll_deg=round(roll_deg, 2),
            grasp_z_m=round(gz_m, 4),
            est_grasp_width_m=round(grasp.grasp_width_m, 4),
            pregrasp_opening_m=round(grasp.resolved_pregrasp_opening_m(), 4),
            **width_meta,
            rm4d_score=round(rm_score, 4),
            palm_clear_deterministic=bool(palm_ok),
            **pv,
            # 融合单帧观测质量特征（为 Ch.3 MLP 数据集统一准备）
            obs_valid_points=est.valid_points,
            obs_visible_face_count=est.visible_face_count,
            obs_arc_span_deg=est.arc_span_deg,
            obs_fit_residual_mm=est.fit_residual_mm,
            obs_inlier_ratio=est.inlier_ratio,
            obs_bottom_visible_ratio=est.bottom_visible_ratio,
            obs_geometry_uncertain=bool(est.geometry_uncertain),
            obs_center_uncertainty_m=est.center_uncertainty_m,
            obs_width_uncertainty_m=est.width_uncertainty_m,
        )
        if seg_target_confidence is not None:
            feats['seg_target_confidence'] = round(float(seg_target_confidence), 4)
        # 快速先验排序（仅用于从粗采样挑出局部细化与 K_plan 规划候选）
        fast_score = (
            2.2 * rm_score
            + 1.0 * pv['corridor_known_free_ratio']
            + 0.6 * pv['palm_known_free_ratio']
            + 0.7 * pv['contact_bilateral_vis']
            - 1.2 * pv['corridor_known_occupied_obs_ratio']
            - 1.0 * pv['palm_known_occupied_obs_ratio']
            - 0.35 * pv['corridor_unknown_ratio']
            - 0.25 * pv['palm_unknown_ratio']
            + 12.0 * min(pv['palm_vs_est_target_gap_m'], 0.025)
            - (0.0 if palm_ok else 3.0)
        )
        return dict(
            grasp=grasp, pitch_deg=pitch_deg, azimuth_deg=az_deg, roll_deg=roll_deg,
            l1_ok=True, l1_reason='ok', palm_ok=palm_ok, allowed_flips=allowed_flips,
            pv_by_flip=pv_by_flip, palm_ok_by_flip=palm_ok_by_flip,
            fast_score=fast_score, feats=feats,
        )

    coarse_items = []
    n_palm_rej = 0
    for p_deg in coarse_pitches:
        az_list = (0.0,) if p_deg == 0.0 else coarse_azimuths
        for a_deg in az_list:
            for gz in z_levels:
                item = _evaluate_raw(p_deg, a_deg, gz)
                if item is None:
                    continue
                if item['l1_ok']:
                    if not item['palm_ok']:
                        n_palm_rej += 1
                    coarse_items.append(item)

    # 选择多样性粗种子做局部连续细化（非均匀连续倾角/方位角，避免锁死 0/45/90 离散格）
    viable_coarse = [x for x in coarse_items if x['palm_ok'] and x['feats']['rm4d_score'] > 0.05]
    viable_coarse.sort(key=lambda x: -x['fast_score'])
    seeds_for_refine = []
    for item in viable_coarse:
        if all(
            abs(item['pitch_deg'] - s['pitch_deg']) > 12.0 or abs(item['azimuth_deg'] - s['azimuth_deg']) > 14.0
            for s in seeds_for_refine
        ):
            seeds_for_refine.append(item)
        if len(seeds_for_refine) >= 6:
            break

    refined_items = list(viable_coarse)
    for sd in seeds_for_refine:
        for dp in (-7.5, 7.5):
            np_deg = float(np.clip(sd['pitch_deg'] + dp, 0.0, 90.0))
            for da in (-8.0, 0.0, 8.0):
                if np_deg == 0.0 and da != 0.0:
                    continue
                na_deg = float(np.clip(sd['azimuth_deg'] + da, -55.0, 55.0))
                it = _evaluate_raw(np_deg, na_deg, sd['grasp'].grasp_center_w[2])
                if it is not None and it['l1_ok'] and it['palm_ok'] and it['feats']['rm4d_score'] > 0.05:
                    refined_items.append(it)

    # 多样性去重并按固定计算预算 k_plan_budget 挑出进入完整在线规划的候选集合
    refined_items.sort(key=lambda x: -x['fast_score'])
    to_plan = []
    for item in refined_items:
        if all(
            abs(item['pitch_deg'] - p['pitch_deg']) > 6.0
            or abs(item['azimuth_deg'] - p['azimuth_deg']) > 7.5
            or abs(item['grasp'].grasp_center_w[2] - p['grasp'].grasp_center_w[2]) > 0.012
            for p in to_plan
        ):
            to_plan.append(item)
        if len(to_plan) >= k_plan_budget:
            break
    t_cand_ms = (time.perf_counter() - t_cand0) * 1000.0

    # 5) 严格零真值在线规划（仅用静态固定结构 + 观测障碍物 AABB + 估计目标 HeldObjectSpec）
    t_plan0 = time.perf_counter()
    est_spec = est.to_estimated_spec('estimated_target')
    est_world_T = est.world_pose_matrix()
    evaluated: list[EvaluatedCandidate] = []
    for idx, item in enumerate(to_plan):
        grasp = item['grasp']
        plan = planner.plan(
            q_plan_start, grasp, base_pose,
            validator=online_validator,
            scene_body_poses={},
            target_prim_prefix='',
            target_object_spec=est_spec,
            target_world_pose=est_world_T,
            early_exit=True,
            allowed_flips=item['allowed_flips'],
        )
        feats = dict(item['feats'])
        # 按实际规划选中的翻转分支更新掌部净空与三态可见性特征，确保特征与最终评分严格匹配真实腕部姿态
        if plan.q_grasp is not None:
            actual_flip = bool(plan.flipped_180)
            pv_final = item['pv_by_flip'][actual_flip]
            feats.update(pv_final)
            feats['palm_clear_deterministic'] = bool(item['palm_ok_by_flip'][actual_flip])
        feats['fast_score'] = round(float(item['fast_score']), 4)
        feats['pre_plan_rank'] = int(idx + 1)
        feats['ik_feasible'] = bool(plan.q_grasp is not None)
        feats['flipped_180'] = bool(plan.flipped_180) if plan.q_grasp is not None else None
        feats['min_joint_margin_deg'] = round(float(plan.min_joint_margin_deg), 2) if plan.q_grasp is not None else 0.0
        feats['sigma_min_6d'] = round(float(plan.sigma_min_6d), 4) if plan.q_grasp is not None else 0.0
        pre_clr = float(plan.pregrasp_validation.min_external_clearance_m) if plan.pregrasp_validation is not None else -1.0
        app_clr = float(plan.approach_validation.min_external_clearance_m) if plan.approach_validation is not None else -1.0
        feats['online_pregrasp_clearance_m'] = round(pre_clr, 4) if plan.pregrasp_validation is not None else None
        feats['online_approach_clearance_m'] = round(app_clr, 4) if plan.approach_validation is not None else None

        if plan.valid:
            min_clr = min(pre_clr, app_clr)
            online_score = (
                0.04 * float(plan.min_joint_margin_deg)
                + 25.0 * min(min_clr, 0.040)
                + 12.0 * min(feats['palm_vs_est_target_gap_m'], 0.025)
                + 1.0 * feats['corridor_known_free_ratio']
                + 0.7 * feats['contact_bilateral_vis']
                - 0.45 * feats['corridor_unknown_ratio']
                - 0.30 * feats['palm_unknown_ratio']
                - 1.5 * feats['corridor_known_occupied_obs_ratio']
            )
        else:
            online_score = -100.0 + float(item['fast_score'])

        evaluated.append(EvaluatedCandidate(
            candidate_id=f'cand_{idx:02d}',
            grasp=grasp,
            pitch_deg=float(item['pitch_deg']),
            azimuth_deg=float(item['azimuth_deg']),
            roll_deg=float(item['roll_deg']),
            features=feats,
            l1_ok=True,
            l1_reason='ok',
            plan=plan,
            fast_score=round(float(item['fast_score']), 4),
            pre_plan_rank=int(idx + 1),
            online_score=round(float(online_score), 4),
        ))

    evaluated.sort(key=lambda c: (int(c.plan is not None and c.plan.valid), c.online_score), reverse=True)
    for r_i, cand in enumerate(evaluated, 1):
        cand.rank = r_i
    feasible = [c for c in evaluated if c.plan is not None and c.plan.valid]
    n_l2 = sum(1 for c in evaluated if c.plan is not None and c.plan.q_grasp is None)
    n_l3 = sum(
        1 for c in evaluated
        if c.plan is not None and c.plan.q_grasp is not None
        and c.plan.pregrasp_validation is not None and not c.plan.pregrasp_validation.valid
    )
    n_l4 = sum(
        1 for c in evaluated
        if c.plan is not None and c.plan.q_grasp is not None
        and (c.plan.pregrasp_validation is None or c.plan.pregrasp_validation.valid)
        and c.plan.approach_validation is not None and not c.plan.approach_validation.valid
    )
    selected = feasible[0] if feasible else None
    t_plan_ms = (time.perf_counter() - t_plan0) * 1000.0

    return ObservedCandidatePipelineResult(
        estimate=est,
        observed_obstacle_shapes=obs_shapes,
        observed_target_points=cleaned_t_pts,
        observed_obstacle_points=cleaned_o_pts,
        candidates=evaluated,
        selected=selected,
        timings_ms=dict(
            backproject_ms=round(t_bp_ms, 2),
            geometry_fit_ms=round(t_fit_ms, 2),
            obstacle_cluster_ms=round(t_obs_ms, 2),
            coarse_refine_vis_ms=round(t_cand_ms, 2),
            online_planning_ms=round(t_plan_ms, 2),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
        num_coarse_generated=len(coarse_items),
        num_palm_rejected=n_palm_rej,
        num_planned=len(evaluated),
        num_planning_feasible=len(feasible),
        num_l2_ik_rejected=n_l2,
        num_l3_collision_rejected=n_l3,
        num_l4_collision_rejected=n_l4,
    )
