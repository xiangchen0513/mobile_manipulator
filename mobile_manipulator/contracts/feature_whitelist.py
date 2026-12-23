"""第三章候选特征白名单与统一落盘记录构造（严格隔离规划前/规划后特征与实验元数据）。"""
from __future__ import annotations

from .grasp_types import GraspExecutionReport, GraspPose6D, TrajectoryPlan

PRE_PLAN_CANDIDATE_FEATURE_WHITELIST: tuple[str, ...] = (
    # 1) 候选几何与自适应夹爪参数（纯规划前在线）
    'pitch_deg',
    'azimuth_deg',
    'roll_deg',
    'grasp_z_m',
    'est_grasp_width_m',
    'est_local_span_width_m',
    'est_local_sym_width_m',
    'est_full_3d_proj_width_m',
    'pregrasp_opening_m',
    'tcp_offset_z_m',
    'rm4d_score',
    'ceiling_headroom_m',
    'pre_plan_both_flips_clear',
    # 2) 规划前冻结的掌部防推挤、三态空间可见性与双侧接触区可见性（绝不经规划后 flipped_180 覆写）
    'palm_clear_deterministic',
    'palm_vs_est_target_gap_m',
    'palm_obs_target_hits',
    'palm_known_free_ratio',
    'palm_known_occupied_target_ratio',
    'palm_known_occupied_obs_ratio',
    'palm_unknown_ratio',
    'corridor_known_free_ratio',
    'corridor_known_occupied_obs_ratio',
    'corridor_unknown_ratio',
    'contact_left_vis',
    'contact_right_vis',
    'contact_bilateral_vis',
    # 3) 单帧/多视角点云观测质量与拟合特征（纯规划前在线）
    'obs_valid_points',
    'obs_visible_face_count',
    'obs_arc_span_deg',
    'obs_fit_residual_mm',
    'obs_inlier_ratio',
    'obs_bottom_visible_ratio',
    'obs_geometry_uncertain',
    'obs_center_uncertainty_m',
    'obs_width_uncertainty_m',
    # 3b) 分割前端纯在线可观测置信度（严禁与离线 target_mask_iou 混淆）
    'seg_target_confidence',
    # 3c) 多视角 3D 融合与机器人相对状态特征（纯规划前在线、不含世界绝对坐标）
    'mv_num_views',
    'mv_num_target_views',
    'mv_target_center_dispersion_mm',
    'mv_local_unknown_ratio',
    'mv_local_known_free_ratio',
    'mv_local_occ_obs_ratio',
    'mv_voxel_coverage_gain',
    'rel_target_dx_m',
    'rel_target_dy_m',
    'rel_target_dist_m',
    'grasp_rel_base_dx_m',
    'grasp_rel_base_dy_m',
    'grasp_rel_base_dist_m',
    'target_est_height_m',
    'target_est_width_min_m',
    'target_est_aspect_ratio',
    # 3d) 规划前启发式快排输出（纯规划前在线）
    'fast_score',
    'pre_plan_rank',
)

POST_PLAN_ONLY_FEATURE_KEYS: tuple[str, ...] = (
    'post_plan_rank',
    'rank',
    'online_score',
    'ik_feasible',
    'flipped_180',
    'min_joint_margin_deg',
    'sigma_min_6d',
    'online_pregrasp_clearance_m',
    'online_approach_clearance_m',
)

PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET: frozenset[str] = frozenset(PRE_PLAN_CANDIDATE_FEATURE_WHITELIST)
POST_PLAN_ONLY_FEATURE_KEY_SET: frozenset[str] = frozenset(POST_PLAN_ONLY_FEATURE_KEYS)
assert PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET.isdisjoint(POST_PLAN_ONLY_FEATURE_KEY_SET)

OBSERVABLE_CANDIDATE_FEATURE_WHITELIST: tuple[str, ...] = (
    *PRE_PLAN_CANDIDATE_FEATURE_WHITELIST,
    *POST_PLAN_ONLY_FEATURE_KEYS,
)
OBSERVABLE_CANDIDATE_FEATURE_WHITELIST_SET: frozenset[str] = frozenset(OBSERVABLE_CANDIDATE_FEATURE_WHITELIST)


def validate_pre_plan_features(features: dict) -> dict:
    """严格白名单校验：确保规划前快照不包含任何规划后特征（IK、翻转、关节裕度、精确净空、规划后排名）或实验元数据。"""
    illegal = sorted(set(features.keys()) - PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET)
    if illegal:
        raise ValueError(
            f'Non-pre-plan or post-plan leakage keys detected in pre_plan_features: {illegal}. '
            'Only features computable strictly BEFORE exact IK and full-path collision validation are permitted.'
        )
    return dict(features)


def validate_observable_features(features: dict) -> dict:
    """严格白名单校验：确保在线模型训练特征仅包含合法在线可观测字段，彻底隔离实验元数据与特权字段。"""
    illegal = sorted(set(features.keys()) - OBSERVABLE_CANDIDATE_FEATURE_WHITELIST_SET)
    if illegal:
        raise ValueError(
            f'Non-observable or experiment-metadata keys detected in candidate observable features: {illegal}. '
            'Pass experimental bookkeeping (e.g. target_mask_iou, frame_bias_mm, noise_condition, noise_seed, '
            'trial_name) exclusively via metadata=...'
        )
    return dict(features)


def build_candidate_evaluation_record(
    *,
    candidate_id: str,
    features: dict,
    grasp: GraspPose6D,
    metadata: dict | None = None,
    strict_feature_whitelist: bool = True,
    report: GraspExecutionReport | None = None,
    plan: TrajectoryPlan | None = None,
    l1_ok: bool | None = None,
    l1_reason: str = 'ok',
    pre_plan_features: dict | None = None,
    record_uid: str | None = None,
) -> dict:
    """统一候选特征/规划结果/物理标签落盘结构（供 M2B 起积累 Ch.3 可执行性评价数据集）。"""
    obs_features = validate_observable_features(features) if strict_feature_whitelist else dict(features)
    pre_plan_obs = (
        validate_pre_plan_features(pre_plan_features)
        if (pre_plan_features is not None and strict_feature_whitelist)
        else (dict(pre_plan_features) if pre_plan_features is not None else None)
    )
    exp_meta = dict(metadata) if metadata is not None else {}
    eef_w = grasp.eef_position_w()
    grasp_pose_dict = dict(
        label=grasp.label,
        grasp_center_w=[round(float(x), 5) for x in grasp.grasp_center_w],
        approach_dir_w=[round(float(x), 5) for x in grasp.approach_dir_w],
        closing_axis_w=[round(float(x), 5) for x in grasp.closing_axis_w],
        eef_position_w=[round(float(x), 5) for x in eef_w],
        grasp_width_m=round(float(grasp.grasp_width_m), 5),
        tcp_offset_z_m=round(float(grasp.tcp_offset_z_m), 5),
        retract_mode=str(grasp.retract_mode),
        extract_clear_x_m=round(float(grasp.extract_clear_x_m), 5) if grasp.retract_mode == 'shelf_extract' else None,
    )
    if report is not None:
        flipped = report.flipped_180 if report.flipped_180 is not None else (
            bool(plan.flipped_180) if (plan is not None and plan.q_grasp is not None) else None
        )
        return dict(
            record_uid=record_uid,
            candidate_id=candidate_id,
            pre_plan_features=pre_plan_obs,
            features=obs_features,
            experiment_metadata=exp_meta,
            grasp_pose=grasp_pose_dict,
            tcp_offset_z_m=round(float(grasp.tcp_offset_z_m), 5),
            flipped_180=flipped,
            pregrasp_opening_m=round(float(report.pregrasp_opening_m), 5),
            pregrasp_gripper_cmd=round(float(report.pregrasp_gripper_cmd), 4),
            planning_feasible=bool(report.planning_feasible),
            planning_failure_stage=None if report.planning_feasible else report.failure_stage,
            planning_collision_rejected=bool(report.planning_collision_rejected),
            executed=bool(report.executed),
            physical_grasp_success=report.physical_grasp_success,
            physical_collision=bool(report.physical_collision) if report.executed else None,
            failure_stage=report.failure_stage,
            reason=report.reason,
        )
    pre_open = grasp.resolved_pregrasp_opening_m()
    pre_cmd = grasp.pregrasp_gripper_command()
    if l1_ok is False:
        return dict(
            record_uid=record_uid,
            candidate_id=candidate_id,
            pre_plan_features=pre_plan_obs,
            features=obs_features,
            experiment_metadata=exp_meta,
            grasp_pose=grasp_pose_dict,
            tcp_offset_z_m=round(float(grasp.tcp_offset_z_m), 5),
            flipped_180=None,
            pregrasp_opening_m=round(pre_open, 5),
            pregrasp_gripper_cmd=round(pre_cmd, 4),
            planning_feasible=False,
            planning_failure_stage='L1_geometry_applicable',
            planning_collision_rejected=False,
            executed=False,
            physical_grasp_success=None,
            physical_collision=None,
            failure_stage='L1_geometry_applicable',
            reason=l1_reason,
        )
    if plan is None:
        raise ValueError('Either report or plan (or l1_ok=False) must be provided')
    if plan.q_grasp is None:
        stage, col_rej = 'L2_ik_feasible', False
    elif plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
        stage, col_rej = 'L3_pregrasp_path_clear', True
    elif plan.approach_validation is not None and not plan.approach_validation.valid:
        stage, col_rej = 'L4_approach_path_clear', True
    else:
        stage, col_rej = None, False
    return dict(
        record_uid=record_uid,
        candidate_id=candidate_id,
        pre_plan_features=pre_plan_obs,
        features=obs_features,
        experiment_metadata=exp_meta,
        grasp_pose=grasp_pose_dict,
        tcp_offset_z_m=round(float(grasp.tcp_offset_z_m), 5),
        flipped_180=bool(plan.flipped_180) if plan.q_grasp is not None else None,
        pregrasp_opening_m=round(pre_open, 5),
        pregrasp_gripper_cmd=round(pre_cmd, 4),
        planning_feasible=bool(plan.valid),
        planning_failure_stage=stage,
        planning_collision_rejected=col_rej,
        executed=False,
        physical_grasp_success=None,
        physical_collision=None,
        failure_stage=stage or 'PLANNED_UNEXECUTED',
        reason=plan.reason,
    )
