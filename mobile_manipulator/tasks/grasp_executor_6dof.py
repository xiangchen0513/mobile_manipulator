"""M2A 通用 6-DoF 抓取规划、真实 USD 连杆包围盒碰撞校验与 7 层失败漏斗物理执行后端。

设计原则：
1. 暴露清晰可替换的两大核心规划接口：
     - GraspPlanner6D.plan(...) -> TrajectoryPlan
     - UsdCollisionValidator.check_path(...) -> ValidationResult
   前期采用纯 Python 高精度受限 DLS IK + 真实 USD 15 轴 SAT 碰撞筛查，后期如需接入 MoveIt 2 或 cuRobo 可平滑替换。
2. 直接复用 mobile_manipulator/scene/collision_geometry.py 中的 collect_collision_geometry(stage)
   与 UrdfBodyPoses，使用真实 USD 连杆（xarm_link1..6 + 平行双指）碰撞包围盒，避免粗略小盒子漏检。
3. 完整记录 7 层失败漏斗：
     L1_geometry_applicable -> L2_ik_feasible -> L3_pregrasp_path_clear -> L4_approach_path_clear
     -> L5_contact_established -> L6_lift_achieved (>=10 cm) -> L7_hold_stable_2s (稳定 2.0 s)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.kinematics.rm4d import XARM6_COMFORT_LIMITS_DEG, _extract_chain_constants
from mobile_manipulator.project_paths import KINEMATICS_URDF, MOBILE_MANIPULATOR_ROOT
from mobile_manipulator.scene.collision_geometry import (
    UrdfBodyPoses,
    box_separation,
    collect_collision_geometry,
    pose_matrix,
    world_box,
)
from mobile_manipulator.tasks.graspability import load_arm_joint_limits

# parallel 夹爪参数（见 gripper.yaml & parallel_gripper.usda）：
# 双指中心在 z=0.1285m，高 0.0669m -> 指尖末端在 z=0.162m，夹指面覆盖 z in [0.095, 0.162]m
# 取 tcp_offset_z = 0.142m：指尖探过抓取中心 2.0 cm，后方有 4.7 cm 夹面贴合，兼顾顶抓/斜抓/侧抓且防掌部碰撞
DEFAULT_TCP_OFFSET_Z_M = 0.142
FINGERTIP_Z_FROM_EEF_M = 0.162
PARALLEL_FINGER_CENTER_Z_M = 0.1285
PARALLEL_FINGER_CLOSED_OFFSET_Y_M = 0.01696467  # parallel_gripper.usda: q=0 时指中心距 (含 1mm 半缝 + 15.965mm 半指宽)
PARALLEL_FINGER_MIN_GAP_M = 0.002
PARALLEL_FINGER_Q_MAX_M = 0.043
PARALLEL_FINGER_MAX_GAP_M = PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M  # 0.088 m
MIN_PREGRASP_OPENING_CLEARANCE_M = 0.008  # 预开口至少比被抓宽度宽 8 mm（单侧 4 mm 余量）
MAX_SAFE_GRASP_WIDTH_M = 0.080   # 夹爪最大开口 88 mm，留出双侧各 4 mm 物理安全余量
LIFT_SUCCESS_MIN_DZ_M = 0.10     # 开放桌面统一物理成功判据：抬离支撑面至少 10 cm
HOLD_SUCCESS_DURATION_S = 2.0    # 统一物理成功判据：稳定维持 2.0 s
OFFLINE_USD_COLLIDERS_PATH = MOBILE_MANIPULATOR_ROOT / 'mobile_manipulator/assets/parallel_gripper_usd_colliders.json'


def gripper_gap_to_command(gap_m: float) -> float:
    """将期望平行夹爪两指内净空 (m) 映射为 Common Action 归一化指令 g ∈ [0, 1]（与 gripper.yaml 严格一致）。"""
    span = 2.0 * PARALLEL_FINGER_Q_MAX_M
    return float(np.clip((float(gap_m) - PARALLEL_FINGER_MIN_GAP_M) / span, 0.0, 1.0))


def gripper_command_to_gap(g_cmd: float) -> float:
    """将归一化夹爪指令 g ∈ [0, 1] 还原为实际平行夹爪两指内净空 (m)。"""
    g = float(np.clip(float(g_cmd), 0.0, 1.0))
    return float(PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M * g)


def compute_adaptive_pregrasp_opening(
    grasp_width_m: float,
    *,
    margin_m: float = 0.024,
    min_margin_m: float = MIN_PREGRASP_OPENING_CLEARANCE_M,
    max_opening_m: float = PARALLEL_FINGER_MAX_GAP_M,
) -> float:
    """为窄通道抓取计算自适应预开口宽度 (m)：在满足单侧安全余量前提下收缩外包络。"""
    target = float(grasp_width_m) + max(float(margin_m), float(min_margin_m))
    clamped = float(np.clip(target, PARALLEL_FINGER_MIN_GAP_M, min(float(max_opening_m), PARALLEL_FINGER_MAX_GAP_M)))
    return gripper_command_to_gap(gripper_gap_to_command(clamped))


def object_world_max_x(spec, pos_w: np.ndarray, quat_wxyz: np.ndarray) -> float:
    """根据物体实际世界姿态 (pos_w, quat_wxyz) 与真实几何规格计算包络最远 +X 坐标（精确支撑函数）。"""
    T = pose_matrix(pos_w, quat_wxyz)
    R = T[:3, :3]
    px = float(pos_w[0])
    if spec.shape == 'cuboid':
        hx, hy, hz = 0.5 * float(spec.size[0]), 0.5 * float(spec.size[1]), 0.5 * float(spec.size[2])
        return float(px + abs(float(R[0, 0])) * hx + abs(float(R[0, 1])) * hy + abs(float(R[0, 2])) * hz)
    if spec.shape == 'cylinder':
        r = float(spec.radius)
        hz = 0.5 * float(spec.size[2])
        u_x = abs(float(R[0, 2]))
        disk_ext = r * math.sqrt(max(0.0, 1.0 - u_x * u_x))
        return float(px + u_x * hz + disk_ext)
    raise ValueError(f'Unsupported shape {spec.shape!r}')


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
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
    # 投影到垂直于 approach 的平面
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


@dataclass(frozen=True)
class HeldObjectSpec:
    """被抓物体随 xarm_link6 刚体附着后的扫掠碰撞几何描述（用于货架微抬/抽出阶段校验）。"""
    name: str
    local_min: tuple[float, float, float]
    local_max: tuple[float, float, float]
    T_link6_obj: np.ndarray     # 4x4: 抓取闭合瞬间物体相对 xarm_link6 的刚体变换


@dataclass(frozen=True)
class GraspPose6D:
    """通用 6-DoF 抓取位姿描述（世界坐标系，SI 单位）。"""
    grasp_center_w: tuple[float, float, float]
    approach_dir_w: tuple[float, float, float]
    closing_axis_w: tuple[float, float, float]
    grasp_width_m: float
    label: str = 'grasp'
    pregrasp_opening_m: float = PARALLEL_FINGER_MAX_GAP_M  # 候选生成/路径规划/物理执行共享的单一预开口参数
    pregrasp_backoff_m: float = 0.08
    lift_height_m: float = 0.13         # 开放桌面规划抬升 13 cm，确保克服轻微弹性沉降仍稳超 10 cm 判据
    tcp_offset_z_m: float = DEFAULT_TCP_OFFSET_Z_M
    retract_mode: str = 'vertical'      # 'vertical' (开放桌面) | 'shelf_extract' (货架微抬->水平抽出->外抬)
    micro_lift_m: float = 0.04          # 货架内微抬高度（3~5 cm）
    shelf_front_edge_x: float = 0.90    # 货架前沿 X 坐标
    extract_clear_x_m: float = 0.80     # 抽出目标 TCP/物体中心 X（保证完全离开 0.90m 货架口）
    extract_step_m: float = 0.02        # 水平抽出离散步长（保持末端姿态不变）
    post_extract_lift_m: float = 0.12   # 完全离开货架后最终相对初始高度的抬升目标（>= 10 cm）
    shelf_extract_min_clearance_m: float = 0.0  # 几何包络最远点相对货架前沿最小净空（>0 即完全出界）

    def pregrasp_gripper_command(self) -> float:
        return gripper_gap_to_command(self.pregrasp_opening_m)

    def resolved_pregrasp_opening_m(self) -> float:
        return gripper_command_to_gap(self.pregrasp_gripper_command())

    def rotation_matrix(self, flip_180: bool = False) -> np.ndarray:
        closing = -np.asarray(self.closing_axis_w, dtype=np.float64) if flip_180 else np.asarray(self.closing_axis_w, dtype=np.float64)
        return build_grasp_rotation(np.asarray(self.approach_dir_w, dtype=np.float64), closing)

    def eef_position_w(self) -> np.ndarray:
        app = np.asarray(self.approach_dir_w, dtype=np.float64)
        app /= np.linalg.norm(app)
        return np.asarray(self.grasp_center_w, dtype=np.float64) - app * float(self.tcp_offset_z_m)

    def fingertip_center_w(self) -> np.ndarray:
        app = np.asarray(self.approach_dir_w, dtype=np.float64)
        app /= np.linalg.norm(app)
        return self.eef_position_w() + app * FINGERTIP_Z_FROM_EEF_M


@dataclass(frozen=True)
class ValidationResult:
    """轨迹碰撞校验结果（接口与后期 MoveIt/cuRobo 兼容）。"""
    valid: bool
    min_external_clearance_m: float
    min_self_clearance_m: float
    closest_external_pair: tuple[str, str] | None
    closest_self_pair: tuple[str, str] | None
    samples_checked: int
    stage: str
    reason: str


@dataclass(frozen=True)
class TrajectoryPlan:
    """6-DoF 抓取规划输出（含高精度 TCP 误差、6D 雅可比质量指标与可选货架抽出航点）。"""
    valid: bool
    reason: str
    q_transit: tuple[float, ...] | None
    q_pregrasp: tuple[float, ...] | None
    q_grasp: tuple[float, ...] | None
    q_lift: tuple[float, ...] | None
    flipped_180: bool
    tcp_pos_err_m: float
    tcp_rot_err_deg: float
    min_joint_margin_deg: float
    sigma_min_6d: float
    pregrasp_validation: ValidationResult | None = None
    approach_validation: ValidationResult | None = None
    retract_mode: str = 'vertical'
    q_micro_lift: tuple[float, ...] | None = None
    q_extract_waypoints: tuple[tuple[float, ...], ...] = ()
    extract_validation: ValidationResult | None = None
    closing_validation: ValidationResult | None = None
    held_object_checked: bool = False
    held_object_proxy_source: str = 'none_unchecked'


@dataclass
class GraspExecutionReport:
    """完整 7 层失败漏斗物理执行报告（严格分离规划拒绝与物理执行成败、规划碰撞拦截与真实物理碰撞）。"""
    trial_name: str
    object_name: str
    angle_label: str
    base_pose: tuple[float, float, float]
    target_pos_init: tuple[float, float, float]
    L1_geometry_applicable: bool = False
    L2_ik_feasible: bool = False
    L3_pregrasp_path_clear: bool = False
    L4_approach_path_clear: bool = False
    L5_contact_established: bool = False
    L6_lift_achieved: bool = False
    L7_hold_stable_2s: bool = False
    planning_feasible: bool = False
    executed: bool = False
    physical_grasp_success: bool | None = None  # 未执行候选严格为 None，严禁与真实物理抓取失败混淆
    success: bool = False
    planning_collision_rejected: bool = False   # L3/L4 规划阶段因 USD 碰撞风险主动拦截（未动臂）
    physical_collision: bool | None = None      # 仅在 executed=True 时记 True/False；未执行候选严格为 None
    failure_stage: str = ''
    reason: str = ''
    pregrasp_opening_m: float = PARALLEL_FINGER_MAX_GAP_M
    pregrasp_gripper_cmd: float = 1.0
    tcp_offset_z_m: float = DEFAULT_TCP_OFFSET_Z_M
    flipped_180: bool | None = None
    tcp_ik_pos_err_mm: float | None = None
    tcp_ik_rot_err_deg: float | None = None
    actual_tcp_tracking_err_mm: float | None = None
    min_joint_margin_deg: float | None = None
    sigma_min_6d: float | None = None
    min_pregrasp_clearance_m: float | None = None
    min_approach_clearance_m: float | None = None
    lift_peak_dz_m: float = 0.0
    hold_min_dz_m: float = 0.0
    hold_final_dz_m: float = 0.0
    retract_mode: str = 'vertical'
    extracted_end_x_m: float | None = None          # 抽出结束时物体质心 X
    extracted_end_max_x_m: float | None = None      # 抽出结束时物体实际姿态几何包络最远 +X
    extracted_end_clearance_m: float | None = None  # 抽出结束时距货架前沿净空 (shelf_front_x - max_x, >0 为完全抽出)
    extracted_final_x_m: float | None = None        # 悬停结束时物体质心 X
    hold_end_max_x_m: float | None = None           # 悬停结束时物体实际姿态几何包络最远 +X
    hold_end_clearance_m: float | None = None       # 悬停结束时距货架前沿净空 (shelf_front_x - max_x, >0 为完全抽出)
    obstacle_max_drift_m: float = 0.0
    arm_joint_travel_rad: float = 0.0
    base_hold_peak_trans_mm: float | None = None
    base_hold_final_trans_mm: float | None = None
    base_hold_peak_yaw_deg: float | None = None
    base_hold_final_yaw_deg: float | None = None
    sim_duration_s: float = 0.0
    wall_duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# 第三章规划前候选可行性排序模型的显式特征白名单（严格仅含精确 IK / 完整路径碰撞规划之前即可计算的在线量，
# 绝不含规划后翻转、IK 结果、关节裕度、精确路径净空或规划后排名/得分）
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

# 仅在昂贵精确 IK 与完整路径碰撞验证之后才可获得的规划后在线特征（严禁进入规划前排序模型输入）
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

# 第三章学习型可执行性评价模型的全量在线可观测特征白名单（规划前 ∪ 规划后；严禁混入实验元数据或离线真值）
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
    """统一候选特征/规划结果/物理标签落盘结构（供 M2B 起积累 Ch.3 可执行性评价数据集）。

    严格约束：
    1. 未进入真实 PhysX 执行的候选，`executed=False` 且 `physical_grasp_success=None`、`physical_collision=None`；
    2. `features` 仅保留显式白名单内的纯在线可观测特征；实验元数据（噪声条件、种子、IoU、偏置、任务名等）
       严格隔离至顶层 `experiment_metadata`，严禁作为未来 Ch.3 在线模型输入；
    3. 若提供 `pre_plan_features`，则严格校验其仅含规划前白名单键，绝不含规划后覆写或 IK/碰撞输出。
    """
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
        rec = dict(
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
        return rec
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


def build_static_fixture_shapes(scene_cfg) -> list[dict]:
    """仅根据已知静态固定环境结构（桌板/桌腿/临时顶板 或 一体化货架全部静态部件）构造碰撞 OBB 表。

    严格不含任何动态目标物体（Obj_*）或障碍物（Obs_*），用于 M2B+ 在线规划的零真值泄漏隔离。
    """
    shapes: list[dict] = []

    def _add_static_box(path: str, size: tuple[float, float, float], center: tuple[float, float, float]):
        hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
        cx, cy, cz = center
        shapes.append(dict(
            path=path,
            type='Cube',
            enabled=True,
            body=None,
            body_path=None,
            group=None,
            local_min=[cx - hx, cy - hy, cz - hz],
            local_max=[cx + hx, cy + hy, cz + hz],
            bounds_frame='world',
        ))

    # M2C+ 独立一体化货架：直接复用 UnifiedShelfSceneCfg.static_box_specs() 单一几何源
    if hasattr(scene_cfg, 'static_box_specs'):
        for prim_path, size_xyz, center_xyz in scene_cfg.static_box_specs():
            _add_static_box(f'{prim_path}/geometry/mesh', size_xyz, center_xyz)
        return shapes

    _add_static_box(
        f'{scene_cfg.table_path}/Top/geometry/mesh',
        (scene_cfg.table_depth, scene_cfg.table_width, scene_cfg.tabletop_thickness),
        scene_cfg.table_center,
    )
    leg_height = scene_cfg.table_height - scene_cfg.tabletop_thickness
    offset = scene_cfg.leg_inset + scene_cfg.leg_width / 2.0
    for i, x in enumerate((
        scene_cfg.table_front_edge_x + offset,
        scene_cfg.table_front_edge_x + scene_cfg.table_depth - offset,
    )):
        for j, y in enumerate((
            scene_cfg.table_center_y - scene_cfg.table_width / 2.0 + offset,
            scene_cfg.table_center_y + scene_cfg.table_width / 2.0 - offset,
        )):
            _add_static_box(
                f'{scene_cfg.table_path}/Leg_{i}_{j}/geometry/mesh',
                (scene_cfg.leg_width, scene_cfg.leg_width, leg_height),
                (x, y, leg_height / 2.0),
            )
    if scene_cfg.shelf_clearance_m is not None:
        shelf_z = scene_cfg.table_height + scene_cfg.shelf_clearance_m + scene_cfg.shelf_thickness_m / 2.0
        _add_static_box(
            '/World/Scene/ShelfTop/geometry/mesh',
            (scene_cfg.table_depth, scene_cfg.table_width, scene_cfg.shelf_thickness_m),
            (scene_cfg.table_center[0], scene_cfg.table_center_y, shelf_z),
        )
    return shapes


def build_observed_box_shape(
    name: str,
    world_min: tuple[float, float, float] | np.ndarray,
    world_max: tuple[float, float, float] | np.ndarray,
) -> dict:
    """将在线感知观测到的非目标障碍点云包围盒包装为校验器形状（世界坐标，无真值 USD 路径）。"""
    lo = [float(v) for v in world_min]
    hi = [float(v) for v in world_max]
    return dict(
        path=f'/Observed/Obstacle_{name}',
        type='Cube',
        enabled=True,
        body=None,
        body_path=None,
        group=None,
        local_min=lo,
        local_max=hi,
        bounds_frame='world',
    )


def build_scene_collision_shapes(scene_cfg) -> list[dict]:
    """根据 MultiObjectTableSceneCfg 构造完整场景（静态结构 + 动态刚体真值尺寸）碰撞 OBB 表（仅用于离线诊断/真值复核）。"""
    shapes = build_static_fixture_shapes(scene_cfg)
    for spec in scene_cfg.objects:
        prim_name = spec.prim_path.rsplit('/', 1)[-1]
        if spec.shape == 'cuboid':
            hx, hy, hz = 0.5 * spec.size[0], 0.5 * spec.size[1], 0.5 * spec.size[2]
        elif spec.shape == 'cylinder':
            # 与 collision_geometry.py 外接 32 边形圆柱 OBB 保持一致
            r_ext = spec.radius / math.cos(math.pi / 32.0)
            hx, hy, hz = r_ext, r_ext, 0.5 * spec.size[2]
        else:
            raise ValueError(f'Unsupported shape {spec.shape!r}')
        shapes.append(dict(
            path=f'{spec.prim_path}/geometry/mesh',
            type='Cube' if spec.shape == 'cuboid' else 'Cylinder',
            enabled=True,
            body=prim_name,
            body_path=spec.prim_path,
            group=None,
            local_min=[-hx, -hy, -hz],
            local_max=[hx, hy, hz],
            bounds_frame='rigid_body',
        ))
    return shapes


def make_held_object_spec(
    object_spec,
    T_world_link6_at_grasp: np.ndarray,
    T_world_obj_at_grasp: np.ndarray,
) -> HeldObjectSpec:
    """构造被抓物体相对 xarm_link6 的刚体扫掠 OBB（供货架微抬与水平抽出路径碰撞检查）。"""
    if object_spec.shape == 'cuboid':
        hx, hy, hz = 0.5 * object_spec.size[0], 0.5 * object_spec.size[1], 0.5 * object_spec.size[2]
    elif object_spec.shape == 'cylinder':
        r_ext = object_spec.radius / math.cos(math.pi / 32.0)
        hx, hy, hz = r_ext, r_ext, 0.5 * object_spec.size[2]
    else:
        raise ValueError(f'Unsupported shape {object_spec.shape!r}')
    T_link6_obj = np.linalg.inv(T_world_link6_at_grasp) @ T_world_obj_at_grasp
    return HeldObjectSpec(
        name=object_spec.name,
        local_min=(-hx, -hy, -hz),
        local_max=(hx, hy, hz),
        T_link6_obj=T_link6_obj,
    )


def _fast_box_separation(first, second) -> float:
    """与 collision_geometry.box_separation 数学严格等价（1e-15 精度）的零分配 15 轴 OBB SAT 距离下界。"""
    c1, r1, h1 = first
    c2, r2, h2 = second
    dx = float(c2[0] - c1[0])
    dy = float(c2[1] - c1[1])
    dz = float(c2[2] - c1[2])

    # t = r1.T @ d (d 在 box1 局部系坐标)
    t0 = float(r1[0, 0]) * dx + float(r1[1, 0]) * dy + float(r1[2, 0]) * dz
    t1 = float(r1[0, 1]) * dx + float(r1[1, 1]) * dy + float(r1[2, 1]) * dz
    t2 = float(r1[0, 2]) * dx + float(r1[1, 2]) * dy + float(r1[2, 2]) * dz

    h10, h11, h12 = float(h1[0]), float(h1[1]), float(h1[2])
    h20, h21, h22 = float(h2[0]), float(h2[1]), float(h2[2])

    # R = r1.T @ r2 (3x3)
    R = r1.T @ r2
    r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    a00, a01, a02 = abs(r00), abs(r01), abs(r02)
    a10, a11, a12 = abs(r10), abs(r11), abs(r12)
    a20, a21, a22 = abs(r20), abs(r21), abs(r22)

    # 3 组 box1 面法向
    best = abs(t0) - h10 - (a00 * h20 + a01 * h21 + a02 * h22)
    g = abs(t1) - h11 - (a10 * h20 + a11 * h21 + a12 * h22)
    if g > best: best = g
    g = abs(t2) - h12 - (a20 * h20 + a21 * h21 + a22 * h22)
    if g > best: best = g

    # 3 组 box2 面法向 (t_b = r2.T @ d = R.T @ t)
    g = abs(t0 * r00 + t1 * r10 + t2 * r20) - h20 - (a00 * h10 + a10 * h11 + a20 * h12)
    if g > best: best = g
    g = abs(t0 * r01 + t1 * r11 + t2 * r21) - h21 - (a01 * h10 + a11 * h11 + a21 * h12)
    if g > best: best = g
    g = abs(t0 * r02 + t1 * r12 + t2 * r22) - h22 - (a02 * h10 + a12 * h11 + a22 * h12)
    if g > best: best = g

    # 9 组棱边叉乘轴 Ai × Bj（跳过近平行轴 norm <= 1e-10，与原函数严格一致）
    # A0 × B0, B1, B2
    n = math.hypot(r20, r10)
    if n > 1e-10:
        g = (abs(t2 * r10 - t1 * r20) - (h11 * a20 + h12 * a10) - (h21 * a02 + h22 * a01)) / n
        if g > best: best = g
    n = math.hypot(r21, r11)
    if n > 1e-10:
        g = (abs(t2 * r11 - t1 * r21) - (h11 * a21 + h12 * a11) - (h20 * a02 + h22 * a00)) / n
        if g > best: best = g
    n = math.hypot(r22, r12)
    if n > 1e-10:
        g = (abs(t2 * r12 - t1 * r22) - (h11 * a22 + h12 * a12) - (h20 * a01 + h21 * a00)) / n
        if g > best: best = g

    # A1 × B0, B1, B2
    n = math.hypot(r20, r00)
    if n > 1e-10:
        g = (abs(t0 * r20 - t2 * r00) - (h10 * a20 + h12 * a00) - (h21 * a12 + h22 * a11)) / n
        if g > best: best = g
    n = math.hypot(r21, r01)
    if n > 1e-10:
        g = (abs(t0 * r21 - t2 * r01) - (h10 * a21 + h12 * a01) - (h20 * a12 + h22 * a10)) / n
        if g > best: best = g
    n = math.hypot(r22, r02)
    if n > 1e-10:
        g = (abs(t0 * r22 - t2 * r02) - (h10 * a22 + h12 * a02) - (h20 * a11 + h21 * a10)) / n
        if g > best: best = g

    # A2 × B0, B1, B2
    n = math.hypot(r10, r00)
    if n > 1e-10:
        g = (abs(t1 * r00 - t0 * r10) - (h10 * a10 + h11 * a00) - (h21 * a22 + h22 * a21)) / n
        if g > best: best = g
    n = math.hypot(r11, r01)
    if n > 1e-10:
        g = (abs(t1 * r01 - t0 * r11) - (h10 * a11 + h11 * a01) - (h20 * a22 + h22 * a20)) / n
        if g > best: best = g
    n = math.hypot(r12, r02)
    if n > 1e-10:
        g = (abs(t1 * r02 - t0 * r12) - (h10 * a12 + h11 * a02) - (h20 * a21 + h21 * a20)) / n
        if g > best: best = g
    return best


def _rodrigues_3x3(axis: np.ndarray, angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array([
        [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


class UsdCollisionValidator:
    """基于真实 USD 碰撞几何（collect_collision_geometry）与 UrdfBodyPoses 的全臂+双指+被抓物路径碰撞校验器。"""

    def __init__(self, runtime=None, urdf_path=KINEMATICS_URDF, *, _robot_shapes=None, _scene_shapes=None, _finger_offsets_open=None, _default_joints=None):
        self.fk = UrdfBodyPoses(urdf_path)
        self.arm_joint_names = ARM_CONTROL_CFG.joint_names
        self._arm_joint_idx = {name: i for i, name in enumerate(self.arm_joint_names)}
        self._q_home_nominal = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

        if runtime is not None:
            # 读取实际加载的 USD 全部有效碰撞 OBB（含 link1..6 真实 convexHull 包围盒、桌板、顶板、桌腿与多物体）
            rows = [s for s in collect_collision_geometry(runtime.sim.stage) if s['enabled'] and 'local_min' in s]
            self.robot_shapes = [s for s in rows if s['path'].startswith('/World/Robot/')]
            self.scene_shapes = [s for s in rows if s['path'].startswith('/World/Scene/')]

            # 读取平行夹爪处于张开状态时左右指相对 xarm_link6 的精确刚体偏置（绕过旧 URDF 旋转指链）
            states = runtime.robot.data.body_state_w[0].detach().cpu().numpy()
            actual = {name: pose_matrix(s[:3], s[3:7]) for name, s in zip(runtime.robot.body_names, states)}
            self.finger_offsets_open = {
                n: np.linalg.inv(actual['xarm_link6']) @ actual[n]
                for n in ('xarm_left_finger', 'xarm_right_finger')
                if n in actual and 'xarm_link6' in actual
            }
            self.default_joints = dict(zip(runtime.robot.joint_names, runtime.robot.data.joint_pos[0].cpu().tolist()))
        else:
            self.robot_shapes = list(_robot_shapes or ())
            self.scene_shapes = list(_scene_shapes or ())
            self.finger_offsets_open = {k: np.asarray(v, dtype=np.float64) for k, v in (_finger_offsets_open or {}).items()}
            self.default_joints = dict(_default_joints or {})

        # 一次性预编译拓扑排序后的 URDF 固定变换（仅保留 base_footprint -> xarm_link1..6 链，消除热循环中 SciPy 对象分配）
        needed_bodies = {'base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3', 'xarm_link4', 'xarm_link5', 'xarm_link6'}
        parent_of = {child: parent for parent, child, *_ in self.fk.joints}
        ancestors = set(needed_bodies)
        for b in list(needed_bodies):
            cur = b
            while cur in parent_of:
                cur = parent_of[cur]
                ancestors.add(cur)
        resolved = {'base_footprint'}
        rem = [j for j in self.fk.joints if j[1] in ancestors]
        self._fast_joints = []
        while rem:
            nxt = []
            for parent, child, name, kind, xyz, rpy, axis in rem:
                if parent not in resolved:
                    nxt.append((parent, child, name, kind, xyz, rpy, axis))
                    continue
                R_fix = Rotation.from_euler('xyz', rpy).as_matrix().astype(np.float64)
                ax = np.asarray(axis, dtype=np.float64)
                ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
                arm_idx = self._arm_joint_idx.get(name, -1)
                default_q = float(self.default_joints.get(name, 0.0))
                if kind == 'fixed' or (arm_idx < 0 and abs(default_q) < 1e-12):
                    T_fix = np.eye(4, dtype=np.float64)
                    T_fix[:3, :3] = R_fix
                    T_fix[:3, 3] = xyz
                    self._fast_joints.append((parent, child, -1, T_fix, None, None))
                else:
                    if arm_idx < 0:
                        T_fix = np.eye(4, dtype=np.float64)
                        T_fix[:3, :3] = R_fix @ _rodrigues_3x3(ax, default_q)
                        T_fix[:3, 3] = xyz
                        self._fast_joints.append((parent, child, -1, T_fix, None, None))
                    else:
                        self._fast_joints.append((parent, child, arm_idx, np.asarray(xyz, dtype=np.float64), R_fix, ax))
                resolved.add(child)
            if len(nxt) == len(rem):
                break
            rem = nxt

        # 预提取全部机器人 OBB 的中心、半边长和外接球半径，便于零误差球体早筛
        self._robot_meta = []
        for s in self.robot_shapes:
            lo = np.asarray(s['local_min'], dtype=np.float64)
            hi = np.asarray(s['local_max'], dtype=np.float64)
            c = 0.5 * (lo + hi)
            h = 0.5 * (hi - lo)
            self._robot_meta.append((s['path'], s.get('body'), s.get('group'), c, h, float(np.linalg.norm(h))))

    @classmethod
    def from_offline_cache(
        cls,
        scene_shapes: list[dict],
        *,
        cache_path: Path = OFFLINE_USD_COLLIDERS_PATH,
        urdf_path=KINEMATICS_URDF,
    ) -> 'UsdCollisionValidator':
        """纯 CPU 离线构造真实 USD 校验器（无需启动 Isaac Sim，直接加载从 parallel_gripper.usda 提取的精确 OBB）。"""
        data = json.loads(Path(cache_path).read_text())
        fingers = {k: np.asarray(v, dtype=np.float64) for k, v in data['authored_finger_offsets_open'].items()}
        default_joints = {name: 0.0 for name in ARM_CONTROL_CFG.joint_names}
        return cls(
            runtime=None,
            urdf_path=urdf_path,
            _robot_shapes=data['robot_shapes'],
            _scene_shapes=scene_shapes,
            _finger_offsets_open=fingers,
            _default_joints=default_joints,
        )

    @classmethod
    def from_observed_scene(
        cls,
        static_fixture_shapes: list[dict],
        observed_obstacle_shapes: list[dict] | tuple[dict, ...] = (),
        *,
        cache_path: Path = OFFLINE_USD_COLLIDERS_PATH,
        urdf_path=KINEMATICS_URDF,
    ) -> 'UsdCollisionValidator':
        """M2B+ 在线零真值泄漏校验器：仅使用机器人离线碰撞缓存 + 已知静态固定结构 + 观测重建障碍几何。"""
        combined = [*static_fixture_shapes, *observed_obstacle_shapes]
        for s in combined:
            p = str(s.get('path', ''))
            if p.startswith('/World/Scene/Obj_') or p.startswith('/World/Scene/Obs_'):
                raise ValueError(f'Dynamic ground-truth USD shape forbidden in online validator: {p}')
        return cls.from_offline_cache(combined, cache_path=cache_path, urdf_path=urdf_path)

    def has_dynamic_scene_gt_shapes(self) -> bool:
        """检查 scene_shapes 是否包含动态物体/障碍物真值 USD 几何，用于在线规划防泄漏断言。"""
        return any(
            str(s.get('path', '')).startswith(('/World/Scene/Obj_', '/World/Scene/Obs_'))
            for s in self.scene_shapes
        )

    def _finger_offsets(self, finger_gap_m: float | None = None) -> dict[str, np.ndarray]:
        """根据期望夹爪开口（None=全张开 88mm；数值=夹持宽度）计算左右指相对 xarm_link6 的精确刚体变换。"""
        if finger_gap_m is None:
            return self.finger_offsets_open
        q_prismatic = float(np.clip(0.5 * (float(finger_gap_m) - PARALLEL_FINGER_MIN_GAP_M), 0.0, PARALLEL_FINGER_Q_MAX_M))
        y_off = PARALLEL_FINGER_CLOSED_OFFSET_Y_M + q_prismatic
        out = {}
        for name, base_mat in self.finger_offsets_open.items():
            m = np.asarray(base_mat, dtype=np.float64).copy()
            m[1, 3] = y_off if 'left' in name else -y_off
            out[name] = m
        return out

    def _robot_body_poses(
        self,
        base_pose: tuple[float, float, float],
        q_arm: np.ndarray,
        *,
        finger_gap_m: float | None = None,
    ) -> dict[str, np.ndarray]:
        bx, by, byaw = base_pose
        cy, sy = math.cos(float(byaw)), math.sin(float(byaw))
        T_root = np.array([
            [cy, -sy, 0.0, float(bx)],
            [sy,  cy, 0.0, float(by)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        poses = {'base_footprint': T_root}
        for parent, child, arm_idx, t_or_xyz, R_fix, ax in self._fast_joints:
            Tp = poses[parent]
            if arm_idx < 0:
                poses[child] = Tp @ t_or_xyz
            else:
                R_loc = R_fix @ _rodrigues_3x3(ax, float(q_arm[arm_idx]))
                Tc = np.empty((4, 4), dtype=np.float64)
                Tc[:3, :3] = Tp[:3, :3] @ R_loc
                Tc[:3, 3] = Tp[:3, :3] @ t_or_xyz + Tp[:3, 3]
                Tc[3, :] = (0.0, 0.0, 0.0, 1.0)
                poses[child] = Tc
        T6 = poses['xarm_link6']
        for name, offset in self._finger_offsets(finger_gap_m).items():
            poses[name] = T6 @ offset
        return poses

    def link6_world_pose(self, base_pose: tuple[float, float, float], q_arm: np.ndarray) -> np.ndarray:
        return self._robot_body_poses(base_pose, q_arm)['xarm_link6']

    def check_path(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray],
        *,
        exclude_scene_prefixes: tuple[str, ...] = (),
        stage: str = 'path',
        max_step_rad: float = 0.04,
        external_clearance_m: float = 0.005,
        self_clearance_m: float = 0.003,
        check_groups: tuple[str, ...] = ('arm', 'gripper'),
        finger_gap_m: float | None = None,
        held_object: HeldObjectSpec | None = None,
        held_allow_start_support_contact: bool = False,
        support_prefix: str | tuple[str, ...] = ('/World/Scene/Table/Top', '/World/Scene/Shelf/Floor'),
    ) -> ValidationResult:
        """沿关节线性插值路径校验真实 USD OBB 外部净空、非相邻连杆自碰撞及可选被抓物体扫掠碰撞。"""
        start = np.asarray(q_start, dtype=np.float64)
        end = np.asarray(q_end, dtype=np.float64)
        span = float(np.max(np.abs(end - start)))
        n_samples = max(2, int(math.ceil(span / max_step_rad)) + 1)

        scene_check = [
            s for s in self.scene_shapes
            if not any(s['path'].startswith(pref) for pref in exclude_scene_prefixes)
        ]
        # 预计算静态/当前场景物体世界 OBB 及其外接球半径（零误差球体早筛）
        scene_boxes = []
        for s in scene_check:
            wb = world_box(s, scene_body_poses)
            scene_boxes.append((s['path'], wb, float(np.linalg.norm(wb[2]))))

        held_lo = np.asarray(held_object.local_min, dtype=np.float64) if held_object is not None else None
        held_hi = np.asarray(held_object.local_max, dtype=np.float64) if held_object is not None else None
        held_center_local = 0.5 * (held_lo + held_hi) if held_object is not None else None
        held_half_local = 0.5 * (held_hi - held_lo) if held_object is not None else None
        held_rad = float(np.linalg.norm(held_half_local)) if held_object is not None else 0.0
        held_path = f'/HeldObject/{held_object.name}' if held_object is not None else ''

        min_ext = float('inf')
        min_self = float('inf')
        ext_pair = None
        self_pair = None
        self_violated = False
        violated_self_gap = float('inf')
        violated_self_pair = None
        is_near_home_start = float(np.max(np.abs(start - self._q_home_nominal))) < 0.08
        is_near_home_end = float(np.max(np.abs(end - self._q_home_nominal))) < 0.08
        chk_grp_set = set(check_groups)

        for sample_i, q in enumerate(np.linspace(start, end, n_samples)):
            poses = self._robot_body_poses(base_pose, q, finger_gap_m=finger_gap_m)
            # 预计算当前姿态所有机器人 OBB 与外接球半径
            all_r_boxes = []
            for path_r, body_r, grp_r, c_loc, h_loc, rad_r in self._robot_meta:
                mat = poses[body_r]
                wb = (mat[:3, :3] @ c_loc + mat[:3, 3], mat[:3, :3], h_loc)
                all_r_boxes.append((path_r, body_r, grp_r, wb, rad_r))

            for path_a, _, grp_a, box_a, rad_a in all_r_boxes:
                if grp_a not in chk_grp_set:
                    continue
                ca = box_a[0]
                for path_b, box_b, rad_b in scene_boxes:
                    if math.isfinite(min_ext):
                        d = box_b[0] - ca
                        if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b >= min_ext:
                            continue
                    gap = _fast_box_separation(box_a, box_b)
                    if gap < min_ext:
                        min_ext = gap
                        ext_pair = (path_a, path_b)

            # 若携带被抓刚体，校验被抓物体自身随末端扫掠后与顶板/桌板/挡板/其余物体的真实 OBB 净空
            if held_object is not None:
                T_obj_w = poses['xarm_link6'] @ held_object.T_link6_obj
                c_obj = T_obj_w[:3, :3] @ held_center_local + T_obj_w[:3, 3]
                box_obj = (c_obj, T_obj_w[:3, :3], held_half_local)
                support_prefixes = (support_prefix,) if isinstance(support_prefix, str) else tuple(support_prefix)
                for path_b, box_b, rad_b in scene_boxes:
                    if held_allow_start_support_contact and any(path_b.startswith(sp) for sp in support_prefixes) and sample_i < n_samples - 1:
                        continue
                    if math.isfinite(min_ext):
                        d = box_b[0] - c_obj
                        if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - held_rad - rad_b >= min_ext:
                            continue
                    gap = _fast_box_separation(box_obj, box_b)
                    if gap < min_ext:
                        min_ext = gap
                        ext_pair = (held_path, path_b)

            # 选定非相邻连杆自碰撞检查（逐碰撞对独立判断，避免初态 q_home 豁免掩盖其他连杆真实自碰）
            for path_a, body_a, _, box_a, rad_a in all_r_boxes:
                is_tool = body_a in ('xarm_link6', 'xarm_left_finger', 'xarm_right_finger')
                is_mid = body_a in ('xarm_link3', 'xarm_link4', 'xarm_link5')
                if not (is_tool or is_mid):
                    continue
                ca = box_a[0]
                for path_b, body_b, _, box_b, rad_b in all_r_boxes:
                    check_pair = (
                        (is_tool and body_b in ('base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3'))
                        or (is_mid and body_b == 'base_footprint')
                    )
                    if not check_pair:
                        continue
                    is_at_home_endpoint = (
                        (sample_i == 0 and is_near_home_start)
                        or (sample_i >= n_samples - 2 and is_near_home_end and float(np.max(np.abs(q - self._q_home_nominal))) < 0.08)
                    )
                    is_known_home_concavity = (
                        is_at_home_endpoint
                        and body_a in ('xarm_left_finger', 'xarm_right_finger')
                        and path_b == '/World/Robot/base_footprint/collisions'
                    )
                    pair_req = -0.005 if is_known_home_concavity else (0.0 if sample_i == 0 else self_clearance_m)
                    d = box_b[0] - ca
                    sphere_lb = math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b
                    # 只有既不可能刷新 min_self 又严格高于本对安全阈值时才可早筛跳过
                    if sphere_lb >= pair_req and (not math.isfinite(min_self) or sphere_lb >= min_self):
                        if math.isfinite(min_self):
                            continue
                    gap = _fast_box_separation(box_a, box_b)
                    # 记录非豁免对的全局最小净空；若豁免对穿透超过 -5mm 仍计入违规
                    if not is_known_home_concavity or gap < pair_req:
                        if gap < min_self:
                            min_self = gap
                            self_pair = (path_a, path_b)
                    violated_now = (gap <= pair_req) if sample_i == 0 and not is_known_home_concavity else (gap < pair_req)
                    if violated_now:
                        self_violated = True
                        if gap < violated_self_gap:
                            violated_self_gap = gap
                            violated_self_pair = (path_a, path_b)

        ok_ext = (min_ext >= external_clearance_m) if math.isfinite(min_ext) else True
        ok_self = not self_violated
        if self_violated and violated_self_gap < min_self:
            min_self = violated_self_gap
            self_pair = violated_self_pair
        valid = bool(ok_ext and ok_self)
        if not ok_ext:
            reason = f'{stage}_external_collision_risk({min_ext*1000:.1f}mm:{ext_pair})'
        elif not ok_self:
            reason = f'{stage}_self_collision_risk({violated_self_gap*1000:.1f}mm:{violated_self_pair})'
        else:
            reason = 'ok'

        return ValidationResult(
            valid=valid,
            min_external_clearance_m=float(min_ext) if math.isfinite(min_ext) else 10.0,
            min_self_clearance_m=float(min_self) if math.isfinite(min_self) else 10.0,
            closest_external_pair=ext_pair,
            closest_self_pair=self_pair,
            samples_checked=n_samples,
            stage=stage,
            reason=reason,
        )

    def check_waypoint_path(
        self,
        waypoints: list[np.ndarray] | tuple[np.ndarray, ...],
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray],
        *,
        exclude_scene_prefixes: tuple[str, ...] = (),
        stage: str = 'waypoints',
        max_step_rad: float = 0.04,
        external_clearance_m: float = 0.003,
        self_clearance_m: float = 0.003,
        finger_gap_m: float | None = None,
        held_object: HeldObjectSpec | None = None,
        allow_first_segment_support_contact: bool = False,
        early_exit: bool = False,
    ) -> ValidationResult:
        """分段校验多航点连续轨迹（如货架微抬 -> 多步水平抽出 -> 货架外抬升），汇总最小净空与首个失败原因。"""
        if len(waypoints) < 2:
            return ValidationResult(True, 10.0, 10.0, None, None, 0, stage, 'ok')
        min_ext = float('inf')
        min_self = float('inf')
        ext_pair = None
        self_pair = None
        total_samples = 0
        first_fail_reason = ''
        all_ok = True
        for seg_i in range(len(waypoints) - 1):
            v = self.check_path(
                waypoints[seg_i], waypoints[seg_i + 1], base_pose, scene_body_poses,
                exclude_scene_prefixes=exclude_scene_prefixes,
                stage=f'{stage}_seg{seg_i}',
                max_step_rad=max_step_rad,
                external_clearance_m=external_clearance_m,
                self_clearance_m=self_clearance_m,
                finger_gap_m=finger_gap_m,
                held_object=held_object,
                held_allow_start_support_contact=(allow_first_segment_support_contact and seg_i == 0),
            )
            total_samples += v.samples_checked
            if v.min_external_clearance_m < min_ext:
                min_ext = v.min_external_clearance_m
                ext_pair = v.closest_external_pair
            if v.min_self_clearance_m < min_self:
                min_self = v.min_self_clearance_m
                self_pair = v.closest_self_pair
            if not v.valid:
                all_ok = False
                if not first_fail_reason:
                    first_fail_reason = v.reason
                if early_exit:
                    break
        return ValidationResult(
            valid=all_ok,
            min_external_clearance_m=float(min_ext) if math.isfinite(min_ext) else 10.0,
            min_self_clearance_m=float(min_self) if math.isfinite(min_self) else 10.0,
            closest_external_pair=ext_pair,
            closest_self_pair=self_pair,
            samples_checked=total_samples,
            stage=stage,
            reason='ok' if all_ok else first_fail_reason,
        )

    def check_gripper_closing_sweep(
        self,
        q_grasp: np.ndarray,
        base_pose: tuple[float, float, float],
        scene_body_poses: dict[str, np.ndarray],
        *,
        pregrasp_opening_m: float,
        exclude_scene_prefixes: tuple[str, ...] = (),
        external_clearance_m: float = 0.003,
        stage: str = 'closing_sweep',
    ) -> ValidationResult:
        """在闭合位姿 q_grasp 校验平行夹爪闭合扫掠包络（双指外包络 + 两指间闭合腔体）相对非目标邻物/静态结构的净空。

        目的：堵住“预开口双指在外侧未碰、闭合后双指在内侧也未碰，但邻物恰好落入两指之间在闭合瞬间被夹住”的漏检。
        """
        poses = self._robot_body_poses(base_pose, np.asarray(q_grasp, dtype=np.float64), finger_gap_m=pregrasp_opening_m)
        T6 = poses['xarm_link6']
        R6 = T6[:3, :3]
        p6 = T6[:3, 3]

        # 与 parallel_gripper_usd_colliders.json 严格一致的指面几何尺寸
        finger_half_x = 0.01600000
        finger_thick_y = 2.0 * 0.01596467
        finger_half_z = 0.03346467
        sweep_half_y = 0.5 * float(pregrasp_opening_m) + finger_thick_y
        sweep_c_loc = np.array([0.0, 0.0, PARALLEL_FINGER_CENTER_Z_M], dtype=np.float64)
        sweep_h = np.array([finger_half_x, sweep_half_y, finger_half_z], dtype=np.float64)
        sweep_box = (p6 + R6 @ sweep_c_loc, R6, sweep_h)
        sweep_rad = float(np.linalg.norm(sweep_h))

        scene_check = [
            s for s in self.scene_shapes
            if not any(s['path'].startswith(pref) for pref in exclude_scene_prefixes)
        ]
        min_ext = float('inf')
        ext_pair = None
        for s in scene_check:
            wb = world_box(s, scene_body_poses)
            d = wb[0] - sweep_box[0]
            if math.isfinite(min_ext):
                if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - sweep_rad - float(np.linalg.norm(wb[2])) >= min_ext:
                    continue
            gap = _fast_box_separation(sweep_box, wb)
            if gap < min_ext:
                min_ext = gap
                ext_pair = ('/World/Robot/xarm_gripper/closing_sweep', s['path'])

        ok_ext = (min_ext >= external_clearance_m) if math.isfinite(min_ext) else True
        reason = 'ok' if ok_ext else f'{stage}_neighbor_pinch_risk({min_ext*1000:.1f}mm:{ext_pair})'
        return ValidationResult(
            valid=bool(ok_ext),
            min_external_clearance_m=float(min_ext) if math.isfinite(min_ext) else 10.0,
            min_self_clearance_m=10.0,
            closest_external_pair=ext_pair,
            closest_self_pair=None,
            samples_checked=1,
            stage=stage,
            reason=reason,
        )


class GraspPlanner6D:
    """通用 6-DoF 抓取规划器（plan + check_path 接口），支持顶抓/斜抓/侧抓与 180° 平行夹爪对称优化。"""

    def __init__(self, urdf_path=KINEMATICS_URDF, table_height_m: float = 0.50):
        self.ik = FastConstrainedIK(urdf_path=urdf_path)
        self.table_height_m = float(table_height_m)

    def check_geometry_applicable(self, grasp: GraspPose6D) -> tuple[bool, str]:
        """L1 几何适用性筛查：夹持宽度不超开口安全上限、自适应预开口充足、指尖不插入桌面以下。"""
        if grasp.grasp_width_m > MAX_SAFE_GRASP_WIDTH_M:
            return False, f'grasp_width_{grasp.grasp_width_m*1000:.1f}mm_exceeds_{MAX_SAFE_GRASP_WIDTH_M*1000:.0f}mm'
        pre_open = grasp.resolved_pregrasp_opening_m()
        if pre_open < grasp.grasp_width_m + MIN_PREGRASP_OPENING_CLEARANCE_M - 1e-6:
            return (
                False,
                f'pregrasp_opening_{pre_open*1000:.1f}mm_below_width_plus_margin_'
                f'{(grasp.grasp_width_m + MIN_PREGRASP_OPENING_CLEARANCE_M)*1000:.1f}mm',
            )
        tip_z = float(grasp.fingertip_center_w()[2])
        if tip_z < self.table_height_m + 0.006:
            return False, f'fingertip_z_{tip_z:.3f}m_too_close_to_table_{self.table_height_m:.2f}m'
        return True, 'ok'

    def _world_to_arm(self, base_pose: tuple[float, float, float], p_w: np.ndarray, R_w: np.ndarray):
        bx, by, byaw = base_pose
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.ik.p_off
        arm_R = R_root @ self.ik.r_off_mat
        return arm_R.T @ (p_w - arm_p), arm_R.T @ R_w

    def plan(
        self,
        current_q: np.ndarray,
        grasp: GraspPose6D,
        base_pose: tuple[float, float, float],
        *,
        validator: UsdCollisionValidator | None = None,
        scene_body_poses: dict[str, np.ndarray] | None = None,
        target_prim_prefix: str = '',
        target_object_spec=None,
        target_world_pose: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.005,
        approach_clearance_m: float = 0.003,
        extract_clearance_m: float = 0.003,
        early_exit: bool = False,
        allowed_flips: tuple[bool, ...] = (False, True),
        held_object_proxy_source: str | None = None,
        require_held_object_check: bool = False,
        check_closing_sweep: bool = True,
    ) -> TrajectoryPlan:
        """规划 6-DoF 抓取与取出轨迹：
        - retract_mode='vertical'（开放桌面）：transit -> pregrasp -> grasp -> lift
        - retract_mode='shelf_extract'（受限货架）：transit -> pregrasp -> grasp -> micro_lift -> 水平抽出货架 -> 货架外抬升
        若提供 target_object_spec 与 target_world_pose，则在微抬/抽出/抬升全过程校验被抓物体自身扫掠碰撞 + 闭合夹爪宽度。
        """
        app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
        app = app / np.linalg.norm(app)
        eef_grasp_w = grasp.eef_position_w()
        eef_pre_w = eef_grasp_w - app * float(grasp.pregrasp_backoff_m)
        eef_lift_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.lift_height_m)])

        bx, by, byaw = base_pose
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.ik.p_off
        rel = np.asarray(grasp.grasp_center_w) - arm_p
        yaw_seed = float(np.clip(
            math.atan2(rel[1], max(rel[0], 0.05)) - byaw,
            self.ik.limits[0, 0] + 0.08, self.ik.limits[0, 1] - 0.08,
        ))
        seeds = (
            np.array([yaw_seed, -0.30, -1.00, 0.0,  1.15, 0.0]),
            np.array([yaw_seed,  0.20, -1.30, 0.0,  1.05, 0.0]),
            np.array([yaw_seed, -0.15, -0.70, 0.0, -0.45, 0.0]),
            np.array([yaw_seed,  0.15, -1.05, 0.0, -0.55, 0.0]),
            np.array([yaw_seed, -0.45, -0.55, 0.0,  0.35, 0.0]),
            np.array([yaw_seed, -0.05, -0.45, 0.0, -0.40, 0.0]),
        )

        # 仅在允许的 180° 翻转分支中择优（避免选中腕部 D435 支架/掌部发生推挤干涉的翻转方向）
        best_choice = None
        for flip in allowed_flips:
            R_w = grasp.rotation_matrix(flip_180=flip)
            p_g_arm, R_arm = self._world_to_arm(base_pose, eef_grasp_w, R_w)
            p_p_arm, _ = self._world_to_arm(base_pose, eef_pre_w, R_w)

            # 1) 求解 grasp 精确受限 IK（挑最小腕部拧转与最高舒适裕度解）
            q_grasp = None
            best_g_score = -1e9
            for sd in seeds:
                q, ok, pe, re = self.ik.solve(p_g_arm, R_arm, sd)
                if not ok:
                    continue
                margin_deg, s6d = self.ik.metrics_at_tcp(q, grasp.tcp_offset_z_m)
                sc = margin_deg + 80.0 * s6d - 0.25 * (abs(math.degrees(q[3])) + abs(math.degrees(q[5])))
                if sc > best_g_score:
                    best_g_score = sc
                    q_grasp = q
            if q_grasp is None:
                continue

            # 2) 以 q_grasp 为主初值连续求解 pregrasp（保持同一运动学分支，防关节跳变）
            q_pre = None
            for sd in (q_grasp, *seeds):
                q, ok, _, _ = self.ik.solve(p_p_arm, R_arm, sd)
                if ok and float(np.max(np.abs(q - q_grasp))) < 1.3:
                    q_pre = q
                    break
            if q_pre is None:
                continue

            # 3) 按 retract_mode 求解取出轨迹（开放桌面直抬 vs 货架微抬 + 水平抽出 + 货架外抬升）
            q_micro = None
            q_extract_list: list[np.ndarray] = []
            q_lift = None
            if grasp.retract_mode == 'shelf_extract':
                # 3a) 微抬离底板（保持姿态不变）
                eef_micro_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.micro_lift_m)])
                p_m_arm, _ = self._world_to_arm(base_pose, eef_micro_w, R_w)
                q_m, ok_m, _, _ = self.ik.solve(p_m_arm, R_arm, q_grasp)
                if not ok_m or float(np.max(np.abs(q_m - q_grasp))) >= 0.8:
                    continue
                q_micro = q_m

                # 3b) 保持末端姿态与微抬高度不变，沿“水平接近反方向”逐步抽出直至目标物体完全离开货架前沿：
                #     - 正前进入 (azimuth=0°) 时即纯 -X 直线抽出；
                #     - 绕开侧前方遮挡物斜向进入 (azimuth!=0°) 时，沿已验证无障的同一走廊 (-approach_xy) 斜向安全退回！
                cur_tcp_x = float(grasp.grasp_center_w[0])
                target_out_x = min(cur_tcp_x, float(grasp.extract_clear_x_m))
                dx_needed = max(0.0, cur_tcp_x - target_out_x)
                app_xy_norm = math.hypot(float(app[0]), float(app[1]))
                if app_xy_norm > 0.15 and float(app[0]) > 0.10:
                    ux = -float(app[0]) / app_xy_norm
                    uy = -float(app[1]) / app_xy_norm
                    # 限制最大横向偏角不超过 45°，防止过度侧拉超出工作空间
                    path_len = dx_needed / max(abs(ux), 0.70)
                    ext_vec_total = np.array([ux * path_len, uy * path_len, 0.0], dtype=np.float64)
                else:
                    path_len = dx_needed
                    ext_vec_total = np.array([-dx_needed, 0.0, 0.0], dtype=np.float64)
                n_ext = max(1, int(math.ceil(path_len / max(float(grasp.extract_step_m), 0.005))))
                q_prev = q_micro
                ext_ok = True
                for k in range(1, n_ext + 1):
                    frac = k / n_ext
                    eef_k_w = eef_micro_w + ext_vec_total * frac
                    p_k_arm, _ = self._world_to_arm(base_pose, eef_k_w, R_w)
                    q_k, ok_k, _, _ = self.ik.solve(p_k_arm, R_arm, q_prev)
                    if not ok_k or float(np.max(np.abs(q_k - q_prev))) >= 0.45:
                        ext_ok = False
                        break
                    q_extract_list.append(q_k)
                    q_prev = q_k
                if not ext_ok or not q_extract_list:
                    continue

                # 3c) 完全抽出货架后，在货架外侧将物体再抬升至 post_extract_lift_m（与 L6 验收高度严格一致）
                if float(grasp.post_extract_lift_m) > float(grasp.micro_lift_m) + 1e-3:
                    eef_post_w = eef_micro_w + ext_vec_total + np.array([
                        0.0,
                        0.0,
                        float(grasp.post_extract_lift_m) - float(grasp.micro_lift_m),
                    ])
                    p_pl_arm, _ = self._world_to_arm(base_pose, eef_post_w, R_w)
                    q_pl, ok_pl, _, _ = self.ik.solve(p_pl_arm, R_arm, q_prev)
                    if not ok_pl or float(np.max(np.abs(q_pl - q_prev))) >= 1.0:
                        continue
                    q_lift = q_pl
                else:
                    q_lift = q_prev.copy()
            else:
                p_l_arm, _ = self._world_to_arm(base_pose, eef_lift_w, R_w)
                for sd in (q_grasp, *seeds):
                    q, ok, _, _ = self.ik.solve(p_l_arm, R_arm, sd)
                    if ok and float(np.max(np.abs(q - q_grasp))) < 1.3:
                        q_lift = q
                        break
                if q_lift is None:
                    continue

            # 在真实 TCP 处验证 FK 位置/姿态误差
            tcp_p_actual, tcp_R_actual = self.ik.tcp_world_pose(base_pose, q_grasp, grasp.tcp_offset_z_m)
            tcp_pos_err = float(np.linalg.norm(tcp_p_actual - np.asarray(grasp.grasp_center_w)))
            tcp_rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_w @ tcp_R_actual.T))))
            margin_deg, s6d = self.ik.metrics_at_tcp(q_grasp, grasp.tcp_offset_z_m)
            if tcp_pos_err > 0.004 or tcp_rot_err_deg > 2.0:
                continue

            # 构造紧凑前向过渡点 q_transit（面朝目标 q1，最高点 < 0.80m 以兼容货架顶板）：
            # xArm6 上工具 +Z 相对竖直向下 (-Z) 的前倾角 theta = -(q2 + q3 + q5)，
            # 必须按过渡点 (q2, q3) 联动求解 q5，避免把侧抓的负 q_pre[4] 直接拼到高肘上导致腕部朝天。
            q2_tr = math.radians(-55.0)
            q3_tr = math.radians(-60.0)
            theta_pre = -(float(q_pre[1]) + float(q_pre[2]) + float(q_pre[4]))
            theta_tr = float(np.clip(theta_pre, 0.0, math.radians(45.0)))
            q5_tr = -(q2_tr + q3_tr) - theta_tr
            q_transit = np.array([
                float(q_pre[0]),
                q2_tr,
                q3_tr,
                0.0,
                q5_tr,
                float(q_pre[5]),
            ])
            q_transit = np.clip(q_transit, self.ik.limits[:, 0] + 0.05, self.ik.limits[:, 1] - 0.05)

            pre_val = None
            app_val = None
            close_val = None
            ext_val = None
            held_checked = False
            held_src = 'none_unchecked'
            pre_finger_gap_m = grasp.resolved_pregrasp_opening_m()
            if validator is not None and scene_body_poses is not None:
                # L3: current -> transit -> pregrasp（按候选一致预开口宽度检查，避开桌面、顶板和包括目标在内的所有物体）
                v_tr = validator.check_path(
                    current_q, q_transit, base_pose, scene_body_poses,
                    exclude_scene_prefixes=(), stage='transit',
                    external_clearance_m=pregrasp_clearance_m,
                    finger_gap_m=pre_finger_gap_m,
                )
                if early_exit and not v_tr.valid:
                    pre_val = v_tr
                else:
                    v_pre = validator.check_path(
                        q_transit, q_pre, base_pose, scene_body_poses,
                        exclude_scene_prefixes=(), stage='pregrasp',
                        external_clearance_m=pregrasp_clearance_m,
                        finger_gap_m=pre_finger_gap_m,
                    )
                    pre_val = ValidationResult(
                        valid=bool(v_tr.valid and v_pre.valid),
                        min_external_clearance_m=min(v_tr.min_external_clearance_m, v_pre.min_external_clearance_m),
                        min_self_clearance_m=min(v_tr.min_self_clearance_m, v_pre.min_self_clearance_m),
                        closest_external_pair=v_tr.closest_external_pair if v_tr.min_external_clearance_m <= v_pre.min_external_clearance_m else v_pre.closest_external_pair,
                        closest_self_pair=v_tr.closest_self_pair if v_tr.min_self_clearance_m <= v_pre.min_self_clearance_m else v_pre.closest_self_pair,
                        samples_checked=v_tr.samples_checked + v_pre.samples_checked,
                        stage='pregrasp_path',
                        reason='ok' if (v_tr.valid and v_pre.valid) else (v_tr.reason if not v_tr.valid else v_pre.reason),
                    )

                if not (early_exit and not pre_val.valid):
                    # L4a: pregrasp -> grasp（按候选一致预开口宽度检查，仅排除目标物体本身，严查桌板/顶板/挡板）
                    excl = (target_prim_prefix,) if target_prim_prefix else ()
                    v_app = validator.check_path(
                        q_pre, q_grasp, base_pose, scene_body_poses,
                        exclude_scene_prefixes=excl, stage='approach',
                        external_clearance_m=approach_clearance_m,
                        finger_gap_m=pre_finger_gap_m,
                    )

                    if early_exit and not v_app.valid:
                        app_val = v_app
                    else:
                        # L4a+: 闭合扫掠腔体检查（严查邻物或静态结构落入两指之间在闭合瞬间被夹住）
                        if check_closing_sweep:
                            close_val = validator.check_gripper_closing_sweep(
                                q_grasp, base_pose, scene_body_poses,
                                pregrasp_opening_m=pre_finger_gap_m,
                                exclude_scene_prefixes=excl,
                                external_clearance_m=approach_clearance_m,
                                stage='closing_sweep',
                            )
                        else:
                            close_val = ValidationResult(True, 10.0, 10.0, None, None, 0, 'closing_sweep_skipped', 'ok')

                        if early_exit and not close_val.valid:
                            app_val = close_val
                        else:
                            # 构造被抓刚体扫掠 OBB（若调用方提供物体规格与位姿）
                            held_spec = None
                            if target_object_spec is not None and target_world_pose is not None:
                                T_l6 = validator.link6_world_pose(base_pose, q_grasp)
                                held_spec = make_held_object_spec(target_object_spec, T_l6, target_world_pose)
                                held_checked = True
                                held_src = held_object_proxy_source or 'caller_provided'
                            else:
                                held_checked = False
                                held_src = held_object_proxy_source or 'none_unchecked'

                            # L4b: 取出轨迹校验（使用闭合后真实夹持宽度 + 被抓物体自身扫掠碰撞！）
                            if grasp.retract_mode == 'shelf_extract':
                                ret_wps = [q_grasp, q_micro, *q_extract_list, q_lift]
                                ext_val = validator.check_waypoint_path(
                                    ret_wps, base_pose, scene_body_poses,
                                    exclude_scene_prefixes=excl,
                                    stage='shelf_extract',
                                    external_clearance_m=extract_clearance_m,
                                    finger_gap_m=grasp.grasp_width_m,
                                    held_object=held_spec,
                                    allow_first_segment_support_contact=True,
                                    early_exit=early_exit,
                                )
                            else:
                                ext_val = validator.check_path(
                                    q_grasp, q_lift, base_pose, scene_body_poses,
                                    exclude_scene_prefixes=excl,
                                    stage='lift',
                                    external_clearance_m=extract_clearance_m,
                                    finger_gap_m=grasp.grasp_width_m if held_spec is not None else None,
                                    held_object=held_spec,
                                    held_allow_start_support_contact=(held_spec is not None),
                                )

                            if require_held_object_check and not held_checked and ext_val.valid:
                                ext_val = ValidationResult(
                                    valid=False,
                                    min_external_clearance_m=ext_val.min_external_clearance_m,
                                    min_self_clearance_m=ext_val.min_self_clearance_m,
                                    closest_external_pair=ext_val.closest_external_pair,
                                    closest_self_pair=ext_val.closest_self_pair,
                                    samples_checked=ext_val.samples_checked,
                                    stage=ext_val.stage,
                                    reason='held_object_unchecked_missing_spec',
                                )

                            vals_l4 = [v_app, close_val, ext_val]
                            worst_ext_v = min(vals_l4, key=lambda x: x.min_external_clearance_m)
                            worst_self_v = min(vals_l4, key=lambda x: x.min_self_clearance_m)
                            first_bad = next((x for x in vals_l4 if not x.valid), None)
                            app_val = ValidationResult(
                                valid=(first_bad is None),
                                min_external_clearance_m=worst_ext_v.min_external_clearance_m,
                                min_self_clearance_m=worst_self_v.min_self_clearance_m,
                                closest_external_pair=worst_ext_v.closest_external_pair,
                                closest_self_pair=worst_self_v.closest_self_pair,
                                samples_checked=sum(x.samples_checked for x in vals_l4),
                                stage='approach_and_extract' if grasp.retract_mode == 'shelf_extract' else 'approach_and_lift',
                                reason='ok' if first_bad is None else first_bad.reason,
                            )

            plan_cand = TrajectoryPlan(
                valid=bool((pre_val is None or pre_val.valid) and (app_val is None or app_val.valid)),
                reason='ok' if ((pre_val is None or pre_val.valid) and (app_val is None or app_val.valid))
                       else (pre_val.reason if (pre_val is not None and not pre_val.valid) else app_val.reason),
                q_transit=tuple(float(v) for v in q_transit),
                q_pregrasp=tuple(float(v) for v in q_pre),
                q_grasp=tuple(float(v) for v in q_grasp),
                q_lift=tuple(float(v) for v in q_lift),
                flipped_180=flip,
                tcp_pos_err_m=tcp_pos_err,
                tcp_rot_err_deg=tcp_rot_err_deg,
                min_joint_margin_deg=margin_deg,
                sigma_min_6d=s6d,
                pregrasp_validation=pre_val,
                approach_validation=app_val,
                retract_mode=grasp.retract_mode,
                q_micro_lift=tuple(float(v) for v in q_micro) if q_micro is not None else None,
                q_extract_waypoints=tuple(tuple(float(v) for v in qk) for qk in q_extract_list),
                extract_validation=ext_val,
                closing_validation=close_val,
                held_object_checked=held_checked,
                held_object_proxy_source=held_src,
            )
            rank_key = (
                int(plan_cand.valid),
                int(pre_val.valid) if pre_val is not None else 1,
                int(app_val.valid) if app_val is not None else 1,
                margin_deg + 50.0 * s6d,
            )
            if best_choice is None or rank_key > best_choice[0]:
                best_choice = (rank_key, plan_cand)

        if best_choice is None:
            return TrajectoryPlan(
                valid=False, reason='ik_no_comfort_solution',
                q_transit=None, q_pregrasp=None, q_grasp=None, q_lift=None,
                flipped_180=False, tcp_pos_err_m=1.0, tcp_rot_err_deg=180.0,
                min_joint_margin_deg=0.0, sigma_min_6d=0.0,
                retract_mode=grasp.retract_mode,
            )
        return best_choice[1]


def _apply_optional_base_hold(
    runtime,
    base_hold_pose_w: tuple[float, float, float] | None,
    hold_stats: dict[str, float] | None = None,
):
    """若启用电子驻车保持，仅通过冻结 Common Action [vx, vy, wz] 抵消无摩擦轮面因机械臂运动引起的漂移，并可选按步记录峰值/终值误差。"""
    if base_hold_pose_w is None:
        return
    from mobile_manipulator.control.mobile_base_nav import (
        compute_base_hold_velocity_body,
        read_runtime_base_pose_world,
        wrap_angle_rad,
    )
    cur_w = read_runtime_base_pose_world(runtime)
    if hold_stats is not None:
        trans_mm = math.hypot(cur_w[0] - base_hold_pose_w[0], cur_w[1] - base_hold_pose_w[1]) * 1000.0
        yaw_deg = abs(math.degrees(wrap_angle_rad(cur_w[2] - base_hold_pose_w[2])))
        hold_stats['peak_trans_mm'] = max(hold_stats.get('peak_trans_mm', 0.0), trans_mm)
        hold_stats['final_trans_mm'] = trans_mm
        hold_stats['peak_yaw_deg'] = max(hold_stats.get('peak_yaw_deg', 0.0), yaw_deg)
        hold_stats['final_yaw_deg'] = yaw_deg
    cmd = compute_base_hold_velocity_body(cur_w, base_hold_pose_w)
    runtime.base_command = cmd


def _move_arm_tracked(
    runtime,
    q_target,
    *,
    speed: float,
    tol: float = 0.02,
    timeout_s: float = 10.0,
    render: bool = False,
    render_every: int = 1,
    settle_steps: int = 18,
    base_hold_pose_w: tuple[float, float, float] | None = None,
    hold_stats: dict[str, float] | None = None,
):
    """平滑执行关节目标并累计关节运动量（rad）。render_every > 1 时按固定物理步间隔刷新画面，物理仍严格 120 Hz。"""
    q_prev = np.asarray(runtime.actual_arm_q(), dtype=float)
    travel = 0.0
    ticket = runtime.safety_ticket()
    cmd_id = runtime.submit_arm_target(list(q_target), speed=speed, tolerance_rad=tol, timeout_s=timeout_s, ticket=ticket)
    max_steps = int(math.ceil(timeout_s / runtime.dt)) + 30
    stride = max(1, int(render_every))
    for step_i in range(max_steps):
        _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
        do_r = bool(render and (step_i % stride == 0))
        snap = runtime.step(render=do_r)
        if snap is None:
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, 'runtime_stopped', travel
        q_now = np.asarray(runtime.actual_arm_q(), dtype=float)
        travel += float(np.linalg.norm(q_now - q_prev))
        q_prev = q_now
        if runtime.contact_safety.state != 'NORMAL':
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, 'contact_safety_stop', travel
        res = runtime.command_result(cmd_id)
        if res['status'] in ('succeeded', 'target_generated'):
            n_set = max(0, int(settle_steps))
            for j in range(n_set):
                _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
                if runtime.step(render=bool(render and (j % stride == 0 or j == n_set - 1))) is None:
                    if base_hold_pose_w is not None:
                        runtime.stop_base()
                    return False, 'runtime_stopped', travel
                if runtime.contact_safety.state != 'NORMAL':
                    if base_hold_pose_w is not None:
                        runtime.stop_base()
                    return False, 'contact_safety_stop', travel
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return True, 'ok', travel
        if res['status'] in ('cancelled', 'timed_out', 'safety_stopped', 'superseded'):
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, res['status'], travel
    if base_hold_pose_w is not None:
        runtime.stop_base()
    return False, 'timeout', travel


def execute_grasp_6dof(
    runtime,
    planner: GraspPlanner6D,
    validator: UsdCollisionValidator,
    grasp: GraspPose6D,
    *,
    trial_name: str,
    object_name: str,
    angle_label: str,
    base_pose: tuple[float, float, float],
    render: bool = False,
    render_every: int = 1,
    transit_speed: float = 0.85,
    approach_speed: float = 0.35,
    lift_speed: float = 0.35,
    max_obstacle_drift_m: float = 0.03,
    online_planning_mode: bool = False,
    planning_scene_poses: dict[str, np.ndarray] | None = None,
    planning_target_spec=None,
    planning_target_world_pose: np.ndarray | None = None,
    planning_target_prim_prefix: str | None = None,
    precomputed_plan: TrajectoryPlan | None = None,
    hold_base_during_grasp: bool = False,
) -> GraspExecutionReport:
    """在 SimulationRuntime 中按完整 7 层失败漏斗规划并执行真实 PhysX 6-DoF 抓取。

    当 online_planning_mode=True 时严格执行 M2B+ 零真值泄漏隔离：
    - 规划校验器禁止包含任何 /World/Scene/Obj_* 或 /World/Scene/Obs_* 真值 USD 形状；
    - 规划期不读取 runtime.scene.collision_body_poses()、runtime.scene.specs 或 target_obj.data.root_state_w；
    - 真值物体状态仅在物理执行结束后用于客观物理成功率与几何抽出净空评测。
    """
    t_wall0 = time.perf_counter()
    step0 = runtime.steps

    if online_planning_mode and validator.has_dynamic_scene_gt_shapes():
        raise RuntimeError(
            'GT leakage detected: online_planning_mode=True forbids dynamic USD /World/Scene/Obj_* or Obs_* shapes '
            'inside validator. Use UsdCollisionValidator.from_observed_scene(...).'
        )

    # 离线真值基准仅缓存用于物理执行后的客观成败评测（绝不传入在线规划分支）
    target_obj = runtime.scene.objects[object_name]
    eval_target_spec = runtime.scene.specs[object_name]
    target_init = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    other_init = {
        k: obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
        for k, obj in runtime.scene.objects.items()
        if k != object_name and float(obj.data.root_state_w[0, 0]) > -1.0
    }

    pre_open_m = grasp.resolved_pregrasp_opening_m()
    pre_open_cmd = grasp.pregrasp_gripper_command()
    report = GraspExecutionReport(
        trial_name=trial_name,
        object_name=object_name,
        angle_label=angle_label,
        base_pose=tuple(float(v) for v in base_pose),
        target_pos_init=tuple(float(v) for v in target_init),
        pregrasp_opening_m=round(pre_open_m, 5),
        pregrasp_gripper_cmd=round(pre_open_cmd, 4),
        retract_mode=grasp.retract_mode,
    )

    hold_stats: dict[str, float] | None = {} if hold_base_during_grasp else None

    def _finish(
        stage: str,
        reason: str,
        *,
        planning_collision_rejected: bool = False,
        physical_collision: bool = False,
    ) -> GraspExecutionReport:
        report.failure_stage = stage
        report.reason = reason
        report.planning_collision_rejected = bool(planning_collision_rejected)
        if report.executed:
            report.physical_grasp_success = bool(report.success)
            report.physical_collision = bool(physical_collision)
        else:
            report.physical_grasp_success = None
            report.physical_collision = None
        if hold_stats is not None and 'peak_trans_mm' in hold_stats:
            report.base_hold_peak_trans_mm = round(float(hold_stats['peak_trans_mm']), 3)
            report.base_hold_final_trans_mm = round(float(hold_stats['final_trans_mm']), 3)
            report.base_hold_peak_yaw_deg = round(float(hold_stats['peak_yaw_deg']), 3)
            report.base_hold_final_yaw_deg = round(float(hold_stats['final_yaw_deg']), 3)
        report.sim_duration_s = round((runtime.steps - step0) * runtime.dt, 3)
        report.wall_duration_s = round(time.perf_counter() - t_wall0, 3)
        return report

    # === L1: 抓取几何适用性 ===
    l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
    report.L1_geometry_applicable = l1_ok
    if not l1_ok:
        return _finish('L1_geometry_applicable', l1_reason)

    # === L2 / L3 / L4: 精确受限 IK + 碰撞规划（在线模式严格隔离仿真真值） ===
    if precomputed_plan is not None:
        plan = precomputed_plan
    elif online_planning_mode:
        cur_q = np.asarray(runtime.actual_arm_q(), dtype=float)
        plan = planner.plan(
            cur_q, grasp, base_pose,
            validator=validator,
            scene_body_poses=dict(planning_scene_poses or {}),
            target_prim_prefix=planning_target_prim_prefix or '',
            target_object_spec=planning_target_spec,
            target_world_pose=planning_target_world_pose,
        )
    else:
        cur_q = np.asarray(runtime.actual_arm_q(), dtype=float)
        scene_poses = runtime.scene.collision_body_poses()
        target_prefix = eval_target_spec.prim_path
        target_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
        target_world_T = pose_matrix(target_st[:3], target_st[3:7])
        plan = planner.plan(
            cur_q, grasp, base_pose,
            validator=validator,
            scene_body_poses=scene_poses,
            target_prim_prefix=target_prefix,
            target_object_spec=eval_target_spec,
            target_world_pose=target_world_T,
        )
    if plan.q_grasp is None:
        return _finish('L2_ik_feasible', plan.reason)

    report.L2_ik_feasible = True
    report.tcp_offset_z_m = round(float(grasp.tcp_offset_z_m), 5)
    report.flipped_180 = bool(plan.flipped_180)
    report.tcp_ik_pos_err_mm = round(plan.tcp_pos_err_m * 1000.0, 2)
    report.tcp_ik_rot_err_deg = round(plan.tcp_rot_err_deg, 2)
    report.min_joint_margin_deg = round(plan.min_joint_margin_deg, 2)
    report.sigma_min_6d = round(plan.sigma_min_6d, 4)

    if plan.pregrasp_validation is not None:
        report.min_pregrasp_clearance_m = round(plan.pregrasp_validation.min_external_clearance_m, 4)
        report.L3_pregrasp_path_clear = plan.pregrasp_validation.valid
    else:
        report.L3_pregrasp_path_clear = True
    if not report.L3_pregrasp_path_clear:
        return _finish('L3_pregrasp_path_clear', plan.pregrasp_validation.reason, planning_collision_rejected=True)

    if plan.approach_validation is not None:
        report.min_approach_clearance_m = round(plan.approach_validation.min_external_clearance_m, 4)
        report.L4_approach_path_clear = plan.approach_validation.valid
    else:
        report.L4_approach_path_clear = True
    if not report.L4_approach_path_clear:
        return _finish('L4_approach_path_clear', plan.approach_validation.reason, planning_collision_rejected=True)

    report.planning_feasible = True
    report.executed = True

    # === 真实物理执行 ===
    stride = max(1, int(render_every))
    hold_pose = tuple(float(v) for v in base_pose) if hold_base_during_grasp else None

    # 1) 按与候选生成/路径规划严格一致的预开口指令张开夹爪；超时未到位则显式记录执行失败
    runtime.submit_gripper_target(pre_open_cmd)
    pre_open_reached = False
    for step_i in range(150):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0))) is None:
            return _finish('L3_pregrasp_path_clear', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L3_pregrasp_path_clear', 'exec_pregrasp_opening_contact_safety_stop', physical_collision=True)
        if abs(runtime.actual_gripper_opening() - pre_open_cmd) < 0.03:
            pre_open_reached = True
            break
    if not pre_open_reached:
        act_g = float(runtime.actual_gripper_opening())
        return _finish(
            'L3_pregrasp_path_clear',
            f'exec_pregrasp_opening_timeout(actual_g={act_g:.3f},target_g={pre_open_cmd:.3f})',
        )

    # 2) transit -> pregrasp
    ok, reason, tr = _move_arm_tracked(runtime, plan.q_transit, speed=transit_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    report.arm_joint_travel_rad += tr
    if not ok:
        return _finish('L3_pregrasp_path_clear', f'exec_transit_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    ok, reason, tr = _move_arm_tracked(runtime, plan.q_pregrasp, speed=transit_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    report.arm_joint_travel_rad += tr
    if not ok:
        return _finish('L3_pregrasp_path_clear', f'exec_pregrasp_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    # 3) pregrasp -> grasp（慢速接近）
    ok, reason, tr = _move_arm_tracked(runtime, plan.q_grasp, speed=approach_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    report.arm_joint_travel_rad += tr
    if not ok:
        return _finish('L4_approach_path_clear', f'exec_approach_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    # 记录到达抓取位时的真实末端跟踪误差（实际关节 FK vs 目标抓取中心）
    q_arrived = np.asarray(runtime.actual_arm_q(), dtype=float)
    actual_tcp, _ = planner.ik.tcp_world_pose(base_pose, q_arrived, grasp.tcp_offset_z_m)
    report.actual_tcp_tracking_err_mm = round(float(np.linalg.norm(actual_tcp - np.asarray(grasp.grasp_center_w))) * 1000.0, 2)

    # 4) 闭合夹爪并保持 1.5 s 建立稳定摩擦力（L5）
    runtime.submit_gripper_target(0.0)
    for step_i in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0 or step_i == 179))) is None:
            return _finish('L5_contact_established', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L5_contact_established', 'close_contact_safety_stop', physical_collision=True)

    # 检查闭合时夹爪是否实际夹住物体（若闭合至完全闭死 < 0.06 则说明夹空；若目标飞走 > 8cm 则碰飞）
    target_after_close = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    close_drift_xy = float(np.linalg.norm(target_after_close[:2] - target_init[:2]))
    opening_after_close = float(runtime.actual_gripper_opening())
    if close_drift_xy > 0.08:
        return _finish('L5_contact_established', f'target_knocked_during_close(drift={close_drift_xy*1000:.1f}mm)')
    if opening_after_close < 0.06:
        return _finish('L5_contact_established', f'gripper_closed_empty(opening={opening_after_close:.3f})')
    report.L5_contact_established = True

    # 5) 取出与抬升（L6）：开放桌面直接竖直抬升；货架模式执行 微抬 -> 水平抽出货架 -> 货架外抬升
    min_ext_clr = float(grasp.shelf_extract_min_clearance_m)
    if plan.retract_mode == 'shelf_extract' and plan.q_micro_lift is not None and plan.q_extract_waypoints:
        ok, reason, tr = _move_arm_tracked(runtime, plan.q_micro_lift, speed=lift_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish('L6_lift_achieved', f'exec_micro_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))

        # 沿水平抽出航点平滑拉出货架（中间航点短沉降防卡顿，末航点完整沉降）
        n_wp = len(plan.q_extract_waypoints)
        for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
            ok, reason, tr = _move_arm_tracked(
                runtime, q_wp, speed=lift_speed, render=render, render_every=stride,
                settle_steps=18 if wp_i == n_wp - 1 else 4,
                base_hold_pose_w=hold_pose,
                hold_stats=hold_stats,
            )
            report.arm_joint_travel_rad += tr
            if not ok:
                return _finish('L6_lift_achieved', f'exec_extract_{wp_i}_{reason}', physical_collision=(reason == 'contact_safety_stop'))

        # 检查点 1（抽出结束、外抬之前）：按物体实际 3D 姿态与几何包络最远 +X 点检验是否完全离开货架前沿
        ext_state = target_obj.data.root_state_w[0].detach().cpu().numpy().copy()
        ext_max_x = object_world_max_x(eval_target_spec, ext_state[:3], ext_state[3:7])
        ext_clr = float(grasp.shelf_front_edge_x) - ext_max_x
        report.extracted_end_x_m = round(float(ext_state[0]), 4)
        report.extracted_end_max_x_m = round(ext_max_x, 4)
        report.extracted_end_clearance_m = round(ext_clr, 4)
        ext_ok_now = (ext_clr > 0.0) if min_ext_clr <= 0.0 else (ext_clr >= min_ext_clr)
        if not ext_ok_now:
            return _finish(
                'L6_lift_achieved',
                f'not_fully_extracted_at_extract_end(max_x={ext_max_x:.4f}m,clr={ext_clr*1000:+.1f}mm)',
            )

        if plan.q_lift is not None and not np.allclose(plan.q_lift, plan.q_extract_waypoints[-1], atol=1e-3):
            ok, reason, tr = _move_arm_tracked(runtime, plan.q_lift, speed=lift_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
            report.arm_joint_travel_rad += tr
            if not ok:
                return _finish('L6_lift_achieved', f'exec_post_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))
    else:
        ok, reason, tr = _move_arm_tracked(runtime, plan.q_lift, speed=lift_speed, render=render, render_every=stride, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
        report.arm_joint_travel_rad += tr
        if not ok:
            return _finish('L6_lift_achieved', f'exec_lift_{reason}', physical_collision=(reason == 'contact_safety_stop'))

    target_after_lift = target_obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
    lift_dz = float(target_after_lift[2] - target_init[2])
    report.lift_peak_dz_m = round(lift_dz, 4)
    if plan.retract_mode == 'shelf_extract' and float(grasp.post_extract_lift_m) < LIFT_SUCCESS_MIN_DZ_M:
        min_dz_req = max(0.025, float(grasp.micro_lift_m) - 0.01)
    else:
        min_dz_req = LIFT_SUCCESS_MIN_DZ_M
    if lift_dz < min_dz_req:
        return _finish('L6_lift_achieved', f'insufficient_lift(dz={lift_dz*100:.1f}cm<{min_dz_req*100:.1f}cm)')
    report.L6_lift_achieved = True

    # 6) 稳定悬停保持 2.0 s（240 物理步，全程不得滑落低于要求高度）（L7）
    hold_steps = int(round(HOLD_SUCCESS_DURATION_S / runtime.dt))
    min_dz = lift_dz
    for step_i in range(hold_steps):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        if runtime.step(render=bool(render and (step_i % stride == 0 or step_i == hold_steps - 1))) is None:
            return _finish('L7_hold_stable_2s', 'runtime_stopped')
        if runtime.contact_safety.state != 'NORMAL':
            return _finish('L7_hold_stable_2s', 'hold_contact_safety_stop', physical_collision=True)
        cur_z = float(target_obj.data.root_state_w[0, 2].detach().cpu())
        dz = cur_z - float(target_init[2])
        min_dz = min(min_dz, dz)
        report.lift_peak_dz_m = round(max(report.lift_peak_dz_m, dz), 4)
    if hold_pose is not None:
        # 末步结束后补采一次最终驻车相对误差并停止底盘速度指令
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.stop_base()

    final_state = target_obj.data.root_state_w[0].detach().cpu().numpy().copy()
    final_pos = final_state[:3]
    final_dz = float(final_pos[2]) - float(target_init[2])
    report.hold_min_dz_m = round(min_dz, 4)
    report.hold_final_dz_m = round(final_dz, 4)
    report.extracted_final_x_m = round(float(final_pos[0]), 4)

    # 检查点 2（悬停结束）：货架模式下再次按实际 3D 姿态与几何包络最远 +X 点确认未回摆进入货架前沿
    if plan.retract_mode == 'shelf_extract':
        hold_max_x = object_world_max_x(eval_target_spec, final_state[:3], final_state[3:7])
        hold_clr = float(grasp.shelf_front_edge_x) - hold_max_x
        report.hold_end_max_x_m = round(hold_max_x, 4)
        report.hold_end_clearance_m = round(hold_clr, 4)

    # 核查其余非目标物体/障碍物是否被扰动
    max_obs_drift = 0.0
    for k, p0 in other_init.items():
        p1 = runtime.scene.objects[k].data.root_state_w[0, :3].detach().cpu().numpy()
        max_obs_drift = max(max_obs_drift, float(np.linalg.norm(p1 - p0)))
    report.obstacle_max_drift_m = round(max_obs_drift, 4)
    report.arm_joint_travel_rad = round(report.arm_joint_travel_rad, 3)

    if max_obs_drift > max_obstacle_drift_m:
        return _finish('L7_hold_stable_2s', f'obstacle_disturbed({max_obs_drift*1000:.1f}mm)', physical_collision=True)
    if min_dz < min_dz_req:
        return _finish('L7_hold_stable_2s', f'slipped_during_2s_hold(min_dz={min_dz*100:.1f}cm<{min_dz_req*100:.1f}cm)')
    if plan.retract_mode == 'shelf_extract':
        hold_ok_now = (report.hold_end_clearance_m > 0.0) if min_ext_clr <= 0.0 else (report.hold_end_clearance_m >= min_ext_clr)
        if not hold_ok_now:
            return _finish(
                'L7_hold_stable_2s',
                f'not_fully_extracted_at_hold_end(max_x={report.hold_end_max_x_m:.4f}m,clr={report.hold_end_clearance_m*1000:+.1f}mm)',
            )

    report.L7_hold_stable_2s = True
    report.success = True
    return _finish(
        'PASS',
        'full_physics_shelf_extract_2s_hold_success' if plan.retract_mode == 'shelf_extract' else 'full_physics_grasp_2s_hold_success',
    )
