"""全平台共享的抓取位姿、持物扫掠、碰撞校验、轨迹规划与物理执行报告数据结构。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGERTIP_Z_FROM_EEF_M,
    PARALLEL_FINGER_MAX_GAP_M,
    gripper_command_to_gap,
    gripper_gap_to_command,
)
from .math_utils import build_grasp_rotation, pose_matrix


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
    """轨迹碰撞校验结果（接口与 MoveIt/cuRobo 兼容）。"""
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
