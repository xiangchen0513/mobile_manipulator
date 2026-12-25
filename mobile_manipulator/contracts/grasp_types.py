"""全平台共享的抓取位姿、持物扫掠、碰撞校验、轨迹规划与物理执行报告数据结构。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any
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


VALID_RETRACT_MODES: tuple[str, ...] = ('vertical', 'shelf_extract')


@dataclass(frozen=True)
class TrajectoryPlan:
    """6-DoF 抓取规划输出（含高精度 TCP 误差、6D 雅可比质量指标、分阶段诊断与核验完整性标志）。"""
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
    # R3.2 / R3.3 新增诊断与核验完整性字段（均有向后兼容默认值）
    failure_stage_detail: str = ''
    flip_diagnostics: tuple[dict[str, Any], ...] = ()
    kinematic_plan_generated: bool | None = None
    validations_complete: bool | None = None
    validations_passed: bool | None = None
    independent_audit_valid: bool | None = None
    eligible_for_execution: bool | None = None


def _is_finite_q6(q: tuple[float, ...] | None) -> bool:
    if q is None or len(q) != 6:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in q)


def assess_trajectory_plan_completeness(
    plan: TrajectoryPlan,
    *,
    require_held_object_check: bool = True,
    require_closing_sweep: bool = True,
) -> dict[str, Any]:
    """显式区分轨迹是否生成、几何核验是否完整、核验是否通过、持物是否检查与执行资格。

    严禁把 `None`（未核验）或主动跳过的 `closing_sweep_skipped` 误判为独立核验通过。
    """
    blocking: list[str] = []
    if plan.retract_mode not in VALID_RETRACT_MODES:
        blocking.append(f'invalid_retract_mode:{plan.retract_mode}')

    base_segs_ok = (
        _is_finite_q6(plan.q_transit)
        and _is_finite_q6(plan.q_pregrasp)
        and _is_finite_q6(plan.q_grasp)
        and _is_finite_q6(plan.q_lift)
    )
    if not base_segs_ok:
        blocking.append('missing_or_nonfinite_core_waypoints')

    shelf_segs_ok = True
    if plan.retract_mode == 'shelf_extract':
        if not _is_finite_q6(plan.q_micro_lift):
            shelf_segs_ok = False
            blocking.append('shelf_extract_missing_q_micro_lift')
        if not plan.q_extract_waypoints or not all(_is_finite_q6(wp) for wp in plan.q_extract_waypoints):
            shelf_segs_ok = False
            blocking.append('shelf_extract_missing_q_extract_waypoints')

    kinematic_ok = bool(plan.retract_mode in VALID_RETRACT_MODES and base_segs_ok and shelf_segs_ok)

    pre_v = plan.pregrasp_validation
    app_v = plan.approach_validation
    cls_v = plan.closing_validation
    ext_v = plan.extract_validation

    pre_present = pre_v is not None
    app_present = app_v is not None
    ext_present = ext_v is not None
    cls_skipped = (
        cls_v is None
        or str(cls_v.stage) == 'closing_sweep_skipped'
        or str(cls_v.reason) == 'closing_sweep_skipped'
        or int(cls_v.samples_checked) <= 0
    )
    cls_present = not cls_skipped

    if not pre_present:
        blocking.append('pregrasp_validation_missing')
    elif not pre_v.valid:
        blocking.append(f'pregrasp_validation_failed:{pre_v.reason}')

    if not app_present:
        blocking.append('approach_validation_missing')
    elif not app_v.valid:
        blocking.append(f'approach_validation_failed:{app_v.reason}')

    if require_closing_sweep:
        if not cls_present:
            blocking.append('closing_validation_missing_or_skipped')
        elif cls_v is not None and not cls_v.valid:
            blocking.append(f'closing_validation_failed:{cls_v.reason}')

    if not ext_present:
        blocking.append('extract_validation_missing')
    elif not ext_v.valid:
        blocking.append(f'extract_validation_failed:{ext_v.reason}')

    held_ok = bool(plan.held_object_checked)
    if require_held_object_check and not held_ok:
        blocking.append('held_object_unchecked')

    req_vals_complete = bool(
        pre_present
        and app_present
        and ext_present
        and (cls_present if require_closing_sweep else True)
    )
    req_vals_passed = bool(
        req_vals_complete
        and pre_v is not None and pre_v.valid
        and app_v is not None and app_v.valid
        and ext_v is not None and ext_v.valid
        and ((cls_v is not None and cls_v.valid) if require_closing_sweep else True)
    )
    # 独立核验通过与执行资格均强制要求：运动学完整 + 全部必需校验存在且通过 + 持物检查已完成（当要求时）+ plan.valid
    independent_audit_ok = bool(
        kinematic_ok
        and req_vals_complete
        and req_vals_passed
        and (held_ok if require_held_object_check else True)
        and bool(plan.valid)
    )
    eligible_exec = bool(
        independent_audit_ok
        and cls_present
        and cls_v is not None and cls_v.valid
        and held_ok
    )

    if not pre_present and not app_present and not ext_present and kinematic_ok:
        mode = 'kinematic_only_unverified'
    elif independent_audit_ok:
        mode = 'complete_verified'
    else:
        mode = 'incomplete_or_failed'

    return {
        'mode': mode,
        'kinematic_plan_generated': kinematic_ok,
        'required_segments_complete': bool(base_segs_ok and shelf_segs_ok),
        'required_validations_complete': req_vals_complete,
        'required_validations_passed': req_vals_passed,
        'closing_validation_checked': cls_present,
        'held_object_checked': held_ok,
        'independent_audit_valid': independent_audit_ok,
        'eligible_for_execution': eligible_exec,
        'blocking_reasons': blocking,
    }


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
