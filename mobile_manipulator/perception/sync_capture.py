"""18A 机器人状态与相机严格同步采集器及 NPZ 回读完整性校验（零 Isaac 导入依赖，纯 CPU 可测）。

设计原则与安全不变量（覆盖 exp17 复核全部 4 项新增反例与 exp18 落盘回读防篡改要求）：
1. 明确分列三层独立判定（严禁混为一谈）：
   - `time_pose_sync_verified`（时间与运动学姿态同步）：先验采样/读取时刻有限性再换算步数（NaN/Inf 不抛异常、给出可归档拒绝原因），
     验证同步零滞后、同 `reset_generation`、非旧帧、递增 `frame_id` 与时间戳、关节顺序与弧度制、`q_capture==q_read`、
     底盘水平姿态、双指开度单位一致性与 FK-相机外参同步；
   - `observation_usable`（观测可用性）：验证 RGB/深度/掩膜形状、`K` 与 `SE(3)` 外参、米制深度单位、有效深度像素数 `>= min_valid_depth_pixels`
     （全 False 深度必拒 `observation_usable=False`），以及运动前后传感器确有新图像输出；
   - `eligible_as_trusted_planning_start`（可信规划起点资格）：须同时满足 `time_pose_sync_verified=True`、`observation_usable=True`、
     `robot_state['valid'] is True`、`robot_state['ready'] is True`、`contact_safety` 为字典且 `state == 'NORMAL'`（缺失/UNKNOWN/STOP 全拒）、
     双指实测米制开度（不以归一化反馈或指令替代）与六轴舒适限位；
2. 禁止混淆归一化夹爪反馈与米制内净空：
   - 仅当 `xarm_parallel_left_joint` 与 `xarm_parallel_right_joint` 均实测存在时标记 `is_dual_finger_measured=True`，
     按 `gap_m = 0.002 + q_left + q_right` 换算并记录原始双指关节角与可选刚体位姿交叉核验误差；
3. 落盘 NPZ 与回读强绑定（`exp18a_synchronized_observation_v2`）：
   - 序列化时写入原始数组哈希表 `array_fingerprints`、`sync_arrays_binding_sha256` 与 `sync_record_sha256`；
   - 回读校验器 `verify_synchronized_frame_npz_roundtrip()` 从原始数组重算全部哈希并重新调用 `validate_synchronized_frame_bundle()`，
     变更任意单字段、交换两帧元数据、丢失同步信息或将失败帧改为成功，均立即拦截为 `roundtrip_verified=False` 且禁入可信规划。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import (
    FINGER_HALF_Y_M,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
)
from mobile_manipulator.kinematics.chain import get_joint_limits_rad
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    check_camera_kinematics_sync,
)

LEFT_FINGER_JOINT_NAME = 'xarm_parallel_left_joint'
RIGHT_FINGER_JOINT_NAME = 'xarm_parallel_right_joint'
SYNC_OBSERVATION_SCHEMA = 'exp18a_synchronized_observation_v2'

_SYNC_ARRAY_KEYS_FOR_BINDING: tuple[str, ...] = (
    'rgb',
    'depth_m',
    'valid_depth',
    'K',
    'T_world_optical',
    'robot_q_at_capture',
    'q_view_actual',
    'actual_base_pose_w',
    'base_pose_w',
    'sample_timestamp_sim_s',
    'read_timestamp_sim_s',
    'gripper_raw_feedback_normalized',
    'gripper_opening_m',
    'gripper_left_joint_m',
    'gripper_right_joint_m',
    'arm_joint_names',
    'frame_key',
    'robot_state_valid',
    'robot_state_ready',
    'contact_safety_state',
)

_SYNC_MARKER_NPZ_KEYS: frozenset[str] = frozenset({
    'sync_meta_json',
    'sync_arrays_binding_sha256',
    'actual_base_pose_w',
    'robot_q_at_capture',
    'sample_timestamp_sim_s',
    'read_timestamp_sim_s',
    'gripper_opening_m',
    'gripper_left_joint_m',
    'gripper_right_joint_m',
    'frame_key',
    'robot_state_valid',
    'robot_state_ready',
    'contact_safety_state',
})


def _sha256_canonical_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _sha256_ndarray(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode('ascii'))
    h.update(b'|')
    h.update(str(a.shape).encode('ascii'))
    h.update(b'|')
    h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class SyncCaptureConfig:
    """18A 同步采集与回读校验阈值（严格零放宽）。"""

    dt_s: float = 1.0 / 120.0
    max_sample_read_lag_s: float = 0.002  # < 0.25 * dt (dt=8.33ms), 1 步延迟必拦
    max_capture_read_arm_diff_rad: float = 1e-4
    max_sync_pos_err_m: float = 0.005
    max_sync_rot_err_deg: float = 0.50
    max_base_tilt_deg: float = 2.0
    max_gripper_norm_vs_joint_err: float = 0.02
    max_body_vs_joint_gap_err_m: float = 0.003
    max_left_right_asymmetry_m: float = 0.004
    depth_min_m: float = 0.05
    depth_max_m: float = 2.50
    min_valid_depth_pixels: int = 100
    require_dual_finger_for_trusted_start: bool = True
    require_comfort_limits_for_trusted_start: bool = True
    comfort_limit_tol_rad: float = 1e-4

    def to_dict(self) -> dict[str, Any]:
        return {
            'dt_s': float(self.dt_s),
            'max_sample_read_lag_s': float(self.max_sample_read_lag_s),
            'max_capture_read_arm_diff_rad': float(self.max_capture_read_arm_diff_rad),
            'max_sync_pos_err_m': float(self.max_sync_pos_err_m),
            'max_sync_rot_err_deg': float(self.max_sync_rot_err_deg),
            'max_base_tilt_deg': float(self.max_base_tilt_deg),
            'max_gripper_norm_vs_joint_err': float(self.max_gripper_norm_vs_joint_err),
            'max_body_vs_joint_gap_err_m': float(self.max_body_vs_joint_gap_err_m),
            'max_left_right_asymmetry_m': float(self.max_left_right_asymmetry_m),
            'depth_min_m': float(self.depth_min_m),
            'depth_max_m': float(self.depth_max_m),
            'min_valid_depth_pixels': int(self.min_valid_depth_pixels),
            'require_dual_finger_for_trusted_start': bool(self.require_dual_finger_for_trusted_start),
            'require_comfort_limits_for_trusted_start': bool(self.require_comfort_limits_for_trusted_start),
            'comfort_limit_tol_rad': float(self.comfort_limit_tol_rad),
        }


def _extract_planar_base_pose(
    pos_w: Sequence[float],
    quat_wxyz: Sequence[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    p = np.asarray(pos_w, dtype=np.float64).reshape(3)
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    nrm = float(np.linalg.norm(q))
    if not np.isfinite(p).all() or not np.isfinite(q).all() or nrm < 1e-6:
        raise ValueError('Non-finite or zero-norm base pose/quaternion')
    q = q / nrm
    rpy = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler('xyz')
    return (float(p[0]), float(p[1]), float(rpy[2])), (float(rpy[0]), float(rpy[1]), float(rpy[2]))


def compute_gripper_metric_gap(
    *,
    gripper_raw_feedback_normalized: float | None,
    joint_names: Sequence[str] | None = None,
    joint_positions: Sequence[float] | None = None,
    body_poses_world: Mapping[str, np.ndarray] | None = None,
    explicit_opening_m_override: float | None = None,
    config: SyncCaptureConfig | None = None,
) -> dict[str, Any]:
    """将原始归一化反馈、双指实测关节与可选刚体位姿统一换算为米制内净空，并检出单位混淆。

    规则：
    - `gripper_raw_feedback_normalized` 严格视作无量纲归一化值，绝不直接写入 `gripper_opening_m`；
    - 优先由 `xarm_parallel_left_joint` 与 `xarm_parallel_right_joint` 实测关节求和加最小缝隙 `0.002 m`；
    - 若缺少双指任一实测关节，明确降级为 `single_driver_normalized_estimate` 或 `unknown`，
      绝不将单指估计标为 `dual_finger_measured_joints`。
    """
    cfg = config if config is not None else SyncCaptureConfig()
    errors: list[str] = []
    warnings: list[str] = []

    raw_norm: float | None = None
    if gripper_raw_feedback_normalized is None:
        errors.append('missing_gripper_raw_feedback_normalized')
    else:
        try:
            val = float(gripper_raw_feedback_normalized)
        except (TypeError, ValueError):
            val = float('nan')
        if not math.isfinite(val):
            errors.append('nonfinite_gripper_raw_feedback_normalized')
        else:
            raw_norm = val
            if val < -0.15 or val > 1.15:
                errors.append(f'gripper_raw_feedback_out_of_normalized_range({val:.5f})')

    jmap: dict[str, float] = {}
    if joint_names is not None and joint_positions is not None:
        if len(joint_names) != len(joint_positions):
            errors.append(f'joint_names_len_mismatch({len(joint_names)}!={len(joint_positions)})')
        else:
            for nm, qv in zip(joint_names, joint_positions):
                try:
                    fv = float(qv)
                except (TypeError, ValueError):
                    fv = float('nan')
                if math.isfinite(fv):
                    jmap[str(nm)] = fv

    q_left = jmap.get(LEFT_FINGER_JOINT_NAME)
    q_right = jmap.get(RIGHT_FINGER_JOINT_NAME)

    for jn, qv in ((LEFT_FINGER_JOINT_NAME, q_left), (RIGHT_FINGER_JOINT_NAME, q_right)):
        if qv is not None and (qv < -0.005 or qv > PARALLEL_FINGER_Q_MAX_M + 0.010):
            errors.append(f'gripper_joint_unit_confusion_or_oob({jn}={qv:.5f}m,max={PARALLEL_FINGER_Q_MAX_M})')

    single_driver_est_m: float | None = None
    if raw_norm is not None:
        single_driver_est_m = float(PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M * raw_norm)

    dual_joint_gap_m: float | None = None
    asymmetry_mm: float | None = None
    dual_vs_single_err_mm: float | None = None
    if q_left is not None and q_right is not None:
        dual_joint_gap_m = float(PARALLEL_FINGER_MIN_GAP_M + q_left + q_right)
        asymmetry_mm = round(abs(q_left - q_right) * 1000.0, 4)
        if abs(q_left - q_right) > float(cfg.max_left_right_asymmetry_m):
            warnings.append(f'finger_left_right_asymmetry_high({asymmetry_mm}mm)')
        if raw_norm is not None:
            expected_norm_from_left = q_left / PARALLEL_FINGER_Q_MAX_M
            norm_err = abs(raw_norm - expected_norm_from_left)
            if norm_err > float(cfg.max_gripper_norm_vs_joint_err):
                errors.append(
                    f'gripper_unit_confusion_norm_vs_left_joint(raw_norm={raw_norm:.5f},'
                    f'expected_from_q_left={expected_norm_from_left:.5f})'
                )
        if single_driver_est_m is not None:
            dual_vs_single_err_mm = round((dual_joint_gap_m - single_driver_est_m) * 1000.0, 4)

    body_geom_gap_m: float | None = None
    body_vs_joint_err_mm: float | None = None
    if isinstance(body_poses_world, Mapping):
        T_l6 = body_poses_world.get('xarm_link6')
        T_lf = body_poses_world.get('xarm_left_finger')
        T_rf = body_poses_world.get('xarm_right_finger')
        if T_l6 is not None and T_lf is not None and T_rf is not None:
            T_l6_a = np.asarray(T_l6, dtype=np.float64).reshape(4, 4)
            p_lf = np.asarray(T_lf, dtype=np.float64).reshape(4, 4)[:3, 3]
            p_rf = np.asarray(T_rf, dtype=np.float64).reshape(4, 4)[:3, 3]
            y_axis_l6 = T_l6_a[:3, 1]
            center_sep_m = float(np.dot(p_lf - p_rf, y_axis_l6))
            body_geom_gap_m = float(center_sep_m - 2.0 * FINGER_HALF_Y_M)
            if dual_joint_gap_m is not None:
                body_vs_joint_err_mm = round((body_geom_gap_m - dual_joint_gap_m) * 1000.0, 4)
                if abs(body_geom_gap_m - dual_joint_gap_m) > float(cfg.max_body_vs_joint_gap_err_m):
                    errors.append(
                        f'gripper_body_geom_vs_dual_joint_mismatch(geom={body_geom_gap_m*1000:.2f}mm,'
                        f'joint={dual_joint_gap_m*1000:.2f}mm)'
                    )

    if explicit_opening_m_override is not None:
        try:
            ov = float(explicit_opening_m_override)
        except (TypeError, ValueError):
            ov = float('nan')
        if not math.isfinite(ov) or ov < PARALLEL_FINGER_MIN_GAP_M - 0.005 or ov > PARALLEL_FINGER_MAX_GAP_M + 0.005:
            errors.append(
                f'gripper_unit_confusion_override_opening_m({ov:.5f}m not in '
                f'[{PARALLEL_FINGER_MIN_GAP_M},{PARALLEL_FINGER_MAX_GAP_M}])'
            )

    if dual_joint_gap_m is not None:
        gap_m = dual_joint_gap_m
        mode = 'dual_finger_measured_joints_and_body_geom' if body_geom_gap_m is not None else 'dual_finger_measured_joints'
        conversion_formula = 'gap_m = PARALLEL_FINGER_MIN_GAP_M (0.002) + q_left_m + q_right_m'
        is_dual_measured = True
    elif body_geom_gap_m is not None:
        gap_m = body_geom_gap_m
        mode = 'dual_finger_measured_body_geom_only'
        conversion_formula = 'gap_m = dot(p_left - p_right, y_link6) - 2 * FINGER_HALF_Y_M'
        is_dual_measured = True
    elif single_driver_est_m is not None:
        gap_m = single_driver_est_m
        mode = 'single_driver_normalized_estimate'
        conversion_formula = 'gap_est_m = 0.002 + 2 * 0.043 * gripper_raw_feedback_normalized (single driver estimate only)'
        is_dual_measured = False
        warnings.append('missing_dual_finger_joints_fallback_to_single_driver_estimate')
    else:
        gap_m = None
        mode = 'unknown'
        conversion_formula = 'unavailable'
        is_dual_measured = False

    if gap_m is not None and (
        not math.isfinite(gap_m)
        or gap_m < PARALLEL_FINGER_MIN_GAP_M - 0.005
        or gap_m > PARALLEL_FINGER_MAX_GAP_M + 0.005
    ):
        errors.append(f'computed_gripper_gap_out_of_physical_range({gap_m:.5f}m)')

    return {
        'gripper_raw_feedback_normalized': round(raw_norm, 6) if raw_norm is not None else None,
        'gripper_opening_m': round(gap_m, 6) if gap_m is not None else None,
        'opening_measurement_mode': mode,
        'is_dual_finger_measured': bool(is_dual_measured),
        'left_finger_joint_m': round(q_left, 6) if q_left is not None else None,
        'right_finger_joint_m': round(q_right, 6) if q_right is not None else None,
        'left_right_joint_asymmetry_mm': asymmetry_mm,
        'single_driver_estimated_gap_m': round(single_driver_est_m, 6) if single_driver_est_m is not None else None,
        'dual_vs_single_driver_err_mm': dual_vs_single_err_mm,
        'body_geom_gap_m': round(body_geom_gap_m, 6) if body_geom_gap_m is not None else None,
        'body_geom_vs_dual_joint_err_mm': body_vs_joint_err_mm,
        'conversion_formula': conversion_formula,
        'errors': errors,
        'warnings': warnings,
    }


def _safe_float(v: Any) -> tuple[float | None, bool]:
    if v is None or isinstance(v, bool):
        return None, False
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None, False
    return (fv, True) if math.isfinite(fv) else (fv, False)


def _safe_int(v: Any) -> tuple[int | None, bool]:
    if v is None or isinstance(v, bool):
        return None, False
    try:
        if isinstance(v, float) and not math.isfinite(v):
            return None, False
        iv = int(v)
        return iv, True
    except (TypeError, ValueError, OverflowError):
        return None, False


def _compute_bundle_array_fingerprints(frame_arrays: Mapping[str, np.ndarray]) -> tuple[dict[str, str], str]:
    fps: dict[str, str] = {}
    for key in _SYNC_ARRAY_KEYS_FOR_BINDING:
        if key in frame_arrays and frame_arrays[key] is not None:
            fps[key] = _sha256_ndarray(np.asarray(frame_arrays[key]))
    binding_sha = _sha256_canonical_json(fps)
    return fps, binding_sha


def validate_synchronized_frame_bundle(
    *,
    frame: Any,
    robot_state: Mapping[str, Any] | None,
    read_step: int | None = None,
    body_poses_world: Mapping[str, np.ndarray] | None = None,
    prev_frame_meta: Mapping[str, Any] | None = None,
    allow_reset_transition: bool = False,
    explicit_opening_m_override: float | None = None,
    sensor_update_info: Mapping[str, Any] | None = None,
    capture_run_id: str | None = None,
    capture_tag: str | None = None,
    capture_pose_name: str | None = None,
    config: SyncCaptureConfig | None = None,
) -> dict[str, Any]:
    """校验单帧相机与机器人状态是否严格同步，分列时间同步、观测可用性与可信规划起点资格。"""
    cfg = config if config is not None else SyncCaptureConfig()
    time_pose_errors: list[str] = []
    observation_errors: list[str] = []
    warnings: list[str] = []

    if frame is None:
        base_errs = ['frame_is_none']
        if isinstance(sensor_update_info, Mapping) and sensor_update_info.get('aborted_during_capture'):
            base_errs.insert(0, f"aborted_during_capture({sensor_update_info.get('abort_reason')})")
        return {
            'schema': SYNC_OBSERVATION_SCHEMA,
            'time_pose_sync_verified': False,
            'observation_usable': False,
            'sync_verified': False,
            'eligible_as_trusted_planning_start': False,
            'eligible_for_physical_submission': False,
            'time_pose_sync_errors': list(base_errs),
            'observation_errors': list(base_errs),
            'sync_errors': list(base_errs),
            'sync_warnings': [],
            'planning_start_blockers': list(base_errs),
            'frame_arrays': None,
            'sync_meta': (
                {
                    'schema': SYNC_OBSERVATION_SCHEMA,
                    'time_pose_sync_verified': False,
                    'observation_usable': False,
                    'sync_verified': False,
                    'eligible_as_trusted_planning_start': False,
                    'sync_errors': list(base_errs),
                    'sensor_update_info': dict(sensor_update_info),
                }
                if isinstance(sensor_update_info, Mapping)
                else None
            ),
            'gripper_capture_state': GripperCaptureState(source='unknown', opening_m=None, provenance=base_errs[0]),
        }

    if not isinstance(robot_state, Mapping):
        time_pose_errors.append('missing_robot_state')
        robot_state = {}

    # 1) 缺字段检查
    req_frame_attrs = (
        'rgb', 'depth_m', 'valid_depth', 'K', 'T_world_optical',
        'timestamp_sim_s', 'frame_id', 'reset_generation', 'camera_epoch', 'robot_q_at_capture',
    )
    for attr in req_frame_attrs:
        if not hasattr(frame, attr) or getattr(frame, attr) is None:
            time_pose_errors.append(f'missing_frame_field({attr})')

    req_state_keys = (
        'timestamp_sim_s', 'reset_generation', 'arm_joint_names', 'arm_q',
        'base_position_world_m', 'base_quaternion_wxyz', 'gripper_actual',
    )
    for key in req_state_keys:
        if key not in robot_state or robot_state.get(key) is None:
            time_pose_errors.append(f'missing_robot_state_field({key})')

    if time_pose_errors:
        all_errs = list(time_pose_errors)
        return {
            'schema': SYNC_OBSERVATION_SCHEMA,
            'time_pose_sync_verified': False,
            'observation_usable': False,
            'sync_verified': False,
            'eligible_as_trusted_planning_start': False,
            'eligible_for_physical_submission': False,
            'time_pose_sync_errors': list(time_pose_errors),
            'observation_errors': list(observation_errors),
            'sync_errors': all_errs,
            'sync_warnings': warnings,
            'planning_start_blockers': list(all_errs),
            'frame_arrays': None,
            'sync_meta': {
                'schema': SYNC_OBSERVATION_SCHEMA,
                'time_pose_sync_verified': False,
                'observation_usable': False,
                'sync_verified': False,
                'eligible_as_trusted_planning_start': False,
                'sync_errors': all_errs,
            },
            'gripper_capture_state': GripperCaptureState(source='unknown', opening_m=None, provenance='missing_fields'),
        }

    # 2) 帧 key、采样/读取时间先验有限性再换算步数（NaN/Inf 绝不提前抛 ValueError/OverflowError！）
    f_gen, f_gen_ok = _safe_int(frame.reset_generation)
    f_epoch, f_epoch_ok = _safe_int(frame.camera_epoch)
    f_fid, f_fid_ok = _safe_int(frame.frame_id)
    s_gen, s_gen_ok = _safe_int(robot_state['reset_generation'])
    if not (f_gen_ok and f_epoch_ok and f_fid_ok and s_gen_ok):
        time_pose_errors.append(
            f'invalid_frame_or_state_integer_key(f_gen={frame.reset_generation!r},'
            f'f_epoch={frame.camera_epoch!r},f_fid={frame.frame_id!r},s_gen={robot_state["reset_generation"]!r})'
        )
    f_key = (f_gen if f_gen is not None else -1, f_epoch if f_epoch is not None else -1, f_fid if f_fid is not None else -1)

    sample_ts_raw, sample_ts_fin = _safe_float(frame.timestamp_sim_s)
    read_ts_raw, read_ts_fin = _safe_float(robot_state['timestamp_sim_s'])
    dt_s_val, dt_s_ok = _safe_float(cfg.dt_s)
    if not dt_s_ok or dt_s_val is None or dt_s_val <= 0.0:
        time_pose_errors.append(f'invalid_config_dt_s({cfg.dt_s!r})')

    sample_step: int | None = None
    eff_read_step: int | None = None
    sample_read_lag_ms: float | None = None
    if not sample_ts_fin:
        time_pose_errors.append(f'nonfinite_sample_timestamp({frame.timestamp_sim_s!r})')
    if not read_ts_fin:
        time_pose_errors.append(f'nonfinite_read_timestamp({robot_state["timestamp_sim_s"]!r})')

    if sample_ts_fin and read_ts_fin and dt_s_ok and dt_s_val is not None and dt_s_val > 0.0:
        assert sample_ts_raw is not None and read_ts_raw is not None
        sample_step = int(round(sample_ts_raw / dt_s_val))
        if read_step is not None:
            rs_int, rs_ok = _safe_int(read_step)
            if not rs_ok:
                time_pose_errors.append(f'invalid_read_step({read_step!r})')
            else:
                eff_read_step = rs_int
        else:
            eff_read_step = int(round(read_ts_raw / dt_s_val))

        lag_s = read_ts_raw - sample_ts_raw
        sample_read_lag_ms = round(lag_s * 1000.0, 4)
        lag_steps = (eff_read_step - sample_step) if eff_read_step is not None else None
        if abs(lag_s) > float(cfg.max_sample_read_lag_s):
            time_pose_errors.append(
                f'timestamp_sample_read_lag(lag_ms={lag_s*1000:.3f},lag_steps={lag_steps},'
                f'sample_s={sample_ts_raw:.6f},read_s={read_ts_raw:.6f})'
            )
        if read_step is not None and eff_read_step is not None and lag_steps != 0:
            time_pose_errors.append(f'step_sample_read_mismatch(sample_step={sample_step},read_step={eff_read_step})')

    if f_gen_ok and s_gen_ok and f_gen != s_gen:
        time_pose_errors.append(f'cross_reset_generation_mismatch(frame_gen={f_gen},state_gen={s_gen})')

    if isinstance(prev_frame_meta, Mapping):
        prev_key = tuple(prev_frame_meta['frame_key']) if prev_frame_meta.get('frame_key') is not None else None
        prev_gen = prev_frame_meta.get('reset_generation')
        prev_ts = prev_frame_meta.get('sample_timestamp_sim_s')
        if prev_key is not None and f_key == prev_key:
            time_pose_errors.append(f'stale_duplicate_frame_key({f_key})')
        if prev_gen is not None and f_gen is not None and int(prev_gen) != int(f_gen) and (not allow_reset_transition):
            time_pose_errors.append(f'unexpected_cross_reset_from_prev(prev_gen={prev_gen},cur_gen={f_gen})')
        if (
            prev_key is not None
            and f_gen is not None and f_epoch is not None and f_fid is not None
            and int(prev_key[0]) == int(f_gen)
            and int(prev_key[1]) == int(f_epoch)
            and int(f_fid) <= int(prev_key[2])
        ):
            time_pose_errors.append(f'non_increasing_frame_id(prev={prev_key[2]},cur={f_fid})')
        if (
            prev_gen is not None
            and f_gen is not None
            and int(prev_gen) == int(f_gen)
            and prev_ts is not None
            and sample_ts_fin and sample_ts_raw is not None
        ):
            prev_ts_val, prev_ts_fin = _safe_float(prev_ts)
            if prev_ts_fin and prev_ts_val is not None and sample_ts_raw <= prev_ts_val + 1e-9:
                time_pose_errors.append(f'non_increasing_sample_timestamp(prev={prev_ts_val},cur={sample_ts_raw})')

    # 3) 观测数组形状、单位与有效深度覆盖核查（归入 observation_errors，与时间同步严格分列！）
    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    depth_m = np.asarray(frame.depth_m, dtype=np.float32)
    valid_depth = np.asarray(frame.valid_depth, dtype=bool)
    K = np.asarray(frame.K, dtype=np.float64)
    T_wo = np.asarray(frame.T_world_optical, dtype=np.float64)
    q_cap = np.asarray(frame.robot_q_at_capture, dtype=np.float64).reshape(-1)
    q_read = np.asarray(robot_state['arm_q'], dtype=np.float64).reshape(-1)
    arm_jnames = [str(n) for n in robot_state['arm_joint_names']]

    depth_shape_ok = (depth_m.ndim == 2 and depth_m.shape[0] > 0 and depth_m.shape[1] > 0 and valid_depth.shape == depth_m.shape)
    if not depth_shape_ok:
        observation_errors.append(f'depth_or_valid_shape_mismatch({depth_m.shape},{valid_depth.shape})')
    if rgb.ndim != 3 or (depth_shape_ok and rgb.shape[:2] != depth_m.shape) or rgb.shape[2] < 3:
        observation_errors.append(f'rgb_shape_mismatch({rgb.shape} vs {depth_m.shape})')
    if K.shape != (3, 3) or not np.isfinite(K).all() or float(K[0, 0]) <= 0.0 or float(K[1, 1]) <= 0.0:
        observation_errors.append('invalid_intrinsics_K')
    if T_wo.shape != (4, 4) or not np.isfinite(T_wo).all():
        observation_errors.append('invalid_extrinsics_T_world_optical')
    else:
        R_chk = T_wo[:3, :3]
        if float(np.max(np.abs(R_chk.T @ R_chk - np.eye(3)))) > 1e-2 or abs(float(np.linalg.det(R_chk)) - 1.0) > 1e-2:
            observation_errors.append('non_se3_T_world_optical')

    n_valid_depth_pixels = 0
    valid_depth_ratio = 0.0
    if depth_shape_ok:
        fin_pos = valid_depth & np.isfinite(depth_m) & (depth_m > 0.0)
        fin_d = depth_m[fin_pos]
        if len(fin_d) > 0 and float(np.median(fin_d)) > 20.0:
            observation_errors.append(f'depth_unit_confusion_mm_as_m(median={float(np.median(fin_d)):.2f})')
        eff_vd = fin_pos & (depth_m >= float(cfg.depth_min_m)) & (depth_m <= float(cfg.depth_max_m))
        n_valid_depth_pixels = int(eff_vd.sum())
        valid_depth_ratio = round(float(n_valid_depth_pixels) / float(depth_m.size), 6)
        if n_valid_depth_pixels < int(cfg.min_valid_depth_pixels):
            observation_errors.append(
                f'empty_or_insufficient_valid_depth(n={n_valid_depth_pixels},min={int(cfg.min_valid_depth_pixels)})'
            )

    # 3b) 六轴关节同步与单位核查
    if tuple(arm_jnames) != tuple(ARM_CONTROL_CFG.joint_names):
        time_pose_errors.append(f'arm_joint_names_order_mismatch({arm_jnames})')
    if len(q_cap) != 6 or len(q_read) != 6 or (not np.isfinite(q_cap).all()) or (not np.isfinite(q_read).all()):
        time_pose_errors.append('invalid_arm_q_shape_or_nonfinite')
    else:
        if float(np.max(np.abs(q_cap))) > (2.0 * math.pi + 0.15) or float(np.max(np.abs(q_read))) > (2.0 * math.pi + 0.15):
            time_pose_errors.append(f'arm_joint_unit_confusion_deg_as_rad(max_abs={float(np.max(np.abs(q_cap))):.3f})')
        dq_cr = float(np.max(np.abs(q_cap - q_read)))
        if dq_cr > float(cfg.max_capture_read_arm_diff_rad):
            time_pose_errors.append(f'capture_vs_read_arm_q_mismatch(max_diff_rad={dq_cr:.6f})')

    # 4) 底盘位姿解析与姿态一致性核查
    actual_bp: tuple[float, float, float] | None = None
    base_rpy_deg: list[float] | None = None
    try:
        actual_bp, base_rpy = _extract_planar_base_pose(
            robot_state['base_position_world_m'],
            robot_state['base_quaternion_wxyz'],
        )
        base_rpy_deg = [round(math.degrees(v), 4) for v in base_rpy]
        if max(abs(base_rpy_deg[0]), abs(base_rpy_deg[1])) > float(cfg.max_base_tilt_deg):
            time_pose_errors.append(f'base_excessive_roll_pitch_tilt_deg({base_rpy_deg[:2]})')
    except (ValueError, TypeError) as exc:
        time_pose_errors.append(f'invalid_base_pose({exc})')

    # 5) 夹爪原始归一化反馈与双指实测米制内净空换算
    grip_info = compute_gripper_metric_gap(
        gripper_raw_feedback_normalized=robot_state.get('gripper_actual'),
        joint_names=robot_state.get('joint_names'),
        joint_positions=robot_state.get('joint_position'),
        body_poses_world=body_poses_world,
        explicit_opening_m_override=explicit_opening_m_override,
        config=cfg,
    )
    time_pose_errors.extend(grip_info['errors'])
    warnings.extend(grip_info['warnings'])

    # 6) 相机-运动学 FK 同步姿态一致性核查
    pose_sync_summary: dict[str, Any] | None = None
    if actual_bp is not None and len(q_cap) == 6 and np.isfinite(q_cap).all() and T_wo.shape == (4, 4) and np.isfinite(T_wo).all():
        sync_chk = check_camera_kinematics_sync(
            base_pose_w=actual_bp,
            q_arm_rad=q_cap,
            T_world_optical=T_wo,
            max_pos_err_m=cfg.max_sync_pos_err_m,
            max_rot_err_deg=cfg.max_sync_rot_err_deg,
        )
        pose_sync_summary = {k: v for k, v in sync_chk.items() if not isinstance(v, np.ndarray)}
        if not sync_chk['pose_sync_ok']:
            time_pose_errors.append(
                f"camera_kinematics_pose_mismatch(pos={sync_chk['sync_pos_err_mm']}mm,"
                f"rot={sync_chk['sync_rot_err_deg']}deg)"
            )

    # 7) 传感器图像新鲜度实证（对比上一帧哈希：若机械臂已移动但 RGB 与深度均逐字节不变，必判传感器未更新！）
    rgb_sha = _sha256_ndarray(rgb[:, :, :3]) if rgb.ndim == 3 and rgb.shape[2] >= 3 else ''
    depth_sha = _sha256_ndarray(depth_m) if depth_m.ndim == 2 else ''
    sensor_output_changed_from_prev: bool | None = None
    if isinstance(prev_frame_meta, Mapping):
        prev_fps = prev_frame_meta.get('array_fingerprints') or {}
        prev_rgb_sha = prev_fps.get('rgb')
        prev_depth_sha = prev_fps.get('depth_m')
        if prev_rgb_sha and prev_depth_sha:
            changed = (rgb_sha != prev_rgb_sha) or (depth_sha != prev_depth_sha)
            sensor_output_changed_from_prev = bool(changed)
            prev_q = prev_frame_meta.get('robot_q_at_capture_rad')
            if (not changed) and prev_q is not None and len(q_cap) == 6 and np.isfinite(q_cap).all():
                dq_prev = float(np.max(np.abs(q_cap - np.asarray(prev_q, dtype=np.float64))))
                if dq_prev > 0.02:
                    observation_errors.append(
                        f'sensor_output_unchanged_despite_arm_motion(dq_max_rad={dq_prev:.4f})'
                    )

    # 7b) 真实相机计数推进、预热后新帧、epoch/代次与读取步一致性硬校验（绝不只写进元数据！）
    if isinstance(sensor_update_info, Mapping):
        if bool(sensor_update_info.get('aborted_during_capture', False)):
            time_pose_errors.append(
                f"aborted_during_capture({sensor_update_info.get('abort_reason')})"
            )
        if sensor_update_info.get('sensor_frame_counter_advanced') is False:
            observation_errors.append(
                f"sensor_frame_counter_stalled(before={sensor_update_info.get('camera_last_frame_before')},"
                f"after={sensor_update_info.get('camera_last_frame_after')})"
            )
        cam_after_raw = sensor_update_info.get('camera_last_frame_after')
        cam_after_int, cam_after_ok = _safe_int(cam_after_raw) if cam_after_raw is not None else (None, False)
        if cam_after_raw is not None and (not cam_after_ok):
            time_pose_errors.append(f'invalid_camera_last_frame_after({cam_after_raw!r})')
        elif cam_after_ok and cam_after_int is not None and f_fid_ok and f_fid is not None:
            if int(cam_after_int) != int(f_fid):
                time_pose_errors.append(
                    f'camera_counter_vs_frame_id_mismatch(camera_last_frame={cam_after_int},frame_id={f_fid})'
                )

        cam_ep_before_raw = sensor_update_info.get('camera_epoch_before')
        cam_ep_after_raw = sensor_update_info.get('camera_epoch_after')
        cam_ep_before, cam_ep_b_ok = _safe_int(cam_ep_before_raw) if cam_ep_before_raw is not None else (None, False)
        cam_ep_after, cam_ep_a_ok = _safe_int(cam_ep_after_raw) if cam_ep_after_raw is not None else (None, False)
        if cam_ep_a_ok and cam_ep_after is not None and f_epoch_ok and f_epoch is not None:
            if int(cam_ep_after) != int(f_epoch):
                time_pose_errors.append(
                    f'camera_epoch_vs_frame_epoch_mismatch(camera_epoch={cam_ep_after},frame_epoch={f_epoch})'
                )
        if (
            cam_ep_b_ok and cam_ep_a_ok
            and cam_ep_before is not None and cam_ep_after is not None
            and int(cam_ep_before) >= 0 and int(cam_ep_after) != int(cam_ep_before)
            and not allow_reset_transition
        ):
            time_pose_errors.append(
                f'unexpected_camera_epoch_change(before={cam_ep_before},after={cam_ep_after})'
            )

        warm_key_raw = sensor_update_info.get('warmup_frame_key')
        if isinstance(warm_key_raw, (list, tuple)) and len(warm_key_raw) == 3 and f_gen_ok and f_epoch_ok and f_fid_ok:
            wk = tuple(int(v) for v in warm_key_raw)
            if f_key == wk:
                time_pose_errors.append(f'frame_identical_to_warmup_key({list(f_key)})')
            elif wk[0] == f_gen and wk[1] == f_epoch and int(f_fid) <= wk[2]:
                time_pose_errors.append(f'frame_id_not_advanced_after_warmup(warmup={wk[2]},cur={f_fid})')
            elif wk[0] != f_gen and not allow_reset_transition:
                time_pose_errors.append(f'reset_generation_changed_during_capture(warmup={wk[0]},cur={f_gen})')

        cap_key_raw = sensor_update_info.get('capture_frame_key')
        if isinstance(cap_key_raw, (list, tuple)) and len(cap_key_raw) == 3 and f_gen_ok and f_epoch_ok and f_fid_ok:
            if tuple(int(v) for v in cap_key_raw) != f_key:
                time_pose_errors.append(f'capture_frame_key_mismatch(sensor={list(cap_key_raw)},frame={list(f_key)})')

        step_after_raw = sensor_update_info.get('step_after_capture')
        step_after_int, step_after_ok = _safe_int(step_after_raw) if step_after_raw is not None else (None, False)
        if step_after_ok and step_after_int is not None and eff_read_step is not None:
            if int(step_after_int) != int(eff_read_step):
                time_pose_errors.append(
                    f'capture_step_vs_read_step_mismatch(step_after_capture={step_after_int},read_step={eff_read_step})'
                )
        if bool(sensor_update_info.get('base_capture_window_exceeded', False)):
            time_pose_errors.append(
                f"base_moved_during_capture_window("
                f"xy_mm={sensor_update_info.get('base_capture_window_xy_disp_mm')},"
                f"yaw_deg={sensor_update_info.get('base_capture_window_yaw_disp_deg')})"
            )

    # 8) 状态有效性、就绪态、显式保护 NORMAL 与舒适限位（全部进入可信规划起点资格门控！）
    comfort_check: dict[str, Any] = {'within_comfort_limits': False, 'min_margin_deg': None, 'violated_joints_1based': []}
    if len(q_cap) == 6 and np.isfinite(q_cap).all():
        lim_c = get_joint_limits_rad('comfort')
        viol = np.maximum(np.maximum(0.0, lim_c[:, 0] - q_cap), np.maximum(0.0, q_cap - lim_c[:, 1]))
        marg = np.minimum(q_cap - lim_c[:, 0], lim_c[:, 1] - q_cap)
        v_list = [i + 1 for i in range(6) if float(viol[i]) > float(cfg.comfort_limit_tol_rad)]
        comfort_check = {
            'within_comfort_limits': len(v_list) == 0,
            'min_margin_deg': round(float(np.rad2deg(np.min(marg))), 3),
            'violated_joints_1based': v_list,
        }

    raw_valid = robot_state.get('valid')
    raw_ready = robot_state.get('ready')
    state_valid = (raw_valid is True)
    state_ready = (raw_ready is True)

    cs_raw = robot_state.get('contact_safety')
    if isinstance(cs_raw, Mapping) and cs_raw.get('state') is not None:
        cs_state = str(cs_raw.get('state'))
    else:
        cs_state = 'MISSING'
    contact_explicit_normal = (isinstance(cs_raw, Mapping) and cs_state == 'NORMAL')
    if cs_state not in ('NORMAL', 'UNKNOWN', 'MISSING'):
        time_pose_errors.append(f'contact_safety_not_normal({cs_state})')

    time_pose_sync_verified = (len(time_pose_errors) == 0)
    observation_usable = (len(observation_errors) == 0)
    sync_errors = [*time_pose_errors, *observation_errors]
    sync_verified = bool(time_pose_sync_verified and observation_usable)

    planning_start_blockers: list[str] = list(sync_errors)
    if not state_valid:
        planning_start_blockers.append(f'robot_state_not_valid(valid={raw_valid!r})')
    if not state_ready:
        planning_start_blockers.append(f'robot_state_not_ready(ready={raw_ready!r})')
    if not contact_explicit_normal:
        if not isinstance(cs_raw, Mapping):
            planning_start_blockers.append('contact_safety_missing_or_not_mapping')
        else:
            planning_start_blockers.append(f'contact_safety_not_explicit_normal(state={cs_state!r})')
    if cfg.require_dual_finger_for_trusted_start and not grip_info['is_dual_finger_measured']:
        planning_start_blockers.append(
            f"gripper_not_dual_finger_measured(mode={grip_info['opening_measurement_mode']})"
        )
    if cfg.require_comfort_limits_for_trusted_start and not comfort_check['within_comfort_limits']:
        planning_start_blockers.append(
            f"arm_outside_comfort_limits(violated={comfort_check['violated_joints_1based']})"
        )
    eligible_start = (len(planning_start_blockers) == 0)

    if sync_verified and grip_info['is_dual_finger_measured'] and grip_info['gripper_opening_m'] is not None:
        g_cap_state = GripperCaptureState(
            source='measured',
            opening_m=float(grip_info['gripper_opening_m']),
            provenance=f"sync_capture:{grip_info['opening_measurement_mode']}:key={f_key}",
        )
    elif sync_verified and grip_info['gripper_opening_m'] is not None:
        g_cap_state = GripperCaptureState(
            source='estimated',
            opening_m=float(grip_info['gripper_opening_m']),
            provenance=f"sync_capture:{grip_info['opening_measurement_mode']}:key={f_key}",
        )
    else:
        g_cap_state = GripperCaptureState(
            source='unknown',
            opening_m=None,
            provenance=f"sync_capture_unverified:errors={';'.join(sync_errors[:3])}",
        )

    sample_ts_arr_val = float(sample_ts_raw) if sample_ts_raw is not None else float('nan')
    read_ts_arr_val = float(read_ts_raw) if read_ts_raw is not None else float('nan')
    frame_arrays: dict[str, np.ndarray] = {
        'rgb': (rgb[:, :, :3].copy() if rgb.ndim == 3 and rgb.shape[2] >= 3 else rgb.copy()),
        'depth_m': depth_m.copy(),
        'valid_depth': valid_depth.copy(),
        'K': K.copy(),
        'T_world_optical': T_wo.copy(),
        'robot_q_at_capture': q_cap.copy(),
        'q_view_actual': q_cap.copy(),
        'actual_base_pose_w': np.asarray(actual_bp, dtype=np.float64) if actual_bp is not None else np.full(3, np.nan),
        'base_pose_w': np.asarray(actual_bp, dtype=np.float64) if actual_bp is not None else np.full(3, np.nan),
        'sample_timestamp_sim_s': np.array([sample_ts_arr_val], dtype=np.float64),
        'read_timestamp_sim_s': np.array([read_ts_arr_val], dtype=np.float64),
        'gripper_raw_feedback_normalized': np.array(
            [grip_info['gripper_raw_feedback_normalized'] if grip_info['gripper_raw_feedback_normalized'] is not None else np.nan],
            dtype=np.float64,
        ),
        'gripper_opening_m': np.array(
            [grip_info['gripper_opening_m'] if grip_info['gripper_opening_m'] is not None else np.nan],
            dtype=np.float64,
        ),
        'gripper_left_joint_m': np.array(
            [grip_info['left_finger_joint_m'] if grip_info['left_finger_joint_m'] is not None else np.nan],
            dtype=np.float64,
        ),
        'gripper_right_joint_m': np.array(
            [grip_info['right_finger_joint_m'] if grip_info['right_finger_joint_m'] is not None else np.nan],
            dtype=np.float64,
        ),
        'arm_joint_names': np.asarray(arm_jnames, dtype='U64'),
        'frame_key': np.asarray(f_key, dtype=np.int64),
        'robot_state_valid': np.array([bool(state_valid)], dtype=bool),
        'robot_state_ready': np.array([bool(state_ready)], dtype=bool),
        'contact_safety_state': np.array(cs_state),
    }
    arr_fps, arr_binding_sha = _compute_bundle_array_fingerprints(frame_arrays)
    frame_arrays['sync_arrays_binding_sha256'] = np.array(arr_binding_sha)
    if capture_run_id is not None:
        frame_arrays['capture_run_id'] = np.array(str(capture_run_id))
    if capture_tag is not None:
        frame_arrays['capture_tag'] = np.array(str(capture_tag))
    if capture_pose_name is not None:
        frame_arrays['capture_pose_name'] = np.array(str(capture_pose_name))

    sync_meta: dict[str, Any] = {
        'schema': SYNC_OBSERVATION_SCHEMA,
        'frame_key': list(f_key),
        'reset_generation': f_gen,
        'camera_epoch': f_epoch,
        'camera_frame_id': f_fid,
        'sample_step': sample_step,
        'read_step': eff_read_step,
        'sample_timestamp_sim_s': round(sample_ts_raw, 6) if sample_ts_fin and sample_ts_raw is not None else None,
        'read_timestamp_sim_s': round(read_ts_raw, 6) if read_ts_fin and read_ts_raw is not None else None,
        'sample_read_lag_ms': sample_read_lag_ms,
        'arm_joint_names': arm_jnames,
        'robot_q_at_capture_rad': [round(float(v), 7) for v in q_cap] if len(q_cap) == 6 and np.isfinite(q_cap).all() else None,
        'robot_q_at_read_rad': [round(float(v), 7) for v in q_read] if len(q_read) == 6 and np.isfinite(q_read).all() else None,
        'actual_base_pose_w': [round(float(v), 6) for v in actual_bp] if actual_bp is not None else None,
        'base_position_world_m': [round(float(v), 6) for v in robot_state['base_position_world_m']] if np.isfinite(np.asarray(robot_state['base_position_world_m'], dtype=np.float64)).all() else None,
        'base_quaternion_wxyz': [round(float(v), 7) for v in robot_state['base_quaternion_wxyz']] if np.isfinite(np.asarray(robot_state['base_quaternion_wxyz'], dtype=np.float64)).all() else None,
        'base_rpy_deg': base_rpy_deg,
        'gripper_raw_feedback_normalized': grip_info['gripper_raw_feedback_normalized'],
        'gripper_opening_m': grip_info['gripper_opening_m'],
        'gripper_measurement': grip_info,
        'pose_sync': pose_sync_summary,
        'comfort_limit_check': comfort_check,
        'robot_state_valid': bool(state_valid),
        'robot_state_ready': bool(state_ready),
        'contact_safety_state': cs_state,
        'contact_safety_explicit_normal': bool(contact_explicit_normal),
        'n_valid_depth_pixels': int(n_valid_depth_pixels),
        'valid_depth_ratio': float(valid_depth_ratio),
        'sensor_output_changed_from_prev': sensor_output_changed_from_prev,
        'sensor_update_info': dict(sensor_update_info) if isinstance(sensor_update_info, Mapping) else None,
        'time_pose_sync_verified': bool(time_pose_sync_verified),
        'observation_usable': bool(observation_usable),
        'sync_verified': bool(sync_verified),
        'eligible_as_trusted_planning_start': bool(eligible_start),
        'eligible_for_physical_submission': False,
        'time_pose_sync_errors': list(time_pose_errors),
        'observation_errors': list(observation_errors),
        'sync_errors': list(sync_errors),
        'sync_warnings': list(warnings),
        'planning_start_blockers': list(planning_start_blockers),
        'gripper_capture_state': g_cap_state.to_dict(),
        'config': cfg.to_dict(),
        'array_fingerprints': arr_fps,
        'sync_arrays_binding_sha256': arr_binding_sha,
    }
    if capture_run_id is not None:
        sync_meta['capture_run_id'] = str(capture_run_id)
    if capture_tag is not None:
        sync_meta['capture_tag'] = str(capture_tag)
    if capture_pose_name is not None:
        sync_meta['capture_pose_name'] = str(capture_pose_name)
    sync_meta['sync_record_sha256'] = _sha256_canonical_json(sync_meta)

    return {
        'schema': SYNC_OBSERVATION_SCHEMA,
        'time_pose_sync_verified': bool(time_pose_sync_verified),
        'observation_usable': bool(observation_usable),
        'sync_verified': bool(sync_verified),
        'eligible_as_trusted_planning_start': bool(eligible_start),
        'eligible_for_physical_submission': False,
        'time_pose_sync_errors': list(time_pose_errors),
        'observation_errors': list(observation_errors),
        'sync_errors': list(sync_errors),
        'sync_warnings': list(warnings),
        'planning_start_blockers': list(planning_start_blockers),
        'frame_arrays': frame_arrays,
        'sync_meta': sync_meta,
        'gripper_capture_state': g_cap_state,
    }


def capture_synchronized_observation(
    runtime,
    *,
    max_render_steps: int = 12,
    prev_frame_meta: Mapping[str, Any] | None = None,
    allow_reset_transition: bool = False,
    settle_basis: Mapping[str, Any] | None = None,
    abort_check_fn=None,
    capture_run_id: str | None = None,
    capture_tag: str | None = None,
    capture_pose_name: str | None = None,
    max_capture_base_disp_xy_m: float | None = None,
    max_capture_base_disp_yaw_deg: float | None = None,
    config: SyncCaptureConfig | None = None,
) -> dict[str, Any]:
    """从 SimulationRuntime 在同一物理渲染步原子捕获 RGB-D 与机器人状态并立即做同步校验。

    当运行时支持 `step(render=True)` 与 `read_rgbd(after_key=...)` 时，先推进 1 个预热渲染步使 Hydra 同步
    停稳后的刚体/相机变换并消耗此前 `render=False` 累积的 `dt`，随后逐渲染步等待传感器真正推进到下一新帧，
    并在产出新帧的**同一物理步**立刻读取 `robot_state()`，确保零步滞后（`lag_steps == 0`）与真实刷新。
    若在预热步或等待步内检测到 `abort_check_fn()` 触发中止或 `step(render=True)` 返回 `None`，
    立即在当前物理步停止，不再推进下一步，且该帧不得标记为可信。
    """
    cfg = config if config is not None else SyncCaptureConfig(dt_s=float(getattr(runtime, 'dt', 1.0 / 120.0)))
    step_before = int(getattr(runtime, 'steps', -1)) if hasattr(runtime, 'steps') else None
    cam = getattr(runtime, 'wrist_camera', None)
    cam_has_counter = (cam is not None and hasattr(cam, 'last_frame'))
    cam_frame_before = int(getattr(cam, 'last_frame', -1)) if cam_has_counter else None
    cam_epoch_before = int(getattr(cam, 'epoch', -1)) if (cam is not None and hasattr(cam, 'epoch')) else None
    base_before_w: tuple[float, float, float] | None = None
    if hasattr(runtime, 'robot_state'):
        try:
            st_pre = runtime.robot_state()
            if isinstance(st_pre, Mapping) and 'base_position_world_m' in st_pre and 'base_quaternion_wxyz' in st_pre:
                base_before_w, _ = _extract_planar_base_pose(
                    st_pre['base_position_world_m'],
                    st_pre['base_quaternion_wxyz'],
                )
        except Exception:
            base_before_w = None

    warmup_done = False
    warmup_key = None
    warmup_step = None
    frame = None
    aborted_during_capture = False
    capture_abort_reason: str | None = None

    def _poll_abort() -> str | None:
        if abort_check_fn is None:
            return None
        try:
            return abort_check_fn()
        except Exception as exc:
            return f'abort_check_exception({exc})'

    pre_abort = _poll_abort()
    if pre_abort is not None:
        aborted_during_capture = True
        capture_abort_reason = str(pre_abort)
    elif hasattr(runtime, 'read_rgbd') and hasattr(runtime, 'step'):
        # 1) 预热 1 个渲染步：确保 Hydra 同步当前停稳姿态并释放累积 dt
        step_out_w = runtime.step(render=True)
        post_w_abort = _poll_abort()
        if step_out_w is None or post_w_abort is not None:
            aborted_during_capture = True
            capture_abort_reason = str(post_w_abort or 'runtime_step_none_during_warmup')
            frame = None
        else:
            warmup_done = True
            warmup_step = int(getattr(runtime, 'steps', -1)) if hasattr(runtime, 'steps') else None
            f_warm = runtime.read_rgbd(after_key=None)
            warmup_key = f_warm.key if f_warm is not None else None
            # 2) 逐渲染步推进，直至传感器产出严格晚于预热步的新帧 key（同一步立即返回，零步滞后）
            for _ in range(max(1, int(max_render_steps))):
                step_out_i = runtime.step(render=True)
                post_i_abort = _poll_abort()
                if step_out_i is None or post_i_abort is not None:
                    aborted_during_capture = True
                    capture_abort_reason = str(post_i_abort or 'runtime_step_none_during_capture_wait')
                    frame = None
                    break
                f_new = runtime.read_rgbd(after_key=warmup_key)
                if f_new is not None:
                    frame = f_new
                    break
    else:
        frame = runtime.capture_rgbd(max_render_steps=int(max_render_steps))
        post_c_abort = _poll_abort()
        if post_c_abort is not None:
            aborted_during_capture = True
            capture_abort_reason = str(post_c_abort)
            frame = None

    state = runtime.robot_state() if hasattr(runtime, 'robot_state') else None
    read_step = int(getattr(runtime, 'steps', -1)) if hasattr(runtime, 'steps') else None
    cam_frame_after = int(getattr(cam, 'last_frame', -1)) if cam_has_counter else (int(frame.frame_id) if frame is not None else None)
    cam_epoch_after = (
        int(getattr(cam, 'epoch', -1))
        if (cam is not None and hasattr(cam, 'epoch'))
        else (int(frame.camera_epoch) if frame is not None else None)
    )
    render_steps_used = (
        int(read_step - step_before)
        if (read_step is not None and step_before is not None and step_before >= 0)
        else None
    )

    body_poses = None
    if not aborted_during_capture and hasattr(runtime, 'collision_body_poses'):
        try:
            body_poses = runtime.collision_body_poses()
        except Exception:
            body_poses = None

    base_after_w: tuple[float, float, float] | None = None
    if isinstance(state, Mapping) and 'base_position_world_m' in state and 'base_quaternion_wxyz' in state:
        try:
            base_after_w, _ = _extract_planar_base_pose(
                state['base_position_world_m'],
                state['base_quaternion_wxyz'],
            )
        except Exception:
            base_after_w = None

    base_cap_xy_mm: float | None = None
    base_cap_yaw_deg: float | None = None
    base_cap_exceeded = False
    if base_before_w is not None and base_after_w is not None:
        dxy_m = float(math.hypot(base_after_w[0] - base_before_w[0], base_after_w[1] - base_before_w[1]))
        dyaw_deg = float(abs(math.degrees(math.atan2(
            math.sin(base_after_w[2] - base_before_w[2]),
            math.cos(base_after_w[2] - base_before_w[2]),
        ))))
        base_cap_xy_mm = round(dxy_m * 1000.0, 4)
        base_cap_yaw_deg = round(dyaw_deg, 4)
        if max_capture_base_disp_xy_m is not None and dxy_m > float(max_capture_base_disp_xy_m):
            base_cap_exceeded = True
        if max_capture_base_disp_yaw_deg is not None and dyaw_deg > float(max_capture_base_disp_yaw_deg):
            base_cap_exceeded = True

    sensor_info = {
        'step_before_capture': step_before,
        'step_after_capture': read_step,
        'warmup_step': warmup_step,
        'render_steps_used': render_steps_used,
        'hydra_warmup_render_executed': bool(warmup_done),
        'warmup_frame_key': list(warmup_key) if warmup_key is not None else None,
        'capture_frame_key': (
            list(frame.key) if (frame is not None and hasattr(frame, 'key') and frame.key is not None) else None
        ),
        'camera_has_counter': bool(cam_has_counter),
        'camera_epoch_before': cam_epoch_before,
        'camera_epoch_after': cam_epoch_after,
        'camera_last_frame_before': cam_frame_before,
        'camera_last_frame_after': cam_frame_after,
        'sensor_frame_counter_advanced': (
            bool(cam_frame_after > cam_frame_before or (allow_reset_transition and cam_epoch_after != cam_epoch_before))
            if (cam_frame_before is not None and cam_frame_after is not None)
            else None
        ),
        'base_pose_before_capture_w': [round(v, 6) for v in base_before_w] if base_before_w is not None else None,
        'base_pose_after_capture_w': [round(v, 6) for v in base_after_w] if base_after_w is not None else None,
        'base_capture_window_xy_disp_mm': base_cap_xy_mm,
        'base_capture_window_yaw_disp_deg': base_cap_yaw_deg,
        'base_capture_window_exceeded': bool(base_cap_exceeded),
        'aborted_during_capture': bool(aborted_during_capture),
        'abort_reason': capture_abort_reason,
        'settle_basis': dict(settle_basis) if isinstance(settle_basis, Mapping) else None,
        'provable_sync_scope': (
            'Same simulation step (lag_steps=0) between post-warmup runtime._capture_camera_frame() and runtime.robot_state(); '
            'Hydra render synchronization supported by explicit post-settle warmup render step + waiting for next camera.sensor.frame '
            'increment, verified real camera counter advancement, RGB/depth hash change vs previous view, and FK-to-T_world_optical residual.'
        ),
    }
    return validate_synchronized_frame_bundle(
        frame=frame,
        robot_state=state,
        read_step=read_step,
        body_poses_world=body_poses,
        prev_frame_meta=prev_frame_meta,
        allow_reset_transition=allow_reset_transition,
        sensor_update_info=sensor_info,
        capture_run_id=capture_run_id,
        capture_tag=capture_tag,
        capture_pose_name=capture_pose_name,
        config=cfg,
    )


def save_synchronized_frame_npz(bundle: Mapping[str, Any], path: str | Path) -> Path:
    """将 18A 同步观测包无损序列化至 `.npz` + `.meta.json`（含原始数组哈希与记录自校验哈希）。"""
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not bundle.get('frame_arrays') or not bundle.get('sync_meta'):
        raise ValueError('Cannot save synchronized frame NPZ without frame_arrays and sync_meta')
    arrays = dict(bundle['frame_arrays'])
    meta_json = json.dumps(bundle['sync_meta'], indent=2, ensure_ascii=False)
    arrays['sync_meta_json'] = np.array(meta_json)
    np.savez_compressed(out, **arrays)
    out.with_suffix('.meta.json').write_text(meta_json + '\n', encoding='utf-8')
    return out


def verify_synchronized_frame_npz_roundtrip(
    npz_path: str | Path,
    *,
    require_synchronized: bool = False,
    prev_frame_meta: Mapping[str, Any] | None = None,
    allow_reset_transition: bool = False,
    config: SyncCaptureConfig | None = None,
) -> dict[str, Any]:
    """从落盘 NPZ 只读回读并独立重算全部哈希、字段一致性与同步资格（防单字段篡改、换帧元数据、缺同步或失败改成功）。"""
    p = Path(npz_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f'Frame NPZ not found: {p}')

    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        has_sync_meta = 'sync_meta_json' in files
        has_sync_markers = bool(files & _SYNC_MARKER_NPZ_KEYS)

        if not has_sync_meta:
            if require_synchronized or has_sync_markers:
                err = 'missing_sync_meta_json_in_synchronized_frame'
                return {
                    'frame_format': 'synchronized_corrupted',
                    'is_legacy_format': False,
                    'historical_evidence_tier': 'corrupted_missing_sync_metadata',
                    'roundtrip_verified': False,
                    'time_pose_sync_verified': False,
                    'observation_usable': False,
                    'sync_verified': False,
                    'eligible_as_trusted_planning_start': False,
                    'eligible_for_physical_submission': False,
                    'roundtrip_errors': [err],
                    'recomputed_errors': [err],
                    'derived_gripper_capture_state': GripperCaptureState(
                        source='unknown', opening_m=None, provenance=err,
                    ).to_dict(),
                }
            return {
                'frame_format': 'legacy_historical_replay',
                'is_legacy_format': True,
                'historical_evidence_tier': 'legacy_unverified_sync',
                'roundtrip_verified': False,
                'time_pose_sync_verified': None,
                'observation_usable': None,
                'sync_verified': None,
                'eligible_as_trusted_planning_start': False,
                'eligible_for_physical_submission': False,
                'roundtrip_errors': [],
                'recomputed_errors': [],
                'derived_gripper_capture_state': None,
            }

        raw_arrays = {k: np.asarray(z[k]).copy() for k in files if k != 'sync_meta_json'}
        try:
            sync_meta = json.loads(str(z['sync_meta_json'].item()))
        except Exception as exc:
            err = f'invalid_sync_meta_json({exc})'
            return {
                'frame_format': 'synchronized_corrupted',
                'is_legacy_format': False,
                'historical_evidence_tier': 'corrupted_sync_metadata',
                'roundtrip_verified': False,
                'time_pose_sync_verified': False,
                'observation_usable': False,
                'sync_verified': False,
                'eligible_as_trusted_planning_start': False,
                'eligible_for_physical_submission': False,
                'roundtrip_errors': [err],
                'recomputed_errors': [err],
                'derived_gripper_capture_state': GripperCaptureState(
                    source='unknown', opening_m=None, provenance=err,
                ).to_dict(),
            }

    errors: list[str] = []
    if not isinstance(sync_meta, dict):
        errors.append('sync_meta_not_dict')
        sync_meta = {}

    schema = str(sync_meta.get('schema', ''))
    if schema != SYNC_OBSERVATION_SCHEMA:
        errors.append(f'unsupported_or_legacy_sync_schema({schema!r},expected={SYNC_OBSERVATION_SCHEMA!r})')

    # 1) 校验 sync_meta 自身自校验哈希（拦截单改 sync_meta 任意字段，如把 False 改成 True）
    saved_rec_sha = sync_meta.get('sync_record_sha256')
    if not isinstance(saved_rec_sha, str) or len(saved_rec_sha) != 64:
        errors.append('missing_or_invalid_sync_record_sha256')
    else:
        meta_no_hash = {k: v for k, v in sync_meta.items() if k != 'sync_record_sha256'}
        recomp_rec_sha = _sha256_canonical_json(meta_no_hash)
        if recomp_rec_sha != saved_rec_sha:
            errors.append('sync_record_sha256_mismatch_tampered_metadata')

    # 2) 校验全部原始数组与 sync_meta['array_fingerprints'] 及 sync_arrays_binding_sha256 一一绑定
    saved_fps = sync_meta.get('array_fingerprints')
    if not isinstance(saved_fps, Mapping):
        errors.append('missing_array_fingerprints_in_sync_meta')
    else:
        for req_k in _SYNC_ARRAY_KEYS_FOR_BINDING:
            if req_k not in raw_arrays:
                errors.append(f'missing_npz_array({req_k})')
                continue
            actual_h = _sha256_ndarray(raw_arrays[req_k])
            if saved_fps.get(req_k) != actual_h:
                errors.append(f'npz_array_hash_mismatch({req_k})')
        recomp_fps, recomp_bind_sha = _compute_bundle_array_fingerprints(raw_arrays)
        if sync_meta.get('sync_arrays_binding_sha256') != recomp_bind_sha:
            errors.append('sync_arrays_binding_sha256_mismatch_meta')
        npz_bind_sha = str(raw_arrays['sync_arrays_binding_sha256'].item()) if 'sync_arrays_binding_sha256' in raw_arrays else None
        if npz_bind_sha != recomp_bind_sha:
            errors.append('sync_arrays_binding_sha256_mismatch_npz')

    # 3) 逐字段比对 NPZ 标量/向量数组与 sync_meta 声明值
    def _arr_scalar(k: str) -> float | None:
        if k not in raw_arrays:
            return None
        v = float(np.asarray(raw_arrays[k], dtype=np.float64).reshape(-1)[0])
        return v if math.isfinite(v) else None

    if 'frame_key' in raw_arrays:
        fk_npz = [int(v) for v in np.asarray(raw_arrays['frame_key'], dtype=np.int64).reshape(-1)]
        if fk_npz != list(sync_meta.get('frame_key') or []):
            errors.append(f'frame_key_mismatch(npz={fk_npz},meta={sync_meta.get("frame_key")})')
    if 'arm_joint_names' in raw_arrays:
        jn_npz = [str(x) for x in np.asarray(raw_arrays['arm_joint_names']).reshape(-1)]
        if jn_npz != list(sync_meta.get('arm_joint_names') or []):
            errors.append('arm_joint_names_mismatch_npz_vs_meta')
    if 'robot_q_at_capture' in raw_arrays and 'q_view_actual' in raw_arrays:
        if not np.allclose(raw_arrays['robot_q_at_capture'], raw_arrays['q_view_actual'], atol=1e-7, rtol=0.0, equal_nan=True):
            errors.append('robot_q_at_capture_vs_q_view_actual_mismatch')
        if sync_meta.get('robot_q_at_capture_rad') is not None:
            if not np.allclose(
                np.asarray(raw_arrays['robot_q_at_capture'], dtype=np.float64).reshape(6),
                np.asarray(sync_meta['robot_q_at_capture_rad'], dtype=np.float64).reshape(6),
                atol=1e-5, rtol=0.0,
            ):
                errors.append('robot_q_at_capture_mismatch_npz_vs_meta')
    if 'actual_base_pose_w' in raw_arrays and 'base_pose_w' in raw_arrays:
        if not np.allclose(raw_arrays['actual_base_pose_w'], raw_arrays['base_pose_w'], atol=1e-7, rtol=0.0, equal_nan=True):
            errors.append('actual_base_pose_w_vs_base_pose_w_mismatch')
        if sync_meta.get('actual_base_pose_w') is not None:
            if not np.allclose(
                np.asarray(raw_arrays['actual_base_pose_w'], dtype=np.float64).reshape(3),
                np.asarray(sync_meta['actual_base_pose_w'], dtype=np.float64).reshape(3),
                atol=1e-5, rtol=0.0,
            ):
                errors.append('actual_base_pose_w_mismatch_npz_vs_meta')

    for k_npz, k_meta in (
        ('sample_timestamp_sim_s', 'sample_timestamp_sim_s'),
        ('read_timestamp_sim_s', 'read_timestamp_sim_s'),
        ('gripper_opening_m', 'gripper_opening_m'),
        ('gripper_raw_feedback_normalized', 'gripper_raw_feedback_normalized'),
    ):
        v_npz = _arr_scalar(k_npz)
        v_meta = sync_meta.get(k_meta)
        if (v_npz is None) != (v_meta is None):
            errors.append(f'{k_npz}_nullability_mismatch(npz={v_npz},meta={v_meta})')
        elif v_npz is not None and v_meta is not None and abs(v_npz - float(v_meta)) > 1e-5:
            errors.append(f'{k_npz}_value_mismatch(npz={v_npz},meta={v_meta})')

    if 'robot_state_valid' in raw_arrays:
        if bool(np.asarray(raw_arrays['robot_state_valid']).reshape(-1)[0]) != bool(sync_meta.get('robot_state_valid')):
            errors.append('robot_state_valid_mismatch_npz_vs_meta')
    if 'robot_state_ready' in raw_arrays:
        if bool(np.asarray(raw_arrays['robot_state_ready']).reshape(-1)[0]) != bool(sync_meta.get('robot_state_ready')):
            errors.append('robot_state_ready_mismatch_npz_vs_meta')
    if 'contact_safety_state' in raw_arrays:
        if str(raw_arrays['contact_safety_state'].item()) != str(sync_meta.get('contact_safety_state')):
            errors.append('contact_safety_state_mismatch_npz_vs_meta')
    for id_k in ('capture_run_id', 'capture_tag', 'capture_pose_name'):
        in_npz = id_k in raw_arrays
        in_meta = (sync_meta.get(id_k) is not None)
        if in_npz and in_meta:
            if str(raw_arrays[id_k].item()) != str(sync_meta.get(id_k)):
                errors.append(f'{id_k}_mismatch_npz_vs_meta')
        elif in_npz != in_meta:
            errors.append(f'{id_k}_presence_mismatch_npz_vs_meta')

    # 4) 从 NPZ 原始数组独立重建对象并重跑 validate_synchronized_frame_bundle()（不轻信保存的布尔值！）
    recomp_bundle: dict[str, Any] | None = None
    recomp_errors: list[str] = []
    if all(k in raw_arrays for k in ('rgb', 'depth_m', 'valid_depth', 'K', 'T_world_optical', 'robot_q_at_capture', 'frame_key')):
        fk_arr = [int(v) for v in np.asarray(raw_arrays['frame_key'], dtype=np.int64).reshape(-1)]
        if len(fk_arr) == 3:
            sample_ts_raw = float(np.asarray(raw_arrays['sample_timestamp_sim_s'], dtype=np.float64).reshape(-1)[0]) if 'sample_timestamp_sim_s' in raw_arrays else float('nan')
            read_ts_raw = float(np.asarray(raw_arrays['read_timestamp_sim_s'], dtype=np.float64).reshape(-1)[0]) if 'read_timestamp_sim_s' in raw_arrays else float('nan')
            mock_frame = SimpleNamespace(
                rgb=raw_arrays['rgb'],
                depth_m=raw_arrays['depth_m'],
                valid_depth=raw_arrays['valid_depth'],
                K=raw_arrays['K'],
                T_world_optical=raw_arrays['T_world_optical'],
                timestamp_sim_s=sample_ts_raw,
                frame_id=fk_arr[2],
                reset_generation=fk_arr[0],
                camera_epoch=fk_arr[1],
                robot_q_at_capture=raw_arrays['robot_q_at_capture'],
            )
            jn_all: list[str] = []
            jp_all: list[float] = []
            ql = _arr_scalar('gripper_left_joint_m')
            qr = _arr_scalar('gripper_right_joint_m')
            if ql is not None:
                jn_all.append(LEFT_FINGER_JOINT_NAME)
                jp_all.append(ql)
            if qr is not None:
                jn_all.append(RIGHT_FINGER_JOINT_NAME)
                jp_all.append(qr)

            bp_pos = sync_meta.get('base_position_world_m')
            bp_quat = sync_meta.get('base_quaternion_wxyz')
            if bp_pos is None or bp_quat is None:
                bp3 = np.asarray(raw_arrays['actual_base_pose_w'], dtype=np.float64).reshape(3)
                bp_pos = [float(bp3[0]), float(bp3[1]), 0.03]
                q_xyzw = Rotation.from_euler('z', float(bp3[2])).as_quat()
                bp_quat = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]

            cs_str = str(raw_arrays['contact_safety_state'].item()) if 'contact_safety_state' in raw_arrays else 'MISSING'
            cs_dict = None if cs_str == 'MISSING' else {'state': cs_str}
            q_read_arr = sync_meta.get('robot_q_at_read_rad')
            if q_read_arr is None:
                q_read_arr = raw_arrays['robot_q_at_capture']

            cfg_eff = config
            if cfg_eff is None and isinstance(sync_meta.get('config'), Mapping):
                cdict = sync_meta['config']
                cfg_eff = SyncCaptureConfig(
                    dt_s=float(cdict.get('dt_s', 1.0 / 120.0)),
                    max_sample_read_lag_s=float(cdict.get('max_sample_read_lag_s', 0.002)),
                    max_capture_read_arm_diff_rad=float(cdict.get('max_capture_read_arm_diff_rad', 1e-4)),
                    max_sync_pos_err_m=float(cdict.get('max_sync_pos_err_m', 0.005)),
                    max_sync_rot_err_deg=float(cdict.get('max_sync_rot_err_deg', 0.50)),
                    max_base_tilt_deg=float(cdict.get('max_base_tilt_deg', 2.0)),
                    max_gripper_norm_vs_joint_err=float(cdict.get('max_gripper_norm_vs_joint_err', 0.02)),
                    max_body_vs_joint_gap_err_m=float(cdict.get('max_body_vs_joint_gap_err_m', 0.003)),
                    max_left_right_asymmetry_m=float(cdict.get('max_left_right_asymmetry_m', 0.004)),
                    depth_min_m=float(cdict.get('depth_min_m', 0.05)),
                    depth_max_m=float(cdict.get('depth_max_m', 2.50)),
                    min_valid_depth_pixels=int(cdict.get('min_valid_depth_pixels', 100)),
                    require_dual_finger_for_trusted_start=bool(cdict.get('require_dual_finger_for_trusted_start', True)),
                    require_comfort_limits_for_trusted_start=bool(cdict.get('require_comfort_limits_for_trusted_start', True)),
                    comfort_limit_tol_rad=float(cdict.get('comfort_limit_tol_rad', 1e-4)),
                )

            mock_state = {
                'timestamp_sim_s': read_ts_raw,
                'reset_generation': fk_arr[0],
                'valid': bool(np.asarray(raw_arrays['robot_state_valid']).reshape(-1)[0]) if 'robot_state_valid' in raw_arrays else False,
                'ready': bool(np.asarray(raw_arrays['robot_state_ready']).reshape(-1)[0]) if 'robot_state_ready' in raw_arrays else False,
                'arm_joint_names': [str(x) for x in np.asarray(raw_arrays['arm_joint_names']).reshape(-1)] if 'arm_joint_names' in raw_arrays else [],
                'arm_q': q_read_arr,
                'base_position_world_m': bp_pos,
                'base_quaternion_wxyz': bp_quat,
                'gripper_actual': _arr_scalar('gripper_raw_feedback_normalized'),
                'joint_names': jn_all,
                'joint_position': jp_all,
                'contact_safety': cs_dict,
            }
            recomp_bundle = validate_synchronized_frame_bundle(
                frame=mock_frame,
                robot_state=mock_state,
                read_step=sync_meta.get('read_step'),
                body_poses_world=None,
                prev_frame_meta=prev_frame_meta,
                allow_reset_transition=allow_reset_transition,
                sensor_update_info=sync_meta.get('sensor_update_info'),
                capture_run_id=sync_meta.get('capture_run_id'),
                capture_tag=sync_meta.get('capture_tag'),
                capture_pose_name=sync_meta.get('capture_pose_name'),
                config=cfg_eff,
            )
            recomp_errors = list(recomp_bundle['planning_start_blockers'])

            # 检查重算判定与保存的声明是否一致（拦截任何把失败帧改成成功的伪造！）
            for fld in (
                'time_pose_sync_verified',
                'observation_usable',
                'sync_verified',
                'eligible_as_trusted_planning_start',
            ):
                if bool(recomp_bundle[fld]) != bool(sync_meta.get(fld)):
                    errors.append(
                        f'recomputed_verdict_mismatch({fld}:saved={sync_meta.get(fld)},recomputed={recomp_bundle[fld]})'
                    )
            saved_gm = sync_meta.get('gripper_measurement') or {}
            recomp_gm = (recomp_bundle.get('sync_meta') or {}).get('gripper_measurement') or {}
            if bool(recomp_gm.get('is_dual_finger_measured')) != bool(saved_gm.get('is_dual_finger_measured')):
                errors.append(
                    f"recomputed_gripper_dual_mismatch(saved={saved_gm.get('is_dual_finger_measured')},"
                    f"recomputed={recomp_gm.get('is_dual_finger_measured')})"
                )

    roundtrip_verified = (len(errors) == 0) and (recomp_bundle is not None)
    tp_ok = bool(roundtrip_verified and recomp_bundle['time_pose_sync_verified'])
    obs_ok = bool(roundtrip_verified and recomp_bundle['observation_usable'])
    sync_ok = bool(roundtrip_verified and recomp_bundle['sync_verified'])
    start_ok = bool(roundtrip_verified and recomp_bundle['eligible_as_trusted_planning_start'])

    if sync_ok and recomp_bundle is not None:
        derived_g = recomp_bundle['gripper_capture_state']
    else:
        derived_g = GripperCaptureState(
            source='unknown',
            opening_m=None,
            provenance=f"roundtrip_blocked:{';'.join((errors + recomp_errors)[:3])}",
        )

    npz_file_sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        'frame_format': SYNC_OBSERVATION_SCHEMA if roundtrip_verified else 'synchronized_corrupted',
        'is_legacy_format': False,
        'historical_evidence_tier': 'synchronized_verified' if sync_ok else 'synchronized_unverified_or_corrupted',
        'roundtrip_verified': bool(roundtrip_verified),
        'time_pose_sync_verified': bool(tp_ok),
        'observation_usable': bool(obs_ok),
        'sync_verified': bool(sync_ok),
        'eligible_as_trusted_planning_start': bool(start_ok),
        'eligible_for_physical_submission': False,
        'roundtrip_errors': list(errors),
        'recomputed_errors': list(recomp_errors),
        'derived_gripper_capture_state': derived_g.to_dict(),
        'npz_file_sha256': npz_file_sha256,
        'verified_sync_meta': dict(sync_meta) if roundtrip_verified else None,
    }


def verify_multiframe_capture_sequence(
    captured_frames: Mapping[str, Mapping[str, Any]],
    *,
    expected_tags: Sequence[str] = ('F0', 'O', 'F1'),
    out_dir: str | Path | None = None,
    allow_reset_transition: bool = False,
    expected_capture_run_id: str | None = None,
    config: SyncCaptureConfig | None = None,
) -> dict[str, Any]:
    """核验多帧同步序列（如 F0 -> O -> F1）的顺序、唯一文件/哈希/帧键、共同采集 ID、代次、计数递增与落盘回读一致性。"""
    errors: list[str] = []
    per_tag: dict[str, Any] = {}
    prev_meta: Mapping[str, Any] | None = None
    prev_step: int | None = None
    prev_sample_step: int | None = None
    prev_frame_id: int | None = None
    prev_ts: float | None = None
    run_gen: int | None = None
    run_epoch: int | None = None
    run_capture_id: str | None = str(expected_capture_run_id) if expected_capture_run_id is not None else None
    seen_npz_paths: dict[str, str] = {}
    seen_npz_shas: dict[str, str] = {}
    seen_frame_keys: dict[tuple[int, int, int], str] = {}
    seen_record_shas: dict[str, str] = {}
    seen_arrays_shas: dict[str, str] = {}
    out_root = Path(out_dir).resolve() if out_dir is not None else None

    for tag in expected_tags:
        tag_s = str(tag)
        entry = captured_frames.get(tag_s)
        if not isinstance(entry, Mapping):
            errors.append(f'missing_frame_tag({tag_s})')
            per_tag[tag_s] = {'present': False, 'trusted': False}
            continue
        rep_meta = entry.get('sync_meta')
        if not isinstance(rep_meta, Mapping):
            errors.append(f'missing_sync_meta({tag_s})')
            per_tag[tag_s] = {'present': True, 'trusted': False}
            continue
        if entry.get('tag') is not None and str(entry.get('tag')) != tag_s:
            errors.append(f"entry_tag_mismatch({tag_s}:got={entry.get('tag')!r})")

        rt_ok = bool((entry.get('roundtrip_verification') or {}).get('roundtrip_verified'))
        disk_meta: Mapping[str, Any] | None = None
        npz_file_sha: str | None = None
        npz_abs_str: str | None = None

        if out_root is not None:
            npz_rel = entry.get('npz_file')
            if not npz_rel:
                errors.append(f'missing_npz_file({tag_s})')
                rt_ok = False
            else:
                npz_p = Path(str(npz_rel))
                npz_abs = npz_p.resolve() if npz_p.is_absolute() else (out_root / npz_p).resolve()
                npz_abs_str = str(npz_abs)
                if npz_abs_str in seen_npz_paths:
                    errors.append(f'duplicate_npz_file_path({tag_s}_duplicates_{seen_npz_paths[npz_abs_str]}:{npz_rel})')
                else:
                    seen_npz_paths[npz_abs_str] = tag_s
                if not npz_abs.is_file():
                    errors.append(f'npz_file_not_found({tag_s}:{npz_rel})')
                    rt_ok = False
                else:
                    rt_re = verify_synchronized_frame_npz_roundtrip(
                        npz_abs,
                        require_synchronized=True,
                        prev_frame_meta=prev_meta,
                        allow_reset_transition=allow_reset_transition,
                        config=config,
                    )
                    npz_file_sha = rt_re.get('npz_file_sha256')
                    disk_meta = rt_re.get('verified_sync_meta')
                    rt_ok = bool(rt_re['roundtrip_verified'] and rt_re['eligible_as_trusted_planning_start'])
                    if not rt_ok:
                        errors.append(
                            f"npz_sequence_roundtrip_failed({tag_s}:{rt_re['roundtrip_errors'] + rt_re['recomputed_errors']})"
                        )
                    if npz_file_sha:
                        if npz_file_sha in seen_npz_shas:
                            errors.append(f'duplicate_npz_file_sha256({tag_s}_duplicates_{seen_npz_shas[npz_file_sha]})')
                        else:
                            seen_npz_shas[npz_file_sha] = tag_s
                        if entry.get('npz_file_sha256') and str(entry.get('npz_file_sha256')) != npz_file_sha:
                            errors.append(f'report_vs_disk_npz_sha256_mismatch({tag_s})')
                    if isinstance(disk_meta, Mapping):
                        if rep_meta.get('sync_record_sha256') != disk_meta.get('sync_record_sha256'):
                            errors.append(f'report_vs_disk_sync_record_sha256_mismatch({tag_s})')
                        if rep_meta.get('sync_arrays_binding_sha256') != disk_meta.get('sync_arrays_binding_sha256'):
                            errors.append(f'report_vs_disk_sync_arrays_sha256_mismatch({tag_s})')
        elif not rt_ok:
            errors.append(f'roundtrip_not_verified({tag_s})')

        # 有落盘回读时以磁盘已验证的 sync_meta 为准，绝不轻信报告内拷贝！
        meta = disk_meta if isinstance(disk_meta, Mapping) else rep_meta
        gen = meta.get('reset_generation')
        ep = meta.get('camera_epoch')
        fid = meta.get('camera_frame_id')
        rstep = meta.get('read_step')
        sstep = meta.get('sample_step')
        sts = meta.get('sample_timestamp_sim_s')
        gm = meta.get('gripper_measurement') or {}
        sinfo = meta.get('sensor_update_info') or {}
        rec_sha = meta.get('sync_record_sha256')
        arr_sha = meta.get('sync_arrays_binding_sha256')
        meta_run_id = meta.get('capture_run_id')
        meta_tag = meta.get('capture_tag')
        meta_pose = meta.get('capture_pose_name')

        if meta_tag is not None and str(meta_tag) != tag_s:
            errors.append(f'npz_capture_tag_mismatch({tag_s}:npz_tag={meta_tag!r})')
        if meta_pose is not None and entry.get('pose_name') is not None and str(meta_pose) != str(entry.get('pose_name')):
            errors.append(f"npz_capture_pose_mismatch({tag_s}:npz={meta_pose!r},report={entry.get('pose_name')!r})")

        if expected_capture_run_id is not None:
            if meta_run_id is None or str(meta_run_id) != str(expected_capture_run_id):
                errors.append(f'capture_run_id_mismatch({tag_s}:expected={expected_capture_run_id!r},got={meta_run_id!r})')
        elif meta_run_id is not None:
            if run_capture_id is None:
                run_capture_id = str(meta_run_id)
            elif str(meta_run_id) != run_capture_id:
                errors.append(f'cross_run_capture_id_in_sequence({tag_s}:expected={run_capture_id!r},got={meta_run_id!r})')
        elif run_capture_id is not None:
            errors.append(f'missing_capture_run_id_in_frame({tag_s}:expected={run_capture_id!r})')

        if isinstance(rec_sha, str) and rec_sha:
            if rec_sha in seen_record_shas:
                errors.append(f'duplicate_sync_record_sha256({tag_s}_duplicates_{seen_record_shas[rec_sha]})')
            else:
                seen_record_shas[rec_sha] = tag_s
        if isinstance(arr_sha, str) and arr_sha:
            if arr_sha in seen_arrays_shas:
                errors.append(f'duplicate_sync_arrays_binding_sha256({tag_s}_duplicates_{seen_arrays_shas[arr_sha]})')
            else:
                seen_arrays_shas[arr_sha] = tag_s

        fkey_raw = meta.get('frame_key')
        if isinstance(fkey_raw, (list, tuple)) and len(fkey_raw) == 3:
            fkey_t = (int(fkey_raw[0]), int(fkey_raw[1]), int(fkey_raw[2]))
            if fkey_t in seen_frame_keys:
                errors.append(f'duplicate_frame_key({tag_s}_duplicates_{seen_frame_keys[fkey_t]}:{list(fkey_t)})')
            else:
                seen_frame_keys[fkey_t] = tag_s
        else:
            errors.append(f'invalid_frame_key({tag_s}:{fkey_raw!r})')

        if not bool(meta.get('sync_verified')) or not bool(meta.get('eligible_as_trusted_planning_start')):
            errors.append(f'frame_not_trusted({tag_s})')
        if not bool(gm.get('is_dual_finger_measured')):
            errors.append(f'frame_not_dual_finger_measured({tag_s})')
        if sinfo.get('sensor_frame_counter_advanced') is False:
            errors.append(f'frame_camera_counter_stalled({tag_s})')
        if bool(sinfo.get('aborted_during_capture', False)):
            errors.append(f'frame_aborted_during_capture({tag_s})')

        if run_gen is None and gen is not None:
            run_gen = int(gen)
        elif gen is not None and int(gen) != run_gen and not allow_reset_transition:
            errors.append(f'cross_reset_generation_in_sequence({tag_s}:expected={run_gen},got={gen})')

        if run_epoch is None and ep is not None:
            run_epoch = int(ep)
        elif ep is not None and int(ep) != run_epoch and not allow_reset_transition:
            errors.append(f'cross_camera_epoch_in_sequence({tag_s}:expected={run_epoch},got={ep})')

        if prev_step is not None and rstep is not None and int(rstep) <= int(prev_step):
            errors.append(f'non_increasing_read_step_in_sequence({tag_s}:prev={prev_step},cur={rstep})')
        if rstep is not None:
            prev_step = int(rstep)

        if prev_sample_step is not None and sstep is not None and int(sstep) <= int(prev_sample_step):
            errors.append(f'non_increasing_sample_step_in_sequence({tag_s}:prev={prev_sample_step},cur={sstep})')
        if sstep is not None:
            prev_sample_step = int(sstep)

        if (
            prev_frame_id is not None and fid is not None
            and not allow_reset_transition
            and int(fid) <= int(prev_frame_id)
        ):
            errors.append(f'non_increasing_camera_frame_id_in_sequence({tag_s}:prev={prev_frame_id},cur={fid})')
        if fid is not None:
            prev_frame_id = int(fid)

        if prev_ts is not None and sts is not None and float(sts) <= float(prev_ts) + 1e-9 and not allow_reset_transition:
            errors.append(f'non_increasing_timestamp_in_sequence({tag_s}:prev={prev_ts},cur={sts})')
        if sts is not None:
            prev_ts = float(sts)

        per_tag[tag_s] = {
            'present': True,
            'frame_id': fid,
            'frame_key': list(fkey_raw) if isinstance(fkey_raw, (list, tuple)) else None,
            'sample_step': sstep,
            'read_step': rstep,
            'reset_generation': gen,
            'camera_epoch': ep,
            'capture_run_id': meta_run_id,
            'capture_tag': meta_tag,
            'npz_file_sha256': npz_file_sha,
            'dual_finger_measured': bool(gm.get('is_dual_finger_measured')),
            'roundtrip_verified': bool(rt_ok),
            'trusted': bool(rt_ok and meta.get('eligible_as_trusted_planning_start')),
        }
        prev_meta = meta

    return {
        'sequence_verified': len(errors) == 0,
        'expected_tags': list(expected_tags),
        'run_reset_generation': run_gen,
        'run_camera_epoch': run_epoch,
        'capture_run_id': run_capture_id,
        'errors': errors,
        'per_tag': per_tag,
    }


__all__ = [
    'LEFT_FINGER_JOINT_NAME',
    'RIGHT_FINGER_JOINT_NAME',
    'SYNC_OBSERVATION_SCHEMA',
    'SyncCaptureConfig',
    'capture_synchronized_observation',
    'compute_gripper_metric_gap',
    'save_synchronized_frame_npz',
    'validate_synchronized_frame_bundle',
    'verify_multiframe_capture_sequence',
    'verify_synchronized_frame_npz_roundtrip',
]
