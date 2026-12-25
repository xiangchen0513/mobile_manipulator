"""GPU 服务器端实机静态采集严格验收入口（exp12_real_offline · 任务 A）。

定位与边界：
1. 本模块位于服务器侧，直接复用 `real_io.records.load` 与 `perception.rgbd.backproject`，
   不修改 exp11 哈希锁定的 `real_io/*` 或 `perception/real_replay.py`。
2. 针对旧回放入口未校验的四类反例（RGB-D 超 30 ms、声明反馈时龄与重算值不一致、
   关节单位改成 deg、CameraInfo 与实际图像尺寸/内参/标定签名不一致）以及序列中间帧异常，
   实施逐帧与整组严格校验。
3. 验收未通过（`accepted == False`）时，下游量测（任务 B）与机械臂坐标核对（任务 C）
   必须被 `require_audit_accepted()` 阻断，禁止输出异常后仍继续量测。
4. 显式区分三种数据来源（`field_new_capture` / `historical_real_demo` / `synthetic_fixture`）
   及两种落盘格式（`nuc_static_v1` / `legacy_demo_camera_only`），并明确列举哪些信息
   落盘后已无法再核实，绝不把缺失字段当作已验证。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.real_io.records import load as load_real_frame

VALID_DATA_ORIGINS: tuple[str, ...] = (
    'field_new_capture',
    'historical_real_demo',
    'synthetic_fixture',
)

EXPECTED_STREAMS: tuple[str, str] = ('color', 'aligned_depth_to_color')
EXPECTED_DISTORTION_SIZES: dict[str, tuple[int, ...]] = {
    '': (0,),
    'plumb_bob': (5,),
    'rational_polynomial': (8,),
}
REQUIRED_CAMERA_INFO_KEYS: tuple[str, ...] = (
    'stamp_ns',
    'frame_id',
    'width',
    'height',
    'distortion_model',
    'D',
    'K',
    'R',
    'P',
    'binning',
    'roi',
)
REQUIRED_ROI_KEYS: tuple[str, ...] = ('x_offset', 'y_offset', 'width', 'height', 'do_rectify')
REQUIRED_ARM_KEYS: tuple[str, ...] = (
    'feedback',
    'feedback_age_at_pair_ms',
    'sdk_report_time_basis',
    'joint_names',
    'joint_unit',
)


class CaptureAuditError(ValueError):
    """实机采集严格验收失败或请求了未放行的下游能力。"""

    def __init__(self, message: str, *, audit: StrictCaptureAuditResult | None = None):
        super().__init__(message)
        self.audit = audit


@dataclass(frozen=True)
class StrictAuditConfig:
    """与 real_io/capture.py 及 real_io/records.py 对齐的严格验收容差。

    注意：`static_arm_*_jump_guard_*` 仅为防止同一静止会话内混入机械臂换姿的
    粗粒度未标定护栏；真实硬件停稳噪声容差须待取得现场实机静止数据后再标定，
    本阶段严禁提前冻结物理误差阈值。
    """
    max_rgb_depth_sync_delta_ms: float = 30.0
    max_feedback_age_ms: float = 100.0
    feedback_age_consistency_tol_ms: float = 1e-2
    expected_optical_frame: str = 'camera_color_optical_frame'
    expected_joint_names: tuple[str, ...] = (
        'xarm_joint1',
        'xarm_joint2',
        'xarm_joint3',
        'xarm_joint4',
        'xarm_joint5',
        'xarm_joint6',
    )
    expected_joint_unit: str = 'rad'
    expected_time_basis: str = 'NUC monotonic reception, not exposure'
    require_nonzero_valid_depth: bool = True
    allow_legacy_demo_format: bool = True
    # Provisional gross-motion guards for single-view static capture (NOT calibrated physical noise thresholds)
    static_arm_joint_jump_guard_rad: float = 0.02
    static_arm_pose_pos_jump_guard_mm: float = 5.0
    static_arm_pose_rot_jump_guard_rad: float = 0.05

    def __post_init__(self) -> None:
        _validate_audit_config(self)


@dataclass(frozen=True)
class AuditIssue:
    """单条可定位的验收异常记录（精确到帧号、文件、字段、期望值与实际值）。"""
    code: str
    frame_index: int | None
    frame_file: str | None
    field: str
    expected: str
    actual: str
    message_zh: str


@dataclass(frozen=True)
class StrictCaptureAuditResult:
    """整组实机采集目录的严格验收报告（B/C 下游任务的唯一准入凭据）。"""
    accepted: bool
    capture_dir: str
    data_origin: str
    record_format: str
    frame_count: int
    arm_frames: int
    complete_json_verified: bool
    session_id: str | None
    calibration_id: str | None
    optical_frame: str | None
    image_hw: tuple[int, int] | None
    intrinsics_K: list[list[float]] | None
    timing_summary: dict[str, Any]
    verified_checks: list[str]
    unverifiable_on_disk: list[dict[str, str]]
    issues: list[AuditIssue]
    allowed_capabilities: list[str]
    blocked_capabilities: dict[str, dict[str, Any]]
    audit_config: dict[str, Any] = field(default_factory=dict)
    origin_format_compatibility: dict[str, Any] = field(default_factory=dict)
    static_consistency: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_strict_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _camera_info_signature(info: dict[str, Any]) -> str:
    """严格复现 real_io/camera.py::calibration_from_info 的 16 位 SHA256 几何签名。"""
    geometry = {k: v for k, v in info.items() if k != 'stamp_ns'}
    return hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()[:16]


def build_complete_camera_info_report(
    *,
    width: int,
    height: int,
    K: np.ndarray | Sequence[Sequence[float]],
    frame_id: str = 'camera_color_optical_frame',
    stamp_ns: int = 10_000_000_000,
    distortion_model: str = 'plumb_bob',
    D: Sequence[float] | None = None,
) -> tuple[dict[str, Any], str]:
    """按 real_io/camera.py::camera_info_report 实际写出格式构造完整 CameraInfo 字典与签名。"""
    k_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    r_mat = np.eye(3, dtype=np.float64)
    p_mat = np.column_stack((k_mat, np.zeros(3, dtype=np.float64)))
    if D is None:
        d_len = EXPECTED_DISTORTION_SIZES[distortion_model][0]
        d_list = [0.0] * d_len
    else:
        d_list = [float(x) for x in D]
    report = {
        'stamp_ns': int(stamp_ns),
        'frame_id': str(frame_id),
        'width': int(width),
        'height': int(height),
        'distortion_model': str(distortion_model),
        'D': d_list,
        'K': k_mat.reshape(-1).tolist(),
        'R': r_mat.reshape(-1).tolist(),
        'P': p_mat.reshape(-1).tolist(),
        'binning': [0, 0],
        'roi': {
            'x_offset': 0,
            'y_offset': 0,
            'width': 0,
            'height': 0,
            'do_rectify': False,
        },
    }
    return report, _camera_info_signature(report)


def _validate_single_camera_info(
    stream: str,
    info: Any,
    *,
    frame_idx: int,
    frame_file: str,
    frame: RGBDFrame,
    issues: list[AuditIssue],
) -> tuple[np.ndarray | None, str | None]:
    prefix = f'extra.camera_info.{stream}'
    if not isinstance(info, dict):
        issues.append(AuditIssue(
            code='camera_info_not_dict',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=prefix,
            expected='dict matching camera_info_report()',
            actual=type(info).__name__,
            message_zh=f'{stream} CameraInfo 不是字典对象。',
        ))
        return None, None

    missing = [k for k in REQUIRED_CAMERA_INFO_KEYS if k not in info]
    if missing:
        issues.append(AuditIssue(
            code='camera_info_missing_keys',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=prefix,
            expected=str(list(REQUIRED_CAMERA_INFO_KEYS)),
            actual=f'missing={missing}',
            message_zh=f'{stream} CameraInfo 缺少必要标定字段：{missing}。',
        ))
        return None, None

    img_h, img_w = int(frame.depth_m.shape[0]), int(frame.depth_m.shape[1])

    if not _is_strict_int(info['stamp_ns']) or info['stamp_ns'] <= 0:
        issues.append(AuditIssue(
            code='camera_info_invalid_stamp_ns',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.stamp_ns',
            expected='positive int nanoseconds',
            actual=repr(info['stamp_ns']),
            message_zh=f'{stream} CameraInfo.stamp_ns 不是正整数纳秒时间戳。',
        ))

    if not _is_strict_int(info['width']) or info['width'] != img_w:
        issues.append(AuditIssue(
            code='camera_info_width_mismatch',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.width',
            expected=str(img_w),
            actual=repr(info['width']),
            message_zh=f'{stream} CameraInfo.width={info["width"]!r} 与实际图像宽度 {img_w} 不一致。',
        ))

    if not _is_strict_int(info['height']) or info['height'] != img_h:
        issues.append(AuditIssue(
            code='camera_info_height_mismatch',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.height',
            expected=str(img_h),
            actual=repr(info['height']),
            message_zh=f'{stream} CameraInfo.height={info["height"]!r} 与实际图像高度 {img_h} 不一致。',
        ))

    if info['frame_id'] != frame.rgb_frame_id:
        issues.append(AuditIssue(
            code='camera_info_frame_id_mismatch',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.frame_id',
            expected=repr(frame.rgb_frame_id),
            actual=repr(info['frame_id']),
            message_zh=f'{stream} CameraInfo.frame_id 与图像光学坐标系不一致。',
        ))

    d_model = info['distortion_model']
    d_raw = info['D']
    if d_model not in EXPECTED_DISTORTION_SIZES or not isinstance(d_raw, list) or len(d_raw) not in EXPECTED_DISTORTION_SIZES[d_model]:
        issues.append(AuditIssue(
            code='camera_info_unsupported_distortion',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.distortion_model/D',
            expected=f'model in {list(EXPECTED_DISTORTION_SIZES)} with matching D length',
            actual=f'model={d_model!r}, len(D)={len(d_raw) if isinstance(d_raw, list) else type(d_raw).__name__}',
            message_zh=f'{stream} CameraInfo 畸变模型或系数长度不符合针孔约定。',
        ))
    else:
        if not all(_is_strict_number(v) for v in d_raw) or any(float(v) != 0.0 for v in d_raw):
            issues.append(AuditIssue(
                code='camera_info_nonzero_distortion',
                frame_index=frame_idx,
                frame_file=frame_file,
                field=f'{prefix}.D',
                expected='all zeros (confirmed undistorted pinhole)',
                actual=repr(d_raw),
                message_zh=f'{stream} CameraInfo 包含非零或非法畸变系数 D，禁止按无畸变针孔静默处理。',
            ))

    k_mat: np.ndarray | None = None
    try:
        k_flat = info['K']
        if not isinstance(k_flat, list) or len(k_flat) != 9 or not all(_is_strict_number(v) for v in k_flat):
            raise ValueError('K must be 9 finite numbers')
        k_mat = np.asarray(k_flat, dtype=np.float64).reshape(3, 3)
        if (k_mat[0, 0] <= 0 or k_mat[1, 1] <= 0 or k_mat[0, 1] != 0 or k_mat[1, 0] != 0
                or not np.allclose(k_mat[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-8)):
            issues.append(AuditIssue(
                code='camera_info_invalid_K',
                frame_index=frame_idx,
                frame_file=frame_file,
                field=f'{prefix}.K',
                expected='valid pinhole K (fx>0, fy>0, skew=0, row2=[0,0,1])',
                actual=repr(k_mat.tolist()),
                message_zh=f'{stream} CameraInfo.K 不满足针孔内参约束。',
            ))
        elif not np.allclose(k_mat, frame.intrinsics.astype(np.float64), rtol=1e-6, atol=1e-5):
            issues.append(AuditIssue(
                code='camera_info_K_mismatch_frame',
                frame_index=frame_idx,
                frame_file=frame_file,
                field=f'{prefix}.K',
                expected=repr(frame.intrinsics.tolist()),
                actual=repr(k_mat.tolist()),
                message_zh=f'{stream} CameraInfo.K 与帧内保存的 intrinsics 数组不一致。',
            ))
    except Exception as exc:
        issues.append(AuditIssue(
            code='camera_info_malformed_K',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.K',
            expected='9 finite numbers',
            actual=f'{exc}: {info["K"]!r}',
            message_zh=f'{stream} CameraInfo.K 格式非法。',
        ))

    try:
        r_flat = info['R']
        p_flat = info['P']
        if (not isinstance(r_flat, list) or len(r_flat) != 9 or not all(_is_strict_number(v) for v in r_flat)
                or not isinstance(p_flat, list) or len(p_flat) != 12 or not all(_is_strict_number(v) for v in p_flat)):
            raise ValueError('R must be 9 and P must be 12 finite numbers')
        r_mat = np.asarray(r_flat, dtype=np.float64).reshape(3, 3)
        p_mat = np.asarray(p_flat, dtype=np.float64).reshape(3, 4)
        if k_mat is not None and (
            not np.allclose(r_mat, np.eye(3), rtol=0.0, atol=1e-6)
            or not np.allclose(p_mat[:, :3], k_mat, rtol=1e-6, atol=1e-5)
            or np.any(p_mat[:, 3] != 0.0)
        ):
            issues.append(AuditIssue(
                code='camera_info_RP_inconsistent',
                frame_index=frame_idx,
                frame_file=frame_file,
                field=f'{prefix}.R/P',
                expected='R=I3, P[:,:3]=K, P[:,3]=0',
                actual=f'R={r_mat.tolist()}, P={p_mat.tolist()}',
                message_zh=f'{stream} CameraInfo 的 R/P 与无畸变针孔矩阵 K 不一致。',
            ))
    except Exception as exc:
        issues.append(AuditIssue(
            code='camera_info_malformed_RP',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.R/P',
            expected='R(9) and P(12) finite numbers',
            actual=str(exc),
            message_zh=f'{stream} CameraInfo 的 R/P 格式非法。',
        ))

    binning = info['binning']
    if (not isinstance(binning, list) or len(binning) != 2
            or not all(_is_strict_int(b) and b in (0, 1) for b in binning)):
        issues.append(AuditIssue(
            code='camera_info_unsupported_binning',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.binning',
            expected='[0|1, 0|1]',
            actual=repr(binning),
            message_zh=f'{stream} CameraInfo.binning 不为无降采样配置。',
        ))

    roi = info['roi']
    if not isinstance(roi, dict) or any(k not in roi for k in REQUIRED_ROI_KEYS):
        issues.append(AuditIssue(
            code='camera_info_malformed_roi',
            frame_index=frame_idx,
            frame_file=frame_file,
            field=f'{prefix}.roi',
            expected=str(list(REQUIRED_ROI_KEYS)),
            actual=repr(roi),
            message_zh=f'{stream} CameraInfo.roi 缺少必要字段。',
        ))
    else:
        full_roi = (
            _is_strict_int(roi['x_offset']) and roi['x_offset'] == 0
            and _is_strict_int(roi['y_offset']) and roi['y_offset'] == 0
            and roi['do_rectify'] is False
            and _is_strict_int(roi['width']) and _is_strict_int(roi['height'])
            and (roi['width'], roi['height']) in ((0, 0), (img_w, img_h))
        )
        if not full_roi:
            issues.append(AuditIssue(
                code='camera_info_unsupported_roi',
                frame_index=frame_idx,
                frame_file=frame_file,
                field=f'{prefix}.roi',
                expected=f'full-frame unrectified ROI for {img_w}x{img_h}',
                actual=repr(roi),
                message_zh=f'{stream} CameraInfo.roi 非全幅无裁切配置。',
            ))

    sig = _camera_info_signature(info)
    return k_mat, sig


def _validate_arm_block(
    arm: Any,
    *,
    frame_idx: int,
    frame_file: str,
    frame: RGBDFrame,
    config: StrictAuditConfig,
    prev_fb_received: float | None,
    issues: list[AuditIssue],
) -> tuple[float | None, float | None, float | None, dict[str, np.ndarray] | None]:
    """严格检查 nuc_static_v1 的 arm 块，返回 (recomputed_age_ms, declared_vs_recomputed_diff_ms, fb_received, valid_vectors)。"""
    if not isinstance(arm, dict):
        issues.append(AuditIssue(
            code='arm_block_not_dict',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm',
            expected='dict',
            actual=type(arm).__name__,
            message_zh='extra.arm 不是字典对象。',
        ))
        return None, None, None, None

    missing = [k for k in REQUIRED_ARM_KEYS if k not in arm]
    if missing:
        issues.append(AuditIssue(
            code='arm_block_missing_keys',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm',
            expected=str(list(REQUIRED_ARM_KEYS)),
            actual=f'missing={missing}',
            message_zh=f'extra.arm 缺少必要元数据字段：{missing}。',
        ))
        return None, None, None, None

    if arm.get('joint_names') != list(config.expected_joint_names):
        issues.append(AuditIssue(
            code='arm_joint_names_mismatch',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.joint_names',
            expected=repr(list(config.expected_joint_names)),
            actual=repr(arm.get('joint_names')),
            message_zh='机械臂关节名称或顺序与 xarm_joint1..6 约定不一致。',
        ))

    if arm.get('joint_unit') != config.expected_joint_unit:
        issues.append(AuditIssue(
            code='arm_joint_unit_mismatch',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.joint_unit',
            expected=repr(config.expected_joint_unit),
            actual=repr(arm.get('joint_unit')),
            message_zh=f'机械臂关节单位声明为 {arm.get("joint_unit")!r}，与约定 {config.expected_joint_unit!r} 冲突。',
        ))

    if arm.get('sdk_report_time_basis') != config.expected_time_basis:
        issues.append(AuditIssue(
            code='arm_time_basis_mismatch',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.sdk_report_time_basis',
            expected=repr(config.expected_time_basis),
            actual=repr(arm.get('sdk_report_time_basis')),
            message_zh='机械臂反馈时钟基准声明与 NUC 收包单调时钟约定不符。',
        ))

    fb = arm.get('feedback')
    if not isinstance(fb, dict):
        issues.append(AuditIssue(
            code='arm_feedback_not_dict',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback',
            expected='dict',
            actual=type(fb).__name__,
            message_zh='extra.arm.feedback 不是字典对象。',
        ))
        return None, None, None, None

    if arm.get('mock') is True or fb.get('mock') is True:
        issues.append(AuditIssue(
            code='arm_mock_forbidden',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.mock',
            expected='False or absent',
            actual='True',
            message_zh='禁止将 mock 机械臂状态作为真机反馈接受。',
        ))

    if fb.get('connected') is not True:
        issues.append(AuditIssue(
            code='arm_not_connected',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.connected',
            expected='True',
            actual=repr(fb.get('connected')),
            message_zh='机械臂反馈未连接。',
        ))

    if fb.get('stationary') is not True:
        issues.append(AuditIssue(
            code='arm_not_stationary',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.stationary',
            expected='True',
            actual=repr(fb.get('stationary')),
            message_zh='机械臂反馈非停稳状态（stationary != True）。',
        ))

    if not _is_strict_int(fb.get('error')) or fb.get('error') != 0:
        issues.append(AuditIssue(
            code='arm_error_nonzero',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.error',
            expected='0',
            actual=repr(fb.get('error')),
            message_zh='机械臂控制器存在未清除错误码。',
        ))

    if not _is_strict_int(fb.get('queued')) or fb.get('queued') != 0:
        issues.append(AuditIssue(
            code='arm_queued_nonzero',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.queued',
            expected='0',
            actual=repr(fb.get('queued')),
            message_zh='机械臂控制器存在排队指令（queued != 0）。',
        ))

    valid_vectors: dict[str, np.ndarray] = {}
    for vkey in ('joints', 'pose_mm_rad', 'tcp_offset_mm_rad'):
        vec = fb.get(vkey)
        if not isinstance(vec, list) or len(vec) != 6 or not all(_is_strict_number(x) for x in vec):
            issues.append(AuditIssue(
                code=f'arm_invalid_{vkey}',
                frame_index=frame_idx,
                frame_file=frame_file,
                field=f'extra.arm.feedback.{vkey}',
                expected='list of 6 finite numbers (no bool)',
                actual=repr(vec),
                message_zh=f'extra.arm.feedback.{vkey} 不是 6 维有限数值向量。',
            ))
        else:
            valid_vectors[vkey] = np.asarray(vec, dtype=np.float64)
    vecs_out = valid_vectors if len(valid_vectors) == 3 else None

    fb_recv = fb.get('received')
    if not _is_strict_number(fb_recv) or float(fb_recv) <= 0.0:
        issues.append(AuditIssue(
            code='arm_invalid_received',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.received',
            expected='positive finite monotonic seconds',
            actual=repr(fb_recv),
            message_zh='机械臂反馈 received 时间戳非法。',
        ))
        return None, None, None, vecs_out

    fb_recv_f = float(fb_recv)
    if prev_fb_received is not None and fb_recv_f < prev_fb_received:
        issues.append(AuditIssue(
            code='arm_feedback_received_regressed',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.received',
            expected=f'>= {prev_fb_received}',
            actual=repr(fb_recv_f),
            message_zh='相邻帧机械臂反馈 received 单调时间戳出现倒退。',
        ))

    recomputed_age_ms = (frame.received_monotonic_ns * 1e-9 - fb_recv_f) * 1000.0
    if not (0.0 <= recomputed_age_ms <= config.max_feedback_age_ms):
        issues.append(AuditIssue(
            code='arm_recomputed_age_out_of_range',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback.received',
            expected=f'recomputed age in [0, {config.max_feedback_age_ms}] ms',
            actual=f'{recomputed_age_ms:.4f} ms',
            message_zh=f'按原始单调时钟重算的反馈时龄 {recomputed_age_ms:.3f} ms 超出允许范围 [0, {config.max_feedback_age_ms}] ms。',
        ))

    declared_age = arm.get('feedback_age_at_pair_ms')
    age_diff_ms: float | None = None
    if not _is_strict_number(declared_age):
        issues.append(AuditIssue(
            code='arm_declared_age_invalid',
            frame_index=frame_idx,
            frame_file=frame_file,
            field='extra.arm.feedback_age_at_pair_ms',
            expected=f'finite number matching recomputed {recomputed_age_ms:.4f} ms',
            actual=repr(declared_age),
            message_zh='声明的 feedback_age_at_pair_ms 非有限数值。',
        ))
    else:
        declared_f = float(declared_age)
        age_diff_ms = abs(declared_f - recomputed_age_ms)
        if not (0.0 <= declared_f <= config.max_feedback_age_ms):
            issues.append(AuditIssue(
                code='arm_declared_age_out_of_range',
                frame_index=frame_idx,
                frame_file=frame_file,
                field='extra.arm.feedback_age_at_pair_ms',
                expected=f'[0, {config.max_feedback_age_ms}] ms',
                actual=f'{declared_f:.4f} ms',
                message_zh=f'声明反馈时龄 {declared_f:.3f} ms 超出允许上限 {config.max_feedback_age_ms} ms。',
            ))
        if age_diff_ms > config.feedback_age_consistency_tol_ms:
            issues.append(AuditIssue(
                code='arm_declared_vs_recomputed_age_mismatch',
                frame_index=frame_idx,
                frame_file=frame_file,
                field='extra.arm.feedback_age_at_pair_ms',
                expected=f'{recomputed_age_ms:.4f} ms (±{config.feedback_age_consistency_tol_ms} ms)',
                actual=f'{declared_f:.4f} ms (diff={age_diff_ms:.4f} ms)',
                message_zh=(
                    f'声明反馈时龄 ({declared_f:.3f} ms) 与按原始时间差重算值 ({recomputed_age_ms:.3f} ms) '
                    f'不一致（差 {age_diff_ms:.3f} ms），拒绝接受派生字段伪造/失配数据。'
                ),
            ))

    return recomputed_age_ms, age_diff_ms, fb_recv_f, vecs_out


def _build_unverifiable_list(record_format: str, *, arm_frames: int = 0) -> list[dict[str, str]]:
    items: list[dict[str, str]] = [
        {
            'item': 'declared_data_origin_not_cryptographically_proven',
            'reason_zh': 'data_origin 由调用方显式声明，用于约束落盘格式与报告归类，声明本身无法在离线落盘文件上证明数据的物理采集真实性。',
        },
        {
            'item': 'exposure_to_arm_simultaneity',
            'reason_zh': 'received 为 NUC 上 SDK 回调收包单调时钟，而非相机曝光时刻，落盘后无法证明曝光瞬间关节零运动。',
        },
        {
            'item': 'external_base_and_scene_stability',
            'reason_zh': 'stationary 仅来自机械臂控制器报告，落盘后无法核实底盘未被推碰、桌面/物体未移动或其他进程未发动作。',
        },
        {
            'item': 'physical_scale_and_hardware_alignment',
            'reason_zh': 'CameraInfo 自洽仅验证驱动声明一致，无法替代带实测尺度参照的平面/长度量测（须经任务 B 核验）。',
        },
        {
            'item': 'controller_world_offset_and_external_accuracy',
            'reason_zh': 'CarNav 当前状态未上报 controller world_offset，且控制器正运动学与 URDF 共享名义参数，落盘后无法直接证明外部空间精度或手眼外参正确。',
        },
    ]
    if arm_frames >= 2:
        items.append({
            'item': 'real_arm_static_noise_floor_uncalibrated',
            'reason_zh': '跨帧机械臂静止检查当前仅使用粗粒度换姿护栏拦截显著姿态跳变；真实硬件停稳后的细粒度抖动容差尚未冻结，须待首次实机静止采集后标定。',
        })
    if record_format == 'legacy_demo_camera_only':
        items.insert(0, {
            'item': 'legacy_missing_complete_json_and_camera_info_and_arm',
            'reason_zh': '旧 demo 录像无 complete.json（无法识别尾部截断）、无双路 CameraInfo（无法重算 D/R/P/ROI/binning 及标定签名）、无机械臂反馈（缺失字段不可计为已验证）。',
        })
    return items


def _build_capabilities(
    *,
    accepted: bool,
    record_format: str,
    arm_frames: int,
    frame_count: int,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    if not accepted:
        return [], {
            'camera_optical_pointcloud': {'reason_zh': '严格验收未通过，禁止继续执行点云处理。'},
            'camera_optical_metrology': {'reason_zh': '严格验收未通过，禁止继续执行平面与尺度量测。'},
            'stationary_arm_feedback_fk_check': {'reason_zh': '严格验收未通过，禁止继续执行机械臂坐标核对。'},
            'world_frame_fusion_grasp_planning': {'reason_zh': '严格验收未通过，且缺少标定手眼外参、底盘位姿与真实掩膜。'},
        }

    allowed = [
        'camera_optical_pointcloud',
        'camera_optical_metrology',
    ]
    blocked: dict[str, dict[str, Any]] = {
        'world_frame_multiview_fusion': {
            'missing': ['calibrated_T_end_optical', 'T_world_base', 'real_target_and_obstacle_masks'],
            'reason_zh': '缺少经跨视角核验的手眼外参、底盘位姿与真实目标掩膜，禁止补单位矩阵或仿真真值。',
        },
        'grasp_generation_and_planning': {
            'missing': ['calibrated_T_end_optical', 'T_world_base', 'real_target_and_obstacle_masks', 'measured_static_scene_structure'],
            'reason_zh': '缺少世界/基座系点云、真实掩膜及实测静态支撑结构，当前阶段仅限相机光学系量测与机械臂只读坐标核对。',
        },
    }
    if record_format == 'nuc_static_v1' and arm_frames == frame_count and frame_count > 0:
        allowed.append('stationary_arm_feedback_fk_check')
    else:
        blocked['stationary_arm_feedback_fk_check'] = {
            'missing': ['nuc_static_v1 --with-arm stationary feedback'],
            'reason_zh': '当前记录为纯相机数据（无停稳机械臂反馈），禁止以零关节角补齐。',
        }
    return allowed, blocked


def _validate_audit_config(config: StrictAuditConfig) -> None:
    for fname in (
        'max_rgb_depth_sync_delta_ms',
        'max_feedback_age_ms',
        'feedback_age_consistency_tol_ms',
        'static_arm_joint_jump_guard_rad',
        'static_arm_pose_pos_jump_guard_mm',
        'static_arm_pose_rot_jump_guard_rad',
    ):
        val = getattr(config, fname)
        if not _is_strict_number(val) or float(val) <= 0.0:
            raise ValueError(f'StrictAuditConfig.{fname} must be a positive finite number, got {val!r}')


def load_audited_capture_frames(
    capture_dir: str | Path,
    *,
    data_origin: str,
    config: StrictAuditConfig = StrictAuditConfig(),
) -> tuple[StrictCaptureAuditResult, list[tuple[RGBDFrame, dict[str, Any] | None]]]:
    """执行整组与逐帧严格验收，返回 `(audit_result, loaded_frames)`。

    注意：
    1. `data_origin` 必须由调用方显式指定，且将与实际落盘格式核对兼容性：
       声明为 `field_new_capture` 时必须为含完整 `complete.json` 的 `nuc_static_v1` 会话，
       禁止将旧 `legacy_demo_camera_only` 录像按现场新采集放行。
    2. 即使返回了内部读取到的帧列表，当 `audit_result.accepted` 为 `False` 时，
       `loaded_frames` 会被清空返回 `[]`，强制下游必须先通过 `require_audit_accepted()`。
    """
    if not isinstance(data_origin, str) or data_origin not in VALID_DATA_ORIGINS:
        raise ValueError(f'Invalid data_origin={data_origin!r}; expected one of {VALID_DATA_ORIGINS}')
    _validate_audit_config(config)

    cdir = Path(capture_dir).resolve()
    issues: list[AuditIssue] = []
    verified_checks: list[str] = []

    if not cdir.is_dir():
        issues.append(AuditIssue(
            code='capture_dir_not_found',
            frame_index=None,
            frame_file=None,
            field='capture_dir',
            expected='existing directory',
            actual=str(cdir),
            message_zh='指定采集目录不存在。',
        ))
        allowed, blocked = _build_capabilities(accepted=False, record_format='unknown_or_corrupt', arm_frames=0, frame_count=0)
        return StrictCaptureAuditResult(
            accepted=False,
            capture_dir=str(cdir),
            data_origin=data_origin,
            record_format='unknown_or_corrupt',
            frame_count=0,
            arm_frames=0,
            complete_json_verified=False,
            session_id=None,
            calibration_id=None,
            optical_frame=None,
            image_hw=None,
            intrinsics_K=None,
            timing_summary={},
            verified_checks=[],
            unverifiable_on_disk=_build_unverifiable_list('unknown_or_corrupt'),
            issues=issues,
            allowed_capabilities=allowed,
            blocked_capabilities=blocked,
            audit_config=asdict(config),
        ), []

    files = sorted(cdir.glob('frame_*.npz'))
    if not files:
        issues.append(AuditIssue(
            code='no_frame_files',
            frame_index=None,
            frame_file=None,
            field='frame_*.npz',
            expected='>= 1 contiguous frame_0000.npz..',
            actual='0 files',
            message_zh='目录中未找到任何 frame_*.npz 文件。',
        ))
        allowed, blocked = _build_capabilities(accepted=False, record_format='unknown_or_corrupt', arm_frames=0, frame_count=0)
        return StrictCaptureAuditResult(
            accepted=False,
            capture_dir=str(cdir),
            data_origin=data_origin,
            record_format='unknown_or_corrupt',
            frame_count=0,
            arm_frames=0,
            complete_json_verified=False,
            session_id=None,
            calibration_id=None,
            optical_frame=None,
            image_hw=None,
            intrinsics_K=None,
            timing_summary={},
            verified_checks=[],
            unverifiable_on_disk=_build_unverifiable_list('unknown_or_corrupt'),
            issues=issues,
            allowed_capabilities=allowed,
            blocked_capabilities=blocked,
            audit_config=asdict(config),
        ), []

    # Check contiguous numbering across all frame files
    numbering_ok = True
    for idx, fpath in enumerate(files):
        expected_stem = f'frame_{idx:04d}'
        if fpath.stem != expected_stem:
            numbering_ok = False
            issues.append(AuditIssue(
                code='frame_sequence_gap',
                frame_index=idx,
                frame_file=fpath.name,
                field='filename',
                expected=f'{expected_stem}.npz',
                actual=fpath.name,
                message_zh=f'帧序号不连续：索引 {idx} 期望 {expected_stem}.npz，实际为 {fpath.name}。',
            ))
    if numbering_ok:
        verified_checks.append('contiguous_frame_numbering')

    loaded: list[tuple[RGBDFrame, dict[str, Any] | None]] = []
    first_frame: RGBDFrame | None = None
    first_extra: dict[str, Any] | None = None
    first_sig_pair: tuple[str, str] | None = None
    record_format = 'unknown_or_corrupt'
    complete_verified = False

    prev_rgb_ns: int | None = None
    prev_depth_ns: int | None = None
    prev_recv_ns: int | None = None
    prev_fb_recv: float | None = None

    sync_deltas_ms: list[float] = []
    recomputed_ages_ms: list[float] = []
    age_diffs_ms: list[float] = []
    rgb_stamps: list[int] = []
    depth_stamps: list[int] = []
    arm_frames = 0
    arm_static_records: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    max_sync_ns = int(round(config.max_rgb_depth_sync_delta_ms * 1_000_000.0))

    for idx, fpath in enumerate(files):
        fname = fpath.name
        try:
            frame, extra = load_real_frame(fpath)
        except Exception as exc:
            issues.append(AuditIssue(
                code='frame_load_or_records_validation_failed',
                frame_index=idx,
                frame_file=fname,
                field='npz',
                expected='valid RGBDFrame + optional nuc_static_v1 extra',
                actual=f'{type(exc).__name__}: {exc}',
                message_zh=f'第 {idx} 帧 ({fname}) 读取或基础校验失败：{exc}',
            ))
            continue

        loaded.append((frame, extra))
        rgb_stamps.append(int(frame.rgb_stamp_ns))
        depth_stamps.append(int(frame.depth_stamp_ns))

        # First valid frame determines format & identity anchor
        if first_frame is None:
            first_frame = frame
            first_extra = extra
            record_format = 'nuc_static_v1' if extra is not None else 'legacy_demo_camera_only'
            if record_format == 'legacy_demo_camera_only' and not config.allow_legacy_demo_format:
                issues.append(AuditIssue(
                    code='legacy_format_disallowed',
                    frame_index=idx,
                    frame_file=fname,
                    field='extra',
                    expected='nuc_static_v1 extra metadata',
                    actual='None (legacy_demo_camera_only)',
                    message_zh='当前配置禁止加载无 CameraInfo/complete.json 的旧 demo 格式。',
                ))

        # 1) RGB-D sync skew tolerance (aligned with real_io/capture.py 30 ms)
        sync_ns = abs(int(frame.rgb_stamp_ns) - int(frame.depth_stamp_ns))
        sync_ms = sync_ns / 1e6
        sync_deltas_ms.append(sync_ms)
        if sync_ns > max_sync_ns:
            issues.append(AuditIssue(
                code='rgb_depth_sync_delta_exceeded',
                frame_index=idx,
                frame_file=fname,
                field='rgb_stamp_ns - depth_stamp_ns',
                expected=f'<= {config.max_rgb_depth_sync_delta_ms} ms ({max_sync_ns} ns)',
                actual=f'{sync_ms:.3f} ms ({sync_ns} ns)',
                message_zh=f'第 {idx} 帧 RGB 与深度时间差 {sync_ms:.3f} ms 超过采集端上限 {config.max_rgb_depth_sync_delta_ms} ms。',
            ))

        # 2) Non-empty valid depth check
        if config.require_nonzero_valid_depth and int(frame.valid_depth_mask.sum()) == 0:
            issues.append(AuditIssue(
                code='empty_valid_depth',
                frame_index=idx,
                frame_file=fname,
                field='valid_depth_mask',
                expected='> 0 valid depth pixels',
                actual='0',
                message_zh=f'第 {idx} 帧有效深度像素数为 0。',
            ))

        # 3) Temporal monotonicity across frames
        if prev_rgb_ns is not None and int(frame.rgb_stamp_ns) <= prev_rgb_ns:
            issues.append(AuditIssue(
                code='rgb_stamp_nonincreasing',
                frame_index=idx,
                frame_file=fname,
                field='rgb_stamp_ns',
                expected=f'> {prev_rgb_ns}',
                actual=str(frame.rgb_stamp_ns),
                message_zh=f'第 {idx} 帧 rgb_stamp_ns 未严格递增。',
            ))
        if prev_depth_ns is not None and int(frame.depth_stamp_ns) <= prev_depth_ns:
            issues.append(AuditIssue(
                code='depth_stamp_nonincreasing',
                frame_index=idx,
                frame_file=fname,
                field='depth_stamp_ns',
                expected=f'> {prev_depth_ns}',
                actual=str(frame.depth_stamp_ns),
                message_zh=f'第 {idx} 帧 depth_stamp_ns 未严格递增。',
            ))
        if prev_recv_ns is not None and int(frame.received_monotonic_ns) < prev_recv_ns:
            issues.append(AuditIssue(
                code='received_monotonic_regressed',
                frame_index=idx,
                frame_file=fname,
                field='received_monotonic_ns',
                expected=f'>= {prev_recv_ns}',
                actual=str(frame.received_monotonic_ns),
                message_zh=f'第 {idx} 帧 received_monotonic_ns 出现单调时钟倒退。',
            ))
        prev_rgb_ns = int(frame.rgb_stamp_ns)
        prev_depth_ns = int(frame.depth_stamp_ns)
        prev_recv_ns = int(frame.received_monotonic_ns)

        # 4) Cross-frame stream identity checks vs frame 0
        if idx > 0 and first_frame is not None:
            if (extra is not None) != (first_extra is not None):
                issues.append(AuditIssue(
                    code='mixed_record_format',
                    frame_index=idx,
                    frame_file=fname,
                    field='extra',
                    expected=f'extra present == {first_extra is not None}',
                    actual=f'extra present == {extra is not None}',
                    message_zh=f'第 {idx} 帧落盘格式与首帧不一致（混杂旧格式与 nuc_static_v1）。',
                ))
            if frame.session_id != first_frame.session_id:
                issues.append(AuditIssue(
                    code='session_id_mismatch',
                    frame_index=idx,
                    frame_file=fname,
                    field='session_id',
                    expected=repr(first_frame.session_id),
                    actual=repr(frame.session_id),
                    message_zh=f'第 {idx} 帧 session_id 与首帧不一致（混会话）。',
                ))
            if frame.calibration_id != first_frame.calibration_id:
                issues.append(AuditIssue(
                    code='calibration_id_mismatch',
                    frame_index=idx,
                    frame_file=fname,
                    field='calibration_id',
                    expected=repr(first_frame.calibration_id),
                    actual=repr(frame.calibration_id),
                    message_zh=f'第 {idx} 帧 calibration_id 与首帧不一致。',
                ))
            if frame.rgb_frame_id != first_frame.rgb_frame_id:
                issues.append(AuditIssue(
                    code='optical_frame_changed',
                    frame_index=idx,
                    frame_file=fname,
                    field='rgb_frame_id',
                    expected=repr(first_frame.rgb_frame_id),
                    actual=repr(frame.rgb_frame_id),
                    message_zh=f'第 {idx} 帧光学坐标系与首帧不一致。',
                ))
            if frame.depth_m.shape != first_frame.depth_m.shape:
                issues.append(AuditIssue(
                    code='image_shape_changed',
                    frame_index=idx,
                    frame_file=fname,
                    field='depth_m.shape',
                    expected=repr(first_frame.depth_m.shape),
                    actual=repr(frame.depth_m.shape),
                    message_zh=f'第 {idx} 帧图像分辨率与首帧不一致。',
                ))
            if not np.array_equal(frame.intrinsics, first_frame.intrinsics):
                issues.append(AuditIssue(
                    code='intrinsics_changed',
                    frame_index=idx,
                    frame_file=fname,
                    field='intrinsics',
                    expected=repr(first_frame.intrinsics.tolist()),
                    actual=repr(frame.intrinsics.tolist()),
                    message_zh=f'第 {idx} 帧内参矩阵 K 与首帧不一致。',
                ))
            first_has_arm = bool(first_extra is not None and first_extra.get('arm') is not None)
            cur_has_arm = bool(extra is not None and extra.get('arm') is not None)
            if cur_has_arm != first_has_arm:
                issues.append(AuditIssue(
                    code='arm_presence_inconsistent',
                    frame_index=idx,
                    frame_file=fname,
                    field='extra.arm',
                    expected=f'present == {first_has_arm}',
                    actual=f'present == {cur_has_arm}',
                    message_zh=f'第 {idx} 帧机械臂反馈有无与首帧不一致。',
                ))

        # 5) nuc_static_v1 strict extra checks (CameraInfo + calibration signature + Arm block)
        if extra is not None:
            if frame.rgb_frame_id != config.expected_optical_frame:
                issues.append(AuditIssue(
                    code='unexpected_optical_frame',
                    frame_index=idx,
                    frame_file=fname,
                    field='rgb_frame_id',
                    expected=repr(config.expected_optical_frame),
                    actual=repr(frame.rgb_frame_id),
                    message_zh=f'第 {idx} 帧光学坐标系不是预期的 {config.expected_optical_frame!r}。',
                ))

            cam_infos = extra.get('camera_info')
            if not isinstance(cam_infos, dict) or set(cam_infos.keys()) != set(EXPECTED_STREAMS):
                issues.append(AuditIssue(
                    code='camera_info_streams_invalid',
                    frame_index=idx,
                    frame_file=fname,
                    field='extra.camera_info',
                    expected=repr(list(EXPECTED_STREAMS)),
                    actual=repr(sorted(cam_infos.keys()) if isinstance(cam_infos, dict) else type(cam_infos).__name__),
                    message_zh=f'第 {idx} 帧 extra.camera_info 缺少 color 或 aligned_depth_to_color 流。',
                ))
            else:
                k_color, sig_color = _validate_single_camera_info(
                    'color', cam_infos['color'], frame_idx=idx, frame_file=fname, frame=frame, issues=issues
                )
                k_depth, sig_depth = _validate_single_camera_info(
                    'aligned_depth_to_color', cam_infos['aligned_depth_to_color'],
                    frame_idx=idx, frame_file=fname, frame=frame, issues=issues
                )
                if k_color is not None and k_depth is not None:
                    c_i, d_i = cam_infos['color'], cam_infos['aligned_depth_to_color']
                    if ((c_i.get('width'), c_i.get('height'), c_i.get('frame_id'))
                            != (d_i.get('width'), d_i.get('height'), d_i.get('frame_id'))
                            or not np.allclose(k_color, k_depth, rtol=1e-6, atol=1e-5)):
                        issues.append(AuditIssue(
                            code='camera_info_pair_mismatch',
                            frame_index=idx,
                            frame_file=fname,
                            field='extra.camera_info.{color,aligned_depth_to_color}',
                            expected='identical width, height, frame_id, and K across both streams',
                            actual=f'color=({c_i.get("width")}x{c_i.get("height")},{c_i.get("frame_id")}), depth=({d_i.get("width")}x{d_i.get("height")},{d_i.get("frame_id")})',
                            message_zh=f'第 {idx} 帧彩色与对齐深度两路 CameraInfo 几何不一致。',
                        ))
                if sig_color is not None and sig_depth is not None:
                    expected_cid = f'{sig_color}:{sig_depth}'
                    if frame.calibration_id != expected_cid:
                        issues.append(AuditIssue(
                            code='calibration_id_signature_mismatch',
                            frame_index=idx,
                            frame_file=fname,
                            field='calibration_id',
                            expected=repr(expected_cid),
                            actual=repr(frame.calibration_id),
                            message_zh=f'第 {idx} 帧 calibration_id 与按双路 CameraInfo 重算的几何签名不一致。',
                        ))
                    if first_sig_pair is None:
                        first_sig_pair = (sig_color, sig_depth)
                    elif (sig_color, sig_depth) != first_sig_pair:
                        issues.append(AuditIssue(
                            code='camera_info_signature_changed',
                            frame_index=idx,
                            frame_file=fname,
                            field='extra.camera_info',
                            expected=repr(first_sig_pair),
                            actual=repr((sig_color, sig_depth)),
                            message_zh=f'第 {idx} 帧双路 CameraInfo 几何签名相对首帧发生变化。',
                        ))

            if extra.get('arm') is not None:
                arm_frames += 1
                recomp_age, age_diff, fb_recv, vecs = _validate_arm_block(
                    extra['arm'],
                    frame_idx=idx,
                    frame_file=fname,
                    frame=frame,
                    config=config,
                    prev_fb_received=prev_fb_recv,
                    issues=issues,
                )
                if recomp_age is not None:
                    recomputed_ages_ms.append(recomp_age)
                if age_diff is not None:
                    age_diffs_ms.append(age_diff)
                if fb_recv is not None:
                    prev_fb_recv = fb_recv
                if vecs is not None:
                    arm_static_records.append(
                        (idx, fname, vecs['joints'], vecs['pose_mm_rad'], vecs['tcp_offset_mm_rad'])
                    )

    # 6) complete.json verification
    complete_path = cdir / 'complete.json'
    if record_format == 'nuc_static_v1' or complete_path.exists():
        if record_format != 'nuc_static_v1':
            issues.append(AuditIssue(
                code='unexpected_complete_json_for_legacy',
                frame_index=None,
                frame_file='complete.json',
                field='complete.json',
                expected='absent for legacy_demo_camera_only',
                actual='present',
                message_zh='旧格式目录中出现了意外的 complete.json。',
            ))
        elif not complete_path.is_file():
            issues.append(AuditIssue(
                code='missing_complete_json',
                frame_index=None,
                frame_file='complete.json',
                field='complete.json',
                expected='complete.json matching frames/session_id/with_arm',
                actual='missing',
                message_zh='nuc_static_v1 采集目录缺少 complete.json，不得投入对照或量测。',
            ))
        else:
            try:
                comp = json.loads(complete_path.read_text(encoding='utf-8'))
            except Exception as exc:
                issues.append(AuditIssue(
                    code='malformed_complete_json',
                    frame_index=None,
                    frame_file='complete.json',
                    field='complete.json',
                    expected='valid JSON object',
                    actual=str(exc),
                    message_zh=f'complete.json 解析失败：{exc}',
                ))
            else:
                expected_with_arm = bool(first_extra is not None and first_extra.get('arm') is not None)
                expected_comp = {
                    'frames': len(files),
                    'session_id': first_frame.session_id if first_frame is not None else '',
                    'with_arm': expected_with_arm,
                }
                if (not isinstance(comp, dict)
                        or set(comp.keys()) != {'frames', 'session_id', 'with_arm'}
                        or not _is_strict_int(comp.get('frames'))
                        or type(comp.get('with_arm')) is not bool
                        or comp != expected_comp):
                    issues.append(AuditIssue(
                        code='complete_json_mismatch',
                        frame_index=None,
                        frame_file='complete.json',
                        field='complete.json',
                        expected=repr(expected_comp),
                        actual=repr(comp),
                        message_zh='complete.json 内容与实际帧数、会话 ID 或 with_arm 状态不一致。',
                    ))
                else:
                    complete_verified = True
                    verified_checks.append('complete_json_exact_match')

    # 7) Data origin vs record format compatibility check
    origin_format_ok = True
    if first_frame is not None:
        if data_origin == 'field_new_capture' and record_format != 'nuc_static_v1':
            origin_format_ok = False
            issues.append(AuditIssue(
                code='origin_format_incompatible',
                frame_index=None,
                frame_file=None,
                field='data_origin/record_format',
                expected="record_format='nuc_static_v1' with verified complete.json for data_origin='field_new_capture'",
                actual=f'data_origin={data_origin!r}, record_format={record_format!r}, complete_json_verified={complete_verified}',
                message_zh=(
                    '声明为现场新采集（field_new_capture），但目录为无 complete.json/双路 CameraInfo 的旧格式 '
                    '（legacy_demo_camera_only）；现场新采集必须满足完整 nuc_static_v1 会话，'
                    '若为历史录像请显式声明 --data-origin historical_real_demo。'
                ),
            ))
        elif any(i.code == 'legacy_format_disallowed' for i in issues):
            origin_format_ok = False
    origin_format_compatibility = {
        'declared_data_origin': data_origin,
        'observed_record_format': record_format,
        'complete_json_verified': complete_verified,
        'compatible': origin_format_ok and (data_origin != 'field_new_capture' or complete_verified),
        'provenance_note_zh': (
            'data_origin 由调用方显式声明，仅用于约束所需落盘格式与报告归类；'
            '来源声明本身无法在离线文件上证明物理采集真实性。'
        ),
    }

    # 8) Cross-frame static-capture consistency check for arm feedback (joints, pose, TCP)
    static_consistency: dict[str, Any]
    if len(arm_static_records) >= 2:
        _, _, j0, p0, tcp0 = arm_static_records[0]
        j_mat = np.stack([rec[2] for rec in arm_static_records], axis=0)
        p_mat = np.stack([rec[3] for rec in arm_static_records], axis=0)
        j_spread = j_mat.max(axis=0) - j_mat.min(axis=0)
        max_j_spread = float(j_spread.max())

        # Position spread & max displacement from frame 0 (mm)
        pos_spread_axes = p_mat[:, :3].max(axis=0) - p_mat[:, :3].min(axis=0)
        pos_disp_from_0 = [float(np.linalg.norm(rec[3][:3] - p0[:3])) for rec in arm_static_records]
        max_pos_disp_0 = max(pos_disp_from_0)
        # Pairwise max Euclidean pos jump across the session (handles +/- symmetric drift around frame 0)
        pos_pairwise_max = 0.0
        for a_i in range(len(arm_static_records)):
            for b_i in range(a_i + 1, len(arm_static_records)):
                d_ab = float(np.linalg.norm(p_mat[b_i, :3] - p_mat[a_i, :3]))
                if d_ab > pos_pairwise_max:
                    pos_pairwise_max = d_ab

        # Euler-order-agnostic wrapped angle component diffs from frame 0 & pairwise max (rad)
        rot_diffs_from_0 = [
            np.abs(np.arctan2(np.sin(rec[3][3:] - p0[3:]), np.cos(rec[3][3:] - p0[3:])))
            for rec in arm_static_records
        ]
        rot_comp_max_from_0 = np.stack(rot_diffs_from_0, axis=0).max(axis=0)
        rot_pairwise_max_comp = np.zeros(3, dtype=np.float64)
        for a_i in range(len(arm_static_records)):
            for b_i in range(a_i + 1, len(arm_static_records)):
                d_rot = np.abs(np.arctan2(
                    np.sin(p_mat[b_i, 3:] - p_mat[a_i, 3:]),
                    np.cos(p_mat[b_i, 3:] - p_mat[a_i, 3:]),
                ))
                rot_pairwise_max_comp = np.maximum(rot_pairwise_max_comp, d_rot)
        max_rot_comp_rad = float(rot_pairwise_max_comp.max())

        tcp_constant = True
        joint_jump_flagged = False
        pose_jump_flagged = False

        for fidx, fname, j_k, p_k, tcp_k in arm_static_records[1:]:
            if not np.allclose(tcp_k, tcp0, rtol=0.0, atol=1e-6):
                tcp_constant = False
                issues.append(AuditIssue(
                    code='arm_tcp_offset_changed_across_frames',
                    frame_index=fidx,
                    frame_file=fname,
                    field='extra.arm.feedback.tcp_offset_mm_rad',
                    expected=repr([round(float(x), 6) for x in tcp0]),
                    actual=repr([round(float(x), 6) for x in tcp_k]),
                    message_zh=f'第 {fidx} 帧控制器 TCP 偏移相对首帧发生变化，同一静止会话内禁止修改 TCP 配置。',
                ))

            j_delta_k = float(np.abs(j_k - j0).max())
            if j_delta_k > config.static_arm_joint_jump_guard_rad:
                joint_jump_flagged = True
                issues.append(AuditIssue(
                    code='arm_static_joints_changed_across_frames',
                    frame_index=fidx,
                    frame_file=fname,
                    field='extra.arm.feedback.joints',
                    expected=f'max |q - q0| <= {config.static_arm_joint_jump_guard_rad} rad (provisional gross-motion guard)',
                    actual=f'max |q - q0| = {j_delta_k:.6f} rad (per-axis spread={[round(float(x), 6) for x in j_spread]})',
                    message_zh=(
                        f'第 {fidx} 帧实测关节角相对首帧跳变 {j_delta_k:.4f} rad，违背单视角静止采集假设；'
                        '多姿态 FK 核对须按姿态分别建会话，禁止将机械臂换姿混入静止相机序列。'
                    ),
                ))

            p_disp_k = float(np.linalg.norm(p_k[:3] - p0[:3]))
            r_diff_k = float(np.abs(np.arctan2(np.sin(p_k[3:] - p0[3:]), np.cos(p_k[3:] - p0[3:]))).max())
            if (p_disp_k > config.static_arm_pose_pos_jump_guard_mm
                    or r_diff_k > config.static_arm_pose_rot_jump_guard_rad):
                pose_jump_flagged = True
                issues.append(AuditIssue(
                    code='arm_static_pose_changed_across_frames',
                    frame_index=fidx,
                    frame_file=fname,
                    field='extra.arm.feedback.pose_mm_rad',
                    expected=(
                        f'pos_disp <= {config.static_arm_pose_pos_jump_guard_mm} mm and '
                        f'rot_comp_diff <= {config.static_arm_pose_rot_jump_guard_rad} rad (provisional gross-motion guard)'
                    ),
                    actual=f'pos_disp={p_disp_k:.3f} mm, max_rot_comp_diff={r_diff_k:.5f} rad',
                    message_zh=(
                        f'第 {fidx} 帧控制器位姿相对首帧发生显著变化（平移 {p_disp_k:.3f} mm，角度分量最大差 {r_diff_k:.4f} rad），'
                        '违背同视角静止采集假设。'
                    ),
                ))

        if not joint_jump_flagged and max_j_spread > config.static_arm_joint_jump_guard_rad:
            joint_jump_flagged = True
            issues.append(AuditIssue(
                code='arm_static_joints_changed_across_frames',
                frame_index=None,
                frame_file=None,
                field='extra.arm.feedback.joints',
                expected=f'session max joint spread <= {config.static_arm_joint_jump_guard_rad} rad (provisional gross-motion guard)',
                actual=f'max_joint_spread_rad={max_j_spread:.6f}',
                message_zh=f'整组静止序列的跨帧关节跨度 {max_j_spread:.4f} rad 超出粗粒度换姿护栏，违背单视角静止假设。',
            ))

        if not pose_jump_flagged and (
            pos_pairwise_max > config.static_arm_pose_pos_jump_guard_mm
            or max_rot_comp_rad > config.static_arm_pose_rot_jump_guard_rad
        ):
            pose_jump_flagged = True
            issues.append(AuditIssue(
                code='arm_static_pose_changed_across_frames',
                frame_index=None,
                frame_file=None,
                field='extra.arm.feedback.pose_mm_rad',
                expected=(
                    f'session pos_span <= {config.static_arm_pose_pos_jump_guard_mm} mm and '
                    f'rot_comp_span <= {config.static_arm_pose_rot_jump_guard_rad} rad (provisional gross-motion guard)'
                ),
                actual=f'pos_span={pos_pairwise_max:.3f} mm, rot_comp_span={max_rot_comp_rad:.5f} rad',
                message_zh='整组静止序列的跨帧控制器位姿跨度超出粗粒度换姿护栏，违背单视角静止假设。',
            ))

        gross_violation = (not tcp_constant) or joint_jump_flagged or pose_jump_flagged
        static_consistency = {
            'applicable': True,
            'arm_frames_checked': len(arm_static_records),
            'tcp_offset_constant': tcp_constant,
            'joint_spread_rad_per_axis': [round(float(x), 6) for x in j_spread],
            'max_joint_spread_rad': round(max_j_spread, 6),
            'controller_pos_spread_mm_per_axis': [round(float(x), 4) for x in pos_spread_axes],
            'controller_pos_max_disp_from_frame0_mm': round(max_pos_disp_0, 4),
            'controller_pos_max_pairwise_disp_mm': round(pos_pairwise_max, 4),
            'controller_rot_max_comp_diff_from_frame0_rad': [round(float(x), 6) for x in rot_comp_max_from_0],
            'controller_rot_max_pairwise_comp_diff_rad': round(max_rot_comp_rad, 6),
            'gross_motion_or_tcp_change_detected': gross_violation,
            'threshold_calibration_status': 'provisional_gross_motion_guard_uncalibrated_until_live_capture',
            'provisional_guards': {
                'static_arm_joint_jump_guard_rad': float(config.static_arm_joint_jump_guard_rad),
                'static_arm_pose_pos_jump_guard_mm': float(config.static_arm_pose_pos_jump_guard_mm),
                'static_arm_pose_rot_jump_guard_rad': float(config.static_arm_pose_rot_jump_guard_rad),
            },
            'fine_static_jitter_verdict': (
                'violated_gross_pose_or_tcp_change'
                if gross_violation
                else 'no_gross_jump_fine_threshold_uncalibrated_pending_live_capture'
            ),
            'note_zh': (
                '当前跨帧检查仅使用粗粒度未标定护栏拦截显著换姿或 TCP 配置变更，'
                '防止多姿态混入单一静止会话或被误算成相机抖动；细粒度物理静止容差须待现场实机采图后标定。'
            ),
        }
    else:
        static_consistency = {
            'applicable': False,
            'arm_frames_checked': len(arm_static_records),
            'reason': 'single_frame_or_no_arm_feedback',
            'threshold_calibration_status': 'not_applicable_requires_ge_2_arm_frames',
            'note_zh': '跨帧机械臂静止一致性检查需要 >= 2 帧有效带臂记录；当前目录为纯相机或单帧数据，未检查机械臂跨帧静止性。',
        }

    # Summarize checks that actually ran and passed
    if origin_format_compatibility['compatible'] and first_frame is not None:
        verified_checks.append('origin_and_record_format_compatible')
    if not any(i.code == 'rgb_depth_sync_delta_exceeded' for i in issues) and loaded:
        verified_checks.append(f'rgb_depth_sync_delta_le_{config.max_rgb_depth_sync_delta_ms:g}ms')
    if not any(i.code in ('rgb_stamp_nonincreasing', 'depth_stamp_nonincreasing', 'received_monotonic_regressed') for i in issues) and loaded:
        verified_checks.append('per_frame_timestamp_monotonicity')
    if not any(i.code in ('session_id_mismatch', 'calibration_id_mismatch', 'optical_frame_changed', 'image_shape_changed', 'intrinsics_changed', 'mixed_record_format', 'arm_presence_inconsistent') for i in issues) and loaded:
        verified_checks.append('cross_frame_stream_identity_constant')
    if record_format == 'nuc_static_v1' and not any(i.code.startswith('camera_info_') or i.code == 'calibration_id_signature_mismatch' for i in issues) and loaded:
        verified_checks.append('dual_camera_info_geometry_and_signature_verified')
    if arm_frames > 0 and not any(i.code.startswith('arm_') for i in issues):
        verified_checks.append('stationary_arm_feedback_units_basis_and_recomputed_age_verified')
    if len(arm_static_records) >= 2 and not static_consistency.get('gross_motion_or_tcp_change_detected'):
        verified_checks.append('cross_frame_arm_tcp_constant_and_no_gross_pose_jump_provisional')

    accepted = (len(issues) == 0 and len(loaded) == len(files) and first_frame is not None)
    allowed, blocked = _build_capabilities(
        accepted=accepted,
        record_format=record_format,
        arm_frames=arm_frames,
        frame_count=len(files),
    )

    timing_summary: dict[str, Any] = {
        'first_rgb_stamp_ns': rgb_stamps[0] if rgb_stamps else None,
        'last_rgb_stamp_ns': rgb_stamps[-1] if rgb_stamps else None,
        'first_depth_stamp_ns': depth_stamps[0] if depth_stamps else None,
        'last_depth_stamp_ns': depth_stamps[-1] if depth_stamps else None,
        'sequence_duration_s': (
            round((rgb_stamps[-1] - rgb_stamps[0]) * 1e-9, 6) if len(rgb_stamps) >= 2 else 0.0
        ),
        'max_rgb_depth_delta_ms': round(max(sync_deltas_ms), 6) if sync_deltas_ms else None,
        'max_recomputed_feedback_age_ms': round(max(recomputed_ages_ms), 6) if recomputed_ages_ms else None,
        'max_declared_vs_recomputed_age_diff_ms': round(max(age_diffs_ms), 6) if age_diffs_ms else None,
    }

    result = StrictCaptureAuditResult(
        accepted=accepted,
        capture_dir=str(cdir),
        data_origin=data_origin,
        record_format=record_format,
        frame_count=len(files),
        arm_frames=arm_frames,
        complete_json_verified=complete_verified,
        session_id=(first_frame.session_id if first_frame is not None else None),
        calibration_id=(first_frame.calibration_id if first_frame is not None else None),
        optical_frame=(first_frame.rgb_frame_id if first_frame is not None else None),
        image_hw=(
            (int(first_frame.depth_m.shape[0]), int(first_frame.depth_m.shape[1]))
            if first_frame is not None else None
        ),
        intrinsics_K=(
            [[float(x) for x in row] for row in first_frame.intrinsics.tolist()]
            if first_frame is not None else None
        ),
        timing_summary=timing_summary,
        verified_checks=verified_checks,
        unverifiable_on_disk=_build_unverifiable_list(record_format, arm_frames=arm_frames),
        issues=issues,
        allowed_capabilities=allowed,
        blocked_capabilities=blocked,
        audit_config=asdict(config),
        origin_format_compatibility=origin_format_compatibility,
        static_consistency=static_consistency,
    )
    return result, (loaded if accepted else [])


def audit_real_capture_dir(
    capture_dir: str | Path,
    *,
    data_origin: str,
    config: StrictAuditConfig = StrictAuditConfig(),
) -> StrictCaptureAuditResult:
    """对整组实机采集目录执行严格离线验收，仅返回结构化验收结果。"""
    result, _ = load_audited_capture_frames(capture_dir, data_origin=data_origin, config=config)
    return result


def require_audit_accepted(
    audit: StrictCaptureAuditResult,
    *,
    capability: str | None = None,
) -> None:
    """硬门控：验收失败或未放行指定能力时立即抛出 CaptureAuditError，阻止下游量测。"""
    if not audit.accepted:
        summary = '; '.join(
            f"[f={i.frame_index}:{i.field}] {i.code} ({i.actual} != {i.expected})"
            for i in audit.issues[:5]
        )
        raise CaptureAuditError(
            f'Strict capture audit REJECTED ({len(audit.issues)} issue(s)) for {audit.capture_dir}: {summary}',
            audit=audit,
        )
    if capability is not None and capability not in audit.allowed_capabilities:
        reason = audit.blocked_capabilities.get(capability, {}).get('reason_zh', 'capability not permitted')
        raise CaptureAuditError(
            f'Capture audit passed basic format check but BLOCKED capability {capability!r}: {reason}',
            audit=audit,
        )


__all__ = [
    'VALID_DATA_ORIGINS',
    'CaptureAuditError',
    'StrictAuditConfig',
    'AuditIssue',
    'StrictCaptureAuditResult',
    'build_complete_camera_info_report',
    'load_audited_capture_frames',
    'audit_real_capture_dir',
    'require_audit_accepted',
]
