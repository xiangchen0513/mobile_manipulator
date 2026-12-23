"""机械臂只读反馈与 URDF 正运动学显式坐标核对（exp12_real_offline · 任务 C）。

核心原则：
1. 必须先通过任务 A 的严格验收入口（`require_audit_accepted(..., capability='stationary_arm_feedback_fk_check')`）；
   验收失败或纯相机记录时直接拒绝执行，绝不补零关节角。
2. 明确区分 `UrdfArmChain` 默认末端（`xarm_xarm_gripper_base_link`，与 `xarm_link6`/`xarm_link_eef` 零偏移）
   与仿真抓取 TCP（`xarm_link_tcp`，+172 mm Z）及真机控制器 TCP（`feedback.pose_mm_rad` 与 `feedback.tcp_offset_mm_rad`），
   绝不把默认夹爪基座直接等同于控制器 TCP。
3. 所有待比较的基座、末端、长度/角度单位、欧拉角约定与 TCP 偏移模式必须由调用方显式声明；
   缺少任何一项定义时仅输出结构化缺口清单（`status='incomplete_convention_specification'`），
   **严禁按残差最小自动枚举猜测坐标解释**。
4. 明确区分“控制器与 URDF 模型运动学一致性”与“外部三维空间测量精度”：
   二者共享关节编码器与名义连杆参数，一致不能证明外部空间精度或手眼标定正确。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.kinematics.chain import UrdfArmChain
from mobile_manipulator.perception.real_capture_audit import (
    StrictAuditConfig,
    StrictCaptureAuditResult,
    load_audited_capture_frames,
    require_audit_accepted,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.real_io.frame import RGBDFrame

VALID_POS_UNITS: tuple[str, ...] = ('mm', 'm')
VALID_ROT_UNITS: tuple[str, ...] = ('rad', 'deg')
VALID_EULER_CONVENTIONS: tuple[str, ...] = (
    'extrinsic_xyz',   # R = Rz(rz) @ Ry(ry) @ Rx(rx) — matches URDF rpy & CarNav trans_utils.euler2rotm
    'intrinsic_zyx',   # identical rotation matrix Rz(rz) @ Ry(ry) @ Rx(rx) for [rx, ry, rz] = [roll, pitch, yaw]
    'intrinsic_xyz',   # R = Rx(rx) @ Ry(ry) @ Rz(rz)
    'extrinsic_zyx',   # identical rotation matrix Rx(rx) @ Ry(ry) @ Rz(rz) for [rx, ry, rz]
)
VALID_TCP_OFFSET_MODES: tuple[str, ...] = (
    'apply_feedback_tcp_offset_on_flange',  # T_model = T_base @ T_urdf(q) @ T_tcp(feedback.tcp_offset_mm_rad)
    'none_already_at_target_frame',         # T_model = T_base @ T_urdf(q)
    'explicit_fixed_offset',                # T_model = T_base @ T_urdf(q) @ T_tcp(explicit_tcp_offset)
)

# Read-only reference summary grounded in CarNav 92aeb7b60e8b8f65732697c9c4ee2a66d3eaa2ab & kinematics_v02.urdf
CARNAV_AND_URDF_CONTRACT_REFERENCE: dict[str, Any] = {
    'carnav_readonly_commit': '92aeb7b60e8b8f65732697c9c4ee2a66d3eaa2ab',
    'carnav_status_topic': '/arm/teleop/status (std_msgs/String JSON)',
    'carnav_sdk_init': 'XArmAPI(xarm_ip, is_radian=True) in sdk_backend.py',
    'carnav_feedback_fields': {
        'joints': '6 floats, xarm_joint1..6, rad (SDK data["joints"][:6])',
        'pose_mm_rad': '6 floats [x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad], controller TCP in controller base frame',
        'tcp_offset_mm_rad': '6 floats [x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad], controller TCP relative to flange',
        'tcp_load': '[mass_kg, [cx, cy, cz]]',
        'received': 'NUC time.monotonic() seconds at SDK report callback (NOT camera exposure time)',
        'status_flags': 'connected, stationary, error, warning, state, mode, queued, firmware',
    },
    'carnav_not_reported_in_status': [
        'controller world_offset (base coordinate offset in xArm controller — must be checked on-site)',
        'xArm6 hardware kinematics revision / DH variant',
        'external spatial accuracy or calibrated hand-eye transform T_end_optical',
    ],
    'urdf_arm_chain_defaults': {
        'urdf_file': 'description/runtime/kinematics_v02.urdf',
        'default_root_link': 'xarm_link_base',
        'default_end_link': 'xarm_xarm_gripper_base_link (zero offset from xarm_link6 and xarm_link_eef)',
        'sim_tcp_link': 'xarm_link_tcp (+0.172 m along +Z from xarm_xarm_gripper_base_link, NOT guaranteed equal to real controller TCP)',
        'base_footprint_to_xarm_link_base_m': [0.051, 0.0, 0.122],
        'fk_units': 'position in m, rotation as scipy Rotation (URDF rpy = Rz @ Ry @ Rx), joints in rad',
    },
}


@dataclass(frozen=True)
class ArmPoseComparisonConfig:
    """机械臂反馈与 URDF FK 核对的显式坐标约定配置（缺失项绝不自动猜测）。"""
    urdf_root_link: str | None = None
    urdf_end_link: str | None = None
    controller_pose_pos_unit: str | None = None
    controller_pose_rot_unit: str | None = None
    controller_euler_convention: str | None = None
    tcp_offset_mode: str | None = None
    tcp_offset_pos_unit: str | None = None
    tcp_offset_rot_unit: str | None = None
    tcp_offset_euler_convention: str | None = None
    explicit_tcp_offset: tuple[float, float, float, float, float, float] | None = None
    base_frames_identical: bool | None = None
    base_mount_offset: tuple[float, float, float, float, float, float] | None = None
    base_mount_pos_unit: str | None = None
    base_mount_rot_unit: str | None = None
    base_mount_euler_convention: str | None = None
    urdf_path: str | None = None
    consistency_pos_tol_mm: float = 2.0
    consistency_rot_tol_deg: float = 0.5


def euler_xyz_to_rotmat(rx_rad: float, ry_rad: float, rz_rad: float, convention: str) -> np.ndarray:
    """按显式声明的欧拉角约定构造 3x3 旋转矩阵（输入严格为 [rx, ry, rz] 弧度）。"""
    if convention not in VALID_EULER_CONVENTIONS:
        raise ValueError(f'Unsupported euler_convention={convention!r}; valid={VALID_EULER_CONVENTIONS}')
    cx, sx = math.cos(rx_rad), math.sin(rx_rad)
    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if convention in ('extrinsic_xyz', 'intrinsic_zyx'):
        return Rz @ Ry @ Rx
    return Rx @ Ry @ Rz


def _is_strict_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float, np.integer, np.floating))
        and not isinstance(val, (bool, np.bool_))
        and math.isfinite(float(val))
    )


def _is_valid_pose6(val: Any) -> bool:
    if isinstance(val, (str, bytes)):
        return False
    if isinstance(val, np.ndarray):
        if val.ndim != 1 or val.shape[0] != 6 or val.dtype == np.bool_:
            return False
        return all(_is_strict_finite_number(x) for x in val.tolist())
    if not isinstance(val, (list, tuple)) or len(val) != 6:
        return False
    return all(_is_strict_finite_number(x) for x in val)


def pose6_to_matrix(
    pose6: Sequence[float],
    *,
    pos_unit: str,
    rot_unit: str,
    euler_convention: str,
) -> np.ndarray:
    """将 6 维位姿 [x, y, z, rx, ry, rz] 按显式单位与欧拉角约定转为 4x4 齐次变换矩阵（平移单位米）。"""
    if not isinstance(pos_unit, str) or pos_unit not in VALID_POS_UNITS:
        raise ValueError(f'Unsupported pos_unit={pos_unit!r}; valid={VALID_POS_UNITS}')
    if not isinstance(rot_unit, str) or rot_unit not in VALID_ROT_UNITS:
        raise ValueError(f'Unsupported rot_unit={rot_unit!r}; valid={VALID_ROT_UNITS}')
    if not _is_valid_pose6(pose6):
        raise ValueError(f'Expected 6 finite non-bool numbers for pose6, got {pose6!r}')
    arr = np.asarray(pose6, dtype=np.float64)
    pos_scale = 0.001 if pos_unit == 'mm' else 1.0
    rot_scale = math.pi / 180.0 if rot_unit == 'deg' else 1.0
    t_m = arr[:3] * pos_scale
    R = euler_xyz_to_rotmat(
        float(arr[3] * rot_scale),
        float(arr[4] * rot_scale),
        float(arr[5] * rot_scale),
        euler_convention,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t_m
    return T


def matrix_to_pose6(
    T: np.ndarray,
    *,
    pos_unit: str,
    rot_unit: str,
    euler_convention: str,
) -> list[float]:
    """将 4x4 齐次变换矩阵（米）编码为显式单位与欧拉角约定的 6 维位姿 [x, y, z, rx, ry, rz]。"""
    if pos_unit not in VALID_POS_UNITS:
        raise ValueError(f'Unsupported pos_unit={pos_unit!r}')
    if rot_unit not in VALID_ROT_UNITS:
        raise ValueError(f'Unsupported rot_unit={rot_unit!r}')
    if euler_convention not in VALID_EULER_CONVENTIONS:
        raise ValueError(f'Unsupported euler_convention={euler_convention!r}')
    mat = np.asarray(T, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError('Invalid 4x4 homogeneous transform')
    pos_scale = 1000.0 if pos_unit == 'mm' else 1.0
    rot_scale = 180.0 / math.pi if rot_unit == 'deg' else 1.0
    rot = Rotation.from_matrix(mat[:3, :3])
    if euler_convention in ('extrinsic_xyz', 'intrinsic_zyx'):
        # SciPy lowercase 'xyz' returns extrinsic X-Y-Z angles [rx, ry, rz] such that R = Rz(rz) Ry(ry) Rx(rx)
        angles_rad = rot.as_euler('xyz', degrees=False)
    else:
        # SciPy uppercase 'XYZ' returns intrinsic X-Y-Z angles [rx, ry, rz] such that R = Rx(rx) Ry(ry) Rz(rz)
        angles_rad = rot.as_euler('XYZ', degrees=False)
    pos = mat[:3, 3] * pos_scale
    ang = angles_rad * rot_scale
    return [float(pos[0]), float(pos[1]), float(pos[2]), float(ang[0]), float(ang[1]), float(ang[2])]


def pose_matrix_error(T_model: np.ndarray, T_ctrl: np.ndarray) -> dict[str, Any]:
    """计算两个 4x4 位姿矩阵的平移差（mm）与 SO(3) 测地旋转差（deg）。"""
    dp_mm = (np.asarray(T_ctrl[:3, 3], dtype=np.float64) - np.asarray(T_model[:3, 3], dtype=np.float64)) * 1000.0
    pos_err_mm = float(np.linalg.norm(dp_mm))
    R_rel = np.asarray(T_model[:3, :3], dtype=np.float64).T @ np.asarray(T_ctrl[:3, :3], dtype=np.float64)
    rot_err_deg = math.degrees(float(Rotation.from_matrix(R_rel).magnitude()))
    return {
        'translation_diff_mm': [round(float(x), 4) for x in dp_mm],
        'pos_err_mm': round(pos_err_mm, 4),
        'rot_err_deg': round(rot_err_deg, 5),
    }


def _check_enum_field(
    errors: list[dict[str, str]],
    field: str,
    val: Any,
    valid: tuple[str, ...],
    label_zh: str,
) -> None:
    if val is None:
        errors.append({
            'field': field,
            'kind': 'missing',
            'reason_zh': f'缺少显式声明：{label_zh}（允许值 {valid}）。',
        })
    elif not isinstance(val, str):
        errors.append({
            'field': field,
            'kind': 'invalid_type',
            'reason_zh': f'{label_zh} 必须为字符串 {valid}，当前类型为 {type(val).__name__} ({val!r})。',
        })
    elif val not in valid:
        errors.append({
            'field': field,
            'kind': 'invalid_value',
            'reason_zh': f'{label_zh} 取值非法：当前={val!r}，允许值={valid}。',
        })


def validate_arm_comparison_config(cfg: ArmPoseComparisonConfig | None) -> list[dict[str, str]]:
    """严格校验显式坐标约定配置（布尔类型、有限数值、正有限容差、单位与互斥字段）；空列表表示合法且完整。"""
    errors: list[dict[str, str]] = []
    if cfg is None:
        return [{
            'field': 'ArmPoseComparisonConfig',
            'kind': 'missing',
            'reason_zh': '未提供显式坐标约定配置；禁止按残差最小自动选择基座、末端、欧拉角顺序或 TCP 偏移解释。',
        }]
    if not isinstance(cfg, ArmPoseComparisonConfig):
        return [{
            'field': 'ArmPoseComparisonConfig',
            'kind': 'invalid_type',
            'reason_zh': f'配置对象类型必须为 ArmPoseComparisonConfig，当前={type(cfg).__name__}。',
        }]

    for fname, label in (
        ('urdf_root_link', 'URDF 基座连杆名（如 xarm_link_base）'),
        ('urdf_end_link', 'URDF 末端连杆名（如 xarm_xarm_gripper_base_link / xarm_link_eef / xarm_link_tcp）'),
    ):
        val = getattr(cfg, fname)
        if val is None:
            errors.append({'field': fname, 'kind': 'missing', 'reason_zh': f'缺少显式声明：{label}。'})
        elif not isinstance(val, str):
            errors.append({'field': fname, 'kind': 'invalid_type', 'reason_zh': f'{fname} 必须为非空字符串，当前={type(val).__name__} ({val!r})。'})
        elif not val.strip():
            errors.append({'field': fname, 'kind': 'invalid_value', 'reason_zh': f'{fname} 不能为空白字符串。'})

    if cfg.urdf_path is not None:
        if not isinstance(cfg.urdf_path, (str, Path)):
            errors.append({'field': 'urdf_path', 'kind': 'invalid_type', 'reason_zh': f'urdf_path 必须为字符串或路径，当前={type(cfg.urdf_path).__name__}。'})
        elif not str(cfg.urdf_path).strip():
            errors.append({'field': 'urdf_path', 'kind': 'invalid_value', 'reason_zh': 'urdf_path 不能为空白路径。'})

    _check_enum_field(errors, 'controller_pose_pos_unit', cfg.controller_pose_pos_unit, VALID_POS_UNITS, '控制器位姿平移单位')
    _check_enum_field(errors, 'controller_pose_rot_unit', cfg.controller_pose_rot_unit, VALID_ROT_UNITS, '控制器位姿角度单位')
    _check_enum_field(errors, 'controller_euler_convention', cfg.controller_euler_convention, VALID_EULER_CONVENTIONS, '控制器欧拉角约定')

    for tol_field, tol_label in (
        ('consistency_pos_tol_mm', '平移一致性容差 (mm)'),
        ('consistency_rot_tol_deg', '旋转一致性容差 (deg)'),
    ):
        tval = getattr(cfg, tol_field)
        if not _is_strict_finite_number(tval) or float(tval) <= 0.0:
            errors.append({
                'field': tol_field,
                'kind': 'invalid_value' if isinstance(tval, (int, float)) and not isinstance(tval, bool) else 'invalid_type',
                'reason_zh': f'{tol_label} 必须为正有限数值（禁止 bool/字符串/NaN/Inf/非正数），当前={tval!r}。',
            })

    _check_enum_field(errors, 'tcp_offset_mode', cfg.tcp_offset_mode, VALID_TCP_OFFSET_MODES, 'TCP 偏移应用模式')
    if cfg.tcp_offset_mode == 'none_already_at_target_frame':
        for ex_field in ('explicit_tcp_offset', 'tcp_offset_pos_unit', 'tcp_offset_rot_unit', 'tcp_offset_euler_convention'):
            if getattr(cfg, ex_field) is not None:
                errors.append({
                    'field': ex_field,
                    'kind': 'mutually_exclusive',
                    'reason_zh': f'tcp_offset_mode="none_already_at_target_frame" 与 {ex_field}={getattr(cfg, ex_field)!r} 互斥，禁止同时声明无需偏移又提供偏移参数。',
                })
    elif cfg.tcp_offset_mode == 'apply_feedback_tcp_offset_on_flange':
        if cfg.explicit_tcp_offset is not None:
            errors.append({
                'field': 'explicit_tcp_offset',
                'kind': 'mutually_exclusive',
                'reason_zh': 'tcp_offset_mode="apply_feedback_tcp_offset_on_flange" 与 explicit_tcp_offset 互斥，禁止同时指定固定偏移量。',
            })
        _check_enum_field(errors, 'tcp_offset_pos_unit', cfg.tcp_offset_pos_unit, VALID_POS_UNITS, 'TCP 偏移平移单位')
        _check_enum_field(errors, 'tcp_offset_rot_unit', cfg.tcp_offset_rot_unit, VALID_ROT_UNITS, 'TCP 偏移角度单位')
        _check_enum_field(errors, 'tcp_offset_euler_convention', cfg.tcp_offset_euler_convention, VALID_EULER_CONVENTIONS, 'TCP 偏移欧拉角约定')
    elif cfg.tcp_offset_mode == 'explicit_fixed_offset':
        _check_enum_field(errors, 'tcp_offset_pos_unit', cfg.tcp_offset_pos_unit, VALID_POS_UNITS, 'TCP 偏移平移单位')
        _check_enum_field(errors, 'tcp_offset_rot_unit', cfg.tcp_offset_rot_unit, VALID_ROT_UNITS, 'TCP 偏移角度单位')
        _check_enum_field(errors, 'tcp_offset_euler_convention', cfg.tcp_offset_euler_convention, VALID_EULER_CONVENTIONS, 'TCP 偏移欧拉角约定')
        if cfg.explicit_tcp_offset is None:
            errors.append({'field': 'explicit_tcp_offset', 'kind': 'missing', 'reason_zh': 'explicit_fixed_offset 模式必须提供 6 维有限偏移向量。'})
        elif not _is_valid_pose6(cfg.explicit_tcp_offset):
            errors.append({'field': 'explicit_tcp_offset', 'kind': 'invalid_value', 'reason_zh': f'explicit_tcp_offset 必须为 6 维有限非布尔数值向量，当前={cfg.explicit_tcp_offset!r}。'})

    if cfg.base_frames_identical is None:
        errors.append({
            'field': 'base_frames_identical',
            'kind': 'missing',
            'reason_zh': '必须显式声明控制器基座系与 URDF 根连杆系是否重合（严格布尔值 True，或 False 并提供显式 base_mount_offset）。',
        })
    elif type(cfg.base_frames_identical) is not bool:
        errors.append({
            'field': 'base_frames_identical',
            'kind': 'invalid_type',
            'reason_zh': (
                f'base_frames_identical 必须为严格布尔值 True/False（JSON 中须写 true/false，禁止字符串 "false" 或数字），'
                f'当前类型为 {type(cfg.base_frames_identical).__name__} ({cfg.base_frames_identical!r})。'
            ),
        })
    elif cfg.base_frames_identical is True:
        for ex_field in ('base_mount_offset', 'base_mount_pos_unit', 'base_mount_rot_unit', 'base_mount_euler_convention'):
            if getattr(cfg, ex_field) is not None:
                errors.append({
                    'field': ex_field,
                    'kind': 'mutually_exclusive',
                    'reason_zh': f'base_frames_identical=True 与 {ex_field}={getattr(cfg, ex_field)!r} 互斥，禁止同时声明基座重合又填写基座安装偏移。',
                })
    else:  # cfg.base_frames_identical is False
        if cfg.base_mount_offset is None:
            errors.append({'field': 'base_mount_offset', 'kind': 'missing', 'reason_zh': 'base_frames_identical=False 时必须显式提供 6 维基座安装变换。'})
        elif not _is_valid_pose6(cfg.base_mount_offset):
            errors.append({'field': 'base_mount_offset', 'kind': 'invalid_value', 'reason_zh': f'base_mount_offset 必须为 6 维有限非布尔数值向量，当前={cfg.base_mount_offset!r}。'})
        _check_enum_field(errors, 'base_mount_pos_unit', cfg.base_mount_pos_unit, VALID_POS_UNITS, '基座安装变换平移单位')
        _check_enum_field(errors, 'base_mount_rot_unit', cfg.base_mount_rot_unit, VALID_ROT_UNITS, '基座安装变换角度单位')
        _check_enum_field(errors, 'base_mount_euler_convention', cfg.base_mount_euler_convention, VALID_EULER_CONVENTIONS, '基座安装变换欧拉角约定')

    return errors


def _config_error_status(errors: list[dict[str, str]]) -> str:
    if any(e.get('kind') != 'missing' for e in errors):
        return 'invalid_convention_specification'
    return 'incomplete_convention_specification'


def _evidence_boundary_dict() -> dict[str, Any]:
    return {
        'evidence_scope': 'controller_vs_urdf_kinematic_consistency_only',
        'controller_vs_model_consistency_checked': True,
        'external_spatial_accuracy_verified': False,
        'auto_convention_search_performed': False,
        'disclaimer_zh': (
            '控制器正运动学与 URDF 模型共享关节编码器与名义连杆几何，二者一致仅能验证坐标约定、单位、'
            '欧拉角顺序与 TCP 偏移声明自洽；不能据此证明外部三维空间精度、基座安装误差或手眼标定正确。'
            '外部空间精度须通过固定外部标定板跨视角量测单独验证。'
        ),
    }


def evaluate_arm_pose_pair(
    q_rad: Sequence[float],
    controller_pose6: Sequence[float],
    feedback_tcp_offset6: Sequence[float],
    config: ArmPoseComparisonConfig | None,
    *,
    chain: UrdfArmChain | None = None,
) -> dict[str, Any]:
    """对单组 (q_rad, controller_pose6, feedback_tcp_offset6) 在显式坐标约定下核对 FK 与控制器位姿差。"""
    errors = validate_arm_comparison_config(config)
    if errors:
        return {
            'status': _config_error_status(errors),
            'within_consistency_tolerance': False,
            'validation_errors': errors,
            'missing_definitions': [e for e in errors if e.get('kind') == 'missing'],
            'evidence_boundary': {
                **_evidence_boundary_dict(),
                'controller_vs_model_consistency_checked': False,
            },
        }

    assert config is not None
    urdf_file = Path(config.urdf_path) if config.urdf_path else Path(KINEMATICS_URDF)
    try:
        arm_chain = chain or UrdfArmChain(
            urdf_file,
            root_link=str(config.urdf_root_link),
            end_link=str(config.urdf_end_link),
        )
    except (ValueError, OSError) as exc:
        return {
            'status': 'invalid_urdf_link_chain',
            'within_consistency_tolerance': False,
            'error': str(exc),
            'evidence_boundary': {
                **_evidence_boundary_dict(),
                'controller_vs_model_consistency_checked': False,
            },
        }

    if not _is_valid_pose6(q_rad):
        raise ValueError(f'Invalid 6-DoF joint vector q_rad={q_rad!r}')
    q_arr = np.asarray(q_rad, dtype=np.float64)

    p_fk, r_fk, _ = arm_chain.fk_jacobian(q_arr)
    T_urdf = np.eye(4, dtype=np.float64)
    T_urdf[:3, :3] = r_fk.as_matrix()
    T_urdf[:3, 3] = p_fk

    if config.base_frames_identical is True:
        T_base = np.eye(4, dtype=np.float64)
    else:
        assert config.base_frames_identical is False and config.base_mount_offset is not None
        T_base = pose6_to_matrix(
            config.base_mount_offset,
            pos_unit=str(config.base_mount_pos_unit),
            rot_unit=str(config.base_mount_rot_unit),
            euler_convention=str(config.base_mount_euler_convention),
        )

    if config.tcp_offset_mode == 'none_already_at_target_frame':
        T_tcp = np.eye(4, dtype=np.float64)
    elif config.tcp_offset_mode == 'apply_feedback_tcp_offset_on_flange':
        T_tcp = pose6_to_matrix(
            feedback_tcp_offset6,
            pos_unit=str(config.tcp_offset_pos_unit),
            rot_unit=str(config.tcp_offset_rot_unit),
            euler_convention=str(config.tcp_offset_euler_convention),
        )
    else:
        assert config.explicit_tcp_offset is not None
        T_tcp = pose6_to_matrix(
            config.explicit_tcp_offset,
            pos_unit=str(config.tcp_offset_pos_unit),
            rot_unit=str(config.tcp_offset_rot_unit),
            euler_convention=str(config.tcp_offset_euler_convention),
        )

    T_model = T_base @ T_urdf @ T_tcp
    T_ctrl = pose6_to_matrix(
        controller_pose6,
        pos_unit=str(config.controller_pose_pos_unit),
        rot_unit=str(config.controller_pose_rot_unit),
        euler_convention=str(config.controller_euler_convention),
    )
    err = pose_matrix_error(T_model, T_ctrl)

    # Diagnostic warning flag only (never silently alters the explicit transform!)
    tcp_norm_mm = float(np.linalg.norm(T_tcp[:3, 3]) * 1000.0)
    warnings_zh: list[str] = []
    if config.urdf_end_link == 'xarm_link_tcp' and config.tcp_offset_mode != 'none_already_at_target_frame' and tcp_norm_mm > 1e-3:
        warnings_zh.append(
            f'注意：urdf_end_link="xarm_link_tcp" 已内置 +172 mm 仿真 TCP 偏移，同时又叠加了 {tcp_norm_mm:.2f} mm 偏移，存在 TCP 偏移重复应用风险。'
        )

    within = bool(
        err['pos_err_mm'] <= float(config.consistency_pos_tol_mm)
        and err['rot_err_deg'] <= float(config.consistency_rot_tol_deg)
    )
    return {
        'status': 'consistent' if within else 'inconsistent_exceeds_tolerance',
        'within_consistency_tolerance': within,
        'consistency_tolerances': {
            'pos_tol_mm': float(config.consistency_pos_tol_mm),
            'rot_tol_deg': float(config.consistency_rot_tol_deg),
        },
        'pos_err_mm': err['pos_err_mm'],
        'rot_err_deg': err['rot_err_deg'],
        'translation_diff_mm': err['translation_diff_mm'],
        'model_pose_in_controller_units': [
            round(v, 5)
            for v in matrix_to_pose6(
                T_model,
                pos_unit=str(config.controller_pose_pos_unit),
                rot_unit=str(config.controller_pose_rot_unit),
                euler_convention=str(config.controller_euler_convention),
            )
        ],
        'controller_pose_input': [round(float(v), 5) for v in controller_pose6],
        'urdf_fk_pos_m': [round(float(v), 6) for v in p_fk],
        'applied_tcp_offset_norm_mm': round(tcp_norm_mm, 4),
        'warnings_zh': warnings_zh,
        'evidence_boundary': _evidence_boundary_dict(),
    }


def evaluate_arm_feedback_on_frames(
    audit: StrictCaptureAuditResult,
    frames: Sequence[tuple[RGBDFrame, dict[str, Any] | None]],
    *,
    config: ArmPoseComparisonConfig | None,
) -> dict[str, Any]:
    """在已通过任务 A 严格验收的带臂反馈序列上核对 URDF FK 与控制器位姿一致性。"""
    require_audit_accepted(audit, capability='stationary_arm_feedback_fk_check')
    if not frames:
        raise ValueError('No audited frames provided for arm feedback check')

    errors = validate_arm_comparison_config(config)
    if errors:
        return {
            'capture_dir': audit.capture_dir,
            'data_origin': audit.data_origin,
            'record_format': audit.record_format,
            'frame_count': len(frames),
            'status': _config_error_status(errors),
            'all_frames_within_consistency_tolerance': False,
            'validation_errors': errors,
            'missing_definitions': [e for e in errors if e.get('kind') == 'missing'],
            'comparisons': [],
            'carnav_and_urdf_reference': CARNAV_AND_URDF_CONTRACT_REFERENCE,
            'evidence_boundary': {
                **_evidence_boundary_dict(),
                'controller_vs_model_consistency_checked': False,
            },
        }

    assert config is not None
    urdf_file = Path(config.urdf_path) if config.urdf_path else Path(KINEMATICS_URDF)
    try:
        arm_chain = UrdfArmChain(
            urdf_file,
            root_link=str(config.urdf_root_link),
            end_link=str(config.urdf_end_link),
        )
    except (ValueError, OSError) as exc:
        return {
            'capture_dir': audit.capture_dir,
            'data_origin': audit.data_origin,
            'record_format': audit.record_format,
            'frame_count': len(frames),
            'status': 'invalid_urdf_link_chain',
            'all_frames_within_consistency_tolerance': False,
            'error': str(exc),
            'comparisons': [],
            'carnav_and_urdf_reference': CARNAV_AND_URDF_CONTRACT_REFERENCE,
            'evidence_boundary': {
                **_evidence_boundary_dict(),
                'controller_vs_model_consistency_checked': False,
            },
        }

    per_frame: list[dict[str, Any]] = []
    joints_all: list[np.ndarray] = []
    poses_all: list[np.ndarray] = []
    tcp_offsets_all: list[list[float]] = []

    for idx, (frame, extra) in enumerate(frames):
        assert extra is not None and extra.get('arm') is not None
        fb = extra['arm']['feedback']
        q = fb['joints']
        pose6 = fb['pose_mm_rad']
        tcp6 = fb['tcp_offset_mm_rad']
        res = evaluate_arm_pose_pair(q, pose6, tcp6, config, chain=arm_chain)
        recomp_age_ms = (frame.received_monotonic_ns * 1e-9 - float(fb['received'])) * 1000.0
        per_frame.append({
            'frame_index': idx,
            'status': res['status'],
            'recomputed_feedback_age_ms': round(recomp_age_ms, 4),
            'pos_err_mm': res['pos_err_mm'],
            'rot_err_deg': res['rot_err_deg'],
            'translation_diff_mm': res['translation_diff_mm'],
            'within_consistency_tolerance': res['within_consistency_tolerance'],
            'warnings_zh': res['warnings_zh'],
        })
        joints_all.append(np.asarray(q, dtype=np.float64))
        poses_all.append(np.asarray(pose6, dtype=np.float64))
        tcp_offsets_all.append([float(x) for x in tcp6])

    pos_errs = [r['pos_err_mm'] for r in per_frame]
    rot_errs = [r['rot_err_deg'] for r in per_frame]
    j_arr = np.stack(joints_all, axis=0)
    p_arr = np.stack(poses_all, axis=0)
    tcp_constant = all(
        np.allclose(tcp_offsets_all[0], t, rtol=0.0, atol=1e-6)
        for t in tcp_offsets_all[1:]
    )
    all_within = all(r['within_consistency_tolerance'] for r in per_frame)
    status = 'consistent' if all_within else 'inconsistent_exceeds_tolerance'

    return {
        'capture_dir': audit.capture_dir,
        'data_origin': audit.data_origin,
        'record_format': audit.record_format,
        'frame_count': len(frames),
        'status': status,
        'declared_config': asdict(config),
        'consistency_tolerances': {
            'pos_tol_mm': float(config.consistency_pos_tol_mm),
            'rot_tol_deg': float(config.consistency_rot_tol_deg),
        },
        'all_frames_within_consistency_tolerance': all_within,
        'summary': {
            'pos_err_mm_min': round(min(pos_errs), 4),
            'pos_err_mm_median': round(float(np.median(pos_errs)), 4),
            'pos_err_mm_max': round(max(pos_errs), 4),
            'rot_err_deg_min': round(min(rot_errs), 5),
            'rot_err_deg_median': round(float(np.median(rot_errs)), 5),
            'rot_err_deg_max': round(max(rot_errs), 5),
            'joint_spread_rad_per_axis': [round(float(x), 6) for x in (j_arr.max(axis=0) - j_arr.min(axis=0))],
            'controller_pose_spread_per_axis': [round(float(x), 6) for x in (p_arr.max(axis=0) - p_arr.min(axis=0))],
            'controller_tcp_offset_first': tcp_offsets_all[0],
            'controller_tcp_offset_constant': tcp_constant,
        },
        'comparisons': per_frame,
        'carnav_and_urdf_reference': CARNAV_AND_URDF_CONTRACT_REFERENCE,
        'evidence_boundary': _evidence_boundary_dict(),
    }


def run_arm_feedback_check(
    capture_dir: str | Path,
    *,
    config: ArmPoseComparisonConfig | None,
    data_origin: str,
    audit_config: StrictAuditConfig = StrictAuditConfig(),
) -> tuple[StrictCaptureAuditResult, dict[str, Any]]:
    """端到端入口：先执行任务 A 严格验收，再执行任务 C 机械臂坐标核对。"""
    audit, frames = load_audited_capture_frames(
        capture_dir, data_origin=data_origin, config=audit_config
    )
    require_audit_accepted(audit, capability='stationary_arm_feedback_fk_check')
    arm_report = evaluate_arm_feedback_on_frames(audit, frames, config=config)
    return audit, arm_report


__all__ = [
    'VALID_POS_UNITS',
    'VALID_ROT_UNITS',
    'VALID_EULER_CONVENTIONS',
    'VALID_TCP_OFFSET_MODES',
    'CARNAV_AND_URDF_CONTRACT_REFERENCE',
    'ArmPoseComparisonConfig',
    'euler_xyz_to_rotmat',
    'pose6_to_matrix',
    'matrix_to_pose6',
    'pose_matrix_error',
    'validate_arm_comparison_config',
    'evaluate_arm_pose_pair',
    'evaluate_arm_feedback_on_frames',
    'run_arm_feedback_check',
]
