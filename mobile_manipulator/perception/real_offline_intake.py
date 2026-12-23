"""面向首次现场采集后的服务器端一键离线验收入口（exp12_real_offline 串联 A + B + C）。

用法示例（在仓库根目录）：
  python3 -B -m mobile_manipulator.perception.real_offline_intake <capture_dir> \
    --data-origin field_new_capture \
    --metrology-config <metrology.json> \
    --arm-config <arm_convention.json> \
    --out-dir <out_dir>

强约束：
1. 必须先通过任务 A（`real_capture_audit.py`）严格验收；验收未通过时立即阻断任务 B 与 C，
   返回非零退出码 2，禁止输出异常后仍继续量测。
2. 零 ROS / 零 Isaac / 零 Torch / 零外部设备访问；不依赖兄弟目录 `../curobo_mapping_demo`。
3. 输出简短中文摘要（终端 + `summary_zh.txt`）、机器可读结果（`intake_report.json`）及必要图像。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.kinematics.arm_feedback_check import (
    CARNAV_AND_URDF_CONTRACT_REFERENCE,
    ArmPoseComparisonConfig,
    evaluate_arm_feedback_on_frames,
)
from mobile_manipulator.perception.camera_metrology import (
    LengthReferenceSpec,
    MetrologyQualityConfig,
    PlanarRoiSpec,
    evaluate_camera_metrology_on_frames,
    validate_metrology_specs,
)
from mobile_manipulator.perception.real_capture_audit import (
    VALID_DATA_ORIGINS,
    StrictAuditConfig,
    load_audited_capture_frames,
)
from mobile_manipulator.perception.rgbd import backproject

FIELD_FIRST_CAPTURE_CHECKLIST_ZH: list[str] = [
    '参照尺寸：实测标定物/规则盒体的长宽高（游标卡尺或钢尺，单位 mm）及已知平面参照边长（建议 >= 150 mm）与相机到平面实测距离。',
    '相机记录：确认 D435 序列号、固件版本、CarNav 实际 Git 提交号、对齐深度单位 16UC1 毫米、双路 CameraInfo 无畸变 D=0 且与实际分辨率一致。',
    '机械臂坐标约定：现场核对并记录 xArm6 具体型号/固件、控制器 world_offset（CarNav 状态未上报，需在示教器/Studio 确认是否为 0）、控制器当前 TCP 偏移与负载、基座相对车体 base_footprint 的实测安装偏移、控制器欧拉角顺序及参考末端（法兰 vs 控制器 TCP vs 仿真 xarm_link_tcp）。',
    '反馈字段核对：确认只有单一真实 /arm/teleop/status 来源（mock=false、arm_allow_motion:=false）、每组采集停稳后再启动 real_io.capture 且保留完整目录含 complete.json。',
    '跨视角外参复核准备：若后续要做世界系融合，需在 3–5 个不同姿态下对同一固定标定板停稳采图，按统一末端定义校验手眼外参 T_end_optical。',
]


def parse_inline_roi(expr: str) -> PlanarRoiSpec:
    """解析命令行内联矩形 ROI 表达式：'name:u0,v0,u1,v1'。"""
    if ':' not in expr:
        raise ValueError(f'Inline --roi must have form name:u0,v0,u1,v1, got {expr!r}')
    name, coords_raw = expr.split(':', 1)
    if not name.strip():
        raise ValueError(f'Inline --roi requires a non-empty ROI name, got {expr!r}')
    parts = [int(x.strip()) for x in coords_raw.split(',')]
    if len(parts) != 4:
        raise ValueError(f'Inline --roi must provide 4 ints u0,v0,u1,v1, got {expr!r}')
    return PlanarRoiSpec(name=name.strip(), kind='rect', rect_uv=(parts[0], parts[1], parts[2], parts[3]))


def _strict_optional_pos_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f'{name} must be a positive finite number or null, got {type(val).__name__} ({val!r})')
    fval = float(val)
    if not np.isfinite(fval) or fval <= 0.0:
        raise ValueError(f'{name} must be a positive finite number, got {val!r}')
    return fval


def _strict_nonneg_int(val: Any, name: str) -> int:
    if type(val) is not int or val < 0:
        raise ValueError(f'{name} must be a non-negative integer, got {val!r}')
    return val


def load_metrology_config(path: str | Path) -> tuple[list[PlanarRoiSpec], list[LengthReferenceSpec]]:
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'Metrology config {path} must be a JSON object')
    allowed_top = {'rois', 'length_references', 'note_zh', 'description', 'schema'}
    unknown_top = sorted(set(raw.keys()) - allowed_top)
    if unknown_top:
        raise ValueError(f'Unknown top-level keys in metrology config {path}: {unknown_top}')
    raw_rois = raw.get('rois', [])
    if not isinstance(raw_rois, list):
        raise ValueError(f'Metrology config {path} field "rois" must be a list, got {type(raw_rois).__name__}')
    raw_lengths = raw.get('length_references', [])
    if not isinstance(raw_lengths, list):
        raise ValueError(
            f'Metrology config {path} field "length_references" must be a list, got {type(raw_lengths).__name__}'
        )
    rois: list[PlanarRoiSpec] = []
    for item in raw_rois:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item['name'].strip():
            raise ValueError(f'Invalid ROI entry in {path}: {item!r}')
        kind = str(item.get('kind', 'rect'))
        rect = None
        if item.get('rect_uv') is not None:
            if not isinstance(item['rect_uv'], list) or len(item['rect_uv']) != 4:
                raise ValueError(f'roi[{item["name"]}].rect_uv must be a list of 4 integers')
            rect = tuple(_strict_nonneg_int(x, 'rect_uv') for x in item['rect_uv'])
        poly = None
        if item.get('polygon_uv') is not None:
            if not isinstance(item['polygon_uv'], list) or len(item['polygon_uv']) < 3:
                raise ValueError(f'roi[{item["name"]}].polygon_uv must be a list of >= 3 [u,v] pairs')
            poly_pts: list[tuple[float, float]] = []
            for p in item['polygon_uv']:
                if (not isinstance(p, list) or len(p) != 2
                        or any(isinstance(c, bool) or not isinstance(c, (int, float)) or not np.isfinite(float(c)) for c in p)):
                    raise ValueError(f'roi[{item["name"]}].polygon_uv contains invalid vertex: {p!r}')
                poly_pts.append((float(p[0]), float(p[1])))
            poly = tuple(poly_pts)
        known_d = _strict_optional_pos_float(
            item.get('known_origin_to_plane_distance_m'),
            f'roi[{item["name"]}].known_origin_to_plane_distance_m',
        )
        rois.append(PlanarRoiSpec(
            name=item['name'].strip(),
            kind=kind,
            rect_uv=rect,
            polygon_uv=poly,
            known_origin_to_plane_distance_m=known_d,
            note_zh=str(item.get('note_zh', '')),
        ))
    lengths: list[LengthReferenceSpec] = []
    for item in raw_lengths:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item['name'].strip():
            raise ValueError(f'Invalid length_reference entry in {path}: {item!r}')
        if 'p1_uv' not in item or 'p2_uv' not in item:
            raise ValueError(f'length_references[{item["name"]}] requires p1_uv and p2_uv')
        known_l = _strict_optional_pos_float(
            item.get('known_length_m'),
            f'length_references[{item["name"]}].known_length_m',
        )
        p1_raw = item['p1_uv']
        p2_raw = item['p2_uv']
        if not isinstance(p1_raw, list) or len(p1_raw) != 2 or not isinstance(p2_raw, list) or len(p2_raw) != 2:
            raise ValueError(f'length_references[{item["name"]}] p1_uv/p2_uv must be 2-element integer lists')
        roi_ref_raw = item.get('roi_name')
        if roi_ref_raw is not None and not isinstance(roi_ref_raw, str):
            raise ValueError(f'length_references[{item["name"]}].roi_name must be a string or null, got {roi_ref_raw!r}')
        lengths.append(LengthReferenceSpec(
            name=item['name'].strip(),
            p1_uv=(_strict_nonneg_int(p1_raw[0], 'p1_uv[0]'), _strict_nonneg_int(p1_raw[1], 'p1_uv[1]')),
            p2_uv=(_strict_nonneg_int(p2_raw[0], 'p2_uv[0]'), _strict_nonneg_int(p2_raw[1], 'p2_uv[1]')),
            roi_name=(roi_ref_raw.strip() if roi_ref_raw is not None else None),
            patch_radius_px=_strict_nonneg_int(item.get('patch_radius_px', 2), 'patch_radius_px'),
            known_length_m=known_l,
            note_zh=str(item.get('note_zh', '')),
        ))
    return rois, lengths


def load_arm_config(path: str | Path) -> ArmPoseComparisonConfig:
    """加载机械臂显式坐标约定 JSON，严格保留原始类型（不做字符串/布尔静默强转）。"""
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'Arm config {path} must be a JSON object, got {type(raw).__name__}')
    allowed = set(ArmPoseComparisonConfig.__dataclass_fields__.keys())
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ValueError(f'Unknown keys in arm config {path}: {unknown}')
    kwargs = dict(raw)
    for tup_key in ('explicit_tcp_offset', 'base_mount_offset'):
        val = kwargs.get(tup_key)
        if isinstance(val, list):
            # Convert container list -> tuple WITHOUT coercing element types so bool/str/NaN are caught strictly!
            kwargs[tup_key] = tuple(val)
    return ArmPoseComparisonConfig(**kwargs)


def _stage_label_zh(stage: str, status: str) -> str:
    mapping = {
        'passed': '通过',
        'failed': '拒绝/异常',
        'blocked_by_audit': '已阻断(A未通过)',
        'not_requested': '未请求',
        'valid': '有效',
        'invalid_or_ambiguous': '不可用/存在退化或歧义',
        'invalid_metrology_request': '量测请求非法(已拒收)',
        'consistent': '一致(满足容差)',
        'inconsistent_exceeds_tolerance': '不一致/超容差',
        'incomplete_convention_specification': '配置缺项(未自动猜测)',
        'invalid_convention_specification': '配置非法(已拒收)',
        'invalid_urdf_link_chain': 'URDF连杆链非法',
        'requested_but_no_arm_feedback': '已请求但目录无机械臂反馈',
    }
    return mapping.get(status, status)


def format_chinese_summary(report: dict[str, Any]) -> str:
    audit = report['audit']
    ov = report['overall_verdict']
    sv = report['stage_verdicts']
    lines: list[str] = []
    lines.append('=== 实机离线验收摘要 (exp12_real_offline) ===')
    lines.append(f"目录        : {audit['capture_dir']}")
    lines.append(
        f"数据来源    : {audit['data_origin']} (调用方声明) | 落盘格式: {audit['record_format']} | "
        f"complete.json={audit['complete_json_verified']} | 帧数: {audit['frame_count']} (带臂: {audit['arm_frames']})"
    )
    lines.append(f"总体验收结论: {ov['summary_zh']} [status={ov['status']}, exit={ov['recommended_exit_code']}]")
    lines.append(
        f"分项状态    : 数据格式={_stage_label_zh('data_format_audit', sv['data_format_audit'])} | "
        f"相机量测={_stage_label_zh('camera_metrology', sv['camera_metrology'])} | "
        f"机械臂核对={_stage_label_zh('arm_kinematics', sv['arm_kinematics'])}"
    )
    if ov.get('untested_or_unmeasured'):
        lines.append(f"未测/未请求 : {', '.join(ov['untested_or_unmeasured'])}")
    if audit['optical_frame']:
        lines.append(f"光学系/标定 : {audit['optical_frame']} | {audit['calibration_id']} | 分辨率: {audit['image_hw']}")
    ts = audit.get('timing_summary') or {}
    if ts.get('max_rgb_depth_delta_ms') is not None:
        lines.append(
            f"时间自洽    : max_sync={ts['max_rgb_depth_delta_ms']:.3f} ms"
            + (
                f" | max_recomputed_arm_age={ts['max_recomputed_feedback_age_ms']:.3f} ms"
                f" (声明偏差≤{ts['max_declared_vs_recomputed_age_diff_ms']:.4f} ms)"
                if ts.get('max_recomputed_feedback_age_ms') is not None else ''
            )
        )
    sc = audit.get('static_consistency') or {}
    if sc.get('applicable'):
        lines.append(
            f"跨帧静止检查: max_joint_spread={sc['max_joint_spread_rad']:.5f} rad | "
            f"max_pos_disp={sc['controller_pos_max_pairwise_disp_mm']:.3f} mm | "
            f"tcp_constant={sc['tcp_offset_constant']} | "
            f"细粒度阈值={sc['fine_static_jitter_verdict']}"
        )

    if not audit['accepted']:
        lines.append('异常明细    :')
        for iss in audit['issues']:
            lines.append(
                f"  - [帧={iss['frame_index']} {iss['frame_file']} | {iss['field']}] {iss['code']}: "
                f"期望={iss['expected']}，实际={iss['actual']} ({iss['message_zh']})"
            )
        lines.append('后续能力    : 已全部阻断（禁止在数据格式验收失败时继续相机量测或机械臂核对）。')
        return '\n'.join(lines)

    lines.append(f"已放行能力  : {', '.join(audit['allowed_capabilities'])}")
    lines.append(f"已阻断能力  : {', '.join(audit['blocked_capabilities'].keys())}")

    met = report.get('camera_metrology') or {}
    if 'rois' in met:
        lines.append(f"相机量测    : status={met.get('status')} (全部可靠={met.get('all_measurements_reliable')})")
        for rname, rinfo in (met.get('rois') or {}).items():
            if rinfo.get('status') != 'ok':
                reasons = ', '.join(rinfo.get('rejection_reasons') or [])
                lines.append(f"  - ROI[{rname}]: 拒绝({rinfo.get('status')}) 原因=[{reasons}] | {rinfo.get('action_hint_zh', '')}")
                continue
            z_blk = rinfo['optical_axis_z_m']
            p_raw = rinfo['point_to_plane']['raw_plane']
            p_rob = rinfo['point_to_plane']['robust_inlier_diagnostic']
            tmp = rinfo['temporal_repeatability']
            lines.append(
                f"  - ROI[{rname}]: 有效={rinfo['inspected_valid_fraction']*100:.1f}% 空洞={rinfo['inspected_hole_fraction']*100:.1f}% | "
                f"光轴Z p50={z_blk['p50']:.4f}m (跨度 {z_blk['span_mm']:.1f}mm) | "
                f"平面倾角={p_raw['tilt_from_optical_z_deg']:.1f}° 垂距={p_raw['origin_to_plane_perp_distance_m']:.4f}m "
                f"RMSE={p_raw['rmse_mm']:.2f}mm (内点RMSE={p_rob['inlier_rmse_mm']:.2f}mm, 离群={p_rob['outlier_fraction']*100:.2f}%)"
                + (
                    f" | 帧间中位抖动={tmp['pixel_depth_temporal_std_median_mm']:.2f}mm"
                    if tmp.get('pixel_depth_temporal_std_median_mm') is not None else ''
                )
            )
        for lname, linfo in (met.get('length_references') or {}).items():
            if linfo.get('status') != 'ok':
                reasons = ', '.join(linfo.get('rejection_reasons') or [])
                raw_mm = linfo.get('raw_measured_3d_length_mm')
                raw_note = f'原始测量={raw_mm:.2f}mm(不可信) ' if raw_mm is not None else ''
                lines.append(
                    f"  - 线段[{lname}]: 拒绝({linfo.get('status')}) {raw_note}原因=[{reasons}] | {linfo.get('action_hint_zh', '')}"
                )
                continue
            if linfo.get('scale_error_status') == 'measured_against_reference':
                lines.append(
                    f"  - 线段[{lname}]: 实测3D={linfo['measured_3d_length_mm']:.2f}mm vs 参照={linfo['known_length_mm']:.2f}mm "
                    f"(误差={linfo['signed_error_mm']:+.2f}mm / {linfo['relative_error_pct']:+.2f}%, 比例={linfo['implied_scale_factor']:.4f})"
                )
            else:
                lines.append(
                    f"  - 线段[{lname}]: 实测3D={linfo['measured_3d_length_mm']:.2f}mm "
                    f"(光轴ΔZ={linfo['optical_z_diff_mm']:.2f}mm; 无卡尺参照，绝对尺度误差=未测)"
                )
    elif met.get('status') == 'invalid_metrology_request':
        errs = met.get('validation_errors') or []
        brief = [f"{e['field']}({e.get('kind', 'err')})" for e in errs]
        lines.append(f"相机量测    : 请求配置非法 (invalid_metrology_request) {brief}（已拒收）。")
    else:
        lines.append(f"相机量测    : {met.get('status', 'not_requested')} ({met.get('reason_zh', '')})")

    arm = report.get('arm_feedback_check') or {}
    arm_status = arm.get('status', 'not_requested')
    if arm_status == 'consistent':
        s = arm['summary']
        lines.append(
            f"机械臂核对  : 运动学一致 ({arm['frame_count']}帧) | "
            f"平移差 max={s['pos_err_mm_max']:.3f}mm | 旋转差 max={s['rot_err_deg_max']:.4f}° | "
            f"满足一致性容差=True (仅控制器与模型一致性，非外部空间精度)"
        )
    elif arm_status == 'inconsistent_exceeds_tolerance':
        s = arm['summary']
        tol = arm.get('consistency_tolerances') or {}
        lines.append(
            f"机械臂核对  : 不一致/超容差 ({arm['frame_count']}帧) | "
            f"平移差 max={s['pos_err_mm_max']:.3f}mm (容差≤{tol.get('pos_tol_mm')}mm) | "
            f"旋转差 max={s['rot_err_deg_max']:.4f}° (容差≤{tol.get('rot_tol_deg')}°) | "
            f"满足一致性容差=False"
        )
    elif arm_status in ('incomplete_convention_specification', 'invalid_convention_specification'):
        errs = arm.get('validation_errors') or arm.get('missing_definitions') or []
        brief = [f"{e['field']}({e.get('kind', 'err')})" for e in errs]
        lines.append(f"机械臂核对  : 显式坐标约定校验未通过 ({arm_status}) {brief}（已拒收且拒绝自动猜测）。")
    elif arm_status == 'invalid_urdf_link_chain':
        lines.append(f"机械臂核对  : URDF 连杆链非法 ({arm.get('error', '')})。")
    else:
        lines.append(f"机械臂核对  : {arm_status} ({arm.get('reason_zh', '')})")

    if report.get('exported_artifacts'):
        lines.append('输出产物    :')
        for k, v in report['exported_artifacts'].items():
            lines.append(f'  - {k}: {v}')
    return '\n'.join(lines)


def run_real_offline_intake(
    capture_dir: str | Path,
    *,
    data_origin: str,
    frame_index: int = 0,
    roi_specs: Sequence[PlanarRoiSpec] = (),
    length_specs: Sequence[LengthReferenceSpec] = (),
    require_metrology_check: bool = False,
    arm_config: ArmPoseComparisonConfig | None = None,
    require_arm_check: bool = False,
    audit_config: StrictAuditConfig = StrictAuditConfig(),
    quality_config: MetrologyQualityConfig = MetrologyQualityConfig(),
    out_dir: str | Path | None = None,
    stem: str | None = None,
    export_pointcloud: bool = True,
    max_viz_points: int = 25000,
) -> dict[str, Any]:
    """统一执行 A（严格验收）-> B（可选相机量测与叠加图）-> C（可选机械臂坐标核对），保持总结论/JSON/退出码一致。"""
    metrology_requested = bool(roi_specs or length_specs or require_metrology_check)
    arm_requested = (arm_config is not None) or bool(require_arm_check)

    audit, frames = load_audited_capture_frames(
        capture_dir, data_origin=data_origin, config=audit_config
    )
    exported: dict[str, str] = {}
    out_root = Path(out_dir).resolve() if out_dir is not None else None
    base_stem = stem or f'{Path(capture_dir).resolve().name}_f{int(frame_index):04d}'

    requested_stages: list[str] = ['data_format_audit']
    if metrology_requested:
        requested_stages.append('camera_metrology')
    if arm_requested:
        requested_stages.append('arm_kinematics')

    failed_stages: list[str] = []
    untested_or_unmeasured: list[str] = []

    if not audit.accepted:
        failed_stages.append('data_format_audit')
        stage_verdicts = {
            'data_format_audit': 'failed',
            'camera_metrology': 'blocked_by_audit',
            'arm_kinematics': 'blocked_by_audit',
        }
        overall_verdict = {
            'status': 'fail_audit_rejected',
            'passed': False,
            'recommended_exit_code': 2,
            'requested_stages': requested_stages,
            'failed_stages': failed_stages,
            'untested_or_unmeasured': ['camera_metrology_blocked_by_audit', 'arm_kinematics_blocked_by_audit'],
            'summary_zh': f"拒绝/阻断 (数据格式验收存在 {len(audit.issues)} 项异常，已阻断全部下游量测与核对)",
        }
        report: dict[str, Any] = {
            'schema': 'exp12_real_offline_intake_v2',
            'overall_verdict': overall_verdict,
            'stage_verdicts': stage_verdicts,
            'audit': audit.to_dict(),
            'camera_metrology': {
                'status': 'blocked_by_audit',
                'reason_zh': '任务 A 严格验收未通过，已硬阻断相机量测。',
            },
            'arm_feedback_check': {
                'status': 'blocked_by_audit',
                'reason_zh': '任务 A 严格验收未通过，已硬阻断机械臂坐标核对。',
            },
            'field_first_capture_checklist_zh': FIELD_FIRST_CAPTURE_CHECKLIST_ZH,
            'exported_artifacts': exported,
        }
    else:
        if not audit.complete_json_verified:
            untested_or_unmeasured.append('complete_json_not_present_legacy_format')
        if audit.static_consistency.get('applicable') and not audit.static_consistency.get('gross_motion_or_tcp_change_detected'):
            untested_or_unmeasured.append('arm_fine_static_jitter_threshold_uncalibrated_pending_live_capture')

        # Optional optical point cloud & 3D viewer export
        if out_root is not None and export_pointcloud:
            from mobile_manipulator.viz.real_pointcloud_viewer import export_real_pointcloud_bundle

            frame0 = frames[int(frame_index)][0]
            xyz_opt = backproject(frame0.depth_m, frame0.intrinsics, frame0.valid_depth_mask).astype(np.float32, copy=False)
            v, u = np.nonzero(frame0.valid_depth_mask & np.isfinite(frame0.depth_m) & (frame0.depth_m > 0))
            rgb_pts = np.ascontiguousarray(frame0.rgb[v, u], dtype=np.uint8)
            pc_meta = {
                'source_kind': audit.data_origin,
                'record_format': audit.record_format,
                'optical_frame': audit.optical_frame,
                'calibration_id': audit.calibration_id,
                'session_id': audit.session_id,
                'audit_accepted': audit.accepted,
                'allowed_capabilities': audit.allowed_capabilities,
                'blocked_capabilities': audit.blocked_capabilities,
            }
            pc_arts = export_real_pointcloud_bundle(
                out_dir=out_root,
                stem=base_stem,
                xyz_optical_m=xyz_opt,
                rgb_points_u8=rgb_pts,
                rgb_image_u8=frame0.rgb,
                depth_m=frame0.depth_m,
                valid_depth_mask=frame0.valid_depth_mask,
                intrinsics=frame0.intrinsics,
                inspection_summary=pc_meta,
                max_html_points=max_viz_points,
            )
            exported.update(pc_arts)

        # Task B: Camera Metrology
        if metrology_requested:
            if not (0 <= int(frame_index) < len(frames)):
                val_errs = [{
                    'field': 'frame_index',
                    'kind': 'frame_index_out_of_range',
                    'message': f'frame_index={frame_index} out of range for {len(frames)} frames.',
                }]
            else:
                inspected_hw = (
                    int(frames[int(frame_index)][0].depth_m.shape[0]),
                    int(frames[int(frame_index)][0].depth_m.shape[1]),
                )
                val_errs = validate_metrology_specs(roi_specs, length_specs, image_hw=inspected_hw)

            if val_errs:
                metrology = {
                    'status': 'invalid_metrology_request',
                    'all_measurements_reliable': False,
                    'validation_errors': val_errs,
                    'reason_zh': (
                        '量测请求配置非法（'
                        + '；'.join(f"{e['field']}: {e['kind']}" for e in val_errs)
                        + '），已拒收（禁止静默跳过或覆盖）。'
                    ),
                }
                met_verdict = 'invalid_metrology_request'
                failed_stages.append('camera_metrology')
            else:
                ov_path = (out_root / f'{base_stem}_metrology_overlay.png') if out_root is not None else None
                metrology = evaluate_camera_metrology_on_frames(
                    audit,
                    frames,
                    roi_specs=roi_specs,
                    length_specs=length_specs,
                    frame_index=frame_index,
                    overlay_out_path=ov_path,
                    quality_config=quality_config,
                )
                if metrology.get('overlay_png_path'):
                    exported['metrology_overlay_png'] = metrology['overlay_png_path']
                if metrology['status'] == 'ok':
                    met_verdict = 'valid'
                    if not metrology['has_physical_reference_measured']:
                        untested_or_unmeasured.append('camera_absolute_scale_unmeasured_no_physical_reference')
                else:
                    met_verdict = 'invalid_or_ambiguous'
                    failed_stages.append('camera_metrology')
        else:
            metrology = {
                'status': 'not_requested',
                'reason_zh': '未提供 --roi 或 --metrology-config，未请求相机平面与尺寸量测。',
            }
            met_verdict = 'not_requested'
            untested_or_unmeasured.append('camera_metrology_not_requested')

        # Task C: Arm FK vs Controller Check
        has_arm_cap = ('stationary_arm_feedback_fk_check' in audit.allowed_capabilities)
        if arm_requested:
            if not has_arm_cap:
                arm_check = {
                    'status': 'requested_but_no_arm_feedback',
                    'reason_zh': '调用方显式请求了机械臂坐标核对，但当前目录不含停稳机械臂反馈（禁止补零关节角）。',
                }
                arm_verdict = 'requested_but_no_arm_feedback'
                failed_stages.append('arm_kinematics')
            else:
                arm_check = evaluate_arm_feedback_on_frames(audit, frames, config=arm_config)
                arm_verdict = str(arm_check['status'])
                if arm_verdict != 'consistent':
                    failed_stages.append('arm_kinematics')
                untested_or_unmeasured.append('arm_external_spatial_accuracy_not_verified_by_fk')
        else:
            if has_arm_cap:
                arm_check = {
                    'status': 'not_requested_arm_feedback_present',
                    'reason_zh': '当前目录包含停稳机械臂反馈，但调用方未传入 --arm-config，未执行机械臂坐标核对（不计失败）。',
                    'carnav_and_urdf_reference': CARNAV_AND_URDF_CONTRACT_REFERENCE,
                }
            else:
                arm_check = {
                    'status': 'not_requested_no_arm_feedback',
                    'reason_zh': audit.blocked_capabilities.get('stationary_arm_feedback_fk_check', {}).get(
                        'reason_zh', '当前记录为纯相机数据且未请求机械臂核对。'
                    ),
                }
            arm_verdict = 'not_requested'
            untested_or_unmeasured.append('arm_kinematics_not_requested')

        stage_verdicts = {
            'data_format_audit': 'passed',
            'camera_metrology': met_verdict,
            'arm_kinematics': arm_verdict,
        }
        if failed_stages:
            overall_verdict = {
                'status': 'fail_requested_checks',
                'passed': False,
                'recommended_exit_code': 3,
                'requested_stages': requested_stages,
                'failed_stages': failed_stages,
                'untested_or_unmeasured': untested_or_unmeasured,
                'summary_zh': f"不通过 (数据格式通过，但已请求项未通过: {', '.join(failed_stages)})",
            }
        else:
            suffix = '（含未测参照项或未请求可选项，详见分项）' if untested_or_unmeasured else ''
            overall_verdict = {
                'status': 'pass',
                'passed': True,
                'recommended_exit_code': 0,
                'requested_stages': requested_stages,
                'failed_stages': [],
                'untested_or_unmeasured': untested_or_unmeasured,
                'summary_zh': f"通过 (已请求项全部通过){suffix}",
            }

        report = {
            'schema': 'exp12_real_offline_intake_v2',
            'overall_verdict': overall_verdict,
            'stage_verdicts': stage_verdicts,
            'audit': audit.to_dict(),
            'camera_metrology': metrology,
            'arm_feedback_check': arm_check,
            'field_first_capture_checklist_zh': FIELD_FIRST_CAPTURE_CHECKLIST_ZH,
            'exported_artifacts': exported,
        }

    summary_zh = format_chinese_summary(report)
    report['summary_zh'] = summary_zh

    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)
        rep_path = out_root / f'{base_stem}_intake_report.json'
        txt_path = out_root / f'{base_stem}_summary_zh.txt'
        exported['intake_report_json'] = str(rep_path)
        exported['summary_zh_txt'] = str(txt_path)
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        txt_path.write_text(summary_zh + '\n', encoding='utf-8')

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python3 -m mobile_manipulator.perception.real_offline_intake',
        description='现场采集后服务器端一键离线验收（严格校验 -> 相机平面/尺度量测 -> 机械臂只读坐标核对）。',
    )
    parser.add_argument('capture_dir', type=Path, help='显式传入实机采集目录（含 frame_*.npz）')
    parser.add_argument(
        '--data-origin',
        choices=list(VALID_DATA_ORIGINS),
        required=True,
        help='必须显式声明数据来源：field_new_capture / historical_real_demo / synthetic_fixture',
    )
    parser.add_argument('--frame-index', type=int, default=0)
    parser.add_argument('--roi', action='append', default=[], help='内联矩形 ROI: name:u0,v0,u1,v1（可重复）')
    parser.add_argument('--metrology-config', type=Path, default=None, help='相机量测 JSON 配置（支持多边形与参照线段）')
    parser.add_argument('--arm-config', type=Path, default=None, help='机械臂显式坐标约定 JSON 配置')
    parser.add_argument('--out-dir', type=Path, default=None, help='输出目录（保存 JSON、中文摘要、叠加图与点云）')
    parser.add_argument('--stem', type=str, default=None, help='输出文件名前缀')
    parser.add_argument('--no-pointcloud', action='store_true', help='仅输出验收/量测/叠加图，跳过 PLY/HTML 点云导出')
    parser.add_argument('--max-sync-ms', type=float, default=30.0, help='RGB-D 最大允许时间差（默认对齐采集端 30 ms）')
    parser.add_argument('--max-feedback-age-ms', type=float, default=100.0, help='机械臂反馈最大允许时龄（默认 100 ms）')
    parser.add_argument('--json-stdout', action='store_true', help='在终端输出完整 JSON 而非中文摘要')
    args = parser.parse_args(argv)

    rois: list[PlanarRoiSpec] = []
    lengths: list[LengthReferenceSpec] = []
    try:
        if args.metrology_config is not None:
            r_cfg, l_cfg = load_metrology_config(args.metrology_config)
            rois.extend(r_cfg)
            lengths.extend(l_cfg)
        for expr in args.roi:
            rois.append(parse_inline_roi(expr))

        arm_cfg = load_arm_config(args.arm_config) if args.arm_config is not None else None
        audit_cfg = StrictAuditConfig(
            max_rgb_depth_sync_delta_ms=float(args.max_sync_ms),
            max_feedback_age_ms=float(args.max_feedback_age_ms),
        )
    except (ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
        import sys
        if args.json_stdout:
            err_payload = {
                'schema': 'exp12_real_offline_intake_v2',
                'overall_verdict': {
                    'status': 'fail_invalid_cli_config',
                    'passed': False,
                    'recommended_exit_code': 3,
                    'failed_stages': ['config_parse'],
                    'summary_zh': f'配置解析失败（已拒收）: {exc}',
                },
                'config_error': str(exc),
            }
            print(json.dumps(err_payload, indent=2, ensure_ascii=False))
        print(f'[real_offline_intake] 配置解析失败（已拒收）: {exc}', file=sys.stderr)
        return 3

    report = run_real_offline_intake(
        args.capture_dir,
        data_origin=args.data_origin,
        frame_index=args.frame_index,
        roi_specs=rois,
        length_specs=lengths,
        require_metrology_check=(args.metrology_config is not None or bool(args.roi)),
        arm_config=arm_cfg,
        require_arm_check=(args.arm_config is not None),
        audit_config=audit_cfg,
        out_dir=args.out_dir,
        stem=args.stem,
        export_pointcloud=not args.no_pointcloud,
    )
    if args.json_stdout:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(report['summary_zh'])
    return int(report['overall_verdict']['recommended_exit_code'])


if __name__ == '__main__':
    raise SystemExit(main())


__all__ = [
    'FIELD_FIRST_CAPTURE_CHECKLIST_ZH',
    'parse_inline_roi',
    'load_metrology_config',
    'load_arm_config',
    'format_chinese_summary',
    'run_real_offline_intake',
]
