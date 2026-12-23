"""GPU 服务器端实机 RGB-D 只读回放与相机光学系点云处理入口。

设计边界（严格执行）：
1. 仅在服务器端读取并验证显式传入的实机采集目录（兼容旧 demo 纯相机 NPZ 与新 `nuc_static_v1` 格式）；
   项目包绝不硬编码依赖兄弟目录 `../curobo_mapping_demo`。
2. 复用 `mobile_manipulator.real_io.records.{load, summarize}` 与 `mobile_manipulator.perception.rgbd.backproject`；
   零 ROS、零 Isaac Sim、零 Torch/CUDA、零 `evaluation/` 或 `offline_gt_*` 依赖。
3. 保留原始相机光学系（`camera_color_optical_frame`）、原始整数纳秒时间戳、米制单位、标定/会话身份与
   可选停稳机械臂反馈元数据；绝不用单位矩阵冒充外参、绝不填零关节角、绝不套用 `online_replay.py`
   的受控仿真掩膜或 `IdealSimBasePoseProvider`。
4. 明确输出与强制执行下游能力门控（`downstream_interface_gate`）：缺少标定手眼外参、真实目标掩膜、
   同步底盘位姿或静态结构时，显式阻止进入世界系多视角融合、抓姿生成或运动规划。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.modules.spec import UnsupportedCombinationError
from mobile_manipulator.perception.rgbd import backproject, describe_points
from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.real_io.records import load as load_real_frame
from mobile_manipulator.real_io.records import summarize as summarize_real_capture

VALID_REAL_REPLAY_SOURCE_LABELS: tuple[str, ...] = (
    'real_data_replay',
    'synthetic_real_io_fixture',
)

DOWNSTREAM_STAGE_NAMES: tuple[str, ...] = (
    'camera_optical_pointcloud',
    'stationary_arm_feedback_inspection',
    'world_frame_multiview_fusion',
    'target_segmentation_and_masking',
    'grasp_generation_in_world',
    'kinematics_and_motion_planning',
)


@dataclass(frozen=True)
class RealCaptureInspection:
    """单组实机静态采集目录的完整离线检验与光学系点云摘要。"""
    capture_dir: str
    source_kind: str
    schema: str
    complete_json_verified: bool
    frame_count: int
    inspected_frame_index: int
    inspected_frame_file: str
    session_id: str
    calibration_id: str
    optical_frame: str
    depth_unit: str
    image_hw: tuple[int, int]
    intrinsics_K: list[list[float]]
    # Raw integer ns timestamps preserved without lossy float conversion
    first_rgb_stamp_ns: int
    last_rgb_stamp_ns: int
    first_depth_stamp_ns: int
    last_depth_stamp_ns: int
    sequence_duration_s: float
    inspected_rgb_stamp_ns: int
    inspected_depth_stamp_ns: int
    inspected_received_monotonic_ns: int
    inspected_sync_delta_ms: float
    # Sequence quality summary
    valid_depth_fraction_min: float
    valid_depth_fraction_median: float
    valid_depth_fraction_max: float
    sync_delta_ms_max: float
    # Inspected frame optical-frame point cloud stats (metres)
    raw_valid_pixels: int
    point_count: int
    depth_percentiles_m: dict[str, float]
    optical_pointcloud_geometry: dict[str, Any]
    # Cross-frame pixelwise depth repeatability in optical frame (same static view check)
    optical_depth_repeatability: dict[str, Any]
    # Optional arm feedback summary (strictly explicit when absent)
    arm_feedback_present: bool
    arm_frames: int
    arm_feedback_summary: dict[str, Any] | None
    camera_info_present: bool
    # Explicit downstream readiness & missing interface boundary
    downstream_interface_gate: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_downstream_gate(
    *,
    source_kind: str,
    optical_frame: str,
    arm_feedback_present: bool,
    has_hand_eye_extrinsics: bool = False,
    has_base_pose_in_world: bool = False,
    has_real_target_mask: bool = False,
    has_static_scene_boxes: bool = False,
) -> dict[str, Any]:
    """根据当前实际具备的标定/反馈信息计算各下游阶段的放行与阻断边界（零假补全）。"""
    allowed: list[str] = [
        'camera_optical_depth_validity',
        'camera_optical_pointcloud_backprojection',
        'camera_optical_geometry_stats',
        'camera_optical_3d_visualization',
    ]
    if arm_feedback_present:
        allowed.append('stationary_arm_feedback_inspection')

    blocked: dict[str, dict[str, Any]] = {}

    if not arm_feedback_present:
        blocked['stationary_arm_feedback_inspection'] = {
            'missing': ['arm.feedback (nuc_static_v1 --with-arm)'],
            'reason_zh': '当前数据仅含相机帧（无机械臂关节/位姿读回），禁止以零关节角补齐。',
        }

    # World-frame multiview fusion (UnifiedLocalEnvironment / MultiViewSceneFusion)
    mv_missing: list[str] = []
    if not arm_feedback_present:
        mv_missing.append('measured_arm_joints_q_rad (stationary snapshot or synchronized stream)')
    if not has_hand_eye_extrinsics:
        mv_missing.append('calibrated_T_end_optical (verified against consistent end-effector frame)')
    if not has_base_pose_in_world:
        mv_missing.append('T_world_base (real localization / fixed-base measured mounting frame)')
    if not has_real_target_mask:
        mv_missing.append('real_target_and_obstacle_masks (never substitute sim oracle/controlled masks)')
    if mv_missing:
        blocked['world_frame_multiview_fusion'] = {
            'missing': mv_missing,
            'reason_zh': '缺少经核验的手眼外参、世界/基座参考变换与真实掩膜；禁止用单位矩阵冒充外参或套用 online_replay.py 的 IdealSimBasePoseProvider。',
        }
    else:
        allowed.append('world_frame_multiview_fusion')

    # Target segmentation / masking
    if not has_real_target_mask:
        blocked['target_segmentation_and_masking'] = {
            'missing': ['explicit_manual_or_real_learned_2d_mask (with mask_source provenance)'],
            'reason_zh': '实机数据尚未提供真实目标/障碍掩膜；禁止使用仿真实例真值掩膜填补。',
        }
    else:
        allowed.append('target_segmentation_and_masking')

    # Grasp generation in world frame
    gg_missing = list(mv_missing)
    if not has_static_scene_boxes:
        gg_missing.append('measured_static_scene_structure (table/shelf height & fixture boxes in robot frame)')
    if gg_missing:
        blocked['grasp_generation_in_world'] = {
            'missing': gg_missing,
            'reason_zh': '现有抓取生成器与四阶段评估需要世界/基座系目标与障碍点云、目标掩膜及已知桌面/货架高度；当前仅保留相机光学系分析。',
        }
    else:
        allowed.append('grasp_generation_in_world')

    # Kinematics & full motion planning
    kp_missing = list(gg_missing)
    if not arm_feedback_present:
        kp_missing.append('verified_current_q_start_rad')
    kp_missing.append('verified_T_armbase_end_and_tcp_convention_matching_real_controller')
    blocked['kinematics_and_motion_planning'] = {
        'missing': sorted(set(kp_missing)),
        'reason_zh': '运动学求解与带碰撞规划要求核验真实机械臂基座安装、法兰/TCP 约定（不可混用控制器 TCP 与抓取中心）、实测起始关节角及静态碰撞场景；停稳快照亦不代表运动中曝光同步。',
    }

    return {
        'source_kind': source_kind,
        'coordinate_frame': optical_frame,
        'arm_exposure_sync_guaranteed': False,
        'allowed_stages': allowed,
        'blocked_stages': blocked,
        'strict_no_fabrication_policy': {
            'identity_extrinsics_forbidden': True,
            'sim_gt_mask_forbidden': True,
            'zero_joints_forbidden': True,
            'ideal_sim_base_pose_forbidden': True,
            'online_replay_controlled_mask_forbidden': True,
        },
    }


def require_real_observation_for_stage(inspection: RealCaptureInspection, stage_name: str) -> None:
    """显式门控校验：请求受阻的下游阶段时立即抛出 UnsupportedCombinationError，禁止静默补齐伪值。"""
    gate = inspection.downstream_interface_gate
    if stage_name in gate.get('blocked_stages', {}):
        info = gate['blocked_stages'][stage_name]
        raise UnsupportedCombinationError(
            f"Real capture ({inspection.source_kind}, frame={inspection.optical_frame}) cannot enter "
            f"stage {stage_name!r}. Missing prerequisites: {info['missing']}. {info['reason_zh']}"
        )
    if stage_name not in gate.get('allowed_stages', ()) and stage_name not in DOWNSTREAM_STAGE_NAMES:
        raise UnsupportedCombinationError(f'Unknown downstream stage {stage_name!r}.')


def backproject_real_frame(frame: RGBDFrame) -> tuple[np.ndarray, np.ndarray]:
    """复用 perception.rgbd.backproject 将单帧实机 RGB-D 反投影到相机光学系（米），同步返回对应 RGB。"""
    frame.validate()
    mask = frame.valid_depth_mask
    xyz_optical_m = backproject(frame.depth_m, frame.intrinsics, mask).astype(np.float32, copy=False)
    v, u = np.nonzero(mask & np.isfinite(frame.depth_m) & (frame.depth_m > 0))
    rgb_u8 = np.ascontiguousarray(frame.rgb[v, u], dtype=np.uint8)
    if len(xyz_optical_m) != len(rgb_u8):
        raise RuntimeError('Backprojected point count mismatch with RGB extraction')
    return xyz_optical_m, rgb_u8


def inspect_real_capture_dir(
    capture_dir: str | Path,
    *,
    frame_index: int = 0,
    source_label: str = 'real_data_replay',
    repeatability_sample_frames: int = 10,
) -> tuple[RealCaptureInspection, RGBDFrame, np.ndarray, np.ndarray]:
    """校验整组实机目录，反投影指定帧相机光学系点云，并返回完整统计与点云数组。

    返回 `(inspection, frame, xyz_optical_m, rgb_points_u8)`。
    若存在缺帧、缺 `complete.json`、会话混杂、时间戳倒退或非法停稳反馈，立即抛出 `ValueError`。
    """
    if source_label not in VALID_REAL_REPLAY_SOURCE_LABELS:
        raise ValueError(
            f'Invalid source_label={source_label!r}; expected one of {VALID_REAL_REPLAY_SOURCE_LABELS}'
        )
    cdir = Path(capture_dir).resolve()
    if not cdir.is_dir():
        raise FileNotFoundError(f'Real capture directory not found: {cdir}')

    # Step 1: full-sequence integrity check via real_io.records.summarize (zero fabrication)
    seq_summary = summarize_real_capture(cdir)
    files = sorted(cdir.glob('frame_*.npz'))
    n_frames = len(files)
    if not (0 <= int(frame_index) < n_frames):
        raise IndexError(f'frame_index={frame_index} out of range for {n_frames} frames in {cdir}')

    # Step 2: collect sequence-wide timing, validity, repeatability, and optional arm feedback
    valid_fracs: list[float] = []
    rgb_stamps: list[int] = []
    depth_stamps: list[int] = []
    arm_joints_list: list[np.ndarray] = []
    arm_ages_ms: list[float] = []
    sample_depths: list[np.ndarray] = []
    sample_valids: list[np.ndarray] = []

    stride = max(1, n_frames // max(1, int(repeatability_sample_frames)))
    sample_indices = set(range(0, n_frames, stride))
    sample_indices.add(int(frame_index))

    inspected_frame: RGBDFrame | None = None
    inspected_extra: dict[str, Any] | None = None
    first_extra: dict[str, Any] | None = None

    for i, fpath in enumerate(files):
        f, ex = load_real_frame(fpath)
        if i == 0:
            first_extra = ex
        if i == int(frame_index):
            inspected_frame = f
            inspected_extra = ex
        valid_fracs.append(float(f.valid_depth_mask.mean()))
        rgb_stamps.append(int(f.rgb_stamp_ns))
        depth_stamps.append(int(f.depth_stamp_ns))
        if ex and ex.get('arm') is not None:
            fb = ex['arm']['feedback']
            arm_joints_list.append(np.asarray(fb['joints'], dtype=np.float64))
            arm_ages_ms.append(float(ex['arm']['feedback_age_at_pair_ms']))
        if i in sample_indices:
            sample_depths.append(f.depth_m)
            sample_valids.append(f.valid_depth_mask)

    assert inspected_frame is not None
    xyz_optical_m, rgb_points_u8 = backproject_real_frame(inspected_frame)

    z_vals = xyz_optical_m[:, 2] if len(xyz_optical_m) else np.zeros((0,), dtype=np.float32)
    if len(z_vals) > 0:
        depth_pcts = {
            'min': round(float(z_vals.min()), 5),
            'p05': round(float(np.percentile(z_vals, 5)), 5),
            'p50': round(float(np.percentile(z_vals, 50)), 5),
            'p95': round(float(np.percentile(z_vals, 95)), 5),
            'max': round(float(z_vals.max()), 5),
        }
    else:
        depth_pcts = {}

    # Cross-frame pixelwise depth stability across sampled frames (diagnostic only; does not assume static scene)
    if len(sample_depths) >= 2:
        stack_d = np.stack(sample_depths, axis=0)
        stack_v = np.stack(sample_valids, axis=0)
        always_valid = np.all(stack_v, axis=0)
        if np.any(always_valid):
            pix_std = stack_d[:, always_valid].std(axis=0)
            rep_stats = {
                'n_frames_sampled': len(sample_depths),
                'always_valid_pixels': int(always_valid.sum()),
                'always_valid_fraction': round(float(always_valid.mean()), 6),
                'pixel_depth_std_median_mm': round(float(np.median(pix_std)) * 1000.0, 4),
                'pixel_depth_std_p95_mm': round(float(np.percentile(pix_std, 95)) * 1000.0, 4),
            }
        else:
            rep_stats = {
                'n_frames_sampled': len(sample_depths),
                'always_valid_pixels': 0,
                'always_valid_fraction': 0.0,
                'pixel_depth_std_median_mm': None,
                'pixel_depth_std_p95_mm': None,
            }
    else:
        rep_stats = {'n_frames_sampled': len(sample_depths), 'note': 'single_frame_capture'}

    schema = str(first_extra['schema']) if first_extra is not None else 'legacy_demo_camera_only'
    complete_verified = bool((cdir / 'complete.json').is_file() and first_extra is not None)
    arm_present = bool(seq_summary['arm_frames'] > 0)

    arm_summary: dict[str, Any] | None = None
    if arm_present and inspected_extra and inspected_extra.get('arm') is not None:
        arm_blk = inspected_extra['arm']
        fb = arm_blk['feedback']
        joints_arr = np.stack(arm_joints_list, axis=0)
        arm_summary = {
            'arm_frames': int(seq_summary['arm_frames']),
            'joint_names': list(arm_blk['joint_names']),
            'joint_unit': str(arm_blk['joint_unit']),
            'sdk_report_time_basis': str(arm_blk['sdk_report_time_basis']),
            'exposure_sync_guaranteed': False,
            'inspected_joints_rad': [round(float(x), 6) for x in fb['joints']],
            'inspected_pose_mm_rad': [round(float(x), 6) for x in fb['pose_mm_rad']],
            'inspected_tcp_offset_mm_rad': [round(float(x), 6) for x in fb['tcp_offset_mm_rad']],
            'inspected_feedback_age_ms': round(float(arm_blk['feedback_age_at_pair_ms']), 4),
            'max_feedback_age_ms': round(float(max(arm_ages_ms)), 4),
            'sequence_joint_max_spread_rad': [
                round(float(v), 6) for v in (joints_arr.max(axis=0) - joints_arr.min(axis=0))
            ],
            'stationary_flag_verified': bool(fb['stationary']),
            'connected_flag_verified': bool(fb['connected']),
        }

    gate = _compute_downstream_gate(
        source_kind=source_label,
        optical_frame=inspected_frame.rgb_frame_id,
        arm_feedback_present=arm_present,
    )

    inspection = RealCaptureInspection(
        capture_dir=str(cdir),
        source_kind=source_label,
        schema=schema,
        complete_json_verified=complete_verified,
        frame_count=n_frames,
        inspected_frame_index=int(frame_index),
        inspected_frame_file=files[int(frame_index)].name,
        session_id=inspected_frame.session_id,
        calibration_id=inspected_frame.calibration_id,
        optical_frame=inspected_frame.rgb_frame_id,
        depth_unit='m (optical_axis_Z)',
        image_hw=(int(inspected_frame.depth_m.shape[0]), int(inspected_frame.depth_m.shape[1])),
        intrinsics_K=[[float(x) for x in row] for row in inspected_frame.intrinsics.tolist()],
        first_rgb_stamp_ns=rgb_stamps[0],
        last_rgb_stamp_ns=rgb_stamps[-1],
        first_depth_stamp_ns=depth_stamps[0],
        last_depth_stamp_ns=depth_stamps[-1],
        sequence_duration_s=round((rgb_stamps[-1] - rgb_stamps[0]) * 1e-9, 6),
        inspected_rgb_stamp_ns=int(inspected_frame.rgb_stamp_ns),
        inspected_depth_stamp_ns=int(inspected_frame.depth_stamp_ns),
        inspected_received_monotonic_ns=int(inspected_frame.received_monotonic_ns),
        inspected_sync_delta_ms=round(float(inspected_frame.sync_delta_ms), 6),
        valid_depth_fraction_min=round(float(min(valid_fracs)), 6),
        valid_depth_fraction_median=round(float(np.median(valid_fracs)), 6),
        valid_depth_fraction_max=round(float(max(valid_fracs)), 6),
        sync_delta_ms_max=round(float(seq_summary['max_rgb_depth_delta_ms']), 6),
        raw_valid_pixels=int(inspected_frame.valid_depth_mask.sum()),
        point_count=int(len(xyz_optical_m)),
        depth_percentiles_m=depth_pcts,
        optical_pointcloud_geometry=describe_points(xyz_optical_m),
        optical_depth_repeatability=rep_stats,
        arm_feedback_present=arm_present,
        arm_frames=int(seq_summary['arm_frames']),
        arm_feedback_summary=arm_summary,
        camera_info_present=bool(inspected_extra is not None and inspected_extra.get('camera_info') is not None),
        downstream_interface_gate=gate,
    )
    return inspection, inspected_frame, xyz_optical_m, rgb_points_u8


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python3 -m mobile_manipulator.perception.real_replay',
        description='GPU 服务器端实机 RGB-D 只读回放、整组校验、光学系点云生成与离线可视化。',
    )
    parser.add_argument('capture_dir', type=Path, help='显式传入实机采集目录（含 frame_*.npz）')
    parser.add_argument('--frame-index', type=int, default=0, help='反投影与可视化的代表帧索引（默认 0）')
    parser.add_argument('--out-dir', type=Path, default=None, help='若指定，则写出统计 JSON、PLY、RGB/深度 PNG 与交互 HTML')
    parser.add_argument('--stem', type=str, default=None, help='输出文件前缀（默认使用目录名 + 帧号）')
    parser.add_argument('--max-viz-points', type=int, default=25000, help='HTML 渲染抽样上限（PLY 保留全量点云）')
    parser.add_argument(
        '--source-label',
        type=str,
        default='real_data_replay',
        choices=list(VALID_REAL_REPLAY_SOURCE_LABELS),
        help='显式数据来源标签（合成夹具测试必须标为 synthetic_real_io_fixture）',
    )
    args = parser.parse_args(argv)

    inspection, frame, xyz_optical_m, rgb_points_u8 = inspect_real_capture_dir(
        args.capture_dir,
        frame_index=args.frame_index,
        source_label=args.source_label,
    )
    payload = inspection.to_dict()

    if args.out_dir is not None:
        from mobile_manipulator.viz.real_pointcloud_viewer import export_real_pointcloud_bundle

        out_root = args.out_dir.resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        stem = args.stem or f'{args.capture_dir.resolve().name}_f{args.frame_index:04d}'
        artifacts = export_real_pointcloud_bundle(
            out_dir=out_root,
            stem=stem,
            xyz_optical_m=xyz_optical_m,
            rgb_points_u8=rgb_points_u8,
            rgb_image_u8=frame.rgb,
            depth_m=frame.depth_m,
            valid_depth_mask=frame.valid_depth_mask,
            intrinsics=frame.intrinsics,
            inspection_summary=payload,
            max_html_points=args.max_viz_points,
        )
        summary_path = out_root / f'{stem}_summary.json'
        payload['exported_artifacts'] = artifacts
        summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        payload['exported_artifacts']['summary_json_path'] = str(summary_path)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


__all__ = [
    'VALID_REAL_REPLAY_SOURCE_LABELS',
    'DOWNSTREAM_STAGE_NAMES',
    'RealCaptureInspection',
    'require_real_observation_for_stage',
    'backproject_real_frame',
    'inspect_real_capture_dir',
]
