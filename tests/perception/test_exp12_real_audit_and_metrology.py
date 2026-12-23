"""exp12_real_offline 任务 A（严格验收）与任务 B（相机光学系可量测性）离线单元测试。

纯 Python + NumPy/SciPy，零 ROS / Isaac / Torch / 兄弟目录依赖。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.camera_metrology import (
    LengthReferenceSpec,
    MetrologyQualityConfig,
    PlanarRoiSpec,
    run_camera_metrology,
)
from mobile_manipulator.perception.real_capture_audit import (
    CaptureAuditError,
    StrictAuditConfig,
    audit_real_capture_dir,
    build_complete_camera_info_report,
    require_audit_accepted,
)
from mobile_manipulator.perception.real_offline_intake import run_real_offline_intake
from mobile_manipulator.perception.real_replay import inspect_real_capture_dir, require_real_observation_for_stage
from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.real_io.records import save, stationary_feedback


def _write_complete_nuc_capture(
    root: Path,
    *,
    n_frames: int = 3,
    with_arm: bool = True,
    hw: tuple[int, int] = (16, 20),
    depth_fn=None,
    mutate_fn=None,
    session_id: str = 'exp12_syn_session',
    write_complete: bool = True,
) -> Path:
    """构造严格符合 real_io/camera.py 完整格式（含 D/K/R/P/binning/roi 与签名）的合成 nuc_static_v1 目录。"""
    root.mkdir(parents=True, exist_ok=True)
    h, w = hw
    K = np.array([[610.0, 0.0, w / 2.0], [0.0, 610.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    base_now = time.monotonic_ns()
    base_ts = 1_700_000_000_000_000_000

    for i in range(n_frames):
        now_i = base_now + i * 50_000_000
        rgb_ts = base_ts + i * 100_000_000
        depth_ts = rgb_ts + 1_500_000
        ci_c, sig_c = build_complete_camera_info_report(width=w, height=h, K=K, stamp_ns=rgb_ts)
        ci_d, sig_d = build_complete_camera_info_report(width=w, height=h, K=K, stamp_ns=depth_ts)
        calib_id = f'{sig_c}:{sig_d}'

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = 80
        rgb[:, :, 1] = 140
        rgb[:, :, 2] = 190
        if depth_fn is not None:
            depth = np.ascontiguousarray(depth_fn(i, h, w, K), dtype=np.float32)
        else:
            depth = np.full((h, w), 0.55 + 0.001 * i, dtype=np.float32)
        valid = np.ascontiguousarray(np.isfinite(depth) & (depth > 0), dtype=bool)
        depth[~valid] = 0.0

        arm = None
        if with_arm:
            st = {
                'mock': False,
                'feedback': {
                    'connected': True,
                    'stationary': True,
                    'error': 0,
                    'queued': 0,
                    'received': now_i * 1e-9 - 0.012,
                    'joints': [0.0, -0.78, -0.70, 0.0, 1.48, 0.0],
                    'pose_mm_rad': [420.0, 0.0, 310.0, 3.14, 0.0, 0.0],
                    'tcp_offset_mm_rad': [0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
                },
            }
            arm = stationary_feedback(st, now_i)

        ci = {'color': ci_c, 'aligned_depth_to_color': ci_d}
        recv_i = now_i
        if mutate_fn is not None:
            rgb_ts, depth_ts, recv_i, calib_id, ci, arm = mutate_fn(i, rgb_ts, depth_ts, recv_i, calib_id, ci, arm)

        frame = RGBDFrame(
            rgb=np.ascontiguousarray(rgb),
            depth_m=depth,
            intrinsics=np.ascontiguousarray(K.copy()),
            valid_depth_mask=valid,
            rgb_stamp_ns=rgb_ts,
            depth_stamp_ns=depth_ts,
            rgb_frame_id='camera_color_optical_frame',
            depth_frame_id='camera_color_optical_frame',
            received_monotonic_ns=recv_i,
            calibration_id=calib_id,
            session_id=session_id,
        )
        save(root / f'frame_{i:04d}.npz', frame, camera_info=ci, arm=arm)

    if write_complete:
        (root / 'complete.json').write_text(
            json.dumps({'frames': n_frames, 'session_id': session_id, 'with_arm': with_arm}),
            encoding='utf-8',
        )
    return root


def _tilted_plane_depth_map(
    h: int,
    w: int,
    K: np.ndarray,
    *,
    tilt_x_deg: float = 25.0,
    origin_perp_dist_m: float = 0.50,
    scale_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """生成精确光学系倾斜平面深度图，返回 (depth_m, unit_normal_toward_camera)。"""
    rad = math.radians(tilt_x_deg)
    # Plane equation: n · p = -d  (n points toward camera: n_z = -cos(tilt) < 0)
    n = np.array([0.0, math.sin(rad), -math.cos(rad)], dtype=np.float64)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rx = (uu - float(K[0, 2])) / float(K[0, 0])
    ry = (vv - float(K[1, 2])) / float(K[1, 1])
    denom = -(n[0] * rx + n[1] * ry + n[2])
    z = (origin_perp_dist_m / denom) * float(scale_factor)
    return z.astype(np.float32), n


class TaskAStrictCaptureAuditTests(unittest.TestCase):
    def test_complete_positive_controls_camera_only_and_with_arm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            d_cam = _write_complete_nuc_capture(b / 'cam_only', n_frames=3, with_arm=False)
            a_cam = audit_real_capture_dir(d_cam, data_origin='synthetic_fixture')
            self.assertTrue(a_cam.accepted, msg=a_cam.issues)
            self.assertEqual(a_cam.record_format, 'nuc_static_v1')
            self.assertTrue(a_cam.complete_json_verified)
            self.assertIn('camera_optical_metrology', a_cam.allowed_capabilities)
            self.assertNotIn('stationary_arm_feedback_fk_check', a_cam.allowed_capabilities)
            require_audit_accepted(a_cam, capability='camera_optical_metrology')
            with self.assertRaises(CaptureAuditError):
                require_audit_accepted(a_cam, capability='stationary_arm_feedback_fk_check')

            d_arm = _write_complete_nuc_capture(b / 'with_arm', n_frames=3, with_arm=True)
            a_arm = audit_real_capture_dir(d_arm, data_origin='synthetic_fixture')
            self.assertTrue(a_arm.accepted, msg=a_arm.issues)
            self.assertEqual(a_arm.arm_frames, 3)
            self.assertIn('stationary_arm_feedback_fk_check', a_arm.allowed_capabilities)
            require_audit_accepted(a_arm, capability='stationary_arm_feedback_fk_check')

    def test_reproduce_four_codex_counterexamples_old_vs_new_strict_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            cases = [
                (
                    'ce1_sync_61ms',
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, rt + 61_000_000 if i == 0 else dt, rv, cid, ci, arm),
                    'rgb_depth_sync_delta_exceeded',
                    'rgb_stamp_ns - depth_stamp_ns',
                ),
                (
                    'ce2_declared_age_999ms',
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, ci, dict(arm, feedback_age_at_pair_ms=999.0) if i == 0 else arm),
                    'arm_declared_vs_recomputed_age_mismatch',
                    'extra.arm.feedback_age_at_pair_ms',
                ),
                (
                    'ce3_joint_unit_deg',
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, ci, dict(arm, joint_unit='deg') if i == 0 else arm),
                    'arm_joint_unit_mismatch',
                    'extra.arm.joint_unit',
                ),
                (
                    'ce4_color_info_width_432',
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid,
                        {'color': dict(ci['color'], width=432), 'aligned_depth_to_color': ci['aligned_depth_to_color']} if i == 0 else ci,
                        arm,
                    ),
                    'camera_info_width_mismatch',
                    'extra.camera_info.color.width',
                ),
            ]
            for name, mut, expected_code, expected_field in cases:
                with self.subTest(counterexample=name):
                    d = _write_complete_nuc_capture(b / name, n_frames=1, with_arm=True, mutate_fn=mut)
                    # 1) Reproduce old replay accepting all 4 anomalies
                    old_ins, _, _, _ = inspect_real_capture_dir(d, source_label='synthetic_real_io_fixture')
                    require_real_observation_for_stage(old_ins, 'stationary_arm_feedback_inspection')

                    # 2) Confirm new strict audit rejects with exact frame, field, and code
                    new_audit = audit_real_capture_dir(d, data_origin='synthetic_fixture')
                    self.assertFalse(new_audit.accepted)
                    self.assertEqual(new_audit.allowed_capabilities, [])
                    hit = [x for x in new_audit.issues if x.code == expected_code]
                    self.assertTrue(hit, msg=f'{name}: expected {expected_code}, got {new_audit.issues}')
                    self.assertEqual(hit[0].frame_index, 0)
                    self.assertEqual(hit[0].field, expected_field)

                    # 3) Confirm downstream metrology & intake are hard-blocked (cannot measure after failure!)
                    with self.assertRaises(CaptureAuditError):
                        run_camera_metrology(
                            d,
                            roi_specs=[PlanarRoiSpec(name='r0', rect_uv=(2, 2, 10, 10))],
                            data_origin='synthetic_fixture',
                        )
                    intake = run_real_offline_intake(
                        d,
                        data_origin='synthetic_fixture',
                        roi_specs=[PlanarRoiSpec(name='r0', rect_uv=(2, 2, 10, 10))],
                    )
                    self.assertFalse(intake['audit']['accepted'])
                    self.assertEqual(intake['camera_metrology']['status'], 'blocked_by_audit')
                    self.assertEqual(intake['arm_feedback_check']['status'], 'blocked_by_audit')

    def test_single_variable_camera_arm_and_middle_frame_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            mutations = [
                (
                    'declared_age_50ms_vs_12ms',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, ci, dict(arm, feedback_age_at_pair_ms=50.0)),
                    'arm_declared_vs_recomputed_age_mismatch',
                    0,
                ),
                (
                    'nonzero_distortion_D0',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid,
                        {'color': dict(ci['color'], D=[0.05, 0.0, 0.0, 0.0, 0.0]), 'aligned_depth_to_color': ci['aligned_depth_to_color']},
                        arm,
                    ),
                    'camera_info_nonzero_distortion',
                    0,
                ),
                (
                    'camera_info_K_drift',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid,
                        {'color': dict(ci['color'], K=[620.0, 0.0, 10.0, 0.0, 610.0, 8.0, 0.0, 0.0, 1.0]), 'aligned_depth_to_color': ci['aligned_depth_to_color']},
                        arm,
                    ),
                    'camera_info_K_mismatch_frame',
                    0,
                ),
                (
                    'camera_info_roi_rectify_true',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid,
                        {'color': dict(ci['color'], roi={'x_offset': 0, 'y_offset': 0, 'width': 0, 'height': 0, 'do_rectify': True}), 'aligned_depth_to_color': ci['aligned_depth_to_color']},
                        arm,
                    ),
                    'camera_info_unsupported_roi',
                    0,
                ),
                (
                    'camera_info_binning_2',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid,
                        {'color': dict(ci['color'], binning=[2, 2]), 'aligned_depth_to_color': ci['aligned_depth_to_color']},
                        arm,
                    ),
                    'camera_info_unsupported_binning',
                    0,
                ),
                (
                    'tampered_calibration_id',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, 'deadbeef00000000:deadbeef00000000', ci, arm),
                    'calibration_id_signature_mismatch',
                    0,
                ),
                (
                    'joint_names_reordered',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid, ci,
                        dict(arm, joint_names=['xarm_joint2', 'xarm_joint1', 'xarm_joint3', 'xarm_joint4', 'xarm_joint5', 'xarm_joint6']),
                    ),
                    'arm_joint_names_mismatch',
                    0,
                ),
                (
                    'time_basis_changed',
                    1,
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, dt, rv, cid, ci, dict(arm, sdk_report_time_basis='exposure_synced')),
                    'arm_time_basis_mismatch',
                    0,
                ),
                (
                    'middle_frame2_sync_45ms',
                    5,
                    lambda i, rt, dt, rv, cid, ci, arm: (rt, rt + 45_000_000 if i == 2 else dt, rv, cid, ci, arm),
                    'rgb_depth_sync_delta_exceeded',
                    2,
                ),
                (
                    'middle_frame2_height_mismatch',
                    5,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid,
                        {'color': ci['color'], 'aligned_depth_to_color': dict(ci['aligned_depth_to_color'], height=480)} if i == 2 else ci,
                        arm,
                    ),
                    'camera_info_height_mismatch',
                    2,
                ),
                (
                    'middle_frame2_declared_age_bad',
                    5,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv, cid, ci,
                        dict(arm, feedback_age_at_pair_ms=88.0) if i == 2 else arm,
                    ),
                    'arm_declared_vs_recomputed_age_mismatch',
                    2,
                ),
                (
                    'middle_frame3_recv_regressed',
                    5,
                    lambda i, rt, dt, rv, cid, ci, arm: (
                        rt, dt, rv - 80_000_000 if i == 3 else rv, cid, ci,
                        dict(arm, feedback=dict(arm['feedback'], received=(rv - 80_000_000) * 1e-9 - 0.012)) if i == 3 else arm,
                    ),
                    'received_monotonic_regressed',
                    3,
                ),
            ]
            for name, n_fr, mut, exp_code, exp_idx in mutations:
                with self.subTest(mutation=name):
                    d = _write_complete_nuc_capture(b / name, n_frames=n_fr, with_arm=True, mutate_fn=mut)
                    res = audit_real_capture_dir(d, data_origin='synthetic_fixture')
                    self.assertFalse(res.accepted, msg=f'{name} was unexpectedly accepted!')
                    hits = [x for x in res.issues if x.code == exp_code and x.frame_index == exp_idx]
                    self.assertTrue(hits, msg=f'{name}: expected ({exp_idx}, {exp_code}), got {[(x.frame_index, x.code) for x in res.issues]}')

    def test_origin_format_compatibility_and_cli_requires_explicit_origin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            # Construct a minimal legacy_demo_camera_only capture (no extra / no complete.json)
            legacy_dir = b / 'legacy_cam'
            legacy_dir.mkdir(parents=True, exist_ok=True)
            h, w = 16, 20
            K = np.array([[610.0, 0.0, 10.0], [0.0, 610.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            base_now = time.monotonic_ns()
            base_ts = 1_700_000_000_000_000_000
            for i in range(2):
                fr = RGBDFrame(
                    rgb=np.full((h, w, 3), 120, dtype=np.uint8),
                    depth_m=np.full((h, w), 0.55, dtype=np.float32),
                    intrinsics=K.copy(),
                    valid_depth_mask=np.ones((h, w), dtype=bool),
                    rgb_stamp_ns=base_ts + i * 100_000_000,
                    depth_stamp_ns=base_ts + i * 100_000_000 + 1_000_000,
                    rgb_frame_id='camera_color_optical_frame',
                    depth_frame_id='camera_color_optical_frame',
                    received_monotonic_ns=base_now + i * 50_000_000,
                    calibration_id='legacy_demo',
                    session_id='legacy_sess',
                )
                meta = {
                    'rgb_stamp_ns': fr.rgb_stamp_ns,
                    'depth_stamp_ns': fr.depth_stamp_ns,
                    'rgb_frame_id': fr.rgb_frame_id,
                    'depth_frame_id': fr.depth_frame_id,
                    'received_monotonic_ns': fr.received_monotonic_ns,
                    'calibration_id': fr.calibration_id,
                    'session_id': fr.session_id,
                }
                np.savez(
                    legacy_dir / f'frame_{i:04d}.npz',
                    rgb=fr.rgb,
                    depth_m=fr.depth_m,
                    intrinsics=fr.intrinsics,
                    valid_depth_mask=fr.valid_depth_mask,
                    metadata=json.dumps(meta),
                )

            # 1) Declaring legacy format as field_new_capture MUST BE REJECTED!
            a_bad = audit_real_capture_dir(legacy_dir, data_origin='field_new_capture')
            self.assertFalse(a_bad.accepted)
            self.assertFalse(a_bad.origin_format_compatibility['compatible'])
            self.assertTrue(any(i.code == 'origin_format_incompatible' for i in a_bad.issues))

            # 2) Declaring explicitly as historical_real_demo is accepted for optical-frame diagnostics only
            a_hist = audit_real_capture_dir(legacy_dir, data_origin='historical_real_demo')
            self.assertTrue(a_hist.accepted, msg=a_hist.issues)
            self.assertEqual(a_hist.record_format, 'legacy_demo_camera_only')
            self.assertFalse(a_hist.complete_json_verified)
            self.assertIn('camera_optical_metrology', a_hist.allowed_capabilities)
            self.assertNotIn('stationary_arm_feedback_fk_check', a_hist.allowed_capabilities)
            self.assertTrue(
                any(u['item'] == 'declared_data_origin_not_cryptographically_proven' for u in a_hist.unverifiable_on_disk)
            )

            # 3) CLI omitting --data-origin MUST fail (argparse exit 2), never default silently to field_new_capture
            p_missing = subprocess.run(
                [sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake', str(legacy_dir), '--no-pointcloud'],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_missing.returncode, 2)
            self.assertIn('--data-origin', p_missing.stderr)

            # 4) CLI passing --data-origin field_new_capture on legacy capture MUST reject with exit 2 and block B/C
            out_rej = b / 'out_rej'
            p_rej = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(legacy_dir), '--data-origin', 'field_new_capture',
                    '--roi', 'r0:2,2,14,12', '--out-dir', str(out_rej), '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_rej.returncode, 2, msg=p_rej.stdout + p_rej.stderr)
            rep_rej = json.loads((out_rej / 'legacy_cam_f0000_intake_report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep_rej['overall_verdict']['status'], 'fail_audit_rejected')
            self.assertEqual(rep_rej['camera_metrology']['status'], 'blocked_by_audit')

    def test_static_capture_cross_frame_arm_jump_pose_jump_and_tcp_change_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            # Clean static 3-frame capture -> passes with explicit uncalibrated fine-jitter note
            d_ok = _write_complete_nuc_capture(b / 'static_ok', n_frames=3, with_arm=True)
            a_ok = audit_real_capture_dir(d_ok, data_origin='synthetic_fixture')
            self.assertTrue(a_ok.accepted, msg=a_ok.issues)
            self.assertTrue(a_ok.static_consistency['applicable'])
            self.assertFalse(a_ok.static_consistency['gross_motion_or_tcp_change_detected'])
            self.assertEqual(
                a_ok.static_consistency['threshold_calibration_status'],
                'provisional_gross_motion_guard_uncalibrated_until_live_capture',
            )

            # Codex probe: middle frame jumps q1 += 0.35 rad while claiming stationary=True -> REJECTED & blocks B/C!
            def _jump_q1(i, rt, dt, rv, cid, ci, arm):
                if i == 1:
                    fb = dict(arm['feedback'])
                    fb['joints'] = [0.35, -0.78, -0.70, 0.0, 1.48, 0.0]
                    fb['pose_mm_rad'] = [395.0, 145.0, 310.0, 3.14, 0.0, 0.35]
                    arm = dict(arm, feedback=fb)
                return rt, dt, rv, cid, ci, arm

            d_qjump = _write_complete_nuc_capture(b / 'q1_jump', n_frames=3, with_arm=True, mutate_fn=_jump_q1)
            a_qjump = audit_real_capture_dir(d_qjump, data_origin='synthetic_fixture')
            self.assertFalse(a_qjump.accepted)
            self.assertTrue(a_qjump.static_consistency['gross_motion_or_tcp_change_detected'])
            codes = {x.code for x in a_qjump.issues}
            self.assertIn('arm_static_joints_changed_across_frames', codes)
            self.assertIn('arm_static_pose_changed_across_frames', codes)
            # Camera metrology MUST also be blocked so pose jump is never misattributed to camera jitter
            with self.assertRaises(CaptureAuditError):
                run_camera_metrology(d_qjump, roi_specs=[PlanarRoiSpec('r0', rect_uv=(2, 2, 12, 12))], data_origin='synthetic_fixture')

            # Pose-only jump (joints unchanged, controller pose jumped 25 mm) -> REJECTED!
            def _jump_pose_only(i, rt, dt, rv, cid, ci, arm):
                if i == 2:
                    fb = dict(arm['feedback'])
                    fb['pose_mm_rad'] = [445.0, 0.0, 310.0, 3.14, 0.0, 0.0]
                    arm = dict(arm, feedback=fb)
                return rt, dt, rv, cid, ci, arm

            d_pjump = _write_complete_nuc_capture(b / 'pose_jump', n_frames=3, with_arm=True, mutate_fn=_jump_pose_only)
            a_pjump = audit_real_capture_dir(d_pjump, data_origin='synthetic_fixture')
            self.assertFalse(a_pjump.accepted)
            self.assertTrue(any(x.code == 'arm_static_pose_changed_across_frames' and x.frame_index == 2 for x in a_pjump.issues))

            # Mid-session TCP offset change -> REJECTED!
            def _change_tcp(i, rt, dt, rv, cid, ci, arm):
                if i == 1:
                    fb = dict(arm['feedback'])
                    fb['tcp_offset_mm_rad'] = [0.0, 0.0, 150.0, 0.0, 0.0, 0.0]
                    arm = dict(arm, feedback=fb)
                return rt, dt, rv, cid, ci, arm

            d_tcp = _write_complete_nuc_capture(b / 'tcp_change', n_frames=3, with_arm=True, mutate_fn=_change_tcp)
            a_tcp = audit_real_capture_dir(d_tcp, data_origin='synthetic_fixture')
            self.assertFalse(a_tcp.accepted)
            self.assertFalse(a_tcp.static_consistency['tcp_offset_constant'])
            self.assertTrue(any(x.code == 'arm_tcp_offset_changed_across_frames' and x.frame_index == 1 for x in a_tcp.issues))


class TaskBCameraMetrologySyntheticControlsTests(unittest.TestCase):
    def _project_point_on_plane(self, pt_opt: np.ndarray, K: np.ndarray) -> tuple[int, int]:
        u = int(round(float(K[0, 0] * pt_opt[0] / pt_opt[2] + K[0, 2])))
        v = int(round(float(K[1, 1] * pt_opt[1] / pt_opt[2] + K[1, 2])))
        return (u, v)

    def test_tilted_plane_holes_outliers_and_scale_bias_paradox(self) -> None:
        h, w = 240, 320
        K = np.array([[610.0, 0.0, 160.0], [0.0, 610.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        roi_rect = PlanarRoiSpec(
            name='tilted_board',
            kind='rect',
            rect_uv=(60, 40, 260, 200),
            known_origin_to_plane_distance_m=0.50,
        )
        # Pick two pixel endpoints inside ROI and compute their exact 3D truth on clean tilted plane
        clean_z, _ = _tilted_plane_depth_map(h, w, K, tilt_x_deg=25.0, origin_perp_dist_m=0.50, scale_factor=1.0)
        p1_uv, p2_uv = (90, 70), (230, 170)

        def _exact_pt(uv):
            u, v = uv
            z = float(clean_z[v, u])
            return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], dtype=np.float64)

        true_len_m = float(np.linalg.norm(_exact_pt(p2_uv) - _exact_pt(p1_uv)))
        self.assertGreater(true_len_m, 0.14)  # meaningful ~160 mm diagonal chord on tilted plane
        len_spec = LengthReferenceSpec(
            name='board_diag',
            p1_uv=p1_uv,
            p2_uv=p2_uv,
            roi_name='tilted_board',
            patch_radius_px=0,
            known_length_m=true_len_m,
        )

        with tempfile.TemporaryDirectory() as td:
            b = Path(td)

            # 1) Clean tilted plane (2 frames for temporal std=0 check)
            d_clean = _write_complete_nuc_capture(
                b / 'clean_tilted',
                n_frames=2,
                with_arm=False,
                hw=(h, w),
                depth_fn=lambda i, hh, ww, kk: _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50, scale_factor=1.0)[0],
            )
            ov_png = b / 'clean_overlay.png'
            _, m_clean = run_camera_metrology(
                d_clean,
                roi_specs=[roi_rect],
                length_specs=[len_spec],
                data_origin='synthetic_fixture',
                overlay_out_path=ov_png,
            )
            r0 = m_clean['rois']['tilted_board']
            self.assertGreater(r0['optical_axis_z_m']['span_mm'], 50.0)  # large Z span because of 25 deg tilt!
            self.assertLess(r0['point_to_plane']['raw_plane']['rmse_mm'], 0.01)  # yet perfectly flat!
            self.assertAlmostEqual(r0['point_to_plane']['raw_plane']['tilt_from_optical_z_deg'], 25.0, places=2)
            self.assertAlmostEqual(r0['point_to_plane']['raw_plane']['origin_to_plane_perp_distance_m'], 0.50, places=4)
            l0 = m_clean['length_references']['board_diag']
            self.assertEqual(l0['scale_error_status'], 'measured_against_reference')
            self.assertLess(l0['abs_error_mm'], 0.05)
            self.assertAlmostEqual(l0['implied_scale_factor'], 1.0, places=4)
            self.assertTrue(ov_png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))

            # 2) Depth holes (missing block inside ROI + endpoint in hole check)
            def _holes_depth(i, hh, ww, kk):
                z, _ = _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50)
                z[100:150, 120:200] = 0.0  # 4000 / 32000 = 12.5% hole inside ROI
                return z

            d_holes = _write_complete_nuc_capture(b / 'holes', n_frames=2, with_arm=False, hw=(h, w), depth_fn=_holes_depth)
            hole_len = LengthReferenceSpec(name='in_hole', p1_uv=(150, 125), p2_uv=p2_uv, patch_radius_px=1, known_length_m=0.10)
            _, m_holes = run_camera_metrology(
                d_holes,
                roi_specs=[roi_rect],
                length_specs=[len_spec, hole_len],
                data_origin='synthetic_fixture',
            )
            rh = m_holes['rois']['tilted_board']
            self.assertAlmostEqual(rh['inspected_hole_fraction'], 4000.0 / 32000.0, places=4)
            self.assertLess(rh['point_to_plane']['raw_plane']['rmse_mm'], 0.01)
            self.assertEqual(m_holes['length_references']['in_hole']['status'], 'endpoint_depth_missing')

            # 3) Outliers (+80 mm spikes on 3% of ROI pixels)
            rng = np.random.default_rng(20261222)
            spike_mask = np.zeros((h, w), dtype=bool)
            roi_us, roi_vs = np.meshgrid(np.arange(60, 260), np.arange(40, 200))
            flat_idx = rng.choice(roi_us.size, size=int(0.03 * roi_us.size), replace=False)
            spike_mask[roi_vs.ravel()[flat_idx], roi_us.ravel()[flat_idx]] = True
            spike_mask[p1_uv[1], p1_uv[0]] = False
            spike_mask[p2_uv[1], p2_uv[0]] = False

            def _outlier_depth(i, hh, ww, kk):
                z, _ = _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50)
                z[spike_mask] += 0.080
                return z

            d_out = _write_complete_nuc_capture(b / 'outliers', n_frames=2, with_arm=False, hw=(h, w), depth_fn=_outlier_depth)
            _, m_out = run_camera_metrology(d_out, roi_specs=[roi_rect], length_specs=[len_spec], data_origin='synthetic_fixture')
            ro = m_out['rois']['tilted_board']
            self.assertGreater(ro['point_to_plane']['raw_plane']['rmse_mm'], 10.0)
            self.assertAlmostEqual(ro['point_to_plane']['robust_inlier_diagnostic']['outlier_fraction'], 0.03, places=3)
            self.assertLess(ro['point_to_plane']['robust_inlier_diagnostic']['inlier_rmse_mm'], 0.01)

            # 4) Uniform +5% scale bias: plane stays 0.00 mm flat, YET 3D length & distance expose +5.0% scale error!
            d_scale = _write_complete_nuc_capture(
                b / 'scale_bias_5pct',
                n_frames=2,
                with_arm=False,
                hw=(h, w),
                depth_fn=lambda i, hh, ww, kk: _tilted_plane_depth_map(hh, ww, kk, tilt_x_deg=25.0, origin_perp_dist_m=0.50, scale_factor=1.05)[0],
            )
            _, m_scale = run_camera_metrology(
                d_scale,
                roi_specs=[roi_rect],
                length_specs=[len_spec],
                data_origin='synthetic_fixture',
            )
            rs = m_scale['rois']['tilted_board']
            ls = m_scale['length_references']['board_diag']
            self.assertLess(rs['point_to_plane']['raw_plane']['rmse_mm'], 0.01)  # flat!
            self.assertAlmostEqual(rs['point_to_plane']['known_origin_distance_comparison']['relative_error_pct'], 5.0, places=2)
            self.assertAlmostEqual(ls['relative_error_pct'], 5.0, places=2)
            self.assertAlmostEqual(ls['implied_scale_factor'], 1.05, places=4)

            # 5) Polygon ROI + no caliper reference -> unmeasured_no_caliper_reference
            poly_roi = PlanarRoiSpec(
                name='poly_patch',
                kind='polygon',
                polygon_uv=((80, 60), (220, 60), (240, 180), (70, 170)),
            )
            no_ref_len = LengthReferenceSpec(name='unreferenced_chord', p1_uv=p1_uv, p2_uv=p2_uv, roi_name='poly_patch', known_length_m=None)
            _, m_poly = run_camera_metrology(d_clean, roi_specs=[poly_roi], length_specs=[no_ref_len], data_origin='synthetic_fixture')
            self.assertEqual(m_poly['rois']['poly_patch']['point_to_plane']['known_origin_distance_comparison']['status'], 'unmeasured_no_physical_reference')
            self.assertEqual(m_poly['length_references']['unreferenced_chord']['scale_error_status'], 'unmeasured_no_caliper_reference')
            self.assertIsNone(m_poly['length_references']['unreferenced_chord']['signed_error_mm'])

    def test_collinear_roi_and_mixed_foreground_background_edge_rejected_without_using_known_length(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)

            # Exact Codex depth-edge fixture: 16x20 image, foreground 0.50 m, corner patch [6:11, 2:7]=0.90 m with [8:11, 4:7]=0.50 m
            # -> around (4, 8) with radius 2 (5x5), 9 pixels are foreground 0.50 m and 16 are background 0.90 m!
            def _codex_edge_depth(i, hh, ww, kk):
                z = np.full((hh, ww), 0.50, dtype=np.float32)
                z[6:11, 2:7] = 0.90
                z[8:11, 4:7] = 0.50
                return z

            d_edge = _write_complete_nuc_capture(b / 'depth_edge', n_frames=2, with_arm=False, hw=(16, 20), depth_fn=_codex_edge_depth)

            # 1) 1-row collinear ROI (rect_uv=(0, 4, 20, 5)) -> MUST be rejected as degenerate_roi_geometry!
            collinear_roi = PlanarRoiSpec(name='line', kind='rect', rect_uv=(0, 4, 20, 5))
            top_plane_roi = PlanarRoiSpec(name='plane', kind='rect', rect_uv=(0, 0, 20, 5))
            _, m_col = run_camera_metrology(d_edge, roi_specs=[collinear_roi], data_origin='synthetic_fixture')
            self.assertEqual(m_col['status'], 'unusable_or_ambiguous')
            self.assertFalse(m_col['all_measurements_reliable'])
            self.assertEqual(m_col['rois']['line']['status'], 'degenerate_roi_geometry')
            self.assertFalse(m_col['rois']['line']['measurement_reliable'])
            self.assertIn('pixel_2d_support_degenerate', m_col['rois']['line']['rejection_reasons'])
            self.assertIn('raw_unreliable_plane_diagnostic', m_col['rois']['line'])

            # 2) Diagonal 1-pixel collinear valid-depth mask -> also rejected!
            def _diag_only_depth(i, hh, ww, kk):
                z = np.zeros((hh, ww), dtype=np.float32)
                for k in range(2, 14):
                    z[k, k] = 0.55
                return z

            d_diag = _write_complete_nuc_capture(b / 'diag_line', n_frames=1, with_arm=False, hw=(16, 20), depth_fn=_diag_only_depth)
            _, m_diag = run_camera_metrology(
                d_diag, roi_specs=[PlanarRoiSpec('diag', rect_uv=(2, 2, 14, 14))], data_origin='synthetic_fixture'
            )
            self.assertEqual(m_diag['rois']['diag']['status'], 'degenerate_roi_geometry')

            # 2b) Two-layer foreground/background ROI (half 0.5 m, half 0.9 m) -> rejected as non-planar/multilayer!
            def _split_depth(i, hh, ww, kk):
                z = np.full((hh, ww), 0.50, dtype=np.float32)
                z[:, ww // 2:] = 0.90
                return z

            d_split = _write_complete_nuc_capture(b / 'split_plane', n_frames=1, with_arm=False, hw=(16, 20), depth_fn=_split_depth)
            _, m_split = run_camera_metrology(
                d_split, roi_specs=[PlanarRoiSpec('split', rect_uv=(2, 2, 18, 14))], data_origin='synthetic_fixture'
            )
            self.assertEqual(m_split['rois']['split']['status'], 'degenerate_roi_geometry')

            # 3) Exact Codex mixed foreground/background 5x5 corner probe: (4,8)->(16,8), radius=2
            #    9 fg (0.5m) + 16 bg (0.9m) -> median 0.9m -> raw 400.1889 mm vs true 9.8361 mm.
            #    Prove rejection NEVER peeks at known_length_m: test with None, true 9.8361 mm, AND decoy 400.1889 mm!
            true_len_m = 12.0 * 0.5 / 610.0
            for known_val in (None, true_len_m, 0.4001889):
                with self.subTest(known_length_m=known_val):
                    l_mix = LengthReferenceSpec(
                        name='edge_r2', p1_uv=(4, 8), p2_uv=(16, 8), roi_name=None,
                        patch_radius_px=2, known_length_m=known_val,
                    )
                    _, m_mix = run_camera_metrology(
                        d_edge, roi_specs=[top_plane_roi], length_specs=[l_mix], data_origin='synthetic_fixture'
                    )
                    self.assertEqual(m_mix['status'], 'unusable_or_ambiguous')
                    lr = m_mix['length_references']['edge_r2']
                    self.assertEqual(lr['status'], 'ambiguous_endpoint_depth_discontinuity')
                    self.assertFalse(lr['measurement_reliable'])
                    self.assertEqual(lr['scale_error_status'], 'unreliable_ambiguous_endpoint_reselect')
                    # Raw measured length and full diagnostic evidence are preserved (no reverse correction!)
                    self.assertAlmostEqual(lr['raw_measured_3d_length_mm'], 400.1889, places=2)
                    self.assertIsNone(lr['signed_error_mm'])
                    self.assertGreater(lr['p1_patch_diagnostic']['patch_z_span_mm'], 390.0)
                    self.assertGreater(lr['p1_patch_diagnostic']['center_vs_median_diff_mm'], 390.0)

            # 4) Even with patch_radius_px=0, an endpoint clicked onto background (3, 8) while attached to plane ROI
            #    MUST be caught by ROI-plane consistency check!
            l_off_plane = LengthReferenceSpec(
                name='off_plane_r0', p1_uv=(3, 8), p2_uv=(16, 8), roi_name='plane', patch_radius_px=0
            )
            _, m_off = run_camera_metrology(
                d_edge, roi_specs=[top_plane_roi], length_specs=[l_off_plane], data_origin='synthetic_fixture'
            )
            self.assertEqual(m_off['status'], 'unusable_or_ambiguous')
            self.assertEqual(m_off['length_references']['off_plane_r0']['status'], 'ambiguous_endpoint_off_roi_plane')
            self.assertIn('p1_off_attached_roi_plane', m_off['length_references']['off_plane_r0']['rejection_reasons'])

            # 5) Clean interior endpoints on 0.50 m plane with patch_radius_px=1 -> status='ok', reliable=True
            l_clean = LengthReferenceSpec(
                name='interior_r1', p1_uv=(10, 2), p2_uv=(16, 2), roi_name='plane',
                patch_radius_px=1, known_length_m=6.0 * 0.5 / 610.0,
            )
            _, m_ok = run_camera_metrology(
                d_edge, roi_specs=[top_plane_roi], length_specs=[l_clean], data_origin='synthetic_fixture'
            )
            self.assertEqual(m_ok['status'], 'ok')
            self.assertTrue(m_ok['all_measurements_reliable'])
            self.assertEqual(m_ok['length_references']['interior_r1']['status'], 'ok')
            self.assertLess(m_ok['length_references']['interior_r1']['abs_error_mm'], 1e-2)

            # 6) Intake verdict + CLI exit code align when metrology is degenerate or ambiguous (exit 3!)
            intake_col = run_real_offline_intake(
                d_edge, data_origin='synthetic_fixture', roi_specs=[collinear_roi], export_pointcloud=False
            )
            self.assertEqual(intake_col['overall_verdict']['status'], 'fail_requested_checks')
            self.assertEqual(intake_col['overall_verdict']['recommended_exit_code'], 3)
            self.assertEqual(intake_col['stage_verdicts']['data_format_audit'], 'passed')
            self.assertEqual(intake_col['stage_verdicts']['camera_metrology'], 'invalid_or_ambiguous')
            self.assertIn('不通过', intake_col['summary_zh'])

            p_cli_col = subprocess.run(
                [
                    sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                    str(d_edge), '--data-origin', 'synthetic_fixture',
                    '--roi', 'line:0,4,20,5', '--no-pointcloud',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_cli_col.returncode, 3, msg=p_cli_col.stdout + p_cli_col.stderr)

    def test_invalid_metrology_requests_rejected_exit3_without_uncaught_exceptions(self) -> None:
        """exp12 第三轮反例：重名 ROI/线段、同像素双端、显式空配置、无效 ROI 引用、仅线段无 ROI 均须退出 3 并给出出错字段。"""
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            d_clean = _write_complete_nuc_capture(b / 'clean', n_frames=2, with_arm=False, hw=(16, 20))

            def _skew(idx, rgb_ts, depth_ts, recv_i, calib_id, ci, arm):
                return rgb_ts, rgb_ts + 61_000_000, recv_i, calib_id, ci, arm

            d_skew = _write_complete_nuc_capture(b / 'skew61', n_frames=2, with_arm=False, hw=(16, 20), mutate_fn=_skew)

            def _cli(cap: Path, extra_args: list[str]) -> tuple[int, dict]:
                p = subprocess.run(
                    [
                        sys.executable, '-B', '-m', 'mobile_manipulator.perception.real_offline_intake',
                        str(cap), '--data-origin', 'synthetic_fixture', *extra_args, '--json-stdout', '--no-pointcloud',
                    ],
                    cwd=str(ROOT), capture_output=True, text=True,
                )
                return p.returncode, json.loads(p.stdout)

            def _cfg(name: str, obj: dict) -> Path:
                p = b / name
                p.write_text(json.dumps(obj), encoding='utf-8')
                return p

            cases = [
                ('dup_roi_cli', ['--roi', 'line:0,4,20,5', '--roi', 'line:0,0,20,5'], 'duplicate_roi_name'),
                ('dup_roi_json_cli', ['--metrology-config', str(_cfg('c1.json', {'rois': [{'name': 'line', 'rect_uv': [0, 4, 20, 5]}]})), '--roi', 'line:0,0,20,5'], 'duplicate_roi_name'),
                ('dup_length', ['--metrology-config', str(_cfg('c2.json', {'rois': [{'name': 'flat', 'rect_uv': [0, 0, 20, 5]}], 'length_references': [{'name': 's', 'p1_uv': [2, 2], 'p2_uv': [16, 2]}, {'name': 's', 'p1_uv': [3, 3], 'p2_uv': [15, 3]}]}))], 'duplicate_length_name'),
                ('same_pixel', ['--metrology-config', str(_cfg('c3.json', {'rois': [{'name': 'flat', 'rect_uv': [0, 0, 20, 5]}], 'length_references': [{'name': 'same', 'p1_uv': [12, 8], 'p2_uv': [12, 8], 'known_length_m': 0.1}]}))], 'identical_endpoints'),
                ('empty_cfg', ['--metrology-config', str(_cfg('c4.json', {}))], 'empty_metrology_request'),
                ('empty_rois', ['--metrology-config', str(_cfg('c5.json', {'rois': []}))], 'empty_metrology_request'),
                ('unknown_roi_ref', ['--metrology-config', str(_cfg('c6.json', {'rois': [{'name': 'flat', 'rect_uv': [0, 0, 20, 5]}], 'length_references': [{'name': 'seg', 'p1_uv': [2, 2], 'p2_uv': [16, 2], 'roi_name': 'nope'}]}))], 'unknown_roi_reference'),
                ('length_without_roi', ['--metrology-config', str(_cfg('c7.json', {'length_references': [{'name': 'seg', 'p1_uv': [2, 2], 'p2_uv': [16, 2]}]}))], 'missing_required_roi'),
            ]
            for label, extra, exp_kind in cases:
                with self.subTest(case=label):
                    rc, rep = _cli(d_clean, extra)
                    self.assertEqual(rc, 3)
                    self.assertEqual(rep['overall_verdict']['status'], 'fail_requested_checks')
                    self.assertEqual(rep['overall_verdict']['recommended_exit_code'], 3)
                    self.assertEqual(rep['stage_verdicts']['camera_metrology'], 'invalid_metrology_request')
                    self.assertEqual(rep['camera_metrology']['status'], 'invalid_metrology_request')
                    kinds = [e['kind'] for e in rep['camera_metrology']['validation_errors']]
                    self.assertIn(exp_kind, kinds)
                    self.assertIn('invalid_metrology_request', rep['summary_zh'])

            # Task A audit failure MUST still block first with exit 2 even when invalid length-only config is passed!
            rc_sk, rep_sk = _cli(d_skew, ['--metrology-config', str(b / 'c7.json')])
            self.assertEqual(rc_sk, 2)
            self.assertEqual(rep_sk['overall_verdict']['status'], 'fail_audit_rejected')
            self.assertEqual(rep_sk['camera_metrology']['status'], 'blocked_by_audit')

            # Truly unrequested optional checks still pass with exit 0
            rc_ok, rep_ok = _cli(d_clean, [])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(rep_ok['camera_metrology']['status'], 'not_requested')


if __name__ == '__main__':
    unittest.main()
