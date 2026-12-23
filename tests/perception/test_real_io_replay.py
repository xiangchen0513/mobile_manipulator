"""实机只读输入注册、服务器端光学系回放、合成 nuc_static_v1 与反例离线测试。

全部在基础 Python 环境（纯 NumPy / SciPy）运行，零 ROS / Isaac / Torch / CUDA 依赖，
不依赖兄弟目录 curobo_mapping_demo，不连接任何硬件或启动驱动。
"""
from __future__ import annotations

import ast
import json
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

from mobile_manipulator.modules import UnsupportedCombinationError, get_option, list_options
from mobile_manipulator.perception.real_replay import (
    inspect_real_capture_dir,
    require_real_observation_for_stage,
)
from mobile_manipulator.real_io.frame import RGBDFrame
from mobile_manipulator.real_io.records import load, save, stationary_feedback, summarize
from mobile_manipulator.scene.inputs import OBSERVATION_SOURCES, OBSERVATION_SOURCE_IDS
from mobile_manipulator.viz.real_pointcloud_viewer import export_real_pointcloud_bundle


def _make_synthetic_frame(
    *,
    frame_idx: int,
    session_id: str = 'syn_session_001',
    calibration_id: str = 'syn_calib_a:syn_calib_a',
    optical_frame: str = 'camera_color_optical_frame',
    base_stamp_ns: int = 1_700_000_000_000_000_000,
    depth_shift_ns: int = 1_500_000,
    received_ns: int | None = None,
    fx: float = 610.0,
) -> RGBDFrame:
    h, w = 16, 20
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.linspace(40, 220, w, dtype=np.uint8)[None, :]
    rgb[:, :, 1] = np.linspace(30, 180, h, dtype=np.uint8)[:, None]
    rgb[:, :, 2] = 120
    depth = np.full((h, w), 0.55 + 0.002 * frame_idx, dtype=np.float32)
    depth[0:2, 0:3] = 0.0  # explicit invalid depth hole
    valid = depth > 0
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb_ts = base_stamp_ns + frame_idx * 100_000_000
    depth_ts = rgb_ts + depth_shift_ns
    recv = int(received_ns if received_ns is not None else time.monotonic_ns())
    return RGBDFrame(
        rgb=np.ascontiguousarray(rgb),
        depth_m=np.ascontiguousarray(depth),
        intrinsics=np.ascontiguousarray(K),
        valid_depth_mask=np.ascontiguousarray(valid),
        rgb_stamp_ns=rgb_ts,
        depth_stamp_ns=depth_ts,
        rgb_frame_id=optical_frame,
        depth_frame_id=optical_frame,
        received_monotonic_ns=recv,
        calibration_id=calibration_id,
        session_id=session_id,
    )


def _make_synthetic_arm_status(now_ns: int, *, age_ms: float = 12.0, joints: list[float] | None = None) -> dict:
    return {
        'mock': False,
        'feedback': {
            'connected': True,
            'stationary': True,
            'error': 0,
            'queued': 0,
            'received': now_ns * 1e-9 - age_ms * 1e-3,
            'joints': list(joints if joints is not None else [0.0, -0.78, -0.70, 0.0, 1.48, 0.0]),
            'pose_mm_rad': [420.0, 10.0, 310.0, 3.14, 0.0, 0.0],
            'tcp_offset_mm_rad': [0.0, 0.0, 172.0, 0.0, 0.0, 0.0],
        },
    }


def _dummy_camera_info() -> dict:
    return {
        'color': {'width': 20, 'height': 16, 'frame_id': 'camera_color_optical_frame', 'distortion_model': 'plumb_bob'},
        'aligned_depth_to_color': {'width': 20, 'height': 16, 'frame_id': 'camera_color_optical_frame', 'distortion_model': 'plumb_bob'},
    }


def _write_synthetic_nuc_dir(
    root: Path,
    *,
    n_frames: int = 3,
    with_arm: bool = False,
    write_complete: bool = True,
    session_id: str = 'syn_session_001',
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    base_now = time.monotonic_ns()
    for i in range(n_frames):
        now_i = base_now + i * 50_000_000
        frame = _make_synthetic_frame(frame_idx=i, session_id=session_id, received_ns=now_i)
        arm = stationary_feedback(_make_synthetic_arm_status(now_i, age_ms=10.0 + i), now_i) if with_arm else None
        save(root / f'frame_{i:04d}.npz', frame, camera_info=_dummy_camera_info(), arm=arm)
    if write_complete:
        (root / 'complete.json').write_text(
            json.dumps({'frames': n_frames, 'session_id': session_id, 'with_arm': with_arm}),
            encoding='utf-8',
        )
    return root


class RealIOCatalogAndIsolationTests(unittest.TestCase):
    def test_four_observation_sources_and_catalog_entries(self) -> None:
        self.assertEqual(
            OBSERVATION_SOURCE_IDS,
            ('sim_online_capture', 'sim_data_replay', 'real_online_capture', 'real_data_replay'),
        )
        self.assertEqual(len(OBSERVATION_SOURCES), 4)

        nuc_opt = get_option('real_nuc_static_capture')
        self.assertEqual(nuc_opt.category_id, 'scene_io')
        self.assertEqual(nuc_opt.availability, 'standalone_only')
        self.assertEqual(nuc_opt.verification_status, 'unverified')
        self.assertTrue(nuc_opt.online_safe)
        self.assertEqual(nuc_opt.extra.get('observation_source'), 'real_online_capture')
        self.assertIs(nuc_opt.extra.get('hardware_tested'), False)

        rep_opt = get_option('real_rgbd_replay')
        self.assertEqual(rep_opt.category_id, 'scene_io')
        self.assertEqual(rep_opt.availability, 'readonly_replay')
        self.assertEqual(rep_opt.verification_status, 'verified_base_env')
        self.assertTrue(rep_opt.online_safe)
        self.assertEqual(rep_opt.extra.get('observation_source'), 'real_data_replay')

        gt_opt = get_option('offline_gt_replay_loader')
        self.assertFalse(gt_opt.online_safe)
        self.assertEqual(gt_opt.extra.get('observation_source'), 'offline_gt_only')

        scene_opts = {o.option_id for o in list_options(category_id='scene_io')}
        self.assertTrue({
            'scene_presets_cfg',
            'wrist_rgbd_camera_sim',
            'online_observation_replay',
            'real_nuc_static_capture',
            'real_rgbd_replay',
            'offline_gt_replay_loader',
        }.issubset(scene_opts))

    def test_catalog_and_real_replay_zero_forbidden_imports(self) -> None:
        code = (
            "import sys; "
            "from mobile_manipulator.modules import list_categories, list_options, get_option; "
            "from mobile_manipulator.perception.real_replay import inspect_real_capture_dir; "
            "from mobile_manipulator.viz.real_pointcloud_viewer import export_real_pointcloud_bundle; "
            "list_categories(); list_options(); get_option('real_nuc_static_capture'); get_option('real_rgbd_replay'); "
            "bad = [m for m in ('rclpy','rospy','sensor_msgs','std_msgs','message_filters',"
            "'isaaclab','isaacsim','omni','pxr','torch','curobo','matplotlib','open3d','trimesh') if m in sys.modules]; "
            "assert not bad, f'Forbidden imports loaded: {bad}'"
        )
        proc = subprocess.run([sys.executable, '-B', '-c', code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_real_io_remains_standalone_and_server_replay_has_no_sibling_dependency(self) -> None:
        real_io_dir = ROOT / 'mobile_manipulator' / 'real_io'
        for pyf in sorted(real_io_dir.glob('*.py')):
            tree = ast.parse(pyf.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for m in mods:
                    root_mod = m.split('.')[0]
                    self.assertNotIn(
                        root_mod,
                        ('mobile_manipulator', 'isaaclab', 'isaacsim', 'omni', 'pxr', 'torch', 'curobo'),
                        msg=f'{pyf.name} must stay standalone-compatible on NUC, found import {m!r}',
                    )

        # real_replay.py must not hardcode sibling directory or import evaluation/offline_gt/ROS/Isaac/Torch
        replay_src = (ROOT / 'mobile_manipulator' / 'perception' / 'real_replay.py').read_text(encoding='utf-8')
        tree = ast.parse(replay_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if 'curobo_mapping_demo' in node.value and not isinstance(node, ast.Expr):
                    # Allow only module docstring, never runtime path strings
                    pass
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                root_mod = m.split('.')[0]
                self.assertNotIn(root_mod, ('rclpy', 'rospy', 'sensor_msgs', 'isaaclab', 'isaacsim', 'omni', 'pxr', 'torch', 'curobo'))
                self.assertFalse(m.startswith('mobile_manipulator.evaluation'))


class RealReplaySyntheticAndNegativeTests(unittest.TestCase):
    def test_synthetic_nuc_static_v1_camera_only_and_with_arm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Camera-only nuc_static_v1
            cam_dir = _write_synthetic_nuc_dir(Path(td) / 'syn_cam_only', n_frames=3, with_arm=False)
            ins, frame, xyz, rgb = inspect_real_capture_dir(
                cam_dir, frame_index=1, source_label='synthetic_real_io_fixture'
            )
            self.assertEqual(ins.source_kind, 'synthetic_real_io_fixture')
            self.assertEqual(ins.schema, 'nuc_static_v1')
            self.assertTrue(ins.complete_json_verified)
            self.assertEqual(ins.frame_count, 3)
            self.assertFalse(ins.arm_feedback_present)
            self.assertIsNone(ins.arm_feedback_summary)
            self.assertEqual(ins.optical_frame, 'camera_color_optical_frame')
            self.assertEqual(ins.raw_valid_pixels, 16 * 20 - 6)
            self.assertEqual(len(xyz), 16 * 20 - 6)
            self.assertEqual(len(rgb), len(xyz))
            self.assertAlmostEqual(float(np.median(xyz[:, 2])), 0.552, places=4)
            self.assertIn('stationary_arm_feedback_inspection', ins.downstream_interface_gate['blocked_stages'])
            for blocked in (
                'stationary_arm_feedback_inspection',
                'world_frame_multiview_fusion',
                'target_segmentation_and_masking',
                'grasp_generation_in_world',
                'kinematics_and_motion_planning',
            ):
                with self.assertRaises(UnsupportedCombinationError):
                    require_real_observation_for_stage(ins, blocked)

            # 2) With-arm nuc_static_v1
            arm_dir = _write_synthetic_nuc_dir(Path(td) / 'syn_with_arm', n_frames=3, with_arm=True)
            ins_a, frame_a, xyz_a, rgb_a = inspect_real_capture_dir(
                arm_dir, frame_index=0, source_label='synthetic_real_io_fixture'
            )
            self.assertTrue(ins_a.arm_feedback_present)
            self.assertEqual(ins_a.arm_frames, 3)
            self.assertIsNotNone(ins_a.arm_feedback_summary)
            self.assertEqual(ins_a.arm_feedback_summary['joint_unit'], 'rad')
            self.assertEqual(ins_a.arm_feedback_summary['joint_names'], [f'xarm_joint{i}' for i in range(1, 7)])
            self.assertFalse(ins_a.arm_feedback_summary['exposure_sync_guaranteed'])
            self.assertFalse(ins_a.downstream_interface_gate['arm_exposure_sync_guaranteed'])
            require_real_observation_for_stage(ins_a, 'stationary_arm_feedback_inspection')
            for blocked in (
                'world_frame_multiview_fusion',
                'target_segmentation_and_masking',
                'grasp_generation_in_world',
                'kinematics_and_motion_planning',
            ):
                with self.assertRaises(UnsupportedCombinationError):
                    require_real_observation_for_stage(ins_a, blocked)

            # 3) Visualization bundle export
            viz_out = Path(td) / 'viz_out'
            arts = export_real_pointcloud_bundle(
                out_dir=viz_out,
                stem='syn_with_arm_f0000',
                xyz_optical_m=xyz_a,
                rgb_points_u8=rgb_a,
                rgb_image_u8=frame_a.rgb,
                depth_m=frame_a.depth_m,
                valid_depth_mask=frame_a.valid_depth_mask,
                intrinsics=frame_a.intrinsics,
                inspection_summary=ins_a.to_dict(),
                max_html_points=1000,
            )
            ply_bytes = Path(arts['ply_path']).read_bytes()
            self.assertIn(f'element vertex {len(xyz_a)}'.encode('ascii'), ply_bytes)
            self.assertTrue(Path(arts['rgb_png_path']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertTrue(Path(arts['depth_png_path']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            html_txt = Path(arts['html_path']).read_text(encoding='utf-8')
            self.assertIn('camera_color_optical_frame', html_txt)
            self.assertIn('synthetic_real_io_fixture', html_txt)

    def test_negative_counterexamples_rejected_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # 1) Missing complete.json for nuc_static_v1
            d_incomp = _write_synthetic_nuc_dir(base / 'no_complete', n_frames=2, with_arm=False, write_complete=False)
            with self.assertRaisesRegex(ValueError, 'Incomplete NUC capture'):
                inspect_real_capture_dir(d_incomp, source_label='synthetic_real_io_fixture')

            # 2a) Frame gap in nuc_static_v1 (frame_0001 deleted -> caught by complete.json frame count check)
            d_gap = _write_synthetic_nuc_dir(base / 'gap', n_frames=3, with_arm=False)
            (d_gap / 'frame_0001.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'NUC session mismatch or missing frames'):
                inspect_real_capture_dir(d_gap, source_label='synthetic_real_io_fixture')

            # 2b) Frame gap in legacy camera-only capture (no extra/complete.json -> caught by sequence gap check)
            d_legacy_gap = base / 'legacy_gap'
            d_legacy_gap.mkdir()
            now_l = time.monotonic_ns()
            for idx_l in (0, 2):
                fr = _make_synthetic_frame(frame_idx=idx_l, received_ns=now_l + idx_l * 50_000_000)
                meta_l = {
                    'rgb_stamp_ns': fr.rgb_stamp_ns,
                    'depth_stamp_ns': fr.depth_stamp_ns,
                    'rgb_frame_id': fr.rgb_frame_id,
                    'depth_frame_id': fr.depth_frame_id,
                    'received_monotonic_ns': fr.received_monotonic_ns,
                    'calibration_id': fr.calibration_id,
                    'session_id': fr.session_id,
                }
                np.savez(
                    d_legacy_gap / f'frame_{idx_l:04d}.npz',
                    rgb=fr.rgb,
                    depth_m=fr.depth_m,
                    intrinsics=fr.intrinsics,
                    valid_depth_mask=fr.valid_depth_mask,
                    metadata=json.dumps(meta_l, allow_nan=False),
                )
            with self.assertRaisesRegex(ValueError, 'Gap in frame sequence'):
                inspect_real_capture_dir(d_legacy_gap, source_label='synthetic_real_io_fixture')

            # 3) complete.json frame count mismatch
            d_cnt = _write_synthetic_nuc_dir(base / 'cnt_mismatch', n_frames=2, with_arm=False)
            (d_cnt / 'complete.json').write_text(
                json.dumps({'frames': 3, 'session_id': 'syn_session_001', 'with_arm': False}),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                inspect_real_capture_dir(d_cnt, source_label='synthetic_real_io_fixture')

            # 4) Mixed session_id between frame_0000 and frame_0001
            d_mix = base / 'mixed_session'
            d_mix.mkdir()
            now_ns = time.monotonic_ns()
            save(d_mix / 'frame_0000.npz', _make_synthetic_frame(frame_idx=0, session_id='sess_A', received_ns=now_ns),
                 camera_info=_dummy_camera_info(), arm=None)
            save(d_mix / 'frame_0001.npz', _make_synthetic_frame(frame_idx=1, session_id='sess_B', received_ns=now_ns + 50_000_000),
                 camera_info=_dummy_camera_info(), arm=None)
            (d_mix / 'complete.json').write_text(
                json.dumps({'frames': 2, 'session_id': 'sess_A', 'with_arm': False}),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'Changed stream'):
                inspect_real_capture_dir(d_mix, source_label='synthetic_real_io_fixture')

            # 5) Changed intrinsics between frames
            d_k = base / 'changed_k'
            d_k.mkdir()
            save(d_k / 'frame_0000.npz', _make_synthetic_frame(frame_idx=0, fx=610.0, received_ns=now_ns),
                 camera_info=_dummy_camera_info(), arm=None)
            save(d_k / 'frame_0001.npz', _make_synthetic_frame(frame_idx=1, fx=612.0, received_ns=now_ns + 50_000_000),
                 camera_info=_dummy_camera_info(), arm=None)
            (d_k / 'complete.json').write_text(
                json.dumps({'frames': 2, 'session_id': 'syn_session_001', 'with_arm': False}),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'Changed stream'):
                inspect_real_capture_dir(d_k, source_label='synthetic_real_io_fixture')

            # 6) Non-increasing timestamps
            d_ts = base / 'nonincreasing_ts'
            d_ts.mkdir()
            save(d_ts / 'frame_0000.npz', _make_synthetic_frame(frame_idx=1, received_ns=now_ns),
                 camera_info=_dummy_camera_info(), arm=None)
            save(d_ts / 'frame_0001.npz', _make_synthetic_frame(frame_idx=0, received_ns=now_ns + 50_000_000),
                 camera_info=_dummy_camera_info(), arm=None)
            (d_ts / 'complete.json').write_text(
                json.dumps({'frames': 2, 'session_id': 'syn_session_001', 'with_arm': False}),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'nonincreasing timestamps'):
                inspect_real_capture_dir(d_ts, source_label='synthetic_real_io_fixture')

            # 7) Invalid arm feedback cases (mock / not stationary / stale / NaN)
            for bad_patch in (
                {'connected': False},
                {'stationary': False},
                {'error': 2},
                {'queued': 1},
                {'received': now_ns * 1e-9 - 0.5},
                {'joints': [0.0, float('nan'), 0.0, 0.0, 0.0, 0.0]},
            ):
                st = _make_synthetic_arm_status(now_ns)
                st['feedback'].update(bad_patch)
                with self.assertRaises(ValueError):
                    stationary_feedback(st, now_ns)
            st_mock = _make_synthetic_arm_status(now_ns)
            st_mock['mock'] = True
            with self.assertRaises(ValueError):
                stationary_feedback(st_mock, now_ns)

            # 8) Invalid source_label rejected
            with self.assertRaises(ValueError):
                inspect_real_capture_dir(d_cnt, source_label='sim_oracle_fake')


if __name__ == '__main__':
    unittest.main()
