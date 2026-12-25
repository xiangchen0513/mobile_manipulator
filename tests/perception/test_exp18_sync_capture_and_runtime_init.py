"""exp18 / 18A 定向单元测试：Codex 同步采集反例闭环、NPZ 回读防篡改贯通、RuntimeOptions.initial_arm_q 与模拟运行时全流程。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP18_DIR = ROOT / 'launch/experiments/exp18_sync_observation'
if str(EXP18_DIR) not in sys.path:
    sys.path.insert(0, str(EXP18_DIR))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    build_planning_input_provenance,
    load_replay_frame_readonly,
    run_single_scene_offline_replay,
)
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    get_cached_robot_geometry_and_camera_extrinsic,
)
from mobile_manipulator.perception.sync_capture import (
    LEFT_FINGER_JOINT_NAME,
    RIGHT_FINGER_JOINT_NAME,
    SYNC_OBSERVATION_SCHEMA,
    SyncCaptureConfig,
    save_synchronized_frame_npz,
    validate_synchronized_frame_bundle,
    verify_synchronized_frame_npz_roundtrip,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    STATUS_INPUT_INVALID,
    STATUS_LIMITED_OFFLINE_PASS,
)
from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD


def _make_valid_sync_inputs(
    *,
    q_rad: np.ndarray | None = None,
    base_pose_w: tuple[float, float, float] = (0.28, 0.0, 0.0),
    step: int = 120,
    frame_id: int = 5,
    reset_gen: int = 0,
    camera_epoch: int = 1,
    rgb_seed: int = 10,
) -> tuple[SimpleNamespace, dict, dict]:
    val, T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()
    q = (
        np.asarray(q_rad, dtype=np.float64).reshape(6)
        if q_rad is not None
        else np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64)
    )
    T_wo = val.link6_world_pose(base_pose_w, q) @ T_l6_opt
    dt = 1.0 / 120.0
    ts = step * dt
    H, W = 48, 64
    rng = np.random.default_rng(rgb_seed)
    rgb = rng.integers(30, 220, size=(H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 0.55, dtype=np.float32)
    vd = np.ones((H, W), dtype=bool)
    K = np.array([[610.5065, 0.0, 32.0], [0.0, 610.5065, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    frame = SimpleNamespace(
        rgb=rgb,
        depth_m=depth,
        valid_depth=vd,
        K=K,
        T_world_optical=T_wo,
        timestamp_sim_s=ts,
        frame_id=frame_id,
        reset_generation=reset_gen,
        camera_epoch=camera_epoch,
        robot_q_at_capture=q.copy(),
    )
    q_xyzw = Rotation.from_euler('z', float(base_pose_w[2])).as_quat()
    quat_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    state = {
        'timestamp_sim_s': ts,
        'reset_generation': reset_gen,
        'valid': True,
        'ready': True,
        'arm_joint_names': list(ARM_CONTROL_CFG.joint_names),
        'arm_q': q.tolist(),
        'arm_qd': [0.0] * 6,
        'arm_target': q.tolist(),
        'arm_command_state': 'HOLD',
        'base_position_world_m': [float(base_pose_w[0]), float(base_pose_w[1]), 0.03],
        'base_quaternion_wxyz': quat_wxyz,
        'gripper_actual': 1.0,
        'joint_names': [*ARM_CONTROL_CFG.joint_names, LEFT_FINGER_JOINT_NAME, RIGHT_FINGER_JOINT_NAME],
        'joint_position': [*q.tolist(), PARALLEL_FINGER_Q_MAX_M, PARALLEL_FINGER_Q_MAX_M],
        'contact_safety': {'state': 'NORMAL'},
    }
    body_poses = val._robot_body_poses(base_pose_w, q, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M)
    return frame, state, body_poses


def _make_free_workspace_grid() -> UniformESDFGrid:
    shape_xyz = (44, 44, 44)
    obs = np.ones(shape_xyz, dtype=bool)
    esdf = np.full(shape_xyz, 0.80, dtype=np.float32)
    return UniformESDFGrid(
        name='free_ws_18a',
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=0.05,
        center_pose_wxyz=(0.55, 0.0, 0.45, 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        backend_name='synthetic_analytical',
        backend_version='unit_test',
        data_source='exp18_unit_test',
        backend_known_mask=obs.copy(),
        camera_observed_mask=obs.copy(),
        metadata={'robot_body_mask_applied': True, 'robot_excluded_pixels_total': 0},
    )


class TestExp18ASyncCaptureCounterexamples(unittest.TestCase):
    """18A-1：复现并闭环拦截 Codex exp17 复核发现的全部 4 类采集漏洞，同时保留 6 类基础拦截。"""

    def test_codex_four_counterexamples_all_rejected(self) -> None:
        # 基准正例必须全部通过
        fr0, st0, bp0 = _make_valid_sync_inputs()
        ok_b = validate_synchronized_frame_bundle(frame=fr0, robot_state=st0, read_step=120, body_poses_world=bp0)
        self.assertTrue(ok_b['time_pose_sync_verified'])
        self.assertTrue(ok_b['observation_usable'])
        self.assertTrue(ok_b['sync_verified'])
        self.assertTrue(ok_b['eligible_as_trusted_planning_start'])

        # 反例 1a：valid=False 必须拒绝可信起点
        fr, st, bp = _make_valid_sync_inputs()
        st['valid'] = False
        b = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
        self.assertFalse(b['eligible_as_trusted_planning_start'])
        self.assertTrue(any('robot_state_not_valid' in e for e in b['planning_start_blockers']))

        # 反例 1b：ready=False 必须拒绝可信起点
        fr, st, bp = _make_valid_sync_inputs()
        st['ready'] = False
        b = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
        self.assertFalse(b['eligible_as_trusted_planning_start'])
        self.assertTrue(any('robot_state_not_ready' in e for e in b['planning_start_blockers']))

        # 反例 2a：contact_safety=None 必须拒绝可信起点
        fr, st, bp = _make_valid_sync_inputs()
        st['contact_safety'] = None
        b = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
        self.assertFalse(b['eligible_as_trusted_planning_start'])
        self.assertTrue(any('contact_safety_missing' in e for e in b['planning_start_blockers']))

        # 反例 2b：contact_safety={'state': 'UNKNOWN'} 必须拒绝可信起点（仅显式 NORMAL 可用）
        fr, st, bp = _make_valid_sync_inputs()
        st['contact_safety'] = {'state': 'UNKNOWN'}
        b = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
        self.assertFalse(b['eligible_as_trusted_planning_start'])
        self.assertTrue(any('contact_safety_not_explicit_normal' in e for e in b['planning_start_blockers']))

        # 反例 2c：contact_safety={'state': 'STOP'} 必须同时阻断同步与起点
        fr, st, bp = _make_valid_sync_inputs()
        st['contact_safety'] = {'state': 'STOP'}
        b = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
        self.assertFalse(b['sync_verified'])
        self.assertFalse(b['eligible_as_trusted_planning_start'])

        # 反例 3：valid_depth 全 False — 时间同步与观测可用性显式分离，空深度禁入可信主线！
        fr, st, bp = _make_valid_sync_inputs()
        fr.valid_depth[:] = False
        b = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
        self.assertTrue(b['time_pose_sync_verified'])
        self.assertFalse(b['observation_usable'])
        self.assertFalse(b['sync_verified'])
        self.assertFalse(b['eligible_as_trusted_planning_start'])
        self.assertTrue(any('empty_or_insufficient_valid_depth' in e for e in b['observation_errors']))

        # 反例 4：采样/读取时刻为 NaN、+Inf、-Inf — 不抛 ValueError/OverflowError，给出可归档拒绝原因！
        for bad_ts in (float('nan'), float('inf'), float('-inf')):
            fr, st, bp = _make_valid_sync_inputs()
            fr.timestamp_sim_s = bad_ts
            b1 = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
            self.assertFalse(b1['time_pose_sync_verified'])
            self.assertFalse(b1['sync_verified'])
            self.assertFalse(b1['eligible_as_trusted_planning_start'])
            self.assertIsNone(b1['sync_meta']['sample_step'])
            self.assertTrue(any('nonfinite_sample_timestamp' in e for e in b1['time_pose_sync_errors']))

            fr, st, bp = _make_valid_sync_inputs()
            st['timestamp_sim_s'] = bad_ts
            b2 = validate_synchronized_frame_bundle(frame=fr, robot_state=st, read_step=120, body_poses_world=bp)
            self.assertFalse(b2['time_pose_sync_verified'])
            self.assertFalse(b2['sync_verified'])
            self.assertFalse(b2['eligible_as_trusted_planning_start'])
            self.assertTrue(any('nonfinite_read_timestamp' in e for e in b2['time_pose_sync_errors']))


class TestExp18ANpzRoundtripAndRealDownstreamPaths(unittest.TestCase):
    """18A-2：NPZ 落盘回读强绑定 + 单字段篡改/换帧元数据/缺同步/失败改成功贯通真实候选、建图与规划核验入口。"""

    def test_save_reload_tamper_swap_missing_and_fake_pass_through_real_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(prefix='exp18_rt_') as td:
            td_p = Path(td)
            q_f0 = np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64)
            q_o = np.deg2rad(np.array([25.0, -30.0, -65.0, -25.0, 40.0, 20.0], dtype=np.float64))

            fr0, st0, bp0 = _make_valid_sync_inputs(q_rad=q_f0, step=120, frame_id=5, rgb_seed=11)
            b0 = validate_synchronized_frame_bundle(frame=fr0, robot_state=st0, read_step=120, body_poses_world=bp0)
            p_f0 = save_synchronized_frame_npz(b0, td_p / 'F0.npz')

            fr1, st1, bp1 = _make_valid_sync_inputs(q_rad=q_o, step=240, frame_id=9, rgb_seed=22)
            b1 = validate_synchronized_frame_bundle(
                frame=fr1, robot_state=st1, read_step=240, body_poses_world=bp1, prev_frame_meta=b0['sync_meta'],
            )
            p_o = save_synchronized_frame_npz(b1, td_p / 'O.npz')

            # 正例回读并贯通真实 run_single_scene_offline_replay -> 绑定 -> 轨迹独立核验
            loaded_f0 = load_replay_frame_readonly(p_f0, view_name='SV_front_mid', frame_id='f0_sync', require_synchronized_frame=True)
            self.assertEqual(loaded_f0['frame_format'], SYNC_OBSERVATION_SCHEMA)
            self.assertTrue(loaded_f0['sync_roundtrip_verified'])
            self.assertTrue(loaded_f0['sync_verified'])
            self.assertTrue(loaded_f0['eligible_as_trusted_planning_start'])
            self.assertEqual(loaded_f0['derived_gripper_capture_state'].source, 'measured')

            H, W = loaded_f0['depth_m'].shape
            pmask = np.zeros((H, W), dtype=bool)
            pmask[12:36, 16:48] = True
            pred_ok = {
                'exists': True,
                'file_path': str(td_p / 'pred_f0.npz'),
                'file_sha256': 'd' * 64,
                'pred_target_mask': pmask,
                'pred_meta': {
                    'frame_id': 'f0_sync',
                    'target_class': 'mug',
                    'match_mode': 'broad',
                    'backend': 'yoloe_text_seg',
                    'target_found': True,
                    'match_status': 'detected_single',
                    'n_dedup_matched': 1,
                },
                'aux_record': None,
            }
            T_proxy = np.eye(4, dtype=np.float64)
            T_proxy[:3, 3] = np.array([1.05, 0.0, 0.55], dtype=np.float64)
            proxy = {'shape': 'cuboid', 'size_xyz': [0.06, 0.06, 0.08], 'world_pose_4x4': T_proxy.tolist()}
            g_free = _make_free_workspace_grid()

            pre_run = run_single_scene_offline_replay(
                scene_id='18a_pos',
                target_class='mug',
                expected_match_mode='broad',
                frame_inputs=[{'frame': loaded_f0, 'prediction': pred_ok}],
                static_fixture_shapes=[],
                floor_z_m=0.50,
                gripper_state=GripperCaptureState(source='unknown', opening_m=None),  # 应自动采用同步实测开度
                esdf_maps={'b2': g_free},
                predicted_target_proxy=proxy,
                trajectories_to_verify=[],
            )
            self.assertTrue(pre_run['perception_passed_any'])
            self.assertTrue(pre_run['env_depth_integration_allowed_any'])
            self.assertEqual(pre_run['per_frame'][0]['gripper_capture_state_used']['source'], 'measured')
            t_pts = pre_run['_runtime_artifacts'][0]['validation']['target_points_w']
            q_end = q_f0.copy()
            q_end[0] += 0.05
            prov = build_planning_input_provenance(
                frame_reports=pre_run['per_frame'],
                latest_frame=loaded_f0,
                gripper_state=loaded_f0['derived_gripper_capture_state'],
                target_points_w=t_pts,
                predicted_target_proxy=proxy,
                map_meta=pre_run['maps_meta']['b2'],
                candidate_id='c0',
                candidate_source_method='edgegrasp_std',
                eef_pregrasp_pos_w=np.array([0.80, 0.0, 0.60]),
                eef_R_w=np.eye(3),
                pregrasp_opening_m=0.060,
                generation_role='fresh_replan',
            )
            traj_ok = {
                'file_path': str(td_p / 'traj.npz'),
                'file_sha256': 'e' * 64,
                'q_traj_rad': np.vstack([q_f0, q_end]),
                'q_start_rad': q_f0.copy(),
                'base_pose_w': loaded_f0['base_pose_w'],
                'eef_pregrasp_pos_w': np.array([0.80, 0.0, 0.60]),
                'eef_R_w': np.eye(3),
                'pregrasp_opening_m': 0.060,
                'planner_success': True,
                'provenance': prov,
            }
            pos_res = run_single_scene_offline_replay(
                scene_id='18a_pos',
                target_class='mug',
                expected_match_mode='broad',
                frame_inputs=[{'frame': loaded_f0, 'prediction': pred_ok}],
                static_fixture_shapes=[],
                floor_z_m=0.50,
                gripper_state=GripperCaptureState(source='unknown', opening_m=None),
                esdf_maps={'b2': g_free},
                predicted_target_proxy=proxy,
                trajectories_to_verify=[{'trajectory_id': 't_pos', 'map_key': 'b2', 'trajectory': traj_ok}],
            )
            self.assertEqual(pos_res['trajectories'][0]['independent_verification_status'], STATUS_LIMITED_OFFLINE_PASS)
            self.assertTrue(pos_res['trajectories'][0]['data_matched'])

            # 辅助函数：修改已存 NPZ 某一项并运行真实下游管线确认全线阻断！
            def _assert_corrupted_blocked(npz_path: Path, expected_err_sub: str) -> None:
                fr_bad = load_replay_frame_readonly(npz_path, view_name='SV_front_mid', frame_id='f0_sync', require_synchronized_frame=True)
                self.assertFalse(fr_bad['sync_roundtrip_verified'], msg=f'Should fail roundtrip: {npz_path}')
                self.assertFalse(fr_bad['eligible_as_trusted_planning_start'])
                all_errs = fr_bad['sync_roundtrip']['roundtrip_errors'] + fr_bad['sync_roundtrip']['recomputed_errors']
                self.assertTrue(any(expected_err_sub in e for e in all_errs), msg=f'{expected_err_sub} not in {all_errs}')
                rep_bad = run_single_scene_offline_replay(
                    scene_id='18a_neg',
                    target_class='mug',
                    expected_match_mode='broad',
                    frame_inputs=[{'frame': fr_bad, 'prediction': pred_ok}],
                    static_fixture_shapes=[],
                    floor_z_m=0.50,
                    gripper_state=GripperCaptureState(source='unknown', opening_m=None),
                    esdf_maps={'b2': g_free},
                    predicted_target_proxy=proxy,
                    trajectories_to_verify=[{'trajectory_id': 't_bad', 'map_key': 'b2', 'trajectory': traj_ok}],
                )
                self.assertFalse(rep_bad['perception_passed_any'])
                self.assertFalse(rep_bad['env_depth_integration_allowed_any'])
                self.assertEqual(rep_bad['target_3d_points_after_robot_filter'], 0)
                self.assertEqual(rep_bad['trajectories'][0]['independent_verification_status'], STATUS_INPUT_INVALID)
                self.assertFalse(rep_bad['trajectories'][0]['data_matched'])

            with np.load(p_f0, allow_pickle=False) as z0:
                d0 = {k: z0[k].copy() for k in z0.files}
            with np.load(p_o, allow_pickle=False) as z1:
                d1 = {k: z1[k].copy() for k in z1.files}

            # 负例 A：篡改单个字段（actual_base_pose_w 偏 2 mm）
            d_tamper = deepcopy(d0)
            d_tamper['actual_base_pose_w'][0] += 0.002
            p_tamper = td_p / 'tamper_base.npz'
            np.savez_compressed(p_tamper, **d_tamper)
            _assert_corrupted_blocked(p_tamper, 'npz_array_hash_mismatch(actual_base_pose_w)')

            # 负例 B：交换两帧元数据（F0 数组配 O 的 sync_meta_json）
            d_swap = deepcopy(d0)
            d_swap['sync_meta_json'] = d1['sync_meta_json'].copy()
            p_swap = td_p / 'swap_meta.npz'
            np.savez_compressed(p_swap, **d_swap)
            _assert_corrupted_blocked(p_swap, 'npz_array_hash_mismatch')

            # 负例 C：丢失同步信息（删除 sync_meta_json）
            d_lost = {k: v for k, v in d0.items() if k != 'sync_meta_json'}
            p_lost = td_p / 'lost_sync.npz'
            np.savez_compressed(p_lost, **d_lost)
            _assert_corrupted_blocked(p_lost, 'missing_sync_meta_json')

            # 负例 D：把失败帧（valid=False）强行改写布尔字段为 True（甚至重算 sync_record_sha256！）仍须被重算捕获！
            fr_fail, st_fail, bp_fail = _make_valid_sync_inputs(q_rad=q_f0, step=120, frame_id=5)
            st_fail['valid'] = False
            b_fail = validate_synchronized_frame_bundle(frame=fr_fail, robot_state=st_fail, read_step=120, body_poses_world=bp_fail)
            self.assertFalse(b_fail['eligible_as_trusted_planning_start'])
            p_fail_raw = save_synchronized_frame_npz(b_fail, td_p / 'fail_raw.npz')
            with np.load(p_fail_raw, allow_pickle=False) as zf:
                df = {k: zf[k].copy() for k in zf.files}
            meta_forged = json.loads(str(df['sync_meta_json'].item()))
            meta_forged['eligible_as_trusted_planning_start'] = True
            meta_forged['planning_start_blockers'] = []
            # 故意重算外层哈希模拟“聪明篡改”，验证独立重跑 validate_synchronized_frame_bundle 必拦！
            meta_no_h = {k: v for k, v in meta_forged.items() if k != 'sync_record_sha256'}
            meta_forged['sync_record_sha256'] = hashlib.sha256(
                json.dumps(meta_no_h, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
            ).hexdigest()
            df['sync_meta_json'] = np.array(json.dumps(meta_forged))
            p_forged = td_p / 'forged_pass.npz'
            np.savez_compressed(p_forged, **df)
            _assert_corrupted_blocked(p_forged, 'recomputed_verdict_mismatch')

            # 旧格式兼容：无同步标记的旧回放 NPZ 保持历史证据等级，不被冒充为同步帧
            p_legacy = td_p / 'legacy.npz'
            np.savez_compressed(
                p_legacy,
                rgb=d0['rgb'],
                depth_m=d0['depth_m'],
                valid_depth=d0['valid_depth'],
                K=d0['K'],
                T_world_optical=d0['T_world_optical'],
                q_view_actual=d0['q_view_actual'],
                base_pose_w=d0['base_pose_w'],
            )
            fr_leg = load_replay_frame_readonly(p_legacy, view_name='SV_front_mid', frame_id='legacy_0', require_synchronized_frame=False)
            self.assertEqual(fr_leg['frame_format'], 'legacy_historical_replay')
            self.assertEqual(fr_leg['historical_evidence_tier'], 'legacy_unverified_sync')
            self.assertFalse(fr_leg['sync_roundtrip_verified'])


class _FakeTensor:
    """轻量 numpy-backed 张量桩，用于在无 torch 的基础 CPU 环境下运行真实 arm_state.py 与 runtime.py。"""

    def __init__(self, data, dtype=np.float32, device='cpu'):
        self._arr = np.array(data, dtype=dtype, copy=True)
        self.dtype = self._arr.dtype
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    def __len__(self):
        return len(self._arr)

    def __getitem__(self, idx):
        if isinstance(idx, _FakeTensor):
            idx = idx._arr
        elif isinstance(idx, tuple):
            idx = tuple(x._arr if isinstance(x, _FakeTensor) else x for x in idx)
        res = self._arr[idx]
        return _FakeTensor(res, dtype=self.dtype, device=self.device) if isinstance(res, np.ndarray) else res

    def __setitem__(self, idx, val):
        if isinstance(idx, _FakeTensor):
            idx = idx._arr
        elif isinstance(idx, tuple):
            idx = tuple(x._arr if isinstance(x, _FakeTensor) else x for x in idx)
        v = val._arr if isinstance(val, _FakeTensor) else val
        self._arr[idx] = v

    def clone(self):
        return _FakeTensor(self._arr.copy(), dtype=self.dtype, device=self.device)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr.copy()

    def tolist(self):
        return self._arr.tolist()

    def to(self, device=None, dtype=None):
        dt = dtype if dtype is not None else self.dtype
        return _FakeTensor(self._arr.astype(dt), dtype=dt, device=device or self.device)

    def double(self):
        return _FakeTensor(self._arr.astype(np.float64), dtype=np.float64, device=self.device)

    def expand(self, *sizes):
        sh = list(sizes)
        for i, s in enumerate(sh):
            if s == -1:
                sh[i] = self._arr.shape[i - (len(sh) - self._arr.ndim)]
        return _FakeTensor(np.broadcast_to(self._arr, tuple(sh)).copy(), dtype=self.dtype, device=self.device)

    def unique(self):
        return _FakeTensor(np.unique(self._arr), dtype=self.dtype, device=self.device)

    def abs(self):
        return _FakeTensor(np.abs(self._arr), dtype=self.dtype, device=self.device)

    def max(self):
        return float(np.max(self._arr))

    def any(self):
        return bool(np.any(self._arr))

    def __sub__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - o, dtype=np.result_type(self._arr, o), device=self.device)

    def __lt__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr < o, dtype=bool, device=self.device)

    def __ge__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr >= o, dtype=bool, device=self.device)

    def __or__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr | o, dtype=bool, device=self.device)


def _make_fake_torch_module() -> ModuleType:
    m = ModuleType('torch')
    m.float32 = np.float32
    m.float64 = np.float64
    m.long = np.int64
    m.Tensor = _FakeTensor
    m.tensor = lambda data, dtype=None, device='cpu': _FakeTensor(data, dtype=(dtype or np.float32), device=device)
    m.as_tensor = lambda data, dtype=None, device='cpu': _FakeTensor(data, dtype=(dtype or np.asarray(data).dtype), device=device)
    m.zeros_like = lambda t: _FakeTensor(np.zeros_like(t._arr), dtype=t.dtype, device=t.device)
    m.arange = lambda n, device='cpu': _FakeTensor(np.arange(n, dtype=np.int64), dtype=np.int64, device=device)
    m.allclose = lambda a, b, atol=1e-8, rtol=1e-5: bool(np.allclose(a._arr, b._arr, atol=atol, rtol=rtol))
    m.equal = lambda a, b: bool(np.array_equal(a._arr, b._arr))
    m.abs = lambda a: a.abs()
    return m


class TestExp18ARuntimeInitialArmQAndMockObservation(unittest.TestCase):
    """18A-3 & 18A-4：验证真实 runtime.py initial_arm_q（默认/合法/非法/防污染/arm_state 复用）及模拟运行时全流程。"""

    def test_runtime_initial_arm_q_validation_isolation_and_arm_state_reuse(self) -> None:
        fake_torch = _make_fake_torch_module()

        @dataclass
        class _FakeInitState:
            pos: tuple = (0.0, 0.0, 0.03)
            rot: tuple = (1.0, 0.0, 0.0, 0.0)
            joint_pos: dict = None
            joint_vel: dict = None

            def copy(self):
                return deepcopy(self)

        @dataclass
        class _FakeArticCfg:
            prim_path: str = '/World/Robot'
            spawn: object = None
            init_state: _FakeInitState = None
            soft_joint_pos_limit_factor: float = 1.0
            actuators: dict = None

            def copy(self):
                return deepcopy(self)

        _FakeArticCfg.InitialStateCfg = _FakeInitState

        fake_isaaclab = ModuleType('isaaclab')
        fake_assets = ModuleType('isaaclab.assets')
        fake_assets.Articulation = object
        fake_assets.ArticulationCfg = _FakeArticCfg
        fake_assets.RigidObject = object
        fake_assets.RigidObjectCfg = _FakeArticCfg
        fake_actuators = ModuleType('isaaclab.actuators')
        fake_actuators.ImplicitActuatorCfg = lambda **kw: SimpleNamespace(**kw)
        fake_sim = ModuleType('isaaclab.sim')
        fake_sim.UsdFileCfg = lambda **kw: SimpleNamespace(**kw)
        fake_utils = ModuleType('isaaclab.utils')
        fake_utils_math = ModuleType('isaaclab.utils.math')
        fake_utils_math.quat_apply_yaw = lambda q, v: v
        fake_carb = ModuleType('carb')
        fake_carb_set = ModuleType('carb.settings')
        fake_omni = ModuleType('omni')
        fake_omni_physx = ModuleType('omni.physx')
        fake_pxr = ModuleType('pxr')
        for attr in ('Usd', 'UsdGeom', 'UsdPhysics', 'UsdShade', 'PhysxSchema', 'PhysicsSchemaTools', 'Gf', 'Sdf', 'Vt'):
            setattr(fake_pxr, attr, object)
        fake_isaacsim = ModuleType('isaacsim')
        fake_isaacsim_core = ModuleType('isaacsim.core')
        fake_isaacsim_api = ModuleType('isaacsim.core.api')
        fake_isaacsim_obj = ModuleType('isaacsim.core.api.objects')
        fake_isaacsim_obj.GroundPlane = object

        stubs = {
            'torch': fake_torch,
            'carb': fake_carb, 'carb.settings': fake_carb_set,
            'omni': fake_omni, 'omni.physx': fake_omni_physx,
            'pxr': fake_pxr,
            'isaacsim': fake_isaacsim, 'isaacsim.core': fake_isaacsim_core,
            'isaacsim.core.api': fake_isaacsim_api, 'isaacsim.core.api.objects': fake_isaacsim_obj,
            'isaaclab': fake_isaaclab, 'isaaclab.assets': fake_assets,
            'isaaclab.actuators': fake_actuators, 'isaaclab.sim': fake_sim,
            'isaaclab.utils': fake_utils, 'isaaclab.utils.math': fake_utils_math,
        }
        mods_to_clear = [
            'mobile_manipulator.sim.runtime',
            'mobile_manipulator.control.arm_state',
            'mobile_manipulator.assets.mobile_manipulator_cfg',
            'mobile_manipulator.assets',
        ]
        saved_mods = {m: sys.modules.pop(m, None) for m in mods_to_clear}
        try:
            with patch.dict(sys.modules, stubs):
                rt_mod = importlib.import_module('mobile_manipulator.sim.runtime')
                arm_state_mod = importlib.import_module('mobile_manipulator.control.arm_state')
                mm_cfg_mod = importlib.import_module('mobile_manipulator.assets.mobile_manipulator_cfg')

                # 1) 默认值 None 必须保持原 ARM_CONTROL_CFG 与全局配置
                global_q_before = tuple(ARM_CONTROL_CFG.initial_joint_pos)
                global_dict_before = dict(mm_cfg_mod.MOBILE_MANIPULATOR_CFG.init_state.joint_pos)
                cfg_def = rt_mod._resolve_instance_arm_control_cfg(None)
                self.assertIs(cfg_def, ARM_CONTROL_CFG)
                opts_def = rt_mod.RuntimeOptions(device='cpu', gripper_type='parallel')
                self.assertIsNone(opts_def.initial_arm_q)

                # 2) 合法舒适初态 SV_front_mid -> 返回私有副本且不污染全局配置与夹爪初值
                q_legal = tuple(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'])
                cfg_custom = rt_mod._resolve_instance_arm_control_cfg(q_legal)
                self.assertIsNot(cfg_custom, ARM_CONTROL_CFG)
                self.assertEqual(cfg_custom.initial_joint_pos, q_legal)
                self.assertEqual(tuple(ARM_CONTROL_CFG.initial_joint_pos), global_q_before)

                rcfg_custom = rt_mod._build_instance_robot_cfg('parallel', cfg_custom)
                rcfg_default = rt_mod._build_instance_robot_cfg('parallel', cfg_def)
                for jn, qv in zip(ARM_CONTROL_CFG.joint_names, q_legal):
                    self.assertAlmostEqual(rcfg_custom.init_state.joint_pos[jn], qv, places=7)
                    self.assertAlmostEqual(rcfg_default.init_state.joint_pos[jn], ARM_CONTROL_CFG.initial_joint_pos_dict[jn], places=7)
                # 夹爪初值保持全开 0.043 m 不被改动
                self.assertAlmostEqual(rcfg_custom.init_state.joint_pos[LEFT_FINGER_JOINT_NAME], PARALLEL_FINGER_Q_MAX_M, places=6)
                self.assertEqual(dict(mm_cfg_mod.MOBILE_MANIPULATOR_CFG.init_state.joint_pos), global_dict_before)

                # 3) 真实复用冻结 apply_configured_arm_initial_state() 校验默认缓冲/PhysX位置/零初速/保持目标
                all_jnames = list(rcfg_custom.init_state.joint_pos.keys())
                init_vec = [rcfg_custom.init_state.joint_pos[n] for n in all_jnames]

                class _FakePhysxView:
                    def __init__(self, q_init):
                        self._pos = fake_torch.tensor([q_init], dtype=np.float32)
                        self._vel = fake_torch.zeros_like(self._pos)
                        self._tgt = fake_torch.zeros_like(self._pos)
                    def get_dof_positions(self): return self._pos.clone()
                    def get_dof_velocities(self): return self._vel.clone()
                    def get_dof_position_targets(self): return self._tgt.clone()

                class _FakeArticulation:
                    def __init__(self, jnames, q_init):
                        self.is_initialized = True
                        self.num_instances = 1
                        self.device = 'cpu'
                        self.joint_names = list(jnames)
                        self.root_physx_view = _FakePhysxView(q_init)
                        self.data = SimpleNamespace(
                            default_joint_pos=fake_torch.tensor([q_init], dtype=np.float32),
                            joint_pos=fake_torch.tensor([q_init], dtype=np.float32),
                        )
                    def find_joints(self, names, preserve_order=True):
                        ids = [self.joint_names.index(n) for n in names]
                        return ids, [self.joint_names[i] for i in ids]
                    def write_joint_state_to_sim(self, q, qd, joint_ids=None, env_ids=None):
                        self.root_physx_view._pos[0, joint_ids] = q[0]
                        self.root_physx_view._vel[0, joint_ids] = qd[0]
                        self.data.joint_pos[0, joint_ids] = q[0]
                    def update(self, dt): pass
                    def set_joint_position_target(self, q, joint_ids=None, env_ids=None):
                        self.root_physx_view._tgt[0, joint_ids] = q[0]
                    def set_joint_velocity_target(self, qd, joint_ids=None, env_ids=None): pass
                    def write_data_to_sim(self): pass

                fake_rob = _FakeArticulation(all_jnames, init_vec)
                applied = arm_state_mod.apply_configured_arm_initial_state(fake_rob, cfg_custom)
                self.assertLess(applied.verification['max_initial_error_rad'], 1e-6)
                self.assertEqual(applied.verification['max_initial_velocity_rad_s'], 0.0)
                self.assertTrue(np.allclose(applied.verification['actual_rad'][0], q_legal, atol=1e-6))
                self.assertTrue(np.allclose(applied.verification['target_rad'][0], q_legal, atol=1e-6))

                # 4) 所有非法初态均立即 ValueError 拒绝（绝不裁剪！）
                illegals = [
                    ARM_CONTROL_CFG.initial_joint_pos,  # 冻结 q_home (J2=-94°, J3=-2.6° 超舒适限位)
                    (0.0, 0.0, 0.0, 0.0, 0.0),          # 缺轴
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), # 多轴
                    [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],   # 非 1D
                    (float('nan'), -0.4, -0.6, 0.0, 0.0, 0.0),
                    (float('inf'), -0.4, -0.6, 0.0, 0.0, 0.0),
                    (True, -0.4, -0.6, 0.0, 0.0, 0.0),  # bool
                    '0,0,0,0,0,0',
                    (5.0, -0.4, -0.6, 0.0, 0.0, 0.0),   # 越舒适与硬限位
                    tuple(SHELF_VIEWPOINTS_Q_RAD['SV_left_oblique']),  # J4=-65.89° 超舒适限位
                ]
                for bad_q in illegals:
                    with self.assertRaises(ValueError, msg=f'Should reject illegal initial_arm_q={bad_q!r}'):
                        rt_mod._resolve_instance_arm_control_cfg(bad_q)
        finally:
            for m, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(m, None)
                else:
                    sys.modules[m] = orig

    def test_mock_runtime_full_observation_flow_multistep_capture_and_abort(self) -> None:
        from precheck_18b_c06 import run_18b_full_scene_precheck
        from run_18b_sync_observe_c06_isaac import (
            read_initial_arm_state_readback,
            run_c06_continuous_observation,
        )

        precheck = run_18b_full_scene_precheck()
        self.assertTrue(precheck['precheck_passed'])

        class _MockRuntime:
            """模拟多步渲染取帧、关节平滑插值与可选中途故障注入的运行时。"""

            def __init__(self, q_init, *, inject_abort_at_step: int | None = None):
                self.dt = 1.0 / 120.0
                self.steps = 0
                self.reset_count = 0
                self.settle_steps = 4
                self.ids = list(range(6))
                self.initial_arm_q_source = 'runtime_options_initial_arm_q'
                self._arm_control_cfg = SimpleNamespace(initial_joint_pos=tuple(q_init))
                self._q = np.asarray(q_init, dtype=np.float64).copy()
                self._q_target = self._q.copy()
                self._qd = np.zeros(6, dtype=np.float64)
                self._base = (0.28, 0.0, 0.0)
                self._gen = 0
                self._cam_epoch = 1
                self._cam_frame_id = 0
                self._cam_accum_dt = 0.0
                self._cam_period_s = 1.0 / 30.0  # 4 个 120Hz 物理步，模拟真实 WristCamera update_period
                self._camera_frame = None
                self._inject_abort = inject_abort_at_step
                self.arm_home = np.asarray([q_init], dtype=np.float64)
                self.position_targets = np.asarray([q_init], dtype=np.float64)
                self.velocity_targets = np.zeros((1, 6), dtype=np.float64)
                self.arm_command = SimpleNamespace(state='HOLD', target=list(q_init), command=list(q_init))
                self.wrist_camera = SimpleNamespace(epoch=self._cam_epoch, last_frame=self._cam_frame_id)
                self.collision_observer = SimpleNamespace(
                    support_colliders=('/World/Robot/base_footprint/collisions/mesh_1/cylinder',),
                    event_sequence=0,
                )
                self.collision_state = {'active_pairs': [], 'recent_events': [], 'event_sequence': 0}
                self.contact_safety_state = 'NORMAL'
                self.scene = SimpleNamespace(
                    specs={'ycb_025_mug': SimpleNamespace(prim_path='/World/Scene/Obj_ycb_025_mug')},
                    object_pose=lambda nm: (np.array([1.05, 0.0, 0.542]), np.array([0.46, 0.0, 0.0, 0.89])),
                )
                self.robot = SimpleNamespace(
                    data=SimpleNamespace(default_joint_pos=np.asarray([q_init], dtype=np.float64)),
                    root_physx_view=SimpleNamespace(
                        get_dof_positions=lambda: np.asarray([self._q], dtype=np.float64),
                        get_dof_velocities=lambda: np.asarray([self._qd], dtype=np.float64),
                        get_dof_position_targets=lambda: np.asarray([self._q_target], dtype=np.float64),
                    ),
                )
                self._val, self._T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()

            @property
            def ready(self):
                return self.settle_steps == 0

            def actual_arm_q(self):
                return self._q.tolist()

            def reset(self):
                self.reset_count += 1
                self.settle_steps = 4

            def submit_arm_target(self, q, *, speed=None, tolerance_rad=None, timeout_s=None):
                self._q_target = np.asarray(q, dtype=np.float64).reshape(6).copy()
                self.arm_command.target = self._q_target.tolist()
                self.arm_command.state = 'MOVING'
                self._cmd_seq = getattr(self, '_cmd_seq', 0) + 1
                self._cmd_tol = 0.01 if tolerance_rad is None else float(tolerance_rad)
                return self._cmd_seq

            def command_result(self, cid):
                err = float(np.max(np.abs(self._q - self._q_target)))
                traj_done = (self.arm_command.state == 'HOLD')
                at_tgt = bool(err <= getattr(self, '_cmd_tol', 0.01))
                status = ('succeeded' if at_tgt else 'target_generated') if traj_done else 'executing'
                return {
                    'id': int(cid),
                    'status': status,
                    'trajectory_complete': traj_done,
                    'actual_at_target': at_tgt,
                    'tracking_error': err,
                }

            def collision_body_poses(self):
                return self._val._robot_body_poses(self._base, self._q, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M)

            def robot_state(self):
                q_xyzw = Rotation.from_euler('z', self._base[2]).as_quat()
                return {
                    'timestamp_sim_s': self.steps * self.dt,
                    'reset_generation': self._gen,
                    'valid': True,
                    'ready': self.ready,
                    'arm_joint_names': list(ARM_CONTROL_CFG.joint_names),
                    'arm_q': self._q.tolist(),
                    'arm_qd': self._qd.tolist(),
                    'arm_target': self._q_target.tolist(),
                    'arm_command_state': self.arm_command.state,
                    'base_position_world_m': [self._base[0], self._base[1], 0.03],
                    'base_quaternion_wxyz': [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
                    'gripper_actual': 1.0,
                    'joint_names': [*ARM_CONTROL_CFG.joint_names, LEFT_FINGER_JOINT_NAME, RIGHT_FINGER_JOINT_NAME],
                    'joint_position': [*self._q.tolist(), PARALLEL_FINGER_Q_MAX_M, PARALLEL_FINGER_Q_MAX_M],
                    'contact_safety': {'state': self.contact_safety_state},
                }

            def step(self, *, render=False):
                self.steps += 1
                if self.settle_steps > 0:
                    self.settle_steps -= 1
                diff = self._q_target - self._q
                step_max = 0.08
                if float(np.max(np.abs(diff))) <= step_max:
                    self._q = self._q_target.copy()
                    self._qd[:] = 0.0
                    self.arm_command.state = 'HOLD'
                else:
                    delta = np.clip(diff, -step_max, step_max)
                    self._q += delta
                    self._qd = delta / self.dt
                self.arm_command.command = self._q.tolist()
                if self._inject_abort is not None and self.steps == self._inject_abort:
                    self.contact_safety_state = 'STOP'
                self._cam_accum_dt += self.dt
                if render and self._cam_accum_dt >= self._cam_period_s - 1e-9:
                    self._cam_accum_dt = 0.0
                    self._cam_frame_id += 1
                    self.wrist_camera.last_frame = self._cam_frame_id
                    T_wo = self._val.link6_world_pose(self._base, self._q) @ self._T_l6_opt
                    rng = np.random.default_rng(100 + self._cam_frame_id)
                    self._camera_frame = SimpleNamespace(
                        rgb=rng.integers(20, 230, size=(48, 64, 3), dtype=np.uint8),
                        depth_m=np.full((48, 64), 0.55 + 0.001 * self._cam_frame_id, dtype=np.float32),
                        valid_depth=np.ones((48, 64), dtype=bool),
                        K=np.array([[610.5065, 0.0, 32.0], [0.0, 610.5065, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64),
                        T_world_optical=T_wo,
                        timestamp_sim_s=self.steps * self.dt,
                        frame_id=self._cam_frame_id,
                        reset_generation=self._gen,
                        camera_epoch=self._cam_epoch,
                        robot_q_at_capture=self._q.copy(),
                        key=(self._gen, self._cam_epoch, self._cam_frame_id),
                    )
                return {'step': self.steps}

            def read_rgbd(self, *, after_key=None):
                if self._camera_frame is None or self._camera_frame.key == after_key:
                    return None
                return deepcopy(self._camera_frame)

            def capture_rgbd(self, *, max_render_steps=8):
                for _ in range(3):
                    self.step(render=True)
                return self._camera_frame

        q0 = precheck['selected_observation_sequence'][0]['q_rad']
        with tempfile.TemporaryDirectory(prefix='exp18_mock_') as td:
            td_p = Path(td)
            # 1) 正常全流程：3 帧均采集并回读通过，逐步连续记录无断档，零观察期复位
            rt_ok = _MockRuntime(q0)
            init_rb = read_initial_arm_state_readback(rt_ok, label='mock_init')
            self.assertTrue(init_rb['all_buffers_consistent'])
            rep_ok = run_c06_continuous_observation(
                rt_ok,
                out_dir=td_p / 'ok_run',
                precheck_report=precheck,
                initial_build_readback=init_rb,
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6,
                required_stable_steps=4,
            )
            self.assertEqual(rep_ok['status'], 'completed_all_trusted')
            self.assertTrue(rep_ok['all_three_frames_trusted'])
            self.assertFalse(rep_ok['aborted'])
            csr = rep_ok['continuous_step_recording']
            self.assertTrue(csr['contiguous_every_physics_step'])
            self.assertTrue(csr['no_reset_after_observe_verified'])
            self.assertTrue(csr['all_steps_within_comfort_limits'])
            # 验证 1 步预热 + 4 步采样周期共 5 步内部渲染均被连续记录且 0 步滞后！
            for tag in ('F0', 'O', 'F1'):
                sinfo = rep_ok['captured_frames'][tag]['sync_meta']['sensor_update_info']
                self.assertTrue(sinfo['hydra_warmup_render_executed'])
                self.assertEqual(sinfo['render_steps_used'], 5)
                self.assertEqual(rep_ok['captured_frames'][tag]['sync_meta']['sample_read_lag_ms'], 0.0)
                self.assertTrue(rep_ok['captured_frames'][tag]['roundtrip_verification']['roundtrip_verified'])

            # 2) 异常中止路径：中途触发 contact_safety=STOP 立即中止并安全释放 recorder
            rt_bad = _MockRuntime(q0, inject_abort_at_step=12)
            orig_step = rt_bad.step
            init_rb2 = read_initial_arm_state_readback(rt_bad, label='mock_init_abort')
            rep_bad = run_c06_continuous_observation(
                rt_bad,
                out_dir=td_p / 'abort_run',
                precheck_report=precheck,
                initial_build_readback=init_rb2,
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6,
                required_stable_steps=4,
            )
            self.assertTrue(rep_bad['aborted'])
            self.assertEqual(rep_bad['status'], 'aborted_or_incomplete')
            self.assertFalse(rep_bad['all_three_frames_trusted'])
            self.assertIn('contact_safety_not_normal', str(rep_bad['abort_reason']))
            self.assertEqual(rep_bad['continuous_step_recording']['abort_step'], 12)
            self.assertEqual(rt_bad.steps, 12)  # 必须同一步立即中止，绝不多推进物理步！
            self.assertEqual(rt_bad.step, orig_step)  # 确认异常后 recorder 已完整解绑恢复


if __name__ == '__main__':
    unittest.main()
