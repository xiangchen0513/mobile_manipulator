"""exp18 第二轮补验定向回归与 18B->18C 完整入口冒烟测试（纯 CPU，零 Isaac 启动）。

覆盖任务书 A.1–A.3 与 B.3 全部条款及 Codex 独立复核 `probe_mock.py` / `replay_settle.py` 反例：
1. A.1 判稳：用首轮真实 167 步 JSONL 喂给 `ActiveViewWindowSettleMonitor` 验证首次达稳恰为第 111 步（零硬编码）；
   验证振荡不稳超时、短暂到位漂出重计、换段清空、取消/超时/保护停止/被替代/拒绝命令立即中止；
2. A.2 同一步中止与清理：模拟第 12 步 STOP 结束步必须为 12（不推进步 13），覆盖预热步/等待步/末帧 F1 故障、
   审计断档、观察期意外复位与未捕获异常（均写部分报告且完整释放 recorder，绝不同时出现 aborted 与 completed_all_trusted）；
3. A.3 相机计数与序列一致性：移植 Codex `probe_mock.py` 的 cancel 与 camera.last_frame=0 反例，均必拦截；
   验证 epoch 突变、计数与 frame_id 矛盾及落盘回读拦截；
4. B.3 完整 18B->18C 命令行入口冒烟：直接消费模拟 18B 落盘报告与帧包（零手工补字段），覆盖正常配对、仅 F1、
   O 漏检、单视无解、18B 中止五种场景，以及缺文件/缺参数/缺 conda 环境显式报错（不静默降级）。
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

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
from mobile_manipulator.perception.robot_body_filter import get_cached_robot_geometry_and_camera_extrinsic
from mobile_manipulator.perception.sync_capture import (
    LEFT_FINGER_JOINT_NAME,
    RIGHT_FINGER_JOINT_NAME,
    capture_synchronized_observation,
    save_synchronized_frame_npz,
    verify_synchronized_frame_npz_roundtrip,
)
from precheck_18b_c06 import run_18b_full_scene_precheck
from run_18b_sync_observe_c06_isaac import (
    ActiveViewWindowSettleMonitor,
    read_initial_arm_state_readback,
    run_c06_continuous_observation,
)

ROUND1_JSONL = (
    ROOT
    / 'generated/experiments/exp18_sync_observation/20261224_121000_exp18_sync_observation'
    / '18b/continuous_c06_observation_steps.jsonl'
)
ROUND1_REPORT = (
    ROOT
    / 'generated/experiments/exp18_sync_observation/20261224_121000_exp18_sync_observation'
    / '18b/18b_sync_observation_report.json'
)


def _make_shelf_depth_for_camera(T_world_optical: np.ndarray, K: np.ndarray, H: int = 48, W: int = 64) -> np.ndarray:
    """在 1/10 缩放针孔相机下渲染位于 (1.05, 0.0, 0.58) m、半径 0.06 m 的模拟杯体深度，确保 O/F1 命中同一物理位置。"""
    depth = np.full((H, W), 1.50, dtype=np.float32)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    R_wo = T_world_optical[:3, :3]
    o_w = T_world_optical[:3, 3]
    dirs_w = np.einsum('ij,hwj->hwi', R_wo, dirs_c)
    center = np.array([1.05, 0.0, 0.58], dtype=np.float64)
    radius = 0.065
    oc = o_w - center
    a = np.sum(dirs_w * dirs_w, axis=-1)
    b = 2.0 * np.sum(dirs_w * oc[None, None, :], axis=-1)
    c = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - 4.0 * a * c
    hit = disc >= 0.0
    if hit.any():
        t_hit = (-b[hit] - np.sqrt(disc[hit])) / (2.0 * a[hit])
        pos_hit = t_hit > 0.05
        # optical Z depth equals t_hit because dirs_c[..., 2] == 1.0!
        h_idx = np.flatnonzero(hit)[pos_hit]
        depth.reshape(-1)[h_idx] = t_hit[pos_hit].astype(np.float32)
    return depth


class _Round2MockRuntime:
    """支持完整 command_result 字段、真实相机计数推进、以及任意步/阶段故障注入的模拟运行时。"""

    def __init__(
        self,
        q_init,
        *,
        inject_stop_at_step: int | None = None,
        inject_reset_at_step: int | None = None,
        inject_audit_gap_at_step: int | None = None,
        inject_exception_at_step: int | None = None,
        stale_camera_counter: bool = False,
        force_command_status: str | None = None,
        camera_epoch_jump_at_frame: int | None = None,
    ) -> None:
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
        self._cam_period_s = 1.0 / 30.0
        self._camera_frame = None
        self._cmd_seq = 0
        self._cmd_tol = 0.01
        self._inject_stop = inject_stop_at_step
        self._inject_reset = inject_reset_at_step
        self._inject_gap = inject_audit_gap_at_step
        self._inject_exc = inject_exception_at_step
        self._stale_cam = bool(stale_camera_counter)
        self._force_cmd_status = force_command_status
        self._epoch_jump = camera_epoch_jump_at_frame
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
    def ready(self) -> bool:
        return self.settle_steps == 0

    def actual_arm_q(self) -> list[float]:
        return self._q.tolist()

    def reset(self) -> None:
        self.reset_count += 1
        self.settle_steps = 4

    def submit_arm_target(self, q, *, speed=None, tolerance_rad=None, timeout_s=None) -> int:
        self._q_target = np.asarray(q, dtype=np.float64).reshape(6).copy()
        self.arm_command.target = self._q_target.tolist()
        self.arm_command.state = 'MOVING'
        self._cmd_seq += 1
        self._cmd_tol = 0.01 if tolerance_rad is None else float(tolerance_rad)
        return self._cmd_seq

    def command_result(self, cid: int) -> dict:
        if self._force_cmd_status is not None:
            return {
                'id': int(cid),
                'status': self._force_cmd_status,
                'reason': f'mock_{self._force_cmd_status}',
                'trajectory_complete': False,
                'actual_at_target': False,
                'tracking_error': float(np.max(np.abs(self._q - self._q_target))),
            }
        err = float(np.max(np.abs(self._q - self._q_target)))
        traj_done = (self.arm_command.state == 'HOLD')
        at_tgt = bool(err <= self._cmd_tol)
        status = ('succeeded' if at_tgt else 'target_generated') if traj_done else 'executing'
        return {
            'id': int(cid),
            'status': status,
            'reason': None,
            'trajectory_complete': traj_done,
            'actual_at_target': at_tgt,
            'tracking_error': err,
        }

    def collision_body_poses(self):
        return self._val._robot_body_poses(self._base, self._q, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M)

    def robot_state(self) -> dict:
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

    def step(self, *, render: bool = False):
        self.steps += 1
        if self._inject_exc is not None and self.steps == self._inject_exc:
            raise RuntimeError(f'mock_injected_exception_at_step_{self.steps}')
        if self._inject_reset is not None and self.steps == self._inject_reset:
            self.reset()
        if self._inject_gap is not None and self.steps == self._inject_gap:
            self.collision_state = None
        if self.settle_steps > 0:
            self.settle_steps -= 1
        diff = self._q_target - self._q
        step_max = 0.08
        if float(np.max(np.abs(diff))) <= step_max:
            self._q = self._q_target.copy()
            # 模拟 PhysX TGS HOLD 伪速度：位置已静止但 J3 报告 -0.114 rad/s！
            self._qd = np.array([-0.0018, 0.002, -0.114, 0.002, 0.053, -0.012], dtype=np.float64)
            self.arm_command.state = 'HOLD'
        else:
            delta = np.clip(diff, -step_max, step_max)
            self._q += delta
            self._qd = delta / self.dt
        self.arm_command.command = self._q.tolist()
        if self._inject_stop is not None and self.steps == self._inject_stop:
            self.contact_safety_state = 'STOP'
        self._cam_accum_dt += self.dt
        if render and self._cam_accum_dt >= self._cam_period_s - 1e-9:
            self._cam_accum_dt = 0.0
            self._cam_frame_id += 1
            if self._epoch_jump is not None and self._cam_frame_id == self._epoch_jump:
                self._cam_epoch += 1
                self.wrist_camera.epoch = self._cam_epoch
            if self._stale_cam:
                self.wrist_camera.last_frame = 0
            else:
                self.wrist_camera.last_frame = self._cam_frame_id
            T_wo = self._val.link6_world_pose(self._base, self._q) @ self._T_l6_opt
            K = np.array([[61.05065, 0.0, 32.0], [0.0, 61.05065, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            depth = _make_shelf_depth_for_camera(T_wo, K, H=48, W=64)
            rng = np.random.default_rng(200 + self._cam_frame_id)
            self._camera_frame = SimpleNamespace(
                rgb=rng.integers(20, 230, size=(48, 64, 3), dtype=np.uint8),
                depth_m=depth,
                valid_depth=np.ones((48, 64), dtype=bool),
                K=K,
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


class TestExp18Round2A1SettleRegressions(unittest.TestCase):
    """A.1：真实首轮 167 步 JSONL 判稳（步 111）+ 振荡/短暂到位/换段/命令失败全覆盖。"""

    def test_real_round1_jsonl_settles_at_exact_step_111(self) -> None:
        self.assertTrue(ROUND1_JSONL.is_file(), f'Missing Round-1 JSONL: {ROUND1_JSONL}')
        rep = json.loads(ROUND1_REPORT.read_text(encoding='utf-8'))
        q0 = np.asarray(rep['after_c06_scene_build_reset_readback']['configured_initial_arm_q_rad'], dtype=np.float64)
        rows = [json.loads(l) for l in ROUND1_JSONL.read_text(encoding='utf-8').splitlines() if l.strip()]

        mon = ActiveViewWindowSettleMonitor(q_target=q0, dt_s=1.0 / 120.0, cmd_id=None)
        self.assertEqual(mon.window_samples, 24)
        first_settled_step = None
        first_res = None
        for r in rows:
            if r.get('substage') != 'settle_F0_SV_front_mid':
                continue
            ev = mon.update(
                q_actual=np.asarray(r['arm_q_rad'], dtype=np.float64),
                qd_reported=np.asarray(r['arm_qd_rad_s'], dtype=np.float64),
                arm_command_state=r.get('arm_command_state'),
                valid=True,
                ready=True,
                contact_safety_state=str(r.get('contact_safety_state')),
            )
            if ev['settled']:
                first_settled_step = int(r['sim_step'])
                first_res = ev
                break
        self.assertEqual(first_settled_step, 111)
        self.assertAlmostEqual(first_res['window_ptp_rad'], 0.001816, places=5)
        self.assertAlmostEqual(first_res['final_pos_err_rad'], 0.002438, places=5)
        self.assertGreater(first_res['final_reported_max_vel_rad_s'], 0.10)  # 诊断保留伪速度但不阻塞判稳

    def test_oscillation_brief_arrival_segment_reset_and_command_failures(self) -> None:
        q0 = np.zeros(6, dtype=np.float64)

        # 1) 持续振荡（ptp = 0.004 > 0.002）：即使始终在 pos_tol=0.01 内也不得判稳
        mon_osc = ActiveViewWindowSettleMonitor(q_target=q0, dt_s=1.0 / 120.0)
        for i in range(80):
            q = np.zeros(6)
            q[2] = 0.002 if (i % 2 == 0) else -0.002
            ev = mon_osc.update(q_actual=q, arm_command_state='HOLD', valid=True, ready=True, contact_safety_state='NORMAL')
            self.assertFalse(ev['settled'])

        # 2) 短暂到位 15 步后偏出，再连续到位 24 步：窗口必须中断重计（总第 15+1+24=40 步才稳）
        mon_brief = ActiveViewWindowSettleMonitor(q_target=q0, dt_s=1.0 / 120.0)
        settled_at = None
        for i in range(1, 60):
            q = np.array([0.02, 0, 0, 0, 0, 0]) if i == 16 else np.zeros(6)
            ev = mon_brief.update(q_actual=q, arm_command_state='HOLD', valid=True, ready=True, contact_safety_state='NORMAL')
            if ev['settled']:
                settled_at = i
                break
        self.assertEqual(settled_at, 40)

        # 3) 换段清空
        mon_brief.reset()
        self.assertEqual(len(mon_brief.window), 0)

        # 4) 所有命令失败状态均立即中止，即使实际关节位置已精确到位
        for bad_st in ('cancelled', 'timed_out', 'safety_stopped', 'superseded', 'rejected'):
            mon_cmd = ActiveViewWindowSettleMonitor(q_target=q0, dt_s=1.0 / 120.0, cmd_id=7)
            ev = mon_cmd.update(
                q_actual=q0.copy(),
                arm_command_state='HOLD',
                valid=True,
                ready=True,
                contact_safety_state='NORMAL',
                command_result={
                    'id': 7, 'status': bad_st, 'reason': 'injected',
                    'trajectory_complete': False, 'actual_at_target': False,
                },
            )
            self.assertTrue(ev['aborted'], msg=f'status={bad_st} must abort immediately')
            self.assertFalse(ev['settled'])


class TestExp18Round2A2A3AbortAndCameraCounter(unittest.TestCase):
    """A.2 & A.3：同一步中止（步 12 停在步 12）、预热/等待/末帧/异常中止，以及 Codex cancel/counter 反例全拦截。"""

    def setUp(self) -> None:
        self.precheck = run_18b_full_scene_precheck()
        self.q0 = self.precheck['selected_observation_sequence'][0]['q_rad']

    def test_codex_probe_mock_stop12_cancel_and_stale_counter_all_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix='exp18_r2_a23_') as td:
            td_p = Path(td)

            # 1) Codex 反例：STOP 注入于第 12 步（恰在 F0 采图等待期间！）-> 必须第 12 步当场停止，绝不推至第 15 步！
            rt_stop = _Round2MockRuntime(self.q0, inject_stop_at_step=12)
            orig_step = rt_stop.step
            rb = read_initial_arm_state_readback(rt_stop, label='init')
            rep = run_c06_continuous_observation(
                rt_stop, out_dir=td_p / 'stop12', precheck_report=self.precheck,
                initial_build_readback=rb, c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep['aborted'])
            self.assertEqual(rep['status'], 'aborted_or_incomplete')
            self.assertFalse(rep['all_three_frames_trusted'])
            self.assertEqual(rep['continuous_step_recording']['abort_step'], 12)
            self.assertEqual(rt_stop.steps, 12)  # 精确同一步停止！
            self.assertEqual(rep['continuous_step_recording']['total_experiment_physics_steps_recorded'], 12)
            self.assertFalse((rep['captured_frames'].get('F0') or {}).get('eligible_as_trusted_planning_start', False))
            self.assertEqual(rt_stop.step, orig_step)

            # 2) 预热渲染步当步（step 11）触发 STOP -> 当步（step 11）停止
            rt_warm = _Round2MockRuntime(self.q0, inject_stop_at_step=11)
            rep_w = run_c06_continuous_observation(
                rt_warm, out_dir=td_p / 'stop_warmup', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_warm, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_w['aborted'])
            self.assertEqual(rep_w['continuous_step_recording']['abort_step'], 11)
            self.assertEqual(rt_warm.steps, 11)

            # 3) Codex 反例：命令持续返回 cancelled -> 必须中止，绝不给 completed_all_trusted！
            rt_can = _Round2MockRuntime(self.q0, force_command_status='cancelled')
            rep_c = run_c06_continuous_observation(
                rt_can, out_dir=td_p / 'cancel', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_can, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_c['aborted'])
            self.assertEqual(rep_c['status'], 'aborted_or_incomplete')
            self.assertFalse(rep_c['all_three_frames_trusted'])
            self.assertIn('arm_command_cancelled', str(rep_c['abort_reason']))

            # 4) Codex 反例：wrist_camera.last_frame 恒为 0（计数停滞）-> 必拒，绝不给 completed_all_trusted！
            rt_cnt = _Round2MockRuntime(self.q0, stale_camera_counter=True)
            rep_cnt = run_c06_continuous_observation(
                rt_cnt, out_dir=td_p / 'stale_counter', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_cnt, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_cnt['aborted'])
            self.assertEqual(rep_cnt['status'], 'aborted_or_incomplete')
            self.assertFalse(rep_cnt['all_three_frames_trusted'])
            f0_errs = ' '.join((rep_cnt['captured_frames'].get('F0') or {}).get('sync_errors') or [])
            self.assertIn('sensor_frame_counter_stalled', f0_errs)

            # 5) 末帧 F1 期间故障 + 观察期意外 reset + 审计断档 + 未捕获异常（均写部分报告并释放 recorder）
            # 先测一次正常流程获取末帧 F1 步号
            rt_ref = _Round2MockRuntime(self.q0)
            rep_ref = run_c06_continuous_observation(
                rt_ref, out_dir=td_p / 'ref_ok', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_ref, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertEqual(rep_ref['status'], 'completed_all_trusted')
            self.assertTrue(rep_ref['all_three_frames_trusted'])
            f1_step = int(rep_ref['captured_frames']['F1']['sync_meta']['read_step'])

            # 5a) 末帧 F1 采图当步触发 STOP
            rt_f1 = _Round2MockRuntime(self.q0, inject_stop_at_step=f1_step - 1)
            rep_f1 = run_c06_continuous_observation(
                rt_f1, out_dir=td_p / 'stop_f1', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_f1, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_f1['aborted'])
            self.assertFalse(rep_f1['all_three_frames_trusted'])
            self.assertEqual(rt_f1.steps, f1_step - 1)

            # 5b) 观察期意外 reset
            rt_rst = _Round2MockRuntime(self.q0, inject_reset_at_step=8)
            rep_rst = run_c06_continuous_observation(
                rt_rst, out_dir=td_p / 'bad_reset', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_rst, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_rst['aborted'])
            self.assertFalse(rep_rst['all_three_frames_trusted'])
            self.assertIn('unexpected_reset', str(rep_rst['abort_reason']))

            # 5c) 审计断档（collision_state=None）
            rt_gap = _Round2MockRuntime(self.q0, inject_audit_gap_at_step=9)
            rep_gap = run_c06_continuous_observation(
                rt_gap, out_dir=td_p / 'audit_gap', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_gap, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_gap['aborted'])
            self.assertEqual(rt_gap.steps, 9)
            self.assertIn('contact_audit_gap', str(rep_gap['abort_reason']))

            # 5d) 未捕获异常：仍写出部分报告且释放 recorder
            rt_exc = _Round2MockRuntime(self.q0, inject_exception_at_step=8)
            orig_exc_step = rt_exc.step
            rep_exc = run_c06_continuous_observation(
                rt_exc, out_dir=td_p / 'unhandled_exc', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_exc, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_exc['aborted'])
            self.assertEqual(rep_exc['status'], 'aborted_or_incomplete')
            self.assertTrue((td_p / 'unhandled_exc/18b/18b_sync_observation_report.json').is_file())
            self.assertEqual(rt_exc.step, orig_exc_step)

            # 5e) 相机 epoch 跨代突变（无 reset 却变更 epoch）必拦
            rt_ep = _Round2MockRuntime(self.q0, camera_epoch_jump_at_frame=2)
            rep_ep = run_c06_continuous_observation(
                rt_ep, out_dir=td_p / 'epoch_jump', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_ep, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertTrue(rep_ep['aborted'])
            self.assertFalse(rep_ep['all_three_frames_trusted'])


class TestExp18Round2B3FullEntrySmoke(unittest.TestCase):
    """B.3：无需 Isaac 的 18B->18C 完整命令行入口冒烟测试（直接消费模拟 18B 落盘报告与帧包，零手工补字段）。"""

    def setUp(self) -> None:
        self.precheck = run_18b_full_scene_precheck()
        self.q0 = self.precheck['selected_observation_sequence'][0]['q_rad']
        self.script_18c = EXP18_DIR / 'run_18c_single_vs_dual_replay.py'
        self.worker_18c = EXP18_DIR / 'worker_18c_stages.py'

    def _run_mock_18b(self, run_dir: Path, *, inject_stop_at_step: int | None = None) -> dict:
        rt = _Round2MockRuntime(self.q0, inject_stop_at_step=inject_stop_at_step)
        rb = read_initial_arm_state_readback(rt, label='mock_init')
        return run_c06_continuous_observation(
            rt, out_dir=run_dir, precheck_report=self.precheck,
            initial_build_readback=rb, c06_reset_fn=lambda r: r.reset(),
            settle_after_reset_steps=6, required_stable_steps=4,
        )

    def _invoke_18c_cli(self, run_dir: Path, *extra: str, expect_ok: bool = True) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=str(run_dir / '_mpl'))
        cmd = [sys.executable, '-B', str(self.script_18c), '--out-dir', str(run_dir), *extra]
        res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
        if expect_ok:
            self.assertEqual(res.returncode, 0, msg=f'CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}')
        return res

    def test_five_mock_18c_scenarios_and_strict_error_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix='exp18_mock_18c_smoke_') as td:
            base = Path(td)

            # 场景 1：正常配对（F0/O/F1 均实采 -> 完整 18C 流水线 -> 同点迁移统计与图）
            d_pair = base / 'mock_normal_paired'
            rep18b = self._run_mock_18b(d_pair)
            self.assertEqual(rep18b['status'], 'completed_all_trusted')
            self._invoke_18c_cli(d_pair, '--runner-mode', 'mock_stub', '--mock-scenario', 'normal_paired')
            r_pair = json.loads((d_pair / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
            self.assertTrue(r_pair['mock_stub_interface_test_only'])
            self.assertFalse(r_pair['eligible_for_physical_submission'])
            self.assertEqual(r_pair['single_view_F1']['status'], 'completed_with_plan')
            self.assertTrue(r_pair['single_view_F1']['all_planned_data_matched'])
            self.assertEqual(r_pair['dual_view_O_F1']['status'], 'completed_with_plan')
            self.assertTrue(r_pair['dual_view_O_F1']['all_planned_data_matched'])
            paired = r_pair['paired_same_point_comparison']
            self.assertEqual(paired['status'], 'completed')
            self.assertTrue(paired['cross_map_diagnostic_only'])
            self.assertFalse(paired['cross_map_data_matched'])
            self.assertGreater(paired['same_point_transitions']['by_part']['fingers']['gains']['unknown_to_free'], 0)
            self.assertTrue((d_pair / 'viz/exp18_c06_single_vs_dual_evidence.png').is_file())

            # 场景 2：仅 F1 可用（移去 O 帧后直接交给 18C -> 单跑 F1，不跳过单视组）
            d_f1 = base / 'mock_f1_only'
            self._run_mock_18b(d_f1)
            rep_f1_p = d_f1 / '18b/18b_sync_observation_report.json'
            j_f1 = json.loads(rep_f1_p.read_text(encoding='utf-8'))
            j_f1['captured_frames'].pop('O', None)
            j_f1['all_three_frames_trusted'] = False
            rep_f1_p.write_text(json.dumps(j_f1, indent=2), encoding='utf-8')
            self._invoke_18c_cli(d_f1, '--runner-mode', 'mock_stub', '--mock-scenario', 'normal_paired')
            r_f1 = json.loads((d_f1 / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
            self.assertEqual(r_f1['single_view_F1']['status'], 'completed_with_plan')
            self.assertTrue(r_f1['single_view_F1']['all_planned_data_matched'])
            self.assertEqual(r_f1['dual_view_O_F1']['status'], 'not_tested_group_disabled')
            self.assertEqual(r_f1['paired_same_point_comparison']['status'], 'not_tested_dual_view_map_unavailable')

            # 场景 3：O 漏检 -> 不伪造双视，单视 F1 独立完成
            d_miss = base / 'mock_o_not_detected'
            self._run_mock_18b(d_miss)
            self._invoke_18c_cli(d_miss, '--runner-mode', 'mock_stub', '--mock-scenario', 'o_not_detected')
            r_miss = json.loads((d_miss / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
            self.assertEqual(r_miss['single_view_F1']['status'], 'completed_with_plan')
            self.assertEqual(r_miss['dual_view_O_F1']['status'], 'not_tested_group_disabled')
            self.assertIn('O_perception_gate_blocked', str(r_miss['dual_view_O_F1']['stopped_reason']))
            self.assertEqual(r_miss['paired_same_point_comparison']['status'], 'not_tested_dual_view_map_unavailable')

            # 场景 4：单视无解 -> 配对标记未测，双视独立重规划照常完成并核验来源匹配
            d_nop = base / 'mock_single_no_plan'
            self._run_mock_18b(d_nop)
            self._invoke_18c_cli(d_nop, '--runner-mode', 'mock_stub', '--mock-scenario', 'single_view_no_plan')
            r_nop = json.loads((d_nop / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
            self.assertEqual(r_nop['single_view_F1']['status'], 'completed_no_plan_found')
            self.assertEqual(r_nop['paired_same_point_comparison']['status'], 'not_tested_no_single_view_planned_trajectory')
            self.assertEqual(r_nop['dual_view_O_F1']['status'], 'completed_with_plan')
            self.assertTrue(r_nop['dual_view_O_F1']['all_planned_data_matched'])

            # 场景 5：18B 中止无新帧 -> 诚实阻断（中止幕只供隔离诊断），绝不用合成帧或旧帧替代
            d_ab = base / 'mock_aborted_18b'
            self._run_mock_18b(d_ab, inject_stop_at_step=12)
            self._invoke_18c_cli(d_ab, '--runner-mode', 'mock_stub')
            r_ab = json.loads((d_ab / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
            self.assertIn(r_ab['status'], ('blocked_no_trusted_f1_frame', 'blocked_aborted_episode_isolated_diag_only'))
            self.assertFalse(r_ab['synthetic_frame_substitution_used'])
            self.assertFalse(r_ab['historical_frame_backfill_used'])

            # 额外防错测试：worker_18c_stages 缺前置文件时显式非零退出，禁止静默当作正常跳过
            d_empty = base / 'mock_missing_inputs'
            (d_empty / '18c/inputs').mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
            bad_w = subprocess.run(
                [sys.executable, '-B', str(self.worker_18c), '--stage', 'edgegrasp', '--out-dir', str(d_empty)],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(bad_w.returncode, 0)


if __name__ == '__main__':
    unittest.main()
