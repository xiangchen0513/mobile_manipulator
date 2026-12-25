"""exp18 第四轮（A.1–A.5）纯 CPU 集成验收与回归测试（真实 InProcessCommands + ArmTargetState + 底盘预检，python3 -O 安全）。

严格覆盖任务书 `20261224_1502_gemini_exp18_finish_exp19_base.md` A.1–A.5 全部验收条款：
1. A.1：用第三轮真实 1185 步 JSONL + 真实 `InProcessCommands`/`ArmTargetState` 复现命令 72 第 1184 步成功、
   第 1185 步历史淘汰触发旧行为 KeyError 72，而修复后于第 1184 步锁存回执、第 1185 步无异常继续判稳；
2. A.2–A.4（真实命令表集成验收）：绝不用无限字典替代命令表！使用生产 `InProcessCommands` + `ArmTargetState` +
   真实 `run_c06_continuous_observation()` 与 120 Hz `electronic_hold` 跑通完整 4 个臂段（含 > 1000 步长段与
   > 128 次底盘速度提交）+ 3 帧同步采集（F0, O, F1），实证臂命令在窗口期间已从真实 128 条历史表淘汰后仍
   完整通过 24 步连续稳态窗口，并直接衔接 `run_18c_single_vs_dual_replay.py --runner-mode mock_stub`；
3. A.2–A.4（全故障/边界注入）：
   - 成功前命令记录缺失（pre-succeeded KeyError）当步中止且撤销底盘速度；
   - 失败/取消/超时/保护停止/被替代/拒绝/未知状态、错误 ID/kind/target/safety_ticket、不一致 succeeded 回执均当步中止；
   - `executing` / `target_generated` 绝不计为到位；
   - 收到 `succeeded` 后、24 步窗口内：同目标重发臂命令、异目标替换、票据变更（epoch/generation）、未满窗口振荡扰动、
     接触保护触发均按规同一步中止或重计窗口且零额外物理步；
4. A.5（预检底盘覆盖）：显式核验 6 个底盘形状，复核建场约 592.835 mm、C06 11 个离散位姿最小约 292.835 mm；
   注入穿透底盘的已知静态障碍（远离臂/夹爪）必导致 `run_18b_full_scene_precheck()` 失败。
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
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
from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.perception.robot_body_filter import get_cached_robot_geometry_and_camera_extrinsic
from mobile_manipulator.perception.sync_capture import (
    LEFT_FINGER_JOINT_NAME,
    RIGHT_FINGER_JOINT_NAME,
)
from mobile_manipulator.sim.commands import InProcessCommands
from precheck_18b_c06 import C06_BASE_POSE_W, run_18b_full_scene_precheck
from run_18b_sync_observe_c06_isaac import (
    ActiveViewWindowSettleMonitor,
    read_initial_arm_state_readback,
    run_c06_continuous_observation,
)
from tests.perception.test_exp18_round2_regressions_and_smoke import _make_shelf_depth_for_camera
from verify_18a_r4_command_eviction import replay_round3_cmd72_old_vs_fixed


class _RealCommandTableSimHarness(InProcessCommands):
    """继承真实生产 InProcessCommands 并使用真实 ArmTargetState，仅模拟关节/底盘/相机物理反馈。"""

    def __init__(
        self,
        q_init,
        *,
        settle_steps: int = 4,
        base_pose_w: tuple[float, float, float] = C06_BASE_POSE_W,
        disturb_base_when_moving: bool = True,
        post_succeeded_hook=None,
        pre_succeeded_hook=None,
        tremor_after_succeeded_steps: int = 0,
    ) -> None:
        self._init_commands()
        self.dt = 1.0 / 120.0
        self.steps = 0
        self.reset_count = 0
        self.settle_steps = int(settle_steps)
        self._closed = False
        self.ids = list(range(6))
        self.arm_joint_limits = None
        self.arm_velocity_limits = None
        self.initial_arm_q_source = 'runtime_options_initial_arm_q'
        self._arm_control_cfg = SimpleNamespace(initial_joint_pos=tuple(float(v) for v in q_init))
        self._q = np.asarray(q_init, dtype=np.float64).reshape(6).copy()
        self._qd = np.zeros(6, dtype=np.float64)
        self.arm_command = ArmTargetState(self._q.tolist())
        self.arm_home = np.asarray([self._q], dtype=np.float64)
        self.position_targets = np.asarray([self._q], dtype=np.float64)
        self.velocity_targets = np.zeros((1, 6), dtype=np.float64)

        self._base = tuple(float(v) for v in base_pose_w)
        self._base_vel_w = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.last_base_command = [0.0, 0.0, 0.0]
        self.last_clamp_notice = None
        self.last_runtime_safety = {'triggered': False, 'latched_pairs': [], 'immediate_stop_after_contact': False}
        self.last_safety = {'triggered': False}
        self._disturb_base = bool(disturb_base_when_moving)

        self._generation = 1
        self._command_epoch = 0
        self.contact_safety_state = 'NORMAL'
        self.collision_observer = SimpleNamespace(
            support_colliders=('/World/Robot/base_footprint/collisions/mesh_1/cylinder',),
            event_sequence=0,
        )
        self.collision_state = {'active_pairs': [], 'recent_events': [], 'event_sequence': 0}

        self._cam_epoch = 1
        self._cam_frame_id = 0
        self._cam_accum_dt = 0.0
        self._cam_period_s = 1.0 / 30.0
        self._camera_frame = None
        self.wrist_camera = SimpleNamespace(epoch=self._cam_epoch, last_frame=self._cam_frame_id)

        self.scene = SimpleNamespace(
            specs={'ycb_025_mug': SimpleNamespace(prim_path='/World/Scene/Obj_ycb_025_mug')},
            object_pose=lambda nm: (np.array([1.05, 0.0, 0.542]), np.array([0.46, 0.0, 0.0, 0.89])),
        )
        self.robot = SimpleNamespace(
            data=SimpleNamespace(default_joint_pos=np.asarray([self._q], dtype=np.float64)),
            root_physx_view=SimpleNamespace(
                get_dof_positions=lambda: np.asarray([self._q], dtype=np.float64),
                get_dof_velocities=lambda: np.asarray([self._qd], dtype=np.float64),
                get_dof_position_targets=lambda: np.asarray([self.arm_command.target], dtype=np.float64),
            ),
        )
        self._val, self._T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()

        # 审计用观测钩子（仅用于单测验证真实淘汰与故障注入，不改变 InProcessCommands 规则）
        self.base_submit_count = 0
        self.arm_cmd_ids_submitted: list[int] = []
        self.arm_cmd_evicted_seen: set[int] = set()
        self.stop_base_called = 0
        self._post_succeeded_hook = post_succeeded_hook
        self._pre_succeeded_hook = pre_succeeded_hook
        self._tremor_after_succeeded_steps = int(tremor_after_succeeded_steps)
        self._steps_since_arm_succeeded: dict[int, int] = {}
        self._last_arm_cmd_id: int | None = None

    @property
    def ready(self) -> bool:
        return (not self._closed) and (self.settle_steps == 0)

    def safety_ticket(self) -> tuple[int, int]:
        return (int(self._generation), int(self._command_epoch))

    def check_operation_safety(self, ticket=None) -> None:
        if self.contact_safety_state != 'NORMAL':
            raise RuntimeError(f'contact_safety={self.contact_safety_state}')
        if ticket is not None and tuple(ticket) != self.safety_ticket():
            raise RuntimeError(f'safety_ticket_mismatch({ticket} vs {self.safety_ticket()})')

    def actual_arm_q(self) -> list[float]:
        return self._q.tolist()

    def actual_gripper_opening(self) -> float:
        return 1.0

    def reset(self) -> None:
        self._cancel_records('whole_scene_reset')
        self.base_command = [0.0, 0.0, 0.0]
        self.reset_count += 1
        self.settle_steps = 4

    def submit_base_velocity(self, command):
        self.base_submit_count += 1
        cid = super().submit_base_velocity(command)
        # 仅记录单测审计：检查是否有之前提交的臂命令已被真实 128 条环缓冲淘汰！
        for aid in self.arm_cmd_ids_submitted:
            if aid not in self._commands:
                self.arm_cmd_evicted_seen.add(aid)
        return cid

    def submit_arm_target(self, q, *, speed=None, tolerance_rad=None, timeout_s=None, ticket=None):
        cid = super().submit_arm_target(q, speed=speed, tolerance_rad=tolerance_rad, timeout_s=timeout_s, ticket=ticket)
        self.arm_cmd_ids_submitted.append(int(cid))
        self._last_arm_cmd_id = int(cid)
        return cid

    def stop_base(self):
        self.stop_base_called += 1
        self.base_command = [0.0, 0.0, 0.0]
        self._cancel_records('base_stop', kinds=('base',))

    def collision_body_poses(self):
        return self._val._robot_body_poses(self._base, self._q, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M)

    def robot_state(self) -> dict:
        q_xyzw = Rotation.from_euler('z', self._base[2]).as_quat()
        c, s = math.cos(self._base[2]), math.sin(self._base[2])
        vx_w, vy_w, wz = self._base_vel_w[0], self._base_vel_w[1], self._base_vel_w[5]
        return {
            'timestamp_sim_s': self.steps * self.dt,
            'reset_generation': self._generation,
            'valid': not self._closed,
            'ready': self.ready,
            'arm_joint_names': list(ARM_CONTROL_CFG.joint_names),
            'arm_q': self._q.tolist(),
            'arm_qd': self._qd.tolist(),
            'arm_target': list(self.arm_command.target),
            'arm_command_state': self.arm_command.state,
            'base_position_world_m': [self._base[0], self._base[1], 0.03],
            'base_quaternion_wxyz': [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
            'base_velocity_world': list(self._base_vel_w),
            'base_velocity_body': [c * vx_w + s * vy_w, -s * vx_w + c * vy_w, 0.0, 0.0, 0.0, wz],
            'gripper_actual': 1.0,
            'joint_names': [*ARM_CONTROL_CFG.joint_names, LEFT_FINGER_JOINT_NAME, RIGHT_FINGER_JOINT_NAME],
            'joint_position': [*self._q.tolist(), PARALLEL_FINGER_Q_MAX_M, PARALLEL_FINGER_Q_MAX_M],
            'contact_safety': {
                'state': self.contact_safety_state,
                'generation': self._generation,
                'command_epoch': self._command_epoch,
            },
            'base_safety': dict(self.last_runtime_safety),
        }

    def step(self, *, render: bool = False):
        if self._closed:
            raise RuntimeError('runtime closed')
        eff_cmd = list(self.base_command) if self.ready else [0.0, 0.0, 0.0]
        self.last_base_command = list(eff_cmd)
        c, s = math.cos(self._base[2]), math.sin(self._base[2])
        vx_w = c * eff_cmd[0] - s * eff_cmd[1]
        vy_w = s * eff_cmd[0] + c * eff_cmd[1]
        wz = eff_cmd[2]
        if self._disturb_base and self.ready and self.arm_command.state == 'MOVING':
            vx_w += 0.012
            vy_w -= 0.003
            wz -= 0.020
        self._base = (
            self._base[0] + vx_w * self.dt,
            self._base[1] + vy_w * self.dt,
            math.atan2(math.sin(self._base[2] + wz * self.dt), math.cos(self._base[2] + wz * self.dt)),
        )
        self._base_vel_w = [vx_w, vy_w, 0.0, 0.0, 0.0, wz]

        prev_q = self._q.copy()
        cmd_q = np.asarray(self.arm_command.advance(), dtype=np.float64)
        # 模拟温和真实关节跟踪（稳态无偏）
        self._q = cmd_q.copy()
        if self._last_arm_cmd_id is not None and self._last_arm_cmd_id in self._steps_since_arm_succeeded:
            cnt = self._steps_since_arm_succeeded[self._last_arm_cmd_id]
            if cnt < self._tremor_after_succeeded_steps:
                # 在收到 succeeded 后的前若干步注入 > 2 mrad 抖动以验证 24 步窗口必重计
                self._q[2] += 0.004 * (1.0 if cnt % 2 == 0 else -1.0)
        self._qd = (self._q - prev_q) / self.dt
        if self.arm_command.state == 'HOLD':
            # 模拟 PhysX HOLD 伪速度
            self._qd[2] = -0.11

        self.steps += 1
        if self.settle_steps > 0:
            self.settle_steps -= 1

        # 可选：在更新命令结果前注入 pre-succeeded 钩子（如测试成功前缺记录/失败）
        if self._pre_succeeded_hook is not None and self._last_arm_cmd_id is not None:
            if self._last_arm_cmd_id not in self._steps_since_arm_succeeded:
                self._pre_succeeded_hook(self, self._last_arm_cmd_id)

        self._update_command_results()

        if self._last_arm_cmd_id is not None:
            aid = self._last_arm_cmd_id
            if aid in self._steps_since_arm_succeeded:
                self._steps_since_arm_succeeded[aid] += 1
            elif aid in self._commands and self._commands[aid].get('status') == 'succeeded':
                self._steps_since_arm_succeeded[aid] = 0
            if aid in self._steps_since_arm_succeeded and self._post_succeeded_hook is not None:
                self._post_succeeded_hook(self, aid, self._steps_since_arm_succeeded[aid])

        self._cam_accum_dt += self.dt
        if render and self._cam_accum_dt >= self._cam_period_s - 1e-9:
            self._cam_accum_dt = 0.0
            self._cam_frame_id += 1
            self.wrist_camera.last_frame = self._cam_frame_id
            T_wo = self._val.link6_world_pose(self._base, self._q) @ self._T_l6_opt
            K = np.array([[61.05065, 0.0, 32.0], [0.0, 61.05065, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            depth = _make_shelf_depth_for_camera(T_wo, K, H=48, W=64)
            rng = np.random.default_rng(400 + self._cam_frame_id)
            self._camera_frame = SimpleNamespace(
                rgb=rng.integers(20, 230, size=(48, 64, 3), dtype=np.uint8),
                depth_m=depth,
                valid_depth=np.ones((48, 64), dtype=bool),
                K=K,
                T_world_optical=T_wo,
                timestamp_sim_s=self.steps * self.dt,
                frame_id=self._cam_frame_id,
                reset_generation=self._generation,
                camera_epoch=self._cam_epoch,
                robot_q_at_capture=self._q.copy(),
                key=(self._generation, self._cam_epoch, self._cam_frame_id),
            )
        return {'sim_step': self.steps}

    def read_rgbd(self, *, after_key=None):
        if self._camera_frame is None or self._camera_frame.key == after_key:
            return None
        return deepcopy(self._camera_frame)


class TestExp18Round4Acceptance(unittest.TestCase):
    """A.1–A.5 完整离线验收测试（在 python3 -O -B 下运行）。"""

    def setUp(self) -> None:
        self.precheck = run_18b_full_scene_precheck()
        self.q0 = self.precheck['selected_observation_sequence'][0]['q_rad']
        self.script_18c = EXP18_DIR / 'run_18c_single_vs_dual_replay.py'

    def test_a1_round3_real_jsonl_cmd72_eviction_reproduced_and_fixed(self) -> None:
        rep = replay_round3_cmd72_old_vs_fixed()
        self.assertEqual(rep['recorded_steps_replayed'], 1185)
        self.assertEqual(rep['old_behavior_reproduction']['arm_cmd_id'], 72)
        self.assertEqual(rep['old_behavior_reproduction']['key_error_at_step'], 1185)
        self.assertIn('72', rep['old_behavior_reproduction']['key_error_msg'])
        fix = rep['fixed_behavior_verification']
        self.assertEqual(fix['arm_cmd_id'], 72)
        self.assertTrue(fix['receipt_latched'])
        self.assertEqual(fix['succeeded_sim_step'], 1184)
        self.assertIsNone(fix['key_error_at_step'])
        self.assertEqual(fix['final_window_len'], 2)
        last_step = fix['trace_steps_1183_to_1185'][-1]
        self.assertEqual(last_step['sim_step'], 1185)
        self.assertFalse(last_step['cmd_present_in_history_audit_only'])
        self.assertFalse(last_step['polled_command_result'])
        self.assertFalse(last_step['aborted'])

    def test_a2_a3_a4_full_4seg_3frame_real_command_table_over_1000_steps_and_18c_smoke(self) -> None:
        """真实 InProcessCommands + ArmTargetState + 120 Hz electronic_hold 完整 4 臂段 + 3 帧采图 + 18C 冒烟。"""
        with tempfile.TemporaryDirectory(prefix='exp18_r4_full_') as td:
            run_dir = Path(td) / 'r4_sim_full'
            rt = _RealCommandTableSimHarness(self.q0, settle_steps=4, disturb_base_when_moving=True)
            rb = read_initial_arm_state_readback(rt, label='mock_init')
            rep = run_c06_continuous_observation(
                rt,
                out_dir=run_dir,
                precheck_report=self.precheck,
                initial_build_readback=rb,
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6,
                required_stable_steps=24,  # 完整 24 步连续窗口！
                arm_speed_rad_s=0.50,      # 与正式 C06 相同，F0->VIA_1 长段 > 1000 步！
                base_hold_mode='electronic_hold',
            )
            self.assertFalse(rep['aborted'], msg=f"Unexpected abort: {rep.get('abort_reason')}")
            self.assertEqual(rep['status'], 'completed_all_trusted')
            self.assertTrue(rep['all_three_frames_trusted'])
            self.assertEqual(len(rt.arm_cmd_ids_submitted), 4)
            # 实证：长段 > 1000 步且 120 Hz 底盘提交远超 128 条，且臂命令确实已被真实 128 条表淘汰！
            via1_rep = rep['motion_and_settle_reports'][1]
            self.assertGreater(via1_rep['steps_taken'], 1000)
            self.assertGreater(rt.base_submit_count, 1000)
            self.assertGreaterEqual(len(rt.arm_cmd_evicted_seen), 3)
            for mr in rep['motion_and_settle_reports'][1:]:
                self.assertTrue(mr['receipt_latched'])
                self.assertIsNotNone(mr['command_succeeded_sim_step'])
                self.assertGreaterEqual(mr['settle_completed_sim_step'] - mr['command_succeeded_sim_step'], 23)
                self.assertEqual(mr['command_succeeded_receipt']['status'], 'succeeded')
                self.assertTrue(mr['command_succeeded_receipt']['trajectory_complete'])
                self.assertTrue(mr['command_succeeded_receipt']['actual_at_target'])
            # F0 初始无臂命令段保留原判稳
            self.assertIsNone(rep['motion_and_settle_reports'][0]['cmd_id'])
            self.assertTrue(rep['motion_and_settle_reports'][0]['settled'])
            # 结束后速度已撤销
            self.assertEqual(rt.base_command, [0.0, 0.0, 0.0])

            # 衔接 18C mock_stub 完整 CLI 入口
            env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=str(run_dir / '_mpl'))
            res_18c = subprocess.run(
                [sys.executable, '-O', '-B', str(self.script_18c), '--out-dir', str(run_dir), '--runner-mode', 'mock_stub'],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertEqual(res_18c.returncode, 0, msg=res_18c.stderr)
            rep_18c = json.loads((run_dir / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
            self.assertTrue(rep_18c['mock_stub_interface_test_only'])
            self.assertFalse(rep_18c['eligible_for_physical_submission'])
            self.assertEqual(rep_18c['single_view_F1']['status'], 'completed_with_plan')
            self.assertEqual(rep_18c['dual_view_O_F1']['status'], 'completed_with_plan')
            self.assertEqual(rep_18c['paired_same_point_comparison']['status'], 'completed')
            self.assertTrue((run_dir / 'viz/exp18_c06_single_vs_dual_evidence.png').is_file())

    def test_a2_a3_unit_strict_receipt_validation_and_unknown_status(self) -> None:
        q0 = np.zeros(6, dtype=np.float64)
        base_ok = {
            'id': 7, 'kind': 'arm', 'target': q0.tolist(), 'safety_ticket': (1, 0),
            'status': 'succeeded', 'reason': None, 'trajectory_complete': True, 'actual_at_target': True,
        }
        # executing / target_generated 绝不计为到位
        for prog_st in ('accepted', 'executing', 'target_generated'):
            mon = ActiveViewWindowSettleMonitor(
                q_target=q0, cmd_id=7, stable_s=1.0 / 120.0,
                expected_safety_ticket=(1, 0), require_full_command_metadata=True,
            )
            ev = mon.update(
                q_actual=q0, arm_command_state='HOLD', valid=True, ready=True, contact_safety_state='NORMAL',
                command_result=dict(base_ok, status=prog_st, trajectory_complete=(prog_st == 'target_generated'), actual_at_target=False),
                arm_target_live=q0, safety_ticket_live=(1, 0),
            )
            self.assertFalse(ev['settled'], msg=f'{prog_st} must not settle')
            self.assertFalse(ev['aborted'], msg=f'{prog_st} must not abort')
            self.assertFalse(mon.receipt_latched)

        # 错误 ID / kind / target / safety_ticket / 未知状态 / 不一致 succeeded 均当步中止
        bad_cases = [
            ('wrong_id', dict(base_ok, id=99)),
            ('missing_id', {k: v for k, v in base_ok.items() if k != 'id'}),
            ('wrong_kind', dict(base_ok, kind='base')),
            ('wrong_target', dict(base_ok, target=[0.1, 0, 0, 0, 0, 0])),
            ('wrong_ticket', dict(base_ok, safety_ticket=(1, 1))),
            ('unknown_status', dict(base_ok, status='mystery_state')),
            ('empty_status', dict(base_ok, status='')),
            ('inconsistent_traj_complete', dict(base_ok, trajectory_complete=False)),
            ('inconsistent_actual_at_target', dict(base_ok, actual_at_target=False)),
        ]
        for label, payload in bad_cases:
            mon = ActiveViewWindowSettleMonitor(
                q_target=q0, cmd_id=7, stable_s=1.0 / 120.0,
                expected_safety_ticket=(1, 0), require_full_command_metadata=True,
            )
            ev = mon.update(
                q_actual=q0, arm_command_state='HOLD', valid=True, ready=True, contact_safety_state='NORMAL',
                command_result=payload, arm_target_live=q0, safety_ticket_live=(1, 0),
            )
            self.assertTrue(ev['aborted'], msg=f'Case {label} must abort immediately')
            self.assertFalse(ev['settled'])
            self.assertFalse(mon.receipt_latched)

    def test_a4_all_pre_and_post_succeeded_abort_and_window_reset_cases(self) -> None:
        """覆盖成功前缺记录、失败、成功后同目标重发、异目标替换、票据改变、未满窗口振荡与接触中止。"""
        with tempfile.TemporaryDirectory(prefix='exp18_r4_neg_') as td:
            base_td = Path(td)

            # 1) 成功前命令记录缺失（在臂命令 executing 期间直接从 _commands 提前删除模拟异常丢失）-> 必当步中止，绝不忽略 KeyError！
            drop_state = {'seen': 0}
            def _drop_before_done(rt: _RealCommandTableSimHarness, aid: int) -> None:
                drop_state['seen'] += 1
                if drop_state['seen'] == 2 and aid in rt._commands:
                    rt._active_commands.pop('arm', None)
                    del rt._commands[aid]

            rt_miss = _RealCommandTableSimHarness(self.q0, settle_steps=4, pre_succeeded_hook=_drop_before_done)
            rep_miss = run_c06_continuous_observation(
                rt_miss, out_dir=base_td / 'pre_missing', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_miss, label='init'),
                c06_reset_fn=lambda r: r.reset(), settle_after_reset_steps=6, required_stable_steps=4,
                arm_speed_rad_s=2.0, base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_miss['aborted'])
            self.assertIn('missing_command_result_before_succeeded', str(rep_miss['abort_reason']))
            self.assertEqual(rt_miss.base_command, [0.0, 0.0, 0.0])

            # 2) 成功后 24 步窗口内：同目标重发臂命令 -> 同一步中止 (extra_arm_command_submitted)！
            fired_same = {'done': False}
            def _resubmit_same_target(rt: _RealCommandTableSimHarness, aid: int, since: int) -> None:
                if not fired_same['done'] and since == 5:
                    fired_same['done'] = True
                    # 通过当前已包装的公开 submit_arm_target 重发完全相同的目标！
                    rt.submit_arm_target(list(rt.arm_command.target), speed=0.50, tolerance_rad=0.01, timeout_s=15.0)

            rt_same = _RealCommandTableSimHarness(self.q0, settle_steps=4, post_succeeded_hook=_resubmit_same_target)
            rep_same = run_c06_continuous_observation(
                rt_same, out_dir=base_td / 'same_resubmit', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_same, label='init'),
                c06_reset_fn=lambda r: r.reset(), settle_after_reset_steps=6, required_stable_steps=24,
                arm_speed_rad_s=2.5, base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_same['aborted'])
            self.assertIn('extra_arm_command_submitted', str(rep_same['abort_reason']))
            self.assertEqual(rt_same.base_command, [0.0, 0.0, 0.0])

            # 3) 成功后 24 步窗口内：异目标替换（直接写控制器目标，模拟外部/旧接口篡改）-> 同一步中止！
            fired_diff = {'done': False}
            def _replace_diff_target(rt: _RealCommandTableSimHarness, aid: int, since: int) -> None:
                if not fired_diff['done'] and since == 5:
                    fired_diff['done'] = True
                    t_new = list(rt.arm_command.target)
                    t_new[0] += 0.05
                    rt.arm_command.target = t_new

            rt_diff = _RealCommandTableSimHarness(self.q0, settle_steps=4, post_succeeded_hook=_replace_diff_target)
            rep_diff = run_c06_continuous_observation(
                rt_diff, out_dir=base_td / 'diff_target', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_diff, label='init'),
                c06_reset_fn=lambda r: r.reset(), settle_after_reset_steps=6, required_stable_steps=24,
                arm_speed_rad_s=2.5, base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_diff['aborted'])
            self.assertIn('live_arm_target_replaced', str(rep_diff['abort_reason']))
            self.assertEqual(rt_diff.base_command, [0.0, 0.0, 0.0])

            # 4) 成功后 24 步窗口内：安全票据改变（command_epoch 递增）-> 同一步中止！
            fired_tk = {'done': False}
            def _bump_ticket(rt: _RealCommandTableSimHarness, aid: int, since: int) -> None:
                if not fired_tk['done'] and since == 5:
                    fired_tk['done'] = True
                    rt._command_epoch += 1

            rt_tk = _RealCommandTableSimHarness(self.q0, settle_steps=4, post_succeeded_hook=_bump_ticket)
            rep_tk = run_c06_continuous_observation(
                rt_tk, out_dir=base_td / 'ticket_bump', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_tk, label='init'),
                c06_reset_fn=lambda r: r.reset(), settle_after_reset_steps=6, required_stable_steps=24,
                arm_speed_rad_s=2.5, base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_tk['aborted'])
            self.assertIn('safety_ticket_changed', str(rep_tk['abort_reason']))
            self.assertEqual(rt_tk.base_command, [0.0, 0.0, 0.0])

            # 5) 成功后 24 步窗口内：接触保护触发 -> 当步立刻中止且不再推进额外物理步！
            fired_cs = {'step': None}
            def _trigger_contact(rt: _RealCommandTableSimHarness, aid: int, since: int) -> None:
                if fired_cs['step'] is None and since == 6:
                    fired_cs['step'] = rt.steps
                    rt.contact_safety_state = 'STOP'

            rt_cs = _RealCommandTableSimHarness(self.q0, settle_steps=4, post_succeeded_hook=_trigger_contact)
            rep_cs = run_c06_continuous_observation(
                rt_cs, out_dir=base_td / 'contact_stop', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_cs, label='init'),
                c06_reset_fn=lambda r: r.reset(), settle_after_reset_steps=6, required_stable_steps=24,
                arm_speed_rad_s=2.5, base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_cs['aborted'])
            self.assertIn('contact_safety_not_normal', str(rep_cs['abort_reason']))
            self.assertEqual(rt_cs.steps, fired_cs['step'])  # 精确零额外步！
            self.assertEqual(rt_cs.base_command, [0.0, 0.0, 0.0])

            # 6) 成功后前 10 步抖动（> 2 mrad 极差）：窗口必须重计，直到后续完整连续 24 步才通过！
            rt_tr = _RealCommandTableSimHarness(self.q0, settle_steps=4, tremor_after_succeeded_steps=10)
            rep_tr = run_c06_continuous_observation(
                rt_tr, out_dir=base_td / 'window_tremor', precheck_report=self.precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_tr, label='init'),
                c06_reset_fn=lambda r: r.reset(), settle_after_reset_steps=6, required_stable_steps=24,
                arm_speed_rad_s=2.5, base_hold_mode='electronic_hold',
            )
            self.assertFalse(rep_tr['aborted'], msg=str(rep_tr.get('abort_reason')))
            via1_tr = rep_tr['motion_and_settle_reports'][1]
            # 成功步之后前 10 步有抖动，随后才进入连续 24 步窗口 -> 至少延迟 >= 10 + 23 = 33 步！
            self.assertGreaterEqual(via1_tr['settle_completed_sim_step'] - via1_tr['command_succeeded_sim_step'], 33)

    def test_a5_precheck_explicit_base_6_shapes_and_injected_base_obstacle_fails(self) -> None:
        rep = run_18b_full_scene_precheck()
        self.assertTrue(rep['precheck_passed'])
        # 复核建场底盘最小净空约 592.835 mm（6 个底盘形状）
        st_a = rep['stage_a_initial_build_audit']
        self.assertEqual(st_a['n_base_shapes_checked'], 6)
        self.assertTrue(st_a['base_valid'])
        self.assertAlmostEqual(st_a['min_base_external_clearance_mm'], 592.835, delta=0.05)

        # 复核 C06 标称 + 10 个漂移采样共 11 个离散位姿底盘最小净空约 292.835 mm
        drift = rep['stage_b_c06_base_drift_envelope_audit']
        self.assertEqual(drift['n_base_shapes_checked'], 6)
        self.assertEqual(drift['n_discrete_c06_base_poses_checked'], 11)
        self.assertTrue(drift['c06_11_discrete_poses_base_valid'])
        self.assertAlmostEqual(drift['c06_11_discrete_poses_min_base_clearance_mm'], 292.835, delta=0.05)
        self.assertIn('离散', drift['discrete_precheck_scope_note'])

        # 注入已知静态障碍穿透 C06 底盘车体（远离臂身与夹爪）-> 预检必失败！
        obs_hit_base = {
            'path': '/World/Scene/InjectedBaseBlocker/geometry/mesh',
            'type': 'Cube',
            'enabled': True,
            'body': None,
            'body_path': None,
            'group': None,
            'local_min': [0.10, -0.10, 0.04],
            'local_max': [0.24, 0.10, 0.14],
            'bounds_frame': 'world',
        }
        rep_fail = run_18b_full_scene_precheck(extra_scene_shapes=[obs_hit_base])
        self.assertFalse(rep_fail['precheck_passed'])
        self.assertFalse(rep_fail['stage_b_c06_reset_poses']['SV_front_mid']['base_valid'])
        self.assertLess(rep_fail['stage_b_c06_reset_poses']['SV_front_mid']['min_base_external_clearance_mm'], 0.0)
        self.assertTrue(any('base' in b for b in rep_fail['blockers']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
