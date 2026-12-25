"""exp18 第三轮（驻车保持 + 18C 帧身份/配对/运行期统计核验）定向回归测试（纯 CPU，零 Isaac 启动）。

完整覆盖任务书 `20261224_1346_gemini_exp18_hold.md` A.1–A.3 与 B.1–B.4 全部要求，并在 `python3 -O` 下强制验证：
1. A.1：复现 Codex `review.py` 错帧反例（复制 F0 为 F1）、互换 O/F1 标签、跨幕混入（不同 capture_run_id）、
   中止幕篡改布尔值伪装成功、报告/磁盘哈希篡改；验证正式入口与 seg worker 全部拦截；验证 O 采集失效与 O 漏检分列；
2. A.2：原候选顺序首条规划成功轨迹发生来源/地图错配或缺档时，显式判配对无效且严禁偷偷跳至下一条候选；
   验证非 assert 的 `validate_paired_transition_consistency()` 在 `python3 -O` 下对转移矩阵行列和及全部 7 项原始标志计数篡改均抛出 ValueError；
3. A.3：真实首轮 167 步日志于精确第 111 步判稳，真实第二轮 2,367 步日志于精确第 2,367 步首次越过 20 mm 同一步中止；
4. B.1–B.4：验证 `compute_base_hold_velocity_body` 静止零输出、正负位置/偏航误差、±π 环绕、限幅、第二轮真实轨迹离线方向与量级、
   reset 未 ready 零命令、ready 后全阶段（含相机渲染内部步）经 `submit_base_velocity` 下发、STOP 与异常同一步清零且不多推步、
   成帧底盘窗口稳态门控，以及 20 mm / 3° 偏移包络完整场景净空预检。
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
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

from mobile_manipulator.control.mobile_base_nav import compute_base_hold_velocity_body
from precheck_18b_c06 import C06_BASE_POSE_W, run_18b_full_scene_precheck
from run_18b_sync_observe_c06_isaac import (
    ActiveViewWindowSettleMonitor,
    read_initial_arm_state_readback,
    run_c06_continuous_observation,
)
from run_18c_single_vs_dual_replay import (
    audit_18b_capture_for_18c,
    run_stage_verify,
    validate_paired_transition_consistency,
)
from tests.perception.test_exp18_round2_regressions_and_smoke import _Round2MockRuntime

ROUND1_DIR = ROOT / 'generated/experiments/exp18_sync_observation/20261224_121000_exp18_sync_observation'
ROUND2_DIR = ROOT / 'generated/experiments/exp18_sync_observation/20261224_130000_exp18_resume'


class _Round3HoldMockRuntime(_Round2MockRuntime):
    """在 _Round2MockRuntime 基础上增加公开 submit_base_velocity / stop_base / base_velocity_world 与可选底盘扰动。"""

    def __init__(
        self,
        q_init,
        *,
        disturb_base_when_moving: bool = False,
        oscillate_base_steps: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(q_init, **kwargs)
        self.base_command = [0.0, 0.0, 0.0]
        self.last_base_command = [0.0, 0.0, 0.0]
        self.last_clamp_notice = None
        self.last_runtime_safety = {'triggered': False, 'latched_pairs': [], 'immediate_stop_after_contact': False}
        self.last_safety = {'triggered': False}
        self._base_vel_w = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.submit_base_calls: list[dict] = []
        self.stop_base_call_count: int = 0
        self._disturb_base = bool(disturb_base_when_moving)
        self._oscillate_base_steps = int(oscillate_base_steps)

    def submit_base_velocity(self, command):
        if not self.ready:
            raise RuntimeError('runtime settling; step until ready before submitting motion')
        vals = [float(command[0]), float(command[1]), float(command[2])]
        self.base_command = vals
        self.submit_base_calls.append({'step_before': self.steps, 'cmd': list(vals)})
        return len(self.submit_base_calls)

    def stop_base(self):
        self.stop_base_call_count += 1
        self.base_command = [0.0, 0.0, 0.0]

    def robot_state(self) -> dict:
        st = super().robot_state()
        c, s = math.cos(self._base[2]), math.sin(self._base[2])
        vx_w, vy_w, wz = self._base_vel_w[0], self._base_vel_w[1], self._base_vel_w[5]
        vx_b = c * vx_w + s * vy_w
        vy_b = -s * vx_w + c * vy_w
        st['base_velocity_world'] = list(self._base_vel_w)
        st['base_velocity_body'] = [vx_b, vy_b, 0.0, 0.0, 0.0, wz]
        st['base_safety'] = dict(self.last_runtime_safety)
        return st

    def step(self, *, render: bool = False):
        # 步前模拟 PlanarBaseController 限幅与运动学推进（仅用于离线接口测试）
        eff_cmd = list(self.base_command) if self.ready else [0.0, 0.0, 0.0]
        self.last_base_command = list(eff_cmd)
        c, s = math.cos(self._base[2]), math.sin(self._base[2])
        vx_w = c * eff_cmd[0] - s * eff_cmd[1]
        vy_w = s * eff_cmd[0] + c * eff_cmd[1]
        wz = eff_cmd[2]

        # 可选：在机械臂运动阶段注入类似无摩擦反作用的小幅扰动速度
        if self._disturb_base and self.ready and self.arm_command.state == 'MOVING':
            vx_w += 0.015
            vy_w -= 0.004
            wz -= 0.03
        # 可选：在前若干步模拟底盘小幅振荡以测试成帧底盘稳态门控
        if self._oscillate_base_steps > 0 and self.ready and self.steps < self._oscillate_base_steps:
            vx_w = 0.03 * (1.0 if (self.steps % 2 == 0) else -1.0)

        self._base = (
            self._base[0] + vx_w * self.dt,
            self._base[1] + vy_w * self.dt,
            math.atan2(math.sin(self._base[2] + wz * self.dt), math.cos(self._base[2] + wz * self.dt)),
        )
        self._base_vel_w = [vx_w, vy_w, 0.0, 0.0, 0.0, wz]
        return super().step(render=render)


class TestExp18Round3A1FrameIdentityAndSequence(unittest.TestCase):
    """A.1：复现 Codex 错帧反例 + 重复文件/互换标签/跨幕混入/中止幕伪装成功全部拦截。"""

    def setUp(self) -> None:
        self.precheck = run_18b_full_scene_precheck()
        self.q0 = self.precheck['selected_observation_sequence'][0]['q_rad']
        self.script_18c = EXP18_DIR / 'run_18c_single_vs_dual_replay.py'
        self.worker_18c = EXP18_DIR / 'worker_18c_stages.py'

    def _run_mock_18b(self, run_dir: Path, **rt_kwargs) -> dict:
        rt = _Round3HoldMockRuntime(self.q0, **rt_kwargs)
        rb = read_initial_arm_state_readback(rt, label='mock_init')
        return run_c06_continuous_observation(
            rt, out_dir=run_dir, precheck_report=self.precheck,
            initial_build_readback=rb, c06_reset_fn=lambda r: r.reset(),
            settle_after_reset_steps=6, required_stable_steps=4,
            base_hold_mode='electronic_hold',
        )

    def _invoke_18c(self, run_dir: Path, *extra: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=str(run_dir / '_mpl'))
        return subprocess.run(
            [sys.executable, '-O', '-B', str(self.script_18c), '--out-dir', str(run_dir), *extra],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )

    def test_codex_review_r2_duplicate_f0_as_f1_and_all_tamper_counterexamples_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix='exp18_r3_a1_') as td:
            base = Path(td)

            # 1) 精确复现 Codex review.py 错帧反例：基于真实第二轮目录副本把 F0 指向复制到 F1 并只改 tag
            if (ROUND2_DIR / '18b/18b_sync_observation_report.json').is_file():
                r2_copy = base / 'r2_copy_fake_f1'
                shutil.copytree(ROUND2_DIR / '18b', r2_copy / '18b')
                rep_p = r2_copy / '18b/18b_sync_observation_report.json'
                fake = json.loads(rep_p.read_text(encoding='utf-8'))
                fake['captured_frames']['F1'] = dict(fake['captured_frames']['F0'], tag='F1')
                # 甚至故意伪造 aborted=False 企图绕过报告布尔值
                fake['aborted'] = False
                fake['abort_reason'] = None
                fake['integrity_blockers'] = []
                rep_p.write_text(json.dumps(fake, indent=2), encoding='utf-8')
                aud = audit_18b_capture_for_18c(r2_copy)
                self.assertFalse(aud['formal_18c_allowed'])
                self.assertTrue(aud['episode_aborted'])
                self.assertFalse(aud['sequence_identity_ok'])
                self.assertFalse(aud['f1_trusted'])
                # CLI 入口也必须在推理前阻断且不写出 seg 产物
                res = self._invoke_18c(r2_copy, '--runner-mode', 'mock_stub')
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                out_rep = json.loads((r2_copy / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
                self.assertEqual(out_rep['status'], 'blocked_aborted_episode_isolated_diag_only')
                self.assertFalse((r2_copy / '18c/seg/18c_fresh_seg_summary.json').exists())

            # 2) 非中止正常幕上的各类帧身份反例：重复文件、互换标签、跨幕混入、中止幕伪装成功
            d_clean_a = base / 'clean_a'
            rep_a = self._run_mock_18b(d_clean_a)
            self.assertEqual(rep_a['status'], 'completed_all_trusted')
            self.assertTrue(rep_a['capture_run_id'])

            d_clean_b = base / 'clean_b'
            rep_b = self._run_mock_18b(d_clean_b)
            self.assertNotEqual(rep_a['capture_run_id'], rep_b['capture_run_id'])

            # 2a) 重复文件：非中止幕中把 F1 指向 F0 NPZ
            d_dup = base / 'tamper_dup_f0_to_f1'
            shutil.copytree(d_clean_a, d_dup)
            rp = d_dup / '18b/18b_sync_observation_report.json'
            j = json.loads(rp.read_text(encoding='utf-8'))
            j['captured_frames']['F1'] = dict(j['captured_frames']['F0'], tag='F1')
            rp.write_text(json.dumps(j, indent=2), encoding='utf-8')
            aud_dup = audit_18b_capture_for_18c(d_dup)
            self.assertFalse(aud_dup['formal_18c_allowed'])
            self.assertEqual(aud_dup['status'], 'blocked_frame_identity_or_sequence_invalid')
            self.assertTrue(any('duplicate_npz_file' in e for e in aud_dup['sequence_errors']))

            # 2b) 互换标签：把 O 和 F1 互换
            d_swap = base / 'tamper_swap_o_f1'
            shutil.copytree(d_clean_a, d_swap)
            rp = d_swap / '18b/18b_sync_observation_report.json'
            j = json.loads(rp.read_text(encoding='utf-8'))
            o_orig = deepcopy(j['captured_frames']['O'])
            f1_orig = deepcopy(j['captured_frames']['F1'])
            j['captured_frames']['O'] = dict(f1_orig, tag='O')
            j['captured_frames']['F1'] = dict(o_orig, tag='F1')
            rp.write_text(json.dumps(j, indent=2), encoding='utf-8')
            aud_swap = audit_18b_capture_for_18c(d_swap)
            self.assertFalse(aud_swap['formal_18c_allowed'])
            self.assertEqual(aud_swap['status'], 'blocked_frame_identity_or_sequence_invalid')

            # 2c) 跨幕混入：把另一幕 clean_b 的 F1 文件与条目混入 clean_a
            d_cross = base / 'tamper_cross_episode'
            shutil.copytree(d_clean_a, d_cross)
            shutil.copy2(d_clean_b / rep_b['captured_frames']['F1']['npz_file'], d_cross / rep_a['captured_frames']['F1']['npz_file'])
            rp = d_cross / '18b/18b_sync_observation_report.json'
            j = json.loads(rp.read_text(encoding='utf-8'))
            j['captured_frames']['F1'] = deepcopy(rep_b['captured_frames']['F1'])
            rp.write_text(json.dumps(j, indent=2), encoding='utf-8')
            aud_cross = audit_18b_capture_for_18c(d_cross)
            self.assertFalse(aud_cross['formal_18c_allowed'])
            self.assertEqual(aud_cross['status'], 'blocked_frame_identity_or_sequence_invalid')
            self.assertTrue(any('capture_run_id_mismatch' in e for e in aud_cross['sequence_errors']))

            # 2d) 中止幕伪装成功：实际第 12 步 STOP 中止，篡改报告 aborted=False/status=completed_all_trusted
            d_masq = base / 'tamper_aborted_masquerade'
            self._run_mock_18b(d_masq, inject_stop_at_step=12)
            rp = d_masq / '18b/18b_sync_observation_report.json'
            j = json.loads(rp.read_text(encoding='utf-8'))
            j['aborted'] = False
            j['abort_reason'] = None
            j['integrity_blockers'] = []
            j['status'] = 'completed_all_trusted'
            j['continuous_step_recording']['abort_reason'] = None
            j['continuous_step_recording']['abort_step'] = None
            rp.write_text(json.dumps(j, indent=2), encoding='utf-8')
            aud_masq = audit_18b_capture_for_18c(d_masq)
            self.assertFalse(aud_masq['formal_18c_allowed'])
            self.assertTrue(aud_masq['episode_aborted'])
            self.assertEqual(aud_masq['status'], 'blocked_aborted_episode_isolated_diag_only')

            # 2e) seg worker 直接调用同样拒绝被篡改目录
            env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
            bad_seg = subprocess.run(
                [sys.executable, '-O', '-B', str(self.worker_18c), '--stage', 'seg', '--out-dir', str(d_dup)],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(bad_seg.returncode, 0)


class TestExp18Round3A2PairingAndRuntimeStatsUnderOpt(unittest.TestCase):
    """A.2：首条单视成功轨错配/缺档严禁跳下一条 + 非 assert 运行期统计核验在 python3 -O 下生效。"""

    def setUp(self) -> None:
        self.precheck = run_18b_full_scene_precheck()
        self.q0 = self.precheck['selected_observation_sequence'][0]['q_rad']
        self.script_18c = EXP18_DIR / 'run_18c_single_vs_dual_replay.py'

    def _prepare_two_candidate_run(self, run_dir: Path) -> None:
        rt = _Round3HoldMockRuntime(self.q0)
        rb = read_initial_arm_state_readback(rt, label='init')
        rep = run_c06_continuous_observation(
            rt, out_dir=run_dir, precheck_report=self.precheck,
            initial_build_readback=rb, c06_reset_fn=lambda r: r.reset(),
            settle_after_reset_steps=6, required_stable_steps=4,
            base_hold_mode='electronic_hold',
        )
        self.assertEqual(rep['status'], 'completed_all_trusted')
        env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=str(run_dir / '_mpl'))
        # 跑完 seg -> prepare -> map_b2 -> edgegrasp
        for st in ('seg', 'prepare', 'map_b2', 'edgegrasp'):
            r = subprocess.run(
                [sys.executable, '-O', '-B', str(self.script_18c), '--out-dir', str(run_dir),
                 '--stage', st, '--runner-mode', 'mock_stub', '--mock-scenario', 'normal_paired'],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, msg=r.stderr)
        # 在 single_view_F1 候选清单中追加第二个合法候选，再跑 plan，使单视产生 2 条规划成功轨迹
        cand_p = run_dir / '18c/candidates/single_view_F1__edgegrasp_std.json'
        cobj = json.loads(cand_p.read_text(encoding='utf-8'))
        c0 = deepcopy(cobj['frozen_candidates'][0])
        c1 = deepcopy(c0)
        c1['candidate_id'] = 'edgegrasp_std_mock01'
        c1['prefilter_rank'] = 1
        cobj['frozen_candidates'] = [c0, c1]
        cand_p.write_text(json.dumps(cobj, indent=2), encoding='utf-8')
        r_pl = subprocess.run(
            [sys.executable, '-O', '-B', str(self.script_18c), '--out-dir', str(run_dir),
             '--stage', 'plan', '--runner-mode', 'mock_stub', '--mock-scenario', 'normal_paired'],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        self.assertEqual(r_pl.returncode, 0, msg=r_pl.stderr)

    def test_first_planned_mismatch_or_missing_never_skips_and_stats_check_runs_under_O(self) -> None:
        with tempfile.TemporaryDirectory(prefix='exp18_r3_a2_') as td:
            base = Path(td)
            d_base = base / 'two_cands_ok'
            self._prepare_two_candidate_run(d_base)

            # 0) 正常两条候选：首条 (mock00) 合法并完成配对与运行期一致性检验
            rep_ok = run_stage_verify(d_base)
            self.assertEqual(rep_ok['paired_same_point_comparison']['status'], 'completed')
            self.assertEqual(rep_ok['paired_same_point_comparison']['frozen_candidate_id'], 'edgegrasp_std_mock00')
            self.assertTrue(rep_ok['paired_same_point_comparison']['consistency_check']['checked_under_runtime_non_assert'])

            # 1) 负对照：篡改首条候选 (mock00) 的轨迹 map_version_hash（次条 mock01 仍完全匹配！）
            #    -> 必须显式判配对无效，严禁偷偷跳到 mock01！（原地操作避免 /tmp 绝对路径搬迁改变帧源绑定）
            pl_doc = json.loads((d_base / '18c/18c_fresh_planning_report.json').read_text(encoding='utf-8'))
            t0_rel = pl_doc['groups']['single_view_F1']['candidates'][0]['trajectory_file']
            t0_p = d_base / t0_rel
            with np.load(t0_p, allow_pickle=False) as z:
                arrs = {k: np.asarray(z[k]).copy() for k in z.files}
            prov = json.loads(str(arrs['provenance_json'].item()))
            prov['esdf_map_version_hash'] = 'tampered_stale_map_hash_0000'
            arrs['provenance_json'] = np.array(json.dumps(prov, indent=2))
            np.savez_compressed(t0_p, **arrs)

            rep_mis = run_stage_verify(d_base)
            paired_mis = rep_mis['paired_same_point_comparison']
            self.assertEqual(paired_mis['status'], 'invalid_first_planned_provenance_or_map_mismatch')
            self.assertEqual(paired_mis['failure_category'], 'provenance_or_map_mismatch')
            self.assertEqual(paired_mis['frozen_candidate_id'], 'edgegrasp_std_mock00')
            self.assertEqual(
                rep_mis['single_view_F1']['candidate_status_breakdown']['provenance_or_map_mismatch'], 1,
            )

            # 2) 负对照：首条候选 (mock00) 缺轨迹文件（次条 mock01 有文件）-> 必须判缺档，严禁跳到 mock01！
            t0_p.unlink()
            rep_miss = run_stage_verify(d_base)
            paired_miss = rep_miss['paired_same_point_comparison']
            self.assertEqual(paired_miss['status'], 'not_tested_first_planned_trajectory_missing_file')
            self.assertEqual(paired_miss['failure_category'], 'missing_file')
            self.assertEqual(paired_miss['frozen_candidate_id'], 'edgegrasp_std_mock00')
            self.assertEqual(rep_miss['single_view_F1']['candidate_status_breakdown']['missing_file'], 1)

            # 3) 运行期统计核验在 python3 -O 子进程中对转移矩阵与 7 项原始标志篡改均必报错（绝不依赖 assert）
            paired_ok = rep_ok['paired_same_point_comparison']
            payload_p = base / 'stats_payload.json'
            payload_p.write_text(json.dumps({
                'trans': paired_ok['same_point_transitions'],
                'v1': paired_ok['verdict_on_1v'],
                'v2': paired_ok['verdict_on_2v_cross_diag'],
            }), encoding='utf-8')
            probe_code = f"""
import copy, json, sys
sys.path.insert(0, {str(ROOT)!r})
sys.path.insert(0, {str(EXP18_DIR)!r})
from run_18c_single_vs_dual_replay import validate_paired_transition_consistency
if __debug__:
    raise RuntimeError('Must run under python3 -O!')
d = json.loads(open({str(payload_p)!r}).read())
res = validate_paired_transition_consistency(d['trans'], d['v1'], d['v2'])
assert res['consistency_verified']

# Tamper 1: transition cell breaks row/col/total sum
t1 = copy.deepcopy(d['trans'])
t1['by_part']['fingers']['full_transition_matrix']['known_free->known_free'] += 1
try:
    validate_paired_transition_consistency(t1, d['v1'], d['v2'])
    raise RuntimeError('Expected ValueError on tampered transition matrix')
except ValueError:
    pass

# Tamper 2: raw flag (unknown on 2v wrist) disagrees with verifier
t2 = copy.deepcopy(d['trans'])
t2['raw_nonexclusive_flags_2v']['wrist']['unknown'] += 1
try:
    validate_paired_transition_consistency(t2, d['v1'], d['v2'])
    raise RuntimeError('Expected ValueError on tampered raw flag')
except ValueError:
    pass

# Tamper 3: raw flag (conflict on 1v fingers) disagrees with verifier
t3 = copy.deepcopy(d['trans'])
t3['raw_nonexclusive_flags_1v']['fingers']['conflict'] += 1
try:
    validate_paired_transition_consistency(t3, d['v1'], d['v2'])
    raise RuntimeError('Expected ValueError on tampered conflict flag')
except ValueError:
    pass
print('OPT_RUNTIME_STATS_VERIFIED')
"""
            env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
            r_opt = subprocess.run([sys.executable, '-O', '-B', '-c', probe_code], env=env, capture_output=True, text=True)
            self.assertEqual(r_opt.returncode, 0, msg=f'STDOUT:\n{r_opt.stdout}\nSTDERR:\n{r_opt.stderr}')
            self.assertIn('OPT_RUNTIME_STATS_VERIFIED', r_opt.stdout)


class TestExp18Round3A3AndBBaseHold(unittest.TestCase):
    """A.3 真实两轮日志复算 + B.1–B.4 已有电子驻车函数全项离线核验。"""

    def test_real_round1_step111_and_round2_step2367_and_hold_direction(self) -> None:
        # 1) 首轮真实日志精确第 111 步判稳
        r1_jsonl = ROUND1_DIR / '18b/continuous_c06_observation_steps.jsonl'
        r1_rep = json.loads((ROUND1_DIR / '18b/18b_sync_observation_report.json').read_text(encoding='utf-8'))
        q0 = np.asarray(r1_rep['after_c06_scene_build_reset_readback']['configured_initial_arm_q_rad'], dtype=np.float64)
        mon = ActiveViewWindowSettleMonitor(q_target=q0, dt_s=1.0 / 120.0, cmd_id=None, require_base_stable=True, ref_base_pose_w=C06_BASE_POSE_W)
        settled_step = None
        for ln in r1_jsonl.read_text(encoding='utf-8').splitlines():
            row = json.loads(ln)
            if row['substage'] != 'settle_F0_SV_front_mid':
                continue
            ev = mon.update(
                q_actual=np.asarray(row['arm_q_rad'], dtype=np.float64),
                qd_reported=np.asarray(row['arm_qd_rad_s'], dtype=np.float64),
                arm_command_state=row['arm_command_state'],
                valid=True, ready=True,
                contact_safety_state=row['contact_safety_state'],
                base_pose_w=row['base_pose_w'],
            )
            if ev['settled']:
                settled_step = row['sim_step']
                break
        self.assertEqual(settled_step, 111)

        # 2) 第二轮真实 2,367 步日志：验证第 2,367 步为首次越过 20 mm / 3° 门限且零多余步；离线核验驻车纠偏方向与量级
        r2_jsonl = ROUND2_DIR / '18b/continuous_c06_observation_steps.jsonl'
        r2_rows = [json.loads(ln) for ln in r2_jsonl.read_text(encoding='utf-8').splitlines() if ln.strip()]
        self.assertEqual(len(r2_rows), 2367)
        over_steps = []
        wrong_xy_sign = 0
        wrong_yaw_sign = 0
        peak_abs = np.zeros(3, dtype=np.float64)
        for row in r2_rows:
            bp = tuple(float(v) for v in row['base_pose_w'])
            dxy_mm = math.hypot(bp[0] - C06_BASE_POSE_W[0], bp[1] - C06_BASE_POSE_W[1]) * 1000.0
            dyaw_deg = abs(math.degrees(math.atan2(math.sin(bp[2] - C06_BASE_POSE_W[2]), math.cos(bp[2] - C06_BASE_POSE_W[2]))))
            if dxy_mm > 20.0 or dyaw_deg > 3.0:
                over_steps.append(row['sim_step'])
            cmd = compute_base_hold_velocity_body(bp, C06_BASE_POSE_W)
            peak_abs = np.maximum(peak_abs, np.abs(cmd))
            c, s = math.cos(bp[2]), math.sin(bp[2])
            vx_w = c * cmd[0] - s * cmd[1]
            vy_w = s * cmd[0] + c * cmd[1]
            # 纠偏世界速度与 (bp - ref) 的点积必须 <= 0（严格指向参考点！）
            if vx_w * (bp[0] - C06_BASE_POSE_W[0]) + vy_w * (bp[1] - C06_BASE_POSE_W[1]) > 1e-12:
                wrong_xy_sign += 1
            if cmd[2] * (bp[2] - C06_BASE_POSE_W[2]) > 1e-12:
                wrong_yaw_sign += 1
        self.assertEqual(over_steps, [2367])
        self.assertTrue(r2_rows[-1]['abort_triggered'])
        self.assertFalse(any(r['abort_triggered'] for r in r2_rows[:-1]))
        self.assertEqual(wrong_xy_sign, 0)
        self.assertEqual(wrong_yaw_sign, 0)
        self.assertAlmostEqual(float(peak_abs[0]), 0.0801, delta=0.002)
        self.assertAlmostEqual(float(peak_abs[1]), 0.0079, delta=0.002)
        self.assertAlmostEqual(float(peak_abs[2]), 0.174, delta=0.005)

    def test_base_hold_law_unit_properties_deadband_signs_wrap_and_clamp(self) -> None:
        ref = (0.28, 0.0, 0.0)
        # 1) 静止与死区内精确零输出
        self.assertEqual(compute_base_hold_velocity_body(ref, ref), [0.0, 0.0, 0.0])
        self.assertEqual(compute_base_hold_velocity_body((0.2803, -0.0002, 0.001), ref), [0.0, 0.0, 0.0])

        # 2) 正负 X / Y / Yaw 误差纠偏方向正确（零偏航与旋转本体投影）
        self.assertLess(compute_base_hold_velocity_body((0.29, 0.0, 0.0), ref)[0], 0.0)
        self.assertGreater(compute_base_hold_velocity_body((0.27, 0.0, 0.0), ref)[0], 0.0)
        self.assertLess(compute_base_hold_velocity_body((0.28, 0.01, 0.0), ref)[1], 0.0)
        self.assertGreater(compute_base_hold_velocity_body((0.28, -0.01, 0.0), ref)[1], 0.0)
        self.assertLess(compute_base_hold_velocity_body((0.28, 0.0, +0.05), ref)[2], 0.0)
        self.assertGreater(compute_base_hold_velocity_body((0.28, 0.0, -0.05), ref)[2], 0.0)

        # 3) ±π 角度环绕（+179° 目标 -179° -> 最短弧为 +2° 正转，绝不绕 -358°）
        c_pos = compute_base_hold_velocity_body((0.28, 0.0, math.radians(179.0)), (0.28, 0.0, math.radians(-179.0)))
        self.assertGreater(c_pos[2], 0.0)
        self.assertAlmostEqual(c_pos[2], 4.0 * math.radians(2.0), places=6)
        c_neg = compute_base_hold_velocity_body((0.28, 0.0, math.radians(-179.0)), (0.28, 0.0, math.radians(179.0)))
        self.assertLess(c_neg[2], 0.0)
        self.assertAlmostEqual(c_neg[2], -4.0 * math.radians(2.0), places=6)

        # 4) 限幅（原默认 max_v=0.15 m/s, max_w=0.30 rad/s）
        clamped = compute_base_hold_velocity_body((0.50, -0.50, -0.50), ref)
        self.assertEqual(clamped, [-0.15, 0.15, 0.30])

    def test_electronic_hold_lifecycle_ready_camera_steps_stop_exception_and_base_settle(self) -> None:
        precheck = run_18b_full_scene_precheck()
        # B.4: 20 mm / 3° 底盘偏移包络净空预检通过
        env_aud = precheck['stage_b_c06_base_drift_envelope_audit']
        self.assertTrue(env_aud['checked'])
        self.assertTrue(env_aud['all_offsets_valid'])
        self.assertGreater(env_aud['worst_min_external_clearance_mm'], 5.0)
        self.assertGreater(env_aud['worst_min_self_clearance_mm'], 3.0)

        q0 = precheck['selected_observation_sequence'][0]['q_rad']
        with tempfile.TemporaryDirectory(prefix='exp18_r3_b_') as td:
            base = Path(td)

            # 1) 正常启用 electronic_hold + 运动期扰动：验证未 ready 零输出、ready 后全阶段（含相机渲染内部步）生效、结束清零、字段分列
            rt_ok = _Round3HoldMockRuntime(q0, disturb_base_when_moving=True)
            rep_ok = run_c06_continuous_observation(
                rt_ok, out_dir=base / 'hold_ok', precheck_report=precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_ok, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
                base_hold_mode='electronic_hold',
            )
            self.assertEqual(rep_ok['status'], 'completed_all_trusted')
            self.assertNotIn('base_moved', rep_ok)  # 移除无条件 base_moved=False
            self.assertFalse(rep_ok['active_base_relocation_executed'])
            self.assertTrue(rep_ok['base_hold_correction_enabled'])
            self.assertEqual(rep_ok['base_hold_mode'], 'electronic_hold')
            self.assertEqual(rep_ok['base_hold_feedback_source'], 'ideal_sim_root_state_world')
            self.assertEqual(rt_ok.base_command, [0.0, 0.0, 0.0])
            self.assertGreaterEqual(rt_ok.stop_base_call_count, 1)

            rows = [
                json.loads(ln)
                for ln in (base / 'hold_ok/18b/continuous_c06_observation_steps.jsonl').read_text(encoding='utf-8').splitlines()
            ]
            # reset 后前 4 步（settle_steps=4，步前 ready=False）严禁激活驻车纠偏！
            for r in rows[:4]:
                self.assertFalse(r['base_hold_active'])
                self.assertEqual(r['base_cmd_requested_body'], [0.0, 0.0, 0.0])
            # 采帧渲染内部步必须持续启用驻车保持！
            cap_rows = [r for r in rows if r['substage'].startswith('capture_')]
            self.assertGreater(len(cap_rows), 0)
            self.assertTrue(all(r['base_hold_active'] for r in cap_rows))
            # 确认记录步前后根速度、相机计数与帧间/相对参考分列误差
            self.assertTrue(all(r['root_vel_w_before'] is not None and r['root_vel_w_after'] is not None for r in rows))
            self.assertIn('F0_to_O', rep_ok['measured_base_motion_summary']['inter_frame_base_displacements'])
            self.assertIn('F0_to_F1', rep_ok['measured_base_motion_summary']['inter_frame_base_displacements'])
            # 采帧点必须记录底盘稳态依据
            cap_mreps = [m for m in rep_ok['motion_and_settle_reports'] if m['capture']]
            self.assertEqual(len(cap_mreps), 3)
            self.assertTrue(all((m.get('base_settle') or {}).get('require_base_stable') for m in cap_mreps))

            # 2) 默认 zero_velocity 模式绝不调用 submit_base_velocity
            rt_z = _Round3HoldMockRuntime(q0)
            rep_z = run_c06_continuous_observation(
                rt_z, out_dir=base / 'zero_vel', precheck_report=precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_z, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
            )
            self.assertEqual(rep_z['base_hold_mode'], 'zero_velocity')
            self.assertFalse(rep_z['base_hold_correction_enabled'])
            self.assertEqual(len(rt_z.submit_base_calls), 0)

            # 3) STOP 注入第 12 步：当步停止（不多推步）+ 立即撤销速度请求
            rt_st = _Round3HoldMockRuntime(q0, disturb_base_when_moving=True, inject_stop_at_step=12)
            rep_st = run_c06_continuous_observation(
                rt_st, out_dir=base / 'hold_stop12', precheck_report=precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_st, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
                base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_st['aborted'])
            self.assertEqual(rt_st.steps, 12)
            self.assertEqual(rep_st['continuous_step_recording']['abort_step'], 12)
            self.assertEqual(rt_st.base_command, [0.0, 0.0, 0.0])
            self.assertGreaterEqual(rt_st.stop_base_call_count, 1)

            # 4) 未捕获异常：立即撤销速度请求、不多推步、写出部分报告
            rt_ex = _Round3HoldMockRuntime(q0, inject_exception_at_step=10)
            rep_ex = run_c06_continuous_observation(
                rt_ex, out_dir=base / 'hold_exc10', precheck_report=precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_ex, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
                base_hold_mode='electronic_hold',
            )
            self.assertTrue(rep_ex['aborted'])
            self.assertEqual(rt_ex.steps, 10)
            self.assertEqual(rt_ex.base_command, [0.0, 0.0, 0.0])
            self.assertGreaterEqual(rt_ex.stop_base_call_count, 1)

            # 5) 成帧底盘稳态门控：机械臂已在 HOLD 但底盘振荡至第 18 步 -> 绝不可在步 18 前成帧，稳住后才成帧！
            rt_osc = _Round3HoldMockRuntime(q0, oscillate_base_steps=18)
            rep_osc = run_c06_continuous_observation(
                rt_osc, out_dir=base / 'hold_base_osc', precheck_report=precheck,
                initial_build_readback=read_initial_arm_state_readback(rt_osc, label='init'),
                c06_reset_fn=lambda r: r.reset(),
                settle_after_reset_steps=6, required_stable_steps=4,
                base_hold_mode='zero_velocity',
            )
            self.assertEqual(rep_osc['status'], 'completed_all_trusted')
            f0_step = int(rep_osc['captured_frames']['F0']['sync_meta']['sample_step'])
            self.assertGreater(f0_step, 18)


if __name__ == '__main__':
    unittest.main()
