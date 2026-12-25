#!/usr/bin/env python3
"""exp18A (Round 4): 用第三轮真实逐步日志 + 真实 InProcessCommands/ArmTargetState 复现并验证命令 72 淘汰修复。

严格区分：
- 步 1..1185 为第三轮真实仿真记录回放（`recorded_r3_replay_real_feedback`）；
- 本脚本不伪造 1185 步之后的实测反馈。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP18_DIR = Path(__file__).resolve().parent
if str(EXP18_DIR) not in sys.path:
    sys.path.insert(0, str(EXP18_DIR))

from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.sim.commands import InProcessCommands
from run_18b_sync_observe_c06_isaac import ActiveViewWindowSettleMonitor

ROUND3_JSONL_DEFAULT = (
    ROOT
    / 'generated/experiments/exp18_sync_observation/20261224_135500_exp18_base_hold'
    / '18b/continuous_c06_observation_steps.jsonl'
)


class _RealCommandTableReplay(InProcessCommands):
    """使用生产 InProcessCommands 与 ArmTargetState 回放第三轮逐步日志（不修改命令表容量或策略）。"""

    def __init__(self, q_init: list[float]) -> None:
        self._init_commands()
        self.settle_steps = 0
        self._closed = False
        self.dt = 1.0 / 120.0
        self.steps = 0
        self.arm_joint_limits = None
        self.arm_velocity_limits = None
        self.arm_command = ArmTargetState(list(q_init))
        self.last_base_command = [0.0, 0.0, 0.0]
        self._q = list(q_init)

    def safety_ticket(self) -> tuple[int, int]:
        return (1, 0)

    def check_operation_safety(self, ticket=None) -> None:
        return None

    def actual_arm_q(self) -> list[float]:
        return list(self._q)


def replay_round3_cmd72_old_vs_fixed(jsonl_path: Path = ROUND3_JSONL_DEFAULT) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in Path(jsonl_path).read_text(encoding='utf-8').splitlines() if ln.strip()]
    if len(rows) != 1185:
        raise RuntimeError(f'Expected 1185 recorded Round-3 rows, got {len(rows)}')

    def _run_once(mode: str) -> dict[str, Any]:
        rt = _RealCommandTableReplay(rows[0]['arm_target_rad'])
        arm_cmd_id: int | None = None
        planned_steps: int | None = None
        via1_target: np.ndarray | None = None
        monitor: ActiveViewWindowSettleMonitor | None = None
        trace_tail: list[dict[str, Any]] = []
        base_submissions = 0
        key_error_at_step: int | None = None
        key_error_msg: str | None = None

        for r in rows:
            rt.steps = int(r['sim_step']) - 1
            if rt.steps == 116:
                via1_target = np.asarray(r['arm_target_rad'], dtype=np.float64)
                arm_cmd_id = rt.submit_arm_target(
                    via1_target.tolist(),
                    speed=0.50,
                    tolerance_rad=0.01,
                    timeout_s=15.0,
                )
                planned_steps = int(rt.arm_command.planned_steps)
                monitor = ActiveViewWindowSettleMonitor(
                    q_target=via1_target,
                    dt_s=rt.dt,
                    tolerance_rad=0.01,
                    stable_s=0.20,
                    stable_range_rad=0.002,
                    cmd_id=arm_cmd_id,
                    require_base_stable=False,
                    expected_safety_ticket=rt.safety_ticket(),
                    expected_reset_generation=1,
                    expected_arm_submit_seq=1,
                    require_full_command_metadata=True,
                )
            if r.get('base_hold_active'):
                rt.submit_base_velocity(r['base_cmd_requested_body'])
                base_submissions += 1
            rt.last_base_command = list(r['base_cmd_applied_body'])
            rt.arm_command.advance()
            rt.steps += 1
            rt._q = list(r['arm_q_rad'])
            rt._update_command_results()

            if arm_cmd_id is not None and monitor is not None:
                if mode == 'old_unconditional_poll':
                    try:
                        cmd_res = rt.command_result(arm_cmd_id)
                        if rt.steps >= 1183:
                            trace_tail.append({
                                'sim_step': rt.steps,
                                'data_provenance': 'recorded_r3_replay_real_feedback',
                                'arm_cmd_id': arm_cmd_id,
                                'arm_state_replayed': rt.arm_command.state,
                                'arm_state_recorded': r['arm_command_state'],
                                'command_status': cmd_res['status'],
                                'trajectory_complete': cmd_res['trajectory_complete'],
                                'actual_at_target': cmd_res['actual_at_target'],
                                'tracking_error_rad': round(float(cmd_res['tracking_error']), 6),
                                'command_table_size': len(rt._commands),
                                'cmd_present_in_history': arm_cmd_id in rt._commands,
                            })
                    except KeyError as exc:
                        key_error_at_step = rt.steps
                        key_error_msg = f'KeyError: {exc}'
                        trace_tail.append({
                            'sim_step': rt.steps,
                            'data_provenance': 'recorded_r3_replay_real_feedback',
                            'arm_cmd_id': arm_cmd_id,
                            'exception': key_error_msg,
                            'command_table_size': len(rt._commands),
                            'cmd_present_in_history': arm_cmd_id in rt._commands,
                        })
                        break
                elif mode == 'fixed_receipt_latch':
                    cmd_res = None
                    cmd_res_err = None
                    polled_history = False
                    if not monitor.receipt_latched:
                        polled_history = True
                        try:
                            cmd_res = rt.command_result(arm_cmd_id)
                        except KeyError as exc:
                            cmd_res_err = f'KeyError:{exc}'
                    ev = monitor.update(
                        q_actual=np.asarray(r['arm_q_rad'], dtype=np.float64),
                        qd_reported=np.asarray(r['arm_qd_rad_s'], dtype=np.float64),
                        arm_command_state=rt.arm_command.state,
                        valid=bool(r['robot_state_valid']),
                        ready=bool(r['robot_state_ready']),
                        contact_safety_state=str(r['contact_safety_state']),
                        command_result=cmd_res,
                        command_result_error=cmd_res_err,
                        base_pose_w=r['base_pose_w'],
                        base_vel_w=r.get('root_vel_w_after'),
                        sim_step=rt.steps,
                        arm_target_live=list(rt.arm_command.target),
                        safety_ticket_live=rt.safety_ticket(),
                        reset_generation_live=1,
                        arm_submit_seq_live=1,
                    )
                    if rt.steps >= 1183:
                        trace_tail.append({
                            'sim_step': rt.steps,
                            'data_provenance': 'recorded_r3_replay_real_feedback',
                            'arm_cmd_id': arm_cmd_id,
                            'polled_command_result': polled_history,
                            'cmd_present_in_history_audit_only': arm_cmd_id in rt._commands,
                            'receipt_latched': monitor.receipt_latched,
                            'succeeded_sim_step': monitor.succeeded_sim_step,
                            'window_len': len(monitor.window),
                            'window_required': monitor.window_samples,
                            'settled': ev['settled'],
                            'aborted': ev['aborted'],
                            'reason': ev['reason'],
                        })
                    if ev['aborted']:
                        break
                else:
                    raise ValueError(mode)

        return {
            'mode': mode,
            'arm_cmd_id': arm_cmd_id,
            'planned_steps': planned_steps,
            'base_hold_submissions_replayed': base_submissions,
            'key_error_at_step': key_error_at_step,
            'key_error_msg': key_error_msg,
            'receipt_latched': bool(monitor.receipt_latched) if monitor is not None else False,
            'succeeded_sim_step': monitor.succeeded_sim_step if monitor is not None else None,
            'succeeded_receipt': monitor.succeeded_receipt if monitor is not None else None,
            'final_window_len': len(monitor.window) if monitor is not None else 0,
            'trace_steps_1183_to_1185': trace_tail,
        }

    old_res = _run_once('old_unconditional_poll')
    fixed_res = _run_once('fixed_receipt_latch')

    # 运行时硬自检（-O 安全）
    if old_res['arm_cmd_id'] != 72 or old_res['key_error_at_step'] != 1185:
        raise RuntimeError(f'Old behavior did not reproduce cmd 72 KeyError at step 1185: {old_res}')
    if (
        fixed_res['arm_cmd_id'] != 72
        or not fixed_res['receipt_latched']
        or fixed_res['succeeded_sim_step'] != 1184
        or fixed_res['key_error_at_step'] is not None
        or fixed_res['final_window_len'] != 2
    ):
        raise RuntimeError(f'Fixed behavior failed on step 1184/1185 replay: {fixed_res}')
    step_1185_fixed = fixed_res['trace_steps_1183_to_1185'][-1]
    if step_1185_fixed['cmd_present_in_history_audit_only'] is not False or step_1185_fixed['polled_command_result'] is not False:
        raise RuntimeError(f'Expected cmd 72 evicted and not re-polled at step 1185: {step_1185_fixed}')

    return {
        'schema': 'exp18a_r4_cmd72_eviction_repro_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'eligible_for_physical_submission': False,
        'source_jsonl': str(Path(jsonl_path).resolve().relative_to(ROOT)),
        'recorded_steps_replayed': len(rows),
        'provenance_boundary_note': (
            '全部 1185 步均来自第三轮真实仿真逐步记录回放（recorded_r3_replay_real_feedback），'
            '未构造或冒充 1185 步之后的实测反馈。'
        ),
        'old_behavior_reproduction': old_res,
        'fixed_behavior_verification': fixed_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description='exp18A Round-4 reproduction of cmd 72 eviction on real Round-3 JSONL.')
    ap.add_argument('--jsonl', type=Path, default=ROUND3_JSONL_DEFAULT)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    rep = replay_round3_cmd72_old_vs_fixed(args.jsonl)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(
        f"[18A-Repro] OK cmd={rep['old_behavior_reproduction']['arm_cmd_id']} "
        f"old_keyerror_step={rep['old_behavior_reproduction']['key_error_at_step']} "
        f"fixed_succeeded_step={rep['fixed_behavior_verification']['succeeded_sim_step']} "
        f"fixed_step1185_window={rep['fixed_behavior_verification']['final_window_len']}/24"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
