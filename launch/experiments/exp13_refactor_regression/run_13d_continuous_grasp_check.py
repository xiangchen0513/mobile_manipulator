"""exp13 连续物理抓取单幕验收脚本（不修改冻结执行器与仿真运行时，严格只读观测）。

设计原则（严格落实 20261222_1745_gemini_continuous_grasp_check.md）：
1. 仅建场初始复位一次；进入观察阶段后严禁调用 reset / reset_shelf_scenario / 瞬移物体 / 绑定物体；
2. 沿用 C02 受限货架盒子（constrained_shelf_35 -> exp04_rack35_mixed，仅激活 box，隔离“采图后复位”单变量）、
   原双视（SV_front_mid -> SV_left_oblique）、OracleSegmenter 受控掩膜、IdealSimBasePoseProvider、
   offcenter_analytical、预算 k_plan_budget=16、GraspPlanner6D 与默认无前馈冻结位置控制；
3. 从观察结束时的真实底盘位姿与真实关节角规划，取第一条通过全部前筛与 4 段 OBB 预审计的合格候选交由公共
   `execute_grasp_6dof` 执行；若无合格路径则如实记录拒止，绝不重置、不换场、不强送；
4. 通过实验侧只读包装器 `ContinuousExecutionReadOnlyRecorder`（记录 `submit_arm_target` /
   `submit_gripper_target` / `stop_base` / `step` / `reset`，退出时完整恢复）按实际指令与计划路点顺序识别阶段，
   覆盖观察动作与抓取执行全部物理步，无法确定的阶段标 `unknown`（绝不按估计时长猜测），并将每步完整原始快照
   喂入 `StrictPhaseContactRecorder` 与逐物理步 JSONL；
5. 自动从既有的 `13bc_gating_and_store_audit.json` 导出 C06 四站位勘误表（零手工转录，不重跑历史规划）。

运行方式（笔记本 RTX 2060 须用 --device cpu；只允许单次短启动）：
  PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -B \
    launch/experiments/exp13_refactor_regression/run_13d_continuous_grasp_check.py \
    --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance \
    --out-dir generated/experiments/exp13_refactor_regression/<new_run_tag>
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.grasp_types import TrajectoryPlan, object_world_max_x
from mobile_manipulator.evaluation.contact_audit import StrictPhaseContactRecorder


def build_c06_four_base_correction_table(audit_13bc_json: Path | None = None) -> dict[str, Any]:
    """从原始 13bc JSON 自动生成 C06 四站位勘误表（零手工抄写，不重跑历史规划）。"""
    src_path = (
        Path(audit_13bc_json)
        if audit_13bc_json is not None
        else (ROOT / 'generated/experiments/exp13_refactor_regression/20261222_1715_offline_errata_verify/13bc_gating_and_store_audit.json')
    )
    data = json.loads(src_path.read_text(encoding='utf-8'))
    diag = data['direct_index_backend_diagnostic_separate_table']
    matrix = diag['base_pose_x_flip_matrix']

    by_vi: dict[int, list[dict[str, Any]]] = {}
    for row in matrix:
        by_vi.setdefault(int(row['view_index']), []).append(row)

    rows_out: list[dict[str, Any]] = []
    for vi in sorted(by_vi.keys()):
        group = by_vi[vi]
        bp = [float(x) for x in group[0]['base_pose_w']]
        vname = str(group[0]['view_name'])
        by_flip = {g['flip_setting']: g for g in group}
        rows_out.append({
            'view_index': vi,
            'view_name': vname,
            'base_x_m': round(bp[0], 6),
            'base_y_m': round(bp[1], 6),
            'base_yaw_rad': round(bp[2], 6),
            'base_yaw_deg': round(math.degrees(bp[2]), 3),
            'grasp_width_mm': group[0]['grasp_width_mm'],
            'l1_ok': bool(group[0]['l1_ok']),
            'online_col_ok': bool(group[0]['online_col_ok']),
            'finger_approach_target_hits': int(group[0]['finger_approach_target_hits']),
            'backend_valid_both': bool(by_flip['both_(False,True)']['backend_plan_valid']),
            'backend_valid_fixed_False': bool(by_flip['fixed_False']['backend_plan_valid']),
            'backend_valid_fixed_True': bool(by_flip['fixed_True']['backend_plan_valid']),
            'backend_tcp_pos_err_mm_if_valid': by_flip['fixed_True']['backend_tcp_pos_err_mm'],
            'backend_tcp_rot_err_deg_if_valid': by_flip['fixed_True']['backend_tcp_rot_err_deg'],
            'eligible_for_physical_submission_any_flip': any(bool(g['eligible_for_physical_submission']) for g in group),
        })

    assert len(matrix) == 12
    assert all(not bool(g['eligible_for_physical_submission']) for g in matrix)
    return {
        'source_json': str(src_path.relative_to(ROOT)) if src_path.is_relative_to(ROOT) else str(src_path),
        'total_matrix_combinations': len(matrix),
        'eligible_for_physical_submission_count': 0,
        'four_base_rows': rows_out,
    }


def _build_expected_waypoint_schedule(plan: TrajectoryPlan) -> list[tuple[str, str, np.ndarray]]:
    """根据已规划 TrajectoryPlan 构造 execute_grasp_6dof 严格下发顺序的期望机械臂路点表。"""
    sched: list[tuple[str, str, np.ndarray]] = []
    if plan.q_transit is not None:
        sched.append(('transit', 'transit', np.asarray(plan.q_transit, dtype=np.float64)))
    if plan.q_pregrasp is not None:
        sched.append(('pregrasp', 'pregrasp', np.asarray(plan.q_pregrasp, dtype=np.float64)))
    if plan.q_grasp is not None:
        sched.append(('approach', 'approach', np.asarray(plan.q_grasp, dtype=np.float64)))

    if plan.retract_mode == 'shelf_extract' and plan.q_micro_lift is not None and plan.q_extract_waypoints:
        sched.append(('micro_lift', 'micro_lift', np.asarray(plan.q_micro_lift, dtype=np.float64)))
        for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
            sched.append(('extract', f'extract_wp_{wp_i}', np.asarray(q_wp, dtype=np.float64)))
        if plan.q_lift is not None and not np.allclose(plan.q_lift, plan.q_extract_waypoints[-1], atol=1e-3):
            sched.append(('post_lift', 'post_lift', np.asarray(plan.q_lift, dtype=np.float64)))
    elif plan.q_lift is not None:
        sched.append(('post_lift', 'lift', np.asarray(plan.q_lift, dtype=np.float64)))
    return sched


class ContinuousExecutionReadOnlyRecorder:
    """实验侧只读逐步记录器：通过拦截指令与 step 记录每个物理步，不改任何控制/执行/安全行为。

    阶段判定完全由外部观察入口及 `execute_grasp_6dof` 实际下发的 `submit_arm_target` /
    `submit_gripper_target` / `stop_base` + `command_result` 决定，绝不靠估计时长填充。
    任何无法匹配预期计划路点或预期指令序列的步骤均诚实标为 `unknown`。
    """

    def __init__(
        self,
        runtime,
        *,
        target_object_name: str,
        target_prim_prefix: str,
        target_eval_spec,
        shelf_front_edge_x: float,
        support_colliders: tuple[str, ...] | list[str],
        initial_event_sequence: int,
        base_pose_reader=None,
        target_state_reader=None,
        jsonl_path: Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.target_object_name = str(target_object_name)
        self.target_prim_prefix = str(target_prim_prefix)
        self.target_eval_spec = target_eval_spec
        self.shelf_front_edge_x = float(shelf_front_edge_x)
        self.base_pose_reader = base_pose_reader
        self.target_state_reader = target_state_reader
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None

        self.contact_recorder = StrictPhaseContactRecorder(
            target_prim_prefix=self.target_prim_prefix,
            support_colliders=support_colliders,
            initial_event_sequence=int(initial_event_sequence),
        )
        self._last_logged_ev_seq = int(initial_event_sequence)

        self._mode: str = 'idle'  # 'idle' | 'observe' | 'grasp_exec'
        self._phase: str = 'unknown'
        self._substage: str = 'idle'
        self._schedule: list[tuple[str, str, np.ndarray]] = []
        self._next_wp_idx: int = 0
        self._pre_open_cmd: float | None = None
        self._close_commanded: bool = False
        self._last_arm_cmd_id: Any = None
        self._pending_hold_on_next_step: bool = False

        self.reset_calls_during_recording: int = 0
        self.phase_transitions: list[dict[str, Any]] = []
        self.step_telemetry: list[dict[str, Any]] = []
        self._jsonl_fp = None
        self._attached: bool = False
        self._originals: dict[str, Any] = {}

    def attach(self) -> None:
        if self._attached:
            return
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_fp = self.jsonl_path.open('w', encoding='utf-8')

        for attr in ('step', 'submit_arm_target', 'submit_gripper_target', 'stop_base', 'reset'):
            if hasattr(self.runtime, attr):
                self._originals[attr] = getattr(self.runtime, attr)

        self.runtime.step = self._wrapped_step
        if 'submit_arm_target' in self._originals:
            self.runtime.submit_arm_target = self._wrapped_submit_arm_target
        if 'submit_gripper_target' in self._originals:
            self.runtime.submit_gripper_target = self._wrapped_submit_gripper_target
        if 'stop_base' in self._originals:
            self.runtime.stop_base = self._wrapped_stop_base
        if 'reset' in self._originals:
            self.runtime.reset = self._wrapped_reset
        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return
        for attr, orig in self._originals.items():
            setattr(self.runtime, attr, orig)
        self._originals.clear()
        if self._jsonl_fp is not None:
            self._jsonl_fp.close()
            self._jsonl_fp = None
        self._attached = False

    def _set_phase(self, phase: str, substage: str, trigger: str) -> None:
        if phase != self._phase or substage != self._substage:
            self._phase = phase
            self._substage = substage
            self.phase_transitions.append({
                'after_sim_step': int(self.runtime.steps),
                'phase': phase,
                'substage': substage,
                'trigger': trigger,
            })

    def begin_observation(self, view_name: str) -> None:
        self._mode = 'observe'
        self._pending_hold_on_next_step = False
        self._set_phase('observe', f'observe:{view_name}', trigger='begin_observation')

    def begin_grasp_execution(self, plan: TrajectoryPlan, *, pre_open_cmd: float) -> None:
        self._mode = 'grasp_exec'
        self._schedule = _build_expected_waypoint_schedule(plan)
        self._next_wp_idx = 0
        self._pre_open_cmd = float(pre_open_cmd)
        self._close_commanded = False
        self._last_arm_cmd_id = None
        self._pending_hold_on_next_step = False
        self._set_phase('unknown', 'grasp_exec_armed_awaiting_first_command', trigger='begin_grasp_execution')

    def _wrapped_reset(self, *args, **kwargs):
        self.reset_calls_during_recording += 1
        return self._originals['reset'](*args, **kwargs)

    def _wrapped_submit_gripper_target(self, target_opening, *args, **kwargs):
        val = float(target_opening)
        if self._mode == 'grasp_exec':
            if self._next_wp_idx == 0 and self._pre_open_cmd is not None and abs(val - self._pre_open_cmd) < 1e-3:
                self._set_phase('preopen', 'preopen_gripper', trigger=f'submit_gripper_target({val:.4f})')
            elif self._phase == 'approach' and abs(val) < 1e-4:
                self._close_commanded = True
                self._set_phase('close', 'close_gripper', trigger=f'submit_gripper_target({val:.4f})')
            else:
                self._set_phase('unknown', f'unexpected_gripper_target({val:.4f})', trigger='submit_gripper_target')
        return self._originals['submit_gripper_target'](target_opening, *args, **kwargs)

    def _wrapped_submit_arm_target(self, q_target, *args, **kwargs):
        cmd_id = self._originals['submit_arm_target'](q_target, *args, **kwargs)
        if self._mode == 'grasp_exec':
            q_arr = np.asarray(q_target, dtype=np.float64).reshape(-1)
            matched = False
            if self._next_wp_idx < len(self._schedule):
                exp_phase, exp_sub, exp_q = self._schedule[self._next_wp_idx]
                # Require close command before advancing past approach into micro_lift / post_lift!
                close_ok = (exp_phase not in ('micro_lift', 'extract', 'post_lift')) or self._close_commanded
                if close_ok and q_arr.shape == exp_q.shape and np.allclose(q_arr, exp_q, rtol=0.0, atol=1e-5):
                    self._next_wp_idx += 1
                    self._last_arm_cmd_id = cmd_id
                    self._set_phase(exp_phase, exp_sub, trigger=f'submit_arm_target(wp#{self._next_wp_idx - 1})')
                    matched = True
            if not matched:
                self._last_arm_cmd_id = cmd_id
                self._set_phase('unknown', 'unmatched_arm_waypoint', trigger='submit_arm_target_unmatched')
        return cmd_id

    def _wrapped_stop_base(self, *args, **kwargs):
        res = self._originals['stop_base'](*args, **kwargs)
        if (
            self._mode == 'grasp_exec'
            and self._next_wp_idx == len(self._schedule)
            and self._phase in ('post_lift', 'extract')
            and self._last_arm_cmd_id is not None
        ):
            cmd_st = self.runtime.command_result(self._last_arm_cmd_id)
            if isinstance(cmd_st, dict) and cmd_st.get('status') in ('succeeded', 'target_generated'):
                self._pending_hold_on_next_step = True
        return res

    def _read_base_pose(self) -> list[float]:
        if self.base_pose_reader is not None:
            bp = self.base_pose_reader(self.runtime)
            return [round(float(x), 6) for x in bp]
        from mobile_manipulator.control.mobile_base_nav import read_runtime_base_pose_world
        bp = read_runtime_base_pose_world(self.runtime)
        return [round(float(x), 6) for x in bp]

    def _read_target_state(self) -> tuple[np.ndarray, np.ndarray]:
        if self.target_state_reader is not None:
            return self.target_state_reader(self.runtime)
        t_obj = self.runtime.scene.objects[self.target_object_name]
        st = t_obj.data.root_state_w[0].detach().cpu().numpy()
        return np.asarray(st[:3], dtype=np.float64), np.asarray(st[3:7], dtype=np.float64)

    def _wrapped_step(self, *args, **kwargs):
        if self._pending_hold_on_next_step:
            self._pending_hold_on_next_step = False
            self._set_phase('hold', 'hold_2s', trigger='post_final_lift_stop_base_next_step')

        snap_out = self._originals['step'](*args, **kwargs)
        if snap_out is None:
            return None

        sim_step = int(self.runtime.steps)
        dt = float(getattr(self.runtime, 'dt', 1.0 / 120.0))
        cs_state = str(self.runtime.contact_safety.state)
        col_snap = self.runtime.collision_state

        step_audit_row = self.contact_recorder.record_step(
            sim_step=sim_step,
            phase=self._phase,
            snapshot=col_snap,
            contact_safety_state=cs_state,
            step_impulses=None,  # Isaac CPU ContactObservation does not expose contact force/impulse vectors -> explicitly not_recorded!
        )

        q_now = np.asarray(self.runtime.actual_arm_q(), dtype=np.float64)
        q_tgt = np.asarray(self.runtime.arm_command.target, dtype=np.float64)
        g_now = float(self.runtime.actual_gripper_opening())
        g_tgt = float(self.runtime.gripper.opening)
        bp_w = self._read_base_pose()
        t_pos, t_quat = self._read_target_state()
        t_max_x = float(object_world_max_x(self.target_eval_spec, t_pos, t_quat))
        ext_clr_mm = round((self.shelf_front_edge_x - t_max_x) * 1000.0, 3)

        # Compact lossless raw contact record for JSONL (new events since last step + full active pairs)
        new_raw_events = []
        raw_ev_seq = None
        if isinstance(col_snap, dict):
            raw_ev_seq = col_snap.get('event_sequence')
            for ev in (col_snap.get('recent_events') or []):
                if isinstance(ev, dict) and isinstance(ev.get('sequence'), int) and ev['sequence'] > self._last_logged_ev_seq:
                    new_raw_events.append({
                        'sequence': ev['sequence'],
                        'event_type': ev.get('event_type'),
                        'pair': ev.get('pair'),
                        'category': ev.get('category'),
                        'policy_reason': (ev.get('policy') or {}).get('reason') if isinstance(ev.get('policy'), dict) else None,
                        'policy_shared_stop': (ev.get('policy') or {}).get('shared_stop') if isinstance(ev.get('policy'), dict) else None,
                    })
            if isinstance(raw_ev_seq, int):
                self._last_logged_ev_seq = max(self._last_logged_ev_seq, raw_ev_seq)

        active_compact = []
        if isinstance(col_snap, dict) and isinstance(col_snap.get('active_pairs'), list):
            for ap in col_snap['active_pairs']:
                if isinstance(ap, dict):
                    pol = ap.get('policy') if isinstance(ap.get('policy'), dict) else {}
                    active_compact.append({
                        'pair': ap.get('pair'),
                        'category': ap.get('category'),
                        'policy_reason': pol.get('reason'),
                        'policy_shared_stop': pol.get('shared_stop'),
                    })

        row = {
            'sim_step': sim_step,
            'sim_time_s': round(sim_step * dt, 5),
            'phase': self._phase,
            'substage': self._substage,
            'arm_q': [round(float(x), 5) for x in q_now],
            'arm_target': [round(float(x), 5) for x in q_tgt],
            'base_pose_w': bp_w,
            'gripper_opening': round(g_now, 4),
            'gripper_target': round(g_tgt, 4),
            'target_pos_w': [round(float(x), 5) for x in t_pos],
            'target_quat_w': [round(float(x), 5) for x in t_quat],
            'target_max_x_m': round(t_max_x, 5),
            'shelf_exit_clearance_mm': ext_clr_mm,
            'contact_safety_state': cs_state,
            'raw_event_sequence': raw_ev_seq,
            'raw_new_sequences': step_audit_row['raw_new_sequences'],
            'active_pairs': active_compact,
            'new_events': new_raw_events,
            'sustained_audit_categories': [x['audit_category'] for x in step_audit_row['sustained_contacts']],
            'transient_audit_categories': [x['audit_category'] for x in step_audit_row['transient_contacts']],
        }
        self.step_telemetry.append(row)
        if self._jsonl_fp is not None:
            self._jsonl_fp.write(json.dumps(row, ensure_ascii=False) + '\n')
        return snap_out

    def build_summary(self, *, target_z_init_m: float) -> dict[str, Any]:
        cs = self.contact_recorder.summary()
        phase_counts = Counter(r['phase'] for r in self.step_telemetry)
        steps = [r['sim_step'] for r in self.step_telemetry]
        step_deltas = sorted({steps[i + 1] - steps[i] for i in range(len(steps) - 1)}) if len(steps) >= 2 else []

        # Independent kinematic/geometric verification directly from per-step records
        extract_rows = [r for r in self.step_telemetry if r['phase'] == 'extract']
        hold_rows = [r for r in self.step_telemetry if r['phase'] == 'hold']
        extract_end_row = extract_rows[-1] if extract_rows else None
        hold_end_row = hold_rows[-1] if hold_rows else None

        hold_span_s = (
            round(hold_rows[-1]['sim_time_s'] - hold_rows[0]['sim_time_s'] + float(getattr(self.runtime, 'dt', 1.0 / 120.0)), 4)
            if hold_rows else 0.0
        )
        hold_min_dz_mm = (
            round(min(r['target_pos_w'][2] - target_z_init_m for r in hold_rows) * 1000.0, 3)
            if hold_rows else None
        )
        hold_min_clr_mm = (
            round(min(r['shelf_exit_clearance_mm'] for r in hold_rows), 3)
            if hold_rows else None
        )

        return {
            'total_physics_steps_recorded': len(self.step_telemetry),
            'sim_step_range': ([steps[0], steps[-1]] if steps else None),
            'sim_step_increments': step_deltas,
            'contiguous_every_physics_step': (step_deltas == [1] if len(steps) >= 2 else len(steps) == 1),
            'reset_calls_after_observe_start': int(self.reset_calls_during_recording),
            'no_reset_after_observe_verified': (self.reset_calls_during_recording == 0),
            'unknown_phase_step_count': int(phase_counts.get('unknown', 0)),
            'step_counts_by_phase': dict(phase_counts),
            'phase_transitions': list(self.phase_transitions),
            'independent_step_geometry_check': {
                'target_z_init_m': round(float(target_z_init_m), 5),
                'extract_end_clearance_mm': (extract_end_row['shelf_exit_clearance_mm'] if extract_end_row else None),
                'extract_end_max_x_m': (extract_end_row['target_max_x_m'] if extract_end_row else None),
                'hold_step_count': len(hold_rows),
                'hold_duration_s': hold_span_s,
                'hold_min_dz_mm': hold_min_dz_mm,
                'hold_end_dz_mm': (round((hold_end_row['target_pos_w'][2] - target_z_init_m) * 1000.0, 3) if hold_end_row else None),
                'hold_min_clearance_mm': hold_min_clr_mm,
                'hold_end_clearance_mm': (hold_end_row['shelf_exit_clearance_mm'] if hold_end_row else None),
                'criteria_extract_clear_gt_0': (extract_end_row is not None and extract_end_row['shelf_exit_clearance_mm'] > 0.0),
                'criteria_hold_clear_gt_0_all_steps': (hold_min_clr_mm is not None and hold_min_clr_mm > 0.0),
                'criteria_hold_lift_ge_100mm_all_steps': (hold_min_dz_mm is not None and hold_min_dz_mm >= 100.0),
                'criteria_hold_duration_ge_2s': (hold_span_s >= 2.0 - 1e-3),
            },
            'strict_contact_audit': cs,
        }


def _save_rgbd_png(rgb: np.ndarray, depth_m: np.ndarray, valid_depth: np.ndarray, target_mask: np.ndarray, out_png: Path) -> None:
    from PIL import Image
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)[:, :, :3].copy()
    if target_mask is not None and target_mask.shape == rgb_u8.shape[:2]:
        m = np.asarray(target_mask, dtype=bool)
        rgb_u8[m] = (0.72 * rgb_u8[m] + 0.28 * np.array([0, 230, 255])).astype(np.uint8)
    d = np.asarray(depth_m, dtype=np.float32)
    vd = np.asarray(valid_depth, dtype=bool) & np.isfinite(d) & (d > 0.05) & (d < 2.0)
    d_norm = np.zeros(d.shape, dtype=np.uint8)
    if vd.any():
        lo, hi = float(np.percentile(d[vd], 2)), float(np.percentile(d[vd], 98))
        span = max(hi - lo, 1e-3)
        d_norm[vd] = np.clip((1.0 - (d[vd] - lo) / span) * 235 + 20, 0, 255).astype(np.uint8)
    d_rgb = np.stack(
        [d_norm, np.clip(d_norm * 0.9, 0, 255).astype(np.uint8), np.where(vd, 255 - d_norm // 2, 30).astype(np.uint8)],
        axis=-1,
    )
    canvas = np.concatenate([rgb_u8, np.full((rgb_u8.shape[0], 6, 3), 240, dtype=np.uint8), d_rgb], axis=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_png)


def _run_single_continuous_c02_episode(runtime, out_dir: Path) -> dict[str, Any]:
    from mobile_manipulator.config import ARM_CONTROL_CFG
    from mobile_manipulator.control.mobile_base_nav import read_runtime_base_pose_world
    from mobile_manipulator.grasping.generators import create_grasp_generator
    from mobile_manipulator.grasping.interface import (
        GraspObservationInput,
        GripperFrameAdapter,
        check_adapted_grasp_online_collisions,
        evaluate_proposals_four_stages,
    )
    from mobile_manipulator.perception.geometry_fit import fit_single_view_geometry
    from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
    from mobile_manipulator.perception.segmenter import OracleSegmenter, target_class_to_shape_family
    from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
    from mobile_manipulator.scene.formal_scenes import resolve_scene_name
    from mobile_manipulator.tasks.grasp_executor_6dof import (
        GraspPlanner6D,
        build_static_fixture_shapes,
        execute_grasp_6dof,
    )
    from mobile_manipulator.tasks.mobile_active_actions import (
        execute_viewpoint_capture,
        resolve_safe_viewpoints,
    )
    from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
    from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec

    t0 = time.perf_counter()
    cfg = runtime.scene.cfg
    static_shapes = build_static_fixture_shapes(cfg)
    sc_c02 = ShelfScenarioSpec(
        scenario_id='C02_shelf_simple_box',
        category='batch1_shelf_simple_box',
        scene_name='exp04_rack35_mixed',
        target_object='box',
        target_class='box',
        active_objects={'box': (1.05, 0.00, 0.0)},
        base_pose=(0.28, 0.00, 0.0),
        view_sequence=('SV_front_mid', 'SV_left_oblique'),
        description='exp13 单幕连续物理验收 C02_shelf_simple_box（无采图后复位、冻结默认无前馈控制、公共 execute_grasp_6dof）',
    )

    # ONLY initial scene build reset! Strictly NO reset after this point!
    reset_shelf_scenario(runtime, sc_c02, render=False, settle_steps=35)
    t_spec = runtime.scene.specs['box']
    t_pos_init, t_quat_init = runtime.scene.object_pose('box')
    q_after_init_reset = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
    bp_after_init_reset = tuple(float(v) for v in read_runtime_base_pose_world(runtime))
    init_step_num = int(runtime.steps)
    init_ev_seq = int(runtime.collision_observer.event_sequence)

    steps_jsonl = out_dir / 'continuous_c02_steps.jsonl'
    recorder = ContinuousExecutionReadOnlyRecorder(
        runtime,
        target_object_name='box',
        target_prim_prefix=t_spec.prim_path,
        target_eval_spec=t_spec,
        shelf_front_edge_x=float(cfg.shelf_front_edge_x),
        support_colliders=tuple(runtime.collision_observer.support_colliders),
        initial_event_sequence=init_ev_seq,
        jsonl_path=steps_jsonl,
    )

    planner = GraspPlanner6D(table_height_m=float(cfg.shelf_floor_height))
    pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
    fus = MultiViewSceneFusion(
        pose_provider=pp,
        static_fixture_shapes=static_shapes,
        rm4d=None,
        floor_z_m=float(cfg.shelf_floor_height),
        shelf_clearance_m=float(cfg.shelf_clearance_m),
        shelf_front_edge_x=float(cfg.shelf_front_edge_x),
    )
    seg = OracleSegmenter(min_target_pixels=80)

    view_records: list[dict[str, Any]] = []
    cam_poses_w: list[np.ndarray] = []
    stop_reason = 'completed'
    aborted_during_observe = False

    recorder.attach()
    try:
        # 1) Live 2-view wrist RGB-D capture (every physics step recorded under phase='observe')
        for vn in sc_c02.view_sequence:
            recorder.begin_observation(vn)
            ov, _, _ = fus.build_online_validator()
            q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
            vps = resolve_safe_viewpoints(fus, q_cur=q_cur, planner=planner, online_validator=ov, view_names=(vn,))
            if not vps:
                view_records.append({'view_name': vn, 'captured': False, 'reason': 'viewpoint_unresolved'})
                aborted_during_observe = True
                stop_reason = f'observe_viewpoint_unresolved:{vn}'
                break
            ok_v, frame, tr_v, r_v = execute_viewpoint_capture(
                runtime, vps[0], speed=1.8, render=False, base_hold_pose_w=sc_c02.base_pose
            )
            if runtime.contact_safety.state != 'NORMAL':
                view_records.append({
                    'view_name': vn, 'captured': False, 'reason': f'contact_safety_stop:{runtime.contact_safety.state}',
                })
                aborted_during_observe = True
                stop_reason = f'observe_contact_safety_stop:{vn}'
                break
            if not ok_v or frame is None:
                view_records.append({'view_name': vn, 'captured': False, 'reason': f'capture_failed:{r_v}'})
                aborted_during_observe = True
                stop_reason = f'observe_capture_failed:{vn}:{r_v}'
                break
            rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
            depth_m = np.asarray(frame.depth_m, dtype=np.float32)
            sres = seg.predict(
                rgb=rgb, target_class='box', depth_m=depth_m,
                context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
            )
            fus.update(frame, sres)
            cam_poses_w.append(np.asarray(frame.T_world_optical, dtype=np.float64).copy())
            png_p = out_dir / f'observe_{vn}_rgbd.png'
            _save_rgbd_png(rgb, depth_m, frame.valid_depth, sres.target_mask, png_p)
            view_records.append({
                'view_name': vn,
                'captured': True,
                'arm_travel_rad': round(float(tr_v), 4),
                'target_mask_pixels': int(sres.target_mask.sum()),
                'obstacle_mask_pixels': int(sres.obstacle_mask.sum()),
                'q_after_view': [round(float(x), 5) for x in runtime.actual_arm_q()],
                'base_pose_after_view': [round(float(x), 6) for x in read_runtime_base_pose_world(runtime)],
                'rgbd_png': str(png_p.relative_to(ROOT)),
            })

        # 2) NO RESET! Plan directly from real post-observation joint & base feedback!
        q_post_obs = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
        bp_post_obs = tuple(float(v) for v in read_runtime_base_pose_world(runtime))
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
        q_diff_from_home = float(np.max(np.abs(q_post_obs - q_home)))
        t_pos_post_obs, _ = runtime.scene.object_pose('box')
        target_drift_during_obs_mm = float(np.linalg.norm(t_pos_post_obs - t_pos_init) * 1000.0)

        pre_exec_audit: dict[str, Any] = {
            'continuous_no_reset_after_observe': True,
            'q_after_init_reset': [round(float(x), 5) for x in q_after_init_reset],
            'q_post_observe_plan_start': [round(float(x), 5) for x in q_post_obs],
            'q_post_observe_max_diff_from_home_rad': round(q_diff_from_home, 5),
            'base_pose_after_init_reset': [round(float(x), 6) for x in bp_after_init_reset],
            'base_pose_post_observe_plan_start': [round(float(x), 6) for x in bp_post_obs],
            'target_drift_during_observe_mm': round(target_drift_during_obs_mm, 3),
            'contact_safety_before_plan': str(runtime.contact_safety.state),
            'feedforward_enabled': False,
            'control_mode': 'frozen_default_position_control',
            'executor_entry': 'mobile_manipulator.tasks.grasp_executor_6dof::execute_grasp_6dof',
            'assumptions_disclosed': {
                'segmentation': 'OracleSegmenter (controlled sim instance mask)',
                'localization': 'IdealSimBasePoseProvider (ideal sim base pose)',
                'active_objects': {'box': [1.05, 0.0, 0.0]},
                'active_neighbors_count': 0,
                'force_impulse_telemetry': 'not_recorded (Isaac CPU ContactObservation exposes position/normal/separation_m only)',
            },
        }

        exec_report_dict: dict[str, Any] | None = None
        executed_grasp = False
        rejected_before_execution = False

        if not aborted_during_observe:
            online_val, obs_shapes, obs_pts_w = fus.build_online_validator()
            assert not online_val.has_dynamic_scene_gt_shapes(), 'GT leakage in online validator!'
            t_pts_w = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
            cam_list = fus.view_target_camera_positions_task or fus.view_camera_positions_task
            mean_cam = np.mean(np.stack(cam_list, axis=0), axis=0) if cam_list else np.array([0.6, 0.0, 0.7])
            est = fit_single_view_geometry(
                t_pts_w,
                mean_cam,
                table_height_m=float(cfg.shelf_floor_height),
                shape_family_hint=target_class_to_shape_family('box'),
            )
            obs = GraspObservationInput(
                target_points_w=t_pts_w,
                obstacle_points_w=obs_pts_w,
                base_pose_w=bp_post_obs,
                camera_poses_w=tuple(cam_poses_w),
                floor_z_m=float(cfg.shelf_floor_height),
                shelf_front_edge_x=float(cfg.shelf_front_edge_x),
                shelf_clearance_m=float(cfg.shelf_clearance_m),
                retract_mode='shelf_extract',
                target_class='box',
                est_geometry=est,
                local_grid=fus.local_grid,
                view_frames_history=tuple(fus.view_frames_history),
                task_frame=fus.task_frame,
                T_world_camera_latest=(cam_poses_w[-1] if cam_poses_w else None),
            )
            gen = create_grasp_generator('offcenter_analytical')
            proposals = gen.generate(obs)
            adapter = GripperFrameAdapter()
            ev = evaluate_proposals_four_stages(
                proposals,
                obs,
                adapter=adapter,
                planner=planner,
                validator=online_val,
                q_plan_start=q_post_obs,
                k_plan_budget=16,
                rm4d=None,
                rm4d_min_threshold=None,
                use_method_raw_score_order=True,
                enable_online_gripper_target_check=True,
                require_held_object_check=True,
                check_closing_sweep=True,
            )
            pre_exec_audit.update({
                'n_stage1_raw': int(ev.n_stage1_raw_proposals),
                'n_stage2_adapted_ok': int(ev.n_stage2_adapted_ok),
                'n_stage2_l1_pass': int(ev.n_stage2_l1_pass),
                'n_stage2_prefilter_pass': int(ev.n_stage2_prefilter_pass),
                'n_stage3_entered_plan': int(ev.n_stage3_entered_plan),
                'n_stage3_plan_feasible': int(ev.n_stage3_plan_feasible),
                'stage2_reject_reasons': dict(ev.stage2_reject_reasons),
                'stage3_failure_stages': dict(ev.stage3_failure_stages),
                'feasible_candidate_ids': [it.adapted.proposal.candidate_id for it in ev.planned_feasible],
            })

            if not ev.planned_feasible:
                rejected_before_execution = True
                stop_reason = 'no_online_feasible_candidate_from_post_observe_pose'
                pre_exec_audit['pre_execution_gate_passed'] = False
            else:
                pick = ev.planned_feasible[0]
                chosen_grasp = pick.adapted.grasp
                chosen_plan = pick.plan
                l1_ok, l1_rsn = planner.check_geometry_applicable(chosen_grasp)
                col_ok = check_adapted_grasp_online_collisions(chosen_grasp, obs)
                gate_ok = bool(
                    pick.adapted.adapted_ok
                    and l1_ok
                    and col_ok['ok']
                    and (bool(chosen_plan.flipped_180) in col_ok['allowed_flips'])
                    and chosen_plan.valid
                    and bool(chosen_plan.held_object_checked)
                    and (chosen_plan.pregrasp_validation is None or chosen_plan.pregrasp_validation.valid)
                    and (chosen_plan.approach_validation is None or chosen_plan.approach_validation.valid)
                    and (chosen_plan.closing_validation is None or chosen_plan.closing_validation.valid)
                    and (chosen_plan.extract_validation is None or chosen_plan.extract_validation.valid)
                    and runtime.contact_safety.state == 'NORMAL'
                )
                pre_exec_audit.update({
                    'selected_candidate_id': str(pick.adapted.proposal.candidate_id),
                    'selected_pre_rank': int(pick.pre_rank),
                    'selected_grasp_width_mm': round(float(chosen_grasp.grasp_width_m) * 1000.0, 3),
                    'selected_pregrasp_opening_mm': round(float(chosen_grasp.resolved_pregrasp_opening_m()) * 1000.0, 3),
                    'selected_flipped_180': bool(chosen_plan.flipped_180),
                    'l1_ok': bool(l1_ok),
                    'l1_reason': str(l1_rsn),
                    'online_col_ok': bool(col_ok['ok']),
                    'online_col_allowed_flips': list(col_ok['allowed_flips']),
                    'held_object_checked': bool(chosen_plan.held_object_checked),
                    'held_object_proxy_source': str(chosen_plan.held_object_proxy_source),
                    'pregrasp_clearance_mm': round(float(chosen_plan.pregrasp_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.pregrasp_validation else None,
                    'approach_clearance_mm': round(float(chosen_plan.approach_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.approach_validation else None,
                    'closing_clearance_mm': round(float(chosen_plan.closing_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.closing_validation else None,
                    'extract_clearance_mm': round(float(chosen_plan.extract_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.extract_validation else None,
                    'tcp_ik_pos_err_mm': round(float(chosen_plan.tcp_pos_err_m) * 1000.0, 3),
                    'tcp_ik_rot_err_deg': round(float(chosen_plan.tcp_rot_err_deg), 3),
                    'min_joint_margin_deg': round(float(chosen_plan.min_joint_margin_deg), 3),
                    'pre_execution_gate_passed': gate_ok,
                })
                if not gate_ok:
                    rejected_before_execution = True
                    stop_reason = 'pre_execution_gate_failed'
                else:
                    recorder.begin_grasp_execution(
                        chosen_plan,
                        pre_open_cmd=chosen_grasp.pregrasp_gripper_command(),
                    )
                    exec_report = execute_grasp_6dof(
                        runtime,
                        planner,
                        online_val,
                        chosen_grasp,
                        trial_name='exp13_13d_continuous_C02_no_reset',
                        object_name='box',
                        angle_label='continuous_online_offcenter_top1',
                        base_pose=bp_post_obs,
                        render=False,
                        online_planning_mode=True,
                        planning_scene_poses={},
                        precomputed_plan=chosen_plan,
                        hold_base_during_grasp=True,
                    )
                    executed_grasp = bool(exec_report.executed)
                    exec_report_dict = asdict(exec_report)
                    stop_reason = f'executor_finished:{exec_report.failure_stage}:{exec_report.reason}'
    finally:
        recorder.detach()

    rec_summary = recorder.build_summary(target_z_init_m=float(t_pos_init[2]))
    geom_chk = rec_summary['independent_step_geometry_check']
    strict_contact = rec_summary['strict_contact_audit']

    # Three explicitly separated verdicts!
    verdict_continuous = bool(
        rec_summary['no_reset_after_observe_verified']
        and rec_summary['contiguous_every_physics_step']
        and rec_summary['unknown_phase_step_count'] == 0
        and len(view_records) == 2
        and all(v.get('captured') for v in view_records)
        and pre_exec_audit['q_post_observe_max_diff_from_home_rad'] > 0.05
    )
    verdict_extract_and_hold = bool(
        executed_grasp
        and exec_report_dict is not None
        and bool(exec_report_dict['success'])
        and geom_chk['criteria_extract_clear_gt_0']
        and geom_chk['criteria_hold_clear_gt_0_all_steps']
        and geom_chk['criteria_hold_lift_ge_100mm_all_steps']
        and geom_chk['criteria_hold_duration_ge_2s']
    )
    verdict_strict_contact = str(strict_contact['strict_zero_unexpected_contact'])  # 'pass' | 'fail' | 'unknown'

    return {
        'schema': 'exp13d_continuous_single_episode_check_v1',
        'scene_requested': 'constrained_shelf_35',
        'scene_resolved': resolve_scene_name('constrained_shelf_35'),
        'scenario_id': sc_c02.scenario_id,
        'initial_settle_end_sim_step': init_step_num,
        'initial_settle_end_event_sequence': init_ev_seq,
        'target_pos_init_w': [round(float(x), 5) for x in t_pos_init],
        'target_quat_init_w': [round(float(x), 5) for x in t_quat_init],
        'view_records': view_records,
        'pre_execution_audit': pre_exec_audit,
        'executed_grasp': executed_grasp,
        'rejected_before_execution': rejected_before_execution,
        'stop_reason': stop_reason,
        'execution_report': exec_report_dict,
        'continuous_recording_summary': rec_summary,
        'steps_jsonl': str(steps_jsonl.relative_to(ROOT)),
        'separated_verdicts': {
            'continuous_without_reset_verified': verdict_continuous,
            'extracted_and_held_2s_verified': verdict_extract_and_hold,
            'strict_zero_unexpected_contact': verdict_strict_contact,
            'contact_safety_normal_all_steps': bool(strict_contact['contact_safety_normal_all_steps']),
            'force_telemetry_status': str(strict_contact['force_telemetry_status']),
            'single_episode_note_zh': '本结果仅代表单幕连续闭环物理验收，不用于估计自主抓取成功率。',
        },
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def recheck_continuous_jsonl(
    jsonl_path: Path,
    *,
    report_json_path: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """纯 CPU 离线复算已落盘的 continuous_c02_steps.jsonl（不启动 Isaac Sim）。"""
    jpath = Path(jsonl_path).resolve()
    rpath = Path(report_json_path).resolve() if report_json_path is not None else (jpath.parent / '13d_continuous_grasp_report.json')
    rep = json.loads(rpath.read_text(encoding='utf-8'))
    ep = rep['continuous_c02_episode']
    init_seq = int(ep['initial_settle_end_event_sequence'])

    wheel_colliders = (
        '/World/Robot/base_footprint/collisions/mesh_1/cylinder',
        '/World/Robot/base_footprint/collisions/mesh_2/cylinder',
        '/World/Robot/base_footprint/collisions/mesh_3/cylinder',
        '/World/Robot/base_footprint/collisions/mesh_4/cylinder',
    )
    rec = StrictPhaseContactRecorder(
        target_prim_prefix='/World/Scene/Obj_box',
        support_colliders=wheel_colliders,
        initial_event_sequence=init_seq,
    )
    with jpath.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            snap = {
                'active_pairs': [
                    {
                        'pair': ap['pair'],
                        'category': ap['category'],
                        'policy': {'reason': ap['policy_reason'], 'shared_stop': ap['policy_shared_stop']},
                    }
                    for ap in row['active_pairs']
                ],
                'recent_events': [
                    {
                        'sequence': ev['sequence'],
                        'event_type': ev['event_type'],
                        'pair': ev['pair'],
                        'category': ev['category'],
                        'policy': {'reason': ev['policy_reason'], 'shared_stop': ev['policy_shared_stop']},
                    }
                    for ev in row['new_events']
                ],
                'event_sequence': row['raw_event_sequence'],
            }
            rec.record_step(
                sim_step=int(row['sim_step']),
                phase=str(row['phase']),
                snapshot=snap,
                contact_safety_state=str(row['contact_safety_state']),
                step_impulses=None,
            )

    summ = rec.summary()
    out_payload = {
        'schema': 'exp13d_continuous_jsonl_offline_recheck_v1',
        'source_jsonl': str(jpath.relative_to(ROOT)) if jpath.is_relative_to(ROOT) else str(jpath),
        'source_report_json': str(rpath.relative_to(ROOT)) if rpath.is_relative_to(ROOT) else str(rpath),
        'initial_event_sequence': init_seq,
        'original_runtime_strict_verdict': ep['separated_verdicts']['strict_zero_unexpected_contact'],
        'original_runtime_audit_gap_count': ep['continuous_recording_summary']['strict_contact_audit']['audit_gap_count'],
        'original_runtime_gap_explanation_zh': (
            '单幕实时运行时 StrictPhaseContactRecorder 尚未对未激活停放于地面的 19 个非目标场景物体'
            '（/World/Scene/(Obj_|Obs_)* vs /World/Ground/collisionPlane）建类，因此逐帧记出 56,582 条 '
            'unknown_contact_category 缺口并诚实输出 strict=unknown；修正分类（同时保持目标落地面判 '
            'unexpected_held_target_ground_drop 失败）后对未修改的原始 2,978 步 JSONL 离线重算如下。'
        ),
        'rechecked_strict_contact_audit': summ,
    }
    if out_json is not None:
        op = Path(out_json).resolve()
        if op.exists():
            raise FileExistsError(f'Refusing to overwrite existing recheck output: {op}')
        op.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return out_payload


def main() -> None:
    if '--recheck-jsonl' in sys.argv:
        ap_r = argparse.ArgumentParser()
        ap_r.add_argument('--recheck-jsonl', type=Path, required=True)
        ap_r.add_argument('--out', type=Path, required=True)
        rargs = ap_r.parse_args()
        res = recheck_continuous_jsonl(rargs.recheck_jsonl, out_json=rargs.out)
        sc = res['rechecked_strict_contact_audit']
        print(
            f"[13D Offline Recheck] steps={sc['steps_recorded']} complete={sc['audit_complete']} "
            f"gaps={sc['audit_gap_count']} strict={sc['strict_zero_unexpected_contact']} "
            f"cs_norm={sc['contact_safety_normal_all_steps']} force={sc['force_telemetry_status']}"
        )
        print('[13D Offline Recheck] sustained:', sc['sustained_step_counts_by_category'])
        print('[13D Offline Recheck] transient:', sc['transient_event_counts_by_category'])
        return

    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--render-gpu', type=int, default=0)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    if (out_dir / '13d_continuous_grasp_report.json').exists():
        raise FileExistsError(f'Refusing to overwrite existing continuous grasp report in {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
    from mobile_manipulator.config.launch_device import prepare_launch

    launch_request = prepare_launch(args)
    app_launcher = AppLauncher(args)
    sim_app = app_launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )

    report: dict[str, Any] = {
        'device_arg': str(args.device),
        'headless': bool(args.headless),
        'single_app_launcher_instance': True,
        'feedforward_enabled': False,
        'c06_four_base_correction_table': build_c06_four_base_correction_table(),
        'continuous_c02_episode': None,
    }

    rt = None
    try:
        print('=== [13D Continuous] Building constrained_shelf_35 (exp04_rack35_mixed) ===', flush=True)
        rt = SimulationRuntime(
            RuntimeOptions(
                device=args.device,
                gripper_type='parallel',
                scene='constrained_shelf_35',
                enable_camera=True,
                camera_cfg=cam_cfg,
                render=False,
                base_safety_mode='task',
                settle_steps=35,
                strict_demo_asserts=False,
            ),
            launch_request=launch_request,
        )
        ep = _run_single_continuous_c02_episode(rt, out_dir)
        report['continuous_c02_episode'] = ep
        print('=== [13D Continuous] Separated Verdicts ===', flush=True)
        print(json.dumps(ep['separated_verdicts'], indent=2, ensure_ascii=False), flush=True)
    except Exception as exc:
        tb = traceback.format_exc()
        report['fatal_error'] = f'{type(exc).__name__}: {exc}'
        report['fatal_traceback'] = tb.splitlines()[-15:]
        print(f'[13D-CONTINUOUS FATAL] {type(exc).__name__}: {exc}\n{tb}', flush=True)
    finally:
        if rt is not None:
            rt.close()
        out_json = out_dir / '13d_continuous_grasp_report.json'
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[13D-CONTINUOUS] SAVED -> {out_json}', flush=True)
        sim_app.close()


if __name__ == '__main__':
    main()
