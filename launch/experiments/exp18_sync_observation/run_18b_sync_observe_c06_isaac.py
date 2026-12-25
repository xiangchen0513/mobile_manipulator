"""exp18 / 18B C06 单幕无头固定底盘连续多视角同步观察采集入口（零抓取、零换位、零 snap）。

严格遵守任务书 18A.4 与 18B 约束：
1. 先执行 `precheck_18b_c06.py` 完整场景预检（含目标杯、20 个活动/停放物体、货架与自碰）；任一未通过立即停止，绝不启动 Isaac；
2. 仅建场初始复位一次，使用 `RuntimeOptions(..., initial_arm_q=SV_front_mid)` 建立合法初态；
   保存“首个受控物理步前”与“首次 C06 场景复位后”的完整真实回读（区分引擎初始化与实验受控步）；
3. 连续逐步记录器记录每一个物理步（含稳定等待与 `capture_rgbd` 内部多步渲染），
   实时检查舒适限位、意外接触、`contact_safety=='NORMAL'`、步号连续性与底盘漂移，触发任意异常立即中止并归档；
4. 三处停稳分别捕获同步帧 `F0`（SV_front_mid）→ `O`（预检选定的 15G 舒适斜视）→ `F1`（返回 SV_front_mid），
   每帧落盘后立即用 `verify_synchronized_frame_npz_roundtrip()` 复核，同时在独立隔离文件记录事后诊断用物体位姿（绝不写入在线帧 NPZ）。
5. 同一核心编排函数 `run_c06_continuous_observation()` 同时供 18A 模拟运行时单测与 18B 真实 Isaac Sim 调用，禁止调用任何抓取执行函数。
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Mapping
import uuid

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP18_DIR = Path(__file__).resolve().parent
if str(EXP18_DIR) not in sys.path:
    sys.path.insert(0, str(EXP18_DIR))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.control.mobile_base_nav import (
    compute_base_hold_velocity_body,
    wrap_angle_rad,
)
from mobile_manipulator.evaluation.contact_audit import StrictPhaseContactRecorder
from mobile_manipulator.perception.sync_capture import (
    LEFT_FINGER_JOINT_NAME,
    RIGHT_FINGER_JOINT_NAME,
    SyncCaptureConfig,
    capture_synchronized_observation,
    compute_gripper_metric_gap,
    save_synchronized_frame_npz,
    verify_multiframe_capture_sequence,
    verify_synchronized_frame_npz_roundtrip,
)
from mobile_manipulator.tasks.active_view.config import ActiveViewConfig
from precheck_18b_c06 import (
    C06_ACTIVE_OBJECTS,
    C06_BASE_POSE_W,
    C06_CASE_ID,
    C06_SCENE_NAME,
    C06_TARGET_CLASS,
    C06_TARGET_OBJECT,
    audit_joint_limits,
    run_18b_full_scene_precheck,
)


BASE_HOLD_MODES: tuple[str, ...] = ('zero_velocity', 'electronic_hold')
DEFAULT_BASE_STABLE_XY_RANGE_M: float = 0.0010      # 1.0 mm over stable_s (0.20 s) window
DEFAULT_BASE_STABLE_YAW_RANGE_DEG: float = 0.20     # 0.20 deg over stable_s (0.20 s) window
DEFAULT_BASE_MAX_LINEAR_VEL_M_S: float = 0.015      # 15 mm/s max planar root velocity at settle
DEFAULT_BASE_MAX_YAW_VEL_RAD_S: float = 0.05        # 2.86 deg/s max yaw rate at settle
DEFAULT_BASE_CAPTURE_MAX_XY_DISP_M: float = 0.0020  # 2.0 mm max base shift across capture render steps
DEFAULT_BASE_CAPTURE_MAX_YAW_DISP_DEG: float = 0.30 # 0.30 deg max yaw shift across capture render steps


def _revoke_base_velocity_command(runtime) -> None:
    """立即撤销底盘速度请求（绝不推进任何额外物理步）。"""
    if runtime is None:
        return
    if hasattr(runtime, 'stop_base'):
        try:
            runtime.stop_base()
            return
        except Exception:
            pass
    if hasattr(runtime, 'base_command'):
        try:
            runtime.base_command = [0.0, 0.0, 0.0]
        except Exception:
            pass


def _compute_base_hold_step_command(
    st_pre: Mapping[str, Any] | None,
    ref_base_pose_w: tuple[float, float, float],
    base_hold_mode: str,
) -> tuple[list[float], bool, str]:
    """按固定参考站位与已有 compute_base_hold_velocity_body 原参数计算本步底盘纠偏速度。"""
    if base_hold_mode != 'electronic_hold':
        return [0.0, 0.0, 0.0], False, 'mode_zero_velocity'
    if not isinstance(st_pre, Mapping):
        return [0.0, 0.0, 0.0], False, 'missing_robot_state'
    if st_pre.get('valid') is not True:
        return [0.0, 0.0, 0.0], False, 'robot_state_not_valid'
    if st_pre.get('ready') is not True:
        return [0.0, 0.0, 0.0], False, 'runtime_not_ready_post_reset_settle'
    cs_raw = st_pre.get('contact_safety')
    cs_state = str(cs_raw.get('state', 'MISSING')) if (isinstance(cs_raw, Mapping) and cs_raw.get('state') is not None) else 'MISSING'
    if cs_state != 'NORMAL':
        return [0.0, 0.0, 0.0], False, f'contact_safety_not_normal({cs_state})'
    bs_raw = st_pre.get('base_safety')
    if isinstance(bs_raw, Mapping) and (bs_raw.get('latched_pairs') or bs_raw.get('immediate_stop_after_contact')):
        return [0.0, 0.0, 0.0], False, 'runtime_base_safety_latched'
    bp_pre = _extract_planar_base_from_state(st_pre)
    # 严格沿用 mobile_base_nav.compute_base_hold_velocity_body 的原始默认参数（零调参/零覆写）
    cmd = compute_base_hold_velocity_body(bp_pre, ref_base_pose_w)
    return [float(cmd[0]), float(cmd[1]), float(cmd[2])], True, 'active_electronic_hold'


def _extract_planar_base_from_state(st: Mapping[str, Any]) -> tuple[float, float, float]:
    from scipy.spatial.transform import Rotation
    p = np.asarray(st['base_position_world_m'], dtype=np.float64).reshape(3)
    q = np.asarray(st['base_quaternion_wxyz'], dtype=np.float64).reshape(4)
    yaw = float(Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler('xyz')[2])
    return (float(p[0]), float(p[1]), yaw)


def _tensor_or_array_to_list(x: Any) -> list[float]:
    if hasattr(x, 'detach'):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return [round(float(v), 7) for v in arr.reshape(-1)]


def read_initial_arm_state_readback(runtime, *, label: str) -> dict[str, Any]:
    """读取首个受控物理步前 / 首次场景复位后的全部机械臂初态缓冲与 PhysX 实测回读。"""
    ids = list(getattr(runtime, 'ids', list(range(6))))
    q_actual = [round(float(v), 7) for v in runtime.actual_arm_q()]
    lim_aud = audit_joint_limits(np.asarray(q_actual, dtype=np.float64))

    def_buf = None
    physx_pos = None
    physx_vel = None
    physx_tgt = None
    robot = getattr(runtime, 'robot', None)
    if robot is not None:
        if hasattr(robot, 'data') and hasattr(robot.data, 'default_joint_pos'):
            def_buf = _tensor_or_array_to_list(robot.data.default_joint_pos[0, ids])
        view = getattr(robot, 'root_physx_view', None)
        if view is not None:
            physx_pos = _tensor_or_array_to_list(view.get_dof_positions()[0, ids])
            physx_vel = _tensor_or_array_to_list(view.get_dof_velocities()[0, ids])
            physx_tgt = _tensor_or_array_to_list(view.get_dof_position_targets()[0, ids])

    arm_home = _tensor_or_array_to_list(runtime.arm_home[0]) if hasattr(runtime, 'arm_home') else None
    cached_pos_tgt = (
        _tensor_or_array_to_list(runtime.position_targets[0, ids])
        if hasattr(runtime, 'position_targets') and runtime.position_targets is not None else None
    )
    cached_vel_tgt = (
        _tensor_or_array_to_list(runtime.velocity_targets[0, ids])
        if hasattr(runtime, 'velocity_targets') and runtime.velocity_targets is not None else None
    )
    arm_cmd_tgt = [round(float(v), 7) for v in runtime.arm_command.target] if hasattr(runtime, 'arm_command') else None
    arm_cmd_cmd = [round(float(v), 7) for v in runtime.arm_command.command] if hasattr(runtime, 'arm_command') else None
    arm_cmd_state = str(runtime.arm_command.state) if hasattr(runtime, 'arm_command') else None

    cfg_q = (
        [round(float(v), 7) for v in runtime._arm_control_cfg.initial_joint_pos]
        if hasattr(runtime, '_arm_control_cfg') else None
    )
    consistency_checks: dict[str, Any] = {}
    if cfg_q is not None:
        ref = np.asarray(cfg_q, dtype=np.float64)
        for name, vec in (
            ('default_joint_pos', def_buf),
            ('arm_home', arm_home),
            ('arm_command_target', arm_cmd_tgt),
            ('cached_position_targets', cached_pos_tgt),
            ('physx_dof_positions', physx_pos),
            ('physx_dof_position_targets', physx_tgt),
            ('actual_arm_q', q_actual),
        ):
            if vec is not None:
                diff = float(np.max(np.abs(np.asarray(vec, dtype=np.float64) - ref)))
                consistency_checks[f'{name}_max_err_rad'] = round(diff, 8)
                consistency_checks[f'{name}_matched'] = bool(diff <= 1e-4)
        if physx_vel is not None:
            vmax = float(np.max(np.abs(np.asarray(physx_vel, dtype=np.float64))))
            consistency_checks['physx_dof_velocities_max_abs_rad_s'] = round(vmax, 8)
            consistency_checks['physx_zero_velocity_ok'] = bool(vmax <= 1e-4)
        if cached_vel_tgt is not None:
            cvmax = float(np.max(np.abs(np.asarray(cached_vel_tgt, dtype=np.float64))))
            consistency_checks['cached_velocity_targets_max_abs'] = round(cvmax, 8)

    st = runtime.robot_state()
    bp = _extract_planar_base_from_state(st)
    return {
        'label': str(label),
        'sim_steps': int(getattr(runtime, 'steps', 0)),
        'reset_count': int(getattr(runtime, 'reset_count', 0)),
        'initial_arm_q_source': getattr(runtime, 'initial_arm_q_source', 'unknown'),
        'configured_initial_arm_q_rad': cfg_q,
        'default_joint_pos_rad': def_buf,
        'arm_home_rad': arm_home,
        'arm_command_state': arm_cmd_state,
        'arm_command_target_rad': arm_cmd_tgt,
        'arm_command_current_rad': arm_cmd_cmd,
        'cached_position_targets_rad': cached_pos_tgt,
        'cached_velocity_targets_rad_s': cached_vel_tgt,
        'physx_dof_positions_rad': physx_pos,
        'physx_dof_velocities_rad_s': physx_vel,
        'physx_dof_position_targets_rad': physx_tgt,
        'actual_arm_q_rad': q_actual,
        'comfort_limit_audit': lim_aud,
        'consistency_checks': consistency_checks,
        'all_buffers_consistent': bool(
            all(v for k, v in consistency_checks.items() if k.endswith('_matched') or k == 'physx_zero_velocity_ok')
            and len(consistency_checks) > 0
        ),
        'base_pose_w': [round(v, 6) for v in bp],
        'robot_state_valid': bool(st.get('valid')),
        'robot_state_ready': bool(st.get('ready')),
        'contact_safety_state': (st.get('contact_safety') or {}).get('state') if isinstance(st.get('contact_safety'), dict) else None,
        'initial_arm_verification': getattr(runtime, 'initial_arm_verification', None),
        'latest_reset_verification': (
            runtime.arm_reset_verifications[-1]
            if getattr(runtime, 'arm_reset_verifications', None) else None
        ),
        'engine_vs_experiment_note': (
            'Internal engine/PhysX initialization steps inside sim.reset() / Articulation init are not observable '
            'and are explicitly distinguished from controlled experiment steps.'
        ),
    }


class ObservationStepRecorder:
    """18B 纯观察连续逐步记录器（覆盖运动、稳定等待与取帧内部渲染步；可选启用已有电子驻车保持，绝不调用抓取）。"""

    def __init__(
        self,
        runtime,
        *,
        target_prim_prefix: str,
        support_colliders: tuple[str, ...] | list[str],
        initial_event_sequence: int,
        ref_base_pose_w: tuple[float, float, float],
        jsonl_path: Path,
        max_base_drift_xy_m: float = 0.020,
        max_base_drift_yaw_deg: float = 3.0,
        base_hold_mode: str = 'zero_velocity',
        capture_run_id: str | None = None,
    ) -> None:
        if base_hold_mode not in BASE_HOLD_MODES:
            raise ValueError(f'Unsupported base_hold_mode={base_hold_mode!r}, expected one of {BASE_HOLD_MODES}')
        self.runtime = runtime
        self.ref_base_pose_w = tuple(float(v) for v in ref_base_pose_w)
        self.jsonl_path = Path(jsonl_path)
        self.max_base_drift_xy_m = float(max_base_drift_xy_m)
        self.max_base_drift_yaw_deg = float(max_base_drift_yaw_deg)
        self.base_hold_mode = str(base_hold_mode)
        self.capture_run_id = str(capture_run_id) if capture_run_id is not None else None

        self.contact_recorder = StrictPhaseContactRecorder(
            target_prim_prefix=target_prim_prefix,
            support_colliders=support_colliders,
            initial_event_sequence=int(initial_event_sequence),
        )
        self._last_logged_ev_seq = int(initial_event_sequence)
        self._phase = 'observe'
        self._substage = 'init_settle'
        self._prev_sim_step: int | None = None
        self._prev_base_pose_w: tuple[float, float, float] | None = None
        self.cumulative_base_xy_m: float = 0.0
        self.cumulative_base_yaw_rad: float = 0.0
        self.hold_active_steps: int = 0
        self.hold_nonzero_cmd_steps: int = 0
        self.hold_clamped_or_filtered_steps: int = 0
        self.peak_requested_body_vel: list[float] = [0.0, 0.0, 0.0]
        self.peak_applied_body_vel: list[float] = [0.0, 0.0, 0.0]
        self.reset_calls_during_observation = 0
        self.abort_reason: str | None = None
        self.abort_step: int | None = None
        self.arm_submit_seq: int = 0
        self.arm_submit_history: list[dict[str, Any]] = []
        self.phase_transitions: list[dict[str, Any]] = []
        self.step_rows: list[dict[str, Any]] = []
        self._jsonl_fp = None
        self._attached = False
        self._originals: dict[str, Any] = {}

    def attach(self) -> None:
        if self._attached:
            return
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._jsonl_fp = self.jsonl_path.open('w', encoding='utf-8')
        for attr in ('step', 'reset', 'submit_arm_target'):
            if hasattr(self.runtime, attr):
                self._originals[attr] = getattr(self.runtime, attr)
        self.runtime.step = self._wrapped_step
        if 'reset' in self._originals:
            self.runtime.reset = self._wrapped_reset
        if 'submit_arm_target' in self._originals:
            self.runtime.submit_arm_target = self._wrapped_submit_arm_target
        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return
        if self.base_hold_mode == 'electronic_hold':
            _revoke_base_velocity_command(self.runtime)
        for attr, orig in self._originals.items():
            setattr(self.runtime, attr, orig)
        self._originals.clear()
        if self._jsonl_fp is not None:
            self._jsonl_fp.close()
            self._jsonl_fp = None
        self._attached = False

    def set_substage(self, substage: str, *, phase: str = 'observe', trigger: str = 'script') -> None:
        if phase != self._phase or substage != self._substage:
            self._phase = str(phase)
            self._substage = str(substage)
            self.phase_transitions.append({
                'after_sim_step': int(getattr(self.runtime, 'steps', 0)),
                'phase': self._phase,
                'substage': self._substage,
                'trigger': str(trigger),
            })

    def _wrapped_reset(self, *args, **kwargs):
        self.reset_calls_during_observation += 1
        if self.abort_reason is None:
            self.abort_reason = f'unexpected_reset_during_observation(count={self.reset_calls_during_observation})'
            self.abort_step = int(getattr(self.runtime, 'steps', -1))
        if self.base_hold_mode == 'electronic_hold':
            _revoke_base_velocity_command(self.runtime)
        return self._originals['reset'](*args, **kwargs)

    def _wrapped_submit_arm_target(self, q_target, *args, **kwargs):
        cmd_id = self._originals['submit_arm_target'](q_target, *args, **kwargs)
        self.arm_submit_seq += 1
        self.arm_submit_history.append({
            'arm_submit_seq': int(self.arm_submit_seq),
            'cmd_id': int(cmd_id) if isinstance(cmd_id, (int, np.integer)) else cmd_id,
            'sim_step': int(getattr(self.runtime, 'steps', 0)),
            'q_target_rad': [round(float(v), 7) for v in np.asarray(q_target, dtype=np.float64).reshape(6)],
        })
        return cmd_id

    def _wrapped_step(self, *args, **kwargs):
        # 一旦此前已触发中止，立即撤销速度请求并拒绝推进下一个物理步（杜绝同一步之后多推物理步！）
        if self.abort_reason is not None:
            if self.base_hold_mode == 'electronic_hold':
                _revoke_base_velocity_command(self.runtime)
            return None
        if self.reset_calls_during_observation > 0:
            self.abort_reason = f'unexpected_reset_during_observation(count={self.reset_calls_during_observation})'
            self.abort_step = int(getattr(self.runtime, 'steps', -1))
            if self.base_hold_mode == 'electronic_hold':
                _revoke_base_velocity_command(self.runtime)
            return None

        # 物理步前读取实际状态（步前根速度 + 固定参考站位驻车保持计算，覆盖运动/等待/预热/采帧全部内部步）
        st_pre = self.runtime.robot_state() if hasattr(self.runtime, 'robot_state') else None
        root_vel_w_before = (
            [round(float(v), 6) for v in st_pre['base_velocity_world']]
            if isinstance(st_pre, Mapping) and st_pre.get('base_velocity_world') is not None
            else None
        )
        req_cmd, hold_active, hold_status = _compute_base_hold_step_command(
            st_pre, self.ref_base_pose_w, self.base_hold_mode,
        )
        if self.base_hold_mode == 'electronic_hold':
            if hold_active:
                if hasattr(self.runtime, 'submit_base_velocity'):
                    self.runtime.submit_base_velocity(req_cmd)
                else:
                    raise RuntimeError('Runtime does not expose public submit_base_velocity() for electronic_hold mode')
                self.hold_active_steps += 1
                if any(abs(v) > 1e-12 for v in req_cmd):
                    self.hold_nonzero_cmd_steps += 1
            else:
                cur_bc = getattr(self.runtime, 'base_command', [0.0, 0.0, 0.0])
                if any(abs(float(v)) > 1e-12 for v in cur_bc):
                    _revoke_base_velocity_command(self.runtime)

        snap_out = self._originals['step'](*args, **kwargs)
        if snap_out is None:
            if self.base_hold_mode == 'electronic_hold':
                _revoke_base_velocity_command(self.runtime)
            if self.abort_reason is None:
                self.abort_reason = 'runtime_step_returned_none'
                self.abort_step = int(getattr(self.runtime, 'steps', -1))
            return None

        sim_step = int(self.runtime.steps)
        dt = float(getattr(self.runtime, 'dt', 1.0 / 120.0))
        st = self.runtime.robot_state()
        q_now = np.asarray(st['arm_q'], dtype=np.float64).reshape(6)
        qd_now = np.asarray(st.get('arm_qd', [0.0] * 6), dtype=np.float64).reshape(6)
        q_tgt = np.asarray(st['arm_target'], dtype=np.float64).reshape(6)
        lim = audit_joint_limits(q_now)
        bp = _extract_planar_base_from_state(st)
        err_x_m = float(bp[0] - self.ref_base_pose_w[0])
        err_y_m = float(bp[1] - self.ref_base_pose_w[1])
        drift_xy_m = float(math.hypot(err_x_m, err_y_m))
        err_yaw_signed_rad = float(wrap_angle_rad(bp[2] - self.ref_base_pose_w[2]))
        err_yaw_signed_deg = float(math.degrees(err_yaw_signed_rad))
        drift_yaw_deg = float(abs(err_yaw_signed_deg))

        if self._prev_base_pose_w is not None:
            self.cumulative_base_xy_m += float(math.hypot(bp[0] - self._prev_base_pose_w[0], bp[1] - self._prev_base_pose_w[1]))
            self.cumulative_base_yaw_rad += float(abs(wrap_angle_rad(bp[2] - self._prev_base_pose_w[2])))
        self._prev_base_pose_w = bp

        applied_raw = getattr(self.runtime, 'last_base_command', None)
        if applied_raw is None:
            applied_raw = getattr(self.runtime, 'base_command', [0.0, 0.0, 0.0])
        applied_cmd = [float(applied_raw[0]), float(applied_raw[1]), float(applied_raw[2])]
        clamped_or_filtered = not all(abs(a - b) <= 1e-6 for a, b in zip(req_cmd, applied_cmd))
        if clamped_or_filtered:
            self.hold_clamped_or_filtered_steps += 1
        for k_i in range(3):
            self.peak_requested_body_vel[k_i] = max(self.peak_requested_body_vel[k_i], abs(req_cmd[k_i]))
            self.peak_applied_body_vel[k_i] = max(self.peak_applied_body_vel[k_i], abs(applied_cmd[k_i]))

        root_vel_w_after = (
            [round(float(v), 6) for v in st['base_velocity_world']]
            if st.get('base_velocity_world') is not None
            else None
        )
        root_vel_body_after = (
            [round(float(v), 6) for v in st['base_velocity_body']]
            if st.get('base_velocity_body') is not None
            else None
        )
        bs_after = st.get('base_safety') if isinstance(st.get('base_safety'), Mapping) else (
            getattr(self.runtime, 'last_runtime_safety', None) or {}
        )
        bs_latched = list(bs_after.get('latched_pairs') or []) if isinstance(bs_after, Mapping) else []
        bs_triggered = bool(bs_after.get('triggered', False)) if isinstance(bs_after, Mapping) else False
        bs_imm_stop = bool(bs_after.get('immediate_stop_after_contact', False)) if isinstance(bs_after, Mapping) else False
        legacy_s = getattr(self.runtime, 'last_safety', None) or {}
        legacy_s_trig = bool(legacy_s.get('triggered', False)) if isinstance(legacy_s, Mapping) else False
        clamp_notice = getattr(self.runtime, 'last_clamp_notice', None)
        cam_obj = getattr(self.runtime, 'wrist_camera', None)
        cam_last_frame = int(getattr(cam_obj, 'last_frame', -1)) if (cam_obj is not None and hasattr(cam_obj, 'last_frame')) else None
        cam_epoch = int(getattr(cam_obj, 'epoch', -1)) if (cam_obj is not None and hasattr(cam_obj, 'epoch')) else None

        grip = compute_gripper_metric_gap(
            gripper_raw_feedback_normalized=st.get('gripper_actual'),
            joint_names=st.get('joint_names'),
            joint_positions=st.get('joint_position'),
        )
        cs_raw = st.get('contact_safety')
        cs_state = str(cs_raw.get('state', 'MISSING')) if (isinstance(cs_raw, Mapping) and cs_raw.get('state') is not None) else 'MISSING'
        col_snap = getattr(self.runtime, 'collision_state', None)
        prev_gap_count = len(self.contact_recorder.audit_gaps)
        step_audit = self.contact_recorder.record_step(
            sim_step=sim_step,
            phase=self._phase,
            snapshot=col_snap,
            contact_safety_state=cs_state,
            step_impulses=None,
        )
        audit_gap_triggered = len(self.contact_recorder.audit_gaps) > prev_gap_count

        # 实时异常检查（命中任意项立即撤销速度请求、记录本步并在本步返回 None，零额外物理步推进！）
        step_gap_err = (self._prev_sim_step is not None and sim_step != self._prev_sim_step + 1)
        self._prev_sim_step = sim_step

        unexp_sus = [x for x in step_audit['sustained_contacts'] if x['audit_category'].startswith('unexpected_')]
        unexp_tr = [x for x in step_audit['transient_contacts'] if x['audit_category'].startswith('unexpected_')]
        if self.abort_reason is None:
            if self.reset_calls_during_observation > 0:
                self.abort_reason = f'unexpected_reset_during_observation(count={self.reset_calls_during_observation})'
            elif step_gap_err:
                self.abort_reason = f'step_discontinuity_at_step_{sim_step}'
            elif audit_gap_triggered:
                self.abort_reason = f'contact_audit_gap_at_step_{sim_step}:{self.contact_recorder.audit_gaps[-1]}'
            elif st.get('valid') is not True:
                self.abort_reason = f'robot_state_invalid_at_step_{sim_step}(valid={st.get("valid")!r})'
            elif not lim['within_comfort_limits']:
                self.abort_reason = f"comfort_limit_violated_at_step_{sim_step}:{lim['violated_comfort_joints']}"
            elif cs_state != 'NORMAL':
                self.abort_reason = f'contact_safety_not_normal_at_step_{sim_step}:{cs_state}'
            elif bs_latched or bs_imm_stop:
                self.abort_reason = f'runtime_base_safety_contact_at_step_{sim_step}:{bs_latched[:3]}'
            elif unexp_sus or unexp_tr:
                cats = [x['audit_category'] for x in unexp_sus + unexp_tr]
                self.abort_reason = f'unexpected_contact_at_step_{sim_step}:{cats[:3]}'
            elif drift_xy_m > self.max_base_drift_xy_m or drift_yaw_deg > self.max_base_drift_yaw_deg:
                self.abort_reason = f'excessive_base_drift_at_step_{sim_step}(xy_mm={drift_xy_m*1000:.2f},yaw_deg={drift_yaw_deg:.3f})'
            if self.abort_reason is not None:
                self.abort_step = sim_step
                if self.base_hold_mode == 'electronic_hold':
                    _revoke_base_velocity_command(self.runtime)

        new_ev_compact = []
        raw_ev_seq = col_snap.get('event_sequence') if isinstance(col_snap, Mapping) else None
        if isinstance(col_snap, Mapping):
            for ev in (col_snap.get('recent_events') or []):
                if isinstance(ev, Mapping) and isinstance(ev.get('sequence'), int) and ev['sequence'] > self._last_logged_ev_seq:
                    new_ev_compact.append({
                        'sequence': ev['sequence'],
                        'event_type': ev.get('event_type'),
                        'pair': ev.get('pair'),
                        'category': ev.get('category'),
                    })
            if isinstance(raw_ev_seq, int):
                self._last_logged_ev_seq = max(self._last_logged_ev_seq, raw_ev_seq)

        row = {
            'capture_run_id': self.capture_run_id,
            'sim_step': sim_step,
            'sim_time_s': round(sim_step * dt, 5),
            'phase': self._phase,
            'substage': self._substage,
            'render_arg': bool(kwargs.get('render', False)),
            'arm_q_rad': [round(float(x), 6) for x in q_now],
            'arm_qd_rad_s': [round(float(x), 5) for x in qd_now],
            'arm_target_rad': [round(float(x), 6) for x in q_tgt],
            'arm_command_state': st.get('arm_command_state'),
            'robot_state_valid': bool(st.get('valid') is True),
            'robot_state_ready': bool(st.get('ready') is True),
            'within_comfort_limits': bool(lim['within_comfort_limits']),
            'min_comfort_margin_deg': lim['min_comfort_margin_deg'],
            'ref_base_pose_w': [round(v, 6) for v in self.ref_base_pose_w],
            'base_pose_w': [round(v, 6) for v in bp],
            'base_err_from_ref_xy_mm': [round(err_x_m * 1000.0, 3), round(err_y_m * 1000.0, 3)],
            'base_drift_xy_mm': round(drift_xy_m * 1000.0, 3),
            'base_err_from_ref_yaw_signed_deg': round(err_yaw_signed_deg, 4),
            'base_drift_yaw_deg': round(drift_yaw_deg, 4),
            'base_hold_mode': self.base_hold_mode,
            'base_hold_active': bool(hold_active),
            'base_hold_status': hold_status,
            'base_cmd_requested_body': [round(v, 6) for v in req_cmd],
            'base_cmd_applied_body': [round(v, 6) for v in applied_cmd],
            'base_cmd_clamped_or_filtered': bool(clamped_or_filtered),
            'base_clamp_notice': [round(float(v), 6) for v in clamp_notice] if clamp_notice is not None else None,
            'base_safety_triggered': bool(bs_triggered),
            'base_safety_latched_pairs': bs_latched,
            'base_safety_immediate_stop': bool(bs_imm_stop),
            'legacy_base_safety_triggered': bool(legacy_s_trig),
            'root_vel_w_before': root_vel_w_before,
            'root_vel_w_after': root_vel_w_after,
            'root_vel_body_after': root_vel_body_after,
            'camera_last_frame': cam_last_frame,
            'camera_epoch': cam_epoch,
            'gripper_raw_feedback_normalized': grip['gripper_raw_feedback_normalized'],
            'gripper_left_joint_m': grip['left_finger_joint_m'],
            'gripper_right_joint_m': grip['right_finger_joint_m'],
            'gripper_opening_m': grip['gripper_opening_m'],
            'contact_safety_state': cs_state,
            'raw_event_sequence': raw_ev_seq,
            'new_events': new_ev_compact,
            'sustained_audit_categories': [x['audit_category'] for x in step_audit['sustained_contacts']],
            'transient_audit_categories': [x['audit_category'] for x in step_audit['transient_contacts']],
            'abort_triggered': self.abort_reason is not None,
        }
        self.step_rows.append(row)
        if self._jsonl_fp is not None:
            self._jsonl_fp.write(json.dumps(row, ensure_ascii=False) + '\n')
            self._jsonl_fp.flush()
        # 同一步触发中止时返回 None，强制所有上游循环（含预热/等待取帧）在当前物理步立刻停下！
        if self.abort_reason is not None:
            return None
        return snap_out

    def build_summary(self) -> dict[str, Any]:
        steps = [r['sim_step'] for r in self.step_rows]
        deltas = sorted({steps[i + 1] - steps[i] for i in range(len(steps) - 1)}) if len(steps) >= 2 else []
        sub_counts = Counter(r['substage'] for r in self.step_rows)
        min_marg = min((r['min_comfort_margin_deg'] for r in self.step_rows), default=None)
        max_xy_mm = max((r['base_drift_xy_mm'] for r in self.step_rows), default=0.0)
        max_yaw_deg = max((r['base_drift_yaw_deg'] for r in self.step_rows), default=0.0)
        end_xy_mm = self.step_rows[-1]['base_drift_xy_mm'] if self.step_rows else 0.0
        end_yaw_deg = self.step_rows[-1]['base_drift_yaw_deg'] if self.step_rows else 0.0
        return {
            'capture_run_id': self.capture_run_id,
            'total_experiment_physics_steps_recorded': len(self.step_rows),
            'sim_step_range': [steps[0], steps[-1]] if steps else None,
            'sim_step_increments': deltas,
            'contiguous_every_physics_step': (deltas == [1] if len(steps) >= 2 else len(steps) == 1),
            'reset_calls_after_observe_start': int(self.reset_calls_during_observation),
            'no_reset_after_observe_verified': (self.reset_calls_during_observation == 0),
            'all_steps_within_comfort_limits': all(r['within_comfort_limits'] for r in self.step_rows),
            'min_comfort_margin_deg_observed': min_marg,
            'max_base_drift_xy_mm': round(max_xy_mm, 3),
            'max_base_drift_yaw_deg': round(max_yaw_deg, 4),
            'end_base_drift_xy_mm': round(end_xy_mm, 3),
            'end_base_drift_yaw_deg': round(end_yaw_deg, 4),
            'measured_base_motion': {
                'ref_base_pose_w': [round(v, 6) for v in self.ref_base_pose_w],
                'base_hold_mode': self.base_hold_mode,
                'base_hold_active_steps': int(self.hold_active_steps),
                'base_hold_nonzero_cmd_steps': int(self.hold_nonzero_cmd_steps),
                'base_cmd_clamped_or_filtered_steps': int(self.hold_clamped_or_filtered_steps),
                'max_xy_err_from_ref_mm': round(max_xy_mm, 3),
                'max_abs_yaw_err_from_ref_deg': round(max_yaw_deg, 4),
                'cumulative_planar_path_mm': round(self.cumulative_base_xy_m * 1000.0, 3),
                'cumulative_abs_yaw_deg': round(math.degrees(self.cumulative_base_yaw_rad), 4),
                'peak_requested_body_vel': [round(v, 6) for v in self.peak_requested_body_vel],
                'peak_applied_body_vel': [round(v, 6) for v in self.peak_applied_body_vel],
            },
            'step_counts_by_substage': dict(sub_counts),
            'phase_transitions': list(self.phase_transitions),
            'abort_reason': self.abort_reason,
            'abort_step': self.abort_step,
            'strict_contact_audit': self.contact_recorder.summary(),
        }


COMMAND_IN_PROGRESS_STATUSES: frozenset[str] = frozenset({
    'accepted',
    'executing',
    'target_generated',
})

COMMAND_ABORT_STATUSES: frozenset[str] = frozenset({
    'cancelled',
    'timed_out',
    'safety_stopped',
    'superseded',
    'rejected',
    'failed',
    'error',
})


def _read_live_safety_ticket(runtime, st: Mapping[str, Any]) -> tuple[tuple[int, int] | None, str | None]:
    """仅经公开接口读取当前安全票据 (generation, command_epoch)，若两处公开状态矛盾则返回错误说明。"""
    rt_ticket: tuple[int, int] | None = None
    if hasattr(runtime, 'safety_ticket'):
        raw_t = runtime.safety_ticket()
        if raw_t is None or len(raw_t) != 2:
            return None, f'invalid_runtime_safety_ticket({raw_t!r})'
        rt_ticket = (int(raw_t[0]), int(raw_t[1]))
    cs_ticket: tuple[int, int] | None = None
    cs = st.get('contact_safety')
    if isinstance(cs, Mapping) and cs.get('generation') is not None and cs.get('command_epoch') is not None:
        cs_ticket = (int(cs['generation']), int(cs['command_epoch']))
    if rt_ticket is not None and cs_ticket is not None and rt_ticket != cs_ticket:
        return None, f'safety_ticket_mismatch_runtime_vs_contact_safety(rt={rt_ticket},cs={cs_ticket})'
    return (rt_ticket if rt_ticket is not None else cs_ticket), None


class ActiveViewWindowSettleMonitor:
    """复用 active_view 窗口 ptp 判稳器，并在采帧节点联合检验机械臂与底盘窗口稳定性。

    - 命令成功回执一次性锁存（Round 4 修复，不访问私有命令表、不扩容、不忽略 KeyError）：
      * 收到匹配 `cmd_id / kind=='arm' / target / safety_ticket` 且 `status=='succeeded'`、
        `trajectory_complete==True`、`actual_at_target==True` 之前，每步必须经公开
        `command_result(cmd_id)` 核验；缺失、失败或未知状态立即中止；`executing / target_generated`
        绝不计为到位；
      * 收到合法成功回执后保存副本及步号，后续不再依赖历史表记录（避免 120 Hz 驻车提交淘汰
        已完成历史条目导致 KeyError），但回执仅证明该命令曾到位，24 步连续稳态窗口及实时反馈
        （`arm_q`、`arm_target`、`HOLD`、`valid/ready`、安全票据、`reset_generation`、臂请求序号、
        接触与底盘漂移）仍须全程满足，任一异常同一步中止；
    - 机械臂判稳：沿用 `ActiveViewConfig`（`tolerance_rad=0.01`, `stable_s=0.20`, `stable_range_rad=0.002`）；
      raw PhysX `joint_vel` 仅作诊断保留；
    - 底盘判稳（`require_base_stable=True` 时生效，全部采帧点 `F0/O/F1` 默认启用）：
      同一 `stable_s` 窗口内同时检查底盘平面位置极差 `<= base_stable_xy_range_m (1.0 mm)`、
      解缠偏航极差 `<= base_stable_yaw_range_deg (0.20°)`、窗口有限差分速度及实测平面根速度
      （`<= 0.015 m/s`, `<= 0.05 rad/s`）；任一步不满足则机械臂与底盘窗口同时清零重计。
    """

    def __init__(
        self,
        *,
        q_target: np.ndarray,
        dt_s: float = 1.0 / 120.0,
        tolerance_rad: float | None = None,
        stable_s: float | None = None,
        stable_range_rad: float | None = None,
        cmd_id: int | None = None,
        require_base_stable: bool = False,
        ref_base_pose_w: tuple[float, float, float] | None = None,
        base_stable_xy_range_m: float = DEFAULT_BASE_STABLE_XY_RANGE_M,
        base_stable_yaw_range_deg: float = DEFAULT_BASE_STABLE_YAW_RANGE_DEG,
        base_max_linear_vel_m_s: float = DEFAULT_BASE_MAX_LINEAR_VEL_M_S,
        base_max_yaw_vel_rad_s: float = DEFAULT_BASE_MAX_YAW_VEL_RAD_S,
        expected_safety_ticket: tuple[int, int] | None = None,
        expected_reset_generation: int | None = None,
        expected_arm_submit_seq: int | None = None,
        require_full_command_metadata: bool = False,
        target_match_tol_rad: float = 1e-6,
    ) -> None:
        av_cfg = ActiveViewConfig()
        self.q_target = np.asarray(q_target, dtype=np.float64).reshape(6)
        self.dt_s = float(dt_s)
        self.tolerance_rad = float(av_cfg.tolerance_rad if tolerance_rad is None else tolerance_rad)
        self.stable_s = float(av_cfg.stable_s if stable_s is None else stable_s)
        self.stable_range_rad = float(av_cfg.stable_range_rad if stable_range_rad is None else stable_range_rad)
        self.window_samples = max(1, int(math.ceil(self.stable_s / self.dt_s)))
        self.cmd_id = cmd_id
        self.require_base_stable = bool(require_base_stable)
        self.ref_base_pose_w = tuple(float(v) for v in ref_base_pose_w) if ref_base_pose_w is not None else None
        self.base_stable_xy_range_m = float(base_stable_xy_range_m)
        self.base_stable_yaw_range_deg = float(base_stable_yaw_range_deg)
        self.base_max_linear_vel_m_s = float(base_max_linear_vel_m_s)
        self.base_max_yaw_vel_rad_s = float(base_max_yaw_vel_rad_s)
        self.expected_safety_ticket: tuple[int, int] | None = (
            (int(expected_safety_ticket[0]), int(expected_safety_ticket[1]))
            if expected_safety_ticket is not None else None
        )
        self.expected_reset_generation: int | None = (
            int(expected_reset_generation) if expected_reset_generation is not None else None
        )
        self.expected_arm_submit_seq: int | None = (
            int(expected_arm_submit_seq) if expected_arm_submit_seq is not None else None
        )
        self.require_full_command_metadata = bool(require_full_command_metadata)
        self.target_match_tol_rad = float(target_match_tol_rad)

        self.window: list[np.ndarray] = []
        self.base_window: list[np.ndarray] = []
        self.steps_evaluated = 0
        self.last_pos_err_rad = float('inf')
        self.last_reported_vel_max_rad_s = float('inf')
        self.last_window_ptp_rad: float | None = None
        self.last_fd_vel_max_rad_s: float | None = None
        self.last_base_xy_ptp_m: float | None = None
        self.last_base_yaw_ptp_deg: float | None = None
        self.last_base_fd_lin_vel_m_s: float | None = None
        self.last_base_fd_yaw_vel_rad_s: float | None = None
        self.last_base_rep_lin_vel_m_s: float | None = None
        self.last_base_rep_yaw_vel_rad_s: float | None = None
        self.last_cmd_status: str | None = None
        self.last_cmd_result: dict[str, Any] | None = None
        self.receipt_latched: bool = False
        self.succeeded_receipt: dict[str, Any] | None = None
        self.succeeded_sim_step: int | None = None
        self.succeeded_eval_step: int | None = None

    def reset(self) -> None:
        self.window.clear()
        self.base_window.clear()
        self.last_window_ptp_rad = None
        self.last_base_xy_ptp_m = None
        self.last_base_yaw_ptp_deg = None

    def _abort(self, reason: str) -> dict[str, Any]:
        self.reset()
        return {'settled': False, 'aborted': True, 'reason': str(reason)}

    def update(
        self,
        *,
        q_actual: np.ndarray,
        qd_reported: np.ndarray | None = None,
        arm_command_state: str | None = 'HOLD',
        valid: bool = True,
        ready: bool = True,
        contact_safety_state: str = 'NORMAL',
        command_result: dict[str, Any] | None = None,
        command_result_error: str | None = None,
        base_pose_w: tuple[float, float, float] | list[float] | np.ndarray | None = None,
        base_vel_w: list[float] | np.ndarray | None = None,
        sim_step: int | None = None,
        arm_target_live: list[float] | np.ndarray | None = None,
        safety_ticket_live: tuple[int, int] | list[int] | None = None,
        safety_ticket_error: str | None = None,
        reset_generation_live: int | None = None,
        arm_submit_seq_live: int | None = None,
    ) -> dict[str, Any]:
        self.steps_evaluated += 1
        q_now = np.asarray(q_actual, dtype=np.float64).reshape(6)
        if not np.isfinite(q_now).all():
            return self._abort('non_finite_arm_q')
        if qd_reported is not None:
            qd_arr = np.asarray(qd_reported, dtype=np.float64).reshape(6)
            self.last_reported_vel_max_rad_s = float(np.max(np.abs(qd_arr)))
        self.last_pos_err_rad = float(np.max(np.abs(q_now - self.q_target)))

        # 1) 全程实时硬约束（收到成功回执前后均须每步满足，任一违背当步立即中止）
        if str(contact_safety_state) != 'NORMAL':
            return self._abort(f'contact_safety_not_normal_in_settle({contact_safety_state})')
        if safety_ticket_error is not None:
            return self._abort(safety_ticket_error)
        if self.expected_reset_generation is not None and reset_generation_live is not None:
            if int(reset_generation_live) != int(self.expected_reset_generation):
                return self._abort(
                    f'reset_generation_changed(expected={self.expected_reset_generation},got={reset_generation_live})'
                )
        live_ticket_tuple: tuple[int, int] | None = None
        if safety_ticket_live is not None:
            if len(safety_ticket_live) != 2:
                return self._abort(f'invalid_live_safety_ticket({safety_ticket_live!r})')
            live_ticket_tuple = (int(safety_ticket_live[0]), int(safety_ticket_live[1]))
            if self.expected_safety_ticket is not None and live_ticket_tuple != self.expected_safety_ticket:
                return self._abort(
                    f'safety_ticket_changed(expected={self.expected_safety_ticket},got={live_ticket_tuple})'
                )
        if self.expected_arm_submit_seq is not None and arm_submit_seq_live is not None:
            if int(arm_submit_seq_live) != int(self.expected_arm_submit_seq):
                return self._abort(
                    f'extra_arm_command_submitted(expected_seq={self.expected_arm_submit_seq},got_seq={arm_submit_seq_live})'
                )
        if arm_target_live is not None:
            t_live = np.asarray(arm_target_live, dtype=np.float64).reshape(-1)
            if len(t_live) != 6 or not np.isfinite(t_live).all():
                return self._abort('invalid_live_arm_target')
            t_diff = float(np.max(np.abs(t_live - self.q_target)))
            if t_diff > self.target_match_tol_rad:
                return self._abort(f'live_arm_target_replaced(max_diff_rad={t_diff:.6f})')

        # 2) 命令回执核验（成功前每步强检；成功后锁存回执副本且不再查历史表，但仍强检实时 HOLD 与上述全部实时约束）
        if self.cmd_id is not None:
            if not self.receipt_latched:
                if command_result_error is not None:
                    return self._abort(
                        f'missing_command_result_before_succeeded(cmd_id={self.cmd_id},err={command_result_error})'
                    )
                if not isinstance(command_result, Mapping):
                    return self._abort(f'missing_command_result(cmd_id={self.cmd_id})')
                self.last_cmd_result = deepcopy(dict(command_result))

                res_id = command_result.get('id')
                if res_id is None:
                    return self._abort(f'missing_command_id(expected={self.cmd_id})')
                if int(res_id) != int(self.cmd_id):
                    return self._abort(f'command_id_mismatch(expected={self.cmd_id},got={res_id})')

                if self.require_full_command_metadata or ('kind' in command_result):
                    if str(command_result.get('kind')) != 'arm':
                        return self._abort(f"command_kind_mismatch(expected='arm',got={command_result.get('kind')!r})")

                if self.require_full_command_metadata or ('target' in command_result):
                    raw_tgt = command_result.get('target')
                    if raw_tgt is None:
                        return self._abort(f'missing_command_target(cmd_id={self.cmd_id})')
                    cmd_tgt = np.asarray(raw_tgt, dtype=np.float64).reshape(-1)
                    if len(cmd_tgt) != 6 or not np.isfinite(cmd_tgt).all():
                        return self._abort(f'invalid_command_target(cmd_id={self.cmd_id})')
                    c_diff = float(np.max(np.abs(cmd_tgt - self.q_target)))
                    if c_diff > self.target_match_tol_rad:
                        return self._abort(f'command_target_mismatch(cmd_id={self.cmd_id},max_diff_rad={c_diff:.6f})')

                if self.require_full_command_metadata or ('safety_ticket' in command_result):
                    raw_tk = command_result.get('safety_ticket')
                    if raw_tk is None or len(raw_tk) != 2:
                        return self._abort(f'missing_or_invalid_command_safety_ticket(cmd_id={self.cmd_id},got={raw_tk!r})')
                    cmd_tk = (int(raw_tk[0]), int(raw_tk[1]))
                    if self.expected_safety_ticket is None:
                        self.expected_safety_ticket = cmd_tk
                    elif cmd_tk != self.expected_safety_ticket:
                        return self._abort(
                            f'command_safety_ticket_mismatch(expected={self.expected_safety_ticket},got={cmd_tk})'
                        )
                    if live_ticket_tuple is not None and cmd_tk != live_ticket_tuple:
                        return self._abort(
                            f'command_vs_live_safety_ticket_mismatch(cmd={cmd_tk},live={live_ticket_tuple})'
                        )

                status_str = str(command_result.get('status') or '')
                self.last_cmd_status = status_str or None
                if status_str in COMMAND_ABORT_STATUSES:
                    return self._abort(
                        f"arm_command_{status_str}(cmd_id={self.cmd_id},reason={command_result.get('reason')})"
                    )
                if status_str in COMMAND_IN_PROGRESS_STATUSES:
                    cmd_ready_for_settle = False
                elif status_str == 'succeeded':
                    if (
                        command_result.get('trajectory_complete') is not True
                        or command_result.get('actual_at_target') is not True
                    ):
                        return self._abort(
                            f"inconsistent_succeeded_receipt(cmd_id={self.cmd_id},"
                            f"traj_complete={command_result.get('trajectory_complete')!r},"
                            f"actual_at_target={command_result.get('actual_at_target')!r})"
                        )
                    self.receipt_latched = True
                    self.succeeded_receipt = deepcopy(dict(command_result))
                    self.succeeded_sim_step = int(sim_step) if sim_step is not None else None
                    self.succeeded_eval_step = int(self.steps_evaluated)
                    cmd_ready_for_settle = True
                else:
                    return self._abort(
                        f"arm_command_unknown_status(cmd_id={self.cmd_id},status={status_str!r},"
                        f"reason={command_result.get('reason')!r})"
                    )
            else:
                # 已收到合法成功回执：不再查询命令历史，但若机械臂退出 HOLD 则说明控制意图被外部改动，立即中止！
                if str(arm_command_state) != 'HOLD':
                    return self._abort(
                        f'post_succeeded_arm_command_state_not_hold(cmd_id={self.cmd_id},state={arm_command_state!r})'
                    )
                if valid is not True or ready is not True:
                    return self._abort(
                        f'post_succeeded_runtime_not_valid_or_ready(valid={valid!r},ready={ready!r})'
                    )
                cmd_ready_for_settle = True
        else:
            cmd_ready_for_settle = True

        base_vel_ok = True
        bp_arr: np.ndarray | None = None
        if base_pose_w is not None:
            bp_arr = np.asarray(base_pose_w, dtype=np.float64).reshape(3)
        if base_vel_w is not None:
            bv = np.asarray(base_vel_w, dtype=np.float64).reshape(-1)
            if len(bv) >= 6 and np.isfinite(bv[:6]).all():
                lin_v = float(math.hypot(float(bv[0]), float(bv[1])))
                yaw_v = float(abs(float(bv[5])))
                self.last_base_rep_lin_vel_m_s = lin_v
                self.last_base_rep_yaw_vel_rad_s = yaw_v
                if self.require_base_stable:
                    if lin_v > self.base_max_linear_vel_m_s or yaw_v > self.base_max_yaw_vel_rad_s:
                        base_vel_ok = False
            elif self.require_base_stable:
                base_vel_ok = False
        if self.require_base_stable and (bp_arr is None or not np.isfinite(bp_arr).all()):
            base_vel_ok = False

        state_ok = (
            str(arm_command_state) == 'HOLD'
            and (valid is True)
            and (ready is True)
            and (str(contact_safety_state) == 'NORMAL')
            and cmd_ready_for_settle
            and (self.last_pos_err_rad <= self.tolerance_rad)
            and base_vel_ok
        )

        if state_ok:
            self.window.append(q_now.copy())
            if bp_arr is not None:
                self.base_window.append(bp_arr.copy())
            if len(self.window) >= self.window_samples:
                recent = np.asarray(self.window[-self.window_samples:], dtype=np.float64)
                ptp_max = float(np.ptp(recent, axis=0).max())
                self.last_window_ptp_rad = ptp_max
                if len(recent) >= 2:
                    self.last_fd_vel_max_rad_s = float(np.max(np.abs(np.diff(recent, axis=0)) / self.dt_s))
                else:
                    self.last_fd_vel_max_rad_s = 0.0

                base_window_ok = True
                base_info: dict[str, Any] | None = None
                if self.require_base_stable:
                    if len(self.base_window) < self.window_samples:
                        base_window_ok = False
                    else:
                        brec = np.asarray(self.base_window[-self.window_samples:], dtype=np.float64)
                        xy_ptp_m = float(math.hypot(float(np.ptp(brec[:, 0])), float(np.ptp(brec[:, 1]))))
                        yaws_unw = np.unwrap(brec[:, 2])
                        yaw_ptp_deg = float(math.degrees(float(np.ptp(yaws_unw))))
                        if len(brec) >= 2:
                            dxy_step = np.hypot(np.diff(brec[:, 0]), np.diff(brec[:, 1]))
                            dyaw_step = np.abs(np.diff(yaws_unw))
                            fd_lin_v = float(np.max(dxy_step) / self.dt_s)
                            fd_yaw_v = float(np.max(dyaw_step) / self.dt_s)
                        else:
                            fd_lin_v = 0.0
                            fd_yaw_v = 0.0
                        self.last_base_xy_ptp_m = xy_ptp_m
                        self.last_base_yaw_ptp_deg = yaw_ptp_deg
                        self.last_base_fd_lin_vel_m_s = fd_lin_v
                        self.last_base_fd_yaw_vel_rad_s = fd_yaw_v
                        base_window_ok = bool(
                            xy_ptp_m <= self.base_stable_xy_range_m
                            and yaw_ptp_deg <= self.base_stable_yaw_range_deg
                            and fd_lin_v <= self.base_max_linear_vel_m_s
                            and fd_yaw_v <= self.base_max_yaw_vel_rad_s
                        )
                        ref_err_xy_mm = None
                        ref_err_yaw_deg = None
                        if self.ref_base_pose_w is not None:
                            ref_err_xy_mm = round(
                                float(math.hypot(brec[-1, 0] - self.ref_base_pose_w[0], brec[-1, 1] - self.ref_base_pose_w[1])) * 1000.0,
                                4,
                            )
                            ref_err_yaw_deg = round(
                                float(math.degrees(wrap_angle_rad(brec[-1, 2] - self.ref_base_pose_w[2]))),
                                4,
                            )
                        base_info = {
                            'require_base_stable': True,
                            'base_feedback_source': 'ideal_sim_root_state_world',
                            'window_samples': self.window_samples,
                            'xy_range_limit_mm': round(self.base_stable_xy_range_m * 1000.0, 3),
                            'yaw_range_limit_deg': round(self.base_stable_yaw_range_deg, 4),
                            'linear_vel_limit_m_s': self.base_max_linear_vel_m_s,
                            'yaw_vel_limit_rad_s': self.base_max_yaw_vel_rad_s,
                            'window_xy_ptp_mm': round(xy_ptp_m * 1000.0, 4),
                            'window_yaw_ptp_deg': round(yaw_ptp_deg, 4),
                            'window_fd_max_linear_vel_m_s': round(fd_lin_v, 6),
                            'window_fd_max_yaw_vel_rad_s': round(fd_yaw_v, 6),
                            'reported_linear_vel_m_s': round(self.last_base_rep_lin_vel_m_s, 6) if self.last_base_rep_lin_vel_m_s is not None else None,
                            'reported_yaw_vel_rad_s': round(self.last_base_rep_yaw_vel_rad_s, 6) if self.last_base_rep_yaw_vel_rad_s is not None else None,
                            'final_base_pose_w': [round(float(v), 6) for v in brec[-1]],
                            'final_err_from_ref_xy_mm': ref_err_xy_mm,
                            'final_err_from_ref_yaw_signed_deg': ref_err_yaw_deg,
                        }

                if ptp_max <= self.stable_range_rad and base_window_ok:
                    return {
                        'settled': True,
                        'aborted': False,
                        'reason': None,
                        'window_samples': self.window_samples,
                        'window_ptp_rad': ptp_max,
                        'final_pos_err_rad': self.last_pos_err_rad,
                        'final_reported_max_vel_rad_s': self.last_reported_vel_max_rad_s,
                        'window_fd_max_vel_rad_s': self.last_fd_vel_max_rad_s,
                        'command_status': self.last_cmd_status,
                        'base_settle': base_info,
                    }
        else:
            self.reset()

        return {'settled': False, 'aborted': False, 'reason': None}


def _wait_arm_settled(
    runtime,
    recorder: ObservationStepRecorder,
    *,
    q_target: np.ndarray,
    substage: str,
    cmd_id: int | None = None,
    submitted_sim_step: int | None = None,
    pos_tol_rad: float | None = None,
    stable_s: float | None = None,
    stable_range_rad: float | None = None,
    require_base_stable: bool = False,
    max_steps: int = 1850,
) -> dict[str, Any]:
    """推进物理步直至机械臂（及采帧点联合底盘）通过窗口 ptp 判稳；遇命令失败、替换或保护异常立即同一步中止。"""
    t_seg_start = time.perf_counter()
    recorder.set_substage(substage, trigger='wait_arm_settled')
    dt_s = float(getattr(runtime, 'dt', 1.0 / 120.0))
    st_init = runtime.robot_state() if hasattr(runtime, 'robot_state') else {}
    init_ticket, init_ticket_err = _read_live_safety_ticket(runtime, st_init)
    init_reset_gen = st_init.get('reset_generation') if isinstance(st_init, Mapping) else None
    expected_arm_submit_seq = int(recorder.arm_submit_seq)
    require_full_meta = bool(hasattr(runtime, 'safety_ticket'))
    start_row_idx = len(recorder.step_rows)

    def _seg_drift_stats() -> dict[str, Any]:
        seg_rows = recorder.step_rows[start_row_idx:]
        return {
            'segment_wall_s': round(time.perf_counter() - t_seg_start, 3),
            'segment_start_sim_step': int(seg_rows[0]['sim_step']) if seg_rows else None,
            'segment_end_sim_step': int(seg_rows[-1]['sim_step']) if seg_rows else None,
            'segment_peak_base_drift_xy_mm': round(max((r['base_drift_xy_mm'] for r in seg_rows), default=0.0), 3),
            'segment_peak_base_drift_yaw_deg': round(max((r['base_drift_yaw_deg'] for r in seg_rows), default=0.0), 4),
            'segment_end_base_drift_xy_mm': round(seg_rows[-1]['base_drift_xy_mm'], 3) if seg_rows else None,
            'segment_end_base_drift_yaw_deg': round(seg_rows[-1]['base_drift_yaw_deg'], 4) if seg_rows else None,
        }

    def _finalize_abort(reason: str, steps_taken: int, mon: ActiveViewWindowSettleMonitor | None = None) -> dict[str, Any]:
        cur_step = int(getattr(runtime, 'steps', -1))
        if recorder.abort_reason is None:
            recorder.abort_reason = str(reason)
            recorder.abort_step = cur_step
        if recorder.base_hold_mode == 'electronic_hold':
            _revoke_base_velocity_command(runtime)
        out = {
            'settled': False,
            'aborted': True,
            'reason': str(reason),
            'cmd_id': cmd_id,
            'submitted_sim_step': submitted_sim_step,
            'arm_submit_seq': expected_arm_submit_seq,
            'aborted_sim_step': cur_step,
            'steps_taken': int(steps_taken),
            'command_status': mon.last_cmd_status if mon is not None else None,
            'command_result': mon.last_cmd_result if mon is not None else None,
            'receipt_latched': bool(mon.receipt_latched) if mon is not None else False,
            'command_succeeded_sim_step': mon.succeeded_sim_step if mon is not None else None,
            'command_succeeded_receipt': deepcopy(mon.succeeded_receipt) if (mon is not None and mon.succeeded_receipt is not None) else None,
            **_seg_drift_stats(),
        }
        if mon is not None:
            out['final_pos_err_rad'] = round(mon.last_pos_err_rad, 6) if math.isfinite(mon.last_pos_err_rad) else None
            out['final_reported_max_vel_rad_s'] = (
                round(mon.last_reported_vel_max_rad_s, 6) if math.isfinite(mon.last_reported_vel_max_rad_s) else None
            )
        return out

    if init_ticket_err is not None:
        return _finalize_abort(init_ticket_err, 0, None)

    monitor = ActiveViewWindowSettleMonitor(
        q_target=q_target,
        dt_s=dt_s,
        tolerance_rad=pos_tol_rad,
        stable_s=stable_s,
        stable_range_rad=stable_range_rad,
        cmd_id=cmd_id,
        require_base_stable=require_base_stable,
        ref_base_pose_w=recorder.ref_base_pose_w,
        expected_safety_ticket=init_ticket,
        expected_reset_generation=init_reset_gen,
        expected_arm_submit_seq=expected_arm_submit_seq,
        require_full_command_metadata=require_full_meta,
    )
    steps_taken = 0

    for _ in range(int(max_steps)):
        if runtime.step(render=False) is None:
            return _finalize_abort(recorder.abort_reason or 'runtime_step_none', steps_taken, monitor)
        steps_taken += 1
        if recorder.abort_reason is not None:
            return _finalize_abort(recorder.abort_reason, steps_taken, monitor)

        sim_step_now = int(getattr(runtime, 'steps', -1))
        st = runtime.robot_state()
        q_now = np.asarray(st['arm_q'], dtype=np.float64).reshape(6)
        qd_now = np.asarray(st.get('arm_qd', [0.0] * 6), dtype=np.float64).reshape(6)
        bp_now = _extract_planar_base_from_state(st)
        bv_now = st.get('base_velocity_world')
        cs_raw = st.get('contact_safety')
        cs_state = str(cs_raw.get('state', 'MISSING')) if (isinstance(cs_raw, Mapping) and cs_raw.get('state') is not None) else 'MISSING'
        live_ticket, live_ticket_err = _read_live_safety_ticket(runtime, st)
        live_reset_gen = st.get('reset_generation')
        live_arm_target = st.get('arm_target')

        # 仅在尚未锁存有效成功回执前查询公开 command_result(cmd_id)；成功前查无记录必当步中止，绝不忽略 KeyError！
        cmd_res = None
        cmd_res_err = None
        if cmd_id is not None and not monitor.receipt_latched:
            if hasattr(runtime, 'command_result'):
                try:
                    cmd_res = runtime.command_result(cmd_id)
                except KeyError as exc:
                    cmd_res = None
                    cmd_res_err = f'KeyError:{exc}'
            else:
                cmd_res_err = 'runtime_missing_command_result_method'

        ev = monitor.update(
            q_actual=q_now,
            qd_reported=qd_now,
            arm_command_state=st.get('arm_command_state'),
            valid=(st.get('valid') is True),
            ready=(st.get('ready') is True),
            contact_safety_state=cs_state,
            command_result=cmd_res,
            command_result_error=cmd_res_err,
            base_pose_w=bp_now,
            base_vel_w=bv_now,
            sim_step=sim_step_now,
            arm_target_live=live_arm_target,
            safety_ticket_live=live_ticket,
            safety_ticket_error=live_ticket_err,
            reset_generation_live=live_reset_gen,
            arm_submit_seq_live=int(recorder.arm_submit_seq),
        )
        if ev['aborted']:
            return _finalize_abort(ev['reason'], steps_taken, monitor)
        if ev['settled']:
            return {
                'settled': True,
                'aborted': False,
                'settle_criterion': 'active_view_window_ptp_with_base_stability' if require_base_stable else 'active_view_window_ptp',
                'cmd_id': cmd_id,
                'submitted_sim_step': submitted_sim_step,
                'arm_submit_seq': expected_arm_submit_seq,
                'receipt_latched': bool(monitor.receipt_latched),
                'command_succeeded_sim_step': monitor.succeeded_sim_step,
                'command_succeeded_receipt': deepcopy(monitor.succeeded_receipt) if monitor.succeeded_receipt is not None else None,
                'settle_completed_sim_step': sim_step_now,
                'steps_taken': steps_taken,
                'window_samples': monitor.window_samples,
                'stable_s': monitor.stable_s,
                'stable_range_rad': monitor.stable_range_rad,
                'window_ptp_rad': round(float(ev['window_ptp_rad']), 6),
                'window_ptp_deg': round(math.degrees(float(ev['window_ptp_rad'])), 4),
                'final_pos_err_rad': round(float(ev['final_pos_err_rad']), 6),
                'final_pos_err_deg': round(math.degrees(float(ev['final_pos_err_rad'])), 4),
                'final_reported_max_vel_rad_s': round(float(ev['final_reported_max_vel_rad_s']), 6),
                'window_fd_max_vel_rad_s': round(float(ev['window_fd_max_vel_rad_s']), 6),
                'pos_tol_rad': monitor.tolerance_rad,
                'command_status': monitor.last_cmd_status,
                'command_result': monitor.last_cmd_result,
                'base_settle': ev.get('base_settle'),
                **_seg_drift_stats(),
            }

    return _finalize_abort(
        (
            f'settle_timeout(steps={steps_taken},pos_err_rad={monitor.last_pos_err_rad:.5f},'
            f'window_len={len(monitor.window)}/{monitor.window_samples},'
            f'window_ptp_rad={monitor.last_window_ptp_rad},'
            f'base_xy_ptp_mm={round(monitor.last_base_xy_ptp_m * 1000.0, 3) if monitor.last_base_xy_ptp_m is not None else None},'
            f'base_yaw_ptp_deg={round(monitor.last_base_yaw_ptp_deg, 3) if monitor.last_base_yaw_ptp_deg is not None else None},'
            f'reported_vel_max={monitor.last_reported_vel_max_rad_s:.5f})'
        ),
        steps_taken,
        monitor,
    )


def _read_posthoc_target_pose(runtime, target_obj_name: str) -> dict[str, Any] | None:
    """仅作事后离线诊断：读取杯体是否发生意外位移/倾倒，绝不传入在线观测 NPZ 或下游算法。"""
    scene = getattr(runtime, 'scene', None)
    if scene is None or not hasattr(scene, 'object_pose'):
        return None
    try:
        pos, quat = scene.object_pose(target_obj_name)
        return {
            'target_object_posthoc_only': str(target_obj_name),
            'pos_w_m': [round(float(v), 6) for v in pos],
            'quat_wxyz': [round(float(v), 7) for v in quat],
        }
    except Exception:
        return None


def run_c06_continuous_observation(
    runtime,
    *,
    out_dir: Path,
    precheck_report: dict[str, Any],
    initial_build_readback: dict[str, Any],
    c06_reset_fn,
    settle_after_reset_steps: int = 45,
    required_stable_steps: int | None = None,
    stable_s: float | None = None,
    pos_tol_rad: float | None = None,
    stable_range_rad: float | None = None,
    max_render_steps: int = 12,
    arm_speed_rad_s: float | None = 0.50,
    base_hold_mode: str = 'zero_velocity',
    capture_run_id: str | None = None,
    require_base_stable_at_capture: bool = True,
    sync_config: SyncCaptureConfig | None = None,
) -> dict[str, Any]:
    """执行 18B 单幕 C06 连续多视角观察采集（同一编排路径覆盖模拟运行时单测与真实 Isaac Sim）。"""
    if base_hold_mode not in BASE_HOLD_MODES:
        raise ValueError(f'Unsupported base_hold_mode={base_hold_mode!r}, expected one of {BASE_HOLD_MODES}')
    t0 = time.perf_counter()
    eff_capture_run_id = (
        str(capture_run_id)
        if capture_run_id is not None
        else f"exp18b_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    )
    av_cfg = ActiveViewConfig()
    dt_s = float(getattr(runtime, 'dt', 1.0 / 120.0))
    eff_tol = float(av_cfg.tolerance_rad if pos_tol_rad is None else pos_tol_rad)
    eff_range = float(av_cfg.stable_range_rad if stable_range_rad is None else stable_range_rad)
    if stable_s is not None:
        eff_stable_s = float(stable_s)
    elif required_stable_steps is not None:
        eff_stable_s = float(required_stable_steps) * dt_s
    else:
        eff_stable_s = float(av_cfg.stable_s)

    out_root = Path(out_dir).resolve()
    obs_dir = out_root / '18b'
    frames_dir = obs_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    seq = list(precheck_report['selected_observation_sequence'])
    if len(seq) != 5:
        raise ValueError(f'Expected 5-step observation sequence [F0, VIA_1, O, VIA_2, F1], got len={len(seq)}')

    # 1) 执行唯一的初始建场 C06 场景复位，并立即在任何受控实验步前读取初态回读！
    c06_reset_fn(runtime)
    after_reset_readback = read_initial_arm_state_readback(runtime, label='after_c06_scene_build_reset_before_steps')

    target_prim_prefix = f'/World/Scene/Obj_{C06_TARGET_OBJECT}'
    if hasattr(runtime, 'scene') and hasattr(runtime.scene, 'specs') and C06_TARGET_OBJECT in runtime.scene.specs:
        target_prim_prefix = str(runtime.scene.specs[C06_TARGET_OBJECT].prim_path)
    support_colliders = (
        tuple(runtime.collision_observer.support_colliders)
        if getattr(runtime, 'collision_observer', None) is not None else ()
    )
    init_ev_seq = (
        int(runtime.collision_observer.event_sequence)
        if getattr(runtime, 'collision_observer', None) is not None else 0
    )

    recorder = ObservationStepRecorder(
        runtime,
        target_prim_prefix=target_prim_prefix,
        support_colliders=support_colliders,
        initial_event_sequence=init_ev_seq,
        ref_base_pose_w=C06_BASE_POSE_W,
        jsonl_path=obs_dir / 'continuous_c06_observation_steps.jsonl',
        base_hold_mode=base_hold_mode,
        capture_run_id=eff_capture_run_id,
    )

    captured_frames: dict[str, Any] = {}
    posthoc_mug_poses: dict[str, Any] = {}
    motion_reports: list[dict[str, Any]] = []
    aborted = False
    abort_reason: str | None = None
    unhandled_exception: str | None = None
    prev_meta: dict[str, Any] | None = None

    recorder.attach()
    try:
        # 2) 建场复位后在重力下稳定等待至 runtime.ready == True（期间严禁下发驻车速度纠偏！）
        recorder.set_substage('post_reset_gravity_settle', trigger='initial_settle')
        n_settle = max(int(settle_after_reset_steps), int(getattr(runtime, 'settle_steps', 0)) + 2)
        for _ in range(n_settle):
            if runtime.step(render=False) is None or recorder.abort_reason is not None:
                aborted = True
                abort_reason = recorder.abort_reason or 'aborted_during_post_reset_settle'
                break
        posthoc_mug_poses['after_initial_settle'] = _read_posthoc_target_pose(runtime, C06_TARGET_OBJECT)

        # 3) 按固定观察序列推进：F0(SV_front_mid) -> VIA_1 -> O -> VIA_2 -> F1(SV_front_mid)
        if not aborted:
            for idx, item in enumerate(seq):
                tag = str(item['tag'])
                pname = str(item['pose_name'])
                q_goal = np.asarray(item['q_rad'], dtype=np.float64).reshape(6)
                do_cap = bool(item['capture'])
                req_base_stab = bool(require_base_stable_at_capture and do_cap)

                if idx == 0:
                    # F0 已从合法初态起步，无运动命令，用机械臂+底盘联合窗口确认静止停稳
                    settle_rep = _wait_arm_settled(
                        runtime, recorder,
                        q_target=q_goal,
                        substage=f'settle_{tag}_{pname}',
                        pos_tol_rad=eff_tol,
                        stable_s=eff_stable_s,
                        stable_range_rad=eff_range,
                        require_base_stable=req_base_stab,
                        max_steps=180,
                    )
                else:
                    recorder.set_substage(f'move_to_{tag}_{pname}', trigger=f'submit_arm_target({tag})')
                    submitted_step = int(getattr(runtime, 'steps', 0))
                    cmd_id = runtime.submit_arm_target(
                        q_goal.tolist(),
                        speed=arm_speed_rad_s,
                        tolerance_rad=eff_tol,
                        timeout_s=15.0,
                    )
                    settle_rep = _wait_arm_settled(
                        runtime, recorder,
                        q_target=q_goal,
                        substage=f'move_and_settle_{tag}_{pname}',
                        cmd_id=cmd_id,
                        submitted_sim_step=submitted_step,
                        pos_tol_rad=eff_tol,
                        stable_s=eff_stable_s,
                        stable_range_rad=eff_range,
                        require_base_stable=req_base_stab,
                        max_steps=1850,
                    )
                motion_reports.append({
                    'seq_idx': idx, 'tag': tag, 'pose_name': pname, 'capture': do_cap, **settle_rep,
                })
                if not settle_rep.get('settled', False) or recorder.abort_reason is not None:
                    aborted = True
                    abort_reason = recorder.abort_reason or settle_rep.get('reason') or f'failed_to_settle_{tag}'
                    break

                if do_cap:
                    recorder.set_substage(f'capture_{tag}_{pname}', trigger=f'capture_synchronized_observation({tag})')
                    bundle = capture_synchronized_observation(
                        runtime,
                        max_render_steps=int(max_render_steps),
                        prev_frame_meta=prev_meta,
                        allow_reset_transition=False,
                        settle_basis=settle_rep,
                        abort_check_fn=lambda: recorder.abort_reason,
                        capture_run_id=eff_capture_run_id,
                        capture_tag=tag,
                        capture_pose_name=pname,
                        max_capture_base_disp_xy_m=DEFAULT_BASE_CAPTURE_MAX_XY_DISP_M if require_base_stable_at_capture else None,
                        max_capture_base_disp_yaw_deg=DEFAULT_BASE_CAPTURE_MAX_YAW_DISP_DEG if require_base_stable_at_capture else None,
                        config=sync_config,
                    )
                    if recorder.abort_reason is not None:
                        aborted = True
                        abort_reason = recorder.abort_reason
                        captured_frames[tag] = {
                            'tag': tag,
                            'pose_name': pname,
                            'npz_file': None,
                            'npz_file_sha256': None,
                            'time_pose_sync_verified': False,
                            'observation_usable': False,
                            'sync_verified': False,
                            'eligible_as_trusted_planning_start': False,
                            'sync_errors': [recorder.abort_reason, *list(bundle['sync_errors'])],
                            'planning_start_blockers': [recorder.abort_reason, *list(bundle['planning_start_blockers'])],
                            'sync_meta': bundle['sync_meta'],
                            'roundtrip_verification': None,
                            'aborted_during_capture': True,
                        }
                        break

                    npz_name = f'{tag}_{pname}.npz'
                    npz_path = frames_dir / npz_name
                    saved_rel = None
                    saved_sha = None
                    rt_chk = None
                    if bundle.get('frame_arrays') is not None and bundle.get('sync_meta') is not None:
                        save_synchronized_frame_npz(bundle, npz_path)
                        saved_rel = str(npz_path.relative_to(out_root))
                        saved_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
                        rt_chk = verify_synchronized_frame_npz_roundtrip(
                            npz_path,
                            require_synchronized=True,
                            prev_frame_meta=prev_meta,
                            allow_reset_transition=False,
                            config=sync_config,
                        )
                    posthoc_mug_poses[tag] = _read_posthoc_target_pose(runtime, C06_TARGET_OBJECT)
                    rec_entry = {
                        'tag': tag,
                        'pose_name': pname,
                        'npz_file': saved_rel,
                        'npz_file_sha256': saved_sha,
                        'time_pose_sync_verified': bool(bundle['time_pose_sync_verified']),
                        'observation_usable': bool(bundle['observation_usable']),
                        'sync_verified': bool(bundle['sync_verified']),
                        'eligible_as_trusted_planning_start': bool(bundle['eligible_as_trusted_planning_start']),
                        'sync_errors': list(bundle['sync_errors']),
                        'planning_start_blockers': list(bundle['planning_start_blockers']),
                        'sync_meta': bundle['sync_meta'],
                        'roundtrip_verification': (
                            {k: v for k, v in rt_chk.items() if k != 'verified_sync_meta'}
                            if isinstance(rt_chk, dict) else None
                        ),
                    }
                    captured_frames[tag] = rec_entry
                    if (
                        not bundle['sync_verified']
                        or not bundle['eligible_as_trusted_planning_start']
                        or not (rt_chk and rt_chk['roundtrip_verified'] and rt_chk['eligible_as_trusted_planning_start'])
                    ):
                        aborted = True
                        abort_reason = f"sync_capture_or_roundtrip_failed_{tag}:{bundle['planning_start_blockers']}"
                        break
                    prev_meta = bundle['sync_meta']
    except Exception as exc:
        aborted = True
        unhandled_exception = f'{type(exc).__name__}: {exc}'
        abort_reason = abort_reason or f'unhandled_exception:{unhandled_exception}'
    finally:
        # 结束、中止、异常均无条件撤销速度请求，且绝不推进额外物理步！
        if base_hold_mode == 'electronic_hold':
            _revoke_base_velocity_command(runtime)
        recorder.detach()

        # 4) 分列：相对固定初始站位 (0.28,0,0) 的误差 vs 帧间位移 (F0->O, O->F1, F0->F1)
        def _pair_base_disp(t_a: str, t_b: str) -> dict[str, Any] | None:
            if t_a not in captured_frames or t_b not in captured_frames:
                return None
            ma = captured_frames[t_a].get('sync_meta') or {}
            mb = captured_frames[t_b].get('sync_meta') or {}
            bpa = ma.get('actual_base_pose_w')
            bpb = mb.get('actual_base_pose_w')
            if not (bpa and bpb):
                return None
            dxy = round(math.hypot(bpb[0] - bpa[0], bpb[1] - bpa[1]) * 1000.0, 4)
            dyaw_signed = round(math.degrees(wrap_angle_rad(bpb[2] - bpa[2])), 4)
            return {
                'from_tag': t_a,
                'to_tag': t_b,
                'inter_frame_xy_disp_mm': dxy,
                'inter_frame_yaw_signed_deg': dyaw_signed,
                'inter_frame_yaw_abs_deg': round(abs(dyaw_signed), 4),
            }

        inter_frame_disps = {
            k: v for k, v in (
                ('F0_to_O', _pair_base_disp('F0', 'O')),
                ('O_to_F1', _pair_base_disp('O', 'F1')),
                ('F0_to_F1', _pair_base_disp('F0', 'F1')),
            )
            if v is not None
        }
        per_frame_err_from_ref: dict[str, Any] = {}
        for tag_k in ('F0', 'O', 'F1'):
            mk = (captured_frames.get(tag_k) or {}).get('sync_meta') or {}
            bpk = mk.get('actual_base_pose_w')
            if bpk:
                per_frame_err_from_ref[tag_k] = {
                    'sample_step': mk.get('sample_step'),
                    'actual_base_pose_w': list(bpk),
                    'xy_err_from_ref_mm': round(math.hypot(bpk[0] - C06_BASE_POSE_W[0], bpk[1] - C06_BASE_POSE_W[1]) * 1000.0, 4),
                    'yaw_err_from_ref_signed_deg': round(math.degrees(wrap_angle_rad(bpk[2] - C06_BASE_POSE_W[2])), 4),
                }

        f0_f1_drift: dict[str, Any] | None = None
        if 'F0' in captured_frames and 'F1' in captured_frames:
            m0 = captured_frames['F0'].get('sync_meta') or {}
            m1 = captured_frames['F1'].get('sync_meta') or {}
            if m0.get('robot_q_at_capture_rad') and m1.get('robot_q_at_capture_rad'):
                dq_deg = [
                    round(math.degrees(float(a - b)), 4)
                    for a, b in zip(m1['robot_q_at_capture_rad'], m0['robot_q_at_capture_rad'])
                ]
                bp0 = m0['actual_base_pose_w']
                bp1 = m1['actual_base_pose_w']
                dxy_mm = round(math.hypot(bp1[0] - bp0[0], bp1[1] - bp0[1]) * 1000.0, 4)
                dyaw_signed = round(math.degrees(wrap_angle_rad(bp1[2] - bp0[2])), 4)
                f0_f1_drift = {
                    'arm_q_delta_deg': dq_deg,
                    'arm_q_max_abs_delta_deg': round(max(abs(v) for v in dq_deg), 4),
                    'base_xy_drift_mm': dxy_mm,
                    'base_yaw_drift_deg': round(abs(dyaw_signed), 4),
                    'base_yaw_drift_signed_deg': dyaw_signed,
                    'f1_xy_err_from_ref_mm': round(math.hypot(bp1[0] - C06_BASE_POSE_W[0], bp1[1] - C06_BASE_POSE_W[1]) * 1000.0, 4),
                    'f1_yaw_err_from_ref_signed_deg': round(math.degrees(wrap_angle_rad(bp1[2] - C06_BASE_POSE_W[2])), 4),
                    'gripper_opening_f0_mm': round(float(m0['gripper_opening_m']) * 1000.0, 3) if m0.get('gripper_opening_m') is not None else None,
                    'gripper_opening_f1_mm': round(float(m1['gripper_opening_m']) * 1000.0, 3) if m1.get('gripper_opening_m') is not None else None,
                }
                p0 = (posthoc_mug_poses.get('F0') or {}).get('pos_w_m')
                p1 = (posthoc_mug_poses.get('F1') or {}).get('pos_w_m')
                if p0 and p1:
                    f0_f1_drift['posthoc_only_mug_disp_mm'] = round(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) * 1000.0, 4)

        step_summary = recorder.build_summary()
        sca = step_summary['strict_contact_audit']
        integrity_blockers: list[str] = []
        if recorder.abort_reason is not None:
            integrity_blockers.append(f'recorder_abort:{recorder.abort_reason}')
        if not step_summary['contiguous_every_physics_step']:
            integrity_blockers.append('non_contiguous_physics_steps')
        if not step_summary['no_reset_after_observe_verified']:
            integrity_blockers.append(f"unexpected_resets:{step_summary['reset_calls_after_observe_start']}")
        if not step_summary['all_steps_within_comfort_limits']:
            integrity_blockers.append('comfort_limit_violated_during_observation')
        if not sca.get('audit_complete', False) or int(sca.get('audit_gap_count', 0)) > 0:
            integrity_blockers.append(f"contact_audit_incomplete_or_gap(gaps={sca.get('audit_gap_count')})")
        if not sca.get('contact_safety_normal_all_steps', False):
            integrity_blockers.append('contact_safety_not_normal_all_steps')
        if sca.get('strict_zero_unexpected_contact') != 'pass':
            integrity_blockers.append(f"unexpected_contact:{sca.get('strict_zero_unexpected_contact')}")

        seq_audit = verify_multiframe_capture_sequence(
            captured_frames,
            expected_tags=('F0', 'O', 'F1'),
            out_dir=out_root,
            allow_reset_transition=False,
            expected_capture_run_id=eff_capture_run_id,
            config=sync_config,
        )
        if integrity_blockers:
            aborted = True
            if abort_reason is None:
                abort_reason = ';'.join(integrity_blockers)

        all_three_trusted = bool(
            (not aborted)
            and (len(integrity_blockers) == 0)
            and seq_audit['sequence_verified']
        )
        status = 'completed_all_trusted' if all_three_trusted else 'aborted_or_incomplete'

        posthoc_p = obs_dir / 'posthoc_only_sim_gt_state.json'
        posthoc_p.write_text(
            json.dumps({'posthoc_only_not_used_online': True, 'mug_poses': posthoc_mug_poses}, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )

        report = {
            'schema': 'exp18b_continuous_sync_observation_report_v3',
            'capture_run_id': eff_capture_run_id,
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'status': status,
            'aborted': bool(aborted),
            'abort_reason': abort_reason,
            'unhandled_exception': unhandled_exception,
            'integrity_blockers': integrity_blockers,
            'eligible_for_physical_submission': False,
            'grasp_executed': False,
            'active_base_relocation_executed': False,
            'base_hold_mode': base_hold_mode,
            'base_hold_correction_enabled': (base_hold_mode == 'electronic_hold'),
            'base_hold_feedback_source': 'ideal_sim_root_state_world',
            'base_hold_params_original_unchanged': {
                'function': 'mobile_manipulator.control.mobile_base_nav.compute_base_hold_velocity_body',
                'kp_xy': 4.0,
                'kp_yaw': 4.0,
                'max_v_m_s': 0.15,
                'max_w_rad_s': 0.30,
                'deadband_m': 0.0005,
                'deadband_rad': 0.002,
                'ref_base_pose_w': list(C06_BASE_POSE_W),
            },
            'snap_arm_q_called': False,
            'all_three_frames_trusted': bool(all_three_trusted),
            'settle_protocol': {
                'criterion': 'active_view_window_ptp_with_base_stability' if require_base_stable_at_capture else 'active_view_window_ptp',
                'tolerance_rad': eff_tol,
                'stable_s': eff_stable_s,
                'stable_range_rad': eff_range,
                'window_samples': max(1, int(math.ceil(eff_stable_s / dt_s))),
                'require_base_stable_at_capture': bool(require_base_stable_at_capture),
                'base_stable_xy_range_mm': round(DEFAULT_BASE_STABLE_XY_RANGE_M * 1000.0, 3),
                'base_stable_yaw_range_deg': DEFAULT_BASE_STABLE_YAW_RANGE_DEG,
                'base_max_linear_vel_m_s': DEFAULT_BASE_MAX_LINEAR_VEL_M_S,
                'base_max_yaw_vel_rad_s': DEFAULT_BASE_MAX_YAW_VEL_RAD_S,
                'capture_window_max_base_xy_disp_mm': round(DEFAULT_BASE_CAPTURE_MAX_XY_DISP_M * 1000.0, 3),
                'capture_window_max_base_yaw_disp_deg': DEFAULT_BASE_CAPTURE_MAX_YAW_DISP_DEG,
                'base_feedback_source': 'ideal_sim_root_state_world',
            },
            'measured_base_motion_summary': {
                **step_summary['measured_base_motion'],
                'per_frame_err_from_ref': per_frame_err_from_ref,
                'inter_frame_base_displacements': inter_frame_disps,
            },
            'initial_build_readback_before_first_step': initial_build_readback,
            'after_c06_scene_build_reset_readback': after_reset_readback,
            'motion_and_settle_reports': motion_reports,
            'captured_frames': captured_frames,
            'sequence_verification': seq_audit,
            'f0_to_f1_return_drift': f0_f1_drift,
            'continuous_step_recording': step_summary,
        }
        rep_p = obs_dir / '18b_sync_observation_report.json'
        rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description='exp18B C06 headless pure-observation continuous sync capture.')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--precheck-only', action='store_true')
    ap.add_argument('--render-gpu', type=int, default=0)
    ap.add_argument('--settle-steps', type=int, default=45)
    ap.add_argument('--arm-speed-rad-s', type=float, default=0.50)
    ap.add_argument(
        '--base-hold-mode',
        choices=BASE_HOLD_MODES,
        default='zero_velocity',
        help='底盘保持模式：默认 zero_velocity 沿用原零速度；electronic_hold 复用 compute_base_hold_velocity_body 原参数经 submit_base_velocity 纠偏。',
    )

    if '--precheck-only' in sys.argv:
        args, _ = ap.parse_known_args()
        out_dir = args.out_dir.resolve()
        rep = run_18b_full_scene_precheck(out_path=out_dir / '18b/18b_full_scene_precheck.json')
        print(f"[18B] Precheck only: passed={rep['precheck_passed']} selected_O={rep['selected_oblique_pose_name']}", flush=True)
        sys.exit(0 if rep['precheck_passed'] else 2)

    # 先执行离线预检：未通过绝不导入 AppLauncher 或启动 Isaac！
    pre_ap = argparse.ArgumentParser(add_help=False)
    pre_ap.add_argument('--out-dir', type=Path, required=True)
    pre_known, _ = pre_ap.parse_known_args()
    out_dir = pre_known.out_dir.resolve()
    if (out_dir / '18b/18b_sync_observation_report.json').exists():
        raise FileExistsError(f'Refusing to overwrite existing 18B observation report in {out_dir}')
    precheck = run_18b_full_scene_precheck(out_path=out_dir / '18b/18b_full_scene_precheck.json')
    if not precheck['precheck_passed']:
        print(f"[18B] Precheck FAILED -> refusing to launch Isaac Sim. Blockers: {precheck['blockers']}", flush=True)
        sys.exit(2)
    print(f"[18B] Precheck PASSED (selected_O={precheck['selected_oblique_pose_name']}). Launching single headless Isaac Sim...", flush=True)

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
    from mobile_manipulator.config.launch_device import prepare_launch

    launch_request = prepare_launch(args)
    app_launcher = AppLauncher(args)
    sim_app = app_launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime
    from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
    from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec

    q_init_front = tuple(float(v) for v in precheck['selected_observation_sequence'][0]['q_rad'])
    cam_cfg = get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False)

    sc_c06 = ShelfScenarioSpec(
        scenario_id=C06_CASE_ID,
        category='batch1_shelf_mug_handle_side',
        scene_name=C06_SCENE_NAME,
        target_object=C06_TARGET_OBJECT,
        target_class=C06_TARGET_CLASS,
        active_objects=dict(C06_ACTIVE_OBJECTS),
        base_pose=C06_BASE_POSE_W,
        view_sequence=('SV_front_mid', str(precheck['selected_oblique_pose_name'])),
        description='exp18B 单幕无头纯观察多视角同步采集 C06_shelf_mug_handle_side（合法初态、零抓取、零换位）',
    )

    rt = None
    try:
        rt = SimulationRuntime(
            RuntimeOptions(
                device=args.device,
                gripper_type='parallel',
                scene=C06_SCENE_NAME,
                enable_camera=True,
                camera_cfg=cam_cfg,
                render=False,
                base_safety_mode='task',
                settle_steps=int(args.settle_steps),
                strict_demo_asserts=False,
                initial_arm_q=q_init_front,
            ),
            launch_request=launch_request,
        )
        # 首个受控物理步前保存真实回读！
        init_readback = read_initial_arm_state_readback(rt, label='after_runtime_init_before_first_step')

        def _do_c06_reset(runtime_obj) -> None:
            # 唯一场景复位，内部零步进（稳定步全部由 ObservationStepRecorder 连续逐步记录！）
            reset_shelf_scenario(runtime_obj, sc_c06, render=False, settle_steps=0)

        rep = run_c06_continuous_observation(
            rt,
            out_dir=out_dir,
            precheck_report=precheck,
            initial_build_readback=init_readback,
            c06_reset_fn=_do_c06_reset,
            settle_after_reset_steps=int(args.settle_steps),
            arm_speed_rad_s=args.arm_speed_rad_s,
            base_hold_mode=str(args.base_hold_mode),
        )
        print(
            f"[18B] Finished (hold={args.base_hold_mode}): status={rep['status']} | trusted_3={rep['all_three_frames_trusted']} "
            f"| steps={rep['continuous_step_recording']['total_experiment_physics_steps_recorded']} "
            f"| max_xy={rep['continuous_step_recording']['max_base_drift_xy_mm']}mm "
            f"| max_yaw={rep['continuous_step_recording']['max_base_drift_yaw_deg']}deg "
            f"| abort={rep['abort_reason']}",
            flush=True,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        err_p = out_dir / '18b/18b_fatal_error.json'
        err_p.parent.mkdir(parents=True, exist_ok=True)
        err_p.write_text(json.dumps({
            'fatal_error': f'{type(exc).__name__}: {exc}',
            'traceback': tb.splitlines()[-25:],
        }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[18B FATAL] {type(exc).__name__}: {exc}\n{tb}', flush=True)
        raise
    finally:
        if rt is not None:
            rt.close()
        sim_app.close()


if __name__ == '__main__':
    main()
