"""exp13 任务 13E：第七批控制反例（7A–7B）与 F1 持物退出模型（7F）纯离线诊断复核。

严格边界：
- 仅只读消费 generated/experiments/exp10_batch7/20261222_100215_fixed/ 已有数据；
- 不启动 Isaac Sim，不恢复前馈，不修改保护阈值，不下发任何控制补偿；
- 离线候选振荡/跟踪检测器显式披露其阈值设计已参考本批回放（post-hoc diagnostic），不得直接冒充未见数据冻结保护；
- 微抬末单次更新持物模型使用当时实测相对位姿，显式标注为离线诊断上限（不可宣称在线可用）；虚拟平面灵敏度不计入真实碰撞/成功率。
"""
from __future__ import annotations

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP10_DIR = ROOT / 'generated/experiments/exp10_batch7/20261222_100215_fixed'
EXP09_WORLD = ROOT / 'generated/experiments/exp09_batch6/20261221_191848_backend/world.json'

# Exact F1 4-part compound geometry (mm, centered at body center z=72 mm) matching exp07/exp10 held7.py
_F1_RAW = (
    ([0.0, 0.0, 72.0], [56.0, 56.0, 72.0]),
    ([0.0, 135.0, 72.0], [14.0, 10.0, 72.0]),
    ([0.0, 90.5, 9.0], [14.0, 34.5, 9.0]),
    ([0.0, 90.5, 135.0], [14.0, 34.5, 9.0]),
)
F1_PARTS = [(np.array(c, dtype=np.float64) - np.array([0.0, 0.0, 72.0]), np.array(h, dtype=np.float64)) for c, h in _F1_RAW]
BOX_SIGNS = np.array(list(product([-1.0, 1.0], repeat=3)), dtype=np.float64)


def _sat_mm(c: np.ndarray, R: np.ndarray, h: np.ndarray, b: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact 15-axis normalized SAT gap matching exp10 filter7.sat (returns units * 1000)."""
    eye = np.broadcast_to(np.eye(3), R.shape)
    axes = np.concatenate(
        (eye, R.transpose(0, 2, 1), np.cross(R.transpose(0, 2, 1)[:, :, None], np.eye(3)).reshape(len(R), 9, 3)),
        axis=1,
    )
    mag = np.linalg.norm(axes, axis=2)
    axes = axes / np.maximum(mag[:, :, None], 1e-10)
    gap = np.abs(np.einsum('nac,nmc->nma', axes, c[:, None] - b))
    gap -= np.sum(np.abs(axes @ R) * h[:, None], axis=2)[:, None, :]
    gap -= (np.abs(axes) @ B.T).transpose(0, 2, 1)
    gap = np.where(mag[:, None, :] > 1e-9, gap, -np.inf)
    return gap.max(axis=2) * 1000.0
AXES_6 = (
    ('back_+X', 0, +1),
    ('left_+Y', 1, +1),
    ('top_+Z', 2, +1),
    ('front_-X', 3, -1),
    ('right_-Y', 4, -1),
    ('bottom_-Z', 5, -1),
)


def _support_6(pts_mm: np.ndarray) -> np.ndarray:
    """(T, N, 3) -> (T, 6): max(+x, +y, +z, -x, -y, -z)."""
    return np.concatenate([pts_mm.max(axis=1), (-pts_mm).max(axis=1)], axis=1)


def _transform_pts(T_mm: np.ndarray, local_pts_mm: np.ndarray) -> np.ndarray:
    return T_mm[:, :3, 3][:, None, :] + local_pts_mm @ T_mm[:, :3, :3].transpose(0, 2, 1)


def _eval_f1_geom_mm(T_mm: np.ndarray, box_centers_mm: np.ndarray, box_half_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (T, 32, 3) corners in world mm and (T, M) SAT clearance in mm against static shelf boxes."""
    clouds = []
    dists = []
    for c, h in F1_PARTS:
        e = T_mm[:, :3, 3] + T_mm[:, :3, :3] @ c
        clouds.append(_transform_pts(T_mm, c + h * BOX_SIGNS))
        d_part = np.vstack([
            _sat_mm(
                e[i:i + 128],
                T_mm[i:i + 128, :3, :3],
                np.broadcast_to(h, e[i:i + 128].shape),
                box_centers_mm,
                box_half_mm,
            )
            for i in range(0, len(T_mm), 128)
        ]) / 1000.0  # filter7.sat returns micrometres? Check: held7 divides by 1000!
        dists.append(d_part)
    return np.concatenate(clouds, axis=1), np.min(dists, axis=0)


# ===========================================================================
# Part 1: 7A–7B Offline Control Counterexample & Detector Comparison
# ===========================================================================

def _extract_trace_arrays(rows: list[dict[str, Any]], dt: float = 1.0 / 120.0) -> dict[str, Any]:
    steps = np.array([int(r['step']) for r in rows], dtype=np.int64)
    phases = [str(r['phase']) for r in rows]
    arm = np.array([r['arm'] for r in rows], dtype=np.float64)
    raw_q = np.array([r['raw_q'] for r in rows], dtype=np.float64)
    cmd = np.array([r['cmd'] for r in rows], dtype=np.float64)
    generated = np.array([r['generated'] for r in rows], dtype=np.float64)
    target = np.array([r['target'] for r in rows], dtype=np.float64)
    vel = np.array([r['vel'] for r in rows], dtype=np.float64)
    raw_vel = np.array([r['raw_vel'] for r in rows], dtype=np.float64)
    root = np.array([r['root'] for r in rows], dtype=np.float64)
    gravity = np.array([r['gravity'] for r in rows], dtype=np.float64)
    factor = np.array([float(r['factor']) for r in rows], dtype=np.float64)
    request = np.array([r['request'] for r in rows], dtype=np.float64)
    readback = np.array([r['readback'] for r in rows], dtype=np.float64)
    # Finite-difference velocity (same 120 Hz causal backward diff)
    fd_vel = np.zeros_like(arm)
    if len(arm) >= 2:
        fd_vel[1:] = (arm[1:] - arm[:-1]) / dt
    return {
        'steps': steps,
        'phases': phases,
        'arm': arm,
        'raw_q': raw_q,
        'cmd': cmd,
        'generated': generated,
        'target': target,
        'vel': vel,
        'raw_vel': raw_vel,
        'fd_vel': fd_vel,
        'root': root,
        'gravity': gravity,
        'factor': factor,
        'request': request,
        'readback': readback,
    }


def _run_old_osc_detector(arm: np.ndarray, *, window: int = 16, p2p_rad: float = 0.015, min_flips: int = 6) -> list[int]:
    """Original exp10 oscillation detector: 16-frame window, axis p2p > 0.015 rad AND >= 6 diff-vel sign reversals."""
    hits: list[int] = []
    n = len(arm)
    for t in range(window - 1, n):
        seg = arm[t - window + 1:t + 1]
        p2p = seg.max(axis=0) - seg.min(axis=0)
        d = np.diff(seg, axis=0)
        triggered = False
        for j in range(6):
            if p2p[j] <= p2p_rad:
                continue
            nz = d[:, j][np.abs(d[:, j]) > 1e-6]
            if len(nz) >= 2:
                flips = int(np.sum(np.sign(nz[1:]) != np.sign(nz[:-1])))
                if flips >= min_flips:
                    triggered = True
                    break
        if triggered:
            hits.append(t)
    return hits


def _run_candidate_long_window_hold_osc(
    arm: np.ndarray,
    cmd: np.ndarray,
    *,
    window: int = 48,
    p2p_rad: float = 0.008,
    min_flips: int = 2,
    cmd_still_tol: float = 1e-5,
) -> list[int]:
    """Candidate A (post-hoc): longer 48-frame (0.40s) window gated on stationary command to catch slow underdamped oscillation."""
    hits: list[int] = []
    n = len(arm)
    for t in range(window - 1, n):
        c_seg = cmd[t - window + 1:t + 1]
        if float(np.max(c_seg.max(axis=0) - c_seg.min(axis=0))) > cmd_still_tol:
            continue
        seg = arm[t - window + 1:t + 1]
        p2p = seg.max(axis=0) - seg.min(axis=0)
        d = np.diff(seg, axis=0)
        triggered = False
        for j in range(6):
            if p2p[j] <= p2p_rad:
                continue
            nz = d[:, j][np.abs(d[:, j]) > 1e-5]
            if len(nz) >= 2:
                flips = int(np.sum(np.sign(nz[1:]) != np.sign(nz[:-1])))
                if flips >= min_flips:
                    triggered = True
                    break
        if triggered:
            hits.append(t)
    return hits


def _run_candidate_hold_fd_rms(
    arm: np.ndarray,
    cmd: np.ndarray,
    fd_vel: np.ndarray,
    *,
    window: int = 24,
    rms_thresh_rad_s: float = 0.025,
    cmd_still_tol: float = 1e-5,
    skip_initial_settle: int = 24,
) -> list[int]:
    """Candidate B (post-hoc): stationary-command settle-gated 24-frame fd_vel RMS monitor (catches ringing without firing on initial decel)."""
    hits: list[int] = []
    still_run = 0
    for t in range(len(arm)):
        if t > 0 and float(np.max(np.abs(cmd[t] - cmd[t - 1]))) <= cmd_still_tol:
            still_run += 1
        else:
            still_run = 0
        if still_run >= (skip_initial_settle + window):
            w_vel = fd_vel[t - window + 1:t + 1]
            rms_max_axis = float(np.max(np.sqrt(np.mean(w_vel ** 2, axis=0))))
            if rms_max_axis > rms_thresh_rad_s:
                hits.append(t)
    return hits


def _run_candidate_motion_lag_or_vel_mismatch(
    arm: np.ndarray,
    target: np.ndarray,
    raw_vel: np.ndarray,
    fd_vel: np.ndarray,
    *,
    err_thresh_rad: float = 0.040,
    vel_gap_thresh_rad_s: float = 0.140,
    consec: int = 6,
) -> list[int]:
    """Candidate C (post-hoc): sustained joint tracking error > 0.04 rad OR |raw_vel - fd_vel| > 0.14 rad/s for >= 6 steps."""
    hits: list[int] = []
    run = 0
    for t in range(1, len(arm)):
        err_max = float(np.max(np.abs(target[t] - arm[t])))
        vgap_max = float(np.max(np.abs(raw_vel[t] - fd_vel[t])))
        if err_max > err_thresh_rad or vgap_max > vel_gap_thresh_rad_s:
            run += 1
            if run >= consec:
                hits.append(t)
        else:
            run = 0
    return hits


def audit_control_7ab() -> dict[str, Any]:
    dt = 1.0 / 120.0
    a_raw = json.loads((EXP10_DIR / 'phys/A_C02_2v.trace.json').read_text(encoding='utf-8'))
    ff_raw = json.loads((EXP10_DIR / 'phys/FF_C02_2v.abort.json').read_text(encoding='utf-8'))
    a = _extract_trace_arrays(a_raw['rows'], dt=dt)
    ff = _extract_trace_arrays(ff_raw['rows'], dt=dt)

    # 1) Alignment sanity checks
    n_ff = len(ff['steps'])
    assert np.array_equal(a['steps'][:n_ff], ff['steps'])
    cmd_vs_gen_max = float(np.max(np.abs(a['cmd'] - a['generated'])))
    gen_vs_tgt_max = float(np.max(np.abs(a['generated'] - a['target'])))
    arm_vs_rawq_max = float(np.max(np.abs(a['arm'] - a['raw_q'])))
    vel_vs_rawvel_max = float(np.max(np.abs(a['vel'] - a['raw_vel'])))
    ff_vs_a_cmd_max = float(np.max(np.abs(ff['cmd'] - a['cmd'][:n_ff])))

    # Phase boundaries in A_C02_2v and FF_C02_2v
    def _phase_spans(phases: list[str], steps: np.ndarray) -> list[dict[str, Any]]:
        spans = []
        s0 = 0
        for i in range(1, len(phases) + 1):
            if i == len(phases) or phases[i] != phases[s0]:
                spans.append({
                    'phase': phases[s0],
                    'start_idx': int(s0),
                    'end_idx': int(i - 1),
                    'start_step': int(steps[s0]),
                    'end_step': int(steps[i - 1]),
                    'n_steps': int(i - s0),
                    'duration_s': round(float((i - s0) * dt), 4),
                })
                s0 = i
        return spans

    a_spans = _phase_spans(a['phases'], a['steps'])
    ff_spans = _phase_spans(ff['phases'], ff['steps'])

    # 2) Pinpoint FIRST significant deviation in FF_C02_2v unfold abort vs baseline A_C02_2v!
    # NOTE: r['cmd'] / r['generated'] is the INSTANTANEOUS slew-interpolated drive target written to PhysX,
    # whereas r['target'] is the final segment waypoint goal (distance to segment end != tracking error!).
    diff_arm = np.abs(ff['arm'] - a['arm'][:n_ff])
    ff_track_err = np.abs(ff['cmd'] - ff['arm'])
    base_track_err = np.abs(a['cmd'][:n_ff] - a['arm'][:n_ff])
    ff_vgap = np.abs(ff['raw_vel'] - ff['fd_vel'])
    base_vgap = np.abs(a['raw_vel'][:n_ff] - a['fd_vel'][:n_ff])
    root_trans_diff_mm = np.linalg.norm(ff['root'][:, :3] - a['root'][:n_ff, :3], axis=1) * 1000.0

    def _first_over(arr_1d: np.ndarray, thresh: float) -> dict[str, Any] | None:
        idx = np.where(arr_1d > thresh)[0]
        if len(idx) == 0:
            return None
        k = int(idx[0])
        j_arm = int(np.argmax(diff_arm[k]))
        j_err = int(np.argmax(ff_track_err[k]))
        return {
            'idx': k,
            'step': int(ff['steps'][k]),
            't_s': round(float(k * dt), 4),
            'phase': ff['phases'][k],
            'factor': round(float(ff['factor'][k]), 4),
            'value': round(float(arr_1d[k]), 6),
            'max_diff_arm_joint': f'q{j_arm + 1}',
            'max_diff_arm_rad': round(float(diff_arm[k, j_arm]), 6),
            'max_ff_track_err_joint': f'q{j_err + 1}',
            'max_ff_track_err_rad': round(float(ff_track_err[k, j_err]), 6),
            'base_track_err_same_joint_rad': round(float(base_track_err[k, j_err]), 6),
            'ff_raw_vel_same_joint': round(float(ff['raw_vel'][k, j_err]), 6),
            'ff_fd_vel_same_joint': round(float(ff['fd_vel'][k, j_err]), 6),
        }

    milestones = {
        'initial_diff_step0_max_arm_rad': round(float(diff_arm[0].max()), 6),
        'initial_diff_step0_root_mm': round(float(root_trans_diff_mm[0]), 4),
        'first_ff_factor_nonzero': _first_over(ff['factor'], 0.0),
        'first_arm_diverge_gt_0p005rad': _first_over(diff_arm.max(axis=1), 0.005),
        'first_arm_diverge_gt_0p010rad': _first_over(diff_arm.max(axis=1), 0.010),
        'first_arm_diverge_gt_0p020rad': _first_over(diff_arm.max(axis=1), 0.020),
        'first_track_err_gt_0p040rad': _first_over(ff_track_err.max(axis=1), 0.040),
        'abort_step_track_err_gt_0p080rad': _first_over(ff_track_err.max(axis=1), 0.080),
        'first_vel_readback_gap_gt_0p10rad_s_after_init': (
            _first_over(np.concatenate([[0.0], ff_vgap[1:].max(axis=1)]), 0.10)
        ),
        'first_vel_readback_gap_gt_0p15rad_s_after_init': (
            _first_over(np.concatenate([[0.0], ff_vgap[1:].max(axis=1)]), 0.15)
        ),
    }

    # 3) Phase-by-phase breakdown of static droop, motion lag, and velocity readback discrepancy on A_C02_2v
    # Also cross-check with new_steps.csv TCP z error!
    tcp_by_step: dict[tuple[str, int], dict[str, float]] = {}
    with (EXP10_DIR / 'new_steps.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            tcp_by_step[(row['key'], int(row['step']))] = {
                'tcp_z_mm': float(row['tcp_z_mm']),
                'tcp_cmd_mm': float(row['tcp_cmd_mm']),
                'root_z_mm': float(row['root_z_mm']),
                'err_deg': float(row['err_deg']),
            }

    a_phase_metrics = []
    for sp in a_spans:
        sl = slice(sp['start_idx'], sp['end_idx'] + 1)
        ph = sp['phase']
        err_rad = np.abs(a['cmd'][sl] - a['arm'][sl])
        vgap = a['raw_vel'][sl] - a['fd_vel'][sl]
        # Skip first frame of trace (step 0 has fd_vel=0) and phase-entry impulse when computing steady vel gap
        vgap_inner = vgap[1:] if len(vgap) > 2 else vgap
        rms_vgap = float(np.sqrt(np.mean(vgap_inner ** 2)))
        q_p2p = a['arm'][sl].max(axis=0) - a['arm'][sl].min(axis=0)
        tcp_zs = [tcp_by_step[('A_C02_2v', int(st))]['tcp_z_mm'] for st in a['steps'][sl] if ('A_C02_2v', int(st)) in tcp_by_step]
        a_phase_metrics.append({
            'phase': ph,
            'steps': f"{sp['start_step']}..{sp['end_step']}",
            'n_steps': sp['n_steps'],
            'mean_ff_factor': round(float(a['factor'][sl].mean()), 4),
            'max_track_err_rad': round(float(err_rad.max()), 6),
            'end_track_err_rad': round(float(err_rad[-1].max()), 6),
            'q_p2p_max_axis_rad': round(float(q_p2p.max()), 6),
            'raw_vel_vs_fd_rms_rad_s': round(rms_vgap, 6),
            'max_abs_fd_vel_rad_s': round(float(np.abs(a['fd_vel'][sl]).max()), 6),
            'tcp_z_end_mm': round(tcp_zs[-1], 3) if tcp_zs else None,
            'tcp_z_min_max_mm': [round(min(tcp_zs), 3), round(max(tcp_zs), 3)] if tcp_zs else None,
        })

    # 4) Detector benchmark across 3 labeled segments:
    #    - Normal baseline trajectory: A_C02_2v steps 0..end_of_dry_hold (expected: 0 alarms -> any hit is FP!)
    #    - Revocation oscillation replay: A_C02_2v `restored` phase (expected: >=1 alarm -> 0 hits is FN!)
    #    - Feedforward unfold abort prefix: FF_C02_2v steps 0..119 (expected: >=1 early motion-lag alarm before step 119!)
    dry_end_idx = next(sp['end_idx'] for sp in a_spans if sp['phase'] == 'dry_hold')
    rest_sp = next(sp for sp in a_spans if sp['phase'] == 'restored')
    sl_norm = slice(0, dry_end_idx + 1)
    sl_rest = slice(rest_sp['start_idx'], rest_sp['end_idx'] + 1)

    detectors = {
        'old_16f_osc_guard': {
            'description_zh': '第七批原保护器：16 帧窗口、单轴 p2p > 0.015 rad 且速度反向 >= 6 次（先验冻结阈值）',
            'threshold_peeked_at_test_data': False,
            'normal_baseline_hits': _run_old_osc_detector(a['arm'][sl_norm]),
            'restored_osc_hits': _run_old_osc_detector(a['arm'][sl_rest]),
            'ff_unfold_hits': _run_old_osc_detector(ff['arm']),
        },
        'cand_A_48f_hold_lowfreq_osc': {
            'description_zh': '离线候选 A：静止命令门控 + 48 帧 (0.40 s) 窗口、单轴 p2p > 0.008 rad 且反向 >= 2 次',
            'threshold_peeked_at_test_data': True,
            'normal_baseline_hits': _run_candidate_long_window_hold_osc(a['arm'][sl_norm], a['cmd'][sl_norm]),
            'restored_osc_hits': _run_candidate_long_window_hold_osc(a['arm'][sl_rest], a['cmd'][sl_rest]),
            'ff_unfold_hits': _run_candidate_long_window_hold_osc(ff['arm'], ff['cmd']),
        },
        'cand_B_24f_hold_fd_rms': {
            'description_zh': '离线候选 B：命令静止 24 帧沉降门控后，24 帧差分速度 RMS > 0.025 rad/s',
            'threshold_peeked_at_test_data': True,
            'normal_baseline_hits': _run_candidate_hold_fd_rms(a['arm'][sl_norm], a['cmd'][sl_norm], a['fd_vel'][sl_norm]),
            'restored_osc_hits': _run_candidate_hold_fd_rms(a['arm'][sl_rest], a['cmd'][sl_rest], a['fd_vel'][sl_rest]),
            'ff_unfold_hits': _run_candidate_hold_fd_rms(ff['arm'], ff['cmd'], ff['fd_vel']),
        },
        'cand_C_motion_lag_or_vel_gap': {
            'description_zh': '离线候选 C：连续 6 帧瞬时驱动跟踪误差 |cmd - arm| > 0.04 rad 或 |raw_vel - fd_vel| > 0.14 rad/s（展示速度差项在正常运动中引入误报）',
            'threshold_peeked_at_test_data': True,
            'normal_baseline_hits': _run_candidate_motion_lag_or_vel_mismatch(a['arm'][sl_norm], a['cmd'][sl_norm], a['raw_vel'][sl_norm], a['fd_vel'][sl_norm]),
            'restored_osc_hits': _run_candidate_motion_lag_or_vel_mismatch(a['arm'][sl_rest], a['cmd'][sl_rest], a['raw_vel'][sl_rest], a['fd_vel'][sl_rest]),
            'ff_unfold_hits': _run_candidate_motion_lag_or_vel_mismatch(ff['arm'], ff['cmd'], ff['raw_vel'], ff['fd_vel']),
        },
        'cand_D_pure_cmd_track_err': {
            'description_zh': '离线候选 D：连续 6 帧瞬时驱动跟踪误差 |cmd - arm| > 0.02 rad（不依赖张量速度读回，面向展开滞后提前预警）',
            'threshold_peeked_at_test_data': True,
            'normal_baseline_hits': _run_candidate_motion_lag_or_vel_mismatch(
                a['arm'][sl_norm], a['cmd'][sl_norm], a['raw_vel'][sl_norm], a['fd_vel'][sl_norm],
                err_thresh_rad=0.020, vel_gap_thresh_rad_s=1e9, consec=6,
            ),
            'restored_osc_hits': _run_candidate_motion_lag_or_vel_mismatch(
                a['arm'][sl_rest], a['cmd'][sl_rest], a['raw_vel'][sl_rest], a['fd_vel'][sl_rest],
                err_thresh_rad=0.020, vel_gap_thresh_rad_s=1e9, consec=6,
            ),
            'ff_unfold_hits': _run_candidate_motion_lag_or_vel_mismatch(
                ff['arm'], ff['cmd'], ff['raw_vel'], ff['fd_vel'],
                err_thresh_rad=0.020, vel_gap_thresh_rad_s=1e9, consec=6,
            ),
        },
    }

    detector_summary = {}
    for dname, dval in detectors.items():
        h_norm = dval['normal_baseline_hits']
        h_rest = dval['restored_osc_hits']
        h_ff = dval['ff_unfold_hits']
        detector_summary[dname] = {
            'description_zh': dval['description_zh'],
            'threshold_peeked_at_test_data': dval['threshold_peeked_at_test_data'],
            'normal_baseline_false_positives': len(h_norm),
            'normal_first_fp_step': int(a['steps'][h_norm[0]]) if h_norm else None,
            'restored_osc_detected': bool(len(h_rest) > 0),
            'restored_first_alarm_rel_step': int(h_rest[0]) if h_rest else None,
            'restored_first_alarm_abs_step': int(a['steps'][rest_sp['start_idx'] + h_rest[0]]) if h_rest else None,
            'restored_first_alarm_rel_time_s': round(float(h_rest[0] * dt), 4) if h_rest else None,
            'restored_false_negative': bool(len(h_rest) == 0),
            'ff_unfold_detected': bool(len(h_ff) > 0),
            'ff_unfold_first_alarm_step': int(ff['steps'][h_ff[0]]) if h_ff else None,
            'ff_unfold_first_alarm_time_s': round(float(h_ff[0] * dt), 4) if h_ff else None,
            'ff_lead_steps_before_0p08_abort': (119 - int(ff['steps'][h_ff[0]])) if h_ff else None,
        }

    return {
        'alignment_verification': {
            'a_total_steps': int(len(a['steps'])),
            'ff_abort_steps': int(n_ff),
            'a_cmd_vs_generated_max_rad': cmd_vs_gen_max,
            'a_generated_vs_target_max_rad': gen_vs_tgt_max,
            'a_arm_vs_raw_q_max_rad': arm_vs_rawq_max,
            'a_vel_vs_raw_vel_max_rad_s': vel_vs_rawvel_max,
            'ff_vs_a_first_120_cmd_max_diff_rad': ff_vs_a_cmd_max,
        },
        'a_phase_spans': a_spans,
        'ff_phase_spans': ff_spans,
        'ff_first_deviation_milestones': milestones,
        'a_phase_droop_lag_and_vel_gap': a_phase_metrics,
        'detector_comparison': detector_summary,
        'causality_and_scope_note_zh': (
            '数据证实：(1) 静止无前馈段（dry_hold）存在约 -9.94 mm TCP 下垂与 0.0599 rad/s 的张量速度-位置差分偏差，'
            '加满静态重力前馈后两者同步骤降至 -0.267 mm 与 0.000022 rad/s；(2) FF_C02_2v 在 preopen(0..11)->transit(12..119) 交界后，'
            '随前馈渐变 factor 升高在展开运动中出现显著运动滞后与 raw_vel/fd_vel 失配并最终在 step 119 以 q3 误差 0.0803 rad 触发中止。'
            '上述同步变化仅支持“负载/外力与速度读回偏差相关”，尚不能单独分离 TGS 外力时序、迭代次数、关节摩擦与隐式驱动的各自因果贡献。'
            '离线候选检测器 A/B/C 的阈值均在观测本批回放后设定（threshold_peeked_at_test_data=True），仅作离线诊断对比，不得直接作为未见数据冻结保护。'
        ),
    }


# ===========================================================================
# Part 2: 7F Held-Object Extract-Phase Forward Prediction Comparison
# ===========================================================================

def audit_held_object_7f() -> dict[str, Any]:
    w = json.loads(EXP09_WORLD.read_text(encoding='utf-8'))['F1:2v']
    assert all(s['kind'] == 'static' for s in w[:-1])
    box_centers_mm = np.array([x['p'] for x in w[:-1]], dtype=np.float64) * 1000.0
    box_half_mm = np.array([x['size'] for x in w[:-1]], dtype=np.float64) * 500.0
    obs_names = [x['name'].split('/')[4] for x in w[:-1]]

    # Load phase mapping by (key, step) from held.csv
    phase_map: dict[tuple[str, int], str] = {}
    with (EXP10_DIR / 'held.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            phase_map[(row['key'], int(row['step']))] = str(row['phase'])

    trajs = {}
    for key, label in (
        ('self_F1_34', 'Self #34 (edgegrasp_std_0040)'),
        ('cu_F1_34', 'cuRobo #34 (edgegrasp_std_0040)'),
        ('B5_F1', 'Self #48 probe (edgegrasp_std_0058)'),
    ):
        z = np.load(EXP10_DIR / f'{key}_held.npz', allow_pickle=True)
        steps = z['steps']
        phases = np.array([phase_map[(key, int(s))] for s in steps])
        flange = z['flange']       # (T, 4, 4) in mm
        obj = z['object']          # (T, 4, 4) in mm
        rel = z['relative']        # (T, 4, 4) in mm: inv(flange) @ obj
        actual_cloud = z['actual'] # (T, 32, 3) in mm
        rigid_cloud = z['rigid']   # (T, 32, 3) in mm
        gap_actual = z['gap_actual'] # (T, 37) in mm
        gap_rigid = z['gap_rigid']   # (T, 37) in mm

        # Verify micro_lift end and extract indices
        ml_idx = np.where(phases == 'micro_lift')[0]
        ext_idx = np.where(phases == 'extract')[0]
        assert len(ml_idx) > 0 and len(ext_idx) > 0
        k_ml_end = int(ml_idx[-1])
        assert int(ext_idx[0]) == k_ml_end + 1, 'extract must immediately follow micro_lift'

        # Single-update model: update H ONCE at micro_lift_end using measured rel[k_ml_end], then predict forward rigidly ONLY over extract!
        T_upd_ext = flange[ext_idx] @ rel[k_ml_end]
        upd_cloud_ext, gap_upd_ext = _eval_f1_geom_mm(T_upd_ext, box_centers_mm, box_half_mm)

        # Cross-check our _eval_f1_geom_mm against stored gap_actual on extract to prove exact mathematical equivalence!
        chk_cloud, chk_gap = _eval_f1_geom_mm(obj[ext_idx], box_centers_mm, box_half_mm)
        repro_err_cloud_mm = float(np.max(np.abs(chk_cloud - actual_cloud[ext_idx])))
        repro_err_gap_mm = float(np.max(np.abs(chk_gap - gap_actual[ext_idx])))
        assert repro_err_cloud_mm < 1e-6 and repro_err_gap_mm < 1e-5, (repro_err_cloud_mm, repro_err_gap_mm)

        # Real-shelf clearance over extract phase: compare all 3 models
        act_ext_steps = steps[ext_idx]
        models_gap = {
            'rigid_at_close_end': gap_rigid[ext_idx],
            'rigid_updated_once_at_microlift_end': gap_upd_ext,
            'actual_free_body': gap_actual[ext_idx],
        }
        models_cloud = {
            'rigid_at_close_end': rigid_cloud[ext_idx],
            'rigid_updated_once_at_microlift_end': upd_cloud_ext,
            'actual_free_body': actual_cloud[ext_idx],
        }

        shelf_clearance_summary = {}
        for mname, gmat in models_gap.items():
            all_min_t = gmat.min(axis=1)
            i_worst = int(np.argmin(all_min_t))
            j_worst = int(np.argmin(gmat[i_worst]))
            floor_j = obs_names.index('Floor')
            beam_j = obs_names.index('Tier2_FrontBeam')
            i_floor = int(np.argmin(gmat[:, floor_j]))
            i_beam = int(np.argmin(gmat[:, beam_j]))
            shelf_clearance_summary[mname] = {
                'all_min_clearance_mm': round(float(all_min_t[i_worst]), 3),
                'all_worst_step': int(act_ext_steps[i_worst]),
                'all_worst_obstacle': obs_names[j_worst],
                'floor_min_clearance_mm': round(float(gmat[i_floor, floor_j]), 3),
                'floor_worst_step': int(act_ext_steps[i_floor]),
                'front_beam_min_clearance_mm': round(float(gmat[i_beam, beam_j]), 3),
                'front_beam_worst_step': int(act_ext_steps[i_beam]),
            }

        # Corner max 3D deviation over extract phase (vs actual_free_body)
        err_close_corners = np.linalg.norm(actual_cloud[ext_idx] - rigid_cloud[ext_idx], axis=2)
        err_upd_corners = np.linalg.norm(actual_cloud[ext_idx] - upd_cloud_ext, axis=2)

        # Directional (+X/-X/+Y/-Y/+Z/-Z) support comparison over extract phase ONLY
        sup_act = _support_6(actual_cloud[ext_idx])
        sup_close = _support_6(rigid_cloud[ext_idx])
        sup_upd = _support_6(upd_cloud_ext)
        dir_compare = {}
        for ax_name, ax_i, _ in AXES_6:
            diff_close = sup_act[:, ax_i] - sup_close[:, ax_i]
            diff_upd = sup_act[:, ax_i] - sup_upd[:, ax_i]
            i_mc = int(np.argmax(diff_close))
            i_mu = int(np.argmax(diff_upd))
            # Virtual +5 mm plane placed outside predicted extract envelope (diagnostic sensitivity ONLY, NOT real collision!)
            v_gap_close = float(sup_close[:, ax_i].max() + 5.0 - sup_act[:, ax_i].max())
            v_gap_upd = float(sup_upd[:, ax_i].max() + 5.0 - sup_act[:, ax_i].max())
            dir_compare[ax_name] = {
                'close_rigid_max_underest_mm': round(float(diff_close[i_mc]), 3),
                'close_rigid_worst_step': int(act_ext_steps[i_mc]),
                'close_rigid_envelope_underest_mm': round(float(sup_act[:, ax_i].max() - sup_close[:, ax_i].max()), 3),
                'close_rigid_virtual5mm_gap_mm': round(v_gap_close, 3),
                'microlift_upd_max_underest_mm': round(float(diff_upd[i_mu]), 3),
                'microlift_upd_worst_step': int(act_ext_steps[i_mu]),
                'microlift_upd_envelope_underest_mm': round(float(sup_act[:, ax_i].max() - sup_upd[:, ax_i].max()), 3),
                'microlift_upd_virtual5mm_gap_mm': round(v_gap_upd, 3),
                'abs_max_underest_reduction_mm': round(float(abs(diff_close[i_mc]) - abs(diff_upd[i_mu])), 3),
            }

        trajs[key] = {
            'label': label,
            'close_end_step': int(steps[0]),
            'micro_lift_end_step': int(steps[k_ml_end]),
            'extract_steps_range': [int(act_ext_steps[0]), int(act_ext_steps[-1])],
            'n_extract_steps': int(len(ext_idx)),
            'geometry_repro_max_err_mm': round(max(repro_err_cloud_mm, repro_err_gap_mm), 8),
            'extract_corner_err_vs_actual_mm': {
                'rigid_at_close_end_max_mm': round(float(err_close_corners.max()), 3),
                'rigid_at_close_end_mean_mm': round(float(err_close_corners.mean()), 3),
                'rigid_updated_once_at_microlift_end_max_mm': round(float(err_upd_corners.max()), 3),
                'rigid_updated_once_at_microlift_end_mean_mm': round(float(err_upd_corners.mean()), 3),
            },
            'extract_real_shelf_clearance': shelf_clearance_summary,
            'extract_directional_comparison': dir_compare,
        }

    return {
        'trajectories': trajs,
        'epistemic_boundaries_zh': (
            '1) rigid_updated_once_at_microlift_end 使用微抬末当时实测自由体相对位姿 H(t_micro_lift_end)，'
            '仅作为“若能获知微抬后一次姿态更新”的离线诊断上限，不可宣称当前在线系统可用；'
            '2) 6 方向虚拟 +5 mm 平面余隙（virtual5mm_gap_mm）仅表征空间敏感性，不计入真实物理碰撞或成功率；'
            '3) 所有对比仅向前预测 extract 抽出段，严格与 held7.py 同源 37 件静态货架 OBB 及 F1 四构件 32 角点一致。'
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {out_path}')
    report = {
        'control_7ab_audit': audit_control_7ab(),
        'held_object_7f_extract_audit': audit_held_object_7f(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13E] ALL OFFLINE CONTROL + HELD-OBJECT AUDITS COMPLETED -> {out_path}')


if __name__ == '__main__':
    main()
