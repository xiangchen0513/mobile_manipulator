#!/usr/bin/env python3
"""exp18C 统一主入口：18B 同步帧离线单视 [F1] vs 双视 [O, F1] 完整隔离环境管线、固定轨迹同点迁移统计与可视化。

设计要点（严格遵循 exp18 第二轮任务书 B.1–B.3 与 C）：
1. 统一运行根目录 `--out-dir <RUN_ROOT>`：消费 `18b/18b_sync_observation_report.json` 与 `18b/frames/*.npz`
   相对路径 `npz_file`，全部 18C 产物写入 `18c/`，对比图写入 `viz/`；
2. 串行按隔离 conda 环境调用 `worker_18c_stages.py`：
   `check_envs` -> `seg (env_vision_seg)` -> `prepare (base CPU)` -> `map_b2 (env_nvblox)`
   -> `edgegrasp (env_edgegrasp)` -> `plan (env_curobo)` -> `verify (base CPU)` -> `viz (base CPU)`；
   默认 `--runner-mode conda_gpu` 严格检查解释器与离线权重，缺解释器、缺权重或缺前置文件立即报错，
   严禁静默降级至 CPU 或把缺文件当作正常跳过；
3. 首轮超时诊断（`--stage diagnose_timeout`）与成功流程完全分离：只要存在可信 F1 帧即走正式 18C 流程，
   绝不输出首轮超时结论；仅 F1 可用则单跑 F1，O 漏检或跨视身份冲突绝不伪造双视，F1 不可用则停止规划；
4. 仅在 `--runner-mode mock_stub`（供 B.3 离线接口冒烟单测使用）下才替换昂贵的 GPU 模型推理与规划求解，
   其余路径解析、CLI 参数、同步回读、本体过滤、15H 绑定与跨视身份核验、同点迁移统计与绘图全部真实执行，
   并在全部输出显式标注 `mock_stub_interface_test_only=True`，绝不混入正式结果。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP15_DIR = ROOT / 'launch' / 'experiments' / 'exp15_rgbd_mapping'
if str(EXP15_DIR) not in sys.path:
    sys.path.insert(0, str(EXP15_DIR))
EXP18_DIR = Path(__file__).resolve().parent
if str(EXP18_DIR) not in sys.path:
    sys.path.insert(0, str(EXP18_DIR))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    build_planning_input_provenance,
    compute_target_points_sha256,
    compute_target_proxy_sha256,
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
    load_saved_trajectory_readonly,
    run_single_scene_offline_replay,
)
from mobile_manipulator.grasping.interface import build_online_held_proxy_from_points
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    load_esdf_grid_npz,
    save_esdf_grid_npz,
)
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
    get_cached_robot_geometry_and_camera_extrinsic,
)
from mobile_manipulator.perception.segmenters.base import (
    sha256_file,
    validate_and_bind_frame_perception,
    verify_multiview_target_identity,
)
from mobile_manipulator.perception.sync_capture import (
    LEFT_FINGER_JOINT_NAME,
    RIGHT_FINGER_JOINT_NAME,
    save_synchronized_frame_npz,
    validate_synchronized_frame_bundle,
    verify_multiframe_capture_sequence,
    verify_synchronized_frame_npz_roundtrip,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    OUTSIDE_GRID_POLICY_STATIC_DECLARED,
    PART_NAMES,
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    evaluate_spheres_against_esdf_volume,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
)
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import build_static_fixture_shapes
from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD
from precheck_18b_c06 import C06_CASE_ID, C06_SCENE_NAME, C06_TARGET_CLASS
from run_15e_prepare_and_candidates import check_q_comfort_limits

CONDA_ENV_ROOT = Path('/home/xiangchen/miniconda3/envs')
WORKER_SCRIPT = EXP18_DIR / 'worker_18c_stages.py'

C06_FLOOR_Z_M = 0.50
C06_SHELF_FRONT_EDGE_X = 0.80
C06_SHELF_CLEARANCE_M = 0.35
C06_RETRACT_MODE = 'shelf_horizontal'

SPHERE_STATES: tuple[str, ...] = (
    'confirmed_conflict',
    'map_inconsistent_or_swept',
    'unknown_in_bounds',
    'out_of_bounds',
    'known_free',
)

ALL_STAGES: tuple[str, ...] = (
    'check_envs',
    'seg',
    'prepare',
    'map_b2',
    'edgegrasp',
    'plan',
    'verify',
    'viz',
)


def _resolve_under(out_dir: Path, rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p.resolve() if p.is_absolute() else (out_dir / p).resolve()


def _rel_to(out_dir: Path, p: Path) -> str:
    pr = p.resolve()
    odr = out_dir.resolve()
    return str(pr.relative_to(odr)) if pr.is_relative_to(odr) else str(pr)


def _load_18b_report(out_dir: Path) -> dict[str, Any]:
    rep_p = out_dir / '18b/18b_sync_observation_report.json'
    if not rep_p.is_file():
        raise FileNotFoundError(f'Missing 18B observation report: {rep_p}')
    return json.loads(rep_p.read_text(encoding='utf-8'))


def _inspect_18b_frame_trust(out_dir: Path, rep_18b: Mapping[str, Any]) -> dict[str, Any]:
    """基于 18B 报告中相对路径 `npz_file` 与落盘回读独立核验 F0 / O / F1 单帧可信度（绝不轻信报告布尔值）。"""
    caps = rep_18b.get('captured_frames') or {}
    out: dict[str, Any] = {}
    for tag in ('F0', 'O', 'F1'):
        entry = caps.get(tag)
        if not isinstance(entry, Mapping) or not entry.get('npz_file'):
            out[tag] = {
                'present': False,
                'trusted': False,
                'npz_file': None,
                'reason': f'missing_18b_frame_{tag}',
            }
            continue
        npz_rel = str(entry['npz_file'])
        npz_abs = _resolve_under(out_dir, npz_rel)
        if not npz_abs.is_file():
            raise FileNotFoundError(f'18B report references missing NPZ file for {tag}: {npz_abs}')
        rt = verify_synchronized_frame_npz_roundtrip(npz_abs, require_synchronized=True)
        disk_meta = rt.get('verified_sync_meta') or {}
        rep_meta = entry.get('sync_meta') or {}
        extra_errs: list[str] = []
        if entry.get('npz_file_sha256') and rt.get('npz_file_sha256') != entry.get('npz_file_sha256'):
            extra_errs.append('report_vs_disk_npz_sha256_mismatch')
        if disk_meta and rep_meta.get('sync_record_sha256') != disk_meta.get('sync_record_sha256'):
            extra_errs.append('report_vs_disk_sync_record_sha256_mismatch')
        if disk_meta.get('capture_tag') is not None and str(disk_meta.get('capture_tag')) != tag:
            extra_errs.append(f"npz_capture_tag_mismatch(expected={tag},got={disk_meta.get('capture_tag')!r})")
        rep_run_id = rep_18b.get('capture_run_id')
        if rep_run_id is not None and disk_meta.get('capture_run_id') != rep_run_id:
            extra_errs.append(
                f"capture_run_id_mismatch(report={rep_run_id!r},npz={disk_meta.get('capture_run_id')!r})"
            )
        trusted = bool(
            rt['roundtrip_verified']
            and rt['sync_verified']
            and rt['eligible_as_trusted_planning_start']
            and (rt.get('derived_gripper_capture_state') or {}).get('source') == 'measured'
            and len(extra_errs) == 0
        )
        out[tag] = {
            'present': True,
            'trusted': trusted,
            'pose_name': str(entry.get('pose_name', '')),
            'npz_file': npz_rel,
            'npz_abs': str(npz_abs),
            'npz_file_sha256': rt.get('npz_file_sha256'),
            'frame_id': f"exp18b_c06__{tag}__{entry.get('pose_name', '')}",
            'sample_step': disk_meta.get('sample_step'),
            'read_step': disk_meta.get('read_step'),
            'frame_key': disk_meta.get('frame_key'),
            'capture_run_id': disk_meta.get('capture_run_id'),
            'capture_tag': disk_meta.get('capture_tag'),
            'roundtrip_verified': bool(rt['roundtrip_verified']),
            'sync_verified': bool(rt['sync_verified']),
            'eligible_as_trusted_planning_start': bool(rt['eligible_as_trusted_planning_start']),
            'gripper_source': (rt.get('derived_gripper_capture_state') or {}).get('source'),
            'gripper_opening_m': (rt.get('derived_gripper_capture_state') or {}).get('opening_m'),
            'errors': list(rt['roundtrip_errors']) + list(rt['recomputed_errors']) + extra_errs,
        }
    return out


def audit_18b_capture_for_18c(
    out_dir: Path,
    rep_18b: Mapping[str, Any] | None = None,
    *,
    max_base_drift_xy_mm: float = 20.0,
    max_base_drift_yaw_deg: float = 3.0,
) -> dict[str, Any]:
    """18C 推理前全量强制审计：交叉核对采集报告、落盘 NPZ、序列身份与逐步 JSONL 日志。

    拒绝：重复文件/哈希/帧键、互换标签、跨幕混入、共同采集 ID 不符、JSONL 步号/阶段/位姿/开度不符、
    中止幕伪装成功、以及把 F0 改名或用旧帧填补 F1。
    保留：非中止幕下有证据的单视 F1 分支（并将 O 采集失效与 O 漏检分列）。
    """
    rep = _load_18b_report(out_dir) if rep_18b is None else rep_18b
    caps = rep.get('captured_frames') or {}
    expected_run_id = rep.get('capture_run_id')
    frame_trust = _inspect_18b_frame_trust(out_dir, rep)

    episode_errors: list[str] = []
    sequence_errors: list[str] = []
    jsonl_errors: list[str] = []
    per_tag_log_checks: dict[str, Any] = {}

    # 1) 重算连续逐步 JSONL 完整性（不轻信报告布尔值 aborted / status）
    jsonl_p = out_dir / '18b/continuous_c06_observation_steps.jsonl'
    rows_by_step: dict[int, dict[str, Any]] = {}
    jsonl_aborted = False
    if not jsonl_p.is_file():
        jsonl_errors.append(f'missing_continuous_steps_jsonl({jsonl_p})')
        jsonl_aborted = True
    else:
        raw_lines = [ln for ln in jsonl_p.read_text(encoding='utf-8').splitlines() if ln.strip()]
        if not raw_lines:
            jsonl_errors.append('empty_continuous_steps_jsonl')
            jsonl_aborted = True
        prev_step: int | None = None
        for idx_l, ln in enumerate(raw_lines, start=1):
            try:
                row = json.loads(ln)
            except Exception as exc:
                jsonl_errors.append(f'corrupted_jsonl_line_{idx_l}({exc})')
                jsonl_aborted = True
                continue
            step = row.get('sim_step')
            if not isinstance(step, int) or step <= 0:
                jsonl_errors.append(f'invalid_sim_step_at_line_{idx_l}({step!r})')
                jsonl_aborted = True
                continue
            if prev_step is not None and step != prev_step + 1:
                jsonl_errors.append(f'non_contiguous_jsonl_step(prev={prev_step},cur={step})')
                jsonl_aborted = True
            prev_step = step
            rows_by_step[step] = row
            if expected_run_id is not None and row.get('capture_run_id') != expected_run_id:
                jsonl_errors.append(
                    f"jsonl_capture_run_id_mismatch_at_step_{step}(expected={expected_run_id!r},got={row.get('capture_run_id')!r})"
                )
            if bool(row.get('abort_triggered', False)):
                jsonl_errors.append(f'jsonl_abort_triggered_at_step_{step}')
                jsonl_aborted = True
            if str(row.get('contact_safety_state')) != 'NORMAL':
                jsonl_errors.append(f"jsonl_contact_safety_not_normal_at_step_{step}({row.get('contact_safety_state')})")
                jsonl_aborted = True
            if row.get('within_comfort_limits') is not True:
                jsonl_errors.append(f'jsonl_comfort_limit_violated_at_step_{step}')
                jsonl_aborted = True
            if 'robot_state_valid' in row and row.get('robot_state_valid') is not True:
                jsonl_errors.append(f'jsonl_robot_state_invalid_at_step_{step}')
                jsonl_aborted = True
            unexp_cats = [
                c for c in list(row.get('sustained_audit_categories') or []) + list(row.get('transient_audit_categories') or [])
                if str(c).startswith('unexpected_')
            ]
            if unexp_cats:
                jsonl_errors.append(f'jsonl_unexpected_contact_at_step_{step}({unexp_cats[:2]})')
                jsonl_aborted = True
            dxy = row.get('base_drift_xy_mm')
            dyaw = row.get('base_drift_yaw_deg')
            if dxy is not None and float(dxy) > float(max_base_drift_xy_mm) + 1e-6:
                jsonl_errors.append(f'jsonl_base_drift_xy_exceeded_at_step_{step}({dxy}mm)')
                jsonl_aborted = True
            if dyaw is not None and float(dyaw) > float(max_base_drift_yaw_deg) + 1e-6:
                jsonl_errors.append(f'jsonl_base_drift_yaw_exceeded_at_step_{step}({dyaw}deg)')
                jsonl_aborted = True
            if len(jsonl_errors) >= 20:
                break

    rep_aborted = bool(
        rep.get('aborted', False)
        or (rep.get('abort_reason') is not None and str(rep.get('abort_reason')).strip() != '')
        or len(rep.get('integrity_blockers') or []) > 0
        or (rep.get('unhandled_exception') is not None)
    )
    if rep_aborted:
        episode_errors.append(f"18b_report_aborted(reason={rep.get('abort_reason')},blockers={rep.get('integrity_blockers')})")
    if jsonl_aborted:
        episode_errors.append(f'continuous_log_aborted_or_invalid({jsonl_errors[:3]})')
    rec_sum = rep.get('continuous_step_recording') or {}
    if rec_sum.get('abort_reason') is not None or rec_sum.get('abort_step') is not None:
        episode_errors.append(f"step_recording_abort_present(step={rec_sum.get('abort_step')},reason={rec_sum.get('abort_reason')})")
    if rows_by_step and rec_sum.get('total_experiment_physics_steps_recorded') is not None:
        if int(rec_sum['total_experiment_physics_steps_recorded']) != len(rows_by_step):
            episode_errors.append(
                f"jsonl_step_count_mismatch(report={rec_sum['total_experiment_physics_steps_recorded']},jsonl={len(rows_by_step)})"
            )
    episode_aborted = len(episode_errors) > 0

    # 2) 对所有已出现的标签按 F0 -> O -> F1 顺序执行多帧序列与文件/帧键唯一性硬核验
    present_tags = [t for t in ('F0', 'O', 'F1') if isinstance(caps.get(t), Mapping) and caps[t].get('npz_file')]
    seq_check: dict[str, Any] = {
        'sequence_verified': False,
        'expected_tags': present_tags,
        'errors': ['no_captured_frames_present'],
        'per_tag': {},
    }
    if present_tags:
        seq_check = verify_multiframe_capture_sequence(
            caps,
            expected_tags=tuple(present_tags),
            out_dir=out_dir,
            allow_reset_transition=False,
            expected_capture_run_id=expected_run_id,
        )
        sequence_errors.extend(list(seq_check['errors']))

    # 3) 逐已采帧核对：磁盘 NPZ 真实元数据 vs 逐步 JSONL 的步号、阶段、位姿、开度与共同采集 ID
    for tag in present_tags:
        ft = frame_trust[tag]
        entry = caps[tag]
        pname = str(entry.get('pose_name', ''))
        tag_errs: list[str] = list(ft.get('errors') or [])

        if tag in ('F0', 'F1') and pname != 'SV_front_mid':
            tag_errs.append(f'unexpected_pose_name_for_{tag}({pname!r},expected=SV_front_mid)')
        if tag == 'O' and pname == 'SV_front_mid':
            tag_errs.append(f'oblique_tag_O_has_front_pose({pname!r})')

        npz_abs = _resolve_under(out_dir, ft['npz_file'])
        rt_full = verify_synchronized_frame_npz_roundtrip(npz_abs, require_synchronized=True)
        disk_meta = rt_full.get('verified_sync_meta') or {}
        sstep = disk_meta.get('sample_step')
        rstep = disk_meta.get('read_step')
        if sstep is None or rstep is None or int(sstep) != int(rstep):
            tag_errs.append(f'invalid_or_mismatched_sample_read_step(sample={sstep},read={rstep})')
        elif int(sstep) not in rows_by_step:
            tag_errs.append(f'sample_step_missing_in_jsonl(step={sstep})')
        else:
            lrow = rows_by_step[int(sstep)]
            exp_sub = f'capture_{tag}_{pname}'
            if str(lrow.get('substage', '')) != exp_sub:
                tag_errs.append(f"jsonl_substage_mismatch(expected={exp_sub!r},got={lrow.get('substage')!r})")
            if expected_run_id is not None and lrow.get('capture_run_id') != expected_run_id:
                tag_errs.append('jsonl_row_capture_run_id_mismatch')
            if disk_meta.get('robot_q_at_capture_rad') is not None and lrow.get('arm_q_rad') is not None:
                dq = float(np.max(np.abs(
                    np.asarray(lrow['arm_q_rad'], dtype=np.float64)
                    - np.asarray(disk_meta['robot_q_at_capture_rad'], dtype=np.float64)
                )))
                if dq > 1e-4:
                    tag_errs.append(f'jsonl_vs_npz_arm_q_mismatch(max_rad={dq:.6f})')
            if disk_meta.get('actual_base_pose_w') is not None and lrow.get('base_pose_w') is not None:
                bp_l = np.asarray(lrow['base_pose_w'], dtype=np.float64)
                bp_n = np.asarray(disk_meta['actual_base_pose_w'], dtype=np.float64)
                dxy_b = float(math.hypot(bp_l[0] - bp_n[0], bp_l[1] - bp_n[1]))
                dyaw_b = float(abs(math.atan2(math.sin(bp_l[2] - bp_n[2]), math.cos(bp_l[2] - bp_n[2]))))
                if dxy_b > 1e-4 or dyaw_b > 1e-4:
                    tag_errs.append(f'jsonl_vs_npz_base_pose_mismatch(dxy_m={dxy_b:.6f},dyaw_rad={dyaw_b:.6f})')
            if disk_meta.get('gripper_opening_m') is not None and lrow.get('gripper_opening_m') is not None:
                dg = abs(float(lrow['gripper_opening_m']) - float(disk_meta['gripper_opening_m']))
                if dg > 1e-4:
                    tag_errs.append(f'jsonl_vs_npz_gripper_opening_mismatch(diff_m={dg:.6f})')
            if str(lrow.get('contact_safety_state')) != 'NORMAL' or lrow.get('within_comfort_limits') is not True:
                tag_errs.append('jsonl_capture_step_safety_or_limit_invalid')

        per_tag_log_checks[tag] = {
            'verified': len(tag_errs) == 0,
            'sample_step': sstep,
            'read_step': rstep,
            'errors': tag_errs,
        }
        if tag_errs:
            frame_trust[tag]['trusted'] = False
            frame_trust[tag]['errors'] = list(dict.fromkeys(list(frame_trust[tag].get('errors') or []) + tag_errs))
            sequence_errors.extend([f'{tag}:{e}' for e in tag_errs])

    sequence_identity_ok = (len(sequence_errors) == 0)
    if not sequence_identity_ok:
        for tag in present_tags:
            frame_trust[tag]['trusted'] = False

    f1_present = bool(frame_trust['F1'].get('present'))
    f1_trusted = bool(frame_trust['F1'].get('trusted')) and sequence_identity_ok and (not episode_aborted)
    o_present = bool(frame_trust['O'].get('present'))
    o_trusted = bool(frame_trust['O'].get('trusted')) and sequence_identity_ok and (not episode_aborted)

    if episode_aborted:
        formal_18c_allowed = False
        block_status = 'blocked_aborted_episode_isolated_diag_only'
        block_reason = '; '.join(episode_errors[:3])
    elif not sequence_identity_ok:
        formal_18c_allowed = False
        block_status = 'blocked_frame_identity_or_sequence_invalid'
        block_reason = '; '.join(sequence_errors[:4])
    elif not f1_present or not f1_trusted:
        formal_18c_allowed = False
        block_status = 'blocked_no_trusted_f1_frame'
        block_reason = str(frame_trust['F1'].get('reason') or frame_trust['F1'].get('errors') or 'missing_trusted_F1')
    else:
        formal_18c_allowed = True
        block_status = 'eligible_full_O_F1' if o_trusted else 'eligible_single_view_F1_only_o_capture_missing'
        block_reason = None

    o_capture_status = (
        'o_captured_trusted'
        if o_trusted
        else ('o_capture_missing' if not o_present else 'o_capture_untrusted_or_failed')
    )
    return {
        'formal_18c_allowed': bool(formal_18c_allowed),
        'status': block_status,
        'block_reason': block_reason,
        'episode_aborted': bool(episode_aborted),
        'episode_errors': episode_errors,
        'sequence_identity_ok': bool(sequence_identity_ok),
        'sequence_errors': list(dict.fromkeys(sequence_errors)),
        'jsonl_errors': jsonl_errors,
        'jsonl_total_steps': len(rows_by_step),
        'capture_run_id': expected_run_id,
        'present_tags': present_tags,
        'f1_trusted': bool(f1_trusted),
        'o_trusted': bool(o_trusted),
        'o_capture_status': o_capture_status,
        'sequence_check': seq_check,
        'per_tag_log_checks': per_tag_log_checks,
        'per_frame_trust': frame_trust,
    }


def check_isolated_gpu_envs() -> dict[str, Any]:
    """启动 18C 正式 GPU 阶段前显式检查全部 4 个隔离解释器与离线权重，缺项立即报错不静默降级。"""
    from mobile_manipulator.perception.segmenters.yoloe_segmenter import DEFAULT_YOLOE_WEIGHTS_PATH

    req_envs = ('env_vision_seg', 'env_nvblox', 'env_edgegrasp', 'env_curobo')
    env_checks: dict[str, Any] = {}
    missing: list[str] = []
    for ename in req_envs:
        py_bin = CONDA_ENV_ROOT / ename / 'bin' / 'python'
        ok = py_bin.is_file() and os.access(py_bin, os.X_OK)
        env_checks[ename] = {'python': str(py_bin), 'exists': bool(ok)}
        if not ok:
            missing.append(f'missing_conda_env:{ename}({py_bin})')

    yoloe_pt = Path(DEFAULT_YOLOE_WEIGHTS_PATH)
    clip_ts = yoloe_pt.parent / 'mobileclip2_b.ts'
    eg_ckpt = ROOT / 'third_party/edge_grasp_network/checkpoints/vn_edge_grasp_net/model_180.pt'
    weight_checks = {
        'yoloe_26s_seg_pt': {'path': str(yoloe_pt), 'exists': yoloe_pt.is_file()},
        'mobileclip2_b_ts': {'path': str(clip_ts), 'exists': clip_ts.is_file()},
        'edgegrasp_ckpt_180': {'path': str(eg_ckpt), 'exists': eg_ckpt.is_file()},
    }
    for k, v in weight_checks.items():
        if not v['exists']:
            # EdgeGrasp checkpoint may live under alternate path; check generator default only if missing
            if k == 'edgegrasp_ckpt_180':
                found = list((ROOT / 'third_party').rglob('*180*.pt')) + list((ROOT / 'assets').rglob('*180*.pt'))
                if found:
                    v['path'] = str(found[0])
                    v['exists'] = True
            if not v['exists']:
                missing.append(f"missing_offline_weight:{k}({v['path']})")

    if missing:
        raise RuntimeError('18C conda_gpu preflight failed (CPU fallback forbidden): ' + '; '.join(missing))
    return {'ok': True, 'envs': env_checks, 'weights': weight_checks}


def _run_worker_in_conda_env(
    env_name: str,
    stage: str,
    out_dir: Path,
    *,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    py_bin = CONDA_ENV_ROOT / env_name / 'bin' / 'python'
    if not (py_bin.is_file() and os.access(py_bin, os.X_OK)):
        raise FileNotFoundError(
            f'Missing isolated conda python for stage={stage}: {py_bin} (refusing to fall back to CPU python)'
        )
    cmd = [str(py_bin), '-B', str(WORKER_SCRIPT), '--stage', stage, '--out-dir', str(out_dir)]
    if extra_args:
        cmd.extend(extra_args)

    env = dict(os.environ)
    env['OPENBLAS_NUM_THREADS'] = '1'
    if env_name == 'env_nvblox':
        nv_lib = str(CONDA_ENV_ROOT / 'env_nvblox' / 'lib')
        env['LD_LIBRARY_PATH'] = f'{nv_lib}:{env.get("LD_LIBRARY_PATH", "")}' if env.get('LD_LIBRARY_PATH') else nv_lib
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONPATH'] = str(ROOT)
    elif env_name == 'env_curobo':
        env.pop('PYTHONNOUSERSITE', None)
        env['PYTHONPATH'] = f'{ROOT}:{ROOT / "third_party" / "curobo"}'
    else:
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONPATH'] = str(ROOT)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True, capture_output=False)
    dt = round(time.perf_counter() - t0, 3)
    if res.returncode != 0:
        raise RuntimeError(f'Worker stage={stage} in {env_name} failed with exit code {res.returncode}')
    return {
        'stage': stage,
        'env': env_name,
        'ok': True,
        'returncode': 0,
        'elapsed_s': dt,
        'cmd': cmd,
    }


# ---------------------------------------------------------------------------
# Mock-stub GPU substitutes (ONLY for B.3 offline interface smoke tests!)
# ---------------------------------------------------------------------------

def _mock_stub_stage_seg(out_dir: Path, *, mock_scenario: str) -> dict[str, Any]:
    """仅替换 YOLOE GPU 推理：真实读取 18B 落盘同步 NPZ，按场景写出与正式格式完全一致的预测产物。"""
    t0 = time.perf_counter()
    rep_18b = _load_18b_report(out_dir)
    caps = rep_18b.get('captured_frames') or {}
    seg_dir = out_dir / '18c/seg'
    seg_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}

    for tag in ('O', 'F1'):
        if tag not in caps or not caps[tag].get('npz_file'):
            records[tag] = {'skipped': True, 'reason': f'missing_18b_frame_{tag}'}
            continue
        npz_rel = str(caps[tag]['npz_file'])
        npz_p = _resolve_under(out_dir, npz_rel)
        pname = str(caps[tag]['pose_name'])
        fid = f'exp18b_c06__{tag}__{pname}'
        fr = load_replay_frame_readonly(npz_p, view_name=pname, frame_id=fid, require_synchronized_frame=True)
        if not (fr['sync_roundtrip_verified'] and fr['sync_verified'] and fr['eligible_as_trusted_planning_start']):
            records[tag] = {'skipped': True, 'reason': 'sync_roundtrip_or_trust_failed'}
            continue

        H, W = fr['depth_m'].shape
        tmask = np.zeros((H, W), dtype=bool)
        if tag == 'O' and mock_scenario == 'o_not_detected':
            found = False
            status = 'not_detected'
            conf = 0.0
            n_dedup = 0
        else:
            # 选中模拟杯体前景像素（深度 < 1.2 m）以与真实针孔投影对齐；若全背景则退回图像中心
            fg = fr['valid_depth'] & np.isfinite(fr['depth_m']) & (fr['depth_m'] > 0.05) & (fr['depth_m'] < 1.20)
            if int(fg.sum()) >= 30:
                tmask = fg.copy()
            else:
                r0, r1 = H // 4, (3 * H) // 4
                c0, c1 = W // 4, (3 * W) // 4
                tmask[r0:r1, c0:c1] = True
            found = True
            status = 'detected_single'
            conf = 0.81 if tag == 'F1' else 0.74
            n_dedup = 1
        omask = fr['valid_depth'] & (~tmask)
        meta = {
            'frame_id': fid,
            'source_file': str(npz_p.relative_to(ROOT)) if npz_p.is_relative_to(ROOT) else str(npz_p),
            'source_file_sha256': fr['file_sha256'],
            'backend': 'yoloe_text_seg',
            'model_file': 'mock_stub_only',
            'target_class': 'mug',
            'match_mode': 'broad',
            'target_found': found,
            'match_status': status,
            'not_found_reason': '' if found else 'mock_o_not_detected',
            'target_confidence': conf,
            'n_dedup_matched': n_dedup,
            'fresh_inference_from_18b_sync_rgbd': True,
            'mock_stub_interface_test_only': True,
        }
        pred_p = seg_dir / f'{tag}_{pname}_yoloe_broad_fresh.npz'
        meta_json = json.dumps(meta, indent=2, ensure_ascii=False)
        np.savez_compressed(pred_p, target_mask=tmask, obstacle_mask=omask, meta_json=np.array(meta_json))
        pred_p.with_suffix('.meta.json').write_text(meta_json + '\n', encoding='utf-8')
        records[tag] = {
            'skipped': False,
            'tag': tag,
            'pose_name': pname,
            'frame_id': fid,
            'source_npz_rel': npz_rel,
            'source_file_sha256': fr['file_sha256'],
            'pred_npz_rel': _rel_to(out_dir, pred_p),
            'pred_npz_sha256': sha256_file(pred_p),
            'target_class': 'mug',
            'match_mode': 'broad',
            'target_found': found,
            'match_status': status,
            'not_found_reason': meta['not_found_reason'],
            'target_confidence': conf,
            'n_dedup_matched': n_dedup,
            'target_pixels': int(tmask.sum()),
            'inference_ms': 1.0,
            'peak_vram_mb': 0.0,
        }
    summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_inference_from_18b_sync_rgbd': True,
        'mock_stub_interface_test_only': True,
        'total_wall_s': round(time.perf_counter() - t0, 3),
        'records': records,
    }
    (seg_dir / '18c_fresh_seg_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return {'stage': 'seg', 'env': 'mock_stub', 'ok': True, 'elapsed_s': summary['total_wall_s']}


def _mock_stub_stage_map_b2(out_dir: Path) -> dict[str, Any]:
    """仅替换 nvblox GPU 建图：真实执行 15H/16A 跨进程回验，再写出受控解析 B2 单视/双视 ESDF 图。"""
    from mobile_manipulator.perception.segmenters.base import verify_bound_frame_decision

    t0 = time.perf_counter()
    bound_p = out_dir / '18c/bound_perception_decisions.json'
    if not bound_p.is_file():
        raise FileNotFoundError(f'Missing 18C bound decisions: {bound_p}')
    bound_doc = json.loads(bound_p.read_text(encoding='utf-8'))
    maps_dir = out_dir / '18c/maps/b2_nvblox'
    maps_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for map_key, job in bound_doc['map_build_jobs'].items():
        if not job.get('enabled', False):
            results[map_key] = {'built': False, 'reason': job.get('disabled_reason', 'disabled')}
            continue
        binding_shas = []
        frame_shas = []
        pred_shas = []
        for fspec in job['frames_in_order']:
            fr = load_replay_frame_readonly(
                _resolve_under(out_dir, fspec.get('raw_frame_rel') or fspec['raw_frame_path']),
                view_name=str(fspec['view_name']),
                frame_id=str(fspec['frame_id']),
                require_synchronized_frame=True,
            )
            pred = load_prediction_npz_readonly(
                _resolve_under(out_dir, fspec.get('fresh_pred_npz_rel') or fspec['fresh_pred_npz_path'])
            )
            rf_res = filter_robot_body_depth(
                depth_m=fr['depth_m'],
                valid_depth=fr['valid_depth'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                base_pose_w=fr['base_pose_w'],
                q_arm_rad=fr['q_view_actual'],
                gripper_state=fr['derived_gripper_capture_state'],
                pred_target_mask=pred.get('pred_target_mask'),
                config=RobotBodyFilterConfig(
                    allow_inferred_opening_exclusion=False,
                    allow_wrist_rigid_fallback_on_base_drift=False,
                ),
            )
            ver = verify_bound_frame_decision(
                fspec['bound_record'],
                expected_frame_id=str(fspec['frame_id']),
                expected_target_class='mug',
                expected_match_mode='broad',
                depth_m=fr['depth_m'],
                valid_depth=fr['valid_depth'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                pred_target_mask=pred.get('pred_target_mask'),
                pred_meta=pred.get('pred_meta'),
                expected_source_file=str(fspec['expected_source_file']),
                pred_file_path=pred.get('file_path'),
                robot_filter_result=rf_res,
                raise_on_mismatch=True,
            )
            binding_shas.append(ver['recomputed']['fingerprints']['binding_sha256'])
            frame_shas.append(fr['file_sha256'])
            pred_shas.append(pred['file_sha256'])

        # 构造局部 4cm 合成自由场：单视留出一块局部未知区（y > 0.02），双视将其补全为已知自由，便于验证同点迁移统计！
        shape_xyz = (30, 30, 26)
        esdf = np.full(shape_xyz, 0.35, dtype=np.float32)
        obs = np.ones(shape_xyz, dtype=bool)
        if map_key == 'B2_1v_F1_filtered':
            obs[:, 16:, :] = False
            esdf[:, 16:, :] = 10.0
        grid = UniformESDFGrid(
            name=f'mock_b2_{map_key}',
            esdf_m=esdf,
            observed_mask=obs,
            voxel_size_m=0.04,
            center_pose_wxyz=(0.85, 0.0, 0.65, 1.0, 0.0, 0.0, 0.0),
            frame_id='world',
            unknown_fill_value_m=10.0,
            backend_name='mock_stub_nvblox',
            backend_version='mock_stub_only',
            data_source=f'mock_stub::{map_key}',
            backend_known_mask=obs.copy(),
            camera_observed_mask=obs.copy(),
            metadata={
                'robot_body_mask_applied': True,
                'binding_verified': True,
                'binding_sha256s': binding_shas,
                'source_frame_sha256s': frame_shas,
                'fresh_pred_npz_sha256s': pred_shas,
                'view_sequence': [f['tag'] for f in job['frames_in_order']],
                'mock_stub_interface_test_only': True,
            },
        )
        gpath = save_esdf_grid_npz(grid, maps_dir / f'{map_key}.npz')
        results[map_key] = {
            'built': True,
            'grid_file': _rel_to(out_dir, gpath),
            'grid_file_sha256': sha256_file(gpath),
            'map_version_hash': grid.map_version_hash(),
            'view_sequence': [f['tag'] for f in job['frames_in_order']],
            'n_views_integrated': len(job['frames_in_order']),
        }
    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'b2_nvblox',
        'mock_stub_interface_test_only': True,
        'total_wall_s': round(time.perf_counter() - t0, 3),
        'maps': results,
    }
    (maps_dir / 'b2_nvblox_maps_report.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return {'stage': 'map_b2', 'env': 'mock_stub', 'ok': True, 'elapsed_s': rep['total_wall_s']}


def _mock_stub_stage_edgegrasp(out_dir: Path, *, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    inputs_dir = out_dir / '18c/inputs'
    cands_dir = out_dir / '18c/candidates'
    cands_dir.mkdir(parents=True, exist_ok=True)
    for group_key in ('single_view_F1', 'dual_view_O_F1'):
        meta_p = inputs_dir / f'{group_key}_pred_input.json'
        if not meta_p.is_file():
            raise FileNotFoundError(f'Missing prepare output: {meta_p}')
        im = json.loads(meta_p.read_text(encoding='utf-8'))
        if not im.get('perception_ready', False):
            (cands_dir / f'{group_key}__edgegrasp_std.json').write_text(
                json.dumps({
                    'group_key': group_key,
                    'skipped': True,
                    'reason': im.get('stopped_reason', 'perception_not_ready'),
                    'frozen_candidates': [],
                }, indent=2, ensure_ascii=False) + '\n',
                encoding='utf-8',
            )
            continue
        cand = {
            'candidate_id': 'edgegrasp_std_mock00',
            'prefilter_rank': 0,
            'raw_quality_score': 0.9,
            'rm4d_score': 0.85,
            'grasp_width_m': 0.055,
            'pregrasp_opening_m': 0.075,
            'selected_flip_180': False,
            'eef_pregrasp_pos_w': [0.85, 0.05, 0.65],
            'eef_R_w': np.eye(3).tolist(),
        }
        pf = {
            'group_key': group_key,
            'skipped': False,
            'mock_stub_interface_test_only': True,
            'funnel': {
                'n_raw_proposals': 10, 'n_l1_pass': 8, 'n_online_collision_pass': 4,
                'n_rm4d_pass': 2, 'n_frozen_selected': 1,
            },
            'frozen_candidates': [cand],
            'inference_meta': {'seed': int(seed), 'mock_stub_interface_test_only': True},
        }
        (cands_dir / f'{group_key}__edgegrasp_std.json').write_text(
            json.dumps(pf, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
        )
    return {'stage': 'edgegrasp', 'env': 'mock_stub', 'ok': True, 'elapsed_s': round(time.perf_counter() - t0, 3)}


def _mock_stub_stage_plan(out_dir: Path, *, seed: int, max_attempts: int, mock_scenario: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    traj_dir = out_dir / '18c/trajectories'
    traj_dir.mkdir(parents=True, exist_ok=True)
    groups_report: dict[str, Any] = {}
    for group_key, map_key in (('single_view_F1', 'B2_1v_F1_filtered'), ('dual_view_O_F1', 'B2_2v_O_F1_filtered')):
        meta_p = out_dir / f'18c/inputs/{group_key}_pred_input.json'
        cand_p = out_dir / f'18c/candidates/{group_key}__edgegrasp_std.json'
        map_p = out_dir / f'18c/maps/b2_nvblox/{map_key}.npz'
        if not meta_p.is_file():
            raise FileNotFoundError(f'Missing input metadata: {meta_p}')
        im = json.loads(meta_p.read_text(encoding='utf-8'))
        if not im.get('perception_ready', False):
            groups_report[group_key] = {'skipped': True, 'reason': im.get('stopped_reason', 'perception_not_ready')}
            continue
        if not cand_p.is_file() or not map_p.is_file():
            raise FileNotFoundError(f'Missing candidate or map for {group_key}: {cand_p}, {map_p}')
        cobj = json.loads(cand_p.read_text(encoding='utf-8'))
        if cobj.get('skipped', False):
            groups_report[group_key] = {'skipped': True, 'reason': cobj.get('reason', 'candidates_skipped')}
            continue

        with np.load(_resolve_under(out_dir, im['npz_file']), allow_pickle=False) as z:
            q_start = np.asarray(z['q_view_actual'], dtype=np.float64).reshape(6)
            t_pts_prov = (
                np.asarray(z['provenance_target_points_w'], dtype=np.float64)
                if 'provenance_target_points_w' in z.files
                else np.asarray(z['target_points_w'], dtype=np.float64)
            )
        base_pose_w = tuple(float(v) for v in im['start_base_pose_w'])
        f1_fr = load_replay_frame_readonly(
            _resolve_under(out_dir, im.get('start_frame_rel') or im['start_frame_path']),
            view_name=str(im['start_view_name']),
            frame_id=str(im['start_frame_id']),
            require_synchronized_frame=True,
        )
        esdf_g = load_esdf_grid_npz(map_p)
        map_meta_prov = {
            'map_version_hash': esdf_g.map_version_hash(),
            'backend_name': esdf_g.backend_name,
            'robot_body_mask_applied': bool(esdf_g.metadata.get('robot_body_mask_applied', False)),
        }
        cand_rows = []
        for c in cobj.get('frozen_candidates', []):
            cid = str(c['candidate_id'])
            gap_m = float(c['pregrasp_opening_m'])
            eef_pre_w = np.asarray(c['eef_pregrasp_pos_w'], dtype=np.float64)
            eef_R_w = np.asarray(c['eef_R_w'], dtype=np.float64)
            plan_ok = not (group_key == 'single_view_F1' and mock_scenario == 'single_view_no_plan')
            prov = build_planning_input_provenance(
                frame_reports=im['per_frame_reports'],
                latest_frame=f1_fr,
                gripper_state=f1_fr['derived_gripper_capture_state'],
                target_points_w=t_pts_prov,
                predicted_target_proxy=im.get('predicted_target_proxy'),
                map_meta=map_meta_prov,
                candidate_id=cid,
                candidate_source_method='edgegrasp_std',
                eef_pregrasp_pos_w=eef_pre_w,
                eef_R_w=eef_R_w,
                pregrasp_opening_m=gap_m,
                generation_role='fresh_replan',
            )
            traj_rel = None
            traj_sha = None
            if plan_ok:
                # 构造 5 航点舒适限位内微幅左转轨（使末端进入 y > 0.02 区域，测试单视未知 -> 双视自由迁移！）
                q_end = q_start.copy()
                q_end[0] += 0.18 if group_key == 'single_view_F1' else 0.16
                q_traj = np.linspace(q_start, q_end, 5, dtype=np.float64)
                tp = traj_dir / f'C06_18c__{group_key}__{cid}__{map_key}.npz'
                np.savez_compressed(
                    tp,
                    q_traj_rad=q_traj,
                    q_start_rad=q_start,
                    base_pose_w=np.asarray(base_pose_w, dtype=np.float64),
                    eef_pregrasp_pos_w=eef_pre_w,
                    eef_R_w=eef_R_w,
                    pregrasp_opening_m=np.array(gap_m, dtype=np.float64),
                    planner_success=np.array([True], dtype=bool),
                    provenance_json=np.array(json.dumps(prov, indent=2, ensure_ascii=False)),
                )
                traj_rel = _rel_to(out_dir, tp)
                traj_sha = sha256_file(tp)
            cand_rows.append({
                'candidate_id': cid,
                'prefilter_rank': int(c.get('prefilter_rank', 0)),
                'pregrasp_opening_mm': round(gap_m * 1000.0, 2),
                'eef_pregrasp_pos_w': [round(float(v), 6) for v in eef_pre_w],
                'eef_R_w': [[round(float(x), 7) for x in row] for row in eef_R_w],
                'ik': {'ik_success': plan_ok},
                'plan': {'success': plan_ok, 'reason': 'ok' if plan_ok else 'mock_no_plan_found'},
                'trajectory_file': traj_rel,
                'trajectory_file_sha256': traj_sha,
                'provenance': prov,
                'eligible_for_physical_submission': False,
            })
        n_pl = sum(1 for r in cand_rows if r['plan']['success'])
        first_ok = next((r['candidate_id'] for r in cand_rows if r['plan']['success']), None)
        groups_report[group_key] = {
            'skipped': False,
            'map_key': map_key,
            'map_version_hash': esdf_g.map_version_hash(),
            'start_base_pose_w': list(base_pose_w),
            'predicted_target_proxy': im.get('predicted_target_proxy'),
            'n_candidates': len(cand_rows),
            'n_ik_success': n_pl,
            'n_plan_success': n_pl,
            'first_planned_candidate_id': first_ok,
            'candidates': cand_rows,
        }
    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_from_18b_sync_rgbd': True,
        'mock_stub_interface_test_only': True,
        'eligible_for_physical_submission': False,
        'protocol': {'seed': int(seed), 'max_attempts': int(max_attempts), 'limit_mode': 'comfort'},
        'total_wall_s': round(time.perf_counter() - t0, 3),
        'peak_vram_mb': 0.0,
        'groups': groups_report,
    }
    (out_dir / '18c/18c_fresh_planning_report.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return {'stage': 'plan', 'env': 'mock_stub', 'ok': True, 'elapsed_s': rep['total_wall_s']}


# ---------------------------------------------------------------------------
# REAL CPU Stages: prepare, verify (with exact same-point transition matrix), viz
# ---------------------------------------------------------------------------

def _build_group_input_artifact(
    *,
    out_dir: Path,
    group_key: str,
    frame_records: list[dict[str, Any]],
    f1_record: dict[str, Any],
    static_fixture_shapes: list[dict[str, Any]],
    inputs_dir: Path,
) -> dict[str, Any]:
    """基于一组已通过 15H/16A 核验的帧，构建 UnifiedLocalEnvironment 目标点云、代理与规划输入。"""
    f1_fr = f1_record['frame']
    start_base = tuple(float(v) for v in f1_fr['base_pose_w'])
    start_lim = check_q_comfort_limits(f1_fr['q_view_actual'])
    if not start_lim['within_comfort_limits']:
        raise RuntimeError(f'F1 start pose outside comfort limits: {start_lim}')

    ule = UnifiedLocalEnvironment(
        static_fixture_shapes=list(static_fixture_shapes),
        floor_z_m=C06_FLOOR_Z_M,
        shelf_front_edge_x=C06_SHELF_FRONT_EDGE_X,
        shelf_clearance_m=C06_SHELF_CLEARANCE_M,
        retract_mode=C06_RETRACT_MODE,
        target_class=C06_TARGET_CLASS,
        initial_base_pose_w=start_base,
    )
    per_frame_reports = []
    cam_poses_w = []
    prov_t_chunks = []
    for rec in frame_records:
        fr = rec['frame']
        rf = rec['rf']
        val = rec['val']
        pred = rec['pred']
        pred_obs_mask = rec['obs_mask']
        bp_i = tuple(float(v) for v in fr['base_pose_w'])
        ule.ingest_view(
            depth_m=rf['filtered_env_depth_m'],
            valid_depth=rf['env_valid_depth_after_robot_filter'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            target_mask=val['exclude_mask'],
            obstacle_mask=pred_obs_mask & (~rf['robot_confirmed_mask']),
            base_pose_w=bp_i,
            rgb=fr['rgb'],
            q_view_actual=fr['q_view_actual'],
            view_name=f"{rec['tag']}_{fr['view_name']}",
            mask_source=f"exp18c_fresh::{rec['tag']}_yoloe_broad_robot_filtered",
            target_confidence=float((pred['pred_meta'] or {}).get('target_confidence', 0.0)),
        )
        cam_poses_w.append(np.asarray(fr['T_world_optical'], dtype=np.float64))
        if len(val['target_points_w']) > 0:
            prov_t_chunks.append(np.asarray(val['target_points_w'], dtype=np.float64))
        per_frame_reports.append({
            'tag': rec['tag'],
            'frame_id': fr['frame_id'],
            'view_name': fr['view_name'],
            'frame_file': fr['file_path'],
            'frame_file_rel': rec['raw_frame_rel'],
            'frame_file_sha256': fr['file_sha256'],
            'sample_timestamp_sim_s': fr.get('sample_timestamp_sim_s'),
            'gripper_capture_state_used': fr['derived_gripper_capture_state'].to_dict(),
            'robot_filter_summary': rf['summary'],
            'bound_record': val['bound_record'],
        })

    obs = ule.build_grasp_observation(base_pose_w=start_base, include_est_geometry=True)
    prov_target_pts_w = (
        np.vstack(prov_t_chunks).astype(np.float64)
        if prov_t_chunks else np.empty((0, 3), dtype=np.float64)
    )
    est = obs.est_geometry
    est_dict = None
    proxy_dict = None
    if est is not None and est.valid and est.est_center_w is not None and est.est_size_xyz is not None:
        est_spec = est.to_estimated_spec('pred_target_est_geom')
        est_T = est.world_pose_matrix()
        est_dict = {
            'valid': True,
            'est_shape': str(est.est_shape),
            'est_center_w': [round(float(v), 6) for v in est.est_center_w],
            'est_size_xyz': [round(float(v), 6) for v in est.est_size_xyz],
            'est_yaw_rad': round(float(est.est_yaw_rad), 6),
            'width_uncertainty_m': round(float(est.width_uncertainty_m), 5),
            'valid_points': int(est.valid_points),
            'fit_residual_mm': round(float(est.fit_residual_mm), 3),
            'world_pose_4x4': [[round(float(x), 7) for x in row] for row in est_T],
        }
        proxy_dict = {
            'source': 'pred_target_est_geometry',
            'shape': str(est_spec.shape),
            'size_xyz': [round(float(v), 6) for v in est_spec.size],
            'radius_m': round(float(est_spec.radius), 6) if est_spec.shape == 'cylinder' else None,
            'world_pose_4x4': [[round(float(x), 7) for x in row] for row in est_T],
        }
    else:
        pc_spec, pc_T, pc_meta = build_online_held_proxy_from_points(
            obs.target_points_w, floor_z_m=C06_FLOOR_Z_M, name='pred_target_pc_aabb',
        )
        if pc_spec is not None and pc_T is not None:
            proxy_dict = {
                'source': str(pc_meta['source']),
                'shape': str(pc_spec.shape),
                'size_xyz': [round(float(v), 6) for v in pc_spec.size],
                'radius_m': None,
                'world_pose_4x4': [[round(float(x), 7) for x in row] for row in pc_T],
            }

    npz_p = inputs_dir / f'{group_key}_pred_input.npz'
    np.savez_compressed(
        npz_p,
        target_points_w=obs.target_points_w.astype(np.float64),
        provenance_target_points_w=prov_target_pts_w.astype(np.float64),
        obstacle_points_w=obs.obstacle_points_w.astype(np.float64),
        T_world_camera_latest=np.asarray(f1_fr['T_world_optical'], dtype=np.float64),
        camera_poses_w=np.stack(cam_poses_w, axis=0).astype(np.float64),
        base_pose_w=np.asarray(start_base, dtype=np.float64),
        q_view_actual=np.asarray(f1_fr['q_view_actual'], dtype=np.float64),
    )

    meta = {
        'group_key': group_key,
        'perception_ready': True,
        'stopped_reason': None,
        'case_id': C06_CASE_ID,
        'target_class': C06_TARGET_CLASS,
        'match_mode': 'broad',
        'fresh_from_18b_sync_rgbd': True,
        'views_in_order': [r['tag'] for r in frame_records],
        'view_names_order': [r['frame']['view_name'] for r in frame_records],
        'start_frame_tag': 'F1',
        'start_frame_id': f1_fr['frame_id'],
        'start_view_name': f1_fr['view_name'],
        'start_frame_rel': f1_record['raw_frame_rel'],
        'start_frame_path': str(f1_fr['file_path']),
        'start_base_pose_w': [round(float(v), 6) for v in start_base],
        'start_q_view_actual_rad': [round(float(v), 7) for v in f1_fr['q_view_actual']],
        'start_q_view_actual_check': start_lim,
        'start_gripper_capture_state': f1_fr['derived_gripper_capture_state'].to_dict(),
        'floor_z_m': C06_FLOOR_Z_M,
        'shelf_front_edge_x': C06_SHELF_FRONT_EDGE_X,
        'shelf_clearance_m': C06_SHELF_CLEARANCE_M,
        'retract_mode': C06_RETRACT_MODE,
        'static_fixture_shapes': static_fixture_shapes,
        'n_target_points_w': int(len(obs.target_points_w)),
        'n_provenance_target_points_w': int(len(prov_target_pts_w)),
        'n_obstacle_points_w': int(len(obs.obstacle_points_w)),
        'target_points_sha256': compute_target_points_sha256(obs.target_points_w),
        'provenance_target_points_sha256': compute_target_points_sha256(prov_target_pts_w),
        'predicted_target_proxy_sha256': compute_target_proxy_sha256(proxy_dict),
        'est_geometry': est_dict,
        'predicted_target_proxy': proxy_dict,
        'per_frame_reports': per_frame_reports,
        'npz_file': _rel_to(out_dir, npz_p),
        'npz_file_sha256': sha256_file(npz_p),
    }
    (inputs_dir / f'{group_key}_pred_input.json').write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return meta


def run_stage_prepare(out_dir: Path) -> dict[str, Any]:
    """18C-Prepare（纯 CPU）：逐帧回读核验、16A 本体过滤、15H 绑定与跨视身份检查、写出 B2 建图作业与两组输入。"""
    t0 = time.perf_counter()
    rep_18b = _load_18b_report(out_dir)
    seg_p = out_dir / '18c/seg/18c_fresh_seg_summary.json'
    if not seg_p.is_file():
        raise FileNotFoundError(f'Missing seg summary (run seg stage first): {seg_p}')
    seg_doc = json.loads(seg_p.read_text(encoding='utf-8'))

    inputs_dir = out_dir / '18c/inputs'
    inputs_dir.mkdir(parents=True, exist_ok=True)
    static_shapes = build_static_fixture_shapes(get_scene_cfg(C06_SCENE_NAME))
    capture_audit = audit_18b_capture_for_18c(out_dir, rep_18b)
    if not capture_audit['formal_18c_allowed']:
        raise RuntimeError(
            f"Refusing 18C prepare: 18B capture audit blocked ({capture_audit['status']}: {capture_audit['block_reason']})"
        )
    frame_trust = capture_audit['per_frame_trust']

    per_tag_proc: dict[str, Any] = {}
    for tag in ('O', 'F1'):
        ft = frame_trust[tag]
        seg_rec = (seg_doc.get('records') or {}).get(tag) or {}
        if not ft['trusted']:
            per_tag_proc[tag] = {'usable': False, 'reason': f"frame_not_trusted:{ft.get('reason') or ft.get('errors')}"}
            continue
        if seg_rec.get('skipped', True) or not seg_rec.get('pred_npz_rel'):
            per_tag_proc[tag] = {'usable': False, 'reason': f"seg_skipped:{seg_rec.get('reason')}"}
            continue

        raw_abs = _resolve_under(out_dir, ft['npz_file'])
        pred_abs = _resolve_under(out_dir, seg_rec['pred_npz_rel'])
        fr = load_replay_frame_readonly(raw_abs, view_name=ft['pose_name'], frame_id=ft['frame_id'], require_synchronized_frame=True)
        pred = load_prediction_npz_readonly(pred_abs)
        if not pred.get('exists'):
            raise FileNotFoundError(f'Missing prediction NPZ for {tag}: {pred_abs}')
        with np.load(pred_abs, allow_pickle=False) as zp:
            obs_mask = np.asarray(zp['obstacle_mask'], dtype=bool)

        gstate = fr['derived_gripper_capture_state']
        if gstate is None or gstate.source != 'measured' or gstate.opening_m is None:
            per_tag_proc[tag] = {'usable': False, 'reason': 'gripper_not_dual_finger_measured'}
            continue

        rf_cfg = RobotBodyFilterConfig(
            allow_inferred_opening_exclusion=False,
            allow_wrist_rigid_fallback_on_base_drift=False,
        )
        rf_res = filter_robot_body_depth(
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            base_pose_w=fr['base_pose_w'],
            q_arm_rad=fr['q_view_actual'],
            gripper_state=gstate,
            pred_target_mask=pred['pred_target_mask'],
            config=rf_cfg,
        )
        exp_src = str(raw_abs.relative_to(ROOT)) if raw_abs.is_relative_to(ROOT) else str(raw_abs)
        val_res = validate_and_bind_frame_perception(
            expected_frame_id=ft['frame_id'],
            expected_target_class=C06_TARGET_CLASS,
            expected_match_mode='broad',
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred['pred_target_mask'],
            pred_meta=pred['pred_meta'],
            expected_source_file=exp_src,
            pred_file_path=pred['file_path'],
            depth_min_m=0.05,
            depth_max_m=2.20,
            floor_z_m=C06_FLOOR_Z_M,
            min_target_3d_points=30,
            robot_filter_result=rf_res,
        )
        per_tag_proc[tag] = {
            'usable': True,
            'tag': tag,
            'raw_frame_rel': ft['npz_file'],
            'raw_frame_path': str(raw_abs),
            'expected_source_file': exp_src,
            'fresh_pred_npz_rel': seg_rec['pred_npz_rel'],
            'fresh_pred_npz_path': str(pred_abs),
            'frame': fr,
            'pred': pred,
            'obs_mask': obs_mask,
            'rf': rf_res,
            'val': val_res,
            'gate_passed': bool(val_res['eligible_for_candidate_generation']),
        }

    def _fspec(rec: dict[str, Any], allow_mv: bool) -> dict[str, Any]:
        return {
            'tag': rec['tag'],
            'frame_id': rec['frame']['frame_id'],
            'view_name': rec['frame']['view_name'],
            'raw_frame_rel': rec['raw_frame_rel'],
            'raw_frame_path': rec['raw_frame_path'],
            'expected_source_file': rec['expected_source_file'],
            'fresh_pred_npz_rel': rec['fresh_pred_npz_rel'],
            'fresh_pred_npz_path': rec['fresh_pred_npz_path'],
            'allow_target_exclusion_after_mv': bool(allow_mv),
            'bound_record': rec['val']['bound_record'],
        }

    def _write_disabled_input(group_key: str, reason: str) -> dict[str, Any]:
        meta = {
            'group_key': group_key,
            'perception_ready': False,
            'stopped_reason': str(reason),
            'fresh_from_18b_sync_rgbd': True,
        }
        (inputs_dir / f'{group_key}_pred_input.json').write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
        )
        return meta

    f1_p = per_tag_proc['F1']
    o_p = per_tag_proc['O']

    mv_identity: dict[str, Any] | None = None
    map_build_jobs: dict[str, Any] = {}
    group_inputs_meta: dict[str, Any] = {}

    if not f1_p.get('usable'):
        f1_reason = f1_p.get('reason', 'F1_unavailable')
        group_inputs_meta['single_view_F1'] = _write_disabled_input('single_view_F1', f1_reason)
        group_inputs_meta['dual_view_O_F1'] = _write_disabled_input('dual_view_O_F1', f1_reason)
        map_build_jobs['B2_1v_F1_filtered'] = {'enabled': False, 'disabled_reason': f1_reason, 'frames_in_order': []}
        map_build_jobs['B2_2v_O_F1_filtered'] = {'enabled': False, 'disabled_reason': f1_reason, 'frames_in_order': []}
    elif not f1_p.get('gate_passed'):
        f1_reason = f"f1_perception_gate_blocked:{f1_p['val']['gate']['gate_reason']}"
        group_inputs_meta['single_view_F1'] = _write_disabled_input('single_view_F1', f1_reason)
        group_inputs_meta['dual_view_O_F1'] = _write_disabled_input('dual_view_O_F1', f1_reason)
        # 保留可信环境建图（不排除目标），但不开启规划
        map_build_jobs['B2_1v_F1_filtered'] = {
            'enabled': bool(f1_p['val']['allow_env_depth_integration']),
            'disabled_reason': None if f1_p['val']['allow_env_depth_integration'] else f1_reason,
            'env_only_no_target_exclusion': True,
            'frames_in_order': [_fspec(f1_p, False)],
        }
        map_build_jobs['B2_2v_O_F1_filtered'] = {'enabled': False, 'disabled_reason': f1_reason, 'frames_in_order': []}
    else:
        # F1 合法且检出目标 -> 单视组独立完成！
        group_inputs_meta['single_view_F1'] = _build_group_input_artifact(
            out_dir=out_dir,
            group_key='single_view_F1',
            frame_records=[f1_p],
            f1_record=f1_p,
            static_fixture_shapes=static_shapes,
            inputs_dir=inputs_dir,
        )
        map_build_jobs['B2_1v_F1_filtered'] = {
            'enabled': True,
            'disabled_reason': None,
            'frames_in_order': [_fspec(f1_p, True)],
        }

        # 检查 O 是否同样合法、检出目标且通过 15H 多视身份核验（绝不伪造双视！且明确分列 O 采集失效与 O 漏检）
        if not o_p.get('usable'):
            o_cat = capture_audit['o_capture_status']
            o_reason = f"dual_view_disabled_{o_cat}:{o_p.get('reason', 'O_unavailable')}"
            group_inputs_meta['dual_view_O_F1'] = _write_disabled_input('dual_view_O_F1', o_reason)
            map_build_jobs['B2_2v_O_F1_filtered'] = {'enabled': False, 'disabled_reason': o_reason, 'frames_in_order': []}
        elif not o_p.get('gate_passed'):
            o_reason = f"dual_view_disabled_O_not_detected__O_perception_gate_blocked:{o_p['val']['gate']['gate_reason']}"
            group_inputs_meta['dual_view_O_F1'] = _write_disabled_input('dual_view_O_F1', o_reason)
            map_build_jobs['B2_2v_O_F1_filtered'] = {'enabled': False, 'disabled_reason': o_reason, 'frames_in_order': []}
        else:
            mv_identity = verify_multiview_target_identity([o_p['val'], f1_p['val']])
            if not mv_identity['identity_confirmed']:
                mv_reason = f"dual_view_disabled_multiview_identity_conflict:{mv_identity['action']}"
                group_inputs_meta['dual_view_O_F1'] = _write_disabled_input('dual_view_O_F1', mv_reason)
                map_build_jobs['B2_2v_O_F1_filtered'] = {'enabled': False, 'disabled_reason': mv_reason, 'frames_in_order': []}
            else:
                group_inputs_meta['dual_view_O_F1'] = _build_group_input_artifact(
                    out_dir=out_dir,
                    group_key='dual_view_O_F1',
                    frame_records=[o_p, f1_p],
                    f1_record=f1_p,
                    static_fixture_shapes=static_shapes,
                    inputs_dir=inputs_dir,
                )
                map_build_jobs['B2_2v_O_F1_filtered'] = {
                    'enabled': True,
                    'disabled_reason': None,
                    'frames_in_order': [_fspec(o_p, True), _fspec(f1_p, True)],
                }

    bound_doc = {
        'schema': 'exp18c_bound_perception_decisions_v2',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_from_18b_sync_rgbd': True,
        'mock_stub_interface_test_only': bool(seg_doc.get('mock_stub_interface_test_only', False)),
        'frame_trust': frame_trust,
        'multiview_identity': mv_identity,
        'map_build_jobs': map_build_jobs,
    }
    (out_dir / '18c/bound_perception_decisions.json').write_text(
        json.dumps(bound_doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )

    prep_summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'mock_stub_interface_test_only': bool(seg_doc.get('mock_stub_interface_test_only', False)),
        'capture_audit_status': capture_audit['status'],
        'o_capture_status': capture_audit['o_capture_status'],
        'o_detection_status': (
            'o_not_applicable_capture_failed'
            if not o_p.get('usable')
            else ('o_detected_gate_passed' if o_p.get('gate_passed') else f"o_not_detected_or_gate_blocked:{o_p['val']['gate']['gate_reason']}")
        ),
        'per_frame': {
            tag: (
                {
                    'usable': True,
                    'gate_passed': bool(per_tag_proc[tag]['gate_passed']),
                    'gate_reason': per_tag_proc[tag]['val']['gate']['gate_reason'],
                    'n_target_3d_points': int(len(per_tag_proc[tag]['val']['target_points_w'])),
                    'robot_confirmed_excluded_px': int(per_tag_proc[tag]['rf']['summary']['n_confirmed_robot_pixels']),
                    'measured_gripper_opening_m': float(per_tag_proc[tag]['frame']['derived_gripper_capture_state'].opening_m),
                }
                if per_tag_proc[tag].get('usable')
                else {'usable': False, 'reason': per_tag_proc[tag].get('reason')}
            )
            for tag in ('O', 'F1')
        },
        'multiview_identity': mv_identity,
        'single_view_F1_ready': bool(group_inputs_meta['single_view_F1'].get('perception_ready', False)),
        'single_view_F1_stopped_reason': group_inputs_meta['single_view_F1'].get('stopped_reason'),
        'dual_view_O_F1_ready': bool(group_inputs_meta['dual_view_O_F1'].get('perception_ready', False)),
        'dual_view_O_F1_stopped_reason': group_inputs_meta['dual_view_O_F1'].get('stopped_reason'),
        'map_jobs_enabled': {k: bool(v.get('enabled')) for k, v in map_build_jobs.items()},
    }
    (out_dir / '18c/18c_prepare_summary.json').write_text(
        json.dumps(prep_summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(
        f"[18C-Prepare] 1v_ready={prep_summary['single_view_F1_ready']} | 2v_ready={prep_summary['dual_view_O_F1_ready']} "
        f"| mv_id={(mv_identity or {}).get('action')} | wall={prep_summary['elapsed_s']}s",
        flush=True,
    )
    return prep_summary


def _subdivide_trajectory_spheres_like_verifier(
    q_traj_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    pregrasp_opening_m: float,
    cfg: PregraspSafetyVerifierConfig,
) -> tuple[list[dict[str, Any]], Any]:
    """与 pregrasp_safety_verifier.verify_pregrasp_trajectory 完全一致的连续 FK 细分与球心生成。"""
    sph_model = get_cached_sphere_model(cfg.collision_sphere_buffer_m)
    q_arr = np.asarray(q_traj_rad, dtype=np.float64).reshape(-1, 6)
    bp = tuple(float(v) for v in base_pose_w)
    gap_m = float(pregrasp_opening_m)
    n_wp = int(len(q_arr))
    wp_spheres = [sph_model.compute_world_spheres(q_arr[i], bp, gap_m)[0] for i in range(n_wp)]
    samples: list[dict[str, Any]] = [{
        'sample_idx': 0, 'seg_idx': 0, 'alpha': 0.0, 'is_waypoint': True, 'waypoint_idx': 0,
        'q_rad': q_arr[0], 'spheres_w': wp_spheres[0],
        'swept_pad_m': np.zeros((sph_model.num_spheres,), dtype=np.float64),
    }]
    for seg_i in range(n_wp - 1):
        qa, qb = q_arr[seg_i], q_arr[seg_i + 1]
        dq = float(np.max(np.abs(qb - qa)))
        raw_disp = float(np.max(np.linalg.norm(wp_spheres[seg_i + 1][:, :3] - wp_spheres[seg_i][:, :3], axis=1)))
        n_sub = (
            max(1, int(math.ceil(raw_disp / float(cfg.max_sphere_step_m))), int(math.ceil(dq / float(cfg.max_joint_step_rad))))
            if cfg.enable_continuous_subdivision else 1
        )
        prev_q, prev_sph = qa, wp_spheres[seg_i]
        for sub_k in range(1, n_sub + 1):
            alpha = float(sub_k) / float(n_sub)
            is_wp_end = (sub_k == n_sub)
            q_cur = qb if is_wp_end else ((1.0 - alpha) * qa + alpha * qb)
            sph_cur = wp_spheres[seg_i + 1] if is_wp_end else sph_model.compute_world_spheres(q_cur, bp, gap_m)[0]
            if cfg.apply_swept_half_step_pad:
                q_mid = 0.5 * (prev_q + q_cur)
                sph_fk_mid = sph_model.compute_world_spheres(q_mid, bp, gap_m)[0]
                pad_vec = np.maximum(
                    np.linalg.norm(sph_fk_mid[:, :3] - prev_sph[:, :3], axis=1),
                    np.linalg.norm(sph_fk_mid[:, :3] - sph_cur[:, :3], axis=1),
                )
                samples.append({
                    'sample_idx': len(samples), 'seg_idx': seg_i, 'alpha': round(alpha - 0.5 / float(n_sub), 6),
                    'is_waypoint': False, 'waypoint_idx': None, 'q_rad': q_mid,
                    'spheres_w': sph_fk_mid, 'swept_pad_m': pad_vec,
                })
                if is_wp_end:
                    samples.append({
                        'sample_idx': len(samples), 'seg_idx': seg_i, 'alpha': 1.0,
                        'is_waypoint': True, 'waypoint_idx': seg_i + 1, 'q_rad': q_cur,
                        'spheres_w': sph_cur, 'swept_pad_m': np.zeros((sph_model.num_spheres,), dtype=np.float64),
                    })
            else:
                samples.append({
                    'sample_idx': len(samples), 'seg_idx': seg_i, 'alpha': round(alpha, 6),
                    'is_waypoint': is_wp_end, 'waypoint_idx': (seg_i + 1) if is_wp_end else None,
                    'q_rad': q_cur, 'spheres_w': sph_cur,
                    'swept_pad_m': np.zeros((sph_model.num_spheres,), dtype=np.float64),
                })
            prev_q, prev_sph = q_cur, sph_cur
    return samples, sph_model


def _classify_sphere_states_exclusive(ev: Mapping[str, Any]) -> np.ndarray:
    """将每个球体划分入 5 个互斥状态（总和严格等于球数，保证同分母迁移表精确加和）。"""
    n = len(ev['vol_known_free'])
    labels = np.full(n, 'known_free', dtype=object)
    # 优先级从高到低：冲突 > 不一致/扫掠 > 图内未知 > 图外 > 已知自由
    labels[ev['vol_out_of_bounds']] = 'out_of_bounds'
    labels[ev['vol_unknown_in_bounds']] = 'unknown_in_bounds'
    labels[ev['vol_map_inconsistent'] | ev['vol_swept_envelope_risk']] = 'map_inconsistent_or_swept'
    labels[ev['vol_direct_overlap']] = 'confirmed_conflict'
    return labels


def compute_paired_same_point_transitions(
    *,
    q_traj_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    pregrasp_opening_m: float,
    grid_1v: UniformESDFGrid,
    grid_2v: UniformESDFGrid,
    verifier_cfg: PregraspSafetyVerifierConfig,
) -> dict[str, Any]:
    """冻结同一条单视轨迹的全部连续细分球点，在 B2 单视与 B2 双视图上做同分母同点状态迁移统计。"""
    samples, sph_model = _subdivide_trajectory_spheres_like_verifier(
        q_traj_rad, base_pose_w, pregrasp_opening_m, verifier_cfg,
    )
    cred_1v = audit_esdf_local_credibility(grid_1v)
    cred_2v = audit_esdf_local_credibility(grid_2v)

    parts_extended = (*PART_NAMES, 'task_zone', 'all_parts')
    part_indices = {
        p: np.array([i for i, sp in enumerate(sph_model.sphere_parts) if sp == p], dtype=np.int32)
        for p in PART_NAMES
    }
    part_indices['task_zone'] = np.concatenate([part_indices['fingers'], part_indices['wrist']])
    part_indices['all_parts'] = np.arange(sph_model.num_spheres, dtype=np.int32)

    counts_1v = {p: {st: 0 for st in SPHERE_STATES} for p in parts_extended}
    counts_2v = {p: {st: 0 for st in SPHERE_STATES} for p in parts_extended}
    trans_mat = {
        p: {f'{s1}->{s2}': 0 for s1 in SPHERE_STATES for s2 in SPHERE_STATES}
        for p in parts_extended
    }
    # 同时记录与 verify_pregrasp_trajectory 同口径的非互斥原始布尔计数（用于交叉核对！）
    raw_flags_1v = {p: {k: 0 for k in ('total', 'free', 'conflict', 'inconsistent', 'swept', 'unknown', 'oob')} for p in PART_NAMES}
    raw_flags_2v = {p: {k: 0 for k in ('total', 'free', 'conflict', 'inconsistent', 'swept', 'unknown', 'oob')} for p in PART_NAMES}
    newly_discovered_obstacles: list[dict[str, Any]] = []
    degradation_examples: list[dict[str, Any]] = []

    for samp in samples:
        sph_w = samp['spheres_w']
        pad_m = samp['swept_pad_m']
        ev1 = evaluate_spheres_against_esdf_volume(
            grid_1v, sph_w[:, :3], sph_w[:, 3], swept_pad_m=pad_m,
            min_clearance_m=verifier_cfg.env_esdf_clearance_m, credibility_audit=cred_1v,
        )
        ev2 = evaluate_spheres_against_esdf_volume(
            grid_2v, sph_w[:, :3], sph_w[:, 3], swept_pad_m=pad_m,
            min_clearance_m=verifier_cfg.env_esdf_clearance_m, credibility_audit=cred_2v,
        )
        s1_arr = _classify_sphere_states_exclusive(ev1)
        s2_arr = _classify_sphere_states_exclusive(ev2)

        for p in PART_NAMES:
            idxs = part_indices[p]
            for raw_d, ev in ((raw_flags_1v[p], ev1), (raw_flags_2v[p], ev2)):
                raw_d['total'] += int(len(idxs))
                raw_d['free'] += int(ev['vol_known_free'][idxs].sum())
                raw_d['conflict'] += int(ev['vol_direct_overlap'][idxs].sum())
                raw_d['inconsistent'] += int(ev['vol_map_inconsistent'][idxs].sum())
                raw_d['swept'] += int(ev['vol_swept_envelope_risk'][idxs].sum())
                raw_d['unknown'] += int(ev['vol_unknown_in_bounds'][idxs].sum())
                raw_d['oob'] += int(ev['vol_out_of_bounds'][idxs].sum())

        for p in parts_extended:
            for ii in part_indices[p]:
                a = str(s1_arr[ii])
                b = str(s2_arr[ii])
                counts_1v[p][a] += 1
                counts_2v[p][b] += 1
                trans_mat[p][f'{a}->{b}'] += 1

        for ii in range(sph_model.num_spheres):
            a = str(s1_arr[ii])
            b = str(s2_arr[ii])
            if a != 'confirmed_conflict' and b == 'confirmed_conflict' and len(newly_discovered_obstacles) < 20:
                newly_discovered_obstacles.append({
                    'sample_idx': samp['sample_idx'],
                    'seg_idx': samp['seg_idx'],
                    'alpha': samp['alpha'],
                    'part': sph_model.sphere_parts[ii],
                    'link': sph_model.sphere_link_names[ii],
                    'sphere_idx': ii,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[ii, :3]],
                    'transition': f'{a}->{b}',
                    'source_2v': ev2['collision_evidence_source'][ii],
                })
            elif a == 'known_free' and b != 'known_free' and len(degradation_examples) < 20:
                degradation_examples.append({
                    'sample_idx': samp['sample_idx'],
                    'seg_idx': samp['seg_idx'],
                    'alpha': samp['alpha'],
                    'part': sph_model.sphere_parts[ii],
                    'link': sph_model.sphere_link_names[ii],
                    'sphere_idx': ii,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[ii, :3]],
                    'transition': f'{a}->{b}',
                })

    by_part_summary: dict[str, Any] = {}
    for p in parts_extended:
        denom = int(sum(counts_1v[p].values()))
        denom_2v = int(sum(counts_2v[p].values()))
        if denom != denom_2v:
            raise ValueError(f'Paired same-point denominator mismatch on {p}: 1v={denom} vs 2v={denom_2v}')
        tm = trans_mat[p]
        by_part_summary[p] = {
            'n_checks_denominator': denom,
            'exclusive_counts_1v': counts_1v[p],
            'exclusive_counts_2v': counts_2v[p],
            'delta_2v_minus_1v': {st: counts_2v[p][st] - counts_1v[p][st] for st in SPHERE_STATES},
            'gains': {
                'unknown_to_free': tm['unknown_in_bounds->known_free'],
                'inconsistent_or_swept_to_free': tm['map_inconsistent_or_swept->known_free'],
                'oob_to_free': tm['out_of_bounds->known_free'],
                'unknown_to_inconsistent_or_swept': tm['unknown_in_bounds->map_inconsistent_or_swept'],
            },
            'newly_discovered_obstacles': {
                'unknown_to_conflict': tm['unknown_in_bounds->confirmed_conflict'],
                'free_to_conflict': tm['known_free->confirmed_conflict'],
                'inconsistent_or_swept_to_conflict': tm['map_inconsistent_or_swept->confirmed_conflict'],
                'total_new_conflicts': (
                    tm['unknown_in_bounds->confirmed_conflict']
                    + tm['known_free->confirmed_conflict']
                    + tm['map_inconsistent_or_swept->confirmed_conflict']
                    + tm['out_of_bounds->confirmed_conflict']
                ),
            },
            'degradations_from_free': {
                'free_to_unknown': tm['known_free->unknown_in_bounds'],
                'free_to_inconsistent_or_swept': tm['known_free->map_inconsistent_or_swept'],
                'free_to_conflict': tm['known_free->confirmed_conflict'],
                'free_to_oob': tm['known_free->out_of_bounds'],
                'total_free_degradations': (
                    tm['known_free->unknown_in_bounds']
                    + tm['known_free->map_inconsistent_or_swept']
                    + tm['known_free->confirmed_conflict']
                    + tm['known_free->out_of_bounds']
                ),
            },
            'full_transition_matrix': dict(tm),
            'nonzero_transitions': {k: v for k, v in tm.items() if v > 0},
        }

    return {
        'n_subdivided_samples': len(samples),
        'n_spheres_per_sample': sph_model.num_spheres,
        'total_sphere_checks_denominator': len(samples) * sph_model.num_spheres,
        'by_part': by_part_summary,
        'raw_nonexclusive_flags_1v': raw_flags_1v,
        'raw_nonexclusive_flags_2v': raw_flags_2v,
        'newly_discovered_obstacles_samples': newly_discovered_obstacles,
        'degradation_from_free_samples': degradation_examples,
    }


def validate_paired_transition_consistency(
    trans: Mapping[str, Any],
    ver_1v: Mapping[str, Any],
    ver_2v: Mapping[str, Any],
) -> dict[str, Any]:
    """运行时显式统计一致性硬核验（不使用 assert，在 python3 -O 下同样强制生效）。

    核对：
    1. 两图四个部位的全部 7 项原始非互斥布尔标志计数（total/free/conflict/inconsistent/swept/unknown/oob）
       与 verify_pregrasp_trajectory 的 by_part_continuous 严格一致；
    2. 互斥 5×5 状态转移矩阵的每一行和 == 1v 计数、每一列和 == 2v 计数、总和 == 分母；
    3. task_zone == fingers + wrist，all_parts == 四部位之和 == n_subdivided_samples * n_spheres_per_sample。
    """
    errors: list[str] = []
    n_samp = int(trans['n_subdivided_samples'])
    n_sph = int(trans['n_spheres_per_sample'])
    tot_den = int(trans['total_sphere_checks_denominator'])
    if n_samp * n_sph != tot_den:
        errors.append(f'total_denominator_product_mismatch({n_samp}*{n_sph}!={tot_den})')

    by_part = trans['by_part']
    parts_ext = (*PART_NAMES, 'task_zone', 'all_parts')
    for p in parts_ext:
        if p not in by_part:
            errors.append(f'missing_part_summary({p})')
            continue
        bp = by_part[p]
        den = int(bp['n_checks_denominator'])
        c1 = bp['exclusive_counts_1v']
        c2 = bp['exclusive_counts_2v']
        delta = bp['delta_2v_minus_1v']
        tm = bp.get('full_transition_matrix')
        if not isinstance(tm, Mapping):
            errors.append(f'missing_full_transition_matrix({p})')
            continue
        s1_sum = sum(int(c1[st]) for st in SPHERE_STATES)
        s2_sum = sum(int(c2[st]) for st in SPHERE_STATES)
        if s1_sum != den:
            errors.append(f'exclusive_1v_sum_mismatch({p}:{s1_sum}!={den})')
        if s2_sum != den:
            errors.append(f'exclusive_2v_sum_mismatch({p}:{s2_sum}!={den})')
        for st in SPHERE_STATES:
            if int(delta[st]) != int(c2[st]) - int(c1[st]):
                errors.append(f'delta_mismatch({p}.{st}:{delta[st]}!={c2[st]}-{c1[st]})')
        tm_total = 0
        for s1 in SPHERE_STATES:
            row_sum = 0
            for s2 in SPHERE_STATES:
                k = f'{s1}->{s2}'
                if k not in tm:
                    errors.append(f'missing_transition_cell({p}:{k})')
                    continue
                val = int(tm[k])
                if val < 0:
                    errors.append(f'negative_transition_cell({p}:{k}={val})')
                row_sum += val
                tm_total += val
            if row_sum != int(c1[s1]):
                errors.append(f'transition_row_sum_mismatch({p}.{s1}:{row_sum}!={c1[s1]})')
        for s2 in SPHERE_STATES:
            col_sum = sum(int(tm.get(f'{s1}->{s2}', 0)) for s1 in SPHERE_STATES)
            if col_sum != int(c2[s2]):
                errors.append(f'transition_col_sum_mismatch({p}.{s2}:{col_sum}!={c2[s2]})')
        if tm_total != den:
            errors.append(f'transition_total_mismatch({p}:{tm_total}!={den})')

    if all(p in by_part for p in parts_ext):
        tz_den = int(by_part['fingers']['n_checks_denominator']) + int(by_part['wrist']['n_checks_denominator'])
        if int(by_part['task_zone']['n_checks_denominator']) != tz_den:
            errors.append(f"task_zone_denominator_mismatch({by_part['task_zone']['n_checks_denominator']}!={tz_den})")
        all_den = sum(int(by_part[p]['n_checks_denominator']) for p in PART_NAMES)
        if int(by_part['all_parts']['n_checks_denominator']) != all_den or all_den != tot_den:
            errors.append(f"all_parts_denominator_mismatch({by_part['all_parts']['n_checks_denominator']} vs {all_den} vs {tot_den})")
        for st in SPHERE_STATES:
            for ckey in ('exclusive_counts_1v', 'exclusive_counts_2v'):
                tz_c = int(by_part['fingers'][ckey][st]) + int(by_part['wrist'][ckey][st])
                if int(by_part['task_zone'][ckey][st]) != tz_c:
                    errors.append(f'task_zone_{ckey}_mismatch({st})')
                all_c = sum(int(by_part[p][ckey][st]) for p in PART_NAMES)
                if int(by_part['all_parts'][ckey][st]) != all_c:
                    errors.append(f'all_parts_{ckey}_mismatch({st})')

    raw_flag_pairs = (
        ('total', 'n_checks_total'),
        ('free', 'vol_known_free'),
        ('conflict', 'vol_direct_overlap'),
        ('inconsistent', 'vol_map_inconsistent'),
        ('swept', 'vol_swept_envelope_risk'),
        ('unknown', 'vol_unknown_in_bounds'),
        ('oob', 'vol_out_of_bounds'),
    )
    for tag_lbl, raw_map, ver_obj in (
        ('1v', trans['raw_nonexclusive_flags_1v'], ver_1v),
        ('2v', trans['raw_nonexclusive_flags_2v'], ver_2v),
    ):
        vp = ver_obj['by_part_continuous']
        for p in PART_NAMES:
            for rk, vk in raw_flag_pairs:
                rv = int(raw_map[p][rk])
                vv = int(vp[p][vk])
                if rv != vv:
                    errors.append(f'raw_flag_mismatch({tag_lbl}.{p}.{rk}={rv}!=verifier.{vk}={vv})')

    if errors:
        raise ValueError(f'Paired transition consistency check FAILED ({len(errors)} errors): ' + '; '.join(errors[:8]))
    return {
        'consistency_verified': True,
        'checked_under_runtime_non_assert': True,
        'checked_parts': list(parts_ext),
        'checked_raw_flags_per_part_per_map': [rk for rk, _ in raw_flag_pairs],
        'total_sphere_checks_denominator': tot_den,
    }


def run_stage_verify(out_dir: Path, *, stage_timings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """18C-Verify（纯 CPU）：全量核验帧身份、严格锁定首条单视成功轨、检查来源与运行期统计一致性。"""
    t0 = time.perf_counter()
    rep_18b = _load_18b_report(out_dir)
    capture_audit = audit_18b_capture_for_18c(out_dir, rep_18b)
    if not capture_audit['formal_18c_allowed']:
        raise RuntimeError(
            f"Refusing 18C verify: 18B capture audit blocked ({capture_audit['status']}: {capture_audit['block_reason']})"
        )
    frame_trust = capture_audit['per_frame_trust']
    seg_doc = json.loads((out_dir / '18c/seg/18c_fresh_seg_summary.json').read_text(encoding='utf-8'))
    prep_doc = json.loads((out_dir / '18c/18c_prepare_summary.json').read_text(encoding='utf-8'))
    maps_doc = json.loads((out_dir / '18c/maps/b2_nvblox/b2_nvblox_maps_report.json').read_text(encoding='utf-8'))
    plan_doc = json.loads((out_dir / '18c/18c_fresh_planning_report.json').read_text(encoding='utf-8'))
    static_shapes = build_static_fixture_shapes(get_scene_cfg(C06_SCENE_NAME))

    rf_cfg_strict = RobotBodyFilterConfig(
        allow_inferred_opening_exclusion=False,
        allow_wrist_rigid_fallback_on_base_drift=False,
    )
    v_cfg_req = PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR)
    v_cfg_decl = PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED)

    def _load_frame_and_pred(tag: str) -> dict[str, Any]:
        ft = frame_trust[tag]
        seg_r = seg_doc['records'][tag]
        raw_abs = _resolve_under(out_dir, ft['npz_file'])
        pred_abs = _resolve_under(out_dir, seg_r['pred_npz_rel'])
        fr = load_replay_frame_readonly(raw_abs, view_name=ft['pose_name'], frame_id=ft['frame_id'], require_synchronized_frame=True)
        pred = load_prediction_npz_readonly(pred_abs)
        exp_src = str(raw_abs.relative_to(ROOT)) if raw_abs.is_relative_to(ROOT) else str(raw_abs)
        return {'frame': fr, 'prediction': pred, 'expected_source_file': exp_src}

    group_verifications: dict[str, Any] = {}
    first_1v_selection: dict[str, Any] = {'category': 'group_disabled', 'eligible_for_paired': False}

    for group_key, map_key, tags in (
        ('single_view_F1', 'B2_1v_F1_filtered', ('F1',)),
        ('dual_view_O_F1', 'B2_2v_O_F1_filtered', ('O', 'F1')),
    ):
        im = json.loads((out_dir / f'18c/inputs/{group_key}_pred_input.json').read_text(encoding='utf-8'))
        pl_g = (plan_doc.get('groups') or {}).get(group_key) or {}
        m_info = (maps_doc.get('maps') or {}).get(map_key) or {}
        if not im.get('perception_ready', False) or pl_g.get('skipped', True):
            group_verifications[group_key] = {
                'status': 'not_tested_group_disabled',
                'perception_ready': bool(im.get('perception_ready', False)),
                'stopped_reason': im.get('stopped_reason') or pl_g.get('reason'),
                'map_built': bool(m_info.get('built', False)),
                'n_plan_success': 0,
                'candidate_status_breakdown': {},
                'trajectories': [],
            }
            continue

        map_p = _resolve_under(out_dir, m_info['grid_file'])
        frame_inputs = [_load_frame_and_pred(t) for t in tags]
        trajs_to_ver: list[dict[str, Any]] = []
        cand_outcomes: list[dict[str, Any]] = []
        first_planned_in_order: dict[str, Any] | None = None

        for orig_idx, crow in enumerate(pl_g.get('candidates', [])):
            cid = str(crow['candidate_id'])
            plan_ok = bool((crow.get('plan') or {}).get('success', False))
            tfile = crow.get('trajectory_file')
            if not plan_ok:
                cand_outcomes.append({
                    'orig_order_idx': orig_idx,
                    'candidate_id': cid,
                    'outcome': 'plan_failed',
                    'reason': (crow.get('plan') or {}).get('reason', 'plan_failed'),
                })
                continue
            tpath = _resolve_under(out_dir, tfile) if tfile else None
            if (not tfile) or (tpath is None) or (not tpath.is_file()):
                out_item = {
                    'orig_order_idx': orig_idx,
                    'candidate_id': cid,
                    'outcome': 'missing_file',
                    'reason': f'planned_trajectory_file_missing({tfile!r})',
                }
                cand_outcomes.append(out_item)
                if first_planned_in_order is None:
                    first_planned_in_order = out_item
                continue
            tr = load_saved_trajectory_readonly(tpath)
            tid = f'{group_key}__{cid}'
            tspec = {
                'trajectory_id': tid,
                'map_key': map_key,
                'trajectory': tr,
                'planner_success': True,
                'expected_candidate_id': cid,
                'expected_candidate_source_method': 'edgegrasp_std',
                'expected_eef_pregrasp_pos_w': crow['eef_pregrasp_pos_w'],
                'expected_eef_R_w': crow['eef_R_w'],
                'expected_pregrasp_opening_m': crow['pregrasp_opening_mm'] / 1000.0,
            }
            trajs_to_ver.append(tspec)
            out_item = {
                'orig_order_idx': orig_idx,
                'candidate_id': cid,
                'trajectory_id': tid,
                'outcome': 'planned_with_file',
                'tspec': tspec,
            }
            cand_outcomes.append(out_item)
            if first_planned_in_order is None:
                first_planned_in_order = out_item

        replay_res = run_single_scene_offline_replay(
            scene_id=f'exp18c_{group_key}',
            target_class=C06_TARGET_CLASS,
            expected_match_mode='broad',
            frame_inputs=frame_inputs,
            static_fixture_shapes=static_shapes,
            floor_z_m=C06_FLOOR_Z_M,
            gripper_state=GripperCaptureState(source='unknown', opening_m=None),
            robot_filter_config=rf_cfg_strict,
            esdf_maps={map_key: map_p},
            predicted_target_proxy=im['predicted_target_proxy'],
            trajectories_to_verify=trajs_to_ver,
            verifier_config=v_cfg_req,
        )

        g_obj = load_esdf_grid_npz(map_p)
        f1_fr = frame_inputs[-1]['frame']
        taskzone_decl = {}
        for tspec in trajs_to_ver:
            v_decl = verify_pregrasp_trajectory(
                q_traj_rad=tspec['trajectory']['q_traj_rad'],
                base_pose_w=f1_fr['base_pose_w'],
                pregrasp_opening_m=tspec['trajectory']['pregrasp_opening_m'],
                esdf_grid=g_obj,
                static_fixture_shapes=static_shapes,
                predicted_target_proxy=im['predicted_target_proxy'],
                q_start_expected_rad=f1_fr['q_view_actual'],
                bound_perception_record=replay_res['per_frame'][-1]['bound_record'],
                config=v_cfg_decl,
            )
            taskzone_decl[tspec['trajectory_id']] = {
                'overall_status': v_decl.get('overall_status'),
                'allow_offline_pregrasp_pass': bool(v_decl.get('allow_offline_pregrasp_pass', False)),
                'evidence_subcategories': v_decl.get('evidence_subcategories'),
                'first_task_zone_insufficient': v_decl.get('first_task_zone_insufficient_evidence'),
            }

        compact_trajs = []
        replay_by_tid: dict[str, dict[str, Any]] = {}
        compact_by_tid: dict[str, dict[str, Any]] = {}
        for row in replay_res['trajectories']:
            v = row['verification']
            tid = row['trajectory_id']
            replay_by_tid[tid] = row
            c_entry = {
                'trajectory_id': tid,
                'map_key': row['map_key'],
                'map_version_hash': row['map_version_hash'],
                'planner_success': bool(row['planner_success']),
                'data_matched': bool(row['data_matched']),
                'match_status': row['provenance_match']['match_status'],
                'mismatch_reasons': row['provenance_match']['mismatch_reasons'],
                'independent_verification_status': row['independent_verification_status'],
                'allow_offline_pregrasp_pass': bool(row['allow_offline_pregrasp_pass']),
                'issue_categories': v.get('issue_categories'),
                'evidence_subcategories': v.get('evidence_subcategories'),
                'first_conflict': v.get('first_conflict'),
                'first_task_zone_insufficient': v.get('first_task_zone_insufficient_evidence'),
                'first_insufficient': v.get('first_insufficient_evidence'),
                'by_part_continuous': v.get('by_part_continuous'),
                'task_zone_declared_only': taskzone_decl.get(tid),
            }
            compact_trajs.append(c_entry)
            compact_by_tid[tid] = c_entry

        status_breakdown = {
            'plan_failed': 0,
            'missing_file': 0,
            'provenance_or_map_mismatch': 0,
            'confirmed_conflict': 0,
            'insufficient_evidence': 0,
            'limited_offline_pass': 0,
            'input_invalid': 0,
        }
        for oc in cand_outcomes:
            if oc['outcome'] == 'plan_failed':
                status_breakdown['plan_failed'] += 1
            elif oc['outcome'] == 'missing_file':
                status_breakdown['missing_file'] += 1
            else:
                cr = compact_by_tid[oc['trajectory_id']]
                if (not cr['data_matched']) or cr['match_status'] != 'FRESH_MATCHED' or cr['map_version_hash'] != g_obj.map_version_hash():
                    status_breakdown['provenance_or_map_mismatch'] += 1
                else:
                    vs = str(cr['independent_verification_status'])
                    if vs == STATUS_CONFIRMED_CONFLICT:
                        status_breakdown['confirmed_conflict'] += 1
                    elif vs == STATUS_INSUFFICIENT_EVIDENCE:
                        status_breakdown['insufficient_evidence'] += 1
                    elif vs == STATUS_LIMITED_OFFLINE_PASS:
                        status_breakdown['limited_offline_pass'] += 1
                    else:
                        status_breakdown['input_invalid'] += 1

        if group_key == 'single_view_F1':
            if first_planned_in_order is None:
                first_1v_selection = {
                    'category': 'plan_failed',
                    'eligible_for_paired': False,
                    'reason': 'single_view_F1 produced 0 planned candidates.',
                }
            elif first_planned_in_order['outcome'] == 'missing_file':
                first_1v_selection = {
                    'category': 'missing_file',
                    'eligible_for_paired': False,
                    'candidate_id': first_planned_in_order['candidate_id'],
                    'orig_order_idx': first_planned_in_order['orig_order_idx'],
                    'reason': first_planned_in_order['reason'],
                }
            else:
                tid0 = first_planned_in_order['trajectory_id']
                row0 = replay_by_tid[tid0]
                crow0 = compact_by_tid[tid0]
                map_matched_0 = (row0['map_version_hash'] == g_obj.map_version_hash())
                prov_ok_0 = bool(row0['data_matched'] and crow0['match_status'] == 'FRESH_MATCHED' and map_matched_0)
                if not prov_ok_0:
                    first_1v_selection = {
                        'category': 'provenance_or_map_mismatch',
                        'eligible_for_paired': False,
                        'trajectory_id': tid0,
                        'candidate_id': first_planned_in_order['candidate_id'],
                        'orig_order_idx': first_planned_in_order['orig_order_idx'],
                        'match_status': crow0['match_status'],
                        'mismatch_reasons': list(crow0['mismatch_reasons']) + (
                            [] if map_matched_0 else [f"map_hash_mismatch({row0['map_version_hash']}!={g_obj.map_version_hash()})"]
                        ),
                        'reason': (
                            f"First planned single-view trajectory ({first_planned_in_order['candidate_id']}) "
                            f"failed provenance/map match ({crow0['match_status']}); refusing to skip to next candidate."
                        ),
                    }
                else:
                    first_1v_selection = {
                        'category': 'eligible_fresh_matched',
                        'eligible_for_paired': True,
                        'trajectory_id': tid0,
                        'candidate_id': first_planned_in_order['candidate_id'],
                        'orig_order_idx': first_planned_in_order['orig_order_idx'],
                        'trajectory': first_planned_in_order['tspec']['trajectory'],
                        'base_pose_w': f1_fr['base_pose_w'],
                        'q_start_expected_rad': f1_fr['q_view_actual'],
                        'predicted_target_proxy': im['predicted_target_proxy'],
                        'bound_record_f1': replay_res['per_frame'][-1]['bound_record'],
                        'ver_on_1v_full': row0['verification'],
                        'ver_on_1v_row': crow0,
                    }

        if not compact_trajs and status_breakdown['missing_file'] > 0:
            g_status = 'completed_planned_files_missing'
        elif not compact_trajs:
            g_status = 'completed_no_plan_found'
        elif not all(r['data_matched'] for r in compact_trajs):
            g_status = 'completed_with_provenance_or_map_mismatch'
        else:
            g_status = 'completed_with_plan'

        group_verifications[group_key] = {
            'status': g_status,
            'perception_ready': True,
            'map_built': True,
            'map_key': map_key,
            'map_version_hash': g_obj.map_version_hash(),
            'map_observed_voxels': int(g_obj.observed_mask.sum()),
            'map_credibility_summary': audit_esdf_local_credibility(g_obj)['summary'],
            'n_candidates': int(pl_g.get('n_candidates', 0)),
            'n_ik_success': int(pl_g.get('n_ik_success', 0)),
            'n_plan_success': int(pl_g.get('n_plan_success', 0)),
            'first_planned_candidate_id': first_planned_in_order['candidate_id'] if first_planned_in_order else None,
            'all_planned_data_matched': all(r['data_matched'] for r in compact_trajs) if compact_trajs else None,
            'candidate_status_breakdown': status_breakdown,
            'trajectories': compact_trajs,
        }

    # --- 核心配对对照：严格固定原候选顺序首条规划成功且来源合格的单视轨迹（绝不偷偷跳至下一条） ---
    b1_info = (maps_doc.get('maps') or {}).get('B2_1v_F1_filtered') or {}
    b2_info = (maps_doc.get('maps') or {}).get('B2_2v_O_F1_filtered') or {}
    if not first_1v_selection.get('eligible_for_paired', False):
        cat = first_1v_selection.get('category', 'plan_failed')
        status_map = {
            'plan_failed': 'not_tested_no_single_view_planned_trajectory',
            'missing_file': 'not_tested_first_planned_trajectory_missing_file',
            'provenance_or_map_mismatch': 'invalid_first_planned_provenance_or_map_mismatch',
            'group_disabled': 'not_tested_single_view_group_disabled',
        }
        paired_comp = {
            'status': status_map.get(cat, f'not_tested_{cat}'),
            'failure_category': cat,
            'cross_map_diagnostic_only': True,
            'frozen_candidate_id': first_1v_selection.get('candidate_id'),
            'frozen_trajectory_id': first_1v_selection.get('trajectory_id'),
            'mismatch_reasons': first_1v_selection.get('mismatch_reasons', []),
            'reason': first_1v_selection.get('reason', 'First single-view planned trajectory ineligible for pairing.'),
        }
    elif not (b1_info.get('built') and b2_info.get('built')):
        paired_comp = {
            'status': 'not_tested_dual_view_map_unavailable',
            'failure_category': 'dual_view_map_unavailable',
            'cross_map_diagnostic_only': True,
            'frozen_candidate_id': first_1v_selection.get('candidate_id'),
            'frozen_trajectory_id': first_1v_selection.get('trajectory_id'),
            'reason': f"B2_2v_O_F1_filtered not built ({b2_info.get('reason')}); single_view_F1 completed independently.",
        }
    else:
        g1 = load_esdf_grid_npz(_resolve_under(out_dir, b1_info['grid_file']))
        g2 = load_esdf_grid_npz(_resolve_under(out_dir, b2_info['grid_file']))
        tr_frozen = first_1v_selection['trajectory']
        ver_2v_cross = verify_pregrasp_trajectory(
            q_traj_rad=tr_frozen['q_traj_rad'],
            base_pose_w=first_1v_selection['base_pose_w'],
            pregrasp_opening_m=tr_frozen['pregrasp_opening_m'],
            esdf_grid=g2,
            static_fixture_shapes=static_shapes,
            predicted_target_proxy=first_1v_selection['predicted_target_proxy'],
            q_start_expected_rad=first_1v_selection['q_start_expected_rad'],
            bound_perception_record=first_1v_selection['bound_record_f1'],
            config=v_cfg_req,
        )
        ver_2v_cross_decl = verify_pregrasp_trajectory(
            q_traj_rad=tr_frozen['q_traj_rad'],
            base_pose_w=first_1v_selection['base_pose_w'],
            pregrasp_opening_m=tr_frozen['pregrasp_opening_m'],
            esdf_grid=g2,
            static_fixture_shapes=static_shapes,
            predicted_target_proxy=first_1v_selection['predicted_target_proxy'],
            q_start_expected_rad=first_1v_selection['q_start_expected_rad'],
            bound_perception_record=first_1v_selection['bound_record_f1'],
            config=v_cfg_decl,
        )
        trans = compute_paired_same_point_transitions(
            q_traj_rad=tr_frozen['q_traj_rad'],
            base_pose_w=first_1v_selection['base_pose_w'],
            pregrasp_opening_m=tr_frozen['pregrasp_opening_m'],
            grid_1v=g1,
            grid_2v=g2,
            verifier_cfg=v_cfg_req,
        )
        v1_full = first_1v_selection['ver_on_1v_full']
        consistency_check = validate_paired_transition_consistency(trans, v1_full, ver_2v_cross)

        paired_comp = {
            'status': 'completed',
            'failure_category': None,
            'single_view_provenance_matched': True,
            'cross_map_diagnostic_only': True,
            'cross_map_data_matched': False,
            'cross_map_note': (
                'Fixed provenance-matched single-view trajectory evaluated on B2_2v_O_F1_filtered is strictly '
                'cross-map diagnostic (by design map hash differs from original 1v map; does not replace independent 2v replanning).'
            ),
            'frozen_trajectory_id': first_1v_selection['trajectory_id'],
            'frozen_candidate_id': first_1v_selection['candidate_id'],
            'frozen_orig_order_idx': first_1v_selection['orig_order_idx'],
            'frozen_trajectory_file_sha256': tr_frozen['file_sha256'],
            'frozen_pregrasp_opening_mm': round(float(tr_frozen['pregrasp_opening_m']) * 1000.0, 2),
            'map_1v_hash': g1.map_version_hash(),
            'map_2v_hash': g2.map_version_hash(),
            'consistency_check': consistency_check,
            'verdict_on_1v': {
                'overall_status': v1_full['overall_status'],
                'allow_offline_pregrasp_pass': bool(v1_full['allow_offline_pregrasp_pass']),
                'issue_categories': v1_full['issue_categories'],
                'evidence_subcategories': v1_full['evidence_subcategories'],
                'first_conflict': v1_full['first_conflict'],
                'first_task_zone_insufficient': v1_full['first_task_zone_insufficient_evidence'],
                'first_insufficient': v1_full['first_insufficient_evidence'],
                'by_part_continuous': v1_full['by_part_continuous'],
            },
            'verdict_on_2v_cross_diag': {
                'overall_status': ver_2v_cross['overall_status'],
                'allow_offline_pregrasp_pass': bool(ver_2v_cross['allow_offline_pregrasp_pass']),
                'issue_categories': ver_2v_cross['issue_categories'],
                'evidence_subcategories': ver_2v_cross['evidence_subcategories'],
                'first_conflict': ver_2v_cross['first_conflict'],
                'first_task_zone_insufficient': ver_2v_cross['first_task_zone_insufficient_evidence'],
                'first_insufficient': ver_2v_cross['first_insufficient_evidence'],
                'by_part_continuous': ver_2v_cross['by_part_continuous'],
                'task_zone_declared_only_status': ver_2v_cross_decl['overall_status'],
                'task_zone_declared_only_first_insuff': ver_2v_cross_decl['first_task_zone_insufficient_evidence'],
            },
            'same_point_transitions': trans,
        }

    final_report = {
        'schema': 'exp18c_single_vs_dual_report_v3',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'eligible_for_physical_submission': False,
        'mock_stub_interface_test_only': bool(seg_doc.get('mock_stub_interface_test_only', False)),
        'observation_summary': {
            '18b_status': rep_18b.get('status'),
            '18b_aborted': bool(rep_18b.get('aborted', False)),
            '18b_all_three_frames_trusted': bool(rep_18b.get('all_three_frames_trusted', False)),
            'capture_run_id': rep_18b.get('capture_run_id'),
            'capture_audit_status': capture_audit['status'],
            'o_capture_status': capture_audit['o_capture_status'],
            'o_detection_status': prep_doc.get('o_detection_status'),
            'f0_to_f1_return_drift': rep_18b.get('f0_to_f1_return_drift'),
            'per_frame_trust': frame_trust,
        },
        'target_detection_and_identity': {
            'O': (seg_doc.get('records') or {}).get('O'),
            'F1': (seg_doc.get('records') or {}).get('F1'),
            'prepare_per_frame': prep_doc.get('per_frame'),
            'multiview_identity': prep_doc.get('multiview_identity'),
        },
        'single_view_F1': group_verifications['single_view_F1'],
        'dual_view_O_F1': group_verifications['dual_view_O_F1'],
        'paired_same_point_comparison': paired_comp,
        'stage_timings_s': dict(stage_timings or {}),
    }
    out_p = out_dir / '18c/18c_single_vs_dual_report.json'
    out_p.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(
        f"[18C-Verify] 1v={group_verifications['single_view_F1']['status']} "
        f"| 2v={group_verifications['dual_view_O_F1']['status']} "
        f"| paired={paired_comp['status']} | wall={final_report['elapsed_s']}s",
        flush=True,
    )
    return final_report


def run_stage_viz(out_dir: Path) -> Path:
    """18C-Viz：生成标出视角、过滤区域、同分母证据对比与首阻位置的 4 面板中文对比图。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk_candidates = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'SimHei']
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((f for f in cjk_candidates if f in available), 'DejaVu Sans')
    plt.rcParams['font.sans-serif'] = [chosen_font, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    rep_18c = json.loads((out_dir / '18c/18c_single_vs_dual_report.json').read_text(encoding='utf-8'))
    rep_18b = _load_18b_report(out_dir)
    frame_trust = rep_18c['observation_summary']['per_frame_trust']
    seg_recs = rep_18c['target_detection_and_identity']
    paired = rep_18c['paired_same_point_comparison']
    is_mock = bool(rep_18c.get('mock_stub_interface_test_only', False))

    fig = plt.figure(figsize=(16.0, 10.6), dpi=160)
    fig.patch.set_facecolor('#FFFFFF')
    title_prefix = '[MOCK 接口测试] ' if is_mock else ''
    fig.suptitle(
        f'{title_prefix}exp18 C06 同步多视角实采与单视 [F1] vs 双视 [O, F1] 安全证据对比',
        fontsize=14.5, fontweight='bold', y=0.98,
    )

    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.24, left=0.055, right=0.965, top=0.92, bottom=0.07)

    # Panel A (top-left): Side-by-side O and F1 RGB with YOLOE mask (green) and 16A robot filter (red)
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.08)
    for col_i, tag in enumerate(('O', 'F1')):
        ax = fig.add_subplot(gs_a[0, col_i])
        ft = frame_trust.get(tag) or {}
        if ft.get('trusted') and ft.get('npz_file'):
            fr = load_replay_frame_readonly(
                _resolve_under(out_dir, ft['npz_file']),
                view_name=ft['pose_name'], frame_id=ft['frame_id'], require_synchronized_frame=True,
            )
            img = fr['rgb'].copy().astype(np.float32)
            srec = seg_recs.get(tag) or {}
            pred_mask = None
            if not srec.get('skipped', True) and srec.get('pred_npz_rel'):
                pred = load_prediction_npz_readonly(_resolve_under(out_dir, srec['pred_npz_rel']))
                pred_mask = pred.get('pred_target_mask')
            rf_res = filter_robot_body_depth(
                depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'],
                T_world_optical=fr['T_world_optical'], base_pose_w=fr['base_pose_w'],
                q_arm_rad=fr['q_view_actual'], gripper_state=fr['derived_gripper_capture_state'],
                pred_target_mask=pred_mask,
                config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
            )
            if pred_mask is not None and pred_mask.any():
                img[pred_mask] = img[pred_mask] * 0.55 + np.array([30.0, 220.0, 60.0]) * 0.45
            rm = rf_res['robot_confirmed_mask']
            if rm.any():
                img[rm] = img[rm] * 0.35 + np.array([235.0, 45.0, 45.0]) * 0.65
            ax.imshow(np.clip(img, 0, 255).astype(np.uint8))
            st_lbl = srec.get('match_status', 'n/a')
            conf = srec.get('target_confidence', 0.0)
            rpx = rf_res['summary']['n_confirmed_robot_pixels']
            gap_mm = round(float(fr['derived_gripper_capture_state'].opening_m) * 1000.0, 1)
            ax.set_title(
                f"{tag}: {ft['pose_name']}\nYOLOE={st_lbl}({conf:.2f}) | 过滤={rpx}px | 开度={gap_mm}mm",
                fontsize=8.0, fontweight='bold',
            )
        else:
            ax.text(0.5, 0.5, f"{tag} 帧不可用\n({ft.get('reason', 'missing')})", ha='center', va='center', fontsize=10)
            ax.set_title(f'{tag} 视角缺失', fontsize=9.5, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])

    # Panel B (top-right): Same-denominator per-part evidence breakdown (1v vs 2v)
    ax_b = fig.add_subplot(gs[0, 1])
    if paired.get('status') == 'completed':
        trans = paired['same_point_transitions']['by_part']
        parts = ['fingers', 'wrist', 'arm_links', 'base']
        p_cn = [
            f"{cn}\n{en}\n(N={trans[p]['n_checks_denominator']})"
            for p, cn, en in (
                ('fingers', '双指', 'fingers'),
                ('wrist', '腕部', 'wrist'),
                ('arm_links', '后臂', 'arm_links'),
                ('base', '底盘', 'base'),
            )
        ]
        state_colors = {
            'known_free': ('#2ECC71', '可信自由'),
            'confirmed_conflict': ('#E74C3C', '确认冲突'),
            'map_inconsistent_or_swept': ('#F39C12', '不一致/扫掠'),
            'unknown_in_bounds': ('#5DADE2', '图内未知'),
            'out_of_bounds': ('#95A5A6', '局部图外'),
        }
        x = np.arange(len(parts))
        w = 0.34
        for offset, tag_key, suffix in ((-w / 2, 'exclusive_counts_1v', '1v'), (w / 2, 'exclusive_counts_2v', '2v')):
            bottoms = np.zeros(len(parts))
            for st_key in ('known_free', 'confirmed_conflict', 'map_inconsistent_or_swept', 'unknown_in_bounds', 'out_of_bounds'):
                vals = np.array([
                    100.0 * trans[p][tag_key][st_key] / max(1, trans[p]['n_checks_denominator'])
                    for p in parts
                ])
                col, lbl = state_colors[st_key]
                ax_b.bar(
                    x + offset, vals, width=w * 0.92, bottom=bottoms, color=col,
                    edgecolor='#FFFFFF', linewidth=0.6,
                    label=lbl if suffix == '1v' else None,
                )
                bottoms += vals
        for i, p in enumerate(parts):
            ax_b.text(x[i] - w / 2, 101.2, '1v', ha='center', va='bottom', fontsize=8.0, color='#34495E')
            ax_b.text(x[i] + w / 2, 101.2, '2v', ha='center', va='bottom', fontsize=8.0, color='#1A5276', fontweight='bold')
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(p_cn, fontsize=8.5)
        ax_b.set_ylim(0, 124)
        ax_b.set_ylabel('同分母球检查占比 (%)', fontsize=9.5)
        ax_b.set_title(
            f"B. 固定单视轨迹 ({paired['frozen_candidate_id']}) 分部位同分母证据对比 (左=1v, 右=2v)",
            fontsize=10.8, fontweight='bold',
        )
        ax_b.legend(loc='upper right', fontsize=8.0, ncol=3, framealpha=0.94)
        ax_b.grid(axis='y', alpha=0.25, linestyle='--')
    else:
        ax_b.axis('off')
        ax_b.text(
            0.5, 0.5,
            f"B. 固定单视轨迹同分母配对对照：未测试\n原因：{paired.get('status')}\n{paired.get('reason', '')}",
            ha='center', va='center', fontsize=10.5,
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#FEF9E7', edgecolor='#F39C12'),
        )

    # Panel C (bottom-left): Paired same-point transition counts (Gains vs New Obstacles vs Degradations)
    ax_c = fig.add_subplot(gs[1, 0])
    if paired.get('status') == 'completed':
        trans = paired['same_point_transitions']['by_part']
        parts = ['fingers', 'wrist', 'arm_links', 'base']
        p_cn = ['双指', '腕部', '后臂', '底盘']
        x = np.arange(len(parts))
        w = 0.20
        u2f = [trans[p]['gains']['unknown_to_free'] for p in parts]
        i2f = [trans[p]['gains']['inconsistent_or_swept_to_free'] for p in parts]
        new_c = [trans[p]['newly_discovered_obstacles']['total_new_conflicts'] for p in parts]
        deg_f = [trans[p]['degradations_from_free']['total_free_degradations'] for p in parts]
        b1 = ax_c.bar(x - 1.5 * w, u2f, width=w, color='#27AE60', label='未知 -> 可信自由 (增益)')
        b2 = ax_c.bar(x - 0.5 * w, i2f, width=w, color='#1ABC9C', label='不一致/扫掠 -> 可信自由 (修复)')
        b3 = ax_c.bar(x + 0.5 * w, new_c, width=w, color='#E74C3C', label='新发现冲突 (障碍揭示)')
        b4 = ax_c.bar(x + 1.5 * w, deg_f, width=w, color='#8E44AD', label='自由 -> 非自由 (反向退化)')
        for bars in (b1, b2, b3, b4):
            for bar in bars:
                h = int(bar.get_height())
                if h > 0:
                    ax_c.text(bar.get_x() + bar.get_width() / 2, h, str(h), ha='center', va='bottom', fontsize=8.0)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(p_cn, fontsize=9.8)
        ax_c.set_ylabel('同点状态迁移球次 (次)', fontsize=9.5)
        ax_c.set_title('C. 同一检查点在双视下的状态迁移（增益 vs 新障碍 vs 退化）', fontsize=10.8, fontweight='bold')
        ax_c.legend(loc='upper right', fontsize=8.2, framealpha=0.94)
        ax_c.grid(axis='y', alpha=0.28, linestyle='--')
    else:
        ax_c.axis('off')
        ax_c.text(
            0.5, 0.5,
            f"C. 同点迁移统计未生成\n单视状态：{rep_18c['single_view_F1']['status']}\n双视状态：{rep_18c['dual_view_O_F1']['status']}",
            ha='center', va='center', fontsize=10.2,
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#F8F9F9', edgecolor='#7F8C8D'),
        )

    # Panel D (bottom-right): Top-down XY map coverage + trajectory + first-blocker positions + summary box
    ax_d = fig.add_subplot(gs[1, 1])
    maps_doc_p = out_dir / '18c/maps/b2_nvblox/b2_nvblox_maps_report.json'
    maps_doc = json.loads(maps_doc_p.read_text(encoding='utf-8')) if maps_doc_p.is_file() else {'maps': {}}
    m1_info = (maps_doc.get('maps') or {}).get('B2_1v_F1_filtered') or {}
    m2_info = (maps_doc.get('maps') or {}).get('B2_2v_O_F1_filtered') or {}
    if m1_info.get('built'):
        g1 = load_esdf_grid_npz(_resolve_under(out_dir, m1_info['grid_file']))
        cen1 = g1.voxel_centers_in_frame()
        occ1 = g1.observed_mask.any(axis=2)
        xs1, ys1 = cen1[:, :, 0, 0][occ1], cen1[:, :, 0, 1][occ1]
        ax_d.scatter(xs1, ys1, s=6, c='#AED6F1', alpha=0.60, label='B2 单视已观测 XY 覆盖')
    if m2_info.get('built'):
        g2 = load_esdf_grid_npz(_resolve_under(out_dir, m2_info['grid_file']))
        cen2 = g2.voxel_centers_in_frame()
        occ2 = g2.observed_mask.any(axis=2)
        if m1_info.get('built'):
            new_xy = occ2 & (~occ1)
            ax_d.scatter(cen2[:, :, 0, 0][new_xy], cen2[:, :, 0, 1][new_xy], s=8, c='#2ECC71', alpha=0.80, label='双视新增 XY 观测覆盖')
        else:
            ax_d.scatter(cen2[:, :, 0, 0][occ2], cen2[:, :, 0, 1][occ2], s=6, c='#2ECC71', alpha=0.65, label='B2 双视已观测 XY 覆盖')

    # 标出单视/双视首阻位置
    if paired.get('status') == 'completed':
        for lbl, col, mk, blk in (
            ('1v 首阻', '#E74C3C', 'X', paired['verdict_on_1v'].get('first_task_zone_insufficient') or paired['verdict_on_1v'].get('first_conflict')),
            ('2v 首阻', '#8E44AD', 'D', paired['verdict_on_2v_cross_diag'].get('first_task_zone_insufficient') or paired['verdict_on_2v_cross_diag'].get('first_conflict')),
        ):
            if blk and blk.get('world_pos_m'):
                wp = blk['world_pos_m']
                ax_d.scatter([wp[0]], [wp[1]], s=95, c=col, marker=mk, zorder=6,
                             label=f"{lbl}: {blk.get('link')} seg={blk.get('seg_idx')} ({wp[0]:.2f},{wp[1]:.2f})")

    ax_d.set_xlabel('World X (m)', fontsize=9.5)
    ax_d.set_ylabel('World Y (m)', fontsize=9.5)
    ax_d.set_title('D. 局部地图 XY 观测覆盖增量、首阻位置与全链路汇总', fontsize=10.8, fontweight='bold')
    ax_d.grid(alpha=0.28, linestyle='--')
    ax_d.legend(loc='upper left', fontsize=7.6, framealpha=0.94)

    drift = rep_18b.get('f0_to_f1_return_drift') or {}
    sv = rep_18c['single_view_F1']
    dv = rep_18c['dual_view_O_F1']
    sv_st = (sv['trajectories'][0]['independent_verification_status'] if sv.get('trajectories') else sv.get('status'))
    dv_st = (dv['trajectories'][0]['independent_verification_status'] if dv.get('trajectories') else dv.get('status'))
    summary_txt = (
        f"eligible_for_physical_submission = False\n"
        f"F0->F1 返回漂移: arm={drift.get('arm_q_max_abs_delta_deg')}°, base={drift.get('base_xy_drift_mm')}mm/{drift.get('base_yaw_drift_deg')}°\n"
        f"单视 [F1]: plan={sv.get('n_plan_success', 0)}/{sv.get('n_candidates', 0)}, matched={sv.get('all_planned_data_matched')}, verdict={sv_st}\n"
        f"双视 [O,F1]: plan={dv.get('n_plan_success', 0)}/{dv.get('n_candidates', 0)}, matched={dv.get('all_planned_data_matched')}, verdict={dv_st}"
    )
    ax_d.text(
        0.02, 0.03, summary_txt, transform=ax_d.transAxes, fontsize=7.9, va='bottom', ha='left',
        bbox=dict(boxstyle='round,pad=0.38', facecolor='#F8F9F9', edgecolor='#5D6D7E', alpha=0.96),
    )

    out_png = out_dir / 'viz/exp18_c06_single_vs_dual_evidence.png'
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f'[18C-Viz] Saved {out_png}', flush=True)
    return out_png


def run_stage_diagnose_timeout(out_dir: Path, *, capture_audit: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """独立中止态/身份失效态离线诊断入口（仅在 18B 审计未放行正式 18C 时使用，绝不混入成功流程）。"""
    rep_18b = _load_18b_report(out_dir)
    audit = dict(capture_audit) if capture_audit is not None else audit_18b_capture_for_18c(out_dir, rep_18b)
    if audit['formal_18c_allowed']:
        raise RuntimeError('Refusing to emit blocked audit when 18B capture passed full audit; run full 18C stages instead.')
    block_status = str(audit['status'])
    summary = {
        'schema': 'exp18c_blocked_audit_v3',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'eligible_for_physical_submission': False,
        'status': block_status,
        'block_reason': audit['block_reason'],
        '18b_status': rep_18b.get('status'),
        '18b_aborted': bool(rep_18b.get('aborted', False)),
        '18b_abort_reason': rep_18b.get('abort_reason'),
        'capture_run_id': rep_18b.get('capture_run_id'),
        'capture_audit': audit,
        'per_frame_trust': audit['per_frame_trust'],
        'synthetic_frame_substitution_used': False,
        'historical_frame_backfill_used': False,
        'single_view_F1': {'status': f'not_tested_{block_status}'},
        'dual_view_O_F1': {'status': f'not_tested_{block_status}'},
        'paired_same_point_comparison': {'status': f'not_tested_{block_status}'},
    }
    out_p = out_dir / '18c/18c_single_vs_dual_report.json'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"[18C] Blocked before inference ({block_status}) -> wrote {out_p} (no substitution).", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description='exp18C 统一单视 vs 双视离线评估入口')
    ap.add_argument('--out-dir', type=Path, required=True, help='exp18 运行根目录（含 18b/，输出至 18c/ 与 viz/）')
    ap.add_argument(
        '--stage',
        choices=('all', *ALL_STAGES, 'diagnose_timeout'),
        default='all',
    )
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-attempts', type=int, default=2)
    ap.add_argument(
        '--runner-mode',
        choices=('conda_gpu', 'mock_stub'),
        default='conda_gpu',
        help='conda_gpu 为正式隔离环境模式；mock_stub 仅限 B.3 离线接口冒烟测试',
    )
    ap.add_argument(
        '--mock-scenario',
        choices=('normal_paired', 'o_not_detected', 'single_view_no_plan'),
        default='normal_paired',
    )
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    (out_dir / '18c').mkdir(parents=True, exist_ok=True)
    (out_dir / 'viz').mkdir(parents=True, exist_ok=True)

    if args.stage == 'diagnose_timeout':
        run_stage_diagnose_timeout(out_dir)
        return 0
    if args.stage == 'check_envs':
        chk = check_isolated_gpu_envs()
        print(json.dumps(chk, indent=2, ensure_ascii=False), flush=True)
        return 0

    rep_18b = _load_18b_report(out_dir)
    capture_audit = audit_18b_capture_for_18c(out_dir, rep_18b)
    if not capture_audit['formal_18c_allowed']:
        run_stage_diagnose_timeout(out_dir, capture_audit=capture_audit)
        return 0

    stages_to_run = list(ALL_STAGES) if args.stage == 'all' else [args.stage]
    timings: dict[str, Any] = {}

    for st in stages_to_run:
        if st == 'check_envs':
            if args.runner_mode == 'conda_gpu':
                t0 = time.perf_counter()
                check_isolated_gpu_envs()
                timings['check_envs'] = round(time.perf_counter() - t0, 3)
            else:
                timings['check_envs'] = 0.0
        elif st == 'seg':
            if args.runner_mode == 'conda_gpu':
                r = _run_worker_in_conda_env('env_vision_seg', 'seg', out_dir)
            else:
                r = _mock_stub_stage_seg(out_dir, mock_scenario=args.mock_scenario)
            timings['seg'] = r['elapsed_s']
        elif st == 'prepare':
            r = run_stage_prepare(out_dir)
            timings['prepare'] = r['elapsed_s']
        elif st == 'map_b2':
            if args.runner_mode == 'conda_gpu':
                r = _run_worker_in_conda_env('env_nvblox', 'map_b2', out_dir)
            else:
                r = _mock_stub_stage_map_b2(out_dir)
            timings['map_b2'] = r['elapsed_s']
        elif st == 'edgegrasp':
            if args.runner_mode == 'conda_gpu':
                r = _run_worker_in_conda_env('env_edgegrasp', 'edgegrasp', out_dir, extra_args=['--seed', str(args.seed)])
            else:
                r = _mock_stub_stage_edgegrasp(out_dir, seed=args.seed)
            timings['edgegrasp'] = r['elapsed_s']
        elif st == 'plan':
            if args.runner_mode == 'conda_gpu':
                r = _run_worker_in_conda_env(
                    'env_curobo', 'plan', out_dir,
                    extra_args=['--seed', str(args.seed), '--max-attempts', str(args.max_attempts)],
                )
            else:
                r = _mock_stub_stage_plan(
                    out_dir, seed=args.seed, max_attempts=args.max_attempts, mock_scenario=args.mock_scenario,
                )
            timings['plan'] = r['elapsed_s']
        elif st == 'verify':
            r = run_stage_verify(out_dir, stage_timings=timings)
            timings['verify'] = r['elapsed_s']
        elif st == 'viz':
            t0 = time.perf_counter()
            run_stage_viz(out_dir)
            timings['viz'] = round(time.perf_counter() - t0, 3)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
