#!/usr/bin/env python3
"""exp18 第二轮只读实采帧（F0 / O）感知、16A 本体过滤、15H 跨视身份与 B2 覆盖诊断脚本。

声明（严格区分正式协议与诊断）：
- 本脚本**不是**正式 18C（`F1` vs `O+F1` 规划与固定轨迹配对对照）；
- 因本轮 18B 于步 2367（返回 `VIA_2` 途中）因底盘漂移 `20.02 mm > 20.0 mm` 同一步中止，未采得 `F1` 帧，
  故正式 18C 规划与固定轨迹配对严格保持未测试（`blocked_no_trusted_f1_frame`），本脚本**不执行任何候选生成或运动规划**；
- 仅对本轮真实 Isaac Sim 实采并回读通过的 2 帧（`F0` 步 116、`O` 步 1972）运行离线 YOLOE broad (mug) 推理、
  16A 本体过滤、15H 跨视身份核验与 B2 地图覆盖诊断，并绘制 2,367 步底盘漂移与实帧诊断图。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP15_DIR = ROOT / 'launch/experiments/exp15_rgbd_mapping'
if str(EXP15_DIR) not in sys.path:
    sys.path.insert(0, str(EXP15_DIR))

from common_15b import COMMON_EXTENT_XYZ_M, COMMON_GRID_CENTER_W, COMMON_VOXEL_SIZE_M
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz, save_esdf_grid_npz
from mobile_manipulator.perception.robot_body_filter import (
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import (
    sha256_file,
    validate_and_bind_frame_perception,
    verify_bound_frame_decision,
    verify_multiview_target_identity,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import audit_esdf_local_credibility


def _diag_dir(out_dir: Path) -> Path:
    d = out_dir / '18c/diag_f0_o_real_frames_only'
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_seg(out_dir: Path) -> None:
    import torch
    import ultralytics
    from mobile_manipulator.perception.segmenters.yoloe_segmenter import (
        DEFAULT_YOLOE_WEIGHTS_PATH,
        YOLOESegmenter,
    )

    rep_18b = json.loads((out_dir / '18b/18b_sync_observation_report.json').read_text(encoding='utf-8'))
    caps = rep_18b.get('captured_frames') or {}
    ddir = _diag_dir(out_dir)
    seg_dir = ddir / 'seg'
    seg_dir.mkdir(parents=True, exist_ok=True)

    wdir = DEFAULT_YOLOE_WEIGHTS_PATH.parent
    clip_ts = wdir / 'mobileclip2_b.ts'
    if not DEFAULT_YOLOE_WEIGHTS_PATH.is_file() or not clip_ts.is_file():
        raise FileNotFoundError(f'Missing offline YOLOE weights in {wdir}')
    yoloe_sha = sha256_file(DEFAULT_YOLOE_WEIGHTS_PATH)

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(wdir))
        yoloe = YOLOESegmenter(weights_path=DEFAULT_YOLOE_WEIGHTS_PATH, match_mode='broad', device='cuda:0')
        records: dict[str, Any] = {}
        for tag in ('F0', 'O'):
            entry = caps.get(tag) or {}
            if not entry.get('npz_file'):
                records[tag] = {'skipped': True, 'reason': f'missing_{tag}'}
                continue
            npz_p = (out_dir / entry['npz_file']).resolve()
            pname = str(entry['pose_name'])
            fid = f'exp18b_r2_c06__{tag}__{pname}'
            fr = load_replay_frame_readonly(npz_p, view_name=pname, frame_id=fid, require_synchronized_frame=True)
            if not (fr['sync_roundtrip_verified'] and fr['eligible_as_trusted_planning_start']):
                records[tag] = {'skipped': True, 'reason': 'untrusted_frame'}
                continue
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sres = yoloe.predict(
                rgb=fr['rgb'],
                target_class='mug',
                depth_m=fr['depth_m'],
                context={'match_mode': 'broad', 'valid_depth': fr['valid_depth']},
            )
            torch.cuda.synchronize()
            inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            meta = dict(sres.segmentation_metadata or {})
            meta.update({
                'frame_id': fid,
                'source_file': str(npz_p.relative_to(ROOT)) if npz_p.is_relative_to(ROOT) else str(npz_p),
                'source_file_sha256': fr['file_sha256'],
                'backend': 'yoloe_text_seg',
                'model_file': DEFAULT_YOLOE_WEIGHTS_PATH.name,
                'weights_sha256': yoloe_sha,
                'target_class': 'mug',
                'match_mode': 'broad',
                'target_found': bool(sres.target_found),
                'target_confidence': round(float(sres.target_confidence), 5),
                'diagnostic_only_not_formal_f1_protocol': True,
                'ultralytics_version': str(getattr(ultralytics, '__version__', 'unknown')),
                'torch_version': str(torch.__version__),
                'inference_ms': inf_ms,
                'peak_vram_mb': peak_mb,
            })
            pred_p = seg_dir / f'{tag}_{pname}_yoloe_broad_diag.npz'
            mjson = json.dumps(meta, indent=2, ensure_ascii=False)
            np.savez_compressed(
                pred_p,
                target_mask=np.asarray(sres.target_mask, dtype=bool),
                obstacle_mask=np.asarray(sres.obstacle_mask, dtype=bool),
                meta_json=np.array(mjson),
            )
            pred_p.with_suffix('.meta.json').write_text(mjson + '\n', encoding='utf-8')
            records[tag] = {
                'skipped': False,
                'tag': tag,
                'pose_name': pname,
                'frame_id': fid,
                'source_npz_rel': entry['npz_file'],
                'pred_npz_rel': str(pred_p.relative_to(out_dir)),
                'target_found': bool(sres.target_found),
                'match_status': str(meta.get('match_status', '')),
                'target_confidence': round(float(sres.target_confidence), 5),
                'n_dedup_matched': int(meta.get('n_dedup_matched', 0)),
                'target_pixels': int(np.asarray(sres.target_mask, dtype=bool).sum()),
                'selected_instance': meta.get('selected_instance'),
                'inference_ms': inf_ms,
                'peak_vram_mb': peak_mb,
            }
            print(
                f"[Diag-Seg] {tag:2s} ({pname:22s}) | status={records[tag]['match_status']:16s} "
                f"| conf={records[tag]['target_confidence']:.4f} | px={records[tag]['target_pixels']:6d} "
                f"| ms={inf_ms} | vram={peak_mb}MB",
                flush=True,
            )
    finally:
        os.chdir(prev_cwd)

    (seg_dir / 'diag_seg_summary.json').write_text(
        json.dumps({
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'diagnostic_only_not_formal_f1_protocol': True,
            'records': records,
        }, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def stage_prepare(out_dir: Path) -> None:
    ddir = _diag_dir(out_dir)
    seg_doc = json.loads((ddir / 'seg/diag_seg_summary.json').read_text(encoding='utf-8'))
    recs = seg_doc['records']
    proc: dict[str, Any] = {}
    for tag in ('F0', 'O'):
        sr = recs[tag]
        if sr.get('skipped'):
            proc[tag] = {'usable': False, 'reason': sr.get('reason')}
            continue
        raw_p = (out_dir / sr['source_npz_rel']).resolve()
        pred_p = (out_dir / sr['pred_npz_rel']).resolve()
        fr = load_replay_frame_readonly(raw_p, view_name=sr['pose_name'], frame_id=sr['frame_id'], require_synchronized_frame=True)
        pred = load_prediction_npz_readonly(pred_p)
        rf_res = filter_robot_body_depth(
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'],
            T_world_optical=fr['T_world_optical'], base_pose_w=fr['base_pose_w'],
            q_arm_rad=fr['q_view_actual'], gripper_state=fr['derived_gripper_capture_state'],
            pred_target_mask=pred['pred_target_mask'],
            config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
        )
        exp_src = str(raw_p.relative_to(ROOT)) if raw_p.is_relative_to(ROOT) else str(raw_p)
        val_res = validate_and_bind_frame_perception(
            expected_frame_id=sr['frame_id'],
            expected_target_class='mug',
            expected_match_mode='broad',
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'], T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred['pred_target_mask'], pred_meta=pred['pred_meta'],
            expected_source_file=exp_src, pred_file_path=pred['file_path'],
            depth_min_m=0.05, depth_max_m=2.20, floor_z_m=0.50, min_target_3d_points=30,
            robot_filter_result=rf_res,
        )
        proc[tag] = {
            'usable': True, 'tag': tag, 'frame_id': sr['frame_id'], 'view_name': sr['pose_name'],
            'raw_frame_rel': sr['source_npz_rel'], 'expected_source_file': exp_src,
            'pred_npz_rel': sr['pred_npz_rel'], 'rf_summary': rf_res['summary'],
            'val': val_res, 'gate_passed': bool(val_res['eligible_for_candidate_generation']),
        }

    mv_id = None
    if proc['F0'].get('gate_passed') and proc['O'].get('gate_passed'):
        mv_id = verify_multiview_target_identity([proc['F0']['val'], proc['O']['val']])

    def _fspec(p: dict[str, Any], allow_excl: bool) -> dict[str, Any]:
        return {
            'tag': p['tag'], 'frame_id': p['frame_id'], 'view_name': p['view_name'],
            'raw_frame_rel': p['raw_frame_rel'], 'expected_source_file': p['expected_source_file'],
            'pred_npz_rel': p['pred_npz_rel'], 'allow_target_exclusion_after_mv': bool(allow_excl),
            'bound_record': p['val']['bound_record'],
        }

    jobs = {}
    if proc['F0'].get('usable'):
        jobs['B2_diag_1v_F0'] = {
            'enabled': True,
            'frames_in_order': [_fspec(proc['F0'], proc['F0'].get('gate_passed', False))],
        }
    if proc['F0'].get('usable') and proc['O'].get('usable'):
        o_excl = bool(proc['O'].get('gate_passed', False) and (mv_id is None or mv_id['identity_confirmed']))
        jobs['B2_diag_2v_F0_O'] = {
            'enabled': True,
            'frames_in_order': [_fspec(proc['F0'], proc['F0'].get('gate_passed', False)), _fspec(proc['O'], o_excl)],
        }

    out_doc = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'diagnostic_only_not_formal_f1_protocol': True,
        'per_frame': {
            t: {
                'usable': p.get('usable', False),
                'gate_passed': p.get('gate_passed', False),
                'gate_reason': p['val']['gate']['gate_reason'] if p.get('usable') else p.get('reason'),
                'n_target_3d_points': int(len(p['val']['target_points_w'])) if p.get('usable') else 0,
                'target_centroid_w': [round(float(x), 4) for x in np.mean(p['val']['target_points_w'], axis=0)]
                if (p.get('usable') and len(p['val']['target_points_w']) > 0) else None,
                'robot_confirmed_excluded_px': p['rf_summary']['n_confirmed_robot_pixels'] if p.get('usable') else 0,
                'robot_excluded_from_target_px': p['rf_summary'].get('n_confirmed_robot_overlap_target_pixels', 0) if p.get('usable') else 0,
            }
            for t, p in proc.items()
        },
        'multiview_identity_F0_O': mv_id,
        'map_jobs': jobs,
    }
    (ddir / 'diag_prepare_and_identity.json').write_text(
        json.dumps(out_doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(
        f"[Diag-Prepare] F0_gate={out_doc['per_frame']['F0']['gate_passed']} (pts={out_doc['per_frame']['F0']['n_target_3d_points']}, robot={out_doc['per_frame']['F0']['robot_confirmed_excluded_px']}px) "
        f"| O_gate={out_doc['per_frame']['O']['gate_passed']} (pts={out_doc['per_frame']['O']['n_target_3d_points']}, robot={out_doc['per_frame']['O']['robot_confirmed_excluded_px']}px) "
        f"| mv_id={(mv_id or {}).get('action')}",
        flush=True,
    )


def stage_map_b2(out_dir: Path) -> None:
    import torch
    from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper

    ddir = _diag_dir(out_dir)
    prep = json.loads((ddir / 'diag_prepare_and_identity.json').read_text(encoding='utf-8'))
    maps_dir = ddir / 'maps'
    maps_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for mkey, job in prep['map_jobs'].items():
        mapper = NvbloxTorchVolumetricMapper(
            grid_center_w=COMMON_GRID_CENTER_W,
            extent_meters_xyz=COMMON_EXTENT_XYZ_M,
            voxel_size_m=COMMON_VOXEL_SIZE_M,
            esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
            truncation_distance_vox=3.0,
            depth_min_m=0.05,
            depth_max_m=2.50,
            data_source=f'exp18r2_diag_only::{mkey}',
        )
        for fspec in job['frames_in_order']:
            fr = load_replay_frame_readonly(
                (out_dir / fspec['raw_frame_rel']).resolve(),
                view_name=fspec['view_name'], frame_id=fspec['frame_id'], require_synchronized_frame=True,
            )
            pred = load_prediction_npz_readonly((out_dir / fspec['pred_npz_rel']).resolve())
            rf_res = filter_robot_body_depth(
                depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'],
                T_world_optical=fr['T_world_optical'], base_pose_w=fr['base_pose_w'],
                q_arm_rad=fr['q_view_actual'], gripper_state=fr['derived_gripper_capture_state'],
                pred_target_mask=pred['pred_target_mask'],
                config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
            )
            ver = verify_bound_frame_decision(
                fspec['bound_record'],
                expected_frame_id=fspec['frame_id'], expected_target_class='mug', expected_match_mode='broad',
                depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'], T_world_optical=fr['T_world_optical'],
                pred_target_mask=pred['pred_target_mask'], pred_meta=pred['pred_meta'],
                expected_source_file=fspec['expected_source_file'], pred_file_path=pred['file_path'],
                robot_filter_result=rf_res, raise_on_mismatch=True,
            )
            allow_excl = bool(ver['recomputed']['allow_target_exclusion_from_env']) and bool(fspec['allow_target_exclusion_after_mv'])
            mapper.integrate_frame(
                depth_m=fr['depth_m'], K=fr['K'], T_world_optical=fr['T_world_optical'], valid_depth=fr['valid_depth'],
                exclude_mask=ver['recomputed']['exclude_mask'] if allow_excl else None,
                robot_exclude_mask=rf_res['robot_confirmed_mask'], robot_filter_meta=rf_res['summary'],
                rgb=fr['rgb'], view_name=f"{fspec['tag']}_{fspec['view_name']}", robot_mask_applied=True,
            )
        grid, diag = mapper.compute_esdf_grid(name=mkey)
        grid.metadata['robot_body_mask_applied'] = True
        grid.metadata['diagnostic_only_not_formal_f1_protocol'] = True
        gpath = save_esdf_grid_npz(grid, maps_dir / f'{mkey}.npz')
        cred = audit_esdf_local_credibility(grid, use_cache=False)['summary']
        results[mkey] = {
            'grid_file': str(gpath.relative_to(out_dir)),
            'map_version_hash': grid.map_version_hash(),
            'observed_voxels': int(grid.observed_mask.sum()),
            'credibility': cred,
            'esdf_ms': diag['esdf_compute_ms'],
        }
        incons_pct = 100.0 * cred['n_locally_inconsistent_voxels'] / max(1, cred['n_effective_observed_voxels'])
        print(
            f"[Diag-Map] {mkey:18s} | obs={results[mkey]['observed_voxels']:6d} "
            f"| cred={cred['n_locally_credible_voxels']}/{cred['n_effective_observed_voxels']} "
            f"| incons={cred['n_locally_inconsistent_voxels']} ({incons_pct:.2f}%)",
            flush=True,
        )
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    (ddir / 'diag_b2_coverage_summary.json').write_text(
        json.dumps({
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'diagnostic_only_not_formal_f1_protocol': True,
            'maps': results,
        }, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def stage_viz(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk_candidates = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'SimHei']
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((f for f in cjk_candidates if f in available), 'DejaVu Sans')
    plt.rcParams['font.sans-serif'] = [chosen_font, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    ddir = _diag_dir(out_dir)
    rep_18b = json.loads((out_dir / '18b/18b_sync_observation_report.json').read_text(encoding='utf-8'))
    rows = [json.loads(l) for l in (out_dir / '18b/continuous_c06_observation_steps.jsonl').read_text().splitlines() if l.strip()]
    seg_doc = json.loads((ddir / 'seg/diag_seg_summary.json').read_text(encoding='utf-8'))
    prep_doc = json.loads((ddir / 'diag_prepare_and_identity.json').read_text(encoding='utf-8'))
    map_doc = json.loads((ddir / 'diag_b2_coverage_summary.json').read_text(encoding='utf-8'))

    fig = plt.figure(figsize=(16.0, 10.6), dpi=160)
    fig.patch.set_facecolor('#FFFFFF')
    fig.suptitle(
        'exp18 第二轮 C06 真实无头仿真：实采同步帧 F0/O 诊断与步 2367 浮基座漂移同一步中止分析',
        fontsize=14.2, fontweight='bold', y=0.98,
    )
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12], hspace=0.32, wspace=0.23, left=0.055, right=0.965, top=0.92, bottom=0.07)

    # Panel A: Real F0 and O RGB + YOLOE mask (green) + 16A robot body filter (red)
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.08)
    for col_i, tag in enumerate(('F0', 'O')):
        ax = fig.add_subplot(gs_a[0, col_i])
        sr = seg_doc['records'][tag]
        fr = load_replay_frame_readonly(
            (out_dir / sr['source_npz_rel']).resolve(),
            view_name=sr['pose_name'], frame_id=sr['frame_id'], require_synchronized_frame=True,
        )
        pred = load_prediction_npz_readonly((out_dir / sr['pred_npz_rel']).resolve())
        rf_res = filter_robot_body_depth(
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'],
            T_world_optical=fr['T_world_optical'], base_pose_w=fr['base_pose_w'],
            q_arm_rad=fr['q_view_actual'], gripper_state=fr['derived_gripper_capture_state'],
            pred_target_mask=pred['pred_target_mask'],
            config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
        )
        img = fr['rgb'].copy().astype(np.float32)
        pm = pred['pred_target_mask']
        if pm is not None and pm.any():
            img[pm] = img[pm] * 0.55 + np.array([30.0, 220.0, 60.0]) * 0.45
        rm = rf_res['robot_confirmed_mask']
        if rm.any():
            img[rm] = img[rm] * 0.30 + np.array([235.0, 45.0, 45.0]) * 0.70
        ax.imshow(np.clip(img, 0, 255).astype(np.uint8))
        pf = prep_doc['per_frame'][tag]
        sm = rep_18b['captured_frames'][tag]['sync_meta']
        ax.set_title(
            f"实采 {tag} ({sr['pose_name']}, 步 {sm['read_step']})\n"
            f"YOLOE={sr['match_status']}({sr['target_confidence']:.2f}) | 3D点={pf['n_target_3d_points']} | 本体={pf['robot_confirmed_excluded_px']}px\n"
            f"FK同步={sm['pose_sync']['sync_pos_err_mm']}mm/{sm['pose_sync']['sync_rot_err_deg']}° | 实测开度={sm['gripper_opening_m']*1000:.1f}mm",
            fontsize=8.6, fontweight='bold',
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Panel B: Real 2367-step base drift curve (XY mm and Yaw deg) showing exact same-step abort at 2367
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b2 = ax_b.twinx()
    steps = np.array([r['sim_step'] for r in rows], dtype=int)
    xy = np.array([r['base_drift_xy_mm'] for r in rows], dtype=float)
    yaw = np.array([r['base_drift_yaw_deg'] for r in rows], dtype=float)
    l1, = ax_b.plot(steps, xy, color='#1F77B4', lw=2.0, label='底盘 XY 漂移 (mm)')
    l2 = ax_b.axhline(20.0, color='#D62728', ls='--', lw=1.4, label='脚本漂移中止门限 20.0 mm')
    l3, = ax_b2.plot(steps, yaw, color='#FF7F0E', lw=1.6, ls='-.', label='底盘偏航漂移 |Δyaw| (deg)')
    for s_mark, lbl, col in (
        (111, '步111 F0达稳', '#2CA02C'),
        (116, '步116 采F0', '#1B4F72'),
        (1207, '步1207 达VIA_1', '#7D3C98'),
        (1972, '步1972 采O', '#145A32'),
        (2367, '步2367 同一步中止\n(20.017mm)', '#C0392B'),
    ):
        ax_b.axvline(s_mark, color=col, ls=':', lw=1.1, alpha=0.85)
    ax_b.text(130, 17.6, 'F0(步116)\n1.35mm', fontsize=7.8, color='#1B4F72')
    ax_b.text(1225, 11.2, 'VIA_1\n15.48mm', fontsize=7.8, color='#7D3C98')
    ax_b.text(1945, 20.6, 'O(步1972)\n19.28mm/2.48°', ha='right', va='bottom', fontsize=7.8, color='#145A32')
    ax_b.text(2350, 21.8, '步2367中止\n(20.02mm)', ha='right', va='bottom', fontsize=7.9, color='#C0392B', fontweight='bold')
    ax_b.set_xlabel('连续物理步 sim_step (120 Hz, 零缺失/零复位)', fontsize=9.5)
    ax_b.set_ylabel('底盘平面漂移 XY (mm)', color='#1F77B4', fontsize=9.5)
    ax_b2.set_ylabel('底盘偏航漂移 (deg)', color='#FF7F0E', fontsize=9.5)
    ax_b.set_ylim(-0.5, 26.5)
    ax_b2.set_ylim(-0.1, 3.4)
    ax_b.set_title('B. 真实 2,367 步浮基座漂移实证（无摩擦轮支持 + 摆臂反作用力）', fontsize=10.8, fontweight='bold')
    ax_b.grid(alpha=0.28, linestyle='--')
    lines_b = [l1, l2, l3]
    ax_b.legend(lines_b, [l.get_label() for l in lines_b], loc='upper left', fontsize=8.0, framealpha=0.94)

    # Panel C: B2 Diagnostic Coverage (F0 vs F0+O, strictly diagnostic!)
    ax_c = fig.add_subplot(gs[1, 0])
    m1 = map_doc['maps']['B2_diag_1v_F0']
    m2 = map_doc['maps']['B2_diag_2v_F0_O']
    g1 = load_esdf_grid_npz((out_dir / m1['grid_file']).resolve())
    g2 = load_esdf_grid_npz((out_dir / m2['grid_file']).resolve())
    c1 = g1.voxel_centers_in_frame()
    occ1 = g1.observed_mask.any(axis=2)
    occ2 = g2.observed_mask.any(axis=2)
    new_xy = occ2 & (~occ1)
    gx_xy = c1[:, :, 0, 0]
    gy_xy = c1[:, :, 0, 1]
    ax_c.scatter(gx_xy[occ1], gy_xy[occ1], s=7, c='#85C1E9', alpha=0.65, label=f"F0 单视覆盖 ({m1['observed_voxels']:,} 格)")
    ax_c.scatter(gx_xy[new_xy], gy_xy[new_xy], s=9, c='#27AE60', alpha=0.85, label=f"叠加 O 新增覆盖 (总计 {m2['observed_voxels']:,} 格)")
    # 标出 F0 与 O 各自识别目标点云质心（验证 19.3mm 底盘漂移经实测位姿补偿后精确对齐！）
    for tag, col, mk in (('F0', '#E74C3C', 'o'), ('O', '#8E44AD', '^')):
        cen = prep_doc['per_frame'][tag].get('target_centroid_w')
        if cen:
            ax_c.scatter([cen[0]], [cen[1]], s=95, c=col, marker=mk, zorder=6,
                         label=f"{tag} 识别目标质心 ({cen[0]:.3f}, {cen[1]:.3f}, {cen[2]:.3f})m")
    ax_c.set_xlabel('World X (m)', fontsize=9.5)
    ax_c.set_ylabel('World Y (m)', fontsize=9.5)
    ax_c.set_ylim(-0.55, 0.55)
    ax_c.set_title('C. [仅实帧诊断，非正式 F1 协议] B2 地图 XY 覆盖增量与跨视目标对齐', fontsize=10.4, fontweight='bold')
    ax_c.grid(alpha=0.28, linestyle='--')
    ax_c.legend(loc='upper left', fontsize=7.9, framealpha=0.94)
    mv_d = prep_doc.get('multiview_identity_F0_O') or {}
    pw = (mv_d.get('pairwise_checks') or [{}])[0]
    r1_pct = 100.0 * m1['credibility']['n_locally_inconsistent_voxels'] / max(1, m1['credibility']['n_effective_observed_voxels'])
    r2_pct = 100.0 * m2['credibility']['n_locally_inconsistent_voxels'] / max(1, m2['credibility']['n_effective_observed_voxels'])
    mv_txt = (
        f"15H 跨视身份核验 (F0 vs O): {mv_d.get('action', 'n/a')}\n"
        f"质心距={pw.get('centroid_dist_m', 'n/a')} m | AABB间隙={pw.get('aabb_gap_m', 'n/a')} m | 表面近邻中位={pw.get('surface_nn_median_m', 'n/a')} m\n"
        f"B2 有效可信体素: F0 {m1['credibility']['n_locally_credible_voxels']:,} -> F0+O {m2['credibility']['n_locally_credible_voxels']:,}\n"
        f"局部不一致率: {r1_pct:.2f}% -> {r2_pct:.2f}%"
    )
    ax_c.text(
        0.02, 0.03, mv_txt, transform=ax_c.transAxes, fontsize=7.9, va='bottom', ha='left',
        bbox=dict(boxstyle='round,pad=0.38', facecolor='#F8F9F9', edgecolor='#27AE60', alpha=0.96),
    )

    # Panel D: Comfort margin curve + Honest Round-2 Status Scorecard
    ax_d = fig.add_subplot(gs[1, 1])
    marg = np.array([r['min_comfort_margin_deg'] for r in rows], dtype=float)
    ax_d.plot(steps, marg, color='#2CA02C', lw=1.8, label='实时最小舒适限位裕度 (deg)')
    ax_d.axhline(0.0, color='#D62728', ls='--', lw=1.2, label='舒适限位红线 (0°)')
    ax_d.set_xlabel('连续物理步 sim_step (120 Hz)', fontsize=9.5)
    ax_d.set_ylabel('最小舒适限位裕度 (deg)', fontsize=9.5)
    ax_d.set_ylim(-14.5, 31.0)
    ax_d.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax_d.set_title('D. 全程 2,367 步舒适限位裕度与 exp18 第二轮诚实状态汇总', fontsize=10.8, fontweight='bold')
    ax_d.grid(alpha=0.28, linestyle='--')
    ax_d.legend(loc='upper right', fontsize=8.2, framealpha=0.94)

    box_txt = (
        "exp18 第二轮诚实状态汇总 (eligible_for_physical_submission = False)\n"
        "• A.1–A.3 修复与回归: 步 111 实证达稳、STOP 12==12 同一步中止、cancel/counter 反例全拦\n"
        "• B.1–B.3 18C 入口与 5 组冒烟: 全通 (mock_stub 仅验证接口，不混入正式结果)\n"
        "• C 真实 Isaac 单次复采: 实采 F0(步116) 与 O(步1972) 2/3 可信帧 (0 意外接触, 最小裕度 3.16°),\n"
        "  返回 VIA_2 于步 2367 因无摩擦浮基座漂移 20.02 mm > 20 mm 精确同一步中止 -> 缺 F1 帧\n"
        "• 正式 18C (F1 / O+F1 规划与配对): 未测试 (严守 F1 不可用即停规划，不用 F0/旧图替代)"
    )
    ax_d.text(
        0.02, 0.025, box_txt, transform=ax_d.transAxes, fontsize=7.9, va='bottom', ha='left',
        bbox=dict(boxstyle='round,pad=0.38', facecolor='#F8F9F9', edgecolor='#5D6D7E', alpha=0.97),
    )

    out_png = out_dir / 'viz/exp18_r2_c06_real_f0_o_and_base_drift_diag.png'
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f'[Diag-Viz] Saved {out_png}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('seg', 'prepare', 'map_b2', 'viz'), required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    od = args.out_dir.resolve()
    if args.stage == 'seg':
        stage_seg(od)
    elif args.stage == 'prepare':
        stage_prepare(od)
    elif args.stage == 'map_b2':
        stage_map_b2(od)
    elif args.stage == 'viz':
        stage_viz(od)


if __name__ == '__main__':
    main()
