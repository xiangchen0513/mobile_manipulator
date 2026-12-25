"""exp18 / 18C 隔离环境分阶段工作器（全部基于 18B 真实同步采集新帧，零旧预测/旧候选/旧轨迹回填）。

串行阶段（每次仅占用一个隔离环境）：
  - `seg`       (env_vision_seg): 对 18B 同步帧 O 与 F1 各自独立离线推理 YOLOE broad (mug)，零联网下载
  - `map_b2`    (env_nvblox):     经 15H/16A v2 跨进程回验后构建 B2 单视 [F1] 与双视 [O, F1] 过滤 ESDF 地图
  - `edgegrasp` (env_edgegrasp):  对单视 F1 与双视 O+F1 目标点云推理 EdgeGraspNet ckpt-180 (seed=42) + 15G 前筛
  - `plan`      (env_curobo):     以同一 F1 实测起点在单视/双视 B2 图上按 15G 同预算 (max_attempts=2) 重规划并写完整溯源
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP15_DIR = ROOT / 'launch' / 'experiments' / 'exp15_rgbd_mapping'
if str(EXP15_DIR) not in sys.path:
    sys.path.insert(0, str(EXP15_DIR))

from common_15b import (
    COMMON_EXTENT_XYZ_M,
    COMMON_GRID_CENTER_W,
    COMMON_VOXEL_SIZE_M,
)
from mobile_manipulator.contracts.online_geometry import (
    EstimatedObjectSpec,
    SingleViewGeometryEstimate,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    build_planning_input_provenance,
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz, save_esdf_grid_npz
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import (
    sha256_file,
    verify_bound_frame_decision,
)
from run_15e_prepare_and_candidates import prefilter_and_serialize_proposals


def _save_fresh_pred_npz(
    path: Path,
    *,
    target_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    meta: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(meta, indent=2, ensure_ascii=False)
    np.savez_compressed(
        path,
        target_mask=np.asarray(target_mask, dtype=bool),
        obstacle_mask=np.asarray(obstacle_mask, dtype=bool),
        meta_json=np.array(meta_json),
    )
    path.with_suffix('.meta.json').write_text(meta_json + '\n', encoding='utf-8')
    return path


def _load_18b_frames_index(out_dir: Path) -> dict[str, Any]:
    rep_p = out_dir / '18b/18b_sync_observation_report.json'
    if not rep_p.is_file():
        raise FileNotFoundError(f'Missing 18B observation report: {rep_p}')
    rep = json.loads(rep_p.read_text(encoding='utf-8'))
    return rep


def _resolve_under_out_dir(out_dir: Path, rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p.resolve() if p.is_absolute() else (out_dir / p).resolve()


def stage_seg(out_dir: Path) -> None:
    """18C：对 18B 同步帧 O 与 F1 各自独立离线推理 YOLOE broad (mug)，零联网下载。"""
    import torch
    import ultralytics
    from mobile_manipulator.perception.segmenters.yoloe_segmenter import (
        DEFAULT_YOLOE_WEIGHTS_PATH,
        YOLOESegmenter,
    )

    t_all0 = time.perf_counter()
    rep_18b = _load_18b_frames_index(out_dir)
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_18c_single_vs_dual_replay import audit_18b_capture_for_18c
    cap_audit = audit_18b_capture_for_18c(out_dir, rep_18b)
    if not cap_audit['formal_18c_allowed']:
        raise RuntimeError(
            f"Refusing 18C seg worker: 18B capture audit blocked ({cap_audit['status']}: {cap_audit['block_reason']})"
        )
    caps = rep_18b.get('captured_frames') or {}
    seg_dir = out_dir / '18c/seg'
    seg_dir.mkdir(parents=True, exist_ok=True)

    weights_dir = DEFAULT_YOLOE_WEIGHTS_PATH.parent
    clip_ts = weights_dir / 'mobileclip2_b.ts'
    if not DEFAULT_YOLOE_WEIGHTS_PATH.is_file() or not clip_ts.is_file():
        raise FileNotFoundError(f'Offline YOLOE weights missing in {weights_dir} (network download forbidden)')
    yoloe_sha = sha256_file(DEFAULT_YOLOE_WEIGHTS_PATH)
    clip_sha = sha256_file(clip_ts)

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(weights_dir))
        t_ld0 = time.perf_counter()
        yoloe = YOLOESegmenter(weights_path=DEFAULT_YOLOE_WEIGHTS_PATH, match_mode='broad', device='cuda:0')
        load_ms = round((time.perf_counter() - t_ld0) * 1000.0, 2)

        records: dict[str, Any] = {}
        for tag in ('O', 'F1'):
            if tag not in caps or not caps[tag].get('npz_file'):
                records[tag] = {'skipped': True, 'reason': f'missing_18b_frame_{tag}'}
                continue
            npz_rel = str(caps[tag]['npz_file'])
            npz_p = _resolve_under_out_dir(out_dir, npz_rel)
            if not npz_p.is_file():
                raise FileNotFoundError(f'18B report references missing frame NPZ for {tag}: {npz_p}')
            pname = str(caps[tag]['pose_name'])
            fid = f'exp18b_c06__{tag}__{pname}'
            fr = load_replay_frame_readonly(npz_p, view_name=pname, frame_id=fid, require_synchronized_frame=True)
            if not (fr['sync_roundtrip_verified'] and fr['sync_verified'] and fr['eligible_as_trusted_planning_start']):
                records[tag] = {
                    'skipped': True,
                    'reason': (
                        f"sync_roundtrip_or_trust_failed:"
                        f"{fr['sync_roundtrip']['roundtrip_errors'] + fr['sync_roundtrip']['recomputed_errors']}"
                    ),
                }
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
            inf_ms = round((time.perf_counter() - t0) * 1000.0, 3)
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
                'fresh_inference_from_18b_sync_rgbd': True,
                'reused_historical_cache': False,
                'ultralytics_version': str(getattr(ultralytics, '__version__', 'unknown')),
                'torch_version': str(torch.__version__),
                'inference_ms': inf_ms,
                'peak_vram_mb': peak_mb,
            })
            pred_p = _save_fresh_pred_npz(
                seg_dir / f'{tag}_{pname}_yoloe_broad_fresh.npz',
                target_mask=sres.target_mask,
                obstacle_mask=sres.obstacle_mask,
                meta=meta,
            )
            records[tag] = {
                'skipped': False,
                'tag': tag,
                'pose_name': pname,
                'frame_id': fid,
                'source_npz_rel': npz_rel,
                'source_file_sha256': fr['file_sha256'],
                'pred_npz_rel': str(pred_p.relative_to(out_dir)),
                'pred_npz_sha256': sha256_file(pred_p),
                'target_class': 'mug',
                'match_mode': 'broad',
                'target_found': bool(sres.target_found),
                'match_status': str(meta.get('match_status', '')),
                'not_found_reason': str(meta.get('not_found_reason', '')),
                'target_confidence': round(float(sres.target_confidence), 5),
                'n_dedup_matched': int(meta.get('n_dedup_matched', 0)),
                'target_pixels': int(np.asarray(sres.target_mask, dtype=bool).sum()),
                'selected_instance': meta.get('selected_instance'),
                'inference_ms': inf_ms,
                'peak_vram_mb': peak_mb,
            }
            print(
                f"[18C-Seg] {tag:2s} ({pname:22s}) | status={records[tag]['match_status']:16s} "
                f"| conf={records[tag]['target_confidence']:.4f} | px={records[tag]['target_pixels']:6d} "
                f"| ms={inf_ms:.1f} | vram={peak_mb}MB",
                flush=True,
            )
    finally:
        os.chdir(prev_cwd)

    summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_inference_from_18b_sync_rgbd': True,
        'reused_historical_cache': False,
        'ultralytics_version': str(getattr(ultralytics, '__version__', 'unknown')),
        'torch_version': str(torch.__version__),
        'weights': {
            'yoloe-26s-seg.pt': {'path': str(DEFAULT_YOLOE_WEIGHTS_PATH), 'sha256': yoloe_sha, 'load_ms': load_ms},
            'mobileclip2_b.ts': {'path': str(clip_ts), 'sha256': clip_sha},
        },
        'total_wall_s': round(time.perf_counter() - t_all0, 3),
        'records': records,
    }
    (seg_dir / '18c_fresh_seg_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )


def stage_map_b2(out_dir: Path) -> None:
    """18C：用隔离 env_nvblox 构建 B2 单视 [F1] 与双视 [O, F1] 过滤 ESDF 地图（固定全部建图参数）。"""
    import torch
    from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper

    t_all0 = time.perf_counter()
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

        mapper = NvbloxTorchVolumetricMapper(
            grid_center_w=COMMON_GRID_CENTER_W,
            extent_meters_xyz=COMMON_EXTENT_XYZ_M,
            voxel_size_m=COMMON_VOXEL_SIZE_M,
            esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
            truncation_distance_vox=3.0,
            depth_min_m=0.05,
            depth_max_m=2.50,
            data_source=f'exp18c_fresh::{map_key}',
        )

        integ_rows = []
        binding_shas = []
        frame_shas = []
        pred_shas = []
        for fspec in job['frames_in_order']:
            raw_p = _resolve_under_out_dir(out_dir, fspec.get('raw_frame_rel') or fspec['raw_frame_path'])
            pred_p = _resolve_under_out_dir(out_dir, fspec.get('fresh_pred_npz_rel') or fspec['fresh_pred_npz_path'])
            fr = load_replay_frame_readonly(
                raw_p,
                view_name=str(fspec['view_name']),
                frame_id=str(fspec['frame_id']),
                require_synchronized_frame=True,
            )
            if not (fr['sync_roundtrip_verified'] and fr['sync_verified'] and fr['eligible_as_trusted_planning_start']):
                raise ValueError(f"Refusing to integrate unverified or untrusted sync frame {fspec['frame_id']}")
            pred = load_prediction_npz_readonly(pred_p)
            if not pred.get('exists'):
                raise FileNotFoundError(f"Missing fresh prediction NPZ for {fspec['frame_id']}: {pred_p}")
            gstate = fr['derived_gripper_capture_state']
            if gstate is None or gstate.source != 'measured' or gstate.opening_m is None:
                raise ValueError(f"Refusing non-measured gripper opening in 18C map build for {fspec['frame_id']}")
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
                pred_target_mask=pred.get('pred_target_mask'),
                config=rf_cfg,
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
            val_rec = ver['recomputed']
            allow_excl = bool(val_rec['allow_target_exclusion_from_env']) and bool(fspec.get('allow_target_exclusion_after_mv', True))
            excl_target = val_rec['exclude_mask'] if allow_excl else None

            integ = mapper.integrate_frame(
                depth_m=fr['depth_m'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                valid_depth=fr['valid_depth'],
                exclude_mask=excl_target,
                robot_exclude_mask=rf_res['robot_confirmed_mask'],
                robot_filter_meta=rf_res['summary'],
                rgb=fr['rgb'],
                view_name=f"{fspec['tag']}_{fspec['view_name']}",
                robot_mask_applied=True,
            )
            integ_rows.append({
                'tag': fspec['tag'],
                'frame_id': fspec['frame_id'],
                'target_excluded_from_env': bool(excl_target is not None),
                'measured_gripper_opening_m': float(gstate.opening_m),
                'integrate': integ,
            })
            binding_shas.append(val_rec['fingerprints']['binding_sha256'])
            frame_shas.append(fr['file_sha256'])
            pred_shas.append(pred['file_sha256'])

        grid, diag = mapper.compute_esdf_grid(name=f'b2_nvblox_18c_{map_key}')
        grid.metadata['robot_body_mask_applied'] = True
        grid.metadata['binding_verified'] = True
        grid.metadata['binding_sha256s'] = binding_shas
        grid.metadata['source_frame_sha256s'] = frame_shas
        grid.metadata['fresh_pred_npz_sha256s'] = pred_shas
        grid.metadata['fresh_from_18b_sync_rgbd'] = True
        grid.metadata['view_sequence'] = [f['tag'] for f in job['frames_in_order']]

        gpath = save_esdf_grid_npz(grid, maps_dir / f'{map_key}.npz')
        results[map_key] = {
            'built': True,
            'grid_file': str(gpath.relative_to(out_dir)),
            'grid_file_sha256': sha256_file(gpath),
            'map_version_hash': grid.map_version_hash(),
            'view_sequence': [f['tag'] for f in job['frames_in_order']],
            'n_views_integrated': len(integ_rows),
            'per_frame_integrate': integ_rows,
            'diag': diag,
        }
        print(
            f"[18C-Map B2] {map_key:24s} | views={results[map_key]['view_sequence']} "
            f"| obs={grid.summary_stats()['observed_voxels']:5d} | hash={grid.map_version_hash()} "
            f"| esdf_ms={diag['esdf_compute_ms']}",
            flush=True,
        )
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'b2_nvblox',
        'fresh_from_18b_sync_rgbd': True,
        'total_wall_s': round(time.perf_counter() - t_all0, 3),
        'maps': results,
    }
    (maps_dir / 'b2_nvblox_maps_report.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )


def stage_edgegrasp(out_dir: Path, *, seed: int = 42) -> None:
    """18C：对单视 F1 与双视 O+F1 新目标点云各自推理 EdgeGraspNet ckpt-180 (seed=42) + 15G 同前筛。"""
    from mobile_manipulator.grasping.generators import create_grasp_generator
    from mobile_manipulator.grasping.generators.edgegrasp import sha256_file as eg_sha256
    from mobile_manipulator.grasping.interface import GraspObservationInput

    t0 = time.perf_counter()
    inputs_dir = out_dir / '18c/inputs'
    cands_dir = out_dir / '18c/candidates'
    cands_dir.mkdir(parents=True, exist_ok=True)

    gen = create_grasp_generator('edgegrasp_std', device='cuda', seed=int(seed))
    ckpt_hashes = {p.name: eg_sha256(p) for p in gen.generator.ckpt_files}

    group_keys = ('single_view_F1', 'dual_view_O_F1')
    missing_meta = [g for g in group_keys if not (inputs_dir / f'{g}_pred_input.json').is_file()]
    if missing_meta:
        raise FileNotFoundError(
            f'Missing prepare output pred_input.json for groups {missing_meta} in {inputs_dir} (run prepare stage first)'
        )

    for group_key in group_keys:
        meta_p = inputs_dir / f'{group_key}_pred_input.json'
        meta = json.loads(meta_p.read_text(encoding='utf-8'))
        if not meta.get('perception_ready', False):
            out_c = cands_dir / f'{group_key}__edgegrasp_std.json'
            out_c.write_text(json.dumps({
                'group_key': group_key,
                'skipped': True,
                'reason': meta.get('stopped_reason', 'perception_not_ready'),
                'frozen_candidates': [],
            }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            continue

        npz_in_p = _resolve_under_out_dir(out_dir, meta['npz_file'])
        if not npz_in_p.is_file():
            raise FileNotFoundError(f'Missing prepared pointcloud NPZ for {group_key}: {npz_in_p}')
        with np.load(npz_in_p, allow_pickle=False) as z:
            t_pts = np.asarray(z['target_points_w'], dtype=np.float64)
            o_pts = np.asarray(z['obstacle_points_w'], dtype=np.float64)
            T_cam_latest = np.asarray(z['T_world_camera_latest'], dtype=np.float64)
            cam_poses_all = np.asarray(z['camera_poses_w'], dtype=np.float64)
            bp = tuple(float(v) for v in z['base_pose_w'])

        ed = meta.get('est_geometry')
        est_obj = None
        if ed and ed.get('valid'):
            est_obj = SingleViewGeometryEstimate(
                valid=True,
                failure_reason='',
                est_shape=str(ed['est_shape']),
                est_center_w=tuple(float(v) for v in ed['est_center_w']),
                est_size_xyz=tuple(float(v) for v in ed['est_size_xyz']),
                est_yaw_rad=float(ed['est_yaw_rad']),
                valid_points=int(ed['valid_points']),
                fit_residual_mm=float(ed['fit_residual_mm']),
                width_uncertainty_m=float(ed['width_uncertainty_m']),
            )

        obs = GraspObservationInput(
            target_points_w=t_pts,
            obstacle_points_w=o_pts,
            base_pose_w=bp,
            camera_poses_w=tuple(cam_poses_all[i] for i in range(len(cam_poses_all))),
            floor_z_m=float(meta['floor_z_m']),
            shelf_front_edge_x=float(meta['shelf_front_edge_x']),
            shelf_clearance_m=float(meta['shelf_clearance_m']),
            retract_mode=str(meta['retract_mode']),
            target_class=str(meta['target_class']),
            est_geometry=est_obj,
            T_world_camera_latest=T_cam_latest,
        )

        # 每组以固定 seed=42 独立推理，确保同预算可复现
        gen.generator.seed = int(seed)
        t_g0 = time.perf_counter()
        raw_props = gen.generate(obs)
        res_inf = gen.last_result
        pf = prefilter_and_serialize_proposals(raw_props, obs, method_name='edgegrasp_std', max_keep=4)
        pf['group_key'] = group_key
        pf['skipped'] = False
        pf['inference_meta'] = {
            'version_tag': gen.generator.version_tag,
            'seed': int(seed),
            'fresh_inference_from_18b_sync_pointcloud': True,
            'reused_historical_candidates': False,
            'input_target_points_count': int(len(t_pts)),
            'input_target_points_sha256': meta['target_points_sha256'],
            'n_total_edges_before_mask': int(res_inf.n_total_edges_before_mask) if res_inf else 0,
            'n_valid_edges_scored': int(res_inf.n_valid_edges_scored) if res_inf else 0,
            'timings_ms': dict(res_inf.timings_ms) if res_inf else {},
            'peak_vram_mb': float(res_inf.peak_vram_mb) if res_inf else 0.0,
            'load_time_s': float(gen.generator.load_time_s),
            'ckpt_sha256': ckpt_hashes,
            'group_wall_s': round(time.perf_counter() - t_g0, 3),
            'total_wall_s': round(time.perf_counter() - t0, 3),
        }
        cand_p = cands_dir / f'{group_key}__edgegrasp_std.json'
        cand_p.write_text(json.dumps(pf, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(
            f"[18C-EdgeGrasp] {group_key:16s} | pts={len(t_pts):5d} | raw={pf['funnel']['n_raw_proposals']} "
            f"-> L1={pf['funnel']['n_l1_pass']} -> col={pf['funnel']['n_online_collision_pass']} "
            f"-> rm4d={pf['funnel']['n_rm4d_pass']} -> frozen={pf['funnel']['n_frozen_selected']} "
            f"| ids={[c['candidate_id'] for c in pf['frozen_candidates']]} | vram={pf['inference_meta']['peak_vram_mb']}MB",
            flush=True,
        )


def stage_plan(out_dir: Path, *, seed: int = 42, max_attempts: int = 2) -> None:
    """18C：以同一 F1 实测起点在单视 B2 与双视 B2 图上按 exp17 同预算重规划并写完整溯源。"""
    curobo_root = ROOT / 'third_party' / 'curobo'
    if str(curobo_root) not in sys.path:
        sys.path.insert(0, str(curobo_root))
    import torch
    from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter

    t_all0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    traj_dir = out_dir / '18c/trajectories'
    traj_dir.mkdir(parents=True, exist_ok=True)
    t_ad0 = time.perf_counter()
    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=64,
        max_voxel_dims_m=(1.0, 1.0, 0.8),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=1,
    )
    adapter_init_ms = round((time.perf_counter() - t_ad0) * 1000.0, 2)

    groups_report: dict[str, Any] = {}
    group_specs = [
        ('single_view_F1', 'B2_1v_F1_filtered'),
        ('dual_view_O_F1', 'B2_2v_O_F1_filtered'),
    ]

    for group_key, map_key in group_specs:
        meta_p = out_dir / f'18c/inputs/{group_key}_pred_input.json'
        cand_p = out_dir / f'18c/candidates/{group_key}__edgegrasp_std.json'
        map_p = out_dir / f'18c/maps/b2_nvblox/{map_key}.npz'
        if not meta_p.is_file():
            raise FileNotFoundError(f'Missing prepared input metadata for {group_key}: {meta_p}')
        im = json.loads(meta_p.read_text(encoding='utf-8'))
        if not im.get('perception_ready', False):
            groups_report[group_key] = {'skipped': True, 'reason': im.get('stopped_reason', 'perception_not_ready')}
            continue
        if not cand_p.is_file():
            raise FileNotFoundError(f'Missing EdgeGrasp candidates for enabled group {group_key}: {cand_p}')
        if not map_p.is_file():
            raise FileNotFoundError(f'Missing B2 ESDF map for enabled group {group_key}: {map_p}')

        cobj = json.loads(cand_p.read_text(encoding='utf-8'))
        if cobj.get('skipped', False):
            groups_report[group_key] = {'skipped': True, 'reason': cobj.get('reason', 'candidates_skipped')}
            continue

        with np.load(_resolve_under_out_dir(out_dir, im['npz_file']), allow_pickle=False) as z:
            q_start = np.asarray(z['q_view_actual'], dtype=np.float64).reshape(6)
            t_pts_prov = (
                np.asarray(z['provenance_target_points_w'], dtype=np.float64)
                if 'provenance_target_points_w' in z.files
                else np.asarray(z['target_points_w'], dtype=np.float64)
            )
        base_pose_w = tuple(float(v) for v in im['start_base_pose_w'])
        static_shapes = list(im['static_fixture_shapes'])

        f1_fr = load_replay_frame_readonly(
            _resolve_under_out_dir(out_dir, im.get('start_frame_rel') or im['start_frame_path']),
            view_name=str(im['start_view_name']),
            frame_id=str(im['start_frame_id']),
            require_synchronized_frame=True,
        )
        if not (f1_fr['sync_roundtrip_verified'] and f1_fr['eligible_as_trusted_planning_start']):
            raise ValueError(f"Refusing to plan from unverified/untrusted F1 frame: {im['start_frame_id']}")
        gstate_start = f1_fr['derived_gripper_capture_state']

        proxy_d = im.get('predicted_target_proxy')
        proxy_spec = None
        proxy_T = None
        if proxy_d is not None:
            proxy_spec = EstimatedObjectSpec(
                name='pred_target_proxy',
                shape=str(proxy_d['shape']),
                size=tuple(float(v) for v in proxy_d['size_xyz']),
            )
            proxy_T = np.asarray(proxy_d['world_pose_4x4'], dtype=np.float64)

        esdf_g = load_esdf_grid_npz(map_p)
        start_lim = adapter.check_q_within_limits(q_start)
        if not start_lim['within_limits']:
            raise RuntimeError(f'Refusing to plan from out-of-comfort-limit F1 start pose: {start_lim}')

        load_info = adapter.load_hybrid_scene(
            base_pose_w=base_pose_w,
            esdf_grid_world=esdf_g,
            cuboid_shapes_world=static_shapes,
            online_target_spec=proxy_spec,
            online_target_world_pose=proxy_T,
            unknown_as_occupied=False,
            force=True,
        )
        map_meta_prov = {
            'map_version_hash': esdf_g.map_version_hash(),
            'backend_name': esdf_g.backend_name,
            'robot_body_mask_applied': bool(esdf_g.metadata.get('robot_body_mask_applied', False)),
        }

        cands = list(cobj.get('frozen_candidates', []))
        cand_rows = []
        for c in cands:
            cid = str(c['candidate_id'])
            gap_m = float(c['pregrasp_opening_m'])
            adapter.set_finger_gap(gap_m)
            eef_pre_w = np.asarray(c['eef_pregrasp_pos_w'], dtype=np.float64)
            eef_R_w = np.asarray(c['eef_R_w'], dtype=np.float64)

            ik_res = adapter.solve_ik_world(
                eef_pos_w=eef_pre_w,
                eef_R_w=eef_R_w,
                base_pose_w=base_pose_w,
                q_seed_rad=q_start,
                return_seeds=16,
            )
            plan_res = adapter.plan_pose_world(
                q_start_rad=q_start,
                eef_pos_w=eef_pre_w,
                eef_R_w=eef_R_w,
                base_pose_w=base_pose_w,
                max_attempts=int(max_attempts),
                enable_graph_attempt=1,
                enforce_start_limits=True,
                return_trajectory_array=True,
                include_waypoint_sphere_audit=True,
            )

            prov = build_planning_input_provenance(
                frame_reports=im['per_frame_reports'],
                latest_frame=f1_fr,
                gripper_state=gstate_start,
                target_points_w=t_pts_prov,
                predicted_target_proxy=proxy_d,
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
            if plan_res['success'] and 'q_traj_rad' in plan_res:
                q_traj = plan_res.pop('q_traj_rad')
                tp = traj_dir / f'C06_18c__{group_key}__{cid}__{map_key}.npz'
                np.savez_compressed(
                    tp,
                    q_traj_rad=q_traj.astype(np.float64),
                    q_start_rad=q_start.astype(np.float64),
                    base_pose_w=np.asarray(base_pose_w, dtype=np.float64),
                    eef_pregrasp_pos_w=eef_pre_w.astype(np.float64),
                    eef_R_w=eef_R_w.astype(np.float64),
                    pregrasp_opening_m=np.array(gap_m, dtype=np.float64),
                    planner_success=np.array([True], dtype=bool),
                    provenance_json=np.array(json.dumps(prov, indent=2, ensure_ascii=False)),
                )
                traj_rel = str(tp.relative_to(out_dir))
                traj_sha = sha256_file(tp)
            else:
                plan_res.pop('q_traj_rad', None)

            plan_res.pop('per_waypoint_sphere_audit', None)
            plan_res.pop('per_waypoint_max_collision_cost_m', None)

            cand_rows.append({
                'candidate_id': cid,
                'prefilter_rank': int(c.get('prefilter_rank', 0)),
                'raw_quality_score': c.get('raw_quality_score'),
                'rm4d_score': c.get('rm4d_score'),
                'grasp_width_mm': round(float(c['grasp_width_m']) * 1000.0, 2),
                'pregrasp_opening_mm': round(gap_m * 1000.0, 2),
                'selected_flip_180': bool(c['selected_flip_180']),
                'eef_pregrasp_pos_w': [round(float(v), 6) for v in eef_pre_w],
                'eef_R_w': [[round(float(x), 7) for x in row] for row in eef_R_w],
                'ik': ik_res,
                'plan': plan_res,
                'trajectory_file': traj_rel,
                'trajectory_file_sha256': traj_sha,
                'provenance': prov,
                'eligible_for_physical_submission': False,
            })

        n_ik = sum(1 for r in cand_rows if r['ik']['ik_success'])
        n_pl = sum(1 for r in cand_rows if r['plan']['success'])
        first_ok = next((r['candidate_id'] for r in cand_rows if r['plan']['success']), None)
        groups_report[group_key] = {
            'skipped': False,
            'map_key': map_key,
            'map_version_hash': esdf_g.map_version_hash(),
            'scene_load': load_info,
            'start_base_pose_w': list(base_pose_w),
            'start_q_view_actual_check': start_lim,
            'predicted_target_proxy': proxy_d,
            'n_candidates': len(cand_rows),
            'n_ik_success': n_ik,
            'n_plan_success': n_pl,
            'first_planned_candidate_id': first_ok,
            'candidates': cand_rows,
        }
        print(
            f"[18C-Plan] {group_key:16s} | {map_key:20s} | map={esdf_g.map_version_hash()} "
            f"| ik={n_ik}/{len(cand_rows)} | plan_ok={n_pl}/{len(cand_rows)} "
            f"| first_ok={first_ok}",
            flush=True,
        )

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    adapter.destroy()
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_from_18b_sync_rgbd': True,
        'eligible_for_physical_submission': False,
        'protocol': {
            'seed': int(seed),
            'max_attempts': int(max_attempts),
            'limit_mode': 'comfort',
            'enforce_start_limits': True,
            'max_candidates_per_group': 4,
            'flip_policy': 'first_legal_flip_from_prefilter',
        },
        'adapter_init_ms': adapter_init_ms,
        'total_wall_s': round(time.perf_counter() - t_all0, 3),
        'peak_vram_mb': peak_vram_mb,
        'groups': groups_report,
    }
    out_p = out_dir / '18c/18c_fresh_planning_report.json'
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[18C-Plan] Saved {out_p} (peak VRAM {peak_vram_mb} MB, wall {rep["total_wall_s"]}s)', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='exp18C isolated-env stage worker.')
    ap.add_argument('--stage', choices=('seg', 'map_b2', 'edgegrasp', 'plan'), required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-attempts', type=int, default=2)
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    if args.stage == 'seg':
        stage_seg(out_dir)
    elif args.stage == 'map_b2':
        stage_map_b2(out_dir)
    elif args.stage == 'edgegrasp':
        stage_edgegrasp(out_dir, seed=int(args.seed))
    elif args.stage == 'plan':
        stage_plan(out_dir, seed=int(args.seed), max_attempts=int(args.max_attempts))


if __name__ == '__main__':
    main()
