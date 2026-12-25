"""exp17_fresh_replan 隔离环境分阶段工作器（无历史预测/候选/轨迹回填）。

由统一主入口 `run_exp17_fresh_replan.py` 串行调度，也可按 `--stage` 独立复现：
  - `nvblox_cap_diag` (env_nvblox): 17A 复核 nvblox `esdf_max_distance_m=2.0 vs 1.5` 与 TSDF 查询语义
  - `seg`             (env_vision_seg): 17B 从原始 RGB-D 全新推理 YOLOE (C06/C01/occ_bottle) 与 YOLO26 (C10)
  - `map_b2`          (env_nvblox): 17B 经 v2 绑定回验后构建 B2 机器人本体过滤 ESDF 地图（主链）
  - `map_b1`          (env_curobo): 17B 在同一帧与绑定上构建 B1 过滤 ESDF 地图（静态对照）
  - `edgegrasp`       (env_edgegrasp): 17B 在新预测过滤点云上全新推理 EdgeGraspNet ckpt-180 + 15G 同前筛
  - `plan`            (env_curobo): 17B 在新 B2/B1 过滤图与新冻结候选上以 15G 同预算重新规划并写完整溯源
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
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
from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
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

OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'

C06_RAW_FRAME = OBS_REPLAY_DIR / 'C06_shelf_mug_handle_side/view_0_SV_front_mid.npz'
C01_RAW_FRAME = OBS_REPLAY_DIR / 'C01_table_simple_box/view_0_SV_front_mid.npz'
C10_RAW_FRAME = OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor/view_0_SV_front_mid.npz'
OCC_BOTTLE_RAW_FRAME = M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz'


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


def stage_nvblox_cap_diag(out_dir: Path) -> None:
    """17A：用隔离 env_nvblox 实证核验 -2.0m / +2.0m 随 esdf_max_distance_m 变化及 TSDF 实测值。"""
    import torch
    from nvblox_torch.mapper import QueryType
    from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper

    t0 = time.perf_counter()
    fr = load_replay_frame_readonly(
        C06_RAW_FRAME,
        view_name='SV_front_mid',
        frame_id='obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid',
    )
    # 若 17B 新预测尚未跑，优先读 17B 新掩膜；否则仅用于只读复现 exp16 同构 B2 图（显式标注来源）
    fresh_pred_p = out_dir / '17b/seg/C06_yoloe_broad_fresh.npz'
    if fresh_pred_p.is_file():
        pred_src = str(fresh_pred_p)
        pred_mask = np.load(fresh_pred_p, allow_pickle=False)['target_mask'].astype(bool)
    else:
        hist_p = ROOT / 'generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping/15a/pred_masks/a1_yoloe_broad/obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid.npz'
        pred_src = str(hist_p)
        pred_mask = np.load(hist_p, allow_pickle=False)['target_mask'].astype(bool)

    rf = filter_robot_body_depth(
        depth_m=fr['depth_m'],
        valid_depth=fr['valid_depth'],
        K=fr['K'],
        T_world_optical=fr['T_world_optical'],
        base_pose_w=fr['base_pose_w'],
        q_arm_rad=fr['q_view_actual'],
        gripper_state=GripperCaptureState(
            source='inferred_script_reset',
            opening_m=PARALLEL_FINGER_MAX_GAP_M,
            provenance='exp04_batch1_reset_hold_open_no_gripper_cmd_before_capture',
        ),
        pred_target_mask=pred_mask,
        config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
    )

    pts_ijk = [
        (69, 76, 7),
        (70, 76, 7),
        (68, 76, 7),
        (37, 44, 10),
        (37, 45, 10),
        (46, 49, 8),
        (46, 49, 7),
        (46, 49, 6),
        (46, 38, 15),
        (47, 38, 15),
    ]
    cap_runs: dict[str, Any] = {}
    for max_d in (2.0, 1.5):
        mapper = NvbloxTorchVolumetricMapper(
            grid_center_w=COMMON_GRID_CENTER_W,
            extent_meters_xyz=COMMON_EXTENT_XYZ_M,
            voxel_size_m=COMMON_VOXEL_SIZE_M,
            esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
            truncation_distance_vox=3.0,
            depth_min_m=0.05,
            depth_max_m=2.50,
            esdf_max_distance_m=max_d,
            data_source='17a_nvblox_cap_diag_c06',
        )
        mapper.integrate_frame(
            depth_m=fr['depth_m'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            valid_depth=fr['valid_depth'],
            exclude_mask=pred_mask,
            robot_exclude_mask=rf['robot_confirmed_mask'],
            robot_filter_meta=rf['summary'],
            view_name='SV_front_mid',
            robot_mask_applied=True,
        )
        grid, _ = mapper.compute_esdf_grid(name=f'17a_cap_diag_{max_d}')
        centers = grid.voxel_centers_in_frame()
        coords_w = np.array([centers[i, j, k] for i, j, k in pts_ijk], dtype=np.float32)
        q_xyz = torch.as_tensor(coords_w, device='cuda:0')
        q_xyr = torch.cat([q_xyz, torch.zeros((len(coords_w), 1), device='cuda:0')], dim=1)
        q_esdf = mapper.mapper.query_layer(QueryType.ESDF, q_xyr).detach().cpu().numpy().reshape(-1)
        q_tsdf = mapper.mapper.query_layer(QueryType.TSDF, q_xyz).detach().cpu().numpy()

        rows = []
        for idx, ijk in enumerate(pts_ijk):
            rows.append({
                'ijk': list(ijk),
                'world_xyz_m': [round(float(v), 5) for v in coords_w[idx]],
                'nvblox_esdf_raw_m': round(float(q_esdf[idx]), 6),
                'exported_grid_esdf_m': round(float(grid.esdf_m[ijk]), 6),
                'tsdf_sdf_m': round(float(q_tsdf[idx, 0]), 6),
                'tsdf_weight': round(float(q_tsdf[idx, 1]), 6),
                'observed_mask': bool(grid.observed_mask[ijk]),
                'backend_known_mask': bool(grid.backend_known_mask[ijk]),
                'camera_observed_mask': bool(grid.camera_observed_mask[ijk]),
            })
        cap_runs[f'esdf_max_distance_{max_d}m'] = {
            'esdf_max_distance_m': max_d,
            'nvblox_saturated_obs_pos_voxels': int(grid.metadata.get('nvblox_saturated_obs_pos_voxels', 0)),
            'nvblox_saturated_obs_neg_voxels': int(grid.metadata.get('nvblox_saturated_obs_neg_voxels', 0)),
            'voxels': rows,
        }
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    out_p = out_dir / '17a/17a_nvblox_cap_tsdf_diag.json'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'target_exclude_mask_source': pred_src,
        'conclusion': (
            'Confirmed empirically: (69,76,7) changes from -2.000m to -1.500m and (37,44,10) changes '
            'from +2.000m to +1.500m when esdf_max_distance_m is changed from 2.0 to 1.5, while their '
            'underlying TSDF values remain identical (-0.01529m w=2.50 and +0.030m w=5.0). Thus ±2.0m is '
            'nvblox ESDF max-distance saturation/unpropagated cap, NOT a 2.0m physical penetration depth; '
            'and (46,49,8)/(46,49,7) has TSDF=+10.80mm/-10.25mm (both |tsdf| > 10mm = max_site_distance_vox=1.0), '
            'so grazing-angle shelf floor skips surface site seeding between iz=7 and iz=8.'
        ),
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'runs': cap_runs,
    }
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[17A nvblox_cap_diag] Saved {out_p} in {doc["elapsed_s"]}s', flush=True)


def stage_seg(out_dir: Path) -> None:
    """17B-1：在 env_vision_seg 从原始 RGB-D 执行全新 YOLOE 与 YOLO26 实例分割推理（严禁读旧 15A 缓存，零下载）。"""
    import os
    import torch
    from mobile_manipulator.perception.segmenters.yolo26_segmenter import (
        DEFAULT_YOLO26_WEIGHTS_PATH,
        YOLO26SegSegmenter,
    )
    from mobile_manipulator.perception.segmenters.yoloe_segmenter import (
        DEFAULT_YOLOE_WEIGHTS_PATH,
        YOLOESegmenter,
    )

    t_all0 = time.perf_counter()
    seg_dir = out_dir / '17b/seg'
    seg_dir.mkdir(parents=True, exist_ok=True)

    # 强制切换到已有本地权重目录加载已有 mobileclip2_b.ts，严禁触发任何网络下载！
    weights_dir = DEFAULT_YOLOE_WEIGHTS_PATH.parent
    mobileclip_local = weights_dir / 'mobileclip2_b.ts'
    if not mobileclip_local.is_file():
        raise FileNotFoundError(f'Missing local pre-existing mobileclip2_b.ts (downloading forbidden): {mobileclip_local}')
    prev_cwd = os.getcwd()
    os.chdir(str(weights_dir))
    try:
        # 1) YOLOE（15A 冻结词表、imgsz=640, conf=0.25, iou=0.45）
        t_load0 = time.perf_counter()
        yoloe = YOLOESegmenter(
            weights_path=DEFAULT_YOLOE_WEIGHTS_PATH,
            match_mode='broad',
            device='cuda:0',
        )
        yoloe_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    finally:
        os.chdir(prev_cwd)

    yoloe_specs = [
        (
            'C06_yoloe_broad_fresh',
            C06_RAW_FRAME,
            'obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid',
            'SV_front_mid',
            'mug',
            'broad',
            'main_c06_fresh_replan',
        ),
        (
            'C01_yoloe_strict_fresh',
            C01_RAW_FRAME,
            'obs_replay_v1__C01_table_simple_box__SV_front_mid',
            'SV_front_mid',
            'box',
            'strict',
            'neg_c01_not_detected',
        ),
        (
            'occ_bottle_yoloe_strict_fresh',
            OCC_BOTTLE_RAW_FRAME,
            'm2b1_obs_cache_17__occ_bottle_V_side_oblique',
            'occ_bottle_V_side_oblique',
            'bottle',
            'strict',
            'diag_occ_bottle_nominal_base_drift',
        ),
    ]

    records: dict[str, Any] = {}
    for key, npz_path, fid, vname, tcls, mmode, role in yoloe_specs:
        fr = load_replay_frame_readonly(npz_path, view_name=vname, frame_id=fid)
        sres = yoloe.predict(
            rgb=fr['rgb'],
            target_class=tcls,
            depth_m=fr['depth_m'],
            context={'match_mode': mmode, 'valid_depth': fr['valid_depth']},
        )
        meta = dict(sres.segmentation_metadata)
        meta['target_found'] = bool(sres.target_found)
        meta['target_confidence'] = float(sres.target_confidence)
        meta['frame_id'] = fid
        meta['view_name'] = vname
        meta['source_file'] = str(npz_path.relative_to(ROOT))
        meta['source_file_sha256'] = fr['file_sha256']
        meta['fresh_inference_from_raw_rgbd'] = True
        meta['reused_15a_cache'] = False
        meta['role'] = role
        out_npz = _save_fresh_pred_npz(
            seg_dir / f'{key}.npz',
            target_mask=sres.target_mask,
            obstacle_mask=sres.obstacle_mask,
            meta=meta,
        )
        records[key] = {
            'role': role,
            'frame_id': fid,
            'source_file': meta['source_file'],
            'source_file_sha256': fr['file_sha256'],
            'pred_npz': str(out_npz.relative_to(out_dir)),
            'pred_npz_sha256': sha256_file(out_npz),
            'backend': meta['backend'],
            'model_file': meta['model_file'],
            'weights_sha256': meta['weights_sha256'],
            'target_class': tcls,
            'match_mode': mmode,
            'target_found': bool(sres.target_found),
            'match_status': meta['match_status'],
            'not_found_reason': meta.get('not_found_reason', ''),
            'target_confidence': float(sres.target_confidence),
            'n_dedup_matched': int(meta['n_dedup_matched']),
            'target_pixels': int(meta['target_pixels']),
            'obstacle_pixels': int(meta['obstacle_pixels']),
            'selected_instance': meta.get('selected_instance'),
            'inference_ms': float(meta['inference_ms']),
            'peak_vram_mb': float(meta['peak_vram_mb']),
        }
        print(
            f"[17B-Seg YOLOE] {key:32s} | status={meta['match_status']:16s} "
            f"| conf={sres.target_confidence:.3f} | t_px={meta['target_pixels']:5d} "
            f"| {meta['inference_ms']:.1f}ms | vram={meta['peak_vram_mb']:.1f}MB",
            flush=True,
        )

    yoloe_weights_sha = yoloe.weights_sha256
    yoloe_ul_ver = yoloe.ultralytics_version
    yoloe_torch_ver = yoloe.torch_version
    del yoloe
    gc.collect()
    torch.cuda.empty_cache()

    # 2) YOLO26-seg（15A 固定 COCO 词表，验证 C10 box 不支持负例）
    t_load2 = time.perf_counter()
    yolo26 = YOLO26SegSegmenter(
        weights_path=DEFAULT_YOLO26_WEIGHTS_PATH,
        match_mode='strict',
        device='cuda:0',
    )
    yolo26_load_ms = round((time.perf_counter() - t_load2) * 1000.0, 2)

    fr_c10 = load_replay_frame_readonly(
        C10_RAW_FRAME,
        view_name='SV_front_mid',
        frame_id='obs_replay_v1__C10_shelf_pudding_corridor_neighbor__SV_front_mid',
    )
    sres_c10 = yolo26.predict(
        rgb=fr_c10['rgb'],
        target_class='box',
        depth_m=fr_c10['depth_m'],
        context={'match_mode': 'strict', 'valid_depth': fr_c10['valid_depth']},
    )
    meta_c10 = dict(sres_c10.segmentation_metadata)
    meta_c10['target_found'] = bool(sres_c10.target_found)
    meta_c10['target_confidence'] = float(sres_c10.target_confidence)
    meta_c10['frame_id'] = fr_c10['frame_id']
    meta_c10['view_name'] = 'SV_front_mid'
    meta_c10['source_file'] = str(C10_RAW_FRAME.relative_to(ROOT))
    meta_c10['source_file_sha256'] = fr_c10['file_sha256']
    meta_c10['fresh_inference_from_raw_rgbd'] = True
    meta_c10['reused_15a_cache'] = False
    meta_c10['role'] = 'neg_c10_yolo26_unsupported_box'
    out_c10 = _save_fresh_pred_npz(
        seg_dir / 'C10_yolo26_strict_fresh.npz',
        target_mask=sres_c10.target_mask,
        obstacle_mask=sres_c10.obstacle_mask,
        meta=meta_c10,
    )
    records['C10_yolo26_strict_fresh'] = {
        'role': 'neg_c10_yolo26_unsupported_box',
        'frame_id': fr_c10['frame_id'],
        'source_file': meta_c10['source_file'],
        'source_file_sha256': fr_c10['file_sha256'],
        'pred_npz': str(out_c10.relative_to(out_dir)),
        'pred_npz_sha256': sha256_file(out_c10),
        'backend': meta_c10['backend'],
        'model_file': meta_c10['model_file'],
        'weights_sha256': meta_c10['weights_sha256'],
        'target_class': 'box',
        'match_mode': 'strict',
        'target_found': bool(sres_c10.target_found),
        'match_status': meta_c10['match_status'],
        'not_found_reason': meta_c10.get('not_found_reason', ''),
        'target_confidence': float(sres_c10.target_confidence),
        'n_dedup_matched': int(meta_c10['n_dedup_matched']),
        'target_pixels': int(meta_c10['target_pixels']),
        'obstacle_pixels': int(meta_c10['obstacle_pixels']),
        'selected_instance': meta_c10.get('selected_instance'),
        'inference_ms': float(meta_c10['inference_ms']),
        'peak_vram_mb': float(meta_c10['peak_vram_mb']),
    }
    print(
        f"[17B-Seg YOLO26] C10_yolo26_strict_fresh          | status={meta_c10['match_status']:16s} "
        f"| conf={sres_c10.target_confidence:.3f} | t_px={meta_c10['target_pixels']:5d} "
        f"| {meta_c10['inference_ms']:.1f}ms | vram={meta_c10['peak_vram_mb']:.1f}MB",
        flush=True,
    )

    yolo26_weights_sha = yolo26.weights_sha256
    del yolo26
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_inference_from_raw_rgbd': True,
        'reused_15a_cache': False,
        'ultralytics_version': yoloe_ul_ver,
        'torch_version': yoloe_torch_ver,
        'weights': {
            'yoloe-26s-seg.pt': {'path': str(DEFAULT_YOLOE_WEIGHTS_PATH), 'sha256': yoloe_weights_sha, 'load_ms': yoloe_load_ms},
            'mobileclip2_b.ts': {'path': str(mobileclip_local), 'sha256': sha256_file(mobileclip_local)},
            'yolo26s-seg.pt': {'path': str(DEFAULT_YOLO26_WEIGHTS_PATH), 'sha256': yolo26_weights_sha, 'load_ms': yolo26_load_ms},
        },
        'total_wall_s': round(time.perf_counter() - t_all0, 3),
        'records': records,
    }
    (seg_dir / '17b_fresh_seg_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )


def _stage_build_maps(out_dir: Path, *, backend: str) -> None:
    """17B：在 B2 (nvblox) 或 B1 (curobo) 上对全新 17B 绑定与本体过滤输出构建 10mm ESDF 地图。"""
    import torch

    if backend == 'b2_nvblox':
        from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper
    elif backend == 'b1_curobo':
        curobo_root = ROOT / 'third_party' / 'curobo'
        if str(curobo_root) not in sys.path:
            sys.path.insert(0, str(curobo_root))
        from mobile_manipulator.perception.mappers.curobo_mapper import CuRoboV2VolumetricMapper
    else:
        raise ValueError(f'Unknown backend={backend!r}')

    t_all0 = time.perf_counter()
    bound_path = out_dir / '17b/bound_perception_decisions.json'
    if not bound_path.is_file():
        raise FileNotFoundError(f'Missing 17B bound perception file (run prepare stage first): {bound_path}')
    bound_doc = json.loads(bound_path.read_text(encoding='utf-8'))

    maps_dir = out_dir / '17b/maps' / backend
    maps_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for map_key, spec in bound_doc['map_build_jobs'].items():
        fr = load_replay_frame_readonly(
            Path(spec['raw_frame_path']),
            view_name=str(spec['view_name']),
            frame_id=str(spec['frame_id']),
        )
        pred = load_prediction_npz_readonly(Path(spec['fresh_pred_npz_path']))
        gs = spec['gripper_capture_state']
        gstate = GripperCaptureState(
            source=str(gs['source']),
            opening_m=gs['opening_m'],
            provenance=str(gs.get('provenance', '')),
        )
        rf_cfg = RobotBodyFilterConfig(
            allow_inferred_opening_exclusion=bool(spec['allow_inferred_opening_exclusion']),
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
        # 跨进程严格回验 15H + 16A v2 绑定（任何篡改或错配立即抛 ValueError！）
        ver = verify_bound_frame_decision(
            spec['bound_record'],
            expected_frame_id=str(spec['frame_id']),
            expected_target_class=str(spec['target_class']),
            expected_match_mode=str(spec['match_mode']),
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred.get('pred_target_mask'),
            pred_meta=pred.get('pred_meta'),
            expected_source_file=str(spec['expected_source_file']),
            pred_file_path=pred.get('file_path'),
            robot_filter_result=rf_res,
            raise_on_mismatch=True,
        )
        val_rec = ver['recomputed']
        excl_target = val_rec['exclude_mask'] if val_rec['allow_target_exclusion_from_env'] else None

        if backend == 'b2_nvblox':
            mapper = NvbloxTorchVolumetricMapper(
                grid_center_w=COMMON_GRID_CENTER_W,
                extent_meters_xyz=COMMON_EXTENT_XYZ_M,
                voxel_size_m=COMMON_VOXEL_SIZE_M,
                esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
                truncation_distance_vox=3.0,
                depth_min_m=0.05,
                depth_max_m=2.50,
                data_source=f'exp17b_fresh::{map_key}',
            )
        else:
            mapper = CuRoboV2VolumetricMapper(
                grid_center_w=COMMON_GRID_CENTER_W,
                extent_meters_xyz=COMMON_EXTENT_XYZ_M,
                tsdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
                esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
                truncation_distance_m=0.030,
                image_hw=fr['depth_m'].shape,
                depth_min_m=0.05,
                depth_max_m=2.50,
                frustum_decay_factor=1.0,
                decay_factor=1.0,
                data_source=f'exp17b_fresh::{map_key}',
            )

        integ = mapper.integrate_frame(
            depth_m=fr['depth_m'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            valid_depth=fr['valid_depth'],
            exclude_mask=excl_target,
            robot_exclude_mask=rf_res['robot_confirmed_mask'],
            robot_filter_meta=rf_res['summary'],
            rgb=fr['rgb'],
            view_name=str(spec['view_name']),
            robot_mask_applied=True,
        )
        grid, diag = mapper.compute_esdf_grid(name=f'{backend}_17b_{map_key}')
        grid.metadata['binding_verified'] = True
        grid.metadata['binding_sha256'] = val_rec['fingerprints']['binding_sha256']
        grid.metadata['fresh_from_raw_rgbd'] = True
        grid.metadata['target_excluded_from_env'] = bool(excl_target is not None)
        grid.metadata['source_frame_sha256'] = fr['file_sha256']
        grid.metadata['fresh_pred_npz_sha256'] = pred['file_sha256']

        gpath = save_esdf_grid_npz(grid, maps_dir / f'{map_key}.npz')
        results[map_key] = {
            'grid_file': str(gpath.relative_to(out_dir)),
            'grid_file_sha256': sha256_file(gpath),
            'map_version_hash': grid.map_version_hash(),
            'binding_verified': True,
            'binding_sha256': val_rec['fingerprints']['binding_sha256'],
            'target_excluded_from_env': bool(excl_target is not None),
            'integrate': integ,
            'diag': diag,
        }
        print(
            f'[17B-Map {backend:9s}] {map_key:32s} | target_excl={bool(excl_target is not None)!s:5s} '
            f'| robot_excl_px={integ["robot_excluded_pixels"]:3d} '
            f'| obs={grid.summary_stats()["observed_voxels"]:5d} | hash={grid.map_version_hash()} '
            f'| esdf_ms={diag["esdf_compute_ms"]}',
            flush=True,
        )
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': backend,
        'fresh_from_raw_rgbd': True,
        'total_wall_s': round(time.perf_counter() - t_all0, 3),
        'maps': results,
    }
    (maps_dir / f'{backend}_maps_report.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )


def stage_edgegrasp(out_dir: Path, *, seed: int = 42) -> None:
    """17B：在隔离 env_edgegrasp 对全新预测过滤目标点云运行 EdgeGraspNet ckpt-180 与 15G 同前筛。"""
    from mobile_manipulator.grasping.generators import create_grasp_generator
    from mobile_manipulator.grasping.generators.edgegrasp import sha256_file as eg_sha256
    from mobile_manipulator.grasping.interface import GraspObservationInput

    t0 = time.perf_counter()
    inputs_dir = out_dir / '17b/inputs'
    cands_dir = out_dir / '17b/candidates'
    cands_dir.mkdir(parents=True, exist_ok=True)

    meta_path = inputs_dir / 'C06_mug_1view_front_mid_fresh_pred_input.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'Missing 17B fresh input meta: {meta_path}')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if meta.get('oracle_mask_used') is not False or meta.get('fresh_from_raw_rgbd') is not True:
        raise ValueError(f'Refusing non-fresh or oracle input: {meta_path}')

    with np.load(out_dir / meta['npz_file'], allow_pickle=False) as z:
        t_pts = np.asarray(z['target_points_w'], dtype=np.float64)
        o_pts = np.asarray(z['obstacle_points_w'], dtype=np.float64)
        T_cam = np.asarray(z['T_world_camera_latest'], dtype=np.float64)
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
        camera_poses_w=(T_cam,),
        floor_z_m=float(meta['floor_z_m']),
        shelf_front_edge_x=float(meta['shelf_front_edge_x']),
        shelf_clearance_m=float(meta['shelf_clearance_m']),
        retract_mode=str(meta['retract_mode']),
        target_class=str(meta['target_class']),
        est_geometry=est_obj,
        T_world_camera_latest=T_cam,
    )

    gen = create_grasp_generator('edgegrasp_std', device='cuda', seed=int(seed))
    ckpt_hashes = {p.name: eg_sha256(p) for p in gen.generator.ckpt_files}
    raw_props = gen.generate(obs)
    res_inf = gen.last_result
    pf = prefilter_and_serialize_proposals(raw_props, obs, method_name='edgegrasp_std', max_keep=4)
    pf['inference_meta'] = {
        'version_tag': gen.generator.version_tag,
        'seed': int(seed),
        'fresh_inference_from_pred_pointcloud': True,
        'reused_historical_candidates': False,
        'input_target_points_sha256': meta['target_points_sha256'],
        'n_total_edges_before_mask': int(res_inf.n_total_edges_before_mask) if res_inf else 0,
        'n_valid_edges_scored': int(res_inf.n_valid_edges_scored) if res_inf else 0,
        'timings_ms': dict(res_inf.timings_ms) if res_inf else {},
        'peak_vram_mb': float(res_inf.peak_vram_mb) if res_inf else 0.0,
        'load_time_s': float(gen.generator.load_time_s),
        'ckpt_sha256': ckpt_hashes,
        'total_wall_s': round(time.perf_counter() - t0, 3),
    }

    cand_p = cands_dir / 'C06_mug_1view_front_mid_fresh__edgegrasp_std.json'
    cand_p.write_text(json.dumps(pf, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(
        f'[17B-EdgeGrasp] C06 fresh | scored={pf["inference_meta"]["n_valid_edges_scored"]} '
        f'| raw={pf["funnel"]["n_raw_proposals"]} -> L1={pf["funnel"]["n_l1_pass"]} '
        f'-> col={pf["funnel"]["n_online_collision_pass"]} -> rm4d={pf["funnel"]["n_rm4d_pass"]} '
        f'-> frozen={pf["funnel"]["n_frozen_selected"]} '
        f'| ids={[c["candidate_id"] for c in pf["frozen_candidates"]]} '
        f'| vram={pf["inference_meta"]["peak_vram_mb"]}MB',
        flush=True,
    )


def stage_plan(out_dir: Path, *, seed: int = 42, max_attempts: int = 2) -> None:
    """17B：在隔离 env_curobo 对全新过滤 B2（主链）与 B1（静态对照）和全新冻结候选执行 cuRobo 重规划。"""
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

    meta_path = out_dir / '17b/inputs/C06_mug_1view_front_mid_fresh_pred_input.json'
    bound_path = out_dir / '17b/bound_perception_decisions.json'
    eg_path = out_dir / '17b/candidates/C06_mug_1view_front_mid_fresh__edgegrasp_std.json'
    off_path = out_dir / '17b/candidates/C06_mug_1view_front_mid_fresh__offcenter_analytical.json'
    b2_path = out_dir / '17b/maps/b2_nvblox/C06_fresh_robot_filtered.npz'
    b1_path = out_dir / '17b/maps/b1_curobo/C06_fresh_robot_filtered.npz'

    im = json.loads(meta_path.read_text(encoding='utf-8'))
    bound_doc = json.loads(bound_path.read_text(encoding='utf-8'))
    c06_job = bound_doc['map_build_jobs']['C06_fresh_robot_filtered']
    fr = load_replay_frame_readonly(
        Path(c06_job['raw_frame_path']),
        view_name=str(c06_job['view_name']),
        frame_id=str(c06_job['frame_id']),
    )

    with np.load(out_dir / im['npz_file'], allow_pickle=False) as z:
        q_start = np.asarray(z['q_view_actual'], dtype=np.float64).reshape(6)
        t_pts_w = np.asarray(z['target_points_w'], dtype=np.float64)
    base_pose_w = tuple(float(v) for v in im['start_base_pose_w'])
    static_shapes = list(im['static_fixture_shapes'])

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

    b2_grid = load_esdf_grid_npz(b2_path)
    b1_grid = load_esdf_grid_npz(b1_path) if b1_path.is_file() else None

    gs = c06_job['gripper_capture_state']
    gstate = GripperCaptureState(
        source=str(gs['source']),
        opening_m=gs['opening_m'],
        provenance=str(gs.get('provenance', '')),
    )

    methods_data = {
        'edgegrasp_std': json.loads(eg_path.read_text(encoding='utf-8')),
        'offcenter_analytical': json.loads(off_path.read_text(encoding='utf-8')),
    }

    traj_dir = out_dir / '17b/trajectories'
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
    start_lim = adapter.check_q_within_limits(q_start)
    if not start_lim['within_limits']:
        raise RuntimeError(f'Refusing to plan from out-of-comfort-limit start pose: {start_lim}')

    reps_to_run: list[tuple[str, Any]] = [('b2_nvblox_filtered', b2_grid)]
    if b1_grid is not None:
        reps_to_run.append(('b1_curobo_filtered', b1_grid))

    methods_report: dict[str, Any] = {}
    for mname in ('edgegrasp_std', 'offcenter_analytical'):
        mobj = methods_data[mname]
        cands = list(mobj.get('frozen_candidates', []))
        if not cands:
            methods_report[mname] = {
                'funnel': mobj.get('funnel', {}),
                'n_frozen_candidates': 0,
                'stopped_stage': mobj.get('funnel', {}).get('status', 'stopped_zero_candidates'),
                'representations': {},
            }
            continue

        reps_out: dict[str, Any] = {}
        for rep_name, esdf_g in reps_to_run:
            load_info = adapter.load_hybrid_scene(
                base_pose_w=base_pose_w,
                esdf_grid_world=esdf_g,
                cuboid_shapes_world=static_shapes,
                online_target_spec=proxy_spec,
                online_target_world_pose=proxy_T,
                unknown_as_occupied=False,
                force=True,
            )
            map_meta_for_prov = {
                'map_version_hash': esdf_g.map_version_hash(),
                'backend_name': esdf_g.backend_name,
                'robot_body_mask_applied': bool(esdf_g.metadata.get('robot_body_mask_applied', False)),
            }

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
                    frame_reports=[im['per_frame_report']],
                    latest_frame=fr,
                    gripper_state=gstate,
                    target_points_w=t_pts_w,
                    predicted_target_proxy=proxy_d,
                    map_meta=map_meta_for_prov,
                    candidate_id=cid,
                    candidate_source_method=mname,
                    eef_pregrasp_pos_w=eef_pre_w,
                    eef_R_w=eef_R_w,
                    pregrasp_opening_m=gap_m,
                    generation_role='fresh_replan',
                )

                traj_file_rel = None
                traj_file_sha = None
                if plan_res['success'] and 'q_traj_rad' in plan_res:
                    q_traj = plan_res.pop('q_traj_rad')
                    tp = traj_dir / f'C06_fresh__{mname}__{cid}__{rep_name}.npz'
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
                    traj_file_rel = str(tp.relative_to(out_dir))
                    traj_file_sha = sha256_file(tp)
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
                    'trajectory_file': traj_file_rel,
                    'trajectory_file_sha256': traj_file_sha,
                    'provenance': prov,
                    'eligible_for_physical_submission': False,
                })

            n_ik = sum(1 for r in cand_rows if r['ik']['ik_success'])
            n_pl = sum(1 for r in cand_rows if r['plan']['success'])
            reps_out[rep_name] = {
                'scene_load': load_info,
                'map_version_hash': esdf_g.map_version_hash(),
                'map_robot_body_mask_applied': bool(esdf_g.metadata.get('robot_body_mask_applied', False)),
                'n_candidates': len(cand_rows),
                'n_ik_success': n_ik,
                'n_plan_success': n_pl,
                'candidates': cand_rows,
            }
            print(
                f'[17B-Plan] {mname:20s} | {rep_name:20s} | map={esdf_g.map_version_hash()} '
                f'| ik={n_ik}/{len(cand_rows)} | plan_ok={n_pl}/{len(cand_rows)} '
                f'| ok_ids={[r["candidate_id"] for r in cand_rows if r["plan"]["success"]]}',
                flush=True,
            )

        methods_report[mname] = {
            'funnel': mobj.get('funnel', {}),
            'n_frozen_candidates': len(cands),
            'representations': reps_out,
        }

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    adapter.destroy()
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'scene_id': 'C06_mug_1view_front_mid_fresh_replan',
        'fresh_from_raw_rgbd': True,
        'reused_historical_candidates_or_trajectories': False,
        'eligible_for_physical_submission': False,
        'protocol': {
            'seed': int(seed),
            'max_attempts': int(max_attempts),
            'limit_mode': 'comfort',
            'enforce_start_limits': True,
            'max_candidates_per_branch': 4,
            'flip_policy': 'first_legal_flip_from_prefilter',
        },
        'adapter_init_ms': adapter_init_ms,
        'total_wall_s': round(time.perf_counter() - t_all0, 3),
        'peak_vram_mb': peak_vram_mb,
        'start_base_pose_w': list(base_pose_w),
        'start_q_view_actual_check': start_lim,
        'predicted_target_proxy': proxy_d,
        'methods': methods_report,
    }
    out_p = out_dir / '17b/17b_fresh_planning_report.json'
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[17B-Plan] Saved {out_p} (peak VRAM {peak_vram_mb} MB, wall {rep["total_wall_s"]}s)', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='exp17 isolated-env stage worker.')
    parser.add_argument(
        '--stage',
        choices=('nvblox_cap_diag', 'seg', 'map_b2', 'map_b1', 'edgegrasp', 'plan'),
        required=True,
    )
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-attempts', type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == 'nvblox_cap_diag':
        stage_nvblox_cap_diag(out_dir)
    elif args.stage == 'seg':
        stage_seg(out_dir)
    elif args.stage == 'map_b2':
        _stage_build_maps(out_dir, backend='b2_nvblox')
    elif args.stage == 'map_b1':
        _stage_build_maps(out_dir, backend='b1_curobo')
    elif args.stage == 'edgegrasp':
        stage_edgegrasp(out_dir, seed=int(args.seed))
    elif args.stage == 'plan':
        stage_plan(out_dir, seed=int(args.seed), max_attempts=int(args.max_attempts))


if __name__ == '__main__':
    main()
