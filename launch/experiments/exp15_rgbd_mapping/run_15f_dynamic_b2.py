"""exp15_rgbd_mapping / 15F-2：固定相机与网格下 B2 (`nvblox_torch`) 连续动态更新与末帧独立参照。

运行环境：`env_nvblox`。严格保持与 B1 相同的网格、相机、帧序与 10 mm / 30 mm 参数，不调参刷清除。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from common_15f import (
    FIXED_DEPTH_RANGE_M,
    FIXED_EXTENT_XYZ_M,
    FIXED_GRID_CENTER_W,
    FIXED_GRID_NAME,
    FIXED_TRUNCATION_M,
    FIXED_VOXEL_SIZE_M,
    build_15f_stage_frames,
)
from mobile_manipulator.perception.mappers import NvbloxTorchVolumetricMapper, save_esdf_grid_npz


def _make_b2_mapper(tag: str) -> NvbloxTorchVolumetricMapper:
    return NvbloxTorchVolumetricMapper(
        grid_center_w=FIXED_GRID_CENTER_W,
        extent_meters_xyz=FIXED_EXTENT_XYZ_M,
        voxel_size_m=FIXED_VOXEL_SIZE_M,
        esdf_voxel_size_m=FIXED_VOXEL_SIZE_M,
        truncation_distance_vox=round(FIXED_TRUNCATION_M / FIXED_VOXEL_SIZE_M, 3),
        depth_min_m=FIXED_DEPTH_RANGE_M[0],
        depth_max_m=FIXED_DEPTH_RANGE_M[1],
        data_source=f'15f_dynamic_b2::{tag}',
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15F-2 B2 nvblox_torch fixed-frame dynamic map update.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    import torch

    out_b2 = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15f/b2_nvblox',
        sentinel_files=('b2_dynamic_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_b2.mkdir(parents=True, exist_ok=True)
    seq = build_15f_stage_frames()
    K, T_wo = seq['K'], seq['T_world_optical']
    tpl = seq['stage_templates']

    report: dict[str, Any] = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'nvblox_torch_mapper',
        'fixed_grid_name': FIXED_GRID_NAME,
        'fixed_grid_center_w': list(FIXED_GRID_CENTER_W),
        'fixed_extent_xyz_m': list(FIXED_EXTENT_XYZ_M),
        'tsdf_voxel_size_m': FIXED_VOXEL_SIZE_M,
        'esdf_voxel_size_m': FIXED_VOXEL_SIZE_M,
        'truncation_distance_m': FIXED_TRUNCATION_M,
        'timing_notice': 'Single-run timings are diagnostic only.',
        'main_continuous': [],
        'nodata_after_box_continuous': [],
        'fresh_last_frame_refs': [],
    }

    # 1) 主连续序列
    mapper_main = _make_b2_mapper('main_continuous')
    for stage_id, tpl_key, n_frames in seq['main_continuous_stages']:
        frame_stats = []
        for fi in range(n_frames):
            frame_stats.append(mapper_main.integrate_frame(
                depth_m=tpl[tpl_key]['depth_m'],
                K=K,
                T_world_optical=T_wo,
                valid_depth=tpl[tpl_key]['valid_depth'],
                view_name=f'{stage_id}_f{fi}',
            ))
        grid, diag = mapper_main.compute_esdf_grid(name=FIXED_GRID_NAME)
        t_sv0 = time.perf_counter()
        gpath = save_esdf_grid_npz(grid, out_b2 / f'main__{stage_id}.npz')
        save_ms = round((time.perf_counter() - t_sv0) * 1000.0, 3)
        report['main_continuous'].append({
            'stage_id': stage_id,
            'template': tpl_key,
            'n_frames': n_frames,
            'grid_file': gpath.name,
            'map_version_hash': grid.map_version_hash(),
            'per_frame_integrate': frame_stats,
            'timings_ms_diag': {
                'integrate_stage_sum_ms': round(sum(f['integrate_ms'] for f in frame_stats), 3),
                'obs_mask_stage_sum_ms': round(sum(f['obs_mask_ms'] for f in frame_stats), 3),
                'esdf_update_ms': diag['esdf_update_ms'],
                'esdf_query_ms': diag['esdf_query_ms'],
                'esdf_compute_ms': diag['esdf_compute_ms'],
                'readout_transfer_ms': diag['readout_transfer_ms'],
                'save_npz_ms': save_ms,
            },
            'summary': grid.summary_stats(),
        })
        print(f'[15F-B2 main] {stage_id:30s} | hash={grid.map_version_hash()} | esdf_ms={diag["esdf_compute_ms"]}')
    del mapper_main
    gc.collect()
    torch.cuda.empty_cache()

    # 2) 无有效深度对照连续序列
    mapper_ctrl = _make_b2_mapper('nodata_after_box')
    for stage_id, tpl_key, n_frames in seq['nodata_after_box_stages']:
        frame_stats = []
        for fi in range(n_frames):
            frame_stats.append(mapper_ctrl.integrate_frame(
                depth_m=tpl[tpl_key]['depth_m'],
                K=K,
                T_world_optical=T_wo,
                valid_depth=tpl[tpl_key]['valid_depth'],
                view_name=f'{stage_id}_f{fi}',
            ))
        grid, diag = mapper_ctrl.compute_esdf_grid(name=FIXED_GRID_NAME)
        t_sv0 = time.perf_counter()
        gpath = save_esdf_grid_npz(grid, out_b2 / f'ctrl__{stage_id}.npz')
        save_ms = round((time.perf_counter() - t_sv0) * 1000.0, 3)
        report['nodata_after_box_continuous'].append({
            'stage_id': stage_id,
            'template': tpl_key,
            'n_frames': n_frames,
            'grid_file': gpath.name,
            'map_version_hash': grid.map_version_hash(),
            'per_frame_integrate': frame_stats,
            'timings_ms_diag': {
                'integrate_stage_sum_ms': round(sum(f['integrate_ms'] for f in frame_stats), 3),
                'obs_mask_stage_sum_ms': round(sum(f['obs_mask_ms'] for f in frame_stats), 3),
                'esdf_update_ms': diag['esdf_update_ms'],
                'esdf_query_ms': diag['esdf_query_ms'],
                'esdf_compute_ms': diag['esdf_compute_ms'],
                'readout_transfer_ms': diag['readout_transfer_ms'],
                'save_npz_ms': save_ms,
            },
            'summary': grid.summary_stats(),
        })
        print(f'[15F-B2 ctrl] {stage_id:30s} | hash={grid.map_version_hash()} | esdf_ms={diag["esdf_compute_ms"]}')
    del mapper_ctrl
    gc.collect()
    torch.cuda.empty_cache()

    # 3) 末帧独立重建对照
    for ref_id, tpl_key in seq['fresh_last_frame_refs']:
        mapper_ref = _make_b2_mapper(ref_id)
        fst = mapper_ref.integrate_frame(
            depth_m=tpl[tpl_key]['depth_m'],
            K=K,
            T_world_optical=T_wo,
            valid_depth=tpl[tpl_key]['valid_depth'],
            view_name=f'{ref_id}_last_frame',
        )
        grid, diag = mapper_ref.compute_esdf_grid(name=FIXED_GRID_NAME)
        t_sv0 = time.perf_counter()
        gpath = save_esdf_grid_npz(grid, out_b2 / f'{ref_id}.npz')
        save_ms = round((time.perf_counter() - t_sv0) * 1000.0, 3)
        report['fresh_last_frame_refs'].append({
            'stage_id': ref_id,
            'template': tpl_key,
            'grid_file': gpath.name,
            'map_version_hash': grid.map_version_hash(),
            'per_frame_integrate': [fst],
            'timings_ms_diag': {
                'integrate_stage_sum_ms': fst['integrate_ms'],
                'obs_mask_stage_sum_ms': fst['obs_mask_ms'],
                'esdf_update_ms': diag['esdf_update_ms'],
                'esdf_query_ms': diag['esdf_query_ms'],
                'esdf_compute_ms': diag['esdf_compute_ms'],
                'readout_transfer_ms': diag['readout_transfer_ms'],
                'save_npz_ms': save_ms,
            },
            'summary': grid.summary_stats(),
        })
        print(f'[15F-B2 ref ] {ref_id:30s} | hash={grid.map_version_hash()} | esdf_ms={diag["esdf_compute_ms"]}')
        del mapper_ref
        gc.collect()
        torch.cuda.empty_cache()

    out_json = out_b2 / 'b2_dynamic_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15F-B2] Saved report to {out_json}')


if __name__ == '__main__':
    main()
