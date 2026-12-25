"""exp15_rgbd_mapping / 15E-3b：使用 B2 (`nvblox_torch`) 统一 10 mm 配置构建与 B1 完全对齐的 15E 场景 ESDF。

运行环境：`env_nvblox`（独立隔离环境，不修改既有环境）。
参数统一（与 B1 cuRobo V2 Mapper 严格一致）：
- `voxel_size_m = 0.010`, `esdf_voxel_size_m = 0.010`, `truncation_distance_vox = 3.0` (30 mm)
- `grid_center_w = (1.05, 0.0, 0.72)`, `extent_meters_xyz = (0.80, 0.80, 0.60)`
- `depth_range_m = [0.05, 2.50]`
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from typing import Any

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import (
    COMMON_EXTENT_XYZ_M,
    COMMON_GRID_CENTER_W,
    COMMON_VOXEL_SIZE_M,
    assert_safe_output_dir,
)
from mobile_manipulator.perception.mappers import NvbloxTorchVolumetricMapper, save_esdf_grid_npz
from run_15e_build_maps_b1 import load_15e_map_frame_specs
from run_15e_prepare_and_candidates import DEFAULT_HIST_15A_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15E-3b build B2 10mm ESDF maps via nvblox_torch.')
    parser.add_argument('--in-15a-dir', type=str, default=str(DEFAULT_HIST_15A_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--bound-decisions-json', type=str, default=None)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    import torch

    in_15a = Path(args.in_15a_dir).resolve()
    out_15e = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15e',
        sentinel_files=('maps/b2_maps_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    maps_b2 = out_15e / 'maps' / 'b2_nvblox'
    maps_b2.mkdir(parents=True, exist_ok=True)

    bound_p = Path(args.bound_decisions_json) if args.bound_decisions_json else (
        out_15e / 'bound_perception_decisions.json' if (out_15e / 'bound_perception_decisions.json').is_file() else None
    )
    specs = load_15e_map_frame_specs(in_15a, bound_decisions_path=bound_p)
    report: dict[str, Any] = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'nvblox_torch_mapper',
        'tsdf_voxel_size_m': COMMON_VOXEL_SIZE_M,
        'esdf_voxel_size_m': COMMON_VOXEL_SIZE_M,
        'truncation_distance_vox': 3.0,
        'truncation_distance_m': 0.030,
        'grid_center_w': list(COMMON_GRID_CENTER_W),
        'extent_meters_xyz': list(COMMON_EXTENT_XYZ_M),
        'depth_range_m': [0.05, 2.50],
        'maps': {},
    }

    for sp in specs:
        mid = sp['map_id']
        mapper = NvbloxTorchVolumetricMapper(
            grid_center_w=COMMON_GRID_CENTER_W,
            extent_meters_xyz=COMMON_EXTENT_XYZ_M,
            voxel_size_m=COMMON_VOXEL_SIZE_M,
            esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
            truncation_distance_vox=3.0,
            depth_min_m=0.05,
            depth_max_m=2.50,
            data_source=f'15e::{mid}::{sp["mask_provenance"]}',
        )
        per_view = []
        for fr in sp['frames']:
            if not fr.get('allow_env_depth_integration', True):
                per_view.append({
                    'view_name': fr['view_name'],
                    'rejected_raw_frame': True,
                    'allow_target_exclusion_from_env': False,
                    'gate_reason': fr.get('gate', {}).get('gate_reason'),
                })
                continue
            integ = mapper.integrate_frame(
                depth_m=fr['depth_m'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                valid_depth=fr['valid_depth'],
                exclude_mask=fr['exclude_mask'],
                rgb=fr['rgb'],
                view_name=fr['view_name'],
                robot_mask_applied=False,
            )
            integ['allow_target_exclusion_from_env'] = bool(fr.get('allow_target_exclusion_from_env', False))
            integ['binding_verified'] = fr.get('binding_verified')
            per_view.append(integ)
        grid, diag = mapper.compute_esdf_grid(name=f'b2_15e_{mid}')
        grid.metadata['diagnostic_only_ref_neighbor_excluded'] = bool(sp['diagnostic_only_ref_neighbor_excluded'])
        grid.metadata['mask_provenance'] = sp['mask_provenance']
        gpath = save_esdf_grid_npz(grid, maps_b2 / f'{mid}.npz')
        report['maps'][mid] = {
            'grid_file': str(gpath.relative_to(out_15e)),
            'scene_id': sp['scene_id'],
            'diagnostic_only_ref_neighbor_excluded': bool(sp['diagnostic_only_ref_neighbor_excluded']),
            'mask_provenance': sp['mask_provenance'],
            'per_view_integrate': per_view,
            'mapper_diag': diag,
        }
        st = grid.summary_stats()
        print(
            f'[15E-B2] {mid:44s} | obs={st["observed_voxels"]:6d} '
            f'| bk={st.get("backend_known_voxels")} '
            f'| cam_obs={st.get("camera_observed_voxels")} '
            f'| bk_only={st.get("backend_only_voxels")} | cam_only={st.get("camera_only_voxels")} '
            f'| esdf_ms={diag["esdf_compute_ms"]} | hash={grid.map_version_hash()}'
        )
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    out_json = out_15e / 'maps' / 'b2_maps_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15E-B2] Saved B2 map report to {out_json}')


if __name__ == '__main__':
    main()
