"""exp15_rgbd_mapping / 15B-2：NVIDIA `nvblox_torch` 多视角 TSDF/ESDF 建图验证。

运行环境：独立隔离环境 `env_nvblox`（与 `env_curobo` 隔离）。
与 B1 (cuRobo V2 Mapper) 使用完全一致的输入帧、网格中心、范围、分辨率与统一导出契约 `UniformESDFGrid`，
导出的 `.npz` + `.meta.json` 将直接交由 `run_15b_planner_verify.py` 送入同一套 xArm6 cuRobo V2 规划器验证。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys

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
    MULTIBASE_REPLAY_ROOT,
    assert_safe_output_dir,
    build_analytical_benchmarks,
    evaluate_analytical_esdf_against_exact,
    load_multibase_replay_sequence,
)
from mobile_manipulator.perception.mappers import (
    NvbloxTorchVolumetricMapper,
    save_esdf_grid_npz,
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15B-2 nvblox_torch Mapper benchmark.')
    parser.add_argument('--out-dir', type=str, required=True, help='Timestamped root output directory for exp15.')
    parser.add_argument('--voxel-size', type=float, default=COMMON_VOXEL_SIZE_M)
    parser.add_argument('--allow-overwrite', action='store_true', help='Allow overwriting an existing non-frozen output subdir.')
    args = parser.parse_args()

    import torch

    out_b2 = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15b/b2_nvblox',
        sentinel_files=('b2_nvblox_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_b2.mkdir(parents=True, exist_ok=True)
    vs = float(args.voxel_size)

    report: dict = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'nvblox_torch_mapper',
        'voxel_size_m': vs,
        'truncation_distance_vox': 3.0,
        'analytical_benchmarks': {},
        'multibase_replay': {},
    }

    # 1) 解析盒体与薄板基准（与 B1 逐像素、逐体素对齐）
    for bm in build_analytical_benchmarks():
        print(f'[15B-B2] Running analytical benchmark: {bm["name"]} (vs={vs} m) ...')
        mapper = NvbloxTorchVolumetricMapper(
            grid_center_w=bm['grid_center_w'],
            extent_meters_xyz=bm['extent_meters_xyz'],
            voxel_size_m=vs,
            esdf_voxel_size_m=vs,
            truncation_distance_vox=3.0,
            depth_min_m=0.05,
            depth_max_m=2.50,
            data_source=f'analytical::{bm["name"]}',
        )
        per_view = []
        for fr in bm['frames']:
            st = mapper.integrate_frame(
                depth_m=fr['depth_m'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                valid_depth=fr['valid_depth'],
                view_name=fr['view_name'],
                robot_mask_applied=False,
            )
            per_view.append(st)
        grid, diag = mapper.compute_esdf_grid(name=f'b2_{bm["name"]}')
        metrics = evaluate_analytical_esdf_against_exact(grid, bm['boxes'])
        grid_path = save_esdf_grid_npz(grid, out_b2 / f'{bm["name"]}.npz')
        report['analytical_benchmarks'][bm['name']] = {
            'grid_file': str(grid_path.relative_to(Path(args.out_dir).resolve())),
            'boxes': bm['boxes'],
            'per_view_integrate': per_view,
            'mapper_diag': diag,
            'analytical_eval': metrics,
        }
        print(f'  -> sign_acc={metrics["sign_accuracy_observed_local"]} '
              f'near3cm_mae={metrics["near_surface_within_3cm"]["mae_mm"]}mm '
              f'inside_all={metrics["inside_recall_all_gt_interior"]} '
              f'esdf_ms={diag["esdf_compute_ms"]} vram={diag["peak_vram_mb"]}MB')
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    # 2) multibase_replay_v1 C06 & C10 4 视角多站位实景建图
    for cdir in sorted(p for p in MULTIBASE_REPLAY_ROOT.iterdir() if p.is_dir()):
        seq = load_multibase_replay_sequence(cdir)
        cid = seq['case_id']
        report['multibase_replay'][cid] = {}
        for layer_mode in ('full_scene', 'env_target_excluded'):
            print(f'[15B-B2] Running multibase replay: {cid} [{layer_mode}] ...')
            mapper = NvbloxTorchVolumetricMapper(
                grid_center_w=COMMON_GRID_CENTER_W,
                extent_meters_xyz=COMMON_EXTENT_XYZ_M,
                voxel_size_m=vs,
                esdf_voxel_size_m=vs,
                truncation_distance_vox=3.0,
                depth_min_m=0.05,
                depth_max_m=2.50,
                data_source=f'multibase_replay_v1::{cid}::{layer_mode}',
            )
            per_view = []
            for v in seq['views']:
                excl = v['target_mask'] if layer_mode == 'env_target_excluded' else None
                st = mapper.integrate_frame(
                    depth_m=v['depth_m'],
                    K=v['K'],
                    T_world_optical=v['T_world_optical'],
                    valid_depth=v['valid_depth'],
                    exclude_mask=excl,
                    rgb=v['rgb'],
                    view_name=v['view_name'],
                    robot_mask_applied=False,
                )
                st['base_pose_w'] = list(v['base_pose_w'])
                st['mask_source'] = v['mask_source'] if excl is not None else 'none'
                per_view.append(st)
            grid, diag = mapper.compute_esdf_grid(name=f'b2_{cid}_{layer_mode}')
            grid_path = save_esdf_grid_npz(grid, out_b2 / f'{cid}__{layer_mode}.npz')
            report['multibase_replay'][cid][layer_mode] = {
                'grid_file': str(grid_path.relative_to(Path(args.out_dir).resolve())),
                'robot_body_mask_applied': False,
                'robot_body_mask_note': (
                    'multibase_replay_v1 frames do not store a separate robot-body mask; '
                    'near-camera (<5 cm) invalid pixels are skipped by depth_min_m.'
                ),
                'per_view_integrate': per_view,
                'mapper_diag': diag,
            }
            print(f'  -> obs={diag["summary"]["observed_voxels"]}/{diag["summary"]["total_voxels"]} '
                  f'inside={diag["summary"]["observed_inside_voxels"]} '
                  f'esdf_ms={diag["esdf_compute_ms"]} vram={diag["peak_vram_mb"]}MB')
            del mapper
            gc.collect()
            torch.cuda.empty_cache()

    (out_b2 / 'b2_nvblox_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(f'[15B-B2] Complete. Saved report to {out_b2 / "b2_nvblox_report.json"}')


if __name__ == '__main__':
    main()
