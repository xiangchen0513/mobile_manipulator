"""exp15_rgbd_mapping / 15B-1：项目本地 cuRobo V2 原生块稀疏 TSDF/ESDF 建图验证。

运行环境：`env_curobo`（项目内 `third_party/curobo`）。
验证内容：
1. 解析几何基准：已知盒体（16×12×14 cm）与已知薄板（2.0 cm 厚）的精确解析 SDF 对照；
2. 多站位实景回放：`multibase_replay_v1` 中 C06 与 C10（每场景 4 视角，真实 `T_world_optical` 与底盘位移），
   分别导出 `full_scene` 与 `env_target_excluded`（目标掩膜像素直接跳过射线，不雕刻目标后方与未知区），
   并显式标注 `robot_body_mask_applied=False`；
3. 按统一契约保存 `UniformESDFGrid`（`.npz` + `.meta.json`）供 15B 规划接入与 B1/B2 对照。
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
CUROBO_ROOT = ROOT / 'third_party' / 'curobo'
if str(CUROBO_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_ROOT))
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
    CuRoboV2VolumetricMapper,
    save_esdf_grid_npz,
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15B-1 cuRobo V2 native Mapper benchmark.')
    parser.add_argument('--out-dir', type=str, required=True, help='Timestamped root output directory for exp15.')
    parser.add_argument('--voxel-size', type=float, default=COMMON_VOXEL_SIZE_M, help='Common ESDF output voxel size (m).')
    parser.add_argument('--tsdf-voxel-size', type=float, default=0.005, help='cuRobo native block-sparse TSDF voxel size (m).')
    parser.add_argument('--truncation-distance', type=float, default=0.030, help='TSDF truncation distance (m).')
    parser.add_argument('--allow-overwrite', action='store_true', help='Allow overwriting an existing non-frozen output subdir.')
    args = parser.parse_args()

    import torch

    out_b1 = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15b/b1_curobo',
        sentinel_files=('b1_curobo_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_b1.mkdir(parents=True, exist_ok=True)
    vs = float(args.voxel_size)
    tsdf_vs = float(args.tsdf_voxel_size)
    trunc_m = float(args.truncation_distance)

    report: dict = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'curobo_v2_mapper',
        'tsdf_voxel_size_m': tsdf_vs,
        'esdf_voxel_size_m': vs,
        'truncation_distance_m': trunc_m,
        'analytical_benchmarks': {},
        'multibase_replay': {},
    }

    # 1) 解析盒体与薄板基准
    for bm in build_analytical_benchmarks():
        print(f'[15B-B1] Running analytical benchmark: {bm["name"]} (tsdf={tsdf_vs}m, esdf={vs}m, trunc={trunc_m}m) ...')
        mapper = CuRoboV2VolumetricMapper(
            grid_center_w=bm['grid_center_w'],
            extent_meters_xyz=bm['extent_meters_xyz'],
            tsdf_voxel_size_m=tsdf_vs,
            esdf_voxel_size_m=vs,
            truncation_distance_m=trunc_m,
            image_hw=bm['image_hw'],
            depth_min_m=0.05,
            depth_max_m=2.50,
            frustum_decay_factor=1.0,
            decay_factor=1.0,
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
        grid, diag = mapper.compute_esdf_grid(name=f'b1_{bm["name"]}')
        metrics = evaluate_analytical_esdf_against_exact(grid, bm['boxes'])
        grid_path = save_esdf_grid_npz(grid, out_b1 / f'{bm["name"]}.npz')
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
            print(f'[15B-B1] Running multibase replay: {cid} [{layer_mode}] ...')
            h, w = seq['views'][0]['depth_m'].shape
            mapper = CuRoboV2VolumetricMapper(
                grid_center_w=COMMON_GRID_CENTER_W,
                extent_meters_xyz=COMMON_EXTENT_XYZ_M,
                tsdf_voxel_size_m=tsdf_vs,
                esdf_voxel_size_m=vs,
                truncation_distance_m=trunc_m,
                image_hw=(h, w),
                depth_min_m=0.05,
                depth_max_m=2.50,
                frustum_decay_factor=1.0,
                decay_factor=1.0,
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
            grid, diag = mapper.compute_esdf_grid(name=f'b1_{cid}_{layer_mode}')
            grid_path = save_esdf_grid_npz(grid, out_b1 / f'{cid}__{layer_mode}.npz')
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

    (out_b1 / 'b1_curobo_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(f'[15B-B1] Complete. Saved report to {out_b1 / "b1_curobo_report.json"}')


if __name__ == '__main__':
    main()
