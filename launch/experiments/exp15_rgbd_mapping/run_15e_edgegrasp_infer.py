"""exp15_rgbd_mapping / 15E-2：在隔离环境 env_edgegrasp 对 15E 纯预测目标点云执行 EdgeGraspNet 标准权重全新推理。

运行环境：`env_edgegrasp`（PyTorch + torch_geometric + torch_cluster + ckpt-180 官方权重）。
严格约束：
- 只读取 `15e/inputs/*_pred_input.npz/.json`（由 15A 真实预测掩膜反投影，严禁复用受控掩膜候选缓存）；
- 复用同一 `GripperFrameAdapter` + L1 + `check_adapted_grasp_online_collisions` 前筛，按原生概率排序冻结前 4 个候选与首个合法翻转。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from run_15e_prepare_and_candidates import prefilter_and_serialize_proposals
from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.generators.edgegrasp import sha256_file
from mobile_manipulator.grasping.interface import GraspObservationInput


def _rebuild_obs_from_pred_input(meta: dict[str, Any], npz_path: Path) -> GraspObservationInput:
    with np.load(npz_path, allow_pickle=False) as z:
        t_pts = np.asarray(z['target_points_w'], dtype=np.float64)
        o_pts = np.asarray(z['obstacle_points_w'], dtype=np.float64)
        T_cam = np.asarray(z['T_world_camera_latest'], dtype=np.float64)
        bp = tuple(float(v) for v in z['base_pose_w'])

    est_obj = None
    ed = meta.get('est_geometry')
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

    return GraspObservationInput(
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


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15E-2 fresh EdgeGraspNet inference on predicted point clouds.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--subdir', type=str, default='15e')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    out_15e = assert_safe_output_dir(
        args.out_dir,
        subdir_name=str(args.subdir),
        sentinel_files=('15e_edgegrasp_summary.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    inputs_dir = out_15e / 'inputs'
    cands_dir = out_15e / 'candidates'
    cands_dir.mkdir(parents=True, exist_ok=True)

    gen = create_grasp_generator('edgegrasp_std', device='cuda', seed=int(args.seed))
    ckpt_hashes = {p.name: sha256_file(p) for p in gen.generator.ckpt_files}
    print(f'[15E-EdgeGrasp] Loaded {gen.name} ({gen.generator.version_tag}) on {gen.generator.device} in {gen.generator.load_time_s}s')

    summary: dict[str, Any] = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'method_name': gen.name,
        'version_tag': gen.generator.version_tag,
        'device': str(gen.generator.device),
        'seed': int(args.seed),
        'fresh_inference_from_pred_pointcloud': True,
        'reused_historical_cache': False,
        'ckpt_sha256': ckpt_hashes,
        'scenes': {},
    }

    for meta_path in sorted(inputs_dir.glob('*_pred_input.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        sid = str(meta['scene_id'])
        if meta.get('oracle_mask_used') is not False:
            raise ValueError(f'Refusing input with oracle_mask_used != False: {meta_path}')
        obs = _rebuild_obs_from_pred_input(meta, out_15e / meta['npz_file'])

        raw_props = gen.generate(obs)
        res_inf = gen.last_result
        pf = prefilter_and_serialize_proposals(raw_props, obs, method_name='edgegrasp_std', max_keep=4)
        pf['inference_meta'] = {
            'version_tag': gen.generator.version_tag,
            'seed': int(args.seed),
            'n_total_edges_before_mask': int(res_inf.n_total_edges_before_mask) if res_inf else 0,
            'n_valid_edges_scored': int(res_inf.n_valid_edges_scored) if res_inf else 0,
            'timings_ms': dict(res_inf.timings_ms) if res_inf else {},
            'peak_vram_mb': float(res_inf.peak_vram_mb) if res_inf else 0.0,
            'ckpt_sha256': ckpt_hashes,
        }
        (cands_dir / f'{sid}__edgegrasp_std.json').write_text(
            json.dumps(pf, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
        )
        summary['scenes'][sid] = {
            'funnel': pf['funnel'],
            'inference_meta': pf['inference_meta'],
        }
        print(
            f'[15E-EdgeGrasp] {sid:36s} | scored={pf["inference_meta"]["n_valid_edges_scored"]:4d} '
            f'| raw={pf["funnel"]["n_raw_proposals"]:3d} -> L1={pf["funnel"]["n_l1_pass"]:3d} '
            f'-> pf={pf["funnel"]["n_prefilter_pass"]:3d} -> frozen={pf["funnel"]["n_frozen_selected"]} '
            f'| {pf["inference_meta"]["timings_ms"].get("total_ms")}ms | vram={pf["inference_meta"]["peak_vram_mb"]}MB'
        )

    out_json = out_15e / '15e_edgegrasp_summary.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15E-EdgeGrasp] Saved summary to {out_json}')


if __name__ == '__main__':
    main()
