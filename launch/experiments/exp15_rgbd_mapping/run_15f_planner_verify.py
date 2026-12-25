"""exp15_rgbd_mapping / 15F-3：固定场景名与网格下两后端动态更新与规划器同步核验。

运行环境：`env_curobo`。
验证重点：
1. 保持场景名 `exp15f_fixed_scene` 与网格中心 `(1.05, 0.0, 0.65)` 不变，顺序载入各阶段地图；
2. 逐阶段检查同位置 5 个世界系探针的体素值、后端已知/相机空闲/截断带/共同观测状态与内容哈希；
3. 每次阶段更新均先执行 `force=False`（自动刷新）再执行 `force=True`（强制刷新），并对照同一批
   已知半径球探针在活体 cuRobo `scene_collision_checker` 上的碰撞代价，验证缓存同步；
4. 清晰区分三类机制：地图旧障碍残留、缓存未刷新、无有效深度导致缺少观测证据；
5. 分列积分、观测标记、距离场生成、传输与规划器更新各阶段单次诊断耗时。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CUROBO_ROOT = ROOT / 'third_party' / 'curobo'
if str(CUROBO_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from common_15f import FIXED_BASE_POSE_W, FIXED_GRID_NAME, FIXED_PROBES_WORLD
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter


def _probe_grid_details(grid, pts_w: np.ndarray) -> list[dict[str, Any]]:
    det = grid.query_points_detailed(pts_w)
    out = []
    for i, (pname, pxyz, pr) in enumerate(FIXED_PROBES_WORLD):
        d_m = float(det['distances_m'][i])
        d_raw = float(det['raw_distances_m'][i])
        out.append({
            'probe_name': pname,
            'point_w': list(pxyz),
            'radius_m': pr,
            'esdf_m': round(d_m, 5) if np.isfinite(d_m) else None,
            'raw_esdf_m': round(d_raw, 5) if np.isfinite(d_raw) else None,
            'in_bounds': bool(det['in_bounds'][i]),
            'observed_common': bool(det['observed'][i]),
            'nearest_observed_legacy': bool(det['nearest_observed'][i]),
            'unknown_in_bounds': bool(det['unknown_in_bounds'][i]),
            'backend_known': bool(det['backend_known'][i]) if det['backend_known'] is not None else None,
            'camera_observed': bool(det['camera_observed'][i]) if det['camera_observed'] is not None else None,
            'camera_free_hist': bool(det['camera_free'][i]) if det['camera_free'] is not None else None,
            'camera_surface_band_hist': bool(det['camera_surface_band'][i]) if det['camera_surface_band'] is not None else None,
            'camera_current_free': bool(det['camera_current_free'][i]) if det['camera_current_free'] is not None else None,
            'camera_current_surface_band': (
                bool(det['camera_current_surface_band'][i])
                if det['camera_current_surface_band'] is not None else None
            ),
        })
    return out


def _verify_sequence(
    *,
    adapter: CuRoboHybridSceneAdapter,
    backend_dir: Path,
    entries: list[dict[str, Any]],
    pts_w: np.ndarray,
    sph_w: np.ndarray,
    seq_label: str,
) -> list[dict[str, Any]]:
    # 每条序列开始前强制清空一次签名状态，保证序列首阶段干净起跑
    adapter._scene_signature = None
    rows: list[dict[str, Any]] = []
    prev_hash: str | None = None

    for ent in entries:
        t_ld0 = time.perf_counter()
        grid = load_esdf_grid_npz(backend_dir / ent['grid_file'])
        load_npz_ms = round((time.perf_counter() - t_ld0) * 1000.0, 3)
        if grid.name != FIXED_GRID_NAME:
            raise ValueError(f'Expected fixed grid name {FIXED_GRID_NAME!r}, got {grid.name!r}')
        cur_hash = grid.map_version_hash()
        hash_changed = (prev_hash is None) or (cur_hash != prev_hash)

        vox_probes = _probe_grid_details(grid, pts_w)

        # 1) 自动刷新（force=False）
        auto_load = adapter.load_hybrid_scene(
            base_pose_w=FIXED_BASE_POSE_W,
            esdf_grid_world=grid,
            unknown_as_occupied=False,
            force=False,
        )
        auto_q = adapter.query_world_spheres_collision(sph_w, FIXED_BASE_POSE_W, activation_distance_m=0.0)

        # 2) 强制刷新（force=True），对照自动刷新结果是否完全一致（检出任何缓存陈旧）
        force_load = adapter.load_hybrid_scene(
            base_pose_w=FIXED_BASE_POSE_W,
            esdf_grid_world=grid,
            unknown_as_occupied=False,
            force=True,
        )
        force_q = adapter.query_world_spheres_collision(sph_w, FIXED_BASE_POSE_W, activation_distance_m=0.0)

        auto_matches_force = (
            auto_q['in_collision'] == force_q['in_collision']
            and all(abs(a - b) <= 1e-6 for a, b in zip(auto_q['sphere_cost_m'], force_q['sphere_cost_m']))
        )

        # 合并完整分阶段单次诊断耗时
        t_src = dict(ent.get('timings_ms_diag', {}))
        t_src['load_npz_ms'] = load_npz_ms
        t_src['planner_tensor_transfer_ms'] = auto_load['transfer_ms'] if auto_load['reloaded'] else force_load['transfer_ms']
        t_src['planner_update_ms'] = auto_load['update_ms'] if auto_load['reloaded'] else force_load['update_ms']

        row = {
            'seq_label': seq_label,
            'stage_id': ent['stage_id'],
            'template': ent['template'],
            'grid_name': grid.name,
            'map_version_hash': cur_hash,
            'hash_changed_vs_prev': bool(hash_changed),
            'auto_reloaded': bool(auto_load['reloaded']),
            'auto_cache_hit': bool(auto_load['cache_hit']),
            'auto_matches_force_sphere_query': bool(auto_matches_force),
            'voxel_probes': vox_probes,
            'planner_sphere_query_auto': {
                'in_collision': auto_q['in_collision'],
                'sphere_cost_m': auto_q['sphere_cost_m'],
            },
            'planner_sphere_query_force': {
                'in_collision': force_q['in_collision'],
                'sphere_cost_m': force_q['sphere_cost_m'],
            },
            'timings_ms_diag': t_src,
            'frame_valid_pixels': [f['valid_pixels'] for f in ent.get('per_frame_integrate', [])],
            'auxiliary_mask_summary': {
                'camera_hist_free_voxels': int(grid.camera_free_mask.sum()) if grid.camera_free_mask is not None else None,
                'camera_hist_surface_band_voxels': int(grid.camera_surface_band_mask.sum()) if grid.camera_surface_band_mask is not None else None,
                'camera_hist_free_surface_overlap_voxels': (
                    int((grid.camera_free_mask & grid.camera_surface_band_mask).sum())
                    if (grid.camera_free_mask is not None and grid.camera_surface_band_mask is not None) else None
                ),
                'camera_current_free_voxels': (
                    int(grid.camera_current_free_mask.sum())
                    if grid.camera_current_free_mask is not None else None
                ),
                'camera_current_surface_band_voxels': (
                    int(grid.camera_current_surface_band_mask.sum())
                    if grid.camera_current_surface_band_mask is not None else None
                ),
                'camera_current_free_surface_overlap_voxels': (
                    int((grid.camera_current_free_mask & grid.camera_current_surface_band_mask).sum())
                    if (grid.camera_current_free_mask is not None and grid.camera_current_surface_band_mask is not None) else None
                ),
            },
        }
        rows.append(row)
        prev_hash = cur_hash

        # 简要打印箱体前表面与箱体中心状态
        p_front = vox_probes[1]
        p_ctr = vox_probes[2]
        print(
            f'[15F-Verify] {seq_label:16s} | {ent["stage_id"]:28s} | hash={cur_hash[:8]} chg={str(hash_changed):5s} '
            f'reld={str(auto_load["reloaded"]):5s} eq_f={str(auto_matches_force):5s} '
            f'| front(esdf={p_front["esdf_m"]},col={auto_q["in_collision"][1]},c={auto_q["sphere_cost_m"][1]}) '
            f'| ctr(esdf={p_ctr["esdf_m"]},col={auto_q["in_collision"][2]},c={auto_q["sphere_cost_m"][2]})'
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15F-3 fixed-frame dynamic update planner verification.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    import torch

    out_15f = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15f',
        sentinel_files=('15f_planner_verify_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    pts_w = np.array([p for _, p, _ in FIXED_PROBES_WORLD], dtype=np.float64)
    sph_w = np.array([[p[0], p[1], p[2], r] for _, p, r in FIXED_PROBES_WORLD], dtype=np.float64)

    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=32,
        max_voxel_dims_m=(1.0, 1.0, 0.7),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=1,
    )

    backends_out: dict[str, Any] = {}
    for bkey, bsub, rep_name in (
        ('b1_curobo', 'b1_curobo', 'b1_dynamic_report.json'),
        ('b2_nvblox', 'b2_nvblox', 'b2_dynamic_report.json'),
    ):
        bdir = out_15f / bsub
        brep = json.loads((bdir / rep_name).read_text(encoding='utf-8'))

        main_rows = _verify_sequence(
            adapter=adapter, backend_dir=bdir, entries=brep['main_continuous'],
            pts_w=pts_w, sph_w=sph_w, seq_label=f'{bkey}_main',
        )
        ctrl_rows = _verify_sequence(
            adapter=adapter, backend_dir=bdir, entries=brep['nodata_after_box_continuous'],
            pts_w=pts_w, sph_w=sph_w, seq_label=f'{bkey}_ctrl',
        )
        ref_rows = _verify_sequence(
            adapter=adapter, backend_dir=bdir, entries=brep['fresh_last_frame_refs'],
            pts_w=pts_w, sph_w=sph_w, seq_label=f'{bkey}_ref',
        )

        # 机制诊断汇总：区分 (1) 地图旧障碍残留、(2) 缓存刷新、(3) 无有效深度缺少观测证据
        s1, s2, s3, s4 = main_rows[0], main_rows[1], main_rows[2], main_rows[3]
        c2, c3 = ctrl_rows[1], ctrl_rows[2]
        ref_s3 = ref_rows[2]
        s3_box_front_col = s3['planner_sphere_query_auto']['in_collision'][1]
        s3_box_ctr_col = s3['planner_sphere_query_auto']['in_collision'][2]
        ref_s3_front_col = ref_s3['planner_sphere_query_auto']['in_collision'][1]
        ref_s3_ctr_col = ref_s3['planner_sphere_query_auto']['in_collision'][2]
        all_auto_eq_force = all(
            r['auto_matches_force_sphere_query'] for r in (main_rows + ctrl_rows + ref_rows)
        )
        c3_preserved_box_on_nodata = bool(
            c2['planner_sphere_query_auto']['in_collision'][1]
            and c3['planner_sphere_query_auto']['in_collision'][1]
            and (not c3['hash_changed_vs_prev'])
        )

        # 三层分离对比：辅助掩膜层 vs 后端距离场层 vs 规划器碰撞层（特别核查 1,176 重叠格与无深度不误清）
        g_s2 = load_esdf_grid_npz(bdir / brep['main_continuous'][1]['grid_file'])
        g_s3 = load_esdf_grid_npz(bdir / brep['main_continuous'][2]['grid_file'])
        g_s4 = load_esdf_grid_npz(bdir / brep['main_continuous'][3]['grid_file'])
        g_c2 = load_esdf_grid_npz(bdir / brep['nodata_after_box_continuous'][1]['grid_file'])
        g_c3 = load_esdf_grid_npz(bdir / brep['nodata_after_box_continuous'][2]['grid_file'])
        g_ref_s3 = load_esdf_grid_npz(bdir / brep['fresh_last_frame_refs'][2]['grid_file'])

        # 盒体区域体素掩膜 (x in [0.89, 1.01], y in [-0.06, 0.06], z in [0.59, 0.71])
        centers_w = g_s3.voxel_centers_in_frame()
        box_zone = (
            (centers_w[..., 0] >= 0.89) & (centers_w[..., 0] <= 1.01)
            & (np.abs(centers_w[..., 1]) <= 0.06)
            & (centers_w[..., 2] >= 0.59) & (centers_w[..., 2] <= 0.71)
        )
        s3_box_le20mm = int((g_s3.esdf_m[box_zone] <= 0.020).sum())
        ref_s3_box_le20mm = int((g_ref_s3.esdf_m[box_zone] <= 0.020).sum())
        max_esdf_diff_all_mm = round(float(np.max(np.abs(g_s3.esdf_m - g_ref_s3.esdf_m))) * 1000.0, 4)
        s3_vs_s2_max_esdf_diff_mm = round(float(np.max(np.abs(g_s3.esdf_m - g_s2.esdf_m))) * 1000.0, 4)

        hist_overlap_s3 = (
            int((g_s3.camera_free_mask & g_s3.camera_surface_band_mask).sum())
            if (g_s3.camera_free_mask is not None and g_s3.camera_surface_band_mask is not None) else None
        )
        cur_overlap_s3 = (
            int((g_s3.camera_current_free_mask & g_s3.camera_current_surface_band_mask).sum())
            if (g_s3.camera_current_free_mask is not None and g_s3.camera_current_surface_band_mask is not None) else None
        )
        hist_band_diff_s3_ref = (
            int(np.sum(g_s3.camera_surface_band_mask != g_ref_s3.camera_surface_band_mask))
            if (g_s3.camera_surface_band_mask is not None and g_ref_s3.camera_surface_band_mask is not None) else None
        )
        cur_band_diff_s3_ref = (
            int(np.sum(g_s3.camera_current_surface_band_mask != g_ref_s3.camera_current_surface_band_mask))
            if (g_s3.camera_current_surface_band_mask is not None and g_ref_s3.camera_current_surface_band_mask is not None) else None
        )
        cur_free_diff_s3_ref = (
            int(np.sum(g_s3.camera_current_free_mask != g_ref_s3.camera_current_free_mask))
            if (g_s3.camera_current_free_mask is not None and g_ref_s3.camera_current_free_mask is not None) else None
        )
        nodata_c3_cur_masks_unchanged = bool(
            g_c2.camera_current_free_mask is not None
            and g_c3.camera_current_free_mask is not None
            and np.array_equal(g_c2.camera_current_free_mask, g_c3.camera_current_free_mask)
            and np.array_equal(g_c2.camera_current_surface_band_mask, g_c3.camera_current_surface_band_mask)
        )
        nodata_s4_cur_masks_unchanged = bool(
            g_s3.camera_current_free_mask is not None
            and g_s4.camera_current_free_mask is not None
            and np.array_equal(g_s3.camera_current_free_mask, g_s4.camera_current_free_mask)
            and np.array_equal(g_s3.camera_current_surface_band_mask, g_s4.camera_current_surface_band_mask)
        )
        # 检验历史上同时被标为空闲与表面带的 1,176 格在 S3 当前态中是否全部转为 current_free 且退出 current_surface_band
        overlap_mask_s3 = (
            (g_s3.camera_free_mask & g_s3.camera_surface_band_mask)
            if (g_s3.camera_free_mask is not None and g_s3.camera_surface_band_mask is not None) else None
        )
        overlap_now_cur_free = (
            int(g_s3.camera_current_free_mask[overlap_mask_s3].sum())
            if (overlap_mask_s3 is not None and g_s3.camera_current_free_mask is not None) else None
        )
        overlap_now_cur_band = (
            int(g_s3.camera_current_surface_band_mask[overlap_mask_s3].sum())
            if (overlap_mask_s3 is not None and g_s3.camera_current_surface_band_mask is not None) else None
        )

        backends_out[bkey] = {
            'main_continuous': main_rows,
            'nodata_after_box_continuous': ctrl_rows,
            'fresh_last_frame_refs': ref_rows,
            'three_layer_dynamic_audit': {
                'layer1_auxiliary_masks': {
                    's3_hist_free_surface_overlap_voxels': hist_overlap_s3,
                    's3_current_free_surface_overlap_voxels': cur_overlap_s3,
                    's3_overlap_voxels_now_current_free': overlap_now_cur_free,
                    's3_overlap_voxels_now_current_surface_band': overlap_now_cur_band,
                    's3_vs_ref_s3_hist_surface_band_diff_voxels': hist_band_diff_s3_ref,
                    's3_vs_ref_s3_current_surface_band_diff_voxels': cur_band_diff_s3_ref,
                    's3_vs_ref_s3_current_free_diff_voxels': cur_free_diff_s3_ref,
                    'c3_nodata_current_masks_unchanged': nodata_c3_cur_masks_unchanged,
                    's4_nodata_current_masks_unchanged': nodata_s4_cur_masks_unchanged,
                },
                'layer2_backend_esdf_field': {
                    's3_vs_ref_s3_max_abs_diff_all_voxels_mm': max_esdf_diff_all_mm,
                    's3_vs_s2_max_abs_diff_all_voxels_mm': s3_vs_s2_max_esdf_diff_mm,
                    's3_box_zone_voxels_le_20mm': s3_box_le20mm,
                    'ref_s3_box_zone_voxels_le_20mm': ref_s3_box_le20mm,
                    'backend_esdf_cleared_old_box': bool(s3_box_le20mm == 0 and max_esdf_diff_all_mm < 1.0),
                },
                'layer3_planner_gpu_collision': {
                    'all_auto_refresh_matched_force_refresh': bool(all_auto_eq_force),
                    's2_box_front_colliding': bool(s2['planner_sphere_query_auto']['in_collision'][1]),
                    's3_box_front_colliding': bool(s3_box_front_col),
                    's3_box_center_colliding': bool(s3_box_ctr_col),
                    's3_box_front_cost_mm': round(float(s3['planner_sphere_query_auto']['sphere_cost_m'][1]) * 1000.0, 4),
                    'ref_s3_box_front_colliding': bool(ref_s3_front_col),
                    'c3_nodata_preserved_box_collision': bool(c3_preserved_box_on_nodata),
                },
            },
            'mechanism_diagnosis': {
                'all_auto_refresh_matched_force_refresh': bool(all_auto_eq_force),
                'cache_staleness_detected': bool(not all_auto_eq_force),
                's2_box_detected_in_planner': bool(
                    s2['planner_sphere_query_auto']['in_collision'][1]
                    or s2['planner_sphere_query_auto']['in_collision'][2]
                ),
                's3_after_2_bg_frames_box_front_still_colliding': bool(s3_box_front_col),
                's3_after_2_bg_frames_box_center_still_colliding': bool(s3_box_ctr_col),
                's3_old_obstacle_residual_present': bool(s3_box_front_col or s3_box_ctr_col),
                'ref_s3_fresh_last_frame_box_colliding': bool(ref_s3_front_col or ref_s3_ctr_col),
                's3_vs_ref_s3_front_esdf_m': [
                    s3['voxel_probes'][1]['esdf_m'],
                    ref_s3['voxel_probes'][1]['esdf_m'],
                ],
                's3_vs_ref_s3_center_esdf_m': [
                    s3['voxel_probes'][2]['esdf_m'],
                    ref_s3['voxel_probes'][2]['esdf_m'],
                ],
                's4_after_s3_hash_unchanged_zero_valid_pixels': bool(not s4['hash_changed_vs_prev']),
                'c3_nodata_after_box_preserved_obstacle_and_hash': c3_preserved_box_on_nodata,
            },
        }

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    adapter.destroy()

    out_report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fixed_grid_name': FIXED_GRID_NAME,
        'fixed_base_pose_w': list(FIXED_BASE_POSE_W),
        'probes': [
            {'probe_name': n, 'point_w': list(p), 'radius_m': r}
            for n, p, r in FIXED_PROBES_WORLD
        ],
        'planner_peak_vram_mb': peak_vram_mb,
        'timing_notice': 'All stage timings are single-run diagnostic measurements.',
        'backends': backends_out,
    }
    out_json = out_15f / '15f_planner_verify_report.json'
    out_json.write_text(json.dumps(out_report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15F-Verify] Complete. Saved report to {out_json} (peak VRAM {peak_vram_mb} MB)')


if __name__ == '__main__':
    main()
