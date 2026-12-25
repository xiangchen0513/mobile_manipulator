"""exp15_rgbd_mapping / 15C：真实 15A 预测掩膜与 15B 三维建图/规划端联通验证（零仿真真值掩膜回退）。

运行环境：`env_curobo`。
验证要求：
1. 仅读取 15A 实际网络保存的真实预测掩膜（`15a/pred_masks/`），严禁用仿真真值掩膜兜底；
2. 覆盖三类关键场景：
   - 目标检出场景（实际网络检出目标 -> 仅用预测掩膜提取目标 3D 点云 + 排除预测目标后构建环境 ESDF + 允许进入抓取候选环节）；
   - 目标+邻物场景（提取目标点云的同时将邻物保留在环境 ESDF 与障碍点云中）；
   - 目标漏检 / 类别不支持场景（预测目标掩膜为空 -> 全深度保留至环境 ESDF，未识别物体与邻物均维持障碍属性，未知空间保持标记，
     xArm6 规划器碰撞查询确认仍具防碰保护，且下游显式拦截无目标抓取提交 `eligible_for_submission=False`）。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CUROBO_ROOT = ROOT / 'third_party' / 'curobo'
if str(CUROBO_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_ROOT))

from mobile_manipulator.perception.geometry_fit import fit_single_view_geometry
from mobile_manipulator.perception.mappers import (
    CuRoboV2VolumetricMapper,
    save_esdf_grid_npz,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import target_class_to_shape_family
from mobile_manipulator.perception.segmenters.base import evaluate_perception_candidate_gate
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from common_15b import assert_safe_output_dir

OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'


def evaluate_grasp_submission_gate(
    *,
    target_found: bool,
    match_status: str,
    target_3d_points: int,
    min_target_3d_points: int = 30,
    **kwargs: Any,
) -> dict[str, Any]:
    """15D 修正后的感知候选放行闸门（保留兼容入口名，明确区分候选放行与物理提交）。"""
    return evaluate_perception_candidate_gate(
        target_found=target_found,
        match_status=match_status,
        target_3d_points=target_3d_points,
        min_target_3d_points=min_target_3d_points,
        **kwargs,
    )


def _load_frame_bundle(dataset: str, case_id: str, view_name: str) -> dict[str, Any]:
    if dataset == 'obs_replay_v1':
        cdir = OBS_REPLAY_DIR / case_id
        om = json.loads((cdir / 'online_meta.json').read_text(encoding='utf-8'))
        vm = next(v for v in om['views'] if v['view_name'] == view_name)
        with np.load(cdir / vm['file'], allow_pickle=False) as z:
            return {
                'dataset': dataset,
                'case_id': case_id,
                'view_name': view_name,
                'target_class': str(om['target_class']),
                'floor_z_m': float(om['floor_z_m']),
                'shelf_front_edge_x': float(om['shelf_front_edge_x']),
                'shelf_clearance_m': float(om['shelf_clearance_m']),
                'retract_mode': str(om['retract_mode']),
                'static_fixture_shapes': list(om.get('static_fixture_shapes', [])),
                'rgb': np.asarray(z['rgb'], dtype=np.uint8),
                'depth_m': np.asarray(z['depth_m'], dtype=np.float32),
                'valid_depth': np.asarray(z['valid_depth'], dtype=bool),
                'K': np.asarray(z['K'], dtype=np.float64),
                'T_world_optical': np.asarray(z['T_world_optical'], dtype=np.float64),
                'base_pose_w': tuple(float(x) for x in z['base_pose_w']),
                # 仅用于离线审计验证“未识别物体是否保留在环境地图中”，严禁作为在线输入！
                'audit_only_ref_target_mask': np.asarray(z['target_mask'], dtype=bool),
                'audit_only_ref_obstacle_mask': np.asarray(z['obstacle_mask'], dtype=bool),
            }
    if dataset == 'm2b1_obs_cache_17':
        manifest = json.loads((M2B1_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
        item = manifest['items'][view_name]
        with np.load(M2B1_CACHE_DIR / f'{view_name}.npz', allow_pickle=False) as z:
            return {
                'dataset': dataset,
                'case_id': case_id,
                'view_name': view_name,
                'target_class': str(item['object_name']),
                'floor_z_m': 0.50,
                'shelf_front_edge_x': 0.90,
                'shelf_clearance_m': 0.35,
                'retract_mode': 'vertical',
                'static_fixture_shapes': [],
                'rgb': np.asarray(z['rgb'], dtype=np.uint8),
                'depth_m': np.asarray(z['depth_m'], dtype=np.float32),
                'valid_depth': np.asarray(z['valid_depth'], dtype=bool),
                'K': np.asarray(z['K'], dtype=np.float64),
                'T_world_optical': np.asarray(z['T_world_optical'], dtype=np.float64),
                'base_pose_w': tuple(float(x) for x in z['base_pose']),
                'audit_only_ref_target_mask': np.asarray(z['target_mask'], dtype=bool),
                'audit_only_ref_obstacle_mask': np.asarray(z['obstacle_mask'], dtype=bool),
            }
    raise ValueError(f'Unknown dataset {dataset!r}')


def _select_15c_cases(full_15a: dict[str, Any]) -> list[dict[str, str]]:
    """从 15A 实际网络结果中自动挑选代表性的检出、邻物检出、漏检与不支持场景（零硬编码兜底）。"""
    selected: list[dict[str, str]] = []
    a1_broad = full_15a['a1_yoloe']['per_frame_broad']
    a2_strict = full_15a['a2_yolo26']['per_frame_strict']

    # 1) 检出成功场景（优先选 obs_replay_v1 C06 或高 IoU 目标检出帧）
    det_pref = [r for r in a1_broad if r['target_found'] and r['case_id'] == 'C06_shelf_mug_handle_side']
    if not det_pref:
        det_pref = sorted([r for r in a1_broad if r['target_found']], key=lambda x: -x['mask_iou'])
    if det_pref:
        r = det_pref[0]
        selected.append({
            'role': 'detected_single_target',
            'backend_mode': 'a1_yoloe_broad',
            'frame_id': r['frame_id'],
            'dataset': r['dataset'],
            'case_id': r['case_id'],
            'view_name': r['view_name'],
        })

    # 2) 带邻物障碍的检出场景（优先选真实近距邻物 ref_obstacle_px > 5000 如 occ_bottle_V_side_oblique）
    nb_det = sorted(
        [r for r in a1_broad if r['target_found'] and r['ref_obstacle_px'] > 5000],
        key=lambda x: -x['mask_iou'],
    )
    if not nb_det:
        nb_det = sorted(
            [r for r in a1_broad if r['target_found'] and r['ref_obstacle_px'] > 1000],
            key=lambda x: -x['mask_iou'],
        )
    if nb_det:
        r = nb_det[0]
        selected.append({
            'role': 'detected_with_neighbor_obstacle',
            'backend_mode': 'a1_yoloe_broad',
            'frame_id': r['frame_id'],
            'dataset': r['dataset'],
            'case_id': r['case_id'],
            'view_name': r['view_name'],
        })

    # 3) YOLOE 真实漏检/未确认场景（若有）
    a1_miss = [r for r in a1_broad if not r['target_found']]
    if a1_miss:
        # 优先挑选带邻物或货架场景（如 C10 / C09 / C02）
        pref_miss = [r for r in a1_miss if r['dataset'] == 'obs_replay_v1'] or a1_miss
        r = pref_miss[0]
        selected.append({
            'role': 'missed_target_yoloe',
            'backend_mode': 'a1_yoloe_broad',
            'frame_id': r['frame_id'],
            'dataset': r['dataset'],
            'case_id': r['case_id'],
            'view_name': r['view_name'],
        })

    # 4) YOLO26-seg 明确类别不支持场景（如 C10 box）
    a2_unsup = [r for r in a2_strict if r['match_status'] == 'unsupported_category' and r['case_id'] == 'C10_shelf_pudding_corridor_neighbor']
    if not a2_unsup:
        a2_unsup = [r for r in a2_strict if r['match_status'] == 'unsupported_category']
    if a2_unsup:
        r = a2_unsup[0]
        selected.append({
            'role': 'unsupported_category_yolo26',
            'backend_mode': 'a2_yolo26_strict',
            'frame_id': r['frame_id'],
            'dataset': r['dataset'],
            'case_id': r['case_id'],
            'view_name': r['view_name'],
        })
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15C perception-to-mapping-to-planner linkage.')
    parser.add_argument('--in-15a-dir', type=str, default=None, help='Read-only 15a directory containing 15a_full_results.json and pred_masks/.')
    parser.add_argument('--out-dir', type=str, required=True, help='Fresh timestamped root output directory for exp15.')
    parser.add_argument('--allow-overwrite', action='store_true', help='Explicitly allow writing into an existing non-frozen subdir.')
    args = parser.parse_args()

    import torch

    out_root = Path(args.out_dir).resolve()
    out_15a = Path(args.in_15a_dir).resolve() if args.in_15a_dir else (out_root / '15a')
    out_15c = assert_safe_output_dir(
        out_root,
        subdir_name='15c',
        sentinel_files=('15c_bridge_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_15c.mkdir(parents=True, exist_ok=True)

    full_15a = json.loads((out_15a / '15a_full_results.json').read_text(encoding='utf-8'))
    cases = _select_15c_cases(full_15a)
    print(f'[15C] Selected {len(cases)} real 15A prediction cases: {[(c["role"], c["frame_id"], c["backend_mode"]) for c in cases]}')

    # 索引 15a_full_results 中的每帧记录以核验类别与实例数一致性
    frame_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for model_key, mod_obj in full_15a.items():
        if not isinstance(mod_obj, dict):
            continue
        for mm in ('strict', 'broad'):
            for rec in mod_obj.get(f'per_frame_{mm}', []):
                frame_lookup[(f'{model_key}_{mm}', str(rec['frame_id']))] = rec

    # 准备一个共享的 xArm6 规划场景适配器，验证未识别目标在规划器内仍触发真实防碰保护
    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=80,
        max_voxel_dims_m=(1.0, 1.0, 0.7),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=1,
    )

    bridge_results: list[dict[str, Any]] = []
    for spec in cases:
        fid = spec['frame_id']
        bmode = spec['backend_mode']
        mask_path = out_15a / 'pred_masks' / bmode / f'{fid}.npz'
        with np.load(mask_path, allow_pickle=False) as mz:
            pred_t = np.asarray(mz['target_mask'], dtype=bool)
            pred_o = np.asarray(mz['obstacle_mask'], dtype=bool)
            pmeta = json.loads(str(mz['meta_json'].item()))
        rec_15a = frame_lookup.get((bmode, fid), {})
        expected_mode = 'strict' if bmode.endswith('_strict') else 'broad'

        # 严格断言：严禁任何真值掩膜冒充网络预测
        assert 'oracle' not in str(pmeta.get('backend', '')).lower()
        fr = _load_frame_bundle(spec['dataset'], spec['case_id'], spec['view_name'])
        h, w = fr['depth_m'].shape
        vd = fr['valid_depth'] & np.isfinite(fr['depth_m']) & (fr['depth_m'] >= 0.05) & (fr['depth_m'] <= 2.2)

        # 1) 仅在预测状态唯一一致时反投影目标 3D 点云（零真值回退）
        raw_single_ok = bool(pmeta.get('target_found')) and str(pmeta.get('match_status')) == 'detected_single'
        pred_t_pts_opt = backproject(fr['depth_m'], fr['K'], pred_t & vd) if raw_single_ok else np.empty((0, 3))
        pred_t_pts_w = transform_points(pred_t_pts_opt, fr['T_world_optical']) if len(pred_t_pts_opt) else np.empty((0, 3))
        if len(pred_t_pts_w):
            pred_t_pts_w = pred_t_pts_w[
                np.isfinite(pred_t_pts_w).all(axis=1)
                & (pred_t_pts_w[:, 2] >= fr['floor_z_m'] + 0.002)
                & (pred_t_pts_w[:, 2] <= fr['floor_z_m'] + 0.55)
            ]

        # 2) 严格感知候选放行闸门（核验状态、实例数、帧、类别、模式、形状、有效深度与 3D 点数）
        gate = evaluate_perception_candidate_gate(
            target_found=bool(pmeta.get('target_found')),
            match_status=str(pmeta.get('match_status')),
            target_3d_points=int(len(pred_t_pts_w)),
            min_target_3d_points=30,
            n_dedup_matched=rec_15a.get('n_dedup_matched'),
            pred_target_mask=pred_t,
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            depth_min_m=0.05,
            depth_max_m=2.2,
            expected_image_hw=(h, w),
            pred_frame_id=str(pmeta.get('frame_id', '')),
            expected_frame_id=fid,
            pred_target_class=str(pmeta.get('target_class', rec_15a.get('target_class', ''))),
            expected_target_class=fr['target_class'],
            pred_match_mode=str(pmeta.get('match_mode', '')),
            expected_match_mode=expected_mode,
            backend=str(pmeta.get('backend', '')),
        )

        est_geom = None
        if gate['eligible_for_candidate_generation'] and len(pred_t_pts_w) >= 15:
            est = fit_single_view_geometry(
                pred_t_pts_w,
                fr['T_world_optical'][:3, 3],
                table_height_m=fr['floor_z_m'],
                shape_family_hint=target_class_to_shape_family(fr['target_class']),
            )
            if est is not None and getattr(est, 'valid', False) and est.est_center_w is not None and est.est_size_xyz is not None:
                est_geom = {
                    'shape': est.est_shape,
                    'center_w': [round(float(v), 5) for v in est.est_center_w],
                    'size_m': [round(float(v), 5) for v in est.est_size_xyz],
                }

        # 3) 构建环境三维 ESDF（仅在感知闸门全部通过时排除预测 target_mask；否则绝不移除存疑障碍！）
        exclude_for_env = pred_t if gate['allow_target_exclusion_from_env'] else None
        mapper = CuRoboV2VolumetricMapper(
            grid_center_w=(1.05, 0.0, 0.72),
            extent_meters_xyz=(0.80, 0.80, 0.60),
            tsdf_voxel_size_m=0.010,
            esdf_voxel_size_m=0.010,
            truncation_distance_m=0.030,
            image_hw=(h, w),
            depth_min_m=0.05,
            depth_max_m=2.50,
            frustum_decay_factor=1.0,
            decay_factor=1.0,
            data_source=f'15c_bridge::{bmode}::{fid}',
        )
        int_st = mapper.integrate_frame(
            depth_m=fr['depth_m'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            valid_depth=fr['valid_depth'],
            exclude_mask=exclude_for_env,
            rgb=fr['rgb'],
            view_name=fr['view_name'],
            robot_mask_applied=False,
        )
        env_grid, mapper_diag = mapper.compute_esdf_grid(name=f'15c_{spec["role"]}')
        grid_path = save_esdf_grid_npz(env_grid, out_15c / f'{spec["role"]}__{fid}.npz')
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

        ule = UnifiedLocalEnvironment(
            static_fixture_shapes=fr['static_fixture_shapes'],
            floor_z_m=fr['floor_z_m'],
            shelf_front_edge_x=fr['shelf_front_edge_x'],
            shelf_clearance_m=fr['shelf_clearance_m'],
            retract_mode=fr['retract_mode'],
            target_class=fr['target_class'],
            initial_base_pose_w=fr['base_pose_w'],
        )
        ule_st = ule.ingest_view(
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            target_mask=pred_t if gate['eligible_for_candidate_generation'] else np.zeros((h, w), dtype=bool),
            obstacle_mask=pred_o,
            base_pose_w=fr['base_pose_w'],
            rgb=fr['rgb'],
            view_name=fr['view_name'],
            mask_source=f'real_pred::{bmode}',
            target_confidence=float(pmeta['target_confidence']),
        )

        # 4) 离线审计：使用严格绝对距离 |esdf| <= 20mm 并显式列清参考有效点/图内可插值/已观测各分母
        def _audit_region_esdf(audit_mask: np.ndarray) -> dict[str, Any]:
            pts_o = backproject(fr['depth_m'], fr['K'], audit_mask & vd)
            n_ref = int(len(pts_o))
            if n_ref == 0:
                return {'n_ref_valid_depth_pts': 0}
            pts_w = transform_points(pts_o, fr['T_world_optical'])
            det = env_grid.query_points_detailed(pts_w)
            d_vals = det['distances_m']
            in_grid = det['in_bounds'] & np.isfinite(d_vals)
            obs = det['observed']
            n_in = int(in_grid.sum())
            n_obs = int(obs.sum())
            abs_near = in_grid & (np.abs(d_vals) <= 0.020)
            one_sided_near = in_grid & (d_vals <= 0.020)
            abs_near_obs = abs_near & obs
            dv = d_vals[in_grid]
            return {
                'n_ref_valid_depth_pts': n_ref,
                'n_in_grid_interpolable_pts': n_in,
                'n_out_of_bounds_pts': int(n_ref - n_in),
                'n_observed_pts': n_obs,
                'n_unknown_in_grid_pts': int((in_grid & (~obs)).sum()),
                'n_abs_le_20mm_pts': int(abs_near.sum()),
                'n_one_sided_le_20mm_pts': int(one_sided_near.sum()),
                'n_abs_le_20mm_and_observed_pts': int(abs_near_obs.sum()),
                'observed_over_in_grid': round(float(n_obs) / n_in, 5) if n_in else None,
                'observed_over_all_ref': round(float(n_obs) / n_ref, 5),
                'abs_le_20mm_over_in_grid': round(float(abs_near.sum()) / n_in, 5) if n_in else None,
                'abs_le_20mm_over_all_ref': round(float(abs_near.sum()) / n_ref, 5),
                'abs_le_20mm_and_observed_over_all_ref': round(float(abs_near_obs.sum()) / n_ref, 5),
                'median_esdf_mm': round(float(np.median(dv)) * 1000.0, 2) if n_in else None,
                'p90_abs_esdf_mm': round(float(np.percentile(np.abs(dv), 90)) * 1000.0, 2) if n_in else None,
            }

        target_region_audit = _audit_region_esdf(fr['audit_only_ref_target_mask'])
        neighbor_region_audit = _audit_region_esdf(fr['audit_only_ref_obstacle_mask'])
        ref_t_vd = fr['audit_only_ref_target_mask'] & vd
        ref_o_vd = fr['audit_only_ref_obstacle_mask'] & vd
        pred_t_active = (pred_t & vd) if gate['allow_target_exclusion_from_env'] else np.zeros((h, w), dtype=bool)
        mask_leak_audit = {
            'ref_target_valid_px': int(ref_t_vd.sum()),
            'pred_excluded_valid_px': int(pred_t_active.sum()),
            'missed_ref_target_outside_pred_px': int((ref_t_vd & (~pred_t_active)).sum()),
            'pred_overlap_ref_neighbor_px': int((pred_t_active & ref_o_vd).sum()),
            'pred_outside_ref_target_px': int((pred_t_active & (~ref_t_vd)).sum()),
        }

        # 5) 将 15C 环境 ESDF 真正载入 xArm6 规划器并查询未知/障碍保护
        load_st = adapter.load_hybrid_scene(
            base_pose_w=fr['base_pose_w'],
            cuboid_shapes_world=fr['static_fixture_shapes'],
            esdf_grid_world=env_grid,
            unknown_as_occupied=False,
            force=True,
        )
        # 在目标/货架中心附近采样一条前伸探测构型，验证环境 ESDF 生效
        q_probe_reach = np.array([
            np.deg2rad([-4.0, -55.0, -60.0, 0.0, 115.0, -2.3]),  # safe retracted
            np.deg2rad([0.0, 14.0, -76.0, 0.0, 62.0, 0.0]),       # deep shelf reach
        ], dtype=np.float64)
        q_chk = adapter.query_xarm6_collision(q_probe_reach, activation_distance_m=0.0)

        rec = {
            'role': spec['role'],
            'frame_id': fid,
            'dataset': spec['dataset'],
            'case_id': spec['case_id'],
            'view_name': spec['view_name'],
            'target_class': fr['target_class'],
            'prediction_provenance': pmeta,
            'target_3d_extraction': {
                'pred_target_mask_px': int(pred_t.sum()),
                'extracted_target_3d_points': int(len(pred_t_pts_w)),
                'fitted_geometry': est_geom,
            },
            'grasp_submission_gate': gate,
            'env_mapping_curobo_v2': {
                'grid_file': str(grid_path.relative_to(out_root)),
                'target_excluded_from_env': bool(exclude_for_env is not None),
                'integrate_stats': int_st,
                'esdf_summary': env_grid.summary_stats(),
                'unknown_voxels_preserved': int(env_grid.summary_stats()['unknown_voxels']),
                'unknown_ratio_preserved': env_grid.summary_stats()['unknown_ratio'],
            },
            'unified_local_env_stats': ule_st,
            'offline_audit_obstacle_preservation': {
                'ref_target_region_in_env_esdf': target_region_audit,
                'ref_neighbor_region_in_env_esdf': neighbor_region_audit,
                'mask_exclusion_leak_audit': mask_leak_audit,
                'unrecognized_target_preserved_as_obstacle': (
                    bool((target_region_audit.get('abs_le_20mm_and_observed_over_all_ref') or 0.0) >= 0.70)
                    if not gate['eligible_for_candidate_generation'] else None
                ),
            },
            'planner_live_check': {
                'load_update_ms': load_st['update_ms'],
                'retracted_in_collision': q_chk['in_collision'][0],
                'deep_reach_in_collision': q_chk['in_collision'][1],
                'deep_reach_max_cost': q_chk['max_sphere_cost'][1],
            },
        }
        bridge_results.append(rec)
        print(f'[15C] {spec["role"]:30s} | status={pmeta["match_status"]:22s} '
              f'| tgt_3d={len(pred_t_pts_w):5d} | cand_gate={gate["eligible_for_candidate_generation"]} '
              f'| tgt_esdf_med={target_region_audit.get("median_esdf_mm")}mm '
              f'| nb_esdf_med={neighbor_region_audit.get("median_esdf_mm")}mm '
              f'| unk_ratio={env_grid.summary_stats()["unknown_ratio"]}')

    adapter.destroy()
    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'oracle_fallback_used': False,
        'n_cases': len(bridge_results),
        'cases': bridge_results,
    }
    out_json = out_15c / '15c_bridge_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15C] Complete. Saved report to {out_json}')


if __name__ == '__main__':
    main()
