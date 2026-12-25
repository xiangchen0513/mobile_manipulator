"""exp15_rgbd_mapping / 15G-3c：C06 `SV_front_mid` 单视合法起点双后端 10mm 建图与同预算预抓位规划。

严格遵守任务书 15G/15H/15I 约束：
1. 仅使用 `C06_shelf_mug_handle_side/view_0_SV_front_mid.npz` 单视 RGB-D、预测掩膜与合法起点姿态；
2. B1 (`--mode b1_map`, env_curobo) 与 B2 (`--mode b2_map`, env_nvblox) 建图均强制经 15H 跨进程绑定回验
   (`bound_perception_decisions.json`)，仅排除通过校验的 `SV_front_mid` 预测目标掩膜；
3. 规划 (`--mode plan`, env_curobo) 严格按上轮协议：`seed=42, max_attempts=2, limit_mode='comfort'`，
   静态货架 + 单视预测杯代理 + 实际预开口 + 最多前 4 个冻结候选；
4. 全程使用 15I 严格全角点球心审计，并明示仅覆盖球心与 15I GPU 边界未知局限性，绝不夸大为物理可执行。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import random
import sys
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

from common_15b import (
    COMMON_EXTENT_XYZ_M,
    COMMON_GRID_CENTER_W,
    COMMON_VOXEL_SIZE_M,
    assert_safe_output_dir,
)
from mobile_manipulator.contracts.online_geometry import EstimatedObjectSpec
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz, save_esdf_grid_npz
from run_15e_prepare_and_candidates import (
    DEFAULT_HIST_15A_DIR,
    _load_15a_lookup,
    evaluate_scene_views_unified,
)
from run_15g_c06_front_mid_prepare import C06_SINGLE_VIEW_SPEC


def _load_bound_c06_single_view_frame(in_15a: Path, out_c06: Path) -> dict[str, Any]:
    bound_path = out_c06 / 'bound_perception_decisions.json'
    if not bound_path.is_file():
        raise ValueError(f'Missing 15H bound perception file: {bound_path}')
    bound_doc = json.loads(bound_path.read_text(encoding='utf-8'))
    sid = C06_SINGLE_VIEW_SPEC['scene_id']
    bound_frames = bound_doc['scenes'][sid]['frames']
    lut = _load_15a_lookup(in_15a)
    ev = evaluate_scene_views_unified(
        C06_SINGLE_VIEW_SPEC,
        in_15a,
        lut_15a=lut,
        bound_decisions_by_frame=bound_frames,
        raise_on_binding_mismatch=True,
    )
    if len(ev['frame_entries']) != 1:
        raise ValueError(f'Expected 1 view for C06 single-view, got {len(ev["frame_entries"])}')
    ent = ev['frame_entries'][0]
    if ent['binding_verified'] is not True:
        raise ValueError(f'15H binding verification failed: {ent["binding_mismatches"]}')
    return ent


def _run_b1_map(in_15a: Path, out_c06: Path) -> None:
    import torch
    from mobile_manipulator.perception.mappers import CuRoboV2VolumetricMapper

    ent = _load_bound_c06_single_view_frame(in_15a, out_c06)
    vw = ent['view']
    vr = ent['validation']
    maps_dir = out_c06 / 'maps' / 'b1_curobo'
    maps_dir.mkdir(parents=True, exist_ok=True)

    mapper = CuRoboV2VolumetricMapper(
        grid_center_w=COMMON_GRID_CENTER_W,
        extent_meters_xyz=COMMON_EXTENT_XYZ_M,
        tsdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
        esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
        truncation_distance_m=0.030,
        image_hw=vw['depth_m'].shape,
        depth_min_m=0.05,
        depth_max_m=2.50,
        frustum_decay_factor=1.0,
        decay_factor=1.0,
        data_source='15g::C06_SV_front_mid_1view::unified_bound_pred_only',
    )
    integ = mapper.integrate_frame(
        depth_m=vw['depth_m'],
        K=vw['K'],
        T_world_optical=vw['T_world_optical'],
        valid_depth=vw['valid_depth'],
        exclude_mask=vr['exclude_mask'] if vr['allow_target_exclusion_from_env'] else None,
        rgb=vw['rgb'],
        view_name='SV_front_mid',
        robot_mask_applied=False,
    )
    grid, diag = mapper.compute_esdf_grid(name='b1_15g_C06_front_mid_1view')
    grid.metadata['binding_verified'] = True
    grid.metadata['binding_sha256'] = vr['fingerprints']['binding_sha256']
    grid.metadata['left_oblique_mixed'] = False
    gpath = save_esdf_grid_npz(grid, maps_dir / 'C06_front_mid_1view_env_pred_excluded.npz')
    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'curobo_v2_mapper',
        'binding_verified': True,
        'binding_sha256': vr['fingerprints']['binding_sha256'],
        'left_oblique_mixed': False,
        'grid_file': str(gpath.relative_to(out_c06)),
        'integrate': integ,
        'diag': diag,
    }
    (out_c06 / 'maps' / 'b1_c06_map_report.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(f'[15G-3c B1] obs={grid.summary_stats()["observed_voxels"]} hash={grid.map_version_hash()} esdf_ms={diag["esdf_compute_ms"]}')
    del mapper
    gc.collect()
    torch.cuda.empty_cache()


def _run_b2_map(in_15a: Path, out_c06: Path) -> None:
    import torch
    from mobile_manipulator.perception.mappers import NvbloxTorchVolumetricMapper

    ent = _load_bound_c06_single_view_frame(in_15a, out_c06)
    vw = ent['view']
    vr = ent['validation']
    maps_dir = out_c06 / 'maps' / 'b2_nvblox'
    maps_dir.mkdir(parents=True, exist_ok=True)

    mapper = NvbloxTorchVolumetricMapper(
        grid_center_w=COMMON_GRID_CENTER_W,
        extent_meters_xyz=COMMON_EXTENT_XYZ_M,
        voxel_size_m=COMMON_VOXEL_SIZE_M,
        esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
        truncation_distance_vox=3.0,
        depth_min_m=0.05,
        depth_max_m=2.50,
        data_source='15g::C06_SV_front_mid_1view::unified_bound_pred_only',
    )
    integ = mapper.integrate_frame(
        depth_m=vw['depth_m'],
        K=vw['K'],
        T_world_optical=vw['T_world_optical'],
        valid_depth=vw['valid_depth'],
        exclude_mask=vr['exclude_mask'] if vr['allow_target_exclusion_from_env'] else None,
        rgb=vw['rgb'],
        view_name='SV_front_mid',
        robot_mask_applied=False,
    )
    grid, diag = mapper.compute_esdf_grid(name='b2_15g_C06_front_mid_1view')
    grid.metadata['binding_verified'] = True
    grid.metadata['binding_sha256'] = vr['fingerprints']['binding_sha256']
    grid.metadata['left_oblique_mixed'] = False
    gpath = save_esdf_grid_npz(grid, maps_dir / 'C06_front_mid_1view_env_pred_excluded.npz')
    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'nvblox_torch_mapper',
        'binding_verified': True,
        'binding_sha256': vr['fingerprints']['binding_sha256'],
        'left_oblique_mixed': False,
        'grid_file': str(gpath.relative_to(out_c06)),
        'integrate': integ,
        'diag': diag,
    }
    (out_c06 / 'maps' / 'b2_c06_map_report.json').write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(f'[15G-3c B2] obs={grid.summary_stats()["observed_voxels"]} hash={grid.map_version_hash()} esdf_ms={diag["esdf_compute_ms"]}')
    del mapper
    gc.collect()
    torch.cuda.empty_cache()


def _freeze_c06_candidates(out_c06: Path) -> dict[str, Any]:
    sid = C06_SINGLE_VIEW_SPEC['scene_id']
    meta = json.loads((out_c06 / 'inputs' / f'{sid}_pred_input.json').read_text(encoding='utf-8'))
    methods = {}
    for mname in ('offcenter_analytical', 'edgegrasp_std'):
        cp = out_c06 / 'candidates' / f'{sid}__{mname}.json'
        methods[mname] = json.loads(cp.read_text(encoding='utf-8')) if cp.is_file() else {'funnel': {'n_frozen_selected': 0}, 'frozen_candidates': []}
    frozen = {
        'frozen_at': datetime.now().isoformat(timespec='seconds'),
        'oracle_mask_used': False,
        'left_oblique_mixed': False,
        'reused_historical_candidates': False,
        'max_candidates_per_branch': 4,
        'flip_policy': 'first_legal_flip_from_prefilter',
        'scene_id': sid,
        'input_meta': meta,
        'methods': methods,
    }
    (out_c06 / 'frozen_candidates.json').write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return frozen


def _run_plan(out_c06: Path, *, seed: int = 42, max_attempts: int = 2) -> None:
    import torch
    from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    frozen = _freeze_c06_candidates(out_c06)
    im = frozen['input_meta']
    sid = frozen['scene_id']
    base_pose_w = tuple(float(v) for v in im['start_base_pose_w'])
    static_shapes = list(im['static_fixture_shapes'])
    with np.load(out_c06 / im['npz_file'], allow_pickle=False) as z:
        q_start = np.asarray(z['q_view_actual'], dtype=np.float64)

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

    b1_grid = load_esdf_grid_npz(out_c06 / 'maps/b1_curobo/C06_front_mid_1view_env_pred_excluded.npz')
    b2_grid = load_esdf_grid_npz(out_c06 / 'maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz')

    traj_dir = out_c06 / 'trajectories'
    traj_dir.mkdir(parents=True, exist_ok=True)

    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=64,
        max_voxel_dims_m=(1.0, 1.0, 0.8),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=1,
    )
    start_lim = adapter.check_q_within_limits(q_start)

    methods_report: dict[str, Any] = {}
    for mname in ('offcenter_analytical', 'edgegrasp_std'):
        mobj = frozen['methods'][mname]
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
        for rep_name, esdf_g in (
            ('cuboid_plus_target_proxy', None),
            ('b1_curobo_hybrid', b1_grid),
            ('b2_nvblox_hybrid', b2_grid),
        ):
            load_info = adapter.load_hybrid_scene(
                base_pose_w=base_pose_w,
                esdf_grid_world=esdf_g,
                cuboid_shapes_world=static_shapes,
                online_target_spec=proxy_spec,
                online_target_world_pose=proxy_T,
                unknown_as_occupied=False,
                force=True,
            )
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
                traj_file_rel = None
                if plan_res['success'] and 'q_traj_rad' in plan_res:
                    q_traj = plan_res.pop('q_traj_rad')
                    tp = traj_dir / f'{sid}__{mname}__{cid}__{rep_name}.npz'
                    np.savez_compressed(
                        tp,
                        q_traj_rad=q_traj.astype(np.float64),
                        q_start_rad=q_start.astype(np.float64),
                        base_pose_w=np.asarray(base_pose_w, dtype=np.float64),
                        eef_pregrasp_pos_w=eef_pre_w.astype(np.float64),
                        eef_R_w=eef_R_w.astype(np.float64),
                        pregrasp_opening_m=np.array(gap_m, dtype=np.float64),
                    )
                    traj_file_rel = str(tp.relative_to(out_c06))
                else:
                    plan_res.pop('q_traj_rad', None)

                # 压缩 per_waypoint_sphere_audit 仅存关键统计，避免报告冗长
                audits = plan_res.pop('per_waypoint_sphere_audit', None)
                wp_summary = None
                if audits:
                    wp_summary = {
                        'coverage_scope': 'sphere_centers_all_nonzero_trilinear_corners',
                        'n_waypoints': len(audits),
                        'total_strict_observed_centers': sum(a['n_spheres_observed'] for a in audits),
                        'total_nearest_observed_centers': sum(a.get('n_spheres_nearest_observed', a['n_spheres_observed']) for a in audits),
                        'total_dropped_mixed_unknown_centers': sum(a.get('n_spheres_nearest_obs_but_trilinear_unknown', 0) for a in audits),
                        'total_unknown_in_bounds_centers': sum(a['n_spheres_unknown_in_bounds'] for a in audits),
                        'total_oob_centers': sum(a['n_spheres_out_of_bounds'] for a in audits),
                    }
                plan_res.pop('per_waypoint_max_collision_cost_m', None)

                cand_rows.append({
                    'candidate_id': cid,
                    'grasp_width_mm': round(float(c['grasp_width_m']) * 1000.0, 2),
                    'pregrasp_opening_mm': round(gap_m * 1000.0, 2),
                    'selected_flip_180': bool(c['selected_flip_180']),
                    'ik': ik_res,
                    'plan': plan_res,
                    'waypoint_sphere_center_summary': wp_summary,
                    'trajectory_file': traj_file_rel,
                    'physical_execution_status': None,  # 未做物理执行，严格留空
                })

            n_ik = sum(1 for r in cand_rows if r['ik']['ik_success'])
            n_pl = sum(1 for r in cand_rows if r['plan']['success'])
            n_blk = sum(1 for r in cand_rows if r['plan'].get('blocked_reason') == 'start_joint_limit_violation')
            reps_out[rep_name] = {
                'scene_load': load_info,
                'n_candidates': len(cand_rows),
                'n_ik_success': n_ik,
                'n_plan_success': n_pl,
                'n_start_limit_blocked': n_blk,
                'candidates': cand_rows,
            }
            print(
                f'[15G-3c Plan] {sid} | {mname:20s} | {rep_name:24s} '
                f'| cand={len(cand_rows)} | ik={n_ik}/{len(cand_rows)} | plan_ok={n_pl}/{len(cand_rows)} | start_blk={n_blk}'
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
        'scene_id': sid,
        'oracle_mask_used': False,
        'left_oblique_mixed': False,
        'protocol': {
            'seed': int(seed),
            'max_attempts': int(max_attempts),
            'limit_mode': 'comfort',
            'enforce_start_limits': True,
            'tsdf_esdf_voxel_size_m': COMMON_VOXEL_SIZE_M,
            'truncation_distance_m': 0.030,
            'gpu_unknown_boundary_caveat': (
                '15I 已证实 cuRobo GPU 默认模式对 B2 未知边界存在 +10 m 哨兵三线性漏碰反例，'
                '且球心审计仅覆盖部分球心，故本规划结果仅作离线预抓位几何/运动学核验，严禁直接宣称物理可执行。'
            ),
        },
        'start_base_pose_w': list(base_pose_w),
        'start_q_view_actual_check': start_lim,
        'predicted_target_proxy': proxy_d,
        'methods': methods_report,
        'peak_vram_mb': peak_vram_mb,
    }
    out_json = out_c06 / '15g_c06_planning_report.json'
    out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15G-3c Plan] Saved report to {out_json} (peak VRAM {peak_vram_mb} MB)')


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15G-3c C06 SV_front_mid single-view maps and planning.')
    parser.add_argument('--mode', choices=('b1_map', 'b2_map', 'plan'), required=True)
    parser.add_argument('--in-15a-dir', type=str, default=str(DEFAULT_HIST_15A_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    out_c06 = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15g/c06_front_mid_1view',
        allow_overwrite=bool(args.allow_overwrite),
    )
    in_15a = Path(args.in_15a_dir).resolve()
    if args.mode == 'b1_map':
        _run_b1_map(in_15a, out_c06)
    elif args.mode == 'b2_map':
        _run_b2_map(in_15a, out_c06)
    elif args.mode == 'plan':
        _run_plan(out_c06, seed=int(args.seed), max_attempts=int(args.max_attempts))


if __name__ == '__main__':
    main()
