"""exp15_rgbd_mapping / 15D：离线接口修正复验与原 15C 四例完整分母重算（纯 CPU，只读历史产物）。

运行环境：基础 Python（零 GPU / Isaac Sim / 重依赖）。
输出：写入全新时间戳 `--out-dir` 下的 `15d/` 目录，严格不覆写历史 `20261223_141637_rgbd_mapping`。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    load_esdf_grid_npz,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenters.base import (
    InstanceDetection,
    evaluate_perception_candidate_gate,
    resolve_target_and_obstacle_masks,
)
from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter
from mobile_manipulator.planning.curobo.grasp_planner import CuRoboGraspPlanner


DEFAULT_HIST_DIR = ROOT / 'generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'


def _run_15d_counterexample_probes() -> dict[str, Any]:
    """执行全部 15D 接口反例验证（深度、感知闸门、坐标系与站位、未知区填充缓存、原封装旋转回归）。"""
    out: dict[str, Any] = {}

    # 1) 深度检查反例：valid_depth 全真但深度为 NaN / 0 / -0.5 / 10.0 vs 合法 1.0
    hw = (10, 10)
    mask = np.ones(hw, dtype=bool)
    inst = InstanceDetection(0, 0, 'box', 0.93, (0, 0, 10, 10), mask, 100)
    depth_probes = []
    for label, dval, vflag in (
        ('nan_with_valid_true', float('nan'), True),
        ('zero_with_valid_true', 0.0, True),
        ('neg_with_valid_true', -0.2, True),
        ('far_with_valid_true', 8.0, True),
        ('ok_1m_with_valid_false', 1.0, False),
        ('ok_1m_with_valid_true', 1.0, True),
    ):
        res = resolve_target_and_obstacle_masks(
            image_hw=hw,
            target_class='box',
            detections=[inst],
            strict_allowed_names=('box',),
            broad_allowed_names=('box',),
            depth_m=np.full(hw, dval, dtype=np.float32),
            valid_depth=np.full(hw, vflag, dtype=bool),
        )
        depth_probes.append({
            'case': label,
            'match_status': res['match_status'],
            'target_found': res['target_found'],
            'valid_depth_pixels_in_target': res['valid_depth_pixels_in_target'],
            'obstacle_mask_preserved_px': int(res['obstacle_mask'].sum()),
        })
    out['depth_check_probes'] = depth_probes

    # 2) 感知放行闸门反例：冲突状态、29/30 边界、元数据不符、坏深度、合法样本（绝不授权物理提交）
    gate_probes = []
    for status in ('not_detected', 'unsupported_category', 'multi_instance_ambiguous', 'no_valid_depth', 'detected_single'):
        g = evaluate_perception_candidate_gate(
            target_found=True,
            match_status=status,
            target_3d_points=30,
        )
        gate_probes.append({
            'case': f'target_found_true__status_{status}__30pts',
            **g,
        })

    depth_ok = np.full(hw, 0.85, dtype=np.float32)
    vd_ok = np.ones(hw, dtype=bool)
    for label, kw in (
        ('boundary_29_pts', dict(target_found=True, match_status='detected_single', target_3d_points=29, min_target_3d_points=30, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='f0', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='a1_yoloe')),
        ('boundary_30_pts_legal', dict(target_found=True, match_status='detected_single', target_3d_points=30, min_target_3d_points=30, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='f0', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='a1_yoloe')),
        ('frame_mismatch', dict(target_found=True, match_status='detected_single', target_3d_points=50, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='wrong', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='a1_yoloe')),
        ('class_mismatch', dict(target_found=True, match_status='detected_single', target_3d_points=50, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='f0', expected_frame_id='f0', pred_target_class='mug', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='a1_yoloe')),
        ('mode_mismatch', dict(target_found=True, match_status='detected_single', target_3d_points=50, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='f0', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='strict', expected_match_mode='broad', backend='a1_yoloe')),
        ('shape_mismatch', dict(target_found=True, match_status='detected_single', target_3d_points=50, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=(20, 20), pred_frame_id='f0', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='a1_yoloe')),
        ('zero_depth_in_mask', dict(target_found=True, match_status='detected_single', target_3d_points=50, n_dedup_matched=1, pred_target_mask=mask, depth_m=np.zeros(hw, dtype=np.float32), valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='f0', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='a1_yoloe')),
        ('oracle_backend_blocked', dict(target_found=True, match_status='detected_single', target_3d_points=50, n_dedup_matched=1, pred_target_mask=mask, depth_m=depth_ok, valid_depth=vd_ok, expected_image_hw=hw, pred_frame_id='f0', expected_frame_id='f0', pred_target_class='bottle', expected_target_class='bottle', pred_match_mode='broad', expected_match_mode='broad', backend='oracle_instance_seg')),
    ):
        gate_probes.append({'case': label, **evaluate_perception_candidate_gate(**kw)})
    out['perception_gate_probes'] = gate_probes

    # 3) 混合适配器坐标系、站位（含 0.3->0.5 m 与偏航）与未知区填充缓存验证
    writes: list[Any] = []
    planner = SimpleNamespace(
        clear_scene_cache=lambda: None,
        update_world=writes.append,
        scene_collision_checker=SimpleNamespace(collision_types={}, get_obstacle_names=lambda **kw: []),
    )
    adapter = SimpleNamespace(
        _Cuboid=SimpleNamespace,
        _SceneCfg=SimpleNamespace,
        planner=planner,
        _scene_signature=None,
        cache_hit_count=0,
        reload_count=0,
        voxel_buffer_capacity=200,
        _torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
        last_update_ms=0.0,
        last_transfer_ms=0.0,
        last_loaded_meta={},
        _loaded_cuboids_base=[],
        _loaded_esdf_base=None,
        _loaded_base_pose_w=None,
    )

    def _fake_convert(self, **kw):
        val = kw['unknown_occupied_value_m'] if kw.get('unknown_as_occupied') else kw.get('unknown_free_value_m', 10.0)
        return np.where(self.observed_mask, self.esdf_m, val)

    u_world = UniformESDFGrid(
        name='probe',
        esdf_m=np.ones((3, 3, 3), dtype=np.float32),
        observed_mask=np.zeros((3, 3, 3), dtype=bool),
        voxel_size_m=0.01,
        center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
    )
    reused_03 = u_world.transform_to_base_frame((0.3, 0.0, 0.0))
    u_other_cam = UniformESDFGrid(
        name='other_cam',
        esdf_m=np.ones((3, 3, 3), dtype=np.float32),
        observed_mask=np.zeros((3, 3, 3), dtype=bool),
        voxel_size_m=0.01,
        center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
        frame_id='other_camera',
    )
    u_no_prov = UniformESDFGrid(
        name='no_prov',
        esdf_m=np.ones((3, 3, 3), dtype=np.float32),
        observed_mask=np.zeros((3, 3, 3), dtype=bool),
        voxel_size_m=0.01,
        center_pose_wxyz=(0.7, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
        frame_id='base_footprint',
    )

    frame_probes = []
    cache_probes = []
    with patch.object(UniformESDFGrid, 'to_curobo_voxel_grid', _fake_convert):
        for label, grid_in, bp in (
            ('reject_unknown_frame_other_camera', u_other_cam, (0.3, 0.0, 0.0)),
            ('reject_unprovenanced_base_footprint', u_no_prov, (0.3, 0.0, 0.0)),
            ('reject_stale_base_03_at_05', reused_03, (0.5, 0.0, 0.0)),
            ('reject_yaw_mismatch_base_footprint', u_world.transform_to_base_frame((0.3, 0.0, 0.3)), (0.3, 0.0, -0.3)),
            ('accept_world_at_base_03', u_world, (0.3, 0.0, 0.0)),
            ('accept_world_at_base_05', u_world, (0.5, 0.0, 0.0)),
            ('accept_world_with_yaw_90deg', u_world, (0.3, 0.1, math.pi / 2.0)),
            ('accept_matching_base_03', reused_03, (0.3, 0.0, 0.0)),
        ):
            try:
                ans = CuRoboHybridSceneAdapter.load_hybrid_scene(adapter, base_pose_w=bp, esdf_grid_world=grid_in)
                frame_probes.append({
                    'case': label,
                    'accepted': True,
                    'center_base_xyz': ans['esdf']['center_pose_base_wxyz'][:3],
                    'reloaded': ans['reloaded'],
                })
            except ValueError as exc:
                frame_probes.append({
                    'case': label,
                    'accepted': False,
                    'error': str(exc),
                })

        for label, fill, force in (
            ('load_minus_5mm', -0.005, False),
            ('repeat_minus_5mm_hit', -0.005, False),
            ('change_to_minus_30mm_refresh', -0.030, False),
            ('repeat_minus_30mm_hit', -0.030, False),
            ('force_minus_30mm_refresh', -0.030, True),
        ):
            ans = CuRoboHybridSceneAdapter.load_hybrid_scene(
                adapter,
                base_pose_w=(0.3, 0.0, 0.0),
                esdf_grid_world=u_world,
                unknown_as_occupied=True,
                unknown_occupied_value_m=fill,
                force=force,
            )
            cache_probes.append({
                'case': label,
                'requested_fill_m': fill,
                'force': force,
                'reloaded': ans['reloaded'],
                'cache_hit': ans['cache_hit'],
                'actual_voxel_fill_m': round(float(writes[-1].voxel[0][0, 0, 0]), 6),
                'reload_count': ans['reload_count'],
            })

    out['hybrid_adapter_frame_probes'] = frame_probes
    out['hybrid_adapter_cache_probes'] = cache_probes

    # 4) 原 grasp_planner.py 旋转回归（未改原文件）
    gp_writes: list[Any] = []
    gp_planner = SimpleNamespace(
        clear_scene_cache=lambda: None,
        update_world=gp_writes.append,
        scene_collision_checker=SimpleNamespace(collision_types={}, get_obstacle_names=lambda **kw: []),
    )
    gp_wrapper = SimpleNamespace(
        _Cuboid=SimpleNamespace,
        _Scene=SimpleNamespace,
        planner=gp_planner,
        _scene_signature=None,
        _loaded_target_obstacle_name=None,
    )
    obj = SimpleNamespace(shape='cuboid', size=(0.12, 0.04, 0.06))
    val = SimpleNamespace(scene_shapes=[])
    gp_steps = []
    for label, rot_90, force in (
        ('init_yaw0', False, False),
        ('rotate_90deg_auto', True, False),
        ('repeat_90deg_hit', True, False),
        ('force_90deg_refresh', True, True),
    ):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [1.0, 0.0, 0.55]
        if rot_90:
            T[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
        CuRoboGraspPlanner.load_scene_from_validator(
            gp_wrapper, val, (0.0, 0.0, 0.0),
            online_target_spec=obj, online_target_world_pose=T, force=force,
        )
        gp_steps.append({
            'step': label,
            'cumulative_writes': len(gp_writes),
            'target_pose_wxyz': gp_writes[-1].cuboid[0].pose,
        })
    out['grasp_planner_rotation_regression'] = gp_steps
    return out


def _recompute_original_15c_four_cases(hist_dir: Path) -> list[dict[str, Any]]:
    """只读重算历史 20261223_141637_rgbd_mapping/15c 四例，补全全部分母、绝对距离、交集与遮罩遗漏。"""
    orig_report = json.loads((hist_dir / '15c' / '15c_bridge_report.json').read_text(encoding='utf-8'))
    results: list[dict[str, Any]] = []

    for cs in orig_report['cases']:
        fid = str(cs['frame_id'])
        dataset = str(cs['dataset'])
        case_id = str(cs['case_id'])
        view_name = str(cs['view_name'])
        pmeta = cs['prediction_provenance']
        bmode = f"{pmeta['backend']}_{pmeta['match_mode']}"

        # 加载原始观测帧
        if dataset == 'obs_replay_v1':
            cdir = OBS_REPLAY_DIR / case_id
            om = json.loads((cdir / 'online_meta.json').read_text(encoding='utf-8'))
            vm = next(v for v in om['views'] if v['view_name'] == view_name)
            with np.load(cdir / vm['file'], allow_pickle=False) as z:
                depth_m = np.asarray(z['depth_m'], dtype=np.float32)
                valid_depth = np.asarray(z['valid_depth'], dtype=bool)
                K = np.asarray(z['K'], dtype=np.float64)
                T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)
                ref_t = np.asarray(z['target_mask'], dtype=bool)
                ref_o = np.asarray(z['obstacle_mask'], dtype=bool)
        else:
            with np.load(M2B1_CACHE_DIR / f'{view_name}.npz', allow_pickle=False) as z:
                depth_m = np.asarray(z['depth_m'], dtype=np.float32)
                valid_depth = np.asarray(z['valid_depth'], dtype=bool)
                K = np.asarray(z['K'], dtype=np.float64)
                T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)
                ref_t = np.asarray(z['target_mask'], dtype=bool)
                ref_o = np.asarray(z['obstacle_mask'], dtype=bool)

        with np.load(hist_dir / '15a' / 'pred_masks' / bmode / f'{fid}.npz', allow_pickle=False) as mz:
            pred_t = np.asarray(mz['target_mask'], dtype=bool)
            pred_o = np.asarray(mz['obstacle_mask'], dtype=bool)

        env_grid = load_esdf_grid_npz(hist_dir / cs['env_mapping_curobo_v2']['grid_file'])
        vd = valid_depth & np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 2.2)

        def _audit(mask_bool: np.ndarray) -> dict[str, Any]:
            pts_o = backproject(depth_m, K, mask_bool & vd)
            n_ref = int(len(pts_o))
            if n_ref == 0:
                return {'n_ref_valid_depth_pts': 0}
            pts_w = transform_points(pts_o, T_wo)
            det = env_grid.query_points_detailed(pts_w)
            d_vals = det['distances_m']
            in_grid = det['in_bounds'] & np.isfinite(d_vals)
            obs = det['observed']
            n_in = int(in_grid.sum())
            n_oob = int(n_ref - n_in)
            n_obs = int(obs.sum())
            n_unk_in = int((in_grid & (~obs)).sum())
            abs_near = in_grid & (np.abs(d_vals) <= 0.020)
            one_sided_near = in_grid & (d_vals <= 0.020)
            neg_inside = in_grid & (d_vals < 0.0)
            abs_near_obs = abs_near & obs
            dv = d_vals[in_grid]
            return {
                'n_ref_valid_depth_pts': n_ref,
                'n_in_grid_interpolable_pts': n_in,
                'n_out_of_bounds_pts': n_oob,
                'n_observed_pts': n_obs,
                'n_unknown_in_grid_pts': n_unk_in,
                'n_abs_le_20mm_pts': int(abs_near.sum()),
                'n_one_sided_le_20mm_pts': int(one_sided_near.sum()),
                'n_negative_esdf_pts': int(neg_inside.sum()),
                'n_abs_le_20mm_and_observed_pts': int(abs_near_obs.sum()),
                'ratios': {
                    'in_grid_over_all_ref': round(float(n_in) / n_ref, 5),
                    'observed_over_in_grid': round(float(n_obs) / n_in, 5) if n_in else None,
                    'observed_over_all_ref': round(float(n_obs) / n_ref, 5),
                    'abs_le_20mm_over_in_grid': round(float(abs_near.sum()) / n_in, 5) if n_in else None,
                    'abs_le_20mm_over_all_ref': round(float(abs_near.sum()) / n_ref, 5),
                    'abs_le_20mm_and_observed_over_in_grid': round(float(abs_near_obs.sum()) / n_in, 5) if n_in else None,
                    'abs_le_20mm_and_observed_over_all_ref': round(float(abs_near_obs.sum()) / n_ref, 5),
                },
                'median_esdf_mm': round(float(np.median(dv)) * 1000.0, 3) if n_in else None,
                'p90_abs_esdf_mm': round(float(np.percentile(np.abs(dv), 90)) * 1000.0, 3) if n_in else None,
            }

        ref_t_vd = ref_t & vd
        ref_o_vd = ref_o & vd
        pred_t_excluded = (pred_t & vd) if cs['env_mapping_curobo_v2']['target_excluded_from_env'] else np.zeros_like(vd)
        missed_ref_t_mask = ref_t_vd & (~pred_t_excluded)
        # 单独审计“落在预测遮罩外的残留参考目标像素”在环境 ESDF 中的分布（不宣称已完全移除）
        residual_missed_audit = _audit(missed_ref_t_mask) if cs['env_mapping_curobo_v2']['target_excluded_from_env'] else None

        results.append({
            'role': cs['role'],
            'frame_id': fid,
            'backend_mode': bmode,
            'target_excluded_from_env': bool(cs['env_mapping_curobo_v2']['target_excluded_from_env']),
            'grid_file_readonly': str(cs['env_mapping_curobo_v2']['grid_file']),
            'grid_hash_verified': env_grid.map_version_hash(),
            'grid_unknown_voxels': int((~env_grid.observed_mask).sum()),
            'grid_unknown_ratio': env_grid.summary_stats()['unknown_ratio'],
            'mask_coverage_audit': {
                'ref_target_valid_px': int(ref_t_vd.sum()),
                'ref_neighbor_valid_px': int(ref_o_vd.sum()),
                'pred_excluded_valid_px': int(pred_t_excluded.sum()),
                'pred_missed_ref_target_valid_px': int(missed_ref_t_mask.sum()),
                'pred_covered_ref_neighbor_valid_px': int((pred_t_excluded & ref_o_vd).sum()),
                'pred_outside_ref_target_valid_px': int((pred_t_excluded & (~ref_t_vd)).sum()),
                'pred_obstacle_mask_valid_px': int((pred_o & vd).sum()),
            },
            'ref_target_region_esdf_recomputed': _audit(ref_t),
            'ref_neighbor_region_esdf_recomputed': _audit(ref_o),
            'missed_ref_target_outside_pred_esdf_audit': residual_missed_audit,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15D CPU interface verification & 15C denominator audit.')
    parser.add_argument('--hist-dir', type=str, default=str(DEFAULT_HIST_DIR), help='Read-only historical 20261223_141637_rgbd_mapping dir.')
    parser.add_argument('--out-dir', type=str, required=True, help='Fresh timestamped root output directory.')
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    hist_dir = Path(args.hist_dir).resolve()
    out_15d = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15d',
        sentinel_files=('15d_audit_and_fix_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_15d.mkdir(parents=True, exist_ok=True)

    probes = _run_15d_counterexample_probes()
    recomp_15c = _recompute_original_15c_four_cases(hist_dir)

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'hist_dir_readonly': str(hist_dir),
        'counterexample_probes': probes,
        'recomputed_original_15c_four_cases': recomp_15c,
    }
    out_path = out_15d / '15d_audit_and_fix_report.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15D] Saved report to {out_path}')
    for r in recomp_15c:
        rt = r['ref_target_region_esdf_recomputed']
        rn = r['ref_neighbor_region_esdf_recomputed']
        mc = r['mask_coverage_audit']
        print(
            f'[15D-15C] {r["role"]:30s} | excl={r["target_excluded_from_env"]} '
            f'| missed_t={mc["pred_missed_ref_target_valid_px"]}/{mc["ref_target_valid_px"]} '
            f'| cov_nb={mc["pred_covered_ref_neighbor_valid_px"]} '
            f'| tgt(in/obs/abs20/abs20&obs)={rt.get("n_in_grid_interpolable_pts")}/{rt.get("n_observed_pts")}/{rt.get("n_abs_le_20mm_pts")}/{rt.get("n_abs_le_20mm_and_observed_pts")} '
            f'| nb(ref/in/obs/abs20/abs20&obs)={rn.get("n_ref_valid_depth_pts")}/{rn.get("n_in_grid_interpolable_pts")}/{rn.get("n_observed_pts")}/{rn.get("n_abs_le_20mm_pts")}/{rn.get("n_abs_le_20mm_and_observed_pts")}'
        )


if __name__ == '__main__':
    main()
