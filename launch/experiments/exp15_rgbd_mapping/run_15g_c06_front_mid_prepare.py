"""exp15_rgbd_mapping / 15G-3a：C06 `SV_front_mid` 单视合法起点纯预测观测准备、15H 绑定与解析候选生成（纯 CPU）。

严格遵守任务书 15G 第 3 条约束：
1. 仅使用 `C06_shelf_mug_handle_side/view_0_SV_front_mid.npz` 单帧 RGB-D、15A `a1_yoloe_broad` 预测掩膜与该帧实际姿态；
2. 严禁混入任何 `SV_left_oblique` 图像/点云/深度，严禁使用旧双视候选或参考掩膜；
3. 复用 15H 统一校验与绑定 (`evaluate_scene_views_unified`)，输出跨进程绑定文件供 B1/B2 建图回验；
4. 核验 `SV_front_mid` 的 `q_view_actual` 处于舒适软限位与 URDF 硬限位内；
5. 运行 `offcenter_analytical` + 统一前筛，并导出单视预测点云包供 `env_edgegrasp` 全新推理 `edgegrasp_std`。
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
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import build_online_held_proxy_from_points
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from run_15e_prepare_and_candidates import (
    DEFAULT_HIST_15A_DIR,
    _load_15a_lookup,
    check_q_comfort_limits,
    evaluate_scene_views_unified,
    prefilter_and_serialize_proposals,
)

C06_SINGLE_VIEW_SPEC: dict[str, Any] = {
    'scene_id': 'C06_mug_1view_front_mid_yoloe_broad',
    'role': '15g_legal_start_single_view_verification',
    'dataset': 'obs_replay_v1',
    'case_id': 'C06_shelf_mug_handle_side',
    'view_names_filter': ('SV_front_mid',),
    'backend_mode': 'a1_yoloe_broad',
    'expected_match_mode': 'broad',
}


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15G-3a C06 SV_front_mid single-view prepare & offcenter.')
    parser.add_argument('--in-15a-dir', type=str, default=str(DEFAULT_HIST_15A_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    in_15a = Path(args.in_15a_dir).resolve()
    out_15g_c06 = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15g/c06_front_mid_1view',
        sentinel_files=('15g_c06_prepare_summary.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    inputs_dir = out_15g_c06 / 'inputs'
    cands_dir = out_15g_c06 / 'candidates'
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cands_dir.mkdir(parents=True, exist_ok=True)

    lut_15a = _load_15a_lookup(in_15a)
    ev = evaluate_scene_views_unified(C06_SINGLE_VIEW_SPEC, in_15a, lut_15a=lut_15a)
    meta = ev['meta']
    frame_entries = ev['frame_entries']
    if len(frame_entries) != 1 or frame_entries[0]['view']['view_name'] != 'SV_front_mid':
        raise RuntimeError(f'Expected single SV_front_mid view only, got {[e["view"]["view_name"] for e in frame_entries]}')

    ent = frame_entries[0]
    vw = ent['view']
    vr = ent['validation']
    fid = vw['frame_id']
    pmeta = ent['pred_meta']
    start_base = tuple(float(v) for v in vw['base_pose_w'])
    start_lim = check_q_comfort_limits(vw['q_view_actual'])

    bound_doc = {
        'schema': 'exp15h_bound_perception_decisions_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'in_15a_dir_readonly': str(in_15a),
        'scenes': {
            C06_SINGLE_VIEW_SPEC['scene_id']: {
                'scene_id': C06_SINGLE_VIEW_SPEC['scene_id'],
                'backend_mode': C06_SINGLE_VIEW_SPEC['backend_mode'],
                'expected_match_mode': C06_SINGLE_VIEW_SPEC['expected_match_mode'],
                'target_class': meta['target_class'],
                'multiview_identity_check': ev['multiview_identity_check'],
                'any_confirmed_view': bool(ev['any_confirmed_view']),
                'frames': {fid: vr['bound_record']},
            }
        },
    }
    bound_path = out_15g_c06 / 'bound_perception_decisions.json'
    bound_path.write_text(json.dumps(bound_doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    ule = UnifiedLocalEnvironment(
        static_fixture_shapes=meta['static_fixture_shapes'],
        floor_z_m=meta['floor_z_m'],
        shelf_front_edge_x=meta['shelf_front_edge_x'],
        shelf_clearance_m=meta['shelf_clearance_m'],
        retract_mode=meta['retract_mode'],
        target_class=meta['target_class'],
        initial_base_pose_w=start_base,
    )
    h, w = vw['depth_m'].shape
    allow_t = bool(vr['eligible_for_candidate_generation'])
    if vr['allow_env_depth_integration']:
        ule.ingest_view(
            depth_m=vw['depth_m'],
            valid_depth=vw['valid_depth'],
            K=vw['K'],
            T_world_optical=vw['T_world_optical'],
            target_mask=(vr['exclude_mask'] if (allow_t and vr['exclude_mask'] is not None) else np.zeros((h, w), dtype=bool)),
            obstacle_mask=(ent['pred_obstacle_mask'] if ent['pred_obstacle_mask'] is not None else np.zeros((h, w), dtype=bool)),
            base_pose_w=start_base,
            rgb=vw['rgb'],
            q_view_actual=vw['q_view_actual'],
            view_name='SV_front_mid',
            mask_source='real_pred::a1_yoloe_broad',
            target_confidence=float(pmeta.get('target_confidence', 0.0)),
        )

    obs = ule.build_grasp_observation(base_pose_w=start_base, include_est_geometry=True)
    est = obs.est_geometry
    est_dict = None
    proxy_dict = None
    if est is not None and est.valid and est.est_center_w is not None and est.est_size_xyz is not None:
        est_spec = est.to_estimated_spec('pred_target_est_geom')
        est_T = est.world_pose_matrix()
        est_dict = {
            'valid': True,
            'est_shape': str(est.est_shape),
            'est_center_w': [round(float(v), 6) for v in est.est_center_w],
            'est_size_xyz': [round(float(v), 6) for v in est.est_size_xyz],
            'est_yaw_rad': round(float(est.est_yaw_rad), 6),
            'width_uncertainty_m': round(float(est.width_uncertainty_m), 5),
            'valid_points': int(est.valid_points),
            'fit_residual_mm': round(float(est.fit_residual_mm), 3),
            'world_pose_4x4': [[round(float(x), 7) for x in row] for row in est_T],
        }
        proxy_dict = {
            'source': 'pred_target_est_geometry',
            'shape': str(est_spec.shape),
            'size_xyz': [round(float(v), 6) for v in est_spec.size],
            'radius_m': round(float(est_spec.radius), 6) if est_spec.shape == 'cylinder' else None,
            'world_pose_4x4': [[round(float(x), 7) for x in row] for row in est_T],
        }
    else:
        pc_spec, pc_T, pc_meta = build_online_held_proxy_from_points(
            obs.target_points_w, floor_z_m=meta['floor_z_m'], name='pred_target_pc_aabb',
        )
        if pc_spec is not None and pc_T is not None:
            proxy_dict = {
                'source': str(pc_meta['source']),
                'shape': str(pc_spec.shape),
                'size_xyz': [round(float(v), 6) for v in pc_spec.size],
                'radius_m': None,
                'world_pose_4x4': [[round(float(x), 7) for x in row] for row in pc_T],
            }

    sid = C06_SINGLE_VIEW_SPEC['scene_id']
    npz_path = inputs_dir / f'{sid}_pred_input.npz'
    np.savez_compressed(
        npz_path,
        target_points_w=obs.target_points_w.astype(np.float64),
        obstacle_points_w=obs.obstacle_points_w.astype(np.float64),
        T_world_camera_latest=np.asarray(obs.T_world_camera_latest, dtype=np.float64),
        base_pose_w=np.asarray(start_base, dtype=np.float64),
        q_view_actual=np.asarray(vw['q_view_actual'], dtype=np.float64),
    )
    input_meta = {
        'scene_id': sid,
        'role': C06_SINGLE_VIEW_SPEC['role'],
        'dataset': meta['dataset'],
        'case_id': meta['case_id'],
        'target_class': meta['target_class'],
        'backend_mode': 'a1_yoloe_broad',
        'oracle_mask_used': False,
        'left_oblique_mixed': False,
        'view_names_order': ['SV_front_mid'],
        'floor_z_m': meta['floor_z_m'],
        'shelf_front_edge_x': meta['shelf_front_edge_x'],
        'shelf_clearance_m': meta['shelf_clearance_m'],
        'retract_mode': meta['retract_mode'],
        'static_fixture_shapes': meta['static_fixture_shapes'],
        'start_base_pose_w': [round(float(v), 6) for v in start_base],
        'start_q_view_actual_check': start_lim,
        'n_target_points_w': int(len(obs.target_points_w)),
        'n_obstacle_points_w': int(len(obs.obstacle_points_w)),
        'est_geometry': est_dict,
        'predicted_target_proxy': proxy_dict,
        'npz_file': str(npz_path.relative_to(out_15g_c06)),
    }
    (inputs_dir / f'{sid}_pred_input.json').write_text(
        json.dumps(input_meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )

    offcenter_gen = create_grasp_generator('offcenter_analytical')
    raw_props = offcenter_gen.generate(obs)
    off_res = prefilter_and_serialize_proposals(
        raw_props, obs, method_name='offcenter_analytical', max_keep=4,
    )
    (cands_dir / f'{sid}__offcenter_analytical.json').write_text(
        json.dumps(off_res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )

    summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'in_15a_dir_readonly': str(in_15a),
        'bound_decisions_file': str(bound_path.relative_to(out_15g_c06)),
        'oracle_mask_used': False,
        'left_oblique_mixed': False,
        'scene_id': sid,
        'frame_id': fid,
        'source_file': vw['source_file'],
        'pred_mask_file': ent['pred_mask_file'],
        'start_base_pose_w': [round(float(v), 6) for v in start_base],
        'start_q_view_actual_check': start_lim,
        'perception_gate': vr['gate'],
        'fingerprints': vr['fingerprints'],
        'n_target_points_w': int(len(obs.target_points_w)),
        'n_obstacle_points_w': int(len(obs.obstacle_points_w)),
        'est_geometry': est_dict,
        'predicted_target_proxy': proxy_dict,
        'offcenter_analytical': off_res['funnel'],
    }
    out_json = out_15g_c06 / '15g_c06_prepare_summary.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(
        f'[15G-3a] {sid} | pts={len(obs.target_points_w)} | start_comfort={start_lim["within_comfort_limits"]} '
        f'(min_margin={start_lim["min_margin_deg"]}deg) | est_size={est_dict["est_size_xyz"] if est_dict else None} '
        f'| offcenter={off_res["funnel"]["n_raw_proposals"]}->{off_res["funnel"]["n_l1_pass"]}->{off_res["funnel"]["n_prefilter_pass"]} '
        f'({off_res["funnel"]["status"]})'
    )


if __name__ == '__main__':
    main()
