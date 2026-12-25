"""16C 隔离 GPU 环境过滤地图与负例环境图构建子脚本（优先 B2 nvblox_torch，B1 cuRobo V2 作静态对照）。

设计要点：
1. 严格经由 15H + 16A 联合校验（`filter_robot_body_depth` + `validate_and_bind_frame_perception`）决定每帧的
   目标排除掩膜与机器人本体确认排除掩膜；
2. 过滤后地图使用全新 `name`（含 `_robot_filtered` 后缀）与 `map_version_hash()`，并在 `metadata` 中
   真实记录 `robot_body_mask_applied`、`robot_excluded_pixels_total` 与每帧 16A 过滤指纹，
   绝不把预存未过滤旧图标为已过滤；
3. 对识别失败的负例（C01 漏检、C10 不支持类别），严格执行零目标排除，但继续积分可信环境深度以保留全部障碍；
4. 独立运行于对应隔离 conda 环境：
   - B2 (`env_nvblox`): `LD_LIBRARY_PATH=/home/xiangchen/miniconda3/envs/env_nvblox/lib PYTHONNOUSERSITE=1 .../env_nvblox/bin/python`
   - B1 (`env_curobo`): `PYTHONPATH=.:third_party/curobo .../env_curobo/bin/python`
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
if CUROBO_ROOT.is_dir() and str(CUROBO_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_ROOT))

from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.perception.mappers.esdf_grid import save_esdf_grid_npz
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import validate_and_bind_frame_perception

COMMON_GRID_CENTER_W: tuple[float, float, float] = (1.05, 0.0, 0.72)
COMMON_EXTENT_XYZ_M: tuple[float, float, float] = (0.80, 0.80, 0.60)
COMMON_VOXEL_SIZE_M: float = 0.010

HIST_15A_DIR = ROOT / 'generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping/15a'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'


def _load_15a_aux_lookup(in_15a: Path) -> dict[tuple[str, str], dict[str, Any]]:
    full_p = in_15a / '15a_full_results.json'
    if not full_p.is_file():
        return {}
    doc = json.loads(full_p.read_text(encoding='utf-8'))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for model_key, mod_obj in doc.items():
        if not isinstance(mod_obj, dict):
            continue
        for mm in ('strict', 'broad'):
            for rec in mod_obj.get(f'per_frame_{mm}', []):
                out[(str(rec['frame_id']), f'{model_key}_{mm}')] = rec
    return out


def _build_map_specs(in_15a: Path) -> list[dict[str, Any]]:
    """固定开发集 16C 需重建的过滤地图与负例环境图清单（只读历史原始帧与 15A 预测）。"""
    lut = _load_15a_aux_lookup(in_15a)
    specs: list[dict[str, Any]] = []

    # 1) C06 SV_front_mid 单视：可溯源 reset 全开（0.088 m），同步误差 0.27 mm，排除确认右指尖 183 px + 预测目标
    fid_c06 = 'obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid'
    specs.append({
        'map_id': 'C06_front_mid_1view_robot_filtered',
        'scene_id': 'C06_mug_1view_front_mid_yoloe_broad',
        'target_class': 'mug',
        'expected_match_mode': 'broad',
        'floor_z_m': 0.50,
        'gripper_state': GripperCaptureState(
            source='inferred_script_reset',
            opening_m=PARALLEL_FINGER_MAX_GAP_M,
            provenance='capture_and_verify_batch1_isaac.py + gripper.yaml: parallel.initial_opening=1.0 (0.088 m) after reset, no gripper command before view capture',
        ),
        'robot_filter_config': RobotBodyFilterConfig(
            allow_inferred_opening_exclusion=True,
            allow_wrist_rigid_fallback_on_base_drift=False,
        ),
        'frames': [{
            'frame': load_replay_frame_readonly(
                OBS_REPLAY_DIR / 'C06_shelf_mug_handle_side/view_0_SV_front_mid.npz',
                view_name='SV_front_mid',
                frame_id=fid_c06,
            ),
            'prediction': load_prediction_npz_readonly(
                in_15a / 'pred_masks/a1_yoloe_broad' / f'{fid_c06}.npz',
                aux_record=lut.get((fid_c06, 'a1_yoloe_broad')),
            ),
        }],
    })

    # 2) occ_bottle 单视：默认严格同步策略（检出 19.4 mm / 2.37 deg 漂移，不删指尖仅标歧义）与
    #    腕部固连对照版（仅用于对照确认移除 183 px 指尖对瓶子图是否有差异）
    fid_ob = 'm2b1_obs_cache_17__occ_bottle_V_side_oblique'
    ob_frame = load_replay_frame_readonly(
        M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz',
        view_name='occ_bottle_V_side_oblique',
        frame_id=fid_ob,
    )
    ob_pred = load_prediction_npz_readonly(
        in_15a / 'pred_masks/a1_yoloe_broad' / f'{fid_ob}.npz',
        aux_record=lut.get((fid_ob, 'a1_yoloe_broad')),
    )
    specs.append({
        'map_id': 'occ_bottle_1view_robot_filter_wrist_rigid_diag',
        'scene_id': 'occ_bottle_1view_yoloe_broad',
        'target_class': 'bottle',
        'expected_match_mode': 'broad',
        'floor_z_m': 0.50,
        'gripper_state': GripperCaptureState(
            source='inferred_script_reset',
            opening_m=PARALLEL_FINGER_MAX_GAP_M,
            provenance='run_exp03b1.py + gripper.yaml: reset HOLD(open=0.088 m); base_pose in NPZ is nominal (19.4mm/2.37deg drift), wrist-rigid diag fallback enabled only for comparison',
        ),
        'robot_filter_config': RobotBodyFilterConfig(
            allow_inferred_opening_exclusion=True,
            allow_wrist_rigid_fallback_on_base_drift=True,
        ),
        'frames': [{'frame': ob_frame, 'prediction': ob_pred}],
    })

    # 3) C01 漏检负例（YOLOE broad 漏检 -> 0 目标排除，保留全部环境障碍并应用本体过滤）
    fid_c01 = 'obs_replay_v1__C01_table_simple_box__SV_front_mid'
    specs.append({
        'map_id': 'C01_neg_not_detected_env_map',
        'scene_id': 'C01_box_1view_yoloe_broad_neg',
        'target_class': 'box',
        'expected_match_mode': 'broad',
        'floor_z_m': 0.50,
        'gripper_state': GripperCaptureState(
            source='inferred_script_reset',
            opening_m=PARALLEL_FINGER_MAX_GAP_M,
            provenance='capture_and_verify_batch1_isaac.py + gripper.yaml reset open (0.088 m)',
        ),
        'robot_filter_config': RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        'frames': [{
            'frame': load_replay_frame_readonly(
                OBS_REPLAY_DIR / 'C01_table_simple_box/view_0_SV_front_mid.npz',
                view_name='SV_front_mid',
                frame_id=fid_c01,
            ),
            'prediction': load_prediction_npz_readonly(
                in_15a / 'pred_masks/a1_yoloe_broad' / f'{fid_c01}.npz',
                aux_record=lut.get((fid_c01, 'a1_yoloe_broad')),
            ),
        }],
    })

    # 4) C10 不支持类别负例（YOLO26 strict 不支持 box -> 0 目标排除，保留全部环境障碍与邻物）
    fid_c10 = 'obs_replay_v1__C10_shelf_pudding_corridor_neighbor__SV_front_mid'
    specs.append({
        'map_id': 'C10_neg_unsupported_env_map',
        'scene_id': 'C10_box_1view_yolo26_strict_neg',
        'target_class': 'box',
        'expected_match_mode': 'strict',
        'floor_z_m': 0.50,
        'gripper_state': GripperCaptureState(
            source='inferred_script_reset',
            opening_m=PARALLEL_FINGER_MAX_GAP_M,
            provenance='capture_and_verify_batch1_isaac.py + gripper.yaml reset open (0.088 m)',
        ),
        'robot_filter_config': RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        'frames': [{
            'frame': load_replay_frame_readonly(
                OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor/view_0_SV_front_mid.npz',
                view_name='SV_front_mid',
                frame_id=fid_c10,
            ),
            'prediction': load_prediction_npz_readonly(
                in_15a / 'pred_masks/a2_yolo26_strict' / f'{fid_c10}.npz',
                aux_record=lut.get((fid_c10, 'a2_yolo26_strict')),
            ),
        }],
    })
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description='Build 16C robot-filtered and negative-case ESDF maps.')
    parser.add_argument('--backend', choices=('b2_nvblox', 'b1_curobo'), required=True)
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--in-15a-dir', type=str, default=str(HIST_15A_DIR))
    args = parser.parse_args()

    import torch

    out_root = Path(args.out_dir).resolve()
    maps_dir = out_root / '16c' / 'maps' / args.backend
    maps_dir.mkdir(parents=True, exist_ok=True)
    in_15a = Path(args.in_15a_dir).resolve()

    if args.backend == 'b2_nvblox':
        from mobile_manipulator.perception.mappers import NvbloxTorchVolumetricMapper as MapperCls
    else:
        from mobile_manipulator.perception.mappers import CuRoboV2VolumetricMapper as MapperCls

    specs = _build_map_specs(in_15a)
    report: dict[str, Any] = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': args.backend,
        'grid_center_w': list(COMMON_GRID_CENTER_W),
        'extent_meters_xyz': list(COMMON_EXTENT_XYZ_M),
        'voxel_size_m': COMMON_VOXEL_SIZE_M,
        'maps': {},
    }

    for sp in specs:
        mid = sp['map_id']
        hw = sp['frames'][0]['frame']['depth_m'].shape
        if args.backend == 'b2_nvblox':
            mapper = MapperCls(
                grid_center_w=COMMON_GRID_CENTER_W,
                extent_meters_xyz=COMMON_EXTENT_XYZ_M,
                voxel_size_m=COMMON_VOXEL_SIZE_M,
                esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
                truncation_distance_vox=3.0,
                depth_min_m=0.05,
                depth_max_m=2.50,
                data_source=f'16c::{mid}::robot_filtered_unified_bound',
            )
        else:
            mapper = MapperCls(
                grid_center_w=COMMON_GRID_CENTER_W,
                extent_meters_xyz=COMMON_EXTENT_XYZ_M,
                tsdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
                esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
                truncation_distance_m=0.030,
                image_hw=hw,
                depth_min_m=0.05,
                depth_max_m=2.50,
                frustum_decay_factor=1.0,
                decay_factor=1.0,
                data_source=f'16c::{mid}::robot_filtered_unified_bound',
            )

        per_view = []
        for fi in sp['frames']:
            fr = fi['frame']
            pred = fi['prediction']
            rf = filter_robot_body_depth(
                depth_m=fr['depth_m'],
                valid_depth=fr['valid_depth'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                base_pose_w=fr['base_pose_w'],
                q_arm_rad=fr['q_view_actual'],
                gripper_state=sp['gripper_state'],
                pred_target_mask=pred['pred_target_mask'],
                config=sp['robot_filter_config'],
            )
            vr = validate_and_bind_frame_perception(
                expected_frame_id=fr['frame_id'],
                expected_target_class=sp['target_class'],
                expected_match_mode=sp['expected_match_mode'],
                depth_m=fr['depth_m'],
                valid_depth=fr['valid_depth'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                pred_target_mask=pred['pred_target_mask'],
                pred_meta=pred['pred_meta'],
                aux_record=pred['aux_record'],
                pred_file_path=pred['file_path'] if pred['exists'] else None,
                depth_min_m=0.05,
                depth_max_m=2.20,
                floor_z_m=sp['floor_z_m'],
                robot_filter_result=rf,
            )
            integ = mapper.integrate_frame(
                depth_m=fr['depth_m'],
                K=fr['K'],
                T_world_optical=fr['T_world_optical'],
                valid_depth=fr['valid_depth'],
                exclude_mask=vr['exclude_mask'] if vr['allow_target_exclusion_from_env'] else None,
                robot_exclude_mask=vr['robot_exclude_mask'],
                robot_filter_meta={
                    'schema': rf['summary']['schema'],
                    'gripper_source': rf['summary']['gripper_capture_state']['source'],
                    'pose_sync_ok': rf['summary']['pose_sync']['pose_sync_ok'],
                    'sync_fallback_mode': rf['summary']['sync_fallback_mode'],
                    'n_confirmed_robot_pixels': rf['summary']['n_confirmed_robot_pixels'],
                    'n_ambiguous_robot_pixels': rf['summary']['n_ambiguous_robot_pixels'],
                    'robot_confirmed_mask_sha256': rf['summary']['fingerprints']['robot_confirmed_mask_sha256'],
                    'binding_sha256': vr['fingerprints']['binding_sha256'],
                },
                rgb=fr['rgb'],
                view_name=fr['view_name'],
                robot_mask_applied=True,
            )
            integ['allow_target_exclusion_from_env'] = bool(vr['allow_target_exclusion_from_env'])
            integ['gate_reason'] = vr['gate']['gate_reason']
            integ['binding_sha256'] = vr['fingerprints']['binding_sha256']
            per_view.append(integ)

        grid, diag = mapper.compute_esdf_grid(name=f'{args.backend}_16c_{mid}')
        grid.metadata['exp16c_map_id'] = mid
        grid.metadata['scene_id'] = sp['scene_id']
        gpath = save_esdf_grid_npz(grid, maps_dir / f'{mid}.npz')
        report['maps'][mid] = {
            'grid_file': str(gpath.relative_to(out_root)),
            'scene_id': sp['scene_id'],
            'map_version_hash': grid.map_version_hash(),
            'robot_body_mask_applied': bool(grid.metadata.get('robot_body_mask_applied', False)),
            'robot_excluded_pixels_total': int(grid.metadata.get('robot_excluded_pixels_total', 0)),
            'per_view_integrate': per_view,
            'diag': diag,
        }
        print(
            f'[16C-Map {args.backend}] {mid:46s} | obs={grid.summary_stats()["observed_voxels"]:6d} '
            f'| robot_excl={grid.metadata.get("robot_excluded_pixels_total", 0):4d} '
            f'| target_excl={per_view[0]["allow_target_exclusion_from_env"]} '
            f'| hash={grid.map_version_hash()}'
        )
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    rep_path = maps_dir / f'{args.backend}_maps_report.json'
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[16C-Map {args.backend}] Saved report to {rep_path}')


if __name__ == '__main__':
    main()
