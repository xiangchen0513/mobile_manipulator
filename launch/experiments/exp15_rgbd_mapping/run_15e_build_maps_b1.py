"""exp15_rgbd_mapping / 15E-3a：冻结统一候选清单 + 使用 B1 (cuRobo V2 Mapper) 统一 10 mm 配置构建 15E 场景 ESDF。

运行环境：`env_curobo`（项目内 third_party/curobo）。
参数统一（与 B2 nvblox_torch 严格一致）：
- `tsdf_voxel_size_m = 0.010`, `esdf_voxel_size_m = 0.010`, `truncation_distance_m = 0.030`
- `grid_center_w = (1.05, 0.0, 0.72)`, `extent_meters_xyz = (0.80, 0.80, 0.60)`
- `depth_range_m = [0.05, 2.50]`
构建 4 份地图：
1. `C06_env_pred_excluded`（2 视角，仅排除 YOLOE broad 预测目标掩膜）
2. `occ_bottle_env_pred_excluded`（1 视角，仅排除 YOLOE broad 预测瓶掩膜，未识别邻罐保留）
3. `occ_bottle_env_neighbor_removed_diag_only`（隔离诊断分支：额外排除参考邻物掩膜，仅用于 15E.4 配对对照，绝不送主规划/候选）
4. `C10_env_no_target_excluded`（负例：感知闸门拒绝，零目标排除，保留全部深度与邻物）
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
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import (
    COMMON_EXTENT_XYZ_M,
    COMMON_GRID_CENTER_W,
    COMMON_VOXEL_SIZE_M,
    assert_safe_output_dir,
)
from mobile_manipulator.perception.mappers import CuRoboV2VolumetricMapper, save_esdf_grid_npz
from run_15e_prepare_and_candidates import (
    DEFAULT_HIST_15A_DIR,
    M2B1_CACHE_DIR,
    OBS_REPLAY_DIR,
    _load_15a_lookup,
    evaluate_scene_views_unified,
)


def load_15e_map_frame_specs(
    in_15a_dir: Path,
    *,
    bound_decisions_path: str | Path | None = None,
    raise_on_binding_mismatch: bool = True,
    include_c06_front_mid_single_view: bool = False,
) -> list[dict[str, Any]]:
    """构造 B1 与 B2 严格共享的地图输入清单（与候选准备共用同一套逐帧校验与输入绑定，零 assert）。"""
    in_15a = Path(in_15a_dir).resolve()
    lut_15a = _load_15a_lookup(in_15a)
    bound_scenes: dict[str, Any] = {}
    if bound_decisions_path is not None:
        bp = Path(bound_decisions_path).resolve()
        if not bp.is_file():
            raise ValueError(f'Bound perception decisions file not found: {bp}')
        bound_doc = json.loads(bp.read_text(encoding='utf-8'))
        bound_scenes = dict(bound_doc.get('scenes', {}))

    def _build_map_entry(
        *,
        map_id: str,
        scene_spec: dict[str, Any],
        mask_provenance: str,
        diagnostic_ref_neighbor_mask_by_fid: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        sid = str(scene_spec['scene_id'])
        bound_frames = None
        if sid in bound_scenes and isinstance(bound_scenes[sid], dict):
            bound_frames = bound_scenes[sid].get('frames')
        ev = evaluate_scene_views_unified(
            scene_spec,
            in_15a,
            lut_15a=lut_15a,
            bound_decisions_by_frame=bound_frames,
            raise_on_binding_mismatch=raise_on_binding_mismatch,
        )
        frames_out: list[dict[str, Any]] = []
        for ent in ev['frame_entries']:
            vw = ent['view']
            vr = ent['validation']
            fid = str(vw['frame_id'])
            excl = vr['exclude_mask'].copy() if (vr['allow_target_exclusion_from_env'] and vr['exclude_mask'] is not None) else None
            diag_nb_applied = False
            if diagnostic_ref_neighbor_mask_by_fid is not None and fid in diagnostic_ref_neighbor_mask_by_fid:
                ref_nb = np.asarray(diagnostic_ref_neighbor_mask_by_fid[fid], dtype=bool)
                if vr['raw_frame_trusted'] and ref_nb.shape == vw['depth_m'].shape:
                    excl = (excl | ref_nb) if excl is not None else ref_nb.copy()
                    diag_nb_applied = True
            frames_out.append({
                'frame_id': fid,
                'view_name': str(vw['view_name']),
                'depth_m': vw['depth_m'],
                'valid_depth': vw['valid_depth'],
                'K': vw['K'],
                'T_world_optical': vw['T_world_optical'],
                'rgb': vw['rgb'],
                'exclude_mask': excl,
                'raw_frame_trusted': bool(vr['raw_frame_trusted']),
                'allow_env_depth_integration': bool(vr['allow_env_depth_integration']),
                'allow_target_exclusion_from_env': bool(vr['allow_target_exclusion_from_env']),
                'accepted_target_3d_points': int(len(vr['target_points_w'])),
                'diagnostic_ref_neighbor_applied': bool(diag_nb_applied),
                'gate': vr['gate'],
                'bound_record': vr['bound_record'],
                'binding_verified': ent['binding_verified'],
                'binding_mismatches': ent['binding_mismatches'],
            })
        return {
            'map_id': str(map_id),
            'scene_id': sid,
            'diagnostic_only_ref_neighbor_excluded': bool(diagnostic_ref_neighbor_mask_by_fid is not None),
            'mask_provenance': str(mask_provenance),
            'multiview_identity_check': ev['multiview_identity_check'],
            'multiview_conflict_stopped': bool(ev['multiview_conflict_stopped']),
            'any_confirmed_view': bool(ev['any_confirmed_view']),
            'frames': frames_out,
        }

    specs: list[dict[str, Any]] = []

    # 1) C06 双视（复用统一逐帧校验；仅当通过校验时排除预测目标掩膜，否则零排除但保留可信环境深度）
    specs.append(_build_map_entry(
        map_id='C06_env_pred_excluded',
        scene_spec={
            'scene_id': 'C06_mug_2view_yoloe_broad',
            'dataset': 'obs_replay_v1',
            'case_id': 'C06_shelf_mug_handle_side',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        mask_provenance='15a_a1_yoloe_broad_pred_target_only_unified_gate',
    ))

    # 2) occ_bottle 主图（仅排除通过统一校验的预测瓶掩膜，未识别邻罐保留）
    ob_spec = {
        'scene_id': 'occ_bottle_1view_yoloe_broad',
        'dataset': 'm2b1_obs_cache_17',
        'view_name': 'occ_bottle_V_side_oblique',
        'backend_mode': 'a1_yoloe_broad',
        'expected_match_mode': 'broad',
    }
    specs.append(_build_map_entry(
        map_id='occ_bottle_env_pred_excluded',
        scene_spec=ob_spec,
        mask_provenance='15a_a1_yoloe_broad_pred_target_only_unified_gate',
    ))

    # 3) occ_bottle 隔离诊断对照图（仅 15E.4 邻物消融：额外排除参考邻物掩膜，独立分支保存）
    fid_ob = 'm2b1_obs_cache_17__occ_bottle_V_side_oblique'
    with np.load(M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz', allow_pickle=False) as z:
        ref_obs_ob = np.asarray(z['obstacle_mask'], dtype=bool)
    specs.append(_build_map_entry(
        map_id='occ_bottle_env_neighbor_removed_diag_only',
        scene_spec=ob_spec,
        mask_provenance='15a_a1_yoloe_broad_pred_target_OR_m2b1_ref_obstacle_mask_DIAGNOSTIC_ONLY',
        diagnostic_ref_neighbor_mask_by_fid={fid_ob: ref_obs_ob},
    ))

    # 4) C10 负例图（经同一逐帧闸门拒绝，零目标排除，保留全部有效深度与邻物）
    specs.append(_build_map_entry(
        map_id='C10_env_no_target_excluded',
        scene_spec={
            'scene_id': 'C10_box_2view_yolo26_strict_neg',
            'dataset': 'obs_replay_v1',
            'case_id': 'C10_shelf_pudding_corridor_neighbor',
            'backend_mode': 'a2_yolo26_strict',
            'expected_match_mode': 'strict',
        },
        mask_provenance='none_excluded_unified_perception_gate_blocked',
    ))

    if include_c06_front_mid_single_view:
        specs.append(_build_map_entry(
            map_id='C06_front_mid_1view_env_pred_excluded',
            scene_spec={
                'scene_id': 'C06_mug_1view_front_mid_yoloe_broad',
                'dataset': 'obs_replay_v1',
                'case_id': 'C06_shelf_mug_handle_side',
                'view_names_filter': ('SV_front_mid',),
                'backend_mode': 'a1_yoloe_broad',
                'expected_match_mode': 'broad',
            },
            mask_provenance='15a_a1_yoloe_broad_c06_sv_front_mid_single_view_unified_gate',
        ))
    return specs


def _freeze_unified_candidates(out_15e: Path) -> Path:
    """将 offcenter_analytical 与 edgegrasp_std 的前筛结果冻结至单一只读清单，再交给 B1 与 B2 规划。"""
    cands_dir = out_15e / 'candidates'
    inputs_dir = out_15e / 'inputs'
    frozen: dict[str, Any] = {
        'frozen_at': datetime.now().isoformat(timespec='seconds'),
        'oracle_mask_used': False,
        'reused_historical_candidates': False,
        'max_candidates_per_branch': 4,
        'flip_policy': 'first_legal_flip_from_prefilter',
        'scenes': {},
    }
    for meta_path in sorted(inputs_dir.glob('*_pred_input.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        sid = str(meta['scene_id'])
        methods_out: dict[str, Any] = {}
        for mname in ('offcenter_analytical', 'edgegrasp_std'):
            cp = cands_dir / f'{sid}__{mname}.json'
            if cp.is_file():
                methods_out[mname] = json.loads(cp.read_text(encoding='utf-8'))
            else:
                methods_out[mname] = {'funnel': {'status': 'missing_candidate_file', 'n_frozen_selected': 0}, 'frozen_candidates': []}
        frozen['scenes'][sid] = {
            'input_meta': meta,
            'methods': methods_out,
        }
    out_path = out_15e / 'frozen_candidates.json'
    out_path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15E-3a freeze candidates + build B1 10mm ESDF maps.')
    parser.add_argument('--in-15a-dir', type=str, default=str(DEFAULT_HIST_15A_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--bound-decisions-json', type=str, default=None)
    parser.add_argument('--allow-overwrite', action='store_true')
    parser.add_argument('--freeze-only', action='store_true', help='Only refresh frozen_candidates.json without rebuilding maps.')
    args = parser.parse_args()

    out_15e = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15e',
        sentinel_files=('maps/b1_maps_report.json',) if not args.freeze_only else (),
        allow_overwrite=bool(args.allow_overwrite),
    )
    if args.freeze_only:
        frozen_path = _freeze_unified_candidates(out_15e)
        print(f'[15E-Freeze] Refreshed unified candidate list at {frozen_path}')
        return

    import torch

    in_15a = Path(args.in_15a_dir).resolve()
    maps_b1 = out_15e / 'maps' / 'b1_curobo'
    maps_b1.mkdir(parents=True, exist_ok=True)

    frozen_path = _freeze_unified_candidates(out_15e)
    print(f'[15E-B1] Frozen unified candidate list to {frozen_path}')

    bound_p = Path(args.bound_decisions_json) if args.bound_decisions_json else (
        out_15e / 'bound_perception_decisions.json' if (out_15e / 'bound_perception_decisions.json').is_file() else None
    )
    specs = load_15e_map_frame_specs(in_15a, bound_decisions_path=bound_p)
    report: dict[str, Any] = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'backend': 'curobo_v2_mapper',
        'tsdf_voxel_size_m': COMMON_VOXEL_SIZE_M,
        'esdf_voxel_size_m': COMMON_VOXEL_SIZE_M,
        'truncation_distance_m': 0.030,
        'grid_center_w': list(COMMON_GRID_CENTER_W),
        'extent_meters_xyz': list(COMMON_EXTENT_XYZ_M),
        'depth_range_m': [0.05, 2.50],
        'maps': {},
    }

    for sp in specs:
        mid = sp['map_id']
        hw = sp['frames'][0]['depth_m'].shape
        mapper = CuRoboV2VolumetricMapper(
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
        grid, diag = mapper.compute_esdf_grid(name=f'b1_15e_{mid}')
        grid.metadata['diagnostic_only_ref_neighbor_excluded'] = bool(sp['diagnostic_only_ref_neighbor_excluded'])
        grid.metadata['mask_provenance'] = sp['mask_provenance']
        gpath = save_esdf_grid_npz(grid, maps_b1 / f'{mid}.npz')
        report['maps'][mid] = {
            'grid_file': str(gpath.relative_to(out_15e)),
            'scene_id': sp['scene_id'],
            'diagnostic_only_ref_neighbor_excluded': bool(sp['diagnostic_only_ref_neighbor_excluded']),
            'mask_provenance': sp['mask_provenance'],
            'per_view_integrate': per_view,
            'mapper_diag': diag,
        }
        print(
            f'[15E-B1] {mid:44s} | obs={grid.summary_stats()["observed_voxels"]:6d} '
            f'| bk={grid.summary_stats().get("backend_known_voxels")} '
            f'| cam_obs={grid.summary_stats().get("camera_observed_voxels")} '
            f'| esdf_ms={diag["esdf_compute_ms"]} | hash={grid.map_version_hash()}'
        )
        del mapper
        gc.collect()
        torch.cuda.empty_cache()

    out_json = out_15e / 'maps' / 'b1_maps_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15E-B1] Saved B1 map report to {out_json}')


if __name__ == '__main__':
    main()
