"""exp15_rgbd_mapping / 15H：候选生成与 B1/B2 建图统一逐帧校验、输入绑定及全套负例验证（纯 CPU）。

覆盖任务书 15H 全部要求：
1. 缺失证据调用 `evaluate_perception_candidate_gate(target_found=True, match_status='detected_single', target_3d_points=30)` 必须拒绝；
2. 直接加载只读 Codex fixture（29 像素 C06 首帧 + 错帧号/oracle 瓶子）通过真实地图入口 `load_15e_map_frame_specs` 必须零排除；
3. 隔离临时副本覆盖全部负例与边界：
   - 29 点（拦截）与 30 点边界（通过候选生成，绝不放行物理提交）；
   - 错误帧号、oracle 来源、缺失关键元数据、掩膜形状错误、原帧不可信（坏 K / 坏深度形状）、全坏深度；
   - 双视一帧失败（失败视角禁止删目标深度和贡献目标点，仍保留有效环境深度）；
   - 多视身份无法确认（空间分离不同区域 -> 停止跨实例融合）；
   - 跨进程绑定篡改检出（篡改掩膜/伪造 allow_target_exclusion_from_env 均被 `verify_bound_frame_decision` 拦截）；
4. C01、C10 继续拒绝；合法原始 15A 输入精确复现 C06 双视 37,428 点、occ_bottle 单视 21,372 点，且跨进程绑定回验全通过；
5. 诊断用邻物参考掩膜仅保留于隔离诊断分支 `occ_bottle_env_neighbor_removed_diag_only`。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from mobile_manipulator.perception.segmenters.base import (
    evaluate_perception_candidate_gate,
    validate_and_bind_frame_perception,
    verify_bound_frame_decision,
)
from run_15e_build_maps_b1 import load_15e_map_frame_specs
from run_15e_prepare_and_candidates import (
    DEFAULT_HIST_15A_DIR,
    _load_15a_lookup,
    evaluate_scene_views_unified,
)

CODEX_FIXTURE_DIR = (
    ROOT / 'generated/experiments/exp15_rgbd_mapping/20261224_092720_codex_review_def/fixture'
)


def _copy_minimal_15a(src_15a: Path, dst_15a: Path, *, include_index_json: bool = True) -> None:
    if include_index_json and (src_15a / '15a_full_results.json').is_file():
        dst_15a.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_15a / '15a_full_results.json', dst_15a / '15a_full_results.json')
    for sub in ('a1_yoloe_broad', 'a2_yolo26_strict'):
        sdir = src_15a / 'pred_masks' / sub
        ddir = dst_15a / 'pred_masks' / sub
        ddir.mkdir(parents=True, exist_ok=True)
        for fn in sdir.glob('*.npz'):
            if any(k in fn.name for k in ('C06_', 'occ_bottle_V_side_oblique', 'C01_', 'C10_')):
                shutil.copy2(fn, ddir / fn.name)


def _mutate_npz(
    npz_path: Path,
    *,
    mask_fn=None,
    meta_fn=None,
) -> None:
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    mask = np.asarray(data['target_mask'], dtype=bool).copy()
    meta = json.loads(str(data['meta_json'].item()))
    if mask_fn is not None:
        mask = mask_fn(mask)
    if meta_fn is not None:
        meta = meta_fn(meta)
    data['target_mask'] = mask
    data['meta_json'] = np.array(json.dumps(meta))
    np.savez_compressed(npz_path, **data)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15H unified perception & map input verification.')
    parser.add_argument('--in-15a-dir', type=str, default=str(DEFAULT_HIST_15A_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    in_15a = Path(args.in_15a_dir).resolve()
    out_15h = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15h',
        sentinel_files=('15h_unified_input_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_15h.mkdir(parents=True, exist_ok=True)

    checks: dict[str, Any] = {}
    all_passed = True

    def _record(name: str, ok: bool, detail: dict[str, Any]) -> None:
        nonlocal all_passed
        all_passed = all_passed and bool(ok)
        checks[name] = {'passed': bool(ok), **detail}
        print(f'[15H] {name:42s} | {"PASS" if ok else "FAIL"} | {detail.get("summary", "")}')

    # 1) 缺证据三标量调用必须拒绝
    g_min = evaluate_perception_candidate_gate(
        target_found=True,
        match_status='detected_single',
        target_3d_points=30,
    )
    _record(
        'missing_evidence_three_scalar_blocked',
        (not g_min['allow_target_exclusion_from_env']) and (not g_min['eligible_for_candidate_generation']),
        {
            'summary': f"allow_excl={g_min['allow_target_exclusion_from_env']} failed={len(g_min['failed_checks'])}",
            'gate': g_min,
        },
    )

    # 2) 合法原始 15A 输入：精确复现 C06 双视 37,428 点、occ_bottle 单视 21,372 点；C01/C10 拒绝；绑定生成与跨进程回验
    lut_orig = _load_15a_lookup(in_15a)
    bound_doc: dict[str, Any] = {
        'schema': 'exp15h_bound_perception_decisions_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'in_15a_dir_readonly': str(in_15a),
        'scenes': {},
    }
    valid_scene_specs = [
        {
            'scene_id': 'C06_mug_2view_yoloe_broad',
            'dataset': 'obs_replay_v1',
            'case_id': 'C06_shelf_mug_handle_side',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        {
            'scene_id': 'occ_bottle_1view_yoloe_broad',
            'dataset': 'm2b1_obs_cache_17',
            'view_name': 'occ_bottle_V_side_oblique',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        {
            'scene_id': 'C01_box_2view_yoloe_broad_neg',
            'dataset': 'obs_replay_v1',
            'case_id': 'C01_table_simple_box',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        {
            'scene_id': 'C10_box_2view_yolo26_strict_neg',
            'dataset': 'obs_replay_v1',
            'case_id': 'C10_shelf_pudding_corridor_neighbor',
            'backend_mode': 'a2_yolo26_strict',
            'expected_match_mode': 'strict',
        },
        {
            'scene_id': 'C10_box_2view_yoloe_broad_neg',
            'dataset': 'obs_replay_v1',
            'case_id': 'C10_shelf_pudding_corridor_neighbor',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
    ]
    valid_counts: dict[str, int] = {}
    valid_details: dict[str, Any] = {}
    for sp in valid_scene_specs:
        ev = evaluate_scene_views_unified(sp, in_15a, lut_15a=lut_orig)
        pts_total = sum(int(len(e['validation']['target_points_w'])) for e in ev['frame_entries'])
        valid_counts[sp['scene_id']] = pts_total
        bound_doc['scenes'][sp['scene_id']] = {
            'scene_id': sp['scene_id'],
            'multiview_identity_check': ev['multiview_identity_check'],
            'frames': {e['view']['frame_id']: e['validation']['bound_record'] for e in ev['frame_entries']},
        }
        valid_details[sp['scene_id']] = {
            'any_confirmed_view': ev['any_confirmed_view'],
            'total_target_points': pts_total,
            'multiview_identity_check': ev['multiview_identity_check'],
            'per_view': [
                {
                    'frame_id': e['view']['frame_id'],
                    'allow_excl': e['validation']['allow_target_exclusion_from_env'],
                    'excluded_px': e['validation']['bound_record']['excluded_mask_pixels'],
                    'target_pts': int(len(e['validation']['target_points_w'])),
                    'allow_env_depth': e['validation']['allow_env_depth_integration'],
                    'gate_reason': e['validation']['gate']['gate_reason'],
                }
                for e in ev['frame_entries']
            ],
        }
    bound_json_path = out_15h / 'bound_perception_decisions_valid.json'
    bound_json_path.write_text(json.dumps(bound_doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # 用真实地图入口带绑定文件回验合法输入
    map_specs_valid = load_15e_map_frame_specs(in_15a, bound_decisions_path=bound_json_path, raise_on_binding_mismatch=True)
    by_mid = {s['map_id']: s for s in map_specs_valid}
    c06_map_pts = sum(f['accepted_target_3d_points'] for f in by_mid['C06_env_pred_excluded']['frames'])
    ob_map_pts = sum(f['accepted_target_3d_points'] for f in by_mid['occ_bottle_env_pred_excluded']['frames'])
    c10_map_excl = sum(int(f['exclude_mask'].sum()) if f['exclude_mask'] is not None else 0 for f in by_mid['C10_env_no_target_excluded']['frames'])
    diag_isolated_ok = (
        not by_mid['occ_bottle_env_pred_excluded']['diagnostic_only_ref_neighbor_excluded']
        and by_mid['occ_bottle_env_neighbor_removed_diag_only']['diagnostic_only_ref_neighbor_excluded']
        and by_mid['occ_bottle_env_neighbor_removed_diag_only']['frames'][0]['diagnostic_ref_neighbor_applied']
    )
    all_bound_verified = all(
        all(f['binding_verified'] is True for f in sp['frames'])
        for sp in map_specs_valid
    )
    ok_valid = (
        valid_counts['C06_mug_2view_yoloe_broad'] == 37428
        and c06_map_pts == 37428
        and valid_counts['occ_bottle_1view_yoloe_broad'] == 21372
        and ob_map_pts == 21372
        and valid_counts['C01_box_2view_yoloe_broad_neg'] == 0
        and valid_counts['C10_box_2view_yolo26_strict_neg'] == 0
        and valid_counts['C10_box_2view_yoloe_broad_neg'] == 0
        and c10_map_excl == 0
        and all_bound_verified
        and diag_isolated_ok
    )
    _record(
        'valid_inputs_reproduce_37428_21372_and_bind',
        ok_valid,
        {
            'summary': f'C06={c06_map_pts}, occ_bottle={ob_map_pts}, C01={valid_counts["C01_box_2view_yoloe_broad_neg"]}, C10_excl={c10_map_excl}, bound_ok={all_bound_verified}, diag_iso={diag_isolated_ok}',
            'valid_details': valid_details,
            'diagnostic_branch_isolated': diag_isolated_ok,
        },
    )

    # 3) 只读 Codex fixture 直接过真实地图入口 load_15e_map_frame_specs
    if CODEX_FIXTURE_DIR.is_dir():
        fx_specs = load_15e_map_frame_specs(CODEX_FIXTURE_DIR)
        fx_by = {s['map_id']: s for s in fx_specs}
        c06_f0 = fx_by['C06_env_pred_excluded']['frames'][0]
        c06_f1 = fx_by['C06_env_pred_excluded']['frames'][1]
        ob_f0 = fx_by['occ_bottle_env_pred_excluded']['frames'][0]
        c06_f0_excl = int(c06_f0['exclude_mask'].sum()) if c06_f0['exclude_mask'] is not None else 0
        c06_f1_excl = int(c06_f1['exclude_mask'].sum()) if c06_f1['exclude_mask'] is not None else 0
        ob_f0_excl = int(ob_f0['exclude_mask'].sum()) if ob_f0['exclude_mask'] is not None else 0
        ok_fx = (
            c06_f0_excl == 0
            and c06_f1_excl == 0
            and ob_f0_excl == 0
            and c06_f0['allow_env_depth_integration'] is True
            and ob_f0['allow_env_depth_integration'] is True
        )
        _record(
            'codex_readonly_fixture_zero_exclusion',
            ok_fx,
            {
                'summary': f'c06_f0_excl={c06_f0_excl}, c06_f1_excl={c06_f1_excl}, ob_excl={ob_f0_excl}',
                'c06_f0_reason': c06_f0['gate']['gate_reason'],
                'c06_f1_reason': c06_f1['gate']['gate_reason'],
                'ob_f0_reason': ob_f0['gate']['gate_reason'],
            },
        )

    # 4) 隔离临时副本：逐项测试真实地图入口 load_15e_map_frame_specs 与统一校验
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # 4a) 29 点 vs 30 点边界（带完整合法元数据 & 15a_full_results.json）
        # C06 首帧裁剪为恰好 29 个有效反投影点，验证双视一帧失败；第二帧保留正常
        d_29 = td / 'case_29pt_dual_one_fail'
        _copy_minimal_15a(in_15a, d_29, include_index_json=True)
        c06_f0_npz = d_29 / 'pred_masks/a1_yoloe_broad/obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid.npz'
        # 先找到有效反投影像素的精确索引
        c06_spec = valid_scene_specs[0]
        ev_c06_orig = evaluate_scene_views_unified(c06_spec, in_15a, lut_15a=lut_orig)
        vw0 = ev_c06_orig['frame_entries'][0]['view']
        m0_orig = ev_c06_orig['frame_entries'][0]['pred_target_mask']
        vd0 = vw0['valid_depth'] & np.isfinite(vw0['depth_m']) & (vw0['depth_m'] >= 0.05) & (vw0['depth_m'] <= 2.2)
        valid_flat = np.flatnonzero((m0_orig & vd0).ravel())

        def _keep_k_valid(k: int):
            def _fn(m: np.ndarray) -> np.ndarray:
                out = np.zeros_like(m, dtype=bool)
                out.ravel()[valid_flat[:k]] = True
                return out
            return _fn

        _mutate_npz(c06_f0_npz, mask_fn=_keep_k_valid(29))
        sp_29 = {s['map_id']: s for s in load_15e_map_frame_specs(d_29)}
        f0_29 = sp_29['C06_env_pred_excluded']['frames'][0]
        f1_29 = sp_29['C06_env_pred_excluded']['frames'][1]
        ok_29 = (
            f0_29['exclude_mask'] is None
            and f0_29['accepted_target_3d_points'] == 0
            and f0_29['allow_env_depth_integration'] is True
            and f1_29['allow_target_exclusion_from_env'] is True
            and f1_29['accepted_target_3d_points'] > 30
        )
        _record(
            'map_loader_29pt_and_dual_view_one_fail',
            ok_29,
            {
                'summary': f"f0_excl={0 if f0_29['exclude_mask'] is None else int(f0_29['exclude_mask'].sum())}, f0_pts={f0_29['accepted_target_3d_points']}, f0_env_ok={f0_29['allow_env_depth_integration']}, f1_pts={f1_29['accepted_target_3d_points']}",
                'f0_reason': f0_29['gate']['gate_reason'],
                'f1_reason': f1_29['gate']['gate_reason'],
            },
        )

        # 4b) 30 点边界：刚好 30 个有效反投影点 -> 放行候选与排除，绝不放行物理提交
        d_30 = td / 'case_30pt'
        _copy_minimal_15a(in_15a, d_30, include_index_json=True)
        _mutate_npz(d_30 / 'pred_masks/a1_yoloe_broad/obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid.npz', mask_fn=_keep_k_valid(30))
        sp_30 = {s['map_id']: s for s in load_15e_map_frame_specs(d_30)}
        f0_30 = sp_30['C06_env_pred_excluded']['frames'][0]
        ok_30 = (
            f0_30['allow_target_exclusion_from_env'] is True
            and f0_30['accepted_target_3d_points'] == 30
            and f0_30['exclude_mask'] is not None
            and int(f0_30['exclude_mask'].sum()) == 30
            and f0_30['gate']['eligible_for_physical_submission'] is False
        )
        _record(
            'map_loader_30pt_boundary_passes_candidate_only',
            ok_30,
            {
                'summary': f"allow_excl={f0_30['allow_target_exclusion_from_env']}, pts={f0_30['accepted_target_3d_points']}, phys_sub={f0_30['gate']['eligible_for_physical_submission']}",
                'f0_reason': f0_30['gate']['gate_reason'],
            },
        )

        # 4c) 错误帧号 + oracle 来源 + 缺失关键元数据 + 掩膜形状错误（逐一独立测试）
        ob_rel = Path('pred_masks/a1_yoloe_broad/m2b1_obs_cache_17__occ_bottle_V_side_oblique.npz')
        neg_mutations = [
            ('wrong_frame_id', True, None, lambda m: {**m, 'frame_id': 'wrong_frame_id'}),
            ('oracle_backend', True, None, lambda m: {**m, 'backend': 'oracle_instance_seg'}),
            ('missing_key_metadata_no_index', False, None, lambda m: {k: v for k, v in m.items() if k not in ('backend', 'match_mode')}),
            ('missing_target_class_and_ndedup_no_index', False, None, lambda m: dict(m)),
            ('wrong_mask_shape', True, lambda mask: np.ones((64, 64), dtype=bool), None),
        ]
        for label, inc_idx, mfn, metafn in neg_mutations:
            d_neg = td / f'neg_{label}'
            _copy_minimal_15a(in_15a, d_neg, include_index_json=inc_idx)
            _mutate_npz(d_neg / ob_rel, mask_fn=mfn, meta_fn=metafn)
            sp_neg = {s['map_id']: s for s in load_15e_map_frame_specs(d_neg)}
            fr = sp_neg['occ_bottle_env_pred_excluded']['frames'][0]
            ok_n = (
                fr['exclude_mask'] is None
                and fr['allow_target_exclusion_from_env'] is False
                and fr['accepted_target_3d_points'] == 0
                and fr['allow_env_depth_integration'] is True
            )
            _record(
                f'map_loader_neg_{label}',
                ok_n,
                {
                    'summary': f"excl=0, pts={fr['accepted_target_3d_points']}, env_ok={fr['allow_env_depth_integration']}, reason={fr['gate']['gate_reason'][:90]}",
                    'failed_checks': fr['gate']['failed_checks'],
                },
            )

        # 4d) 全坏深度（NaN / 0 / valid_depth=False）与不可信原帧（坏 K / 坏深度形状）
        ev_ob = evaluate_scene_views_unified(valid_scene_specs[1], in_15a, lut_15a=lut_orig)
        ob_ent = ev_ob['frame_entries'][0]
        ob_vw = ob_ent['view']
        ob_rec = lut_orig.get(('a1_yoloe_broad', ob_vw['frame_id']))

        bad_depth_cases = {
            'all_zero_depth': (np.zeros_like(ob_vw['depth_m']), ob_vw['valid_depth']),
            'all_nan_depth': (np.full_like(ob_vw['depth_m'], np.nan), np.ones_like(ob_vw['valid_depth'])),
            'all_invalid_flag': (ob_vw['depth_m'], np.zeros_like(ob_vw['valid_depth'])),
        }
        bd_results = {}
        ok_bd = True
        for bname, (dm_bad, vd_bad) in bad_depth_cases.items():
            vr = validate_and_bind_frame_perception(
                expected_frame_id=ob_vw['frame_id'],
                expected_target_class='bottle',
                expected_match_mode='broad',
                depth_m=dm_bad,
                valid_depth=vd_bad,
                K=ob_vw['K'],
                T_world_optical=ob_vw['T_world_optical'],
                pred_target_mask=ob_ent['pred_target_mask'],
                pred_meta=ob_ent['pred_meta'],
                aux_record=ob_rec,
                floor_z_m=0.50,
            )
            c_ok = (
                vr['raw_frame_trusted'] is True
                and vr['allow_target_exclusion_from_env'] is False
                and vr['exclude_mask'] is None
                and len(vr['target_points_w']) == 0
                and vr['bound_record']['raw_valid_env_depth_pixels'] == 0
            )
            ok_bd = ok_bd and c_ok
            bd_results[bname] = {'ok': c_ok, 'reason': vr['gate']['gate_reason']}
        _record(
            'all_bad_depth_blocked_zero_excl',
            ok_bd,
            {'summary': str({k: v['ok'] for k, v in bd_results.items()}), 'cases': bd_results},
        )

        # 不可信原帧（depth/valid_depth 形状不匹配 或 K 非正焦距）-> 标记拒绝原帧，不得进入建图
        vr_untrust_shape = validate_and_bind_frame_perception(
            expected_frame_id=ob_vw['frame_id'],
            expected_target_class='bottle',
            expected_match_mode='broad',
            depth_m=ob_vw['depth_m'][:100, :100],
            valid_depth=ob_vw['valid_depth'],
            K=ob_vw['K'],
            T_world_optical=ob_vw['T_world_optical'],
            pred_target_mask=ob_ent['pred_target_mask'],
            pred_meta=ob_ent['pred_meta'],
            aux_record=ob_rec,
            floor_z_m=0.50,
        )
        bad_K = ob_vw['K'].copy()
        bad_K[0, 0] = -1.0
        vr_untrust_K = validate_and_bind_frame_perception(
            expected_frame_id=ob_vw['frame_id'],
            expected_target_class='bottle',
            expected_match_mode='broad',
            depth_m=ob_vw['depth_m'],
            valid_depth=ob_vw['valid_depth'],
            K=bad_K,
            T_world_optical=ob_vw['T_world_optical'],
            pred_target_mask=ob_ent['pred_target_mask'],
            pred_meta=ob_ent['pred_meta'],
            aux_record=ob_rec,
            floor_z_m=0.50,
        )
        ok_untrust = (
            (not vr_untrust_shape['raw_frame_trusted'])
            and (not vr_untrust_shape['allow_env_depth_integration'])
            and (not vr_untrust_shape['allow_target_exclusion_from_env'])
            and (not vr_untrust_K['raw_frame_trusted'])
            and (not vr_untrust_K['allow_env_depth_integration'])
            and (not vr_untrust_K['allow_target_exclusion_from_env'])
        )
        _record(
            'untrusted_raw_frame_rejected_completely',
            ok_untrust,
            {
                'summary': f"shape_trusted={vr_untrust_shape['raw_frame_trusted']}, K_trusted={vr_untrust_K['raw_frame_trusted']}",
                'shape_reason': vr_untrust_shape['gate']['gate_reason'],
                'K_reason': vr_untrust_K['gate']['gate_reason'],
            },
        )

        # 4e) 多视身份冲突：将 C06 第二帧掩膜移到空间分离的另一有效区域（距首帧杯子 > 20 cm），必须停止跨实例融合！
        d_mv = td / 'neg_multiview_identity_conflict'
        _copy_minimal_15a(in_15a, d_mv, include_index_json=True)
        vw1 = ev_c06_orig['frame_entries'][1]['view']
        # 找第二帧里位于不同世界位置（y < -0.15 m，杯子在 y ≈ 0）且高度在货架内的像素
        from mobile_manipulator.perception.rgbd import backproject, transform_points
        vd1 = vw1['valid_depth'] & np.isfinite(vw1['depth_m']) & (vw1['depth_m'] >= 0.05) & (vw1['depth_m'] <= 2.2)
        ys_idx, xs_idx = np.nonzero(vd1)
        pts1_opt = backproject(vw1['depth_m'], vw1['K'], vd1)
        pts1_w = transform_points(pts1_opt, vw1['T_world_optical'])
        far_sel = (
            np.isfinite(pts1_w).all(axis=1)
            & (pts1_w[:, 2] >= 0.56 + 0.002)
            & (pts1_w[:, 2] <= 0.56 + 0.45)
            & (pts1_w[:, 1] <= -0.22)
        )
        far_mask = np.zeros_like(vd1, dtype=bool)
        far_mask[ys_idx[far_sel][:400], xs_idx[far_sel][:400]] = True
        c06_f1_npz = d_mv / 'pred_masks/a1_yoloe_broad/obs_replay_v1__C06_shelf_mug_handle_side__SV_left_oblique.npz'
        _mutate_npz(c06_f1_npz, mask_fn=lambda _: far_mask)
        sp_mv = {s['map_id']: s for s in load_15e_map_frame_specs(d_mv)}
        c06_mv = sp_mv['C06_env_pred_excluded']
        ok_mv = (
            c06_mv['multiview_conflict_stopped'] is True
            and c06_mv['multiview_identity_check']['action'] == 'stop_cross_instance_fusion'
            and c06_mv['any_confirmed_view'] is False
            and all(f['exclude_mask'] is None and f['accepted_target_3d_points'] == 0 and f['allow_env_depth_integration'] for f in c06_mv['frames'])
        )
        _record(
            'multiview_identity_conflict_stops_fusion',
            ok_mv,
            {
                'summary': f"action={c06_mv['multiview_identity_check']['action']}, pairs={c06_mv['multiview_identity_check']['pairwise_checks']}",
                'multiview_identity_check': c06_mv['multiview_identity_check'],
            },
        )

        # 4f) 跨进程绑定篡改检测：用合法 bound_decisions_valid.json，但磁盘文件已改 -> 立即抛 ValueError
        d_tamper = td / 'neg_binding_tamper'
        _copy_minimal_15a(in_15a, d_tamper, include_index_json=True)
        _mutate_npz(d_tamper / ob_rel, mask_fn=lambda m: np.roll(m, 5, axis=1))
        tamper_caught = False
        tamper_err = ''
        try:
            load_15e_map_frame_specs(d_tamper, bound_decisions_path=bound_json_path, raise_on_binding_mismatch=True)
        except ValueError as exc:
            tamper_caught = True
            tamper_err = str(exc)

        # 伪造已保存判定（把 C10 的 allow_target_exclusion_from_env 强改成 True）-> 同样被拦截
        forged_doc = json.loads(bound_json_path.read_text(encoding='utf-8'))
        for fid_k in forged_doc['scenes']['C10_box_2view_yolo26_strict_neg']['frames']:
            forged_doc['scenes']['C10_box_2view_yolo26_strict_neg']['frames'][fid_k]['allow_target_exclusion_from_env'] = True
        forged_path = td / 'forged_bound.json'
        forged_path.write_text(json.dumps(forged_doc), encoding='utf-8')
        forged_caught = False
        forged_err = ''
        try:
            load_15e_map_frame_specs(in_15a, bound_decisions_path=forged_path, raise_on_binding_mismatch=True)
        except ValueError as exc:
            forged_caught = True
            forged_err = str(exc)

        _record(
            'cross_process_binding_tamper_and_forgery_caught',
            tamper_caught and forged_caught,
            {
                'summary': f'file_tamper_caught={tamper_caught}, decision_forgery_caught={forged_caught}',
                'file_tamper_error': tamper_err[:200],
                'decision_forgery_error': forged_err[:200],
            },
        )

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'in_15a_dir_readonly': str(in_15a),
        'codex_fixture_dir_readonly': str(CODEX_FIXTURE_DIR),
        'bound_decisions_valid_file': str(bound_json_path.relative_to(out_15h)),
        'all_checks_passed': bool(all_passed),
        'n_checks': len(checks),
        'n_passed': sum(1 for v in checks.values() if v['passed']),
        'checks': checks,
    }
    rep_path = out_15h / '15h_unified_input_report.json'
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15H] Complete: {report["n_passed"]}/{report["n_checks"]} passed. Saved to {rep_path}')
    if not all_passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
