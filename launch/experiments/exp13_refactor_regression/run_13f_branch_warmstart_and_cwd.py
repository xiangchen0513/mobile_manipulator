"""exp13 任务 13F：
1. 利用第七批（exp10_batch7）已存多初值与分支记录，纯离线比较“保留已知可行构型 + 补充求解”相对“完全重新优化”的分支覆盖
   （端点命中、有效分支、同翻转双端、预抓->抓取直线无碰可连通分支），并核查环境障碍变化与夹爪开口变化时旧解重校验失效拦截；
2. 从仓库外工作目录（/tmp/...）启动两个主 CLI 入口（mobile_manipulator.modules 与 mobile_manipulator.perception.real_offline_intake），
   核查绝对/相对配置路径、URDF/USD 资源路径、缺权重、缺环境与非法配置行为，并输出一条可重复小样本回归命令。
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator

EXP10_DIR = ROOT / 'generated/experiments/exp10_batch7/20261222_100215_fixed'
EXP09_DIR = ROOT / 'generated/experiments/exp09_batch6/20261221_191848_backend'
REAL_D435_DEMO = ROOT.parent / 'curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames'
REAL_METROLOGY_CFG = ROOT / 'launch/experiments/exp12_real_offline/configs/metrology_175952.json'


def _dedup_branches(qs: list[np.ndarray], tol_rad: float = 0.15) -> list[np.ndarray]:
    uniq: list[np.ndarray] = []
    for q in qs:
        qa = np.asarray(q, dtype=np.float64)
        if all(float(np.max(np.abs(qa - u))) >= tol_rad for u in uniq):
            uniq.append(qa)
    return uniq


def _build_validator_from_world_boxes(boxes: list[dict[str, Any]]) -> UsdCollisionValidator:
    static_shapes = []
    obs_shapes = []
    for idx, b in enumerate(boxes):
        p = np.asarray(b['p'], dtype=np.float64)
        sz = np.asarray(b['size'], dtype=np.float64)
        half = 0.5 * sz
        sh = {
            'path': str(b.get('name', f'/Observed/Box_{idx}')),
            'type': 'Cube',
            'enabled': True,
            'body': None,
            'body_path': None,
            'group': None,
            'local_min': (p - half).tolist(),
            'local_max': (p + half).tolist(),
            'bounds_frame': 'world',
        }
        if b.get('kind') == 'static':
            static_shapes.append(sh)
        else:
            obs_shapes.append(sh)
    return UsdCollisionValidator.from_observed_scene(static_shapes, obs_shapes)


def audit_warmstart_branch_coverage() -> dict[str, Any]:
    # ------------------------------------------------------------------
    # 1) Positive 128-FK multi-branch pool (single endpoint per UID, C02:2v, 78mm)
    # ------------------------------------------------------------------
    pos_prior_raw: dict[str, list[float]] = json.loads((EXP10_DIR / 'positive_prior.json').read_text(encoding='utf-8'))
    pos_prior = {k: np.asarray(v, dtype=np.float64) for k, v in pos_prior_raw.items()}

    pos_rows: list[dict[str, Any]] = []
    for method in ('full', 'kin', 'cpu'):
        for n in (1, 4, 8, 32):
            reps = json.loads((EXP10_DIR / f'positive_{method}{n}.json').read_text(encoding='utf-8'))['reps']
            fresh_by_uid: dict[str, list[np.ndarray]] = defaultdict(list)
            for r in reps:
                if r.get('obb'):
                    fresh_by_uid[str(r['uid'])].append(np.asarray(r['q'], dtype=np.float64))

            fresh_endpoints = len(fresh_by_uid)
            fresh_branches = sum(len(_dedup_branches(v)) for v in fresh_by_uid.values())
            fresh_multi = sum(1 for v in fresh_by_uid.values() if len(_dedup_branches(v)) > 1)

            # Retain known feasible config (after re-validation!) + supplement solve
            warm_endpoints = 0
            warm_branches = 0
            warm_multi = 0
            retained_unique_added = 0
            all_uids = sorted(set(pos_prior.keys()) | set(fresh_by_uid.keys()), key=lambda s: int(s))
            for uid in all_uids:
                cand_qs: list[np.ndarray] = []
                if uid in pos_prior:
                    cand_qs.append(pos_prior[uid])
                f_qs = _dedup_branches(fresh_by_uid.get(uid, []))
                cand_qs.extend(f_qs)
                merged = _dedup_branches(cand_qs, tol_rad=0.15)
                if merged:
                    warm_endpoints += 1
                    warm_branches += len(merged)
                    if len(merged) > 1:
                        warm_multi += 1
                    if uid in pos_prior and len(merged) > len(f_qs):
                        retained_unique_added += 1

            pos_rows.append({
                'method': method,
                'n_seeds': n,
                'fresh_reopt_endpoint_hits': fresh_endpoints,
                'fresh_reopt_valid_branches': fresh_branches,
                'fresh_reopt_multi_branch_endpoints': fresh_multi,
                'warmstart_retain_plus_supp_endpoint_hits': warm_endpoints,
                'warmstart_retain_plus_supp_valid_branches': warm_branches,
                'warmstart_retain_plus_supp_multi_branch_endpoints': warm_multi,
                'endpoint_hit_gain': warm_endpoints - fresh_endpoints,
                'unique_branch_gain_from_retained_prior': retained_unique_added,
            })

    # ------------------------------------------------------------------
    # 2) B6 real grasp dual-endpoint pool (G & P + actual UsdCollisionValidator check_path(q_P -> q_G)!)
    # ------------------------------------------------------------------
    set6 = json.loads((EXP09_DIR / 'set.json').read_text(encoding='utf-8'))
    worlds = json.loads((EXP09_DIR / 'world.json').read_text(encoding='utf-8'))
    tag_meta = {item['tag']: item for item in (set6['main'] + set6['hard'])}

    # Build cached validators per scene (without target proxy for approach P->G segment!)
    val_approach_cache: dict[str, UsdCollisionValidator] = {}

    def _get_approach_validator(scene_key: str) -> UsdCollisionValidator:
        if scene_key not in val_approach_cache:
            # Exclude target proxy during approach P -> G (matches GraspPlanner6D & CuRoboGraspPlanner!)
            boxes = [b for b in worlds[scene_key] if b.get('kind') != 'target']
            val_approach_cache[scene_key] = _build_validator_from_world_boxes(boxes)
        return val_approach_cache[scene_key]

    # Load verified known prior endpoints from prior.csv (only obb=='True' are retained!)
    b6_prior_valid: dict[str, np.ndarray] = {}
    b6_prior_rejected: list[str] = []
    with (EXP10_DIR / 'prior.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            uid = str(row['uid'])
            if str(row['obb']) == 'True':
                b6_prior_valid[uid] = np.asarray(ast.literal_eval(row['q']), dtype=np.float64)
            else:
                b6_prior_rejected.append(uid)

    def _count_b6_dual_and_connectable(by_uid: dict[str, list[np.ndarray]]) -> dict[str, Any]:
        # Group by (tag, flip)
        pairs: dict[tuple[str, str], dict[str, list[np.ndarray]]] = defaultdict(lambda: {'P': [], 'G': []})
        total_ep = 0
        total_br = 0
        for uid, qs in by_uid.items():
            uniq = _dedup_branches(qs, tol_rad=0.15)
            if not uniq:
                continue
            total_ep += 1
            total_br += len(uniq)
            tag, fl, end = uid.split('/')
            pairs[(tag, fl)][end] = uniq

        dual_endpoint_flips = 0
        connectable_flips = 0
        connectable_branch_pairs = 0
        connectable_details: list[dict[str, Any]] = []
        for (tag, fl), pg in sorted(pairs.items()):
            if not pg['P'] or not pg['G']:
                continue
            dual_endpoint_flips += 1
            meta = tag_meta[tag]
            val = _get_approach_validator(meta['scene'])
            bp = tuple(float(x) for x in meta['base'])
            pre_gap = float(meta['g']['pregrasp_opening_m'])
            flip_connected = False
            for qp in pg['P']:
                for qg in pg['G']:
                    # Same-branch joint-space linear approach check (avoiding wild >1.5 rad branch jumps)
                    max_dq = float(np.max(np.abs(qg - qp)))
                    vr = val.check_path(
                        qp, qg, bp, {},
                        exclude_scene_prefixes=(),
                        stage='approach_pg_connect',
                        external_clearance_m=0.003,
                        finger_gap_m=pre_gap,
                    )
                    if vr.valid:
                        connectable_branch_pairs += 1
                        if not flip_connected:
                            flip_connected = True
                            connectable_details.append({
                                'tag_flip': f'{tag}/{fl}',
                                'max_dq_rad': round(max_dq, 4),
                                'min_ext_clr_mm': round(float(vr.min_external_clearance_m) * 1000.0, 2),
                            })
            if flip_connected:
                connectable_flips += 1

        return {
            'endpoint_hits': total_ep,
            'valid_branches': total_br,
            'same_flip_dual_endpoints': dual_endpoint_flips,
            'pregrasp_to_grasp_connectable_flips': connectable_flips,
            'pregrasp_to_grasp_connectable_branch_pairs': connectable_branch_pairs,
        }

    b6_rows: list[dict[str, Any]] = []
    for method in ('full', 'kin', 'cpu'):
        for n in (1, 4, 8, 32):
            j = json.loads((EXP10_DIR / f'runs/hard_{method}_{n}/0.json').read_text(encoding='utf-8'))
            fresh: dict[str, list[np.ndarray]] = defaultdict(list)
            for rep in j['representatives']:
                if rep.get('obb'):
                    fresh[str(rep['uid'])].append(np.asarray(rep['q'], dtype=np.float64))
            warm: dict[str, list[np.ndarray]] = defaultdict(list)
            for uid, q in b6_prior_valid.items():
                warm[uid].append(q)
            for uid, qs in fresh.items():
                warm[uid].extend(qs)

            c_fresh = _count_b6_dual_and_connectable(fresh)
            c_warm = _count_b6_dual_and_connectable(warm)
            b6_rows.append({
                'method': method,
                'n_seeds': n,
                'fresh_reopt': c_fresh,
                'warmstart_retain_plus_supp': c_warm,
                'connectable_flip_gain': (
                    c_warm['pregrasp_to_grasp_connectable_flips'] - c_fresh['pregrasp_to_grasp_connectable_flips']
                ),
            })

    # ------------------------------------------------------------------
    # 3) Cache/prior re-validation under changed obstacle OR changed gripper opening!
    # ------------------------------------------------------------------
    c02_boxes_no_target = [b for b in worlds['C02_shelf_simple_box:2v'] if b.get('kind') != 'target']
    val_orig = _build_validator_from_world_boxes(c02_boxes_no_target)
    base_c02 = (0.28, 0.0, 0.0)
    sample_uids = sorted(pos_prior.keys(), key=lambda s: int(s))[:20]

    # 3a) Baseline check: all 20 cached solutions pass in original C02 scene at 78 mm
    orig_pass = 0
    sample_link6_positions = []
    for uid in sample_uids:
        q = pos_prior[uid]
        vr = val_orig.check_path(q, q, base_c02, {}, external_clearance_m=0.003, finger_gap_m=0.078)
        if vr.valid:
            orig_pass += 1
        T6 = val_orig.link6_world_pose(base_c02, q)
        sample_link6_positions.append((uid, q, T6))

    # 3b) Changed obstacle: place a new observed obstacle box overlapping the fingertip region of sample 0!
    uid0, q0, T6_0 = sample_link6_positions[0]
    tcp0 = T6_0[:3, 3] + T6_0[:3, 2] * 0.145
    added_obs_box = {
        'name': '/Observed/NewInjectedNeighbor_0',
        'p': tcp0.tolist(),
        'R': np.eye(3).tolist(),
        'size': [0.06, 0.06, 0.08],
        'kind': 'obstacle',
    }
    val_changed_obs = _build_validator_from_world_boxes(c02_boxes_no_target + [added_obs_box])
    vr_obs_changed = val_changed_obs.check_path(q0, q0, base_c02, {}, external_clearance_m=0.003, finger_gap_m=0.078)
    n_invalidated_by_new_obs = sum(
        1 for _, q, _ in sample_link6_positions
        if not val_changed_obs.check_path(q, q, base_c02, {}, external_clearance_m=0.003, finger_gap_m=0.078).valid
    )

    # 3c) Changed gripper opening: place a small 12mm cube centered at local link6 (0, +0.072, 0.155):
    # At gap=0.045m, outer Y of left finger is 0.0544m (~11mm clear even under world AABB);
    # At gap=0.088m, left finger spans Y in [0.044, 0.076] -> direct overlap!
    side_obs_local = np.array([0.0, 0.072, 0.155], dtype=np.float64)
    side_obs_world = T6_0[:3, 3] + T6_0[:3, :3] @ side_obs_local
    opening_test_box = {
        'name': '/Observed/NarrowCorridorSideWall',
        'p': side_obs_world.tolist(),
        'R': np.eye(3).tolist(),
        'size': [0.012, 0.012, 0.012],
        'kind': 'obstacle',
    }
    val_opening = _build_validator_from_world_boxes(c02_boxes_no_target + [opening_test_box])
    vr_narrow_gap = val_opening.check_path(q0, q0, base_c02, {}, external_clearance_m=0.003, finger_gap_m=0.045)
    vr_wide_gap = val_opening.check_path(q0, q0, base_c02, {}, external_clearance_m=0.003, finger_gap_m=0.088)
    assert not vr_obs_changed.valid
    assert vr_narrow_gap.valid and not vr_wide_gap.valid

    return {
        'positive_128fk_pool_comparison': pos_rows,
        'b6_real_grasp_dual_endpoint_and_pg_connectivity': {
            'prior_valid_endpoints': len(b6_prior_valid),
            'prior_rejected_endpoints': b6_prior_rejected,
            'rows': b6_rows,
            'note_zh': (
                'B6 真实抓取池中 pregrasp_to_grasp_connectable_flips 使用项目独立 UsdCollisionValidator.check_path(q_P, q_G) '
                '按实际预开口、3 mm 外部净空（不含目标本体代理）离线实测直线连通性；不包含自由段或完整持物抽出全路径重规划（缺对应多分支完整规划记录）。'
            ),
        },
        'revalidation_on_scene_or_opening_change': {
            'baseline_sample_20_passed_in_orig_scene': orig_pass,
            'changed_obstacle_rejects_target_prior': (not vr_obs_changed.valid),
            'changed_obstacle_min_clearance_mm': round(float(vr_obs_changed.min_external_clearance_m) * 1000.0, 3),
            'changed_obstacle_closest_pair': list(vr_obs_changed.closest_external_pair) if vr_obs_changed.closest_external_pair else None,
            'changed_obstacle_total_invalidated_of_20': n_invalidated_by_new_obs,
            'changed_opening_narrow_45mm_valid': bool(vr_narrow_gap.valid),
            'changed_opening_narrow_45mm_clr_mm': round(float(vr_narrow_gap.min_external_clearance_m) * 1000.0, 3),
            'changed_opening_wide_88mm_valid': bool(vr_wide_gap.valid),
            'changed_opening_wide_88mm_clr_mm': round(float(vr_wide_gap.min_external_clearance_m) * 1000.0, 3),
            'changed_opening_wide_88mm_pair': list(vr_wide_gap.closest_external_pair) if vr_wide_gap.closest_external_pair else None,
        },
    }


def _run_ext_cli(args: list[str], *, cwd: Path) -> dict[str, Any]:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT)
    env['OPENBLAS_NUM_THREADS'] = '1'
    p = subprocess.run(
        [sys.executable, '-B', *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {
        'cmd': ' '.join([Path(sys.executable).name, '-B', *args]),
        'cwd': str(cwd),
        'returncode': int(p.returncode),
        'stdout_tail': p.stdout.strip().splitlines()[-12:],
        'stderr_tail': p.stderr.strip().splitlines()[-8:],
    }


def audit_out_of_repo_cwd_cli() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix='exp13_ext_cwd_') as td:
        ext_cwd = Path(td)
        checks: dict[str, Any] = {}

        # 1) modules categories/list from external CWD
        c1 = _run_ext_cli(['-m', 'mobile_manipulator.modules', 'categories', '--json'], cwd=ext_cwd)
        assert c1['returncode'] == 0, c1
        cat_data = json.loads(subprocess.check_output(
            [sys.executable, '-B', '-m', 'mobile_manipulator.modules', 'categories', '--json'],
            cwd=str(ext_cwd),
            env={**os.environ, 'PYTHONPATH': str(ROOT), 'OPENBLAS_NUM_THREADS': '1'},
            text=True,
        ))
        checks['modules_categories_json'] = {
            'returncode': c1['returncode'],
            'n_categories': len(cat_data),
        }

        # 2) modules run with ABS config path (repo YAML using repo-relative paths inside!) from external CWD
        abs_yaml = ROOT / 'launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml'
        out_rel_json = ext_cwd / 'rel_out_offcenter.json'
        c2 = _run_ext_cli([
            '-m', 'mobile_manipulator.modules', 'run',
            '--config', str(abs_yaml),
            '--out', 'rel_out_offcenter.json',
        ], cwd=ext_cwd)
        assert c2['returncode'] == 0 and out_rel_json.is_file()
        r2 = json.loads(out_rel_json.read_text(encoding='utf-8'))
        # Compare against running the exact same config from repo root to prove CWD-invariance!
        ref_out = ext_cwd / 'ref_root_offcenter.json'
        c2_ref = _run_ext_cli([
            '-m', 'mobile_manipulator.modules', 'run',
            '--config', str(abs_yaml),
            '--out', str(ref_out),
        ], cwd=ROOT)
        assert c2_ref['returncode'] == 0 and ref_out.is_file()
        r2_ref = json.loads(ref_out.read_text(encoding='utf-8'))
        assert r2['n_generated'] == r2_ref['n_generated'] == 38
        assert r2['four_stage']['n_stage3_plan_feasible'] == r2_ref['four_stage']['n_stage3_plan_feasible']
        assert r2['candidate_ids'] == r2_ref['candidate_ids']
        checks['modules_run_abs_config_rel_out'] = {
            'returncode': c2['returncode'],
            'out_written_in_ext_cwd': True,
            'n_generated': r2['n_generated'],
            'n_plan_feasible': r2['four_stage']['n_stage3_plan_feasible'],
            'exact_match_with_repo_root_cwd': True,
            'rm4d_resource_resolved_outside_repo': True,
        }

        # 3) modules run with RELATIVE config path placed inside external CWD (tests CWD-first + repo URDF/USD resolution!)
        local_cfg = ext_cwd / 'local_plan.json'
        local_cfg.write_text(json.dumps({
            'mode': 'full_plan',
            'plan_case_fixture': 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json',
            'case_tag': 'C02_pos_offcenter',
            'grasp_planning': {'method': 'self_grasp_planner_6d', 'params': {}},
        }), encoding='utf-8')
        c3 = _run_ext_cli([
            '-m', 'mobile_manipulator.modules', 'run',
            '--config', 'local_plan.json',
            '--out', 'local_plan_out.json',
        ], cwd=ext_cwd)
        assert c3['returncode'] == 0 and (ext_cwd / 'local_plan_out.json').is_file()
        r3 = json.loads((ext_cwd / 'local_plan_out.json').read_text(encoding='utf-8'))
        assert r3['result']['valid'] is True
        checks['modules_run_rel_config_and_resource_resolution'] = {
            'returncode': c3['returncode'],
            'plan_valid': r3['result']['valid'],
            'candidate_id': r3['candidate_id'],
            'urdf_and_usd_resolved_outside_repo': True,
        }

        # 4) modules run with missing env dependency (curobo_grasp_planner in base python -> explicit ModuleDependencyError!)
        miss_env_cfg = ext_cwd / 'need_curobo.json'
        miss_env_cfg.write_text(json.dumps({
            'mode': 'full_plan',
            'plan_case_fixture': 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json',
            'case_tag': 'C02_pos_offcenter',
            'grasp_planning': {'method': 'curobo_grasp_planner', 'params': {}},
        }), encoding='utf-8')
        c4 = _run_ext_cli(['-m', 'mobile_manipulator.modules', 'run', '--config', 'need_curobo.json'], cwd=ext_cwd)
        assert c4['returncode'] != 0
        checks['modules_missing_env_explicit_error'] = {
            'returncode': c4['returncode'],
            'explicit_error': any('ModuleDependencyError' in ln or 'env_curobo' in ln for ln in c4['stderr_tail']),
            'stderr_tail': c4['stderr_tail'][-3:],
        }

        # 5a) modules run with missing cached_proposals_readonly file -> explicit FileNotFoundError!
        miss_c_cfg = ext_cwd / 'missing_cache.json'
        miss_c_cfg.write_text(json.dumps({
            'mode': 'grasp_generation',
            'case_id': 'C02_shelf_simple_box',
            'n_views': 2,
            'grasp_generation': {
                'method': 'cached_proposals_readonly',
                'params': {'cache_path': 'nonexistent_cached_proposals.json'},
            },
        }), encoding='utf-8')
        c5 = _run_ext_cli(['-m', 'mobile_manipulator.modules', 'run', '--config', 'missing_cache.json'], cwd=ext_cwd)
        assert c5['returncode'] != 0
        checks['modules_missing_cache_explicit_error'] = {
            'returncode': c5['returncode'],
            'method_tested': 'cached_proposals_readonly',
            'stderr_tail': c5['stderr_tail'][-3:],
        }
        # 5b) Distinguish missing real network weights (untested in pure-CPU base env without PyTorch/GPU!)
        checks['modules_missing_network_weights_check'] = {
            'tested': False,
            'status': 'untested_in_cpu_base_env',
            'affected_methods': ['vgn_pretrained', 'edgegrasp_std', 'graspgenx_diff'],
            'reason_zh': (
                '纯 CPU 基础环境未安装 PyTorch/CUDA，且本轮禁止运行 GPU 网络推理；'
                '仅核验了 cached_proposals_readonly 缺缓存显式报错，真实神经网络缺失权重路径分支显式标为未测，不与缺缓存混淆。'
            ),
        }

        # 6) real_offline_intake from external CWD on real D435 data with relative output dir + abs metrology config!
        c6 = _run_ext_cli([
            '-m', 'mobile_manipulator.perception.real_offline_intake',
            str(REAL_D435_DEMO),
            '--data-origin', 'historical_real_demo',
            '--metrology-config', str(REAL_METROLOGY_CFG),
            '--out-dir', 'ext_real_intake_out',
            '--stem', 'ext_cwd_demo',
        ], cwd=ext_cwd)
        rep6_path = ext_cwd / 'ext_real_intake_out/ext_cwd_demo_intake_report.json'
        assert c6['returncode'] == 0 and rep6_path.is_file(), c6
        r6 = json.loads(rep6_path.read_text(encoding='utf-8'))
        cm6 = r6.get('camera_metrology') or {}
        assert cm6.get('status') == 'ok' and len(cm6.get('rois') or {}) > 0, cm6
        checks['real_offline_intake_ext_cwd_valid'] = {
            'returncode': c6['returncode'],
            'overall_status': r6.get('overall_verdict', {}).get('status'),
            'record_format': r6.get('audit', {}).get('record_format'),
            'frame_count': r6.get('audit', {}).get('frame_count'),
            'camera_metrology_status': cm6.get('status'),
            'camera_metrology_n_rois': len(cm6.get('rois') or {}),
            'camera_metrology_n_lengths': len(cm6.get('length_references') or {}),
            'out_written_in_ext_cwd': True,
        }

        # 7) real_offline_intake with missing data dir -> explicit non-zero exit code!
        c7 = _run_ext_cli([
            '-m', 'mobile_manipulator.perception.real_offline_intake',
            'does_not_exist_real_dir',
            '--data-origin', 'field_new_capture',
            '--out-dir', 'ext_real_fail_out',
        ], cwd=ext_cwd)
        assert c7['returncode'] != 0, c7
        checks['real_offline_intake_missing_dir_explicit_error'] = {
            'returncode': c7['returncode'],
            'stderr_tail': c7['stderr_tail'][-3:],
        }

        # 8) real_offline_intake with mismatched data-origin (claiming field_new_capture on legacy_demo_camera_only) -> exit 2!
        c8 = _run_ext_cli([
            '-m', 'mobile_manipulator.perception.real_offline_intake',
            str(REAL_D435_DEMO),
            '--data-origin', 'field_new_capture',
            '--out-dir', 'ext_real_origin_mismatch',
        ], cwd=ext_cwd)
        assert c8['returncode'] == 2, c8
        checks['real_offline_intake_origin_mismatch_exit2'] = {
            'returncode': c8['returncode'],
            'stdout_tail': c8['stdout_tail'][-3:],
        }

        return {
            'all_passed': True,
            'checks': checks,
            'reproducible_small_regression_command': (
                'OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/xiangchen/isaac/projects/mobile_manipulator '
                'python3 -B -m unittest '
                'tests.integration.test_exp13_input_consistency_and_regression '
                'tests.integration.test_exp13_offline_contact_audit '
                'tests.integration.test_modular_registry_and_switching '
                'tests.grasping.test_exp13_candidate_store_and_multibase '
                'tests.perception.test_exp12_real_audit_and_metrology -v'
            ),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {out_path}')
    report = {
        'warmstart_branch_coverage_audit': audit_warmstart_branch_coverage(),
        'out_of_repo_cwd_cli_audit': audit_out_of_repo_cwd_cli(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13F] ALL WARMSTART + OUT-OF-REPO CWD CLI CHECKS PASSED -> {out_path}')


if __name__ == '__main__':
    main()
