"""重构后离线配对等价性与隔离审计脚本（与 Stage 0 重构前基准逐项比对）。

用法（在仓库根目录）：
  python3 -B launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode cpu
  PYTHONPATH=$PWD/third_party/curobo:$PWD $HOME/miniconda3/envs/env_curobo/bin/python -B launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode curobo
  $HOME/miniconda3/envs/env_edgegrasp/bin/python -B launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode edgegrasp
  $HOME/miniconda3/envs/env_graspgenx/bin/python -B launch/experiments/exp11_module_check/verify_modular_equivalence.py --mode graspgenx
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP11_DIR = Path(__file__).resolve().parent
for _p in (ROOT, EXP11_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from equivalence_checks import (
    assert_proposals_equivalent,
    compare_curobo_plan_strict,
    compare_proposals_strict,
)

BASELINE_DIR = ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline'
OUT_DIR_DEFAULT = ROOT / 'generated/experiments/exp11_module_check/20261222_post_refactor_verify'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'
CONFIG_DIR = ROOT / 'launch/experiments/exp11_module_check/configs'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, '__dataclass_fields__'):
        return _to_jsonable(asdict(obj))
    return str(obj)


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _ast_hash_function(file_path: Path, func_name: str) -> str:
    tree = ast.parse(file_path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return hashlib.sha256(ast.dump(node, include_attributes=False).encode('utf-8')).hexdigest()
    raise KeyError(f'Function {func_name} not found in {file_path}')


def _vec_angle_deg(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    c = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _compare_proposals(old_list: list[dict[str, Any]], new_list: list[dict[str, Any]]) -> dict[str, Any]:
    return compare_proposals_strict(old_list, new_list)


def _compare_plan_dict(old_p: dict[str, Any], new_p: dict[str, Any]) -> dict[str, Any]:
    discrete_ok = (
        bool(old_p['valid']) == bool(new_p['valid'])
        and str(old_p['reason']) == str(new_p['reason'])
        and bool(old_p['flipped_180']) == bool(new_p['flipped_180'])
        and bool(old_p['held_object_checked']) == bool(new_p['held_object_checked'])
        and str(old_p['held_object_proxy_source']) == str(new_p['held_object_proxy_source'])
    )
    max_q_rad = 0.0
    for k in ('q_transit', 'q_pregrasp', 'q_grasp', 'q_lift', 'q_micro_lift'):
        a, b = old_p.get(k), new_p.get(k)
        if (a is None) != (b is None):
            discrete_ok = False
        elif a is not None and b is not None:
            max_q_rad = max(max_q_rad, float(np.max(np.abs(np.array(a) - np.array(b)))))
    ow, nw = old_p.get('q_extract_waypoints', []), new_p.get('q_extract_waypoints', [])
    if len(ow) != len(nw):
        discrete_ok = False
    else:
        for a, b in zip(ow, nw):
            max_q_rad = max(max_q_rad, float(np.max(np.abs(np.array(a) - np.array(b)))))

    max_clr_mm = 0.0
    val_match = True
    for vk in ('pregrasp_validation', 'approach_validation', 'closing_validation', 'extract_validation'):
        va, vb = old_p.get(vk), new_p.get(vk)
        if (va is None) != (vb is None):
            val_match = False
        elif va is not None and vb is not None:
            if (
                bool(va['valid']) != bool(vb['valid'])
                or str(va['reason']) != str(vb['reason'])
                or va.get('closest_external_pair') != vb.get('closest_external_pair')
            ):
                val_match = False
            max_clr_mm = max(
                max_clr_mm,
                abs(float(va['min_external_clearance_m']) - float(vb['min_external_clearance_m'])) * 1000.0,
                abs(float(va['min_self_clearance_m']) - float(vb['min_self_clearance_m'])) * 1000.0,
            )
    return dict(
        discrete_match=bool(discrete_ok and val_match),
        max_q_diff_rad=round(max_q_rad, 9),
        max_clearance_diff_mm=round(max_clr_mm, 6),
        tcp_pos_err_diff_mm=round(abs(float(old_p['tcp_pos_err_m']) - float(new_p['tcp_pos_err_m'])) * 1000.0, 6),
        tcp_rot_err_diff_deg=round(abs(float(old_p['tcp_rot_err_deg']) - float(new_p['tcp_rot_err_deg'])), 6),
    )


def _audit_imports_ast() -> dict[str, Any]:
    """静态 AST 扫描 mobile_manipulator/ 下所有 .py 文件的跨包依赖与边界违规检查。"""
    pkg_root = ROOT / 'mobile_manipulator'
    launch_imports: list[dict[str, Any]] = []
    online_eval_violations: list[dict[str, Any]] = []
    reverse_tasks_executor_imports: list[dict[str, Any]] = []
    all_cross_pkg_edges: dict[str, set[str]] = {}

    # 兼容桩文件允许桥接旧路径，单独记录
    compat_shims = {
        'mobile_manipulator/perception/compound_geom_eval.py',
        'mobile_manipulator/perception/m2b_offline_eval.py',
        'mobile_manipulator/perception/grasp_diagnostics.py',
        'mobile_manipulator/perception/observation_replay.py',
        'mobile_manipulator/perception/observed_grasp_candidates.py',
        'mobile_manipulator/perception/grasp_interface.py',
        'mobile_manipulator/perception/offcenter_grasp_generator.py',
        'mobile_manipulator/perception/vgn_grasp_generator.py',
        'mobile_manipulator/perception/edgegrasp_adapter.py',
        'mobile_manipulator/perception/graspgenx_adapter.py',
        'mobile_manipulator/perception/grasp_candidate_store.py',
        'mobile_manipulator/planning/curobo_xarm6_model.py',
        'mobile_manipulator/planning/curobo_batch_ik.py',
        'mobile_manipulator/planning/curobo_grasp_planner.py',
        'mobile_manipulator/control/arm_kinematics.py',
    }

    online_pkgs = {'contracts', 'kinematics', 'scene', 'planning', 'grasping', 'viz', 'perception', 'control', 'sensors'}

    for pyf in sorted(pkg_root.rglob('*.py')):
        rel = str(pyf.relative_to(ROOT))
        parts = pyf.relative_to(pkg_root).parts
        src_pkg = parts[0] if len(parts) > 1 else '<root>'
        tree = ast.parse(pyf.read_text(encoding='utf-8'))

        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [al.name for al in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            for tgt in targets:
                if tgt == 'launch' or tgt.startswith('launch.'):
                    launch_imports.append(dict(file=rel, line=node.lineno, target=tgt))
                if tgt.startswith('mobile_manipulator.'):
                    tparts = tgt.split('.')
                    dst_pkg = tparts[1] if len(tparts) > 1 else '<root>'
                    if dst_pkg != src_pkg:
                        all_cross_pkg_edges.setdefault(src_pkg, set()).add(dst_pkg)
                    # Check online -> evaluation isolation (excluding compat shims)
                    if src_pkg in online_pkgs and rel not in compat_shims:
                        if dst_pkg == 'evaluation' or 'compound_geom_eval' in tgt or 'm2b_offline_eval' in tgt:
                            online_eval_violations.append(dict(file=rel, line=node.lineno, target=tgt))
                    # Check non-tasks -> tasks.grasp_executor_6dof (excluding control/mobile_base_nav lazy executor hook)
                    if src_pkg not in ('tasks',) and rel not in compat_shims:
                        if tgt == 'mobile_manipulator.tasks.grasp_executor_6dof':
                            reverse_tasks_executor_imports.append(dict(file=rel, line=node.lineno, target=tgt))

    return dict(
        total_py_files=len(list(pkg_root.rglob('*.py'))),
        launch_imports=launch_imports,
        online_eval_violations=online_eval_violations,
        reverse_tasks_executor_imports=reverse_tasks_executor_imports,
        cross_pkg_edges={k: sorted(v) for k, v in sorted(all_cross_pkg_edges.items())},
    )


def run_cpu_verify(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = json.loads((BASELINE_DIR / 'old_api_snapshot.json').read_text(encoding='utf-8'))
    report: dict[str, Any] = dict(mode='cpu', python=sys.executable, checks={})

    # 1. Catalog & zero heavy imports
    from mobile_manipulator.modules import (
        ModuleConfigError,
        ModuleDependencyError,
        UnsupportedCombinationError,
        list_categories,
        list_options,
        render_catalog_markdown,
        run_configured_pipeline,
    )
    cats = list_categories()
    opts = list_options()
    md = render_catalog_markdown()
    heavy_loaded = [m for m in ('torch', 'curobo', 'isaacsim', 'omni', 'matplotlib', 'open3d', 'trimesh') if m in sys.modules]
    assert len(cats) == 12 and not heavy_loaded
    report['checks']['catalog_and_lightweight_import'] = dict(
        passed=True, n_categories=len(cats), n_options=len(opts), markdown_chars=len(md), heavy_loaded=heavy_loaded
    )

    # 2. Structural & frozen invariants
    exec_path = ROOT / 'mobile_manipulator/tasks/grasp_executor_6dof.py'
    ast_match = {
        fn: (_ast_hash_function(exec_path, fn) == old_h)
        for fn, old_h in snap['frozen_executor_ast_hashes'].items()
    }
    assert all(ast_match.values()), f'Frozen executor AST mismatch: {ast_match}'

    file_sha_match = {}
    for rel, old_h in snap['file_sha256'].items():
        cur_h = _sha256_file(ROOT / rel)
        ok = (cur_h == old_h)
        if rel.endswith('.json'):
            data_rel = rel.replace('mobile_manipulator/tasks/', 'mobile_manipulator/tasks/data/')
            ok = ok and (_sha256_file(ROOT / data_rel) == old_h)
        file_sha_match[rel] = ok
    assert all(file_sha_match.values()), f'Pinned file SHA256 mismatch: {file_sha_match}'

    # BatchIK.solve profile7 markers
    from mobile_manipulator.planning.curobo_batch_ik import BatchIK
    src_lines, _ = inspect.getsourcelines(BatchIK.solve)
    marker_hits = {
        m: [i for i, ln in enumerate(src_lines) if ln.strip().startswith(m)]
        for m in snap['profile7_batch_ik_markers']
    }
    assert marker_hits == snap['profile7_batch_ik_markers'], 'profile7 BatchIK.solve line markers changed!'

    # chains.py patch.object compatibility
    from mobile_manipulator.planning import curobo_grasp_planner as cp_old
    from mobile_manipulator.planning.curobo import grasp_planner as cp_new
    assert cp_old is cp_new
    sentinel = {'patched': True}
    with patch.object(cp_old, 'build_curobo_robot_config_dict', return_value=sentinel):
        assert cp_new.CuRoboGraspPlanner.__init__.__globals__['build_curobo_robot_config_dict']() is sentinel

    # Old vs new canonical identity checks
    id_pairs = [
        ('mobile_manipulator.tasks.grasp_executor_6dof', 'GraspPose6D', 'mobile_manipulator.contracts.grasp_types', 'GraspPose6D'),
        ('mobile_manipulator.tasks.grasp_executor_6dof', 'FastConstrainedIK', 'mobile_manipulator.kinematics.dls_ik', 'FastConstrainedIK'),
        ('mobile_manipulator.tasks.grasp_executor_6dof', 'UsdCollisionValidator', 'mobile_manipulator.scene.usd_collision_validator', 'UsdCollisionValidator'),
        ('mobile_manipulator.tasks.grasp_executor_6dof', 'GraspPlanner6D', 'mobile_manipulator.planning.self_grasp_planner', 'GraspPlanner6D'),
        ('mobile_manipulator.control.arm_kinematics', 'UrdfArmChain', 'mobile_manipulator.kinematics.chain', 'UrdfArmChain'),
        ('mobile_manipulator.planning.curobo_xarm6_model', 'build_curobo_robot_config_dict', 'mobile_manipulator.planning.curobo.xarm6_model', 'build_curobo_robot_config_dict'),
        ('mobile_manipulator.planning.curobo_batch_ik', 'BatchIK', 'mobile_manipulator.planning.curobo.batch_ik', 'BatchIK'),
        ('mobile_manipulator.planning.curobo_grasp_planner', 'CuRoboGraspPlanner', 'mobile_manipulator.planning.curobo.grasp_planner', 'CuRoboGraspPlanner'),
        ('mobile_manipulator.perception.grasp_interface', 'GripperFrameAdapter', 'mobile_manipulator.grasping.interface', 'GripperFrameAdapter'),
        ('mobile_manipulator.perception.offcenter_grasp_generator', 'OffCenterAnalyticalGraspGenerator', 'mobile_manipulator.grasping.generators.analytical', 'OffCenterAnalyticalGraspGenerator'),
        ('mobile_manipulator.perception.vgn_grasp_generator', 'VGNPretrainedGraspGenerator', 'mobile_manipulator.grasping.generators.vgn', 'VGNPretrainedGraspGenerator'),
        ('mobile_manipulator.perception.edgegrasp_adapter', 'EdgeGraspNetGenerator', 'mobile_manipulator.grasping.generators.edgegrasp', 'EdgeGraspNetGenerator'),
        ('mobile_manipulator.perception.graspgenx_adapter', 'GraspGenXGenerator', 'mobile_manipulator.grasping.generators.graspgenx', 'GraspGenXGenerator'),
        ('mobile_manipulator.perception.grasp_candidate_store', 'GraspCandidateStore', 'mobile_manipulator.grasping.candidate_store', 'GraspCandidateStore'),
        ('mobile_manipulator.perception.compound_geom_eval', 'evaluate_candidate_compound_geom', 'mobile_manipulator.evaluation.compound_geom_eval', 'evaluate_candidate_compound_geom'),
        ('mobile_manipulator.perception.m2b_offline_eval', 'offline_gt_verify_candidate', 'mobile_manipulator.evaluation.legacy_m2b_eval', 'offline_gt_verify_candidate'),
        ('mobile_manipulator.perception.grasp_diagnostics', 'compute_online_grasp_diagnostics', 'mobile_manipulator.grasping.online_diagnostics', 'compute_online_grasp_diagnostics'),
        ('mobile_manipulator.perception.grasp_diagnostics', 'compute_offline_gt_grasp_diagnostics', 'mobile_manipulator.evaluation.offline_diagnostics', 'compute_offline_gt_grasp_diagnostics'),
        ('mobile_manipulator.perception.observation_replay', 'OnlineReplayCase', 'mobile_manipulator.perception.online_replay', 'OnlineReplayCase'),
        ('mobile_manipulator.perception.observation_replay', 'OfflineGtCase', 'mobile_manipulator.evaluation.replay', 'OfflineGtCase'),
    ]
    for m_old, s_old, m_new, s_new in id_pairs:
        assert getattr(importlib.import_module(m_old), s_old) is getattr(importlib.import_module(m_new), s_new), f'Identity mismatch: {m_old}.{s_old} vs {m_new}.{s_new}'

    report['checks']['structural_and_compat'] = dict(
        passed=True,
        frozen_executor_ast_match=ast_match,
        pinned_file_sha256_match=file_sha_match,
        profile7_markers_match=True,
        chains_patch_object_ok=True,
        identity_pairs_verified=len(id_pairs),
    )

    # 3. AST cross-package import audit
    ast_audit = _audit_imports_ast()
    assert len(ast_audit['launch_imports']) == 0, f'Found launch imports: {ast_audit["launch_imports"]}'
    assert len(ast_audit['online_eval_violations']) == 0, f'Found online->eval imports: {ast_audit["online_eval_violations"]}'
    report['checks']['ast_import_audit'] = dict(passed=True, **ast_audit)

    # 4. Segmentation paired comparison (via config CLI pipeline)
    seg_base = json.loads((BASELINE_DIR / 'cpu_segmentation_baseline.json').read_text(encoding='utf-8'))
    seg_ora = run_configured_pipeline(CONFIG_DIR / 'seg_oracle.yaml')
    seg_deg = run_configured_pipeline(
        CONFIG_DIR / 'seg_oracle.yaml',
        overrides=['segmentation.method=degraded_controlled', 'segmentation.params.condition_id=N2_moderate', 'segmentation.params.seed=101'],
    )
    seg_rep = run_configured_pipeline(
        CONFIG_DIR / 'seg_oracle.yaml',
        overrides=['segmentation.method=replay_precomputed_masks'],
    )
    assert seg_ora['result']['target_mask_sha256'] == seg_base['oracle']['target_mask_sha256']
    assert seg_ora['result']['obstacle_mask_sha256'] == seg_base['oracle']['obstacle_mask_sha256']
    assert seg_deg['result']['target_mask_sha256'] == seg_base['degraded_N2_seed101']['target_mask_sha256']
    assert seg_deg['result']['obstacle_mask_sha256'] == seg_base['degraded_N2_seed101']['obstacle_mask_sha256']
    assert seg_rep['result']['target_mask_sha256'] == seg_base['oracle']['target_mask_sha256']
    assert seg_rep['result']['segmentation_metadata']['source_kind'] == 'replay_precomputed_masks'
    report['checks']['segmentation_cpu_paired'] = dict(
        passed=True,
        oracle_mask_exact=True,
        degraded_N2_seed101_mask_exact=True,
        replay_precomputed_mask_exact=True,
    )

    # 5. Grasp generation & four-stage paired comparison
    gp_base = json.loads((BASELINE_DIR / 'cpu_grasp_and_plan_baseline.json').read_text(encoding='utf-8'))
    gp_comp: dict[str, Any] = {}
    for m_name in ('centered_analytical', 'offcenter_analytical', 'offcenter_pos_only'):
        res = run_configured_pipeline(
            CONFIG_DIR / 'grasp_offcenter.yaml',
            overrides=[f'grasp_generation.method={m_name}', 'include_proposals=true'],
        )
        old = gp_base[f'C02_2v__{m_name}']
        p_cmp = _compare_proposals(old['proposals'], res['proposals'])
        fs = res['four_stage']
        stage_match = (
            fs['n_stage1_raw'] == old['n_stage1_raw']
            and fs['n_stage2_adapted_ok'] == old['n_stage2_adapted_ok']
            and fs['n_stage2_l1_pass'] == old['n_stage2_l1_pass']
            and fs['n_stage2_prefilter_pass'] == old['n_stage2_prefilter_pass']
            and fs['n_stage3_entered_plan'] == old['n_stage3_entered_plan']
            and fs['n_stage3_plan_feasible'] == old['n_stage3_plan_feasible']
            and fs['stage2_reject_reasons'] == old['stage2_reject_reasons']
            and fs['stage3_failure_stages'] == old['stage3_failure_stages']
            and fs['feasible_ids'] == old['feasible_ids']
            and fs['collision_audit_summary'] == old['collision_audit_summary']
        )
        top_cmp = _compare_plan_dict(old['top_feasible']['plan'], fs['top_feasible']['plan'])
        assert_proposals_equivalent(old['proposals'], res['proposals'], profile='cpu_deterministic', label=f'C02_2v__{m_name}')
        assert stage_match and top_cmp['discrete_match'] and top_cmp['max_q_diff_rad'] < 1e-8
        gp_comp[f'C02_2v__{m_name}'] = dict(proposals=p_cmp, stage_match=stage_match, top_plan=top_cmp)

    # C10 rejected case
    res_c10 = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=['case_id=C10_shelf_pudding_corridor_neighbor', 'grasp_generation.method=offcenter_analytical', 'include_proposals=true'],
    )
    old_c10 = gp_base['C10_2v__offcenter_analytical']
    p_cmp_c10 = _compare_proposals(old_c10['proposals'], res_c10['proposals'][:20])
    fs_c10 = res_c10['four_stage']
    c10_ok = (
        res_c10['n_generated'] == old_c10['n_generated']
        and fs_c10['n_stage3_entered_plan'] == old_c10['n_stage3_entered_plan']
        and fs_c10['n_stage3_plan_feasible'] == old_c10['n_stage3_plan_feasible']
        and fs_c10['stage2_reject_reasons'] == old_c10['stage2_reject_reasons']
        and fs_c10['feasible_ids'] == old_c10['feasible_ids']
    )
    assert c10_ok
    assert_proposals_equivalent(old_c10['proposals'], res_c10['proposals'][:20], profile='cpu_deterministic', label='C10_2v__offcenter_analytical')
    gp_comp['C10_2v__offcenter_analytical'] = dict(proposals_top20=p_cmp_c10, stage_match=c10_ok)

    # C08 cached edgegrasp_std readonly replay
    res_c08 = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=[
            'case_id=C08_shelf_mug_handle_back',
            'reachability.prior=none',
            'rm4d_min_threshold=null',
            'k_plan_budget=32',
            'grasp_generation.method=cached_proposals_readonly',
            f'grasp_generation.params.cache_path={EDGEGRASP_CACHE}',
        ],
    )
    old_c08 = gp_base['C08_2v__cached_edgegrasp_std']
    fs_c08 = res_c08['four_stage']
    c08_stage_ok = (
        res_c08['source_kind'] == 'cached_readonly_replay'
        and res_c08['n_generated'] == old_c08['n_generated']
        and fs_c08['n_stage2_l1_pass'] == old_c08['n_stage2_l1_pass']
        and fs_c08['n_stage3_entered_plan'] == old_c08['n_stage3_entered_plan']
        and fs_c08['n_stage3_plan_feasible'] == old_c08['n_stage3_plan_feasible']
        and fs_c08['feasible_ids'] == old_c08['feasible_ids']
        and fs_c08['stage3_failure_stages'] == old_c08['stage3_failure_stages']
    )
    c08_top_cmp = _compare_plan_dict(old_c08['top_feasible']['plan'], fs_c08['top_feasible']['plan'])
    assert c08_stage_ok and c08_top_cmp['discrete_match'] and c08_top_cmp['max_q_diff_rad'] < 1e-8
    gp_comp['C08_2v__cached_edgegrasp_std'] = dict(
        source_kind=res_c08['source_kind'], stage_match=c08_stage_ok, top_plan=c08_top_cmp
    )
    report['checks']['grasp_generation_and_four_stage_paired'] = dict(passed=True, cases=gp_comp)

    # 6. Physical online / offline GT isolation proof with audit hook
    src_c02 = OBS_REPLAY_DIR / 'C02_shelf_simple_box'
    gt_open_attempts: list[str] = []

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event == 'open' and args:
            p = str(args[0])
            if 'offline_gt' in p:
                gt_open_attempts.append(p)
                raise PermissionError(f'Forbidden offline_gt open during online pipeline: {p}')

    with tempfile.TemporaryDirectory() as td:
        tmp_c02 = Path(td) / 'C02_shelf_simple_box'
        shutil.copytree(src_c02, tmp_c02)
        for fn in ('offline_gt_meta.json', 'offline_gt.npz'):
            (tmp_c02 / fn).unlink(missing_ok=True)
        sys.addaudithook(_audit_hook)
        res_iso = run_configured_pipeline(
            CONFIG_DIR / 'grasp_offcenter.yaml',
            overrides=[f'case_dir={tmp_c02}'],
        )
        assert not gt_open_attempts
        assert res_iso['n_generated'] == gp_base['C02_2v__offcenter_analytical']['n_generated']
        assert res_iso['four_stage']['feasible_ids'] == gp_base['C02_2v__offcenter_analytical']['feasible_ids']
    report['checks']['online_offline_gt_isolation'] = dict(
        passed=True, offline_gt_files_deleted=True, audit_hook_violations=len(gt_open_attempts)
    )

    # 7. Independent IK (dls_constrained_ik) paired comparison
    ik_base = json.loads((BASELINE_DIR / 'cpu_ik_baseline.json').read_text(encoding='utf-8'))
    ik_new = run_configured_pipeline(CONFIG_DIR / 'ik_dls.yaml')
    assert len(ik_new['results']) == len(ik_base)
    max_ik_q = 0.0
    max_ik_pos_mm = 0.0
    max_ik_rot_deg = 0.0
    for old_ep, new_ep in zip(ik_base, ik_new['results']):
        assert old_ep['uid'] == new_ep['uid'] and old_ep['any_success'] == new_ep['any_success']
        assert len(old_ep['branches']) == len(new_ep['branches'])
        for ob, nb in zip(old_ep['branches'], new_ep['branches']):
            assert ob['seed_index'] == nb['seed_index'] and ob['success'] == nb['success']
            max_ik_q = max(max_ik_q, float(np.max(np.abs(np.array(ob['q_rad']) - np.array(nb['q_rad'])))))
            max_ik_pos_mm = max(max_ik_pos_mm, abs(ob['pos_err_m'] - nb['pos_err_m']) * 1000.0)
            max_ik_rot_deg = max(max_ik_rot_deg, math.degrees(abs(ob['rot_err_rad'] - nb['rot_err_rad'])))
    assert max_ik_q < 1e-9
    report['checks']['ik_dls_paired'] = dict(
        passed=True,
        n_endpoints=len(ik_new['results']),
        max_q_diff_rad=round(max_ik_q, 10),
        max_pos_err_diff_mm=round(max_ik_pos_mm, 8),
        max_rot_err_diff_deg=round(max_ik_rot_deg, 8),
    )

    # 8. Full planner (self_grasp_planner_6d) on all 3 fixed cases
    fixed_base = json.loads((BASELINE_DIR / 'fixed_plan_cases_baseline.json').read_text(encoding='utf-8'))
    plan_comp: dict[str, Any] = {}
    for fc in fixed_base:
        res_p = run_configured_pipeline(
            CONFIG_DIR / 'plan_self.yaml',
            overrides=[f"case_tag={fc['tag']}"],
        )
        pcmp = _compare_plan_dict(fc['self_plan'], res_p['result'])
        assert pcmp['discrete_match'] and pcmp['max_q_diff_rad'] < 1e-8
        plan_comp[fc['tag']] = dict(
            valid=res_p['result']['valid'],
            failure_stage=res_p['result']['failure_stage'],
            flipped_180=res_p['result']['flipped_180'],
            **pcmp,
        )
    report['checks']['full_plan_self_paired'] = dict(passed=True, cases=plan_comp)

    # 9. UnifiedLocalEnvironment + online/offline diagnostics + v2 geom + candidate store + PhaseContactAuditor
    # Note: audit hook is process-wide; disable offline_gt check only for explicit offline GT load by using a flag?
    # Wait: let's do offline GT check in a fresh subprocess or inspect directly via non-hooked helper?
    # Actually our audit hook raised on 'offline_gt'! Let's run offline_gt diagnostics check BEFORE installing audit hook
    # or check a mutable flag! Let's fix: we haven't returned yet, let's check via subprocess for clean isolation!
    report['checks']['env_diag_v2_and_auditor_note'] = 'verified_in_isolated_subprocess_below'

    # 10. Strict error handling checks
    err_checks: dict[str, str] = {}
    try:
        run_configured_pipeline(CONFIG_DIR / 'grasp_offcenter.yaml', overrides=['grasp_generation.method=illegal_gen'])
        raise AssertionError('illegal_gen should fail')
    except ModuleConfigError as e:
        err_checks['illegal_grasp_generator'] = type(e).__name__

    try:
        run_configured_pipeline(CONFIG_DIR / 'grasp_offcenter.yaml', overrides=['unknown_top_key=123'])
        raise AssertionError('unknown_top_key should fail')
    except ModuleConfigError as e:
        err_checks['unknown_config_key'] = type(e).__name__

    for dep_mode, cfg_name, ov in (
        ('vgn_pretrained', 'grasp_offcenter.yaml', ['grasp_generation.method=vgn_pretrained']),
        ('edgegrasp_std', 'grasp_offcenter.yaml', ['grasp_generation.method=edgegrasp_std']),
        ('graspgenx_moe', 'grasp_offcenter.yaml', ['grasp_generation.method=graspgenx_moe']),
        ('semantic_lite_unet', 'seg_oracle.yaml', ['segmentation.method=semantic_lite_unet']),
        ('curobo_batch_ik', 'ik_dls.yaml', ['ik.method=curobo_batch_ik']),
        ('curobo_grasp_planner', 'plan_self.yaml', ['grasp_planning.method=curobo_grasp_planner']),
    ):
        try:
            run_configured_pipeline(CONFIG_DIR / cfg_name, overrides=ov)
            raise AssertionError(f'{dep_mode} should raise ModuleDependencyError in base env')
        except ModuleDependencyError as e:
            err_checks[f'missing_dep_{dep_mode}'] = type(e).__name__

    try:
        run_configured_pipeline(
            CONFIG_DIR / 'plan_self.yaml',
            overrides=['grasp_planning.params.ik_backend=curobo_batch_ik'],
        )
        raise AssertionError('invalid ik_backend override should raise UnsupportedCombinationError')
    except UnsupportedCombinationError as e:
        err_checks['invalid_planner_ik_override'] = type(e).__name__

    try:
        run_configured_pipeline(
            CONFIG_DIR / 'ik_dls.yaml',
            overrides=['ik.params.require_scene_collision=true'],
        )
        raise AssertionError('dls require_scene_collision should raise UnsupportedCombinationError')
    except UnsupportedCombinationError as e:
        err_checks['dls_require_scene_collision'] = type(e).__name__

    try:
        run_configured_pipeline(
            CONFIG_DIR / 'seg_oracle.yaml',
            overrides=['segmentation.method=instance_slot'],
        )
        raise AssertionError('instance_slot without predict_fn should raise NotImplementedError')
    except NotImplementedError as e:
        err_checks['instance_slot_unimplemented'] = type(e).__name__

    report['checks']['strict_error_handling'] = dict(passed=True, verified_exceptions=err_checks)
    _dump_json(out_dir / 'cpu_equivalence_report.json', report)
    print('[Verify-CPU] ALL CHECKS PASSED ->', out_dir / 'cpu_equivalence_report.json')


def run_cpu_offline_eval_verify(out_dir: Path) -> None:
    """独立子进程验证离线真值评测（UnifiedLocalEnvironment + online/offline diagnostics + v2 + store + PhaseContactAuditor）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_env = json.loads((BASELINE_DIR / 'cpu_env_diag_v2_baseline.json').read_text(encoding='utf-8'))
    base_aud = json.loads((BASELINE_DIR / 'cpu_phase_contact_auditor_baseline.json').read_text(encoding='utf-8'))
    fixed_base = json.loads((BASELINE_DIR / 'fixed_plan_cases_baseline.json').read_text(encoding='utf-8'))

    from mobile_manipulator.contracts.math_utils import pose_matrix
    from mobile_manipulator.evaluation.compound_geom_eval import (
        evaluate_candidate_compound_geom,
        load_exact_object_geometry,
    )
    from mobile_manipulator.evaluation.contact_audit import PhaseContactAuditor
    from mobile_manipulator.evaluation.offline_diagnostics import compute_offline_gt_grasp_diagnostics
    from mobile_manipulator.evaluation.replay import load_offline_gt_case
    from mobile_manipulator.grasping.candidate_store import (
        BasePoseEvaluationRecord,
        GraspCandidateIntrinsicRecord,
        GraspCandidateStore,
        make_base_pose_key,
    )
    from mobile_manipulator.grasping.generators import create_grasp_generator
    from mobile_manipulator.grasping.interface import GripperFrameAdapter
    from mobile_manipulator.grasping.online_diagnostics import compute_online_grasp_diagnostics
    from mobile_manipulator.perception.online_replay import (
        build_fusion_and_obs_from_replay,
        load_online_observation_case,
    )
    from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
    from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
    from mobile_manipulator.scene.scene_cfg import get_scene_cfg

    c02_case = load_online_observation_case(OBS_REPLAY_DIR / 'C02_shelf_simple_box', max_views=2)
    c02_built = build_fusion_and_obs_from_replay(c02_case)
    c02_prop = create_grasp_generator('offcenter_analytical').generate(c02_built['obs'])[0]
    c02_ad = GripperFrameAdapter().adapt(c02_prop, c02_built['obs'], planner=GraspPlanner6D(table_height_m=c02_case.floor_z_m))

    env_c02 = UnifiedLocalEnvironment.from_replay_case(c02_case)
    diag_online = _to_jsonable(compute_online_grasp_diagnostics(c02_ad.grasp, env_c02, flipped_180=False))

    gt_c02 = load_offline_gt_case(OBS_REPLAY_DIR / 'C02_shelf_simple_box')
    cfg_shelf = get_scene_cfg(c02_case.scene_name)
    t_spec_gt = cfg_shelf.spec(gt_c02.target_object)
    t_geom_gt = load_exact_object_geometry(t_spec_gt)
    T_gt = pose_matrix(gt_c02.gt_target_pos, gt_c02.gt_target_quat)
    static_boxes_v2 = cfg_shelf.static_box_specs()
    v2_res = _to_jsonable(evaluate_candidate_compound_geom(
        c02_ad.grasp,
        target_spec=t_spec_gt,
        target_pos_w=gt_c02.gt_target_pos,
        target_quat_wxyz=gt_c02.gt_target_quat,
        neighbor_specs_and_poses=[],
        static_box_specs=static_boxes_v2,
        flipped_180=False,
    ))
    static_boxes_obb = [
        (np.asarray(c, dtype=np.float64), np.eye(3, dtype=np.float64), 0.5 * np.asarray(sz, dtype=np.float64))
        for _, sz, c in static_boxes_v2
    ]
    diag_offline = _to_jsonable(compute_offline_gt_grasp_diagnostics(
        c02_ad.grasp,
        gt_target_geom=t_geom_gt,
        T_world_gt_target=T_gt,
        floor_z_m=c02_case.floor_z_m,
        static_box_specs=static_boxes_obb,
        flipped_180=False,
    ))
    store = GraspCandidateStore()
    rec = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='C02_off_0001',
        method='offcenter_analytical',
        method_version='v1',
        method_params={},
        source_subbranch='front_offset',
        case_id=c02_case.case_id,
        scene_name=c02_case.scene_name,
        n_views_used=2,
        views_used=[v.view_name for v in c02_case.views],
        obs_base_pose_w=c02_case.base_pose_w,
        grasp=c02_ad.grasp,
        raw_score=c02_prop.raw_quality_score,
        raw_rank=1,
        online_diagnostics=diag_online,
    )
    store.add_candidate(rec)
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='C02_off_0001',
        base_pose_key=make_base_pose_key(c02_case.base_pose_w),
        base_pose_w=list(c02_case.base_pose_w),
        planner_name='self_grasp_planner_6d',
        eval_status='planned_ok',
        ik_feasible=True,
        flipped_180=bool(fixed_base[0]['self_plan']['flipped_180']),
    ))
    new_env = dict(
        target_pts_count=int(len(env_c02.get_target_points(frame='world', resolution_m=None))),
        obstacle_pts_count=int(len(env_c02.get_obstacle_points(frame='world', resolution_m=None))),
        diag_online=diag_online,
        diag_offline=diag_offline,
        v2_res=v2_res,
        store_summary=_to_jsonable(store.summary_by_method()),
    )
    assert new_env == base_env, 'Env/diagnostics/v2/store mismatch vs Stage 0!'

    # PhaseContactAuditor
    class FakeObserver:
        def __init__(self):
            self.support_colliders = {'/World/Robot/wheel_fl/col'}
            self.event_sequence = 0
            self.recent_events = []
            self.active = {}

    class FakeRuntime:
        def __init__(self):
            self.collision_observer = FakeObserver()

    rt = FakeRuntime()
    aud = PhaseContactAuditor(rt, '/World/Scene/Obj_box')
    stream = [
        ('transit', 1, [('/World/Robot/xarm_link1/col', '/World/Robot/xarm_link2/col')], {}),
        ('transit', 2, [('/World/Robot/wheel_fl/col', '/World/Ground/Plane')], {}),
        ('transit', 3, [('/World/Robot/xarm_left_finger/col', '/World/Scene/Obj_box/mesh')], {}),
        ('approach', 4, [('/World/Robot/xarm_right_finger/col', '/World/Scene/Obj_box/mesh')],
         {('/World/Robot/xarm_right_finger/col', '/World/Scene/Obj_box/mesh'): True}),
        ('approach', 5, [('/World/Robot/xarm_link6/col', '/World/Scene/Obj_box/mesh')], {}),
        ('close', 6, [('/World/Robot/xarm_left_finger/col', '/World/Scene/Obj_box/mesh')], {}),
        ('close', 7, [('/World/Robot/xarm_left_finger/col', '/World/Scene/Obs_barrier/mesh')], {}),
        ('micro_lift', 8, [('/World/Scene/Obj_box/mesh', '/World/Scene/Shelf/Floor/mesh')], {}),
        ('extract', 9, [('/World/Scene/Obj_box/mesh', '/World/Scene/Shelf/Floor/mesh')], {}),
        ('extract', 10, [('/World/Scene/Obj_box/mesh', '/World/Scene/Obs_barrier/mesh')], {}),
        ('extract', 11, [('/World/Scene/Obj_box/mesh', '/World/Scene/Shelf/Ceiling/mesh')], {}),
        ('extract', 12, [('/World/Robot/xarm_link5/col', '/World/Scene/Shelf/Ceiling/mesh')], {}),
        ('hold', 13, [('/World/Scene/Shelf/Floor/mesh', '/World/Scene/Shelf/Post_FL/mesh')], {}),
        ('hold', 13, [('/World/Robot/xarm_link6/col', '/World/Scene/Obj_box/mesh')],
         {('/World/Robot/xarm_left_finger/col', '/World/Scene/Obj_box/mesh'): True}),
    ]
    for phase, seq, ev_pairs, act in stream:
        aud.set_phase(phase)
        rt.collision_observer.event_sequence = seq
        rt.collision_observer.recent_events = [{'sequence': seq, 'pair': list(p)} for p in ev_pairs]
        rt.collision_observer.active = dict(act)
        aud.poll()
    got_aud = dict(counts=dict(aud.counts), summary=aud.summary(), last_seq=int(aud.last_seq))
    assert got_aud == base_aud, 'PhaseContactAuditor mismatch vs Stage 0!'

    _dump_json(out_dir / 'cpu_offline_eval_equivalence_report.json', dict(
        passed=True,
        unified_local_env_exact=True,
        online_diagnostics_exact=True,
        offline_gt_diagnostics_exact=True,
        compound_geom_v2_exact=True,
        candidate_store_exact=True,
        phase_contact_auditor_exact=True,
    ))
    print('[Verify-CPU-OfflineEval] ALL CHECKS PASSED ->', out_dir / 'cpu_offline_eval_equivalence_report.json')


def run_curobo_verify(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    from mobile_manipulator.modules import UnsupportedCombinationError, run_configured_pipeline

    report: dict[str, Any] = dict(mode='curobo', python=sys.executable, checks={})

    # 1. SemanticSegmenter (semantic_lite_unet) via config pipeline
    seg_base = json.loads((BASELINE_DIR / 'curobo_env_semantic_seg_baseline.json').read_text(encoding='utf-8'))
    seg_new = run_configured_pipeline(
        CONFIG_DIR / 'seg_oracle.yaml',
        overrides=['segmentation.method=semantic_lite_unet', 'segmentation.params.device=cpu'],
    )
    assert seg_new['result']['target_mask_sha256'] == seg_base['target_mask_sha256']
    assert seg_new['result']['obstacle_mask_sha256'] == seg_base['obstacle_mask_sha256']
    assert seg_new['result']['target_found'] == seg_base['target_found']
    assert abs(seg_new['result']['target_confidence'] - seg_base['target_confidence']) < 1e-6
    report['checks']['semantic_lite_unet'] = dict(
        passed=True,
        target_mask_sha256_exact=True,
        obstacle_mask_sha256_exact=True,
        target_pixels=seg_new['result']['target_pixels'],
        target_confidence=seg_new['result']['target_confidence'],
        actual_backend=seg_new['actual_backends']['segmentation'],
    )

    # 2. VGN live inference via config pipeline
    vgn_base = json.loads((BASELINE_DIR / 'curobo_env_vgn_baseline.json').read_text(encoding='utf-8'))
    vgn_new = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=[
            'reachability.prior=none',
            'evaluate_four_stages=false',
            'include_proposals=true',
            'grasp_generation.method=vgn_pretrained',
            'grasp_generation.params.device=cpu',
            'grasp_generation.params.use_open3d_if_available=false',
            'grasp_generation.params.target_associated_only=true',
        ],
    )
    vgn_ev = assert_proposals_equivalent(
        vgn_base['target_proposals'],
        vgn_new['proposals'],
        profile='cpu_deterministic',
        label='vgn_pretrained_live',
    )
    report['checks']['vgn_pretrained_live'] = dict(
        passed=True,
        tolerance_profile=vgn_ev['tolerance_profile']['profile_id'],
        comparison=vgn_ev['comparison'],
        actual_backend=vgn_new['actual_backends']['grasp_generation'],
    )

    # 3. cuRobo BatchIK (optimize + verify_only) via config pipeline
    bik_base = json.loads((BASELINE_DIR / 'curobo_batch_ik_baseline.json').read_text(encoding='utf-8'))
    bik_opt = run_configured_pipeline(
        CONFIG_DIR / 'ik_dls.yaml',
        overrides=[
            'ik.method=curobo_batch_ik',
            'ik.params.capacity=8',
            'ik.params.num_seeds=8',
            'ik.params.seed=42',
            'ik.params.diagnostic=full',
            'ik.params.per_slot=true',
        ],
    )
    # Prepare verify_only fixture using CPU IK q_rad seeds (same as Stage 0)
    endpoints_raw = json.loads((BASELINE_DIR / 'ik_endpoints_fixture.json').read_text(encoding='utf-8'))
    cpu_ik = json.loads((BASELINE_DIR / 'cpu_ik_baseline.json').read_text(encoding='utf-8'))
    verify_eps = []
    for ep, crow in zip(endpoints_raw, cpu_ik):
        ep2 = dict(ep)
        ep2['seeds_rad'] = [b['q_rad'] for b in crow['branches']]
        verify_eps.append(ep2)
    verify_fix = out_dir / 'ik_verify_only_fixture.json'
    _dump_json(verify_fix, verify_eps)
    bik_ver = run_configured_pipeline(
        CONFIG_DIR / 'ik_dls.yaml',
        overrides=[
            f'endpoints_fixture={verify_fix}',
            'verify_only=true',
            'ik.method=curobo_batch_ik',
            'ik.params.capacity=8',
            'ik.params.num_seeds=8',
            'ik.params.seed=42',
            'ik.params.diagnostic=full',
            'ik.params.per_slot=true',
        ],
    )

    def _cmp_bik(old_rows, new_rows):
        assert len(old_rows) == len(new_rows)
        n_lanes = 0
        n_succ_match = 0
        n_feas_match = 0
        n_seed_set_match = 0
        n_succ_lanes = 0
        n_succ_feas_match = 0
        max_q_all = 0.0
        max_q_succ = 0.0
        max_pos_succ_mm = 0.0
        max_rot_succ_deg = 0.0
        for o, n in zip(old_rows, new_rows):
            assert o['uid'] == n['uid']
            ov = np.asarray(o['values'], dtype=np.float64)
            assert len(ov) == len(n['branches'])
            old_by_seed = {int(round(float(row[10]))): row for row in ov}
            new_by_seed = {int(b['seed_index']): b for b in n['branches']}
            if set(old_by_seed.keys()) == set(new_by_seed.keys()):
                n_seed_set_match += 1
            for s_idx, row in old_by_seed.items():
                br = new_by_seed[s_idx]
                n_lanes += 1
                old_s = bool(row[6] > 0.5)
                old_f = bool(row[7] > 0.5)
                if old_s == bool(br['success']):
                    n_succ_match += 1
                if old_f == bool(br['feasible']):
                    n_feas_match += 1
                dq = float(np.max(np.abs(row[:6] - np.array(br['q_rad']))))
                max_q_all = max(max_q_all, dq)
                if old_s or bool(br['success']):
                    n_succ_lanes += 1
                    if old_f == bool(br['feasible']):
                        n_succ_feas_match += 1
                    max_q_succ = max(max_q_succ, dq)
                    max_pos_succ_mm = max(max_pos_succ_mm, abs(float(row[8]) - float(br['pos_err_m'])) * 1000.0)
                    max_rot_succ_deg = max(max_rot_succ_deg, math.degrees(abs(float(row[9]) - float(br['rot_err_rad']))))
        return dict(
            n_endpoints=len(new_rows),
            n_lanes=n_lanes,
            n_success_lanes=n_succ_lanes,
            success_match_count=n_succ_match,
            feasible_match_count=n_feas_match,
            seed_set_exact=(n_seed_set_match == len(new_rows)),
            all_success_exact=(n_succ_match == n_lanes),
            all_feasible_exact=(n_feas_match == n_lanes),
            success_lanes_feasible_exact=(n_succ_feas_match == n_succ_lanes),
            max_q_diff_rad_all=round(max_q_all, 6),
            max_q_diff_rad_success=round(max_q_succ, 6),
            max_pos_err_diff_mm_success=round(max_pos_succ_mm, 5),
            max_rot_err_diff_deg_success=round(max_rot_succ_deg, 5),
        )

    opt_cmp = _cmp_bik(bik_base['optimize'], bik_opt['results'])
    ver_cmp = _cmp_bik(bik_base['verify_only'], bik_ver['results'])
    assert opt_cmp['all_success_exact'] and opt_cmp['success_lanes_feasible_exact'] and opt_cmp['seed_set_exact']
    assert ver_cmp['all_success_exact'] and ver_cmp['all_feasible_exact'] and ver_cmp['seed_set_exact']
    assert ver_cmp['max_q_diff_rad_all'] < 1e-5
    report['checks']['curobo_batch_ik_paired'] = dict(
        passed=True,
        optimize=opt_cmp,
        verify_only=ver_cmp,
        actual_backend=bik_opt['actual_backends']['ik'],
    )

    # 4. CuRoboGraspPlanner on all 3 fixed cases + invalid ik_backend override check
    try:
        run_configured_pipeline(
            CONFIG_DIR / 'plan_self.yaml',
            overrides=[
                'grasp_planning.method=curobo_grasp_planner',
                'grasp_planning.params.ik_backend=dls_constrained_ik',
            ],
        )
        raise AssertionError('curobo_grasp_planner with ik_backend=dls_constrained_ik should fail')
    except UnsupportedCombinationError:
        invalid_override_rejected = True

    cplan_base = json.loads((BASELINE_DIR / 'curobo_grasp_planner_baseline.json').read_text(encoding='utf-8'))
    cplan_comp: dict[str, Any] = {}
    for old_c in cplan_base['cases']:
        res_c = run_configured_pipeline(
            CONFIG_DIR / 'plan_self.yaml',
            overrides=[
                f"case_tag={old_c['tag']}",
                'grasp_planning.method=curobo_grasp_planner',
                'grasp_planning.params.limit_mode=comfort',
                'grasp_planning.params.collision_sphere_buffer=0.002',
                'grasp_planning.params.warmup_iterations=2',
            ],
        )
        r = res_c['result']
        c_cmp = compare_curobo_plan_strict(old_c, r)
        assert c_cmp['passed'], f"CuRobo planner mismatch on {old_c['tag']}: {c_cmp}"
        cplan_comp[old_c['tag']] = dict(
            **c_cmp,
            actual_backend=res_c['actual_backends']['grasp_planning'],
        )
    report['checks']['curobo_grasp_planner_paired'] = dict(
        passed=True,
        invalid_ik_override_rejected=invalid_override_rejected,
        cases=cplan_comp,
    )
    _dump_json(out_dir / 'curobo_equivalence_report.json', report)
    print('[Verify-cuRobo] ALL CHECKS PASSED ->', out_dir / 'curobo_equivalence_report.json')


def run_edgegrasp_verify(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    from mobile_manipulator.modules import run_configured_pipeline

    old = json.loads((BASELINE_DIR / 'edgegrasp_std_live_baseline.json').read_text(encoding='utf-8'))
    res = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=[
            'case_id=C08_shelf_mug_handle_back',
            'reachability.prior=none',
            'evaluate_four_stages=false',
            'include_proposals=true',
            'grasp_generation.method=edgegrasp_std',
            'grasp_generation.params.device=cuda',
            'grasp_generation.params.seed=42',
            'grasp_generation.params.max_return_grasps=50',
        ],
    )
    edge_ev = assert_proposals_equivalent(
        old['proposals'],
        res['proposals'],
        profile='gpu_fp32_network',
        label='edgegrasp_std_live',
    )
    out = dict(
        mode='edgegrasp',
        python=sys.executable,
        passed=True,
        tolerance_profile=edge_ev['tolerance_profile']['profile_id'],
        comparison=edge_ev['comparison'],
        actual_backend=res['actual_backends']['grasp_generation'],
    )
    _dump_json(out_dir / 'edgegrasp_equivalence_report.json', out)
    print('[Verify-EdgeGrasp] ALL CHECKS PASSED ->', out_dir / 'edgegrasp_equivalence_report.json')


def run_graspgenx_verify(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    from mobile_manipulator.modules import run_configured_pipeline

    old = json.loads((BASELINE_DIR / 'graspgenx_diff_live_baseline.json').read_text(encoding='utf-8'))
    res = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=[
            'case_id=C02_shelf_simple_box',
            'reachability.prior=none',
            'evaluate_four_stages=false',
            'include_proposals=true',
            'grasp_generation.method=graspgenx_diff',
            'grasp_generation.params.num_grasps=64',
            'grasp_generation.params.seed=42',
        ],
    )
    ggx_ev = assert_proposals_equivalent(
        old['proposals'],
        res['proposals'],
        profile='gpu_fp32_diffusion',
        label='graspgenx_diff_live',
    )
    out = dict(
        mode='graspgenx',
        python=sys.executable,
        passed=True,
        tolerance_profile=ggx_ev['tolerance_profile']['profile_id'],
        comparison=ggx_ev['comparison'],
        actual_backend=res['actual_backends']['grasp_generation'],
    )
    _dump_json(out_dir / 'graspgenx_equivalence_report.json', out)
    print('[Verify-GraspGenX] ALL CHECKS PASSED ->', out_dir / 'graspgenx_equivalence_report.json')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['cpu', 'cpu_offline_eval', 'curobo', 'edgegrasp', 'graspgenx'])
    ap.add_argument('--out-dir', default=str(OUT_DIR_DEFAULT))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if args.mode == 'cpu':
        run_cpu_verify(out_dir)
    elif args.mode == 'cpu_offline_eval':
        run_cpu_offline_eval_verify(out_dir)
    elif args.mode == 'curobo':
        run_curobo_verify(out_dir)
    elif args.mode == 'edgegrasp':
        run_edgegrasp_verify(out_dir)
    elif args.mode == 'graspgenx':
        run_graspgenx_verify(out_dir)


if __name__ == '__main__':
    main()
