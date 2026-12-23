"""exp11 第二轮独立补充验证脚本（实机只读接入 + 严格判据反例 + cuRobo 分段/OBB 小样本配对 + AST 解耦审计）。

严格遵守边界：
- 所有产物写入独立目录 `generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/`，
  绝不覆盖首轮 `20261222_post_refactor_verify/`、旧基准 `20261222_pre_refactor_baseline/` 或任何历史清单；
- 样例实机目录仅通过 `--real-capture-dir` 显式传入，不写入项目包依赖；
- 不启动 Isaac Sim、不连接硬件或启动 ROS 驱动。

用法（在仓库根目录）：
  python3 -B launch/experiments/exp11_module_check/verify_round2_supplement.py --mode cpu \
    --real-capture-dir ../curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames \
    --real-capture-dir ../curobo_mapping_demo/outputs/abc_20261203_181103/capture/frames

  PYTHONPATH=$PWD/third_party/curobo:$PWD $HOME/miniconda3/envs/env_curobo/bin/python -B \
    launch/experiments/exp11_module_check/verify_round2_supplement.py --mode curobo_small
"""
from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP11_DIR = Path(__file__).resolve().parent
for _p in (ROOT, EXP11_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from equivalence_checks import (
    PROPOSAL_TOLERANCE_PROFILES,
    assert_proposals_equivalent,
    compare_curobo_plan_strict,
    evaluate_proposal_equivalence,
)

BASELINE_DIR = ROOT / 'generated' / 'experiments' / 'exp11_module_check' / '20261222_pre_refactor_baseline'
ROUND1_DIR = ROOT / 'generated' / 'experiments' / 'exp11_module_check' / '20261222_post_refactor_verify'
ROUND2_DIR_DEFAULT = ROOT / 'generated' / 'experiments' / 'exp11_module_check' / '20261222_post_refactor_round2_verify'
CONFIG_DIR = EXP11_DIR / 'configs'

RESEARCH_DECOUPLED_PKGS = ('contracts', 'kinematics', 'planning', 'grasping', 'perception', 'evaluation', 'viz', 'modules')
ROS_ROOT_MODS = frozenset({'rclpy', 'rospy', 'rosbag', 'sensor_msgs', 'std_msgs', 'geometry_msgs', 'message_filters', 'tf2_ros'})
ISAAC_ROOT_MODS = frozenset({'isaaclab', 'isaacsim', 'omni', 'pxr', 'carb'})


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _audit_ros_isaac_decoupling() -> dict[str, Any]:
    """静态 AST 审计：核查核心研究包零强依赖 ROS/Isaac，且 real_io 保持 NUC 独立可解压特性。"""
    pkg_root = ROOT / 'mobile_manipulator'
    research_ros_violations: list[dict[str, Any]] = []
    research_ros_optional_guards: list[dict[str, Any]] = []
    research_isaac_violations: list[dict[str, Any]] = []
    real_io_coupling_violations: list[dict[str, Any]] = []

    def _collect_try_import_lines(tree: ast.AST) -> set[int]:
        guarded: set[int] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Try):
                handles_import_err = any(
                    h.type is None
                    or (isinstance(h.type, ast.Name) and h.type.id in ('ImportError', 'ModuleNotFoundError', 'Exception'))
                    for h in n.handlers
                )
                if handles_import_err:
                    for stmt in n.body:
                        for sub in ast.walk(stmt):
                            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                                guarded.add(sub.lineno)
        return guarded

    for pkg in RESEARCH_DECOUPLED_PKGS:
        pdir = pkg_root / pkg
        if not pdir.is_dir():
            continue
        for pyf in sorted(pdir.rglob('*.py')):
            rel = str(pyf.relative_to(ROOT))
            tree = ast.parse(pyf.read_text(encoding='utf-8'))
            guarded_lines = _collect_try_import_lines(tree)
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for m in mods:
                    root_m = m.split('.')[0]
                    if root_m in ROS_ROOT_MODS:
                        rec = {'file': rel, 'line': node.lineno, 'target': m}
                        if node.lineno in guarded_lines:
                            rec['note'] = 'optional try/except ImportError guard (not a runtime ROS dependency)'
                            research_ros_optional_guards.append(rec)
                        else:
                            research_ros_violations.append(rec)
                    if root_m in ISAAC_ROOT_MODS:
                        research_isaac_violations.append({'file': rel, 'line': node.lineno, 'target': m})

    # Audit real_io/ standalone property
    real_io_dir = pkg_root / 'real_io'
    real_io_files = sorted(real_io_dir.glob('*.py'))
    for pyf in real_io_files:
        rel = str(pyf.relative_to(ROOT))
        tree = ast.parse(pyf.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                root_m = m.split('.')[0]
                if root_m in ('mobile_manipulator', 'torch', 'curobo') or root_m in ISAAC_ROOT_MODS:
                    real_io_coupling_violations.append({'file': rel, 'line': node.lineno, 'target': m})

    return {
        'passed': (not research_ros_violations and not research_isaac_violations and not real_io_coupling_violations),
        'research_packages_audited': list(RESEARCH_DECOUPLED_PKGS),
        'real_io_files_audited': [p.name for p in real_io_files],
        'research_ros_violations': research_ros_violations,
        'research_ros_optional_guards': research_ros_optional_guards,
        'research_isaac_violations': research_isaac_violations,
        'real_io_coupling_violations': real_io_coupling_violations,
    }


def _rotate_vec_deg(vec: list[float], deg: float) -> list[float]:
    v = np.asarray(vec, dtype=np.float64)
    v = v / np.linalg.norm(v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    axis = np.cross(v, ref)
    axis = axis / np.linalg.norm(axis)
    orth = np.cross(axis, v)
    rad = math.radians(deg)
    return (math.cos(rad) * v + math.sin(rad) * orth).tolist()


def _run_proposal_counterexample_suite() -> dict[str, Any]:
    """用真实 Stage 0 基准数据构造 17 类等数量/异常反例，实证严格判据有效。"""
    ggx = json.loads((BASELINE_DIR / 'graspgenx_diff_live_baseline.json').read_text(encoding='utf-8'))['proposals']
    edge = json.loads((BASELINE_DIR / 'edgegrasp_std_live_baseline.json').read_text(encoding='utf-8'))['proposals']
    vgn = json.loads((BASELINE_DIR / 'curobo_env_vgn_baseline.json').read_text(encoding='utf-8'))['target_proposals']

    def _mutate(base, fn):
        m = copy.deepcopy(base)
        fn(m)
        assert len(m) == len(base)
        return m

    cases: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]], str]] = [
        ('ggx_pos_shift_0p5mm', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[10]['grasp_center'].__setitem__(0, m[10]['grasp_center'][0] + 0.0005)), 'max_pos_diff_mm'),
        ('ggx_order_swap', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: (m.__setitem__(0, ggx[1]), m.__setitem__(1, ggx[0]))), 'ids_or_order_mismatch'),
        ('ggx_id_rename', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[5].__setitem__('candidate_id', 'wrong_id')), 'ids_or_order_mismatch'),
        ('ggx_approach_rot_0p5deg', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[3].__setitem__('approach_dir', _rotate_vec_deg(m[3]['approach_dir'], 0.5))), 'max_approach_diff_deg'),
        ('ggx_closing_rot_0p5deg', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[7].__setitem__('closing_dir', _rotate_vec_deg(m[7]['closing_dir'], 0.5))), 'max_closing_diff_deg'),
        ('ggx_width_shift_0p5mm', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[2].__setitem__('predicted_width_m', m[2]['predicted_width_m'] + 0.0005)), 'max_width_diff_mm'),
        ('ggx_score_shift_0p01', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[4].__setitem__('raw_quality_score', m[4]['raw_quality_score'] - 0.01)), 'max_score_diff'),
        ('ggx_optional_missing_grasp_depth', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[6].__setitem__('grasp_depth_m', None)), 'optional_field_presence_mismatch'),
        ('ggx_optional_extra_preopen', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[8].__setitem__('pregrasp_opening_m', 0.05)), 'optional_field_presence_mismatch'),
        ('ggx_nan_in_center', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[9]['grasp_center'].__setitem__(2, float('nan'))), 'nonfinite_or_degenerate_values'),
        ('ggx_inf_in_score', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[11].__setitem__('raw_quality_score', float('inf'))), 'nonfinite_or_degenerate_values'),
        ('ggx_zero_norm_approach', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[12].__setitem__('approach_dir', [0.0, 0.0, 0.0])), 'nonfinite_or_degenerate_values'),
        ('ggx_convention_mismatch', 'gpu_fp32_diffusion', ggx, _mutate(ggx, lambda m: m[0].__setitem__('gripper_convention', 'platform_xarm_parallel')), 'meta_field_mismatch'),
        ('edge_optional_extra_tcp_offset', 'gpu_fp32_network', edge, _mutate(edge, lambda m: m[0].__setitem__('tcp_offset_z_m', 0.055)), 'optional_field_presence_mismatch'),
        ('edge_closing_rot_0p2deg', 'gpu_fp32_network', edge, _mutate(edge, lambda m: m[15].__setitem__('closing_dir', _rotate_vec_deg(m[15]['closing_dir'], 0.2))), 'max_closing_diff_deg'),
        ('vgn_pos_shift_0p01mm', 'cpu_deterministic', vgn, _mutate(vgn, lambda m: m[0]['grasp_center'].__setitem__(0, m[0]['grasp_center'][0] + 1e-5)), 'max_pos_diff_mm'),
        ('vgn_nan_width', 'cpu_deterministic', vgn, _mutate(vgn, lambda m: m[0].__setitem__('predicted_width_m', float('nan'))), 'nonfinite_or_degenerate_values'),
    ]

    results = []
    for name, prof, old_l, bad_l, expected_prefix in cases:
        ev = evaluate_proposal_equivalence(old_l, bad_l, profile=prof)
        caught = (not ev['passed']) and any(r.startswith(expected_prefix) for r in ev['reasons'])
        assert caught, f'Counterexample {name} was NOT caught as expected ({expected_prefix}): {ev}'
        results.append({
            'case': name,
            'profile': prof,
            'equal_count': len(old_l) == len(bad_l),
            'caught_as_expected': caught,
            'expected_prefix': expected_prefix,
            'actual_reasons': ev['reasons'],
        })

    # Also audit Round 1 saved numerical comparisons against the new tolerance thresholds
    round1_audit: dict[str, Any] = {}
    for key, r1_file, path_in_json, prof_id in (
        ('vgn_pretrained_live', 'curobo_equivalence_report.json', ('checks', 'vgn_pretrained_live', 'comparison'), 'cpu_deterministic'),
        ('edgegrasp_std_live', 'edgegrasp_equivalence_report.json', ('comparison',), 'gpu_fp32_network'),
        ('graspgenx_diff_live', 'graspgenx_equivalence_report.json', ('comparison',), 'gpu_fp32_diffusion'),
    ):
        d = json.loads((ROUND1_DIR / r1_file).read_text(encoding='utf-8'))
        for seg in path_in_json:
            d = d[seg]
        spec = PROPOSAL_TOLERANCE_PROFILES[prof_id]
        within = (
            bool(d['same_count'])
            and bool(d['same_ids_and_order'])
            and float(d['max_pos_diff_mm']) <= spec.pos_mm
            and float(d['max_approach_diff_deg']) <= spec.approach_deg
            and float(d['max_closing_diff_deg']) <= spec.closing_deg
            and float(d['max_width_diff_mm']) <= spec.width_mm
            and float(d['max_score_diff']) <= spec.score_abs
            and float(d['max_preopen_diff_mm']) <= spec.optional_mm
            and float(d['max_tcp_offset_diff_mm']) <= spec.optional_mm
            and float(d['max_extract_clear_x_diff_mm']) <= spec.optional_mm
        )
        assert within, f'Round 1 saved metrics for {key} exceeded {prof_id}: {d}'
        round1_audit[key] = {
            'profile': prof_id,
            'round1_recorded_metrics_within_new_tolerances': within,
            'round1_recorded_metrics': d,
            'round1_gaps_addressed_in_code': [
                'all_finite (NaN/Inf & zero-norm vector check)',
                'optional_presence_exact (grasp_depth_m / pregrasp_opening_m / tcp_offset_z_m / extract_clear_x_m / raw_quality_score)',
                'max_grasp_depth_diff_mm',
                'meta_fields_exact (source_method / frame_id / units / gripper_convention)',
            ],
        }

    return {
        'passed': True,
        'tolerance_profiles': {k: asdict(v) for k, v in PROPOSAL_TOLERANCE_PROFILES.items()},
        'counterexamples_tested': len(results),
        'counterexamples_all_caught': all(r['caught_as_expected'] for r in results),
        'counterexamples': results,
        'round1_saved_metrics_audit': round1_audit,
    }


def _run_cpu_mode(out_dir: Path, real_dirs: list[Path]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    from mobile_manipulator.modules import (
        UnsupportedCombinationError,
        get_option,
        list_categories,
        list_options,
        run_configured_pipeline,
    )
    from mobile_manipulator.perception.real_replay import (
        inspect_real_capture_dir,
        require_real_observation_for_stage,
    )
    from mobile_manipulator.scene.inputs import OBSERVATION_SOURCE_IDS

    report: dict[str, Any] = {
        'mode': 'round2_cpu',
        'python': sys.executable,
        'checks': {},
    }

    # 1. AST decoupling audit (zero ROS/Isaac in research packages, real_io standalone)
    decouple = _audit_ros_isaac_decoupling()
    assert decouple['passed'], f'AST decoupling violation: {decouple}'
    report['checks']['ast_ros_isaac_decoupling'] = decouple

    # 2. Catalog & 4 observation sources check
    cats = list_categories()
    opts = list_options()
    nuc_opt = get_option('real_nuc_static_capture')
    rep_opt = get_option('real_rgbd_replay')
    assert OBSERVATION_SOURCE_IDS == ('sim_online_capture', 'sim_data_replay', 'real_online_capture', 'real_data_replay')
    assert nuc_opt.availability == 'standalone_only' and nuc_opt.verification_status == 'unverified'
    assert rep_opt.availability == 'readonly_replay' and rep_opt.verification_status == 'verified_base_env'
    report['checks']['catalog_and_four_sources'] = {
        'passed': True,
        'n_categories': len(cats),
        'n_options': len(opts),
        'observation_source_ids': list(OBSERVATION_SOURCE_IDS),
        'real_nuc_static_capture': {'availability': nuc_opt.availability, 'verification_status': nuc_opt.verification_status, 'extra': nuc_opt.extra},
        'real_rgbd_replay': {'availability': rep_opt.availability, 'verification_status': rep_opt.verification_status, 'extra': rep_opt.extra},
    }

    # 3. Real capture directories explicitly provided via CLI
    real_results: dict[str, Any] = {}
    for rdir in real_dirs:
        ins, _, xyz, _ = inspect_real_capture_dir(rdir, frame_index=0, source_label='real_data_replay')
        blocked_enforced = {}
        for stg in ('stationary_arm_feedback_inspection', 'world_frame_multiview_fusion', 'grasp_generation_in_world', 'kinematics_and_motion_planning'):
            try:
                require_real_observation_for_stage(ins, stg)
                raise AssertionError(f'{stg} should be blocked for camera-only real capture')
            except UnsupportedCombinationError:
                blocked_enforced[stg] = True
        real_results[rdir.parent.parent.name if rdir.name == 'frames' else rdir.name] = {
            'capture_dir': str(rdir.resolve()),
            'schema': ins.schema,
            'frame_count': ins.frame_count,
            'optical_frame': ins.optical_frame,
            'calibration_id': ins.calibration_id,
            'session_id': ins.session_id,
            'valid_depth_fraction_median': ins.valid_depth_fraction_median,
            'sync_delta_ms_max': ins.sync_delta_ms_max,
            'point_count_f0000': int(len(xyz)),
            'depth_percentiles_m': ins.depth_percentiles_m,
            'optical_depth_repeatability': ins.optical_depth_repeatability,
            'arm_feedback_present': ins.arm_feedback_present,
            'blocked_stages_enforced': blocked_enforced,
        }
    report['checks']['real_capture_dirs_verified'] = {'passed': True, 'captures': real_results}

    # 4. Strict proposal equivalence on CPU live proposals + 17 synthetic counterexamples + Round 1 saved audit
    gp_base = json.loads((BASELINE_DIR / 'cpu_grasp_and_plan_baseline.json').read_text(encoding='utf-8'))
    cpu_strict: dict[str, Any] = {}
    for m_name in ('centered_analytical', 'offcenter_analytical', 'offcenter_pos_only'):
        res = run_configured_pipeline(
            CONFIG_DIR / 'grasp_offcenter.yaml',
            overrides=[f'grasp_generation.method={m_name}', 'include_proposals=true', 'evaluate_four_stages=false'],
        )
        ev = assert_proposals_equivalent(
            gp_base[f'C02_2v__{m_name}']['proposals'],
            res['proposals'],
            profile='cpu_deterministic',
            label=f'C02_2v__{m_name}',
        )
        cpu_strict[f'C02_2v__{m_name}'] = ev['comparison']

    report['checks']['cpu_proposals_strict_equivalence'] = {'passed': True, 'cases': cpu_strict}
    report['checks']['proposal_counterexamples_and_round1_audit'] = _run_proposal_counterexample_suite()

    _dump_json(out_dir / 'round2_cpu_report.json', report)
    print('[Verify-Round2-CPU] ALL CHECKS PASSED ->', out_dir / 'round2_cpu_report.json')


def _run_curobo_small_mode(out_dir: Path) -> None:
    """小样本 env_curobo 配对补强：仅测 cuRobo Planner 3 例（分段端点/长度/状态/4 阶段 OBB）+ VGN CPU 1 例严格判据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    from mobile_manipulator.modules import run_configured_pipeline

    report: dict[str, Any] = {
        'mode': 'round2_curobo_small',
        'python': sys.executable,
        'checks': {},
    }

    # 1. VGN CPU strict full-field check (all_finite + optional_presence_exact + meta_fields_exact + dual-axis)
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
        label='vgn_pretrained_live_strict',
    )
    report['checks']['vgn_pretrained_strict'] = {
        'passed': True,
        'tolerance_profile': vgn_ev['tolerance_profile']['profile_id'],
        'comparison': vgn_ev['comparison'],
        'actual_backend': vgn_new['actual_backends']['grasp_generation'],
    }

    # 2. cuRobo GraspPlanner 3 fixed cases: full Stage-0 field pairing
    cplan_base = json.loads((BASELINE_DIR / 'curobo_grasp_planner_baseline.json').read_text(encoding='utf-8'))
    paired_cases: dict[str, Any] = {}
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
        cmp_res = compare_curobo_plan_strict(old_c, res_c['result'])
        assert cmp_res['passed'], f"cuRobo detailed pairing failed on {old_c['tag']}: {cmp_res}"
        paired_cases[old_c['tag']] = {
            **cmp_res,
            'actual_backend': res_c['actual_backends']['grasp_planning'],
        }

    report['checks']['curobo_grasp_planner_detailed_pairing'] = {
        'passed': True,
        'cases': paired_cases,
    }
    _dump_json(out_dir / 'round2_curobo_small_report.json', report)
    print('[Verify-Round2-cuRobo-Small] ALL CHECKS PASSED ->', out_dir / 'round2_curobo_small_report.json')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=['cpu', 'curobo_small'])
    ap.add_argument('--out-dir', default=str(ROUND2_DIR_DEFAULT))
    ap.add_argument('--real-capture-dir', action='append', default=[], help='显式传入实机采集目录（可重复）')
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if args.mode == 'cpu':
        _run_cpu_mode(out_dir, [Path(p) for p in args.real_capture_dir])
    elif args.mode == 'curobo_small':
        _run_curobo_small_mode(out_dir)


if __name__ == '__main__':
    main()
