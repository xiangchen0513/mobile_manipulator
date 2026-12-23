"""exp13 任务 13A.3（勘误补强版）：只读追溯 exp06–exp11 对 pipeline / cached / online_replay 的实际使用与动态影响审计。

修正原则（回应独立评审反例）：
1. 严格分开统计三类事实，不再混为一谈：
   - (a) `source_call_sites`：源码 AST 扫描到的调用点（区分字面量一致、动态表达式无法仅靠 AST 证明、字面量越界错配）；
   - (b) `traceable_runs`：磁盘上实际可追溯的归档运行产物核验；
   - (c) `archive_field_completeness`：归档缓存/报告的必需溯源字段完整度（对旧 exp06 缓存缺失 `view_names` 明确标为
     `insufficient_records`，绝不把“未发现错配”直接推断为“所有历史结果已确认无影响”）；
2. 零硬编码结论：所有批次分类、`historical_errata_required`、`errata_recommendation` 与中文结论均由
   `evaluate_history_audit(...)` 根据输入记录动态计算；
3. 内置临时数据注入自检（`run_injection_sensitivity_tests`）：分别注入 1 条确认错配与 1 条记录不足，
   验证分类、汇总计数与勘误建议随输入真实翻转；
4. 禁止静默覆写已有 `--out` 文件。
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_EXPS = (
    'exp06_batch3',
    'exp07_batch4',
    'exp08_batch5',
    'exp09_batch6',
    'exp10_batch7',
    'exp11_module_check',
)
WATCH_SYMBOLS = (
    'run_configured_pipeline',
    'load_pipeline_config',
    'CachedProposalsGenerator',
    'cached_proposals_readonly',
    'load_online_observation_case',
    'build_fusion_and_obs_from_replay',
)
VALID_AUDIT_CATEGORIES = (
    'not_using_entry',
    'evidence_consistent',
    'confirmed_mismatch',
    'insufficient_records',
)


def _scan_script_calls(py_path: Path) -> dict[str, Any]:
    src = py_path.read_text(encoding='utf-8', errors='ignore')
    hits = [s for s in WATCH_SYMBOLS if s in src]
    if not hits:
        return {'uses_any': False, 'symbols': [], 'calls': []}

    calls: list[dict[str, Any]] = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = ''
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in ('load_online_observation_case', 'run_configured_pipeline', 'CachedProposalsGenerator'):
                kw_names = [kw.arg for kw in node.keywords if kw.arg is not None]
                kw_vals: dict[str, Any] = {}
                kw_is_literal: dict[str, bool] = {}
                for kw in node.keywords:
                    if kw.arg is not None:
                        try:
                            kw_vals[kw.arg] = ast.literal_eval(kw.value)
                            kw_is_literal[kw.arg] = True
                        except Exception:
                            kw_vals[kw.arg] = ast.unparse(kw.value) if hasattr(ast, 'unparse') else '<expr>'
                            kw_is_literal[kw.arg] = False
                calls.append({
                    'line': node.lineno,
                    'func': fn_name,
                    'n_args': len(node.args),
                    'keywords': kw_names,
                    'kw_preview': kw_vals,
                    'kw_is_literal': kw_is_literal,
                })
    return {'uses_any': True, 'symbols': hits, 'calls': calls}


def inspect_proposal_cache_archive(
    cache_path: Path,
    *,
    obs_meta_by_case: dict[str, dict[str, Any]],
    artifact_label: str | None = None,
) -> dict[str, Any]:
    """核验单个候选缓存 JSON 的 case_id、n_views、base_pose_w 与 view_names 完整度及一致性。"""
    payload = json.loads(cache_path.read_text(encoding='utf-8'))
    rows = [payload] if isinstance(payload, dict) else list(payload)

    mismatches: list[dict[str, Any]] = []
    missing_fields_counts: dict[str, int] = {
        'base_pose_w': 0,
        'view_names': 0,
        'method': 0,
    }
    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            mismatches.append({'entry_index': idx, 'issue': 'entry_not_dict'})
            continue
        cid = r.get('case_id')
        nv = r.get('n_views')
        if cid not in obs_meta_by_case:
            mismatches.append({'entry_index': idx, 'case_id': cid, 'issue': 'unknown_case_id'})
            continue
        om = obs_meta_by_case[cid]
        avail_views = [v['view_name'] for v in om.get('views', [])]
        if type(nv) is not int or nv <= 0 or nv > len(avail_views):
            mismatches.append({
                'entry_index': idx, 'case_id': cid, 'n_views': nv,
                'available_views': len(avail_views), 'issue': 'n_views_invalid_or_exceeds_available',
            })
        if 'method' not in r or r.get('method') is None:
            missing_fields_counts['method'] += 1

        bp = r.get('base_pose_w')
        if bp is None:
            missing_fields_counts['base_pose_w'] += 1
        else:
            ref_bp = om.get('base_pose_w', [])
            if len(bp) != 3 or len(ref_bp) != 3 or max(abs(float(a) - float(b)) for a, b in zip(bp, ref_bp)) > 1e-4:
                mismatches.append({
                    'entry_index': idx, 'case_id': cid, 'n_views': nv,
                    'issue': 'base_pose_w_mismatch', 'cache_bp': bp, 'obs_bp': ref_bp,
                })

        ev_views = r.get('view_names') if 'view_names' in r else r.get('views_used')
        if ev_views is None:
            missing_fields_counts['view_names'] += 1
        elif type(nv) is int and 0 < nv <= len(avail_views):
            expected_prefix = avail_views[:nv]
            if [str(x) for x in ev_views] != expected_prefix:
                mismatches.append({
                    'entry_index': idx, 'case_id': cid, 'n_views': nv,
                    'issue': 'view_names_order_mismatch',
                    'cache_views': list(ev_views), 'obs_views': expected_prefix,
                })

    if mismatches:
        status = 'confirmed_mismatch'
    elif any(v > 0 for v in missing_fields_counts.values()):
        status = 'insufficient_records'
    else:
        status = 'evidence_consistent'

    return {
        'artifact': artifact_label or str(cache_path),
        'kind': 'proposal_cache_archive',
        'n_entries': len(rows),
        'n_mismatches': len(mismatches),
        'mismatches_sample': mismatches[:5],
        'missing_provenance_fields': {k: v for k, v in missing_fields_counts.items() if v > 0},
        'verified_fields': [
            f for f in ('case_id', 'n_views', 'base_pose_w', 'view_names', 'method')
            if missing_fields_counts.get(f, 0) == 0
        ],
        'status': status,
    }


def inspect_exp11_report_archive(
    report_path: Path,
    *,
    expected_checks: list[tuple[str, list[str]]],
    artifact_label: str | None = None,
) -> dict[str, Any]:
    """核验 exp11 离线等价性报告：同时检查对照结论与输入溯源字段（provenance.view_names）是否落盘。"""
    data = json.loads(report_path.read_text(encoding='utf-8'))
    mismatches: list[str] = []
    missing_fields: list[str] = []

    for label, key_path in expected_checks:
        cur: Any = data
        found = True
        for k in key_path:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                found = False
                break
        if not found:
            missing_fields.append(f'missing_check:{label}')
        elif cur is not True:
            mismatches.append(f'failed_check:{label}={cur!r}')

    # Check whether report archived explicit view_names / provenance metadata (introduced in exp13!)
    has_archived_provenance = bool(
        isinstance(data.get('provenance'), dict)
        and isinstance((data.get('provenance') or {}).get('observation'), dict)
        and 'view_names' in (data.get('provenance') or {}).get('observation', {})
    )
    if not has_archived_provenance:
        missing_fields.append('archived_provenance_view_names_absent_pre_exp13_schema')

    if mismatches:
        status = 'confirmed_mismatch'
    elif missing_fields:
        status = 'insufficient_records'
    else:
        status = 'evidence_consistent'

    return {
        'artifact': artifact_label or str(report_path),
        'kind': 'traceable_run_report',
        'paired_equivalence_checks_passed': (len(mismatches) == 0 and not any(m.startswith('missing_check:') for m in missing_fields)),
        'has_archived_view_order_provenance': has_archived_provenance,
        'mismatches': mismatches,
        'missing_provenance_fields': missing_fields,
        'status': status,
    }


def evaluate_history_audit(batch_records: list[dict[str, Any]]) -> dict[str, Any]:
    """纯数据驱动的汇总与勘误决策器（零硬编码分类或结论）。"""
    evaluated_batches: list[dict[str, Any]] = []
    all_script_rows: list[dict[str, Any]] = []
    all_archive_rows: list[dict[str, Any]] = []

    for b in batch_records:
        scripts = list(b.get('source_call_sites', []))
        archives = list(b.get('traceable_runs_and_archives', []))
        all_script_rows.extend(scripts)
        all_archive_rows.extend(archives)

        used_scripts = [s for s in scripts if s['category'] != 'not_using_entry']
        all_active_statuses = [s['category'] for s in used_scripts] + [a['status'] for a in archives]

        if not used_scripts and not archives:
            b_cat = 'not_using_entry'
            b_reason = '该批次源码未调用目标入口，且无对应缓存/流水线归档记录。'
        elif 'confirmed_mismatch' in all_active_statuses:
            b_cat = 'confirmed_mismatch'
            n_m = sum(1 for st in all_active_statuses if st == 'confirmed_mismatch')
            b_reason = f'检出 {n_m} 项确认输入错配（来源或归档核验失败），需触发历史勘误。'
        elif 'insufficient_records' in all_active_statuses:
            b_cat = 'insufficient_records'
            n_i = sum(1 for st in all_active_statuses if st == 'insufficient_records')
            b_reason = (
                f'未检出确认错配，但存在 {n_i} 项溯源记录不足（如旧缓存缺少 view_names、动态表达式无运行落盘或旧报告缺 provenance），'
                '不能将其直接宣称为全部已证实无影响。'
            )
        else:
            b_cat = 'evidence_consistent'
            if archives:
                b_reason = '该批次全部目标入口调用点与可追溯归档字段均完整且一致。'
            else:
                b_reason = (
                    '该批次仅以默认全视角方式直接调用 load_online_observation_case（未传 max_views，'
                    '亦未调用 pipeline.py 或 cached_proposals_readonly），按静态调用结构不会触发四类入口错配；不涉及候选缓存归档。'
                )

        evaluated_batches.append({
            'exp_id': b['exp_id'],
            'total_py_scripts': len(scripts),
            'scripts_using_pipeline': sum(1 for s in scripts if 'run_configured_pipeline' in s.get('symbols', [])),
            'scripts_using_cached': sum(
                1 for s in scripts
                if 'cached_proposals_readonly' in s.get('symbols', []) or 'CachedProposalsGenerator' in s.get('symbols', [])
            ),
            'scripts_using_online_replay': sum(1 for s in scripts if 'load_online_observation_case' in s.get('symbols', [])),
            'n_traceable_archives_checked': len(archives),
            'batch_category': b_cat,
            'reason_zh': b_reason,
            'source_call_sites': scripts,
            'traceable_runs_and_archives': archives,
        })

    def _count_by(items: list[dict[str, Any]], key: str) -> dict[str, int]:
        return {c: sum(1 for x in items if x[key] == c) for c in VALID_AUDIT_CATEGORIES}

    batch_counts = _count_by(evaluated_batches, 'batch_category')
    script_counts = _count_by(all_script_rows, 'category')
    archive_counts = _count_by(all_archive_rows, 'status')

    confirmed_any = (
        batch_counts['confirmed_mismatch'] > 0
        or script_counts['confirmed_mismatch'] > 0
        or archive_counts['confirmed_mismatch'] > 0
    )
    insufficient_any = (
        batch_counts['insufficient_records'] > 0
        or script_counts['insufficient_records'] > 0
        or archive_counts['insufficient_records'] > 0
    )

    historical_errata_required = bool(confirmed_any)
    if confirmed_any:
        recommendation = 'errata_required_confirmed_mismatch'
        conclusion_zh = (
            f"检出确认输入错配（批次={batch_counts['confirmed_mismatch']}、"
            f"脚本={script_counts['confirmed_mismatch']}、归档={archive_counts['confirmed_mismatch']}），"
            '必须对受影响历史批次发布错配勘误。'
        )
    elif insufficient_any:
        recommendation = 'no_confirmed_mismatch_but_incomplete_archive_records'
        conclusion_zh = (
            f"在 {len(evaluated_batches)} 个审计批次中未检出确认错配（confirmed_mismatch=0），"
            f"但有 {batch_counts['insufficient_records']} 个批次存在归档溯源字段或动态调用记录不足"
            f"（脚本 insufficient={script_counts['insufficient_records']}、归档 insufficient={archive_counts['insufficient_records']}，"
            '例如 exp06 旧缓存缺 view_names 顺序、exp11 旧报告早于 provenance 落盘）；'
            '因此目前无需发错配勘误，但亦不得将“未发现错配”夸大为“全部历史结果已完全核证无影响”。'
        )
    else:
        recommendation = 'all_verified_consistent_no_errata_required'
        conclusion_zh = (
            f"全部 {len(evaluated_batches)} 个审计批次中目标入口调用点与归档记录均完整一致"
            '（confirmed_mismatch=0, insufficient_records=0），无需发布历史勘误。'
        )

    return {
        'batch_denominator': len(evaluated_batches),
        'batch_category_counts': batch_counts,
        'source_call_site_denominator': len(all_script_rows),
        'source_call_site_category_counts': script_counts,
        'traceable_archive_denominator': len(all_archive_rows),
        'traceable_archive_category_counts': archive_counts,
        'historical_errata_required': historical_errata_required,
        'unverifiable_archive_gaps_present': bool(insufficient_any),
        'errata_recommendation': recommendation,
        'conclusion_zh': conclusion_zh,
        'batches': evaluated_batches,
        'scripts_using_target_entries': [r for r in all_script_rows if r['category'] != 'not_using_entry'],
    }


def _load_obs_meta_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    obs_v1 = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
    mb_v1 = ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1'
    obs_map = {
        p.parent.name: json.loads(p.read_text(encoding='utf-8'))
        for p in sorted(obs_v1.glob('*/online_meta.json'))
    }
    mb_map = {
        p.parent.name: json.loads(p.read_text(encoding='utf-8'))
        for p in sorted(mb_v1.glob('*/online_meta.json'))
    }
    return obs_map, mb_map


def collect_repo_history_inputs() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    obs_map, mb_map = _load_obs_meta_maps()
    batch_inputs: list[dict[str, Any]] = []

    for exp in TARGET_EXPS:
        exp_dir = ROOT / 'launch/experiments' / exp
        py_files = sorted(exp_dir.rglob('*.py')) if exp_dir.exists() else []
        script_rows: list[dict[str, Any]] = []

        for py in py_files:
            rel = str(py.relative_to(ROOT))
            sc = _scan_script_calls(py)
            if not sc['uses_any']:
                script_rows.append({
                    'exp_id': exp,
                    'script': rel,
                    'category': 'not_using_entry',
                    'symbols': [],
                    'calls': [],
                    'reason_zh': '源码未引用目标入口。',
                })
                continue

            bad_calls = []
            dynamic_calls = []
            for c in sc['calls']:
                if c['func'] == 'load_online_observation_case':
                    if c['n_args'] > 1:
                        dynamic_calls.append(c)
                    elif 'max_views' in c['kw_preview']:
                        mv = c['kw_preview']['max_views']
                        if c['kw_is_literal'].get('max_views') and isinstance(mv, int) and mv > 2:
                            bad_calls.append(c)
                        elif not c['kw_is_literal'].get('max_views'):
                            dynamic_calls.append(c)
                elif c['func'] in ('run_configured_pipeline', 'CachedProposalsGenerator'):
                    # Pipeline/cached config dicts are typically assembled dynamically at runtime;
                    # static AST alone cannot prove all runtime inputs without traceable run logs.
                    dynamic_calls.append(c)

            if bad_calls:
                cat = 'confirmed_mismatch'
                reason = f'静态 AST 检出字面量 max_views > 2 的越界调用：{bad_calls}'
            elif dynamic_calls:
                cat = 'insufficient_records'
                reason = (
                    f'源码存在 {len(dynamic_calls)} 处动态参数调用（如变量传入 max_views 或配置字典调用 pipeline/cached），'
                    '仅靠静态源码无法证明全部运行期输入一致，须结合对应归档运行产物核验。'
                )
            else:
                cat = 'evidence_consistent'
                reason = '仅直接调用 load_online_observation_case 且未使用动态/越界 max_views。'

            script_rows.append({
                'exp_id': exp,
                'script': rel,
                'category': cat,
                'symbols': sc['symbols'],
                'calls': sc['calls'],
                'reason_zh': reason,
            })

        archives: list[dict[str, Any]] = []
        if exp == 'exp06_batch3':
            for cname in (
                'edgegrasp/edgegrasp_std_raw_proposals.json',
                'edgegrasp/vn_edgegrasp_raw_proposals.json',
                'graspgenx/graspgenx_moe_raw_proposals.json',
            ):
                cp = ROOT / 'generated/experiments/exp06_batch3' / cname
                archives.append(inspect_proposal_cache_archive(
                    cp, obs_meta_by_case=obs_map, artifact_label=str(cp.relative_to(ROOT))
                ))
        elif exp == 'exp11_module_check':
            r1 = ROOT / 'generated/experiments/exp11_module_check/20261222_post_refactor_verify/cpu_equivalence_report.json'
            archives.append(inspect_exp11_report_archive(
                r1,
                expected_checks=[
                    ('C08_2v_cached_stage_match', ['checks', 'grasp_generation_and_four_stage_paired', 'cases', 'C08_2v__cached_edgegrasp_std', 'stage_match']),
                    ('C02_2v_offcenter_stage_match', ['checks', 'grasp_generation_and_four_stage_paired', 'cases', 'C02_2v__offcenter_analytical', 'stage_match']),
                    ('C10_2v_offcenter_stage_match', ['checks', 'grasp_generation_and_four_stage_paired', 'cases', 'C10_2v__offcenter_analytical', 'stage_match']),
                    ('full_plan_self_paired', ['checks', 'full_plan_self_paired', 'passed']),
                ],
                artifact_label=str(r1.relative_to(ROOT)),
            ))
            r2 = ROOT / 'generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/round2_cpu_report.json'
            archives.append(inspect_exp11_report_archive(
                r2,
                expected_checks=[
                    ('cpu_proposals_strict_equivalence', ['checks', 'cpu_proposals_strict_equivalence', 'passed']),
                ],
                artifact_label=str(r2.relative_to(ROOT)),
            ))

        batch_inputs.append({
            'exp_id': exp,
            'source_call_sites': script_rows,
            'traceable_runs_and_archives': archives,
        })

    return batch_inputs, obs_map, mb_map


def run_injection_sensitivity_tests(obs_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """用临时数据分别注入 1 条确认错配与 1 条记录不足，证明审计程序动态改变分类、计数与勘误结论。"""
    c02_meta = obs_map['C02_shelf_simple_box']
    c02_views = [v['view_name'] for v in c02_meta['views']]
    c02_bp = list(c02_meta['base_pose_w'])

    with tempfile.TemporaryDirectory(prefix='exp13a_audit_inject_') as td:
        tdir = Path(td)
        # Clean synthetic baseline: complete provenance fields (case_id, n_views, base_pose_w, view_names, method)
        clean_cache = tdir / 'clean_cache.json'
        clean_entry = [{
            'case_id': 'C02_shelf_simple_box',
            'n_views': 2,
            'method': 'edgegrasp_std',
            'base_pose_w': c02_bp,
            'view_names': c02_views,
            'proposals': [],
        }]
        clean_cache.write_text(json.dumps(clean_entry), encoding='utf-8')
        clean_batch = [{
            'exp_id': 'synthetic_clean_batch',
            'source_call_sites': [{
                'exp_id': 'synthetic_clean_batch', 'script': 'synthetic/clean.py',
                'category': 'evidence_consistent', 'symbols': ['load_online_observation_case'], 'calls': [],
            }],
            'traceable_runs_and_archives': [
                inspect_proposal_cache_archive(clean_cache, obs_meta_by_case=obs_map, artifact_label='clean_cache.json')
            ],
        }]
        res_clean = evaluate_history_audit(clean_batch)
        assert res_clean['batch_category_counts']['evidence_consistent'] == 1
        assert res_clean['batch_category_counts']['confirmed_mismatch'] == 0
        assert res_clean['batch_category_counts']['insufficient_records'] == 0
        assert res_clean['historical_errata_required'] is False
        assert res_clean['errata_recommendation'] == 'all_verified_consistent_no_errata_required'

        # Injection 1: confirmed_mismatch (reversed view_names + shifted base_pose_w)
        mismatch_cache = tdir / 'injected_mismatch_cache.json'
        mism_entry = copy.deepcopy(clean_entry)
        mism_entry[0]['view_names'] = list(reversed(c02_views))
        mism_entry[0]['base_pose_w'] = [c02_bp[0], c02_bp[1] - 0.14, c02_bp[2]]
        mismatch_cache.write_text(json.dumps(mism_entry), encoding='utf-8')
        mism_batch = [{
            'exp_id': 'synthetic_clean_batch',
            'source_call_sites': clean_batch[0]['source_call_sites'],
            'traceable_runs_and_archives': [
                inspect_proposal_cache_archive(mismatch_cache, obs_meta_by_case=obs_map, artifact_label='injected_mismatch_cache.json')
            ],
        }]
        res_mismatch = evaluate_history_audit(mism_batch)
        assert res_mismatch['batch_category_counts']['confirmed_mismatch'] == 1
        assert res_mismatch['traceable_archive_category_counts']['confirmed_mismatch'] == 1
        assert res_mismatch['historical_errata_required'] is True
        assert res_mismatch['errata_recommendation'] == 'errata_required_confirmed_mismatch'

        # Injection 2: insufficient_records (remove view_names from cache!)
        insuff_cache = tdir / 'injected_insufficient_cache.json'
        insuff_entry = copy.deepcopy(clean_entry)
        del insuff_entry[0]['view_names']
        insuff_cache.write_text(json.dumps(insuff_entry), encoding='utf-8')
        insuff_batch = [{
            'exp_id': 'synthetic_clean_batch',
            'source_call_sites': clean_batch[0]['source_call_sites'],
            'traceable_runs_and_archives': [
                inspect_proposal_cache_archive(insuff_cache, obs_meta_by_case=obs_map, artifact_label='injected_insufficient_cache.json')
            ],
        }]
        res_insuff = evaluate_history_audit(insuff_batch)
        assert res_insuff['batch_category_counts']['insufficient_records'] == 1
        assert res_insuff['traceable_archive_category_counts']['insufficient_records'] == 1
        assert res_insuff['historical_errata_required'] is False
        assert res_insuff['unverifiable_archive_gaps_present'] is True
        assert res_insuff['errata_recommendation'] == 'no_confirmed_mismatch_but_incomplete_archive_records'

    return {
        'all_passed': True,
        'baseline_clean_synthetic': {
            'batch_category_counts': res_clean['batch_category_counts'],
            'archive_category_counts': res_clean['traceable_archive_category_counts'],
            'historical_errata_required': res_clean['historical_errata_required'],
            'errata_recommendation': res_clean['errata_recommendation'],
        },
        'injected_confirmed_mismatch': {
            'batch_category_counts': res_mismatch['batch_category_counts'],
            'archive_category_counts': res_mismatch['traceable_archive_category_counts'],
            'historical_errata_required': res_mismatch['historical_errata_required'],
            'errata_recommendation': res_mismatch['errata_recommendation'],
            'mismatches_detected': res_mismatch['batches'][0]['traceable_runs_and_archives'][0]['mismatches_sample'],
        },
        'injected_insufficient_records': {
            'batch_category_counts': res_insuff['batch_category_counts'],
            'archive_category_counts': res_insuff['traceable_archive_category_counts'],
            'historical_errata_required': res_insuff['historical_errata_required'],
            'unverifiable_archive_gaps_present': res_insuff['unverifiable_archive_gaps_present'],
            'errata_recommendation': res_insuff['errata_recommendation'],
            'missing_fields_detected': res_insuff['batches'][0]['traceable_runs_and_archives'][0]['missing_provenance_fields'],
        },
    }


def audit_exp06_to_exp11() -> dict[str, Any]:
    batch_inputs, obs_map, mb_map = collect_repo_history_inputs()
    evaluated = evaluate_history_audit(batch_inputs)
    sensitivity = run_injection_sensitivity_tests(obs_map)
    return {
        'schema': 'exp13a_history_audit_v2_dynamic',
        'scope': list(TARGET_EXPS),
        'obs_replay_v1_available_views': {k: len(v['views']) for k, v in obs_map.items()},
        'multibase_replay_v1_available_views': {k: len(v['views']) for k, v in mb_map.items()},
        **evaluated,
        'dynamic_injection_sensitivity_tests': sensitivity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing history audit output: {out_path}')
    res = audit_exp06_to_exp11()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13A.3 v2] Batch counts ({res["batch_denominator"]}):', res['batch_category_counts'])
    print(f'[13A.3 v2] Source call site counts ({res["source_call_site_denominator"]}):', res['source_call_site_category_counts'])
    print(f'[13A.3 v2] Archive counts ({res["traceable_archive_denominator"]}):', res['traceable_archive_category_counts'])
    print(f'[13A.3 v2] errata_required={res["historical_errata_required"]} | rec={res["errata_recommendation"]}')
    print(f'[13A.3 v2] Injection sensitivity passed: {res["dynamic_injection_sensitivity_tests"]["all_passed"]}')
    print(f'[13A.3 v2] Written -> {out_path}')


if __name__ == '__main__':
    main()
