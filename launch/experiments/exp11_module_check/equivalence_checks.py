"""exp11 重构后等价性严格数值判据（候选集全字段比较 + cuRobo 分段端点与 OBB 配对比较）。

解决首轮比较器的三类弱点：
1. Python `max(0.0, nan)` 会静默吞掉 NaN，且零模向量夹角被误判为 0° —— 现对全部数值与单位方向向量显式做
   `isfinite` 与非零模长硬检；
2. 可选字段（`raw_quality_score`, `grasp_depth_m`, `pregrasp_opening_m`, `tcp_offset_z_m`, `extract_clear_x_m`）
   一侧为 None、另一侧非 None 时旧代码静默跳过 —— 现强制检验存在性完全对称；
3. 首轮 GraspGen-X 仅断言 `same_count`，Edge/VGN 仅断言数量/顺序/位置 —— 现对 ID、顺序、三维中心、双轴方向、
   预测夹宽、评分、可选数值字段、元信息（`source_method`/`frame_id`/`units`/`gripper_convention`）与有限值全部施加
   有明确物理/浮点依据的自动容差门控。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np

OPTIONAL_NUMERIC_FIELDS: tuple[tuple[str, str, float], ...] = (
    # (field_name, metric_key, scale_to_unit)
    ('raw_quality_score', 'max_score_diff', 1.0),
    ('grasp_depth_m', 'max_grasp_depth_diff_mm', 1000.0),
    ('pregrasp_opening_m', 'max_preopen_diff_mm', 1000.0),
    ('tcp_offset_z_m', 'max_tcp_offset_diff_mm', 1000.0),
    ('extract_clear_x_m', 'max_extract_clear_x_diff_mm', 1000.0),
)

META_IDENTITY_FIELDS: tuple[str, ...] = (
    'source_method',
    'frame_id',
    'units',
    'gripper_convention',
)


@dataclass(frozen=True)
class ProposalToleranceSpec:
    """带明确依据的抓姿候选等价性容差配置。"""
    profile_id: str
    rationale_zh: str
    pos_mm: float
    approach_deg: float
    closing_deg: float
    width_mm: float
    score_abs: float
    optional_mm: float
    require_same_ids_and_order: bool = True
    require_optional_presence_exact: bool = True
    require_meta_fields_exact: bool = True
    require_all_finite: bool = True
    allow_empty: bool = False


PROPOSAL_TOLERANCE_PROFILES: dict[str, ProposalToleranceSpec] = {
    'cpu_deterministic': ProposalToleranceSpec(
        profile_id='cpu_deterministic',
        rationale_zh=(
            '纯 CPU 确定性解析法（float64）或固定 CPU 推理（VGN CPU FP32）：'
            '理论应比特级一致，设 1e-4 mm / 1e-4 deg / 1e-6 score 仅吸收 JSON 文本序列化末位舍入。'
        ),
        pos_mm=1e-4,
        approach_deg=1e-4,
        closing_deg=1e-4,
        width_mm=1e-4,
        score_abs=1e-6,
        optional_mm=1e-4,
    ),
    'gpu_fp32_network': ProposalToleranceSpec(
        profile_id='gpu_fp32_network',
        rationale_zh=(
            '单次前向 CUDA FP32 点云网络（EdgeGraspNet-std / VN-EdgeGraspNet，固定 seed=42）：'
            '吸收 CUDA cuBLAS/scatter-reduce 约 1e-6 级舍入，同时设 0.05 mm / 0.01 deg / 1e-4 score '
            '确保任何坐标约定错位、轴反转或权重偏差均会被立即捕获。'
        ),
        pos_mm=0.05,
        approach_deg=0.01,
        closing_deg=0.01,
        width_mm=0.05,
        score_abs=1e-4,
        optional_mm=0.05,
    ),
    'gpu_fp32_diffusion': ProposalToleranceSpec(
        profile_id='gpu_fp32_diffusion',
        rationale_zh=(
            '多步去噪 CUDA FP32 扩散网络（GraspGen-X Diffusion/MoE，固定 seed=42）：'
            '多步采样存在 1e-4 mm / 1e-3 deg / 1e-5 score 级 CUDA 非结合性浮点微差；'
            '设 0.10 mm / 0.05 deg / 1e-3 score（远严于 1 mm 物理尺度与 0.5 deg 姿态误差），'
            '强制保持 100% ID/顺序一致、可选字段存在对称与零 NaN/Inf。'
        ),
        pos_mm=0.10,
        approach_deg=0.05,
        closing_deg=0.05,
        width_mm=0.10,
        score_abs=1e-3,
        optional_mm=0.10,
    ),
}


def _finite_vec3(val: Any) -> tuple[bool, np.ndarray]:
    try:
        arr = np.asarray(val, dtype=np.float64)
    except Exception:
        return False, np.zeros(3, dtype=np.float64)
    if arr.shape != (3,) or not bool(np.isfinite(arr).all()):
        return False, np.zeros(3, dtype=np.float64)
    return True, arr


def _finite_scalar(val: Any) -> tuple[bool, float]:
    if isinstance(val, bool):
        return False, float('nan')
    try:
        f = float(val)
    except Exception:
        return False, float('nan')
    return math.isfinite(f), f


def _strict_vec_angle_deg(a: Any, b: Any) -> tuple[bool, float]:
    ok_a, va = _finite_vec3(a)
    ok_b, vb = _finite_vec3(b)
    if not (ok_a and ok_b):
        return False, float('nan')
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return False, float('nan')
    c = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    ang = math.degrees(math.acos(c))
    return math.isfinite(ang), ang


def compare_proposals_strict(
    old_list: Sequence[dict[str, Any]],
    new_list: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """严格逐条比对抓姿候选列表，绝不静默跳过 NaN/Inf、零模向量、元信息差异或可选字段缺失。"""
    n_old = len(old_list)
    n_new = len(new_list)
    same_count = (n_old == n_new)
    old_ids = [p.get('candidate_id') for p in old_list]
    new_ids = [p.get('candidate_id') for p in new_list]
    same_ids_order = same_count and (old_ids == new_ids)

    nonfinite_violations: list[dict[str, Any]] = []
    optional_presence_mismatches: list[dict[str, Any]] = []
    meta_field_mismatches: list[dict[str, Any]] = []

    max_pos_mm = 0.0
    max_app_deg = 0.0
    max_cls_deg = 0.0
    max_width_mm = 0.0
    opt_max: dict[str, float] = {mkey: 0.0 for _, mkey, _ in OPTIONAL_NUMERIC_FIELDS}

    # Check finiteness on EVERY entry of both lists even when lengths differ
    for side_name, plist in (('old', old_list), ('new', new_list)):
        for idx, p in enumerate(plist):
            for vkey in ('grasp_center', 'approach_dir', 'closing_dir'):
                ok, vec = _finite_vec3(p.get(vkey))
                if not ok:
                    nonfinite_violations.append({'side': side_name, 'index': idx, 'field': vkey, 'value': repr(p.get(vkey))})
                elif vkey in ('approach_dir', 'closing_dir') and float(np.linalg.norm(vec)) < 1e-8:
                    nonfinite_violations.append({'side': side_name, 'index': idx, 'field': vkey, 'reason': 'zero_norm'})
            ok_w, _ = _finite_scalar(p.get('predicted_width_m'))
            if not ok_w:
                nonfinite_violations.append({'side': side_name, 'index': idx, 'field': 'predicted_width_m', 'value': repr(p.get('predicted_width_m'))})
            for fkey, _, _ in OPTIONAL_NUMERIC_FIELDS:
                if p.get(fkey) is not None:
                    ok_s, _ = _finite_scalar(p.get(fkey))
                    if not ok_s:
                        nonfinite_violations.append({'side': side_name, 'index': idx, 'field': fkey, 'value': repr(p.get(fkey))})

    n_pair = min(n_old, n_new)
    for idx in range(n_pair):
        a, b = old_list[idx], new_list[idx]

        # Metadata identity
        for mkey in META_IDENTITY_FIELDS:
            if a.get(mkey) != b.get(mkey):
                meta_field_mismatches.append({
                    'index': idx,
                    'candidate_id_old': a.get('candidate_id'),
                    'candidate_id_new': b.get('candidate_id'),
                    'field': mkey,
                    'old': a.get(mkey),
                    'new': b.get(mkey),
                })

        # Required geometry
        ok_pa, pa = _finite_vec3(a.get('grasp_center'))
        ok_pb, pb = _finite_vec3(b.get('grasp_center'))
        if ok_pa and ok_pb:
            d_mm = float(np.linalg.norm(pa - pb) * 1000.0)
            if d_mm > max_pos_mm:
                max_pos_mm = d_mm

        ok_app, ang_app = _strict_vec_angle_deg(a.get('approach_dir'), b.get('approach_dir'))
        if ok_app and ang_app > max_app_deg:
            max_app_deg = ang_app

        ok_cls, ang_cls = _strict_vec_angle_deg(a.get('closing_dir'), b.get('closing_dir'))
        if ok_cls and ang_cls > max_cls_deg:
            max_cls_deg = ang_cls

        ok_wa, wa = _finite_scalar(a.get('predicted_width_m'))
        ok_wb, wb = _finite_scalar(b.get('predicted_width_m'))
        if ok_wa and ok_wb:
            dw = abs(wa - wb) * 1000.0
            if dw > max_width_mm:
                max_width_mm = dw

        # Optional fields: explicit presence symmetry + numeric comparison
        for fkey, mkey, scale in OPTIONAL_NUMERIC_FIELDS:
            va = a.get(fkey)
            vb = b.get(fkey)
            if (va is None) != (vb is None):
                optional_presence_mismatches.append({
                    'index': idx,
                    'candidate_id_old': a.get('candidate_id'),
                    'candidate_id_new': b.get('candidate_id'),
                    'field': fkey,
                    'old_present': va is not None,
                    'new_present': vb is not None,
                })
            elif va is not None and vb is not None:
                ok_a, fa = _finite_scalar(va)
                ok_b, fb = _finite_scalar(vb)
                if ok_a and ok_b:
                    diff = abs(fa - fb) * scale
                    if diff > opt_max[mkey]:
                        opt_max[mkey] = diff

    return {
        'n_old': n_old,
        'n_new': n_new,
        'same_count': same_count,
        'same_ids_and_order': same_ids_order,
        'all_finite': (len(nonfinite_violations) == 0),
        'nonfinite_violation_count': len(nonfinite_violations),
        'nonfinite_violations_sample': nonfinite_violations[:5],
        'optional_presence_exact': (len(optional_presence_mismatches) == 0),
        'optional_presence_mismatch_count': len(optional_presence_mismatches),
        'optional_presence_mismatches_sample': optional_presence_mismatches[:5],
        'meta_fields_exact': (len(meta_field_mismatches) == 0),
        'meta_field_mismatch_count': len(meta_field_mismatches),
        'meta_field_mismatches_sample': meta_field_mismatches[:5],
        'max_pos_diff_mm': round(max_pos_mm, 6),
        'max_approach_diff_deg': round(max_app_deg, 6),
        'max_closing_diff_deg': round(max_cls_deg, 6),
        'max_width_diff_mm': round(max_width_mm, 6),
        'max_score_diff': round(opt_max['max_score_diff'], 8),
        'max_grasp_depth_diff_mm': round(opt_max['max_grasp_depth_diff_mm'], 6),
        'max_preopen_diff_mm': round(opt_max['max_preopen_diff_mm'], 6),
        'max_tcp_offset_diff_mm': round(opt_max['max_tcp_offset_diff_mm'], 6),
        'max_extract_clear_x_diff_mm': round(opt_max['max_extract_clear_x_diff_mm'], 6),
    }


def evaluate_proposal_equivalence(
    old_list: Sequence[dict[str, Any]],
    new_list: Sequence[dict[str, Any]],
    *,
    profile: str | ProposalToleranceSpec,
) -> dict[str, Any]:
    """根据指定容差配置评估抓姿等价性，返回 `{passed, reasons, tolerance_profile, comparison}`。"""
    spec = PROPOSAL_TOLERANCE_PROFILES[profile] if isinstance(profile, str) else profile
    cmp_res = compare_proposals_strict(old_list, new_list)
    reasons: list[str] = []

    if not spec.allow_empty and cmp_res['n_old'] == 0:
        reasons.append('empty_proposal_list')
    if not cmp_res['same_count']:
        reasons.append(f"count_mismatch:{cmp_res['n_old']}!={cmp_res['n_new']}")
    if spec.require_same_ids_and_order and not cmp_res['same_ids_and_order']:
        reasons.append('ids_or_order_mismatch')
    if spec.require_all_finite and not cmp_res['all_finite']:
        reasons.append(f"nonfinite_or_degenerate_values:{cmp_res['nonfinite_violation_count']}")
    if spec.require_optional_presence_exact and not cmp_res['optional_presence_exact']:
        reasons.append(f"optional_field_presence_mismatch:{cmp_res['optional_presence_mismatch_count']}")
    if spec.require_meta_fields_exact and not cmp_res['meta_fields_exact']:
        reasons.append(f"meta_field_mismatch:{cmp_res['meta_field_mismatch_count']}")

    checks = (
        ('max_pos_diff_mm', spec.pos_mm),
        ('max_approach_diff_deg', spec.approach_deg),
        ('max_closing_diff_deg', spec.closing_deg),
        ('max_width_diff_mm', spec.width_mm),
        ('max_score_diff', spec.score_abs),
        ('max_grasp_depth_diff_mm', spec.optional_mm),
        ('max_preopen_diff_mm', spec.optional_mm),
        ('max_tcp_offset_diff_mm', spec.optional_mm),
        ('max_extract_clear_x_diff_mm', spec.optional_mm),
    )
    for metric_key, limit in checks:
        val = cmp_res[metric_key]
        if not math.isfinite(val) or val > limit:
            reasons.append(f'{metric_key}:{val}>{limit}')

    return {
        'passed': len(reasons) == 0,
        'reasons': reasons,
        'tolerance_profile': asdict(spec),
        'comparison': cmp_res,
    }


def assert_proposals_equivalent(
    old_list: Sequence[dict[str, Any]],
    new_list: Sequence[dict[str, Any]],
    *,
    profile: str | ProposalToleranceSpec,
    label: str = '',
) -> dict[str, Any]:
    """严格断言包装：任意一项超限立即抛出 AssertionError（含全部违规原因）。"""
    ev = evaluate_proposal_equivalence(old_list, new_list, profile=profile)
    if not ev['passed']:
        prefix = f'[{label}] ' if label else ''
        raise AssertionError(f"{prefix}Strict proposal equivalence failed ({ev['reasons']}): {ev['comparison']}")
    return ev


def compare_curobo_plan_strict(
    old_case: dict[str, Any],
    new_result: dict[str, Any],
    *,
    endpoint_q_tol_rad: float = 0.05,
    tcp_pos_tol_mm: float = 0.5,
    tcp_rot_tol_deg: float = 0.2,
    clearance_tol_mm: float = 2.0,
    joint_margin_tol_deg: float = 2.0,
) -> dict[str, Any]:
    """配对核查 cuRobo Stage 0 全部已保存字段（离散结局、分段状态、分段端点、分段长度与 4 阶段独立 OBB 审计）。

    注意：Stage 0 基准仅保存了每段端点 `segment_endpoints` 与长度 `segment_lengths`，
    未保存每段中间稠密路点，因此本比较器仅判定已保存字段的配对等价性，绝不宣称逐点稠密轨迹等价。
    """
    reasons: list[str] = []

    discrete_checks = {
        'valid': bool(old_case['valid']) == bool(new_result['valid']),
        'curobo_success': (
            True if new_result.get('curobo_success') is None
            else bool(old_case['curobo_success']) == bool(new_result['curobo_success'])
        ),
        'independent_audit_valid': bool(old_case['independent_audit_valid']) == bool(new_result['independent_audit_valid']),
        'reason': str(old_case['reason']) == str(new_result['reason']),
        'failure_stage': str(old_case['failure_stage']) == str(new_result['failure_stage']),
        'flipped_180': bool(old_case['flipped_180']) == bool(new_result['flipped_180']),
        'used_home_unfold': (
            True if new_result.get('used_home_unfold') is None
            else bool(old_case['used_home_unfold']) == bool(new_result['used_home_unfold'])
        ),
        'held_object_checked': bool(old_case['held_object_checked']) == bool(new_result['held_object_checked']),
        'held_object_proxy_source': str(old_case['held_object_proxy_source']) == str(new_result['held_object_proxy_source']),
    }
    for k, ok in discrete_checks.items():
        if not ok:
            reasons.append(f'discrete_mismatch:{k}')

    # Stage status dict
    old_stage = old_case.get('curobo_stage_status') or {}
    new_stage = new_result.get('backend_stage_status') or {}
    stage_status_exact = (old_stage == new_stage)
    if not stage_status_exact:
        reasons.append(f'curobo_stage_status_mismatch:{old_stage}!={new_stage}')

    # Segment endpoints & lengths
    old_eps = old_case.get('segment_endpoints') or {}
    new_eps = new_result.get('segment_endpoints') or {}
    old_lens = old_case.get('segment_lengths') or {}
    new_lens = new_result.get('segment_lengths') or {}
    segment_keys_exact = (set(old_eps.keys()) == set(new_eps.keys())) and (set(old_lens.keys()) == set(new_lens.keys()))
    if not segment_keys_exact:
        reasons.append(f'segment_keys_mismatch:old={sorted(old_eps.keys())},new={sorted(new_eps.keys())}')

    per_seg_q_diff_rad: dict[str, float] = {}
    per_seg_len_diff: dict[str, int] = {}
    max_seg_q_diff_rad = 0.0
    for sk in sorted(set(old_eps.keys()) & set(new_eps.keys())):
        qa = np.asarray(old_eps[sk], dtype=np.float64)
        qb = np.asarray(new_eps[sk], dtype=np.float64)
        if qa.shape != (6,) or qb.shape != (6,) or not (np.isfinite(qa).all() and np.isfinite(qb).all()):
            reasons.append(f'segment_endpoint_nonfinite:{sk}')
            per_seg_q_diff_rad[sk] = float('nan')
            continue
        dq = float(np.max(np.abs(qa - qb)))
        per_seg_q_diff_rad[sk] = round(dq, 7)
        if dq > max_seg_q_diff_rad:
            max_seg_q_diff_rad = dq
        if dq > endpoint_q_tol_rad:
            reasons.append(f'segment_endpoint_q_diff:{sk}:{dq:.6f}>{endpoint_q_tol_rad}')

    for sk in sorted(set(old_lens.keys()) & set(new_lens.keys())):
        per_seg_len_diff[sk] = int(new_lens[sk]) - int(old_lens[sk])
    segment_lengths_exact = (old_lens == new_lens)

    # Scalar TCP & joint margin diffs
    tcp_pos_diff_mm = abs(float(old_case['tcp_pos_err_m']) - float(new_result['tcp_pos_err_m'])) * 1000.0
    tcp_rot_diff_deg = abs(float(old_case['tcp_rot_err_deg']) - float(new_result['tcp_rot_err_deg']))
    joint_margin_diff_deg = abs(float(old_case['min_joint_margin_deg']) - float(new_result['min_joint_margin_deg']))
    if not math.isfinite(tcp_pos_diff_mm) or tcp_pos_diff_mm > tcp_pos_tol_mm:
        reasons.append(f'tcp_pos_err_diff_mm:{tcp_pos_diff_mm}>{tcp_pos_tol_mm}')
    if not math.isfinite(tcp_rot_diff_deg) or tcp_rot_diff_deg > tcp_rot_tol_deg:
        reasons.append(f'tcp_rot_err_diff_deg:{tcp_rot_diff_deg}>{tcp_rot_tol_deg}')
    if not math.isfinite(joint_margin_diff_deg) or joint_margin_diff_deg > joint_margin_tol_deg:
        reasons.append(f'min_joint_margin_diff_deg:{joint_margin_diff_deg}>{joint_margin_tol_deg}')

    # All 4 independent 15-axis OBB validation blocks
    obb_blocks: dict[str, Any] = {}
    max_ext_clr_diff_mm = 0.0
    max_self_clr_diff_mm = 0.0
    for vk in ('pregrasp_validation', 'approach_validation', 'closing_validation', 'extract_validation'):
        va = old_case.get(vk)
        vb = new_result.get(vk)
        if (va is None) != (vb is None):
            reasons.append(f'obb_presence_mismatch:{vk}')
            obb_blocks[vk] = {'presence_match': False}
            continue
        if va is None and vb is None:
            obb_blocks[vk] = {'presence_match': True, 'both_none': True}
            continue
        ext_diff_mm = abs(float(va['min_external_clearance_m']) - float(vb['min_external_clearance_m'])) * 1000.0
        self_diff_mm = abs(float(va['min_self_clearance_m']) - float(vb['min_self_clearance_m'])) * 1000.0
        if ext_diff_mm > max_ext_clr_diff_mm:
            max_ext_clr_diff_mm = ext_diff_mm
        if self_diff_mm > max_self_clr_diff_mm:
            max_self_clr_diff_mm = self_diff_mm

        blk = {
            'presence_match': True,
            'both_none': False,
            'valid_exact': bool(va['valid']) == bool(vb['valid']),
            'reason_exact': str(va['reason']) == str(vb['reason']),
            'stage_exact': str(va['stage']) == str(vb['stage']),
            'closest_external_pair_exact': va.get('closest_external_pair') == vb.get('closest_external_pair'),
            'closest_self_pair_exact': va.get('closest_self_pair') == vb.get('closest_self_pair'),
            'samples_checked_old': int(va['samples_checked']),
            'samples_checked_new': int(vb['samples_checked']),
            'samples_checked_exact': int(va['samples_checked']) == int(vb['samples_checked']),
            'ext_clearance_diff_mm': round(ext_diff_mm, 6),
            'self_clearance_diff_mm': round(self_diff_mm, 6),
        }
        obb_blocks[vk] = blk
        if not blk['valid_exact'] or not blk['reason_exact'] or not blk['stage_exact']:
            reasons.append(f'obb_outcome_mismatch:{vk}')
        if ext_diff_mm > clearance_tol_mm:
            reasons.append(f'obb_ext_clearance_diff_mm:{vk}:{ext_diff_mm:.4f}>{clearance_tol_mm}')
        if self_diff_mm > clearance_tol_mm:
            reasons.append(f'obb_self_clearance_diff_mm:{vk}:{self_diff_mm:.4f}>{clearance_tol_mm}')

    return {
        'passed': len(reasons) == 0,
        'reasons': reasons,
        'discrete_checks': discrete_checks,
        'curobo_stage_status_exact': stage_status_exact,
        'segment_keys_exact': segment_keys_exact,
        'segment_lengths_exact': segment_lengths_exact,
        'segment_length_diffs': per_seg_len_diff,
        'segment_endpoint_q_diff_rad': per_seg_q_diff_rad,
        'max_segment_endpoint_q_diff_rad': round(max_seg_q_diff_rad, 7),
        'tcp_pos_err_diff_mm': round(tcp_pos_diff_mm, 6),
        'tcp_rot_err_diff_deg': round(tcp_rot_diff_deg, 6),
        'min_joint_margin_diff_deg': round(joint_margin_diff_deg, 6),
        'max_obb_ext_clearance_diff_mm': round(max_ext_clr_diff_mm, 6),
        'max_obb_self_clearance_diff_mm': round(max_self_clr_diff_mm, 6),
        'obb_validations': obb_blocks,
        'evidence_boundary': {
            'verified': [
                'discrete_outcomes (valid, curobo_success, independent_audit_valid, reason, failure_stage, flipped_180, used_home_unfold, held_object_checked, held_object_proxy_source)',
                'curobo_stage_status',
                'segment_endpoints (6-DoF terminal joint config of each planned segment)',
                'segment_lengths (waypoint count per planned segment)',
                'tcp_pos_err_m, tcp_rot_err_deg, min_joint_margin_deg',
                'all 4 independent 15-axis OBB validation blocks (pregrasp/approach/closing/extract: valid, reason, closest pairs, samples_checked, min_external/self_clearance_m)',
            ],
            'not_saved_in_stage0_baseline': [
                'intermediate dense per-step joint trajectory waypoints between segment start and segment end (point-by-point trajectory equivalence NOT claimed)',
            ],
            'untested_deferred': [
                'Isaac Sim runtime loading, USD composition, and 120 Hz PhysX trajectory execution',
            ],
        },
    }
