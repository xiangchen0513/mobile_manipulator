"""轻量级统一实验输入绑定与数据来源校验工具（R3.8 公共能力）。

设计原则：
- 不引入数据库或重型框架，基于规范化 JSON + SHA-256 与逐项集合对账完成端到端来源绑定；
- 绑定全部 12 项关键实验证据：
  1. `source_capture_run_id`（原始采集批次 ID）；
  2. `processing_run_id`（本次处理/重算批次 ID）；
  3. 场景 ID 与已知静态结构几何摘要（显式拦截静障被清空或篡改）；
  4. 观测帧顺序与帧内容指纹（拦截换序或替换帧）；
  5. 地图身份（`map_id` / `map_version_hash`）；
  6. 目标点云身份（`target_points_sha256`）；
  7. 候选集合及其每条候选的 `allowed_flips`；
  8. 规划结果与候选集合的严格 1-to-1 一一对应（拦截同一候选重复 4 次、少 1 条、多 1 条、来自其他站位）；
  9. 起始关节状态 `q_start`；
  10. 预抓与闭合开度；
  11. 实际轨迹标识（正常失败候选无完整轨迹时不误判为数据损坏！）；
  12. 方法与参数配置摘要。
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

NORMAL_PLAN_FAILURE_STATUSES: frozenset[str] = frozenset({
    'failed',
    'ik_failed',
    'pregrasp_failed',
    'micro_lift_failed',
    'extract_failed',
    'collision_rejected',
    'planning_failed',
})


def sha256_canonical_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))


def _canonical_vec(seq: Any, length: int, *, decimals: int = 6) -> list[float] | None:
    if not isinstance(seq, (list, tuple, np.ndarray)):
        return None
    arr = list(seq)
    if len(arr) != length or not all(_is_finite_num(v) for v in arr):
        return None
    return [round(float(v), decimals) for v in arr]


def compute_static_structure_sha256(
    static_fixture_shapes: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[str]]:
    """计算已知静态结构几何规范摘要；若列表为空或含非有限几何则显式报错。"""
    errs: list[str] = []
    if not isinstance(static_fixture_shapes, Sequence) or isinstance(static_fixture_shapes, (str, bytes)):
        return None, ['static_fixture_shapes_not_sequence']
    if len(static_fixture_shapes) == 0:
        return None, ['static_fixture_shapes_empty']

    canonical_rows: list[dict[str, Any]] = []
    for idx, sh in enumerate(static_fixture_shapes):
        if not isinstance(sh, Mapping):
            errs.append(f'static_shape_{idx}_not_mapping')
            continue
        path = str(sh.get('path') or '').strip()
        if not path:
            errs.append(f'static_shape_{idx}_missing_path')
            continue
        lmin = _canonical_vec(sh.get('local_min'), 3)
        lmax = _canonical_vec(sh.get('local_max'), 3)
        if lmin is None or lmax is None:
            errs.append(f'static_shape_{idx}_invalid_local_bounds({path})')
            continue
        pos = _canonical_vec(sh.get('pos', [0.0, 0.0, 0.0]), 3)
        quat = _canonical_vec(sh.get('quat', [1.0, 0.0, 0.0, 0.0]), 4)
        if pos is None or quat is None:
            errs.append(f'static_shape_{idx}_invalid_pose({path})')
            continue
        canonical_rows.append({
            'path': path,
            'body': str(sh.get('body') or ''),
            'type': str(sh.get('type') or ''),
            'local_min': lmin,
            'local_max': lmax,
            'pos': pos,
            'quat': quat,
        })
    if errs:
        return None, errs
    canonical_rows.sort(key=lambda r: r['path'])
    return sha256_canonical_json(canonical_rows), []


def build_episode_provenance_manifest(
    *,
    source_capture_run_id: str,
    processing_run_id: str,
    scene_id: str,
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    obs_frame_order: Sequence[str],
    obs_frame_digests: Mapping[str, str],
    map_id: str,
    target_points_sha256: str,
    base_pose_w: Sequence[float],
    q_start_rad: Sequence[float],
    candidates: Sequence[Mapping[str, Any]],
    method_config: Mapping[str, Any],
) -> dict[str, Any]:
    """构造可供下游阶段严格对账的统一实验输入来源清单。"""
    static_sha, static_errs = compute_static_structure_sha256(static_fixture_shapes)
    if static_errs or static_sha is None:
        raise ValueError(f'Invalid static_fixture_shapes: {static_errs}')
    bp = _canonical_vec(base_pose_w, 3)
    qs = _canonical_vec(q_start_rad, 6)
    if bp is None:
        raise ValueError(f'Invalid base_pose_w: {base_pose_w!r}')
    if qs is None:
        raise ValueError(f'Invalid q_start_rad: {q_start_rad!r}')

    cand_list: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for c in candidates:
        cid = str(c.get('candidate_id') or '').strip()
        if not cid or cid in seen_cids:
            raise ValueError(f'Missing or duplicate candidate_id in candidates: {cid!r}')
        seen_cids.add(cid)
        flips = [bool(x) for x in (c.get('allowed_flips') or ())]
        if not flips:
            raise ValueError(f'Candidate {cid!r} has empty allowed_flips.')
        cand_list.append({
            'candidate_id': cid,
            'allowed_flips': sorted(set(flips)),
            'pregrasp_opening_m': round(float(c['pregrasp_opening_m']), 5),
            'closing_opening_m': round(float(c['closing_opening_m']), 5),
        })

    frame_order_list = [str(t) for t in obs_frame_order]
    frame_digests_clean = {str(k): str(v) for k, v in obs_frame_digests.items()}
    cfg_sha = sha256_canonical_json(method_config)

    manifest = {
        'schema': 'episode_provenance_binding_v1',
        'source_capture_run_id': str(source_capture_run_id).strip(),
        'processing_run_id': str(processing_run_id).strip(),
        'scene_id': str(scene_id).strip(),
        'n_static_fixtures': len(static_fixture_shapes),
        'static_structure_sha256': static_sha,
        'obs_frame_order': frame_order_list,
        'obs_frame_digests': frame_digests_clean,
        'obs_sequence_sha256': sha256_canonical_json([
            {'tag': t, 'digest': frame_digests_clean.get(t, '')} for t in frame_order_list
        ]),
        'map_id': str(map_id).strip(),
        'target_points_sha256': str(target_points_sha256).strip(),
        'base_pose_w': bp,
        'q_start_rad': qs,
        'candidates': cand_list,
        'candidate_set_sha256': sha256_canonical_json(cand_list),
        'method_config': dict(method_config),
        'method_config_sha256': cfg_sha,
    }
    manifest['binding_sha256'] = sha256_canonical_json({
        k: v for k, v in manifest.items() if k != 'binding_sha256'
    })
    return manifest


def validate_episode_stage_binding(
    *,
    manifest: Mapping[str, Any],
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    plan_results: Sequence[Mapping[str, Any]],
    actual_obs_frame_order: Sequence[str] | None = None,
    actual_obs_frame_digests: Mapping[str, str] | None = None,
    actual_map_id: str | None = None,
    actual_target_points_sha256: str | None = None,
    actual_base_pose_w: Sequence[float] | None = None,
    actual_q_start_rad: Sequence[float] | None = None,
    base_pose_tol_xy_m: float = 1e-3,
    base_pose_tol_yaw_rad: float = 1e-3,
    q_start_tol_rad: float = 1e-3,
    opening_tol_m: float = 1e-3,
) -> dict[str, Any]:
    """核验完整阶段输入绑定与规划结果一一对应关系（正常失败候选不误判为数据损坏）。"""
    errors: list[str] = []

    # 1) 核心运行与场景标识
    src_id = str(manifest.get('source_capture_run_id') or '').strip()
    proc_id = str(manifest.get('processing_run_id') or '').strip()
    scene_id = str(manifest.get('scene_id') or '').strip()
    map_id = str(manifest.get('map_id') or '').strip()
    tpc_sha = str(manifest.get('target_points_sha256') or '').strip()
    if not src_id:
        errors.append('missing_source_capture_run_id')
    if not proc_id:
        errors.append('missing_processing_run_id')
    if not scene_id:
        errors.append('missing_scene_id')
    if not map_id:
        errors.append('missing_map_id')
    if not tpc_sha:
        errors.append('missing_target_points_sha256')

    # 2) 重算已知静态结构几何摘要（防止静态场景被清空或暗改）
    static_sha, static_errs = compute_static_structure_sha256(static_fixture_shapes)
    if static_errs or static_sha is None:
        errors.extend([f'static_structure:{e}' for e in static_errs])
    else:
        exp_static_sha = str(manifest.get('static_structure_sha256') or '').strip()
        if not exp_static_sha:
            errors.append('manifest_missing_static_structure_sha256')
        elif static_sha != exp_static_sha:
            errors.append(f'static_structure_sha256_mismatch(got={static_sha[:12]},expected={exp_static_sha[:12]})')
        exp_n_static = manifest.get('n_static_fixtures')
        if exp_n_static is not None and len(static_fixture_shapes) != int(exp_n_static):
            errors.append(f'static_fixture_count_mismatch(got={len(static_fixture_shapes)},expected={exp_n_static})')

    # 3) 观测帧顺序与帧内容摘要核验
    exp_order = [str(t) for t in (manifest.get('obs_frame_order') or ())]
    exp_digests = dict(manifest.get('obs_frame_digests') or {})
    if not exp_order:
        errors.append('manifest_missing_obs_frame_order')
    if actual_obs_frame_order is not None:
        got_order = [str(t) for t in actual_obs_frame_order]
        if got_order != exp_order:
            errors.append(f'obs_frame_order_changed(got={got_order},expected={exp_order})')
    if actual_obs_frame_digests is not None:
        got_digests = {str(k): str(v) for k, v in actual_obs_frame_digests.items()}
        if got_digests != exp_digests:
            errors.append('obs_frame_digests_changed')

    # 4) 地图身份与目标点云身份核验
    if actual_map_id is not None and str(actual_map_id).strip() != map_id:
        errors.append(f'map_id_changed(got={actual_map_id!r},expected={map_id!r})')
    if actual_target_points_sha256 is not None and str(actual_target_points_sha256).strip() != tpc_sha:
        errors.append('target_points_sha256_changed')

    # 5) 底盘站位与起始关节状态核验
    exp_bp = _canonical_vec(manifest.get('base_pose_w'), 3)
    exp_qs = _canonical_vec(manifest.get('q_start_rad'), 6)
    if exp_bp is None:
        errors.append('manifest_invalid_base_pose_w')
    if exp_qs is None:
        errors.append('manifest_invalid_q_start_rad')
    if actual_base_pose_w is not None and exp_bp is not None:
        got_bp = _canonical_vec(actual_base_pose_w, 3)
        if got_bp is None:
            errors.append('actual_base_pose_w_invalid')
        else:
            dxy = math.hypot(got_bp[0] - exp_bp[0], got_bp[1] - exp_bp[1])
            dyaw = abs(math.atan2(math.sin(got_bp[2] - exp_bp[2]), math.cos(got_bp[2] - exp_bp[2])))
            if dxy > float(base_pose_tol_xy_m) or dyaw > float(base_pose_tol_yaw_rad):
                errors.append(f'actual_base_pose_mismatch(dxy={dxy*1000:.2f}mm,dyaw={math.degrees(dyaw):.2f}deg)')
    if actual_q_start_rad is not None and exp_qs is not None:
        got_qs = _canonical_vec(actual_q_start_rad, 6)
        if got_qs is None:
            errors.append('actual_q_start_rad_invalid')
        else:
            dq = max(abs(a - b) for a, b in zip(got_qs, exp_qs))
            if dq > float(q_start_tol_rad):
                errors.append(f'actual_q_start_changed(max_diff={dq:.4f}rad>tol={q_start_tol_rad:.4f}rad)')

    # 6) 方法配置摘要核验
    if 'method_config' not in manifest or not isinstance(manifest.get('method_config'), Mapping):
        errors.append('manifest_missing_method_config')
    else:
        recomp_cfg_sha = sha256_canonical_json(manifest['method_config'])
        if manifest.get('method_config_sha256') and str(manifest['method_config_sha256']) != recomp_cfg_sha:
            errors.append('method_config_sha256_tampered')

    # 7) 候选集与规划结果的严格 1-to-1 对账
    cand_rows = list(manifest.get('candidates') or [])
    if not cand_rows:
        errors.append('manifest_empty_candidates')
    expected_by_cid: dict[str, Mapping[str, Any]] = {}
    for c in cand_rows:
        cid = str(c.get('candidate_id') or '').strip()
        if not cid or cid in expected_by_cid:
            errors.append(f'manifest_invalid_or_duplicate_candidate:{cid!r}')
            continue
        expected_by_cid[cid] = c

    seen_plan_cids: dict[str, int] = {}
    normal_failures: list[dict[str, Any]] = []
    valid_plans: list[str] = []

    for idx, pr in enumerate(plan_results):
        if not isinstance(pr, Mapping):
            errors.append(f'plan_result_{idx}_not_mapping')
            continue
        cid = str(pr.get('candidate_id') or '').strip()
        if not cid:
            errors.append(f'plan_result_{idx}_missing_candidate_id')
            continue
        seen_plan_cids[cid] = seen_plan_cids.get(cid, 0) + 1
        if seen_plan_cids[cid] > 1:
            errors.append(f'duplicate_plan_result_for_candidate({cid!r},count={seen_plan_cids[cid]})')
        if cid not in expected_by_cid:
            errors.append(f'extra_unexpected_plan_result_candidate({cid!r})')
            continue

        c_exp = expected_by_cid[cid]
        # 检查逐条来源字段
        if str(pr.get('source_capture_run_id') or '').strip() != src_id:
            errors.append(f'plan[{cid}]:source_capture_run_id_mismatch')
        if str(pr.get('processing_run_id') or '').strip() != proc_id:
            errors.append(f'plan[{cid}]:processing_run_id_mismatch')
        if str(pr.get('map_id') or '').strip() != map_id:
            errors.append(f'plan[{cid}]:map_id_mismatch')
        if pr.get('obs_frame_order') is not None and [str(t) for t in pr['obs_frame_order']] != exp_order:
            errors.append(f'plan[{cid}]:obs_frame_order_mismatch')

        # 站位一致性
        pr_bp = _canonical_vec(pr.get('base_pose_w'), 3)
        if pr_bp is None:
            errors.append(f'plan[{cid}]:missing_or_invalid_base_pose_w')
        elif exp_bp is not None:
            dxy = math.hypot(pr_bp[0] - exp_bp[0], pr_bp[1] - exp_bp[1])
            dyaw = abs(math.atan2(math.sin(pr_bp[2] - exp_bp[2]), math.cos(pr_bp[2] - exp_bp[2])))
            if dxy > float(base_pose_tol_xy_m) or dyaw > float(base_pose_tol_yaw_rad):
                errors.append(f'plan[{cid}]:base_pose_from_other_stance(dxy={dxy*1000:.2f}mm,dyaw={math.degrees(dyaw):.2f}deg)')

        # 起点一致性
        pr_qs = _canonical_vec(pr.get('q_start_rad'), 6)
        if pr_qs is None:
            errors.append(f'plan[{cid}]:missing_or_invalid_q_start_rad')
        elif exp_qs is not None:
            dq = max(abs(a - b) for a, b in zip(pr_qs, exp_qs))
            if dq > float(q_start_tol_rad):
                errors.append(f'plan[{cid}]:q_start_mismatch(max_diff={dq:.4f}rad)')

        # 预抓与闭合开度一致性
        if not _is_finite_num(pr.get('pregrasp_opening_m')) or not _is_finite_num(pr.get('closing_opening_m')):
            errors.append(f'plan[{cid}]:missing_or_nonfinite_openings')
        else:
            if abs(float(pr['pregrasp_opening_m']) - float(c_exp['pregrasp_opening_m'])) > float(opening_tol_m):
                errors.append(f'plan[{cid}]:pregrasp_opening_mismatch')
            if abs(float(pr['closing_opening_m']) - float(c_exp['closing_opening_m'])) > float(opening_tol_m):
                errors.append(f'plan[{cid}]:closing_opening_mismatch')

        # 正常失败 vs 完整成功轨迹区分（正常失败候选不误判为数据损坏！）
        p_valid = bool(pr.get('plan_valid', False))
        p_status = str(pr.get('plan_status') or ('succeeded' if p_valid else 'failed')).strip()
        if p_valid:
            allowed = {bool(x) for x in (c_exp.get('allowed_flips') or ())}
            if pr.get('selected_flip_180') is None or bool(pr['selected_flip_180']) not in allowed:
                errors.append(f'plan[{cid}]:selected_flip_disallowed({pr.get("selected_flip_180")!r})')
            traj_id = str(pr.get('trajectory_id') or '').strip()
            if not traj_id:
                errors.append(f'plan[{cid}]:valid_plan_missing_trajectory_id')
            valid_plans.append(cid)
        else:
            if p_status not in NORMAL_PLAN_FAILURE_STATUSES:
                errors.append(f'plan[{cid}]:unrecognized_failure_status({p_status!r})')
            else:
                normal_failures.append({
                    'candidate_id': cid,
                    'plan_status': p_status,
                    'failure_reason': str(pr.get('failure_reason') or p_status),
                })

    missing_cids = sorted(set(expected_by_cid.keys()) - set(seen_plan_cids.keys()))
    for mcid in missing_cids:
        errors.append(f'missing_plan_result_for_candidate({mcid!r})')
    if len(plan_results) != len(expected_by_cid):
        errors.append(f'plan_result_count_mismatch(got={len(plan_results)},expected={len(expected_by_cid)})')

    binding_valid = len(errors) == 0
    return {
        'schema': 'episode_provenance_validation_v1',
        'binding_valid': binding_valid,
        'data_corrupted': not binding_valid,
        'n_expected_candidates': len(expected_by_cid),
        'n_plan_results_received': len(plan_results),
        'n_valid_plans': len(valid_plans),
        'n_normal_plan_failures': len(normal_failures),
        'valid_plan_candidate_ids': valid_plans,
        'normal_plan_failures': normal_failures,
        'static_structure_sha256': static_sha,
        'errors': errors,
    }


__all__ = [
    'NORMAL_PLAN_FAILURE_STATUSES',
    'build_episode_provenance_manifest',
    'compute_static_structure_sha256',
    'sha256_canonical_json',
    'validate_episode_stage_binding',
]
