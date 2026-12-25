"""严格逐拍事后评测与邻物扰动统计（R3.6 + infra02 严格证据完备性加固）。

设计目标：
1. 严格分离四个独立结论（均采用严格布尔类型判断，绝不把字符串 `"false"` 转为 True）：
   - `workflow_completed`（执行流程走完）
   - `mechanical_hold_ok`（机械抽出与保持全程连续、无违规、无缺证且邻物扰动合格）
   - `target_identity_linked`（明确白名单确认目标身份关联，绝不把 `UNKNOWN` 当已关联）
   - `category_grasp_success`（指定类别抓取成功，仅当四者与严格类别证据全成立时为 True）
2. 明确分离“证据缺失”（`missing_evidence_errors`）与“确证碰撞/扰动/违规”（`confirmed_violation_errors`）：
   - 抽出段 `5_shelf_extract` 与保持段 `7_hold_2s` 均逐拍检查步号连续性、时间步长、实体锁存与来源 ID；
   - 明确区分 `neighbor_init_poses == {}`（显式声明无活动邻物）与声明了活动邻物但全程/中间拍缺失邻物状态；
   - 抽出缺一拍、声明邻物缺全程或中间拍、字符串 `"false"`、目标身份 `UNKNOWN` 均严格拒绝类别抓取成功。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

VALID_CONFIRMED_TARGET_IDENTITY_STATUSES: frozenset[str] = frozenset({
    'LINKED_CONFIRMED',
    'LINKED_TO_PREDICTED_TARGET',
    'VERIFIED_POSTHOC_TARGET_IDENTITY',
    'CONFIRMED_MATCH',
})


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_strict_nonneg_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and int(v) >= 0


def _is_strict_bool(v: Any) -> bool:
    return type(v) is bool


def _quat_geodesic_deg(q0_wxyz: Sequence[float], q1_wxyz: Sequence[float]) -> float | None:
    """计算两个单位四元数 (w, x, y, z) 之间的测地旋转角（度）；非有限或零范数返回 None。"""
    try:
        a = np.asarray(q0_wxyz, dtype=np.float64).reshape(4)
        b = np.asarray(q1_wxyz, dtype=np.float64).reshape(4)
    except Exception:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return None
    dot = abs(float(np.dot(a / na, b / nb)))
    dot = min(1.0, max(0.0, dot))
    return float(math.degrees(2.0 * math.acos(dot)))


def evaluate_neighbor_disturbance_sequence(
    neighbor_trajectory: Sequence[Mapping[str, Any]] | None,
    *,
    neighbor_init_poses: Mapping[str, Mapping[str, Any]] | None = None,
    required_row_indices: Sequence[int] | None = None,
    max_displacement_m: float = 0.04,
    max_rotation_deg: float = 15.0,
) -> dict[str, Any]:
    """逐拍统计活动非目标邻物的最大位移与最大旋转，并将缺证与超阈值扰动严格分列。"""
    missing_evidence_errors: list[str] = []
    confirmed_violation_errors: list[str] = []
    init_pos: dict[str, np.ndarray] = {}
    init_quat: dict[str, np.ndarray] = {}
    declared_names: list[str] = []

    if neighbor_init_poses is not None:
        if not isinstance(neighbor_init_poses, Mapping):
            missing_evidence_errors.append(
                f'neighbor_init_poses_not_mapping({type(neighbor_init_poses).__name__})'
            )
        else:
            for name_raw, spec in neighbor_init_poses.items():
                name = str(name_raw).strip()
                if not name or not isinstance(spec, Mapping):
                    missing_evidence_errors.append(f'neighbor_init_invalid_entry:{name_raw!r}')
                    continue
                declared_names.append(name)
                pos = spec.get('pos_w')
                quat = spec.get('quat_wxyz')
                if pos is None or isinstance(pos, (str, bytes)) or len(pos) != 3 or not all(_is_finite_num(v) for v in pos):
                    missing_evidence_errors.append(f'neighbor_init_invalid_pos:{name}')
                    continue
                init_pos[name] = np.asarray(pos, dtype=np.float64)
                if quat is not None:
                    if isinstance(quat, (str, bytes)) or len(quat) != 4 or not all(_is_finite_num(v) for v in quat):
                        missing_evidence_errors.append(f'neighbor_init_invalid_quat:{name}')
                    else:
                        init_quat[name] = np.asarray(quat, dtype=np.float64)

    rows = list(neighbor_trajectory or [])
    req_indices = (
        list(required_row_indices)
        if required_row_indices is not None
        else list(range(len(rows)))
    )
    req_index_set = set(req_indices)

    max_disp = 0.0
    max_rot = 0.0
    worst_disp_obj: str | None = None
    worst_rot_obj: str | None = None
    per_obj: dict[str, dict[str, float]] = {}
    observed_ticks_by_declared: dict[str, int] = {name: 0 for name in declared_names}
    missing_ticks_by_declared: dict[str, int] = {name: 0 for name in declared_names}

    for idx, r in enumerate(rows):
        if not isinstance(r, Mapping):
            missing_evidence_errors.append(f'neighbor_row_{idx}_not_mapping')
            if idx in req_index_set:
                for dn in declared_names:
                    missing_ticks_by_declared[dn] += 1
            continue
        objs = r.get('neighbors') if isinstance(r.get('neighbors'), Mapping) else None
        if objs is None:
            if idx in req_index_set and declared_names:
                for dn in declared_names:
                    missing_ticks_by_declared[dn] += 1
            continue

        if idx in req_index_set and declared_names:
            for dn in declared_names:
                if dn not in objs:
                    missing_ticks_by_declared[dn] += 1

        for name_raw, state in objs.items():
            name = str(name_raw)
            if not isinstance(state, Mapping):
                missing_evidence_errors.append(f'neighbor_row_{idx}_{name}_not_mapping')
                if idx in req_index_set and name in missing_ticks_by_declared:
                    missing_ticks_by_declared[name] += 1
                continue
            pos = state.get('pos_w')
            if pos is None or isinstance(pos, (str, bytes)) or len(pos) != 3 or not all(_is_finite_num(v) for v in pos):
                missing_evidence_errors.append(f'neighbor_row_{idx}_{name}_nonfinite_pos')
                if idx in req_index_set and name in missing_ticks_by_declared:
                    missing_ticks_by_declared[name] += 1
                continue
            p_cur = np.asarray(pos, dtype=np.float64)
            if name not in init_pos:
                init_pos[name] = p_cur.copy()
            disp = float(np.linalg.norm(p_cur - init_pos[name]))
            if not math.isfinite(disp):
                missing_evidence_errors.append(f'neighbor_row_{idx}_{name}_nonfinite_disp')
                if idx in req_index_set and name in missing_ticks_by_declared:
                    missing_ticks_by_declared[name] += 1
                continue

            rot_deg = 0.0
            quat = state.get('quat_wxyz')
            if quat is None and name in init_quat and idx in req_index_set:
                missing_evidence_errors.append(f'neighbor_row_{idx}_{name}_missing_quat')
                if name in missing_ticks_by_declared:
                    missing_ticks_by_declared[name] += 1
                continue
            if quat is not None:
                if name not in init_quat:
                    if not isinstance(quat, (str, bytes)) and len(quat) == 4 and all(_is_finite_num(v) for v in quat):
                        init_quat[name] = np.asarray(quat, dtype=np.float64)
                    else:
                        missing_evidence_errors.append(f'neighbor_row_{idx}_{name}_nonfinite_quat')
                        if idx in req_index_set and name in missing_ticks_by_declared:
                            missing_ticks_by_declared[name] += 1
                        continue
                ang = _quat_geodesic_deg(init_quat[name], quat)
                if ang is None:
                    missing_evidence_errors.append(f'neighbor_row_{idx}_{name}_invalid_quat')
                    if idx in req_index_set and name in missing_ticks_by_declared:
                        missing_ticks_by_declared[name] += 1
                    continue
                rot_deg = ang

            if idx in req_index_set and name in observed_ticks_by_declared:
                observed_ticks_by_declared[name] += 1

            stat = per_obj.setdefault(name, {'max_displacement_m': 0.0, 'max_rotation_deg': 0.0})
            if disp > stat['max_displacement_m']:
                stat['max_displacement_m'] = disp
            if rot_deg > stat['max_rotation_deg']:
                stat['max_rotation_deg'] = rot_deg
            if disp > max_disp:
                max_disp = disp
                worst_disp_obj = name
            if rot_deg > max_rot:
                max_rot = rot_deg
                worst_rot_obj = name

    # 声明了活动邻物时，必须全程覆盖每一个要求拍（不能缺全程或中间任意一拍）
    n_req = len(req_indices)
    if declared_names:
        if n_req == 0:
            missing_evidence_errors.append('declared_neighbors_missing_required_trajectory_rows')
        else:
            for dn in declared_names:
                obs_cnt = observed_ticks_by_declared[dn]
                miss_cnt = missing_ticks_by_declared[dn]
                if obs_cnt == 0:
                    missing_evidence_errors.append(f'declared_neighbor_missing_all_ticks:{dn}(0/{n_req})')
                elif miss_cnt > 0 or obs_cnt < n_req:
                    missing_evidence_errors.append(
                        f'declared_neighbor_missing_ticks:{dn}(observed={obs_cnt}/{n_req},missing={max(miss_cnt, n_req - obs_cnt)})'
                    )

    if max_disp > float(max_displacement_m) + 1e-9:
        confirmed_violation_errors.append(
            f'neighbor_displacement_exceeded({worst_disp_obj}:{max_disp*1000.0:.2f}mm>{max_displacement_m*1000.0:.1f}mm)'
        )
    if max_rot > float(max_rotation_deg) + 1e-9:
        confirmed_violation_errors.append(
            f'neighbor_rotation_exceeded({worst_rot_obj}:{max_rot:.2f}deg>{max_rotation_deg:.1f}deg)'
        )

    if neighbor_init_poses is None:
        ev_status = 'missing_evidence' if missing_evidence_errors else 'not_declared'
    elif len(declared_names) == 0:
        ev_status = 'missing_evidence' if missing_evidence_errors else 'explicitly_empty'
    else:
        ev_status = 'missing_evidence' if missing_evidence_errors else 'complete'

    all_errors = [*missing_evidence_errors, *confirmed_violation_errors]
    return {
        'neighbor_evidence_status': ev_status,
        'neighbor_evidence_complete': len(missing_evidence_errors) == 0,
        'neighbor_disturbance_ok': len(all_errors) == 0,
        'declared_neighbors': list(declared_names),
        'required_tick_count': n_req,
        'observed_ticks_by_declared': observed_ticks_by_declared,
        'neighbor_max_displacement_m': round(max_disp, 5),
        'neighbor_max_rotation_deg': round(max_rot, 3),
        'worst_displacement_neighbor': worst_disp_obj,
        'worst_rotation_neighbor': worst_rot_obj,
        'per_neighbor': {
            k: {
                'max_displacement_m': round(v['max_displacement_m'], 5),
                'max_rotation_deg': round(v['max_rotation_deg'], 3),
            }
            for k, v in sorted(per_obj.items())
        },
        'missing_evidence_errors': missing_evidence_errors,
        'confirmed_violation_errors': confirmed_violation_errors,
        'errors': all_errors,
    }


def _check_stage_continuity(
    stage_rows: Sequence[tuple[int, Mapping[str, Any]]],
    *,
    stage_label: str,
    expected_dt_s: float,
    dt_tol_s: float,
) -> tuple[bool, float, int, list[str]]:
    """逐拍检查指定阶段（5_shelf_extract 或 7_hold_2s）的有限性、严格递增步号与时间步长连续性。"""
    prev_t: float | None = None
    prev_step: int | None = None
    max_dt_err = 0.0
    valid_finite_ticks = 0
    broken = False
    errs: list[str] = []

    for idx_s, (_, r) in enumerate(stage_rows):
        if not (
            _is_finite_num(r.get('sim_time_s'))
            and _is_finite_num(r.get('target_max_x_m'))
            and _is_finite_num(r.get('target_lift_dz_m'))
        ):
            broken = True
            continue
        ts = float(r['sim_time_s'])
        if prev_t is not None:
            dt_cur = ts - prev_t
            if dt_cur <= 0.0:
                broken = True
                errs.append(f'{stage_label}_duplicate_or_nonincreasing_time_at_{idx_s}(dt={dt_cur:.6f}s)')
            elif abs(dt_cur - expected_dt_s) > dt_tol_s:
                broken = True
                errs.append(
                    f'{stage_label}_time_gap_or_jump_at_{idx_s}(dt={dt_cur:.6f}s,expected={expected_dt_s:.6f}s)'
                )
            max_dt_err = max(max_dt_err, abs(dt_cur - expected_dt_s))
        prev_t = ts

        if _is_strict_nonneg_int(r.get('sim_step')):
            st_cur = int(r['sim_step'])
            if prev_step is not None and st_cur != prev_step + 1:
                broken = True
                errs.append(f'{stage_label}_non_consecutive_sim_step_at_{idx_s}({prev_step}->{st_cur})')
            prev_step = st_cur
        else:
            broken = True
        valid_finite_ticks += 1

    return (not broken and valid_finite_ticks > 0), max_dt_err, valid_finite_ticks, errs


def _has_nonempty_abort_marker(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip())
    if isinstance(v, bool):
        return v
    return True


def evaluate_strict_episode_posthoc(
    *,
    exec_result: Mapping[str, Any],
    posthoc_target_trajectory: Sequence[Mapping[str, Any]],
    expected_processing_run_id: str | None = None,
    expected_source_capture_run_id: str | None = None,
    expected_dt_s: float = 1.0 / 120.0,
    dt_tol_s: float = 2e-4,
    min_hold_ticks: int = 240,
    min_hold_duration_s: float = 2.0,
    shelf_front_edge_x_m: float = 0.90,
    min_lift_dz_m: float = 0.10,
    max_neighbor_displacement_m: float = 0.04,
    max_neighbor_rotation_deg: float = 15.0,
    neighbor_init_poses: Mapping[str, Mapping[str, Any]] | None = None,
    category_evidence_verified: bool = False,
    evaluation_scope: str = 'full_episode',
) -> dict[str, Any]:
    """严格逐拍事后评测器（中止证据优先 + 完整阶段边界核对 + 片段诊断隔离 + 缺证与确证违规分列）。"""
    if evaluation_scope not in ('full_episode', 'segment_diagnostic'):
        raise ValueError(
            f"evaluation_scope must be 'full_episode' or 'segment_diagnostic', got {evaluation_scope!r}."
        )
    is_full_episode = (evaluation_scope == 'full_episode')

    missing_evidence_errors: list[str] = []
    confirmed_violation_errors: list[str] = []
    workflow_errors: list[str] = []
    mech_errors: list[str] = []

    # 1) 严格布尔类型校验与中止证据优先（aborted / aborted_at_stage / abort_reason 优先于 completed_all_stages）
    raw_completed = exec_result.get('completed_all_stages')
    if _is_strict_bool(raw_completed):
        workflow_completed = raw_completed
        if not workflow_completed:
            msg = f"workflow_not_completed(aborted_at={exec_result.get('aborted_at_stage')},reason={exec_result.get('abort_reason')})"
            workflow_errors.append(msg)
            mech_errors.append(msg)
    else:
        workflow_completed = False
        msg = f'invalid_completed_all_stages_type({type(raw_completed).__name__}:{raw_completed!r})'
        workflow_errors.append(msg)
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    if 'aborted' in exec_result and exec_result.get('aborted') is not None:
        raw_aborted = exec_result.get('aborted')
        if not _is_strict_bool(raw_aborted):
            workflow_completed = False
            msg = f'invalid_aborted_flag_type({type(raw_aborted).__name__}:{raw_aborted!r})'
            workflow_errors.append(msg)
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
        elif raw_aborted:
            workflow_completed = False
            msg = f"abort_evidence_overrides_completion(aborted=True,completed_all_stages={raw_completed!r})"
            workflow_errors.append(msg)
            confirmed_violation_errors.append(msg)
            mech_errors.append(msg)

    raw_aborted_at = exec_result.get('aborted_at_stage')
    raw_abort_reason = exec_result.get('abort_reason')
    if _has_nonempty_abort_marker(raw_aborted_at) or _has_nonempty_abort_marker(raw_abort_reason):
        workflow_completed = False
        msg = (
            f'abort_metadata_present(aborted_at_stage={raw_aborted_at!r},'
            f'abort_reason={raw_abort_reason!r},completed_all_stages={raw_completed!r})'
        )
        workflow_errors.append(msg)
        confirmed_violation_errors.append(msg)
        mech_errors.append(msg)

    locked_ent = exec_result.get('locked_contact_entity')
    locked_ent_str = str(locked_ent).strip() if isinstance(locked_ent, str) and locked_ent.strip() else None

    if 'contact_entity_switched' not in exec_result:
        ent_switched = True
        msg = 'missing_exec_contact_entity_switched'
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)
    else:
        raw_switched = exec_result.get('contact_entity_switched')
        if _is_strict_bool(raw_switched):
            ent_switched = raw_switched
            if ent_switched:
                confirmed_violation_errors.append('contact_entity_switched_during_execution')
                mech_errors.append('contact_entity_switched_during_execution')
        else:
            ent_switched = True
            msg = f'invalid_contact_entity_switched_type({type(raw_switched).__name__}:{raw_switched!r})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)

    link_status = str(exec_result.get('predicted_target_contact_link_status') or '').strip()
    target_identity_linked = bool(
        locked_ent_str is not None
        and (not ent_switched)
        and (link_status in VALID_CONFIRMED_TARGET_IDENTITY_STATUSES)
    )

    if locked_ent_str is None:
        missing_evidence_errors.append('missing_locked_contact_entity')
        mech_errors.append('missing_locked_contact_entity')

    # 2) 强制 exec_result 自身与逐拍均携带非空且匹配的 processing_run_id 与 source_capture_run_id
    exec_proc_id = str(exec_result.get('processing_run_id') or '').strip()
    exec_src_id = str(exec_result.get('source_capture_run_id') or '').strip()
    ref_proc_id = str(expected_processing_run_id).strip() if expected_processing_run_id is not None else exec_proc_id
    ref_src_id = str(expected_source_capture_run_id).strip() if expected_source_capture_run_id is not None else exec_src_id
    if not exec_proc_id:
        missing_evidence_errors.append('missing_exec_processing_run_id')
        mech_errors.append('missing_exec_processing_run_id')
    if not ref_proc_id:
        missing_evidence_errors.append('missing_processing_run_id')
        mech_errors.append('missing_processing_run_id')
    elif exec_proc_id and exec_proc_id != ref_proc_id:
        msg = f'exec_processing_run_id_mismatch({exec_proc_id!r}!={ref_proc_id!r})'
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    if not exec_src_id:
        missing_evidence_errors.append('missing_exec_source_capture_run_id')
        mech_errors.append('missing_exec_source_capture_run_id')
    if not ref_src_id:
        missing_evidence_errors.append('missing_source_capture_run_id')
        mech_errors.append('missing_source_capture_run_id')
    elif exec_src_id and exec_src_id != ref_src_id:
        msg = f'exec_source_capture_run_id_mismatch({exec_src_id!r}!={ref_src_id!r})'
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    rows = list(posthoc_target_trajectory or [])
    if not rows:
        missing_evidence_errors.append('missing_posthoc_target_pose_records')
        mech_errors.append('missing_posthoc_target_pose_records')

    ext_rows: list[tuple[int, Mapping[str, Any]]] = []
    lift_rows: list[tuple[int, Mapping[str, Any]]] = []
    hold_rows: list[tuple[int, Mapping[str, Any]]] = []
    missing_sim_step_count = 0
    missing_proc_id_count = 0
    missing_src_id_count = 0
    missing_contact_entity_count = 0
    nonfinite_row_count = 0

    stage_order_valid = True
    prev_global_step: int | None = None
    prev_global_t: float | None = None
    cur_stage_block: str | None = None
    finished_stages: set[str] = set()

    for idx, r in enumerate(rows):
        if not isinstance(r, Mapping):
            msg = f'row_{idx}_not_mapping'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
            continue

        row_nonfinite = False
        for fk in ('sim_time_s', 'target_max_x_m', 'target_lift_dz_m'):
            if not _is_finite_num(r.get(fk)):
                row_nonfinite = True
                msg = f'row_{idx}_nonfinite_or_missing_{fk}({r.get(fk)!r})'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
        if row_nonfinite:
            nonfinite_row_count += 1

        if 'sim_step' not in r or not _is_strict_nonneg_int(r.get('sim_step')):
            missing_sim_step_count += 1
            if missing_sim_step_count <= 3:
                msg = f'row_{idx}_missing_or_invalid_sim_step({r.get("sim_step")!r})'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
        else:
            st_cur = int(r['sim_step'])
            if prev_global_step is not None and st_cur <= prev_global_step:
                stage_order_valid = False
                msg = f'non_increasing_global_sim_step_at_{idx}({prev_global_step}->{st_cur})'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
            prev_global_step = st_cur

        if _is_finite_num(r.get('sim_time_s')):
            t_cur = float(r['sim_time_s'])
            if prev_global_t is not None and t_cur <= prev_global_t:
                stage_order_valid = False
                msg = f'non_increasing_global_sim_time_at_{idx}({prev_global_t:.6f}->{t_cur:.6f})'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
            prev_global_t = t_cur

        r_proc = str(r.get('processing_run_id') or '').strip()
        if not r_proc:
            missing_proc_id_count += 1
            if missing_proc_id_count <= 3:
                missing_evidence_errors.append(f'row_{idx}_missing_processing_run_id')
                mech_errors.append(f'row_{idx}_missing_processing_run_id')
        elif ref_proc_id and r_proc != ref_proc_id:
            msg = f'row_{idx}_processing_run_id_mismatch({r_proc!r}!={ref_proc_id!r})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)

        r_src = str(r.get('source_capture_run_id') or '').strip()
        if not r_src:
            missing_src_id_count += 1
            if missing_src_id_count <= 3:
                missing_evidence_errors.append(f'row_{idx}_missing_source_capture_run_id')
                mech_errors.append(f'row_{idx}_missing_source_capture_run_id')
        elif ref_src_id and r_src != ref_src_id:
            msg = f'row_{idx}_source_capture_run_id_mismatch({r_src!r}!={ref_src_id!r})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)

        st_name = str(r.get('stage') or '').strip()
        if st_name:
            if cur_stage_block is not None and st_name != cur_stage_block:
                finished_stages.add(cur_stage_block)
                if st_name in finished_stages:
                    stage_order_valid = False
                    msg = f'repeated_stage_segment_at_{idx}({st_name})'
                    missing_evidence_errors.append(msg)
                    mech_errors.append(msg)
            cur_stage_block = st_name

        if st_name in ('5_shelf_extract', '6_post_lift', '7_hold_2s'):
            r_ent = str(r.get('contact_entity') or '').strip()
            if not r_ent:
                missing_contact_entity_count += 1
                if missing_contact_entity_count <= 3:
                    missing_evidence_errors.append(f'row_{idx}_missing_contact_entity')
                    mech_errors.append(f'row_{idx}_missing_contact_entity')
            elif locked_ent_str is not None and r_ent != locked_ent_str:
                msg = f'row_{idx}_contact_entity_mismatch({r_ent!r}!={locked_ent_str!r})'
                confirmed_violation_errors.append(msg)
                mech_errors.append(msg)

        if st_name == '5_shelf_extract':
            ext_rows.append((idx, r))
        elif st_name == '6_post_lift':
            lift_rows.append((idx, r))
        elif st_name == '7_hold_2s':
            hold_rows.append((idx, r))

    if not ext_rows:
        missing_evidence_errors.append('missing_5_shelf_extract_rows')
        mech_errors.append('missing_5_shelf_extract_rows')
    if len(hold_rows) < int(min_hold_ticks):
        msg = f'insufficient_hold_tick_count({len(hold_rows)}<{min_hold_ticks})'
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    # 3) 阶段先后顺序校验：5_shelf_extract < (可选 6_post_lift) < 7_hold_2s
    if ext_rows and hold_rows:
        last_ext_idx, last_ext_row = ext_rows[-1]
        first_hold_idx, first_hold_row = hold_rows[0]
        if last_ext_idx >= first_hold_idx:
            stage_order_valid = False
            msg = f'invalid_stage_order_extract_after_hold(last_extract_idx={last_ext_idx}>=first_hold_idx={first_hold_idx})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
        if _is_strict_nonneg_int(last_ext_row.get('sim_step')) and _is_strict_nonneg_int(first_hold_row.get('sim_step')):
            if int(last_ext_row['sim_step']) >= int(first_hold_row['sim_step']):
                stage_order_valid = False
                msg = f"invalid_stage_step_order_extract_after_hold(extract_step={last_ext_row['sim_step']}>=hold_step={first_hold_row['sim_step']})"
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
        if _is_finite_num(last_ext_row.get('sim_time_s')) and _is_finite_num(first_hold_row.get('sim_time_s')):
            if float(last_ext_row['sim_time_s']) >= float(first_hold_row['sim_time_s']):
                stage_order_valid = False
                msg = f"invalid_stage_time_order_extract_after_hold(extract_t={last_ext_row['sim_time_s']}>=hold_t={first_hold_row['sim_time_s']})"
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
    if lift_rows:
        if ext_rows and lift_rows[0][0] <= ext_rows[-1][0]:
            stage_order_valid = False
            msg = 'invalid_stage_order_post_lift_before_extract_end'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
        if hold_rows and lift_rows[-1][0] >= hold_rows[0][0]:
            stage_order_valid = False
            msg = 'invalid_stage_order_post_lift_after_hold_start'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)

    # 3.5) 阶段边界清单（stage_records）完整核对：完整评测必须可核对抽出与保持边界（含合法 6_post_lift 外抬间隔）
    raw_stage_records = exec_result.get('stage_records')
    srecs: dict[str, Mapping[str, Any]] = {}
    stage_boundaries_verified = False
    if raw_stage_records is not None:
        if isinstance(raw_stage_records, (str, bytes, Mapping)) or not isinstance(raw_stage_records, Sequence):
            msg = f'invalid_stage_records_type({type(raw_stage_records).__name__})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
        else:
            for sr_idx, sr in enumerate(raw_stage_records):
                if not isinstance(sr, Mapping):
                    msg = f'stage_record_{sr_idx}_not_mapping'
                    missing_evidence_errors.append(msg)
                    mech_errors.append(msg)
                    continue
                sid = str(sr.get('stage_id') or '').strip()
                if not sid:
                    msg = f'stage_record_{sr_idx}_missing_stage_id'
                    missing_evidence_errors.append(msg)
                    mech_errors.append(msg)
                    continue
                if sid in srecs:
                    stage_order_valid = False
                    msg = f'duplicate_stage_record({sid})'
                    missing_evidence_errors.append(msg)
                    mech_errors.append(msg)
                    continue
                srecs[sid] = sr
                if sr.get('aborted') is True or sr.get('ok') is False or _has_nonempty_abort_marker(sr.get('abort_reason')):
                    workflow_completed = False
                    msg = f'stage_record_reports_abort_or_failure({sid})'
                    workflow_errors.append(msg)
                    confirmed_violation_errors.append(msg)
                    mech_errors.append(msg)

    def _parse_stage_bounds(sid: str) -> tuple[int, int, int] | None:
        sr = srecs.get(sid)
        if sr is None:
            return None
        s0, s1, ns = sr.get('start_step'), sr.get('end_step'), sr.get('n_steps')
        if not (_is_strict_nonneg_int(s0) and _is_strict_nonneg_int(s1) and _is_strict_nonneg_int(ns)):
            msg = f'stage_record_invalid_step_bounds({sid}:start={s0!r},end={s1!r},n={ns!r})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
            return None
        s0_i, s1_i, ns_i = int(s0), int(s1), int(ns)
        if ns_i <= 0 or (s1_i - s0_i) != ns_i:
            msg = f'stage_record_inconsistent_span({sid}:start={s0_i},end={s1_i},n={ns_i})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
            return None
        return s0_i, s1_i, ns_i

    parsed_bounds: dict[str, tuple[int, int, int]] = {}
    for st_key in ('5_shelf_extract', '6_post_lift', '7_hold_2s'):
        if st_key in srecs:
            b = _parse_stage_bounds(st_key)
            if b is not None:
                parsed_bounds[st_key] = b

    for st_key, st_rows, lbl in (
        ('5_shelf_extract', ext_rows, 'extract'),
        ('6_post_lift', lift_rows, 'post_lift'),
        ('7_hold_2s', hold_rows, 'hold'),
    ):
        if st_key not in parsed_bounds:
            continue
        s0_i, s1_i, ns_i = parsed_bounds[st_key]
        if st_key == '6_post_lift' and not st_rows:
            # 合法外抬阶段允许仅记录 stage_record 边界而不在抽样轨中逐拍输出，但若输出了行则须对齐边界
            continue
        if st_rows and all(_is_strict_nonneg_int(r.get('sim_step')) for _, r in st_rows):
            if len(st_rows) != ns_i:
                msg = f'{lbl}_rows_count_vs_stage_record_mismatch({len(st_rows)}!={ns_i})'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
            if int(st_rows[0][1]['sim_step']) != s0_i + 1:
                msg = f"{lbl}_start_step_mismatch({st_rows[0][1]['sim_step']}!={s0_i + 1})"
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
            if int(st_rows[-1][1]['sim_step']) != s1_i:
                msg = f"{lbl}_end_step_mismatch({st_rows[-1][1]['sim_step']}!={s1_i})"
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)

    if '5_shelf_extract' in parsed_bounds and '7_hold_2s' in parsed_bounds:
        _, ext_end_s, _ = parsed_bounds['5_shelf_extract']
        hold_start_s, _, _ = parsed_bounds['7_hold_2s']
        if ext_end_s > hold_start_s:
            stage_order_valid = False
            msg = f'overlapping_stage_boundaries(extract_end={ext_end_s}>hold_start={hold_start_s})'
            missing_evidence_errors.append(msg)
            mech_errors.append(msg)
        elif ext_end_s == hold_start_s:
            if '6_post_lift' in parsed_bounds:
                stage_order_valid = False
                msg = 'unexpected_6_post_lift_record_with_zero_gap_between_extract_and_hold'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
            else:
                stage_boundaries_verified = True
        else:
            # 抽出与保持之间存在间隔，必须有 6_post_lift 阶段边界完整衔接 [extract_end, hold_start]
            if '6_post_lift' not in parsed_bounds:
                msg = f'unexplained_inter_stage_gap(extract_end={ext_end_s},hold_start={hold_start_s},missing_6_post_lift_record)'
                missing_evidence_errors.append(msg)
                mech_errors.append(msg)
            else:
                l0, l1, _ = parsed_bounds['6_post_lift']
                if l0 != ext_end_s or l1 != hold_start_s:
                    msg = f'post_lift_boundary_mismatch(post_lift=[{l0},{l1}],expected=[{ext_end_s},{hold_start_s}])'
                    missing_evidence_errors.append(msg)
                    mech_errors.append(msg)
                else:
                    stage_boundaries_verified = True
    elif is_full_episode:
        missing_keys = [k for k in ('5_shelf_extract', '7_hold_2s') if k not in parsed_bounds]
        msg = f'missing_verifiable_stage_boundaries_for_full_episode(missing={missing_keys})'
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    # 4) 逐拍核对 5_shelf_extract 与 7_hold_2s 的双阶段连续性与时间步长
    extract_continuity_ok, ext_dt_err, ext_valid_ticks, ext_cont_errs = _check_stage_continuity(
        ext_rows, stage_label='extract', expected_dt_s=expected_dt_s, dt_tol_s=dt_tol_s,
    )
    for msg in ext_cont_errs:
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    hold_continuity_ok, hold_dt_err, hold_valid_finite_ticks, hold_cont_errs = _check_stage_continuity(
        hold_rows, stage_label='hold', expected_dt_s=expected_dt_s, dt_tol_s=dt_tol_s,
    )
    for msg in hold_cont_errs:
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)
    max_dt_err = max(ext_dt_err, hold_dt_err)

    # 5) 逐拍核对 7_hold_2s 最小抬升与出架净空（属确证机械违规）
    hold_worst_max_x = -float('inf')
    hold_min_dz = float('inf')
    for idx_h, (_, r) in enumerate(hold_rows):
        if not (_is_finite_num(r.get('target_max_x_m')) and _is_finite_num(r.get('target_lift_dz_m'))):
            continue
        mx = float(r['target_max_x_m'])
        dz = float(r['target_lift_dz_m'])
        hold_worst_max_x = max(hold_worst_max_x, mx)
        hold_min_dz = min(hold_min_dz, dz)
        if mx >= shelf_front_edge_x_m:
            msg = f'hold_tick_{idx_h}_inside_shelf(max_x={mx:.4f}m>={shelf_front_edge_x_m}m)'
            confirmed_violation_errors.append(msg)
            mech_errors.append(msg)
        if dz < min_lift_dz_m - 1e-6:
            msg = f'hold_tick_{idx_h}_lift_below_req(dz={dz*1000.0:.2f}mm<{min_lift_dz_m*1000.0:.1f}mm)'
            confirmed_violation_errors.append(msg)
            mech_errors.append(msg)

    # 抽出末态校验
    ext_end_ok = False
    ext_end_clr_mm: float | None = None
    if ext_rows and _is_finite_num(ext_rows[-1][1].get('target_max_x_m')):
        ex_x = float(ext_rows[-1][1]['target_max_x_m'])
        ext_end_clr_mm = round((shelf_front_edge_x_m - ex_x) * 1000.0, 2)
        ext_end_ok = bool(ex_x < shelf_front_edge_x_m)
        if not ext_end_ok:
            msg = f'extract_end_inside_shelf(max_x={ex_x:.4f}m)'
            confirmed_violation_errors.append(msg)
            mech_errors.append(msg)

    # 6) 逐拍邻物扰动统计（覆盖全部 5_shelf_extract + 7_hold_2s 要求拍，缺证与确证碰撞分列）
    required_nb_indices = [idx for idx, _ in ext_rows] + [idx for idx, _ in hold_rows]
    nb_eval = evaluate_neighbor_disturbance_sequence(
        rows,
        neighbor_init_poses=neighbor_init_poses,
        required_row_indices=required_nb_indices,
        max_displacement_m=max_neighbor_displacement_m,
        max_rotation_deg=max_neighbor_rotation_deg,
    )
    missing_evidence_errors.extend(nb_eval['missing_evidence_errors'])
    confirmed_violation_errors.extend(nb_eval['confirmed_violation_errors'])
    if not nb_eval['neighbor_disturbance_ok']:
        mech_errors.extend(nb_eval['errors'])

    continuous_hold_ticks = hold_valid_finite_ticks if hold_continuity_ok else 0
    continuous_hold_duration_s = round(continuous_hold_ticks * expected_dt_s, 4)
    if continuous_hold_duration_s < min_hold_duration_s - 1e-3:
        msg = f'continuous_hold_duration_insufficient({continuous_hold_duration_s:.4f}s<{min_hold_duration_s}s)'
        missing_evidence_errors.append(msg)
        mech_errors.append(msg)

    segment_local_metrics_ok = bool(len(mech_errors) == 0)

    if not is_full_episode:
        # 片段诊断模式：保留局部连续性/净空/邻物量测，但显式标注全程缺证且绝不报整幕成功
        missing_evidence_errors.append('segment_diagnostic_mode_full_episode_unverified')

    mechanical_hold_ok = bool(len(mech_errors) == 0 and is_full_episode)

    identity_errors: list[str] = []
    if not target_identity_linked:
        identity_errors.append(f'target_identity_unlinked({link_status or "MISSING"})')

    # 7) 类别证据严格布尔校验（拒绝 "false" / 1 / None）
    category_errors: list[str] = []
    if _is_strict_bool(category_evidence_verified):
        cat_ev_ok = category_evidence_verified
        if not cat_ev_ok:
            category_errors.append('category_grasp_evidence_not_verified')
    else:
        cat_ev_ok = False
        msg = f'invalid_category_evidence_verified_type({type(category_evidence_verified).__name__}:{category_evidence_verified!r})'
        category_errors.append(msg)
        missing_evidence_errors.append(msg)

    category_grasp_success = bool(
        is_full_episode
        and workflow_completed
        and mechanical_hold_ok
        and target_identity_linked
        and cat_ev_ok
    )
    evidence_complete = bool(len(missing_evidence_errors) == 0)
    full_episode_evidence_verified = bool(is_full_episode and stage_boundaries_verified and evidence_complete)

    hold_min_clearance_mm = (
        round((shelf_front_edge_x_m - hold_worst_max_x) * 1000.0, 2)
        if math.isfinite(hold_worst_max_x) else None
    )
    hold_min_lift_dz_mm = (
        round(hold_min_dz * 1000.0, 2)
        if math.isfinite(hold_min_dz) else None
    )

    return {
        'schema': 'strict_episode_posthoc_eval_v2',
        'evaluation_scope': evaluation_scope,
        'posthoc_evaluated': True,
        'eligible_for_physical_submission': False,
        # 四个严格解耦结论
        'workflow_completed': workflow_completed,
        'mechanical_hold_ok': mechanical_hold_ok,
        'target_identity_linked': target_identity_linked,
        'category_grasp_success': category_grasp_success,
        'posthoc_overall_pass': category_grasp_success,
        # 证据完备性、阶段边界与局部片段诊断清晰分列
        'evidence_complete': evidence_complete,
        'full_episode_evidence_verified': full_episode_evidence_verified,
        'stage_boundaries_verified': stage_boundaries_verified,
        'segment_local_metrics_ok': segment_local_metrics_ok,
        'extract_continuity_ok': extract_continuity_ok,
        'hold_continuity_ok': hold_continuity_ok,
        'extract_row_count': len(ext_rows),
        'extract_valid_finite_ticks': ext_valid_ticks,
        'neighbor_evidence_status': nb_eval['neighbor_evidence_status'],
        'category_evidence_verified_strict': cat_ev_ok,
        # 身份与来源
        'processing_run_id': ref_proc_id or None,
        'source_capture_run_id': ref_src_id or None,
        'predicted_target_contact_link_status': link_status or 'MISSING',
        'stage_order_valid': stage_order_valid,
        # 保持与末端统计（保留兼容字段 + 新增最小净空/邻物统计）
        'hold_row_count': len(hold_rows),
        'hold_valid_finite_ticks': hold_valid_finite_ticks,
        'continuous_hold_ticks': continuous_hold_ticks,
        'continuous_hold_duration_s': continuous_hold_duration_s,
        'max_dt_error_s': round(max_dt_err, 6),
        'extract_end_outside_shelf': ext_end_ok,
        'extract_end_clearance_mm': ext_end_clr_mm,
        'hold_worst_clearance_mm': hold_min_clearance_mm,
        'hold_min_clearance_mm': hold_min_clearance_mm,
        'hold_min_lift_dz_mm': hold_min_lift_dz_mm,
        'neighbor_max_displacement_m': nb_eval['neighbor_max_displacement_m'],
        'neighbor_max_rotation_deg': nb_eval['neighbor_max_rotation_deg'],
        'neighbor_disturbance_detail': nb_eval,
        'missing_fields_summary': {
            'missing_sim_step_rows': missing_sim_step_count,
            'missing_processing_run_id_rows': missing_proc_id_count,
            'missing_source_capture_run_id_rows': missing_src_id_count,
            'missing_contact_entity_rows': missing_contact_entity_count,
            'nonfinite_rows': nonfinite_row_count,
        },
        'workflow_errors': workflow_errors[:16],
        'missing_evidence_errors': missing_evidence_errors[:16],
        'confirmed_violation_errors': confirmed_violation_errors[:16],
        'mechanical_errors': mech_errors[:16],
        'identity_errors': identity_errors,
        'category_errors': category_errors,
        'reason': 'ok' if category_grasp_success else '; '.join((mech_errors + identity_errors + category_errors + missing_evidence_errors)[:8]),
    }


__all__ = [
    'VALID_CONFIRMED_TARGET_IDENTITY_STATUSES',
    'evaluate_neighbor_disturbance_sequence',
    'evaluate_strict_episode_posthoc',
]
