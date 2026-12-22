"""任务 3D.2：基于第二批 VGN 6 次真实物理失败、解析抓取正例与离线杯沿探针的诊断指标解释力分析（纯 CPU）。

严格遵守评审原则：
- 不改变任何原有默认筛选逻辑；
- 暂不制定统一 15 mm 硬阈值，不预设单一根因；
- 严格区分在线可观测诊断（online_observable）与离线真值诊断（offline_gt_exact_geom）；
- 严格分离在线算法案例（T1/T2/S1..S7）与离线存在性探针（S8 及第一批杯沿探针）。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.compound_geom_eval import load_exact_object_geometry
from mobile_manipulator.perception.grasp_diagnostics import (
    compute_offline_gt_grasp_diagnostics,
    compute_online_grasp_diagnostics,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D


def _grasp_from_dict(g: dict[str, Any]) -> GraspPose6D:
    return GraspPose6D(
        grasp_center_w=tuple(float(v) for v in g['grasp_center_w']),
        approach_dir_w=tuple(float(v) for v in g['approach_dir_w']),
        closing_axis_w=tuple(float(v) for v in g['closing_axis_w']),
        grasp_width_m=float(g['grasp_width_m']),
        label=str(g.get('label', 'grasp')),
        pregrasp_opening_m=float(g.get('pregrasp_opening_m', 0.088)),
        pregrasp_backoff_m=float(g.get('pregrasp_backoff_m', 0.075)),
        tcp_offset_z_m=float(g.get('tcp_offset_z_m', 0.142)),
        retract_mode=str(g.get('retract_mode', 'shelf_extract')),
        extract_clear_x_m=float(g.get('extract_clear_x_m', 0.80)),
    )


def _load_env_and_gt(replay_dir: Path, case_id: str):
    cdir = replay_dir / case_id
    case = load_online_observation_case(cdir)
    gt = load_offline_gt_case(cdir)
    env = UnifiedLocalEnvironment.from_replay_case(case, n_views=len(case.views))
    cfg = get_scene_cfg(case.scene_name)
    t_geom = load_exact_object_geometry(cfg.spec(gt.target_object))
    T_t = pose_matrix(gt.gt_target_pos, gt.gt_target_quat)
    neigh = []
    for nm, ninfo in gt.neighbor_objects.items():
        ng = load_exact_object_geometry(cfg.spec(nm))
        nT = pose_matrix(np.asarray(ninfo['pos_w'], dtype=np.float64), np.asarray(ninfo['quat_wxyz'], dtype=np.float64))
        neigh.append((ng, nT))
    static_boxes = []
    for sh in case.static_fixture_shapes:
        if 'local_min' in sh and 'local_max' in sh:
            lo = np.asarray(sh['local_min'], dtype=np.float64)
            hi = np.asarray(sh['local_max'], dtype=np.float64)
            static_boxes.append((0.5 * (lo + hi), np.eye(3, dtype=np.float64), 0.5 * (hi - lo)))
    return case, env, t_geom, T_t, neigh, static_boxes


def main() -> None:
    replay_dir = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
    bundle = json.loads((ROOT / 'generated/experiments/exp05_joint/task2c_physx_bundle.json').read_text(encoding='utf-8'))
    t_res = json.loads((ROOT / 'generated/experiments/exp05_joint/task2c_physx_table_results.json').read_text(encoding='utf-8'))
    s_res = json.loads((ROOT / 'generated/experiments/exp05_joint/task2c_physx_shelf_results.json').read_text(encoding='utf-8'))

    physx_by_id: dict[str, dict[str, Any]] = {}
    for src in (t_res.get('trials', []), s_res.get('trials', [])):
        for row in src:
            physx_by_id[row['trial_id']] = row

    cache = {}
    records: list[dict[str, Any]] = []
    for tr in bundle['trials']:
        tid = tr['trial_id']
        cid = tr['case_id']
        if cid not in cache:
            cache[cid] = _load_env_and_gt(replay_dir, cid)
        case, env, t_geom, T_t, neigh, static_boxes = cache[cid]
        grasp = _grasp_from_dict(tr['grasp'])
        flip = bool(tr.get('flipped_180', False))

        od = compute_online_grasp_diagnostics(grasp, env, flipped_180=flip)
        gd = compute_offline_gt_grasp_diagnostics(
            grasp,
            gt_target_geom=t_geom,
            T_world_gt_target=T_t,
            floor_z_m=case.floor_z_m,
            gt_neighbor_geoms_and_poses=neigh,
            static_box_specs=static_boxes,
            flipped_180=flip,
        )
        px = physx_by_id.get(tid, {})
        records.append(dict(
            trial_id=tid,
            case_id=cid,
            source_category=tr['source_category'],
            grasp_source=tr['grasp_source'],
            planner_name=tr['planner_name'],
            is_offline_probe=(tr['source_category'] == 'offline_existence_probe'),
            physx_success=bool(px.get('success', False)),
            physx_failure_stage=px.get('failure_stage', ''),
            physx_reason=px.get('reason', ''),
            physx_opening_gap_mm=px.get('opening_gap_mm'),
            physx_lift_dz_cm=px.get('lift_dz_cm'),
            grasp_width_mm=round(grasp.grasp_width_m * 1000.0, 2),
            preopen_mm=round(grasp.resolved_pregrasp_opening_m() * 1000.0, 2),
            tcp_offset_z_mm=round(grasp.tcp_offset_z_m * 1000.0, 2),
            online_diagnostics=od,
            offline_gt_diagnostics=gd,
        ))

    # 补充第一批 Batch 1 的离线杯沿成功探针（C05/C06/C07/C08）
    from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
        build_batch1_conditions,
        build_mug_manual_existence_probes,
    )
    b1_shelf = json.loads((ROOT / 'generated/experiments/exp04_batch1_diag/physx_batch1_shelf.json').read_text(encoding='utf-8'))
    b1_table = json.loads((ROOT / 'generated/experiments/exp04_batch1_diag/physx_batch1_table.json').read_text(encoding='utf-8'))
    b1_all = {**b1_table.get('physx_results', {}), **b1_shelf.get('physx_results', {})}
    for cond in build_batch1_conditions():
        cid = cond.case_id
        if 'mug' not in cid:
            continue
        if cid not in cache:
            cache[cid] = _load_env_and_gt(replay_dir, cid)
        case, env, t_geom, T_t, neigh, static_boxes = cache[cid]
        gt = load_offline_gt_case(replay_dir / cid)
        _, _, yaw_deg = cond.scenario.active_objects[cond.scenario.target_object]
        probes = build_mug_manual_existence_probes(
            gt.gt_target_pos, yaw_deg, include_hole_counterexample=False,
        )
        b1_entry = b1_all.get(cid, {})
        for p in probes:
            pid = str(p['probe_id'])
            if 'rim' not in pid:
                continue
            p_res = b1_entry.get(pid) or b1_entry.get(f'manual_mug_{pid}') or {}
            if not p_res:
                for k_ent, v_ent in b1_entry.items():
                    if isinstance(v_ent, dict) and pid in k_ent and v_ent.get('executed'):
                        p_res = v_ent
                        break
            if not p_res or not p_res.get('executed'):
                continue
            pg = p['grasp']
            od = compute_online_grasp_diagnostics(pg, env, flipped_180=False)
            gd = compute_offline_gt_grasp_diagnostics(
                pg, gt_target_geom=t_geom, T_world_gt_target=T_t,
                floor_z_m=case.floor_z_m, gt_neighbor_geoms_and_poses=neigh,
                static_box_specs=static_boxes, flipped_180=False,
            )
            records.append(dict(
                trial_id=f'B1_{cid[:3]}_{pid}',
                case_id=cid,
                source_category='offline_existence_probe',
                grasp_source='batch1_offline_mug_rim_probe',
                planner_name='self_dls',
                is_offline_probe=True,
                physx_success=bool(p_res.get('success', False)),
                physx_failure_stage=str(p_res.get('failure_stage', '')),
                physx_reason=str(p_res.get('reason', '')),
                physx_opening_gap_mm=p_res.get('opening_gap_mm'),
                physx_lift_dz_cm=p_res.get('lift_dz_cm'),
                grasp_width_mm=round(pg.grasp_width_m * 1000.0, 2),
                preopen_mm=round(pg.resolved_pregrasp_opening_m() * 1000.0, 2),
                tcp_offset_z_mm=round(pg.tcp_offset_z_m * 1000.0, 2),
                online_diagnostics=od,
                offline_gt_diagnostics=gd,
            ))

    # 计算各项指标在 PASS vs FAIL 两组间的区分统计（分开统计在线算法与含离线探针全体）
    metrics_to_compare = [
        ('online', 'effective_clamping_depth_mm'),
        ('online', 'cavity_target_z_span_mm'),
        ('online', 'cavity_target_points'),
        ('online', 'bilateral_support_balance'),
        ('online', 'bilateral_z_overlap_mm'),
        ('online', 'lateral_center_offset_mm'),
        ('online', 'mean_antipodal_angle_err_deg'),
        ('online', 'palm_vs_target_clearance_mm'),
        ('online', 'eccentricity_xy_mm'),
        ('online', 'cavity_unknown_ratio'),
        ('online', 'approach_pitch_from_down_deg'),
        ('offline_gt', 'effective_clamping_depth_mm'),
        ('offline_gt', 'cavity_target_z_span_mm'),
        ('offline_gt', 'bilateral_support_balance'),
        ('offline_gt', 'bilateral_z_overlap_mm'),
        ('offline_gt', 'lateral_center_offset_mm'),
        ('offline_gt', 'mean_antipodal_angle_err_deg'),
        ('offline_gt', 'gt_palm_vs_target_exact_clearance_mm'),
        ('offline_gt', 'eccentricity_xy_mm'),
        ('offline_gt', 'fingertip_below_target_top_mm'),
    ]

    def _separation_stats(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for src_kind, mkey in metrics_to_compare:
            dkey = 'online_diagnostics' if src_kind == 'online' else 'offline_gt_diagnostics'
            pass_vals = [float(r[dkey][mkey]) for r in subset if r['physx_success'] and r[dkey].get(mkey) is not None]
            fail_vals = [float(r[dkey][mkey]) for r in subset if (not r['physx_success']) and r[dkey].get(mkey) is not None]
            if not pass_vals or not fail_vals:
                continue
            # 简单双向 AUC 估计（方向自动识别，仅用于解释力排序，非阈值裁决）
            wins = sum(1.0 if p > f else (0.5 if p == f else 0.0) for p in pass_vals for f in fail_vals)
            auc_hi = wins / (len(pass_vals) * len(fail_vals))
            auc = max(auc_hi, 1.0 - auc_hi)
            direction = 'higher_better' if auc_hi >= 0.5 else 'lower_better'
            rows.append(dict(
                source=src_kind,
                metric=mkey,
                n_pass=len(pass_vals),
                n_fail=len(fail_vals),
                pass_median=round(float(np.median(pass_vals)), 2),
                pass_min_max=[round(min(pass_vals), 2), round(max(pass_vals), 2)],
                fail_median=round(float(np.median(fail_vals)), 2),
                fail_min_max=[round(min(fail_vals), 2), round(max(fail_vals), 2)],
                roc_auc=round(float(auc), 3),
                direction=direction,
            ))
        rows.sort(key=lambda x: -x['roc_auc'])
        return rows

    online_only = [r for r in records if not r['is_offline_probe']]
    out = dict(
        note='独立诊断解释力分析（严格不设统一 15 mm 硬阈值，不修改原有默认筛选器）',
        n_total_trials=len(records),
        n_online_trials=len(online_only),
        n_offline_probes=len(records) - len(online_only),
        metric_separation_all=_separation_stats(records),
        metric_separation_online_only=_separation_stats(online_only),
        trials=records,
    )
    out_dir = ROOT / 'generated/experiments/exp06_batch3/task3d'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'task3d2_batch2_physx_diagnostics.json'
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Task3D.2] Analyzed {len(records)} trials -> {out_path}')
    for r in records:
        od = r['online_diagnostics']
        gd = r['offline_gt_diagnostics']
        tag = 'PASS' if r['physx_success'] else 'FAIL'
        print(
            f"  {r['trial_id']:28s} [{tag}] ({r['grasp_source'][:16]:16s}) | "
            f"on_depth={od['effective_clamping_depth_mm']:5.1f}mm gt_depth={gd['effective_clamping_depth_mm']:5.1f}mm | "
            f"gt_bilat={str(gd['has_bilateral_support']):5s}(bal={gd['bilateral_support_balance']:.2f},ovZ={gd['bilateral_z_overlap_mm']:4.1f}mm) | "
            f"on_unk={od['cavity_unknown_ratio']:.2f} | gt_eccXY={gd['eccentricity_xy_mm']:5.1f}mm | pitch={od['approach_pitch_from_down_deg']:5.1f}deg"
        )


if __name__ == '__main__':
    main()
