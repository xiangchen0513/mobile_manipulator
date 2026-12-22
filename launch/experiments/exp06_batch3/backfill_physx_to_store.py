"""将任务 3E 的 12 幕真实 120 Hz CPU PhysX 验收结果（含 Self 与 cuRobo）回填至任务 3D 统一候选库。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.grasp_candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateStore,
    make_base_pose_key,
)


def main() -> None:
    store_dir = ROOT / 'generated/experiments/exp06_batch3/candidate_store'
    bun = json.loads((ROOT / 'generated/experiments/exp06_batch3/task3e/task3e_physx_bundle.json').read_text(encoding='utf-8'))
    res = json.loads((ROOT / 'generated/experiments/exp06_batch3/task3e/task3e_physx_shelf_results.json').read_text(encoding='utf-8'))
    cmp_d = json.loads((ROOT / 'generated/experiments/exp06_batch3/task3e/task3e_unified_offline_comparison.json').read_text(encoding='utf-8'))

    store = GraspCandidateStore.load(store_dir)
    bmap = {t['trial_id']: t for t in bun['trials']}
    amap = {a['trial_prefix']: a for a in cmp_d['representative_planning_audit']}

    n_added = 0
    for r in res['trials']:
        tid = str(r['trial_id'])
        bt = bmap[tid]
        pref = '_'.join(tid.split('_')[:-1])
        au = amap.get(pref, {})
        cid = f"{bt['case_id']}__2v__{bt['grasp_source']}__{bt['candidate_id']}"
        if cid not in store.candidates:
            print(f'[WARN] candidate_id not found in store: {cid}')
            continue
        rec = store.candidates[cid]
        bp_w = list(rec.obs_base_pose_w)
        bp_key = make_base_pose_key(bp_w)
        ca = r.get('contact_audit', {})
        any_unexp = bool(ca.get('any_unexpected_contact', False))
        # 严格物理结果标签：成功出架且保持 2s 记 physx_pass（在 details 中保留 contact_audit 细项），否则 physx_fail
        ev_st = 'physx_pass' if bool(r['success']) else 'physx_fail'
        ev = BasePoseEvaluationRecord(
            candidate_id=cid,
            base_pose_key=bp_key,
            base_pose_w=bp_w,
            planner_name=f"{bt['planner_name']}_physx",
            eval_status=ev_st,
            failure_stage=str(r.get('failure_stage', '')),
            reject_reason=str(r.get('reason', '')),
            ik_feasible=True,
            flipped_180=(au.get('curobo_flipped_180') if 'curobo' in bt['planner_name'] else au.get('self_flipped_180')),
            min_joint_margin_deg=au.get('self_min_margin_deg'),
            held_object_checked=True,
            held_object_proxy_source='observed_target_pointcloud_aabb',
            plan_time_ms=au.get('curobo_plan_ms') if 'curobo' in bt['planner_name'] else None,
            physx_executed=True,
            physx_outcome=(
                'pass_clean_zero_unexpected_contact' if (r['success'] and not any_unexp)
                else ('pass_with_unexpected_contact_audit' if r['success'] else f"fail:{r.get('failure_stage')}:{r.get('reason')}")
            ),
            physx_details=dict(
                trial_id=tid,
                selection_pool=bt.get('selection_pool'),
                s2_rank=bt.get('s2_rank'),
                lift_dz_cm=r.get('lift_dz_cm'),
                opening_gap_mm=r.get('opening_gap_mm'),
                ext_end_clearance_mesh_mm=r.get('ext_end_clearance_mesh_mm'),
                hold_end_clearance_mesh_mm=r.get('hold_end_clearance_mesh_mm'),
                max_hold_tilt_deg=r.get('max_hold_tilt_deg'),
                any_unexpected_contact=any_unexp,
                unexpected_counts=ca.get('unexpected_counts', {}),
                wall_s=r.get('wall_s'),
            ),
        )
        store.add_evaluation(ev)
        n_added += 1

    store.save(store_dir)
    # 同步刷新 store_build_summary.json
    sum_path = store_dir / 'store_build_summary.json'
    prev_sum = json.loads(sum_path.read_text(encoding='utf-8')) if sum_path.exists() else {}
    prev_sum['total_candidates'] = len(store.candidates)
    prev_sum['total_evaluations'] = len(store.evaluations)
    prev_sum['task3e_physx_backfilled_count'] = n_added
    prev_sum['summary_by_method'] = store.summary_by_method(exclude_offline_probes=False)
    sum_path.write_text(json.dumps(prev_sum, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Backfill] Added {n_added} Task 3E PhysX evaluations -> total_evals={len(store.evaluations)}', flush=True)


if __name__ == '__main__':
    main()
