#!/usr/bin/env python3
"""示例四（纯 CPU，无 Isaac Sim / 无 GPU）：高层策略接入调用骨架示例。

仅演示未来高层策略如何通过公共接口：
1. 读取抓取候选库 (`GraspCandidateStore`)；
2. 查询特定底盘站位与规划器的评价记录 (`query_candidates` / `get_evaluations_for_candidate`)；
3. 根据公共评价字段选择动作（示例使用最简单的示范规则，不实现新的论文研究算法）。

运行方式：
  PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_04_high_level_policy_skeleton.py
"""
from __future__ import annotations

import json

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.grasping.candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
    GraspCandidateStore,
    make_base_pose_key,
    make_global_candidate_id,
)


def _build_synthetic_candidate_store() -> tuple[GraspCandidateStore, list[str]]:
    store = GraspCandidateStore()
    bp_current = (0.28, 0.00, 0.0)
    bp_alt = (0.34, 0.14, -0.15)
    k_cur = make_base_pose_key(bp_current)
    k_alt = make_base_pose_key(bp_alt)

    for idx, (y_off, score) in enumerate(((0.00, 0.88), (0.02, 0.93))):
        g = GraspPose6D(
            grasp_center_w=(1.05, y_off, 0.56),
            approach_dir_w=(1.0, 0.0, 0.0),
            closing_axis_w=(0.0, 1.0, 0.0),
            grasp_width_m=0.052,
            pregrasp_opening_m=0.078,
            retract_mode='shelf_extract',
        )
        cid = make_global_candidate_id('demo_case', 2, 'offcenter_analytical', f'cand_{idx}', obs_identity='synth_v1')
        store.add_candidate(GraspCandidateIntrinsicRecord.from_grasp_pose(
            candidate_id=cid, method='offcenter_analytical', method_version='demo', method_params={},
            source_subbranch='demo', case_id='demo_case', scene_name='constrained_shelf_35',
            n_views_used=2, views_used=['SV_front_mid', 'SV_left_oblique'],
            obs_base_pose_w=bp_current, grasp=g, raw_score=score, raw_rank=idx + 1,
        ))
        # 当前站位不可达，候选备选站位已规划通过（演示多站位解耦复用）
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id=cid, base_pose_key=k_cur, base_pose_w=list(bp_current),
            planner_name='self_grasp_planner_6d', eval_status='base_ik_unreachable',
            failure_stage='extract_ik_failed', flipped_180=False,
        ))
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id=cid, base_pose_key=k_alt, base_pose_w=list(bp_alt),
            planner_name='self_grasp_planner_6d', eval_status='planned_ok',
            flipped_180=False, min_joint_margin_deg=14.5 + idx * 3.0,
            pregrasp_clearance_m=0.025, approach_clearance_m=0.012, extract_clearance_m=0.015,
            held_object_checked=True, held_object_proxy_source='synthetic_demo',
        ))
    return store, [k_cur, k_alt]


def select_action_skeleton(store: GraspCandidateStore, *, current_base_key: str, candidate_base_keys: list[str]) -> dict:
    """高层策略最小调用骨架（仅示范 API 读写关系，非论文研究算法）。"""
    # 1) 先查询当前站位是否存在已规划通过的候选
    ready_here = store.query_candidates(
        base_pose_key=current_base_key,
        planner_name='self_grasp_planner_6d',
        eval_status='planned_ok',
    )
    if ready_here:
        chosen = max(ready_here, key=lambda r: float(r.raw_score or 0.0))
        return {'action_kind': 'grasp_at_current_base', 'base_pose_key': current_base_key, 'candidate_id': chosen.candidate_id}

    # 2) 若当前站位无可行解，查询其他站位评价并选择可行备选站位
    for bkey in candidate_base_keys:
        if bkey == current_base_key:
            continue
        ready_alt = store.query_candidates(
            base_pose_key=bkey,
            planner_name='self_grasp_planner_6d',
            eval_status='planned_ok',
        )
        if ready_alt:
            best = max(ready_alt, key=lambda r: float(r.raw_score or 0.0))
            evs = [
                e for e in store.get_evaluations_for_candidate(best.candidate_id)
                if e.base_pose_key == bkey and e.eval_status == 'planned_ok'
            ]
            return {
                'action_kind': 'reposition_base_then_reverify',
                'target_base_pose_key': bkey,
                'target_base_pose_w': evs[0].base_pose_w,
                'selected_candidate_id': best.candidate_id,
                'min_joint_margin_deg': evs[0].min_joint_margin_deg,
            }
    return {'action_kind': 'observe_next_view', 'reason': 'no_planned_ok_candidate_in_store'}


def main() -> int:
    store, keys = _build_synthetic_candidate_store()
    decision = select_action_skeleton(store, current_base_key=keys[0], candidate_base_keys=keys)
    report = {
        'example': 'example_04_high_level_policy_skeleton',
        'actual_algorithms_called': ['GraspCandidateStore.query_candidates', 'GraspCandidateStore.get_evaluations_for_candidate'],
        'data_kind': 'synthetic_candidate_store_records_no_sim_no_new_thesis_algorithm',
        'external_weights_or_env_required': 'none (base Python CPU only)',
        'collision_checked': False,
        'collision_note': '示例中 planned_ok 记录为合成演示数据，未经真实场景碰撞核验或底盘路径规划。',
        'eligible_for_physical_submission': False,
        'physical_executed': None,
        'physical_success': None,
        'store_summary': store.summary_by_method(exclude_offline_probes=True),
        'selected_action': decision,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
