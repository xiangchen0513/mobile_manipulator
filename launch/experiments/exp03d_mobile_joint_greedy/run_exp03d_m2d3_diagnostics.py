"""M2D-3 同初态多动作顺序配对诊断与第三章探索性物理样本采集脚本。

核心目标：
1. 在代表性自然受限货架场景上，保持完全相同的初始状态与感知/执行后端，配对比较六种决策/顺序策略：
   - O1_Direct       : [V1] -> 直接抓取
   - O2_ObsFirst     : [V1] -> 初始站位先观察 -> 抓取
   - O3_MoveFirst    : [V1] -> 先移动底盘 -> 不重观察直接抓取
   - O4_ObsThenMove  : [V1] -> 初始观察 -> 移动底盘 -> 移后重观察 -> 抓取
   - O5_MoveThenObs  : [V1] -> 直接先移动底盘 -> 移后重观察 -> 抓取
   - B5_Joint_Greedy : 同候选单步联合贪心
2. 客观识别“单步贪心或固定规则失败/代价劣势、但另一合理动作序列成功”的自然场景，
   并严格保留 H1–H4 独立未见布局不参与本阶段调参；
3. 同步采集适度规模的第三章探索性物理执行样本（覆盖跨物体、跨候选排名、跨观察质量的正负样本），
   严格遵守白名单特征隔离与未执行候选空标签规范。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.segmenter import DegradedSegmenter, OracleSegmenter
from mobile_manipulator.perception.task_frame import BasePose2D
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)
from mobile_manipulator.tasks.mobile_baselines import MobileGraspEpisodeRunner
from mobile_manipulator.tasks.shelf_scenarios import build_m2d_benchmark_scenarios

ORDER_POLICIES: tuple[str, ...] = (
    'O1_Direct',
    'O2_ObsFirst',
    'O3_MoveFirst',
    'O4_ObsThenMove',
    'O5_MoveThenObs',
    'O5b_MoveThen2Obs',
    'B5_Joint_Greedy',
)

# 固定终点对照用已知可行侧移站位（用于分离“观察改变目标站位”与“同终点下观察顺序差异”）
FIXED_GOAL_CONTROLS: dict[str, BasePose2D] = {
    'S6_sidewall_view_grasp_conflict': BasePose2D(0.42, 0.24, 0.0),
    'M1_front_barrier_lateral_pocket': BasePose2D(0.42, -0.22, 0.0),
}

DEFAULT_DIAG_SCENARIOS: tuple[str, ...] = (
    'S1a_clear_shouldered_bottle',
    'S3a_deep30_mobile_advance',
    'S5_compound_hidden_obstacle',
    'S6_sidewall_view_grasp_conflict',
    'M1_front_barrier_lateral_pocket',
    'M4_occ_hidden_trap_bottle',
)


def main():
    parser = argparse.ArgumentParser(description='M2D-3 Same-Initial-State Action-Order Diagnostics & Exploratory Ch.3 Samples')
    parser.add_argument('--scene', choices=('exp03c_shelf35', 'exp03c_shelf30'), default='exp03c_shelf35')
    parser.add_argument('--segmenter', choices=('oracle', 'degraded'), default='oracle')
    parser.add_argument('--deg-condition', type=str, default='N3_moderate')
    parser.add_argument('--deg-seed', type=int, default=101)
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--scenarios', nargs='*', default=None)
    parser.add_argument('--policies', nargs='*', default=None)
    parser.add_argument('--collect-ch3-probes', action='store_true', default=False)
    parser.add_argument('--run-fixed-goal-control', action='store_true', default=False)
    parser.add_argument('--resume-dir', type=Path, default=None, help='从已保存的 episodes_incremental.jsonl 续跑探针并合并汇总')
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--extra-unbudgeted-sample', type=int, default=0)
    parser.add_argument('--render-every', type=int, default=4)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=True,
        enable_cameras=True,
    )
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.resume_dir or args.out or (ROOT / 'generated/experiments/exp03d_mobile_joint_greedy' / f'{ts}_m2d3_action_order_{args.scene}_{args.segmenter}')
    out_dir.mkdir(parents=True, exist_ok=True)

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=0.50)
    if args.segmenter == 'oracle':
        segmenter = OracleSegmenter(min_target_pixels=100)
    else:
        segmenter = DegradedSegmenter(condition_id=args.deg_condition, seed=args.deg_seed, min_target_pixels=100)

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=args.scene,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    try:
        gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
        runner = MobileGraspEpisodeRunner(
            runtime,
            rm4d=rm4d,
            planner=planner,
            segmenter=segmenter,
            gt_validator=gt_val,
            k_plan_budget=args.k_plan,
            extra_unbudgeted_plan_sample=args.extra_unbudgeted_sample,
            run_id=out_dir.name,
            render=not args.headless,
            render_every=args.render_every,
            verbose=True,
        )

        bench = {s.scenario_id: s for s in build_m2d_benchmark_scenarios(scene_filter=args.scene)}
        if args.scenarios:
            scenarios = [s for sid, s in bench.items() if any(tok in sid for tok in args.scenarios)]
        elif args.scene == 'exp03c_shelf35':
            scenarios = [bench[sid] for sid in DEFAULT_DIAG_SCENARIOS if sid in bench]
        else:
            scenarios = list(bench.values())
        active_policies = tuple(args.policies) if args.policies else ORDER_POLICIES

        print(
            f'\n[M2D-3] Running {len(active_policies)} action-order policies x {len(scenarios)} scenarios '
            f'= {len(active_policies) * len(scenarios)} paired PhysX episodes...',
            flush=True,
        )

        all_rows: list[dict] = []
        cand_records: list[dict] = []
        per_scenario_findings: list[dict] = []
        ckpt_ep_path = out_dir / 'episodes_incremental.jsonl'
        ckpt_ch3_path = out_dir / 'exploratory_ch3_dataset.jsonl'

        existing_keys: set[tuple[str, str]] = set()
        if args.resume_dir is not None and ckpt_ep_path.exists():
            for line in ckpt_ep_path.open('r', encoding='utf-8'):
                if line.strip():
                    r = json.loads(line)
                    all_rows.append(r)
                    existing_keys.add((r['scenario_id'], r['policy_name']))
            if ckpt_ch3_path.exists():
                for line in ckpt_ch3_path.open('r', encoding='utf-8'):
                    if line.strip():
                        cand_records.append(json.loads(line))
            print(f'[M2D-3 RESUME] Loaded {len(all_rows)} episodes & {len(cand_records)} Ch.3 records from {out_dir}', flush=True)

        for sc_i, spec in enumerate(scenarios, 1):
            print(f'\n=== Action-Order Diagnostic [{sc_i}/{len(scenarios)}] {spec.scenario_id} ===', flush=True)
            sc_map: dict[str, dict] = {r['policy_name']: r for r in all_rows if r['scenario_id'] == spec.scenario_id}
            for pol in active_policies:
                if (spec.scenario_id, pol) in existing_keys:
                    r_ex = sc_map[pol]
                    print(f'  [{pol:16s}] [CACHED] {"PASS" if r_ex["success"] else "FAIL@" + r_ex["failure_stage"]}', flush=True)
                    continue
                ep_cands: list[dict] = []
                res = runner.run_episode(
                    spec, pol,
                    candidate_records_out=ep_cands,
                    extra_metadata=dict(m2d_phase='M2D.5_order_diag'),
                )
                row = res.to_dict()
                all_rows.append(row)
                cand_records.extend(ep_cands)
                with ckpt_ep_path.open('a', encoding='utf-8') as fe:
                    fe.write(json.dumps(row, ensure_ascii=False) + '\n')
                with ckpt_ch3_path.open('a', encoding='utf-8') as fc:
                    for rec in ep_cands:
                        fc.write(json.dumps(rec, ensure_ascii=False) + '\n')
                sc_map[pol] = row
                print(
                    f'  [{pol:16s}] {"PASS" if res.success else "FAIL@" + res.failure_stage:22s} '
                    f'| v={res.num_views} m={res.num_base_moves} trans={res.base_translation_m:.2f}m '
                    f'arm={res.arm_joint_travel_rad:.1f}rad cost={res.composite_motion_cost:.2f} '
                    f'| dec={res.decided_grasp_candidate_id} exec={res.executed_grasp_candidate_id} '
                    f'| gtOK={res.selected_offline_gt_ok} | col={res.physical_collision}',
                    flush=True,
                )

            passing = [p for p, r in sc_map.items() if r['success']]
            best_pass = min(passing, key=lambda p: sc_map[p]['composite_motion_cost']) if passing else None
            greedy_ok = bool(sc_map['B5_Joint_Greedy']['success']) if 'B5_Joint_Greedy' in sc_map else None
            greedy_cost = sc_map['B5_Joint_Greedy']['composite_motion_cost'] if 'B5_Joint_Greedy' in sc_map else None
            per_scenario_findings.append(dict(
                scenario_id=spec.scenario_id,
                passing_orders=passing,
                best_cost_passing_order=best_pass,
                best_cost=sc_map[best_pass]['composite_motion_cost'] if best_pass else None,
                greedy_success=greedy_ok,
                greedy_cost=greedy_cost,
                greedy_beaten_by_other_order=bool(
                    greedy_ok is not None and (
                        (not greedy_ok and len(passing) > 0)
                        or (greedy_ok and best_pass is not None and sc_map[best_pass]['composite_motion_cost'] < greedy_cost - 0.35)
                    )
                ),
                move_then_obs_vs_obs_then_move=dict(
                    O4_ok=bool(sc_map['O4_ObsThenMove']['success']) if 'O4_ObsThenMove' in sc_map else None,
                    O4_cost=sc_map['O4_ObsThenMove']['composite_motion_cost'] if 'O4_ObsThenMove' in sc_map else None,
                    O5_ok=bool(sc_map['O5_MoveThenObs']['success']) if 'O5_MoveThenObs' in sc_map else None,
                    O5_cost=sc_map['O5_MoveThenObs']['composite_motion_cost'] if 'O5_MoveThenObs' in sc_map else None,
                    O5b_ok=bool(sc_map['O5b_MoveThen2Obs']['success']) if 'O5b_MoveThen2Obs' in sc_map else None,
                    O5b_cost=sc_map['O5b_MoveThen2Obs']['composite_motion_cost'] if 'O5b_MoveThen2Obs' in sc_map else None,
                ),
            ))

        # ---------------------------------------------------------------------
        # 固定终点对照（分离“观察改变底盘目标终点”与“同终点下观察顺序差异”）
        # ---------------------------------------------------------------------
        fixed_goal_rows: list[dict] = []
        if args.run_fixed_goal_control and args.scene == 'exp03c_shelf35':
            print('\n[M2D.5 Fixed-Goal Order Control] Comparing O4 vs O5 vs O5b under identical base goal...', flush=True)
            for sid, fixed_pose in FIXED_GOAL_CONTROLS.items():
                if sid not in bench:
                    continue
                spec = bench[sid]
                for pol in ('O4_ObsThenMove', 'O5_MoveThenObs', 'O5b_MoveThen2Obs'):
                    ep_cands = []
                    res = runner.run_episode(
                        spec, pol,
                        candidate_records_out=ep_cands,
                        extra_metadata=dict(m2d_phase='M2D.5_fixed_goal_control', fixed_goal=list(fixed_pose.as_tuple())),
                        custom_base_goal_task=fixed_pose,
                    )
                    cand_records.extend(ep_cands)
                    with ckpt_ch3_path.open('a', encoding='utf-8') as fc:
                        for rec in ep_cands:
                            fc.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    row = dict(fixed_goal=list(fixed_pose.as_tuple()), **res.to_dict())
                    fixed_goal_rows.append(row)
                    print(
                        f'  [FIXED-GOAL {sid[:16]:16s} | {pol:16s}] '
                        f'{"PASS" if res.success else "FAIL@" + res.failure_stage:18s} '
                        f'| v={res.num_views} m={res.num_base_moves} cost={res.composite_motion_cost:.2f} '
                        f'| seq={res.action_sequence_summary}',
                        flush=True,
                    )

        # ---------------------------------------------------------------------
        # 探索性 Ch.3 跨物体/跨候选排名/跨观察质量物理样本补充采集（适度规模，不铺大规模）
        # ---------------------------------------------------------------------
        probe_rows: list[dict] = []
        if args.collect_ch3_probes and args.scene == 'exp03c_shelf35':
            print('\n[M2D-3 Ch.3 Exploratory Probes] Collecting cross-object / cross-rank / degraded-obs PhysX samples...', flush=True)
            deg_seg = DegradedSegmenter(condition_id='N3_moderate', seed=202, min_target_pixels=100)
            deg_runner = MobileGraspEpisodeRunner(
                runtime,
                rm4d=rm4d,
                planner=planner,
                segmenter=deg_seg,
                gt_validator=gt_val,
                k_plan_budget=args.k_plan,
                extra_unbudgeted_plan_sample=args.extra_unbudgeted_sample,
                run_id=f'{out_dir.name}_degN3mod',
                render=not args.headless,
                render_every=args.render_every,
                verbose=False,
            )
            sev_seg = DegradedSegmenter(condition_id='N3_hard', seed=303, min_target_pixels=80)
            sev_runner = MobileGraspEpisodeRunner(
                runtime,
                rm4d=rm4d,
                planner=planner,
                segmenter=sev_seg,
                gt_validator=gt_val,
                k_plan_budget=args.k_plan,
                extra_unbudgeted_plan_sample=args.extra_unbudgeted_sample,
                run_id=f'{out_dir.name}_degN3hard',
                render=not args.headless,
                render_every=args.render_every,
                verbose=False,
            )
            probe_specs = [
                # 1) 跨物体 + 跨候选排名（请求排名超出可行数时严格标为 rank_unavailable，绝不静默回退首选）
                (runner, 'S1a_clear_shouldered_bottle', 'O1_Direct', 4, 'oracle_rank4_bottle'),
                (runner, 'S1a_clear_shouldered_bottle', 'O1_Direct', 7, 'oracle_rank7_bottle'),
                (runner, 'S2a_front_occ_shouldered_bottle', 'O1_Direct', 2, 'oracle_1v_occ_rank2_bottle'),
                (runner, 'S2b_heavy_occ_can_wide_recovery', 'O5_MoveThenObs', 3, 'oracle_rank3_can_wide'),
                (runner, 'M2_deep_lateral_corner_box', 'O5_MoveThenObs', 2, 'oracle_rank2_box_tall'),
                (runner, 'M3_deep_center_cluttered_can', 'O5_MoveThenObs', 2, 'oracle_rank2_can'),
                (runner, 'S6_sidewall_view_grasp_conflict', 'O5_MoveThenObs', 3, 'oracle_rank3_bottle_slim'),
                # 2) 跨观察质量（N3_moderate 与 N3_hard 退化感知）
                (deg_runner, 'S1a_clear_shouldered_bottle', 'O1_Direct', 1, 'degN3mod_1v_bottle'),
                (deg_runner, 'S2a_front_occ_shouldered_bottle', 'O1_Direct', 1, 'degN3mod_1v_occ_bottle'),
                (deg_runner, 'S5_compound_hidden_obstacle', 'O3_MoveFirst', 1, 'degN3mod_move_noobs_bottle'),
                (deg_runner, 'M2_deep_lateral_corner_box', 'O5_MoveThenObs', 1, 'degN3mod_mvo_box_tall'),
                (deg_runner, 'M3_deep_center_cluttered_can', 'O5_MoveThenObs', 1, 'degN3mod_mvo_can'),
                (sev_runner, 'S1a_clear_shouldered_bottle', 'O1_Direct', 1, 'degN3hard_1v_bottle'),
                (sev_runner, 'M2_deep_lateral_corner_box', 'O3_MoveFirst', 1, 'degN3hard_move_noobs_box_tall'),
                (sev_runner, 'S6_sidewall_view_grasp_conflict', 'O5_MoveThenObs', 1, 'degN3hard_mvo_bottle_slim'),
            ]
            for p_runner, sid, pol, rk, tag in probe_specs:
                if sid not in bench:
                    continue
                ep_cands = []
                res = p_runner.run_episode(
                    bench[sid], pol,
                    candidate_records_out=ep_cands,
                    extra_metadata=dict(m2d_phase='M2D.5_ch3_probe', probe_tag=tag, requested_rank=rk),
                    grasp_rank_override=rk,
                )
                cand_records.extend(ep_cands)
                with ckpt_ch3_path.open('a', encoding='utf-8') as fc:
                    for rec in ep_cands:
                        fc.write(json.dumps(rec, ensure_ascii=False) + '\n')
                probe_rows.append(dict(probe_tag=tag, rank_override=rk, **res.to_dict()))
                print(
                    f'  [PROBE {tag:28s}] {"PASS" if res.success else "FAIL@" + res.failure_stage:26s} '
                    f'| obj={res.target_object:11s} | req_rk={res.requested_grasp_rank} act_rk={res.selected_grasp_rank} '
                    f'status={res.probe_sampling_status} | col={res.physical_collision}',
                    flush=True,
                )

        # 按动作顺序汇总统计
        order_agg = []
        for pol in active_policies:
            sub = [r for r in all_rows if r['policy_name'] == pol]
            if not sub:
                continue
            order_agg.append(dict(
                policy_name=pol,
                pass_count=sum(1 for r in sub if r['success']),
                total=len(sub),
                success_rate=round(sum(1 for r in sub if r['success']) / max(1, len(sub)), 4),
                collisions=sum(1 for r in sub if r['physical_collision']),
                mean_views=round(float(np.mean([r['num_views'] for r in sub])), 2),
                mean_base_moves=round(float(np.mean([r['num_base_moves'] for r in sub])), 2),
                mean_base_trans_m=round(float(np.mean([r['base_translation_m'] for r in sub])), 4),
                mean_arm_travel_rad=round(float(np.mean([r['arm_joint_travel_rad'] for r in sub])), 4),
                mean_composite_cost=round(float(np.mean([r['composite_motion_cost'] for r in sub])), 4),
                mean_sim_duration_s=round(float(np.mean([r['sim_duration_s'] for r in sub])), 3),
            ))

        csv_path = out_dir / 'action_order_matrix.csv'
        fieldnames = [
            'scenario_id', 'policy_name', 'init_target_found', 'init_target_raw_pixels',
            'success', 'executed_grasp', 'physical_collision',
            'failure_stage', 'reason', 'num_views', 'num_base_moves', 'base_translation_m',
            'base_rotation_rad', 'arm_joint_travel_rad', 'composite_motion_cost', 'sim_duration_s',
            'decided_grasp_candidate_id', 'executed_grasp_candidate_id', 'forced_termination_reason',
            'grasped_without_post_move_view', 'final_center_err_mm', 'final_local_unknown_ratio',
            'selected_offline_gt_ok', 'base_hold_peak_trans_mm',
        ]
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in all_rows:
                w.writerow({k: r.get(k) for k in fieldnames})

        exec_recs = [r for r in cand_records if r['executed']]
        n_pos = sum(1 for r in exec_recs if r['physical_grasp_success'] is True)
        n_neg = sum(1 for r in exec_recs if r['physical_grasp_success'] is False)
        by_obj = {}
        for r in exec_recs:
            obj = r['experiment_metadata'].get('target_object', 'unknown')
            by_obj.setdefault(obj, {'pass': 0, 'fail': 0})
            by_obj[obj]['pass' if r['physical_grasp_success'] else 'fail'] += 1

        summary = dict(
            stage='M2D.5_order_diag',
            scene=args.scene,
            segmenter=args.segmenter,
            scenarios=[s.scenario_id for s in scenarios],
            policies=list(active_policies),
            order_aggregates=order_agg,
            per_scenario_findings=per_scenario_findings,
            fixed_goal_controls=fixed_goal_rows,
            ch3_exploratory_audit=dict(
                total_records=len(cand_records),
                executed_total=len(exec_recs),
                executed_pass=n_pos,
                executed_fail=n_neg,
                executed_by_object=by_obj,
                unexecuted_null_verified=all(
                    (r['physical_grasp_success'] is None and r['physical_collision'] is None)
                    for r in cand_records if not r['executed']
                ),
            ),
            order_episodes=all_rows,
            probe_episodes=probe_rows,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

        print('\n================ [M2D-3 ACTION-ORDER SUMMARY] ================', flush=True)
        for a in order_agg:
            print(
                f"  {a['policy_name']:16s} | PASS={a['pass_count']}/{a['total']} ({a['success_rate']*100:5.1f}%) "
                f"| Col={a['collisions']} | v={a['mean_views']} m={a['mean_base_moves']} "
                f"trans={a['mean_base_trans_m']:.2f}m cost={a['mean_composite_cost']:.2f}",
                flush=True,
            )
        print(f'[M2D-3] Ch.3 exploratory dataset: {len(cand_records)} total, {len(exec_recs)} exec ({n_pos} PASS / {n_neg} FAIL), by_obj={by_obj}', flush=True)
        print(f'[M2D-3] Saved to {out_dir}', flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
