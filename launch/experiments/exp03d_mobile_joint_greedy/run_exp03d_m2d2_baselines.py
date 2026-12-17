"""M2D-2 五组传统基线公平配对评测脚本（同感知/融合/全自由度 6-DoF 执行后端，不人为削弱基线）。

五组基线：
  1. B1_1V_Direct            单视角直抓（静止底盘，仅初始视角）
  2. B2_FixedBase_FixedSeq   固定底盘固定序列观察（静止底盘，固定 3 视角）
  3. B3_FixedBase_Adaptive   固定底盘自适应观察（静止底盘，最多 3 视角 + 在线高置信早停）
  4. B4_Staged_ObsThenMove   先观察后移动分阶段方法（初始观察 -> 条件 RM4D 选位移动 -> 移后重观察 -> 抓取）
  5. B5_Joint_Greedy         同候选联合贪心（与未来 Ch.4 Masked PPO 完全共用 DynamicActionSet: view ∪ base ∪ grasp）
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
from mobile_manipulator.perception.segmenter import DegradedSegmenter, OracleSegmenter, SemanticSegmenter
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)
from mobile_manipulator.tasks.mobile_baselines import MobileGraspEpisodeRunner
from mobile_manipulator.tasks.shelf_scenarios import build_m2d_benchmark_scenarios

FIVE_BASELINES: tuple[str, ...] = (
    'B1_1V_Direct',
    'B2_FixedBase_FixedSeq',
    'B3_FixedBase_Adaptive',
    'B4_Staged_ObsThenMove',
    'B5_Joint_Greedy',
)

M2D5_EXTENDED_BASELINES: tuple[str, ...] = (
    'B1_1V_Direct',
    'B2_FixedBase_FixedSeq',
    'B3_FixedBase_Adaptive',
    'B4_Staged_ObsThenMove',
    'B4b_Staged_2Moves',
    'B5_Joint_Greedy',
    'B5b_Joint_Greedy_ReqPostView',
    'B6_Rule_Hybrid_InitDetect',
)


def _aggregate_policy(rows: list[dict], policy_name: str) -> dict:
    sub = [r for r in rows if r['policy_name'] == policy_name]
    feas = [r for r in sub if r['category'] != 'S7']
    neg = [r for r in sub if r['category'] == 'S7']
    stat_sub = [r for r in feas if r['category'] in ('S1', 'S2', 'S5', 'S3') and 'mobile_advance' not in r['scenario_id']]
    mob_sub = [r for r in feas if r not in stat_sub]
    init_vis_sub = [r for r in feas if r.get('init_target_found', True)]
    zero_px_sub = [r for r in feas if not r.get('init_target_found', True)]

    def _rate(items):
        return round(sum(1 for x in items if x['success']) / max(1, len(items)), 4) if items else None

    def _mean(items, key):
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _max_val(items, key):
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        return round(float(max(vals)), 3) if vals else None

    return dict(
        policy_name=policy_name,
        n_total=len(sub),
        n_feasible_tasks=len(feas),
        feasible_pass_count=sum(1 for x in feas if x['success']),
        feasible_success_rate=_rate(feas),
        init_visible_subset_pass=f"{sum(1 for x in init_vis_sub if x['success'])}/{len(init_vis_sub)}",
        init_visible_subset_rate=_rate(init_vis_sub),
        zero_px_recovery_subset_pass=f"{sum(1 for x in zero_px_sub if x['success'])}/{len(zero_px_sub)}",
        zero_px_recovery_subset_rate=_rate(zero_px_sub),
        stationary_subset_pass=f"{sum(1 for x in stat_sub if x['success'])}/{len(stat_sub)}",
        stationary_subset_rate=_rate(stat_sub),
        mobile_subset_pass=f"{sum(1 for x in mob_sub if x['success'])}/{len(mob_sub)}",
        mobile_subset_rate=_rate(mob_sub),
        infeasible_safe_reject=f"{sum(1 for x in neg if (not x['success'] and not x['physical_collision']))}/{len(neg)}",
        total_physical_collisions=sum(1 for x in sub if x['physical_collision']),
        grasped_without_post_move_view_count=sum(1 for x in feas if x.get('grasped_without_post_move_view')),
        mean_views=_mean(feas, 'num_views'),
        mean_base_moves=_mean(feas, 'num_base_moves'),
        mean_base_translation_m=_mean(feas, 'base_translation_m'),
        mean_base_rotation_deg=round(math.degrees(_mean(feas, 'base_rotation_rad') or 0.0), 2),
        mean_arm_travel_rad=_mean(feas, 'arm_joint_travel_rad'),
        mean_composite_cost=_mean(feas, 'composite_motion_cost'),
        mean_sim_duration_s=_mean(feas, 'sim_duration_s'),
        max_base_hold_peak_trans_mm=_max_val(sub, 'base_hold_peak_trans_mm'),
        max_base_hold_final_trans_mm=_max_val(sub, 'base_hold_final_trans_mm'),
    )


def main():
    parser = argparse.ArgumentParser(description='M2D-2 Five Traditional Baselines Paired Evaluation')
    parser.add_argument('--scene', choices=('exp03c_shelf35', 'exp03c_shelf30'), default='exp03c_shelf35')
    parser.add_argument('--segmenter', choices=('oracle', 'degraded', 'semantic'), default='oracle')
    parser.add_argument('--deg-condition', type=str, default='N3_moderate')
    parser.add_argument('--deg-seed', type=int, default=101)
    parser.add_argument(
        '--checkpoint', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt',
    )
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--scenarios', nargs='*', default=None)
    parser.add_argument('--policies', nargs='*', default=None)
    parser.add_argument('--suite', choices=('five', 'm2d5'), default='five')
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--extra-unbudgeted-sample', type=int, default=0)
    parser.add_argument('--resume-dir', type=Path, default=None)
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
    tag = 'm2d5_baselines' if args.suite == 'm2d5' else 'm2d2_baselines'
    out_dir = args.resume_dir or args.out or (ROOT / 'generated/experiments/exp03d_mobile_joint_greedy' / f'{ts}_{tag}_{args.scene}_{args.segmenter}')
    out_dir.mkdir(parents=True, exist_ok=True)

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=0.50)
    if args.segmenter == 'oracle':
        segmenter = OracleSegmenter(min_target_pixels=100)
    elif args.segmenter == 'degraded':
        segmenter = DegradedSegmenter(condition_id=args.deg_condition, seed=args.deg_seed, min_target_pixels=100)
    else:
        segmenter = SemanticSegmenter(args.checkpoint, device='cpu')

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

        scenarios = build_m2d_benchmark_scenarios(scene_filter=args.scene)
        if args.scenarios:
            scenarios = [s for s in scenarios if any(tok in s.scenario_id for tok in args.scenarios)]
        default_pols = M2D5_EXTENDED_BASELINES if args.suite == 'm2d5' else FIVE_BASELINES
        policies = tuple(args.policies) if args.policies else default_pols

        print(
            f'\n[M2D-2/{args.suite}] Running {len(policies)} baselines x {len(scenarios)} scenarios '
            f'= {len(policies) * len(scenarios)} paired PhysX episodes (scene={args.scene}, seg={args.segmenter}, unb={args.extra_unbudgeted_sample})...',
            flush=True,
        )

        all_rows: list[dict] = []
        cand_records: list[dict] = []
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
            print(f'[RESUME] Loaded {len(all_rows)} episodes & {len(cand_records)} Ch.3 records', flush=True)

        for sc_i, spec in enumerate(scenarios, 1):
            print(f'\n=== Scenario [{sc_i}/{len(scenarios)}] {spec.scenario_id} ({spec.category}) ===', flush=True)
            for pol in policies:
                if (spec.scenario_id, pol) in existing_keys:
                    print(f'  [{pol:28s}] [CACHED]', flush=True)
                    continue
                ep_cands: list[dict] = []
                res = runner.run_episode(
                    spec, pol,
                    candidate_records_out=ep_cands,
                    extra_metadata=dict(m2d_phase='M2D.5' if args.suite == 'm2d5' else 'M2D-2'),
                )
                row = res.to_dict()
                all_rows.append(row)
                cand_records.extend(ep_cands)
                with ckpt_ep_path.open('a', encoding='utf-8') as fe:
                    fe.write(json.dumps(row, ensure_ascii=False) + '\n')
                with ckpt_ch3_path.open('a', encoding='utf-8') as fc:
                    for rec in ep_cands:
                        fc.write(json.dumps(rec, ensure_ascii=False) + '\n')
                print(
                    f'  [{pol:28s}] {"PASS" if res.success else "FAIL@" + res.failure_stage:22s} '
                    f'| v={res.num_views} m={res.num_base_moves} trans={res.base_translation_m:.2f}m '
                    f'arm={res.arm_joint_travel_rad:.1f}rad cost={res.composite_motion_cost:.2f} '
                    f'| dec={res.decided_grasp_candidate_id} exec={res.executed_grasp_candidate_id} '
                    f'| noPV={res.grasped_without_post_move_view} | col={res.physical_collision}',
                    flush=True,
                )

        agg = [_aggregate_policy(all_rows, pol) for pol in policies]

        # 导出便于人工与 Codex 审阅的配对矩阵 CSV
        csv_path = out_dir / 'paired_matrix.csv'
        fieldnames = [
            'scenario_id', 'category', 'policy_name', 'init_target_found', 'init_target_mask_pixels',
            'init_target_raw_pixels', 'success', 'executed_grasp', 'physical_collision',
            'failure_stage', 'reason', 'num_views', 'num_base_moves', 'base_translation_m',
            'base_rotation_rad', 'arm_joint_travel_rad', 'composite_motion_cost', 'sim_duration_s',
            'decided_grasp_candidate_id', 'executed_grasp_candidate_id', 'decided_grasp_rank',
            'selected_grasp_rank', 'forced_termination_reason', 'grasped_without_post_move_view',
            'final_center_err_mm', 'final_width_err_mm', 'final_local_unknown_ratio',
            'selected_offline_gt_ok', 'extracted_end_clearance_m', 'hold_end_clearance_m',
            'base_hold_peak_trans_mm', 'base_hold_final_trans_mm', 'base_hold_peak_yaw_deg',
        ]
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in all_rows:
                w.writerow({k: r.get(k) for k in fieldnames})

        n_exec = sum(1 for r in cand_records if r['executed'])
        n_pos = sum(1 for r in cand_records if r['executed'] and r['physical_grasp_success'] is True)
        n_neg = sum(1 for r in cand_records if r['executed'] and r['physical_grasp_success'] is False)
        n_unexec_null = sum(
            1 for r in cand_records
            if (not r['executed']) and r['physical_grasp_success'] is None and r['physical_collision'] is None
        )

        summary = dict(
            stage='M2D-2',
            scene=args.scene,
            segmenter=args.segmenter,
            scenarios=[s.scenario_id for s in scenarios],
            policies=list(policies),
            policy_aggregates=agg,
            ch3_exploratory_audit=dict(
                total_records=len(cand_records),
                executed_total=n_exec,
                executed_pass=n_pos,
                executed_fail=n_neg,
                unexecuted_null_verified=f'{n_unexec_null}/{len(cand_records) - n_exec}',
            ),
            episodes=all_rows,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

        print('\n================ [M2D-2 BASELINE COMPARISON SUMMARY] ================', flush=True)
        for a in agg:
            print(
                f"  {a['policy_name']:22s} | Feas={a['feasible_pass_count']}/{a['n_feasible_tasks']} "
                f"({(a['feasible_success_rate'] or 0)*100:5.1f}%) "
                f"| Stat={a['stationary_subset_pass']:4s} | Mob={a['mobile_subset_pass']:4s} "
                f"| S7={a['infeasible_safe_reject']:3s} | Col={a['total_physical_collisions']} "
                f"| v={a['mean_views']} m={a['mean_base_moves']} cost={a['mean_composite_cost']}",
                flush=True,
            )
        print(f'[M2D-2] Saved results & {len(cand_records)} Ch.3 records (exec={n_exec}: {n_pos} PASS / {n_neg} FAIL) to {out_dir}', flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
