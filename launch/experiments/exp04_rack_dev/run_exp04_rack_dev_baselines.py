"""Exp04 三层货架（exp04_rack35 / exp04_rack30）独立基线物理验证入口。

严格遵守研究与工程规范：
1. 独立于历史 M2D 入口（launch/experiments/exp03d_mobile_joint_greedy/run_exp03d_m2d2_baselines.py 保持原封不动）；
2. 明确校验加载场景为三层货架 exp04_rack35 / exp04_rack30（rack_style == 'three_tier_warehouse'）；
3. 支持分批验证：默认 `--suite pilot6` 在 6 个代表性任务（01A–01D、17、18）上运行 B3 / B4b / B5 共 18 幕；
4. 保留每个决策步（含中间决策步）的规划前不可变快照 pre_plan_features、规划调用数、运动代价与完整动作轨迹；
5. 断点续跑（--resume-dir）自动递增回合计数器并绑定新 session_tag，保证 episode_uid 与 record_uid 全局唯一；
6. 汇总全量成功率、共同成功子集观察/运动量/时间对照、碰撞与邻物最大位移扰动、以及失败大类拆解。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
import math
import os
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
from mobile_manipulator.tasks.rack_dev_scenarios import build_exp04_rack_dev_v01_scenarios

PILOT6_TASK_CODES: tuple[str, ...] = ('01A', '01B', '01C', '01D', '17', '18')
PILOT3_POLICIES: tuple[str, ...] = (
    'B3_FixedBase_Adaptive',
    'B4b_Staged_2Moves',
    'B5_Joint_Greedy',
)
EXTENDED_POLICIES: tuple[str, ...] = (
    'B1_1V_Direct',
    'B3_FixedBase_Adaptive',
    'B4b_Staged_2Moves',
    'B5_Joint_Greedy',
    'B5b_Joint_Greedy_ReqPostView',
    'B6_Rule_Hybrid_InitDetect',
)


def _aggregate_policy(rows: list[dict], policy_name: str, common_ok_sids: set[str]) -> dict:
    sub = [r for r in rows if r['policy_name'] == policy_name]
    neg = [r for r in sub if r.get('category') == 'G6_neg_ctrl']
    zpx = [r for r in sub if r.get('category') == 'G7_zero_px']
    main_pos = [r for r in sub if r.get('category') not in ('G6_neg_ctrl', 'G7_zero_px')]
    comm = [r for r in main_pos if r['scenario_id'] in common_ok_sids]

    def _mean(items, key):
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _max_val(items, key):
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        return round(float(max(vals)), 4) if vals else None

    fail_cats: dict[str, int] = {}
    for r in sub:
        fc = str(r.get('failure_category') or r.get('failure_stage') or 'unknown')
        fail_cats[fc] = fail_cats.get(fc, 0) + 1

    return dict(
        policy_name=policy_name,
        n_total=len(sub),
        n_main_pos=len(main_pos),
        main_pos_pass=sum(1 for x in main_pos if x['success']),
        main_pos_rate=round(sum(1 for x in main_pos if x['success']) / max(1, len(main_pos)), 4) if main_pos else None,
        zero_px_pass=f"{sum(1 for x in zpx if x['success'])}/{len(zpx)}" if zpx else '0/0',
        neg_safe_reject=f"{sum(1 for x in neg if (not x['success'] and not x['physical_collision']))}/{len(neg)}" if neg else '0/0',
        total_physical_collisions=sum(1 for x in sub if x['physical_collision']),
        max_obstacle_drift_mm=round((_max_val(sub, 'obstacle_max_drift_m') or 0.0) * 1000.0, 2),
        direct_to_transit_count=sum(1 for x in sub if x.get('grasp_transition_mode') == 'direct_to_transit'),
        fallback_via_home_count=sum(1 for x in sub if x.get('grasp_transition_mode') == 'fallback_via_home'),
        grasped_without_post_move_view_count=sum(1 for x in sub if x.get('grasped_without_post_move_view')),
        failure_category_counts=fail_cats,
        all_main_mean_views=_mean(main_pos, 'num_views'),
        all_main_mean_moves=_mean(main_pos, 'num_base_moves'),
        all_main_mean_trans_m=_mean(main_pos, 'base_translation_m'),
        all_main_mean_arm_rad=_mean(main_pos, 'arm_joint_travel_rad'),
        all_main_mean_cost=_mean(main_pos, 'composite_motion_cost'),
        all_main_mean_sim_s=_mean(main_pos, 'sim_duration_s'),
        all_main_mean_plan_calls=_mean(main_pos, 'total_planning_calls'),
        all_main_mean_plan_ms=_mean(main_pos, 'total_planning_ms'),
        common_ok_count=len(comm),
        common_ok_mean_views=_mean(comm, 'num_views'),
        common_ok_mean_moves=_mean(comm, 'num_base_moves'),
        common_ok_mean_trans_m=_mean(comm, 'base_translation_m'),
        common_ok_mean_arm_rad=_mean(comm, 'arm_joint_travel_rad'),
        common_ok_mean_cost=_mean(comm, 'composite_motion_cost'),
        common_ok_mean_sim_s=_mean(comm, 'sim_duration_s'),
    )


def main():
    parser = argparse.ArgumentParser(description='Exp04 Three-Tier Rack Dev Baseline Physics Evaluation')
    parser.add_argument('--scene', choices=('exp04_rack35', 'exp04_rack30'), default='exp04_rack35')
    parser.add_argument('--suite', choices=('pilot6', 'group1', 'all20'), default='pilot6')
    parser.add_argument('--tasks', nargs='*', default=None, help='覆盖默认任务码列表（如 01A 01B 01C 01D 17 18）')
    parser.add_argument('--policies', nargs='*', default=None, help='覆盖默认策略列表（默认 B3 / B4b / B5）')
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
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--extra-unbudgeted-sample', type=int, default=0)
    parser.add_argument('--disable-direct-transit', action='store_true', help='回退至旧版强制折返 q_home 过渡（仅用于对照）')
    parser.add_argument('--resume-dir', type=Path, default=None)
    parser.add_argument('--gui', action='store_true', help='打开 Isaac Sim 图形界面实时观看全过程（覆盖默认 headless=True）')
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
    if args.gui:
        args.headless = False

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    session_tag = f"{ts}_p{os.getpid() % 10000:04d}"
    out_dir = args.resume_dir or args.out or (
        ROOT / 'generated/experiments/exp04_rack_dev' / f'{ts}_{args.suite}_{args.scene}_{args.segmenter}'
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # 解析任务列表与离线元数据（仅用于记账与过滤，绝不传给策略）
    if args.tasks:
        task_codes = tuple(args.tasks)
    elif args.suite == 'pilot6':
        task_codes = PILOT6_TASK_CODES
    elif args.suite == 'group1':
        task_codes = ('01A', '01B', '01C', '01D')
    else:
        task_codes = None
    scenarios, metas = build_exp04_rack_dev_v01_scenarios(scene_name=args.scene, task_codes=task_codes)
    policies = tuple(args.policies) if args.policies else PILOT3_POLICIES

    # 断点续跑加载并确定唯一回合起点
    all_rows: list[dict] = []
    cand_records: list[dict] = []
    ckpt_ep_path = out_dir / 'episodes_incremental.jsonl'
    ckpt_ch3_path = out_dir / 'ch3_step_candidates.jsonl'
    existing_keys: set[tuple[str, str]] = set()
    max_ep_counter = 0
    if args.resume_dir is not None and ckpt_ep_path.exists():
        for line in ckpt_ep_path.open('r', encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                all_rows.append(r)
                existing_keys.add((r['scenario_id'], r['policy_name']))
                max_ep_counter = max(max_ep_counter, len(all_rows))
        if ckpt_ch3_path.exists():
            for line in ckpt_ch3_path.open('r', encoding='utf-8'):
                if line.strip():
                    rec = json.loads(line)
                    cand_records.append(rec)
                    ei = int(rec.get('experiment_metadata', {}).get('episode_index', 0))
                    max_ep_counter = max(max_ep_counter, ei)
        print(
            f'[RESUME] Loaded {len(all_rows)} episodes & {len(cand_records)} candidate records; '
            f'next episode counter starts at {max_ep_counter + 1} (session={session_tag})',
            flush=True,
        )

    launch_request = prepare_launch(args)
    win_w, win_h = (1280, 800) if not args.headless else (960, 720)
    launcher = AppLauncher(args, width=640, height=480, window_width=win_w, window_height=win_h, multi_gpu=False)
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
    assert getattr(runtime.scene.cfg, 'rack_style', None) == 'three_tier_warehouse', (
        f'Expected exp04 three_tier_warehouse rack, got {runtime.scene.cfg}'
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
            session_tag=session_tag,
            initial_episode_counter=max_ep_counter,
            allow_direct_to_transit=not args.disable_direct_transit,
            record_all_decision_steps=True,
            render=not args.headless,
            render_every=args.render_every,
            verbose=True,
        )

        print(
            f'\n[EXP04/{args.suite}] {len(policies)} policies x {len(scenarios)} tasks '
            f'= {len(policies) * len(scenarios)} paired PhysX episodes '
            f'(scene={args.scene}, executor={runner.executor_version}, seg={args.segmenter})',
            flush=True,
        )

        for sc_i, spec in enumerate(scenarios, 1):
            meta = metas[spec.scenario_id]
            print(f'\n=== Task [{sc_i}/{len(scenarios)}] {meta.task_code} {spec.scenario_id} ({meta.intended_quadrant}) ===', flush=True)
            for pol in policies:
                if (spec.scenario_id, pol) in existing_keys:
                    print(f'  [{pol:28s}] [CACHED]', flush=True)
                    continue
                ep_cands: list[dict] = []
                res = runner.run_episode(
                    spec, pol,
                    candidate_records_out=ep_cands,
                    extra_metadata=dict(
                        exp_suite=args.suite,
                        task_code=meta.task_code,
                        family_id=meta.family_id,
                    ),
                )
                row = res.to_dict()
                row['task_code'] = meta.task_code
                row['family_id'] = meta.family_id
                row['intended_quadrant'] = meta.intended_quadrant
                all_rows.append(row)
                cand_records.extend(ep_cands)
                with ckpt_ep_path.open('a', encoding='utf-8') as fe:
                    fe.write(json.dumps(row, ensure_ascii=False) + '\n')
                with ckpt_ch3_path.open('a', encoding='utf-8') as fc:
                    for rec in ep_cands:
                        fc.write(json.dumps(rec, ensure_ascii=False) + '\n')
                print(
                    f'  [{pol:28s}] {"PASS" if res.success else "FAIL@" + res.failure_category:24s} '
                    f'| v={res.num_views} m={res.num_base_moves} trans={res.base_translation_m:.2f}m '
                    f'arm={res.arm_joint_travel_rad:.1f}rad cost={res.composite_motion_cost:.2f} '
                    f'| plan={res.total_planning_calls}({res.total_planning_ms:.0f}ms) '
                    f'| tr={res.grasp_transition_mode} | col={res.physical_collision} '
                    f'| obsDrift={res.obstacle_max_drift_m*1000:.1f}mm',
                    flush=True,
                )

        # 共同成功任务子集（用于公平比较各策略观察次数、运动量与耗时）
        main_sids = [s.scenario_id for s in scenarios if metas[s.scenario_id].group_id not in ('G6_neg_ctrl', 'G7_zero_px')]
        common_ok_sids = set()
        for sid in main_sids:
            pol_ok = [
                any(r['scenario_id'] == sid and r['policy_name'] == pol and r['success'] for r in all_rows)
                for pol in policies
            ]
            if all(pol_ok):
                common_ok_sids.add(sid)

        agg = [_aggregate_policy(all_rows, pol, common_ok_sids) for pol in policies]

        # 审计唯一标识与未执行空标签
        ep_uids = [r.get('episode_uid') for r in all_rows]
        rec_uids = [r.get('record_uid') for r in cand_records]
        n_exec = sum(1 for r in cand_records if r['executed'])
        n_interm = sum(1 for r in cand_records if r.get('experiment_metadata', {}).get('is_final_decision_step') is False)
        n_unexec_null = sum(
            1 for r in cand_records
            if (not r['executed']) and r['physical_grasp_success'] is None and r['physical_collision'] is None
        )

        # 导出配对 CSV
        csv_path = out_dir / 'paired_matrix.csv'
        fieldnames = [
            'episode_uid', 'task_code', 'scenario_id', 'family_id', 'intended_quadrant',
            'policy_name', 'executor_version', 'init_target_found', 'init_target_raw_pixels',
            'init_valid_target_depth_points', 'success', 'executed_grasp', 'physical_collision',
            'failure_category', 'failure_stage', 'reason', 'grasp_transition_mode',
            'direct_to_transit_clearance_m', 'obstacle_max_drift_m',
            'num_views', 'num_base_moves', 'base_translation_m', 'base_rotation_rad',
            'arm_joint_travel_rad', 'composite_motion_cost', 'sim_duration_s', 'wall_duration_s',
            'total_planning_calls', 'total_planning_ms',
            'decided_grasp_candidate_id', 'executed_grasp_candidate_id',
            'forced_termination_reason', 'grasped_without_post_move_view',
            'final_center_err_mm', 'final_width_err_mm', 'final_local_unknown_ratio',
            'selected_offline_gt_ok', 'extracted_end_clearance_m', 'hold_end_clearance_m',
            'base_hold_peak_trans_mm', 'action_sequence_summary',
        ]
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in all_rows:
                w.writerow({k: r.get(k) for k in fieldnames})

        summary = dict(
            stage='exp04_rack_dev_v01',
            scene=args.scene,
            suite=args.suite,
            executor_version=runner.executor_version,
            segmenter=args.segmenter,
            scenarios=[s.scenario_id for s in scenarios],
            policies=list(policies),
            common_success_scenarios=sorted(common_ok_sids),
            policy_aggregates=agg,
            audit=dict(
                unique_episode_uids=f'{len(set(ep_uids))}/{len(ep_uids)}',
                unique_record_uids=f'{len(set(rec_uids))}/{len(rec_uids)}',
                total_candidate_records=len(cand_records),
                intermediate_step_candidate_records=n_interm,
                executed_candidates=n_exec,
                unexecuted_null_verified=f'{n_unexec_null}/{len(cand_records) - n_exec}',
            ),
            episodes=all_rows,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

        print('\n================ [EXP04 RACK DEV SUMMARY] ================', flush=True)
        print(f'Common success tasks ({len(common_ok_sids)}): {sorted(common_ok_sids)}', flush=True)
        for a in agg:
            print(
                f"  {a['policy_name']:24s} | Main={a['main_pos_pass']}/{a['n_main_pos']} "
                f"| Col={a['total_physical_collisions']} | ObsDriftMax={a['max_obstacle_drift_mm']}mm "
                f"| All(v={a['all_main_mean_views']},m={a['all_main_mean_moves']},cost={a['all_main_mean_cost']}) "
                f"| Comm(v={a['common_ok_mean_views']},m={a['common_ok_mean_moves']},cost={a['common_ok_mean_cost']},t={a['common_ok_mean_sim_s']}s)",
                flush=True,
            )
        print(f"[AUDIT] {json.dumps(summary['audit'], ensure_ascii=False)}", flush=True)
        print(f'[EXP04] Saved results to {out_dir}', flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
