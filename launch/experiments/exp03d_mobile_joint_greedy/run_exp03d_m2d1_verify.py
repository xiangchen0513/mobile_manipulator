"""M2D-1 连续物理底盘运动（前后/横移/旋转）与 S3/S5/S6 完整移动抓取抽出闭环验证脚本。

验证内容：
1. 3-DoF 平面底盘连续物理运动独立测试（前进 +X、后退 -X、左横移 +Y、右横移 -Y、偏航旋转 +18°/-18°/0°），
   核查位置误差、偏航误差、俯仰/横滚稳定性（max_rp_deg）与 0 碰撞；
2. 完整闭环（底盘连续移动 -> 局部 task_frame 地图更新 -> 移后自适应安全重观察 -> 动态 6-DoF 抓取规划 ->
   真实 PhysX 抓取与严格货架包络抽出）重点验证 S3a / S5 / S6（含显式带旋转位姿测试）以及 30 cm 货架 S3b/M5。
"""
from __future__ import annotations

import argparse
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
from mobile_manipulator.control.mobile_base_nav import BaseMotionConfig, move_base_continuous
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.task_frame import BasePose2D, IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.mobile_baselines import MobileGraspEpisodeRunner
from mobile_manipulator.tasks.shelf_scenarios import (
    build_m2c_s1_s7_scenarios,
    build_m2d_benchmark_scenarios,
)


def main():
    parser = argparse.ArgumentParser(description='M2D-1 Continuous Base Motion & S3/S5/S6 Closed-Loop Verification')
    parser.add_argument('--scene', choices=('exp03c_shelf35', 'exp03c_shelf30'), default='exp03c_shelf35')
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--render-every', type=int, default=4)
    parser.add_argument('--k-plan', type=int, default=16)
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
    out_dir = args.out or (ROOT / 'generated/experiments/exp03d_mobile_joint_greedy' / f'{ts}_m2d1_verify_{args.scene}')
    out_dir.mkdir(parents=True, exist_ok=True)

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=0.50)
    segmenter = OracleSegmenter(min_target_pixels=100)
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
        render_flag = not args.headless
        stride = max(1, int(args.render_every))
        static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        static_val = UsdCollisionValidator.from_observed_scene(static_shapes)
        gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))

        # ---------------------------------------------------------------------
        # Part 1: 3-DoF 连续物理底盘运动独立测试（前后 + 横移 + 偏航旋转）
        # ---------------------------------------------------------------------
        print('\n[M2D-1 Part 1] Verifying continuous 3-DoF planar base motion (forward, backward, strafe, yaw)...', flush=True)
        runtime.reset(base_pose=(0.32, 0.0, 0.0))
        for _ in range(35):
            runtime.step(render=render_flag)
        pose_provider = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
        base_cfg = BaseMotionConfig()
        waypoints = [
            ('forward_+X', BasePose2D(0.50, 0.00, 0.0)),
            ('strafe_left_+Y', BasePose2D(0.50, 0.24, 0.0)),
            ('yaw_cw_-18deg', BasePose2D(0.46, 0.24, math.radians(-18.0))),
            ('diag_strafe_yaw_+18deg', BasePose2D(0.34, -0.22, math.radians(18.0))),
            ('return_backward_-X_0deg', BasePose2D(0.22, 0.00, 0.0)),
        ]
        nav_reports = []
        for label, wp in waypoints:
            rep = move_base_continuous(
                runtime, pose_provider, wp, validator=static_val, cfg=base_cfg,
                render=render_flag, render_every=stride,
            )
            nav_reports.append(dict(label=label, **rep.to_dict()))
            print(
                f'  [NAV {label:24s}] ok={rep.success} ({rep.reason}) '
                f'| err={rep.pos_err_mm:.2f}mm / {rep.yaw_err_deg:.2f}° '
                f'| trans={rep.translation_m:.3f}m rot={math.degrees(rep.rotation_rad):.1f}° '
                f'| clr={rep.min_path_clearance_m*1000:.1f}mm | max_rp={rep.max_rp_deg:.2f}° | col={rep.physical_collision}',
                flush=True,
            )

        # ---------------------------------------------------------------------
        # Part 2: S3 / S5 / S6 完整闭环移动抓取与严格抽出验证（含带偏航旋转移动）
        # ---------------------------------------------------------------------
        print(f'\n[M2D-1 Part 2] Verifying full closed-loop mobile grasping on {args.scene} (S3/S5/S6)...', flush=True)
        runner = MobileGraspEpisodeRunner(
            runtime,
            rm4d=rm4d,
            planner=planner,
            segmenter=segmenter,
            gt_validator=gt_val,
            base_cfg=base_cfg,
            k_plan_budget=args.k_plan,
            render=render_flag,
            render_every=stride,
            verbose=True,
        )
        m2c_map = {s.scenario_id: s for s in build_m2c_s1_s7_scenarios(scene_filter=args.scene)}
        m2d_map = {s.scenario_id: s for s in build_m2d_benchmark_scenarios(scene_filter=args.scene)}

        if args.scene == 'exp03c_shelf35':
            closed_loop_tests = [
                # S3a: 深层 30 cm 带瓶肩水瓶，从后方 0.22 m 前移至 0.36 m，移后重观察并抽出
                ('S3a_advance_closed_loop', m2d_map['S3a_deep30_mobile_advance'], 'B5_Joint_Greedy', None),
                # S5: 复合隐藏障碍，侧移并带 +10° 偏航转向绕障重观察并抽出
                ('S5_strafe_yaw_closed_loop', m2c_map['S5_compound_hidden_obstacle'], 'O5_MoveThenObs', BasePose2D(0.32, -0.22, math.radians(10.0))),
                # S5 (autonomous B5 Joint Greedy)
                ('S5_autonomous_joint_greedy', m2c_map['S5_compound_hidden_obstacle'], 'B5_Joint_Greedy', None),
                # S6: 侧壁冲突 + 首帧 target_found=False，横移带 -10° 偏航重观察找回并抽出
                ('S6_strafe_yaw_closed_loop', m2c_map['S6_sidewall_view_grasp_conflict'], 'O5_MoveThenObs', BasePose2D(0.32, 0.24, math.radians(-10.0))),
                # S6 (autonomous B5 Joint Greedy)
                ('S6_autonomous_joint_greedy', m2c_map['S6_sidewall_view_grasp_conflict'], 'B5_Joint_Greedy', None),
            ]
        else:
            closed_loop_tests = [
                ('S3b_shelf30_autonomous', m2c_map['S3b_shelf30_stress_can'], 'B5_Joint_Greedy', None),
                ('M5_shelf30_lateral_autonomous', m2d_map['M5_shelf30_lateral_occ_can'], 'B5_Joint_Greedy', None),
                ('M5_shelf30_lateral_yaw', m2d_map['M5_shelf30_lateral_occ_can'], 'O5_MoveThenObs', BasePose2D(0.32, -0.22, math.radians(10.0))),
            ]

        ep_rows = []
        cand_records = []
        for test_tag, spec, pol, custom_goal in closed_loop_tests:
            print(f'\n--- [{test_tag}] scenario={spec.scenario_id} policy={pol} ---', flush=True)
            res = runner.run_episode(
                spec, pol,
                candidate_records_out=cand_records,
                extra_metadata=dict(m2d1_test_tag=test_tag),
                custom_base_goal_task=custom_goal,
            )
            row = dict(test_tag=test_tag, **res.to_dict())
            ep_rows.append(row)
            print(
                f'  ==> [{test_tag}] {"PASS" if res.success else "FAIL@" + res.failure_stage} '
                f'| views={res.num_views} moves={res.num_base_moves} '
                f'| base={res.init_base_pose} -> {res.final_base_pose} '
                f'| ext_clr={res.extracted_end_clearance_m} hold_clr={res.hold_end_clearance_m} '
                f'| col={res.physical_collision}',
                flush=True,
            )

        summary = dict(
            stage='M2D-1',
            scene=args.scene,
            nav_3dof_pass_count=sum(1 for r in nav_reports if r['success'] and not r['physical_collision']),
            nav_3dof_total=len(nav_reports),
            nav_reports=nav_reports,
            closed_loop_pass_count=sum(1 for r in ep_rows if r['success'] and not r['physical_collision']),
            closed_loop_total=len(ep_rows),
            closed_loop_collision_count=sum(1 for r in ep_rows if r['physical_collision']),
            closed_loop_results=ep_rows,
            ch3_candidate_records_count=len(cand_records),
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        if cand_records:
            with (out_dir / 'exploratory_ch3_dataset.jsonl').open('w', encoding='utf-8') as f:
                for rec in cand_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(
            f'\n[M2D-1 SUMMARY] scene={args.scene} '
            f'| 3-DoF nav={summary["nav_3dof_pass_count"]}/{summary["nav_3dof_total"]} '
            f'| closed_loop={summary["closed_loop_pass_count"]}/{summary["closed_loop_total"]} '
            f'| collisions={summary["closed_loop_collision_count"]} '
            f'| saved={out_dir}',
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
