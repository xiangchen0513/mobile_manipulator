"""M2D-1 连续物理底盘运动 + 移后重观察 + 动态抓取抽出 GUI 可视化演示入口。

使用示例（默认打开 Isaac Sim GUI，实时观察底盘前后/横移/旋转、机械臂主动观察、抓取与货架抽出全过程）：
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
      launch/experiments/exp03d_mobile_joint_greedy/run_exp03d_gui_demo.py \
      --scenario S6_sidewall_view_grasp_conflict --policy B5_Joint_Greedy

常用场景（--scenario）：
  - S6_sidewall_view_grasp_conflict   （贴近左侧壁 + 内侧高挡板 + 首帧未检出 -> 横移重观察抽出）
  - S5_compound_hidden_obstacle       （前挡板后隐藏罐头 -> 侧移绕障发现隐患并抽出）
  - S3a_deep30_mobile_advance         （30 cm 深层带瓶肩水瓶 -> 底盘前移后稳定抽出）
  - M1_front_barrier_lateral_pocket   （宽挡板遮挡侧袋 + 隐藏罐头 -> 移动后观察抽出）
  - M2_deep_lateral_corner_box        （深层角落斜置窄高纸盒 -> 前移+侧移抽出）
  - M4_occ_hidden_trap_bottle         （假可达陷阱 -> 侧移避开隐藏罐头并抽出）
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from mobile_manipulator.tasks.shelf_scenarios import (
    build_m2c_s1_s7_scenarios,
    build_m2d_benchmark_scenarios,
)


def main():
    parser = argparse.ArgumentParser(description='M2D-1 Interactive GUI Demo for Mobile Active Grasping on Unified Shelf')
    parser.add_argument(
        '--scenario', type=str, default='S6_sidewall_view_grasp_conflict',
        help='场景名子串，支持逗号分隔多个场景（如 S3a,S6,M1 / S5 / M2 / M4 / all）',
    )
    parser.add_argument(
        '--policy', type=str, default='B5_Joint_Greedy',
        choices=(
            'B1_1V_Direct', 'B2_FixedBase_FixedSeq', 'B3_FixedBase_Adaptive',
            'B4_Staged_ObsThenMove', 'B4b_Staged_2Moves',
            'B5_Joint_Greedy', 'B5b_Joint_Greedy_ReqPostView',
            'B6_Rule_Hybrid_InitDetect',
            'O1_Direct', 'O2_ObsFirst', 'O3_MoveFirst',
            'O4_ObsThenMove', 'O5_MoveThenObs', 'O5b_MoveThen2Obs',
        ),
    )
    parser.add_argument(
        '--scene',
        choices=('exp03c_shelf35', 'exp03c_shelf30', 'exp04_rack35', 'exp04_rack30'),
        default='exp04_rack35',
    )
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
    parser.add_argument('--render-every', type=int, default=2, help='GUI 渲染步间隔（默认 2 -> 60 FPS 流畅观感）')
    parser.add_argument('--hold-after-s', type=float, default=2.5, help='每幕结束后 GUI 停留观察秒数')
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--render-gpu', type=int, default=None)

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=False,
        enable_cameras=True,
    )
    args = parser.parse_args()

    # 解析匹配场景（exp04_rack35/30 直接复用同层高 35/30 cm 的 M2D/M2C 标准场景布局）
    scen_filter = 'exp03c_shelf35' if args.scene.endswith('35') else 'exp03c_shelf30'
    all_specs = {}
    for sp in (*build_m2d_benchmark_scenarios(scene_filter=scen_filter), *build_m2c_s1_s7_scenarios(scene_filter=scen_filter)):
        all_specs.setdefault(sp.scenario_id, replace(sp, scene_name=args.scene))
    if args.scenario.lower() == 'all':
        chosen_specs = [replace(sp, scene_name=args.scene) for sp in build_m2d_benchmark_scenarios(scene_filter=scen_filter)]
    else:
        tokens = [t.strip().lower() for t in args.scenario.split(',') if t.strip()]
        chosen_specs = []
        seen_ids = set()
        for tok in tokens:
            for sid, sp in all_specs.items():
                if tok in sid.lower() and sid not in seen_ids:
                    chosen_specs.append(sp)
                    seen_ids.add(sid)
    if not chosen_specs:
        raise ValueError(f'No scenarios matched {args.scenario!r} in {args.scene}; available: {list(all_specs.keys())}')

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=960, height=720, window_width=1280, window_height=800, multi_gpu=False)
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
        # 舒适前侧 3/4 视角（稍微拉远一点以便完整看到 1.34 m 高三层货架全貌、底盘移动与二层腔体内部光照和抓取）
        if args.scene.startswith('exp04_rack'):
            runtime.sim.set_camera_view([-0.75, -1.45, 1.15], [0.85, 0.00, 0.66])
        else:
            runtime.sim.set_camera_view([-0.45, -1.15, 0.98], [0.92, 0.02, 0.58])
        gt_validator = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
        runner = MobileGraspEpisodeRunner(
            runtime,
            rm4d=rm4d,
            planner=planner,
            segmenter=segmenter,
            gt_validator=gt_validator,
            k_plan_budget=args.k_plan,
            render=not args.headless,
            render_every=args.render_every,
            verbose=True,
        )

        print(f'\n[M2D GUI DEMO] Playing {len(chosen_specs)} scenario(s) with policy={args.policy} (headless={args.headless})', flush=True)
        for i, spec in enumerate(chosen_specs, 1):
            print(f'\n================ [{i}/{len(chosen_specs)}] {spec.scenario_id} ================', flush=True)
            print(f'Description: {spec.description}', flush=True)
            res = runner.run_episode(spec, args.policy)
            print(
                f'>>> RESULT: {"PASS" if res.success else "FAIL@" + res.failure_stage} | reason={res.reason} '
                f'| views={res.num_views} | base_moves={res.num_base_moves} '
                f'(trans={res.base_translation_m:.2f}m, rot={math.degrees(res.base_rotation_rad):.1f}°) '
                f'| arm={res.arm_joint_travel_rad:.2f}rad | holdPeak={res.base_hold_peak_trans_mm}mm '
                f'| col={res.physical_collision}\n'
                f'>>> SEQ: {res.action_sequence_summary}',
                flush=True,
            )
            if not args.headless and args.hold_after_s > 0:
                hold_steps = int(round(args.hold_after_s / runtime.dt))
                for s_i in range(hold_steps):
                    if runtime.step(render=(s_i % max(1, args.render_every) == 0)) is None:
                        break
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
