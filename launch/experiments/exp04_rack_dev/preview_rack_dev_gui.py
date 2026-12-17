"""Exp04 三层货架（exp04_rack35 / exp04_rack30）20 场景轻量 GUI 实时预览入口。

不做耗时运动学扫描，直接打开 Isaac Sim 图形界面依次加载并展示各开发场景（可自动轮播或按回车切换），
支持自由拖拽视角与 --rendering_mode quality / balanced 对比画质。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import select
import sys
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D, build_static_fixture_shapes
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.rack_dev_scenarios import build_exp04_rack_dev_v01_scenarios


def main():
    parser = argparse.ArgumentParser(description='Exp04 Rack Dev v0.1 Interactive GUI Scene Preview')
    parser.add_argument('--scene', choices=('exp04_rack35', 'exp04_rack30'), default='exp04_rack35')
    parser.add_argument('--group', type=str, default=None, help='按分组前缀筛选（如 G1 / G2 / G3 / G4）')
    parser.add_argument('--tasks', nargs='*', default=None, help='只预览指定任务码（如 01A 01B 01C 01D 17 18 19 20）')
    parser.add_argument('--hold-s', type=float, default=5.0, help='自动轮播时每个场景停留渲染秒数（--interactive 时忽略）')
    parser.add_argument('--interactive', action='store_true', help='每个场景就位后保持实时渲染，在终端按回车切下一个（输入 q 退出）')
    parser.add_argument('--no-move-init-view', action='store_true', help='仅停在 q_home 展示场景布局，不摆出初始观察臂姿')
    parser.add_argument('--camera-preview', action='store_true', help='在右侧附带腕部相机实时预览窗口')
    parser.add_argument('--render-gpu', type=int, default=None)

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode='balanced',
        headless=False,
        enable_cameras=True,
    )
    args = parser.parse_args()

    specs, metas = build_exp04_rack_dev_v01_scenarios(
        scene_name=args.scene, group_filter=args.group, task_codes=args.tasks,
    )
    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=960, height=720, window_width=1280, window_height=800, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=bool(args.camera_preview)),
        extra_data_types=(),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=args.scene,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=True,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )
    planner = GraspPlanner6D(table_height_m=runtime.scene.cfg.shelf_floor_height)
    static_shapes = build_static_fixture_shapes(runtime.scene.cfg)

    try:
        runtime.sim.set_camera_view([-0.38, -0.56, 1.00], [1.05, 0.0, 0.63])
        for idx, spec in enumerate(specs, 1):
            meta = metas[spec.scenario_id]
            print(
                f'\n[PREVIEW {idx:02d}/{len(specs)}] {meta.task_code} {spec.scenario_id} '
                f'| target={spec.target_object} | init_view={spec.view_sequence[0]} | base={spec.base_pose}',
                flush=True,
            )
            reset_shelf_scenario(runtime, spec, render=True, render_every=2, settle_steps=35)

            if not args.no_move_init_view:
                pose_provider = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
                fusion = MultiViewSceneFusion(
                    pose_provider=pose_provider,
                    static_fixture_shapes=static_shapes,
                    floor_z_m=runtime.scene.cfg.shelf_floor_height,
                    shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                    shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
                )
                online_val, _, _ = fusion.build_online_validator()
                vps = resolve_safe_viewpoints(
                    fusion,
                    q_cur=np.asarray(runtime.actual_arm_q(), dtype=np.float64),
                    planner=planner,
                    online_validator=online_val,
                    view_names=(spec.view_sequence[0],),
                )
                if vps:
                    execute_viewpoint_capture(
                        runtime, vps[0], speed=0.85, render=True, render_every=2,
                        base_hold_pose_w=pose_provider.get_base_pose_world(),
                    )

            if args.interactive:
                print(f'  -> [{meta.task_code}] 视角可自由拖拽；终端按 Enter 切下一场景，输入 q 回车退出:', flush=True)
                stop_all = False
                while app.is_running():
                    runtime.sim.render()
                    rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
                    if rlist:
                        ans = sys.stdin.readline().strip().lower()
                        if ans == 'q':
                            stop_all = True
                        break
                if stop_all or not app.is_running():
                    break
            else:
                t_end = time.perf_counter() + max(0.5, float(args.hold_s))
                while time.perf_counter() < t_end and app.is_running():
                    runtime.sim.render()
                if not app.is_running():
                    break
        print('\n[PREVIEW] Done.', flush=True)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
