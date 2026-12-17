"""任务一专项复核：执行器速度档（default vs freespace_only vs legacy_fast_all）与物理后端（CPU vs GPU）配对一致性实验。

覆盖五类代表任务：
- exp04_rack35: R01A(轻量无遮挡), R03C(窄夹指通道), R04C(持物抽出通道), R18(隐藏障碍存在)
- exp04_rack35_ycb: 009_gelatin_box(97g 轻量), 008_pudding_box(187g 中等/抽出边界),
                    004_sugar_box(514g 较重易微滑), 005_tomato_soup_can(349g 易滑脱圆柱罐)

每幕完整记录：
- 执行成败与失败阶段、接触/碰撞状态、邻物最大漂移（mm）
- 物体相对滑移（lift_peak_dz / hold_min_dz / hold_final_dz / hold_slip_mm）
- 抽出净空（extracted_end_clearance_mm / hold_end_clearance_mm）
- 仿真耗时（sim_duration_s）、规划耗时（total_planning_ms）与墙钟耗时（wall_duration_s）
- 精确执行器版本名、速度参数表与物理后端（cpu / cuda:1）
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.assets.ycb_registry import get_ycb_spec
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)
from mobile_manipulator.tasks.mobile_baselines import EXECUTOR_SPEED_PROFILES, MobileGraspEpisodeRunner
from mobile_manipulator.tasks.rack_dev_scenarios import build_exp04_rack_dev_v01_scenarios
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


def _build_tasks(scene_name: str) -> list[tuple[str, ShelfScenarioSpec]]:
    if scene_name == 'exp04_rack35':
        specs, metas = build_exp04_rack_dev_v01_scenarios(
            scene_name=scene_name,
            task_codes=('01A', '03C', '04C', '18'),
        )
        tag_map = {
            '01A': 'builtin_light_clear',
            '03C': 'builtin_narrow_corridor',
            '04C': 'builtin_extract_gate',
            '18': 'builtin_hidden_obstacle',
        }
        return [(tag_map[metas[s.scenario_id].task_code], s) for s in specs]
    if scene_name == 'exp04_rack35_ycb':
        ycb_items = [
            ('ycb_light_97g', '009_gelatin_box'),
            ('ycb_mid_187g_extract', '008_pudding_box'),
            ('ycb_heavy_514g_slip', '004_sugar_box'),
            ('ycb_curved_349g_slip', '005_tomato_soup_can'),
        ]
        out: list[tuple[str, ShelfScenarioSpec]] = []
        for role, yid in ycb_items:
            ys = get_ycb_spec(yid)
            out.append((
                role,
                ShelfScenarioSpec(
                    scenario_id=f'AUDIT_{scene_name}_{yid}',
                    category=ys.shape_category,
                    scene_name=scene_name,
                    target_object=ys.short_name,
                    target_class=ys.semantic_class,
                    active_objects={ys.short_name: (1.05, 0.00, 0.0)},
                    base_pose=(0.28, 0.00, 0.0),
                    view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
                    description=f'Speed/backend consistency audit: {yid} ({role})',
                ),
            ))
        return out
    raise ValueError(f'Unsupported scene for Task 1 audit: {scene_name}')


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Task 1: Executor speed profile & CPU/GPU backend consistency audit.')
    parser.add_argument('--scene', choices=('exp04_rack35', 'exp04_rack35_ycb'), required=True)
    parser.add_argument('--profiles', nargs='+', choices=tuple(EXECUTOR_SPEED_PROFILES), default=['default', 'freespace_only'])
    parser.add_argument('--out-json', type=str, required=True)
    parser.add_argument('--render-gpu', type=int, default=1)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    tasks = _build_tasks(args.scene)
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    rm4d_path = cands[0]

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    rm4d = ComfortRM4D.load(str(rm4d_path))
    planner = GraspPlanner6D(table_height_m=0.50)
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
            render=False,
            base_safety_mode='task',
            settle_steps=35,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )
    gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
    seg = OracleSegmenter(min_target_pixels=80)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    try:
        for prof in args.profiles:
            runner = MobileGraspEpisodeRunner(
                runtime,
                rm4d=rm4d,
                planner=planner,
                segmenter=seg,
                gt_validator=gt_val,
                k_plan_budget=16,
                run_id=f'task1_audit_{args.scene}_{args.device.replace(":", "")}',
                session_tag=prof,
                allow_direct_to_transit=True,
                record_all_decision_steps=False,
                speed_profile=prof,
                render=False,
                verbose=False,
            )
            for role, sc in tasks:
                res = runner.run_episode(sc, 'B5_Joint_Greedy')
                d = asdict(res)
                rec = dict(
                    timestamp=datetime.now().isoformat(timespec='seconds'),
                    scene=args.scene,
                    role=role,
                    scenario_id=sc.scenario_id,
                    target_object=sc.target_object,
                    physics_device=args.device,
                    speed_profile=prof,
                    executor_version=d['executor_version'],
                    arm_speed_params=d['arm_speed_params'],
                    success=d['success'],
                    executed_grasp=d['executed_grasp'],
                    failure_stage=d['failure_stage'],
                    reason=d['reason'],
                    physical_collision=d['physical_collision'],
                    obstacle_max_drift_mm=round(float(d['obstacle_max_drift_m'] or 0.0) * 1000.0, 2),
                    lift_peak_dz_cm=round(float(d['lift_peak_dz_m'] or 0.0) * 100.0, 2) if d['lift_peak_dz_m'] is not None else None,
                    hold_min_dz_cm=round(float(d['hold_min_dz_m'] or 0.0) * 100.0, 2) if d['hold_min_dz_m'] is not None else None,
                    hold_final_dz_cm=round(float(d['hold_final_dz_m'] or 0.0) * 100.0, 2) if d['hold_final_dz_m'] is not None else None,
                    hold_slip_mm=d['hold_slip_mm'],
                    extracted_end_clearance_mm=round(float(d['extracted_end_clearance_m']) * 1000.0, 2) if d['extracted_end_clearance_m'] is not None else None,
                    hold_end_clearance_mm=round(float(d['hold_end_clearance_m']) * 1000.0, 2) if d['hold_end_clearance_m'] is not None else None,
                    num_views=d['num_views'],
                    num_base_moves=d['num_base_moves'],
                    selected_grasp_pitch_deg=d['selected_grasp_pitch_deg'],
                    selected_grasp_azimuth_deg=d['selected_grasp_azimuth_deg'],
                    sim_duration_s=d['sim_duration_s'],
                    total_planning_ms=d['total_planning_ms'],
                    wall_duration_s=d['wall_duration_s'],
                )
                rows.append(rec)
                print(
                    f"[T1|{args.device}|{prof:14s}] {sc.scenario_id:34s} | {'PASS' if rec['success'] else 'FAIL'} "
                    f"({rec['failure_stage']}:{rec['reason'][:28]}) | col={rec['physical_collision']} "
                    f"drift={rec['obstacle_max_drift_mm']}mm dz_pk={rec['lift_peak_dz_cm']}cm "
                    f"slip={rec['hold_slip_mm']}mm extClr={rec['extracted_end_clearance_mm']}mm "
                    f"sim={rec['sim_duration_s']}s wall={rec['wall_duration_s']}s",
                    flush=True,
                )
        out_path.write_text(
            json.dumps(dict(scene=args.scene, device=args.device, profiles=args.profiles, rows=rows), indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        print(f'[T1] Saved {len(rows)} rows -> {out_path}', flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        return 1
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
