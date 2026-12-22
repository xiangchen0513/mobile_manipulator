"""任务 3A.3 最小独立多底盘位姿 Isaac Sim 观测采集脚本（严格单实例，约 45 秒）。

用途：
仅用于补齐任务 3A.3 所需的真实 Isaac Sim 底盘平移、纯偏航旋转与平移+偏航同时发生的多帧 RGB-D 观测，
不修改正式移动策略；采集后永久保存为标准 `obs_replay_v1` 格式供纯 CPU 重复验证。

运行方式（RTX 2060 6GB）：
  conda run -n env_isaaclab python launch/experiments/exp06_batch3/capture_multibase_replay_isaac.py \
      --headless --device cpu --render-gpu 0 --rendering_mode performance
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    BATCH1_SCENE_VERSION,
    BATCH1_SEED,
    build_batch1_conditions,
)
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.perception.observation_replay import save_observation_case
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import build_static_fixture_shapes
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture
from mobile_manipulator.tasks.mobile_baselines import _yaw_quat_wxyz, reset_shelf_scenario


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Minimal multi-base RGB-D capture for Task 3A.3.')
    parser.add_argument(
        '--out-dir', type=Path,
        default=ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1',
    )
    parser.add_argument('--render-gpu', type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    all_conds = {c.case_id: c for c in build_batch1_conditions()}
    selected = [
        all_conds['C06_shelf_mug_handle_side'],
        all_conds['C10_shelf_pudding_corridor_neighbor'],
    ]
    scene_name = selected[0].scenario.scene_name

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime
    from mobile_manipulator.tasks.mobile_active_actions import ResolvedViewpoint

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=scene_name,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=False,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # 4 组覆盖任务 3A.3 全部底盘变换场景：(1) 基准, (2) 纯平移 +140 mm, (3) 纯偏航 -16 deg, (4) 平移+偏航同时发生
    # 沿用已在 obs_replay_v1 实测安全的 SV_front_mid 肘/腕构型 (j2..j6)，仅按当前底盘方位微调 j1 对准目标
    base_view_plan = [
        ('v0_base_ref',        (0.28,  0.00, 0.0),                np.array([+0.036, -0.445, -0.613, 0.104, -0.361, -0.092], dtype=np.float64)),
        ('v1_base_trans_y140', (0.28, +0.14, 0.0),                np.array([-0.220, -0.445, -0.613, 0.104, -0.361, -0.092], dtype=np.float64)),
        ('v2_base_yaw_m16deg', (0.28,  0.00, math.radians(-16.)), np.array([+0.350, -0.445, -0.613, 0.104, -0.361, -0.092], dtype=np.float64)),
        ('v3_base_trans_yaw',  (0.33, -0.12, math.radians(+14.)), np.array([-0.105, -0.445, -0.613, 0.104, -0.361, -0.092], dtype=np.float64)),
    ]

    import traceback
    try:
        static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        seg = OracleSegmenter(min_target_pixels=40)
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

        for cond in selected:
            sc = cond.scenario
            print(f'\n[Task3A.3 Capture] {cond.case_id} ({sc.target_object})', flush=True)
            # 首次 reset 取得稳定静置后的物体精确世界位姿，后续仅移动底盘保持物体世界位姿严格一致
            reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)
            t_spec = runtime.scene.specs[sc.target_object]
            gt_pos, gt_quat = runtime.scene.object_pose(sc.target_object)
            fixed_obj_poses = {}
            neigh_meta = {}
            for nm in sc.active_objects:
                p_nm, q_nm = runtime.scene.object_pose(nm)
                fixed_obj_poses[nm] = (
                    float(p_nm[0]), float(p_nm[1]), float(p_nm[2]),
                    float(q_nm[0]), float(q_nm[1]), float(q_nm[2]), float(q_nm[3]),
                )
                if nm != sc.target_object:
                    neigh_meta[nm] = dict(
                        asset_source=getattr(runtime.scene.specs[nm], 'asset_source', 'builtin'),
                        pos_w=[round(float(x), 6) for x in p_nm.tolist()],
                        quat_wxyz=[round(float(x), 6) for x in q_nm.tolist()],
                    )

            views_data = []
            for vname, bp_target, q_obs in base_view_plan:
                runtime.reset(
                    base_pose=bp_target,
                    active_target=sc.target_object,
                    object_poses=fixed_obj_poses,
                )
                for _ in range(35):
                    runtime.step(render=False)
                vp = ResolvedViewpoint(
                    view_name=vname,
                    q_target=np.asarray(q_obs, dtype=np.float64),
                    via_home=False,
                    T_task_optical=np.eye(4, dtype=np.float64),
                    arm_joint_cost_rad=0.0,
                    min_path_clearance_m=0.05,
                    camera_parallax_m=0.0,
                    expected_unknown_gain=0.0,
                    expected_corridor_gain=0.0,
                    already_visited=False,
                    source='multibase_script',
                )
                ok_v, frame, _, rsn_v = execute_viewpoint_capture(
                    runtime, vp, speed=2.0, render=False, base_hold_pose_w=bp_target,
                )
                if not ok_v or frame is None:
                    print(f'  [WARN] failed capture {vname}: {rsn_v}', flush=True)
                    continue
                rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                depth_m = np.asarray(frame.depth_m, dtype=np.float32)
                valid_depth = np.asarray(frame.valid_depth, dtype=bool)
                sres = seg.predict(
                    rgb=rgb, target_class=sc.target_class, depth_m=depth_m,
                    context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
                )
                pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
                bp_actual = tuple(float(v) for v in pp.get_base_pose_world())
                q_actual = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
                views_data.append(dict(
                    view_name=vname,
                    rgb=rgb,
                    depth_m=depth_m,
                    valid_depth=valid_depth,
                    K=np.asarray(frame.K, dtype=np.float64),
                    T_world_optical=np.asarray(frame.T_world_optical, dtype=np.float64),
                    target_mask=np.asarray(sres.target_mask, dtype=bool),
                    obstacle_mask=np.asarray(sres.obstacle_mask, dtype=bool),
                    q_view_actual=q_actual,
                    base_pose_w=bp_actual,
                    mask_source='oracle_instance_seg_controlled',
                ))
                print(
                    f'  captured {vname:20s}: bp=({bp_actual[0]:.3f},{bp_actual[1]:+.3f},{math.degrees(bp_actual[2]):+.1f}deg) '
                    f'target_px={int(sres.target_mask.sum()):5d} obs_px={int(sres.obstacle_mask.sum()):5d}',
                    flush=True,
                )

            save_observation_case(
                out_dir / f'{cond.case_id}_multibase',
                case_id=f'{cond.case_id}_multibase',
                scene_name=sc.scene_name,
                scene_version=f'{BATCH1_SCENE_VERSION}_multibase',
                seed=BATCH1_SEED,
                target_class=sc.target_class,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                retract_mode='shelf_extract',
                base_pose_w=views_data[0]['base_pose_w'] if views_data else sc.base_pose,
                q_home=q_home,
                q_start_canon=q_home,
                static_fixture_shapes=static_shapes,
                views_data=views_data,
                mask_source='oracle_instance_seg_controlled',
                offline_gt_meta=dict(
                    target_object=sc.target_object,
                    asset_source=getattr(t_spec, 'asset_source', 'builtin'),
                    active_objects={k: list(v) for k, v in sc.active_objects.items()},
                    neighbor_objects=neigh_meta,
                ),
                offline_gt_arrays=dict(
                    gt_target_pos=gt_pos,
                    gt_target_quat=gt_quat,
                    gt_scene_body_poses=runtime.scene.collision_body_poses(),
                ),
                extra_online_meta=dict(
                    purpose='Task 3A.3 multi-base translation & yaw consistency verification',
                    source_case_id=cond.case_id,
                ),
            )
        print(f'\n[Task3A.3 Capture] Finished cleanly in {time.perf_counter() - t_all:.1f}s -> {out_dir}', flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
