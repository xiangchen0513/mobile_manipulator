"""人工 RGB-D 浏览例程的采集与安全关节运动辅助函数。"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_demo_cfg import (
    PROVISIONAL_TARGET_IMAGE_MARGIN_PX,
    resolve_camera_observation_pose,
)
from mobile_manipulator.control.arm_target import validate_arm_target


def _pose_matrix(position, quaternion_wxyz):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.asarray(quaternion_wxyz)[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = np.asarray(position, dtype=float)
    return result


def _project_target_corners(T_world_camera, K, target_pos, target_quat_wxyz, size, width, height):
    local = np.asarray([[x, y, z] for x in (-size[0] / 2, size[0] / 2)
                        for y in (-size[1] / 2, size[1] / 2)
                        for z in (-size[2] / 2, size[2] / 2)])
    target_rotation = Rotation.from_quat(np.asarray(target_quat_wxyz)[[1, 2, 3, 0]])
    world_corners = target_rotation.apply(local) + np.asarray(target_pos)
    camera_corners = (world_corners - T_world_camera[:3, 3]) @ T_world_camera[:3, :3]
    if not np.isfinite(camera_corners).all() or np.any(camera_corners[:, 2] <= 0.):
        return dict(corners_px=None, bounds_ltrb_px=None, margins_lrtb_px=None,
                    all_corners_in_front=False, fully_in_frame=False,
                    minimum_margin_px=None, margin_gate_px=PROVISIONAL_TARGET_IMAGE_MARGIN_PX)
    u = K[0, 0] * camera_corners[:, 0] / camera_corners[:, 2] + K[0, 2]
    v = K[1, 1] * camera_corners[:, 1] / camera_corners[:, 2] + K[1, 2]
    left, top, right, bottom = float(u.min()), float(v.min()), float(u.max()), float(v.max())
    margins = [left, width - right, top, height - bottom]
    return dict(corners_px=np.c_[u, v].tolist(), bounds_ltrb_px=[left, top, right, bottom],
                margins_lrtb_px=margins, all_corners_in_front=True,
                fully_in_frame=all(m >= 0. for m in margins),
                minimum_margin_px=float(min(margins)),
                margin_gate_px=PROVISIONAL_TARGET_IMAGE_MARGIN_PX,
                margin_gate_pass=all(m >= PROVISIONAL_TARGET_IMAGE_MARGIN_PX for m in margins))


def wait_for_camera_frames(demo, app, min_new=2):
    camera = demo.wrist_camera
    previous = camera.last_frame
    fresh = 0
    deadline = time.monotonic() + 90.
    while app.is_running() and demo.sim.is_playing() and fresh < min_new:
        demo.step()
        if camera.last_frame != previous:
            previous = camera.last_frame
            fresh += 1
        if time.monotonic() > deadline:
            raise TimeoutError('等待 wrist camera 新帧超时')
    if not app.is_running() or not demo.sim.is_playing():
        raise RuntimeError('Isaac Sim 在采集期间已停止')


def capture_camera_frame(demo, app, out, label):
    camera = demo.wrist_camera
    cfg = camera.cfg
    wait_for_camera_frames(demo, app, min_new=2)
    data = camera.sensor.data
    rgb = data.output['rgb'][0].detach().cpu().numpy().copy()
    depth = data.output[cfg.depth_type][0, :, :, 0].detach().cpu().numpy().astype(np.float32, copy=True)
    if rgb.shape != (cfg.height, cfg.width, 3) or rgb.dtype != np.uint8:
        raise RuntimeError(f'RGB readback shape/dtype 异常: {rgb.shape} {rgb.dtype}')
    if depth.shape != (cfg.height, cfg.width) or depth.dtype != np.float32:
        raise RuntimeError(f'Depth readback shape/dtype 异常: {depth.shape} {depth.dtype}')
    valid = np.isfinite(depth) & (depth > 0.) & (depth <= cfg.clipping_range[1])
    if not np.any(rgb) or not np.any(valid):
        raise RuntimeError('RGB 全零或没有有效 metric depth')

    K = data.intrinsic_matrices[0].detach().cpu().numpy().astype(float, copy=True)
    requested_K = np.asarray(cfg.requested_intrinsics, dtype=float)
    pos = data.pos_w[0].detach().cpu().numpy().astype(float, copy=True)
    quat = data.quat_w_ros[0].detach().cpu().numpy().astype(float, copy=True)
    T_world_camera = _pose_matrix(pos, quat)
    Image.fromarray(rgb, mode='RGB').save(out / f'rgb_{label}.png')
    np.save(out / f'depth_{label}.npy', depth)

    # 仅供观察的灰度预览；原始米制 depth 和 Inf 不作改写。
    depth_vis = np.zeros(depth.shape, dtype=np.uint8)
    depth_vis[valid] = np.clip(
        255. * (1. - np.log1p(depth[valid]) / np.log1p(cfg.clipping_range[1])), 1., 255.
    ).astype(np.uint8)
    Image.fromarray(depth_vis, mode='L').save(out / f'depth_{label}_vis.png')

    target_pos = None
    target_projection = None
    if demo.scene.target is not None:
        target_pos = demo.scene.target.data.root_pos_w[0].detach().cpu().numpy().tolist()
        target_quat = demo.scene.target.data.root_quat_w[0].detach().cpu().numpy().tolist()
        target_projection = _project_target_corners(
            T_world_camera, K, target_pos, target_quat, demo.scene.cfg.target_size,
            cfg.width, cfg.height)
    row = {
        'rgb_shape': list(rgb.shape), 'rgb_dtype': str(rgb.dtype),
        'depth_shape': list(depth.shape), 'depth_dtype': str(depth.dtype),
        'depth_unit': 'm', 'depth_valid_pixels': int(valid.sum()),
        'depth_valid_range_m': [float(depth[valid].min()), float(depth[valid].max())],
        'intrinsics_readback': {
            'width': int(rgb.shape[1]), 'height': int(rgb.shape[0]),
            'fx': float(K[0, 0]), 'fy': float(K[1, 1]),
            'cx': float(K[0, 2]), 'cy': float(K[1, 2]), 'K': K.tolist(),
        },
        'intrinsics_requested_K': requested_K.tolist(),
        'intrinsics_actual_minus_requested': (K - requested_K).tolist(),
        'distortion_coefficients_requested': cfg.distortion_coefficients,
        'distortion_rendering': 'not modeled by Isaac pinhole sensor',
        'T_world_camera': T_world_camera.tolist(),
        'camera_world_position_m': pos.tolist(),
        'camera_quaternion_wxyz_ros': quat.tolist(),
        'frame': int(camera.last_frame), 'sample_time_s': camera.sample_time_s,
        'target_world_position_m': target_pos,
        'target_projection': target_projection,
        'arm_joint_position_rad': demo.robot.data.joint_pos[0, demo.ids].detach().cpu().numpy().tolist(),
    }
    print(f'[CAMERA MISSION] {label}: {json.dumps(row, allow_nan=False)}', flush=True)
    return row, T_world_camera, rgb, depth


def move_camera_arm(demo, app, target, label):
    from mobile_manipulator.tasks.safety import task_step
    ticket = demo.safety_ticket()
    validated = validate_arm_target(list(target), demo.arm_joint_limits)
    demo.arm_command.move(validated, demo.sim.cfg.dt, ARM_CONTROL_CFG.development_motion_speed_rad_s, source='camera_'+label)
    deadline = time.monotonic() + 120.
    while app.is_running() and demo.sim.is_playing() and demo.arm_command.state != 'HOLD':
        task_step(demo, ticket)
        if time.monotonic() > deadline:
            raise TimeoutError(f'{label} arm trajectory 未完成')
    if demo.arm_command.state != 'HOLD':
        raise RuntimeError(f'{label} arm motion 被中断')
    for _ in range(120):
        task_step(demo, ticket)


def run_wrist_camera_visual_mission(demo, app, root: Path, observation_pose=None):
    """采集 home、观察姿态、arm 移动及返回 home 的 RGB-D 证据。"""
    camera = demo.wrist_camera
    if camera is None or not camera.sensor.is_initialized:
        raise RuntimeError('Wrist Camera 尚未启用或初始化')

    out = root / 'generated/evidence/wrist_camera_rgbd' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    cfg = camera.cfg
    observation_pose_name, observation_joint5_deg = resolve_camera_observation_pose(
        cfg.profile, observation_pose)
    scene_name = getattr(getattr(demo, 'scene_cfg', None), 'name', None) or 'empty'
    report = {
        'scene': scene_name,
        'camera_profile': cfg.profile,
        'configuration': asdict(cfg),
        'camera_audit': camera.audit,
        'configuration_status': (
            'REAL_INTRINSICS_SIM_MOUNT_REQUESTED_SIM_APPROXIMATION'
            if cfg.profile == 'real_intrinsics' else
            'REAL_EXTRINSICS_CANDIDATE_DIAGNOSTIC_ONLY_UNVERIFIED_MOUNT'
            if cfg.profile == 'real_extrinsics_candidate' else
            'PROVISIONAL_SIM_CONFIG_NOT_REAL_D435_CALIBRATION'
        ),
        'depth_semantic': 'distance_to_image_plane, optical Z, metres',
        'observation_pose_name': observation_pose_name,
        'captures': {},
    }

    def fresh_frame(min_new=2):
        wait_for_camera_frames(demo, app, min_new)

    def capture(label):
        row, T, rgb, depth = capture_camera_frame(demo, app, out, label)
        report["captures"][label] = row
        return T, rgb, depth

    def move_arm(target, label):
        move_camera_arm(demo, app, target, label)

    try:
        print(f'[CAMERA MISSION] profile={cfg.profile}; 证据目录：{out}', flush=True)
        print('[CAMERA MISSION] 等待物理/渲染和 wrist camera 预热', flush=True)
        fresh_frame(min_new=6)
        home = demo.arm_home[0].detach().cpu().numpy().astype(float, copy=True)
        capture('home')

        # 复用 C1 观察姿态；real_intrinsics profile 仅小幅调整 joint5。
        observation = home.copy()
        observation[4] = np.deg2rad(observation_joint5_deg)
        observation = np.asarray(
            validate_arm_target(observation.tolist(), demo.arm_joint_limits), dtype=float)
        original_observation = home.copy()
        original_observation[4] = np.deg2rad(40.)
        report['observation_pose'] = {
            'joint_names': list(ARM_CONTROL_CFG.joint_names),
            'original_sim_default_q_rad': original_observation.tolist(),
            'original_sim_default_q_deg': np.rad2deg(original_observation).tolist(),
            'selected_q_rad': observation.tolist(),
            'selected_q_deg': np.rad2deg(observation).tolist(),
            'delta_from_sim_default_rad': (np.asarray(observation) - original_observation).tolist(),
            'delta_from_sim_default_deg': np.rad2deg(np.asarray(observation) - original_observation).tolist(),
            'joint_limits_valid': True,
            'safe_pose_basis': 'C1 validated pose with only joint5 changed by at most 6 degrees; verify RGB/geometry visually',
        }
        move_arm(observation, 'observation')
        initial_T, initial_rgb, initial_depth = capture('initial')
        report['observation_pose']['runtime_q_rad'] = report['captures']['initial']['arm_joint_position_rad']
        report['observation_pose']['cube_projection'] = report['captures']['initial']['target_projection']

        moved = observation.copy()
        moved[0] += np.deg2rad(5.)
        move_arm(moved, 'arm_moved')
        moved_T, moved_rgb, moved_depth = capture('arm_moved')
        common_valid = (np.isfinite(initial_depth) & np.isfinite(moved_depth)
                        & (initial_depth > 0.) & (moved_depth > 0.))
        if not np.any(common_valid):
            raise RuntimeError('arm motion 前后没有重叠的有效 depth 像素')
        report['initial_to_arm_moved'] = {
            'translation_m': float(np.linalg.norm(moved_T[:3, 3] - initial_T[:3, 3])),
            'rotation_deg': float(np.rad2deg(Rotation.from_matrix(initial_T[:3, :3].T @ moved_T[:3, :3]).magnitude())),
            'rgb_mean_abs_delta': float(np.abs(initial_rgb.astype(float) - moved_rgb.astype(float)).mean()),
            'depth_mean_abs_delta_m': float(np.abs(
                initial_depth[common_valid] - moved_depth[common_valid]).mean()),
        }
        move_arm(home, 'return_home')
        capture('home_return')
        report['capture_sequence_completed'] = True
    finally:
        report['capture_sequence_completed'] = bool(report.get('capture_sequence_completed', False))
        (out / 'camera_info.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        state = 'COMPLETE' if report['capture_sequence_completed'] else 'INCOMPLETE'
        print(f'[CAMERA MISSION] CAPTURE_SEQUENCE={state}', flush=True)
        print(f'[CAMERA MISSION] RGB/depth PNG 与 raw depth NPY：{out}', flush=True)
        print('[CAMERA MISSION] 当前画面保留供观察；关闭 Isaac 窗口或按 Ctrl+C 退出。', flush=True)
