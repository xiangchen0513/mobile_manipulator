"""Mission 02：只增加 C2 前后的 Camera 观察和只读取证。"""
from dataclasses import asdict
from datetime import datetime
import json

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config.camera_demo_cfg import resolve_camera_observation_pose
from mobile_manipulator.sensors.wrist_camera_demo import (
    capture_camera_frame, move_camera_arm, _pose_matrix,
)
from mobile_manipulator.tasks import ground_truth_grasp


def run(demo, app, root, *, observation_pose=None):
    from mobile_manipulator.control.contact_safety import SafetyStopError
    out = root / 'generated/evidence/ground_truth_grasp_rgbd' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    camera = demo.wrist_camera
    cfg = camera.cfg
    name, joint5 = resolve_camera_observation_pose(cfg.profile, observation_pose)
    info = dict(pass_test=False, camera_profile=cfg.profile, configuration=asdict(cfg),
                camera_audit=camera.audit, observation_pose_name=name, captures={},
                depth_semantic='distance_to_image_plane, optical Z, metres', fresh_frame_checks=0,
                max_mount_translation_error_m=0., max_mount_rotation_error_deg=0.)
    frames = []
    original_step = demo.step
    bid = demo.robot.body_names.index(cfg.mount_body_name)
    expected = camera.mount_to_authored_optical @ _pose_matrix(cfg.offset_position, cfg.offset_quaternion_wxyz)
    previous = None
    # 现有键盘安全规则会在窗口焦点变化时清除 staging 命令；只记录，不自动恢复运动。
    def record_focus_change(event):
        print('[RGBD] window focus changed; existing keyboard safety clears base command', flush=True)

    focus_subscription = (demo.keyboard.window.get_window_focus_event_stream().create_subscription_to_pop(
        record_focus_change) if demo.keyboard.window is not None else None)

    def observed_step():
        nonlocal previous
        result = original_step()
        if not app.is_running() or not demo.sim.is_playing():
            return result
        key = (camera.epoch, camera.last_frame)
        if key == previous:
            return result
        previous = key
        data = camera.sensor.data
        rgb = data.output['rgb'][0].cpu().numpy()
        depth = data.output[cfg.depth_type][0, :, :, 0].cpu().numpy()
        valid = np.isfinite(depth) & (depth > 0) & (depth <= cfg.clipping_range[1])
        assert rgb.shape == (cfg.height, cfg.width, 3) and rgb.dtype == np.uint8 and np.any(rgb)
        assert depth.shape == (cfg.height, cfg.width) and depth.dtype == np.float32 and valid.any()
        assert not np.isnan(depth).any() and not np.isneginf(depth).any()
        T = _pose_matrix(data.pos_w[0].cpu().numpy(), data.quat_w_ros[0].cpu().numpy())
        body = demo.robot.data.body_state_w[0, bid, :7].cpu().numpy()
        relative = np.linalg.inv(_pose_matrix(body[:3], body[3:7])) @ T
        error = np.linalg.inv(expected) @ relative
        translation = float(np.linalg.norm(error[:3, 3]))
        rotation = float(np.rad2deg(Rotation.from_matrix(error[:3, :3]).magnitude()))
        assert translation < 2e-5 and rotation < .01, 'Camera mount following mismatch'
        info['fresh_frame_checks'] += 1
        info['max_mount_translation_error_m'] = max(info['max_mount_translation_error_m'], translation)
        info['max_mount_rotation_error_deg'] = max(info['max_mount_rotation_error_deg'], rotation)
        frames.append([camera.epoch, camera.last_frame, camera.sample_time_s, *T[:3, 3], *body[:3]])
        return result

    try:
        demo.reset()
        while demo.settle_steps:
            original_step()
        ground_truth_grasp._settle_target(demo, app)
        # 保存已验证 home 的 top-down 目标朝向；之后不必回 home 才能定义抓取方向。
        grasp_orientation = ground_truth_grasp._body_state(demo, 'xarm_xarm_gripper_base_link')[3:7].copy()
        info['grasp_orientation_world_wxyz'] = grasp_orientation.tolist()
        q = demo.arm_home[0].cpu().numpy().copy()
        q[4] = np.deg2rad(joint5)
        info['observation_target_q_rad'] = q.tolist()
        move_camera_arm(demo, app, q.tolist(), 'observation')
        info['captures']['before_grasp'], _, _, _ = capture_camera_frame(demo, app, out, 'before_grasp')
        # before capture 已消费当前帧；开始移动后只能审计随后真正的新帧。
        previous = (camera.epoch, camera.last_frame)
        demo.step = observed_step
        # 保持 observation 前移；到位后直接进入 C2 pregrasp，不回 home/reset。
        info['base_transit'] = ground_truth_grasp.stage_base_at_table(demo, app, cruise_speed_m_s=.4)
        info['captures']['observation_at_table'], _, _, _ = capture_camera_frame(
            demo, app, out, 'observation_at_table')
        result = ground_truth_grasp.run(demo, app, root, trials=1,
                                       grasp_orientation_world_wxyz=grasp_orientation,
                                       stable_contact_close=True,
                                       lift_speed_rad_s=ground_truth_grasp.DEFAULT_ARM_TARGET_SPEED_RAD_S)
        if not result['pass_test']:
            info.update(pass_test=False, failure_reason=result['trials'][0].get('failure_reason'))
            return info
        # 原样保存共享任务返回的 report，不定义另一套抓取结果格式。
        (out / 'grasp_result.json').write_text(json.dumps(ground_truth_grasp._jsonable(result), indent=2, allow_nan=False) + '\n')
        info['captures']['after_grasp'], _, _, _ = capture_camera_frame(demo, app, out, 'after_grasp')
        info['grasp_result_file'] = 'grasp_result.json'
        info['camera_following_pass'] = info['fresh_frame_checks'] > 10
        info['pass_test'] = bool(result['pass_test'] and info['camera_following_pass'])
        print(f'GROUND_TRUTH_GRASP_RGBD_RESULT {info["pass_test"]} {out}', flush=True)
        return info
    except SafetyStopError as exc:
        info.update(pass_test=False, failure_reason=exc.failure_reason, error=str(exc))
        return info
    finally:
        focus_subscription = None
        demo.step = original_step
        np.save(out / 'camera_frames.npy', np.asarray(frames))
        (out / 'camera_info.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
