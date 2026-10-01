"""C3.9 real Carb dispatch / physics evidence; physical keyboard checks remain separate."""
import copy
import json
import subprocess
import sys
import numpy as np
import torch
import carb.input
from scipy.spatial.transform import Rotation
from mobile_manipulator.teleop.arm_cartesian import RPY_KEYS


def run_check(demo, app, root):
    arm = demo.arm_teleop
    E, K = carb.input.KeyboardEventType, carb.input.KeyboardInput
    provider = carb.input.acquire_input_provider()
    report = dict(pass_test=False, physical_keyboard='pending', rpy=[], mode_switch=[],
                  gripper=[], coexistence=[], recovery=[], crash=False, nan=False,
                  frame=arm.chain.root_link, linear_speed_m_s=arm.speed,
                  angular_speed_rad_s=arm.angular_speed)
    report['key_codes'] = {k: int(getattr(K, k)) for k in (
        'S', 'NUMPAD_0', 'NUMPAD_DEL', 'KEY_0', 'PERIOD', 'M',
        'NUMPAD_8', 'NUMPAD_2', 'NUMPAD_4', 'NUMPAD_6', 'NUMPAD_9', 'NUMPAD_3', 'NUMPAD_5')}
    fixture = [-.326505918, .128034161, -1.684972844, -.011332458, 1.566980365, -.300401601]
    camera_frame = (demo.wrist_camera.epoch, demo.wrist_camera.last_frame)
    report['camera'] = dict(fresh_frames=0, max_mount_position_error_m=0., max_mount_rotation_error_rad=0.)

    def save():
        (arm.out / 'orientation_diagnostic.json').write_text(json.dumps(report, indent=2, allow_nan=False))

    def emit(key, kind=E.KEY_PRESS, modifiers=0):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard, kind, getattr(K, key), modifiers)
        demo.sim.render()

    def tap(key):
        emit(key)
        emit(key, E.KEY_RELEASE)

    def matrix(p, q):
        out = np.eye(4)
        out[:3, 3] = p
        out[:3, :3] = Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()
        return out

    def step(n=1):
        nonlocal camera_frame
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            demo.step()
            assert np.isfinite(arm.actual_q()).all()
            camera = demo.wrist_camera
            frame_key = (camera.epoch, camera.last_frame)
            if frame_key == camera_frame:
                continue
            camera_frame = frame_key
            data, cfg = camera.sensor.data, camera.cfg
            body = demo.robot.data.body_state_w[0, demo.robot.body_names.index(cfg.mount_body_name)].cpu().numpy()
            relative = np.linalg.inv(matrix(body[:3], body[3:7])) @ matrix(
                data.pos_w[0].cpu().numpy(), data.quat_w_ros[0].cpu().numpy())
            expected = camera.mount_to_authored_optical @ matrix(cfg.offset_position, cfg.offset_quaternion_wxyz)
            error = np.linalg.inv(expected) @ relative
            ep, er = float(np.linalg.norm(error[:3, 3])), float(Rotation.from_matrix(error[:3, :3]).magnitude())
            report['camera']['fresh_frames'] += 1
            report['camera']['max_mount_position_error_m'] = max(report['camera']['max_mount_position_error_m'], ep)
            report['camera']['max_mount_rotation_error_rad'] = max(report['camera']['max_mount_rotation_error_rad'], er)
            assert ep < 2e-5 and er < np.deg2rad(.01), (ep, er, frame_key)
            assert not np.isnan(data.output[cfg.depth_type].cpu().numpy()).any()

    def set_mode(mode):
        if arm.mode != mode:
            tap('S')
            arm.step(1/120, True)
        assert arm.mode == mode

    def pose():
        return arm.chain.fk_jacobian(arm.actual_q())[:2]

    def setup():
        arm.sync(clear_error=True)
        demo.arm_command.move(fixture, 1/120)
        for _ in range(2000):
            step()
            if demo.arm_command.state == 'HOLD':
                break
        assert demo.arm_command.state == 'HOLD'
        step(120)
        assert not any(r['category'] in ('arm_table', 'gripper_table', 'arm_occluder', 'gripper_occluder')
                       for r in demo.collision_observer.snapshot()['active_pairs'])

    def recover():
        mode, context, q = arm.mode, demo.arm_recover_context(), arm.actual_q()
        tap('NUMPAD_5')
        arm.step(1/120, True)
        assert context == demo.arm_recover_context()
        assert arm.mode == mode and arm.latch is None and not arm.held
        assert np.array_equal(q, np.asarray(demo.arm_command.command, dtype=np.float32))
        report['recovery'].append(dict(mode=mode, gripper=demo.gripper.opening, preserved=True))

    def gripper_test(value, key):
        tap(key)
        step()
        assert demo.gripper.opening == value
        before = len([e for e in arm.events if e['reason'] == 'gripper target'])
        emit(key)
        step()
        for _ in range(4):
            emit(key, E.KEY_REPEAT)
            emit(key)  # Duplicate PRESS without RELEASE must also be ignored.
        step(120)
        emit(key, E.KEY_RELEASE)
        count = len([e for e in arm.events if e['reason'] == 'gripper target'])-before
        assert count == 1, count
        actual = float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]])
        target = demo.gripper.joint_target
        assert abs(actual-target) < .025, (actual, target)
        report['gripper'].append(dict(mode=arm.mode, key=key, g_cmd=value,
            actual_driver_q_rad=actual, target_driver_q_rad=target, held_command_count=count))

    try:
        while demo.settle_steps:
            step()
        setup()
        set_mode('RPY')
        for keys in (['NUMPAD_9'], ['NUMPAD_3'], ['NUMPAD_8'], ['NUMPAD_2'],
                     ['NUMPAD_4'], ['NUMPAD_6'], ['NUMPAD_8', 'NUMPAD_4']):
            setup()
            p0, r0 = pose()
            for key in keys:
                emit(key)
            rearmed = 0
            max_position_drift = 0.
            for _ in range(120):
                if not arm.latch and not set(keys).issubset(arm.held):
                    rearmed += 1
                    for key in keys:
                        emit(key)  # Diagnostic input only; normal focus safety unchanged.
                step()
                max_position_drift = max(max_position_drift, float(np.linalg.norm(pose()[0]-p0)))
                assert arm.latch is None, arm.events[-1]
            requested = (arm.orientation*r0.inv()).as_rotvec()
            for key in keys:
                emit(key, E.KEY_RELEASE)
            step()
            p, r = pose()
            actual = (r*r0.inv()).as_rotvec()
            direction = np.sum([RPY_KEYS[k] for k in keys], axis=0, dtype=float)
            direction /= np.linalg.norm(direction)
            row = dict(keys=keys, requested_rotvec_deg=np.rad2deg(requested).tolist(),
                actual_rotvec_deg=np.rad2deg(actual).tolist(), position_drift_m=(p-p0).tolist(),
                max_position_drift_m=max_position_drift, diagnostic_rearms=rearmed)
            report['rpy'].append(row)
            assert np.allclose(requested, direction*arm.angular_speed, atol=1e-6), row
            assert np.linalg.norm(actual-requested) < np.deg2rad(2.), row
            assert np.dot(actual, direction) > .8*arm.angular_speed, row
            assert np.linalg.norm(actual) < arm.angular_speed+np.deg2rad(.5), row
            assert max_position_drift < .004, row
            print('[ARM] RPY DIAGNOSTIC '+json.dumps(row), flush=True)
            save()
        # Mode switches, including a held Arm key, never rewrite q targets.
        for _ in range(2):
            p0, r0 = pose()
            q0, cmd0 = arm.actual_q(), list(demo.arm_command.command)
            context = demo.arm_recover_context()
            old_mode = arm.mode
            emit('NUMPAD_8')
            tap('S')
            arm.step(1/120, True)
            assert not arm.held and arm.mode != old_mode
            assert np.array_equal(q0, arm.actual_q()) and cmd0 == list(demo.arm_command.command)
            assert context == demo.arm_recover_context()
            assert np.linalg.norm(arm.position-p0) < 1e-12
            assert (arm.orientation*r0.inv()).magnitude() < 1e-12
            emit('NUMPAD_8', E.KEY_RELEASE)
            step(30)
            p, r = pose()
            row = dict(from_mode=old_mode, to_mode=arm.mode, command_jump_rad=0.,
                actual_q_drift_rad=float(np.max(np.abs(arm.actual_q()-q0))),
                ee_position_drift_m=float(np.linalg.norm(p-p0)),
                ee_orientation_drift_deg=float(np.rad2deg((r*r0.inv()).magnitude())))
            report['mode_switch'].append(row)
            assert row['ee_position_drift_m'] < .002 and row['ee_orientation_drift_deg'] < .5, row
        # M preserves both existing mappings; main-period remains a Base key.
        for shift, expected in ((0, [-demo.keyboard.linear_speed, 0., -demo.keyboard.yaw_speed]),
                (carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT, [-demo.keyboard.linear_speed, demo.keyboard.linear_speed, 0.])):
            emit('M', modifiers=shift)
            assert np.allclose(demo.keyboard.command(), expected)
            emit('M', E.KEY_RELEASE, shift)
        value = demo.gripper.opening
        tap('KEY_0')
        emit('PERIOD')
        assert demo.gripper.opening == value and demo.keyboard.command()[0] < 0
        emit('PERIOD', E.KEY_RELEASE)
        report['base_mapping_M_main_period'] = 'PASS'
        from tests.demo_gui_smoke import check_keyboard_input_types
        probe = copy.copy(demo.keyboard)
        probe.arm_teleop = None
        report['base_regression'] = check_keyboard_input_types(probe)
        for mode in ('XYZ', 'RPY'):
            set_mode(mode)
            gripper_test(0., 'NUMPAD_0')
            recover()  # Closed gripper, non-home Arm; exact nonarm preservation.
            gripper_test(1., 'NUMPAD_DEL')
            emit('COMMA')
            base = demo.keyboard.command()
            # S and Num5 must preserve Base input, mode changes don't clear latch.
            tap('S'); arm.step(1/120, True)
            assert demo.keyboard.command() == base
            recover()
            assert demo.keyboard.command() == base
            set_mode(mode)
            # Preserve-state checks above happen before physics. For live jog,
            # restore and settle the known fixture after repeated actual-q holds;
            # don't interpret a Num5 gravity-sag transient as input interference.
            emit('COMMA', E.KEY_RELEASE)
            setup()
            emit('COMMA')
            base = demo.keyboard.command()
            emit('NUMPAD_9')
            step()
            assert arm.active
            goal = arm.position.copy(), arm.orientation.as_quat().copy()
            tap('NUMPAD_0')
            demo.process_runtime_commands()  # Gripper-only action before next physics.
            assert arm.held == {'NUMPAD_9'} and arm.active
            assert np.array_equal(arm.position, goal[0]) and np.array_equal(arm.orientation.as_quat(), goal[1])
            assert demo.keyboard.command() == base
            step(10)
            tap('NUMPAD_DEL'); step()
            assert demo.keyboard.command() == base and arm.active
            emit('COMMA', E.KEY_RELEASE); step()
            assert demo.keyboard.command() == [0., 0., 0.] and arm.active
            emit('NUMPAD_9', E.KEY_RELEASE); step()
            assert arm.latch is None
            report['coexistence'].append(dict(mode=mode, base_arm_gripper='PASS', S='PASS', Num5='PASS'))
        # Safe orientation request at spawn until reachability/tracking/limits rejects.
        setup()
        set_mode('RPY')
        emit('NUMPAD_8')
        max_command_delta = 0.
        for i in range(6000):
            if not arm.latch and 'NUMPAD_8' not in arm.held:
                emit('NUMPAD_8')
            before = np.asarray(demo.arm_command.command)
            step()
            max_command_delta = max(max_command_delta, float(np.max(np.abs(np.asarray(demo.arm_command.command)-before))))
            if arm.latch:
                break
        assert arm.latch == 'ik', (arm.latch, arm.events[-1])
        emit('NUMPAD_8', E.KEY_RELEASE)
        event = arm.events[-1]
        assert 'IK REJECT' in event['reason'] and not arm.held
        qstop = arm.actual_q()
        # hold() captures actual q before this step's physics integration.
        assert np.array_equal(np.asarray(event['q']), np.asarray(demo.arm_command.command))
        step(30)
        drift = float(np.max(np.abs(arm.actual_q()-qstop)))
        assert drift < .025 and max_command_delta <= .04
        recover()
        report['orientation_reject'] = dict(status='PASS', steps=i+1, event=event,
            hold_drift_rad=drift, max_command_delta_rad=max_command_delta)
        # S must not bypass error latch, even when it synchronizes pose.
        arm.latch = 'ik'
        tap('S'); arm.step(1/120, True)
        assert arm.latch == 'ik'
        recover()
        # Existing CLI controls go through runtime socket; actual target is verified.
        for value in (0., 1.):
            result = subprocess.run([sys.executable, str(root/'launch/control/send_gripper_target.py'), str(value)],
                capture_output=True, text=True, timeout=10)
            assert result.returncode == 0, result.stderr
            step(120)
            assert demo.gripper.opening == value
            assert abs(float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]])-demo.gripper.joint_target) < .025
        report['send_gripper_target'] = 'PASS; close/open actual driver reached'
        # Test R through real keyboard dispatcher, preserving existing reset semantics.
        tap('R'); step()
        assert demo.reset_count > 0 and demo.gripper.opening == 1.
        assert np.allclose(demo.arm_command.command, demo.arm_home[0].cpu().numpy())
        assert not arm.held and arm.latch is None
        while demo.settle_steps:
            step()
        assert np.linalg.norm(demo.snapshot()['position'][:2]) < .02
        assert np.linalg.norm(demo.scene.target.data.root_pos_w[0].cpu().numpy()-np.array([1., 0., .425])) < .001
        report['whole_scene_reset'] = 'PASS'
        set_mode('XYZ')
        setup()  # Retain a safe, non-singular pose at spawn for physical RPY tests.
        report['pass_test'] = True
        print('[ARM] C3.9 automatic orientation/gripper checks PASS; physical checks pending', flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        save()
        arm.save()
        print('[ARM] C3.9 evidence: '+str(arm.out), flush=True)


def run_recovery_check(demo, app, root, prior_directory):
    """补测已真实触发 joint-limit 的拒绝/恢复；不重复已通过的单轴与输入检查。"""
    arm = demo.arm_teleop
    prior = json.loads((prior_directory / 'orientation_diagnostic.json').read_text())
    assert len(prior['rpy']) == 7 and len(prior['mode_switch']) == 2
    assert len(prior['gripper']) == 4 and len(prior['coexistence']) == 2
    assert all(row['base_arm_gripper'] == 'PASS' for row in prior['coexistence'])
    assert prior['base_regression']['pass_test'] and prior['base_mapping_M_main_period'] == 'PASS'
    events = json.loads((prior_directory / 'summary.json').read_text())['events']
    rejection = next(row for row in reversed(events) if 'IK REJECT: joint_limit' in row['reason'])
    target = rejection['q']  # Valid actual-q checkpoint, never a rejected IK output.
    report = dict(prior)
    report.pop('error', None)
    report['pass_test'] = False
    report['prior_checks_source'] = str(prior_directory)
    report['recovery_followup'] = dict(pass_test=False, initial_checkpoint_q=target)
    E, K = carb.input.KeyboardEventType, carb.input.KeyboardInput
    provider = carb.input.acquire_input_provider()

    def emit(key, kind=E.KEY_PRESS):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard, kind, getattr(K, key), 0)
        demo.sim.render()

    def tap(key):
        emit(key); emit(key, E.KEY_RELEASE)

    def step(n=1):
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            demo.step()
            assert np.isfinite(arm.actual_q()).all()
            assert not np.isnan(demo.wrist_camera.sensor.data.output[demo.wrist_camera.cfg.depth_type].cpu().numpy()).any()

    def move(q):
        demo.arm_command.move(q, 1/120)
        for _ in range(3000):
            step()
            if demo.arm_command.state == 'HOLD':
                break
        assert demo.arm_command.state == 'HOLD'
        step(120)

    try:
        while demo.settle_steps:
            step()
        # Interpolated existing q_cmd path to the valid near-limit checkpoint.
        move(target)
        tap('S'); arm.step(1/120, True)
        assert arm.mode == 'RPY'
        emit('NUMPAD_8')
        max_delta = 0.
        for i in range(1200):
            if not arm.latch and 'NUMPAD_8' not in arm.held:
                emit('NUMPAD_8')
            before = np.asarray(demo.arm_command.command)
            step()
            max_delta = max(max_delta, float(np.max(np.abs(np.asarray(demo.arm_command.command)-before))))
            if arm.latch:
                break
        emit('NUMPAD_8', E.KEY_RELEASE)
        assert arm.latch == 'ik' and not arm.held
        event = arm.events[-1]
        assert 'IK REJECT' in event['reason']
        assert np.array_equal(np.asarray(event['q']), np.asarray(demo.arm_command.command))
        q = arm.actual_q()
        step(30)
        drift = float(np.max(np.abs(arm.actual_q()-q)))
        assert drift < .025 and max_delta <= .04, (drift, max_delta)
        context, mode = demo.arm_recover_context(), arm.mode
        tap('NUMPAD_5'); arm.step(1/120, True)
        assert context == demo.arm_recover_context() and arm.mode == mode
        assert arm.latch is None and not arm.held
        report['orientation_reject'] = dict(status='PASS', steps=i+1, event=event,
            hold_drift_rad=drift, max_command_delta_rad=max_delta,
            original_full_jog_rejection=rejection)
        arm.latch = 'ik'
        tap('S'); arm.step(1/120, True)
        assert arm.latch == 'ik'  # Switching never clears safety error.
        tap('NUMPAD_5'); arm.step(1/120, True)
        assert arm.latch is None
        for value in (0., 1.):
            result = subprocess.run([sys.executable, str(root/'launch/control/send_gripper_target.py'), str(value)],
                capture_output=True, text=True, timeout=10)
            assert result.returncode == 0, result.stderr
            step(120)
            assert demo.gripper.opening == value
            actual = float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]])
            assert abs(actual-demo.gripper.joint_target) < .025, actual
        report['send_gripper_target'] = 'PASS; close/open actual driver reached'
        count, epoch = demo.reset_count, demo.wrist_camera.epoch
        tap('R'); step()
        assert demo.reset_count == count+1 and demo.wrist_camera.epoch == epoch+1
        assert demo.gripper.opening == 1. and arm.latch is None and not arm.held
        assert np.allclose(demo.arm_command.command, demo.arm_home[0].cpu().numpy())
        while demo.settle_steps:
            step()
        assert np.linalg.norm(demo.snapshot()['position'][:2]) < .02
        assert np.linalg.norm(demo.scene.target.data.root_pos_w[0].cpu().numpy()-np.array([1., 0., .425])) < .001
        report['whole_scene_reset'] = 'PASS'
        if arm.mode != 'XYZ':
            tap('S'); arm.step(1/120, True)
        move([-.326505918, .128034161, -1.684972844, -.011332458, 1.566980365, -.300401601])
        report['recovery_followup']['pass_test'] = True
        report['pass_test'] = True
        print('[ARM] C3.9 recovery/CLI/reset followup PASS; safe physical test pose READY', flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        (arm.out / 'orientation_diagnostic.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        arm.save()
        print('[ARM] C3.9 evidence: '+str(arm.out), flush=True)
