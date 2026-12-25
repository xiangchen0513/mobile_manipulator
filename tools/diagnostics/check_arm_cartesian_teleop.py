"""C3.8 real simulation/Carb dispatch evidence, separate from physical keyboard tests."""
import json
import subprocess
import sys
import numpy as np
import carb.input
from dataclasses import asdict
from mobile_manipulator.teleop.arm_cartesian import ARM_KEYS


def run_stability(demo, app):
    """Same extended pose as the failed test, but base stays far from table."""
    from mobile_manipulator.control.arm_target import DEFAULT_ARM_TARGET_SPEED_RAD_S
    arm = demo.arm_teleop
    rows = []
    report = dict(pass_test=False, scene='occlusion40_wide', setup='extended pose at spawn; no contact')
    provider = carb.input.acquire_input_provider()
    E, K = carb.input.KeyboardEventType, carb.input.KeyboardInput
    last_cmd = np.asarray(demo.arm_command.command)

    def emit(key, kind=E.KEY_PRESS):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard, kind, getattr(K, key), 0)
        demo.sim.render()

    def step(stage):
        nonlocal last_cmd
        assert app.is_running() and demo.sim.is_playing()
        demo.step()
        q = arm.actual_q()
        p, r, _ = arm.chain.fk_jacobian(q)
        cmd = np.asarray(demo.arm_command.command)
        rows.append(dict(stage=stage, q=q.tolist(), q_cmd=cmd.tolist(), p=p.tolist(),
            dq=demo.robot.data.joint_vel[0, demo.ids].cpu().tolist(),
            command_delta=float(np.max(np.abs(cmd-last_cmd))), latch=arm.latch))
        last_cmd = cmd.copy()
        assert np.isfinite(q).all()

    def metrics(stage):
        sample = [r for r in rows if r['stage'] == stage][-60:]
        p = np.asarray([r['p'] for r in sample])
        return dict(ee_position_peak_to_peak_m=np.ptp(p, axis=0).tolist(),
                    max_joint_speed_rad_s=float(np.max(np.abs([r['dq'] for r in sample]))))

    try:
        while demo.settle_steps:
            step('settle')
        # Captured from the previous shared-DLS pregrasp solution, all six rad.
        fixture = [-.326505918, .128034161, -1.684972844, -.011332458, 1.566980365, -.300401601]
        demo.arm_command.move(fixture, 1/120)
        while demo.arm_command.state != 'HOLD':
            step('setup')
        for _ in range(300):
            step('fixed_hold')
        report['baseline'] = metrics('fixed_hold')
        p0, _, _ = arm.chain.fk_jacobian(arm.actual_q())
        emit('NUMPAD_3')
        for _ in range(120):
            if not arm.latch and 'NUMPAD_3' not in arm.held:
                emit('NUMPAD_3')  # Diagnostic-only focus retry, never normal jog.
            step('jog')
            assert arm.latch is None, arm.events[-1]
        emit('NUMPAD_3', E.KEY_RELEASE)
        for _ in range(120):
            step('released_hold')
        p1, _, _ = arm.chain.fk_jacobian(arm.actual_q())
        report['displacement_m'] = (p1-p0).tolist()
        report['released_hold'] = metrics('released_hold')
        report['max_jog_command_step_rad'] = max(r['command_delta'] for r in rows if r['stage']=='jog')
        assert report['max_jog_command_step_rad'] <= DEFAULT_ARM_TARGET_SPEED_RAD_S/120 + 1e-6
        assert report['displacement_m'][2] < -.015
        for key in ('baseline', 'released_hold'):
            assert max(report[key]['ee_position_peak_to_peak_m']) < .002, (key, report[key])
        assert not any(demo.collision_observer.snapshot()['active_flags'].values())
        report['pass_test'] = True
        print('[ARM] FREE-SPACE STABILITY PASS '+json.dumps(report), flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        (arm.out / 'stability.json').write_text(json.dumps(report, indent=2))
        np.savez_compressed(arm.out / 'stability_trace.npz',
            stage=np.asarray([r['stage'] for r in rows]),
            q=np.asarray([r['q'] for r in rows]), q_cmd=np.asarray([r['q_cmd'] for r in rows]),
            p=np.asarray([r['p'] for r in rows]), dq=np.asarray([r['dq'] for r in rows]))


def prepare_contact(demo, app, root):
    """Place a safe high pose away from target/occluder; user performs actual jog."""
    import torch
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from mobile_manipulator.tasks.legacy.ground_truth_grasp import stage_base_at_table, _plan
    from mobile_manipulator.control.arm_target import DEFAULT_ARM_TARGET_SPEED_RAD_S
    while demo.settle_steps:
        demo.step()
    staging = stage_base_at_table(demo, app, cruise_speed_m_s=.4)
    # Only reuse pose computation, no grasp/close/lift execution or object changes.
    plan = _plan(demo, np.array([.98, -.18, .425]), demo.arm_teleop.chain, torch,
                 DifferentialIKController, DifferentialIKControllerCfg)
    if plan is None:
        raise RuntimeError('Contact setup IK unreachable')
    q = plan['solved']['pregrasp']['q']
    demo.arm_command.move(q, 1/120, DEFAULT_ARM_TARGET_SPEED_RAD_S)
    while demo.arm_command.state != 'HOLD':
        assert app.is_running()
        demo.step()
    for _ in range(60):
        demo.step()
    unsafe = [r for r in demo.collision_observer.snapshot()['active_pairs']
              if r['category'] in ('arm_table', 'gripper_table', 'arm_occluder', 'gripper_occluder')]
    assert not unsafe, unsafe
    report = dict(staging=staging, setup_q=q, goal_world=plan['solved']['pregrasp']['goal_world_position'],
                  automatic_grasp_executed=False, manual_contact='pending')
    (demo.arm_teleop.out / 'contact_setup.json').write_text(json.dumps(report, indent=2))
    print('[ARM] MANUAL CONTACT READY: Num3 lowers slowly; release at COLLISION STOP, then Num5', flush=True)


def run_check(demo, app, root):
    arm = demo.arm_teleop
    report = dict(pass_test=False, physical_keyboard='pending', crash=False, nan=False,
                  xyz=[], regression={}, recover={}, ik_reject={})
    report['camera'] = dict(fresh_frames=0, max_mount_translation_error_m=0.,
                            max_mount_rotation_error_rad=0.)
    report['fk'] = dict(max_position_error_m=0., max_orientation_error_rad=0.)
    from scipy.spatial.transform import Rotation
    camera_frame = None

    def matrix(p, qwxyz):
        value = np.eye(4)
        value[:3, 3] = p
        value[:3, :3] = Rotation.from_quat(np.asarray(qwxyz)[[1, 2, 3, 0]]).as_matrix()
        return value

    def fixed(root_link, end_link):
        p, r = arm.chain.fixed_transform(root_link, end_link)
        value = np.eye(4)
        value[:3, 3], value[:3, :3] = p, r.as_matrix()
        return value

    base_to_arm = fixed('base_footprint', 'xarm_link_base')
    link6_to_tool = fixed('xarm_link6', 'xarm_xarm_gripper_base_link')
    provider = carb.input.acquire_input_provider()
    E, K = carb.input.KeyboardEventType, carb.input.KeyboardInput

    def save():
        (arm.out / 'diagnostic.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

    def emit(key, kind=E.KEY_PRESS):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard, kind, getattr(K, key), 0)
        demo.sim.render()

    def step(n=1):
        nonlocal camera_frame
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            demo.step()
            assert np.isfinite(arm.actual_q()).all()
            states = demo.robot.data.body_state_w[0].cpu().numpy()
            base = states[demo.robot.body_names.index('base_footprint')]
            wrist_body = states[demo.robot.body_names.index('xarm_link6')]
            p, r, _ = arm.chain.fk_jacobian(arm.actual_q())
            fk_world = matrix(base[:3], base[3:7]) @ base_to_arm @ matrix(p, r.as_quat()[[3, 0, 1, 2]])
            actual_tool = matrix(wrist_body[:3], wrist_body[3:7]) @ link6_to_tool
            err = np.linalg.inv(actual_tool) @ fk_world
            ep, er = float(np.linalg.norm(err[:3, 3])), float(Rotation.from_matrix(err[:3, :3]).magnitude())
            report['fk']['max_position_error_m'] = max(report['fk']['max_position_error_m'], ep)
            report['fk']['max_orientation_error_rad'] = max(report['fk']['max_orientation_error_rad'], er)
            assert ep < .001 and er < .01, ('FK/PhysX frame mismatch', ep, er)
            wrist = demo.wrist_camera
            if wrist is not None and wrist.last_frame != camera_frame:
                camera_frame = wrist.last_frame
                data = wrist.sensor.data
                cfg = wrist.cfg
                offset = matrix(cfg.offset_position, cfg.offset_quaternion_wxyz)
                expected = wrist.mount_to_authored_optical @ offset
                measured = np.linalg.inv(matrix(wrist_body[:3], wrist_body[3:7])) @ matrix(
                    data.pos_w[0].cpu().numpy(), data.quat_w_ros[0].cpu().numpy())
                error = np.linalg.inv(expected) @ measured
                cp, cr = float(np.linalg.norm(error[:3, 3])), float(Rotation.from_matrix(error[:3, :3]).magnitude())
                camera = report['camera']
                camera['fresh_frames'] += 1
                camera['max_mount_translation_error_m'] = max(camera['max_mount_translation_error_m'], cp)
                camera['max_mount_rotation_error_rad'] = max(camera['max_mount_rotation_error_rad'], cr)
                assert cp < 2e-5 and cr < np.deg2rad(.01), ('Camera follow mismatch', cp, cr)
                rgb = data.output['rgb'][0].cpu().numpy()
                depth = data.output[cfg.depth_type][0].cpu().numpy()
                assert rgb.shape == (cfg.height, cfg.width, 3) and np.isfinite(rgb).all()
                assert not np.isnan(depth).any()

    def remote(flag):
        result = subprocess.run([sys.executable, str(root/'launch/control/send_arm_target.py'), flag],
                                capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        step()
        for _ in range(2000):
            if demo.arm_command.state == 'HOLD':
                break
            step()
        assert demo.arm_command.state == 'HOLD'
        step(60)
        report['regression'][flag] = dict(status='PASS', reply=result.stdout.strip(),
            actual_error_rad=float(np.max(np.abs(arm.actual_q()-np.asarray(demo.arm_command.target)))))

    def nonarm():
        return dict(base=demo.robot.data.root_state_w.cpu().numpy().tolist(),
            target=demo.scene.target.data.root_state_w.cpu().numpy().tolist(),
            occluder=asdict(demo.scene.cfg.occluder) if demo.scene.cfg.occluder else None,
            gripper=demo.gripper.opening, reset_count=demo.reset_count, steps=demo.steps,
            other_joint_q=demo.robot.data.joint_pos[0, demo.other_ids].cpu().tolist(),
            camera_epoch=demo.wrist_camera.epoch if demo.wrist_camera else None,
            camera_time_s=demo.wrist_camera.time_s if demo.wrist_camera else None,
            camera_frame=demo.wrist_camera.sensor.frame.cpu().tolist() if demo.wrist_camera else None)

    try:
        while demo.settle_steps:
            step()
        step(60)
        report['key_codes'] = {key: int(getattr(K, key)) for key in (
            'NUMPAD_8', 'NUMPAD_2', 'NUMPAD_4', 'NUMPAD_6', 'NUMPAD_9', 'NUMPAD_3', 'NUMPAD_5', 'KEY_8')}
        # Validate the old base semantics independently of Arm.
        from tests.demo_gui_smoke import check_keyboard_input_types
        # The pre-existing probe shallow-copies keyboard; avoid sharing arm state.
        import copy
        probe = copy.copy(demo.keyboard)
        probe.arm_teleop = None
        report['regression']['base_mapping'] = check_keyboard_input_types(probe)
        remote('--home')
        for keys in (['NUMPAD_8'], ['NUMPAD_2'], ['NUMPAD_4'], ['NUMPAD_6'],
                     ['NUMPAD_9'], ['NUMPAD_3'], ['NUMPAD_8', 'NUMPAD_4']):
            p0, r0, _ = arm.chain.fk_jacobian(arm.actual_q())
            for key in keys:
                emit(key)
            focus_rearms = 0
            for _ in range(120):
                if not arm.latch and not set(keys).issubset(arm.held):
                    focus_rearms += 1
                    for key in keys:
                        emit(key)
                step()
            for key in keys:
                emit(key, E.KEY_RELEASE)
            step()
            p, r, _ = arm.chain.fk_jacobian(arm.actual_q())
            row = dict(keys=keys, displacement_m=(p-p0).tolist(),
                orientation_error_rad=float(np.linalg.norm((r*r0.inv()).as_rotvec())), latch=arm.latch,
                diagnostic_rearms=focus_rearms)
            report['xyz'].append(row)
            assert arm.latch is None, row
            expected = np.sum([ARM_KEYS[k]
                               for k in keys], axis=0, dtype=float)
            expected /= np.linalg.norm(expected)
            assert float(np.dot(p-p0, expected)) > .015, row
            assert row['orientation_error_rad'] < .02, row
            save()
        # Base + Arm use the real dispatcher simultaneously; each release is independent.
        emit('COMMA'); emit('NUMPAD_9')
        step(30)
        assert demo.keyboard.command()[0] < 0 and arm.active
        emit('COMMA', E.KEY_RELEASE)
        step()
        assert demo.keyboard.command() == [0., 0., 0.] and arm.active
        emit('NUMPAD_9', E.KEY_RELEASE)
        step()
        report['regression']['base_arm_coexistence'] = 'PASS'
        # Num5 in a non-home pose, at a moved base, must leave every other state untouched.
        before = nonarm()
        q = arm.actual_q()
        emit('NUMPAD_5')
        arm.step(1/120, True)  # Exact input action before any physics evolution.
        after = nonarm()
        assert before == after, (before, after)
        assert np.array_equal(q, np.asarray(demo.arm_command.command, dtype=np.float32))
        assert not arm.held and arm.latch is None
        emit('NUMPAD_5', E.KEY_RELEASE)
        report['recover'] = dict(status='PASS', before=before, after=after, hold_q=q.tolist())
        remote('--observation')
        remote('--home')
        # Upward motion at spawn: no table collision used to manufacture failure.
        emit('NUMPAD_9')
        for i in range(2500):
            if not arm.latch and 'NUMPAD_9' not in arm.held:
                emit('NUMPAD_9')
            step()
            if arm.latch:
                break
        assert arm.latch == 'ik', arm.latch
        emit('NUMPAD_9', E.KEY_RELEASE)
        assert not arm.held
        qstop = arm.actual_q()
        hold_event = arm.events[-1]
        assert 'IK REJECT' in hold_event['reason']
        assert np.array_equal(np.asarray(hold_event['q']), np.asarray(demo.arm_command.command))
        step(30)
        drift = float(np.max(np.abs(arm.actual_q()-qstop)))
        assert drift < .02, drift
        emit('NUMPAD_5'); step(); emit('NUMPAD_5', E.KEY_RELEASE)
        assert arm.latch is None
        report['ik_reject'] = dict(status='PASS', steps=i+1, hold_drift_rad=drift,
                                   recover=True, nan=False, rejection=hold_event)
        remote('--home')
        # Explicit IK fault injection verifies validation before any physics
        # write of a bad target. This is separate from the real unreachable jog.
        import torch
        compute = arm.ik.compute
        report['ik_output_guards'] = []
        try:
            for label, output in (
                    ('nonfinite', np.full(6, np.nan)),
                    ('wrong_shape', np.zeros(5)),
                    ('joint_limit', arm.limits[:, 1] + .01)):
                q_before = arm.actual_q()
                arm.ik.compute = lambda *a, result=output, **kw: torch.tensor(result[None], dtype=torch.float32, device=demo.robot.device)
                emit('NUMPAD_8')
                arm.step(1/120, True)
                assert arm.latch == 'ik' and not arm.held
                assert np.array_equal(q_before, arm.actual_q())
                assert np.array_equal(q_before, np.asarray(demo.arm_command.command, dtype=np.float32))
                report['ik_output_guards'].append(dict(case=label, rejected=True, actual_q_unchanged=True))
                emit('NUMPAD_8', E.KEY_RELEASE)
                emit('NUMPAD_5'); arm.step(1/120, True); emit('NUMPAD_5', E.KEY_RELEASE)
        finally:
            arm.ik.compute = compute
        report['pass_test'] = True
        print('[ARM] C3.8 automatic XYZ/diagonal/recover/IK/coexistence checks PASS; physical contact/keyboard pending', flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        save()
        arm.save()
        print('[ARM] evidence: '+str(arm.out), flush=True)
