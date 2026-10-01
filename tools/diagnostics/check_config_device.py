"""C3.10 bounded smoke through the actual GUI, Carb, control and sensor paths."""
import json
import numpy as np
import torch
import carb.input
import carb.settings
import omni.physx
from pxr import PhysicsSchemaTools


def run_check(demo, app, out, *, requested_device):
    out.mkdir(parents=True, exist_ok=True)
    arm, dt = demo.arm_teleop, demo.sim.cfg.dt
    report = dict(pass_test=False, requested_device=requested_device, checks={},
                  linear_speed_m_s=arm.speed, angular_speed_rad_s=arm.angular_speed,
                  physics_dt_s=dt, frame=arm.chain.root_link,
                  input='real Carb provider event injection; not a new physical keyboard audit',
                  crash=False, nan=False, focus_retries=0)
    E, K = carb.input.KeyboardEventType, carb.input.KeyboardInput
    provider = carb.input.acquire_input_provider()
    frames = set()
    report['raw_contact_headers'] = []
    def raw_contact(headers, data):
        for h in headers:
            if len(report['raw_contact_headers']) < 30:
                report['raw_contact_headers'].append(dict(kind=str(h.type), points=int(h.num_contact_data),
                    pair=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1)]))
    raw_subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(raw_contact)

    def emit(key, kind=E.KEY_PRESS):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard, kind, getattr(K, key), 0)
        demo.sim.render()

    def tap(key):
        emit(key)
        emit(key, E.KEY_RELEASE)

    def step(n=1, held=()):
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            # Retrying injected test input does not change normal focus safety.
            for key in held:
                if ((key.startswith('NUMPAD') and key not in arm.held)
                        or (key == 'I' and demo.keyboard.active_key != key)):
                    report['focus_retries'] += 1
                    emit(key)
            demo.step()
            assert torch.isfinite(demo.robot.data.root_state_w).all()
            assert torch.isfinite(demo.robot.data.joint_pos).all()
            if demo.wrist_camera:
                camera = demo.wrist_camera
                frames.add((camera.epoch, camera.last_frame))
                data = camera.sensor.data
                assert not torch.isnan(data.output[camera.cfg.depth_type]).any()
                assert data.output['rgb'].shape[1:3] == (camera.cfg.height, camera.cfg.width)

    def arm_move(q):
        arm.sync(clear_error=True)
        demo.arm_command.move(q, dt)
        for _ in range(2000):
            step()
            if demo.arm_command.state == 'HOLD':
                break
        assert demo.arm_command.state == 'HOLD'
        step(180)
        assert np.max(np.abs(arm.actual_q()-q)) < .08

    try:
        requested = torch.device(requested_device)
        actual_device = torch.device(demo.robot.device)
        assert actual_device.type == requested.type
        if requested.index is not None:
            assert actual_device.index == requested.index
        while demo.settle_steps:
            step()
        camera = demo.wrist_camera
        report['devices'] = dict(simulation=demo.sim.device, robot=demo.robot.device,
            robot_state=str(demo.robot.data.joint_pos.device), ik=str(arm.ik.ee_pos_des.device),
            target=demo.scene.target.device, camera=camera.sensor.device if camera else None,
            camera_rgb=str(camera.sensor.data.output['rgb'].device) if camera else None,
            contact=('GPU PhysX contact tensors -> explicit host readback -> existing classification'
                     if demo.collision_observer.gpu_reports is not None else 'host PhysX callbacks'))
        assert arm.ik.ee_pos_des.device == demo.robot.data.joint_pos.device
        assert demo.scene.target.data.root_state_w.device == demo.robot.data.joint_pos.device
        if camera:
            assert camera.sensor.data.output['rgb'].device == demo.robot.data.joint_pos.device
        report['checks']['scene_articulation'] = 'PASS'
        before = demo.robot.data.root_pos_w[0].detach().cpu().numpy().copy()
        emit('I')
        step(24, held=('I',))
        assert demo.last_base_command[0] > 0
        emit('I', E.KEY_RELEASE)
        step()
        moved = demo.robot.data.root_pos_w[0].detach().cpu().numpy()-before
        assert moved[0] > .02, moved
        report['base_displacement_m'] = moved.tolist()
        tap('M')
        # Test the M mapping before its RELEASE clears the command.
        emit('M')
        assert demo.keyboard.direction == (-1, 0, -1)
        emit('M', E.KEY_RELEASE)
        report['checks']['base_and_M'] = 'PASS'
        fixture = np.array([-.326505918, .128034161, -1.684972844,
                            -.011332458, 1.566980365, -.300401601])
        arm_move(fixture)
        report['checks']['arm_q'] = 'PASS'
        report['jogs'] = []
        for mode, keys in (('XYZ', ('NUMPAD_4',)), ('XYZ', ('NUMPAD_4', 'NUMPAD_9')),
                           ('RPY', ('NUMPAD_4',)), ('RPY', ('NUMPAD_8', 'NUMPAD_4'))):
            if arm.mode != mode:
                old = np.asarray(demo.arm_command.command).copy()
                tap('S')
                arm.step(dt, True)
                assert np.array_equal(old, np.asarray(demo.arm_command.command))
            p0, r0, _ = arm.chain.fk_jacobian(arm.actual_q())
            for key in keys:
                emit(key)
            step(24, held=keys)
            assert arm.latch is None, arm.events[-1]
            requested_p = arm.position-p0
            requested_r = (arm.orientation*r0.inv()).as_rotvec()
            for key in keys:
                emit(key, E.KEY_RELEASE)
            step(30)
            p, r, _ = arm.chain.fk_jacobian(arm.actual_q())
            actual_p, actual_r = p-p0, (r*r0.inv()).as_rotvec()
            assert np.linalg.norm(actual_p if mode == 'XYZ' else actual_r) > .002
            report['jogs'].append(dict(mode=mode, keys=keys, duration_s=24*dt,
                requested_translation_m=requested_p.tolist(), actual_translation_m=actual_p.tolist(),
                requested_rotvec_rad=requested_r.tolist(), actual_rotvec_rad=actual_r.tolist()))
        report['checks']['xyz_rpy_dls'] = 'PASS'
        for key, value in (('NUMPAD_0', 0.), ('NUMPAD_DEL', 1.)):
            emit('I')
            tap(key)
            assert demo.keyboard.active_key == 'I'
            demo.process_runtime_commands()
            assert demo.gripper.opening == value
            emit('I', E.KEY_RELEASE)
            step(180)
            actual = float(demo.robot.data.joint_pos[0, demo.gripper.joint_ids[0]])
            assert abs(actual-demo.gripper.joint_target) < .025, actual
        report['checks']['gripper_and_base_coexistence'] = 'PASS'
        old_context = demo.arm_recover_context()
        tap('NUMPAD_5')
        arm.step(dt, True)
        assert old_context == demo.arm_recover_context()
        assert arm.latch is None and not arm.held
        report['checks']['arm_recover'] = 'PASS'
        observation = demo.collision_observer.snapshot()
        assert observation['event_counts'].get('TASK_SUPPORT_GROUND', 0) > 0
        assert observation['event_counts'].get('TASK_TARGET_TABLE', 0) > 0
        report['contact_counts'] = observation['event_counts']
        report['checks']['contact_observation'] = 'PASS'
        old_reset, epoch = demo.reset_count, camera.epoch if camera else None
        tap('R')
        step()
        assert demo.reset_count == old_reset+1
        assert demo.gripper.opening == 1. and arm.latch is None
        while demo.settle_steps:
            step()
        assert np.max(np.abs(arm.actual_q()-np.asarray(demo.arm_home.cpu())[0])) < .06
        if camera:
            assert camera.epoch == epoch+1 and len(frames) > 20
            assert demo.camera_preview_window is not None
            assert torch.any(camera.sensor.data.output['rgb'] != 0)
            report['camera'] = dict(profile=camera.cfg.profile, fresh_frames=len(frames),
                preview=True, renderer='RTX GPU even with CPU physics')
            report['checks']['camera_preview'] = 'PASS'
        report['checks']['reset'] = 'PASS'
        if demo.collision_observer.gpu_reports is not None:
            # Match the existing normal GUI Stop/Play rebuilding path.
            demo.sim.stop()
            app.update()
            demo.sim.reset()
            demo.robot.update(dt)
            demo.collision_observer.rebind_physics(demo.sim.stage, demo.robot)
            demo.reset()
            while demo.settle_steps:
                step()
            assert demo.collision_observer.snapshot()['event_counts'].get('TASK_SUPPORT_GROUND', 0) > 0
            report['checks']['timeline_physics_rebuild'] = 'PASS'
        report['checks']['finite_no_crash'] = 'PASS'
        report['pass_test'] = True
        print('[AUDIT] DEVICE SMOKE PASS '+json.dumps(report), flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        report['nan'] = not bool(torch.isfinite(demo.robot.data.root_state_w).all()
                                 and torch.isfinite(demo.robot.data.joint_pos).all())
        report['crash'] = not app.is_running()
        print('[AUDIT] DEVICE SMOKE FAIL '+repr(exc), flush=True)
        raise
    finally:
        report['final_snapshot'] = demo.snapshot()
        report['final_contact'] = demo.collision_observer.snapshot()
        report['contact_processing_disabled'] = carb.settings.get_settings().get('/physics/disableContactProcessing')
        raw_subscription = None
        (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
