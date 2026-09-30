"""Optional GUI smoke through real Carb event dispatch; never edits acceptance JSON."""
from dataclasses import asdict
from mobile_manipulator.config import BASE_COMMAND_LIMITS, CONFIGURATION_SOURCE, ARM_CONTROL_CFG, ARM_CONFIGURATION_SOURCE
import asyncio
import json
import time
import copy
import io
from contextlib import redirect_stdout
from types import SimpleNamespace
import numpy as np
import carb.input
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
from mobile_manipulator.teleop.keyboard import _key_name


def check_keyboard_input_types(keyboard):
    """Exercise both callback entry points without changing the live keyboard."""
    E = carb.input.KeyboardEventType
    K = carb.input.KeyboardInput
    shift = carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT
    keys = ('W', 'J', 'COMMA', 'PERIOD', 'SPACE', 'R')
    captured = io.StringIO()
    with redirect_stdout(captured):
        for make_input in (lambda name: getattr(K, name), lambda name: SimpleNamespace(name=name), lambda name: name):
            probe = copy.copy(keyboard)
            probe.clear(); probe.enabled = True; probe.debug_input = True; probe.reset_requested = False
            probe.linear_speed, probe.yaw_speed = .2, .4

            def event(name, kind=E.KEY_PRESS, shifted=False):
                e = SimpleNamespace(input=make_input(name), type=kind, modifiers=shift if shifted else 0)
                probe.print_input(e, 'type-compatibility')
                probe.on_event(e)

            for name in keys:
                assert _key_name(make_input(name)) == name
            # Independent expectations; speed changes must never initiate movement.
            for name,linear,yaw in [('W',.22,.4),('X',.198,.4),('E',.198,.44),
                                    ('C',.198,.396),('Q',.2178,.4356),('Z',.19602,.39204)]:
                event(name)
                assert np.allclose([probe.linear_speed,probe.yaw_speed],[linear,yaw])
                assert probe.command() == [0.,0.,0.]
                event(name,E.KEY_REPEAT); event(name,E.KEY_RELEASE)
                assert np.allclose([probe.linear_speed,probe.yaw_speed],[linear,yaw])
            probe.linear_speed,probe.yaw_speed = .2,.4
            for name,shifted,expected in [('J',False,[0,0,.4]),('J',True,[0,.2,0]),
                ('L',True,[0,-.2,0]),('COMMA',False,[-.2,0,0]),('PERIOD',False,[-.2,0,.4]),
                ('COMMA',True,[-.2,0,0]),('PERIOD',True,[-.2,-.2,0])]:
                event(name,shifted=shifted); assert np.allclose(probe.command(),expected)
                event(name,E.KEY_RELEASE,shifted); assert probe.command() == [0.,0.,0.]
            for stop in ('K','SPACE'):
                event('I'); event(stop); assert probe.command() == [0.,0.,0.]
                event('I',E.KEY_REPEAT); assert probe.command() == [0.,0.,0.]
                event('I',E.KEY_RELEASE)
            event('I'); event('R')
            assert probe.reset_requested and probe.command() == [0.,0.,0.]
        for bad in (123, None, SimpleNamespace(name=123)):
            for invoke in (_key_name,
                           lambda v: probe.print_input(SimpleNamespace(input=v,type=E.KEY_PRESS,modifiers=0),'bad'),
                           lambda v: probe.on_event(SimpleNamespace(input=v,type=E.KEY_PRESS,modifiers=0))):
                try:
                    invoke(bad)
                except TypeError as exc:
                    assert type(bad).__name__ in str(exc) and repr(bad) in str(exc)
                else:
                    raise AssertionError('Unsupported input silently accepted')
    assert all(token in captured.getvalue() for token in ('raw=', 'name=', 'modifiers=', 'action='))
    print('KEYBOARD_INPUT_TYPES_PASS: Kit enum / enum-like / str; debug / movement / speed / stop / reset',flush=True)
    return dict(pass_test=True, input_types=['Kit enum','enum-like','str'], keys=list(keys), unknown_type_error=True)


def run_smoke(demo, app, MOBILE_MANIPULATOR_ROOT):
    keyboard = demo.keyboard
    provider = carb.input.acquire_input_provider()
    E = carb.input.KeyboardEventType
    K = carb.input.KeyboardInput
    SHIFT = carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT
    rows = []
    started = time.monotonic()
    report = dict(passed=False, kind='GUI visualization smoke only; NOT beta2 acceptance')
    report.update(arm_control_config=asdict(ARM_CONTROL_CFG), arm_configuration_source=ARM_CONFIGURATION_SOURCE,
                  arm_initialization=demo.initial_arm_verification,
                  arm_hold_target_rad=demo.arm_home.detach().cpu().numpy()[0].tolist())

    def advance(steps):
        frames = []
        for _ in range(steps):
            assert app.is_running() and demo.sim.is_playing(), 'GUI closed or simulation paused during smoke'
            frames.append(demo.step())
        return frames

    def emit(key, kind=E.KEY_PRESS, shift=False):
        provider.buffer_keyboard_key_event(keyboard.keyboard, kind, getattr(K,key), SHIFT if shift else 0)
        # Render-only pumps Kit input dispatch without an uncontrolled physics step.
        demo.sim.render()

    def tap(key, shift=False):
        emit(key, shift=shift)
        emit(key, E.KEY_RELEASE, shift)

    def move(key, direction, shift=False, steps=60, label=None):
        if shift: emit('LEFT_SHIFT', shift=True)
        count = keyboard.event_count
        emit(key, shift=shift)
        expected = np.array(direction)*[keyboard.linear_speed,keyboard.linear_speed,keyboard.yaw_speed]
        assert keyboard.event_count > count, 'Keyboard subscription did not receive injected event'
        assert np.allclose(keyboard.command(), expected), (key,shift,keyboard.command(),expected)
        initial = demo.snapshot()
        frames = advance(steps)
        world = np.array([f['velocity'] for f in frames])
        yaw = np.array([f['rpy'][2] for f in frames])
        body = np.column_stack((np.cos(yaw)*world[:,0]+np.sin(yaw)*world[:,1],
                                -np.sin(yaw)*world[:,0]+np.cos(yaw)*world[:,1],world[:,5]))
        assert np.all(np.abs(body.mean(axis=0)-expected) < [.01,.01,.015]), (key,body.mean(axis=0),expected)
        assert all(all(f['wheels']) for f in frames), 'Wheel support lost'
        row = dict(key=label or key, shift=shift, command=expected.tolist(), mean_actual_body=body.mean(axis=0).tolist(),
                   displacement=(np.array(frames[-1]['position'])-initial['position']).tolist(),
                   initial_yaw_deg=float(np.rad2deg(initial['rpy'][2])),
                   yaw_delta=float(np.unwrap([initial['rpy'][2]]+[f['rpy'][2] for f in frames])[-1]-initial['rpy'][2]))
        # Release Shift first on purpose: releasing the movement key must still stop.
        if shift: emit('LEFT_SHIFT', E.KEY_RELEASE)
        emit(key, E.KEY_RELEASE)
        assert keyboard.command() == [0.,0.,0.]
        frames = advance(30)
        assert np.max(np.abs(np.array([f['velocity'] for f in frames[-15:]])[:,[0,1,5]])) < .01
        rows.append(row)
        print('GUI_SMOKE_MOVE', json.dumps(row), flush=True)
        return row

    try:
        report['keyboard_input_types'] = check_keyboard_input_types(keyboard)
        assert np.allclose(demo.arm_home.cpu().numpy()[0], ARM_CONTROL_CFG.initial_joint_pos, atol=1e-6, rtol=1e-6)
        assert demo.initial_arm_verification['max_initial_error_rad'] < 1e-6
        assert demo.initial_arm_verification['max_initial_velocity_rad_s'] < 1e-6
        advance(240)
        # Unlike buffer_keyboard_key_event, Carb CHAR dispatch supplies str input.
        char_events = []
        def observe_char(e, *args):
            if e.deviceType == carb.input.DeviceType.KEYBOARD and e.event.type == E.CHAR:
                assert isinstance(e.event.input, str)
                char_events.append(dict(input=e.event.input, type=e.event.type.name))
            return True
        observer = keyboard.input.subscribe_to_input_events(observe_char, device=keyboard.keyboard, order=-99999)
        before = (keyboard.linear_speed,keyboard.yaw_speed,keyboard.reset_requested,keyboard.command())
        try:
            for char in ('W','w','J',',','.','R',' '):
                provider.buffer_keyboard_char_event(keyboard.keyboard,char,0)
                demo.sim.render()
            assert len(char_events) == 7
            assert before == (keyboard.linear_speed,keyboard.yaw_speed,keyboard.reset_requested,keyboard.command())
        finally:
            keyboard.input.unsubscribe_to_input_events(observer)
        report['carb_string_char_events'] = char_events
        viewport = get_active_viewport()
        assert viewport is not None
        capture = capture_viewport_to_file(viewport, str(MOBILE_MANIPULATOR_ROOT/'generated/gui_demo_initial.png'))
        task = asyncio.ensure_future(capture.wait_for_result(completion_frames=5))
        for _ in range(60):
            demo.sim.render()
            if task.done(): break
        assert task.done() and task.result(), 'GUI viewport capture incomplete'
        # Expected vectors are specified independently of the keyboard implementation.
        normal = [('I',[1,0,0]),('COMMA',[-1,0,0]),('J',[0,0,1]),('L',[0,0,-1]),
                  ('U',[1,0,1]),('O',[1,0,-1]),('M',[-1,0,-1]),('PERIOD',[-1,0,1])]
        holo = [('J',[0,1,0]),('L',[0,-1,0]),('U',[1,1,0]),('O',[1,-1,0]),
                ('M',[-1,1,0]),('PERIOD',[-1,-1,0]),('I',[1,0,0]),('COMMA',[-1,0,0])]
        for key,direction in normal: move(key,direction)
        for key,direction in holo: move(key,direction,True)
        for key,shift in [('K',False),('K',True),('SPACE',False)]:
            emit('I'); advance(5)
            tap(key,shift)
            assert keyboard.command() == [0.,0.,0.]
            emit('I',E.KEY_REPEAT)
            assert keyboard.command() == [0.,0.,0.], 'Repeat rearmed stop'
            emit('I',E.KEY_RELEASE)
            advance(10)
        report['stop_and_release_pass'] = True
        speed_changes = []
        for pair in ((('W',.22,.4),('X',.198,.4)),
                     (('E',.2,.44),('C',.2,.396)),
                     (('Q',.22,.44),('Z',.198,.396))):
            keyboard.linear_speed, keyboard.yaw_speed = .2,.4
            for key,linear,yaw in pair:
                # Raw Carb enum -> real subscriber -> action resolution, not helper("w").
                emit(key)
                assert np.allclose([keyboard.linear_speed,keyboard.yaw_speed],[linear,yaw])
                assert keyboard.command() == [0.,0.,0.], 'Speed key initiated movement'
                emit(key,E.KEY_REPEAT)
                assert np.allclose([keyboard.linear_speed,keyboard.yaw_speed],[linear,yaw])
                emit(key,E.KEY_RELEASE)
                assert np.allclose([keyboard.linear_speed,keyboard.yaw_speed],[linear,yaw])
                assert keyboard.command() == [0.,0.,0.]
                speed_changes.append(dict(key=key,linear=linear,yaw=yaw,repeat_release_unchanged=True))
        # New speed is used only when a movement key is subsequently pressed.
        keyboard.linear_speed,keyboard.yaw_speed = .2,.4
        tap('W')
        move('I',[1,0,0],label='forward_after_speed_up')
        tap('E')
        move('J',[0,0,1],label='yaw_after_speed_up')
        # Check min/max limits without sending high-speed motion to PhysX.
        for _ in range(40): tap('Q')
        assert keyboard.linear_speed == keyboard.linear_max and keyboard.yaw_speed == keyboard.yaw_max
        for _ in range(80): tap('Z')
        assert keyboard.linear_speed == keyboard.linear_min and keyboard.yaw_speed == keyboard.yaw_min
        assert keyboard.limits is demo.controller.cfg is BASE_COMMAND_LIMITS
        vx,vy,wz = BASE_COMMAND_LIMITS.axis_maxima
        assert keyboard.linear_max == max(vx,vy) and keyboard.yaw_max == wz
        keyboard.linear_speed,keyboard.yaw_speed = keyboard.linear_max,keyboard.yaw_max
        bounds_rows = []
        state_before = demo.robot.data.root_vel_w.clone()
        # GUI press -> requested command -> real controller.compute; never apply high speeds.
        for key,shift,expected in [
            ('I',False,[vx,0.,0.]),('COMMA',False,[-vx,0.,0.]),
            ('J',True,[0.,vy,0.]),('L',True,[0.,-vy,0.]),
            ('U',True,[vx,vy,0.]),('O',True,[vx,-vy,0.]),
            ('M',True,[-vx,vy,0.]),('PERIOD',True,[-vx,-vy,0.]),
            ('J',False,[0.,0.,wz]),('L',False,[0.,0.,-wz])]:
            if shift: emit('LEFT_SHIFT',shift=True)
            emit(key,shift=shift)
            requested = keyboard.command()
            limited,_ = demo.controller.compute(requested)
            final = limited.detach().cpu().numpy()[0]
            assert np.allclose(final,expected), (key,shift,final)
            assert np.array_equal(state_before.cpu().numpy(),demo.robot.data.root_vel_w.cpu().numpy())
            bounds_rows.append(dict(key=key,shift=shift,requested=requested,final=final.tolist(),physical_write=False))
            emit(key,E.KEY_RELEASE,shift)
            if shift: emit('LEFT_SHIFT',E.KEY_RELEASE)
            assert keyboard.command() == [0.,0.,0.]
        report['configuration_propagation'] = dict(pass_test=True,configuration_source=CONFIGURATION_SOURCE,
            command_limits=asdict(BASE_COMMAND_LIMITS),linear_setting_max=keyboard.linear_max,
            yaw_setting_max=keyboard.yaw_max,cases=bounds_rows)
        keyboard.linear_speed,keyboard.yaw_speed = .2,.4
        report['speed_adjustments'] = speed_changes
        report['demo_speed_bounds_pass'] = True
        for key in ('T','B'):
            tap(key)
            assert keyboard.command() == [0.,0.,0.]
        # Reset while moving; reset is processed by the GUI loop, not by this helper.
        emit('U'); advance(20); tap('R',True); advance(240)
        emit('U',E.KEY_RELEASE)
        assert demo.reset_count == 1 and keyboard.command() == [0.,0.,0.]
        assert demo.arm_reset_verifications[-1]['max_initial_error_rad'] < 1e-6
        assert demo.arm_reset_verifications[-1]['max_initial_velocity_rad_s'] < 1e-6
        report['arm_reset_verifications'] = demo.arm_reset_verifications
        state = demo.snapshot()
        assert np.linalg.norm(state['position'][:2]) < .02 and abs(state['rpy'][2]) < .02
        assert all(state['wheels'])
        report['reset_pass'] = True
        move('J',[0,0,1],steps=471,label='turn_to_90')
        forward = move('I',[1,0,0],steps=240,label='body_forward_90')
        assert abs(forward['initial_yaw_deg']-90) < 2
        assert forward['displacement'][1] > .35 and abs(forward['displacement'][0]) < .03
        report['body_frame_90_pass'] = True
        report['gripper_runtime'] = run_gripper_runtime_smoke(demo, advance, tap, emit, E, MOBILE_MANIPULATOR_ROOT)
        report['passed'] = True
    finally:
        keyboard.clear()
        report.update(movements=rows, contact_audit=demo.audit, ground_contact_identities=demo.ground_identities,
                      max_arm_deviation_deg=demo.max_arm_deg, max_roll_pitch_deg=demo.max_rp_deg.tolist(),
                      max_abs_nonplanar_before=demo.max_nonplanar.tolist(),
                      max_preserved_component_error=demo.max_preserved_error, reset_checks=demo.reset_checks,
                      input_events_received=keyboard.event_count, physics_steps=demo.steps,
                      physics_dt_s=1/120, wall_elapsed_s=time.monotonic()-started,
                      rendering_note='Each physics step renders; wall throughput is not physics/controller accuracy',
                      full_log_review_pending=True)
        (MOBILE_MANIPULATOR_ROOT/'generated/gui_demo_smoke.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('GUI_SMOKE_RESULT', report['passed'], flush=True)


def run_gripper_runtime_smoke(demo, advance, tap, emit, E, root):
    """Actual localhost clients plus main-thread stepping; same live robot."""
    import subprocess
    import sys
    import socket
    from mobile_manipulator.teleop.runtime_command_server import send_command, ADDRESS, read_message
    from tests.support.beta3_metrics import characterize
    cfg=demo.gripper.cfg
    ids,_=demo.robot.find_joints([cfg.driver_joint_name,*cfg.follower_joint_names],preserve_order=True)
    bid=[demo.robot.body_names.index(n) for n in ['xarm_link6','xarm_left_finger','xarm_right_finger']]
    limits=demo.robot.root_physx_view.get_dof_limits()[0,ids].cpu().numpy()
    geometry=json.loads((root/'generated/beta3_finalization/opening_measurement.json').read_text())
    pads=[geometry['pads'][n]['centroid_local_m'] for n in ['xarm_left_finger','xarm_right_finger']]
    rows={}
    def cli(script,*args):
        p=subprocess.run([sys.executable,str(root/'launch/control'/script),*map(str,args)],capture_output=True,text=True,timeout=10)
        assert p.returncode==0,(p.stdout,p.stderr)
        reply=json.loads(p.stdout);assert reply['ok'] and reply['status']=='accepted'
    def hold(label):
        q=[];poses=[]
        for _ in range(360):
            advance(1);q.append(demo.robot.data.joint_pos[0,ids].cpu().numpy().copy())
            poses.append(demo.robot.data.body_state_w[0,bid,:7].cpu().numpy().copy())
            assert np.allclose(demo.robot.data.joint_pos_target[0,demo.ids].cpu().numpy(),demo.arm_command.command)
            assert np.isclose(float(demo.robot.data.joint_pos_target[0,demo.gripper.joint_ids[0]]),demo.gripper.joint_target)
        row=characterize(np.array(q),demo.gripper.joint_target,np.array(poses),limits,1/120,pads)
        assert row['pass_test'],(label,row)
        rows[label]=row
    for label,g in [('open',1),('mid',.5),('close',0),('reopen',1)]:
        cli('send_gripper_target.py',g);hold(label)
    target=list(ARM_CONTROL_CFG.initial_joint_pos);target[0]+=np.deg2rad(5)
    cli('send_arm_target.py','--rad',*target,'--max-speed-deg-s',5)
    advance(5);assert demo.arm_command.state=='MOVING'
    cli('send_gripper_target.py',.5)
    emit('I');advance(60);emit('I',E.KEY_RELEASE)
    hold('arm_base_gripper_coexistence')
    assert np.max(np.abs(demo.robot.data.joint_pos[0,demo.ids].cpu().numpy()-target))<.03
    base_before=np.array(demo.snapshot()['position'])
    cli('send_arm_target.py','--home');hold('arm_home_preserves_gripper')
    assert demo.gripper.opening==.5
    assert np.linalg.norm(np.array(demo.snapshot()['position'])[:2]-base_before[:2])<.01
    # Replace an in-flight gripper target, then drain multiple commands in one frame.
    cli('send_gripper_target.py',1);advance(5)
    cli('send_gripper_target.py',.5);cli('send_gripper_target.py',0);advance(1)
    assert demo.gripper.opening==0;hold('supersede')
    rejected=[]
    for value in [-.1,1.1,float('nan'),float('inf')]:
        before=demo.gripper.opening
        with socket.create_connection(ADDRESS,timeout=2) as s:
            s.sendall((json.dumps(dict(type='gripper_target',value=value))+'\n').encode());reply=json.loads(read_message(s))
        assert not reply['ok'];advance(1);assert demo.gripper.opening==before
        rejected.append(str(value))
    cli('send_arm_target.py','--rad',*target,'--max-speed-deg-s',2)
    cli('send_gripper_target.py',.5);advance(5)
    count=demo.reset_count;tap('R');advance(360)
    assert demo.reset_count==count+1 and demo.gripper.opening==cfg.initial_opening
    assert demo.arm_command.state=='HOLD';assert np.allclose(demo.arm_command.command,ARM_CONTROL_CFG.initial_joint_pos)
    hold('keyboard_reset')
    # Server remains usable after Keyboard R. Move base away before socket reset.
    cli('send_gripper_target.py',0);emit('I');advance(60);emit('I',E.KEY_RELEASE)
    cli('send_arm_target.py','--rad',*target,'--max-speed-deg-s',2)
    cli('send_gripper_target.py',.5);cli('send_runtime_command.py','reset')
    cli('send_gripper_target.py',0) # Same batch as reset: MUST be discarded.
    advance(360);assert demo.gripper.opening==cfg.initial_opening
    assert demo.arm_command.state=='HOLD';assert np.allclose(demo.arm_command.command,ARM_CONTROL_CFG.initial_joint_pos)
    assert np.linalg.norm(demo.snapshot()['position'][:2])<.02
    assert not demo.runtime_server.drain();hold('socket_reset_priority')
    cli('send_gripper_target.py',.5);hold('fresh_command_after_reset')
    cli('send_gripper_target.py',1);hold('final_open')
    return dict(pass_test=True,stages=rows,invalid_values_rejected=rejected,
        actual_cli=True,arm_gripper_target_ownership=True,latest_target_wins=True,
        keyboard_socket_shared_reset=True,old_targets_do_not_reappear=True)
