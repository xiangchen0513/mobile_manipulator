"""Optional GUI smoke through real Carb event dispatch; never edits acceptance JSON."""
import asyncio
import json
import time
import numpy as np
import carb.input
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file


def run_smoke(demo, app, project):
    keyboard = demo.keyboard
    provider = carb.input.acquire_input_provider()
    E = carb.input.KeyboardEventType
    K = carb.input.KeyboardInput
    SHIFT = carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT
    rows = []
    started = time.monotonic()
    report = dict(passed=False, kind='GUI visualization smoke only; NOT beta2 acceptance')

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
        advance(240)
        viewport = get_active_viewport()
        assert viewport is not None
        capture = capture_viewport_to_file(viewport, str(project/'generated/gui_demo_initial.png'))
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
        for key,a,b in [('Q',1.1,1.1),('Z',.9,.9),('W',1.1,1),('X',.9,1),('E',1,1.1),('C',1,.9)]:
            before = [keyboard.linear_speed,keyboard.yaw_speed]
            tap(key)
            assert np.allclose([keyboard.linear_speed,keyboard.yaw_speed],np.array(before)*[a,b])
            speed_changes.append(dict(key=key,linear=keyboard.linear_speed,yaw=keyboard.yaw_speed))
        # Check min/max limits without sending high-speed motion to PhysX.
        for _ in range(40): tap('Q')
        assert keyboard.linear_speed == keyboard.linear_max and keyboard.yaw_speed == keyboard.yaw_max
        for _ in range(80): tap('Z')
        assert keyboard.linear_speed == keyboard.linear_min and keyboard.yaw_speed == keyboard.yaw_min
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
        state = demo.snapshot()
        assert np.linalg.norm(state['position'][:2]) < .02 and abs(state['rpy'][2]) < .02
        assert all(state['wheels'])
        report['reset_pass'] = True
        move('J',[0,0,1],steps=471,label='turn_to_90')
        forward = move('I',[1,0,0],steps=240,label='body_forward_90')
        assert abs(forward['initial_yaw_deg']-90) < 2
        assert forward['displacement'][1] > .35 and abs(forward['displacement'][0]) < .03
        report['body_frame_90_pass'] = True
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
        (project/'generated/gui_demo_smoke.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('GUI_SMOKE_RESULT', report['passed'], flush=True)
