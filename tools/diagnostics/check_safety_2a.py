"""Safety-2A 有界诊断；事件注入与真实 PhysX 证据分别标记，不改变物理。"""
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np


def run_check(demo, app, out, *, suite='roles'):
    from pxr import PhysicsSchemaTools
    from mobile_manipulator.control.contact_safety import SafetyStopError
    from mobile_manipulator.tasks.safety import task_step
    from mobile_manipulator.teleop.runtime_command_server import send_command

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if 'cuda' in demo.robot.device else 'cpu'
    result_path = out / f'{device}_{suite}.json'
    report = dict(pass_test=False, device=demo.robot.device, suite=suite,
                  camera=demo.wrist_camera is not None, cases={}, physics_modified=False)
    deadline = time.monotonic() + 150
    started = time.monotonic()
    dt = demo.sim.cfg.dt
    obs = demo.collision_observer

    def step(n=1):
        for _ in range(n):
            if time.monotonic() > deadline:
                raise TimeoutError('Safety-2A diagnostic wall deadline')
            assert app.is_running() and demo.sim.is_playing()
            assert demo.step() is not None

    def reset():
        demo.reset()
        while demo.settle_steps:
            step()

    def inject(pairs):
        # 使用实际 observer 与 GUI 共享执行 gate；这是注入，不是实际接触。
        obs.clear()
        demo.contact_safety.reset()
        v = SimpleNamespace(x=0., y=0., z=1.)
        headers = [SimpleNamespace(collider0=PhysicsSchemaTools.sdfPathToInt(a),
            collider1=PhysicsSchemaTools.sdfPathToInt(b), type='CONTACT_FOUND',
            num_contact_data=1, contact_data_offset=0, source='EVENT_INJECTION',
            sensor_body=a, identity_resolution='provided_collider_path') for a,b in pairs]
        obs._contact(headers, [SimpleNamespace(position=v,normal=v,separation=.001)])
        demo.update_contact_safety()
        return obs.snapshot()

    def plan_at(point):
        import torch
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from mobile_manipulator.tasks.legacy.ground_truth_grasp import _plan, stage_base_at_table
        demo.keyboard.enabled = True
        stage_base_at_table(demo, app)
        plan = _plan(demo, np.asarray(point), demo.arm_teleop.chain, torch,
                     DifferentialIKController, DifferentialIKControllerCfg)
        assert plan is not None, 'diagnostic IK failed'
        return plan

    def seek(q, label, reason):
        demo.arm_command.move(q, dt, .15, source='safety_2a_'+label)
        for _ in range(2200):
            step()
            rows = [r for r in obs.snapshot()['active_contact_details']
                    if r['policy']['reason'] == reason]
            if rows:
                report['cases'][label] = dict(source='REAL_PHYSX', contacts=rows,
                    shared_state=demo.contact_safety.state,
                    base_latched_pairs=[list(p) for p in demo.runtime_base_safety.latches])
                return rows
            assert demo.contact_safety.state == 'NORMAL', demo.contact_safety.last_collision_event
            if demo.arm_command.state == 'HOLD':
                break
        return []

    try:
        reset()
        if suite == 'grasp':
            from mobile_manipulator.contracts.json_utils import to_jsonable as _jsonable
            from mobile_manipulator.tasks.legacy.ground_truth_grasp import run
            from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT
            result = _jsonable(run(demo, app, MOBILE_MANIPULATOR_ROOT, trials=1))
            (out/'grasp_compatibility.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            report['cases']['physical_grasp'] = dict(source='REAL_PHYSX', result=result)
            assert result['pass_test'], result
            assert demo.contact_safety.state == 'NORMAL'
            report['pass_test'] = True
            return

        shapes = demo.runtime_base_safety.shapes
        arm = next(s['path'] for s in shapes if s['body'] == 'xarm_link6' and s['enabled'])
        fixture = next(s['path'] for s in shapes if s['path'].startswith(demo.scene.cfg.table_path+'/Top/'))
        obj = next(s['path'] for s in shapes if s['path'].startswith(demo.scene.cfg.occluder.path+'/'))
        for label,pairs,stop in (
                ('robot_object', [(arm,obj)], False),
                ('robot_fixture', [(arm,fixture)], True),
                ('mixed_object_fixture', [(arm,obj),(arm,fixture)], True),
                ('unknown_entity', [(arm,'/World/UnknownCollider')], True)):
            snap = inject(pairs)
            assert (demo.contact_safety.state != 'NORMAL') == stop
            assert bool(obs.active_details) == stop
            report['cases']['injected_'+label] = dict(source='EVENT_INJECTION', snapshot=snap,
                                                     safety=demo.contact_safety.snapshot())

        reset()
        plan = plan_at([.95,.04,.425])
        rows = seek(plan['solved']['pregrasp']['q'], 'physical_static_object', 'robot_object')
        if not rows:
            rows = seek(plan['solved']['grasp']['q'], 'physical_static_object', 'robot_object')
        assert rows, 'no real Robot-Object contact reported'
        assert demo.contact_safety.state == 'NORMAL'
        assert not demo.runtime_base_safety.latches
        assert any(obj in r['pair'] for r in rows), 'expected existing static blue Object'
        demo.arm_command.cancel(demo.arm_teleop.actual_q().tolist())  # 正常诊断停在首次允许接触。
        assert send_command(dict(type='arm_target',q=list(demo.arm_command.command),unit='rad',
                                 mode='linear',max_speed_rad_s=.1))['ok']
        step()
        assert demo.contact_safety.state == 'NORMAL'

        reset()
        plan = plan_at([.98,-.18,.425])
        from mobile_manipulator.tasks.legacy.ground_truth_grasp import _execute_arm_target
        _execute_arm_target(demo,app,plan['solved']['pregrasp']['q'],.25)
        rows = seek(plan['solved']['grasp']['q'], 'physical_fixture', 'robot_fixture')
        assert rows and demo.contact_safety.state == 'CONTACT_HOLD'
        assert demo.arm_command.state == 'HOLD'
        hold = demo.contact_safety.hold_q
        for _ in range(12):
            step()
            assert demo.contact_safety.hold_q == hold
            assert demo.contact_safety.hold_target_updates == 1
        assert not send_command(dict(type='arm_home'))['ok']
        try:
            task_step(demo)
        except SafetyStopError:
            report['cases']['fixture_execution_gate'] = dict(source='REAL_PHYSX',
                failure_reason='COLLISION_FAILURE', hold_updates=1, runtime_rejected=True)
        else:
            raise AssertionError('task bypassed Fixture hold')
        report['pass_test'] = True
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        report['wall_s'] = time.monotonic()-started
        report['final_safety'] = demo.contact_safety.snapshot()
        result_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print('SAFETY_2A_RESULT',result_path,report['pass_test'],flush=True)
