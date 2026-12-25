"""Safety-1 限步物理回归；只运行仿真，不连接实车。"""
import json
import math
from pathlib import Path
import time

import numpy as np


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def run_check(demo, app, out):
    # GUI 已创建唯一 App；这里绝不创建第二个 SimulationContext。
    import __main__
    suite = __main__.args.safety_1_suite
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if 'cuda' in demo.robot.device else 'cpu'
    report = dict(pass_test=False, suite=suite, device=demo.robot.device,
                  camera=demo.wrist_camera is not None,
                  input='programmatic keyboard handler / localhost TCP; physical keyboard NOT VERIFIED',
                  cases={}, simulation_only=True)
    deadline = time.monotonic()+240
    from mobile_manipulator.control.contact_safety import SafetyStopError
    from mobile_manipulator.teleop.runtime_command_server import send_command
    dt = demo.sim.cfg.dt
    arm = demo.arm_teleop
    hold_rows = []

    def step(n=1):
        for _ in range(n):
            if time.monotonic()>deadline:
                raise TimeoutError('Safety-1 bounded test exceeded wall timeout')
            assert app.is_running() and demo.sim.is_playing()
            assert demo.step() is not None
            assert np.isfinite(arm.actual_q()).all()

    def settle():
        while demo.settle_steps:
            step()

    def move(q, speed=.25):
        demo.arm_command.move(list(q), dt, speed, source='diagnostic_fixture')
        for _ in range(2200):
            step()
            demo.check_operation_safety()
            if demo.arm_command.state == 'HOLD':
                break
        else:
            raise TimeoutError('fixture trajectory timeout')
        step(60)

    def sample_hold(label):
        q = arm.actual_q()
        p, r, _ = arm.chain.fk_jacobian(q)
        hold_rows.append(dict(label=label, sim_time=demo.steps*dt, actual_q=q.tolist(),
            accepted_q_cmd=list(demo.arm_command.command),
            actuator_target=demo.robot.root_physx_view.get_dof_position_targets()[0,demo.ids].cpu().tolist(),
            qd=demo.robot.data.joint_vel[0,demo.ids].cpu().tolist(), ee_pose=p.tolist(),
            ee_pose_frame=arm.chain.root_link, ee_quaternion_xyzw=r.as_quat().tolist(),
            active_contact=demo.contact_safety.snapshot()['active_unsafe_contacts'],
            state=demo.contact_safety.state, hold_target_updates=demo.contact_safety.hold_target_updates))

    def table_fixture(target, allow_contact=False):
        import torch
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from mobile_manipulator.tasks.legacy.ground_truth_grasp import _plan, stage_base_at_table
        demo.keyboard.enabled = True
        stage_base_at_table(demo, app)
        plan = _plan(demo, np.asarray(target), arm.chain, torch,
                     DifferentialIKController, DifferentialIKControllerCfg)
        assert plan is not None, 'fixture IK failed'
        if allow_contact:
            from mobile_manipulator.tasks.legacy.ground_truth_grasp import _execute_arm_target
            try:
                _execute_arm_target(demo, app, plan['solved']['pregrasp']['q'], .15)
            except SafetyStopError:
                report['cases']['mission_moving_collision_failure']=dict(pass_test=True,
                    failure_reason='COLLISION_FAILURE', arm_state=demo.arm_command.state)
                return plan
        else:
            move(plan['solved']['pregrasp']['q'])
        assert demo.contact_safety.state == 'NORMAL', demo.contact_safety.snapshot()
        return plan

    def seek_contact(plan, label):
        if demo.contact_safety.state == 'NORMAL':
            demo.arm_command.move(plan['solved']['grasp']['q'], dt, .04, source='bounded_contact_'+label)
            for _ in range(2000):
                step()
                if demo.contact_safety.state != 'NORMAL':
                    break
                if demo.arm_command.state == 'HOLD':
                    raise AssertionError('contact fixture finished without dangerous contact: '+label)
            else:
                raise TimeoutError('contact fixture step bound reached')
        event = demo.contact_safety.last_collision_event
        assert event is not None and demo.arm_command.state == 'HOLD'
        report['cases'][label] = dict(pass_test=True, event=event)
        return event

    try:
        settle()
        assert math.isclose(arm.speed,.10) and math.isclose(arm.angular_speed,math.radians(30))
        if suite == 'contacts':
            from tests.check_base_command_limits import check_command_limits
            report['cases']['base_limits'] = check_command_limits()
            from mobile_manipulator.scene.runtime_base_safety import filter_contact_command
            constraints=[([0.,0.,0.],[1.,0.,0.])]
            assert np.allclose(filter_contact_command([-1.,.1,0.],constraints,np.zeros(2)),[0.,.1,0.])
            assert np.allclose(filter_contact_command([.1,.1,0.],constraints,np.zeros(2)),[.1,.1,0.])
            demo.keyboard.enabled=True
            assert send_command(dict(type='base_velocity',command=[.03,0.,0.],duration_s=1.))['ok']
            before=demo.robot.data.root_pos_w[0].cpu().numpy().copy();step(24)
            assert demo.robot.data.root_pos_w[0,0].item()>before[0]
            assert send_command(dict(type='base_stop'))['ok'];step()
            report['cases']['base_motion_tangent_retreat_filter']=dict(pass_test=True)
            for mode,key in (('XYZ','NUMPAD_9'),('RPY','NUMPAD_4')):
                if arm.mode != mode:
                    arm.key_event('S','KEY_PRESS');step();arm.key_event('S','KEY_RELEASE')
                arm.key_event(key,'KEY_PRESS');step(6);arm.key_event(key,'KEY_RELEASE');step(20)
                assert arm.latch is None and demo.contact_safety.state=='NORMAL'
                report['cases'][mode]=dict(pass_test=True)
            for key in ('NUMPAD_0','NUMPAD_DEL'):
                arm.key_event(key,'KEY_PRESS');step(120);arm.key_event(key,'KEY_RELEASE')
                assert demo.contact_safety.state=='NORMAL'
            report['cases']['gripper_open_close']=dict(pass_test=True)
            # 恢复原始已冻结 spawn/home，不改变任何任务物体几何。
            demo.reset();settle()
            plan=table_fixture([.98,-.18,.425])
            event=seek_contact(plan,'table_contact')
            assert any('Table' in str(r['pair']) for r in event['contacts'])
            hold=demo.contact_safety.hold_q
            sample_hold('first_stop')
            for _ in range(5):
                arm.key_event('NUMPAD_5','KEY_PRESS');step();arm.key_event('NUMPAD_5','KEY_RELEASE')
                assert demo.contact_safety.hold_q==hold
            reply=send_command(dict(type='arm_home'))
            assert not reply['ok'],reply
            report['cases']['runtime_rejection']=reply
            q_reply=send_command(dict(type='arm_target',q=list(hold),unit='rad',mode='linear',
                                      max_speed_rad_s=.1))
            assert not q_reply['ok'],q_reply
            report['cases']['runtime_absolute_q_rejection']=q_reply
            status=send_command(dict(type='safety_status'))
            assert status['safety']['state']!='NORMAL'
            import subprocess, sys
            cli=subprocess.run([sys.executable,str(out.parents[3]/'launch/control/send_arm_target.py'),'--home'],
                               capture_output=True,text=True,timeout=15)
            assert cli.returncode==1 and not json.loads(cli.stdout)['ok'],(cli.stdout,cli.stderr)
            readback=subprocess.run([sys.executable,str(out.parents[3]/'launch/control/send_runtime_command.py'),
                                     'safety-status'],capture_output=True,text=True,timeout=15)
            assert readback.returncode==0 and json.loads(readback.stdout)['safety']['state']!='NORMAL'
            report['cases']['external_cli_rejection_and_readback']=dict(pass_test=True,
                send_arm_target_exit_code=cli.returncode, safety_status_exit_code=readback.returncode)
            assert not send_command(dict(type='gripper_target',value=0.))['ok']
            from mobile_manipulator.tasks.legacy.ground_truth_grasp import _execute_arm_target
            try:
                _execute_arm_target(demo,app,demo.arm_home[0].cpu().tolist(),.1)
            except SafetyStopError:
                report['cases']['mission_rejection']=dict(pass_test=True,failure_reason='COLLISION_FAILURE')
            else:
                raise AssertionError('mission bypassed hold')
            for _ in range(120):
                step();sample_hold('fixed_contact_hold')
            assert demo.contact_safety.hold_target_updates==1
            assert all(np.max(np.abs(np.asarray(r['accepted_q_cmd'])-hold))<1e-7 for r in hold_rows)
            assert all(np.max(np.abs(np.asarray(r['actuator_target'])-hold))<1e-6 for r in hold_rows)
            report['cases']['fixed_hold_target']=dict(pass_test=True,updates=1)
            demo.reset();settle()
            assert demo.contact_safety.state=='NORMAL' and demo.contact_safety.last_collision_event is None
            plan=table_fixture([.95,.04,.425], allow_contact=True)
            event=seek_contact(plan,'occluder_contact')
            assert any('Occluder' in str(r['pair']) for r in event['contacts'])
            assert demo.gripper.joint_target==demo.contact_safety.gripper_hold_q
            report['cases']['gripper_dangerous_hold']=dict(pass_test=True,
                hold_q=demo.gripper.joint_target,opening=demo.gripper.opening)
            # 复用既有 Base 退离；不执行 Arm 恢复动作，也不修改其 Hold target。
            retreat_start=demo.robot.data.root_pos_w[0].cpu().tolist()
            for i in range(240):
                if i%8==0:
                    assert send_command(dict(type='base_velocity',command=[-.08,0.,0.],duration_s=1.))['ok']
                step()
                if not demo.runtime_base_safety.latches and not demo.contact_safety.active_contacts:
                    break
            else:
                raise AssertionError('existing Base retreat did not clear dangerous contact')
            assert send_command(dict(type='base_stop'))['ok'];step(70)
            assert demo.contact_safety.state=='CONTACT_HOLD'  # 不自动解锁。
            arm.key_event('NUMPAD_5','KEY_PRESS');step();arm.key_event('NUMPAD_5','KEY_RELEASE')
            assert demo.contact_safety.state=='NORMAL'
            report['cases']['base_retreat_clear_and_explicit_recovery']=dict(pass_test=True,
                start_position=retreat_start,end_position=demo.robot.data.root_pos_w[0].cpu().tolist(),
                base_events=demo.runtime_base_safety.events[-12:])
            demo.reset();settle()
            move(demo.arm_home[0].cpu().tolist())
            report['cases']['reset_and_normal_motion']=dict(pass_test=True)
        elif suite == 'commands':
            # 仅重测补充命令反馈/clear；复用已通过的接触/Hold/CUDA/Mission 证据。
            plan=table_fixture([.95,.04,.425], allow_contact=True)
            seek_contact(plan,'occluder_contact')
            hold=demo.contact_safety.hold_q
            sample_hold('sampling_fix')
            report['cases']['hold_sampling']=dict(pass_test=True)
            for command in (dict(type='arm_home'), dict(type='arm_target',q=list(hold),unit='rad',
                            mode='linear',max_speed_rad_s=.1), dict(type='gripper_target',value=0.)):
                assert not send_command(command)['ok'],command
            import subprocess, sys
            cli=subprocess.run([sys.executable,str(out.parents[3]/'launch/control/send_arm_target.py'),'--home'],
                               capture_output=True,text=True,timeout=15)
            assert cli.returncode==1 and not json.loads(cli.stdout)['ok'],(cli.stdout,cli.stderr)
            readback=subprocess.run([sys.executable,str(out.parents[3]/'launch/control/send_runtime_command.py'),
                                     'safety-status'],capture_output=True,text=True,timeout=15)
            assert readback.returncode==0 and json.loads(readback.stdout)['safety']['state']!='NORMAL'
            report['cases']['runtime_q_gripper_and_cli_rejection']=dict(pass_test=True,
                send_arm_target_exit_code=cli.returncode, safety_status_exit_code=readback.returncode)
            start=demo.robot.data.root_pos_w[0].cpu().tolist()
            for i in range(240):
                if i%8==0:
                    assert send_command(dict(type='base_velocity',command=[-.08,0.,0.],duration_s=1.))['ok']
                step()
                if not demo.runtime_base_safety.latches and not demo.contact_safety.active_contacts:
                    break
            else:
                raise AssertionError('existing Base retreat did not clear dangerous contact')
            assert send_command(dict(type='base_stop'))['ok'];step(70)
            assert demo.contact_safety.state=='CONTACT_HOLD'
            arm.key_event('NUMPAD_5','KEY_PRESS');step();arm.key_event('NUMPAD_5','KEY_RELEASE')
            assert demo.contact_safety.state=='NORMAL'
            report['cases']['base_retreat_clear_and_explicit_recovery']=dict(pass_test=True,
                start_position=start,end_position=demo.robot.data.root_pos_w[0].cpu().tolist(),
                base_events=demo.runtime_base_safety.events[-12:])
        elif suite == 'mission01':
            from mobile_manipulator.tasks.legacy.ground_truth_grasp import run
            result=run(demo,app,out.parents[3],trials=1)
            report['cases']['mission01']=result
            assert result['pass_test'],result
        elif suite == 'mission02':
            from mobile_manipulator.tasks.legacy.ground_truth_grasp_rgbd import run
            result=run(demo,app,out.parents[3])
            report['cases']['mission02']=result
            assert result['pass_test'],result
        elif suite == 'mission03':
            from mobile_manipulator.tasks.legacy.occlusion_scene import run
            result=run(demo,app,out.parents[3],check=True)
            report['cases']['mission03']=result
            assert result['pass_test'],result
        report['pass_test']=True
    except Exception as exc:
        report['error']=repr(exc)
        raise
    finally:
        report['safety']=demo.contact_safety.snapshot()
        filename=(device+'_regression.json') if suite=='contacts' else (suite+'_regression.json')
        dump(out/filename,report)
        if hold_rows:
            positions=np.asarray([r['ee_pose'] for r in hold_rows])
            hold_filename=device+'_hold_stability.json' if suite=='contacts' else 'supplement_hold_sampling.json'
            dump(out/hold_filename,dict(samples=hold_rows,
                target_changed=False if report['cases'].get('fixed_hold_target') else 'UNVERIFIED',
                ee_position_peak_to_peak_m=np.ptp(positions,axis=0).tolist(),
                ee_z_first_to_last_m=float(positions[-1,2]-positions[0,2]),
                physical_drift_root_cause='UNVERIFIED'))
        print('SAFETY_1_RESULT '+str(out)+' '+filename+' '+str(report['pass_test']),flush=True)
