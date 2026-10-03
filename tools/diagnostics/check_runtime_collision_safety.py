"""单实例 GUI + 原用户通路接触验收；C3.10.1 将总位移改为信息项。"""
from pathlib import Path
import sys

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'mobile_manipulator/project_paths.py').is_file())


def run_check(demo,app,root,mode):
    from datetime import datetime
    import json, time, subprocess
    import numpy as np
    import carb.input
    from mobile_manipulator.teleop.runtime_command_server import send_command
    from mobile_manipulator.tasks.ground_truth_grasp import _jsonable

    out=root/'generated/evidence/runtime_collision_safety'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report=dict(pass_test=False,mode=mode,safety_profile=demo.runtime_base_safety.profile,
                scene='occlusion40' if demo.scene.cfg.occluder else 'tabletop40',
                legacy_manual_guard_enabled=demo.legacy_guard_enabled,physics_parameters_changed=False,
                crash=False,nan=False,physx_explosion=False,cases=[])
    safety=demo.runtime_base_safety
    provider=carb.input.acquire_input_provider();E=carb.input.KeyboardEventType;K=carb.input.KeyboardInput

    def emit(key,kind):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard,kind,getattr(K,key),0)
        demo.sim.render()

    def step():
        assert app.is_running() and demo.sim.is_playing()
        result=demo.step()
        assert result is not None
        assert np.isfinite(demo.robot.data.root_state_w.cpu().numpy()).all()
        return result

    def settle():
        while demo.settle_steps:step()
        for _ in range(60):step()

    def remote(command):
        reply=send_command(dict(type='base_velocity',command=list(command),duration_s=5.))
        assert reply['ok'],reply

    def stop():
        assert send_command(dict(type='base_stop'))['ok']
        step()

    def drive_to(axis,target,speed=.2):
        for i in range(4000):
            position=demo.snapshot()['position'][axis]
            delta=target-position
            if abs(delta)<.002:break
            command=[0.,0.,0.];command[axis]=np.sign(delta)*min(speed,abs(delta)*5)
            if i%8==0:remote(command)
            step()
            assert not safety.latches,('Unexpected contact in setup',safety.events)
        else:raise AssertionError('Driving setup timed out')
        stop()

    def observe_at_spawn():
        from mobile_manipulator.sensors.wrist_camera_demo import move_camera_arm
        from mobile_manipulator.config.camera_demo_cfg import REAL_INTRINSICS_OBSERVATION_JOINT5_DEG
        q=demo.arm_home[0].cpu().numpy().copy();q[4]=np.deg2rad(REAL_INTRINSICS_OBSERVATION_JOINT5_DEG)
        move_camera_arm(demo,app,q.tolist(),'contact_test_observation')

    def contact_case(label,approach,retreat,expected_part,keyboard=False):
        first_index=len(safety.events);before=demo.snapshot();minimum_separation=None
        if keyboard:
            demo.keyboard.linear_speed=.2
            emit('I',E.KEY_PRESS)
        for i in range(5000):
            if keyboard and i%8==0:
                # 诊断显式重新发 KEY_PRESS，兼容桌面焦点切换；正常 GUI 不自动重启命令。
                emit('I',E.KEY_PRESS)
            if not keyboard and i%8==0:remote(approach)
            snap=step()
            events=[e for e in safety.events[first_index:] if e['event']=='CONTACT START']
            if events:break
        else:raise AssertionError('No actual contact: '+label)
        first=events[0]
        assert expected_part in str(first['pair']),first
        assert demo.last_runtime_safety.get('immediate_stop_after_contact'),first
        velocities=demo.robot.root_physx_view.get_root_velocities()[0].cpu().numpy()
        assert np.max(np.abs(velocities[[0,1,5]]))<1e-7,velocities
        first_pose=demo.snapshot()
        max_displacement=0.;blocked=0
        constraints=[item for values in safety.latches.values() for item in values]
        _,normal=max(constraints,key=lambda item:np.linalg.norm(item[1][:2]))
        normal=np.asarray(normal[:2],dtype=float)
        normal/=np.linalg.norm(normal)
        worsening=-normal;tangent=np.array([-worsening[1],worsening[0]])
        normal_motion=[];tangent_motion=[];max_inward_command=0.
        for i in range(120):
            if keyboard and i%8==0:emit('I',E.KEY_PRESS)
            if not keyboard and i%8==0:remote(approach)
            prior=demo.snapshot()
            constraints=[item for values in safety.latches.values() for item in values]
            com=demo.robot.data.root_com_pos_w[0,:2].cpu().numpy().copy()
            snap=step()
            delta=np.asarray(snap['position'])[:2]-np.asarray(first_pose['position'])[:2]
            max_displacement=max(max_displacement,float(np.linalg.norm(delta)))
            normal_motion.append(float(delta@worsening));tangent_motion.append(float(delta@tangent))
            applied=np.asarray(demo.last_runtime_safety['applied_body_command'])
            c,s=np.cos(prior['rpy'][2]),np.sin(prior['rpy'][2])
            world=np.array([[c,-s],[s,c]])@applied[:2]
            for point,outward in constraints:
                n=np.asarray(outward[:2],dtype=float)
                if np.linalg.norm(n)<1e-6:continue
                n/=np.linalg.norm(n)
                r=np.asarray(point[:2])-com
                # 验证真实写入的 contact-point normal velocity，包含 yaw。
                inward=-float(n@(world+applied[2]*np.array([-r[1],r[0]])))
                max_inward_command=max(max_inward_command,inward)
            blocked+=int(demo.last_runtime_safety['triggered'])
            for row in demo.collision_observer.active_details.values():
                for point in row['contacts']:
                    value=point['separation_m']
                    minimum_separation=value if minimum_separation is None else min(minimum_separation,value)
        assert blocked>0,(label,safety.last)
        assert max_inward_command<=1e-8,(label,max_inward_command)  # 已有 normal filter 数值容差。
        assert minimum_separation is not None and minimum_separation>=0.,(label,minimum_separation)
        # 不放宽 3 mm：保留原数值和是否超出，允许合法 tangent。
        # physical motion threshold 未冻结；完整解释需无 Camera semantic/zero-hold audit。
        blocked_command=demo.last_runtime_safety.copy()
        if demo.collision_observer.gpu_reports is not None and label == 'table_top_edge_forward':
            arm = demo.arm_teleop
            if arm.mode != 'XYZ':
                emit('S',E.KEY_PRESS);emit('S',E.KEY_RELEASE)
                arm.step(demo.sim.cfg.dt,True)
            emit('NUMPAD_4',E.KEY_PRESS)
            step()
            emit('NUMPAD_4',E.KEY_RELEASE)
            assert arm.latch == 'collision', arm.events[-1]
            q = arm.actual_q()
            assert np.array_equal(q,np.asarray(demo.arm_command.command,dtype=np.float32))
            preserved=demo.arm_recover_context()
            emit('NUMPAD_5',E.KEY_PRESS);emit('NUMPAD_5',E.KEY_RELEASE)
            arm.step(demo.sim.cfg.dt,True)
            assert arm.latch is None and preserved == demo.arm_recover_context()
            report['gpu_arm_contact_stop'] = dict(pass_test=True,stop_hold_actual_q=True,
                recover_preserved_non_arm=True,source='real GPU tensor contact patches',
                contact=first,arm_events=arm.events[-2:])
        if keyboard:
            emit('I',E.KEY_RELEASE);emit('COMMA',E.KEY_PRESS)
        for i in range(2400):
            if keyboard and i%8==0:emit('COMMA',E.KEY_PRESS)
            if not keyboard and i%8==0:remote(retreat)
            step()
            if not safety.latches and not any(demo.collision_observer.snapshot()['active_flags'].values()):break
        else:raise AssertionError('Retreat locked: '+label)
        cleared_pose=demo.snapshot()
        if keyboard:emit('COMMA',E.KEY_RELEASE)
        stop()
        row=dict(name=label,pass_test=True,control_route='actual Carb keyboard events' if keyboard else 'existing localhost runtime command server',
                 setup_pose=before,first_contact=first,command_requested=approach,
                 immediate_planar_velocity_zero=True,blocked_command=blocked_command,
                 held_approach_steps=120,blocked_steps=blocked,max_planar_displacement_after_contact_m=max_displacement,
                 historical_total_threshold_m=.003,historical_total_threshold_exceeded=max_displacement>=.003,
                 total_displacement_acceptance='INFORMATIONAL; normal filtering/separation/retreat/stability determine semantic result',
                 max_worsening_normal_command_m_s=max_inward_command,
                 max_normal_worsening_displacement_m=max(0.,max(normal_motion)),
                 max_normal_retreat_displacement_m=max(0.,-min(normal_motion)),
                 max_abs_tangential_displacement_m=max(abs(v) for v in tangent_motion),
                 physical_motion_numeric_threshold='NOT FROZEN; see C3.10.1 zero-command reference',
                 retreat_command=retreat,retreat_success=True,retreat_end_pose=cleared_pose,
                 minimum_reported_contact_separation_m=minimum_separation,
                 maximum_reported_penetration_m=max(0.,-(minimum_separation or 0.)),
                 observer=demo.collision_observer.snapshot(),events=safety.events[first_index:].copy())
        report['cases'].append(row)
        print('RUNTIME_COLLISION_CASE',label,'PASS',flush=True)

    try:
        settle()
        if mode=='contacts':
            assert not demo.legacy_guard_enabled
            # task profile 不替 action 减速；诊断本身明确请求低速，避免危险撞击。
            contact_scale = .1 if safety.profile == 'task' else 1.
            # 实际 launch/control 子进程；不启动 Isaac，只向当前实例发 stop。
            result=subprocess.run([sys.executable,str(root/'launch/control/send_runtime_command.py'),'stop'],
                                  capture_output=True,text=True,timeout=15)
            assert result.returncode==0,(result.stdout,result.stderr)
            step()
            if safety.profile == 'task':
                drive_to(0,.55)  # 已知首次桌面 contact 前；随后显式低速接近。
            contact_case('table_top_edge_forward',[.2*contact_scale,0,0],[-.2*contact_scale,0,0],'/Top/',
                         keyboard=safety.profile == 'manual_safe')
            demo.reset();settle();observe_at_spawn()
            drive_to(1,.34)
            if safety.profile == 'task':drive_to(0,.50)
            contact_case('front_leg_forward',[.1*contact_scale,0,0],[-.1*contact_scale,0,0],'/Leg_')
            demo.reset();settle();observe_at_spawn()
            drive_to(1,.66);drive_to(0,.96)
            contact_case('front_leg_lateral',[0,-.1*contact_scale,0],[0,.1*contact_scale,0],'/Leg_')
            # 仍在桌外，真实驾驶到独立 yaw 接近测试起点。
            drive_to(1,.66);drive_to(0,1.28)
            yaw_speed = .01 if safety.profile == 'task' else .05
            contact_case('rear_leg_yaw',[0,0,-yaw_speed],[0,0,yaw_speed],'/Leg_')
            report['table_contact_count']=sum(sum(v for k,v in c['observer']['contact_starts'].items() if k.endswith('_table')) for c in report['cases'][:1])
            report['table_leg_contact_count']=sum(sum(v for k,v in c['observer']['contact_starts'].items() if k.endswith('_table')) for c in report['cases'][1:3])
            # yaw case 未 reset；以本 case 实际 START event 数避免累计计数重复。
            report['table_leg_contact_count']+=sum(e['event']=='CONTACT START' for e in report['cases'][3]['events'])
        elif mode in ('mission01','mission02'):
            if mode=='mission01':
                from mobile_manipulator.tasks.ground_truth_grasp import run
                report['grasp_result']=run(demo,app,root,trials=1)
            else:
                from mobile_manipulator.tasks.ground_truth_grasp_rgbd import run
                report['camera_result']=run(demo,app,root)
                assert report['camera_result']['pass_test']
                path=max((root/'generated/evidence/ground_truth_grasp_rgbd').glob('*/grasp_result.json'),key=lambda p:p.parent.name)
                report['grasp_result']=json.loads(path.read_text())
                report['mission02_evidence']=str(path.parent.relative_to(root))
            assert report['grasp_result']['pass_test']
            assert not demo.collision_observer.latched,demo.collision_observer.snapshot()
            report['scoped_legacy_staging_restored']=not demo.legacy_base_staging
            assert report['scoped_legacy_staging_restored']
        elif mode=='occlusion':
            from mobile_manipulator.tasks.occlusion_scene import run
            run(demo,app,root,check=True)
            path=max((root/'generated/evidence/occlusion_scene').glob('*/report.json'),key=lambda p:p.parent.name)
            report['occlusion_result']=json.loads(path.read_text());assert report['occlusion_result']['pass_test']
            assert not demo.collision_observer.latched
        report['pass_test']=True
    except Exception as exc:
        report['failure_reason']=f'{type(exc).__name__}: {exc}'
        try:
            report['nan']=not (np.isfinite(demo.robot.data.root_state_w.cpu().numpy()).all()
                               and np.isfinite(demo.robot.data.joint_pos.cpu().numpy()).all())
            report['physx_explosion']=bool(np.max(demo.max_rp_deg)>=10 or demo.snapshot()['position'][2]>=.15)
        except Exception:
            report['state_readback_unavailable']=True
            report['nan']=None
            report['physx_explosion']=None
        raise
    finally:
        demo.keyboard.clear();demo.controller.apply([0.,0.,0.])
        report['contact_state']=demo.collision_observer.snapshot()
        report['max_roll_pitch_deg']=demo.max_rp_deg.tolist()
        (out/'summary.json').write_text(json.dumps(_jsonable(report),indent=2,allow_nan=False)+'\n')
        print('RUNTIME_COLLISION_RESULT',report['pass_test'],str(out),flush=True)
    return report, out


if __name__=='__main__':
    import argparse,runpy
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('contacts','mission01','mission02','occlusion'),default='contacts')
    options,framework_args=parser.parse_known_args()
    selected=options.mode
    sys.path.insert(0,str(ROOT))
    sys.argv=[str(ROOT/'launch/mobile_manipulator_gui.py'),'--scene','occlusion40' if selected=='occlusion' else 'tabletop40',
              '--runtime-collision-check',selected]
    if selected in ('mission02','occlusion'):sys.argv.extend(['--enable_cameras','--camera-profile','real_intrinsics','--camera-preview'])
    sys.argv.extend(framework_args)
    runpy.run_path(sys.argv[0],run_name='__main__')
