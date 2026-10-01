"""C3.7 单实例基础设施验收：safety profiles 或 wide scene/workspace；不训练。"""
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p/'mobile_manipulator/project_paths.py').is_file())


def _audit(demo):
    import numpy as np
    from mobile_manipulator.scene.collision_geometry import collect_collision_geometry, pose_matrix
    states = demo.robot.data.body_state_w[0].cpu().numpy()
    joints = demo.robot.data.joint_pos[0].cpu().numpy()
    return dict(colliders=collect_collision_geometry(demo.sim.stage),
        home=dict(body_poses={name:pose_matrix(s[:3],s[3:7]).tolist()
                             for name,s in zip(demo.robot.body_names,states)},
                  joint_positions=dict(zip(demo.robot.joint_names,map(float,joints)))),
        limits_rad=np.asarray(demo.runtime_server.limits).tolist(),
        legacy_guard_body_bounds={name:[lo.tolist(),hi.tolist()]
                                  for name,(lo,hi) in demo.body_local_bounds.items()})


def run_check(demo, app, root, mode, *, manual_contact_evidence=None):
    from datetime import datetime
    from dataclasses import asdict
    import csv
    import json
    from collections import Counter
    import numpy as np
    from scipy.spatial.transform import Rotation
    from mobile_manipulator.scene.collision_geometry import clearance
    from mobile_manipulator.teleop.runtime_command_server import send_command
    from mobile_manipulator.tasks.ground_truth_grasp import _jsonable

    kind = 'safety_profiles' if mode == 'profiles' else 'wide_table_workspace'
    out = root/'generated/evidence'/kind/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report = dict(pass_test=False,mode=mode,configuration=asdict(demo.scene.cfg),
                  physics_parameters_changed=False,crash=False,nan=False,physx_explosion=False)
    safety = demo.runtime_base_safety
    original_profile = safety.profile
    original_legacy = demo.legacy_guard_enabled

    def step(n=1):
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            assert demo.step() is not None

    def settle():
        while demo.settle_steps:step()
        step(120)

    def remote(command):
        assert send_command(dict(type='base_velocity',command=list(command),duration_s=5.))['ok']

    def stop():
        assert send_command(dict(type='base_stop'))['ok']
        step(2)

    try:
        settle()
        audit = _audit(demo)
        (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
        if mode == 'profiles':
            report['pre_contact_samples'] = []
            # 通过实际 base 通路接近；不写入 root pose，不进入接触。
            for label, desired in (('far',None),('middle',.06),('near',.03)):
                if desired is not None:
                    safety.profile = 'manual_safe'
                    for i in range(5000):
                        gap = clearance(safety.shapes,demo.collision_body_poses(),
                                        obstacles=('Table','Occluder'))['clearance_lower_bound_m']
                        if gap <= desired:break
                        if i % 8 == 0:remote([.06,0.,0.])
                        step()
                        assert not safety.latches,'Unexpected contact during speed-test setup'
                    else:raise AssertionError('Speed-test setup timed out')
                    stop()
                # 同一个 actual pose/clearance，分别计算两个 profile；再各执行一个真实 step。
                bodies = demo.collision_body_poses()
                yaw = demo.snapshot()['rpy'][2]
                com = demo.robot.data.root_com_pos_w[0,:2].cpu().numpy()
                request = [.06,.01,.01]
                paired = {}
                for profile in ('manual_safe','task'):
                    safety.profile = profile
                    _, info = safety.apply(request,yaw,bodies,com)
                    paired[profile] = info.copy()
                gap = paired['task']['clearance_lower_bound_m']
                assert np.allclose(paired['task']['applied_body_command'],request,atol=1e-8)
                assert not paired['task']['near_geometry_speed_limited']
                assert paired['manual_safe']['near_geometry_speed_limited'] == (gap < .04)
                executed = {}
                for profile in ('manual_safe','task'):
                    safety.profile = profile
                    remote(request);step()
                    executed[profile] = demo.last_runtime_safety.copy()
                    executed[profile]['written_body_command'] = demo.last_base_command.copy()
                    assert not safety.latches
                    if profile == 'task':
                        assert np.allclose(demo.last_base_command,request,atol=1e-7)
                    stop()
                report['pre_contact_samples'].append(dict(label=label,
                    same_pose_clearance_m=gap,requested=request,paired=paired,executed=executed))
            from tools.diagnostics.check_runtime_collision_safety import run_check as contact_check
            report['contact_profiles'] = {}
            for profile in ('manual_safe','task'):
                if profile == 'manual_safe' and manual_contact_evidence is not None:
                    evidence = manual_contact_evidence.resolve()
                    result = json.loads(evidence.read_text())
                    evidence = evidence.parent
                    assert result['safety_profile'] == profile and result['mode'] == 'contacts'
                    assert result['scene'] == 'tabletop40' and len(result['cases']) == 4
                    report['manual_contact_evidence_reused'] = True
                else:
                    safety.profile = profile
                    demo.reset();settle()
                    result, evidence = contact_check(demo,app,root,'contacts')
                assert result['pass_test']
                for case in result['cases']:
                    signal = 'robot_table_slab' if '/Top/' in str(case['first_contact']['pair']) else 'robot_table_leg'
                    assert case['observer'][signal]
                    assert case['observer']['unsafe_collision_any']
                    assert not case['observer']['active_flags']['unsafe_collision_any']
                    assert case['retreat_success']
                report['contact_profiles'][profile] = dict(pass_test=True,
                    evidence=str(evidence.relative_to(root)),cases=result['cases'])
            # 旧 guard 的实际运行仍可用；不接触桌子。
            safety.profile = 'legacy';demo.legacy_guard_enabled = True
            demo.reset();settle()
            for i in range(1800):
                if i % 8 == 0:remote([.08,0.,0.])
                step()
                if demo.last_safety['triggered']:break
            else:raise AssertionError('Legacy guard did not stop staging')
            report['legacy'] = dict(pass_test=True,base_pose=demo.snapshot(),guard=demo.last_safety.copy(),
                                   contact_state=demo.collision_observer.snapshot())
            assert not demo.collision_observer.latched
            stop()
        else:
            cfg = demo.scene.cfg
            assert (cfg.table_depth,cfg.table_width,cfg.table_height,cfg.tabletop_thickness)==(.60,1.60,.40,.04)
            tables = [s for s in audit['colliders'] if s['enabled'] and '/World/Scene/Table/' in s['path']]
            assert len(tables) == 5
            top = next(s for s in tables if '/Top/' in s['path'])
            assert np.allclose(top['local_min'],[.9,-.8,.36],atol=1e-6)
            assert np.allclose(top['local_max'],[1.5,.8,.4],atol=1e-6)
            legs = [s for s in tables if '/Leg_' in s['path']]
            centers = [(np.asarray(s['local_min'])+s['local_max'])/2 for s in legs]
            assert all(abs(abs(c[1])-.74)<1e-6 for c in centers)
            report['table_geometry'] = dict(top=top,leg_centers_m=[c.tolist() for c in centers],
                central_task_region_y_m=[cfg.task_region_y_min,cfg.task_region_y_max])
            report['resets'] = []
            for i in range(3):
                if i:
                    demo.reset()
                    assert not demo.collision_state['unsafe_collision_any']
                    assert not demo.collision_state['robot_table_slab']
                    assert not demo.collision_state['robot_table_leg']
                    assert not demo.collision_state['robot_occluder']
                    assert np.allclose(demo.scene.target.data.root_pos_w[0].cpu().numpy(),cfg.target_position,atol=1e-6)
                    assert np.max(np.abs(demo.scene.target.data.root_state_w[0,7:].cpu().numpy()))<1e-6
                    settle()
                positions = []
                for _ in range(120):
                    step();positions.append(demo.scene.target.data.root_pos_w[0].cpu().numpy().copy())
                positions = np.asarray(positions)
                assert np.max(np.ptp(positions,axis=0))<.001
                assert np.allclose(positions[-1],[1.,0.,.425],atol=.002)
                assert demo.collision_observer.counts['TASK_TARGET_TABLE']>0
                assert not demo.collision_observer.latched
                report['resets'].append(dict(pass_test=True,target_position_m=positions[-1].tolist(),
                    target_position_range_m=np.ptp(positions,axis=0).tolist()))
            assert demo.wrist_camera is not None
            from mobile_manipulator.tasks.occlusion_scene import _observe
            from mobile_manipulator.sensors.wrist_camera_demo import capture_camera_frame
            _observe(demo,app)
            capture,*_ = capture_camera_frame(demo,app,out,'wide_observation')
            assert capture['target_projection']['margin_gate_pass']
            report['camera'] = capture
            # 相同网格、新旧实际 runtime collider；旧 audit 来自本轮 profiles 运行。
            candidates = list((root/'generated/evidence/safety_profiles').glob('*/summary.json'))
            baseline_path = max(candidates,key=lambda p:p.parent.name)
            baseline = json.loads(baseline_path.read_text())
            assert baseline['pass_test']
            old_audit = json.loads((baseline_path.parent/'audit.json').read_text())
            from tools.analysis.table_edge_workspace import run_analysis
            report['workspace'] = {}
            for name, sample_audit in (('original',old_audit),('wide',audit)):
                sub = out/name;sub.mkdir()
                result = run_analysis(sample_audit,root,sub,target_position=cfg.target_position,table_parts=True)
                rows = list(csv.DictReader((sub/'workspace_samples.csv').open()))
                central = [r for r in rows if cfg.task_region_y_min<=float(r['y_m'])<=cfg.task_region_y_max]
                result['central_sample_count'] = len(central)
                result['central_counts'] = dict(Counter(r['label'] for r in central))
                result['central_base_leg_potential_overlap_count'] = sum(r['base_leg_potential_overlap']=='True' for r in central)
                result['central_min_base_leg_clearance_lower_bound_m'] = min(float(r['base_leg_clearance_lower_bound_m']) for r in central)
                result['safe_y_range_by_yaw'] = {
                    str(yaw): [min(float(r['y_m']) for r in rows if float(r['yaw_deg'])==yaw and r['label']=='SAFE'),
                               max(float(r['y_m']) for r in rows if float(r['yaw_deg'])==yaw and r['label']=='SAFE')]
                    for yaw in result['yaw_slices_deg']}
                report['workspace'][name] = result
                (sub/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            report['baseline_evidence'] = str(baseline_path.relative_to(root))
        report['pass_test'] = True
    except Exception as exc:
        report['failure_reason'] = f'{type(exc).__name__}: {exc}'
        report['nan'] = not (np.isfinite(demo.robot.data.root_state_w.cpu().numpy()).all()
                             and np.isfinite(demo.robot.data.joint_pos.cpu().numpy()).all())
        report['physx_explosion'] = bool(np.max(demo.max_rp_deg)>=10 or demo.snapshot()['position'][2]>=.15)
        raise
    finally:
        demo.keyboard.clear();demo.clear_external_base_command();demo.controller.apply([0.,0.,0.])
        safety.profile = original_profile;demo.legacy_guard_enabled = original_legacy
        report['collision_state'] = demo.collision_observer.snapshot()
        report['max_roll_pitch_deg'] = demo.max_rp_deg.tolist()
        (out/'summary.json').write_text(json.dumps(_jsonable(report),indent=2,allow_nan=False)+'\n')
        print('TRAINING_SCENE_RESULT',report['pass_test'],str(out),flush=True)


if __name__ == '__main__':
    import argparse
    import runpy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('profiles','workspace'),default='profiles')
    parser.add_argument('--reuse-manual-contact-evidence',type=Path,default=None)
    options, framework_args = parser.parse_known_args()
    selected = options.mode
    sys.path.insert(0,str(ROOT))
    sys.argv = [str(ROOT/'launch/mobile_manipulator_gui.py'),'--scene',
                'tabletop40' if selected=='profiles' else 'tabletop40_wide','--training-scene-check',selected]
    if selected=='workspace':
        sys.argv.extend(['--camera-profile','real_intrinsics','--camera-preview'])
    if options.reuse_manual_contact_evidence is not None:
        sys.argv.extend(['--reuse-manual-contact-evidence',str(options.reuse_manual_contact_evidence)])
    sys.argv.extend(framework_args)
    runpy.run_path(sys.argv[0],run_name='__main__')
