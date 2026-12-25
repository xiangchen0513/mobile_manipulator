"""有界平行夹爪验收；motion-contact 与 grasp 分别使用一个实例，禁止并发。"""
from datetime import datetime
from pathlib import Path
import argparse
import json
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mobile_manipulator.config.gripper_cfg import resolve_gripper_type
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--phase', choices=('visual', 'motion-contact', 'grasp'), default='motion-contact')
opts, remaining = parser.parse_known_args()
if resolve_gripper_type() != 'parallel':
    parser.error("Set selection.type: parallel in mobile_manipulator/config/values/gripper.yaml before this check")
if opts.phase == 'grasp':
    parser.error(
        "The legacy M0 tabletop40 single-cube '--phase grasp' check has been retired in infra02. "
        "Use '--phase visual' or '--phase motion-contact' with formal scenes ('open_table_50' / 'empty')."
    )
out = ROOT/'generated/evidence/parallel_gripper'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
sys.argv = [str(ROOT/'launch/mobile_manipulator_gui.py'),
            '--scene', 'open_table_50', '--base-safety-mode', 'task', *remaining]
ns = runpy.run_path(sys.argv[0], run_name='parallel_gripper_check')
app = ns['app']
demo = None
report = dict(pass_test=False, phase=opts.phase, stages={}, limitations=[
    'Functional surrogate, not calibrated G2 mechanics',
    'One selected device and bounded contact; no high-speed impact test'])
trace = []
started = time.monotonic()
try:
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import PhysicsSchemaTools
    from mobile_manipulator.config.gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG as CFG
    from mobile_manipulator.scene.contact_policy import EntityRole
    from mobile_manipulator.tasks.legacy import ground_truth_grasp as grasp
    from mobile_manipulator.tasks.safety import task_step

    demo = ns['Demo']()
    assert demo.gripper.cfg == CFG
    report['device'] = demo.sim.device
    report['scene'] = ns['args'].scene
    names = [CFG.driver_joint_name, *CFG.follower_joint_names]
    ids, resolved = demo.robot.find_joints(names, preserve_order=True)
    assert resolved == names and demo.robot.num_joints == 8
    view = demo.robot.root_physx_view
    report['runtime'] = dict(joint_names=demo.robot.joint_names, body_names=demo.robot.body_names)
    for key, getter in [('stiffness','get_dof_stiffnesses'), ('damping','get_dof_dampings'),
                        ('max_force','get_dof_max_forces'), ('velocity_limit','get_dof_max_velocities'),
                        ('limits','get_dof_limits')]:
        report['runtime'][key] = getattr(view, getter)()[0, ids].cpu().tolist()
    assert np.allclose(report['runtime']['stiffness'], [CFG.stiffness,0])
    assert np.allclose(report['runtime']['damping'], [CFG.damping,0])
    assert np.allclose(report['runtime']['max_force'], [CFG.max_force,0])
    probe_path = '/World/ParallelContactProbe'
    probe_force = [0.]
    probe_bodies = set()

    def probe_contacts(headers, data):
        probe_force[0] = 0.
        for h in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0,h.collider1)]
            if not any(p.startswith(probe_path) for p in paths): continue
            for point in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                impulse = point.impulse
                force = float(np.linalg.norm([impulse.x,impulse.y,impulse.z])) / ns['DT']
                probe_force[0] += force
                if force > .01:
                    probe_bodies.update(p.split('/')[3] for p in paths if p.startswith('/World/Robot/'))

    listener = demo.collision_observer.subscribe(probe_contacts)

    def measure(label):
        q = demo.robot.data.joint_pos[0, ids].cpu().numpy().copy()
        states = [grasp._body_state(demo,n) for n in ('xarm_link6','xarm_left_finger','xarm_right_finger')]
        rotations = [Rotation.from_quat(s[[4,5,6,3]]) for s in states]
        tilt = [float(np.rad2deg((rotations[0].inv()*r).magnitude())) for r in rotations[1:]]
        angle = float(np.rad2deg((rotations[1].inv()*rotations[2]).magnitude()))
        gap = float(rotations[0].inv().apply(states[1][:3]-states[2][:3])[1]-CFG.finger_size[1])
        row = dict(stage=label, time_s=demo.steps*ns['DT'], q_m=q.tolist(),
                   target_m=demo.gripper.joint_target, applied_target_m=demo.gripper._applied_target,
                   gap_m=gap, symmetry_error_m=float(abs(q[0]-q[1])),
                   finger_base_tilt_deg=tilt, parallel_angle_deg=angle,
                   tool_pose=states[0][:7].tolist(), probe_force_N=probe_force[0])
        assert np.isfinite(q).all() and np.isfinite(gap)
        assert angle < .1 and max(tilt) < .1, row
        assert float(q.min()) >= -1e-5 and float(q.max()) <= CFG.q_max+1e-5, row
        assert abs(q[0]-q[1]) < .0001, row
        if probe_force[0] > 40:
            raise RuntimeError('Contact check exceeded bounded 40 N reaction limit')
        trace.append(row)
        return row

    def step(label, count=1):
        for _ in range(count):
            if time.monotonic()-started > 150:
                raise TimeoutError('Bounded check exceeded 150 seconds after App startup')
            assert app.is_running() and demo.sim.is_playing()
            task_step(demo)
            measure(label)

    def summary(rows):
        return dict(max_parallel_angle_deg=max(r['parallel_angle_deg'] for r in rows),
                    max_finger_base_tilt_deg=max(max(r['finger_base_tilt_deg']) for r in rows),
                    max_symmetry_error_m=max(r['symmetry_error_m'] for r in rows),
                    max_target_error_m=max(abs(r['q_m'][0]-r['target_m']) for r in rows),
                    max_applied_target_error_m=max(abs(r['q_m'][0]-r['applied_target_m']) for r in rows),
                    final_gap_m=rows[-1]['gap_m'], final_q_m=rows[-1]['q_m'])

    def capture_visual(label):
        # 只改变诊断用 viewport，不更改 wrist camera、机器人或物体状态。
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        base = grasp._body_state(demo, 'xarm_link6')
        rotation = Rotation.from_quat(base[[4,5,6,3]])
        demo.sim.set_camera_view(base[:3]+rotation.apply([.22,.22,.24]),
                                 base[:3]+rotation.apply([0,0,.1]))
        for _ in range(8): demo.sim.render()
        capture = capture_viewport_to_file(get_active_viewport(), str(out/('visual_'+label+'.png')))
        for _ in range(8): demo.sim.render()

    step('settle', 240)
    if opts.phase == 'visual':
        report['stages']['visual'] = {}
        for label, g in [('open',1.), ('mid',.5), ('closed',0.), ('reset',1.)]:
            if label == 'reset':
                demo.reset()
            else:
                demo.gripper.set_target(g, source='parallel_visual_check')
            step(label,240)
            assert max(abs(r['q_m'][0]-r['target_m']) for r in trace[-60:]) < .001
            links = []
            for joint_id, op, anchor, source, closed_tip, axis in demo.gripper_visuals.links:
                actual = float(demo.robot.data.joint_pos[0, joint_id])
                matrix = op.Get()
                assert np.allclose(matrix.Transform(source), closed_tip+axis*actual, atol=1e-8)
                links.append(dict(path=str(op.GetAttr().GetPrim().GetPath()), q_actual_m=actual,
                                  base_anchor=list(anchor), tip=list(matrix.Transform(source))))
            assert len(links) == 2
            assert np.allclose(trace[-1]['q_m'], [g*CFG.q_max]*2, atol=.001)
            capture_visual(label)
            report['stages']['visual'][label] = dict(pass_test=True, **summary(trace[-60:]), links=links)

    if opts.phase == 'motion-contact':
        rows = {}
        for label,g in [('open',1.),('mid',.5),('closed',0.),('hold',0.),('reopen',1.)]:
            first=len(trace)
            demo.gripper.set_target(g, source='parallel_free_check')
            step(label,240)
            steady=trace[-60:]
            assert max(abs(r['q_m'][0]-r['target_m']) for r in steady)<.001
            assert np.ptp(np.array([r['q_m'] for r in steady]),axis=0).max()<.0001
            rows[label]=dict(pass_test=True, **summary(trace[first:]), steady=summary(steady))
            if label == 'mid':
                capture_visual(label)
        report['stages']['free']=rows
        # 验证新模型 reset 两个坐标，以及公共 GUI keyboard/runtime 路径的所有权。
        demo.reset();step('reset',240)
        assert np.allclose(trace[-1]['q_m'],[CFG.q_max]*2,atol=.001)
        report['stages']['reset']=dict(pass_test=True, **summary(trace[-60:]))

    if opts.phase == 'motion-contact':
        demo.gripper.set_target(.5, source='parallel_probe_setup');step('probe_settle',240)
        before=measure('probe_before')
        left=grasp._body_state(demo,'xarm_left_finger')
        rot=Rotation.from_quat(left[[4,5,6,3]])
        # 独立固定 Object 测试块；距左指内侧 2 mm，不改红蓝物体或桌子。
        # 不改变 Fixture/Unknown 规则；该测试块从创建时即声明为 Object。
        position=left[:3]+rot.apply([0,-CFG.finger_size[1]/2-.002-.002,0])
        box=ns['sim_utils'].CuboidCfg(size=(.032,.004,.04),
            collision_props=ns['sim_utils'].CollisionPropertiesCfg(),
            physics_material=ns['sim_utils'].RigidBodyMaterialCfg(),
            visual_material=ns['sim_utils'].PreviewSurfaceCfg(diffuse_color=(.7,.7,.2)))
        box.func(probe_path,box,translation=position.tolist(),orientation=left[3:7].tolist())
        demo.contact_policy.roles.entities[probe_path]=EntityRole.OBJECT
        step('probe_insert_clear',2)
        demo.collision_observer.rebind_physics(demo.sim.stage,demo.robot)
        first=len(trace)
        # 总目标行程仅 4 mm，2 mm/s；没有额外外力、手指状态写入或 arm 运动。
        for q in np.linspace(.0215,.0175,241)[1:]:
            demo.gripper.set_target(float(q/CFG.q_max),source='parallel_probe_close')
            step('probe_close')
        step('probe_hold',60)
        contact_rows=trace[first:]
        assert max(r['probe_force_N'] for r in contact_rows)>.1, 'No measured loaded contact'
        assert probe_bodies == {'xarm_left_finger'}, probe_bodies
        loaded=trace[-1]
        for q in np.linspace(.0175,.0255,481)[1:]:
            demo.gripper.set_target(float(q/CFG.q_max),source='parallel_probe_release')
            step('probe_release')
        step('probe_recovered',120)
        assert max(r['probe_force_N'] for r in trace[-60:]) < .01
        assert max(abs(r['q_m'][0]-r['target_m']) for r in trace[-60:]) < .001
        # 测试块保持原位直到整个实例结束，不在运行中移除 PhysX shape。
        assert not any(any(probe_path in p for p in row['pair']) for row in
                       demo.collision_observer.snapshot()['active_pairs'])
        report['stages']['contact']=dict(pass_test=True, **summary(contact_rows),
            peak_reaction_N=max(r['probe_force_N'] for r in contact_rows), loaded=loaded,
            tool_displacement_m=float(np.linalg.norm(np.array(loaded['tool_pose'][:3])-before['tool_pose'][:3])),
            tool_rotation_deg=float(np.rad2deg((Rotation.from_quat(np.array(before['tool_pose'])[[4,5,6,3]]).inv()*
                Rotation.from_quat(np.array(loaded['tool_pose'])[[4,5,6,3]])).magnitude())),
            recovery=summary(trace[-60:]), probe_position_world=position.tolist(),
            speed_m_s=.002, commanded_contact_stroke_m=.004, actual_contact_bodies=sorted(probe_bodies))

    if opts.phase == 'grasp':
        # 在共享任务的每次 physics step 后采样，完整覆盖 close/lift/hold。
        original_step=demo.step
        def traced_step():
            if time.monotonic()-started > 150:
                raise TimeoutError('Bounded grasp exceeded 150 seconds after App startup')
            result=original_step()
            measure('grasp')
            return result
        demo.step=traced_step
        first=len(trace)
        result=grasp.run(demo,app,ROOT,trials=1,stable_contact_close=True)
        demo.step=original_step
        report['stages']['grasp']=dict(result=result,metrics=summary(trace[first:]))
        assert result['pass_test'], result['trials'][0].get('failure_reason')
        before_z=float(demo.scene.target.data.root_pos_w[0,2])
        demo.gripper.set_target(1.,source='parallel_gravity_release')
        step('gravity_release',300)
        target=grasp._object_state(demo.scene.target)
        rotation=Rotation.from_quat(target[[4,5,6,3]])
        half_z=float(np.abs(rotation.as_matrix()[2]) @ (np.array(demo.scene.cfg.target_size)/2))
        bottom=float(target[2]-half_z)
        assert before_z-target[2]>.05 and abs(bottom-demo.scene.cfg.table_height)<.003
        assert float(np.linalg.norm(target[7:10]))<.01
        assert trace[-1]['gap_m']>.085
        report['stages']['release']=dict(pass_test=True, released_by='g=1 and gravity only',
            initial_center_z=before_z, final_state=target.tolist(), bottom_z=bottom,
            final_gap_m=trace[-1]['gap_m'])
    report['pass_test']=True
except Exception as exc:
    import traceback
    report['error']=repr(exc)
    traceback.print_exc()
finally:
    report['wall_s_after_app']=time.monotonic()-started
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'trace.json').write_text(json.dumps(trace,ensure_ascii=False)+'\n')
    print('PARALLEL_GRIPPER_RESULT',report['pass_test'],out,flush=True)
    if demo is not None: demo.close()
    sim=ns['sim_utils'].SimulationContext.instance()
    if sim is not None:
        sim.clear_all_callbacks();ns['sim_utils'].SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
if not report['pass_test']:
    raise SystemExit(1)
