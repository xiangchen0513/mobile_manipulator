"""复用正式 GUI 的一次有界落桌/低速侧推/撤离/双物体 Reset 检查，无相机。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import runpy
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir', type=Path)
opts, remaining = parser.parse_known_args()
out = opts.run_dir or ROOT/'generated/evidence/dynamic_occluder'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True, exist_ok=True)
sys.argv = [str(ROOT/'launch/mobile_manipulator_gui.py'), '--scene', 'experiment1_table50',
            '--arm-cartesian-speed', '.005', *remaining]
ns = runpy.run_path(sys.argv[0], run_name='dynamic_occluder_check')
app = ns['app']
demo = None
report = dict(pass_test=False, stages={}, limits=dict(wall_s=240., push_speed_m_s=.005,
    push_stroke_m=.050, loaded_contact_s=2., reaction_N=8., arm_error_deg_after_settle=2.),
    limitations=['One selected physics device; no camera or full Mission regression',
                 'Material density assumption, not real object calibration'])
trace = []
phase = 'initialization'
started = time.monotonic()
try:
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema, PhysicsSchemaTools
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from mobile_manipulator.tasks import ground_truth_grasp as grasp
    from mobile_manipulator.scene.collision_geometry import world_box

    demo = ns['Demo']()
    assert demo.wrist_camera is None
    assert demo.gripper.cfg.driver_joint_name == 'xarm_parallel_left_joint'
    cfg = demo.scene.cfg
    blue = demo.scene.occluder
    red = demo.scene.target
    dt = demo.sim.cfg.dt
    report.update(device=demo.robot.device, scene=ns['args'].scene,
                  contact_backend='GPU_CONTACT_TENSOR' if demo.collision_observer.gpu_reports else 'CPU_CALLBACK',
                  robot_joint_names=list(demo.robot.joint_names), robot_body_names=list(demo.robot.body_names))
    assert demo.robot.num_joints == 8 and demo.robot.num_bodies == 9
    robot_view = demo.robot.root_physx_view
    gains = {name: getattr(robot_view, name)().clone() for name in
             ('get_dof_stiffnesses', 'get_dof_dampings', 'get_dof_max_forces', 'get_dof_limits')}
    report['robot_parameters_before'] = {k: v.cpu().tolist() for k, v in gains.items()}

    def state(obj):
        return obj.data.root_state_w[0].detach().cpu().numpy().copy()

    def readback(obj):
        view = obj.root_physx_view
        pose = view.get_transforms()[0].cpu().numpy()
        return np.r_[pose[:3], pose[[6, 3, 4, 5]], view.get_velocities()[0].cpu().numpy()]

    bodies_before = list(demo.robot.body_names)
    prim = demo.sim.stage.GetPrimAtPath(cfg.occluder.path)
    assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
    api = UsdPhysics.RigidBodyAPI(prim)
    assert api.GetRigidBodyEnabledAttr().Get() and not api.GetKinematicEnabledAttr().Get()
    assert not PhysxSchema.PhysxRigidBodyAPI(prim).GetDisableGravityAttr().Get()
    assert prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
    colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == 1 and UsdPhysics.CollisionAPI(colliders[0]).GetCollisionEnabledAttr().Get()
    material = UsdShade.MaterialBindingAPI(colliders[0]).ComputeBoundMaterial(materialPurpose='physics')[0]
    mat = UsdPhysics.MaterialAPI(material.GetPrim())
    material_values = [mat.GetStaticFrictionAttr().Get(), mat.GetDynamicFrictionAttr().Get(),
                       mat.GetRestitutionAttr().Get()]
    assert np.allclose(material_values, [.5, .5, 0.])
    mass = float(blue.root_physx_view.get_masses()[0])
    inertia = blue.root_physx_view.get_inertias()[0].cpu().numpy().reshape(3, 3)
    x, y, z = cfg.occluder.size
    expected_inertia = mass/12*np.array([y*y+z*z, x*x+z*z, x*x+y*y])
    assert abs(mass - cfg.occluder.mass) < 1e-6
    np.testing.assert_allclose(inertia, np.diag(expected_inertia), rtol=1e-4, atol=1e-9)
    assert abs(float(red.root_physx_view.get_masses()[0]) - .1) < 1e-6
    gpu = demo.collision_observer.gpu_reports
    if gpu is not None:
        for path in (cfg.target_path, cfg.occluder.path):
            assert path in gpu.view.sensor_paths
            assert all(path in filters for filters in gpu.view.filter_paths)
    report['stages']['asset'] = dict(mass_kg=mass, inertia_kg_m2=inertia.tolist(),
        friction_static_dynamic_restitution=material_values,
        blue_initial=state(blue).tolist(), red_initial=state(red).tolist(),
        blue_report_enabled=True, dynamic_objects_in_gpu_sensor_filters=gpu is not None)
    shape = next(s for s in demo.runtime_base_safety.shapes if s['path'] == str(colliders[0].GetPath()))
    reaction = [0.]
    contact_evidence = []

    def contacts(headers, data):
        for h in headers:
            pair = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1)]
            if not (any(p.startswith(cfg.occluder.path+'/') for p in pair)
                    and any(p.startswith('/World/Robot/') for p in pair) and h.num_contact_data):
                continue
            decision = demo.contact_policy.evaluate(pair)
            assert decision.reason == 'robot_object' and not decision.shared_stop and not decision.base_filter
            force = sum(np.linalg.norm([p.impulse.x, p.impulse.y, p.impulse.z])/dt
                        for p in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data])
            reaction[0] += float(force)
            if len(contact_evidence) < 300:
                contact_evidence.append(dict(step=demo.steps, phase=phase, pair=pair, force_N=float(force),
                    source=getattr(h, 'source', 'CPU_CALLBACK'), decision=decision.snapshot()))

    subscription = demo.collision_observer.subscribe(contacts)
    original_step = demo.step

    def audited_step():
        if time.monotonic() - started > report['limits']['wall_s']:
            raise TimeoutError('Dynamic occluder bounded wall deadline')
        assert app.is_running() and demo.sim.is_playing()
        reaction[0] = 0.
        result = original_step()  # 保留 GUI 全部稳定性断言、物理和安全执行顺序。
        assert result is not None
        actual = demo.robot.data.joint_pos[0, demo.ids].cpu().numpy()
        error_deg = float(np.rad2deg(np.max(np.abs(actual - demo.arm_command.command))))
        poses = demo.collision_body_poses()
        center = world_box(shape, poses)[0]
        np.testing.assert_allclose(center, state(blue)[:3], atol=1e-6)
        trace.append(dict(step=demo.steps, phase=phase, blue=state(blue).tolist(), red=state(red).tolist(),
                          reaction_N=reaction[0], arm_error_deg=error_deg, blue_obb_center=center.tolist()))
        # 原 GUI 始终检查 5°；额外 2° 运动保护不用于尚未完成的正常初始落地。
        if not demo.settle_steps:
            assert error_deg < 2., f'Conservative diagnostic arm tracking bound: {error_deg}'
        assert reaction[0] < 8., f'Conservative diagnostic reaction bound: {reaction[0]}'
        assert demo.contact_safety.state == 'NORMAL', demo.contact_safety.snapshot()
        return result

    demo.step = audited_step

    def advance(n):
        for _ in range(n):
            demo.step()

    def settled(label):
        rows = trace[-120:]
        details = {}
        for name, size in (('blue', cfg.occluder.size), ('red', cfg.target_size)):
            states = np.array([r[name] for r in rows])
            rotation = Rotation.from_quat(states[-1, [4, 5, 6, 3]])
            bottom = states[-1, 2] - np.abs(rotation.as_matrix()[2]) @ (np.array(size)/2)
            spread = float(np.ptp(states[:, :3], axis=0).max())
            speed = float(np.linalg.norm(states[-1, 7:10]))
            tilt = float(np.rad2deg(np.arccos(np.clip(rotation.as_matrix()[2, 2], -1., 1.))))
            assert abs(bottom - cfg.table_height) < .002, (name, bottom)
            assert spread < .001 and speed < .01 and tilt < 1., (name, spread, speed, tilt)
            details[name] = dict(state=states[-1].tolist(), bottom_z_m=float(bottom),
                                  last_second_range_m=spread, speed_m_s=speed, tilt_deg=tilt)
        report['stages'][label] = details

    phase = 'initial_settle'
    advance(360)
    settled(phase)
    assert min(r['blue'][2] for r in trace[:60]) < cfg.occluder.spawn_position[2] - .0005
    assert min(r['blue'][9] for r in trace[:60]) < -.005, 'No blue gravity response observed'
    orientation = grasp._body_state(demo, 'xarm_xarm_gripper_base_link')[3:7].copy()
    phase = 'guarded_base_staging'
    report['stages'][phase] = grasp.stage_base_at_table(demo, app)
    phase = 'gripper_close_free_space'
    demo.gripper.set_target(0., source='dynamic_occluder_setup')
    advance(240)

    def move_tool(position, label):
        global phase
        phase = label
        chain = demo.arm_teleop.chain
        base = grasp._body_state(demo, 'xarm_link_base')
        root_rotation = Rotation.from_quat(base[[4, 5, 6, 3]])
        offset, mount_rotation = chain.fixed_transform('base_footprint', 'xarm_link_base')
        base_position = base[:3] + root_rotation.apply(offset)
        base_rotation = root_rotation * mount_rotation
        goal_p = base_rotation.inv().apply(np.array(position)-base_position)
        goal_r = base_rotation.inv() * Rotation.from_quat(orientation[[1, 2, 3, 0]])
        seed = demo.arm_teleop.actual_q()
        limits = np.array(demo.runtime_server.limits)
        candidates = []
        for delta in (0., -.35, .35):
            trial = seed.copy()
            trial[0] = np.clip(trial[0]+delta, limits[0, 0]+.02, limits[0, 1]-.02)
            q, metrics = grasp._solve_ik(chain, goal_p, goal_r, trial, limits, torch,
                DifferentialIKController, DifferentialIKControllerCfg, device=demo.robot.device)
            if metrics['converged']:
                candidates.append((float(np.linalg.norm(q-seed)), q, metrics))
        assert candidates, ('Side-push setup IK unavailable', label, position)
        _, q, metrics = min(candidates, key=lambda c: c[0])
        report['stages'][label] = dict(goal_tool_world=position, ik=metrics,
            execution=grasp._execute_arm_target(demo, app, q, .25))

    # 从蓝块 +Y 一侧接近，保持原物体布局；先抬高再下降，避免从桌边低位横扫。
    move_tool([.95, .16, cfg.table_height+.25], 'above_side')
    move_tool([.95, .14, cfg.table_height+.18], 'side_setup')
    bounds = [grasp._finger_mesh_world_bounds(demo, name)
              for name in ('xarm_left_finger', 'xarm_right_finger')]
    gap = min(b['min'][1] for b in bounds) - (state(blue)[1] + cfg.occluder.size[1]/2)
    assert .002 < gap < .04, ('Unexpected side gap; do not push', gap)
    assert min(b['min'][2] for b in bounds) > cfg.table_height+.005
    report['stages']['side_setup']['measured_finger_gap_m'] = float(gap)
    initial_blue = state(blue).copy()
    phase = 'low_speed_side_push'
    demo.arm_teleop.key_event('NUMPAD_6', 'KEY_PRESS')
    first_loaded = None
    push_steps = 0
    try:
        for push_steps in range(round(.050/.005/dt)):
            demo.step()
            assert demo.arm_teleop.latch is None, demo.arm_teleop.latch
            if reaction[0] > .05 and first_loaded is None:
                first_loaded = push_steps
            displacement = float(initial_blue[1]-state(blue)[1])
            if displacement >= .004:
                break
            if first_loaded is not None and (push_steps-first_loaded)*dt >= 2.:
                break
    finally:
        demo.arm_teleop.key_event('NUMPAD_6', 'KEY_RELEASE')
    pushed = state(blue).copy()
    report['stages']['push'] = dict(before=initial_blue.tolist(), after=pushed.tolist(),
        displacement_minus_y_m=float(initial_blue[1]-pushed[1]), steps=push_steps+1,
        first_loaded_step=first_loaded, real_contacts=contact_evidence.copy())
    assert contact_evidence and initial_blue[1]-pushed[1] > .002, 'No measured physical blue displacement'
    phase = 'withdraw'
    demo.arm_teleop.key_event('NUMPAD_4', 'KEY_PRESS')
    try:
        advance(round(.015/.005/dt))
    finally:
        demo.arm_teleop.key_event('NUMPAD_4', 'KEY_RELEASE')
    phase = 'free_settle_after_push'
    advance(240)
    settled(phase)
    assert initial_blue[1]-state(blue)[1] > .002, 'Blue returned to original position'
    assert all(r['reaction_N'] < .01 for r in trace[-120:]), 'Robot contact not withdrawn'
    assert not demo.runtime_base_safety.latches
    report['stages'][phase]['not_restored_to_initial'] = True

    phase = 'whole_scene_reset'
    demo.reset()
    reset = {}
    for name, obj in (('red', red), ('blue', blue)):
        expected = obj.data.default_root_state[0].cpu().numpy().copy()
        expected[7:] = 0.
        actual = readback(obj)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.)
        np.testing.assert_allclose(state(obj), actual, atol=1e-6, rtol=0.)
        reset[name] = dict(physx_state=actual.tolist(), buffer_matches=True)
    report['stages'][phase] = reset
    phase = 'reset_settle'
    advance(360)
    settled(phase)
    assert list(demo.robot.body_names) == bodies_before
    for name, before in gains.items():
        assert torch.equal(getattr(robot_view, name)(), before), name
    report['robot_parameters_unchanged'] = True
    report['pass_test'] = True
except Exception as exc:
    report.update(failed_phase=phase, error=repr(exc), traceback=traceback.format_exc())
    traceback.print_exc()
    raise
finally:
    report['wall_s_after_app_startup'] = time.monotonic()-started
    report['total_steps'] = len(trace)
    if trace:
        report['peak_reaction_N'] = max(r['reaction_N'] for r in trace)
        report['max_arm_error_deg'] = max(r['arm_error_deg'] for r in trace)
    (out/'physics_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (out/'trace.json').write_text(json.dumps(trace, ensure_ascii=False)+'\n')
    print('DYNAMIC_OCCLUDER_RESULT', report['pass_test'], out, flush=True)
    if demo is not None:
        demo.arm_teleop.held.clear()
        demo.keyboard.clear()
        if 'subscription' in locals():
            demo.collision_observer.unsubscribe(subscription)
        demo.close()
    sim = ns['sim_utils'].SimulationContext.instance()
    if sim is not None:
        sim.clear_all_callbacks()
        ns['sim_utils'].SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
