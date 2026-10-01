"""C0 GUI scene/physics/control check; no camera sensor or task logic.

Run with the same env_isaaclab interpreter as the GUI. Uses the real Demo path.
"""
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / 'mobile_manipulator/project_paths.py').is_file())


def run_check(demo, app, root):
    import asyncio
    from dataclasses import asdict
    from datetime import datetime
    import json
    import subprocess
    import carb.input
    import numpy as np
    import omni.physx
    from itertools import product
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom, UsdPhysics, PhysicsSchemaTools
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

    cfg = demo.scene.cfg
    target = demo.scene.target
    out = root / 'generated/c0_scene' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report = dict(pass_test=False, scene='tabletop40', config=asdict(cfg))
    samples = []
    pairs = set()
    contacts = set()

    def contact(headers, data):
        for h in headers:
            if h.num_contact_data:
                paths = tuple(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0, h.collider1))
                contacts.add(paths)
                if any(p.startswith(cfg.table_path) for p in paths):
                    pairs.add(paths)

    subscription = demo.collision_observer.subscribe(contact)

    def bbox(path):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        b = cache.ComputeWorldBound(demo.sim.stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array([b.GetMin(), b.GetMax()])

    def world_bounds(local_bounds, pose):
        corners = np.array(list(product(*zip(local_bounds[0], local_bounds[1]))))
        points = Rotation.from_quat(pose[[4,5,6,3]]).apply(corners) + pose[:3]
        return np.array([points.min(axis=0), points.max(axis=0)])

    # Fabric updates PhysX/rendering, not authored USD transforms. Use USD only
    # for body-local geometry and actual runtime poses for dynamic world bounds.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    local_robot = {}
    for p in Usd.PrimRange(demo.sim.stage.GetPrimAtPath('/World/Robot')):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            b = cache.ComputeUntransformedBound(p).ComputeAlignedRange()
            local_robot[p.GetName()] = np.array([b.GetMin(), b.GetMax()])
    assert set(demo.robot.body_names) == set(local_robot)

    def robot_bbox():
        poses = demo.robot.data.body_state_w[0].cpu().numpy()
        bounds = np.array([world_bounds(local_robot[name], poses[i,:7])
                           for i,name in enumerate(demo.robot.body_names)])
        return np.array([bounds[:,0].min(axis=0), bounds[:,1].max(axis=0)])

    def advance(n):
        for _ in range(n):
            assert app.is_running() and demo.sim.is_playing()
            demo.step()
            state = target.data.root_state_w[0].cpu().numpy().copy()
            assert np.isfinite(state).all(), 'Non-finite target state'
            assert np.isfinite(demo.robot.data.joint_pos.cpu().numpy()).all()
            assert np.linalg.norm(state[7:10]) < 1., 'Abnormal target linear speed'
            samples.append(np.r_[demo.steps / 120., state])

    def cli(script, *args):
        p = subprocess.run([sys.executable, str(root / 'launch/control' / script), *map(str,args)],
                           capture_output=True, text=True, timeout=10)
        assert p.returncode == 0, (p.stdout, p.stderr)
        assert json.loads(p.stdout)['ok']

    provider = carb.input.acquire_input_provider()
    E, K = carb.input.KeyboardEventType, carb.input.KeyboardInput

    def emit(key, kind):
        provider.buffer_keyboard_key_event(demo.keyboard.keyboard, kind, getattr(K, key), 0)
        demo.sim.render()

    def settled(label):
        last = np.array(samples[-120:])
        pos = last[:,1:4]
        fd = np.diff(pos, axis=0) * 120
        pose = target.data.root_state_w[0,:7].cpu().numpy()
        half = np.array(cfg.target_size) / 2
        bottom = world_bounds(np.array([-half, half]), pose)[0,2]
        row = dict(position=pos[-1].tolist(), position_range=np.ptp(pos, axis=0).tolist(),
                   max_fd_speed=float(np.max(np.linalg.norm(fd, axis=1))), bottom_z=float(bottom))
        assert np.max(np.ptp(pos, axis=0)) < .001, row
        assert row['max_fd_speed'] < .01, row
        assert abs(bottom - cfg.table_height) < .002, row
        assert abs(pos[-1,0] - cfg.target_position[0]) < .002
        assert abs(pos[-1,1] - cfg.target_position[1]) < .002
        report[label] = row

    try:
        for path in (cfg.table_path, cfg.table_path + '/Top', cfg.target_path):
            assert demo.sim.stage.GetPrimAtPath(path).IsValid(), path
        target_prim = demo.sim.stage.GetPrimAtPath(cfg.target_path)
        assert target_prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdPhysics.RigidBodyAPI(target_prim).GetKinematicEnabledAttr().Get()
        for p in Usd.PrimRange(demo.sim.stage.GetPrimAtPath(cfg.table_path)):
            assert not p.HasAPI(UsdPhysics.RigidBodyAPI), 'Table must remain static'
        collision_prims = [str(p.GetPath()) for p in Usd.PrimRange(demo.sim.stage.GetPrimAtPath(cfg.table_path))
                           if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        assert len(collision_prims) == 5, collision_prims
        assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(target_prim))
        assert np.allclose(target.data.root_pos_w[0].cpu().numpy(), cfg.target_position, atol=1e-6)
        report['initial_target_position'] = target.data.root_pos_w[0].cpu().numpy().tolist()
        top_before = bbox(cfg.table_path + '/Top')
        assert abs(top_before[1,2] - .4) < 1e-6
        advance(1)
        initial_rb, tb = robot_bbox(), bbox(cfg.table_path)
        assert tb[0,0] - initial_rb[1,0] > 0, ('Initial home overlaps table AABB', initial_rb, tb)
        advance(599)
        rb = robot_bbox()
        gap = tb[0,0] - rb[1,0]
        assert gap > 0, ('Robot/table AABB not separated', rb, tb)
        report['initial_geometry'] = dict(robot_bbox=rb.tolist(), table_bbox=tb.tolist(),
            x_gap=float(gap), first_step_robot_bbox=initial_rb.tolist(),
            first_step_x_gap=float(tb[0,0]-initial_rb[1,0]),
            table_top_z=float(top_before[1,2]), collision_prims=collision_prims,
            note='USD body-local geometry transformed by runtime PhysX body poses; conservative AABB separation')
        settled('initial_settled')
        viewport = get_active_viewport()
        capture = capture_viewport_to_file(viewport, str(out / 'tabletop40.png'))
        task = asyncio.ensure_future(capture.wait_for_result(completion_frames=5))
        for _ in range(60):
            demo.sim.render()
            if task.done(): break
        assert task.done() and task.result()
        q = demo.arm_home[0].cpu().numpy().copy()
        q[0] += np.deg2rad(3)
        cli('send_arm_target.py', '--rad', *q)
        cli('send_gripper_target.py', .5)
        before = np.array(demo.snapshot()['position'])
        emit('I', E.KEY_PRESS)
        assert demo.keyboard.command()[0] > 0
        advance(30)
        emit('I', E.KEY_RELEASE)
        advance(450)
        assert demo.snapshot()['position'][0] - before[0] > .035
        assert np.max(np.abs(demo.robot.data.joint_pos[0,demo.ids].cpu().numpy()-q)) < .03
        assert abs(float(demo.robot.data.joint_pos[0,demo.gripper.joint_ids[0]]) - demo.gripper.joint_target) < .02
        report['base_arm_gripper_coexistence'] = True
        for g in (0., 1.):
            cli('send_gripper_target.py', g)
            advance(360)
            assert abs(float(demo.robot.data.joint_pos[0,demo.gripper.joint_ids[0]]) - demo.gripper.joint_target) < .02
        report['gripper_close_open'] = True
        # Displace the dynamic object ONLY to verify scene reset restores its state.
        # No grasp, trajectory or task success implementation.
        state = target.data.default_root_state.clone()
        state[:,1] += .1
        target.write_root_state_to_sim(state)
        for source in ('keyboard', 'socket'):
            n = demo.reset_count
            if source == 'keyboard':
                emit('R', E.KEY_PRESS); emit('R', E.KEY_RELEASE)
            else:
                cli('send_runtime_command.py', 'reset')
            advance(600)
            assert demo.reset_count == n + 1
            assert demo.gripper.opening == 1.
            assert np.linalg.norm(demo.snapshot()['position'][:2]) < .02
            assert np.allclose(bbox(cfg.table_path + '/Top'), top_before, atol=1e-6)
            settled(source + '_reset_target')
        assert not any(any(p.startswith('/World/Robot') for p in pair) for pair in pairs), pairs
        assert any(any(p.startswith(cfg.target_path) for p in pair) for pair in pairs), 'No target/table contact evidence'
        report['contact_pairs'] = sorted(contacts)
        report['pass_test'] = True
    finally:
        demo.collision_observer.unsubscribe(subscription)
        subscription = None
        np.savez_compressed(out / 'trajectory.npz', target=np.array(samples))
        (out / 'analysis.json').write_text(json.dumps(report, indent=2))
        print('C0_SCENE_RESULT', str(out), json.dumps(report), flush=True)


if __name__ == '__main__':
    import runpy
    sys.path.insert(0, str(ROOT))
    sys.argv = [str(ROOT / 'launch/mobile_manipulator_gui.py'), '--scene', 'tabletop40', '--scene-check', *sys.argv[1:]]
    runpy.run_path(sys.argv[0], run_name='__main__')
