"""C3.10.1：无 Camera 的接触语义审计；复用正式资产、接触及安全实现。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / 'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0, str(ROOT))
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG, validate_device
from mobile_manipulator.project_paths import MERGED_FRAMES_PATH


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def resource_sample(phase):
    memory = {line.split(':')[0]: int(line.split()[1])*1024
              for line in Path('/proc/meminfo').read_text().splitlines()
              if line.split(':')[0] in ('MemTotal', 'MemAvailable', 'MemFree', 'Buffers', 'Cached',
                                       'SReclaimable', 'Shmem', 'SwapTotal', 'SwapFree')}
    gpu = []
    error = None
    try:
        query = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        if query.returncode == 0:
            for line in query.stdout.strip().splitlines():
                name, total, used, utilization, temperature = [v.strip() for v in line.split(',')]
                gpu.append(dict(name=name, total_mib=float(total), used_mib=float(used),
                                utilization_pct=float(utilization), temperature_c=float(temperature)))
        else:
            error = query.stderr.strip() or query.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        error = str(exc)
    return dict(utc=datetime.now(timezone.utc).isoformat(), phase=phase, ram_bytes=memory,
                gpu=gpu, gpu_query_error=error)


def supervised_run(args):
    """单次短期采样和 stall guard；不是常驻监控服务。"""
    key = 'cpu' if args.device == 'cpu' else 'cuda'
    heartbeat = args.run_dir / (key+'_heartbeat.json')
    samples = [resource_sample('before_start')]
    configuration = dict(device=args.device, headless=not args.gui, camera_enabled=False,
                         scene='tabletop40', profile=args.profile, repetitions=args.repetitions,
                         cases=args.cases, render_steps=args.gui, physics_dt_s=SIMULATION_CFG.physics_dt_s)
    command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--run-dir', str(args.run_dir),
               '--device', args.device, '--repetitions', str(args.repetitions), '--profile', args.profile]
    command.extend(['--cases', *args.cases])
    if args.control_smoke:
        command.append('--control-smoke')
    if args.gui:
        command.append('--gui')
    failure = None
    with (args.run_dir / (key+'_runtime.log')).open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        start = time.monotonic()
        beat = {}
        last_phase = None
        while process.poll() is None:
            time.sleep(2)
            if heartbeat.exists():
                try:
                    beat = json.loads(heartbeat.read_text())
                except json.JSONDecodeError:
                    pass  # A concurrent short heartbeat write; keep the previous timestamp.
            samples.append(resource_sample(beat.get('phase', 'app_startup')))
            dump(args.run_dir/(key+'_resource_samples.json'), dict(configuration=configuration, samples=samples))
            if samples[-1]['phase'] != last_phase:
                last_phase = samples[-1]['phase']
                print('CONTACT_RESOURCE_PHASE', key, last_phase, samples[-1]['gpu'], flush=True)
            # Startup gets a separate allowance; after stepping, stale state is not evidence.
            elapsed = time.monotonic()-start
            if (elapsed > 150 and not beat) or (beat and time.time()-beat['wall_time_s'] > 45):
                failure = dict(reason='simulation heartbeat stale / startup stalled', heartbeat=beat,
                               wall_elapsed_s=elapsed)
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                break
        returncode = process.wait()
    samples.append(resource_sample('after_exit'))
    messages = (args.run_dir/(key+'_runtime.log')).read_text(errors='replace')
    resource_errors = [line for line in messages.splitlines() if re.search(
        r'CUDA.*out of memory|CUDA error:|VK_ERROR_OUT_OF_DEVICE_MEMORY|failed to allocate.*memory|'
        r'GPU.*allocation.*fail|device lost|Killed process', line, re.IGNORECASE)]
    if resource_errors:
        failure = dict(reason='allocation / device failure in runtime log', messages=resource_errors)
    dump(args.run_dir / (key+'_resources.json'), dict(configuration=configuration, samples=samples,
         worker_exit_code=returncode, stability_guard_failure=failure))
    if failure:
        dump(args.run_dir / (key+'_resource_failure.json'), failure)
    print('CONTACT_SEMANTICS_WORKER_EXIT', key, returncode, flush=True)
    return returncode or int(failure is not None)


def worker(args):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=not args.gui, device=args.device, enable_cameras=False,
                      rendering_mode=SIMULATION_CFG.rendering_mode, multi_gpu=False).app
    import carb.settings
    import numpy as np
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api.objects import GroundPlane
    from isaaclab.assets import Articulation
    import isaaclab.sim as sim_utils
    from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG
    from mobile_manipulator.config import ARM_CONTROL_CFG
    from mobile_manipulator.config.camera_demo_cfg import REAL_INTRINSICS_OBSERVATION_JOINT5_DEG
    from mobile_manipulator.control import PlanarBaseController, apply_configured_arm_initial_state
    from mobile_manipulator.control.gripper_target import GripperTarget
    from mobile_manipulator.control.arm_target import ArmTargetState
    from mobile_manipulator.scene import configure_planar_support, audit_planar_support
    from mobile_manipulator.scene.legacy.tabletop_scene import TabletopScene
    from mobile_manipulator.scene.scene_cfg import get_scene_cfg
    from mobile_manipulator.scene.contact_observation import ContactObservation, enable_contact_reporting
    from mobile_manipulator.scene.runtime_base_safety import RuntimeBaseSafety
    from mobile_manipulator.scene.collision_geometry import pose_matrix, world_box
    from tests.support.beta1_metrics import WHEELS

    dt = SIMULATION_CFG.physics_dt_s
    key = 'cpu' if args.device == 'cpu' else 'cuda'
    report = dict(device_requested=args.device, headless=not args.gui, camera_enabled=False,
                  profile=args.profile, physics_baseline_changed=False, cases=[], complete=False,
                  numeric_motion_threshold='NOT FROZEN', old_total_threshold_m=.003,
                  crash=False, nan=False, max_step_wall_s=0., total_steps=0)
    sim = observer = None
    phase = 'scene_initialization'

    def arr(tensor):
        return tensor.detach().cpu().numpy().copy()

    def heartbeat():
        dump(args.run_dir/(key+'_heartbeat.json'), dict(phase=phase, wall_time_s=time.time(),
             total_steps=report['total_steps'], actual_device=report.get('actual_device')))

    try:
        heartbeat()
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args.device))
        if sim._app_control_on_stop_handle is not None:
            sim._app_control_on_stop_handle.unsubscribe()
            sim._app_control_on_stop_handle = None
        GroundPlane('/World/Ground', size=10., z_position=0.)
        robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
        scene = TabletopScene(sim.stage, get_scene_cfg('tabletop40'))
        prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
        root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        frames = {f['frame']: f for f in json.loads(MERGED_FRAMES_PATH.read_text())['frames']}
        cache = UsdGeom.XformCache()
        inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)))
        wheels = {}
        for prim in prims:
            if prim.IsA(UsdGeom.Cylinder) and prim.HasAPI(UsdPhysics.CollisionAPI):
                xyz = (np.asarray(cache.GetLocalToWorldTransform(prim)) @ inverse)[3, :3]
                name, = [name for name in WHEELS
                         if np.allclose(xyz, frames[name]['merged_transform']['translation'], atol=1e-5)]
                wheels[name] = str(prim.GetPath())
        configure_planar_support(sim.stage, wheels)
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
        enable_contact_reporting(sim.stage)
        sim.reset()
        robot.update(dt)
        view = robot.root_physx_view
        robot.set_joint_position_target(view.get_dof_position_targets().clone())
        robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
        applied = apply_configured_arm_initial_state(robot, ARM_CONTROL_CFG)
        home = arr(applied.position)[0]
        initial_q = robot.data.default_joint_pos.clone()
        other_ids = [i for i in range(robot.num_joints) if i not in applied.joint_ids]
        gripper = GripperTarget(robot)
        gripper.reset()
        command = ArmTargetState(home.tolist())
        observer = ContactObservation(sim.stage, wheels.values(), robot=robot)
        safety = RuntimeBaseSafety(sim.stage, observer, profile=args.profile)
        controller = PlanarBaseController(robot)
        report.update(actual_device=robot.device, contact_source='GPU_CONTACT_TENSOR' if observer.gpu_reports else 'CPU_CALLBACK',
                      support_audit=audit_planar_support(sim.stage, wheels), initial_q_rad=home.tolist())
        assert torch.device(robot.device).type == torch.device(args.device).type
        if torch.device(args.device).index is not None:
            assert torch.device(robot.device).index == torch.device(args.device).index

        def poses():
            return {name: pose_matrix(state[:3], state[3:7])
                    for name, state in zip(robot.body_names, arr(robot.data.body_state_w)[0])}

        def state():
            raw = arr(robot.data.root_state_w)[0]
            rpy = Rotation.from_quat(raw[[4, 5, 6, 3]]).as_euler('xyz')
            assert np.isfinite(raw).all() and np.isfinite(arr(robot.data.joint_pos)).all()
            assert np.max(np.abs(rpy[:2])) < np.deg2rad(10) and raw[2] < .15
            return raw, rpy

        initial_bodies = poses()
        teleop = None
        top_path = '/World/Scene/Table/Top/geometry/mesh'
        center, _, half = world_box(safety.by_path[top_path], initial_bodies)
        assert np.allclose(center, scene.cfg.table_center)
        assert np.allclose(half, np.array([scene.cfg.table_depth, scene.cfg.table_width,
                                         scene.cfg.tabletop_thickness])/2)
        assert all(np.isfinite(matrix).all() for matrix in initial_bodies.values())
        report['geometry_sanity'] = dict(finite_body_count=len(initial_bodies),
             table_top_center_m=center.tolist(), table_top_half_extents_m=half.tolist(),
             source='actual runtime body poses and existing collider bounds; not a rendered-image audit')

        def advance(requested):
            tick = time.monotonic()
            assert app.is_running() and sim.is_playing()
            root_state, rpy = state()
            nominal, _ = controller.compute(requested)
            safe, detail = safety.apply(arr(nominal)[0], rpy[2], poses(), arr(robot.data.root_com_pos_w)[0, :2])
            prior_constraints = [(point, normal) for rows in safety.latches.values() for point, normal in rows]
            controller.apply(safe)
            if teleop is not None:
                teleop.step(dt, True)
            robot.set_joint_position_target(torch.as_tensor(command.advance(), device=robot.device,
                dtype=applied.position.dtype)[None, :], joint_ids=applied.joint_ids)
            gripper.apply()
            robot.write_data_to_sim()
            sim.step(render=args.gui)
            robot.update(dt)
            scene.update(dt)
            bodies = poses()
            observer.update(dt, bodies)
            if teleop is not None:
                teleop.observe_contact(observer)
            raw, rpy_after = state()
            first = safety.observe(bodies, safe.tolist(), dict(position=raw[:3].tolist(), rpy=rpy_after.tolist()))
            pre_stop_velocity = arr(view.get_root_velocities())[0]
            if first:
                controller.apply([0., 0., 0.])  # 正式 GUI 的 FIRST CONTACT 停止顺序。
            post_stop_velocity = arr(view.get_root_velocities())[0]
            c, s = np.cos(rpy[2]), np.sin(rpy[2])
            rot = np.array([[c, -s], [s, c]])
            elapsed = time.monotonic()-tick
            report['max_step_wall_s'] = max(report['max_step_wall_s'], elapsed)
            report['total_steps'] += 1
            if report['total_steps'] % 50 == 0:
                heartbeat()
            return dict(position=raw[:3].tolist(), rpy=rpy_after.tolist(),
                        requested_body=list(requested), applied_body=safe.tolist(),
                        requested_world=np.r_[rot@np.asarray(requested)[:2], requested[2]].tolist(),
                        applied_world=np.r_[rot@safe[:2], safe[2]].tolist(),
                        velocity_before_first_stop=pre_stop_velocity.tolist(), velocity_after_first_stop=post_stop_velocity.tolist(),
                        immediate_stop=bool(first), safety=detail, prior_constraints=prior_constraints,
                        contacts=list(observer.active_details.values()), wall_step_s=elapsed)

        def reset():
            nonlocal phase
            phase = 'reset_and_settle'
            heartbeat()
            command.reset(home.tolist())
            default = robot.data.default_root_state.clone()
            default[:, 7:] = 0.
            robot.write_root_pose_to_sim(default[:, :7])
            robot.write_root_velocity_to_sim(default[:, 7:])
            robot.write_joint_state_to_sim(initial_q[:, other_ids], torch.zeros_like(initial_q[:, other_ids]), joint_ids=other_ids)
            robot.reset()
            apply_configured_arm_initial_state(robot, ARM_CONTROL_CFG)
            gripper.reset()
            scene.reset()
            observer.clear()
            safety.clear()
            if teleop is not None:
                teleop.sync(clear_error=True)
            for _ in range(300):
                advance([0., 0., 0.])
            support = [pair for pair, category in observer.active.items() if category == 'TASK_SUPPORT_GROUND']
            assert len(support) == 4, support
            assert not safety.latches

        if args.control_smoke:
            # Release smoke in the same minimal scene. No Camera, input window,
            # renderer changes or alternative control/backend implementation.
            from mobile_manipulator.project_paths import KINEMATICS_URDF
            from mobile_manipulator.teleop.arm_cartesian import ArmCartesianTeleop
            reset()
            teleop = ArmCartesianTeleop(robot, applied.joint_ids, command, KINEMATICS_URDF,
                                        on_gripper_target=gripper.set_target)
            checks = dict(scene_articulation='PASS', device=robot.device,
                          ik_device=str(teleop.ik.ee_pos_des.device), jogs=[])
            assert teleop.ik.ee_pos_des.device == robot.data.joint_pos.device
            p0 = state()[0][:3].copy()
            for _ in range(24): advance([.1, 0., 0.])
            advance([0., 0., 0.])
            assert state()[0][0]-p0[0] > .01
            checks['base'] = 'PASS'
            fixture = [-.326505918, .128034161, -1.684972844, -.011332458, 1.566980365, -.300401601]
            command.move(fixture, dt)
            for _ in range(2000):
                advance([0., 0., 0.])
                if command.state == 'HOLD': break
            for _ in range(180): advance([0., 0., 0.])
            assert np.max(np.abs(teleop.actual_q()-fixture)) < .08
            checks['arm_q'] = 'PASS'
            for mode in ('XYZ', 'RPY'):
                if mode != teleop.mode:
                    old = list(command.command)
                    teleop.key_event('S', 'KEY_PRESS'); teleop.key_event('S', 'KEY_RELEASE')
                    teleop.step(dt, True)
                    assert old == list(command.command)
                p, r, _ = teleop.chain.fk_jacobian(teleop.actual_q())
                teleop.key_event('NUMPAD_4', 'KEY_PRESS')
                for _ in range(24):
                    advance([0., 0., 0.]); assert teleop.latch is None
                teleop.key_event('NUMPAD_4', 'KEY_RELEASE')
                for _ in range(30): advance([0., 0., 0.])
                p1, r1, _ = teleop.chain.fk_jacobian(teleop.actual_q())
                delta = float(np.linalg.norm(p1-p) if mode == 'XYZ' else (r1*r.inv()).magnitude())
                assert delta > .002
                checks['jogs'].append(dict(mode=mode, actual_delta=delta))
            checks['xyz_rpy_dls'] = 'PASS'
            for key_name, value in (('NUMPAD_0', 0.), ('NUMPAD_DEL', 1.)):
                teleop.key_event(key_name, 'KEY_PRESS'); teleop.key_event(key_name, 'KEY_RELEASE')
                for _ in range(180): advance([0., 0., 0.])
                assert gripper.opening == value
                assert abs(float(robot.data.joint_pos[0, gripper.joint_ids[0]])-gripper.joint_target) < .025
            checks['gripper'] = 'PASS'
            preserved = (arr(robot.data.root_state_w), arr(scene.target.data.root_state_w), gripper.opening)
            teleop.key_event('NUMPAD_5', 'KEY_PRESS'); teleop.key_event('NUMPAD_5', 'KEY_RELEASE')
            teleop.step(dt, True)
            assert np.array_equal(preserved[0], arr(robot.data.root_state_w))
            assert np.array_equal(preserved[1], arr(scene.target.data.root_state_w)) and preserved[2] == gripper.opening
            assert not teleop.held and teleop.latch is None
            checks['recover'] = 'PASS'
            reset()
            assert np.linalg.norm(state()[0][:2]) < .02 and gripper.opening == 1.
            assert len([v for v in observer.active.values() if v == 'TASK_SUPPORT_GROUND']) == 4
            checks.update(reset='PASS', contact='PASS', finite='PASS')
            report['control_smoke'] = checks
            print('RELEASE_CONTROL_SMOKE_PASS', json.dumps(checks), flush=True)
            teleop = None  # Base-contact cases preserve the original audit loop.

        def drive(axis, target):
            for _ in range(4000):
                delta = target-state()[0][axis]
                if abs(delta) < .002:
                    break
                request = [0., 0., 0.]
                request[axis] = float(np.sign(delta)*min(.2, abs(delta)*5))
                advance(request)
                assert not safety.latches, 'Unexpected setup contact'
            else:
                raise AssertionError('Setup drive timed out')
            advance([0., 0., 0.])

        for repetition in range(args.repetitions):
            for label in args.cases:
                reset()
                if label.startswith('A_'):
                    q = home.copy()
                    q[4] = np.deg2rad(REAL_INTRINSICS_OBSERVATION_JOINT5_DEG)
                    command.move(q.tolist(), dt)
                    for _ in range(2000):
                        advance([0., 0., 0.])
                        if command.state == 'HOLD':
                            break
                    for _ in range(120):
                        advance([0., 0., 0.])
                    drive(1, .34)
                    approach, retreat, expected = [.1, 0., 0.], [-.1, 0., 0.], '/Leg_'
                else:
                    approach, retreat, expected = [.2, 0., 0.], [-.2, 0., 0.], '/Top/'
                    if label.startswith('B_'):
                        drive(0, .55)
                        approach = [.2, .05, 0.]
                if args.profile == 'task':
                    # task has no runtime slowdown: the diagnostic requests a
                    # low contact speed, as in the existing task regression.
                    if label.startswith('A_'):
                        drive(0, .50)
                    elif not label.startswith('B_'):
                        drive(0, .55)
                    approach = [v*.1 for v in approach]
                    retreat = [v*.1 for v in retreat]
                phase = label+f'_repeat_{repetition+1}_approach'
                heartbeat()
                print('CONTACT_CASE_BEGIN', phase, flush=True)
                for _ in range(5000):
                    first = advance(approach)
                    if first['immediate_stop']:
                        break
                else:
                    raise AssertionError('No actual first contact')
                pair, constraints = next(iter(safety.latches.items()))
                assert expected in str(pair), pair
                assert np.max(np.abs(np.asarray(first['velocity_after_first_stop'])[[0, 1, 5]])) < 1e-7
                point, outward = max(constraints, key=lambda item: np.linalg.norm(item[1][:2]))
                outward = np.asarray(outward, dtype=float)
                worsening = -outward[:2]/np.linalg.norm(outward[:2])
                tangent = np.array([-worsening[1], worsening[0]])
                robot_path = next(p for p in pair if p.startswith('/World/Robot/'))
                obstacle = next(p for p in pair if p != robot_path)
                direction = world_box(safety.by_path[robot_path], poses())[0]-world_box(safety.by_path[obstacle], poses())[0]
                row = dict(name=label, repetition=repetition+1, first_contact=first, pair=list(pair),
                           outward_normal_3d=outward.tolist(), worsening_normal_xy=worsening.tolist(), tangent_xy=tangent.tolist(),
                           geometry_robot_minus_obstacle_center=direction.tolist(),
                           geometry_normal_dot_center_direction=float(outward@direction), trace=[])
                report['cases'].append(row)
                measurement_request = [0., 0., 0.] if label.endswith('zero_hold') else approach
                row['measurement_requested_body'] = measurement_request
                origin = np.asarray(first['position'])[:2]
                previous = origin.copy()
                phase = label+f'_repeat_{repetition+1}_contact_measurement'
                heartbeat()
                for i in range(round(1/dt)):
                    sample = advance(measurement_request)
                    delta = np.asarray(sample['position'])[:2]-origin
                    increment = np.asarray(sample['position'])[:2]-previous
                    previous = np.asarray(sample['position'])[:2]
                    sample.update(time_after_first_contact_s=(i+1)*dt, total_displacement_m=float(np.linalg.norm(delta)),
                                  normal_signed_m=float(delta@worsening), tangent_signed_m=float(delta@tangent),
                                  increment_normal_m=float(increment@worsening), increment_tangent_m=float(increment@tangent))
                    for field in ('requested', 'applied'):
                        vector = np.asarray(sample[field+'_world'])
                        sample[field+'_normal_m_s'] = float(vector[:2]@worsening)
                        sample[field+'_tangent_m_s'] = float(vector[:2]@tangent)
                        sample[field+'_yaw_rad_s'] = float(vector[2])
                    sample['applied_worst_live_normal_m_s'] = max([0.] + [float(-np.asarray(n[:2])@np.asarray(sample['applied_world'][:2])/np.linalg.norm(n[:2]))
                        for _, n in sample['prior_constraints'] if np.linalg.norm(n[:2]) > 1e-6])
                    row['trace'].append(sample)
                trace = row['trace']
                separations = [c['separation_m'] for sample in [first]+trace for contact in sample['contacts'] for c in contact['contacts']]
                row['metrics'] = dict(max_total_m=max(s['total_displacement_m'] for s in trace),
                    max_normal_worsening_m=max(0., max(s['normal_signed_m'] for s in trace)),
                    max_normal_retreat_m=max(0., -min(s['normal_signed_m'] for s in trace)),
                    max_abs_tangent_m=max(abs(s['tangent_signed_m']) for s in trace),
                    cumulative_normal_worsening_m=sum(max(0., s['increment_normal_m']) for s in trace),
                    cumulative_normal_retreat_m=sum(max(0., -s['increment_normal_m']) for s in trace),
                    applied_worst_live_normal_m_s=max(s['applied_worst_live_normal_m_s'] for s in trace),
                    separation_first_m=min(c['separation_m'] for contact in first['contacts'] for c in contact['contacts']),
                    separation_min_m=min(separations),
                    separation_final_m=min([c['separation_m'] for contact in trace[-1]['contacts'] for c in contact['contacts']], default=None),
                    historical_total_threshold_exceeded=any(s['total_displacement_m'] > .003 for s in trace))
                assert row['metrics']['applied_worst_live_normal_m_s'] <= 1e-8, row['metrics']
                phase = label+f'_repeat_{repetition+1}_retreat'
                heartbeat()
                for i in range(2400):
                    advance(retreat)
                    if not safety.latches and not observer.active_details:
                        break
                else:
                    raise AssertionError('Retreat locked')
                end = state()[0][:3]
                row['retreat'] = dict(success=True, steps=i+1, position=end.tolist(),
                    normal_retreat_from_first_contact_m=float(-(end[:2]-origin)@worsening),
                    tangent_from_first_contact_m=float((end[:2]-origin)@tangent))
                advance([0., 0., 0.])
                dump(args.run_dir/(key+'_cases.json'), report)
                print('CONTACT_CASE_END', label, repetition+1, json.dumps(row['metrics']), flush=True)
        report['complete'] = True
    except Exception as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
        if sim is not None:
            try:
                report['nan'] = not (np.isfinite(arr(robot.data.root_state_w)).all() and np.isfinite(arr(robot.data.joint_pos)).all())
            except Exception:
                report['nan'] = None
        traceback.print_exc()
        raise
    finally:
        dump(args.run_dir/(key+'_cases.json'), report)
        phase = 'closing'
        heartbeat()
        if observer is not None:
            observer.close()
        if sim is not None:
            sim.clear_all_callbacks()
            sim.clear_instance()
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=validate_device, default='cpu')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--profile', choices=('manual_safe', 'task'), default='manual_safe')
    parser.add_argument('--gui', action='store_true', help='Optional no-Camera viewport; default headless')
    parser.add_argument('--control-smoke', action='store_true',
                        help='Also verify Base, arm q/XYZ/RPY DLS, Gripper and reset without Camera')
    parser.add_argument('--cases', nargs='+', choices=('historical_table_edge', 'A_normal_leg',
                        'B_diagonal_table_edge', 'H_zero_hold', 'A_zero_hold'),
                        default=['historical_table_edge', 'A_normal_leg', 'B_diagonal_table_edge'])
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
        return 0
    return supervised_run(args)


if __name__ == '__main__':
    sys.exit(main())
