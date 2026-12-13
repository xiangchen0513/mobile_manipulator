"""确定性视点执行编排，所有物理步进委托 SimulationRuntime。"""
import json
import math
import time
import numpy as np
from dataclasses import asdict
from .config import CONFIG
from .path_check import FixedScenePathCheck, PathRejected
from .evaluation import object_states, displacement, evaluate_geometry
from mobile_manipulator.perception.rgbd import perceive, VoxelAccumulator, describe_points


def run(runtime, app, out, report, cfg=CONFIG):
    from .visualization import save_view, save_summary
    deadline = time.monotonic()+450.  # parent additionally bounds startup+experiment+exit <=600 s
    report.update(scene=cfg.scene, config=asdict(cfg), views=[], motions=[], physics_changes=False)
    initial_objects = initial_base = ticket = None

    def step():
        if time.monotonic() > deadline:
            raise TimeoutError('450 s task budget exhausted')
        if not app.is_running() or runtime.step() is None:
            raise RuntimeError('application/timeline stopped')
        if ticket is not None:
            runtime.check_operation_safety(ticket)
            # Robot-Object is allowed by Foundation, but forbidden in this observation task.
            for row in runtime.collision_observer.snapshot()['active_pairs']:
                if any('/World/Robot/' in p for p in row['pair']) and any('/World/Scene/' in p for p in row['pair']):
                    raise RuntimeError(f'observation contacted scene: {row}')
            drift = np.linalg.norm(np.asarray(runtime.snapshot()['position'])[:2]-initial_base[:2])
            if drift > cfg.max_base_drift_m:
                raise RuntimeError(f'fixed-base task drift {drift} m')
            changes = displacement(initial_objects, object_states(runtime))
            report['last_object_displacement'] = changes
            if any(r['translation_m'] > cfg.max_object_drift_m or r['rotation_rad'] > cfg.max_object_rotation_rad
                   for r in changes.values()):
                raise RuntimeError(f'object moved during observation: {changes}')

    for _ in range(300):
        if runtime.ready:
            break
        step()
    if not runtime.ready:
        raise TimeoutError('initial settling')
    initial_objects = object_states(runtime)
    initial_base = np.asarray(runtime.snapshot()['position'])
    ticket = runtime.safety_ticket()
    runtime.submit_base_velocity([0., 0., 0.])
    guard = FixedScenePathCheck(runtime, cfg)
    report['geometry_check'] = dict(fk_translation_errors_m=guard.fk_errors,
                                   fk_rotation_error_rad=guard.fk_rotation_error)
    report['home_q_rad'] = runtime.actual_arm_q()
    report['planned_views'] = [dict(view_id=name, q_rad=q, expected_T_world_optical=guard.camera_pose(q).tolist())
                               for name, q in cfg.views]
    # Full deterministic route checked before first motion, including every intermediate sample.
    route = [('camera_waypoint', cfg.initial_waypoint), cfg.views[0], cfg.views[1],
             ('return_V0', cfg.views[0][1]), cfg.views[2]]
    previous = runtime.actual_arm_q()
    report['preflight'] = []
    for name, q in route:
        try:
            checked = guard.check(previous, q)
        except PathRejected as exc:
            report['preflight'].append(dict(destination=name, status='rejected', **exc.report))
            (out/'preflight.json').write_text(json.dumps(report, indent=2)+'\n')
            raise
        report['preflight'].append(dict(destination=name, status='accepted', **checked))
        previous = q
    (out/'preflight.json').write_text(json.dumps(report, indent=2)+'\n')
    accumulator = VoxelAccumulator(cfg.perception.voxel_m)
    saved = []

    def move(name, q):
        # Recheck actual measured start, never substitute the preceding nominal endpoint.
        check = guard.check(runtime.actual_arm_q(), q)
        command = runtime.submit_arm_target(q, speed=cfg.speed_rad_s, tolerance_rad=cfg.tolerance_rad,
                                            timeout_s=cfg.segment_timeout_s, ticket=ticket)
        row = dict(destination=name, q_target_rad=q, command_id=command, path_check=check,
                   start_sim_s=runtime.steps*runtime.dt)
        report['motions'].append(row)
        stable = []
        for _ in range(math.ceil(cfg.segment_timeout_s/runtime.dt)):
            step()
            result = runtime.command_result(command)
            row['command_result'] = result
            if result['status'] in ('cancelled', 'timed_out', 'safety_stopped', 'superseded'):
                raise RuntimeError(f'view command failed: {result}')
            actual = np.asarray(runtime.actual_arm_q())
            # PhysX TGS HOLD 存在 joint_vel 伪速度，不用 raw joint_vel 判稳；改用位置误差 + 有限差分窗口 ptp。
            velocity = runtime.robot.data.joint_vel[0, runtime.ids].detach().cpu().numpy()
            arrived = bool(result['trajectory_complete'] and np.max(abs(actual-q)) <= cfg.tolerance_rad)
            stable = [*stable, actual] if arrived else []
            if len(stable) >= math.ceil(cfg.stable_s/runtime.dt):
                recent = np.asarray(stable[-math.ceil(cfg.stable_s/runtime.dt):])
                if np.ptp(recent, axis=0).max() <= cfg.stable_range_rad:
                    row.update(end_sim_s=runtime.steps*runtime.dt, q_actual_rad=actual.tolist(),
                        actual_max_speed_rad_s=float(abs(velocity).max()),
                        stable_range_rad=float(np.ptp(recent, axis=0).max()), status='reached_and_stable')
                    return
        raise TimeoutError(f'{name}: no stable actual feedback within segment budget')

    try:
        for name, q in route:
            print(f'[ACTIVE VIEW] move {name}', flush=True)
            move(name, q)
            if not name.startswith('V'):
                continue
            ready_time = runtime.steps*runtime.dt
            old = runtime.read_rgbd()
            for _ in range(120):
                step()
                frame = runtime.read_rgbd(after_key=old.key if old else None)
                if frame is not None and frame.timestamp_sim_s > ready_time and frame.valid_depth.any():
                    if np.max(abs(frame.robot_q_at_capture-q)) <= cfg.tolerance_rad:
                        break
            else:
                raise TimeoutError('no new post-stability RGB-D frame')
            measured = perceive(frame.rgb, frame.depth_m, frame.K, frame.T_world_optical, cfg.perception)
            fusion = accumulator.add(measured['target_points'], view_id=name, generation=frame.reset_generation)
            cumulative = describe_points(accumulator.points)
            truth = object_states(runtime)['target']
            row = dict(view_id=name, frame_key=frame.key, timestamp_sim_s=frame.timestamp_sim_s,
                K=frame.K.tolist(), T_world_optical=frame.T_world_optical.tolist(),
                q_at_capture_rad=frame.robot_q_at_capture.tolist(), target=measured['target'],
                obstacle=measured['obstacle'], accumulation=fusion, cumulative_geometry=cumulative,
                evaluation=evaluate_geometry(measured['target']['geometry'], truth),
                cumulative_evaluation=evaluate_geometry(cumulative, truth),
                reference_frame='world', transform='T_world_optical; column vectors; metres')
            # Compare sampling transform against independent URDF FK at that same q.
            expected = guard.camera_pose(frame.robot_q_at_capture)
            row['camera_fk_position_error_m'] = float(np.linalg.norm(expected[:3, 3]-frame.T_world_optical[:3, 3]))
            report['views'].append(row)
            save_view(out, name, frame, measured, accumulator.points, row)
            saved.append((name, frame.rgb, measured, accumulator.points.copy(), row))
            # Same instance, optional third-person picture; no physics or camera modification.
            try:
                from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
                runtime.sim.set_camera_view([1.7, -1.8, 1.4], [.50, 0., .40])
                capture_viewport_to_file(get_active_viewport(), str(out/f'{name}_scene.png'))
                for _ in range(8):
                    runtime.sim.render()
            except Exception as exc:
                row['scene_capture_warning'] = str(exc)
            print(f'[ACTIVE VIEW] {name}: pixels={row["target"]["visible_pixels"]}; voxels={fusion}', flush=True)
            (out/'progress.json').write_text(json.dumps(report, indent=2)+'\n')
        valid = [r for r in report['views'] if r['target']['valid']]
        report['status'] = 'PASS' if len(valid) == 3 else 'PARTIAL'
        report['success_scope'] = (f"{len(report['views'])} reached views; {len(valid)} valid target observations; "
                                   'no grasp/PPO or general safe planner')
    finally:
        runtime.cancel_commands('active_view_finished_or_failed')
        if saved:
            save_summary(out, saved)
        report['steps'] = runtime.steps
        report['final_state'] = runtime.robot_state()
