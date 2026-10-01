"""Explore an absolute six-joint target using existing Isaac arm infrastructure.

This is a simulation reach diagnostic, NOT collision-aware planning or an
acceptance update. Default: headless, smooth joint-space delivery at 30 deg/s.
The parent process reports reliable failure exit codes even if Kit exits itself.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4

if __package__ in (None, ''):
    root = next(p for p in Path(__file__).resolve().parents
                if (p/'mobile_manipulator/project_paths.py').is_file())
    sys.path.insert(0, str(root))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT
from mobile_manipulator.control.arm_target import (
    ArmTargetState, angles_to_rad, validate_arm_target, validate_speed, DEFAULT_ARM_TARGET_SPEED_RAD_S)
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG, validate_device

DT = SIMULATION_CFG.physics_dt_s
HOLD_STEPS = 600  # Same 5s measurement duration as beta1.


class ReachFailure(Exception):
    def __init__(self, category, message):
        self.category = category
        super().__init__(message)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error('ARM TARGET REACH: FAIL [INVALID_TARGET] '+message)


def parse_args():
    p = Parser(description=__doc__)
    p.add_argument('--device', type=validate_device, default=SIMULATION_CFG.device,
                   help='Isaac Lab physics/tensor device: cpu, cuda, cuda:N')
    units = p.add_mutually_exclusive_group(required=True)
    units.add_argument('--deg', type=float, nargs=6, metavar='Q', help='absolute joint1..6 angles in degrees')
    units.add_argument('--rad', type=float, nargs=6, metavar='Q', help='absolute joint1..6 angles in radians')
    p.add_argument('--mode', choices=('linear','step'), default='linear',
                   help='linear: smooth joint-space interpolation; step: abrupt actuator/stress diagnostic, NOT normal real-arm motion')
    p.add_argument('--max-speed-deg-s', type=float, default=math.degrees(DEFAULT_ARM_TARGET_SPEED_RAD_S),
                   help='linear command speed cap (default from ARM_CONTROL_CFG, not an actuator override)')
    display = p.add_mutually_exclusive_group()
    display.add_argument('--headless', dest='headless', action='store_true')
    display.add_argument('--gui', dest='headless', action='store_false', help='show the same simulation in a viewport')
    p.set_defaults(headless=True)
    p.add_argument('--output-dir', type=Path, default=MOBILE_MANIPULATOR_ROOT/'generated/arm_target_pose',
                   help='parent of a unique timestamped run directory; never overwrites a prior run')
    p.add_argument('--timeout', type=float, default=600., help='wall-time limit in seconds')
    p.add_argument('--plot', action='store_true', help='save joint_tracking.png after simulation')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    try:
        a.target = list(angles_to_rad(a.deg if a.deg is not None else a.rad,'deg' if a.deg is not None else 'rad'))
        validate_speed(math.radians(a.max_speed_deg_s))
    except ValueError as exc:
        p.error(str(exc))
    if not math.isfinite(a.timeout) or a.timeout <= 0:
        p.error('--timeout must be finite and positive')
    if a.worker and a.run_dir is None:
        p.error('internal worker requires --run-dir')
    return a


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def worker(a):
    # All simulator imports remain AFTER AppLauncher. Worker never writes acceptance.
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=a.headless, device=a.device, rendering_mode=SIMULATION_CFG.rendering_mode, multi_gpu=False).app
    import carb.settings
    import numpy as np
    import omni.physx
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api.objects import GroundPlane
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG
    from mobile_manipulator.config import ARM_CONTROL_CFG
    from mobile_manipulator.control import apply_configured_arm_initial_state
    from mobile_manipulator.scene import configure_planar_support, audit_planar_support
    from tests.support.beta1_acceptance import evaluate_position_response
    from tests.support.beta1_metrics import summarize, WHEELS

    def arr(t):
        return t.detach().clone().cpu().numpy().copy()

    sim = None
    subscription = None
    records = []
    events = []
    active = set()
    phase = 'initialization'
    target = np.asarray(a.target, dtype=float)
    report = dict(pass_test=False, classification='SIMULATION_ERROR', mode=a.mode,
                  target_rad=a.target, target_motion_started=False, command_sequence_complete=False,
                  dt_s=DT, headless=a.headless,
                  scope='simulation platform reach test; not a collision-aware planner or real robot validation',
                  acceptance_source='tests/support/beta1_acceptance.py:evaluate_position_response(home=False)',
                  speed_source='ARM_CONTROL_CFG.development_motion_speed_rad_s or CLI override; runtime limits checked; not beta1 trajectory')
    try:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT,device=a.device))
        if sim._app_control_on_stop_handle is not None:
            sim._app_control_on_stop_handle.unsubscribe()
            sim._app_control_on_stop_handle = None
        if not a.headless:
            sim.set_camera_view([-2.,-2.,1.6],[0.,0.,.35])
            light = sim_utils.DistantLightCfg(intensity=3000.)
            light.func('/World/Light',light)
        GroundPlane('/World/Ground',size=10.,z_position=0.)
        robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
        prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'),Usd.TraverseInstanceProxies()))
        root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        frames = {f['frame']:f for f in json.loads((MOBILE_MANIPULATOR_ROOT/'generated/merge_fixed_frame_validation_v02.json').read_text())['frames']}
        cache = UsdGeom.XformCache()
        inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)))
        wheels = {}
        for p in prims:
            if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI):
                xyz = (np.asarray(cache.GetLocalToWorldTransform(p)) @ inverse)[3,:3]
                name, = [w for w in WHEELS if np.allclose(xyz,frames[w]['merged_transform']['translation'],atol=1e-5)]
                wheels[name] = str(p.GetPath())
        configure_planar_support(sim.stage,wheels)
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        if 'cuda' in a.device:
            from mobile_manipulator.scene.contact_observation import enable_contact_reporting
            enable_contact_reporting(sim.stage)

        def contact(headers, data):
            for h in headers:
                paths = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0,h.collider1)]
                ground = any('/Ground/' in p for p in paths)
                arm_ground = ground and any('/Robot/xarm_' in p for p in paths) and h.num_contact_data > 0
                events.append(dict(step=len(records),phase=phase,paths=paths,points=int(h.num_contact_data),
                                   event=str(h.type),arm_ground=bool(arm_ground)))
                if ground:
                    for name,path in wheels.items():
                        if path in paths:
                            if 'LOST' in str(h.type): active.discard(name)
                            elif h.num_contact_data > 0: active.add(name)

        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact)
        sim.reset()
        robot.update(DT)
        gpu_observer = None
        if 'cuda' in robot.device:
            from mobile_manipulator.scene.contact_observation import ContactObservation
            gpu_observer = ContactObservation(sim.stage, wheels.values(), robot=robot)
            subscription = gpu_observer.subscribe(contact)
        ids,names = robot.find_joints(list(ARM_CONTROL_CFG.joint_names),preserve_order=True)
        assert names == list(ARM_CONTROL_CFG.joint_names)
        view = robot.root_physx_view
        limits = arr(view.get_dof_limits())[0,ids].astype(float)
        velocity_limits = arr(view.get_dof_max_velocities())[0,ids]
        report.update(joint_names=names,joint_indices=ids,joint_limits_rad=limits.tolist(),
                      runtime_velocity_limits_rad_s=velocity_limits.tolist(),
                      self_collision_enabled=bool(PhysxSchema.PhysxArticulationAPI(root).GetEnabledSelfCollisionsAttr().Get()),
                      support_audit=audit_planar_support(sim.stage,wheels))
        rejected = [dict(joint=n,target_rad=float(t),lower_rad=float(lo),upper_rad=float(hi))
                    for n,t,(lo,hi) in zip(names,target,limits) if not lo <= t <= hi]
        if rejected:
            report['rejected_joints'] = rejected
            raise ReachFailure('INVALID_TARGET','TARGET REJECTED: '+json.dumps(rejected))
        validate_arm_target(a.target,limits.tolist())
        if a.mode == 'linear' and math.radians(a.max_speed_deg_s) >= float(velocity_limits.min()):
            raise ReachFailure('INVALID_TARGET','Command speed must be below all runtime joint velocity limits')
        robot.set_joint_position_target(view.get_dof_position_targets().clone())
        robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
        applied = apply_configured_arm_initial_state(robot,ARM_CONTROL_CFG)
        assert ids == applied.joint_ids
        report['initialization'] = applied.verification
        home = arr(applied.position)[0].astype(float)

        def sample(command):
            q = arr(robot.data.joint_pos)[0,ids].astype(float)
            qd = arr(robot.data.joint_vel)[0,ids].astype(float)
            state = arr(robot.data.root_state_w)[0].astype(float)
            margin = np.minimum(q-limits[:,0],limits[:,1]-q)
            touched = any(e['arm_ground'] for e in events)
            records.append(dict(q=q,raw_physx_joint_vel=qd,command=command.copy(),root=state,
                                joint_limit_margin=margin,wheel_contact=[w in active for w in WHEELS],
                                arm_ground_contact=touched,phase=phase))
            if not all(np.isfinite(x).all() for x in (q,qd,state)):
                raise ReachFailure('NON_FINITE','Nonfinite runtime state')
            if margin.min() < -1e-5:  # float32 readback tolerance, not a command clamp
                raise ReachFailure('JOINT_LIMIT',f'Actual joint limit margin: {margin.tolist()}')
            if touched:
                raise ReachFailure('CONTACT','Arm/gripper-ground contact reported')
            rpy = Rotation.from_quat(state[[4,5,6,3]]).as_euler('xyz',degrees=True)
            if abs(rpy[:2]).max() > 45 or state[2] > .15:
                raise ReachFailure('BASE_INSTABILITY','Existing beta1 tip/lift safety bound exceeded')

        def advance(command):
            if not app.is_running() or not sim.is_playing():
                raise ReachFailure('SIMULATION_ERROR','Simulation stopped before completion')
            robot.set_joint_position_target(torch.tensor(command,dtype=applied.position.dtype,device=robot.device)[None,:],joint_ids=ids)
            robot.write_data_to_sim()
            sim.step(render=not a.headless)
            robot.update(DT)
            if gpu_observer is not None:
                from mobile_manipulator.scene.collision_geometry import pose_matrix
                bodies = {name:pose_matrix(state[:3],state[3:7]) for name,state in
                          zip(robot.body_names, arr(robot.data.body_state_w)[0])}
                gpu_observer.update(DT, bodies)
            sample(command)

        def evaluate(start, goal):
            rows = records[start:]
            q = np.array([x['q'] for x in rows])
            legacy = summarize(q,np.array([x['raw_physx_joint_vel'] for x in rows]),
                               np.array([x['root'][:7] for x in rows]),goal,names,limits,DT,frames,
                               np.array([x['wheel_contact'] for x in rows]),hold=False)
            response = evaluate_position_response(q,goal,DT,home=False)
            if any(legacy['flags'].values()) or not legacy['wheel_support']:
                raise ReachFailure('BASE_INSTABILITY',f'Platform safety/support: {legacy["flags"]}; wheels={legacy["wheel_support"]}')
            return response,legacy

        phase = 'home_hold'
        sample(home)
        for _ in range(HOLD_STEPS): advance(home)
        response,legacy = evaluate(0,home)
        report['home_hold'] = dict(position_response=response,platform=legacy)
        if not response['passed'] or not legacy['tracking_pass']:
            raise ReachFailure('FAILED_TO_SETTLE','Configured home did not settle before target delivery')
        start = records[-1]['q'].copy()
        move_start = len(records)-1
        report.update(start_rad=start.tolist(),motion_start_time_s=move_start*DT,target_motion_started=True)
        phase = 'motion'
        delta = target-start
        speed = math.radians(a.max_speed_deg_s)
        motion_state = ArmTargetState(home.tolist())
        motion_state.move(target.tolist(),DT,speed,mode=a.mode,start_actual=start.tolist())
        steps = motion_state.planned_steps
        while motion_state.state == 'MOVING':
            advance(np.asarray(motion_state.advance()))
        hold_start = len(records)-1
        report.update(command_sequence_complete=True,command_duration_s=(hold_start-move_start)*DT,
                      planned_command_duration_s=steps*DT,hold_start_time_s=hold_start*DT,
                      interpolation='quintic time scaling plus per-step target increment bound' if a.mode=='linear' else 'abrupt position target step',
                      max_speed_deg_s=a.max_speed_deg_s if a.mode=='linear' else None)
        phase = 'target_hold'
        for _ in range(HOLD_STEPS): advance(target)
        response,legacy = evaluate(hold_start,target)
        report.update(position_response=response,final_platform=legacy)
        motion = records[move_start:]
        q = np.array([x['q'] for x in motion]);cmd = np.array([x['command'] for x in motion])
        tracking = np.abs(q-cmd)
        report['max_command_increment_rad'] = np.abs(np.diff(cmd,axis=0)).max(0).tolist()
        report['max_command_velocity_rad_s'] = (np.abs(np.diff(cmd,axis=0))/DT).max(0).tolist()
        report['joints'] = [dict(name=n,target_rad=float(target[i]),final_actual_rad=float(q[-1,i]),
            final_error_rad=float(q[-1,i]-target[i]),max_tracking_error_rad=float(tracking[:,i].max()),
            max_overshoot_rad=float(np.maximum((q[:,i]-target[i])*np.sign(delta[i]),0).max()) if abs(delta[i])>1e-5 else None,
            settled_mean_abs_error_rad=response['last_1s']['mean'][i],
            settled_max_abs_error_rad=response['last_1s']['max'][i],settled_rms_error_rad=response['last_1s']['rms'][i],
            settling_confirmation_after_command_s=response['settling']['per_joint_confirmed_s'][i]) for i,n in enumerate(names)]
        # Safety over the entire startup + motion, not only the final hold.
        _,whole = evaluate(0,target)
        report['whole_run_platform'] = whole
        if not response['settling']['passed']:
            raise ReachFailure('FAILED_TO_SETTLE','Final target failed sustained position-based settling')
        if not response['passed'] or not legacy['tracking_pass']:
            raise ReachFailure('TRACKING_FAILURE','Final hold error/range exceeds existing dynamic platform gate')
        report.update(pass_test=True,classification='PASS')
    except ReachFailure as exc:
        report.update(classification=exc.category,message=str(exc))
    except BaseException:
        report.update(classification='SIMULATION_ERROR',message=traceback.format_exc())
        traceback.print_exc()
    finally:
        report['contact_events'] = events
        if records:
            arrays = {k:np.asarray([row[k] for row in records]) for k in records[0]}
            arrays['time_s'] = np.arange(len(records))*DT
            arrays['position_error_rad'] = arrays['q']-arrays['command']
            arrays['position_fd_velocity_rad_s'] = np.diff(arrays['q'],axis=0)/DT
            arrays['position_fd_time_s'] = arrays['time_s'][1:]
            np.savez_compressed(a.run_dir/'trajectory.npz',**arrays)
        report['worker_completed'] = True
        dump(a.run_dir/'analysis.json',report)
        print('ARM_TARGET_WORKER_COMPLETE',report['classification'],flush=True)
        subscription = None
        if 'gpu_observer' in locals() and gpu_observer is not None:
            gpu_observer.close()
        if sim is not None:
            sim.clear_all_callbacks()
            sim_utils.SimulationContext.clear_instance()
        app.close(wait_for_replicator=False)


def parent(a):
    out = a.output_dir.resolve()/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+a.mode+'_'+uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    print('Output:',out,flush=True)
    cmd = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker','--run-dir',str(out)]
    try:
        with (out/'run.log').open('w') as stream:
            process = subprocess.run(cmd,cwd=MOBILE_MANIPULATOR_ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=a.timeout)
        code = process.returncode
    except subprocess.TimeoutExpired:
        code = 124
    path = out/'analysis.json'
    result = json.loads(path.read_text()) if path.exists() else dict(pass_test=False,classification='SIMULATION_ERROR',message='Worker did not produce analysis')
    from tests.support.beta1_metrics import log_diagnostics
    log = log_diagnostics(out/'run.log')
    result.update(worker_exit_code=code,log=log,output_dir=str(out))
    if code or log['physx_errors'] or log['invalid_physics_lines']:
        result.update(pass_test=False,classification='SIMULATION_ERROR',message='Worker exit/log failure; inspect run.log')
    dump(path,result)
    if a.plot and (out/'trajectory.npz').exists():
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        d=np.load(out/'trajectory.npz');fig,axes=plt.subplots(3,2,figsize=(11,8),sharex=True)
        for i,ax in enumerate(axes.flat):
            ax.plot(d['time_s'],np.rad2deg(d['q'][:,i]),label='actual')
            ax.plot(d['time_s'],np.rad2deg(d['command'][:,i]),label='command',ls='--')
            ax.set_title(f'joint{i+1}');ax.set_ylabel('deg');ax.grid(alpha=.3)
        axes[0,0].legend();axes[2,0].set_xlabel('Time [s]');axes[2,1].set_xlabel('Time [s]')
        fig.tight_layout();fig.savefig(out/'joint_tracking.png',dpi=140);plt.close(fig)
    print('ARM TARGET REACH:', 'PASS' if result['pass_test'] else 'FAIL', '['+result['classification']+']')
    if result.get('rejected_joints'): print('TARGET REJECTED:',result['rejected_joints'])
    if result.get('message'): print(result['message'])
    print('Mode:',a.mode,'\nStart (rad):',result.get('start_rad'),'\nTarget (rad):',a.target)
    print('Command duration (s):',result.get('command_duration_s'))
    print('Settling after command (s):',result.get('position_response',{}).get('settling',{}).get('confirmed_s'))
    for j in result.get('joints',[]):
        print(j['name'],'final error (deg):',round(math.degrees(j['final_error_rad']),6),
              'peak tracking (deg):',round(math.degrees(j['max_tracking_error_rad']),6),
              'overshoot (deg):',None if j['max_overshoot_rad'] is None else round(math.degrees(j['max_overshoot_rad']),6))
    if result['pass_test']: print('Joint limits: PASS | Arm-ground contact: NONE | Base stability: PASS | NaN/Inf: NONE')
    if log['other_errors']:
        print('Kit non-physics error lines:',len(log['other_errors']),'; preserved in analysis.json and run.log for review.')
    print('Self-collision enabled:',result.get('self_collision_enabled','unknown'),
          '; PASS does NOT certify collision-free planning or real-world reachability.')
    return 0 if result['pass_test'] else (2 if result['classification']=='INVALID_TARGET' else 1)


if __name__ == '__main__':
    args = parse_args()
    if args.worker:
        worker(args)
    else:
        sys.exit(parent(args))
