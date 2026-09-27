"""Beta1: inherited USD drives + Isaac Lab absolute six-joint position targets.

Run with Isaac Lab's Python. No asset layer is saved and no SDK is called.
"""
# Standalone execution: locate this component, independent of cwd/directory depth.
import sys
from pathlib import Path

if __package__ in (None, ""):
    MOBILE_MANIPULATOR_ROOT = next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "mobile_manipulator/project_paths.py").is_file()
    )
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

import argparse
from dataclasses import asdict
import hashlib
import json
import traceback
import xml.etree.ElementTree as ET

from tools.diagnostics.audit_beta1_sources import audit, asset_hashes

# Fail on source velocity mismatch before starting Isaac Sim.
source_audit = audit()
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--hold-only', action='store_true')
parser.add_argument('--console-log', type=Path, default=MOBILE_MANIPULATOR_ROOT/'generated/beta1_arm_control.log')
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device='cpu', rendering_mode='performance')
args = parser.parse_args()
if args.device != 'cpu':
    parser.error('beta1 baseline uses CPU physics')
launcher = AppLauncher(args, width=640, height=480, multi_gpu=False)
app = launcher.app

import carb.settings
import numpy as np
import omni.physx
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from isaacsim.core.api.objects import GroundPlane
from pxr import PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from mobile_manipulator.assets import ARM_JOINT_NAMES, MOBILE_MANIPULATOR_CFG
from mobile_manipulator.config import ARM_CONTROL_CFG, ARM_CONFIGURATION_SOURCE
from tests.support.beta1_metrics import WHEELS, log_diagnostics, summarize
from tests.support.beta1_acceptance import SCHEMA_VERSION, REFERENCE_SOURCE, verify_reference_context, evaluate_position_response
from mobile_manipulator.control import apply_configured_arm_initial_state

DT = 1/120
sim = None
subscription = None
previous_contact_processing = None
results = {}
exit_status = 1
initialization_passed = False
reference_context = None


def arr(t):
    return t.detach().cpu().numpy().copy() if isinstance(t, torch.Tensor) else np.array(t, copy=True)


def save(name, data):
    (MOBILE_MANIPULATOR_ROOT/f'generated/{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


try:
    save('beta1_acceptance', dict(pass_test=False, status='RUNNING', schema_version=SCHEMA_VERSION))
    reference_context = verify_reference_context(MOBILE_MANIPULATOR_ROOT, DT)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device='cpu'))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    sim.set_camera_view([1.6, 1.6, 1.2], [0, 0, .3])
    GroundPlane('/World/Ground', size=10., z_position=0.)
    light = sim_utils.DistantLightCfg(intensity=3000.)
    light.func('/World/Light', light)
    robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
    prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
    # Read the composed formal USD mount; geometry stays owned by Xacro/URDF/USD.
    mount_joint = ET.parse(MOBILE_MANIPULATOR_ROOT/'generated/mobile_manipulator_v02.urdf').getroot().find("joint[@name='xarm_world_joint']")
    assert mount_joint.find('parent').get('link') == 'base_link'
    assert mount_joint.find('child').get('link') == 'xarm_link_base'
    mount_origin = mount_joint.find('origin')
    mount_xyz = np.fromstring(mount_origin.get('xyz'), sep=' ')
    mount_rpy = np.fromstring(mount_origin.get('rpy'), sep=' ')
    mount_cache = UsdGeom.XformCache()
    mount_frames = {name: next(p for p in prims if p.GetName() == name)
                    for name in ('base_link', 'xarm_link_base')}
    mount_transform = (np.asarray(mount_cache.GetLocalToWorldTransform(mount_frames['xarm_link_base']))
                       @ np.linalg.inv(np.asarray(mount_cache.GetLocalToWorldTransform(mount_frames['base_link']))))
    assert np.allclose(mount_xyz, [.051, 0., .046436], atol=1e-9) and np.array_equal(mount_rpy, np.zeros(3))
    assert np.allclose(mount_transform[3, :3], mount_xyz, atol=1e-8)
    assert np.allclose(mount_transform[:3, :3], Rotation.from_euler('xyz', mount_rpy).as_matrix().T, atol=1e-8)
    roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1
    usd_drives = {}
    for p in prims:
        if p.IsA(UsdPhysics.RevoluteJoint):
            d = UsdPhysics.DriveAPI.Get(p, 'angular')
            usd_drives[p.GetName()] = dict(
                path=str(p.GetPath()), schemas=p.GetAppliedSchemas(),
                angular_drive={a.GetName(): str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith('drive:')},
                mimic_attributes={a.GetName(): str(a.Get()) for a in p.GetAttributes() if 'mimic' in a.GetName().lower()},
                mimic_relationships={r.GetName(): [str(x) for x in r.GetTargets()] for r in p.GetRelationships() if 'mimic' in r.GetName().lower()},
            )
            if p.GetName() in ARM_JOINT_NAMES:
                assert d.GetTypeAttr().Get() == 'acceleration'
    previous_contact_processing = carb.settings.get_settings().get('/physics/disableContactProcessing')
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
    PhysxSchema.PhysxContactReportAPI.Apply(roots[0]).CreateThresholdAttr(0.)
    contact_events = []
    contact_active = set()
    global_step = 0
    frames = {f['frame']: f for f in json.loads((MOBILE_MANIPULATOR_ROOT/'generated/merge_fixed_frame_validation_v02.json').read_text())['frames']}
    support_paths = {}
    support_cache = UsdGeom.XformCache()
    root_matrix = np.asarray(support_cache.GetLocalToWorldTransform(roots[0]))
    for p in prims:
        if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI):
            local = np.asarray(support_cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(root_matrix)
            matches = [w for w in WHEELS if np.allclose(local[3, :3], frames[w]['merged_transform']['translation'], atol=1e-5)]
            assert len(matches) == 1, f'Unrecognized support cylinder: {p.GetPath()}'
            support_paths[matches[0]] = str(p.GetPath())
    assert set(support_paths) == set(WHEELS)

    def contact_callback(headers, data):
        for h in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0, h.collider1)]
            if not any('/Ground' in p for p in paths):
                continue
            kind = str(h.type)
            event = dict(step=global_step, paths=paths, event=kind, points=int(h.num_contact_data))
            contact_events.append(event)
            for wheel in WHEELS:
                if support_paths[wheel] in paths:
                    if 'LOST' in kind:
                        contact_active.discard(wheel)
                    elif h.num_contact_data > 0:
                        contact_active.add(wheel)

    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_callback)
    sim.reset()
    robot.update(DT)
    assert robot.is_initialized and not robot.is_fixed_base
    ids, ordered = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
    assert ordered == ARM_JOINT_NAMES and len(ids) == 6
    assert robot.num_bodies == 13 and robot.num_joints == 12
    # Read-only runtime audit through Articulation's public PhysX view; all commands use Lab API.
    view = robot.root_physx_view
    runtime = {key: arr(getter())[0].tolist() for key, getter in {
        'stiffness': view.get_dof_stiffnesses, 'damping': view.get_dof_dampings,
        'max_force': view.get_dof_max_forces, 'velocity_limit': view.get_dof_max_velocities,
        'position_target_rad': view.get_dof_position_targets,
    }.items()}
    arm_runtime = {key: np.asarray(value)[ids].tolist() for key, value in runtime.items()}
    alpha = json.loads((MOBILE_MANIPULATOR_ROOT/'generated/static_C1_v02_collisionfix.json').read_text())
    drive_equal = {k: bool(np.allclose(arm_runtime[k], alpha['runtime_arm_drive'][k], rtol=1e-6, atol=1e-6))
                   for k in ('stiffness', 'damping', 'max_force')}
    velocity_match = np.allclose(arm_runtime['velocity_limit'], [r['urdf_limit']['velocity'] for r in source_audit['arm']], atol=1e-5)
    masses = arr(view.get_masses())[0]
    runtime_audit = dict(body_names=robot.body_names, joint_names=robot.joint_names, arm_indices=ids,
                         floating_base=not robot.is_fixed_base, body_masses_kg=masses.tolist(), mass_kg=float(masses.sum(dtype=np.float64)),
                         runtime_all_joints=runtime, runtime_arm=arm_runtime, alpha_drive_comparison=drive_equal,
                         velocity_matches_urdf=bool(velocity_match), usd_joint_schemas=usd_drives,
                         support_collider_paths=support_paths,
                         fixed_tendon_count=robot.num_fixed_tendons,
                         actuator_policy='ImplicitActuatorCfg None: inherit resolved runtime USD values; no tuning')
    runtime_audit.update(arm_control_config=asdict(ARM_CONTROL_CFG),
                         arm_configuration_source=ARM_CONFIGURATION_SOURCE,
                         change_kind='nonzero configured home; explicit runtime initialization; no actuator retuning',
                         arm_mount=dict(parent='base_link', child='xarm_link_base',
                                        urdf_xyz=mount_xyz.tolist(), urdf_rpy=mount_rpy.tolist(),
                                        usd_xyz=mount_transform[3, :3].tolist(), verified=True))
    save('beta1_runtime_audit', runtime_audit)
    print('BETA1_RUNTIME_AUDIT', json.dumps(runtime_audit), flush=True)
    assert all(drive_equal.values()), 'Runtime drives differ from alpha: stop before hold'
    assert velocity_match, 'Runtime velocity differs from checked URDF: stop'
    assert abs(runtime_audit['mass_kg']-28.5) < .3
    limits = arr(robot.data.joint_pos_limits)[0, ids]
    reference_limits = np.array([[r['urdf_limit']['lower'], r['urdf_limit']['upper']] for r in source_audit['arm']])
    assert np.allclose(limits, reference_limits, atol=1e-5)
    # Keep the original gripper target buffers. Expose commands only for the six arm joints.
    robot.set_joint_position_target(view.get_dof_position_targets().clone())
    robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
    initial_arm = apply_configured_arm_initial_state(robot, ARM_CONTROL_CFG)
    q0 = initial_arm.position
    assert ids == initial_arm.joint_ids
    runtime_audit['arm_initialization'] = initial_arm.verification
    runtime_audit['arm_initial_joint_pos_rad'] = list(ARM_CONTROL_CFG.initial_joint_pos)
    save('beta1_runtime_audit', runtime_audit)
    previous_target = arr(q0)[0]
    robot.set_joint_position_target(q0, joint_ids=ids)
    robot.write_data_to_sim()
    assert np.allclose(arr(view.get_dof_position_targets())[0, ids], arr(q0)[0], atol=1e-7)
    initialization_passed = True
    # Ground-risk telemetry: mesh vertices in rigid-body local coordinates, unchanged geometry.
    cache = UsdGeom.XformCache()
    collision_points = []
    for p in prims:
        if not p.IsA(UsdGeom.Mesh) or '/collisions/' not in str(p.GetPath()):
            continue
        owner = p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner or not owner.GetName().startswith('xarm_'):
            continue
        points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
        points = points[ConvexHull(points).vertices]
        matrix = np.asarray(cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(owner)))
        collision_points.append((robot.body_names.index(owner.GetName()), points @ matrix[:3, :3]+matrix[3, :3]))

    def run_phase(label, target, hold=False):
        global global_step, previous_target
        target_np = arr(target)[0]
        assert np.all(target_np > limits[:, 0]+.05) and np.all(target_np < limits[:, 1]-.05), 'Target lacks 0.05 rad margin'
        robot.set_joint_position_target(target, joint_ids=ids)
        qs, vs, poses, supports, ground = [], [], [], [], []
        event_start = len(contact_events)
        first_step = global_step

        def sample():
            qs.append(arr(robot.data.joint_pos)[0, ids])
            vs.append(arr(robot.data.joint_vel)[0, ids])
            poses.append(np.r_[arr(robot.data.root_pos_w)[0], arr(robot.data.root_quat_w)[0]])
            supports.append([w in contact_active for w in WHEELS])
            body_pose = arr(robot.data.body_state_w)[0, :, :7]
            lows = []
            for bi, points in collision_points:
                r = Rotation.from_quat(body_pose[bi, [4, 5, 6, 3]]).as_matrix()
                lows.append(float((points @ r[2, :]+body_pose[bi, 2]).min()))
            ground.append(min(lows))

        sample()
        for step in range(600):
            if not app.is_running():
                raise RuntimeError('Application closed before phase completed')
            global_step += 1
            robot.write_data_to_sim()
            sim.step(render=not args.headless)
            robot.update(DT)
            sample()
            if not all(np.isfinite(a[-1]).all() for a in (qs, vs, poses)):
                np.savez_compressed(MOBILE_MANIPULATOR_ROOT/f'generated/beta1_arm_{label}_trajectory.npz', q=qs, dq=vs, root=poses)
                raise RuntimeError(f'{label}: NaN/Inf: stop')
            if (step+1) % 300 == 0:
                print(f'BETA1 {label} {step+1}/600', flush=True)
        q, dq, root, contacts = map(np.asarray, (qs, vs, poses, supports))
        report = summarize(q, dq, root, target_np, ordered, limits, DT, frames, contacts,
                           hold=hold, previous_target=previous_target)
        previous_target = target_np.copy()
        arm_contacts = [e for e in contact_events[event_start:] if e['points'] > 0
                        and any('/Robot/xarm_' in path for path in e['paths'])]
        report.update(phase=label, global_start_step=first_step, global_end_step=global_step,
                      minimum_arm_collision_mesh_z_m=float(min(ground)),
                      ground_proximity_note='Geometry proximity, not contact-force measurement; self-collision remains disabled as in alpha.',
                      ground_contact_events=contact_events[event_start:],
                      arm_ground_contact_events=arm_contacts,
                      runtime_drive_audit='beta1_runtime_audit.json', log=log_diagnostics(args.console_log))
        # Preserve former metrics as references; apply phase-specific acceptance below.
        report['legacy_kinematic_pass'] = report['kinematic_pass']
        report['legacy_tracking_pass'] = report['tracking_pass']
        if hold:
            alpha_max = np.array([r['max_deviation_deg'] for r in alpha['arm_joints']])
            beta_max = np.rad2deg(np.max(np.abs(q-q[0]), axis=0))
            report['alpha_max_deviation_deg'] = alpha_max.tolist()
            report['beta_max_deviation_deg'] = beta_max.tolist()
            report['alpha_behavior_gate'] = bool(np.all(beta_max < alpha_max*2+.5))
            report['alpha_behavior_gate_role'] = 'historical zero-home regression reference only; not a current-home hard gate'
            report['historical_reference'] = dict(role=report['alpha_behavior_gate_role'],
                threshold_deg=(alpha_max*2+.5).tolist(), observed_startup_deviation_deg=beta_max.tolist(),
                within_reference=report['alpha_behavior_gate'])
        report['arm_ground_clearance_gate'] = bool(min(ground) > .015 and not arm_contacts)
        response = evaluate_position_response(q,target_np,DT,home=label in ('hold','return_home'))
        safety = bool(not any(report['flags'].values()) and report['wheel_support']
                      and report['arm_ground_clearance_gate'])
        dynamic = bool(report['legacy_tracking_pass']) if not hold else True
        report['acceptance_v2'] = dict(schema_version=SCHEMA_VERSION, initialization=initialization_passed,
            reference_context=reference_context, safety_pass=safety, position_response=response,
            legacy_dynamic_tracking_pass=dynamic,
            threshold_source=REFERENCE_SOURCE, hold_peak_is_historical_metric_only=hold)
        report['tracking_pass'] = bool(response['passed'] and dynamic)
        report['kinematic_pass'] = bool(safety and report['tracking_pass'])
        report['pass'] = bool(initialization_passed and report['kinematic_pass']
                             and not report['log']['physx_errors'] and not report['log']['invalid_physics_lines'])
        report['metric_definitions']['current_acceptance'] = 'acceptance_v2: safety + sustained position-based settling + phase performance; legacy 1deg settling metric and startup peak are references'
        np.savez_compressed(MOBILE_MANIPULATOR_ROOT/f'generated/beta1_arm_{label}_trajectory.npz',
                            time_s=np.arange(len(q))*DT, q=q, dq=dq, root_xyz_quat_wxyz=root,
                            raw_physx_joint_vel=dq,
                            position_finite_difference_velocity=np.diff(q.astype(float),axis=0)/DT,
                            position_finite_difference_time_s=np.arange(1,len(q))*DT,
                            target=target_np, joint_names=ordered, wheel_contact=contacts, arm_mesh_min_z=ground)
        save(f'beta1_arm_{label}', report)
        results[label] = report
        print('BETA1_PHASE_RESULT', label, json.dumps({k: report[k] for k in (
            'pass', 'max_abs_roll_deg', 'max_abs_pitch_deg', 'max_joint_deviation_rad',
            'wheel_support', 'minimum_arm_collision_mesh_z_m', 'flags')}), flush=True)
        if not report['pass']:
            raise RuntimeError(f'{label} gate failed; later phases NOT RUN; no model/drive tuning')

    run_phase('hold', q0, hold=True)
    if not args.hold_only:
        # Joint2 +.15 pilot triggered ground contact during overshoot. Joint3's
        # upper limit .19198 leaves little overshoot margin. Joint1 safely tests +/- .15.
        positive = q0.clone(); positive[:, 0] += .15
        negative = q0.clone(); negative[:, 0] -= .15
        multi = q0 + torch.tensor([[.05, -.10, -.10, .05, .05, -.05]], device=robot.device)
        # Conservative geometric preflight at nominal settled root height, before any motion.
        # This screens ground proximity along interpolated poses, not self-collision/dynamic feasibility.
        urdf_joints = ET.parse(MOBILE_MANIPULATOR_ROOT/'generated/mobile_manipulator_v02.urdf').getroot().findall('joint')
        def predicted_min_z(q):
            positions = dict(zip(ARM_JOINT_NAMES, q))
            base = np.eye(4); base[2, 3] = -.000264
            transforms = {'base_footprint': base}
            pending = list(urdf_joints)
            while pending:
                progressed = False
                for j in list(pending):
                    parent = j.find('parent').get('link')
                    if parent not in transforms:
                        continue
                    origin = j.find('origin')
                    t = np.eye(4)
                    if origin is not None:
                        t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                        t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                    if j.get('type') != 'fixed':
                        axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                        motion = np.eye(4)
                        motion[:3, :3] = Rotation.from_rotvec(axis*positions.get(j.get('name'), 0.)).as_matrix()
                        t = t @ motion
                    transforms[j.find('child').get('link')] = transforms[parent] @ t
                    pending.remove(j); progressed = True
                assert progressed, 'URDF tree could not be traversed'
            return min(float((points @ transforms[robot.body_names[bi]][2, :3]
                              +transforms[robot.body_names[bi]][2, 3]).min()) for bi, points in collision_points)
        plan = [q0, positive, negative, multi, q0]
        clearances = []
        for start, end in zip(plan[:-1], plan[1:]):
            for f in np.linspace(0, 1, 21):
                q = arr(start*(1-f)+end*f)[0]
                assert np.all(q > limits[:, 0]+.05) and np.all(q < limits[:, 1]-.05)
                clearances.append(predicted_min_z(q))
        save('beta1_motion_preflight', dict(targets_rad=[arr(t)[0].tolist() for t in plan],
             single_joint='xarm_joint1', single_joint_offset_rad=.15,
             selection_reason='joint2 pilot reported transient gripper-ground contact; joint3 upper limit only .19198 rad',
             minimum_predicted_arm_mesh_z_m=min(clearances), limit_margin_rad=.05,
             assumption='URDF FK, gripper zero, nominal settled root height; sampled straight joint-space segments',
             pass_ground_screen=min(clearances) > .02))
        assert min(clearances) > .02, 'Planned motion too close to ground: stop without sending targets'
        run_phase('single_joint', positive)
        run_phase('reverse', negative)
        run_phase('multi_joint', multi)
        run_phase('return_home', q0)
    exit_status = 0
except BaseException:
    traceback.print_exc()
    print('BETA1_FAILED_STOP', flush=True)
finally:
    unchanged = asset_hashes() == source_audit['alpha_asset_sha256']
    summary = dict(pass_all_requested=exit_status == 0, alpha_assets_unchanged=unchanged,
                   schema_version=SCHEMA_VERSION, initialization_passed=initialization_passed,
                   reference_context=reference_context,
                   acceptance_source_sha256={p:hashlib.sha256((MOBILE_MANIPULATOR_ROOT/p).read_bytes()).hexdigest()
                       for p in ('tests/test_arm_position_control.py','tests/support/beta1_metrics.py',
                                 'tests/support/beta1_acceptance.py','tests/summarize_beta1.py')},
                   phases={k: v['pass'] for k, v in results.items()}, log=log_diagnostics(args.console_log))
    if not unchanged:
        exit_status = 1
        summary['pass_all_requested'] = False
    save('beta1_run_summary', summary)
    print('BETA1_RUN_SUMMARY', json.dumps(summary), flush=True)
    subscription = None
    if previous_contact_processing is not None:
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', previous_contact_processing)
    if sim is not None:
        sim.clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
    # Kit may terminate the process itself; summary and failure marker are authoritative too.
    app.close(wait_for_replicator=False)
sys.exit(exit_status)
