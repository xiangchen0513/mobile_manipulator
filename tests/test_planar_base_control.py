"""Beta2 planar velocity acceptance, using unchanged beta1 robot/arm drives."""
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
import hashlib
import json
import traceback

from tools.diagnostics.audit_beta1_sources import asset_hashes


from tests.run_beta2_regression import protected_hashes


before_hashes = protected_hashes()
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--trial', required=True, choices=['zero', 'x_positive', 'x_negative', 'y_positive', 'y_negative', 'yaw_positive', 'yaw_negative', 'body_forward_90', 'combined', 'clamp'])
parser.add_argument('--output-dir', type=Path, default=MOBILE_MANIPULATOR_ROOT/'generated/engineering_hygiene/beta2')
parser.add_argument('--console-log', type=Path, default=MOBILE_MANIPULATOR_ROOT/'generated/beta2_base_control.log')
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device='cpu', rendering_mode='performance')
args = parser.parse_args()
if args.device != 'cpu':
    parser.error('Acceptance uses CPU physics')
launcher = AppLauncher(args, width=800, height=600, multi_gpu=False)
app = launcher.app

import carb.settings
import numpy as np
import omni.physx
import torch
from scipy.spatial.transform import Rotation
from isaacsim.core.api.objects import GroundPlane
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG, ARM_JOINT_NAMES
from mobile_manipulator.control import PlanarBaseController, apply_configured_arm_initial_state
from mobile_manipulator.config import BASE_COMMAND_LIMITS, CONFIGURATION_SOURCE
from mobile_manipulator.config import ARM_CONTROL_CFG, ARM_CONFIGURATION_SOURCE
from dataclasses import asdict
from tests.check_base_command_limits import check_command_limits
from mobile_manipulator.scene import configure_planar_support, audit_planar_support
from tests.support.beta1_metrics import WHEELS, log_diagnostics
from tests.support.beta2_metrics import summarize

DT = 1/120
sim = None
subscription = None
previous_contact_processing = None
args.output_dir.mkdir(parents=True, exist_ok=True)
results = {}
contact_audit = {}
ground_identities = {}
material_pairs_seen = set()
run_pass = False
failure = None
step_number = 0


def arr(t):
    return t.detach().cpu().numpy().copy() if isinstance(t, torch.Tensor) else np.asarray(t).copy()


def save(name, value):
    (args.output_dir/f'{name}.json').write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


try:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device='cpu'))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.set_camera_view([2, 2, 1.5], [0, 0, .3])
    GroundPlane('/World/Ground', size=10., z_position=0.)
    light = sim_utils.DistantLightCfg(intensity=3000.)
    light.func('/World/Light', light)
    robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
    prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
    roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1
    frames = {f['frame']: f for f in json.loads((MOBILE_MANIPULATOR_ROOT/'generated/merge_fixed_frame_validation_v02.json').read_text())['frames']}
    cache = UsdGeom.XformCache(); root_matrix = np.asarray(cache.GetLocalToWorldTransform(roots[0]))
    support_paths = {}
    for p in prims:
        if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI):
            relative = np.asarray(cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(root_matrix)
            matches = [w for w in WHEELS if np.allclose(relative[3, :3], frames[w]['merged_transform']['translation'], atol=1e-5)]
            assert len(matches) == 1
            support_paths[matches[0]] = str(p.GetPath())
    assert set(support_paths) == set(WHEELS)
    configure_planar_support(sim.stage, support_paths)
    contact_active = set(); active_pairs = set(); events = []
    previous_contact_processing = carb.settings.get_settings().get('/physics/disableContactProcessing')
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
    PhysxSchema.PhysxContactReportAPI.Apply(roots[0]).CreateThresholdAttr(0.)

    def on_contact(headers, data):
        for h in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0, h.collider1)]
            if not any('/Ground' in p for p in paths):
                continue
            for i, path in enumerate(paths):
                if '/Ground/' in path and h.num_contact_data > 0:
                    actor = (h.actor0, h.actor1)[i]
                    ground_identities[path] = dict(collider_id=int((h.collider0, h.collider1)[i]),
                        actor_id=int(actor), actor_path=str(PhysicsSchemaTools.intToSdfPath(actor)), stage_id=int(h.stage_id))
            kind = str(h.type)
            events.append(dict(step=step_number, paths=paths, type=kind, points=int(h.num_contact_data)))
            for w, path in support_paths.items():
                if path in paths:
                    ground = next(p for p in paths if '/Ground' in p)
                    pair = (w, ground)
                    if 'LOST' in kind:
                        active_pairs.discard(pair)
                    elif h.num_contact_data > 0:
                        active_pairs.add(pair)
            contact_active.clear()
            contact_active.update(w for w, _ in active_pairs)

    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    sim.reset(); robot.update(DT)
    contact_audit = audit_planar_support(sim.stage, support_paths)
    assert not robot.is_fixed_base and robot.num_bodies == 13 and robot.num_joints == 12
    ids, names = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
    assert names == ARM_JOINT_NAMES
    view = robot.root_physx_view  # read-only audit; all control writes use Articulation
    robot.set_joint_position_target(view.get_dof_position_targets().clone())
    robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
    initial_arm = apply_configured_arm_initial_state(robot, ARM_CONTROL_CFG)
    q0 = initial_arm.position
    assert initial_arm.joint_ids == ids
    home_joints = robot.data.joint_pos.clone()
    other_ids = [i for i in range(robot.num_joints) if i not in ids]
    alpha = json.loads((MOBILE_MANIPULATOR_ROOT/'generated/static_C1_v02_collisionfix.json').read_text())
    drives = {k: arr(fn())[0, ids].tolist() for k, fn in (
        ('stiffness', view.get_dof_stiffnesses), ('damping', view.get_dof_dampings), ('max_force', view.get_dof_max_forces))}
    assert all(np.allclose(v, alpha['runtime_arm_drive'][k]) for k, v in drives.items())
    mass = float(arr(view.get_masses())[0].sum(dtype=np.float64))
    assert abs(mass-28.5) < .3
    controller = PlanarBaseController(robot, cfg=BASE_COMMAND_LIMITS)
    save(args.trial+'_runtime_audit', dict(mass_kg=mass, body_names=robot.body_names, joint_names=robot.joint_names,
                                   arm_drives=drives, support_paths=support_paths, protected_hashes=before_hashes,
                                   command_limits=asdict(BASE_COMMAND_LIMITS), configuration_source=CONFIGURATION_SOURCE,
                                   arm_control_config=asdict(ARM_CONTROL_CFG), arm_configuration_source=ARM_CONFIGURATION_SOURCE,
                                   arm_initialization=initial_arm.verification, arm_initial_joint_pos_rad=list(ARM_CONTROL_CFG.initial_joint_pos)))

    # Test6: production and override configurations, software-only (no physics write).
    clamp_report = check_command_limits()
    save(args.trial+'_clamp', clamp_report)
    assert clamp_report['pass_test']

    def phase(label, command, steps, settling=False, allow_semantic_failure=False):
        global step_number
        event_start = len(events)
        start_step = step_number
        pose = lambda: np.r_[arr(robot.data.root_pos_w)[0], arr(robot.data.root_quat_w)[0]]
        data = dict(root_pose_wxyz=[pose()], arm_q=[arr(robot.data.joint_pos)[0, ids]],
                    command_body=[], clamped_body=[], target_world=[], before_root_velocity=[],
                    written_root_velocity=[], readback_before_physics=[], runtime_root_velocity=[], wheel_contact=[], normal_impulse=[], friction_impulse=[])
        for i in range(steps):
            if not app.is_running():
                raise RuntimeError('Simulation window closed before completion')
            before = robot.data.root_vel_w.clone()
            limited, velocity = controller.apply(command)
            assert torch.equal(velocity[:, 2:5], before[:, 2:5])
            readback = arr(view.get_root_velocities())[0]
            assert np.allclose(readback, arr(velocity)[0], atol=1e-6), 'Physics write/readback mismatch'
            robot.set_joint_position_target(q0, joint_ids=ids)
            robot.write_data_to_sim()
            step_number += 1
            sim.step(render=not args.headless); robot.update(DT)
            headers, points, anchors = omni.physx.get_physx_simulation_interface().get_full_contact_report()
            normal = 0.; tangent = 0.
            for h in headers:
                paths = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1)]
                if not any(p in support_paths.values() for p in paths) or not any('/Ground/' in p for p in paths):
                    continue
                for c in points[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                    impulse = np.asarray(c.impulse)
                    normal += float(abs(np.dot(impulse, np.asarray(c.normal)))) if impulse.ndim else float(abs(impulse))
                    material_pairs_seen.add(tuple(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (c.material0, c.material1)))
                for a in anchors[h.friction_anchors_offset:h.friction_anchors_offset+h.num_friction_anchors_data]:
                    tangent += float(np.linalg.norm(a.impulse))
            data['normal_impulse'].append(normal)
            data['friction_impulse'].append(tangent)
            data['command_body'].append(command)
            data['clamped_body'].append(arr(limited)[0])
            data['target_world'].append(arr(velocity)[0, [0, 1, 5]])
            data['before_root_velocity'].append(arr(before)[0])
            data['written_root_velocity'].append(arr(velocity)[0])
            data['readback_before_physics'].append(readback)
            data['runtime_root_velocity'].append(arr(robot.data.root_vel_w)[0])
            data['root_pose_wxyz'].append(pose())
            data['arm_q'].append(arr(robot.data.joint_pos)[0, ids])
            data['wheel_contact'].append([w in contact_active for w in WHEELS])
            if not all(np.isfinite(data[k][-1]).all() for k in ('root_pose_wxyz', 'arm_q', 'runtime_root_velocity')):
                np.savez_compressed(args.output_dir/f'beta2_{label}_trajectory.npz', **data)
                raise RuntimeError(f'{label}: NaN/Inf; stop')
            angle = Rotation.from_quat(data['root_pose_wxyz'][-1][[4, 5, 6, 3]]).as_euler('xyz')
            if np.abs(angle[:2]).max() > np.deg2rad(45):
                break
        data = {k: np.asarray(v) for k, v in data.items()}
        report = summarize(data, DT, frames, arr(q0)[0], settling=settling)
        report.update(name=label, global_start_step=start_step, command_body=command,
                      contact_events=events[event_start:], log=log_diagnostics(args.console_log))
        actual_body = np.asarray(report['mean_actual_body_planar_velocity'])
        cmd = np.asarray(command)
        if not np.any(cmd):
            semantic_pass = report['last_1s_xy_displacement_m'] < .02 and abs(report['yaw_change_rad']) < np.deg2rad(3)
        else:
            moving = np.abs(cmd) > 1e-6
            ratios = actual_body[moving]/cmd[moving]
            report['actual_to_command_ratio'] = ratios.tolist()
            semantic_pass = bool(np.all(np.abs(actual_body-cmd) < np.array([.005, .005, .008])))
            report['velocity_gate_note'] = 'Nominal-model gate: mean component errors <[.005 m/s,.005 m/s,.008 rad/s]; not real-world accuracy.'
        if label == 'body_forward_90':
            delta = report['displacement_world_m']
            semantic_pass &= delta[1] > .2 and abs(delta[0]) < .05
        if label.startswith('yaw_') and not settling and not label.endswith('_stop'):
            semantic_pass &= abs(report['yaw_change_rad']-command[2]*steps*DT) < .02
            semantic_pass &= report['xy_displacement_m'] < .02
        if label in ('x_positive', 'x_negative', 'y_positive', 'y_negative'):
            axis = 0 if label.startswith('x_') else 1
            semantic_pass &= abs(report['displacement_world_m'][1-axis]) < .01
            semantic_pass &= abs(report['yaw_change_rad']) < .02
        report['average_normal_impulse_Ns'] = float(data['normal_impulse'][-120:].mean())
        report['max_friction_anchor_impulse_Ns'] = float(data['friction_impulse'].max())
        report['pre_step_wz_mean'] = float(data['readback_before_physics'][:, 5].mean())
        report['post_step_wz_range'] = [float(data['runtime_root_velocity'][:, 5].min()), float(data['runtime_root_velocity'][:, 5].max())]
        support_pass = (all(v == 1. for v in report['wheel_contact_fraction'])
                        and abs(report['average_normal_impulse_Ns']-mass*9.81*DT) < .05
                        and report['max_friction_anchor_impulse_Ns'] < 1e-9)
        report['normal_only_support_pass'] = bool(support_pass)
        report['semantic_pass'] = bool(semantic_pass)
        report['max_write_readback_error'] = float(np.max(np.abs(data['readback_before_physics']-data['written_root_velocity'])))
        report['console_log_file'] = str(args.console_log)
        report['pass'] = bool(report['physical_pass'] and support_pass and semantic_pass and not report['log']['physx_errors'] and not report['log']['invalid_physics_lines'])
        np.savez_compressed(args.output_dir/f'beta2_{label}_trajectory.npz', **data, dt_s=DT)
        save(f'beta2_{label}', report); results[label] = report
        print('BETA2_PHASE', label, json.dumps({k: report[k] for k in (
            'pass', 'mean_actual_body_planar_velocity', 'displacement_world_m', 'max_abs_roll_deg',
            'max_abs_pitch_deg', 'wheel_support', 'flags')}), flush=True)
        if not report['pass'] and (not allow_semantic_failure or not report['physical_pass']
                                   or report['log']['physx_errors'] or report['log']['invalid_physics_lines']):
            raise RuntimeError(f'{label} failed: stop; unchanged model/friction/drives; later physical tests NOT RUN')
        return report

    def reset_trial(label, yaw=0.):
        # Test setup only, never used to constrain motion during a measured phase.
        state = robot.data.default_root_state.clone()
        state[:, 3:7] = torch.tensor([np.cos(yaw/2), 0., 0., np.sin(yaw/2)], dtype=state.dtype, device=robot.device)
        robot.write_root_pose_to_sim(state[:, :7])
        robot.write_root_velocity_to_sim(state[:, 7:])
        robot.write_joint_state_to_sim(home_joints[:,other_ids], torch.zeros_like(home_joints[:,other_ids]), joint_ids=other_ids)
        robot.reset()
        apply_configured_arm_initial_state(robot, ARM_CONTROL_CFG)
        robot.update(DT)
        contact_active.clear(); active_pairs.clear()
        phase(label+'_settle', [0., 0., 0.], 240, settling=True)

    if args.trial == 'zero':
        phase('zero', [0., 0., 0.], 600, settling=True)
    elif args.trial == 'clamp':
        phase('clamp_settle', [0., 0., 0.], 240, settling=True)
    else:
        reset_trial(args.trial)
        if args.trial == 'body_forward_90':
            # Achieve ~90deg by commanding yaw, without teleporting the orientation.
            phase('body_turn_90', [0., 0., .4], round((np.pi/2)/(.4*DT)))
            phase('body_turn_stop', [0., 0., 0.], 120)
            yaw = Rotation.from_quat(arr(robot.data.root_quat_w)[0, [1,2,3,0]]).as_euler('xyz')[2]
            assert abs(yaw-np.pi/2) < .02, yaw
        commands = dict(x_positive=[.2,0.,0.], x_negative=[-.2,0.,0.],
                        y_positive=[0.,.2,0.], y_negative=[0.,-.2,0.],
                        yaw_positive=[0.,0.,.4], yaw_negative=[0.,0.,-.4],
                        body_forward_90=[.2,0.,0.], combined=[.15,.10,.25])
        phase(args.trial, commands[args.trial], 360 if args.trial == 'combined' else 240)
        phase(args.trial+'_stop', [0.,0.,0.], 240)
    contact_audit['ground_contact_identities'] = ground_identities
    contact_audit['physical_ground_collider_count'] = len(ground_identities)
    contact_audit['contact_material_pairs'] = sorted(material_pairs_seen)
    contact_audit['articulation_shape_material_values'] = arr(view.get_material_properties()).tolist()
    expected_ground = [g['path'] for g in contact_audit['ground_colliders'] if g['collisionEnabled']]
    assert sorted(ground_identities) == expected_ground
    expected_materials = {p['wheel_material']['path'] for p in contact_audit['effective_pairs']} | {p['ground_material']['path'] for p in contact_audit['effective_pairs']}
    assert material_pairs_seen and all(set(pair) == expected_materials for pair in material_pairs_seen)
    contact_audit['pass_test'] = True
    run_pass = all(r['pass'] for r in results.values())
    if not run_pass:
        failure = 'Characterization completed, but one or more motion semantics gates failed; no model/friction compensation applied.'
except BaseException as exc:
    failure = str(exc); traceback.print_exc(); print('BETA2_FAILED_STOP', failure, flush=True)
finally:
    unchanged = protected_hashes() == before_hashes
    acceptance = dict(pass_test=run_pass and unchanged, protected_assets_and_beta1_unchanged=unchanged,
                      failure=failure, phases={k: v['pass'] for k, v in results.items()},
                      log=log_diagnostics(args.console_log), full_log_review_pending=True,
                      model='Nominal ideal planar velocity controller; not real-base identification')
    acceptance.update(trial=args.trial, contact_audit=contact_audit, protected_hashes=before_hashes)
    save(args.trial+'_result', acceptance)
    print('BETA2_ACCEPTANCE', json.dumps(acceptance), flush=True)
    subscription = None
    if previous_contact_processing is not None:
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', previous_contact_processing)
    if sim is not None:
        sim.clear_all_callbacks(); sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)

if not (run_pass and unchanged):
    sys.exit(1)
