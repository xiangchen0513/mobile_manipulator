"""v0.2 C1/C2: test-only arm pose hold, runtime mass audit, no saved asset edits."""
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
import json
import xml.etree.ElementTree as ET
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mode', choices=['audit', 'C1', 'C2'], required=True)
parser.add_argument('--steps', type=int, default=1500)
parser.add_argument('--collisionfix', action='store_true', help='Test postprocessed merged collision variant')
parser.add_argument('--merged', action='store_true', help='Load the independent merged variant')
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device='cpu', rendering_mode='performance')
args = parser.parse_args()
if args.collisionfix:
    args.merged = True
variant = '_collisionfix' if args.collisionfix else ('_merged' if args.merged else '')
launcher = AppLauncher(args, width=640, height=480, multi_gpu=False)
app = launcher.app
import numpy as np
import isaaclab.sim as sim_utils
import omni.physics.tensors
from isaacsim.core.api.objects import GroundPlane
from pxr import Usd, UsdGeom, UsdPhysics


def array(x):
    return np.array(x, dtype=float, copy=True)


def rpy(q):
    # Physics tensors use quaternion xyzw; report radians.
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack((np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))), axis=-1)

try:
    if args.merged:
        from tools.model.validate_merged_usd import validate
        validation = validate(MOBILE_MANIPULATOR_ROOT, Usd.Stage.Open(str(MOBILE_MANIPULATOR_ROOT/f'assets/mobile_manipulator_v02{variant}.usd')),
                              'collisionfix_structure_validation_v02.json' if args.collisionfix else 'merge_fixed_frame_validation_v02.json',
                              'mobile_manipulator_v02_merged.usd' if args.collisionfix else 'mobile_manipulator_v02.usd')
        if not validation['pass']:
            raise RuntimeError('Merged structural validation failed: stop before PhysX audit/C1/C2')
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/120, device=args.device))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    GroundPlane('/World/Ground', size=10.0, z_position=0.0)
    light = sim_utils.DistantLightCfg(intensity=3000.0)
    light.func('/World/Light', light)
    cfg = sim_utils.UsdFileCfg(usd_path=str(MOBILE_MANIPULATOR_ROOT/f'assets/mobile_manipulator_v02{variant}.usd'))
    cfg.func('/World/Robot', cfg, translation=(0., 0., .03))
    prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
    roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1, [str(p.GetPath()) for p in roots]
    arm_names = [f'xarm_joint{i}' for i in range(1, 7)]
    drives = {}
    for p in prims:
        if p.GetName() in arm_names and p.IsA(UsdPhysics.Joint):
            d = UsdPhysics.DriveAPI.Get(p, 'angular')
            assert d, f'No drive on {p.GetPath()}'
            drives[p.GetName()] = {a.GetName(): str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith('drive:')}
            if args.mode == 'C2':
                d.GetStiffnessAttr().Set(0.)
                d.GetDampingAttr().Set(0.)
                d.GetMaxForceAttr().Set(0.)
    contact_events=[]
    current_step=[0]
    contact_subscription=None
    previous_contact_processing=None
    if args.collisionfix:
        from pxr import PhysxSchema, PhysicsSchemaTools
        import omni.physx
        import carb.settings
        previous_contact_processing=carb.settings.get_settings().get('/physics/disableContactProcessing')
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        PhysxSchema.PhysxContactReportAPI.Apply(roots[0]).CreateThresholdAttr(0.)
        def record_contact(headers, data):
            for h in headers:
                paths=[str(PhysicsSchemaTools.intToSdfPath(h.collider0)),str(PhysicsSchemaTools.intToSdfPath(h.collider1))]
                if any('/Ground' in p for p in paths):
                    contact_events.append(dict(step=current_step[0],colliders=paths,type=str(h.type),num_contact_points=int(h.num_contact_data)))
        contact_subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(record_contact)
    sim.reset()
    physics = omni.physics.tensors.create_simulation_view('numpy')
    physics.set_subspace_roots('/')
    robot = physics.create_articulation_view(str(roots[0].GetPath()))
    assert robot.count == 1
    body_names = list(robot.shared_metatype.link_names)
    dof_names = list(robot.shared_metatype.dof_names)
    masses = array(robot.get_masses())[0]
    urdf = json.loads((MOBILE_MANIPULATOR_ROOT/'generated/mass_audit_v02.json').read_text())
    declared = {r['link']: r['inertial']['mass_kg'] if r['inertial'] else None for r in urdf['links']}
    urdf_root = ET.parse(MOBILE_MANIPULATOR_ROOT/'generated/mobile_manipulator_v02.urdf').getroot()
    expected_dofs = {j.get('name') for j in urdf_root.findall('joint') if j.get('type') != 'fixed'}
    assert set(dof_names) == expected_dofs, (dof_names, sorted(expected_dofs))
    assert set(body_names) <= set(declared), body_names
    parents = {j.find('child').get('link'): (j.find('parent').get('link'), j.get('type')) for j in urdf_root.findall('joint')}
    groups = {n: [] for n in body_names}
    for link in declared:
        owner = link
        while owner not in groups:
            parent, joint_type = parents[owner]
            assert joint_type == 'fixed', f'Missing movable body: {owner}'
            owner = parent
        groups[owner].append(link)
    mass_rows = [dict(link=n, runtime_mass_kg=float(m), urdf_components=groups[n],
                      expected_aggregated_urdf_mass_kg=sum(declared[k] or 0 for k in groups[n]),
                      difference_kg=float(m)-sum(declared[k] or 0 for k in groups[n]),
                      components_without_inertial=[k for k in groups[n] if declared[k] is None])
                 for n, m in zip(body_names, masses)]
    mass_report = dict(urdf_declared_total_kg=urdf['summary']['A_total_mass_kg'],
                       physx_runtime_total_kg=float(masses.sum()), difference_from_measured_kg=float(masses.sum()-28.5),
                       mass_gate_pass=bool(abs(masses.sum()-28.5) <= .3),
                       runtime_body_count=len(body_names), runtime_body_names=body_names, runtime_dof_names=dof_names,
                       merge_fixed_joints=args.merged, bodies=mass_rows, articulation_root=str(roots[0].GetPath()), original_arm_drives=drives)
    (MOBILE_MANIPULATOR_ROOT/f'generated/usd_mass_audit_v02{variant}.json').write_text(json.dumps(mass_report, indent=2)+'\n')
    print('RUNTIME_MASS_AUDIT', json.dumps(mass_report), flush=True)
    if abs(masses.sum()-28.5) > .3:
        print('MASS_GATE_FAILED: C1/C2 not run; implicit frame masses require review.', flush=True)
        raise RuntimeError('Runtime mass discrepancy > 0.3 kg: stop and report source; do not compensate base mass.')
    if args.mode != 'audit':
        arm_indices = [dof_names.index(n) for n in arm_names]
        initial_q = array(robot.get_dof_positions())
        # C1 first uses existing imported drives unmodified. Only arm targets change.
        if args.mode == 'C1':
            targets = array(robot.get_dof_position_targets()).astype(np.float32)
            targets[:, arm_indices] = initial_q[:, arm_indices]
            robot.set_dof_position_targets(targets, np.array([0], dtype=np.int32))
        runtime_drive = {name: array(getter())[0, arm_indices].tolist() for name, getter in {
            'stiffness': robot.get_dof_stiffnesses, 'damping': robot.get_dof_dampings,
            'max_force': robot.get_dof_max_forces, 'position_target_rad': robot.get_dof_position_targets}.items()}
        if args.mode == 'C1':
            assert np.allclose(runtime_drive['position_target_rad'], initial_q[0, arm_indices], atol=1e-7)
        else:
            assert all(np.allclose(runtime_drive[k], 0) for k in ('stiffness', 'damping', 'max_force'))
        # Read-only geometry diagnostics; no contact API or physics changes.
        cache = UsdGeom.XformCache()
        from scipy.spatial.transform import Rotation
        from scipy.spatial import ConvexHull
        initial_links = array(robot.get_link_transforms())[0]
        collision_points = []
        for p in prims:
            if not p.IsA(UsdGeom.Mesh):
                continue
            collision_owner = p
            while collision_owner and not collision_owner.HasAPI(UsdPhysics.CollisionAPI):
                collision_owner = collision_owner.GetParent()
            if not collision_owner:
                continue
            owner = p
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if not owner or owner.GetName() not in body_names:
                continue
            bi = body_names.index(owner.GetName())
            if not owner.GetName().startswith('xarm_'):
                continue
            points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
            points = points[ConvexHull(points).vertices]
            matrix = np.asarray(cache.GetLocalToWorldTransform(p), dtype=float)
            world = points @ matrix[:3, :3] + matrix[3, :3]
            local = Rotation.from_quat(initial_links[bi, 3:]).inv().apply(world-initial_links[bi, :3])
            collision_points.append((str(p.GetPath()), bi, local))
        poses, joints, links = [], [], []
        def sample():
            poses.append(array(robot.get_root_transforms())[0])
            joints.append(array(robot.get_dof_positions())[0, arm_indices])
            links.append(array(robot.get_link_transforms())[0])
        sample()
        for step in range(args.steps):
            current_step[0]=step+1
            sim.step(render=False)
            sample()
            if not np.isfinite(poses[-1]).all() or not np.isfinite(joints[-1]).all():
                break
            if (step+1) % 300 == 0:
                print(f'{args.mode} STEP {step+1}', flush=True)
        poses, joints, links = map(np.asarray, (poses, joints, links))
        angles = np.unwrap(rpy(poses[:, 3:]), axis=0)
        tail_samples = min(601 if args.steps >= 600 else 121, len(poses))
        tail = slice(-tail_samples, None)
        xyz = poses[:, :3]
        # Exact support height for wheel cylinders from link poses.
        support_heights = []
        for name in ([] if args.merged else ['front_left_link', 'front_right_link', 'back_left_link', 'back_right_link']):
            t = links[:, body_names.index(name)]
            q = t[:, 3:]; x,y,z,w = q.T
            axis_z = 2*(y*z+w*x)  # local wheel y axis projected onto world z
            extent = .021*np.abs(axis_z) + .0753*np.sqrt(np.maximum(0,1-axis_z**2))
            support_heights.append(t[:,2]-extent)
        if args.merged:
            # Wheel transforms are fixed relative to root; reconstruct from validated frames.
            frame_rows = {f['frame']: f for f in validation['frames']}
            root_rot = Rotation.from_quat(poses[:,3:]).as_matrix()
            for name in ('front_left_link','front_right_link','back_left_link','back_right_link'):
                frame = frame_rows[name]['merged_transform']
                offset = np.asarray(frame['translation'])  # asset root is identity
                fq = frame['quaternion_wxyz']
                axis_local = Rotation.from_quat([fq[1],fq[2],fq[3],fq[0]]).apply([0,1,0])
                axis_z = np.einsum('ij,j->i',root_rot[:,2,:],axis_local)
                center_z = xyz[:,2] + np.einsum('ij,j->i',root_rot[:,2,:],offset)
                extent = .021*np.abs(axis_z)+.0753*np.sqrt(np.maximum(0,1-axis_z**2))
                support_heights.append(center_z-extent)
        ground_min = float(np.min(support_heights)) if support_heights else None
        arm_geometry = []
        for path, bi, local in collision_points:
            zs = Rotation.from_quat(links[:,bi,3:]).as_matrix()[:,2,:] @ local.T + links[:,bi,2,None]
            mins = np.min(zs,axis=1)
            arm_geometry.append(dict(path=path, initial_min_z_m=float(mins[0]),
                                     final_min_z_m=float(mins[-1]),minimum_z_m=float(mins.min()),
                                     first_within_3mm_of_ground_step=int(np.flatnonzero(mins<=.003)[0]) if np.any(mins<=.003) else None))
        max_roll, max_pitch = np.max(np.abs(angles[:, :2]), axis=0)
        late_translation = float(np.linalg.norm(xyz[-1,:2]-xyz[tail][0,:2]))
        late_rotation = float(np.max(np.abs(angles[-1]-angles[tail][0])))
        late_z_range = float(np.ptp(xyz[tail,2]))
        finite = bool(np.isfinite(poses).all() and np.isfinite(joints).all() and np.isfinite(links).all())
        flags = dict(nan_or_inf=not finite, tipped=bool(max(max_roll,max_pitch)>np.deg2rad(45)),
                     sustained_translation=bool(late_translation>.02), sustained_rotation=bool(late_rotation>np.deg2rad(3)),
                     persistent_bouncing=late_z_range>.02, gross_root_ground_penetration=bool(np.min(xyz[:,2]) < -.1),
                     wheel_ground_penetration=bool(ground_min is not None and ground_min<-.02),
                     flying=bool(np.max(xyz[:,2]-xyz[0,2])>.3))
        hold_ok = bool(np.max(np.abs(joints-joints[0]))<np.deg2rad(5))
        wheel_contacts=[e for e in contact_events if any(p.endswith('/cylinder') for p in e['colliders'])]
        report = dict(contact_events=contact_events,
                      settling_evaluation_window_s=(tail_samples-1)/120,
                      window_note="last_5s fields use last 1s for short (<600 step) smoke tests",
                      first_wheel_ground_contact_step=wheel_contacts[0]['step'] if wheel_contacts else None,
                      minimum_root_z_m=float(xyz[:,2].min()),
                      last_1s_root_z_change_m=float(xyz[-1,2]-xyz[max(0,len(xyz)-121),2]),
                      last_1s_z_range_m=float(np.ptp(xyz[-121:,2])),
                      runtime_arm_drive=runtime_drive, mode=args.mode, steps_completed=len(poses)-1, dt=1/120,
                      initial_root_xyz=xyz[0].tolist(), final_root_xyz=xyz[-1].tolist(),
                      initial_root_quaternion_xyzw=poses[0,3:].tolist(), final_root_quaternion_xyzw=poses[-1,3:].tolist(),
                      initial_rpy_deg=np.rad2deg(angles[0]).tolist(), final_rpy_deg=np.rad2deg(angles[-1]).tolist(),
                      max_abs_roll_deg=float(np.rad2deg(max_roll)),max_abs_pitch_deg=float(np.rad2deg(max_pitch)),
                      max_root_z_deviation_m=float(np.max(np.abs(xyz[:,2]-xyz[0,2]))),
                      last_5s_translation_m=late_translation,last_5s_rotation_deg=float(np.rad2deg(late_rotation)),
                      last_5s_z_range_m=late_z_range,minimum_wheel_collision_z_m=ground_min,
                      wheel_height_check_enabled=True,
                      arm_collision_geometry_heights=arm_geometry,
                      wheel_height_note="Merged wheel world poses reconstructed from validated fixed frames and runtime root poses; exact cylinder support height. Arm heights are geometric proximity, not contact-force measurement.",
                      arm_joints=[dict(name=n,initial_rad=float(joints[0,i]),final_rad=float(joints[-1,i]),max_deviation_rad=float(np.max(np.abs(joints[:,i]-joints[0,i])))) for i,n in enumerate(arm_names)],
                      arm_hold_effective=hold_ok if args.mode=='C1' else None,
                      flags=flags,kinematic_pass=not any(flags.values()) and (args.mode!='C1' or hold_ok),
                      note='PhysX errors must additionally be checked in process log. C1 uses test-only arm pose hold via existing USD drives; C2 zeros stiffness/damping/maxForce on six arm joints only. Gripper drives unchanged. No asset saved.',
                      original_arm_drives=drives)
        np.savez_compressed(MOBILE_MANIPULATOR_ROOT/f'generated/static_{args.mode}_v02{variant}_trajectory.npz', root=poses,arm_joints=joints,links=links,body_names=body_names)
        (MOBILE_MANIPULATOR_ROOT/f'generated/static_{args.mode}_v02{variant}.json').write_text(json.dumps(report, indent=2)+'\n')
        print('STATIC_RESULT', json.dumps(report), flush=True)
except BaseException:
    # Kit shutdown can terminate Python before a pending exception gets printed.
    import traceback
    traceback.print_exc()
    print('STATIC_CHECK_FAILED', flush=True)
    raise
finally:
    if 'previous_contact_processing' in globals() and previous_contact_processing is not None:
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',previous_contact_processing)
    if sim_utils.SimulationContext.instance() is not None:
        sim_utils.SimulationContext.instance().clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
    print('STATIC_APP_CLOSED', flush=True)
