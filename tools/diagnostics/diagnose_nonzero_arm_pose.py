"""Read-only-asset diagnostic: existing initialization vs explicitly applied configured pose.

Not a regression or a production fix. Only this isolated process writes the
configured joint state through Lab's documented reset API; saves no USD layers.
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

import json
import math
import traceback
import itertools
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply-helper', action='store_true', help='Validate the formal runtime initialization helper')
args = parser.parse_args()

OUT = MOBILE_MANIPULATOR_ROOT/'generated/nonzero_arm_diagnostic'
OUT.mkdir(parents=True, exist_ok=True)
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device='cpu', rendering_mode='performance', multi_gpu=False).app

import numpy as np
import torch
import carb.settings
import omni.physx
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog
from isaacsim.core.api.objects import GroundPlane
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG, ARM_JOINT_NAMES
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.scene import configure_planar_support, audit_planar_support
from mobile_manipulator.control import PlanarBaseController
from mobile_manipulator.control import apply_configured_arm_initial_state
from mobile_manipulator.control.arm_state import verify_arm_state

if args.apply_helper:
    OUT = MOBILE_MANIPULATOR_ROOT/'generated/arm_initialization_fix/initialization_smoke'
    OUT.mkdir(parents=True, exist_ok=True)

DT = 1/120
report = {}
sim = None
subscription = None
step = 0
contacts = {}


def arr(t):
    return t.detach().cpu().numpy().copy()


try:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device='cpu'))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    GroundPlane('/World/Ground', size=10., z_position=0.)
    robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
    prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
    root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    wheels = {f'support_{i}': str(p.GetPath()) for i,p in enumerate(
        p for p in prims if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI))}
    assert len(wheels) == 4
    configure_planar_support(sim.stage, wheels)
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
    PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
    report['self_collision_enabled'] = PhysxSchema.PhysxArticulationAPI(root).GetEnabledSelfCollisionsAttr().Get()

    def on_contact(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            paths = sorted(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1))
            row = contacts.setdefault('|'.join(paths), dict(colliders=paths, first_step=step, last_step=step,
                                                          samples=0, minimum_separation_m=0.))
            row['last_step'] = step
            row['samples'] += int(h.num_contact_data)
            for index in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                d = data[index]
                row['minimum_separation_m'] = min(row['minimum_separation_m'], float(d.separation))

    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    sim.reset(); robot.update(DT)
    ids, names = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
    assert names == list(ARM_CONTROL_CFG.joint_names)
    configured = list(ARM_CONTROL_CFG.initial_joint_pos)
    actual = arr(robot.data.joint_pos)[0,ids].tolist()
    defaults = arr(robot.data.default_joint_pos)[0,ids].tolist()
    report['existing_initialization'] = dict(joint_names=robot.joint_names, ordered_arm_names=names,
        resolved_indices=ids, configured_rad=configured, default_buffer_rad=defaults, actual_after_sim_reset_rad=actual,
        strict_default_list_equality=defaults == configured,
        float32_rounding_error_rad=(np.array(defaults)-configured).tolist(),
        authored_drive_target_rad=arr(robot.root_physx_view.get_dof_position_targets())[0,ids].tolist())
    try:
        verify_arm_state(torch.tensor(actual), torch.tensor(configured))
    except Exception:
        report['existing_initialization']['resolver_exception'] = traceback.format_exc()
        if not args.apply_helper:
            print(report['existing_initialization']['resolver_exception'], flush=True)
    print('EXISTING_INIT', json.dumps(report['existing_initialization']), flush=True)
    limits = arr(robot.data.joint_pos_limits)[0,ids]
    usd_limits = {}
    for p in prims:
        if p.GetName() in names and p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            usd_limits[p.GetName()] = [j.GetLowerLimitAttr().Get(),j.GetUpperLimitAttr().Get()]
    report['joint_limits'] = [dict(joint=n, q_rad=q, q_deg=math.degrees(q), lower_rad=float(lo), upper_rad=float(hi),
        margin_rad=float(min(q-lo,hi-q)), within=bool(lo<=q<=hi), usd_limits_deg=usd_limits[n])
        for n,q,(lo,hi) in zip(names,configured,limits)]
    assert all(r['within'] for r in report['joint_limits'])
    # Cache collision vertices relative to rigid owners before changing runtime pose.
    cache = UsdGeom.XformCache()
    geometries = []
    for p in prims:
        if '/collisions/' not in str(p.GetPath()):
            continue
        if p.IsA(UsdGeom.Mesh):
            pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
            pts = pts[ConvexHull(pts).vertices]
        elif p.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(p).GetSizeAttr().Get())/2
            pts = np.array(list(itertools.product((-half,half),repeat=3)))
        else:
            continue
        owner = p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner or owner.GetName() not in robot.body_names:
            continue
        m = np.asarray(cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(owner)))
        geometries.append(dict(path=str(p.GetPath()), owner=owner.GetName(), body=robot.body_names.index(owner.GetName()),
                               points=pts@m[:3,:3]+m[3,:3]))

    def world_geometry():
        poses = arr(robot.data.body_state_w)[0,:,:7]
        result = []
        for g in geometries:
            pose = poses[g['body']]
            pts = g['points']@Rotation.from_quat(pose[[4,5,6,3]]).as_matrix().T+pose[:3]
            result.append((g,pts))
        return result

    def geometry_snapshot():
        rows = world_geometry()
        arm = [(g,p) for g,p in rows if g['owner'].startswith('xarm_')]
        gripper = [(g,p) for g,p in arm if any(s in g['owner'] for s in ('gripper','finger','knuckle'))]
        base = [(g,p) for g,p in rows if not g['owner'].startswith('xarm_')]
        intersections = []
        for ga,a in arm:
            for gb,b in base:
                if np.any(np.minimum(a.max(0),b.max(0))-np.maximum(a.min(0),b.min(0)) <= 0):
                    continue
                eq = np.vstack((ConvexHull(a).equations,ConvexHull(b).equations))
                fit = linprog([0,0,0,-1], A_ub=np.c_[eq[:,:3],np.ones(len(eq))],b_ub=-eq[:,3],
                              bounds=[(None,None)]*3+[(0,None)],method='highs')
                if fit.success and fit.x[3] > 1e-6:
                    intersections.append(dict(colliders=[ga['path'],gb['path']],convex_hull_overlap_radius_m=float(fit.x[3])))
        poses = arr(robot.data.body_state_w)[0,:,:7]
        return dict(arm_mesh_lowest_z_m=min(float(p[:,2].min()) for _,p in arm),
                    gripper_mesh_lowest_z_m=min(float(p[:,2].min()) for _,p in gripper),
                    arm_chassis_convex_hull_overlaps=intersections,
                    body_poses_world={n:poses[i].tolist() for i,n in enumerate(robot.body_names) if n.startswith('xarm_')},
                    geometry_note='Collision mesh vertices, with convex-hull overlap screen; not cooked-shape/self-contact proof.')

    # Diagnostic-only counterfactual: actually apply the configured pose with the
    # official Lab reset pattern, then test holding it without modifying the demo.
    root_state = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(root_state[:,:7]); robot.write_root_velocity_to_sim(root_state[:,7:])
    joint_pos = robot.data.default_joint_pos.clone()
    if not args.apply_helper:
        robot.write_joint_state_to_sim(joint_pos, robot.data.default_joint_vel.clone())
    robot.reset(); robot.update(DT)
    hold = joint_pos[:,ids].clone()
    robot.set_joint_position_target(joint_pos)
    robot.set_joint_velocity_target(robot.data.default_joint_vel.clone())
    if args.apply_helper:
        applied = apply_configured_arm_initial_state(robot, ARM_CONTROL_CFG)
        hold = applied.position
        report['formal_helper_verification'] = applied.verification
        print('FORMAL_INITIALIZATION_PASS', json.dumps(applied.verification), flush=True)
    else:
        robot.write_data_to_sim()
    report['explicit_pose_applied'] = dict(joint_rad=arr(robot.data.joint_pos)[0,ids].tolist(),
        hold_target_rad=arr(robot.root_physx_view.get_dof_position_targets())[0,ids].tolist(),
        configured_float32_rad=arr(hold)[0].tolist())
    report['initial_geometry'] = geometry_snapshot()
    controller = PlanarBaseController(robot)
    samples = []
    for step in range(1,601):
        controller.apply([0.,0.,0.])
        robot.set_joint_position_target(hold,joint_ids=ids)
        robot.write_data_to_sim(); sim.step(render=False); robot.update(DT)
        state = arr(robot.data.root_state_w)[0]
        q = arr(robot.data.joint_pos)[0,ids]
        assert np.isfinite(state).all() and np.isfinite(q).all()
        geometry = world_geometry()
        arm_min = min(float(p[:,2].min()) for g,p in geometry if g['owner'].startswith('xarm_'))
        grip_min = min(float(p[:,2].min()) for g,p in geometry if any(s in g['owner'] for s in ('gripper','finger','knuckle')))
        samples.append(dict(step=step,root=state.tolist(),joint_pos=q.tolist(),
            error=(q-arr(hold)[0]).tolist(),arm_min_z=arm_min,gripper_min_z=grip_min))
        if step == 1:
            report['first_step_geometry'] = geometry_snapshot()
        if step%120 == 0:
            print('POSE_HOLD',json.dumps(samples[-1]),flush=True)
    report['final_geometry'] = geometry_snapshot()
    report['contacts'] = list(contacts.values())
    report['support_audit'] = audit_planar_support(sim.stage,wheels)
    rpy = Rotation.from_quat(np.array([s['root'][3:7] for s in samples])[:,[1,2,3,0]]).as_euler('xyz')
    report['summary'] = dict(completed_steps=len(samples),finite=True,
        max_joint_error_deg=np.rad2deg(np.max(np.abs([s['error'] for s in samples]),axis=0)).tolist(),
        max_roll_pitch_deg=np.rad2deg(np.abs(rpy[:,:2]).max(0)).tolist(),
        root_z_range_m=[min(s['root'][2] for s in samples),max(s['root'][2] for s in samples)],
        minimum_arm_z_m=min(s['arm_min_z'] for s in samples),minimum_gripper_z_m=min(s['gripper_min_z'] for s in samples),
        final=samples[-1])
    (OUT/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    print('HEADLESS_POSE_COMPLETE',json.dumps(report['summary']),flush=True)
except Exception:
    report['exception'] = traceback.format_exc()
    traceback.print_exc(); sys.stderr.flush()
    raise
finally:
    (OUT/'headless_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    subscription = None
    if sim is not None:
        sim.clear_all_callbacks(); sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
