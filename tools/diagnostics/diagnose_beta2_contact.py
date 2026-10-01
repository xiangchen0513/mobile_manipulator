"""Runtime-only contact diagnostic; never saves or edits the production asset/controller."""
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
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--ground', choices=['original', 'single'], default='original')
parser.add_argument('--friction', choices=['original', 'zero', 'low'], default='original')
parser.add_argument('--audit-only', action='store_true')
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device='cpu', rendering_mode='performance')
args = parser.parse_args()
if args.device != 'cpu':
    parser.error('Historical get_full_contact_report experiment requires --device cpu; '
                 'current CUDA contact regression uses the GUI runtime collision check')
label = f'{args.ground}_{args.friction}'
OUT = MOBILE_MANIPULATOR_ROOT/'generated/beta2_contact'
OUT.mkdir(exist_ok=True)
hashes = asset_hashes()
for f in ('mobile_manipulator/control/planar_base.py', 'mobile_manipulator/assets/mobile_manipulator_cfg.py'):
    hashes[f] = hashlib.sha256((MOBILE_MANIPULATOR_ROOT/f).read_bytes()).hexdigest()
launcher = AppLauncher(args, width=640, height=480, multi_gpu=False)
app = launcher.app

import carb.settings
import numpy as np
import torch
import omni.physx
import omni.physics.tensors
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from isaacsim.core.api.objects import GroundPlane
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG, ARM_JOINT_NAMES
from mobile_manipulator.control import PlanarBaseController, PlanarBaseControllerCfg
from tests.support.beta1_metrics import WHEELS
from tests.support.beta2_metrics import summarize

sim = None
results = {}
audit = {}
error = None
DT = 1/120


def arr(t):
    return t.detach().cpu().numpy().copy() if isinstance(t, torch.Tensor) else np.asarray(t).copy()


def save(name, data):
    (OUT/f'{label}_{name}.json').write_text(json.dumps(data, indent=2, default=str)+'\n')


def material_info(prim):
    material, rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
    if not material or not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        # PhysX uses the scene default material when no physics material is bound.
        scene = next(p for p in sim.stage.Traverse() if p.IsA(UsdPhysics.Scene))
        targets = scene.GetRelationship('material:binding:physics').GetTargets()
        if targets:
            material = UsdShade.Material.Get(sim.stage, targets[0])
            rel = None
    if not material:
        return dict(binding=None, unresolved=True)
    p = material.GetPrim(); api = UsdPhysics.MaterialAPI(p); px = PhysxSchema.PhysxMaterialAPI(p)
    return dict(binding=str(p.GetPath()), direct_binding=str(rel.GetPath()) if rel else None,
                static_friction=api.GetStaticFrictionAttr().Get(), dynamic_friction=api.GetDynamicFrictionAttr().Get(),
                restitution=api.GetRestitutionAttr().Get(), friction_combine=px.GetFrictionCombineModeAttr().Get() or 'average',
                restitution_combine=px.GetRestitutionCombineModeAttr().Get() or 'average',
                attributes={a.GetName(): dict(value=str(a.Get()), authored=a.HasAuthoredValueOpinion()) for a in p.GetAttributes() if 'physics:' in a.GetName() or 'physxMaterial:' in a.GetName()})


def schema(prim):
    owner = prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
        owner = owner.GetParent()
    return dict(path=str(prim.GetPath()), type=prim.GetTypeName(), schemas=prim.GetAppliedSchemas(),
                collision_api=prim.HasAPI(UsdPhysics.CollisionAPI),
                physx_collision_api=prim.HasAPI(PhysxSchema.PhysxCollisionAPI),
                collision_enabled=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() if prim.HasAPI(UsdPhysics.CollisionAPI) else None,
                rigid_body_api=prim.HasAPI(UsdPhysics.RigidBodyAPI),
                usd_rigid_owner=str(owner.GetPath()) if owner else 'implicit static actor',
                world_transform=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).tolist() if prim.IsA(UsdGeom.Xformable) else None,
                material=material_info(prim))


try:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device, enable_scene_query_support=True))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    GroundPlane('/World/Ground', size=10., z_position=0.)
    robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
    prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
    root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    frames = {f['frame']: f for f in json.loads((MOBILE_MANIPULATOR_ROOT/'generated/merge_fixed_frame_validation_v02.json').read_text())['frames']}
    cache = UsdGeom.XformCache(); root_transform = np.asarray(cache.GetLocalToWorldTransform(root))
    wheels = {}
    for p in prims:
        if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI):
            pos = (np.asarray(cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(root_transform))[3, :3]
            match = [w for w in WHEELS if np.allclose(pos, frames[w]['merged_transform']['translation'], atol=1e-5)]
            assert len(match) == 1
            wheels[match[0]] = p
    assert len(wheels) == 4
    audit['ground_before'] = [schema(p) for p in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Ground'))]
    audit['wheels_before'] = {w: schema(p) for w, p in wheels.items()}
    if args.ground == 'single':
        # Keep the native infinite Plane, disable only the coincident ground mesh in this scene.
        p = sim.stage.GetPrimAtPath('/World/Ground/geom')
        assert p.HasAPI(UsdPhysics.CollisionAPI)
        UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
    if args.friction != 'original':
        mu = 0. if args.friction == 'zero' else .05
        for w, p in wheels.items():
            original = material_info(p)
            assert not original.get('unresolved'), 'Resolve original material before override'
            mat = UsdShade.Material.Define(sim.stage, f'/World/DiagnosticMaterials/{w}')
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(mu); api.CreateDynamicFrictionAttr(mu)
            api.CreateRestitutionAttr(original['restitution'])
            px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            # Wheel-only MIN ensures effective pair friction is zero/.05, even with nonzero ground.
            px.CreateFrictionCombineModeAttr('min')
            px.CreateRestitutionCombineModeAttr(original['restitution_combine'])
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, bindingStrength='strongerThanDescendants', materialPurpose='physics')
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
    PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
    sim.reset(); robot.update(DT)
    ids, names = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
    assert names == ARM_JOINT_NAMES
    view = robot.root_physx_view
    q0 = robot.data.joint_pos[:, ids].clone(); all_q0 = robot.data.joint_pos.clone()
    robot.set_joint_position_target(view.get_dof_position_targets().clone())
    robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
    controller = PlanarBaseController(robot, PlanarBaseControllerCfg(max_vx=.2, max_vy=.2, max_wz=.4))
    unit = omni.physx.get_physxunittests_interface()
    audit['runtime_stats'] = unit.get_physics_stats()
    audit['ground_after'] = [schema(p) for p in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Ground'))]
    audit['wheels_after'] = {w: schema(p) for w, p in wheels.items()}
    audit['runtime_material_paths'] = {str(p.GetPath()): unit.get_materials_paths(str(p.GetPath())) for p in list(wheels.values())+[p for p in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Ground')) if p.HasAPI(UsdPhysics.CollisionAPI)]}
    audit['articulation_shape_material_values'] = arr(view.get_material_properties()).tolist()
    audit['mass_kg'] = float(arr(view.get_masses()).sum(dtype=np.float64))
    assert abs(audit['mass_kg']-28.5) < .3
    # Runtime ray query hits, not just authored schema. Far from robot to isolate ground shapes.
    hits = []
    omni.physx.get_physx_scene_query_interface().raycast_all((2., 2., 1.), (0., 0., -1.), 2., lambda hit: (hits.append(dict(hit)) or True))
    audit['ground_runtime_raycast_hits'] = hits
    audit['physx_inspection_methods'] = [x for x in dir(omni.physx.get_physx_interface()) if any(k in x for k in ('object', 'material', 'shape'))]
    save('audit', audit)
    print('CONTACT_AUDIT', label, json.dumps(audit, default=str), flush=True)
    interface = omni.physx.get_physx_simulation_interface()
    active_pairs = set()

    def contacts():
        headers, points, anchors = interface.get_full_contact_report()
        rows = []; normal_total = 0.; friction_total = 0.
        for h in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0, h.collider1)]
            if not any('/Ground' in p for p in paths):
                continue
            selected = [w for w, p in wheels.items() if str(p.GetPath()) in paths]
            if not selected:
                continue
            w = selected[0]; ground = next(p for p in paths if '/Ground' in p)
            if 'LOST' in str(h.type):
                active_pairs.discard((w, ground))
            elif h.num_contact_data:
                active_pairs.add((w, ground))
            cp = []; fa = []
            for c in points[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                impulse = np.asarray(c.impulse); normal = np.asarray(c.normal)
                ni = float(abs(np.dot(impulse, normal))) if impulse.ndim else float(abs(impulse))
                normal_total += ni
                cp.append(dict(position=list(c.position), normal=list(c.normal), impulse=impulse.tolist(),
                               separation=c.separation, material_ids=[int(c.material0), int(c.material1)],
                               material_paths=[str(PhysicsSchemaTools.intToSdfPath(x)) for x in (c.material0, c.material1)], normal_impulse=ni))
            for a in anchors[h.friction_anchors_offset:h.friction_anchors_offset+h.num_friction_anchors_data]:
                impulse = np.asarray(a.impulse); friction_total += float(np.linalg.norm(impulse))
                fa.append(dict(position=list(a.position), impulse=impulse.tolist()))
            rows.append(dict(wheel=w, ground=ground, collider_paths=paths,
                             collider_ids=[int(h.collider0), int(h.collider1)], actor_ids=[int(h.actor0), int(h.actor1)],
                             actor_paths=[str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0, h.actor1)],
                             stage_id=h.stage_id, type=str(h.type), points=cp, friction_anchors=fa))
        return rows, normal_total, friction_total

    def phase(name, cmd, steps, settling=False):
        pose = lambda: np.r_[arr(robot.data.root_pos_w)[0], arr(robot.data.root_quat_w)[0]]
        d = dict(root_pose_wxyz=[pose()], arm_q=[arr(robot.data.joint_pos)[0, ids]],
                 command_body=[], clamped_body=[], target_world=[], before_root_velocity=[], written_root_velocity=[],
                 runtime_root_velocity=[], wheel_contact=[], normal_impulse=[], friction_impulse=[], pre_step_readback=[])
        reports = []
        for step in range(steps):
            pre = robot.data.root_vel_w.clone(); limited, velocity = controller.apply(cmd)
            readback = arr(view.get_root_velocities())[0]
            robot.set_joint_position_target(q0, joint_ids=ids); robot.write_data_to_sim()
            sim.step(render=False); robot.update(DT)
            cr, ni, fi = contacts(); reports.append(dict(step=step+1, pairs=cr))
            for k, v in dict(command_body=cmd, clamped_body=arr(limited)[0], target_world=arr(velocity)[0, [0, 1, 5]],
                             before_root_velocity=arr(pre)[0], written_root_velocity=arr(velocity)[0], pre_step_readback=readback,
                             runtime_root_velocity=arr(robot.data.root_vel_w)[0], normal_impulse=ni, friction_impulse=fi,
                             wheel_contact=[any(pair[0] == w for pair in active_pairs) for w in WHEELS],
                             root_pose_wxyz=pose(), arm_q=arr(robot.data.joint_pos)[0, ids]).items():d[k].append(v)
        d = {k: np.asarray(v) for k, v in d.items()}
        report = summarize(d, DT, frames, arr(q0)[0], settling=settling)
        report.update(command=cmd, average_normal_impulse_Ns=float(d['normal_impulse'].mean()),
                      average_friction_anchor_impulse_Ns=float(d['friction_impulse'].mean()),
                      pre_step_wz_mean=float(d['pre_step_readback'][:, 5].mean()), contact_reports=reports,
                      slip_state='No explicit static/sliding flag in contact report; friction anchors and velocity are evidence only.')
        np.savez_compressed(OUT/f'{label}_{name}_trajectory.npz', **d)
        save(name, report); results[name] = {k: v for k, v in report.items() if k != 'contact_reports'}
        print('CONTACT_PHASE', label, name, report['physical_pass'], report['mean_actual_body_planar_velocity'], report['yaw_change_rad'], flush=True)
        assert report['physical_pass'], f'{label}/{name}: support or numerical gate failed'
        return report

    def reset():
        state = robot.data.default_root_state.clone()
        robot.write_root_pose_to_sim(state[:, :7]); robot.write_root_velocity_to_sim(state[:, 7:])
        robot.write_joint_state_to_sim(all_q0, torch.zeros_like(all_q0)); robot.reset(); robot.update(DT)
        active_pairs.clear()

    phase('settle', [0., 0., 0.], 240, settling=True)
    if not args.audit_only:
        positive = phase('yaw_positive', [0., 0., .4], 240)
        reset(); phase('settle_negative', [0., 0., 0.], 240, settling=True)
        negative = phase('yaw_negative', [0., 0., -.4], 240)
        yaw_ok = positive['mean_actual_body_planar_velocity'][2] > .2 and negative['mean_actual_body_planar_velocity'][2] < -.2
        audit['yaw_recovered'] = yaw_ok
        if args.friction == 'zero' and not yaw_ok:
            raise RuntimeError('Effective zero wheel friction did NOT restore yaw: stop, no further friction tuning')
        if yaw_ok or args.friction == 'original':
            motions = [('combined', [.15, .10, .25], 360)]
            if yaw_ok and args.friction != 'original':
                motions = [('x_positive', [.2, 0., 0.], 240), ('x_negative', [-.2, 0., 0.], 240),
                           ('y_positive', [0., .2, 0.], 240), ('y_negative', [0., -.2, 0.], 240)] + motions
            for name, cmd, steps in motions:
                reset(); phase(name+'_settle', [0., 0., 0.], 240, settling=True)
                phase(name, cmd, steps)
except BaseException as exc:
    error = str(exc); traceback.print_exc(); print('CONTACT_DIAGNOSTIC_STOP', error, flush=True)
finally:
    unchanged = all(hashlib.sha256((MOBILE_MANIPULATOR_ROOT/p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    save('audit', audit)
    save('summary', dict(error=error, protected_hashes_unchanged=unchanged, audit=audit, phases=results))
    if sim is not None:
        sim.clear_all_callbacks(); sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
