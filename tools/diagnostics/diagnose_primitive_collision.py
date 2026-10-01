"""Audit the real asset, then compare mesh-merge-only vs direct primitive contacts."""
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

import argparse,json
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser);parser.set_defaults(device='cpu',rendering_mode='performance')
args=parser.parse_args();launcher=AppLauncher(args,multi_gpu=False);app=launcher.app
import numpy as np
import isaaclab.sim as sim_utils
import omni.physics.tensors
from isaacsim.core.api.objects import GroundPlane
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
from tools.model.collision_schema_tools import audit
try:
    report=audit(MOBILE_MANIPULATOR_ROOT,Usd.Stage.Open(str(MOBILE_MANIPULATOR_ROOT/'assets/mobile_manipulator_v02_merged.usd')))
    (MOBILE_MANIPULATOR_ROOT/'generated/collision_schema_audit_v02_merged.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SCHEMA_AUDIT_SAVED',flush=True)
    sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/120,device=args.device))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe();sim._app_control_on_stop_handle=None
    GroundPlane('/World/Ground',size=10,z_position=0)
    labels=[]
    for i,(shape,direct) in enumerate([('Cube',False),('Cube',True),('Cylinder',False),('Cylinder',True)]):
        label=f'{shape}_{"B_direct" if direct else "A_merge"}';labels.append(label)
        body=UsdGeom.Xform.Define(sim.stage,f'/World/{label}');body.AddTranslateOp().Set(Gf.Vec3d((i-1.5)*.5,0,.3))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass=UsdPhysics.MassAPI.Apply(body.GetPrim());mass.CreateMassAttr(1.);mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.01))
        parent=UsdGeom.Xform.Define(sim.stage,f'/World/{label}/collisions')
        if shape=='Cube':
            prim=UsdGeom.Cube.Define(sim.stage,f'/World/{label}/collisions/shape');prim.CreateSizeAttr(.1)
        else:
            prim=UsdGeom.Cylinder.Define(sim.stage,f'/World/{label}/collisions/shape');prim.CreateRadiusAttr(.0753);prim.CreateHeightAttr(.042);prim.CreateAxisAttr('Y')
        if direct:
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim()).CreateCollisionEnabledAttr(True)
        else:
            UsdPhysics.CollisionAPI.Apply(parent.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(parent.GetPrim()).CreateApproximationAttr('convexHull')
            col=PhysxSchema.PhysxMeshMergeCollisionAPI.Apply(parent.GetPrim()).GetCollisionMeshesCollectionAPI()
            col.GetIncludesRel().AddTarget(parent.GetPath())
    sim.reset()
    physics=omni.physics.tensors.create_simulation_view('numpy');physics.set_subspace_roots('/')
    views=[physics.create_rigid_body_view(f'/World/{label}') for label in labels]
    histories=[[np.array(v.get_transforms())[0].tolist()] for v in views]
    for _ in range(120):
        sim.step(render=False)
        for v,h in zip(views,histories):h.append(np.array(v.get_transforms())[0].tolist())
    rows=[]
    for label,h in zip(labels,histories):
        h=np.array(h);rows.append(dict(case=label,initial_pose_xyzw=h[0].tolist(),final_pose_xyzw=h[-1].tolist(),minimum_z=float(h[:,2].min()),passed_through_ground=bool(h[-1,2]<-.1)))
    results=dict(dt=1/120,steps=120,rows=rows,diagnosis_confirmed=all(r['passed_through_ground']==('_A_' in r['case']) for r in rows))
    (MOBILE_MANIPULATOR_ROOT/'generated/primitive_collision_diagnostic_v02.json').write_text(json.dumps(results,indent=2)+'\n')
    print('DIAGNOSTIC_RESULT',json.dumps(results),flush=True)
except BaseException:
    import traceback;traceback.print_exc();print('DIAGNOSTIC_FAILED',flush=True);raise
finally:
    if sim_utils.SimulationContext.instance():
        sim_utils.SimulationContext.instance().clear_all_callbacks();sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
