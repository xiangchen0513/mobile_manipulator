"""Beta3b/Beta3c diagnostic only: imported geometry/drive audit and G1 free-space hold.

No source asset writes. Beta3c optionally overrides only in-memory mimic compliance. A drive-off experiment is skipped
when both authored and runtime follower drive audit show no active drive.
"""
import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

MOBILE_MANIPULATOR_ROOT = next(p for p in Path(__file__).resolve().parents
                             if (p/'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
OUT = MOBILE_MANIPULATOR_ROOT/'generated/beta3b'
FORMAL = MOBILE_MANIPULATOR_ROOT/'assets/mobile_manipulator_v02_collisionfix.usd'
CANDIDATE = OUT/'g2_candidate/official_g2_candidate.usd'
NAMES = ['xarm_drive_joint','xarm_left_inner_knuckle_joint','xarm_right_inner_knuckle_joint',
         'xarm_right_outer_knuckle_joint','xarm_left_finger_joint','xarm_right_finger_joint']
DT = 1/120

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str,allow_nan=False)+'\n')

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=['g2-audit','g1-baseline','geometry-only'],required=True)
parser.add_argument('--beta3c-run', help='Relative run folder within generated/beta3c; fresh process per setting')
parser.add_argument('--natural-frequency', type=float)
parser.add_argument('--damping-ratio', type=float)
parser.add_argument('--gravity-off', action='store_true', help='Diagnostic load A/B only')
parser.add_argument('--single-target', type=float, choices=[0.425])
args=parser.parse_args()
if any(v is not None for v in [args.natural_frequency,args.damping_ratio,args.single_target]) or args.gravity_off:
    if not args.beta3c_run or args.case!='g1-baseline':parser.error('Compliance/load overrides require --case g1-baseline --beta3c-run')
import math
if args.natural_frequency is not None and (not math.isfinite(args.natural_frequency) or args.natural_frequency<=0):parser.error('positive finite natural frequency required')
if args.damping_ratio is not None and (not math.isfinite(args.damping_ratio) or args.damping_ratio<=0):parser.error('positive finite damping required; zero is hard constraint and outside this sweep')
if args.beta3c_run:
    base=MOBILE_MANIPULATOR_ROOT/'generated/beta3c'
    run_folder=(base/args.beta3c_run).resolve()
    if not run_folder.is_relative_to(base.resolve()):parser.error('run folder must remain in generated/beta3c')
    if (run_folder/'trajectory.npz').exists():parser.error('Refusing to overwrite completed experiment')
TARGET_SEQUENCE=[args.single_target] if args.single_target is not None else [0.,.425,.85]
before=digest(FORMAL)
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cpu',rendering_mode='performance',multi_gpu=False).app

import numpy as np
import torch
import carb.settings
import omni.physx
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from scipy.spatial.transform import Rotation
from isaaclab.assets import Articulation
import isaaclab.sim as sim_utils
from isaacsim.core.api.objects import GroundPlane
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control import apply_configured_arm_initial_state, PlanarBaseController
from mobile_manipulator.scene import configure_planar_support


def arr(t): return t.detach().cpu().numpy().copy()

def prims(stage,root=None):
    return list(Usd.PrimRange(root,Usd.TraverseInstanceProxies())) if root else list(Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()))

def bbox(r): return dict(min=np.array(r.GetMin()).tolist(),max=np.array(r.GetMax()).tolist())

def geometry(path):
    stage=Usd.Stage.Open(str(path)); cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],useExtentsHint=False,ignoreVisibility=True)
    xf=UsdGeom.XformCache();rows=[]; pad_evidence={}
    reference=next(p for p in prims(stage) if p.GetName()=='xarm_link6' and p.HasAPI(UsdPhysics.RigidBodyAPI))
    reference_inverse=np.linalg.inv(np.asarray(xf.GetLocalToWorldTransform(reference)))
    for p in prims(stage):
        if not p.IsA(UsdGeom.Mesh):continue
        text=str(p.GetPath()); parent_name=p.GetParent().GetName()
        relevant=any(word in text for word in ['finger','knuckle']) or ('/xarm_link6/' in text and parent_name in ['base_link','base_link_g2'])
        if not relevant:continue
        owner=p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI): owner=owner.GetParent()
        if not owner:continue
        kind='collision' if '/collisions/' in text else 'visual'
        points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=float)
        transform=np.asarray(xf.GetLocalToWorldTransform(p))@reference_inverse
        grip_points=points@transform[:3,:3]+transform[3,:3]
        rows.append(dict(path=text,owner=owner.GetName(),kind=kind,
                         gripper_frame_bbox=dict(min=grip_points.min(0).tolist(),max=grip_points.max(0).tolist()),
                         mesh_local_bbox=bbox(cache.ComputeUntransformedBound(p).ComputeAlignedRange()),
                         rigid_body_local_bbox=bbox(cache.ComputeRelativeBound(p,owner).ComputeAlignedRange()),
                         world_bbox=bbox(cache.ComputeWorldBound(p).ComputeAlignedRange()),
                         collision_schema=p.HasAPI(UsdPhysics.CollisionAPI),
                         ancestor_schemas={str(a.GetPath()):a.GetAppliedSchemas() for a in [p,p.GetParent(),p.GetParent().GetParent(),owner]},
                         collision_group_relationships={r.GetName():[str(t) for t in r.GetTargets()] for r in p.GetParent().GetParent().GetRelationships()}))
        if kind=='visual' and owner.GetName() in ['xarm_left_finger','xarm_right_finger']:
            mesh=UsdGeom.Mesh(p);v=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
            matrix=np.asarray(xf.GetLocalToWorldTransform(p))@np.linalg.inv(np.asarray(xf.GetLocalToWorldTransform(owner)))
            v=v@matrix[:3,:3]+matrix[3,:3]
            counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get());indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            planes={};start=0
            for count in counts:
                polygon=indices[start:start+count];start+=count
                for k in range(1,count-1):
                    tri=v[polygon[[0,k,k+1]]];cross=np.cross(tri[1]-tri[0],tri[2]-tri[0]);area=np.linalg.norm(cross)/2
                    if area>1e-12 and abs(cross[1])/(2*area)>0.9999:
                        y=round(float(tri[:,1].mean()),6);planes[y]=planes.get(y,0)+float(area)
            eligible=[(y,a) for y,a in planes.items() if a>1e-5]
            side='left' if 'left' in owner.GetName() else 'right'
            chosen=(min(eligible) if side=='left' else max(eligible)) if eligible else None
            pad_evidence[owner.GetName()]=dict(axial_Y_planar_surface_areas_m2=planes,
                selected_inner_surface_y_area=chosen,local_surface_normal=[0,-1 if side=='left' else 1,0],
                limitation='Mesh-derived inward Y planar surface proxy; no labeled pad or contact/grasp calibration. Link frame tilt reported separately.')
    world=[r['world_bbox'] for r in rows if r['kind']=='visual']
    return dict(asset=str(path),meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),meshes=rows,pad_orientation_evidence=pad_evidence,
                whole_gripper_local_bbox={kind:dict(min=np.min([r['gripper_frame_bbox']['min'] for r in rows if r['kind']==kind],axis=0).tolist(),max=np.max([r['gripper_frame_bbox']['max'] for r in rows if r['kind']==kind],axis=0).tolist()) for kind in ['visual','collision']},
                whole_gripper_local_frame='xarm_link6, coincident with gripper base via zero fixed transform',
                whole_gripper_world_bbox=dict(min=np.min([r['min'] for r in world],axis=0).tolist(),max=np.max([r['max'] for r in world],axis=0).tolist()),
                world_pose_note='Authored zero-joint pose; G1/G2 world mounts differ. Compare rigid-body-local geometry, not absolute world coordinates.')


def metadata(robot,stage):
    v=robot.root_physx_view;ids,names=robot.find_joints(NAMES,preserve_order=True);assert names==NAMES
    values={name:arr(getattr(v,fn)())[0].tolist() for name,fn in [
        ('stiffness','get_dof_stiffnesses'),('damping','get_dof_dampings'),('max_force','get_dof_max_forces'),
        ('max_velocity','get_dof_max_velocities'),('limits','get_dof_limits'),
        ('position_target','get_dof_position_targets'),('velocity_target','get_dof_velocity_targets')]}
    joints={p.GetName():p for p in prims(stage,stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.Joint)}
    rows=[]
    for i,n in zip(ids,names):
        p=joints[n];schema=list(p.GetAppliedSchemas())
        rows.append(dict(name=n,index=i,schemas=schema,drive_exists=any(s.startswith('PhysicsDriveAPI:') for s in schema),
            authored={a.GetName():a.Get() for a in p.GetAttributes() if a.HasAuthoredValueOpinion()},
            relationships={r.GetName():[str(t) for t in r.GetTargets()] for r in p.GetRelationships()},
            runtime={k:val[i] for k,val in values.items()}))
    masses=arr(v.get_masses())[0]
    return dict(all_joint_names=robot.joint_names,body_names=robot.body_names,gripper=rows,
                rigid_body_masses=dict(zip(robot.body_names,masses.tolist())),total_runtime_mass=float(masses.sum()),
                actuator_classes={n:type(a).__name__ for n,a in robot.actuators.items()},
                follower_drive_status='NO_FOLLOWER_DRIVE' if all(not r['drive_exists'] and r['runtime']['stiffness']==0 and r['runtime']['damping']==0 and r['runtime']['max_force']==0 for r in rows[1:]) else 'FOLLOWER_DRIVE_REQUIRES_ISOLATION',
                all_joint_position=arr(v.get_dof_positions())[0].tolist(),all_joint_velocity=arr(v.get_dof_velocities())[0].tolist())

sim=None; subscription=None;contacts={}; current_step=0;contact_count=0
folder=OUT/('g2_candidate' if args.case in ['g2-audit','geometry-only'] else 'g1_baseline')
if args.beta3c_run: folder=run_folder
folder.mkdir(parents=True,exist_ok=True)
try:
    if args.case in ['g2-audit','geometry-only']:
        g1=geometry(FORMAL);g2=geometry(CANDIDATE)
        def base(g):return next(r for r in g['meshes'] if r['kind']=='visual' and r['owner']=='xarm_link6')
        a,b=base(g1)['rigid_body_local_bbox'],base(g2)['rigid_body_local_bbox']
        delta=float(np.max(np.abs(np.array([a['min'],a['max']])-np.array([b['min'],b['max']]))))
        raw=json.loads((MOBILE_MANIPULATOR_ROOT/'generated/gripper_official_comparison/mesh_geometry_bounds.json').read_text())
        sanity=dict(G1=g1,G2=g2,source_DAE_scene_geometry=raw,base_max_bound_difference_m=delta,
                    status='G2_GEOMETRY_SANITY_FAIL' if delta>.1 else 'REQUIRES_REVIEW',
                    reason='G2 imported base geometry retains large spatial extension' if delta>.1 else 'Manual geometry review required; never auto-approve model replacement')
        save(folder/'geometry_audit.json',sanity)
        print('GEOMETRY_AUDIT',sanity['status'],delta,flush=True)
    else:
        if not args.beta3c_run: save(folder/'geometry_audit.json',geometry(FORMAL))
    if args.case != 'geometry-only':
        sim_cfg=sim_utils.SimulationCfg(dt=DT,device='cpu')
        if args.gravity_off: sim_cfg.gravity=(0.,0.,0.)
        sim=sim_utils.SimulationContext(sim_cfg)
        if sim._app_control_on_stop_handle is not None:
            sim._app_control_on_stop_handle.unsubscribe();sim._app_control_on_stop_handle=None
        cfg=MOBILE_MANIPULATOR_CFG.copy()
        if args.case in ['g2-audit','geometry-only']:
            cfg.spawn.usd_path=str(CANDIDATE)
        else:GroundPlane('/World/Ground',size=10.,z_position=0.)
        robot=Articulation(cfg)
        ps=prims(sim.stage,sim.stage.GetPrimAtPath('/World/Robot'))
        root=next(p for p in ps if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        if args.case=='g1-baseline':
            wheels={str(i):str(p.GetPath()) for i,p in enumerate(p for p in ps if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI))}
            configure_planar_support(sim.stage,wheels)
            carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
            PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
            def on_contact(headers,data):
                global contact_count
                for h in headers:
                    if not h.num_contact_data:continue
                    paths=sorted(str(PhysicsSchemaTools.intToSdfPath(v)) for v in [h.collider0,h.collider1])
                    entry=contacts.setdefault('|'.join(paths),dict(colliders=paths,first_step=current_step,last_step=current_step,samples=0,min_separation_m=0.))
                    entry['last_step']=current_step;entry['samples']+=h.num_contact_data;contact_count+=h.num_contact_data
                    for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):entry['min_separation_m']=min(entry['min_separation_m'],float(data[k].separation))
            subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
        if args.beta3c_run:
            # Author only on the anonymous session layer at spawned instance paths.
            sim.stage.SetEditTarget(sim.stage.GetSessionLayer())
            followers=[p for p in ps if p.GetName() in NAMES[1:] and p.IsA(UsdPhysics.Joint)]
            assert len(followers)==5
            readback=[]
            for p in followers:
                row={'joint':p.GetName(),'before':{},'requested':{},'after':{}}
                for key,value in [('naturalFrequency',args.natural_frequency),('dampingRatio',args.damping_ratio)]:
                    attr=p.GetAttribute('physxMimicJoint:rotX:'+key)
                    assert attr.IsValid()
                    row['before'][key]=float(attr.Get())
                    row['requested'][key]=value
                    if value is not None:assert attr.Set(value)
                    row['after'][key]=float(attr.Get())
                    if value is not None:assert math.isclose(row['after'][key],value,rel_tol=1e-6,abs_tol=1e-8)
                readback.append(row)
            scene_constants=[{'path':str(p.GetPath()),'attributes':{a.GetName():a.Get() for a in p.GetAttributes()}} for p in prims(sim.stage) if p.IsA(UsdPhysics.Scene)]
            experiment=dict(dt=DT,gravity=sim_cfg.gravity,physx_config=sim_cfg.physx.to_dict(),
                scene=scene_constants,articulation_root_attributes={a.GetName():a.Get() for a in root.GetAttributes()},
                mimic_readback_before_reset=readback,session_layer_identifier=sim.stage.GetSessionLayer().identifier,
                asset_sha256=before,targets=TARGET_SEQUENCE,steps_per_target=1200,process_fresh=True,
                metric_contract={'settling':'all six q within 0.001 rad of final 1s mean, 0.5s trailing range<=0.001 rad, position FD<=0.01 rad/s, all subsequent samples satisfy; earliest confirmation time',
                   'settling_note':'Diagnostic equilibrium settling only, not zero residual acceptance',
                   'oscillations':'peaks/troughs prominence=max(1e-4 rad, 1 percent residual excursion); no filtering'})
            def json_metadata(value):
                if isinstance(value,float) and not math.isfinite(value):return str(value)
                if isinstance(value,dict):return {k:json_metadata(v) for k,v in value.items()}
                if isinstance(value,(list,tuple)):return [json_metadata(v) for v in value]
                return value
            save(folder/'experiment_metadata.json',json_metadata(experiment))
        sim.reset();robot.update(DT)
        meta=metadata(robot,sim.stage)
        meta['self_collision_enabled']=PhysxSchema.PhysxArticulationAPI(root).GetEnabledSelfCollisionsAttr().Get()
        meta['physics_dt']=DT
        save(folder/'runtime_metadata.json',meta)
        print('FOLLOWER_AUDIT',meta['follower_drive_status'],flush=True)
        if args.case in ['g2-audit','geometry-only']:
            meta['scope']='Runtime initialization/readback only; no target sequence or dynamics after failed geometry gate. No ground/support comparison for standalone arm.'
            save(folder/'runtime_metadata.json',meta)
            save(OUT/'g2_baseline/analysis.json',dict(status='NOT_RUN',reason=sanity['status']))
            save(OUT/'g2_no_follower_drive/analysis.json',dict(status='NOT_RUN',reason=sanity['status'],drive_audit=meta['follower_drive_status']))
        else:
            v=robot.root_physx_view
            robot.set_joint_position_target(v.get_dof_position_targets().clone())
            robot.set_joint_velocity_target(v.get_dof_velocity_targets().clone())
            applied=apply_configured_arm_initial_state(robot,ARM_CONTROL_CFG)
            ids,_=robot.find_joints(NAMES,preserve_order=True)
            controller=PlanarBaseController(robot)
            q=[];qd=[];targets=[];roots=[];poses=[];steps=[];cs=[];stage_ids=[]
            body_ids=[robot.body_names.index(n) for n in ['xarm_link6','xarm_left_finger','xarm_right_finger']]
            for stage_id,target in enumerate(TARGET_SEQUENCE):
                for k in range(1200):
                    current_step+=1
                    controller.apply([0.,0.,0.])
                    robot.set_joint_position_target(applied.position,joint_ids=applied.joint_ids)
                    robot.set_joint_position_target(torch.tensor([[target]],device=robot.device),joint_ids=[ids[0]])
                    robot.write_data_to_sim();sim.step(render=False);robot.update(DT)
                    q.append(arr(robot.data.joint_pos)[0,ids]);qd.append(arr(robot.data.joint_vel)[0,ids])
                    targets.append(arr(v.get_dof_position_targets())[0,ids]);roots.append(arr(robot.data.root_state_w)[0])
                    poses.append(arr(robot.data.body_state_w)[0,body_ids,:7]);steps.append(current_step);cs.append(contact_count);stage_ids.append(stage_id)
                    if not all(np.isfinite(a).all() for a in [q[-1],qd[-1],roots[-1],poses[-1]]):raise RuntimeError('NON_FINITE: stop parameter sweep')
                print('STAGE_END',target,q[-1].tolist(),flush=True)
            q=np.array(q);qd=np.array(qd);targets=np.array(targets);roots=np.array(roots);poses=np.array(poses)
            fd=np.vstack((np.full((1,6),np.nan),np.diff(q,axis=0)/DT))
            # Official PhysX test asserts q_follower = -gearing*q_reference - offset.
            residual=[]
            for row in meta['gripper'][1:]:
                attrs=row['authored'];gear=float(attrs['physxMimicJoint:rotX:gearing']);offset=np.deg2rad(float(attrs['physxMimicJoint:rotX:offset']))
                residual.append(q[:,NAMES.index(row['name'])]-(-gear*q[:,0]-offset))
            residual=np.array(residual).T
            rotations=[Rotation.from_quat(poses[:,i][:,[4,5,6,3]]) for i in range(3)]
            rel_left=rotations[0].inv()*rotations[1];rel_right=rotations[0].inv()*rotations[2]
            left=rel_left.as_rotvec()[:,0];right=rel_right.as_rotvec()[:,0]
            normal_left=rotations[1].apply(np.tile([0.,-1.,0.],(len(q),1)))
            normal_right=rotations[2].apply(np.tile([0.,1.,0.],(len(q),1)))
            parallelism=np.rad2deg(np.arccos(np.clip(-np.sum(normal_left*normal_right,axis=1),-1.,1.)))
            stage_ids=np.array(stage_ids)
            np.savez_compressed(folder/'trajectory.npz',time=np.array(steps)*DT,q=q,raw_physx_joint_vel=qd,
                position_finite_difference=fd,drive_position_targets=targets,root_state=roots,body_poses=poses,
                stage=stage_ids,expected_follower_q=q[:,1:]-residual,mimic_residual=residual,left_finger_orientation_rad=left,right_finger_orientation_rad=right,
                inward_surface_normal_left=normal_left,inward_surface_normal_right=normal_right,
                finger_parallelism_deg=parallelism,contact_samples_cumulative=cs,joint_names=NAMES)
            stages=[]
            for i,target in enumerate(TARGET_SEQUENCE):
                ix=np.flatnonzero(stage_ids==i);last=ix[-120:];e=residual[last]
                stages.append(dict(target=target,final_q=q[ix[-1]].tolist(),last_1s=dict(
                    residual_mean_rad=e.mean(0).tolist(),residual_max_abs_rad=np.abs(e).max(0).tolist(),residual_rms_rad=np.sqrt((e**2).mean(0)).tolist(),
                    position_range_rad=np.ptp(q[last],axis=0).tolist(),fd_max_abs_rad_s=np.abs(fd[last]).max(0).tolist(),
                    finger_relative_angle_mean_deg=float(parallelism[last].mean()),finger_relative_angle_max_deg=float(parallelism[last].max()),
                    left_angle_mean_deg=float(np.rad2deg(left[last]).mean()),right_angle_mean_deg=float(np.rad2deg(right[last]).mean()))))
            result=dict(status='DIAGNOSTIC_COMPLETE' if args.beta3c_run else 'DIAGNOSTIC_COMPLETE_LINKAGE_FAIL',stages=stages,contacts=list(contacts.values()),
                finite=bool(all(np.isfinite(a).all() for a in [q,qd,targets,roots,poses])),
                initialization=applied.verification,metadata_unchanged=metadata(robot,sim.stage)['gripper']==meta['gripper'],
                root_z_range_m=[float(roots[:,2].min()),float(roots[:,2].max())],
                max_roll_pitch_deg=np.abs(Rotation.from_quat(roots[:,[4,5,6,3]]).as_euler('xyz',degrees=True)[:,:2]).max(0).tolist(),
                note='metadata_unchanged includes targets and can be false because driver target intentionally changes; gains/mimic compared separately below')
            final_meta=metadata(robot,sim.stage);save(folder/'final_runtime_metadata.json',final_meta)
            result['gain_limit_mimic_unchanged']=all(all(a['runtime'][k]==b['runtime'][k] for k in ['stiffness','damping','max_force','max_velocity','limits']) and a['schemas']==b['schemas'] and a['authored']==b['authored'] for a,b in zip(meta['gripper'],final_meta['gripper']))
            save(folder/'analysis.json',result)
            if args.beta3c_run:
                save(folder/'parameter_readback_after_run.json',dict(followers=[row['authored'] for row in final_meta['gripper'][1:]],unchanged_during_run=result['gain_limit_mimic_unchanged']))
            elif meta['follower_drive_status']=='NO_FOLLOWER_DRIVE':
                save(OUT/'g1_no_follower_drive/analysis.json',dict(status='NOT_APPLICABLE',reason='NO_FOLLOWER_DRIVE: no authored DriveAPI; runtime stiffness=damping=maxForce=0. No override or duplicate run.'))
            else:raise RuntimeError('Follower drive present: inspect audit before designing isolated override')
            print('BASELINE_COMPLETE',flush=True)

except BaseException:
    save(folder/'exception.json',dict(exception=traceback.format_exc()));traceback.print_exc();raise
finally:
    subscription=None
    if sim:
        sim.clear_all_callbacks();sim_utils.SimulationContext.clear_instance()
    assert digest(FORMAL)==before,'FORMAL ASSET CHANGED'
    app.close(wait_for_replicator=False)
