"""Read-only USD/trajectory diagnostics after C1/C2; no simulation or asset edits."""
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
import argparse
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom, UsdPhysics

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--collisionfix',action='store_true')
parser.add_argument('--mode',choices=['C1','C2','both'],default='both')
args=parser.parse_args()
variant='collisionfix' if args.collisionfix else 'merged'
modes=['C1','C2'] if args.mode=='both' else [args.mode]
stage=Usd.Stage.Open(str(MOBILE_MANIPULATOR_ROOT/f'assets/mobile_manipulator_v02_{variant}.usd'))
prims=list(Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()))
cache=UsdGeom.XformCache()
geometry=[]
for p in prims:
    if '/collisions/' not in str(p.GetPath()) or not p.IsA(UsdGeom.Gprim):continue
    owner=p
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    if not owner:continue
    world=np.asarray(cache.GetLocalToWorldTransform(p))
    owner_world=np.asarray(cache.GetLocalToWorldTransform(owner))
    row=dict(path=str(p.GetPath()),type=p.GetTypeName(),owner=owner.GetName(),direct_collision_api=p.HasAPI(UsdPhysics.CollisionAPI),api_schemas=str(p.GetMetadata('apiSchemas')))
    if p.IsA(UsdGeom.Mesh):
        pts=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=float)
        pts=pts[ConvexHull(pts).vertices]
        matrix=world@np.linalg.inv(owner_world)
        row['points']=pts@matrix[:3,:3]+matrix[3,:3]
    geometry.append(row)
summary={}
for mode in modes:
    report_path=MOBILE_MANIPULATOR_ROOT/f'generated/static_{mode}_v02_{variant}.json'
    report=json.loads(report_path.read_text())
    data=np.load(MOBILE_MANIPULATOR_ROOT/f'generated/static_{mode}_v02_{variant}_trajectory.npz')
    poses,q,links=data['root'],data['arm_joints'],data['links'];names=list(data['body_names'])
    angles=Rotation.from_quat(poses[:,3:]).as_euler('xyz',degrees=True)
    deviations=np.rad2deg(np.abs(q-q[0]))
    first=[]
    for i,j in enumerate(report['arm_joints']):
        idx=np.flatnonzero(deviations[:,i]>1)
        j.update(initial_deg=float(np.rad2deg(q[0,i])),final_deg=float(np.rad2deg(q[-1,i])),
                 final_change_deg=float(np.rad2deg(q[-1,i]-q[0,i])),max_deviation_deg=float(deviations[:,i].max()),
                 first_exceeds_1deg_step=int(idx[0]) if idx.size else None)
        if idx.size:first.append((int(idx[0]),j['name']))
    mesh_heights=[]
    for g in geometry:
        if 'points' not in g or not g['owner'].startswith('xarm_'):continue
        bi=names.index(g['owner']);rots=Rotation.from_quat(links[:,bi,3:]).as_matrix()
        heights=rots[:,2,:]@g['points'].T+links[:,bi,2,None];low=heights.min(axis=1)
        hits=np.flatnonzero(low<=.003)
        mesh_heights.append(dict(path=g['path'],initial_min_z_m=float(low[0]),final_min_z_m=float(low[-1]),minimum_z_m=float(low.min()),first_within_3mm_of_ground_step=int(hits[0]) if hits.size else None))
    eef=links[:,names.index('xarm_link6'),:3] # EEF fixed identity transform in this verified model
    # EEF height in root coordinates isolates articulation motion from whole-body fall.
    relative=Rotation.from_quat(poses[:,3:]).inv().apply(eef-poses[:,:3])
    tipped=np.flatnonzero(np.max(np.abs(angles[:,:2]),axis=1)>45)
    log_suffix='_1500' if args.collisionfix else ''
    logs=(MOBILE_MANIPULATOR_ROOT/f'generated/static_{mode}_v02_{variant}{log_suffix}.log').read_text(errors='replace').splitlines()
    errors=[l for l in logs if '[Error]' in l or '[Fatal]' in l]
    physx_errors=[l for l in errors if any(w in l.lower() for w in ('physx','physics','articulation','solver','invalid transform'))]
    suspicious=[l for l in logs if any(w in l.lower() for w in ('invalid transform','contact solver error','articulation error','fatal'))]
    diagnostic=dict(first_joint_motion_over_1deg=sorted(first),first_tipped_step=int(tipped[0]) if tipped.size else None,
                    eef_initial_world_z_m=float(eef[0,2]),eef_final_world_z_m=float(eef[-1,2]),eef_min_world_z_m=float(eef[:,2].min()),
                    eef_initial_root_relative_z_m=float(relative[0,2]),eef_final_root_relative_z_m=float(relative[-1,2]),eef_min_root_relative_z_m=float(relative[:,2].min()),
                    arm_collision_geometry_heights=mesh_heights,physx_errors=physx_errors,other_errors=[l for l in errors if l not in physx_errors],suspicious_log_lines=suspicious,
                    self_collision_enabled=False,arm_chassis_contact_note='Self-collision disabled in asset; arm-chassis collision response is not modeled. Geometric overlap/contact forces were not directly measured.',
                    ground_contact_note=('Mesh world-height proximity only; wheel CONTACT_FOUND/PERSIST/LOST callbacks recorded separately. Support primitives have direct CollisionAPI.' if args.collisionfix else 'Mesh world-height proximity only, not contact-force telemetry. Parent mesh-merge collision detected; Cube/Cylinder leaves have no direct CollisionAPI.'))
    phases={}
    for label,lo,hi in [('first_300',0,min(300,len(poses)-1)),('after_300',min(300,len(poses)-1),len(poses)-1)]:
        phase=poses[lo:hi+1];aa=angles[lo:hi+1]
        phases[label]=dict(start_step=lo,end_step=hi,root_start_xyz=phase[0,:3].tolist(),root_end_xyz=phase[-1,:3].tolist(),
                           xy_displacement_m=float(np.linalg.norm(phase[-1,:2]-phase[0,:2])),
                           max_xy_excursion_from_start_m=float(np.linalg.norm(phase[:,:2]-phase[0,:2],axis=1).max()),
                           z_range_m=float(np.ptp(phase[:,2])),max_abs_roll_deg=float(np.abs(aa[:,0]).max()),
                           max_abs_pitch_deg=float(np.abs(aa[:,1]).max()),rotation_change_deg=(aa[-1]-aa[0]).tolist())
    report['phase_comparison']=phases
    warnings=Counter(l.split('[omni.physx.plugin]',1)[-1].strip() for l in logs if '[Warning] [omni.physx.plugin]' in l)
    diagnostic['physx_warnings']=[dict(message=k,count=v) for k,v in warnings.items()]
    arm_contacts=[e for e in report.get('contact_events',[]) if e.get('num_contact_points',0)>0 and any('/Robot/xarm_' in x for x in e['colliders'])]
    report['first_reported_arm_ground_contact']=arm_contacts[0] if arm_contacts else None
    report['acceptance_scope']='C1: chassis static stability with test-only arm hold' if mode=='C1' else 'C2: chassis support and numerical stability only; arm target holding intentionally disabled'
    report['postprocess_diagnostics']=diagnostic
    report['arm_collision_geometry_heights']=mesh_heights
    report['physx_error']=bool(physx_errors or suspicious)
    report['pass']=report['kinematic_pass'] and not report['physx_error'] and report['steps_completed']==1500
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    summary[mode]=dict(final_root=report['final_root_xyz'],max_roll=report['max_abs_roll_deg'],max_pitch=report['max_abs_pitch_deg'],max_z=report['max_root_z_deviation_m'],joint_final_deg=[j['final_change_deg'] for j in report['arm_joints']],joint_max_deg=[j['max_deviation_deg'] for j in report['arm_joints']],diagnostic=diagnostic)
summary['collision_schema']=[{k:v for k,v in g.items() if k!='points'} for g in geometry]
summary['collision_parent_api']=str(stage.GetPrimAtPath('/car_with_xarm/base_footprint/collisions').GetMetadata('apiSchemas'))
(MOBILE_MANIPULATOR_ROOT/f'generated/static_comparison_v02_{variant}.json').write_text(json.dumps(summary,indent=2)+'\n')
for mode in modes:
    v=summary[mode];d=v['diagnostic']
    print(mode,{k:v[k] for k in v if k!='diagnostic'})
    print('motion/tip/EEF', {k:d[k] for k in d if k not in ['arm_collision_geometry_heights','other_errors','arm_chassis_contact_note','ground_contact_note']})
    print('ground proximity',min(d['arm_collision_geometry_heights'],key=lambda x:x['minimum_z_m']))
