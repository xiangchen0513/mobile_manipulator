"""Read-only comparison of unmerged/merged initial USD frames and geometry."""
import json
import math
import xml.etree.ElementTree as ET
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf

KEY_FRAMES = ['base_link', 'front_left_link', 'front_right_link', 'back_left_link', 'back_right_link',
              'xarm_link_base', 'xarm_link_eef', 'xarm_link_tcp', 'xarm_camera_link',
              'xarm_camera_depth_frame', 'xarm_camera_depth_optical_frame', 'xarm_camera_color_frame',
              'xarm_camera_color_optical_frame', 'xarm_camera_left_ir_frame', 'xarm_camera_left_ir_optical_frame',
              'xarm_camera_right_ir_frame', 'xarm_camera_right_ir_optical_frame']

def validate(MOBILE_MANIPULATOR_ROOT, merged, report_name='merge_fixed_frame_validation_v02.json', reference_name='mobile_manipulator_v02.usd'):
    unmerged = Usd.Stage.Open(str(MOBILE_MANIPULATOR_ROOT/'assets'/reference_name))
    stages = [unmerged, merged]
    prims = [list(Usd.PrimRange.Stage(s, Usd.TraverseInstanceProxies())) for s in stages]
    caches = [UsdGeom.XformCache() for _ in stages]
    frames = []
    for name in KEY_FRAMES:
        found = [[p for p in ps if p.GetName()==name and p.IsA(UsdGeom.Xform)
                  and not any(part in ('visuals', 'collisions') for part in str(p.GetPath()).split('/'))] for ps in prims]
        row = dict(frame=name, paths=[[str(p.GetPath()) for p in f] for f in found], **{'pass':False})
        if all(len(f)==1 for f in found):
            transforms = [c.GetLocalToWorldTransform(f[0]) for c,f in zip(caches,found)]
            positions = [np.array(t.ExtractTranslation()) for t in transforms]
            qs = [t.ExtractRotationQuat().GetNormalized() for t in transforms]
            quats = [np.array([q.GetReal(),*q.GetImaginary()]) for q in qs]
            trans_error = float(np.linalg.norm(positions[0]-positions[1]))
            rot_error = math.degrees(2*math.acos(min(1., abs(float(np.dot(*quats))))))
            row.update(unmerged_transform=dict(translation=positions[0].tolist(),quaternion_wxyz=quats[0].tolist()),
                       merged_transform=dict(translation=positions[1].tolist(),quaternion_wxyz=quats[1].tolist()),
                       translation_error_m=trans_error,rotation_error_deg=rot_error,
                       merged_rigid_body=found[1][0].HasAPI(UsdPhysics.RigidBodyAPI),
                       **{'pass':trans_error<=1e-5 and rot_error<=1e-3})
        frames.append(row)
    expected = sorted(j.get('name') for j in ET.parse(MOBILE_MANIPULATOR_ROOT/'generated/mobile_manipulator_v02.urdf').getroot().findall('joint') if j.get('type')!='fixed')
    movable = [sorted(p.GetName() for p in ps if p.IsA(UsdPhysics.Joint) and not p.IsA(UsdPhysics.FixedJoint)) for ps in prims]
    # Compare all render/collision shapes including instance proxies, in world coordinates.
    # Fixed-joint merge changes ownership/paths, so names alone cannot validate geometry.
    def geometry(ps, cache):
        out=[]
        for p in ps:
            if not p.IsA(UsdGeom.Gprim): continue
            t=cache.GetLocalToWorldTransform(p)
            collision=p.HasAPI(UsdPhysics.CollisionAPI)
            q=p.GetParent()
            while q and not collision:
                collision=q.HasAPI(UsdPhysics.CollisionAPI);q=q.GetParent()
            if p.IsA(UsdGeom.Mesh):
                g=UsdGeom.Mesh(p); local=np.asarray(g.GetPointsAttr().Get(),dtype=float)
                topology=[list(g.GetFaceVertexCountsAttr().Get()),list(g.GetFaceVertexIndicesAttr().Get())]
            elif p.IsA(UsdGeom.Cylinder):
                g=UsdGeom.Cylinder(p);r=g.GetRadiusAttr().Get();h=g.GetHeightAttr().Get()/2
                axis=g.GetAxisAttr().Get(); k={'X':0,'Y':1,'Z':2}[axis]; others=[i for i in range(3) if i!=k]
                local=np.zeros((6,3));local[0,k]=h;local[1,k]=-h
                for j,i in enumerate(others):local[2+2*j,i]=r;local[3+2*j,i]=-r
                topology=[]
            elif p.IsA(UsdGeom.Cube):
                h=UsdGeom.Cube(p).GetSizeAttr().Get()/2
                local=np.array([[x,y,z] for x in [-h,h] for y in [-h,h] for z in [-h,h]])
                topology=[]
            else:
                raise ValueError(f'Unhandled geometry type: {p.GetPath()} {p.GetTypeName()}')
            world=np.array([t.Transform(Gf.Vec3d(*v)) for v in local])
            out.append(dict(path=str(p.GetPath()),type=str(p.GetTypeName()),collision=collision,world=world,topology=topology))
        return out
    gs=[geometry(ps,c) for ps,c in zip(prims,caches)]
    unmatched=list(gs[1]); matches=[]
    for src in gs[0]:
        candidates=[]
        for dst in unmatched:
            if (src['type'],src['collision'],src['world'].shape,src['topology']) != (dst['type'],dst['collision'],dst['world'].shape,dst['topology']):continue
            error=float(np.max(np.linalg.norm(src['world']-dst['world'],axis=1)))
            candidates.append((error,dst))
        best=min(candidates,key=lambda p:p[0]) if candidates else None
        ok=best is not None and best[0]<=1e-5
        matches.append(dict(unmerged=src['path'],merged=best[1]['path'] if best else None,type=src['type'],collision=src['collision'],max_world_vertex_error_m=best[0] if best else None,**{'pass':ok}))
        if ok:unmatched=[d for d in unmatched if d is not best[1]]
    report=dict(tolerances=dict(translation_m=1e-5,rotation_deg=1e-3,world_geometry_m=1e-5),frames=frames,
                movable_joints=dict(urdf=expected,unmerged=movable[0],merged=movable[1],**{'pass':expected==movable[0]==movable[1]}),
                rigid_body_counts=[sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in ps) for ps in prims],
                geometry_counts=[len(g) for g in gs],geometry=matches,extra_merged_geometry=[d['path'] for d in unmatched])
    report['pass']=all(r['pass'] for r in frames) and report['movable_joints']['pass'] and all(r['pass'] for r in matches) and not unmatched
    (MOBILE_MANIPULATOR_ROOT/'generated'/report_name).write_text(json.dumps(report,indent=2)+'\n')
    print('MERGE_VALIDATION',json.dumps({k:v for k,v in report.items() if k not in ('geometry','frames')}),flush=True)
    return report
