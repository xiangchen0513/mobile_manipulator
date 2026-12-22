"""Post-freeze veto. Independently check paths. No changes to planned segments."""
import sys,hashlib
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from local_mesh import init,Scan,world,center,designs,pc,ph,back,hx,hy,tip
from online import dump,sha,OBS,GG,STD,VN,load_online_observation_case
from hybrid import read,old
from check import _self_plan_to_segments,GraspPose6D,GraspPlanner6D
from mobile_manipulator.tasks.grasp_executor_6dof import _fast_box_separation

def usd(out,key):
    h='''#usda 1.0
(
    defaultPrim = "Pair"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Pair" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    float physics:mass = 0.12
    point3f physics:centerOfMass = (0,0,0)
    float3 physics:diagonalInertia = (0.0003328,0.0003328,0.00025088)
    quatf physics:principalAxes = (1,0,0,0)
    def Material "Surface" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:dynamicFriction = 0.8
        float physics:staticFriction = 0.85
        float physics:restitution = 0
    }
'''
    for name,(c,d) in zip(['Body','Rod','Bottom','Top'],designs[key]):
        translate=tuple(map(float,(np.array(c)-[0,0,72])/1000))
        scale=tuple(map(float,np.array(d)*.002))
        h+=f'''    def Cube "{name}" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        double size = 1
        double3 xformOp:translate = {translate}
        double3 xformOp:scale = {scale}
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:scale"]
        rel material:binding:physics = </Pair/Surface>
    }}
'''
    (out/(key+'.usda')).write_text(h+'}\n')

def prep(out):
    init(out)
    data=read(out/'sections.json')
    records={}
    test=[]
    for key in ('F0','F1'):
        assert read(old/'designs.json')[key]==[[a,b] for a,b in designs[key]]
        usd(out,key)
        for m in (GG,STD,VN):
            b=read(old/f'recheck/{key}_2v_{m}_42.json')
            for r in b['rows']:
                if r['stage']!='ok':
                    continue
                seg=_self_plan_to_segments(SimpleNamespace(**r['plan']),b['q_start'])
                records[r['uid']]=hashlib.sha256(str(seg).encode()).hexdigest()
                if key=='F0' and r['uid']==b['selected'] or key=='F1' and r['uid'].endswith(('std_0058','vn_edgegrasp_0136')):
                    test.append((b,r))
    dump(out/'wide_hashes.json',records)
    for key in ['C06_1v','C02_2v']:
        b=read(out/f'clean/{key}_CS.json')
        r=next(x for group in b['bank'].values() for x in group['rows'] if x['uid']==b['winner'])
        test.append((b,r))
    case=load_online_observation_case(next(OBS.glob('C06*')))
    obstacles=[]
    for sh in case.static_fixture_shapes:
        lo,hi=np.array([sh['local_min'],sh['local_max']])*1000
        obstacles.append(((lo+hi)/2,np.eye(3),(hi-lo)/2))
    checks={}
    trials=[]
    for b,r in test:
        key=b['case']
        fk=GraspPlanner6D(table_height_m=.5).ik
        plan=SimpleNamespace(**r['plan'])
        assert plan.valid and plan.held_object_checked and all(getattr(plan,x+'_validation')['valid'] for x in ['pregrasp','approach','closing','extract'])
        segs=_self_plan_to_segments(plan,b['q_start'])
        g=GraspPose6D(**r['g'])
        v,f=world(key)
        half=g.resolved_pregrasp_opening_m()*500
        diag=data[r['uid']]
        a=checks[r['uid']]=dict(local=diag,phases={})
        def pose(q):
            e,R=fk.tcp_world_pose(b['base'],q,0.)
            return e*1000,R
        e0,R0=pose(segs['approach'][-1])
        held=(v-e0)@R0
        safe=diag['state']=='过'
        for name,qs in segs.items():
            before=name in ('transit','pregrasp','approach')
            values=[]
            for q0,q1 in zip(qs,qs[1:]):
                for q in np.linspace(q0,q1,81 if before else 21):
                    e,R=pose(q)
                    if before:
                        scan=Scan((v-e)@R,f)
                        _,hits=scan.sweep(half,0.)
                        values.append(hits)
                    else:
                        cloud=held@R.T+e
                        mn,mx=cloud.min(0),cloud.max(0)
                        obj=((mn+mx)/2,np.eye(3),(mx-mn)/2)
                        values.append(min(_fast_box_separation(obj,o) for o in obstacles))
            if before:
                a['phases'][name]=np.sum(values,axis=0)
                safe &= not np.any(values)
            else:
                a['phases'][name]=min(values)
                safe &= min(values)>=(-1 if name=='micro_lift' else 0)
        a['safe']=bool(safe)
        print(r['uid'],a['phases'],safe,flush=True)
        if safe and not (key=='F1' and any(t['case_id']==key for t in trials)):
            trials.append(dict(trial_id='B5_'+key[:3],scene_group='shelf',case_id=key,
                grasp_source=r['uid'].split('__')[2],planner_name='self_GraspPlanner6D',
                candidate_id=r['uid'].split('__')[-1],uid=r['uid'],flipped_180=r['flip'],grasp=r['g'],segments=segs))
    dump(out/'safety.json',checks)
    dump(out/'bundle.json',dict(trials=trials))
if __name__=='__main__':
    prep(Path(sys.argv[1]))
