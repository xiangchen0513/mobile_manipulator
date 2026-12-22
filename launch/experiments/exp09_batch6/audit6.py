"""Post-freeze audits. Never imported by online IK or planners."""
import sys,shutil
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import numpy as np
from scipy.spatial.transform import Rotation
from freeze import H,read,dump,scene,GraspPose6D
from audit import csv_out
from local_mesh import init,analyze,Scan,world
from check import _self_plan_to_segments
from ik6 import fk
from mobile_manipulator.tasks.grasp_executor_6dof import make_held_object_spec,_fast_box_separation
from launch.experiments.exp05_curobo.verify_task2c_physx_isaac import _downsample_segment

def endpoints(r,tag,mode):
    res=r['result']
    seg=res['segments']
    lengths=[np.linalg.norm(np.diff(q,axis=0),axis=1).sum() for q in seg.values()]
    jumps=[np.abs(np.diff(q,axis=0)).max() for q in seg.values() if len(q)>1]
    boundary=[np.max(abs(np.array(a[-1])-b[0])) for a,b in zip(list(seg.values()),list(seg.values())[1:])]
    d=dict(tag=tag,mode=mode,uid=r['uid'],flip=r['flip'],native=res['curobo_success'],audit=res['independent_audit_valid'],
        stop=res['failure_stage'],reason=res['reason'],elapsed=r['ms'],home=res['used_home_unfold'],
        path_rad=sum(lengths),max_step_rad=max(jumps,default=0),join_rad=max(boundary,default=0),
        timing=r['timing'],q_pre_preserved=r.get('q_pre_preserved'),margin_deg=res['min_joint_margin_deg'] if res['curobo_success'] else None)
    for key in ['free_to_pregrasp','approach_linear']:
        if key in r:
            d.update({key+'_'+k:v for k,v in r[key].items()})
    for name in ('unfold','pregrasp','approach','closing','extract'):
        v=res.get(name+'_validation')
        if v:
            d[name+'_mm']=v['min_external_clearance_m']*1000
            d[name+'_self_mm']=v['min_self_clearance_m']*1000
    return d

def safety(a,r,seg,dry=False):
    g=GraspPose6D(**a['g'])
    case=a['scene'].split(':')[0]
    v,faces=world(case)
    _,kw=scene(a['scene'])
    val=kw['validator']
    base=a['base']
    pre=g.resolved_pregrasp_opening_m()
    local=analyze(case,dict(g=a['g'],flip=r['flip']))
    grasp=np.asarray(seg.get('approach_linear',seg.get('approach'))[-1])
    held=make_held_object_spec(kw['target_object_spec'],val.link6_world_pose(base,grasp),kw['target_world_pose'])
    e0,R0=fk.tcp_world_pose(base,grasp,0.)
    rel=(v-1000*e0)@R0
    obs=[]
    for s in val.scene_shapes:
        if 'local_min' in s:
            lo,hi=np.array([s['local_min'],s['local_max']])*1000
            obs.append(((lo+hi)/2,np.eye(3),(hi-lo)/2))
    audit=dict(local=local,steps={},safe=local['state']=='过')
    prev=np.asarray(a['start'])
    for name,pts in seg.items():
        before=name in ['unfold_from_home','transit','free_to_pregrasp','pregrasp','approach','approach_linear']
        if not before and dry:
            continue
        free=name in ['unfold_from_home','transit','free_to_pregrasp','pregrasp']
        wps=_downsample_segment(pts,.14 if free or name=='post_lift' else .12)
        if np.max(abs(prev-wps[0]))>1e-6:
            wps.insert(0,prev)
        prev=wps[-1]
        # Frozen home exemption applies to the continuous unfold only.
        qs=[wps[0],wps[-1]] if name=='unfold_from_home' else wps
        result=val.check_waypoint_path(qs,base,{},stage=name,max_step_rad=.02,external_clearance_m=.005 if free else .003,
            finger_gap_m=pre if before else g.grasp_width_m,held_object=None if before else held,allow_first_segment_support_contact=name=='micro_lift')
        hit=np.zeros(3,int)
        margin=10000.
        n=0
        for u,w in zip(wps,wps[1:]):
            for q in np.linspace(u,w,max(4,int(np.ceil(max(abs(w-u))/.018))+1)):
                n+=1
                e,R=fk.tcp_world_pose(base,q,0.)
                if before:
                    hit+=Scan((v-e*1000)@R,faces).sweep(pre*500,0)[1]
                else:
                    cloud=rel@R.T+e*1000
                    lo,hi=cloud.min(0),cloud.max(0)
                    obj=((lo+hi)/2,np.eye(3),(hi-lo)/2)
                    margin=min(margin,min(_fast_box_separation(obj,x) for x in obs))
        audit['steps'][name]=dict(obb=asdict(result),n=n,hits=hit,held_min=margin if not before else None)
        audit['safe'] &= bool(result.valid and (dry or (not hit.any() and margin>=(-1. if name=='micro_lift' else 0))))
    return audit

def main(out):
    init(out)
    inputs=read(out/'set.json')['main']
    cases={a['tag']:a for a in inputs}
    plans=read(out/'self.json')
    rows=[]
    for mode in ['pose','joint','front','online']:
        for f in sorted((out/mode).glob('*.json')):
            record=read(f)
            for r in record['rows']:
                d=endpoints(r,f.stem,mode)
                if mode!='online':
                    a=cases[r['tag']]
                else:
                    k,n=f.stem.rsplit('_',1)
                    a=read(out/'online.json')[k][int(n)-1]
                if d['native']:
                    g=GraspPose6D(**a['g'])
                    local=analyze(a['scene'].split(':')[0],dict(g=a['g'],flip=r['flip']))
                    d.update(mesh=local['state'],predicted_mm=g.grasp_width_m*1000,local_span=local['span'])
                    pts=r['result']['segments']['approach_linear']
                    coords=np.array([fk.tcp_world_pose(a['base'],q,g.tcp_offset_z_m)[0] for q in pts])
                    delta=(coords-g.grasp_center_w)@g.rotation_matrix(r['flip'])
                    d['lateral_mm']=1000*np.linalg.norm(delta[:,:2],axis=1).max()
                d['candidate_ms']=record['wall_ms']
                rows.append(d)
    csv_out(out/'chains.csv',rows)
    checks={}
    trials=[]
    for tag,mode,dry in [('C02_2v','cu',True),('C06_1v','cu',True),('F1_34','self',False),
            ('C08_2v','cu',False),('F1_34','cu',False),('F1_48','cu',False),('C04_2v','cu',False)]:
        a=cases[tag]
        if mode=='cu':
            r=read(out/f'pose/{tag}.json')['rows'][-1]
            res=r['result']
            seg=res['segments']
        else:
            res=plans[tag]['plan']
            r=dict(flip=res['flipped_180'])
            seg=_self_plan_to_segments(SimpleNamespace(**res),a['start'])
        assert res['valid'] and res['held_object_checked'] and res['closing_validation']['valid']
        key=mode+'_'+tag
        ck=checks[key]=safety(a,r,seg,dry)
        print(key,ck['safe'],[(k,v['hits'].tolist(),v['obb']['reason'],v['held_min']) for k,v in ck['steps'].items()],flush=True)
        if not ck['safe'] or (not dry and mode=='cu' and sum(t['planner_name']=='cu' and not t['dry'] for t in trials)>=2):
            continue
        trials.append(dict(trial_id=key,case_id=a['scene'].split(':')[0],scene_group='shelf',dry=dry,
            planner_name=mode,grasp_source=a['uid'].split('__')[2],uid=a['uid'],candidate_id=a['uid'].split('__')[-1],
            flipped_180=r['flip'],grasp=a['g'],segments=seg))
    dump(out/'safety.json',checks)
    dump(out/'bundle.json',dict(trials=trials))
    for k in ('F0','F1'):
        shutil.copyfile(H/(k+'.usda'),out/(k+'.usda'))
if __name__=='__main__':
    main(Path(sys.argv[1]))
