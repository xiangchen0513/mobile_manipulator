"""Online only. Serial lazy sources, shared planner-call budget."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, json, hashlib
from time import perf_counter
from dataclasses import asdict
import numpy as np
from online import (OBS,B,C,STD,env_for,observation,make_grasp_generator,GraspPlanner6D,
    GripperFrameAdapter,check_adapted_grasp_online_collisions,build_online_held_proxy_from_points,
    _proposals_from_edgegrasp_dump,sha,dump)

old=Path('generated/experiments/exp07_batch4/20261221_155731_audit')
def read(f):
    return json.loads(f.read_text())
def prefix(bank,order,K):
    seq=[]
    for src in order:
        for r in sorted((r for r in bank[src]['rows'] if r['rank']),key=lambda r:r['rank']):
            seq.append((r['uid'],r['flip'],r['stage']))
            if r['stage']=='ok' or len(seq)==K:
                return seq
    return seq

def retrospective(out):
    rows={}
    for f in sorted((old/'coverage').glob('C*.json')):
        b=read(f)
        rows[f.stem]={order:prefix(dict(C=b[0],S=b[-1]),order,16) for order in ['C','S','CS','SC']}
    dump(out/'prior.json',rows)

def guard(event,args):
    if event=='open' and any(s in str(args[0]) for s in ('offline_gt','candidate_store','task3e','_geom.npz','physx_batch','/coverage/','/baseline/','post_v2','choices_with','prior.json','/designs.json')):
        raise PermissionError(args[0])

def run(path,view,order,raw=None,gen=None,budget=16):
    t0=perf_counter()
    case,env=env_for(path,view)
    obs=observation(env)
    planner=GraspPlanner6D(table_height_m=case.floor_z_m)
    adapter=GripperFrameAdapter()
    val,_,_=env.build_online_validator(carve_free_space=True)
    spec,T,meta=build_online_held_proxy_from_points(obs.target_points_w,floor_z_m=case.floor_z_m)
    result=dict(case=case.case_id,view=view,order=order,q_start=case.q_start_canon,base=case.base_pose_w,
        cloud=hashlib.sha256(obs.target_points_w.tobytes()).hexdigest(),held=meta,
        init_ms=(perf_counter()-t0)*1000,bank={},seq=[],winner=None)
    for src in order:
        t=perf_counter()
        if src=='C':
            method=C
            props=make_grasp_generator(C).generate(observation(env,True))
        else:
            method=STD
            if gen is None:
                props=_proposals_from_edgegrasp_dump(raw,STD)
            else:
                gen.seed=42
                props,_=gen.generate(obs,max_return_grasps=150)
        t1=perf_counter()
        rows=[]
        bank=result['bank'][src]=dict(gen_ms=(t1-t)*1000,rows=rows,cache=src=='S' and gen is None)
        passed=[]
        for p in props:
            a=adapter.adapt(p,obs,planner=planner)
            g=a.grasp
            r=dict(uid='__'.join([case.case_id,view,method,p.candidate_id]),proposal=asdict(p),
                   score=float(p.raw_quality_score or 0),g=asdict(g) if g else None,rank=None,
                   flip=None,stage='adapt',reason=a.reject_reason)
            rows.append(r)
            if not (a.adapted_ok and g is not None):
                continue
            if not a.l1_ok:
                r.update(stage='L1',reason=a.l1_reason)
                continue
            col=check_adapted_grasp_online_collisions(g,obs,allowed_flips=tuple(p.metadata.get('allowed_flips',(False,True))))
            if not col['ok']:
                r.update(stage='collision',reason=col['reject_reason'])
                continue
            r.update(stage='unchecked',reason=None,allowed=col['allowed_flips'])
            passed.append((r,g))
        passed.sort(key=lambda pair:-pair[0]['score'])
        for i,(r,g) in enumerate(passed,1):
            r['rank']=i
        bank['screen_ms']=(perf_counter()-t1)*1000
        for r,g in passed:
            t=perf_counter()
            plan=planner.plan(case.q_start_canon,g,case.base_pose_w,validator=val,scene_body_poses={},
                target_prim_prefix='',target_object_spec=spec,target_world_pose=T,early_exit=True,
                allowed_flips=tuple(r['allowed']),held_object_proxy_source=meta['source'],
                require_held_object_check=True,check_closing_sweep=True)
            r.update(plan_ms=(perf_counter()-t)*1000,plan=asdict(plan),reason=plan.reason,stage='ik_chain')
            if plan.q_grasp is not None:
                r.update(flip=bool(plan.flipped_180),stage='ok' if plan.valid else 'path')
                if not plan.valid:
                    for key in ('pregrasp','closing','extract','approach'):
                        v=getattr(plan,key+'_validation')
                        if v and not v.valid:
                            r['stage']='path_'+key
                            break
            result['seq'].append((r['uid'],r['flip'],r['stage']))
            if plan.valid:
                result['winner']=r['uid']
            if plan.valid or len(result['seq'])==budget:
                break
        if result['winner'] or len(result['seq'])==budget:
            break
    result['wall_ms']=(perf_counter()-t0)*1000
    return result

def job(args):
    dest,key,path,v,raw,orders=args
    for o in orders:
        f=dest/(key+'_'+o+'.json')
        if not f.exists():
            r=run(path,v,o,raw)
            dump(f,r)
            print(dest.name,key,o,len(r['seq']),r['winner'],round(r['wall_ms']),flush=True)

def replay(out):
    sys.addaudithook(guard)
    f=B/'edgegrasp/edgegrasp_std_raw_proposals.json'
    hashes={str(f):sha(f)}
    jobs=[]
    for name,src,orders in [('original',OBS,['CS']),('clean',old/'observed',['CS','SC','C','S'])]:
        dest=out/name
        dest.mkdir(exist_ok=True)
        for rec in read(f):
            path=src/rec['case_id']
            for x in [path/'online_meta.json',*path.glob('view*.npz')]:
                hashes[str(x)]=sha(x)
            v=str(rec['n_views'])+'v'
            jobs.append((dest,path.name[:3]+'_'+v,path,v,rec,orders))
    dump(out/'inputs.json',hashes)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(job,jobs))

if __name__=='__main__':
    globals()[sys.argv[1]](Path(sys.argv[2]))
