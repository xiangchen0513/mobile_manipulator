"""Frozen batch experiment, diagnostic changes only. One solver at a time."""
import sys,time,os
from pathlib import Path
from dataclasses import replace
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from freeze import read,GraspPose6D,dump
from mobile_manipulator.planning.curobo_batch_ik import BatchIK,Query
from mobile_manipulator.planning.curobo_xarm6_model import get_joint_limits_rad
from online import GraspPlanner6D
fk=GraspPlanner6D(table_height_m=.5).ik
def requests(out,mode='full'):
    records=read(out/'set.json')
    worlds=read(out/'world.json')
    qs=[]
    for r in records['main']+records['hard']:
        if r['tag'].startswith('H') and r in records['main'] and sum(q.uid.startswith(r['tag']) for q in qs):
            continue
        for flip in r['allowed']:
            for pre in [False,True]:
                boxes=[x for x in worlds[r['scene']] if x['kind']=='static' or (x['kind']=='neighbor' and mode!='static')
                       or (x['kind']=='target' and pre and mode=='full')]
                if mode in ['raw','kin','self']:
                    boxes=[]
                uid='%s/%d/%s'%(r['tag'],flip,'P' if pre else 'G')
                qs.append(Query.grasp(uid,r['base'],GraspPose6D(**r['g']),flip,pre,boxes))
    assert len({q.uid for q in qs})==len(qs)
    return qs

def probes(out,s,q):
    def block(p,d):
        return dict(p=p,R=np.eye(3),size=[d]*3)
    bar=q.position+q.rotation@np.array([.008,.052,.15])
    finger=q.boxes+[block(bar,.01)]
    a=replace(q,uid='open',boxes=finger,gap=.088)
    b=replace(a,uid='narrow',gap=.022)
    c=replace(q,uid='blocked',boxes=q.boxes+[block(q.position,.13)])
    d=replace(q,uid='far',position=np.array([3.,0,0]))
    R=Rotation.from_euler('z',.47).as_matrix()
    delta=np.array([-.16,.31,0])
    z=R@[*q.base[:2],0]+delta
    e=replace(q,uid='virtual',base=[*z[:2],q.base[2]+.47],position=R@q.position+delta,rotation=R@q.rotation,
              boxes=[dict(x,p=R@x['p']+delta,R=R@x['R']) for x in q.boxes])
    assert np.allclose(q.local()[0],e.local()[0])
    j=block(q.position+np.array([0.,.11,0]),.01)
    j.update(size=[.34,.012,.012])
    f=replace(q,uid='thin',boxes=q.boxes+[j])
    g=replace(q,uid='rotated',boxes=q.boxes+[dict(j,R=Rotation.from_euler('z',np.pi/2).as_matrix())])
    h=replace(f,uid='large',boxes=q.boxes+[dict(j,size=[.34,.3,.2])])
    cases=[q,c,e,d,a,b,f,g,h,c,q,a,b]
    rows=[]
    for group in (cases,list(reversed(cases)),[b,a,b,a],[a,b,a,b],[g,f,h,q]):
        res=s.solve(group)
        rows.append([(r['uid'],int(r['values'][:,6].sum())) for r in res])
        print(rows[-1])
    return rows

def bench(out,s,cap):
    rng=np.random.default_rng(42)
    base=[.28,0.,0.]
    js=rng.uniform(*fk.limits.T,size=(128,6))
    boxes=read(out/'world.json')['C02_shelf_simple_box:2v'][:-1]
    batch=[Query(str(i),base,*fk.tcp_world_pose(base,q,0.),.078,boxes) for i,q in enumerate(js)]
    res=[]
    for i in range(4):
        a=s.solve(batch)
        print(i,cap,sum(bool(x['values'][:,6].any()) for x in a),s.stats[-1]['wall_ms'],flush=True)
        res.append([x['values'] for x in a])
    np.savez_compressed(out/f'bench{cap}.npz',results=res,joints=js,seeds=s.default)
def experiment(out,mode,cap,method):
    import torch
    name=f'{mode}{cap}_{method}'
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    s=BatchIK(cap,out,multi_env=method in ['multi','slot'],diagnostic=mode if mode in ['kin','self','raw'] else 'full',per_slot=method=='slot')
    torch.cuda.synchronize()
    config=dict(init_s=time.perf_counter()-t,mode=mode,cap=cap,method=method,torch=torch.__version__,
        shape=list(s.ik.kinematics.config.kinematics_config.link_spheres.shape))
    print(config,flush=True)
    if mode=='bench':
        bench(out,s,cap)
    else:
        qs=requests(out,mode)
        q=next(q for q in qs if q.uid=='C02_2v/0/G')
        if mode=='probe':
            config['probes']=probes(out,s,q)
        else:
            s.solve([q])
            if mode in ['kin','raw','self']:
                # Gap has no effect on pure kinematics, but keep it unchanged in self-collision.
                if mode!='self':
                    qs=[replace(x,gap=.088) for x in qs]
            res=s.solve(qs)
            vals=np.stack([r.pop('values') for r in res])
            config['rows']=res
            print(len(res),sum(vals[:,:,6].any(1)),s.stats[-1]['wall_ms'],flush=True)
            np.savez_compressed(out/(name+'.npz'),values=vals,seeds=s.default)
    config.update(stats=s.stats,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        reserved_mib=torch.cuda.max_memory_reserved()/2**20,free_mib=torch.cuda.mem_get_info()[0]/2**20)
    dump(out/(name+'.json'),config)
    s.close()
if __name__=='__main__':
    experiment(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
