"""IK benchmark. No cached IK pass/fail is used to filter or seed."""
from filter7 import *
from ik6 import Query,BatchIK
import explain as ex
from time import perf_counter as clock
from collections import Counter
def inputs(out,source):
    pool=read(out/'pool.json')
    records=[a for a in pool if (a['source']=='B6' if source=='hard' else a['source'] in ('B4','B5') and a['rank']==1)]
    batch=unpack(records)
    worlds=read(X/'world.json')
    qs=[]
    for a,f,p,R,back,gap,end in batch:
        k=a['scene']
        if k not in worlds:
            worlds[k]=boxes(scene(k)[1])
        for pre in [False,True]:
            uid='%s/%d/%s'%(a['tag'],f,'P' if pre else 'G')
            qs.append(Query(uid,a['base'],p-back*R[:,2]*int(pre),R,gap,[x for x in worlds[k] if pre or x['kind']!='target']))
    ex.worlds=worlds
    keys={a['tag']:a['scene'] for a in records}
    for k in set(keys.values()):
        for pre in [True,False]:
            ex.validator(k,pre)
    return batch,qs,keys

def cpu(qs,seeds):
    res=[]
    for q in qs:
        mat=Rotation.from_euler('z',-q.base[2]).as_matrix()
        p=fk.r_off_mat.T@(mat@(q.position-[*q.base[:2],0])-fk.p_off)
        R=fk.r_off_mat.T@mat@q.rotation
        vals=[]
        for i,s in enumerate(seeds):
            x,ok,d,e=fk.solve(p,R,s.astype(float),pos_tol=.003,rot_tol=np.deg2rad(1.5))
            vals.append([*x,ok,ok,d,e,i])
        res.append(dict(uid=q.uid,values=np.array(vals)))
    return res

def run(out,method,n,source):
    batch,qs,keys=inputs(out,source)
    static=read(out/'static.json')
    if source=='hard':
        assert [x.uid for x in qs]==[x.uid for x in requests(X)]
    seeds=np.load(X/'full8_slot.npz')['seeds'][:n]
    dst=out/'runs'/f'{source}_{method}_{n}'
    dst.mkdir(parents=True,exist_ok=True)
    t=clock()
    gpu=method!='cpu'
    if gpu:
        solver=BatchIK(8,out,multi_env=True,num_seeds=n,per_slot=True,diagnostic=method)
        assert np.array_equal(seeds,solver.default)
        solver.torch.cuda.synchronize()
    solve=solver.solve if gpu else lambda l:cpu(l,seeds)
    build=clock()-t
    t=clock()
    solve(qs[:8])
    warm=clock()-t
    tests=['none']
    if n==4 and method!='kin':
        tests=['none','C','D','CD_short','CD_short','D','C','none'] if source=='hard' else ['none','CD_short','CD_short','none']
    for ix,mode in enumerate(tests):
        t=clock()
        flags=screen(batch,static,mode) if mode!='none' else None
        use=[q for i,q in enumerate(qs) if not flags or not (flags[i//2]['C'] or flags[i//2]['D'])]
        t1=clock()
        res=solve(use)
        t2=clock()
        ex.errors=[];ex.details=[]
        good=[]
        for q,r in zip(use,res,strict=True):
            assert q.uid==r['uid']
            reps=ex.audit(q,keys[q.uid.split('/')[0]],r['values'],method)
            if reps and any(x['obb'] for x in ex.details[-len(reps):]):
                good.append(q.uid)
        t3=clock()
        vals=np.stack([x.pop('values') for x in res])
        g=solver.stats[-1] if gpu else {}
        chunks=g.get('chunks',[])
        sums={k:sum(c[k] for c in chunks) for k in ['solve_ms','world_ms']}
        info=dict(source=source,name=method,n=n,mode=mode,run=ix,init_s=build,warm_s=warm,total=len(qs),used=len(use),
            prep_ms=1000*(t1-t),ik_ms=1000*(t2-t1),audit_ms=1000*(t3-t2),wall_ms=1000*(t3-t),
            group_ms=g.get('group_ms',0),chunks=len(chunks),pad=8*len(chunks)-len(use) if gpu else 0,**sums,
            native=int(vals[:,:,6].any(1).sum()),valid=len(good),pairs=sum(x.endswith('/G') and x[:-1]+'P' in good for x in good))
        print(info,flush=True)
        np.savez_compressed(dst/f'{ix}.npz',values=vals,seeds=seeds)
        dump(dst/f'{ix}.json',dict(info=info,rows=res,good=good,representatives=ex.details,errors=ex.errors,stats=g))
    if gpu:
        solver.close()
if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
