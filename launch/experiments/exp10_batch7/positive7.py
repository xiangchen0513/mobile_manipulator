"""Additional stress test because the shelf pool has no multiple OBB-valid solutions."""
from bench7 import *
def audit(out):
    src=np.load(X/'bench1.npz')
    qs=src['joints'];seeds=src['seeds']
    assert np.array_equal(seeds,np.load(X/'full8_slot.npz')['seeds'])
    ex.worlds=read(X/'world.json')
    key='C02_shelf_simple_box:2v'
    world=ex.worlds[key][:-1]
    base=[.28,0.,0.]
    batch=[Query(str(i),base,*fk.tcp_world_pose(base,q,0.),.078,world) for i,q in enumerate(qs)]
    known={r.uid:[q] for r,q in zip(batch,qs) if ex.check(r,key,q)['obb']}
    dump(out/'positive_prior.json',{k:v[0].tolist() for k,v in known.items()})
    print('prior',len(known))
    stats=[];per=[]
    for method in ['full','kin','cpu']:
        for n in [32,1,4,8]:
            p=out/f'positive_{method}{n}.npz'
            if p.exists():
                values=np.load(p)['values']
            else:
                if method=='cpu':
                    res=cpu(batch,seeds[:n])
                else:
                    solver=BatchIK(8,out,multi_env=True,num_seeds=n,per_slot=True,diagnostic=method)
                    assert np.array_equal(solver.default,seeds[:n])
                    res=solver.solve(batch)
                    solver.close()
                values=np.stack([x['values'] for x in res])
                np.savez_compressed(p,values=values,seeds=seeds[:n])
            ex.errors=[];ex.details=[]
            hits={}
            for r,v in zip(batch,values,strict=True):
                ex.audit(r,key,v,method)
            dump(p.with_suffix('.json'),dict(reps=ex.details,errors=ex.errors))
            for x in ex.details:
                if x['obb']:hits.setdefault(x['uid'],[]).append(np.array(x['q']))
            if method=='full' and n==32:ref=hits
            for r in batch:
                k=r.uid
                def missing(a,b):
                    return sum(not any(np.max(abs(j-l))<.15 for j in b) for l in a)
                a=hits.get(k,[]);b=ref.get(k,[]);c=known.get(k,[])
                per.append(dict(method=method,n=n,uid=k,native=bool(values[int(k),:,6].any()),ok=len(a),ref=len(b),
                    lost=missing(b,a),ref_single_miss=len(b)==1 and not a,prior=bool(c),prior_missing=missing(c,a),union=len(a)+missing(c,a)))
            h=per[-len(batch):]
            s=dict(method=method,n=n,native=sum(x['native'] for x in h),valid=len(hits),branches=sum(x['ok'] for x in h),
                multi=sum(x['ok']>1 for x in h),ref_single_miss=sum(x['ref_single_miss'] for x in h),
                lost=sum(x['lost'] for x in h),prior_missing=sum(x['prior_missing'] for x in h),union=len(set(known)|set(hits)),errors=len(ex.errors))
            stats.append(s)
            print(s,flush=True)
            csv_out(out/'positive.csv',stats);csv_out(out/'positive_endpoints.csv',per)
if __name__=='__main__':audit(Path(sys.argv[1]))
