"""Known FK and known branch retest on the 128-pose control. No physical execution."""
from ik6 import *
def run(out,cap,mode):
    d=np.load(out/'bench1.npz')
    base=[.28,0.,0.]
    boxes=read(out/'world.json')['C02_shelf_simple_box:2v'][:-1]
    s=BatchIK(cap,out,diagnostic=mode)
    try:
        batch=[]
        for i in [60,74,95,112]:
            q=d['joints'][i]
            r=Query(str(i),base,*fk.tcp_world_pose(base,q,0.),.078,boxes)
            for j,seed in enumerate([None,q]):
                seeds=s.default.copy()
                if j:
                    seeds[0]=seed
                batch.append(replace(r,uid=f'{i}/known{j}',seeds=seeds))
        vals=d['results'][1,60]
        choices=[]
        for v in vals[vals[:,6]>0]:
            if not any(abs(q-v[:6]).max()<.15 for q in choices):
                choices.append(v[:6])
        assert len(choices)==2
        for j in [0,1]:
            batch.append(replace(batch[0],uid=f'60/branch{j}',seeds=np.tile(choices[j],(32,1))))
        seed=s.default.copy()
        seed[:2]=choices
        batch.append(replace(batch[0],uid='60/both',seeds=seed))
        results=s.solve(batch)
        for r,x in zip(batch,results):
            v=x['values']
            qs=v[v[:,6]>0,:6]
            x['count']=len(qs)
            x['delta']=[float(abs(qs-q).max(1).min()) for q in choices] if r.uid.startswith('60') and len(qs) else []
            print(x['uid'],len(qs),x['delta'])
        dump(out/f'reseed{cap}_{mode}.json',dict(rows=results,seeds=[r.seeds for r in batch],branches=choices))
    finally:
        s.close()
if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
