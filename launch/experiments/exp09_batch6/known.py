"""Score supplied configurations without allowing the optimizer to displace them."""
from ik6 import *
def check(out):
    d=np.load(out/'bench1.npz')
    base=[.28,0.,0.]
    boxes=read(out/'world.json')['C02_shelf_simple_box:2v'][:-1]
    s=BatchIK(8,out,multi_env=True,per_slot=True)
    try:
        qs=[]
        for i,js in enumerate(d['joints']):
            mat=s.default.copy()
            mat[0]=js
            qs.append(Query(str(i),base,*fk.tcp_world_pose(base,js,0.),.078,boxes,mat))
        by={q.uid:q for q in requests(out)}
        for a in read(out/'set.json')['main']:
            f=out/('pose/'+a['tag']+'.json')
            r=read(f)['rows'][-1]
            if not r['result']['curobo_success']:
                continue
            for k,key in [('G','approach_linear'),('P','free_to_pregrasp')]:
                uid='%s/%d/%s'%(a['tag'],r['flip'],k)
                q=by[uid]
                mat=s.default.copy()
                mat[0]=r['result']['segments'][key][-1]
                qs.append(replace(q,seeds=mat))
        qs.append(replace(qs[112],uid='blocked',boxes=boxes+[dict(p=qs[112].position,R=np.eye(3),size=[.15]*3)]))
        res=s.solve(qs,verify_only=True)
        vals=np.stack([x.pop('values') for x in res])
        dump(out/'known.json',res)
        np.savez_compressed(out/'known.npz',values=vals,seeds=[q.seeds for q in qs])
        v=vals[vals[:,:,10]==0]
        print(len(res),sum(v[:128,6]),[(q.uid,a[6:10].tolist()) for q,a in zip(qs,v) if q.uid in ['112','74','95','blocked'] or ('/' in q.uid and not a[6])])
        s.ik.config.exit_early=True
        retry=s.solve([qs[112],qs[74],qs[95],qs[-1]])
        dump(out/'early.json',retry)
        print('early',[(x['uid'],x['values'][:,6].sum()) for x in retry])
    finally:
        s.close()
if __name__=='__main__':
    check(Path(sys.argv[1]))
