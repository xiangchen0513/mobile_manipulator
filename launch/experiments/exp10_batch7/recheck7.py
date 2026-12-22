"""Frozen flags joined to historical outcomes only here. No ranking from audit."""
from filter7 import *
from collections import Counter
from mobile_manipulator.tasks.grasp_executor_6dof import _fast_box_separation
from online import GraspPlanner6D
from dataclasses import asdict
from local_mesh import init,analyze
def fk_test(out):
    rng=np.random.default_rng(20261222)
    js=np.load(X/'bench1.npz')['joints']
    corners=np.array(list(__import__('itertools').product(*fk.limits)))
    q=np.vstack((js,corners,rng.uniform(*fk.limits.T,(4096,6))))
    # q3 which aligns upper arm and forearm. Include clipped limits.
    a,b=fk.steps[2][1],fk.steps[3][1]
    q[-1024:,2]=np.clip(np.arctan2(a[1],a[0])-np.arctan2(b[1],b[0]),*fk.limits[2])
    base=np.tile([.28,0.,0.],(len(q),1))
    base[:128]=[.28,0,0]
    tcp=rng.uniform(.142,.155,len(q))
    poses=[fk.tcp_world_pose(bs,j,t) for bs,j,t in zip(base,q,tcp)]
    z=np.stack([r[:,2] for _,r in poses])
    p=np.stack([x for x,_ in poses])-z*tcp[:,None]
    exact=reach(p,z,base)
    def units():
        v=rng.normal(size=z.shape)
        return v/np.linalg.norm(v,axis=1)[:,None]
    noisy=reach(p+.003*units(),Rotation.from_rotvec(units()*np.deg2rad(1.5)).apply(z),base)
    np.savez_compressed(out/'fk.npz',q=q,base=base,tcp=tcp,exact=exact,noisy=noisy,p=p,z=z)
    print('FK',len(q),max(exact),max(noisy),sum(noisy>8))
    assert max(noisy)<8
def check(out):
    fk_test(out)
    init(out)
    data=read(out/'pool.json')
    refs=read(out/'history.json')
    flags=read(out/'flags.json')
    static=read(out/'static.json')
    by=defaultdict(list)
    for z in flags:by[z['tag']].append(z)
    sections=read(H/'sections.json')
    hist=read(X/'self.json')
    banks=defaultdict(list)
    cases=[]
    validation=[]
    for a in data:
        k=a['tag'];src=a['source'];branches=by[k];h=refs[k]
        p=h.get('plan')
        if src=='B6':
            p=hist[k]['plan'] if k in hist else None
        if src=='K4':
            path=X/'online'/(k[3:]+'.json')
            if path.exists():
                x=read(path)['rows'][-1]
                p=dict(valid=x['result']['valid'],flipped_180=x['flip'])
        success=p and p['valid']
        key=(src,a['bank'])
        banks[key].append(a)
        extra=None
        if success:
            if src=='B4':
                s=sections[a['uid']]
                assert s['flip']==p['flipped_180']
                extra=s['state']=='过'
            elif src=='B5':
                extra=analyze(a['scene'].split(':')[0],dict(g=a['g'],flip=p['flipped_180']))['state']=='过'
        row=dict(tag=k,uid=a['uid'],source=src,bank=a['bank'],rank=a['rank'],recorded=bool(p) or h['stage'] not in [None,'unchecked'],
            valid=bool(success),extra=extra,flip=p['flipped_180'] if success else None)
        for name in ('C','D','CD'):
            row[name]=any(not any(z[f] for f in name) for z in branches)
            if success:
                z=next(z for z in branches if z['flip']==row['flip'])
                row[name+'_kept']=not any(z[f] for f in name)
        if success and 'q_grasp' in p:
            g=GraspPose6D(**a['g'])
            R=g.rotation_matrix(row['flip'])
            for stage,q in [('G',p['q_grasp']),('P',p['q_pregrasp'])]:
                pos,W=fk.tcp_world_pose(a['base'],q,0.)
                ideal=g.eef_position_w()-R[:,2]*g.pregrasp_backoff_m*(stage=='P')
                validation.append(dict(tag=k,uid=a['uid'],stage=stage,mm=np.linalg.norm(pos-ideal)*1000,
                    deg=np.degrees(Rotation.from_matrix(W.T@R).magnitude()),actual_excess=reach(pos[None],W[None,:,2],np.array([a['base']]))[0],
                    nominal_excess=z['excess_'+stage],nominal_gap=z[stage+'_mm'],kept=row['CD_kept']))
        cases.append(row)
    csv_out(out/'history_check.csv',validation)
    csv_out(out/'cases.csv',cases)
    info=[]
    for src in ('B6','B4','B5','K4'):
        for name in ('none','C','D','CD'):
            r=[x for x in cases if x['source']==src and (name=='none' or x[name])]
            b=[x for x in flags if x['source']==src and not any(x[t] for t in name if t in 'CD')]
            ok=[x for x in r if x['valid'] and (name=='none' or x[name+'_kept'])]
            info.append(dict(pool=src,mode=name,candidates=len(r),branches=len(b),known=sum(x['recorded'] for x in r),plans=len(ok),
                local=sum(x['extra']==True for x in ok) if src in ('B4','B5') else None,unchecked=sum(not x['recorded'] for x in r)))
    csv_out(out/'funnel.csv',info)
    print('lost',[(r['tag'],r['uid']) for r in cases if r['valid'] and not r['CD_kept']])
    # Independent scalar SAT, world OBBs and finger offsets for every B6 endpoint.
    diff=[]
    for a,f,p,R,back,gap,end in unpack([a for a in data if a['source']=='B6']):
        z=next(x for x in by[a['tag']] if x['flip']==f)
        v=scene(a['scene'])[1]['validator']
        offsets=v._finger_offsets(gap)
        for label,e in [('G',p),('P',p-R[:,2]*back)]:
            d=1e6
            for _,body,_,c,h,_ in v._robot_meta:
                if body not in offsets and body!='xarm_link6':continue
                T=offsets.get(body,np.eye(4))
                box=(e+R@(T[:3,:3]@c+T[:3,3]),R@T[:3,:3],h)
                for sh in static[a['scene']]:
                    d=min(d,_fast_box_separation(box,(np.array(sh['p']),np.array(sh['R']),np.array(sh['size'])/2)))
            diff.append(abs(1000*d-z[label+'_mm']))
    print('SAT vs independent',max(diff),len(diff))
    # Frozen first-success replay. Only missing calls before budget exhaustion are filled, without offline labels.
    seen={r['tag']:r for r in cases}
    new={};results=[]
    for (src,bank),l in banks.items():
        if src not in ('B4','B5'):continue
        for name in ('none','C','D','CD'):
            for unit in ('view','call'):
                used=0;winner=None
                for j,a in enumerate(l,1):
                    k=a['tag']
                    r=seen[k]
                    if name!='none' and not r[name]:
                        if unit=='view' and j==4:break
                        continue
                    used+=1
                    if not r['recorded']:
                        if k not in new:
                            c,kw=scene(a['scene'])
                            plan=GraspPlanner6D(table_height_m=c.floor_z_m).plan(c.q_start_canon,GraspPose6D(**a['g']),a['base'],**kw,early_exit=True,allowed_flips=tuple(a['allowed']))
                            new[k]=asdict(plan)
                        ok=new[k]['valid']
                        if ok:
                            fl=new[k]['flipped_180']
                            assert not next(x for x in by[k] if x['flip']==fl)['D']
                    else:ok=r['valid'] and (name=='none' or r.get(name+'_kept'))
                    if ok:
                        winner=k;break
                    if (j if unit=='view' else used)==4:break
                results.append(dict(source=src,bank=bank,mode=name,unit=unit,views=j,calls=used,winner=winner))
    dump(out/'fill.json',new)
    csv_out(out/'budget.csv',results)
    print('new',len(new),'validation',len(validation))
if __name__=='__main__':
    check(Path(sys.argv[1]))
