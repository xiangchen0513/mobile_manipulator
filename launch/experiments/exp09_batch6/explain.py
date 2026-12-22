"""Independent arm FK and OBB on each distinct returned configuration. Never selects a grasp."""
from extra import bound,requests
from ik6 import *
from freeze import scene,UsdCollisionValidator
from functools import lru_cache
from mobile_manipulator.tasks.grasp_executor_6dof import build_observed_box_shape
from audit import csv_out
@lru_cache(None)
def validator(scene_key,pre):
    v=scene(scene_key)[1]['validator']
    if not pre:
        return v
    s=worlds[scene_key][-1]
    assert s['kind']=='target' and np.allclose(s['R'],np.eye(3))
    h=np.array(s['size'])/2
    return UsdCollisionValidator.from_observed_scene(v.scene_shapes,[build_observed_box_shape('proxy',s['p']-h,s['p']+h)])

def check(r,key,q):
    pre=r.uid.endswith('/P')
    v=validator(key,pre)
    a=v.check_path(q,q,r.base,{},stage='audit',finger_gap_m=r.gap,external_clearance_m=.005 if pre else .003)
    return dict(obb=a.valid,ext=1000*a.min_external_clearance_m,pair=a.closest_external_pair,
                self_mm=1000*a.min_self_clearance_m,self_pair=a.closest_self_pair)

def audit(r,key,v,name):
    ok=v[:,6].astype(bool)
    assert sorted(v[:,-1])==list(range(len(v))) and v[ok,7].all()
    lim=get_joint_limits_rad('raw_hw_offline_diag_only') if name=='raw' else fk.limits
    keep=[]
    for j in np.where(ok)[0]:
        q=v[j,:6].astype(float)
        p,R=fk.tcp_world_pose(r.base,q,0.)
        dp=np.linalg.norm(p-r.position)*1000
        dr=np.rad2deg(Rotation.from_matrix(r.rotation.T@R).magnitude())
        margin=np.minimum(q-lim[:,0],lim[:,1]-q).min()
        if dp>3 or dr>1.5 or margin<0:
            errors.append([name,r.uid,int(j),dp,dr,margin])
            continue
        if any(np.max(abs(q-x))<.15 for x in keep):
            continue
        keep.append(q)
        diff=np.minimum(q-fk.limits[:,0],fk.limits[:,1]-q)
        details.append(dict(method=name,uid=r.uid,rank=j,seed=int(v[j,-1]),q=q.tolist(),mm=dp,deg=dr,margin_rad=margin,
            comfort_min_deg=np.rad2deg(diff.min()),axis=int(diff.argmin()+1),**check(r,key,q)))
    return keep

def speed(out,name):
    info=read(out/(name+'.json'))
    a=info['stats']
    runs=a[1:]
    wall=[x['wall_ms'] for x in runs]
    chunks=[c for x in runs for c in x['chunks']]
    t=[c['solve_ms'] for c in chunks]
    return dict(method=name,init_s=info['init_s'],first_ms=a[0]['wall_ms'],warm_n=len(runs),groups=runs[0]['groups'],
        chunks=len(runs[0]['chunks']),wall_p50=np.median(wall),wall_p95=np.percentile(wall,95),
        hz=sum(c['n'] for c in chunks)*1e3/sum(wall),world_ms=sum(c['world_ms'] for c in chunks)/len(runs),
        group_ms=np.mean([x['group_ms'] for x in runs]),sync_ms=sum(t)/len(runs),chunk_p50=np.median(t),chunk_p95=np.percentile(t,95),
        peak=info['peak_mib'],reserved=info['reserved_mib'])

def main(out):
    global worlds,details,errors
    worlds=read(out/'world.json')
    details=[];errors=[]
    data=read(out/'set.json')
    index={x['tag']:x for x in data['main']+data['hard']}
    qs=requests(out)
    tab=[]
    for q in qs:
        ref=index[q.uid.split('/')[0]]
        tab.append(dict(uid=q.uid,candidate=ref['uid'],group=ref.get('group','main'),excess_mm=bound(q),
            excluded=bound(q)>8,gap=q.gap,tcp=ref['g']['tcp_offset_z_m']))
    met=['raw','kin','self','static','neighbor','full']
    speedrows=[]
    for m in met+['single','multi']:
        src={'single':'full1_single','multi':'full8_multi'}.get(m,m+'8_slot')
        if m in ['full','single','multi']:
            speedrows.append(speed(out,src))
        vals=np.load(out/(src+'.npz'))['values']
        for line,q,row,v in zip(tab,qs,read(out/(src+'.json'))['rows'],vals,strict=True):
            assert line['uid']==row['uid']
            ref=index[q.uid.split('/')[0]]
            keep=audit(q,ref['scene'],v,m)
            line[m]=len(keep)
            if keep:
                assert not line['excluded']
                line[m+'_obb']=sum(x['obb'] for x in details[-len(keep):])
    for m in ['kin','full']:
        src='extra_'+m
        idx={r.uid:i for i,r in enumerate(qs)}
        for row,v in zip(read(out/(src+'.json')),np.load(out/(src+'.npz'))['values'],strict=True):
            uid,kind=row['uid'].rsplit('/',1)
            i=idx[uid]
            ref=index[uid.split('/')[0]]
            name=m+'_'+kind
            tab[i][name]=len(audit(qs[i],ref['scene'],v,name))
    csv_out(out/'targets.csv',tab)
    print('targets',len(tab),'gaps',len(set(q.gap for q in qs)))
    for label in ['handle','C10','main']:
        for suff in ['G','P']:
            sub=[a for a in tab if a['group']==label and a['uid'].endswith(suff)]
            print(label,suff,len(sub),min(a['excess_mm'] for a in sub),[sum(bool(a.get(k)) for a in sub) for k in ['excluded']+met+['full_obb','kin_alt','full_alt']])
    print('hit differences',[x['uid'] for x in tab if len({bool(x[m]) for m in ['full','single','multi']})>1])
    for x in details:
        if x['method']=='kin' and (x['uid'].startswith('H') or x['uid']=='F1_48/1/P'):
            print(x)
    print('raw hard within comfort',Counter((x['comfort_min_deg']>=0,x['axis']) for x in details if x['uid'].startswith('H') and x['method']=='raw'))
    key='C02_shelf_simple_box:2v'
    base=[.28,0.,0.]
    bench=[]
    for cap in (1,8,32,128):
        name=f'bench{cap}'
        speedrows.append(speed(out,name+'_single'))
        a=np.load(out/(name+'.npz'))
        for i,js in enumerate(a['joints']):
            q=Query(str(i),base,*fk.tcp_world_pose(base,js,0.),.078,worlds[key][:-1])
            assert bound(q)<.01
            if cap==1:
                bench.append(dict(uid=i,known_obb=check(q,key,js)['obb']))
            line=bench[i]
            for run,v in enumerate(a['results'][:,i]):
                hit=v[:,6].any()
                if cap==1 and run==0:
                    line['reference']=hit
                if hit!=line['reference']:
                    print('disagreement',cap,i,run,hit)
                line[f'{name}_{run}']=bool(hit)
            keep=audit(q,key,a['results'][1,i],name)
            line[name]=len(keep)
            line[name+'_obb']=sum(x['obb'] for x in details[-len(keep):]) if keep else 0
        print(cap,Counter(x[name] for x in bench),Counter(x[name+'_obb'] for x in bench))
    print(Counter((x['known_obb'],x['reference']) for x in bench))
    print('FK/limit rejects',len(errors),errors[:3])
    csv_out(out/'bench.csv',bench)
    csv_out(out/'speed.csv',speedrows)
    csv_out(out/'solutions.csv',details)
    dump(out/'fk_errors.json',errors)
if __name__=='__main__':
    main(Path(sys.argv[1]))
