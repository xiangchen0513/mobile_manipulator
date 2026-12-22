"""Cross-check matched targets after solving. No feedback into candidate selection."""
from common7 import *
import sys,csv
from collections import Counter,defaultdict
def run(out):
    def table(f):
        with (out/(f+'.csv')).open(encoding='utf-8-sig') as h:
            return list(csv.DictReader(h))
    pool=read(out/'pool.json')
    flags=read(out/'flags.json')
    hist=read(out/'history.json')
    valid=read(X/'known.json')
    v=np.load(X/'known.npz')
    arr=v['values'];lane=arr[arr[:,:,10]==0]
    assert np.array_equal(lane[:,:6],v['seeds'][:,0])
    known={r['uid']:a for r,a in zip(valid,lane) if '/' in r['uid'] and a[6]}
    from explain import check
    import explain as ex
    ex.worlds=read(X/'world.json')
    a={r['tag']:r for r in pool if r['source']=='B6'}
    prior=[]
    for q in requests(X):
        if q.uid not in known:continue
        js=known[q.uid][:6]
        p,R=fk.tcp_world_pose(q.base,js,0)
        prior.append(dict(uid=q.uid,q=js.tolist(),mm=1000*np.linalg.norm(p-q.position),deg=np.degrees(Rotation.from_matrix(R.T@q.rotation).magnitude()),
            margin=float(np.min(np.minimum(js-fk.limits[:,0],fk.limits[:,1]-js))),**check(q,a[q.uid.split('/')[0]]['scene'],js)))
    csv_out(out/'prior.csv',prior)
    keep={x['uid'] for x in prior if x['obb'] and x['margin']>=0 and x['mm']<=3 and x['deg']<=1.5}
    print('prior',len(prior),len(keep))
    stats=[];lost=[];funnel=[]
    blocks={}
    def accepted(data):
        result=defaultdict(list)
        for x in data['representatives']:
            if x['obb']:result[x['uid']].append(np.array(x['q']))
        return result
    for f in sorted((out/'runs').glob('*/*.json')):
        m=read(f);info=m['info'];src=info['source']
        assert not m['errors'],m['errors'][:1]
        b=accepted(m)
        base=read(f.parent/'0.json')
        ref=accepted(base)
        prior_ref=accepted(read(out/'runs/hard_full_32/0.json')) if src=='hard' else accepted(read(out/'runs/mix_full_4/0.json'))
        final=set(b)
        if src=='hard':
            final|=keep
        same=lost_n=0
        for k,js in prior_ref.items():
            for q in js:
                if any(np.max(abs(x-q))<.15 for x in b.get(k,[])):
                    same+=1
                else:
                    lost_n+=1
                    lost.append(dict(run=str(f.relative_to(out)),uid=k,q=q.tolist(),no_hit=k not in b,
                        source_single=len(js)==1))
        uid=set(b)
        paired={x[:-2] for x in uid if x[-1]=='G' and x[:-1]+'P' in uid}
        assert len(paired)==info['pairs']
        row=dict(**info,valid_branches=sum(map(len,b.values())),multi=sum(len(z)>1 for z in b.values()),
                lost_ref=lost_n,ref_same=same,unique_miss=sum(k not in b and len(vv)==1 for k,vv in prior_ref.items()),
                lost_unfiltered=sorted(set(ref)-uid),gained_unfiltered=sorted(uid-set(ref)),with_prior=len(final),
                with_prior_pairs=sum(x[-1]=='G' and x[:-1]+'P' in final for x in final),
                residual_ms=info['ik_ms']-sum(info[x] for x in ['world_ms','group_ms','solve_ms']) if info['name']!='cpu' else None)
        stats.append(row)
        if info['mode']=='none':
            blocks[src,info['name'],info['n']]=b
    csv_out(out/'timing.csv',stats)
    csv_out(out/'loss.csv',lost)
    passed={r['tag']:r for r in csv.DictReader((X/'compare.csv').open(encoding='utf-8-sig'))}
    for mode in ['none','C','D','CD']:
        branches=[x for x in flags if x['source']=='B6' and not any(x[k] for k in mode if k in 'CD')]
        ids={x['tag']+'/'+str(x['flip']) for x in branches}
        good=blocks['hard','full',32]
        available=set(good)|keep
        def both(s):return sum(k+'/G' in s and k+'/P' in s for k in ids)
        hits=[r for r in passed.values() if r['tag']+'/'+str(int(r['flip']=='True')) in ids and r['native']=='True']
        funnel.append(dict(mode=mode,branches=len(ids),both=both(good),both_prior=both(available),tested_candidates=sum(any(x['tag']==k for x in branches)for k in passed),
            cu_native=len(hits),cu_audit=sum(r['audit']=='True' for r in hits),
            cu_extra=sum(r['audit']=='True' and r['augmented_pre_ok']=='True' for r in hits)))
    print('paired',funnel);csv_out(out/'paired.csv',funnel)
    budget=table('budget')
    extra={x['tag'] for x in table('cases') if x['extra']=='True'}
    counts=[]
    for src in ['B4','B5']:
        for unit in ['view','call']:
            ref=None
            for mode in ['none','C','D','CD']:
                r=[x for x in budget if (x['source'],x['unit'],x['mode'])==(src,unit,mode)]
                seq={x['bank']:x['winner'] for x in r if x['winner']}
                if ref is None:ref=seq
                counts.append(dict(pool=src,unit=unit,mode=mode,banks=len(r),views=sum(int(x['views'])for x in r),calls=sum(int(x['calls'])for x in r),
                    wins=len(seq),extra_wins=sum(k in extra for k in seq.values()),lost=sum(k not in seq for k in ref),changed=sum(seq.get(k)!=x for k,x in ref.items() if k in seq)))
    csv_out(out/'budget_summary.csv',counts)
    dump(out/'metrics.json',dict(time=stats,paired=funnel,budget=counts))
if __name__=='__main__':
    run(Path(sys.argv[1]))
