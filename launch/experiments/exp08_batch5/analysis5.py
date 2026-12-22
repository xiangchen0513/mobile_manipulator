"""Summarize completed online runs, separately join frozen audits."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from hybrid import prefix,read,old
from online import C,STD,NETS,dump
from audit import csv_out
from local_mesh import init,analyze,GraspPose6D

def summarize(out):
    init(out)
    cfg=read(out/'protocol.json')
    prior=read(out/'prior.json')
    sections=read(out/'sections.json')
    stats=[]
    detail=[]
    overlap=[]
    timing=[]
    for k,a in prior.items():
        full=read(old/f'coverage/{k}.json')
        bank={'C':full[0],'S':full[-1]}
        for order in cfg['orders']:
            live=read(out/f'clean/{k}_{order}.json')
            assert live['seq']==a[order]
            if order=='CS':
                orig=read(out/f'original/{k}_CS.json')
                assert orig['seq']==live['seq'] and orig['cloud']==live['cloud']
                for src,d in live['bank'].items():
                    assert d['rows']==[dict(r,**{k:s[k] for k in ['plan_ms'] if k in s}) for r,s in zip(
                        orig['bank'][src]['rows'],d['rows'])]
            for K in cfg['budgets']:
                seq=prefix(bank,order,K)
                u,flip,stage=seq[-1] if seq else ('',None,None)
                if stage!='ok':
                    u=''
                sec=sections.get(u,{})
                detail.append(dict(case=k,order=order,K=K,n=len(seq),uid=u,flip=flip if u else None,
                                v2=sec.get('old'),new=sec.get('state'),cached_wall_ms=live['wall_ms'] if K==16 else None))
        def passed(b):
            return [r for r in b['rows'] if r['rank']]
        c,s=map(passed,bank.values())
        def close(x,y):
            d=lambda k:np.array(x['g'][k])-np.array(y['g'][k])
            return (np.linalg.norm(d('grasp_center_w'))<=.005 and np.linalg.norm(d('approach_dir_w'))<.0873
                    and abs(np.dot(x['g']['closing_axis_w'],y['g']['closing_axis_w']))>=np.cos(np.deg2rad(5)))
        overlap.append(dict(key=k,C=len(c),S=len(s),pairs=sum(close(x,y) for x in c for y in s)))
    for file in sorted((out/'live').glob('*.json')):
        x=read(file)
        key=file.stem[:6]
        cached=read(out/'clean'/file.name) if key.startswith('C') else None
        r=dict(key=key,order=x['order'],n=len(x['seq']),uid=x['winner'],ms=x['wall_ms'],
               cache_equal=x['seq']==cached['seq'] if cached else None)
        if x['winner'] and not cached:
            w=next(q for s in x['bank'].values() for q in s['rows'] if q['uid']==x['winner'])
            r.update(local=analyze(x['case'],w)['state'])
        for src,d in x['bank'].items():
            r[src+'_gen']=d['gen_ms']
            r[src+'_screen']=d['screen_ms']
            r[src+'_raw']=len(d['rows'])
            r[src+'_local']=sum(bool(p['rank']) for p in d['rows'])
            r[src+'_stages']=dict(Counter(p['stage'] for p in d['rows'] if 'plan_ms'in p))
        timing.append(r)
    csv_out(out/'overlap.csv',overlap)
    csv_out(out/'choices.csv',detail)
    csv_out(out/'timing.csv',timing)
    for view in ['1v','2v']:
        for order in cfg['orders']:
            for K in cfg['budgets']:
                rows=[r for r in detail if r['order']==order and r['K']==K and r['case'].endswith(view)]
                stats.append(dict(view=view,order=order,K=K,planned=sum(bool(r['uid']) for r in rows),
                        v2=sum(r['v2']==True for r in rows),new=sum(r['new']=='过' for r in rows),calls=sum(r['n'] for r in rows)))
            print(view,order,[(r['planned'],r['v2'],r['new'],r['calls']) for r in stats[-5:]])
    csv_out(out/'budget.csv',stats)
    print('pairs',sum(r['pairs'] for r in overlap))
    for group in ('C1v','C2v','L2v'):
        a=[r for r in timing if r['key'][0]+r['key'][-2:]==group and r['order']=='CS']
        t=[r['ms'] for r in a]
        print(group,np.round([sum(t),*np.percentile(t,[50,95,100])]),sum('S_gen'in r for r in a),
              [r['key'] for r in a if r['cache_equal']==False])
    seeds=[]
    for f in sorted((old/'recheck').glob('C0[68]_2v_edgegrasp_std*.json')):
        k=f.stem[:6]
        b=read(f)
        seq=prefix(dict(C=read(old/f'coverage/{k}.json')[0],S=b),'CS',16)
        u=seq[-1][0] if seq and seq[-1][2]=='ok' else ''
        audit=analyze(b['case'],next(r for r in b['rows'] if r['uid']==u)) if u else {}
        seeds.append(dict(key=k,seed=b['seed'],uid=u,n=len(seq),local=audit.get('state'),part=audit.get('part')))
    csv_out(out/'seeds.csv',seeds)
    wide=[]
    for f in sorted((old/'recheck').glob('F[01]*')):
        b=read(f)
        for K in [16,32,64,999]:
            seq=prefix({'S':b},'S',K)
            u=seq[-1][0] if seq and seq[-1][2]=='ok' else ''
            wide.append(dict(key=b['case'],method=b['method'],K=K,uid=u,n=len(seq),
                             local=sections.get(u,{}).get('state'),part=sections.get(u,{}).get('wide',{}).get('part')))
    csv_out(out/'wide.csv',wide)
    cu=read(out/'cu.json')
    dual=[]
    for s,r in zip(read(out/'self.json'),read(out/'ik.json')):
        assert s['uid']==r['uid']
        x=cu.get(s['uid'],{})
        dual.append(dict(uid=s['uid'],rank=s['rank'],group=s['group'],src=s['src'],self_trace=s['trace'],
                self_reason=s['old_reason'],ik=any(i['target'] for i in r['screen']),
                pre=any(i['pre'] for i in r['screen']),both=r['dual'],full=bool(x),stop=x.get('failure_stage'),
                unfold=x.get('used_home_unfold'),audit=x.get('independent_audit_valid')))
    csv_out(out/'dual.csv',dual)
if __name__=='__main__':
    summarize(Path(sys.argv[1]))
