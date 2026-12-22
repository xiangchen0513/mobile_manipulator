"""Cross-check saved outputs only. Does not choose candidates."""
import csv,sys,ast
import numpy as np
from pathlib import Path
from collections import Counter
import explain as ex
from freeze import H,GraspPose6D,read,dump
from audit import csv_out
from ik6 import requests,Query,fk
from online import sha

def review(out):
    def rows(key):
        with (out/(key+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def pct(x):
        return np.round(np.percentile(x,[0,50,95,100]),6).tolist()
    ex.worlds=read(out/'world.json')
    ex.errors=[];ex.details=[]
    a=read(out/'set.json')
    cases={r['tag']:r for r in a['main']+a['hard']}
    ss={}
    for k,v in read(out/'inputs.json').items():
        assert sha(Path(k))==v,k
    for k in ['slot','multi']:
        for batch in read(out/f'probe8_{k}.json')['probes']:
            for uid,n in batch:
                assert bool(n)==(uid in ['C02_2v/0/G','virtual','narrow','thin'])
    tar=rows('targets')
    sols=rows('solutions')
    stats={}
    for key in ['single','multi','full','bench1','bench8','bench32','bench128']:
        sel=[x for x in sols if x['method']==key]
        stats[key]=dict(representatives=len(sel),hits=len(set(x['uid'] for x in sel)),
            obb=len(set(x['uid'] for x in sel if x['obb']=='True')),mm=pct([float(x['mm']) for x in sel]),deg=pct([float(x['deg']) for x in sel]))
    ss['results']=stats
    ss['B5controls']={}
    for uid,d in read(H/'cu_controls.json').items():
        for key in ['G','P']:
            v=next(x for x in tar if x['candidate']==uid and x['uid'].endswith('/%d/%s'%(d['flip'],key)))
            ss['B5controls'][v['uid']]=[len(d['target' if key=='G' else 'pre']),int(v['full'])]
    for name in ['bench','real']:
        qs=requests(out)
        sc='C02_shelf_simple_box:2v'
        if name=='bench':
            base=[.28,0.,0.]
            qs=[Query(str(i),base,*fk.tcp_world_pose(base,q,0.),.078,ex.worlds[sc][:-1]) for i,q in enumerate(np.load(out/'bench1.npz')['joints'])]
        for cap in [1,8]:
            pref=f'early{cap}_{name}'
            arr=np.load(out/(pref+'.npz'))['values']
            chk=[]
            for i,(q,v) in enumerate(zip(qs,arr,strict=True)):
                n=len(ex.audit(q,sc if name=='bench' else cases[q.uid.split('/')[0]]['scene'],v,pref))
                chk.append((n,sum(x['obb'] for x in ex.details[-n:]) if n else 0))
            ss[pref]=dict(hits=sum(n>0 for n,b in chk),obb=sum(b>0 for n,b in chk),
                rejected=[q.uid for q,(n,b) in zip(qs,chk) if n and not b])
        print(name,ss[pref])
    assert not ex.errors
    csv_out(out/'early_solutions.csv',ex.details)
    baseline=np.load(out/'bench1.npz')['results'][1,:,:,6].any(1)
    for cap in [1,8,32,128]:
        vals=np.load(out/f'bench{cap}.npz')['results']
        assert np.all(vals[:,:,:,6].any(2)==baseline)
    for cap in [1,8]:
        early=np.load(out/f'early{cap}_bench.npz')['values'][:,:,6].any(1)
        print('early diff',cap,np.where(early!=baseline)[0])
    known=np.load(out/'known.npz')
    v=known['values']
    source=v[v[:,:,10]==0]
    assert np.array_equal(source[:,:6],known['seeds'][:,0])
    assert source[128:-1,6].all() and not source[-1,6]
    ss['known_hits']=int(sum(source[:128,6]))
    for i in [68,74,95,112]:
        print(i,ex.check(Query(str(i),base,None,None,.078,[]),sc,known['seeds'][i,0]))
    plans=read(out/'self.json')
    comp=[]
    for a in read(out/'set.json')['main']:
        key=a['tag']
        rec=read(out/f'pose/{key}.json')
        r=rec['rows'][-1]
        z=r['result']
        sp=plans[key]
        g=GraspPose6D(**a['g'])
        d=dict(tag=key,uid=a['uid'],self_ok=sp['plan']['valid'],self_ms=sp['ms'],self_reason=sp['plan']['reason'],
            cu_ms=rec['wall_ms'],attempts=len(rec['rows']),native=z['curobo_success'],audit=z['valid'],flip=r['flip'],stop=z['failure_stage'])
        if d['native']:
            v=ex.validator(a['scene'],True)
            p=np.array(z['segments']['free_to_pregrasp'])
            result=v.check_waypoint_path(p,a['base'],{},finger_gap_m=g.resolved_pregrasp_opening_m(),external_clearance_m=.005,max_step_rad=.02)
            d.update(augmented_pre_ok=result.valid,augmented_mm=result.min_external_clearance_m*1000,pair=result.closest_external_pair)
            if not result.valid:
                print('proxy',key,d['augmented_mm'],d['pair'])
        comp.append(d)
    csv_out(out/'compare.csv',comp)
    ss['paired']={k:pct([d[k] for d in comp if d['audit']]) for k in ['self_ms','cu_ms']}
    ss['pose_all']={k:pct([d[k] for d in comp]) for k in ['self_ms','cu_ms']}
    ss['online']={}
    for tag in read(out/'online.json'):
        files=[read(f) for f in sorted((out/'online').glob(tag+'_*.json'))]
        r=files[-1]['rows'][-1]
        ss['online'][tag]=dict(checked=len(files),ms=sum(x['wall_ms'] for x in files),uid=r['uid'] if r['result']['valid'] else None)
        if r['result']['valid']:
            s=read(out/f'pose/{tag}.json')['rows'][-1]
            assert s['uid']==r['uid'] and s['flip']==r['flip']
            ss['online'][tag]['max_path_delta']=max(abs(np.subtract(v,s['result']['segments'][k])).max() for k,v in r['result']['segments'].items())
    selected=[x for x in rows('chains') if x['mode']=='pose' and x['stop']=='PASS']
    ss['path']={k:pct([float(x[k]) for x in selected]) for k in ('path_rad','max_step_rad','join_rad','free_to_pregrasp_tcp_mm',
        'approach_linear_tcp_mm','approach_linear_deg','lateral_mm','pregrasp_mm','approach_mm','closing_mm','extract_mm')}
    ss['timing']={k:pct([ast.literal_eval(x['timing'])[i][1] for x in selected if len(ast.literal_eval(x['timing']))==5])
        for i,k in enumerate(['free','approach','micro','extract','lift'])}
    ss['stages']=dict(Counter(x['stop'] for x in rows('chains') if x['mode']=='pose'))
    ss['track']={k:pct([float(r[k]) for r in rows('tracking')]) for k in ['cmd_plan_max_deg','gravity_to_limit','root_residual_mm']}
    print({k:v for k,v in ss.items() if k not in ['results','B5controls']})
    dump(out/'summary.json',ss)
if __name__=='__main__':
    review(Path(sys.argv[1]))
