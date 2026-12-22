"""Read-only invariant checks on an existing batch. No imports of the simulator."""
from pathlib import Path
import hashlib,sys,json,csv,ast
import numpy as np
def check(out):
    def read(f):return json.loads((out/f).read_text())
    def tab(f):
        with (out/f).open(encoding='utf-8-sig') as fd:return list(csv.DictReader(fd))
    for path,digest in read('inputs.json').items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    for f in Path(__file__).parent.glob('*.py'):ast.parse(f.read_text())
    data=read('pool.json')
    assert len({a['tag'] for a in data})==len(data)
    assert all('plan' not in r and 'stage' not in r for r in data)
    flags=read('flags.json')
    assert {(r['tag'],int(v)) for r in data for v in r['allowed']}=={(r['tag'],r['flip']) for r in flags}
    assert all(x['kind']=='static' for v in read('static.json').values() for x in v)
    for r in flags:
        assert r['C']==(max(r['excess_G'],r['excess_P'])>8)
        assert r['D']==(min(r['G_mm'],r['P_mm'])<-10)
    print('input fingerprints and flag identities OK',len(data),len(flags))
    t=read('metrics.json')['time']
    assert len(t)==len(list((out/'runs').glob('*/*.npz')))
    for row in t:
        k='runs/{source}_{name}_{n}/{run}'.format(**row)
        a=read(k+'.json');v=np.load(out/(k+'.npz'))['values']
        assert len(a['rows'])==len(v)==row['used'] and v.shape[1:]==(row['n'],11)
        assert len(set(a['good']))==row['valid'] and row['native']==int(v[:,:,6].any(1).sum())
        assert np.all(np.sort(v[:,:,10],axis=1)==np.arange(row['n']))
        assert set(a['good'])=={x['uid'] for x in a['representatives'] if x['obb']}
        assert np.isclose(row['wall_ms'],row['ik_ms']+row['audit_ms']+row['prep_ms'])
    for a in tab('branch_summary.csv'):
        k=a['method']+a['n']
        assert int(a['lost'])==sum(x['method']+x['n']==k for x in tab('branch_losses.csv'))
    print('timing, lanes and losses OK',len(t))
    for key in ('self_F1_34','cu_F1_34','B5_F1'):
        d=np.load(out/(key+'_held.npz'))
        rows=[x for x in tab('held.csv') if x['key']==key]
        assert np.allclose(d['flange']@d['relative'],d['object'])
        assert np.allclose(np.linalg.norm(d['relative'][:,:3,3]-d['relative'][0,:3,3],axis=1),[float(r['center']) for r in rows])
        z=d['actual'][:,:,2].min(1)-500
        # Only a lowest point over the finite shelf footprint witnesses equality.
        pts=d['actual'][np.arange(len(z)),d['actual'][:,:,2].argmin(1)]
        floor=d['gap_actual'][:,list(d['obstacles']).index('Floor')]
        inside=(pts[:,0]>=900)&(pts[:,0]<=1350)&(abs(pts[:,1])<=500)&(z>0)
        assert np.all(floor>=z-1e-5) and inside.any() and np.allclose(floor[inside],z[inside],atol=1e-5)
        i=min((i for i,x in enumerate(rows) if x['phase']=='extract'),key=lambda i:float(rows[i]['actual_gap']))
        assert abs(float(rows[i]['actual_gap'])-z[i])<1e-5
        print(key,'closest extraction gap',z[i],rows[i]['step'])
    html=(out/'F1_compare.html').read_text()
    assert 'Plotly.newPlot' in html and all(k in html or json.dumps(k)[1:-1] in html for k in ['自研 48','cuRobo 34','自研 34','微抬末','抽出最近','保持末'])
    path=out/'phys'
    verdict=read('phys/physical.json')['trials']
    assert [t['trial_id'] for t in verdict]==read('phys/drive.json')['runs']
    for f in path.glob('*.restore.json'):assert not any(json.loads(f.read_text())['target'])
    for i,t in enumerate(verdict):
        if t['failure_stage']=='EXCEPTION':
            assert all(not r['executed'] for r in verdict[i+1:])
    print('physical record',[(x['trial_id'],x['failure_stage']) for x in verdict])
if __name__=='__main__':check(Path(sys.argv[1]))
