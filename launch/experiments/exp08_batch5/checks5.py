"""Blind replay and independent numerical regression tests."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,shutil
import numpy as np
from hybrid import guard,old,read,run
from online import B,STD,dump

def replay(job):
    path,view,raw,dst=job
    r=run(path,view,'CS',raw)
    dump(dst,r)

def blind(out):
    sys.addaudithook(guard)
    folder=out/'blind'
    folder.mkdir()
    jobs=[]
    for raw in read(B/'edgegrasp/edgegrasp_std_raw_proposals.json'):
        path=old/'observed'/raw['case_id']
        v=str(raw['n_views'])+'v'
        dest=folder/path.name[:3]
        if not dest.exists():
            dest.mkdir()
            m=read(path/'online_meta.json')
            m.update(case_id='task',extra_online_meta={},seed=42)
            dump(dest/'online_meta.json',m)
            for f in path.glob('view*.npz'):
                shutil.copyfile(f,dest/f.name)
        jobs.append((dest,v,dict(proposals=raw['proposals']),folder/f'{dest.name}_{v}_CS.json'))
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(replay,jobs))
    for _,_,_,f in jobs:
        ref=read(out/'clean'/f.name)
        r=read(f)
        assert r['cloud']==ref['cloud']
        assert list(r['bank'])==list(ref['bank'])
        for src,x in r['bank'].items():
            rows=ref['bank'][src]['rows']
            assert len(rows)==len(x['rows'])
            for u,v in zip(rows,x['rows']):
                for key in ['score','rank','allowed','plan','g','flip','stage']:
                    assert u.get(key)==v.get(key),(f,key)
    print('blind matched',len(jobs))

def verify(out):
    from local_mesh import init,boxes,Scan,controls,pc,ph,hx,hy,tip,back
    from check import evaluate_gt,GraspPose6D,load_offline_gt_case,env_for,OBS
    from mobile_manipulator.tasks.grasp_executor_6dof import _fast_box_separation
    from scipy.spatial.transform import Rotation
    init(out)
    controls()
    rng=np.random.default_rng(42)
    good=0
    for _ in range(1000):
        h,L=rng.uniform(6,44),rng.uniform(0,85)
        obj=(rng.uniform([-70,-110,-60],[70,110,200]),Rotation.random(random_state=rng).as_matrix(),rng.uniform(2,80,3))
        _,hits=Scan(*boxes([(obj[0],obj[2],obj[1])])).sweep(h,L)
        tests=[([0,s*(h+hy),(tip+back-L)/2],[hx,hy,(tip-back+L)/2]) for s in [-1,1]]
        tests.append((pc-[0,0,L/2],ph+[0,0,L/2]))
        ref=[_fast_box_separation(obj,(np.asarray(c),np.eye(3),np.asarray(u)))<=0 for c,u in tests]
        assert hits==ref,(hits,ref,obj)
        good+=3
    print('SAT matched',good)
    post=read(old/'post_v2.json')
    checked={}
    for f in sorted((old/'baseline').glob('*.json')):
        for b in read(f):
            if not b['selected']:
                continue
            r=next(i for i in b['rows'] if i['uid']==b['selected'])
            path=OBS/b['case']
            case,_=env_for(path,b['view'])
            gt=load_offline_gt_case(path)
            v=evaluate_gt(case,gt,GraspPose6D(**r['g']),r['flip']).to_flat_dict()
            for k in ('geom_eval_v2_ok','sweep_sym_width_mm','preopen_margin_mm','geom_eval_v2_reasons'):
                assert post[r['uid']][k]==v[k]
            checked[r['uid']]=v
    dump(out/'v2_check.json',checked)
    print('v2 matched',len(checked))
if __name__=='__main__':
    globals()[sys.argv[1]](Path(sys.argv[2]))
