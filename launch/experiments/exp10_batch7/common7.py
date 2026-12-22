from pathlib import Path
from freeze import H,old,read,dump,GraspPose6D,scene,boxes,sha
from audit import csv_out
from ik6 import fk,requests
import numpy as np
from scipy.spatial.transform import Rotation
X=Path('generated/experiments/exp09_batch6/20261221_191848_backend')
def pose(b):
    T=np.eye(4)
    T[:3,:3]=Rotation.from_quat(np.roll(b[3:7],-1)).as_matrix()
    T[:3,3]=b[:3]
    return T
def init(out):
    files=[*X.glob('*.trace.json'),X/'bundle.json',X/'set.json',X/'world.json',X/'online.json',
        X/'manifest.sha256',H/'pair/F1.trace.json',H/'bundle.json',*sorted((old/'coverage').glob('*.json')),
        *sorted((H/'extended').glob('*.json')),Path('description/runtime/kinematics_v02.urdf'),
        Path('mobile_manipulator/assets/parallel_gripper_usd_colliders.json'),Path('description/parallel_gripper.usda')]
    dump(out/'inputs.json',{str(p):sha(p) for p in files})
    data=read(X/'set.json')
    cases={a['tag']:a for a in data['main']+data['hard']}
    outrows=[];hist={}
    worlds=read(X/'world.json')
    def add(src,bank,a,tag,key,r,base):
        if key not in worlds:
            worlds[key]=boxes(scene(key)[1])
        outrows.append(dict(source=src,bank=bank,tag=tag,scene=key,base=base,uid=r['uid'],allowed=r['allowed'],g=r['g'],rank=r.get('rank')))
        hist[tag]={k:r.get(k) for k in ['plan','stage','flip','reason']}
    for tag,a in cases.items():
        add('B6',a.get('group','main'),a,tag,a['scene'],a,a['base'])
    for k,l in read(X/'online.json').items():
        for j,a in enumerate(l):
            add('K4',k,a,f'K4_{k}_{j+1}',a['scene'],a,a['base'])
    for src,folder in [('B4',old/'coverage'),('B5',H/'extended')]:
        for f in sorted(folder.glob('*.json')):
            a=read(f)
            for group,v in (enumerate(a) if src=='B4' else a['bank'].items()):
                b=v if src=='B4' else a
                for r in sorted((x for x in v['rows'] if x.get('rank')),key=lambda x:x['rank']):
                    bank=f.stem+'_'+str(group)
                    add(src,bank,b,f'{src}_{bank}_{r["rank"]}',b['case']+':'+b['view'],r,b['base'])
    assert len({x['tag'] for x in outrows})==len(outrows)
    dump(out/'pool.json',outrows);dump(out/'history.json',hist)
    dump(out/'static.json',{k:[v for v in vs if v['kind']=='static'] for k,vs in worlds.items()})
    print(len(outrows),len(worlds))
if __name__=='__main__':
    import sys
    init(Path(sys.argv[1]))
