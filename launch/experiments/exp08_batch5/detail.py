"""Diagnostic joins only. Unit mm in local tool and object frames."""
from pathlib import Path
from collections import Counter
from scipy.spatial.transform import Rotation
import sys,csv
import numpy as np
from online import dump,OBS,env_for,observation
from hybrid import read,old,prefix
from audit import csv_out
from check import GraspPlanner6D,GraspPose6D
from parts import pose_matrix
from local_mesh import init,analyze,world
from holdout import layout

def finish(out):
    init(out)
    stats=[]
    for t in read(out/'bundle.json')['trials']:
        k=t['case_id']
        f=('pair/' if (out/'pair').exists() else '')+k if k[0]=='F' else 'box' if k[:3]=='C02' else 'ycb_025_mug'
        rows=read(out/(f+'.trace.json'))['rows']
        r=[i for i in rows if i['phase']=='approach'][-1]
        g=GraspPose6D(**t['grasp'])
        p=GraspPlanner6D(table_height_m=.5)
        b=env_for(next(OBS.glob('C06*')) if k.startswith('F') else OBS/k,'2v')[0].base_pose_w
        obs=pose_matrix(r['bodies'][0][:3],r['bodies'][0][3:])
        for ref,q in [('ideal',None),('planned',t['segments']['approach'][-1]),('measured',r['arm'])]:
            e,R=p.ik.tcp_world_pose(b,q,0.) if ref!='ideal' else (g.eef_position_w(),g.rotation_matrix(t['flipped_180']))
            d=(obs[:3,3]-e)*1000
            stats.append(dict(key=k,ref=ref,dx=d[0],dy=d[1],dz=d[2],norm=np.linalg.norm(d),
                        rot=Rotation.from_matrix(obs[:3,:3]@R.T).as_rotvec(degrees=True)))
    csv_out(out/'tracking.csv',stats)
    cfg=read(out/'protocol.json')
    rows=[]
    budgets=[]
    audit=[]
    for key in cfg['holdout_mm_deg']:
        base=out/'extended'
        bank={src:read(base/f'{key}_2v_{src}.json')['bank'][src] for src in 'CS'}
        for order in cfg['orders']:
            for K in cfg['budgets']+[999]:
                seq=prefix(bank,order,K)
                u=seq[-1][0] if seq and seq[-1][-1]=='ok' else None
                if K==16:
                    ref=read(out/f'live/{key}_2v_{order}.json')
                    assert ref['winner']==u
                budgets.append(dict(key=key,order=order,K=K,uid=u,n=len(seq)))
        for src,a in bank.items():
            local=[r for r in a['rows'] if r['rank']]
            states=Counter(r['stage'] for r in local)
            rows.append(dict(key=key,src=src,n=len(a['rows']),local=len(local),stages=dict(states),
                        rejected=dict(Counter(r['reason'] for r in a['rows'] if not r['rank']))))
            if key>='L05':
                for r in local:
                    g=GraspPose6D(**r['g'])
                    pieces=layout(cfg['holdout_mm_deg'][key],cfg)
                    c,h,R,_=pieces[1]
                    point=(np.asarray(g.grasp_center_w)*1000-c)@R
                    d=np.linalg.norm(np.maximum(np.abs(point)-h,0))
                    audit.append(dict(key=key,uid=r['uid'],rank=r['rank'],rod_center_distance_to_box=d,
                            stage=r['stage'],reason=r['reason'],**analyze(key,dict(r,flip=r['allowed'][0]))))
    csv_out(out/'holdout.csv',rows)
    csv_out(out/'hold_budget.csv',budgets)
    csv_out(out/'rod_diagnostic.csv',audit)
    for k in list(cfg['holdout_mm_deg'])[4:]:
        group=[r for r in audit if r['key']==k]
        print(k,Counter((r['stage'],r['state']) for r in group),[(r['rank'],r['state']) for r in group if r['rod_center_distance_to_box']<5][:12])
    for v in ('1v','2v'):
        ref=read(out/f'clean/C10_{v}_CS.json')
        assert read(out/f'restored_{v}.json')['seq']==ref['seq']
    sec=read(out/'sections.json')
    hist=[]
    for t in csv.DictReader((old/'history.csv').open(encoding='utf-8-sig')):
        u=t['uid']
        s=sec.get(u,{})
        hist.append(dict(**t,offline=s.get('state'),audit_flip=s.get('flip'),part=s.get('part')))
    csv_out(out/'historical.csv',hist)
    print('old',Counter((r.get('old'),r['state']) for r in sec.values() if r['selected'] and 'old' in r))
    print('full',Counter((r.get('old'),r['state']) for r in sec.values() if 'old' in r))
if __name__=='__main__':
    finish(Path(sys.argv[1]))
