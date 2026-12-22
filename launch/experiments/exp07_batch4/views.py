"""同起手构型下的视角、方向覆盖、种子配对。"""
import sys,csv
from pathlib import Path
import numpy as np
from collections import Counter
from online import OBS,NETS,env_for,observation,dump
from audit import read,csv_out
from parts import frame,parts
from check import GraspPose6D
from scipy.spatial.transform import Rotation


def match(a,b):
    if not a or not b:
        return 0
    from scipy.optimize import linear_sum_assignment
    p,R=zip(*a)
    q,T=zip(*b)
    d=np.linalg.norm(np.array(p)[:,None]-q,axis=2)
    same=np.einsum('aij,bij->ab',R,T)
    alt=np.einsum('aij,bij->ab',np.array(R)*[-1,-1,1],T)
    ok=(d<=.008)&(np.maximum(same,alt)>=1+2*np.cos(np.deg2rad(12)))
    i,j=linear_sum_assignment(~ok)
    return int(ok[i,j].sum())


def main(out):
    rows=[]
    seeds=[]
    detail={}
    for key in ['C05','C06','C07','C08']:
        path=next(OBS.glob(key+'*'))
        fr=frame(path)
        plans={}
        for v in ['1v','left','2v']:
            c,e=env_for(path,v)
            x=(observation(e).target_points_w-fr[0])@fr[1]*1000
            n=int((x[:,0]>47).sum())
            for m in NETS:
                if v=='left':
                    run=read(out/'recheck'/f'{key}_left_{m}_42.json')
                else:
                    run=next(a for a in read(out/'coverage'/f'{key}_{v}.json') if a['method']==m)
                assert run['q_start']==c.q_start_canon.tolist() and run['base']==list(c.base_pose_w)
                counts=Counter()
                poses=[]
                angles=set()
                for r in run['rows']:
                    if not r['g']:
                        continue
                    g=GraspPose6D(**r['g'])
                    if v=='left':
                        info=parts(g,fr,r['flip'])
                        detail[r['uid']]=info
                    else:
                        info=labels[r['uid']]
                    tag=info['part']
                    counts[tag]+=1
                    if r['rank']:
                        counts[tag+'_local']+=1
                        u=np.array(g.approach_dir_w)
                        angles.add((int(np.degrees(np.arctan2(u[1],u[0]))%360//30),
                                    int(np.degrees(np.arccos(np.clip(-u[2],-1,1)))//30)))
                    if r['stage']=='ok':
                        poses.append((g.grasp_center_w,g.rotation_matrix()))
                        counts[tag+'_ok']+=1
                plans[m,v]=poses
                prev=plans[m,'1v']
                common=match(prev,poses)
                rows.append(dict(case=key,method=m,view=v,frames=run['frames'],points=len(x),handle_pts=n,
                    directions=len(angles),raw=len(run['rows']),local=sum(bool(r['rank']) for r in run['rows']),
                    full=len(poses),added=len(poses)-common,lost=len(prev)-common,selected=run['selected'],
                    **counts))
        if key not in ['C06','C08']:
            continue
        for m in NETS:
            def get(seed):
                return read(out/'fresh'/f'{key}_2v_{m}_{seed}.json')['proposals']
            ref=get(42)
            for seed in ['42','42r','43','44','45','46']:
                a=get(seed)
                run=read(out/'recheck'/f'{key}_2v_{m}_{seed}.json') if seed!='42r' else None
                n=min(len(a),len(ref))
                dif=[np.linalg.norm(np.subtract(p['grasp_center'],q['grasp_center']))*1000 for p,q in zip(a,ref)]
                seeds.append(dict(case=key,method=m,seed=seed,n=len(a),identical=ref==a,
                    max_origin_delta_mm=max(dif),same_rank_origin_within_1mm=sum(d<1 for d in dif),
                    state=run['state'] if run else None,selected=run['selected'] if run else None,
                    gen_ms=run['gen_ms'] if run else None))
    dump(out/'left_labels.json',detail)
    csv_out(out/'views.csv',rows)
    csv_out(out/'seeds.csv',seeds)
    for k in ['C05','C06','C07','C08']:
        for v in ['1v','left','2v']:
            a=[r for r in rows if r['case']==k and r['view']==v]
            print(k,v,a[0]['handle_pts'],*[sum(r.get(col,0) for r in a) for col in ['外捏把手','单壁','full','added','lost']], [r['directions'] for r in a])
        for m in NETS:
            s=[r for r in seeds if r['case']==k and r['method']==m]
            if s:print(k,m,s[1]['identical'],s[1]['max_origin_delta_mm'],[r['seed'] for r in s if r['selected']])
    for v in ['1v','2v']:
        for m in NETS:
            b=[r for r in csv.DictReader((out/'budgets.csv').open(encoding='utf-8-sig')) if r['view']==v and r['method']==m and r['k']=='16']
            print(m,v,*[np.percentile([float(r[col]) for r in b],[50,100]).round(1) for col in ['gen_ms','screen_ms','plan_ms']])


if __name__=='__main__':
    out=Path(sys.argv[1])
    labels=read(out/'labels.json')
    main(out)
