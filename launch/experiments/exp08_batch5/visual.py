"""Offline interactive inspection. Coordinates in mm relative to the flange."""
from pathlib import Path
import json,sys
from collections import defaultdict
import numpy as np
from parts import pose_matrix
from local_mesh import GraspPose6D,world,back,tip,hx,hy,pc,ph,boxes
from hybrid import read,old
from motion import relative
from online import dump

def measured(key,data):
    p0,R0=relative(key)
    result={}
    for stage in ['approach','close','micro_lift','extract','hold']:
        rows=[r for r in data['rows'] if r['phase']==stage]
        if not rows:
            continue
        r=rows[-1]
        T=pose_matrix(r['pos'],r['quat'])
        U=T[:3,:3]@R0.T
        a,l,h=np.array(r['bodies'])
        M=pose_matrix(a[:3],a[3:])[:3,:3]
        d=np.linalg.norm(l[:3]-h[:3])*1000-2*hy
        contacts=defaultdict(list)
        for row in rows:
            t=pose_matrix(row['pos'],row['quat'])
            for ev in row['imp']:
                force=np.linalg.norm(ev['impulse'])>0
                p=((ev['position']-t[:3,3])@t[:3,:3]@T[:3,:3].T+T[:3,3]-a[:3])@M*1000
                name='接近报告' if not force else '左指冲量' if 'left' in str(ev['pair']) else '右指冲量' if 'right' in str(ev['pair']) else '掌部冲量'
                contacts[name].append(p.round(2))
        result[stage]=dict(R=U.T@M,e=(a[:3]-T[:3,3])@U*1000+p0,gap=d,step=r['step'],
                            pts={k:v[::max(1,len(v)//600)] for k,v in contacts.items()})
    return result

def build(out):
    sections=read(out/'sections.json')
    meshes={}
    cases=[]
    trials={r['uid']:r for r in read(out/'bundle.json')['trials']}
    def add(key,g,r,uid,desc):
        if key not in meshes:
            v,f=world(key)
            meshes[key]=dict(v=v.round(5),f=f)
        a=sections.get(uid,{})
        scenes=dict(ideal=dict(e=g.eef_position_w()*1000,R=g.rotation_matrix(r['flip']),gap=g.resolved_pregrasp_opening_m()*1000,
                               L=g.pregrasp_backoff_m*1000,pts={}))
        if uid in trials:
            file={'C06':'ycb_025_mug','C02':'box'}.get(key[:3],('pair/' if (out/'pair').exists() else '')+key)
            scenes.update(measured(key,read(out/(file+'.trace.json'))))
        cases.append(dict(key=key,uid=uid,title=desc,frames=scenes,diag={k:a.get(k) for k in ['pre','old_gap','state','span','offset','first','external','hit']}))
    for t in trials.values():
        add(t['case_id'],GraspPose6D(**t['grasp']),dict(flip=t['flipped_180']),t['uid'],
            dict(F0='F0 · 首选夹棱 / 抬升失败',F1='F1 · 第48名探针 / 穿孔夹杆通过',C06='C06 · 单视首选 / 取出有接触报告',C02='C02 · 双视首选 / 取出有掌触')[t['trial_id'][3:]])
    cases[0],cases[1]=cases[1],cases[0]
    for file in sorted((old/'coverage').glob('C*.json'))+sorted((old/'recheck').glob('F1*')):
        for b in ([read(file)] if file.stem.startswith('F') else read(file)):
            for r in b['rows']:
                u=r['uid']
                if u not in sections or u in trials:
                    continue
                s=sections[u]
                if not (s['selected'] or u.startswith('F') or s.get('old') and s['state']!='过'):
                    continue
                add(b['case'],GraspPose6D(**r['g']),r,u,' · '.join([file.stem.split('_')[0],b['view'],u.split('__')[-1],'第%d名'%r['rank']]))
    for k,d in read(out/'controls.json').items():
        v,f=boxes([(c,h,np.eye(3)) for c,h in d.pop('objects')])
        meshes[k]=dict(v=v,f=f)
        cases.append(dict(key=k,uid=k,title='人工控制 · '+k,frames=dict(ideal=dict(e=[0]*3,R=np.eye(3),gap=60,L=80,pts={})),diag=d))
    for key in ['L01','L02','L05','L06','L07','L08']:
        order='S' if key>='L05' else 'C'
        b=read(out/f'extended/{key}_2v_{order}.json')
        r=next(r for r in b['bank'][order]['rows'] if (r['uid']==b['winner'] if b['winner'] else r['rank']==1))
        if r['flip'] is None:
            r['flip']=r['allowed'][0]
        add(key,GraspPose6D(**r['g']),r,r['uid'],key+(' · 首解 / 未执行' if b['winner'] else ' · std 第1名 / 关节链失败'))
    dump(out/'viewer.json',dict(meshes=meshes,cases=cases,grip=[hx,hy,back,tip,pc,ph]))
    template=Path(__file__).with_name('review.html').read_text()
    (out/'review.html').write_text(template.replace('/*DATA*/',(out/'viewer.json').read_text()).replace('/*PLOTLY*/',(old/'plotly.min.js').read_text()))
    print(len(cases))
if __name__=='__main__':
    build(Path(sys.argv[1]))
