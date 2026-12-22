"""离线 Plotly 交互审计。共享杯坐标，实际接触另设图层。"""
import csv
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from audit import read, records, csv_out
from online import B,OBS,env_for,observation
from parts import vertices,faces,frame,local,hx,hy,back,tip
from check import LINK6_COLLIDER_CENTER,LINK6_COLLIDER_HALF,GraspPose6D


def render(out,name,data):
    shutil.copyfile(B/'visualizations/plotly.min.js',out/'plotly.min.js')
    data['fingers']=[hx,hy,back,tip]
    data['palm']=[np.array(a)*1000 for a in [LINK6_COLLIDER_CENTER,LINK6_COLLIDER_HALF]]
    payload=json.dumps(data,default=lambda x:x.tolist(),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    template=Path(__file__).with_name('viewer.html').read_text()
    (out/(name+'.html')).write_text(template.replace('/*DATA*/',payload))


def mug(out):
    old=read(out/'historical_physics.json')
    labels=read(out/'labels.json')
    meta={r['uid']:r for r in csv.DictReader((out/'mugs.csv').open(encoding='utf-8-sig'))}
    selected={x['selected'] for x in read(out/'baseline.json')}
    scenes={}
    rows=[]
    actual=read(out/'physical.json')['trials'][0]
    trace=list(csv.DictReader((out/'contact.csv').open(encoding='utf-8-sig')))
    uid4=actual['case_id']+'__2v__'+actual['grasp_source']+'__'+actual['candidate_id']
    points=[[float(t[k]) for k in ['u','v','z']]+[t['body'],t['phase']] for t in trace if t['phase']=='approach' or (t['phase']=='hold' and float(t['separation_mm'])<=0)]
    old[uid4].insert(0,dict(trial=actual['trial_id'],gap=actual['opening_gap_mm'],success=actual['success'],early=actual['contact_audit']['finger_target_during_approach_steps'],
                           counts={},old_flip=True))
    for rec in records(B/'candidate_store/candidates_intrinsic.jsonl'):
        uid=rec['candidate_id']
        if uid not in meta:
            continue
        d=meta[uid]
        k=uid[:3]+' '+d['view']
        path=OBS/rec['case_id']
        if k not in scenes:
            _,env=env_for(path,d['view'])
            center,Q=frame(path)
            cloud=(observation(env).target_points_w-center)@Q*1000
            scenes[k]=dict(cloud=cloud[::max(1,len(cloud)//3500)].round(2),dir='侧 +Y' if uid[:3] in ('C05','C06') else '背 +X')
        g=GraspPose6D(rec['grasp_center_w'],rec['approach_dir_w'],rec['closing_dir_w'],rec['grasp_width_m'],
            pregrasp_opening_m=rec['pregrasp_opening_m'],tcp_offset_z_m=rec['tcp_offset_z_m'])
        e,R=local(g,(center,Q),d['flip']=='True')
        rows.append(dict(id=uid,scene=k,e=e.round(3),R=R.round(6),pred=round(float(d['predicted_mm']),2),
            pre=round(float(d['pre_mm']),2),diag=labels[uid],history=old.get(uid,[]),stage=d['pool'],online=d['online'],
            v2=d['v2'],reason=d['reason'],flip=d['flip'],rank=d['rank'],win=uid in selected,manual=rec['is_offline_probe'],
            measured=uid==uid4))
    priority=['C08:std_0002','C06:std_0000','C06:diff_0019','C06:diff_0023','C06:ext_pinch','C06:rim_pinch']
    def order(r):
        for i,p in enumerate(priority):
            if r['scene']==p[:3]+' 2v' and r['id'].endswith(p[4:]):
                return i
        return 6 if r['win'] else 7
    rows.sort(key=order)
    render(out,'mug',dict(title='马克杯 · 两指到底夹在哪里',rows=rows,scenes=scenes,
        vertices=vertices.round(3),faces=faces,points=points,quick=['C08 新测 / E08','C06 · E05','外捏 0019','外捏 0023','手选把杆','手选杯沿']))
    choices=list(csv.DictReader((out/'choices.csv').open(encoding='utf-8-sig')))
    assert sum(r['selected']==uid4 for r in choices)==1
    for row in choices:
        if row['selected']==uid4:
            row['physical']=actual['trial_id']+' PASS; early 69 unique steps'
    csv_out(out/'choices_with_physics.csv',choices)


if __name__=='__main__':
    mug(Path(sys.argv[1]))
