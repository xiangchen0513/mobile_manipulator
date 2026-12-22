"""宽体对照的离线几何诊断。合成设计只在此处及渲染时使用。"""
from pathlib import Path
from functools import lru_cache
from itertools import product
import sys
import numpy as np
from scipy.spatial import ConvexHull
from fixtures import designs,center,synth
from online import evaluate,observation,dump
from audit import csv_out,read
from viewer import render
from parts import hx,hy,tip,back,palm
from check import LINK6_COLLIDER_CENTER,LINK6_COLLIDER_HALF
from mobile_manipulator.perception.compound_geom_eval import (
    BoxSegment, CylinderSegment, _sample_box_surface, _sample_cylinder_surface)
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D,_fast_box_separation
from mobile_manipulator.perception.grasp_interface import GraspCandidateProposal

@lru_cache(None)
def geometry(key):
    v,f,p,ids=[],[],[],[]
    for i,(c,h) in enumerate(designs[key]):
        if key=='F2' and i==1:
            a=_sample_cylinder_surface(CylinderSegment('neck',18,74,c),n_theta=72,dz_m=1.5)
            theta=np.arange(64)*np.pi/32
            pts=np.array([[18*np.cos(t),18*np.sin(t),z] for t in theta for z in (144,218)])
        else:
            a=_sample_box_surface(BoxSegment(str(i),h,c),step_m=1.5)
            pts=np.array(list(product([-1,1],repeat=3)))*h+c
        f.extend(ConvexHull(pts).simplices+len(v))
        v.extend(pts)
        p.extend(a)
        ids.extend([i]*len(a))
    return np.array(v),np.array(f),np.array(p),np.array(ids)


def neck_gap(box):
    """OBB 与圆颈。沿 Z 裁剪后投影到 XY，求凸多边形到圆心的最小半径差。"""
    c,R,h=box
    pts=np.array(list(product([-1,1],repeat=3)))*h@R.T+c
    lo,hi=144,218
    if pts[:,2].min()>hi or pts[:,2].max()<lo:
        return max(pts[:,2].min()-hi,lo-pts[:,2].max())
    section=[p[:2] for p in pts if lo<=p[2]<=hi]
    for i,a in enumerate(pts):
        for bit in [1,2,4]:
            if i & bit:
                continue
            b=pts[i|bit]
            for z in [lo,hi]:
                if min(a[2],b[2])<z<max(a[2],b[2]):
                    section.append((a+(b-a)*((z-a[2])/(b[2]-a[2])))[:2])
    q=np.asarray(section)
    if len(q)>=3 and np.linalg.matrix_rank(q-q[0])==2:
        hull=ConvexHull(q)
        if max(hull.equations[:,-1])<=0:
            return -18.
        q=q[hull.vertices]
    delta=np.roll(q,-1,axis=0)-q
    t=np.clip(-(q*delta).sum(1)/np.maximum((delta*delta).sum(1),1e-16),0,1)
    return np.linalg.norm(q+t[:,None]*delta,axis=1).min()-18.


def classify(key,g,flip):
    _,_,p,ids=geometry(key)
    e=g.eef_position_w()*1000-center
    R=g.rotation_matrix(bool(flip))
    x,y,z=((p-e)@R).T
    h=g.resolved_pregrasp_opening_m()*500
    # 直线进近的完整扫掠 OBB，圆颈采用保守外包盒。
    def clearance(boxes):
        return min(_fast_box_separation((e+R@a,R,b),(np.array(c),np.eye(3),np.array(u)))
                   for a,b in boxes for c,u in designs[key])
    L=g.pregrasp_backoff_m*1000
    fingers=[(np.array([0,s*(h+hy),(tip+back-L)/2]),np.array([hx,hy,(tip-back+L)/2])) for s in (-1,1)]
    pa=(1000*np.array(LINK6_COLLIDER_CENTER)-[0,0,L/2],1000*np.array(LINK6_COLLIDER_HALF)+[0,0,L/2])
    clr=clearance(fingers+[pa])
    mask=(abs(x)<=hx)&(abs(y)<=h)&(z>=palm)&(z<=tip)
    diag=dict(part='不足',bands=[],clearance=round(float(clr),3),clean=False,through=False)
    if mask.sum()<6:
        return diag
    sides=[]
    for s in (-1,1):
        end=(s*y[mask]).max()
        band=mask&(s*y>=end-2)
        if band.sum()<3:
            return diag
        q=p[band].mean(0)
        index=int(np.bincount(ids[band]).argmax())
        sides.append(index)
        diag['bands'].append(dict(xyz=q.round(2),piece=index,y_mm=float(s*end)))
    lo,hi=[r['y_mm'] for r in diag['bands']]
    diag.update(span=round(hi-lo,2),offset=round((lo+hi)/2,2))
    if sides==[1,1]:
        diag['part']={'F1':'把杆','F2':'圆颈','F3':'凸缘'}[key]
    elif sides==[0,0]:
        diag['part']='主体局部'
    else:
        diag['part']='横梁或混合'
    if lo>=0 or hi<=0 or hi-lo<5 or hi-lo>80:
        return diag
    # 扫到两侧各自首次表面（非对称偏移单列，不宣称真实稳定）。
    closed=[(np.array([0,s*((h+d)/2+hy),(tip+back)/2]),np.array([hx,hy+(h-d)/2,(tip-back)/2]))
            for s,d in [(-1,-lo),(1,hi)]]
    sw=clearance(closed)
    if key=='F2':
        # 另列闭合阶段精确圆截面判定。进近保留外包盒保守检查。
        diag['box_sweep']=round(float(sw),3)
        c,u=designs[key][0]
        sw=min(min(neck_gap(box),_fast_box_separation(box,(np.array(c),np.eye(3),np.array(u))))
               for box in [(e+R@a,R,b) for a,b in closed])
    diag.update(sweep=round(float(sw),3),clean=bool(clr>0 and sw>=-1.5))
    if key=='F1' and sides==[1,1] and diag['clean']:
        # 在预开与闭合极限分别检查内指中轴穿过把孔的中面 x=0。
        for s,d in [(-1,-lo),(1,hi)]:
            passes=[]
            for gap in [h,d]:
                b=e+R[:,1]*s*(gap+hy)
                t=-b[0]/R[0,2] if abs(R[0,2])>1e-7 else -1
                q=b+t*R[:,2]
                passes.append(bool(back<t<tip and 56<q[1]<125 and 18<q[2]<126))
            if all(passes):
                diag.update(through=True,part='穿孔夹杆')
    return diag


def main(out):
    rows,table,scenes=[],[],{}
    for key in designs:
        v,f,_,_=geometry(key)
        case,env=synth(out,key)
        obs=observation(env)
        scenes[key]=dict(cloud=(obs.target_points_w[::30]*1000-center).round(2),vertices=v,faces=f,
            arrow=False,dir={'F0':'无','F1':'+Y','F2':'无 · 圆颈','F3':'无 · 凸缘'}[key])
        pools=[read(path) for path in sorted((out/'recheck').glob(key+'*.json'))]
        if key=='F1':
            p=GraspCandidateProposal('manual_bar','manual',tuple((center+[0,135,72])/1000),
                (1.,0.,0.),(0.,1.,0.),.020,pregrasp_opening_m=.046,tcp_offset_z_m=.142,
                extract_clear_x_m=.80)
            manual=evaluate(case,env,obs,'manual',[p],'2v',True)
            dump(out/'manual_F1.json',manual)
            pools.append(manual)
        for a in pools:
            for r in a['rows']:
                if not r['g']:
                    continue
                g=GraspPose6D(**r['g'])
                e=g.eef_position_w()*1000-center
                R=g.rotation_matrix(bool(r['flip']))
                diag=classify(key,g,r['flip'])
                table.append(dict(uid=r['uid'],key=key,method=a['method'],stage=r['stage'],rank=r['rank'],
                    selected=r['uid']==a['selected'],**diag))
                rows.append(dict(id=r['uid'],scene=key,e=e.round(3),R=R.round(6),pred=round(g.grasp_width_m*1000,2),
                    pre=round(g.resolved_pregrasp_opening_m()*1000,2),diag=diag,history=[],stage=r['stage'],
                    online='独立探针' if a['method']=='manual' else '预算外' if (r['rank'] or 0)>16 else r['stage'],
                    reason=r['reason'],flip='' if r['flip'] is None else str(r['flip']),rank=r['rank'],
                    win=r['uid']==a['selected'] and a['method']!='manual',manual=a['method']=='manual',measured=False))
    dump(out/'wide.json',table)
    csv_out(out/'wide.csv',[{k:v for k,v in r.items() if k!='bands'} for r in table])
    dump(out/'designs.json',designs)
    for t in table:
        if t['stage']=='ok' or t['method']=='manual':
            print(*[t.get(k) for k in ['uid','rank','part','clearance','sweep','span','offset','stage']])
    order=[]
    for key in ['F1','F1','F2','F3','F0']:
        pool=[r for r in rows if r['scene']==key and r['manual']==(len(order)==0)]
        order.append(max(pool,key=lambda r:(r['stage']=='ok',r['diag']['clean'],r['diag']['through'],r['diag']['part'] in ('凸缘','圆颈','把杆'),-(r['rank'] or 999))))
    rows=order+[r for r in rows if r not in order]
    render(out,'wide',dict(title='超宽主体 · 局部结构对照',rows=rows,scenes=scenes,points=[],
            quick=['手选穿孔','网络 · 带把','网络 · 圆颈','网络 · 凸缘','网络 · 无把']))


if __name__=='__main__':
    main(Path(sys.argv[1]))
