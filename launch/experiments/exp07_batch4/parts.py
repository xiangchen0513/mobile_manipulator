"""事后几何诊断。毫米制杯身坐标 (沿把手、横向、竖直)，不参与选择。"""
from pathlib import Path
import numpy as np
from mobile_manipulator.perception.observation_replay import load_offline_gt_case
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.perception.grasp_diagnostics import (
    FINGER_HALF_X_M, FINGER_HALF_Y_M, FINGER_TIP_Z_M, FINGER_BACK_Z_M, PALM_FRONT_Z_M)
from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_CANONICAL_BODY_CENTER_XY, MUG_CANONICAL_HANDLE_ANGLE_DEG)

hx,hy,tip,back,palm = np.array([FINGER_HALF_X_M,FINGER_HALF_Y_M,FINGER_TIP_Z_M,
                               FINGER_BACK_Z_M,PALM_FRONT_Z_M])*1000
theta=np.deg2rad(MUG_CANONICAL_HANDLE_ANGLE_DEG)
c,s=np.cos(theta),np.sin(theta)
axes=np.array([[c,-s,0],[s,c,0],[0,0,1]])
origin=np.r_[MUG_CANONICAL_BODY_CENTER_XY,0.]
mesh=np.load(Path('assets/ycb/processed/025_mug/025_mug_geom.npz'))
vertices=(mesh['vertices']-origin)@axes*1000
faces=mesh['faces']
surface=np.vstack((vertices,vertices[faces].mean(1)))


def frame(path):
    gt=load_offline_gt_case(path)
    T=pose_matrix(gt.gt_target_pos,gt.gt_target_quat)
    return T[:3,3]+T[:3,:3]@origin,T[:3,:3]@axes


def local(g,transform,flip):
    center,Q=transform
    return (g.eef_position_w()-center)@Q*1000,Q.T@g.rotation_matrix(bool(flip))


def parts(g,transform,flip=False):
    e,R=local(g,transform,flip)
    p=(surface-e)@R
    x,y,z=p.T
    h=g.resolved_pregrasp_opening_m()*500
    # 扫过完整厚指，另记预张开就有的干涉。只在掌前有效面上找两侧极值。
    strip=(abs(x)<=hx)&(z>=back)&(z<=tip)
    penetration=strip&(abs(y)>h)&(abs(y)<h+2*hy)
    swept=strip&(z>=palm)&(abs(y)<=h)
    out=dict(part='不足',open_inside=int(penetration.sum()),bands=[],actual_contact=None)
    if swept.sum()<6:
        return out
    patches=[]
    for sign in (-1,1):
        d=(sign*y[swept]).max()
        band=surface[swept&(sign*y>=d-2)]
        if len(band)<3:
            return out
        m=band.mean(0)
        frac=(band[:,0]>47).mean()
        out['bands'].append(dict(y_mm=round(sign*d,2),n=len(band),xyz=m.round(2),
                                 handle_fraction=round(float(frac),3)))
        patches.append(m)
    lo,hi=[b['y_mm'] for b in out['bands']]
    width=hi-lo
    out.update(span=round(width,2),first_gap=round(max(-lo,hi)*2,2))
    if width<=4 or lo>0 or hi<0:
        return out
    # 厚指末段取样。极值面外侧是否伸到上半杯腔内，不能只看指尖中心。
    for sign,yy,b in zip((-1,1),(lo,hi),out['bands']):
        grid=np.array(np.meshgrid(np.linspace(-hx,hx,9),yy+sign*np.linspace(1,2*hy,9),
                                  np.linspace(tip-20,tip,11))).reshape(3,-1).T@R.T+e
        inside=(np.linalg.norm(grid[:,:2],axis=1)<37)&(grid[:,2]>3)&(grid[:,2]<39)
        b['cavity_samples']=int(inside.sum())
    xy=np.array(patches)[:,:2]
    r=np.linalg.norm(xy,axis=1)
    angle=np.degrees(np.arccos(np.clip(xy[0]@xy[1]/max(r.prod(),1e-6),-1,1)))
    out['arc_deg']=round(float(angle),2)
    fractions=[b['handle_fraction'] for b in out['bands']]
    enters=[b['cavity_samples']>=3 for b in out['bands']]
    if min(fractions)>=.8 and xy[0,1]*xy[1,1]<0 and abs(R[1,1])>.6 and not any(enters):
        # 两指从把杆两侧夹闭；17 mm 径向窗容不下 31.93 mm 指，绝不据点位推断穿孔。
        out['part']='外捏把手'
    elif max(fractions)>.2:
        out['part']='混合'
    elif angle>125 and r.min()>32 and width>65 and not any(enters):
        out['part']='整杯'
    elif angle<65 and r.min()>30 and max(q[2] for q in patches)>30 and sum(enters)==1:
        out['part']='单壁'
    return out
