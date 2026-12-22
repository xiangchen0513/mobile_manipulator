"""4F 独立射线合成。单位 mm。网络仅接收深度反投影点。"""
from dataclasses import replace
from itertools import product
import numpy as np
from online import OBS,load_online_observation_case,UnifiedLocalEnvironment

center=np.array([1050.,-35.,500.])
body=([0,0,72],[56,56,72])
designs={
    'F0':[body],
    'F1':[body,([0,135,72],[14,10,72]),([0,90.5,9],[14,34.5,9]),([0,90.5,135],[14,34.5,9])],
    'F2':[body,([0,0,181],[18,18,37])], # 圆颈
    'F3':[body,([-84,0,135],[28,56,9])],
}


def render(view,shape):
    K,T=view.K,view.T_world_optical
    j,i=np.indices(view.depth_m.shape)
    ray=np.stack([i,j,np.ones_like(i)],-1)@np.linalg.inv(K).T@T[:3,:3].T
    eye=T[:3,3]*1000-center
    depth=np.full(i.shape,np.inf)
    for n,(c,h) in enumerate(designs[shape]):
        p=eye-c
        with np.errstate(divide='ignore',invalid='ignore'):
            t1,t2=(-np.array(h)-p)/ray,(np.array(h)-p)/ray
            low,high=np.minimum(t1,t2),np.maximum(t1,t2)
            if shape=='F2' and n==1:
                a=(ray[:,:,:2]**2).sum(2)
                b=ray[:,:,:2]@p[:2]
                det=b**2-a*(p[:2]@p[:2]-h[0]**2)
                near=np.maximum((-b-np.sqrt(det))/a,low[:,:,2])
                far=np.minimum((-b+np.sqrt(det))/a,high[:,:,2])
            else:
                near,far=low.max(2),high.min(2)
        depth=np.minimum(depth,np.where((near>0)&(near<=far),near,np.inf))
    return np.where(np.isfinite(depth),depth/1000,0).astype('f')


def synth(out,shape,save=False):
    case=load_online_observation_case(next(OBS.glob('C06*')))
    views=[]
    for i,v in enumerate(case.views):
        f=out/f'{shape}_{i}.npz'
        if save:
            d=render(v,shape)
            np.savez_compressed(f,depth=d,K=v.K,T=v.T_world_optical)
        d=np.load(f)['depth']
        views.append(replace(v,depth_m=d,valid_depth=d>0,rgb=np.zeros_like(v.rgb),target_mask=d>0,
                             obstacle_mask=np.zeros_like(v.target_mask),mask_source='synthetic'))
    case=replace(case,case_id=shape,views=views,target_class='unknown',extra_online_meta={},mask_source='synthetic')
    return case,UnifiedLocalEnvironment.from_replay_case(case)


if __name__=='__main__':
    import sys
    from pathlib import Path
    from online import observation
    for k in designs:
        a,e=synth(Path(sys.argv[1]),k,True)
        pts=observation(e).target_points_w
        print(k,len(pts),np.ptp(pts,axis=0)*1000)
