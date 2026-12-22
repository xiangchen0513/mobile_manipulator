"""4C、4D、4F 原生推理，先比较同种子与第二种子，再扩展。"""
from dataclasses import asdict
import hashlib
from pathlib import Path
import sys
import time
import torch
import numpy as np
from online import OBS,env_for,observation,dump,GG,VN,STD
from fixtures import synth,designs


def chunked(X,K,norm):
    # 与官方 L1 cdist + 排除自身 + topk 一致，每次只分配 512 行。
    assert norm==1
    dev=X.device
    pts=X.cpu()
    blocks=[]
    # 大点云先查 L1 近邻超集，仍用同设备同算子复算。边界近并列时退回全行。
    from scipy.spatial import cKDTree
    tree=cKDTree(pts.numpy())
    for i,block in enumerate(pts.split(512)):
        ds,ids=tree.query(block.numpy(),k=K+12,p=1)
        if np.all(ds[:,-1]-ds[:,K]>1.e-6):
            idx=torch.as_tensor(ids)
            d=torch.cdist(block[:,None,:],pts[idx],p=norm).squeeze(1)
            d[idx==torch.arange(len(block))[:,None]+i*512]=torch.inf
            v,j=torch.topk(d,K,dim=1,largest=False)
            blocks.append((v,torch.gather(idx,1,j)))
            continue
        dist=torch.cdist(block,pts,p=norm)
        dist[:,512*i:].diagonal().fill_(torch.inf)
        blocks.append(torch.topk(dist,K,dim=1,largest=False))
        del dist
    return tuple(torch.cat(t).to(dev) for t in zip(*blocks))


def generate(out,m):
    assert torch.cuda.is_available() and torch.cuda.current_device()==0
    print(torch.cuda.get_device_name(0),m,flush=True)
    if m==GG:
        import mobile_manipulator.perception.graspgenx_adapter as gg
        gg.CUSTOM_GRIPPER_DIR=out/'gripper'
        from functools import partial
        from unittest.mock import patch
        # 仅在加载两份本地 checkpoint 时按需映射，避免优化器状态同时驻留。
        with patch.object(torch, "load", partial(torch.load, mmap=True)):
            gen=gg.GraspGenXGenerator(num_grasps=200)
    else:
        from mobile_manipulator.perception.edgegrasp_adapter import EdgeGraspNetGenerator
        gen=EdgeGraspNetGenerator(use_vn=m==VN,device='cuda',sample_number=32,max_edges_per_call=1500)
    dst=out/'fresh'
    dst.mkdir(exist_ok=True)
    jobs=[(k,'2v',[42,42,43,44,45,46]) for k in ['C06','C08']]
    jobs+=[('C0'+str(i),'left',[42]) for i in range(5,9)]
    jobs+=[(k,'2v',[42]) for k in designs]
    if m==GG:
        from graspgenx.utils import point_cloud
        test=torch.tensor(observation(env_for(next(OBS.glob('C06*')),'2v')[1]).target_points_w[::10],dtype=torch.float32)
        ref=point_cloud.knn_points(test,20,1)[0]
        actual=chunked(test,20,1)[0]
        assert torch.equal(ref,actual)
        print('L1 top20 distances equal',len(test),flush=True)
        point_cloud.knn_points=chunked
    for key,view,seeds in jobs:
        case,env=synth(out,key) if key in designs else env_for(next(OBS.glob(key+'*')),view)
        obs=observation(env)
        if view=='left':
            assert len(env.view_records)==1 and env.view_records[0].view_name=='SV_left_oblique'
        for idx,seed in enumerate(seeds):
            file=dst/f'{key}_{view}_{m}_{seed}{"r" if idx==1 else ""}.json'
            if file.exists():
                continue
            gen.seed=seed
            t=time.perf_counter()
            if m==GG:
                res=gen.infer_pointcloud(obs.target_points_w)
                props=gen.proposals_from_result(res,obs,method_label=m)
            else:
                props,res=gen.generate(obs,max_return_grasps=150)
            elapsed=(time.perf_counter()-t)*1000
            dump(file,dict(method=m,key=key,view=view,seed=seed,gen_ms=elapsed,
                cloud_sha=hashlib.sha256(obs.target_points_w.tobytes()).hexdigest(),
                frames=[v.view_name for v in case.views],proposals=[asdict(p) for p in props]))
            print(file.name,len(props),round(elapsed),flush=True)


if __name__=='__main__':
    for method in sys.argv[2:]:
        generate(Path(sys.argv[1]),method)
