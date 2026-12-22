"""Generate synthetic RGB-D files separately from online inference."""
import sys
from pathlib import Path
import numpy as np
from hybrid import read,run,guard,old
from online import OBS,dump,sha

def layout(row,cfg):
    kind,x,y,yaw,neighbor=row
    a=np.deg2rad(yaw)
    R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    size=np.array(cfg['tall_mm' if kind=='tall' else 'U_body_mm'])
    parts=[([0,0,size[2]/2],size/2)]
    if kind=='U':
        w,h=cfg['U_inner_mm']
        dx,dy,dz=cfg['U_bar_mm']
        top=(dz-h)/2
        parts+=[([0,size[1]/2+w+dy/2,dz/2],[dx/2,dy/2,dz/2])]
        for z in [top/2,dz-top/2]:
            parts.append(([0,size[1]/2+w/2,z],[dx/2,w/2,top/2]))
    boxes=[(np.array([x,y,500])+R@c,h,R,True) for c,h in parts]
    if neighbor:
        d=np.array(cfg['neighbor_mm'])
        boxes.append((np.array([x,y,500+d[2]/2])+cfg['neighbor_offset_mm'],d/2,np.eye(3),False))
    return boxes

def render(out):
    cfg=read(out/'protocol.json')
    ref=next(OBS.glob('C06*'))
    hashes={}
    for key,row in cfg['holdout_mm_deg'].items():
        dest=out/'inputs'/key
        dest.mkdir(parents=True)
        meta=read(ref/'online_meta.json')
        meta.update(case_id=key,extra_online_meta={},target_class='box' if row[0]=='tall' else 'unknown',
                    mask_source='synthetic',seed=42,scene_version='exp08_holdout')
        for v in meta['views']:
            v['mask_source']='synthetic'
            d=dict(np.load(ref/v['file']))
            j,i=np.indices(d['depth_m'].shape)
            T=d['T_world_optical']
            ray=np.stack([i,j,np.ones_like(i)],-1)@np.linalg.inv(d['K']).T@T[:3,:3].T
            depth=np.full(i.shape,np.inf)
            mask=np.zeros(i.shape,bool)
            for c,h,R,target in layout(row,cfg):
                p=(T[:3,3]*1000-c)@R
                with np.errstate(divide='ignore',invalid='ignore'):
                    a,b=(-np.array(h)-p)/(ray@R),(np.array(h)-p)/(ray@R)
                near,far=np.minimum(a,b).max(2),np.maximum(a,b).min(2)
                hit=(near>0)&(near<=far)&(near<depth)
                depth[hit],mask[hit]=near[hit],target
            valid=np.isfinite(depth)
            v.update(target_mask_pixels=int(mask.sum()),target_valid_depth_pixels=int(mask.sum()),obstacle_mask_pixels=int((valid&~mask).sum()))
            d.update(rgb=np.zeros_like(d['rgb']),depth_m=np.where(valid,depth/1000,0).astype('f'),
                     valid_depth=valid,target_mask=mask,obstacle_mask=valid&~mask)
            np.savez_compressed(dest/v['file'],**d)
            print(key,v['file'],mask.sum(),d['obstacle_mask'].sum())
        dump(dest/'online_meta.json',meta)
        hashes.update({str(f):sha(f) for f in dest.iterdir()})
    dump(out/'hold_inputs.json',hashes)

def infer(out):
    sys.addaudithook(guard)
    import torch,time
    from mobile_manipulator.perception.edgegrasp_adapter import EdgeGraspNetGenerator
    assert torch.cuda.is_available() and torch.cuda.current_device()==0
    t=time.perf_counter()
    gen=EdgeGraspNetGenerator(use_vn=False,device='cuda',sample_number=32,max_edges_per_call=1500)
    print(torch.cuda.get_device_name(0),'constructor',time.perf_counter()-t,flush=True)
    dst=out/'live'
    dst.mkdir(exist_ok=True)
    for path in [*sorted((old/'observed').glob('C*')),*sorted((out/'inputs').glob('L*'))]:
        hold=path.name.startswith('L')
        for v in (['2v'] if hold else ['1v','2v']):
            for order in (['CS','SC','C','S'] if hold else ['CS']):
                f=dst/f'{path.name[:3]}_{v}_{order}.json'
                if not f.exists():
                    r=run(path,v,order,gen=gen)
                    dump(f,r)
                    print(f.stem,len(r['seq']),r['winner'],r['wall_ms'],flush=True)
if __name__=='__main__':
    globals()[sys.argv[1]](Path(sys.argv[2]))
