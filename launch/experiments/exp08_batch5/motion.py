"""Compare ideal FK endpoints, measured links, target motion and reported contacts."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from audit import read,csv_out
from parts import pose_matrix
from local_mesh import init,Scan,world,pc,ph,hx,hy,back,tip,GraspPose6D,load_offline_gt_case,OBS

def relative(key):
    if key.startswith('F'):
        return np.array([1050,-35,572]),np.eye(3)
    gt=load_offline_gt_case(OBS/key)
    return gt.gt_target_pos*1000,pose_matrix(gt.gt_target_pos,gt.gt_target_quat)[:3,:3]

def measure(out):
    init(out)
    report=[]
    for t in read(out/'bundle.json')['trials']:
        key=t['case_id']
        src=out/'pair' if key.startswith('F') and (out/'pair').exists() else out
        f={'C06':'ycb_025_mug','C02':'box'}.get(key[:3],key)
        data=read(src/f'{f}.trace.json')
        v,faces=world(key)
        p0,R0=relative(key)
        local=(v-p0)@R0
        g=GraspPose6D(**t['grasp'])
        Rg=g.rotation_matrix(t['flipped_180'])
        for r in data['rows']:
            if r['phase'] not in ('init','approach','close'):
                continue
            a,l,h=np.array(r['bodies'])
            T=pose_matrix(r['pos'],r['quat'])
            M=pose_matrix(a[:3],a[3:])
            d=(a[:3]-g.eef_position_w())@Rg*1000
            angle=np.linalg.norm(Rotation.from_matrix(Rg.T@M[:3,:3]).as_rotvec())*180/np.pi
            v1=local@T[:3,:3].T+np.array(r['pos'])*1000
            p=(v1-a[:3]*1000)@M[:3,:3]
            scan=Scan(p,faces)
            c=(np.array([l,h])[:,:3]-a[:3])@M[:3,:3]*1000
            finger=scan.band(back,tip)
            hits=[scan.hit(finger,y,hy,0,(back+tip)/2) for y in c[:,1]]
            b=scan.band(pc[2]-ph[2],pc[2]+ph[2],pc[0],ph[0])
            palm=scan.hit(b,pc[1],ph[1],pc[0],pc[2])
            report.append(dict(key=key,phase=r['phase'],step=r['step'],dx=d[0],dy=d[1],dz=d[2],angle=angle,
                delta=np.linalg.norm(d),mesh_displacement=np.linalg.norm(v1-v,axis=1).max(),L=hits[0],R=hits[1],palm=palm))
        a=[r for r in report if r['key']==key and r['phase']=='approach']
        print(key,report[-len(a)-181]['mesh_displacement'],a[-1],*[sum(r[k] for r in a) for k in ['L','R','palm']])
    csv_out(out/'motion.csv',report)

if __name__=='__main__':
    measure(Path(sys.argv[1]))
