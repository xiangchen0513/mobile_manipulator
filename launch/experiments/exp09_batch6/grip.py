"""Use authored convex hulls in measured finger body frames. No simulator."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from parts import origin,axes,pose_matrix
from audit import read,csv_out
from freeze import H

def inspect(out):
    v=np.load(out/'left.npy')*1000
    hull=ConvexHull(v)
    edges=np.unique(np.sort(np.concatenate([hull.simplices[:,[j,(j+1)%3]] for j in range(3)]),axis=1),axis=0)
    # Section at x=0. A point strictly inside the aperture suffices as a witness.
    rows=[]
    for key in ['self_F1_34','cu_F1_34','cu_C08_2v','b5_F1_48']:
        data=read(H/'pair/F1.trace.json' if key=='b5_F1_48' else out/(key+'.trace.json'))['rows']
        for r in data:
            if r['phase'] not in ['approach','close','micro_lift','extract','post_lift','hold']:
                continue
            T=pose_matrix(r['pos'],r['quat'])
            b,l,h=np.array(r['bodies'])
            M=pose_matrix(b[:3],b[3:])
            A=np.linalg.inv(M)@T
            if r['phase'] in ['approach','close']:
                ref=A
            row=dict(key=key,phase=r['phase'],step=r['step'],relative_rotation_deg=np.rad2deg(Rotation.from_matrix(A[:3,:3]@ref[:3,:3].T).magnitude()))
            if 'F1' in key:
                mat=np.linalg.inv(T)@pose_matrix(l[:3],l[3:])
                u=v@mat[:3,:3].T+mat[:3,3]*1000
                a,c=u[edges[:,0]],u[edges[:,1]]
                keep=(a[:,0]*c[:,0]<0)
                a,c=a[keep],c[keep]
                z=a-(c-a)*(a[:,0]/(c[:,0]-a[:,0]))[:,None]
                def inside(pts):
                    return (pts[:,1]>56)&(pts[:,1]<125)&(abs(pts[:,2])<54)
                row.update(max_x=u[:,0].max(),section=len(z),hole_witness=bool(inside(z).any()),
                    axis_max_x=mat[0,3]*1000+abs(mat[0,2])*33.46467,
                    vertex_x_in_yz=float(u[inside(u),0].max()) if inside(u).any() else None)
            else:
                for side,f in zip('LR',[l,h]):
                    tip=(pose_matrix(f[:3],f[3:])@np.array([0,0,.03346467,1]))[:3]
                    for label,p in [('body',f[:3]),('tip',tip)]:
                        coord=((p-T[:3,3])@T[:3,:3]-origin)@axes*1000
                        row[side+label+'_xyz']=coord.tolist()
                        row[side+label+'_r']=np.linalg.norm(coord[:2])
            rows.append(row)
        for phase in ('approach','close','micro_lift','hold'):
            a=[x for x in rows if x['key']==key and x['phase']==phase]
            if a:
                r=a[-1]
                print(key,phase,len(a),sum(x.get('hole_witness',False) for x in a),
                    [round(r[n],2) for n in ('max_x','axis_max_x','relative_rotation_deg','Lbody_r','Rbody_r','Ltip_r','Rtip_r') if n in r])
    csv_out(out/'finger.csv',rows)
if __name__=='__main__':
    inspect(Path(sys.argv[1]))
