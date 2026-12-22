"""Audit actual left finger in moving F1 body coordinates."""
import sys
from pathlib import Path
import numpy as np
from parts import pose_matrix,hx,hy,tip,back
from mobile_manipulator.tasks.grasp_executor_6dof import _fast_box_separation
from fixtures import designs
from audit import read,csv_out

def hole(out):
    data=[]
    for r in read((out/'pair' if (out/'pair').exists() else out)/'F1.trace.json')['rows']:
        Q=pose_matrix(r['pos'],r['quat'])[:3,:3]
        left=r['bodies'][1]
        R=Q.T@pose_matrix(left[:3],left[3:])[:3,:3]
        cen=(left[:3]-np.array(r['pos']))@Q*1000
        xyz=cen+R[:,2]*(tip-back)/2
        h0=np.array([hx,hy,(tip-back)/2])
        xmax=cen[0]+abs(R[0])@h0
        gap=min(_fast_box_separation((cen,R,h0),(np.array(c)-[0,0,72],np.eye(3),np.array(h)))
                for j,(c,h) in enumerate(designs['F1']) if j!=1)
        data.append(dict(step=r['step'],phase=r['phase'],tip_x=xyz[0],tip_y=xyz[1],tip_z=xyz[2],
                         max_x=xmax,non_rod_sat_mm=gap))
    csv_out(out/'hole.csv',data)
    for ph in ['approach','close','micro_lift','extract','post_lift','hold']:
        a=[r for r in data if r['phase']==ph]
        print(ph,a[-1]['tip_x'],max(r['max_x'] for r in a),min(r['non_rod_sat_mm'] for r in a))
if __name__=='__main__':
    hole(Path(sys.argv[1]))
