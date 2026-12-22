"""逐步接触点转换到运动杯坐标，不使用抓取前杯姿代替。"""
import sys
import numpy as np
from collections import defaultdict
from pathlib import Path
from audit import read,dump,csv_out
from parts import axes,origin,pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import PARALLEL_FINGER_Q_MAX_M,PARALLEL_FINGER_MIN_GAP_M


def trace(out):
    data=read(out/'physical.trace.json')
    points=defaultdict(list)
    rows=[]
    for r in data['rows']:
        T=pose_matrix(r['pos'],r['quat'])
        for ev in r['events']:
            body=next(x.split('/')[3] for x in ev['pair'] if '/Robot/' in x)
            for pt in ev['contacts']:
                p=((np.array(pt['position'])-T[:3,3])@T[:3,:3]-origin)@axes*1000
                points[r['phase'],body].append([r['step'],*p])
                rows.append(dict(step=r['step'],phase=r['phase'],body=body,u=p[0],v=p[1],z=p[2],
                    separation_mm=pt['separation_m']*1000,gap_mm=1000*(PARALLEL_FINGER_MIN_GAP_M+2*PARALLEL_FINGER_Q_MAX_M*r['opening'])))
    csv_out(out/'contact.csv',rows)
    summary=[]
    for (phase,body),vals in points.items():
        vs=np.array(vals)
        xyz=vs[:,1:]
        summary.append(dict(phase=phase,body=body,steps=len(np.unique(vs[:,0])),n=len(vs),
            median=np.median(xyz,axis=0).round(2),radius=np.percentile(np.linalg.norm(xyz[:,:2],axis=1),[5,50,95]).round(2),
            u_range=xyz[:,0].min().round(2).item(),u_max=xyz[:,0].max().round(2).item()))
    dump(out/'contacts.json',summary)
    print(data['dt'],len(rows))
    for r in summary:
        print(*r.values())
    return rows


if __name__=='__main__':
    trace(Path(sys.argv[1]))
