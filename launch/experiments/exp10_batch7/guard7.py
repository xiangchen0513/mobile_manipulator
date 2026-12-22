"""Veto only. Never provides poses or corrections to the controller."""
from common7 import *
from local_mesh import init,Scan,world,hy
import sys
def main(folder):
    init(folder.parent)
    old=read(folder.parent/'old_stats.json')
    res=[]
    for t in read(folder/'bundle.json')['trials']:
        if not t['trial_id'].startswith('FF_'):continue
        tr=read(folder/(t['trial_id']+'.trace.json'))
        rows=tr['rows']
        goal=GraspPose6D(**t['grasp'])
        base=next(x['base'] for x in read(X/'set.json')['main'] if x['tag']==t['tag'])
        ref=next(x for x in old if x['key']=='cu_'+t['tag'] and x['phase']=='approach')
        v,f=world(t['case_id'])
        ap=[r for r in rows if r['phase']=='approach']
        peak=120*np.abs(np.diff([r['arm'] for r in ap],axis=0)).max()
        hits=0
        for r in ap:
            a,l,h=map(pose,r['bodies'])
            gap=np.linalg.norm(l[:3,3]-h[:3,3])*500-hy
            hits+=any(Scan((v-a[:3,3]*1000)@a[:3,:3],f).sweep(gap,0)[1])
        pos=fk.tcp_world_pose(base,t['segments']['approach_linear'][-1],goal.tcp_offset_z_m)[0]
        z=(a[2,3]+goal.tcp_offset_z_m*a[2,2]-pos[2])*1000
        res.append(dict(key=t['trial_id'],peak=peak,hits=hits,z=z,pass_gate=bool(peak<=.45 and
            abs(z)<abs(ref['tcp_z_mm']) and (t['tag']!='C08_2v' or hits==0))))
    dump(folder/'gate.json',res)
    assert len(res)==3 and all(x['pass_gate'] for x in res)
if __name__=='__main__':
    main(Path(sys.argv[1]))
