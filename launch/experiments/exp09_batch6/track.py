"""6C. Align by physics step. Distinguish planned, commanded, measured and reported pose."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from freeze import H,read,GraspPose6D
from audit import csv_out
from parts import pose_matrix
from local_mesh import pc,tip
from online import GraspPlanner6D
fk=GraspPlanner6D(table_height_m=.5).ik

def endpoints(t,rows,base,name):
    g=GraspPose6D(**t['grasp'])
    seg=t['segments']
    off=np.array([[0,0,0],[0,0,g.tcp_offset_z_m],[0,0,tip/1000],pc/1000])
    def fk_points(b,q):
        e,R=fk.tcp_world_pose(b,q,0.)
        return e+off@R.T
    for phase in ['pregrasp','probe_hold','approach','dry_hold','close']:
        a=[r for r in rows if r['phase']==phase]
        if not a:
            continue
        pre=phase in ['pregrasp','probe_hold']
        q=np.array(next(seg[k][-1] for k in (['pregrasp','free_to_pregrasp'] if pre else ['approach','approach_linear']) if k in seg))
        r=a[-1]
        arm=np.array(r['arm'])
        R=g.rotation_matrix(t['flipped_180'])
        ideal=g.eef_position_w()+off@R.T-R[:,2]*g.pregrasp_backoff_m*int(pre)
        link=r['bodies'][0]
        actual=link[:3]+off@pose_matrix(link[:3],link[3:])[:3,:3].T
        plan=fk_points(base,q)
        meas=fk_points(base,arm)
        rec=dict(trial=name,phase=phase,step=r['step'],n=len(a),peak_vel10_deg_s=float(np.max(abs(np.diff(np.array([i['arm'] for i in a[-11:]]),axis=0)))*120*180/np.pi),
                 force_steps=sum(any(np.linalg.norm(i['impulse'])>0 for i in u['imp']) for u in a))
        for j,err in enumerate(np.rad2deg(arm-q)):
            rec[f'q{j+1}_deg']=err
        for i,k in enumerate(['flange','tcp','tip_mid','palm']):
            for label,delta in [('plan_ideal',plan-ideal),('meas_plan',meas-plan),('link_meas',actual-meas),('link_plan',actual-plan)]:
                rec[k+'_'+label+'_z_mm']=delta[i,2]*1000
        if 'cmd' in r:
            rec['cmd_plan_max_deg']=np.max(abs(np.rad2deg(r['cmd']-q)))
            rec['base_fk_residual_mm']=np.linalg.norm(actual[0]-fk_points(r['base'],arm)[0])*1000
            rec['cmd_error_deg']=np.rad2deg(arm-r['cmd'])
            rec['force_drive_counterfactual_deg']=-np.rad2deg(np.array(r['gravity'])/r['stiff'])
            rec['gravity_nm']=r['gravity']
        print(name,phase,np.round(np.rad2deg(arm-q),3),round(rec['flange_link_plan_z_mm'],3),rec.get('force_drive_counterfactual_deg'))
        yield rec

def old(out):
    tracking=list(csv.DictReader((H/'tracking.csv').open(encoding='utf-8-sig')))
    ref={a['tag']:a for a in read(out/'set.json')['main']}
    result=[]
    for t in read(H/'bundle.json')['trials']:
        k=t['case_id']
        key={'F0':'F0_10','F1':'F1_48','C06':'C06_1v','C02':'C02_2v'}[k[:3]]
        f={'C06':'ycb_025_mug','C02':'box'}.get(k[:3],'pair/'+k)
        tr=read(H/(f+'.trace.json'))
        assert abs(tr['dt']-1/120)<1e-8
        rows=list(endpoints(t,tr['rows'],ref[key]['base'],key))
        z=next(float(i['dz']) for i in tracking if i['key']==k and i['ref']=='planned')
        assert abs(rows[1]['flange_link_plan_z_mm']-z)<1e-5
        result.extend(rows)
    csv_out(out/'old_tracking.csv',result)
if __name__=='__main__':
    old(Path(sys.argv[1]))
