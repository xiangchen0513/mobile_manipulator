"""Post-freeze measurement. Reproject nominal and measured approaches on the archived target."""
from track import *
from local_mesh import init,Scan,world,hy
from freeze import dump
from contacts6 import summarize
from check import _self_plan_to_segments
from types import SimpleNamespace
def replay(t,rows,key,ref):
    v,f=world(t['case_id'])
    gap=GraspPose6D(**t['grasp']).resolved_pregrasp_opening_m()
    pts=t['segments'].get('approach',t['segments'].get('approach_linear'))
    def hits(p,R,gap):
        return np.array(Scan((v-p*1000)@R,f).sweep(gap*500,0)[1]).astype(int)
    lin=[hits(*fk.tcp_world_pose(ref['base'],q,0.),gap) for u,w in zip(pts,pts[1:]) for q in np.linspace(u,w,max(2,1+int(np.ceil(np.max(abs(np.subtract(w,u)))/.002))))]
    phases=[r for r in rows if r['phase']=='approach']
    actual=[];first=None
    for r in phases:
        b,l,h=np.array(r['bodies'])
        M=pose_matrix(b[:3],b[3:])[:3,:3]
        actual.append(hits(b[:3],M,np.linalg.norm(l[:3]-h[:3])-2*hy/1000))
        if first is None and any(np.linalg.norm(i['impulse'])>0 for i in r['imp']):
            first=r['step']
    return dict(key=key,nominal_n=len(lin),nominal_hits=np.sum(lin,axis=0),actual_n=len(actual),
        actual_hits=np.sum(actual,axis=0),first_geo=next((r['step'] for r,h in zip(phases,actual) if any(h)),None),first_impulse=first)

def main(out):
    init(out)
    summarize(out)
    cases={x['tag']:x for x in read(out/'set.json')['main']}
    obs=[];kin=[];counter=[]
    for t in read(out/'bundle.json')['trials']:
        key=t['trial_id']
        a=cases[key.split('_',1)[1]]
        if key=='self_F1_34':
            assert t['segments']==_self_plan_to_segments(SimpleNamespace(**a['ref_plan']),a['start'])
        tr=read(out/(key+'.trace.json'))
        rows=tr['rows']
        assert abs(tr['dt']-1/120)<1e-7
        if t['dry']:
            counter.append(replay(t,rows,key,a))
        for e in endpoints(t,rows,a['base'],key):
            r=rows[e['step']]
            root=pose_matrix(r['root'][:3],r['root'][3:])
            p,R=fk.tcp_world_pose([0,0,0],r['arm'],0.)
            e['root_residual_mm']=np.linalg.norm((root@np.r_[p,1])[:3]-r['bodies'][0][:3])*1000
            e['root_z_mm']=root[2,3]*1000
            e['state']=r['state']
            e['cmd_to_meas_z_mm']=(p-fk.tcp_world_pose([0,0,0],r['cmd'],0.)[0])[2]*1000
            e['end_vel_deg_s']=max(abs(np.degrees(r['vel'])))
            e['gravity_to_limit']=np.max(np.abs(np.divide(r['gravity'],r['effort'])))
            obs.append(e)
        for ph in dict.fromkeys(r['phase'] for r in rows):
            s=[r for r in rows if r['phase']==ph]
            if len(s)<3:
                continue
            def arr(k):
                return np.array([r[k] for r in s])
            cmd=arr('cmd')
            vel=arr('vel')
            kin.append(dict(key=key,phase=ph,n=len(s),state=s[-1]['state'],events=sum(bool(r['events']) for r in s),
                cmd_generated_rad=np.abs(cmd-arr('generated')).max(),peak_dq_deg=np.abs(np.degrees(arr('arm')-cmd)).max(),
                cmd_speed_rad_s=np.max(abs(np.diff(cmd,axis=0)))*120,peak_rad_s=np.max(abs(vel)),
                peak_rad_s2=np.max(abs(np.diff(vel,axis=0)))*120,hold_sd_deg=np.degrees(arr('arm')[-30:].std(0)).max(),
                base_delta_mm=np.linalg.norm(arr('base')[:,:2]-a['base'][:2],axis=1).max()*1000))
    for t in read(H/'bundle.json')['trials']:
        case=t['case_id'][:3]
        if case in ['C06','C02']:
            tag,f={'C06':('C06_1v','ycb_025_mug'),'C02':('C02_2v','box')}[case]
            counter.append(replay(t,read(H/(f+'.trace.json'))['rows'],'b5_'+tag,cases[tag]))
    csv_out(out/'tracking.csv',obs)
    csv_out(out/'phases.csv',kin)
    dump(out/'reprojection.json',counter)
if __name__=='__main__':
    main(Path(sys.argv[1]))
