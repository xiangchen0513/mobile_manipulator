"""Open-loop diagnostic decomposition at observed timestamps. No control changes."""
from track import *
from freeze import dump
from local_mesh import Scan,init,world,hy

def run(out):
    init(out)
    cases={x['tag']:x for x in read(out/'set.json')['main']}
    stats={}
    detail=[]
    for trial in read(out/'bundle.json')['trials']:
        key=trial['trial_id']
        a=cases[key.split('_',1)[1]]
        rows=read(out/(key+'.trace.json'))['rows']
        ag=np.array([x['arm'] for x in rows])
        vel=np.array([x['vel'] for x in rows])
        cmd=np.array([x['cmd'] for x in rows])
        step_vel=np.diff(ag,axis=0)*120
        ap=[x['step'] for x in rows if x['phase']=='approach']
        def motion(v):
            return [float(np.max(abs(v))),float(np.max(abs(np.diff(v,axis=0)))*120)]
        rec=stats[key]=dict(command=motion(np.diff(cmd[ap],axis=0)*120),observed_diff=motion(step_vel[np.array(ap)-1]),
                             velocity_channel=motion(vel[ap]),trace_n=len(rows))
        if not trial['dry']:
            continue
        v,f=world(trial['case_id'])
        for i in ap:
            r=rows[i]
            A=pose_matrix(r['root'][:3],r['root'][3:])
            b,l,h=np.array(r['bodies'])
            half=(np.linalg.norm(l[:3]-h[:3])*1000-2*hy)/2
            d=dict(key=key,step=i)
            for name,ids in [('command',[]),('only2',[1]),('only3',[2]),('only5',[4]),('only235',[1,2,4]),('all',list(range(6)))]:
                js=cmd[i].copy()
                js[ids]=ag[i,ids]
                p,R=fk.tcp_world_pose([0,0,0],js,0.)
                e=A[:3,:3]@p+A[:3,3]
                if not ids:
                    z=e[2]
                d[name+'_z_mm']=1000*(e[2]-z)
                hits=Scan((v-e*1000)@A[:3,:3]@R,f).sweep(half,0)[1]
                d[name+'_hit']=any(hits)
            detail.append(d)
        for k in d:
            if k.endswith('_hit'):
                rec[k]=sum(int(x[k]) for x in detail if x['key']==key)
        print(rec,d)
    dump(out/'components.json',stats)
    csv_out(out/'components.csv',detail)
if __name__=='__main__':
    run(Path(sys.argv[1]))
