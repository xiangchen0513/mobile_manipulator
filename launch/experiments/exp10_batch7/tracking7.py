"""Read-only measurements in the same 120 Hz post-step frame."""
from common7 import *
from local_mesh import pc,hy,tip,init,world,Scan
import sys

def run(out,folder,label):
    init(out)
    cases={x['tag']:x for x in read(X/'set.json')['main']}
    steps=[];summary=[]
    trials=read(folder/'bundle.json')['trials']
    for t in trials:
        key=t['trial_id']
        if folder==X and key not in ['cu_C02_2v','cu_C06_1v','cu_C08_2v']:
            continue
        path=folder/(key+'.trace.json')
        if not path.exists():
            path=folder/(key+'.abort.json')
            if not path.exists():continue
        case=cases[t.get('tag',key[3:])]
        g=GraspPose6D(**t['grasp'])
        data=read(path);rows=data['rows']
        dt=data['dt'] if 'dt' in data else read(folder/(key+'.config.json'))['dt']
        assert abs(dt-1/120)<1e-8 and all(i==r['step'] for i,r in enumerate(rows))
        v,f=world(t['case_id'])
        def arr(k):
            return np.asarray([r[k] for r in rows])
        q,vel,cmd=map(arr,['arm','vel','cmd'])
        diff=np.diff(q,axis=0,prepend=q[[0]])/dt
        dv=np.diff(diff,axis=0,prepend=diff[[0]])/dt
        parts=[]
        for i,r in enumerate(rows):
            if r['phase'] not in ('transit','pregrasp','probe_hold','approach','dry_hold','ff_static','restored','reverse','return'):
                continue
            ph=r['phase']
            root=pose(r['root'])
            b,left,right=map(pose,r['bodies'])
            pre=ph in ('transit','pregrasp','probe_hold')
            target=t['segments']['free_to_pregrasp' if pre else 'approach_linear'][-1]
            def frame(js):
                u,R=fk.tcp_world_pose([0,0,0],js,0.)
                return root[:3,:3]@u+root[:3,3],root[:3,:3]@R
            e,R=frame(cmd[i]);ea,Ra=frame(q[i])
            p,A=fk.tcp_world_pose(case['base'],target,0.)
            u,W=fk.tcp_world_pose(case['base'],cmd[i],0.)
            gap=np.linalg.norm(left[:3,3]-right[:3,3])-2*hy/1000
            rec=dict(key=key,phase=ph,step=i,cmd_read_max=np.max(abs(cmd[i]-r['generated'])),
                plan_to_cmd_deg=np.max(abs(np.degrees(cmd[i]-target))),
                fk_residual_mm=np.linalg.norm(b[:3,3]-ea)*1000,cmd_to_fk_z=(ea-e)[2]*1000,
                root_z_mm=root[2,3]*1000,root_effect_mm=(e-u)[2]*1000,
                deg=np.degrees(Rotation.from_matrix(R.T@b[:3,:3]).magnitude()),
                velocity=max(abs(vel[i])),speed=max(abs(diff[i])),acc=max(abs(dv[i])),
                velocity_gap=max(abs(vel[i]-diff[i])),hold=r['state']=='HOLD',gap=gap*1000,
                force_steps=int(any(np.linalg.norm(x['impulse'])>0 for x in r['imp'])),
                gravity_ratio=max(abs(np.divide(r['gravity'],r['effort']))))
            rec['err_deg']=np.max(abs(np.degrees(q[i]-cmd[i])))
            for j in range(6):
                z=cmd[i].copy();z[j]=q[i,j]
                rec[f'q{j+1}_mm']=1000*(frame(z)[0]-e)[2]
                rec[f'q{j+1}_deg']=np.degrees(q[i,j]-cmd[i,j])
                rec[f'g{j+1}']=r['gravity'][j]
            z=cmd[i].copy();z[[1,2,4]]=q[i,[1,2,4]]
            rec['q235_mm']=1000*(frame(z)[0]-e)[2]
            for name,pt in [('flange',[0,0,0]),('tcp',[0,0,g.tcp_offset_z_m]),('palm',pc/1000),
                    ('left',[0,g.resolved_pregrasp_opening_m()/2+hy/1000,tip/1000]),
                    ('right',[0,-g.resolved_pregrasp_opening_m()/2-hy/1000,tip/1000])]:
                T={'left':left,'right':right}.get(name)
                actual=b[:3,3]+b[:3,:3]@pt if T is None else T[:3,3]+T[:3,2]*.03346467
                err=(actual-(e+R@pt))*1000
                rec[name+'_cmd_mm']=np.linalg.norm(err)
                rec[name+'_z_mm']=(actual-(p+A@pt))[2]*1000
                if T is not None:
                    rec[name+'_deg']=np.degrees(Rotation.from_matrix(R.T@T[:3,:3]).magnitude())
            if ph in ('approach','dry_hold','ff_static','restored'):
                for name,pe,pr in [('cmd',e,R),('body',b[:3,3],b[:3,:3])]:
                    hit=Scan((v-1000*pe)@pr,f).sweep(gap*500,0)[1]
                    rec[name+'_hit']=int(any(hit))
                    rec[name+'_where']=str(hit)
            if 'actuation' in r:
                rec.update(feed_max_nm=max(abs(np.array(r['actuation']))),
                    raw_vel_error=max(abs(vel[i]-r['raw_vel'])),projected_ratio=max(abs(np.divide(r['projected'],r['effort']))))
            parts.append(rec)
        steps.extend(parts)
        for ph in ['ALL',*dict.fromkeys(r['phase'] for r in parts)]:
            a=[r for r in parts if ph=='ALL' or r['phase']==ph]
            idx=[r['step'] for r in a]
            def col(k):
                return np.array([r[k] for r in a])
            row=dict(a[-1],phase=ph,n=len(a),duration_s=len(a)*dt,
                    static_hit=sum(r.get('body_hit',0) for r in a),command_hit=sum(r.get('cmd_hit',0) for r in a),
                    forces=sum(col('force_steps')))
            for k in ['speed','velocity','velocity_gap','acc','deg','left_deg','right_deg','err_deg','flange_cmd_mm','tcp_cmd_mm','palm_cmd_mm','left_cmd_mm','right_cmd_mm','cmd_read_max','fk_residual_mm','projected_ratio','raw_vel_error']:
                if k in row:
                    row[k+'_p95'],row[k+'_max']=np.percentile(col(k),[95,100])
            row['lag_rms']=[float(np.sqrt(np.mean((vel[np.clip(np.add(idx,j),0,len(rows)-1)]-diff[idx])**2))) for j in [-1,0,1]]
            if ph!='ALL':
                row['hold_dwell_s']=(len(a)-1-max([i for i,x in enumerate(a) if not x['hold']],default=-1))*dt
                row['settle_after_hold_s']=next((j*dt for j in range(len(a)-11) if all(r['speed']<.005 and r['hold'] for r in a[j:])),None)
                if row['settle_after_hold_s'] is not None:
                    row['settle_after_hold_s']-=dt*(1+max([i for i,x in enumerate(a) if not x['hold']],default=-1))
            summary.append(row)
            if ph in ('pregrasp','probe_hold','approach','dry_hold'):
                print(key,ph,*[round(row[k],4) for k in ('flange_z_mm','tcp_z_mm','q235_mm','velocity','speed','static_hit')])
    csv_out(out/(label+'_steps.csv'),steps)
    dump(out/(label+'_stats.json'),summary)
    csv_out(out/(label+'_stats.csv'),summary)
if __name__=='__main__':
    run(Path(sys.argv[1]),X if sys.argv[2]=='old' else Path(sys.argv[2]),sys.argv[-1])
