"""Matched post-step channels. Also report aborted trajectories without endpoint credit."""
from common7 import *
import sys
def run(out):
    d=out/'phys'
    trials=read(d/'physical.json')['trials']
    a=read(d/'A_C02_2v.trace.json')['rows']
    ff=read(d/'FF_C02_2v.abort.json')['rows']
    old=read(X/'cu_C02_2v.trace.json')['rows']
    def m(r,k):return np.asarray([x[k] for x in r])
    def am(x):return np.abs(x).max()
    print('baseline repeat q cmd root',len(old),*[am(m(old,k)-m(a[:len(old)],k)) for k in ('arm','cmd','root')])
    print('init delta',*[am(m(a[:1],k)-m(ff[:1],k)) for k in ('arm','cmd','root')])
    print('same prefix cmd',am(m(a[:len(ff)],'cmd')-m(ff,'cmd')))
    details=[]
    for key,rows in [('A',a),('FF',ff)]:
        q=m(rows,'arm');v=m(rows,'vel');cmd=m(rows,'cmd')
        assert am(q-m(rows,'raw_q'))==0 and am(v-m(rows,'raw_vel'))==0
        feed=m(rows,'request')
        assert am(feed-m(rows,'readback'))==0 and am(feed-m(rows,'actuation'))==0
        print(key,'model_previous_error',am(feed[1:]-m(rows,'factor')[1:,None]*m(rows,'gravity')[:-1]),'kp kd',rows[-1]['stiff'][0],rows[-1]['damp'][0])
        diff=np.diff(q,axis=0,prepend=q[:1])*120
        for ph in [*dict.fromkeys(x['phase'] for x in rows),'matched13_119']:
            if ph in ('init','preopen'):continue
            ix=np.arange(13,len(ff)) if ph.startswith('matched') else np.where(m(rows,'phase')==ph)[0]
            i=ix[-1];tail=ix[-60:]
            e=q-cmd
            def rms(x):return np.mean(x**2)**.5
            rec=dict(run=key,phase=ph,n=len(ix),step=i,q3=q[i,2],cmd3=cmd[i,2],err3=e[i,2],max_err=am(e[ix]),
                vel3=v[i,2],diff3=diff[i,2],vmax=am(v[ix]),dmax=am(diff[ix]),rms_gap=rms(v[tail]-diff[tail]),
                rms_vel=rms(v[tail]),rms_diff=rms(diff[tail]),max_feed=am(feed[ix]),max_ratio=am(feed[ix]/m(rows,'effort')[ix]),
                projected_ratio=am(m(rows,'projected')[ix]/m(rows,'effort')[ix]),
                impulse_steps=sum(any(np.linalg.norm(y['impulse'])>0 for y in rows[k]['imp']) for k in ix))
            details.append(rec)
            if ph in ('dry_hold','ff_static','restored','matched13_119'):print(key,ph,*[round(x,6) for x in list(rec.values())[4:]])
    csv_out(out/'drive.csv',details)
    print('audit',trials[0]['contact_audit']['unexpected_counts'],str(trials[0]['contact_audit']['unexpected_examples'][0])[:360])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    st=[x for x in __import__('csv').DictReader((out/'new_steps.csv').open(encoding='utf-8-sig')) if x['phase'] in ['dry_hold','ff_static','restored']]
    t=np.arange(len(st))/120
    for col,k,c in [(0,'tcp_z_mm','#1b6b8b'),(1,'velocity_gap','#963419')]:
        u=ax[0,col];u.plot(t,[float(x[k]) for x in st],color=c,lw=1.3)
        u.axvspan(1,2.4,color='#e1eede');u.axvline(1.4,color='#559977',ls=':');u.axvline(2.8,color='#559977',ls=':')
        u.set_xlabel('Hold time (s)');u.set_ylabel(['TCP height error (mm)','Max |reported - difference| (rad/s)'][col])
    ax[0,0].set_title('C02   /   no effort, feedforward, restore')
    ax[0,1].set_title('Same posture, simultaneous channels')
    for j,(r,key,c) in enumerate([(a[:len(ff)],'Baseline','#1b6b8b'),(ff,'Feedforward','#963419')]):
        t=np.arange(len(ff))
        if not j:ax[1,0].plot(t,m(r,'cmd')[:,2],ls='--',c='k',label='Target',lw=2.5)
        ax[1,0].plot(t,m(r,'arm')[:,2],c=c,label=key)
        ax[1,1].plot(t,(m(r,'arm')-m(r,'cmd'))[:,2],c=c,label=key)
    ax[1,1].axhline(.08,ls=':',c='k',label='Stop')
    for j,u in enumerate(ax[1]):
        u.legend(fontsize=8);u.set_xlabel('Step since audit started');u.set_ylabel(['q3 (rad)','q3 actual - target (rad)'][j])
    for u in ax.flat:u.grid(alpha=.2)
    fig.savefig(out/'C02_tracking.png',dpi=145)
if __name__=='__main__':run(Path(sys.argv[1]))
