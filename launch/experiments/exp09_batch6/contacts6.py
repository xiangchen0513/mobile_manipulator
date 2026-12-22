"""Unique simulation steps. Force evidence = nonzero reported impulse."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from parts import axes,origin,pose_matrix,hx,hy,tip,back
from audit import read,dump,csv_out

def summarize(out):
    groups=defaultdict(list)
    contacts=[]
    states=[]
    verdicts=[]
    for sub in [out,out/'pair']:
        if not (sub/'physical.json').exists():
            continue
        for t in read(sub/'physical.json')['trials']:
            if t['executed']:
                verdicts.append(dict(**{k:v for k,v in t.items() if k!='contact_audit'},
                    strict=t['success'] and not t['contact_audit']['any_unexpected_contact'],
                    unexpected=t['contact_audit']['unexpected_counts']))
        for f in sorted(sub.glob('*.trace.json')):
            a=read(f)
            key=a['key']
            rows=a['rows']
            assert [r['step'] for r in rows]==list(range(len(rows)))
            p0=rows[0]['pos']
            R0=pose_matrix(p0,rows[0]['quat'])[:3,:3]
            close=None
            for r in rows:
                T=pose_matrix(r['pos'],r['quat'])
                R=T[:3,:3]
                b,l,h=np.array(r['bodies'])
                M=pose_matrix(b[:3],b[3:])[:3,:3]
                gap=np.linalg.norm(l[:3]-h[:3])*1000-2*hy
                rel=(T[:3,3]-b[:3])@M*1000
                if r['phase']=='close':
                    close=rel
                tilt=np.degrees(np.arccos(np.clip(R[:,2]@R0[:,2],-1,1)))
                shift=(T[:3,3]-p0)*1000
                through=[]
                if key.endswith(('F1_34','F1_48')):
                    d=M[:,2]@R
                    for side,u in zip('LR',[l,h]):
                        c=(u[:3]-T[:3,3])@R*1000
                        z=-c[0]/d[0] if abs(d[0])>1e-7 else 1e5
                        p=c+d*z
                        if abs(z)<(tip-back)/2 and 56<p[1]<125 and abs(p[2])<54:
                            through.append(side)
                step=dict(key=key,step=r['step'],phase=r['phase'])
                states.append(dict(**step,gap=gap,dx=shift[0],dy=shift[1],dz=shift[2],tilt=tilt,
                    slip=np.linalg.norm(rel-close) if close is not None else None,through=''.join(through)))
                for i in r['imp']:
                    robot=next(s.split('/')[3] for s in i['pair'] if '/Robot/' in s)
                    obj=next(s.split('/')[-1] for s in i['pair'] if '/Scene/' in s)
                    p=(np.array(i['position'])-T[:3,3])@R
                    if 'C08' in key:
                        p=(p-origin)@axes
                        obj='handle_zone' if p[0]>.047 else 'cup_zone'
                    xyz=p*1000
                    assert i['impulse'] is not None
                    rec=dict(**step,robot=robot,part=obj,x=xyz[0],y=xyz[1],z=xyz[2],gap=gap,
                             sep=i['sep']*1000,impulse=np.linalg.norm(i['impulse']))
                    groups[key,r['phase'],robot,obj].append(rec)
                    contacts.append(rec)
    csv_out(out/'contacts.csv',contacts)
    csv_out(out/'states.csv',states)
    csv_out(out/'verdicts.csv',verdicts)
    summary=[]
    for (key,phase,robot,part),rows in groups.items():
        pos={x['step'] for x in rows if x['sep']>0}
        neg={x['step'] for x in rows if x['sep']<=0}
        force=[x for x in rows if x['impulse']>0]
        med=np.median([[x[k] for k in 'xyz'] for x in (force or rows)],axis=0)
        summary.append(dict(key=key,phase=phase,robot=robot,part=part,steps=len(pos|neg),positive=len(pos),positive_only=len(pos-neg),
                nonpositive=len(neg),force=len({x['step'] for x in force}),min_sep=min(x['sep'] for x in rows),
                max_impulse=max(x['impulse'] for x in rows),median=med.round(2),force_location=bool(force)))
    csv_out(out/'contact_summary.csv',summary)
    dump(out/'contacts.json',summary)
if __name__=='__main__':
    summarize(Path(sys.argv[1]))
