"""Offline only. Compare four models on the same measured flange path in world millimetres."""
from filter7 import sat
from common7 import *
from fixtures import designs
from itertools import product
from scipy.spatial import ConvexHull
from mobile_manipulator.planning.curobo_xarm6_model import compute_held_object_spheres_in_link6
import sys
box=np.array(list(product([-1,1],repeat=3)))
parts=[(np.array(c)-[0,0,72],np.array(h)) for c,h in designs['F1']]
axes=['back','left','top','front','right','bottom']
def support(p,r=0.):
    return np.concatenate(((p+r).max(1),(-p+r).max(1)),1)
def transform(T,x):
    return T[:,:3,3][:,None,:]+x@T[:,:3,:3].transpose(0,2,1)
def geom(T,spec,b,B):
    cloud=[];dist=[]
    for c,h in spec:
        e=T[:,:3,3]+T[:,:3,:3]@c
        cloud.append(transform(T,c+h*box))
        dist.append(np.vstack([sat(e[i:i+128],T[i:i+128,:3,:3],np.broadcast_to(h,e[i:i+128].shape),b,B) for i in range(0,len(T),128)])/1000)
    return np.concatenate(cloud,axis=1),np.min(dist,axis=0)
def mm(T):
    m=T.copy();m[:3,3]*=1000
    return m
def main(out):
    w=read(X/'world.json')['F1:2v']
    proxy=w[-1];assert proxy['kind']=='target'
    b=np.array([x['p'] for x in w[:-1]])*1000
    B=np.array([x['size'] for x in w[:-1]])*500
    names=[x['name'].split('/')[4] for x in w[:-1]]
    assert all(s['kind']=='static' for s in w[:-1])
    cases=read(X/'set.json')['main']
    allrows=[];mins=[];sensitivity=[];figs=[]
    for key,tag,folder in [('self_F1_34','F1_34',X),('cu_F1_34','F1_34',X),('B5_F1','F1_48',H)]:
        tr=read(folder/('pair/F1.trace.json' if folder==H else key+'.trace.json'))
        a=next(a for a in cases if a['tag']==tag)
        trial=next(t for t in read(folder/'bundle.json')['trials'] if t['trial_id']==key)
        q=next(v[-1] for k,v in trial['segments'].items() if k.startswith('approach'))
        p,R=fk.tcp_world_pose(a['base'],q,0)
        M=np.eye(4);M[:3,:3]=R;M[:3,3]=p
        P=np.eye(4);P[:3,3]=proxy['p']
        attachment=np.linalg.inv(M)@P
        h=np.array(proxy['size'])/2
        rows=tr['rows'];k=max(i for i,x in enumerate(rows) if x['phase']=='close')
        rows=rows[k:]
        phases=np.array([r['phase'] for r in rows])
        steps=np.array([r['step'] for r in rows])
        assert np.all(np.diff(steps)==1) and abs(tr['dt']-1/120)<1e-7
        link=np.stack([mm(pose(r['bodies'][0])) for r in rows])
        obs=np.stack([mm(pose(r['pos']+r['quat'])) for r in rows])
        rel=np.linalg.inv(link)@obs
        rigid=link@rel[0]
        clouds={};gaps={};edges={}
        for name,T,spec in [('actual',obs,parts),('rigid',rigid,parts),('proxy',link@mm(attachment),[(np.zeros(3),h*1000)])]:
            clouds[name],gaps[name]=geom(T,spec,b,B)
            edges[name]=support(clouds[name])
        if key.startswith('cu'):
            for trim in [0.,.008]:
                spheres=compute_held_object_spheres_in_link6(-h,h,attachment,bottom_trim_m=trim)
                s=spheres[spheres[:,3]>0]*1000
                xyz=transform(link,s[:,:3]);rad=s[None,:,3,None]
                mask=(phases=='micro_lift')|(phases=='close')
                if trim==0:
                    gaps['spheres']=np.empty_like(gaps['actual'])
                    edges['spheres']=np.empty_like(edges['actual'])
                    mask=~mask
                edges['spheres'][mask]=support(xyz[mask],rad)
                for j,(c,half) in enumerate(zip(b,B)):
                    d=abs(xyz[mask]-c)-half
                    gaps['spheres'][mask,j]=(np.linalg.norm(np.maximum(d,0),axis=2)+np.minimum(d.max(2),0)-s[:,3]).min(1)
        centers=transform(obs,np.array([[0,0,0],[0,135,0]]))-transform(rigid,np.array([[0,0,0],[0,135,0]]))
        shift=np.linalg.norm(clouds['actual']-clouds['rigid'],axis=2)
        ang=np.degrees(Rotation.from_matrix(rel[:,:3,:3]@rel[0,:3,:3].T).magnitude())
        record=[]
        for i,(phase,step) in enumerate(zip(phases,steps)):
            r=dict(key=key,phase=phase,step=step,t_sec=(step-steps[0])/120,center=np.linalg.norm(centers[i,0]),rod=np.linalg.norm(centers[i,1]),
                corner=shift[i,:8].max(),whole=shift[i].max(),deg=ang[i],center_xyz=centers[i,0].tolist(),rod_xyz=centers[i,1].tolist())
            for m in edges:
                j=gaps[m][i].argmin()
                r[m+'_gap']=gaps[m][i,j];r[m+'_pair']=names[j]
                for ax,val in zip(axes,edges['actual'][i]-edges[m][i]):
                    r[m+'_'+ax]=val
            record.append(r)
        allrows.extend(record)
        for ph in ['micro_lift','extract','post_lift','hold']:
            ids=np.where(phases==ph)[0];i=ids[-1]
            d=record[i]
            print(key,ph,np.round([d[k] for k in ('center','rod','corner','whole','deg')],2),np.round(edges['actual'][i]-edges['rigid'][i],2))
            for m in gaps:
                for name in ['all','Floor','Ceiling','LeftWall','RightWall','BackWall','Tier2_FrontBeam']:
                    sub=gaps[m][ids].min(1) if name=='all' else gaps[m][ids,names.index(name)]
                    idx=ids[sub.argmin()]
                    mins.append(dict(key=key,phase=ph,model=m,obstacle=name,min_mm=sub.min(),step=steps[idx],end_mm=sub[-1]))
        for m in edges:
            if m=='actual':continue
            for window in ['exit','extract','hold']:
                ids=np.where(np.isin(phases,['micro_lift','extract']) if window=='exit' else phases==window)[0]
                for j,ax in enumerate(axes):
                    pred=edges[m][ids,j];actual=edges['actual'][ids,j]
                    sensitivity.append(dict(key=key,model=m,window=window,axis=ax,
                        max_miss=(actual-pred).max(),miss_step=steps[ids[(actual-pred).argmax()]],
                        envelope_miss=actual.max()-pred.max(),virtual_plane=pred.max()+5,actual_gap=pred.max()+5-actual.max(),
                        actual_min_step=steps[ids[actual.argmax()]]))
        np.savez_compressed(out/(key+'_held.npz'),steps=steps,flange=link,object=obs,relative=rel,attachment=attachment,
            **clouds,**{'gap_'+m:v for m,v in gaps.items()},obstacles=names)
        figs.append({m:c[np.where(phases=='micro_lift')[0][-1]] for m,c in clouds.items()})
    csv_out(out/'held.csv',allrows);csv_out(out/'clearance.csv',mins);csv_out(out/'virtual.csv',sensitivity)
    plot(out,figs)

def plot(out,figs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    styles=[('proxy','#888799',':','Observation box'),('rigid','#1766aa','--','Rigid at close'),('actual','#bd4816','-','Measured')]
    for i,cols in enumerate(figs):
        for j,(u,v) in enumerate([(1,2),(0,1)]):
            ax=axs[j,i]
            for m,color,ls,label in styles:
                for n in range(0,len(cols[m]),8):
                    pts=cols[m][n:n+8][:,[u,v]]
                    path=pts[ConvexHull(pts).vertices]
                    ax.plot(*np.vstack((path,path[0])).T,c=color,ls=ls,lw=1.7,label=label if not n else None)
            ax.grid(alpha=.18);ax.set_aspect('equal')
            ax.set_xlabel('xyz'[u]+' (mm)');ax.set_ylabel('xyz'[v]+' (mm)')
            if not j:
                ax.axhline(500,color='k',lw=1)
                ax.set_title(['Self #34','cuRobo #34','Self #48 probe'][i])
    axs[1,0].legend(fontsize=8)
    fig.suptitle('F1 at the end of micro-lift   /   front and top projections in world coordinates')
    fig.savefig(out/'F1_projection.png',dpi=160)
if __name__=='__main__':
    main(Path(sys.argv[1]))
