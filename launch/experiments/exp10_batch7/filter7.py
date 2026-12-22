"""Only online poses, arm mounting, static OBBs and gripper geometry. No history."""
from common7 import *
from collections import defaultdict
from time import perf_counter
import sys

def reach(p,z,base):
    # All lengths in m. The shoulder is on joint 1's axis.
    off=fk.p_off+fk.r_off_mat@fk.steps[0][1]
    shoulder=Rotation.from_euler('z',base[:,2]).apply(off)
    shoulder[:,:2]+=base[:,:2]
    v=p-shoulder
    h=np.sum(v*z,axis=1)
    r=np.linalg.norm(np.cross(v,z),axis=1)
    wrist=fk.steps[5][1]
    u=fk.steps[5][2][:,2]
    axial=wrist@u
    radial=np.linalg.norm(np.cross(wrist,u))
    return 1000*(np.hypot(h-axial,r-radial)-sum(np.linalg.norm(fk.steps[i][1]) for i in (2,3)))

def sat(c,R,h,b,B):
    """N oriented boxes vs M axis-aligned boxes. Normalized SAT gap, not Euclidean distance."""
    eye=np.broadcast_to(np.eye(3),R.shape)
    axes=np.concatenate((eye,R.transpose(0,2,1),np.cross(R.transpose(0,2,1)[:,:,None],np.eye(3)).reshape(len(R),9,3)),1)
    mag=np.linalg.norm(axes,axis=2)
    axes/=np.maximum(mag[:,:,None],1e-10)
    gap=np.abs(np.einsum('nac,nmc->nma',axes,c[:,None]-b))
    gap-=np.sum(np.abs(axes@R)*h[:,None],2)[:,None,:]
    gap-=(np.abs(axes)@B.T).transpose(0,2,1)
    gap=np.where(mag[:,None,:]>1e-9,gap,-np.inf)
    return gap.max(2)*1000

def local(p,R,back,gap,end,world):
    assert all(x['kind']=='static' and np.allclose(x['R'],np.eye(3)) for x in world)
    b=np.array([x['p'] for x in world]);B=np.array([x['size'] for x in world])/2
    n=len(p)
    meta=geometry()
    names=['palm_camera','left','right']
    for stage in ['G','P','straight','close']:
        # Translation along local axes makes the union an OBB exactly.
        delta={'P':back,'straight':back/2}.get(stage,0.)
        scores=[]
        for j,(center,half) in enumerate(meta):
            c=np.tile(center,(n,1));h=np.tile(half,(n,1))
            if j:
                c[:,1]=(1 if j==1 else -1)*(np.clip(gap,.002,.088)/2+half[1])
                if stage=='close':
                    d=(gap-np.clip(end,.002,gap))/4
                    c[:,1]-=np.sign(c[:,1])*d
                    h[:,1]+=d
            c[:,2]-=delta
            if stage=='straight':
                h[:,2]+=delta
            scores.append(sat(p+(R@c[...,None])[...,0],R,h,b,B))
        score=np.stack(scores,1).reshape(n,-1)
        ids=score.argmin(1)
        yield stage,score.min(1),[(names[k//len(b)],world[k%len(b)]['name']) for k in ids]

from functools import lru_cache
@lru_cache(None)
def geometry():
    from mobile_manipulator.tasks.grasp_executor_6dof import UsdCollisionValidator
    v=UsdCollisionValidator.from_observed_scene([])
    items=[]
    for name in ('xarm_link6','xarm_left_finger','xarm_right_finger'):
        [(c,h)]=[(c,h) for _,body,_,c,h,_ in v._robot_meta if body==name]
        if 'finger' in name:
            t=v._finger_offsets(.088)[name]
            assert np.allclose(t[:3,:3],np.eye(3)) and abs(t[2,3]-.1285)<1e-6
            c=c+t[:3,3]
        items.append((c,h))
    return items

def unpack(records):
    result=[]
    for a in records:
        g=GraspPose6D(**a['g'])
        for f in a['allowed']:
            R=g.rotation_matrix(f)
            p=g.eef_position_w()
            assert np.allclose(np.asarray(g.grasp_center_w)-R[:,2]*g.tcp_offset_z_m,p)
            result.append((a,int(f),p,R,g.pregrasp_backoff_m,g.resolved_pregrasp_opening_m(),g.grasp_width_m))
    return result

def screen(batch,worlds,mode):
    out=[dict(tag=a['tag'],flip=f,uid=a['uid'],source=a['source'],bank=a['bank'],rank=a['rank'],C=False,D=False) for a,f,*_ in batch]
    if mode=='none':
        return out
    if 'C' in mode:
        base=np.array([x[0]['base'] for x in batch])
        z=np.array([x[3][:,2] for x in batch])
        p=np.array([x[2] for x in batch])
        back=np.array([x[4] for x in batch])
        for row,g,r in zip(out,reach(p,z,base),reach(p-back[:,None]*z,z,base)):
            row.update(excess_G=g,excess_P=r,C=bool(max(g,r)>8))
    if 'D' in mode:
        ids=defaultdict(list)
        for i,x in enumerate(batch):
            if mode=='CD_short' and out[i]['C']:
                continue
            ids[x[0]['scene']].append(i)
        for k,indices in ids.items():
            for pos in range(0,len(indices),192):
                ii=indices[pos:pos+192]
                for stage,scores,pairs in local(*(np.array([batch[i][j] for i in ii]) for j in range(2,7)),worlds[k]):
                    for i,s,(tool,obs) in zip(ii,scores,pairs):
                        out[i][stage+'_mm']=s
                        out[i][stage+'_pair']=tool+' / '+obs
                        if stage in ('G','P'):
                            out[i]['D'] |= bool(s < -10)
    return out

def check(out):
    a=read(out/'pool.json')
    worlds=read(out/'static.json')
    batch=unpack(a)
    t=perf_counter()
    rows=screen(batch,worlds,'CD')
    print(len(rows),perf_counter()-t)
    csv_out(out/'branches.csv',rows)
    dump(out/'flags.json',rows)
    oldrows={r['uid']:float(r['excess_mm']) for r in __import__('csv').DictReader((X/'targets.csv').open(encoding='utf-8-sig'))}
    d=[]
    for r in rows:
        if r['source']=='B6':
            for k in ['G','P']:
                d.append(abs(r['excess_'+k]-oldrows['%s/%d/%s'%(r['tag'],r['flip'],k)]))
    assert len(d)==804 and max(d)<.01
    print('bound max diff mm',max(d))
    for key in ['B6','C10','handle','L03-08','B4','B5','K4']:
        sub=[r for r in rows if r['source']==key or r['bank']==key or (key=='L03-08' and r['tag'] in ['L0'+str(i) for i in range(3,9)])]
        print(key,len(sub),'excluded endpoints',sum(r['excess_'+k]>8 for r in sub for k in ['G','P']))
        for th in [0,-10]:
            from collections import Counter
            print(th,Counter((int(r['C']),int(min(r['G_mm'],r['P_mm'])<th)) for r in sub))
        if key=='C10':
            print([(r['tag'],r['flip'],round(min(r['G_mm'],r['P_mm']),2)) for r in sub if not r['C']])
if __name__=='__main__':
    check(Path(sys.argv[1]))
