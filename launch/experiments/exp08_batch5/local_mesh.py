"""Offline audit. All lengths in mm. EEF local X width, Y gap, Z approach."""
import ctypes as ct
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import ConvexHull
from online import OBS,dump
from hybrid import old,read
from audit import csv_out
from parts import hx,hy,back,palm,tip,pose_matrix,load_offline_gt_case,frame,parts
from check import GraspPose6D,LINK6_COLLIDER_CENTER,LINK6_COLLIDER_HALF
from fixtures import center,designs
from wide import geometry,classify
from holdout import layout
pc,ph=np.array([LINK6_COLLIDER_CENTER,LINK6_COLLIDER_HALF])*1000
def init(out):
    global lib
    lib=ct.CDLL(str(out/'strip.so'))
    base=[ct.c_void_p,ct.c_void_p,ct.c_int]
    lib.strip.argtypes=base+[ct.c_double]*4+[ct.c_void_p]
    lib.inside.argtypes=base+[ct.c_double]*3

def boxes(objs):
    v,f=[],[]
    for c,h,R in objs:
        p=(np.array(list(product([-1,1],repeat=3)))*h)@R.T+c
        f.extend(ConvexHull(p).simplices+len(v))
        v.extend(p)
    return np.array(v),np.array(f)

@lru_cache(None)
def world(key):
    if key.startswith('F'):
        v,f,_,_=geometry(key)
        return v+center,f
    if key.startswith('L'):
        cfg=read(Path(__file__).with_name('protocol.json'))
        return boxes([(c,h,R) for c,h,R,t in layout(cfg['holdout_mm_deg'][key],cfg) if t])
    gt=load_offline_gt_case(OBS/key)
    T=pose_matrix(gt.gt_target_pos,gt.gt_target_quat)
    if gt.target_object=='box':
        return boxes([(T[:3,3]*1000,[38,28,47.5],T[:3,:3])])
    n=gt.target_object[4:]
    m=np.load(f'assets/ycb/processed/{n}/{n}_geom.npz')
    return (m['vertices']@T[:3,:3].T+T[:3,3])*1000,m['faces']

def merge(a):
    rows=[]
    for l,r in sorted(a.tolist()):
        if rows and l<=rows[-1][1]+1e-7:
            rows[-1][1]=max(rows[-1][1],r)
        else:
            rows.append([l,r])
    return rows

class Scan:
    def __init__(self,v,f):
        self.v=np.ascontiguousarray(v,dtype='d')
        self.f=np.ascontiguousarray(f,dtype='i')
        self.base=(self.v.ctypes.data,self.f.ctypes.data,len(f))
    def band(self,l,r,x=0,w=hx):
        b=np.empty((len(self.f),2))
        n=lib.strip(*self.base,x-w,x+w,l,r,b.ctypes.data)
        return b[:n]
    def hit(self,b,y,h,x,z):
        return bool(np.any((b[:,1]>=y-h)&(b[:,0]<=y+h)) or
                    (len(b) and lib.inside(*self.base,x,y,z)))
    def sweep(self,h,L):
        b=self.band(back-L,tip)
        p=self.band(pc[2]-ph[2]-L,pc[2]+ph[2],pc[0],ph[0])
        return b,[self.hit(b,s*(h+hy),hy,0,(back-L+tip)/2) for s in (-1,1)]+[
            self.hit(p,pc[1],ph[1],pc[0],pc[2]-L/2)]
    def audit(self,h,L):
        b,hits=self.sweep(h,L)
        bad=[n for n,hit in zip(['-Y指','+Y指','掌'],hits) if hit]
        def middle(a):
            return np.clip(a[(a[:,1]>=-h)&(a[:,0]<=h)],-h,h)
        inner=middle(b)
        margin=float(2*(h-np.abs(inner).max())) if len(inner) else None
        outer=b[(b[:,0]>h+2*hy)|(b[:,1]<-h-2*hy)]
        pad=middle(self.band(palm,tip))
        allpad=middle(self.band(back,tip))
        info=dict(pre=2*h,sweep=merge(b),external=merge(outer),pad=merge(pad),margin=margin,
                  hit=bad,span=None,offset=None,first=None,second=None,side=None)
        if margin is not None and margin<4:
            bad.append('腔内余量<4')
        if not len(pad):
            bad.append('空夹或仅指根')
        else:
            lo,hi=float(pad.min()),float(pad.max())
            info.update(span=hi-lo,offset=(hi+lo)/2,first=2*max(-lo,hi),second=2*min(-lo,hi),
                        side='-Y' if -lo>hi else '+Y' if hi>-lo else '同时')
            if hi-lo>80+1e-7:
                bad.append('超安全夹宽')
            if allpad.min()<lo-1e-6 or allpad.max()>hi+1e-6:
                bad.append('指根先碰')
        state='拒' if bad else '不足' if lo>=0 or hi<=0 or hi-lo<1e-6 else '过'
        return dict(info,state=state)

def analyze(key,r,v2=None):
    v,f=world(key)
    g=GraspPose6D(**r['g'])
    p=(v-g.eef_position_w()*1000)@g.rotation_matrix(r['flip'])
    a=Scan(p,f).audit(g.resolved_pregrasp_opening_m()*500,g.pregrasp_backoff_m*1000)
    if v2:
        a.update(old=v2['geom_eval_v2_ok'],old_gap=v2['sweep_sym_width_mm'],old_reason=v2['geom_eval_v2_reasons'])
        for reason in v2['geom_eval_v2_reasons']:
            if any(s in reason for s in ['neighbor','shelf']):
                a['hit'].append(reason)
                a['state']='拒'
    if 'mug' in key:
        a['part']=parts(g,frame(OBS/key),r['flip'])['part']
    elif key.startswith('F'):
        a['wide']=classify(key,g,r['flip'])
    return a

def controls():
    near=([0,0,136],[24,5,20])
    far=([0,-80,136],[24,5,20])
    cases={'far':([near,far],'过'),'inside':([near,([0,-49,130],[18,3,12])],'拒'),
        'palm':([near,([34,0,58],[8,9,3])],'拒'),'empty':([far],'拒'),
        'narrow_hole':([near,([0,34,130],[16,5,25]),([0,17,159],[16,17,2])],'拒'),
        'miss_center':([([0,-10,135],[4,2,8])],'不足'),
        'enclosed':([([0,0,75],[100]*3)],'拒'),
        'separate':([([0,s*15,135],[9,2,6]) for s in [-1,1]],'过')}
    result={}
    for k,(objs,expect) in cases.items():
        v,f=boxes([(c,h,np.eye(3)) for c,h in objs])
        a=Scan(v,f).audit(30,80)
        assert expect==a['state'],(k,a)
        result[k]=dict(a,objects=objs)
    return result

def main(out):
    init(out)
    dump(out/'controls.json',controls())
    v2=read(old/'post_v2.json')
    data={}
    for file in sorted((old/'coverage').glob('C*.json'))+sorted((old/'recheck').glob('F[01]*')):
        for bank in ([read(file)] if file.stem.startswith('F') else read(file)):
            for r in bank['rows']:
                if r['stage']=='ok':
                    u=r['uid']
                    a=analyze(bank['case'],r,v2.get(u))
                    data[u]=dict(uid=u,rank=r['rank'],flip=r['flip'],selected=u==bank['selected'],**a)
                    if u==bank['selected'] or 'wide' in a:
                        print(u,a['state'],a['hit'],np.round([a['pre'],a['span'] or 0,a['offset'] or 0],2),a.get('part',''))
    assert set(v2)<=data.keys()
    dump(out/'sections.json',data)
    csv_out(out/'sections.csv',list(data.values()))

if __name__=='__main__':
    main(Path(sys.argv[1]))
