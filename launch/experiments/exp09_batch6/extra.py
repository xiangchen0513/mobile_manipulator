"""Post-selection diagnostics. No results from here enter a physical bundle."""
from ik6 import requests,BatchIK,replace
from chains import *
def bound(r):
    x,y,yaw=r.base
    v=r.position-[x,y,.267]-Rotation.from_euler('z',yaw).as_matrix()@fk.p_off
    z=r.rotation[:,2]
    h=v@z
    return 1000*(np.hypot(h-.097,np.linalg.norm(v-z*h)-.076)-np.hypot(.0535,.2845)-np.hypot(.0775,.3425))

def seeds(out,mode):
    q=requests(out,mode)
    v=np.load(out/'kin8_slot.npz')['values']
    plans=read(out/'self.json')
    trials=[]
    s=BatchIK(8,out,multi_env=True,per_slot=True,seed=43,diagnostic=mode)
    try:
        for i,r in enumerate(q):
            tag,f,k=r.uid.split('/')
            if bound(r)>8:
                continue
            trials.append(replace(r,uid=r.uid+'/alt',seeds=s.default))
            if tag not in plans:
                continue
            a=plans[tag]['plan']
            ref=a['q_pregrasp' if k=='P' else 'q_grasp']
            if ref is None or a['flipped_180']!=int(f):
                ref=v[i,0,:6] if v[i,0,6] else None
            if ref is not None:
                mat=s.default.copy()
                mat[0]=ref
                trials.append(replace(r,uid=r.uid+'/inject',seeds=mat))
        res=s.solve(trials)
        vals=np.stack([x.pop('values') for x in res])
        dump(out/('extra_'+mode+'.json'),res)
        np.savez_compressed(out/('extra_'+mode+'.npz'),values=vals,seeds=[r.seeds for r in trials])
        print(mode,len(res),[x['uid'] for x,a in zip(res,vals) if a[:,6].any() and x['uid'].startswith(('H','F1_48/1/P'))])
    finally:
        s.close()
def detour(out):
    a=next(x for x in read(out/'set.json')['main'] if x['tag']=='D01')
    with patch.object(cp,'build_curobo_robot_config_dict',partial(cp.build_curobo_robot_config_dict,urdf_dir=out)):
        p=Planner(limit_mode='comfort',collision_sphere_buffer=.008,optimizer_collision_activation_distance=.012)
    try:
        dump(out/'D01_margin.json',trial(p,a,a['start'],a['allowed']))
    finally:
        p.destroy()
if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='detour':
        detour(out)
    else:
        seeds(out,sys.argv[2])
