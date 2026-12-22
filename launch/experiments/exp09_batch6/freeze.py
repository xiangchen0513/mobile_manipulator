"""Input selection before any new IK. Only observations, public grasp fields and archived provenance."""
from pathlib import Path
from functools import lru_cache
from dataclasses import asdict,replace
import json,sys
import numpy as np
from hybrid import old,read
from online import env_for,observation,build_online_held_proxy_from_points,dump,sha,GG,STD,VN
from fixtures import synth
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D,UsdCollisionValidator
from mobile_manipulator.scene.collision_geometry import world_box
from launch.experiments.exp05_curobo.verify_task2c_physx_isaac import _grasp_from_dict
H=Path('generated/experiments/exp08_batch5/20261221_184550_fixed')
@lru_cache(None)
def scene(key):
    case,view=key.split(':')[:2]
    if case.startswith('F'):
        c,e=synth(old,case)
    else:
        c,e=env_for(H/'inputs'/case if case.startswith('L') else old/'observed'/case,view)
    obs=observation(e)
    spec,T,meta=build_online_held_proxy_from_points(obs.target_points_w,floor_z_m=c.floor_z_m)
    v,_,_=e.build_online_validator(carve_free_space=True)
    if key.endswith('D01'):
        v=UsdCollisionValidator.from_observed_scene(v.scene_shapes,[dict(path='/Observed/Obstacle_detour_mid_post',
            type='Cube',enabled=True,body=None,body_path=None,group=None,local_min=[.72,.08,.56],local_max=[.78,.18,.80],bounds_frame='world')])
    return c,dict(validator=v,scene_body_poses={},target_object_spec=spec,target_world_pose=T,
            held_object_proxy_source=meta['source'],require_held_object_check=True,check_closing_sweep=True)
def boxes(kw):
    b=[]
    for sh in kw['validator'].scene_shapes:
        if 'local_min' in sh:
            p,R,h=world_box(sh,{})
            b.append(dict(name=sh['path'],p=p,R=R,size=np.maximum(2*h,.004),kind='neighbor' if '/Observed/' in sh['path'] else 'static'))
    t=kw['target_world_pose']
    b.append(dict(name='proxy',p=t[:3,3],R=t[:3,:3],size=kw['target_object_spec'].size,kind='target'))
    return b
def main(out):
    paths={}
    def get(f):
        paths[str(f)]=sha(f)
        return read(f)
    envs={}
    def add(key,r,tag):
        c,kw=scene(key)
        if key not in envs:
            envs[key]=boxes(kw)
        return dict(tag=tag,uid=r['uid'],scene=key,g=r['g'],allowed=r['allowed'],rank=r['rank'],
            base=c.base_pose_w,start=c.q_start_canon,front=c.views[0].q_view_actual,
            ref_flip=r.get('flip'),ref_plan=r.get('plan'))
    main=[]
    online={}
    for k in [f'C{i:02}_2v' for i in range(1,10)]+['C06_1v']:
        b=get(H/f'clean/{k}_CS.json')
        key=b['case']+':'+b['view']
        rows=[r for a in b['bank'].values() for r in a['rows']]
        main.append(add(key,next(r for r in rows if r['uid']==b['winner']),k))
        if k in ['C02_2v','C06_1v','C08_2v']:
            online[k]=[add(key,r,k) for a in b['bank'].values() for r in sorted((r for r in a['rows'] if r['rank']),key=lambda x:x['rank'])][:4]
    for i in range(1,9):
        k=f'L{i:02}'
        b=get(H/f'extended/{k}_2v_{"C" if i<=2 else "S"}.json')
        r=next(r for r in next(iter(b['bank'].values()))['rows'] if (r['uid']==b['winner'] if i<=2 else r['rank']==1))
        main.append(add(k+':2v',r,k))
    for k,m,n in [('F0',GG,10),('F1',STD,34),('F1',VN,20),('F1',STD,48)]:
        b=get(old/f'recheck/{k}_2v_{m}_42.json')
        r=next(r for r in b['rows'] if r['rank']==n)
        a=add(k+':2v',r,k+'_'+str(n))
        if n==20:
            ref=main[-1]
            assert all(a['ref_plan'][x]==ref['ref_plan'][x] for x in a['ref_plan'] if x.startswith('q_'))
            assert all(a['g'][x]==ref['g'][x] for x in a['g'] if x!='label')
            ref['alias']=a['uid']
        else:
            main.append(a)
        if n==34:
            online['F1_VN']=None
    b=read(old/f'recheck/F1_2v_{VN}_42.json')
    online['F1_VN']=[add('F1:2v',r,'F1_VN') for r in sorted((r for r in b['rows'] if r['rank']),key=lambda x:x['rank'])[:4]]
    hard=[]
    for i,r in enumerate(get(H/'cohort.json')):
        a=add(r['case']+':'+r['view'],r,'H%03d'%i)
        a['group']=r['group']
        hard.append(a)
        if a['uid'].endswith(('diff_0189','diff_0107')) and r['group']=='C10':
            main.append(a)
    d=next(iter(get(Path('generated/experiments/exp05_curobo/task2a_verified_detour_trajectories.json')).values()))
    a=add(main[1]['scene'].split(':')[0]+':1v:D01',dict(g=asdict(_grasp_from_dict(d['grasp'])),uid=d['detour_id'],rank=None,allowed=[True]),'D01')
    a.update(base=d['base_pose_w'],start=d['q_start'])
    main.append(a)
    for k in envs:
        case=k.split(':')[0]
        for f in ((old.glob(case+'_*.npz')) if case.startswith('F') else (H/'inputs'/case if case.startswith('L') else old/'observed'/case).glob('*')):
            paths[str(f)]=sha(f)
    for rows in online.values():
        for a in rows:
            a.pop('ref_plan');a.pop('ref_flip')
    dump(out/'online.json',online)
    dump(out/'set.json',dict(main=main,hard=hard))
    dump(out/'world.json',envs)
    dump(out/'inputs.json',paths)
    print([a['tag'] for a in main],len(hard),sum(len(a['allowed']) for a in hard))
    print([(k,len(v),sum(x['kind']=='neighbor' for x in v)) for k,v in envs.items()])
if __name__=='__main__':
    main(Path(sys.argv[1]))
