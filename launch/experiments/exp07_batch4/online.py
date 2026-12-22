"""4B 独立在线选择。命令行输入只使用保存的观测及网络原始输出。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter, build_online_held_proxy_from_points, check_adapted_grasp_online_collisions)
from mobile_manipulator.perception.observation_replay import load_online_observation_case
from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D
from launch.experiments.exp06_batch3.build_task3d_store_and_viz import (
    _proposals_from_graspgenx_dump, _proposals_from_edgegrasp_dump)

ROOT = Path('generated/experiments')
OBS = ROOT/'exp04_batch1_diag/obs_replay_v1'
B = ROOT/'exp06_batch3'
C = 'offcenter_analytical'
GG, VN, STD = NETS = ('graspgenx_moe','vn_edgegrasp','edgegrasp_std')


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1,
                               default=lambda x: x.tolist()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def env_for(path, view):
    case = load_online_observation_case(path)
    indices = {'1v':[0],'left':[1],'2v':[0,1]}[view]
    case = replace(case, views=[case.views[i] for i in indices])
    env = UnifiedLocalEnvironment.from_replay_case(case)
    assert [v.view_name for v in case.views] == [v.view_name for v in env.view_records]
    return case, env


def observation(env, est=False):
    return env.build_grasp_observation(target_resolution_m=None, obstacle_resolution_m=.005,
        max_target_points=None, max_obstacle_points=8000, include_est_geometry=est)


def evaluate(case, env, obs, method, props, view, full):
    planner = GraspPlanner6D(table_height_m=case.floor_z_m)
    adapter = GripperFrameAdapter()
    t = perf_counter()
    validator, _, _ = env.build_online_validator(carve_free_space=True)
    spec, T, meta = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=case.floor_z_m)
    rows, passed = [], []
    for i, p in enumerate(props):
        a = adapter.adapt(p, obs, planner=planner)
        g = a.grasp
        row = dict(uid='__'.join([case.case_id,view,method,p.candidate_id]),raw_index=i+1,
                   score=float(p.raw_quality_score or 0), predicted_m=p.predicted_width_m,
                   g=asdict(g) if g else None, adapted=a.adapted_ok, l1=a.l1_ok,
                   rank=None, flip=None, stage='adapt', reason=a.reject_reason, physx=None)
        rows.append(row)
        if not a.adapted_ok or g is None:
            continue
        if not a.l1_ok:
            row.update(stage='L1',reason=a.l1_reason)
            continue
        col = check_adapted_grasp_online_collisions(g,obs,allowed_flips=tuple(p.metadata.get('allowed_flips',(False,True))))
        if not col['ok']:
            row.update(stage='collision',reason=col['reject_reason'])
            continue
        row.update(stage='unchecked',reason=None,allowed=col['allowed_flips'])
        passed.append((row,g))
    passed.sort(key=lambda pair:-pair[0]['score'])
    screen_ms = (perf_counter()-t)*1000
    winner = None
    for rank,(r,g) in enumerate(passed,1):
        r['rank'] = rank
        if not full and (rank>16 or winner):
            r['reason']='budget' if rank>16 else 'after_first'
            continue
        t = perf_counter()
        plan = planner.plan(case.q_start_canon,g,case.base_pose_w,validator=validator,
            scene_body_poses={},target_prim_prefix='',target_object_spec=spec,target_world_pose=T,
            early_exit=True, allowed_flips=tuple(r['allowed']),held_object_proxy_source=meta['source'],
            require_held_object_check=True,check_closing_sweep=True)
        r['plan_ms'] = (perf_counter()-t)*1000
        if plan.q_grasp is None:
            r.update(stage='ik_chain',reason=plan.reason)
            continue
        r.update(flip=bool(plan.flipped_180),reason=plan.reason,plan=asdict(plan))
        if plan.valid:
            r['stage']='ok'
            if rank<=16 and not winner:
                winner=r['uid']
        else:
            r['stage']='path'
            for key in ('pregrasp','closing','extract','approach'):
                val = getattr(plan,key+'_validation')
                if val and not val.valid:
                    r['stage']='path_'+key
                    break
    return dict(method=method,case=case.case_id,view=view,frames=[v.view_name for v in case.views],
                base=case.base_pose_w,q_start=case.q_start_canon,screen_ms=screen_ms,
                selected=winner,state='hit' if winner else ('budget' if len(passed)>16 else 'exhausted' if passed else 'no_local'),
                rows=rows)


def run(args):
    path,view,raw,full,dest=args
    case,env=env_for(path,view)
    obs=observation(env)
    results=[]
    t=perf_counter()
    props=make_grasp_generator(C).generate(observation(env,True))
    gen_ms=(perf_counter()-t)*1000
    for m in (C,*NETS):
        if m!=C:
            props=(_proposals_from_graspgenx_dump(raw[m]) if m==GG else _proposals_from_edgegrasp_dump(raw[m],m))
        result=evaluate(case,env,obs,m,props,view,full)
        result['gen_ms']=gen_ms if m==C else None
        results.append(result)
    dump(dest/f'{case.case_id[:3]}_{view}.json',results)
    print(dest.name,path.name,view,[(a['state'],len(a['rows'])) for a in results],flush=True)
    return [dict(case=a['case'],view=view,method=a['method'],selected=a['selected'],state=a['state'],
                 attempts=[(r['uid'],r['stage'],r['flip']) for r in sorted(
                   (r for r in a['rows'] if 'plan_ms' in r),key=lambda r:r['rank']) if r['rank']<=16 and
                   (not a['selected'] or r['rank']<=next(w['rank'] for w in a['rows'] if w['uid']==a['selected']))])
            for a in results]


def main(out):
    def guard(event,args):
        if event=='open' and any(s in str(args[0]) for s in ('offline_gt','candidate_store','task3e','_geom.npz','physx_batch')):
            raise PermissionError(args[0])
    sys.addaudithook(guard)
    clean=out/'observed'
    raw={}
    hashes={}
    for path in sorted(OBS.glob('C*')):
        (clean/path.name).mkdir(parents=True,exist_ok=True)
        for f in [path/'online_meta.json',*path.glob('view*.npz')]:
            shutil.copyfile(f,clean/path.name/f.name)
            hashes[str(f)]=sha(f)
    for m in NETS:
        f=B/('graspgenx' if m==GG else 'edgegrasp')/(m+'_raw_proposals.json')
        hashes[str(f)]=sha(f)
        for rec in json.loads(f.read_text()):
            raw.setdefault((rec['case_id'],str(rec['n_views'])+'v'),{})[m]=rec
    dump(out/'inputs.json',hashes)
    with ProcessPoolExecutor(4) as pool:
        for name,src,full in [('baseline',OBS,False),('stripped',clean,False),('coverage',clean,True)]:
            dest=out/name
            dest.mkdir()
            jobs=[(src/k,v,raw[k,v],full,dest) for k,v in sorted(raw,key=lambda kv:(kv[0][1:3] not in ('05','06','07','08'),kv))]
            freeze=[r for group in pool.map(run,jobs) for r in group]
            file=out/(name+'.json')
            dump(file,freeze)
            print(name,sha(file),flush=True)
            assert sha(file)==sha(out/'baseline.json')


if __name__=='__main__':
    main(Path(sys.argv[1]))
