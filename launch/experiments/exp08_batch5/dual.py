"""5D fixed-pose diagnostics only. No selection for execution."""
import sys,csv,inspect,json
from dataclasses import asdict
from pathlib import Path
from functools import lru_cache
from collections import Counter
from time import perf_counter
import numpy as np
from online import NETS,env_for,observation,build_online_held_proxy_from_points,GraspPlanner6D,dump,sha
from hybrid import old,read
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D

@lru_cache(None)
def scene(case,view):
    c,e=env_for(old/'observed'/case,view)
    obs=observation(e)
    spec,T,meta=build_online_held_proxy_from_points(obs.target_points_w,floor_z_m=c.floor_z_m)
    v,_,_=e.build_online_validator(carve_free_space=True)
    return c,dict(validator=v,scene_body_poses={},target_object_spec=spec,target_world_pose=T,
            held_object_proxy_source=meta['source'],require_held_object_check=True,check_closing_sweep=True)

def cohort(out):
    handles={r['uid'] for r in csv.DictReader((old/'mugs.csv').open(encoding='utf-8-sig'))
             if r['part']=='外捏把手' and r['method'] in NETS}
    records=[]
    for f in sorted((old/'coverage').glob('C*.json')):
        for a in read(f):
            for r in a['rows']:
                if r['uid'] not in handles and not (f.stem=='C10_2v' and r['rank']):
                    continue
                assert r['rank']
                records.append(dict(uid=r['uid'],case=a['case'],view=a['view'],src=a['method'],
                    group='handle' if r['uid'] in handles else 'C10',g=r['g'],rank=r['rank'],
                    allowed=r['allowed'],stage=r['stage'],old_reason=r['reason']))
    print(len(handles),len(records))
    assert len(handles)==52 and len(records)==180
    dump(out/'cohort.json',records)

def selfcheck(out):
    code=GraspPlanner6D.plan.__code__
    mapping={1401:'target',1411:'pre',1423:'micro',1456:'extract',1468:'post',1480:'lift',1488:'tcp',1515:'path'}
    for line in list(mapping)[:-1]:
        assert Path(code.co_filename).read_text().splitlines()[line-1].strip()=='continue'
    records=read(out/'cohort.json')
    def event(frame,event,arg):
        if event=='line' and frame.f_lineno in mapping:
            trace[str(frame.f_locals['flip'])]=mapping[frame.f_lineno]
        return event_hook
    event_hook=event
    def start(frame,event,arg):
        return event_hook if frame.f_code is code else None
    for r in records:
        c,kw=scene(r['case'],r['view'])
        p=GraspPlanner6D(table_height_m=c.floor_z_m)
        trace={}
        sys.settrace(start)
        try:
            plan=p.plan(c.q_start_canon,GraspPose6D(**r['g']),c.base_pose_w,allowed_flips=tuple(r['allowed']),
                        early_exit=True,**kw)
        finally:
            sys.settrace(None)
        assert len(trace)==len(r['allowed']) and plan.reason==r['old_reason'],(r,trace,plan.reason)
        r.update(trace=trace,plan=asdict(plan))
    print(Counter((r['group'],tuple(r['trace'].values())) for r in records))
    dump(out/'self.json',records)

def cu(out):
    from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
    p=CuRoboGraspPlanner(limit_mode='comfort',collision_sphere_buffer=.002)
    records=read(out/'cohort.json')
    try:
        for r in records:
            c,kw=scene(r['case'],r['view'])
            g=GraspPose6D(**r['g'])
            n=p.load_scene_from_validator(kw['validator'],c.base_pose_w,{},online_target_spec=kw['target_object_spec'],
                                            online_target_world_pose=kw['target_world_pose'])
            p._set_finger_gap(g.resolved_pregrasp_opening_m())
            p._set_attached_object(None)
            r.update(screen=[],dual=False,n_boxes=n)
            for flip in r['allowed']:
                R=g.rotation_matrix(flip)
                pos=g.eef_position_w()
                p._set_target_proxy_enabled(False)
                qs=p.solve_ik_branches(pos,R,c.base_pose_w)
                p._set_target_proxy_enabled(True)
                pre=p.solve_ik_branches(pos-np.array(g.approach_dir_w)*g.pregrasp_backoff_m,R,c.base_pose_w)
                r['screen'].append(dict(flip=flip,target=qs,pre=pre))
                r['dual']|=bool(qs and pre)
        dump(out/'ik.json',records)
        selected={r['uid'] for r in records if r['uid'].endswith('diff_0189') and r['group']=='C10'}
        assert len(selected)==1
        for grp in ['handle','C10']:
            for src in NETS:
                group=sorted([r for r in records if r['group']==grp and r['src']==src],key=lambda x:x['uid'])
                hits=[r for r in group if r['dual']]
                selected.update(r['uid'] for r in (hits[:2] or group[:1]))
                print(grp,src,len(group),len(hits),flush=True)
        dump(out/'full_list.json',sorted(selected))
        results={}
        for r in records:
            if r['uid'] not in selected:
                continue
            c,kw=scene(r['case'],r['view'])
            plan=p.plan_grasp(c.q_start_canon,GraspPose6D(**r['g']),c.base_pose_w,allowed_flips=tuple(r['allowed']),**kw)
            print(r['uid'],plan.valid,plan.failure_stage,plan.reason,flush=True)
            results[r['uid']]=asdict(plan)
            dump(out/'cu.json',results)
    finally:
        p.destroy()

if __name__=='__main__':
    globals()[sys.argv[1]](Path(sys.argv[2]))
