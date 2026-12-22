"""Extend unchanged holdout ranks beyond K16. No generation, no use of truth."""
from dataclasses import asdict
import sys
from pathlib import Path
from hybrid import guard,read
from online import env_for,observation,build_online_held_proxy_from_points,GraspPlanner6D,dump
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D

def extend(out):
    sys.addaudithook(guard)
    dst=out/'extended'
    dst.mkdir()
    for file in sorted((out/'live').glob('L*_[CS].json')):
        b=read(file)
        if b['winner'] or len(b['seq'])<16:
            dump(dst/file.name,b)
            continue
        c,e=env_for(out/'inputs'/b['case'],b['view'])
        obs=observation(e)
        spec,T,meta=build_online_held_proxy_from_points(obs.target_points_w,floor_z_m=c.floor_z_m)
        val,_,_=e.build_online_validator(carve_free_space=True)
        p=GraspPlanner6D(table_height_m=c.floor_z_m)
        for r in sorted((r for r in b['bank'][b['order']]['rows'] if (r['rank'] or 0)>16),key=lambda r:r['rank']):
            plan=p.plan(c.q_start_canon,GraspPose6D(**r['g']),c.base_pose_w,validator=val,
                scene_body_poses={},target_object_spec=spec,target_world_pose=T,early_exit=True,
                allowed_flips=tuple(r['allowed']),held_object_proxy_source=meta['source'],
                require_held_object_check=True,check_closing_sweep=True)
            r.update(plan=asdict(plan),reason=plan.reason,stage='ok' if plan.valid else 'path' if plan.q_grasp is not None else 'ik_chain',
                     flip=bool(plan.flipped_180) if plan.q_grasp is not None else None)
            b['seq'].append((r['uid'],r['flip'],r['stage']))
            if plan.valid:
                b['winner']=r['uid']
                break
        print(file.name,len(b['seq']),b['winner'],flush=True)
        dump(dst/file.name,b)
if __name__=='__main__':
    extend(Path(sys.argv[1]))
