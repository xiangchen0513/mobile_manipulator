"""冻结选择之后的 v2 与初始目标相对 FK 复核。"""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.grasp_diagnostics import LINK6_COLLIDER_CENTER, LINK6_COLLIDER_HALF
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D, GraspPlanner6D
from launch.experiments.exp06_batch3.build_task3e_comparison_and_plan_bundle import _self_plan_to_segments
from online import OBS, env_for, dump, sha
from parts import frame, surface, hx, hy, back, tip, load_offline_gt_case


def evaluate_gt(case,gt,g,flip):
    cfg=get_scene_cfg(case.scene_name)
    neighbors=[(cfg.spec(k),np.array(v['pos_w']),np.array(v['quat_wxyz'])) for k,v in gt.neighbor_objects.items()]
    return evaluate_candidate_compound_geom(g,target_spec=cfg.spec(gt.target_object),target_pos_w=gt.gt_target_pos,
        target_quat_wxyz=gt.gt_target_quat,neighbor_specs_and_poses=neighbors,
        static_box_specs=cfg.static_box_specs(),flipped_180=flip)


def prepare(out):
    assert sha(out/'baseline.json')==sha(out/'stripped.json')
    a=json.loads((out/'baseline/C08_2v.json').read_text())[-1]
    case,env=env_for(OBS/a['case'],'2v')
    gt=load_offline_gt_case(OBS/a['case'])
    r=next(r for r in a['rows'] if r['uid']==a['selected'])
    g=GraspPose6D(**r['g'])
    v2=evaluate_gt(case,gt,g,r['flip'])
    plan=SimpleNamespace(**r['plan'])
    assert plan.valid and plan.held_object_checked and plan.closing_validation['valid']
    segs=_self_plan_to_segments(plan,case.q_start_canon)
    center,Q=frame(OBS/a['case'])
    cloud=surface@Q.T+center*1000
    ik=GraspPlanner6D(table_height_m=case.floor_z_m).ik
    gap=g.resolved_pregrasp_opening_m()*1000
    boxes=[(np.array([0,s*(gap/2+hy),(back+tip)/2]),np.array([hx,hy,(tip-back)/2])) for s in [-1,1]]
    boxes.append((1000*np.array(LINK6_COLLIDER_CENTER),1000*np.array(LINK6_COLLIDER_HALF)))
    checks={}
    for name in ('transit','pregrasp','approach'):
        values=[]
        for q in np.linspace(*segs[name],81):
            e,R=ik.tcp_world_pose(case.base_pose_w,q,0.)
            p=(cloud-e*1000)@R
            values.append([np.linalg.norm(np.maximum(np.abs(p-c)-h,0),axis=1).min() for c,h in boxes])
        checks[name]=np.min(values,axis=0)
    dump(out/'safety.json',dict(v2=v2.to_flat_dict(),min_gap_mm=checks))
    print(checks,v2.geom_eval_v2_ok)
    if not v2.geom_eval_v2_ok or min(np.min(x) for x in checks.values())<=0:
        raise ValueError('仅保留离线结果')
    trial=dict(trial_id='B4_C08_std_Self',scene_group='shelf',case_id=a['case'],grasp_source=a['method'],
               planner_name='self_GraspPlanner6D',candidate_id=r['uid'].split('__')[-1],
               flipped_180=r['flip'],grasp=r['g'],segments=segs)
    dump(out/'single.json',dict(trials=[trial]))


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
