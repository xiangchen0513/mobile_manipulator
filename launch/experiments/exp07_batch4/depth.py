"""4E 同抓姿下并列世界 X 伸入量、局部轴向深度与历史物理结果。"""
from pathlib import Path
import sys
import numpy as np
from launch.experiments.exp06_batch3.analyze_task3d2_batch2_physx_diagnostics import (
    _load_env_and_gt, _grasp_from_dict, compute_online_grasp_diagnostics,compute_offline_gt_grasp_diagnostics)
from online import OBS,B,ROOT,env_for
from audit import csv_out,read


def main(out):
    b2=ROOT/'exp05_joint'
    results={r['trial_id']:r for f in [*b2.glob('task2c_physx_*results.json'),B/'task3e/task3e_physx_shelf_results.json',out/'physical.json']
             for r in read(f)['trials']}
    trials=sum([read(f)['trials'] for f in [b2/'task2c_physx_bundle.json',B/'task3e/task3e_physx_bundle.json',out/'single.json']],[])
    earlier={'T1':0.9,'T2':0.9,'S2':6.3,'S5':4.,'S6':3.2,'S7':3.2}
    rows=[]
    for trial in trials:
        tid=trial['trial_id']
        short=tid.split('_')[0]
        cid=trial['case_id']
        case,env,geom,T,neighbors,static=_load_env_and_gt(OBS,cid)
        view='1v' if short in ['S1','S2'] else '2v'
        if view=='1v':
            case,env=env_for(OBS/cid,view)
        g=_grasp_from_dict(trial['grasp'])
        tip=g.fingertip_center_w()*1000
        front_sample=(geom.surface_points@T[0,:3]+T[0,3]).min()*1000
        front_box=(T[0,3]+np.minimum(geom.aabb_min*T[0,:3],geom.aabb_max*T[0,:3]).sum())*1000
        od=compute_online_grasp_diagnostics(g,env)
        gd=compute_offline_gt_grasp_diagnostics(g,gt_target_geom=geom,T_world_gt_target=T,
            floor_z_m=case.floor_z_m,gt_neighbor_geoms_and_poses=neighbors,static_box_specs=static)
        phys=results[tid]
        rows.append(dict(trial=tid,view=view,reported=earlier.get(short),tip_x=tip[0],front_box=front_box,
            tip_minus_box=tip[0]-front_box,front_sample=front_sample,tip_minus_sample=tip[0]-front_sample,
            implied_front=tip[0]-earlier[short] if short in earlier else None,
            **{src+'_'+k:d[k] for src,d in [('online',od),('offline',gd)] for k in (
              'effective_clamping_depth_mm','eccentricity_xy_mm','mean_antipodal_angle_err_deg','bilateral_support_balance',
              'bilateral_z_overlap_mm','fingertip_below_target_top_mm')},
            **{k:phys.get(k) for k in ('opening_gap_mm','success','lift_dz_cm','hold_max_slip_3d_mm','max_hold_tilt_deg','close_target_drift_mm')}))
        if short in earlier:
            print(tid,round(tip[0]-front_box,3),round(tip[0]-front_sample,3),round(tip[0]-earlier[short],3),gd['effective_clamping_depth_mm'],od['effective_clamping_depth_mm'])
    csv_out(out/'depth.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
