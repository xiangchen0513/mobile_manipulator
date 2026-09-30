"""C3.5 只读小范围 x/y/yaw 采样；SAT 净空下界，不做 IK/planner/RL。"""
import csv
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_demo_cfg import REAL_INTRINSICS_OBSERVATION_JOINT5_DEG
from mobile_manipulator.scene.collision_geometry import (
    UrdfBodyPoses, clearance, joint_margins, pose_matrix, world_box)
from mobile_manipulator.scene.base_table_safety import BaseTableSafetyGuard


def run_analysis(audit,root,out,*,y_range_m=(-.60,.60),target_position=(1.,0.,.425),
                 task_region_y=None,table_parts=False):
    shapes=audit['colliders'];reference=audit['home'];limits=np.asarray(audit['limits_rad'])
    fk=UrdfBodyPoses(root/'generated/mobile_manipulator_v02_isaac.urdf')
    joints=reference['joint_positions'].copy()
    q=np.asarray(ARM_CONTROL_CFG.initial_joint_pos).copy();q[4]=np.deg2rad(REAL_INTRINSICS_OBSERVATION_JOINT5_DEG)
    joints.update(dict(zip(ARM_CONTROL_CFG.joint_names,q)))
    margins=joint_margins(q,limits,ARM_CONTROL_CFG.joint_names)
    valid=min(r['nearest_margin_rad'] for r in margins)>=0
    root_z=reference['body_poses']['base_footprint'][2][3]
    guard=BaseTableSafetyGuard();rows=[]
    # 当前桌前附近及桌下中央，仅离线转换数组；不会移动 PhysX robot。
    xs=np.round(np.arange(.30,1.1001,.05),6)
    ys=np.round(np.arange(y_range_m[0],y_range_m[1]+.0001,.10),6)
    yaws=(-45.,0.,45.)
    leg_shapes = [s for s in shapes if s['group'] or '/World/Scene/Table/Leg_' in s['path']]
    for yaw_deg in yaws:
        yaw=np.deg2rad(yaw_deg);quaternion=Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]]
        for x in xs:
            for y in ys:
                bodies=fk.evaluate(pose_matrix([x,y,root_z],quaternion),joints)
                base=clearance(shapes,bodies,groups=('base',))
                arm=clearance(shapes,bodies,groups=('arm','gripper'))
                target_delta=Rotation.from_euler('z',-yaw).apply(
                    [target_position[0]-x,target_position[1]-y,0.])
                region=bool(target_delta[0]>0 and np.linalg.norm(target_delta[:2])<=1.1 and abs(target_delta[1])<=.6)
                if task_region_y is not None:
                    region = region and task_region_y[0] <= y <= task_region_y[1]
                if not valid or base['conservative_overlap'] or arm['conservative_overlap']:
                    label='COLLISION / INVALID'
                elif min(base['clearance_lower_bound_m'],arm['clearance_lower_bound_m'])<.02 or not region:
                    label='CONSTRAINED'
                else:label='SAFE'
                front=-np.inf;radius=0.
                for name,(lo,hi) in audit['legacy_guard_body_bounds'].items():
                    fake=dict(body=name,local_min=lo,local_max=hi)
                    center,rotation,half=world_box(fake,bodies)
                    corners=np.asarray([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)])*half
                    world=corners@rotation.T+center
                    front=max(front,float(world[:,0].max()))
                    radius=max(radius,float(np.linalg.norm(world[:,:2]-[x,y],axis=1).max()))
                _,old=guard.apply([.08,0,0],yaw,front,radius)
                rows.append(dict(x_m=float(x),y_m=float(y),yaw_deg=yaw_deg,label=label,
                    base_clearance_lower_bound_m=base['clearance_lower_bound_m'],
                    observation_clearance_lower_bound_m=arm['clearance_lower_bound_m'],
                    base_potential_overlap=base['conservative_overlap'],
                    observation_potential_overlap=arm['conservative_overlap'],
                    joint_limit_valid=valid,target_task_region=region,
                    old_guard_blocks_forward=old['triggered'],legacy_robot_front_x=front))
                if table_parts:
                    legs = clearance(leg_shapes,bodies,groups=('base',))
                    rows[-1].update(base_leg_clearance_lower_bound_m=legs['clearance_lower_bound_m'],
                                    base_leg_potential_overlap=legs['conservative_overlap'])
    with (out/'workspace_samples.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts=dict(Counter(row['label'] for row in rows))
    over=[r for r in rows if r['label']=='SAFE' and r['old_guard_blocks_forward']]
    base_free_blocked=[r for r in rows if not r['base_potential_overlap'] and r['old_guard_blocks_forward']]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True)
    colors={'SAFE':'#2a9d8f','CONSTRAINED':'#e9c46a','COLLISION / INVALID':'#e76f51'}
    for ax,yaw in zip(axes,yaws):
        for label,color in colors.items():
            selected=[r for r in rows if r['yaw_deg']==yaw and r['label']==label]
            ax.scatter([r['x_m'] for r in selected],[r['y_m'] for r in selected],s=20,color=color,label=label)
        ax.set_title(f'yaw {yaw:g} deg');ax.set_xlabel('base x (m)');ax.set_aspect('equal');ax.grid(alpha=.2)
    axes[0].set_ylabel('base y (m)');axes[-1].legend(loc='upper right',fontsize=6)
    fig.tight_layout();fig.savefig(out/'workspace_xy.png',dpi=150);plt.close(fig)
    return dict(sample_count=len(rows),x_range_m=[float(xs[0]),float(xs[-1])],y_range_m=[float(ys[0]),float(ys[-1])],
                yaw_slices_deg=list(yaws),counts=counts,observation_joint_margins=margins,
                task_region_y=task_region_y,target_position=list(target_position),
                guard_decision='GUARD_CONSERVATIVE' if over else 'GUARD_REASONABLE',
                geometry_safe_but_guard_blocked=len(over),base_free_but_guard_blocked=len(base_free_blocked),
                safe_blocked_examples=over[:12],
                semantics='Conservative collider OBB SAT; positive separation is a clearance lower bound; overlap is potential, not confirmed PhysX collision. SAFE requires >=2 cm and provisional forward task region. No IK or path validation.',
                old_guard_modified=False)
