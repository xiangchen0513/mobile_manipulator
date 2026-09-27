"""Diagnostic-only arm hold traces; never writes formal acceptance or asset layers.

Each --case runs in a fresh SimulationApp. --analyze only reads these traces and
historical beta1/alpha evidence. Effort estimates are NOT measured drive torque.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import traceback

if __package__ in (None, ''):
    MOBILE_MANIPULATOR_ROOT = next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

OUT = MOBILE_MANIPULATOR_ROOT/'generated/arm_hold_diagnostic'
DT = 1/120
CASES = ('nonzero_planar', 'zero_planar', 'nonzero_beta1', 'nonzero_settled', 'nonzero_no_gravity')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', choices=CASES, default='nonzero_planar')
parser.add_argument('--analyze', action='store_true')
args = parser.parse_args()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def analyze():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal import find_peaks
    from tests.support.beta1_metrics import log_diagnostics

    alpha = json.loads((MOBILE_MANIPULATOR_ROOT/'generated/static_C1_v02_collisionfix.json').read_text())
    gate = float(alpha['arm_joints'][2]['max_deviation_deg'])*2+.5

    def metrics(d):
        t = d['time_s']; err = np.rad2deg(d['q'].astype(float)-d['target'].astype(float)); rows = []
        for i in range(6):
            e = err[:, i]; a = abs(e); peak = int(a.argmax())
            def entry(band, permanent=False):
                if permanent:
                    outside = np.flatnonzero(a >= band)
                    k = int(outside[-1]+1) if len(outside) else 0
                    return float(t[k]) if k < len(t) and t[-1]-t[k] >= .5 else None
                inside = np.flatnonzero(a[peak:] < band)
                return float(t[peak+inside[0]]) if len(inside) else None
            tails = {}
            for seconds in (1, 2):
                v = e[t >= t[-1]-seconds-1e-10]
                tails[f'last_{seconds}s'] = dict(mean_abs_deg=float(abs(v).mean()),
                    max_abs_deg=float(abs(v).max()), rms_deg=float(np.sqrt((v*v).mean())),
                    mean_signed_deg=float(v.mean()))
            # Diagnostic descriptors, not acceptance: extrema must have >=0.02 deg prominence.
            maxima = find_peaks(e, prominence=.02)[0]
            minima = find_peaks(-e, prominence=.02)[0]
            extrema = sorted([(int(k), 'maximum') for k in maxima]+[(int(k), 'minimum') for k in minima])
            rows.append(dict(joint=f'xarm_joint{i+1}', max_abs_error_deg=float(a[peak]),
                max_deviation_from_initial_deg=float(np.rad2deg(abs(d['q'][:, i]-d['q'][0, i])).max()),
                signed_peak_error_deg=float(e[peak]), peak_step=peak, peak_time_s=float(t[peak]),
                sample_error_deg={str(v):float(e[np.argmin(abs(t-v))]) for v in (.1,.2,.5,1.,2.)},
                final_error_deg=float(e[-1]), max_abs_velocity_rad_s=float(abs(d['dq'][:, i]).max()),
                first_return_after_peak_s={str(b):entry(b) for b in (gate,1.,.5,.2)},
                settling_time_s={str(b):entry(b,True) for b in (gate,1.,.5,.2)},
                settling_definition='First sampled time inside strict band for all remaining samples, with >=0.5s remaining; null=never.',
                extrema_prominence_deg=.02,
                extrema=[dict(step=k,time_s=float(t[k]),error_deg=float(e[k]),kind=kind) for k,kind in extrema],
                **tails))
        return rows

    reports = {}
    for case in CASES:
        path = OUT/f'{case}.npz'
        if not path.exists():
            continue
        d = np.load(path)
        raw = json.loads((OUT/f'{case}.json').read_text())
        rows = metrics(d)
        from scipy.spatial.transform import Rotation
        rpy = Rotation.from_quat(d['root'][:,[4,5,6,3]]).as_euler('xyz',degrees=True)
        finite = all(np.isfinite(d[k]).all() for k in d.files if d[k].dtype.kind in 'fiu')
        limits=np.asarray(raw['runtime']['position_limits_rad'])
        report = dict(joints=rows, setup=raw, finite=bool(finite),
            max_abs_roll_pitch_deg=abs(rpy[:,:2]).max(0).tolist(),
            root_z_min_max_m=[float(d['root'][:,2].min()),float(d['root'][:,2].max())],
            root_xy_displacement_m=float(np.linalg.norm(d['root'][-1,:2]-d['root'][0,:2])),
            minimum_arm_collision_mesh_z_m=float(d['arm_mesh_min_z_m'].min()),
            min_joint_limit_margin_rad=np.minimum(d['q']-limits[:,0],limits[:,1]-d['q']).min(0).tolist(),
            last_1s_mean_reported_velocity_rad_s=d['dq'][d['time_s']>=4].mean(0).tolist(),
            last_1s_mean_position_difference_velocity_rad_s=(np.diff(d['q'][-121:],axis=0)/DT).mean(0).tolist(),
            max_abs_pre_step_target_error_rad=float(abs(d['pre_target']-d['target']).max()),
            max_abs_pre_step_velocity_target_rad_s=float(abs(d['pre_velocity_target']).max()),
            max_abs_pre_step_feedforward_effort=float(abs(d['pre_feedforward_effort']).max()),
            max_abs_estimated_effort=d['pre_computed_effort_estimate'].__abs__().max(0).tolist(),
            clipped_estimate_fraction=(abs(d['pre_clipped_effort_estimate']) >= np.array(raw['runtime']['max_force'])-1e-5).mean(0).tolist(),
            max_abs_projected_joint_force=abs(d['projected_joint_force']).max(0).tolist(),
            log=log_diagnostics(OUT/f'{case}.log'))
        reports[case]=report
    old=np.load(MOBILE_MANIPULATOR_ROOT/'generated/beta1_arm_hold_trajectory.npz')
    reports['historical_beta1']=dict(joints=metrics(old))
    if 'nonzero_beta1' in reports:
        d=np.load(OUT/'nonzero_beta1.npz')
        reports['nonzero_beta1']['historical_trace_comparison']={k:float(abs(d[k]-old[k]).max()) for k in ('q','dq')}
    dump(OUT/'analysis.json',dict(historical_joint3_gate_deg=gate,cases=reports,
         effort_note='ImplicitActuator computed/applied arrays are pre-step PD estimates and clipped estimates, NOT measured PhysX drive torque. Projected joint force is incoming joint wrench projected on DOF, not isolated motor torque.'))
    d=np.load(OUT/'nonzero_planar.npz');t=d['time_s'];e=np.rad2deg(d['q']-d['target'])
    fig,axs=plt.subplots(3,2,figsize=(12,9),sharex=True)
    for i,ax in enumerate(axs.flat):
        ax.plot(t,e[:,i],label='nonzero home / formal planar support')
        if (OUT/'zero_planar.npz').exists():
            z=np.load(OUT/'zero_planar.npz');ax.plot(z['time_s'],np.rad2deg(z['q'][:,i]-z['target'][i]),label='zero home / same support',alpha=.75)
        ax.set_title(f'xarm_joint{i+1}');ax.set_ylabel('actual - target [deg]');ax.grid(alpha=.3)
    axs[0,0].legend(fontsize=8);axs[2,0].set_xlabel('Time after arm apply [s]');axs[2,1].set_xlabel('Time [s]')
    fig.tight_layout();fig.savefig(OUT/'joint_error_vs_time.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(4,1,figsize=(11,10),sharex=True)
    axs[0].plot(t,np.rad2deg(d['q'][:,2]),label='actual');axs[0].plot(t,np.full(len(t),np.rad2deg(d['target'][2])),label='target',ls='--');axs[0].set_ylabel('Joint3 angle [deg]');axs[0].legend()
    for case,color in [('nonzero_planar','C0'),('zero_planar','C1'),('nonzero_beta1','C2'),('nonzero_settled','C3')]:
        if not (OUT/f'{case}.npz').exists():continue
        x=np.load(OUT/f'{case}.npz');axs[1].plot(x['time_s'],np.rad2deg(x['q'][:,2]-x['target'][2]),label=case,color=color)
    axs[1].axhline(gate,color='k',ls=':',label='historical alpha gate');axs[1].axhline(-gate,color='k',ls=':');axs[1].set_ylabel('Error [deg]');axs[1].legend(fontsize=8)
    axs[2].plot(t,d['dq'][:,2]);axs[2].set_ylabel('Joint3 velocity [rad/s]')
    axs[3].plot(t,d['root'][:,2],label='root z [m]');ax2=axs[3].twinx();ax2.plot(t,d['normal_impulse_Ns'],color='C3',alpha=.6,label='ground normal impulse [Ns]');ax2.set_ylabel('Ground impulse [Ns]');axs[3].set_ylabel('Root z [m]');axs[3].set_xlabel('Time after arm apply [s]')
    for ax in axs:ax.grid(alpha=.3);ax.set_xlim(0,.6)
    fig.tight_layout();fig.savefig(OUT/'joint3_response.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v['joints'][2] for k,v in reports.items()},indent=2))


if args.analyze:
    analyze()
    sys.exit(0)

OUT.mkdir(parents=True,exist_ok=True)
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cpu',rendering_mode='performance',multi_gpu=False).app
import numpy as np
import torch
import carb.settings
import omni.physx
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from isaacsim.core.api.objects import GroundPlane
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control import apply_configured_arm_initial_state
from mobile_manipulator.scene import configure_planar_support,audit_planar_support


def arr(t):
    return t.detach().cpu().numpy().copy()


sim=None;subscription=None;report={};step=0;phase='reset';normal_impulse=0.;contact_events=[]
try:
    arm_cfg=replace(ARM_CONTROL_CFG,initial_joint_pos=(0.,)*6) if args.case=='zero_planar' else ARM_CONTROL_CFG
    cfg=MOBILE_MANIPULATOR_CFG.copy()
    cfg.init_state.joint_pos.update(arm_cfg.initial_joint_pos_dict)
    simulation_cfg=sim_utils.SimulationCfg(dt=DT,device='cpu')
    if args.case=='nonzero_no_gravity':simulation_cfg.gravity=(0.,0.,0.)  # diagnostic-only counterfactual
    sim=sim_utils.SimulationContext(simulation_cfg)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe();sim._app_control_on_stop_handle=None
    GroundPlane('/World/Ground',size=10.,z_position=0.)
    robot=Articulation(cfg)
    prims=list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'),Usd.TraverseInstanceProxies()))
    root=next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    wheels={f'support_{i}':str(p.GetPath()) for i,p in enumerate(p for p in prims if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI))}
    assert len(wheels)==4
    if args.case!='nonzero_beta1':configure_planar_support(sim.stage,wheels)
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
    PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
    def on_contact(headers,data):
        global normal_impulse
        for h in headers:
            paths=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1)]
            if not h.num_contact_data:continue
            impulse=sum(abs(float(np.dot(np.asarray(data[k].impulse),np.asarray(data[k].normal))))
                for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data))
            is_ground=any('/Ground/' in p for p in paths)
            if is_ground:normal_impulse+=impulse
            contact_events.append(dict(phase=phase,step=step,paths=paths,normal_impulse_Ns=impulse,
                minimum_separation_m=min(float(data[k].separation) for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data)),
                arm_ground=is_ground and any('/Robot/xarm_' in p for p in paths)))
    subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    sim.reset();robot.update(DT)
    view=robot.root_physx_view
    robot.set_joint_position_target(view.get_dof_position_targets().clone())
    robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
    applied=apply_configured_arm_initial_state(robot,arm_cfg)
    ids=applied.joint_ids;target=applied.position
    runtime={key:arr(getter())[0,ids].tolist() for key,getter in dict(stiffness=view.get_dof_stiffnesses,
        damping=view.get_dof_dampings,max_force=view.get_dof_max_forces,velocity_limit=view.get_dof_max_velocities,
        position_limits_rad=view.get_dof_limits).items()}
    usd={p.GetName():{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('drive:','physxJoint:','physics:lower','physics:upper'))}
         for p in prims if p.GetName() in arm_cfg.joint_names and p.IsA(UsdPhysics.RevoluteJoint)}
    report=dict(case=args.case,arm_config=asdict(arm_cfg),dt_s=DT,steps=600,
        gravity_m_s2=list(simulation_cfg.gravity),runtime=runtime,usd_drive=usd,actuator_class=type(robot.actuators['xarm']).__name__,
        initialization=applied.verification,body_names=robot.body_names,joint_names=robot.joint_names,
        mass_kg=float(arr(view.get_masses()).sum(dtype=np.float64)),
        floating_base=not robot.is_fixed_base,
        self_collision_enabled=PhysxSchema.PhysxArticulationAPI(root).GetEnabledSelfCollisionsAttr().Get(),
        base_placement=cfg.init_state.pos,base_control='No planar root velocity writes: free floating base, same as beta1 arm hold.',
        scene='formal planar support' if args.case!='nonzero_beta1' else 'diagnostic reproduction of unchanged beta1 ground (two colliders, original friction)',
        effort_semantics='computed/clipped are pre-step ImplicitActuator estimates, not actual drive torque; projected_joint_force includes incoming joint wrench.',
        ground_colliders=[dict(path=str(p.GetPath()),type=p.GetTypeName(),enabled=UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())
            for p in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Ground')) if p.HasAPI(UsdPhysics.CollisionAPI)])
    cache=UsdGeom.XformCache();geometries=[]
    for p in prims:
        if not p.IsA(UsdGeom.Mesh) or '/collisions/' not in str(p.GetPath()):continue
        owner=p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        if not owner or not owner.GetName().startswith('xarm_'):continue
        pts=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=float);pts=pts[ConvexHull(pts).vertices]
        m=np.asarray(cache.GetLocalToWorldTransform(p))@np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(owner)))
        geometries.append((robot.body_names.index(owner.GetName()),pts@m[:3,:3]+m[3,:3]))
    if args.case=='nonzero_settled':
        phase='pre_settle'
        for step in range(1,601):
            robot.set_joint_position_target(target,joint_ids=ids);robot.write_data_to_sim();sim.step(render=False);robot.update(DT)
        report['before_settled_reapply_root']=arr(robot.data.root_state_w)[0].tolist()
        # No root placement/velocity edits: naturally landed state. Only reapply same arm q/qd/target.
        applied=apply_configured_arm_initial_state(robot,arm_cfg)
        report['settled_reapply_verification']=applied.verification
    phase='measured';step=0;normal_impulse=0.
    records={k:[] for k in ('q','dq','root','target_readback','projected_joint_force','normal_impulse_Ns','arm_mesh_min_z_m')}
    pre={k:[] for k in ('pre_target','pre_velocity_target','pre_feedforward_effort','pre_computed_effort_estimate','pre_clipped_effort_estimate')}
    def sample():
        records['q'].append(arr(view.get_dof_positions())[0,ids]);records['dq'].append(arr(view.get_dof_velocities())[0,ids])
        records['root'].append(arr(robot.data.root_state_w)[0]);records['target_readback'].append(arr(view.get_dof_position_targets())[0,ids])
        records['projected_joint_force'].append(arr(view.get_dof_projected_joint_forces())[0,ids])
        records['normal_impulse_Ns'].append(normal_impulse)
        poses=arr(robot.data.body_state_w)[0,:,:7]
        records['arm_mesh_min_z_m'].append(min(float((pts@Rotation.from_quat(poses[bi,[4,5,6,3]]).as_matrix()[2,:]+poses[bi,2]).min()) for bi,pts in geometries))
    sample()
    for step in range(1,601):
        normal_impulse=0.
        robot.set_joint_position_target(target,joint_ids=ids);robot.write_data_to_sim()
        pre['pre_target'].append(arr(view.get_dof_position_targets())[0,ids])
        pre['pre_velocity_target'].append(arr(view.get_dof_velocity_targets())[0,ids])
        pre['pre_feedforward_effort'].append(arr(view.get_dof_actuation_forces())[0,ids])
        pre['pre_computed_effort_estimate'].append(arr(robot.data.computed_torque)[0,ids])
        pre['pre_clipped_effort_estimate'].append(arr(robot.data.applied_torque)[0,ids])
        sim.step(render=False);robot.update(DT);sample()
        if not all(np.isfinite(records[k][-1]).all() for k in ('q','dq','root')):raise RuntimeError('Nonfinite state')
        if step%120==0:print('HOLD_DIAGNOSTIC',args.case,step,flush=True)
    data={k:np.asarray(v) for k,v in {**records,**pre}.items()}
    data.update(time_s=np.arange(601)*DT,pre_time_s=np.arange(600)*DT,target=arr(target)[0],joint_names=np.asarray(arm_cfg.joint_names))
    data['error_rad']=data['q']-data['target']
    np.savez_compressed(OUT/f'{args.case}.npz',**data)
    report['contact_events']=contact_events
    if args.case!='nonzero_beta1':report['support_audit']=audit_planar_support(sim.stage,wheels)
    report['completed']=True
    print('DIAGNOSTIC_COMPLETE',args.case,flush=True)
except BaseException:
    report['exception']=traceback.format_exc();traceback.print_exc();raise
finally:
    dump(OUT/f'{args.case}.json',report)
    subscription=None
    if sim is not None:
        sim.clear_all_callbacks();sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
