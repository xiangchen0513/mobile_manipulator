"""Read-only state instrumentation of the unchanged formal arm hold scene.

No acceptance output, state filtering, physics overrides, or controller changes.
Each run uses a fresh app; --analyze is an offline operation.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

if __package__ in (None, ''):
    MOBILE_MANIPULATOR_ROOT = next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

OUT = MOBILE_MANIPULATOR_ROOT/'generated/joint_velocity_diagnostic'
DT = 1/120
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--analyze', action='store_true')
args = parser.parse_args()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def analyze():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(OUT/'trajectory.npz')
    # Initial state plus 600 after-update samples; double precision BEFORE subtracting.
    q = np.vstack([d['before_lab_q'][0], d['updated_lab_q']]).astype(float)
    v = np.vstack([d['before_lab_v'][0], d['updated_lab_v']]).astype(float)
    t = np.arange(len(q))*DT
    fd = np.diff(q, axis=0)/DT  # interval [n-1,n], labelled by right endpoint
    central = (q[2:]-q[:-2])/(2*DT)  # instantaneous reference at t[1:-1]
    rows = []
    def stats(x):
        return dict(mean=x.mean(0).tolist(), rms=np.sqrt((x*x).mean(0)).tolist(),
                    max_abs=abs(x).max(0).tolist())
    for label, start, end in [('startup',0.,.5), ('steady',4.,5.)]:
        a, b = round(start/DT), round(end/DT)
        report = v[a+1:b+1]; f = fd[a:b]
        cm = (t[1:-1]>=start) & (t[1:-1]<=end)
        rows.append(dict(window=label, start_s=start, end_s=end,
            mean_q_rad=q[a:b+1].mean(0).tolist(), q_range_rad=np.ptp(q[a:b+1],axis=0).tolist(),
            reported_rad_s=stats(report), difference_rad_s=stats(f),
            reported_minus_difference_rad_s=stats(report-f), central_rad_s=stats(central[cm]),
            reported_minus_central_rad_s=stats(v[1:-1][cm]-central[cm]),
            actual_position_change_rad=(q[b]-q[a]).tolist(),
            expected_change_right_endpoint_rad=(report.sum(0)*DT).tolist(),
            expected_change_trapezoidal_rad=(np.trapz(v[a:b+1],dx=DT,axis=0)).tolist()))
    result = dict(windows=rows, dt_s=DT, units='rad, rad/s',
        difference_definition='(q[n]-q[n-1])/dt, after-update states; endpoint reported v[n]. Central reference at n uses q[n+1],q[n-1].',
        all_finite=all(bool(np.isfinite(d[k]).all()) for k in d.files if d[k].dtype.kind in 'fiu'),
        lab_physx_max_abs={phase:{x:float(abs(d[f'{phase}_lab_{x}']-d[f'{phase}_physx_{x}']).max()) for x in ('q','v')}
                           for phase in ('before','stepped','updated')},
        before_update_vs_previous_max_abs={x:float(abs(d[f'stepped_lab_{x}']-d[f'before_lab_{x}']).max()) for x in ('q','v')},
        sleeping_samples=int(d['sleeping'].sum()), sleep_sample_count=int(d['sleeping'].size),
        target_max_abs_drift_rad=float(abs(d['target']-d['target'][0]).max()))
    previous=np.load(MOBILE_MANIPULATOR_ROOT/'generated/arm_hold_diagnostic/nonzero_planar.npz')
    result['previous_standard_loop_max_difference']={k:float(abs(vv-previous[k]).max()) for k,vv in [('q',q),('dq',v)]}
    log=(OUT/'run.log').read_text(errors='replace')
    result['log_errors']=[line for line in log.splitlines() if '[Error]' in line or '[Fatal]' in line or 'Traceback' in line]
    result['interpretation']=dict(classification='F: TGS numerical solver state',
        root_cause='TGS substep integration with external forces applied once per frame; endpoint velocity is not frame-average position derivative.',
        runtime_evidence='TGS, 32 position / 1 velocity iterations, enableExternalForcesEveryIteration=False; Lab and direct PhysX equal after update; awake throughout.',
        observation_recommendation='NOT YET JUSTIFIED for a physically interchangeable Sim/Real joint-velocity observation; raw PhysX solver state remains readable.',
        formal_loop_change_needed=False,
        boundary='No solver substep instrumentation or physics-setting intervention; mechanism identified from official documentation and matching runtime configuration, not a fitted exact torque model.')
    dump(OUT/'analysis.json', result)
    np.savez_compressed(OUT/'derived.npz',time_s=t,q=q,reported_velocity=v,
                        difference_time_s=t[1:],difference_velocity=fd,
                        central_time_s=t[1:-1],central_velocity=central)
    fig,axes=plt.subplots(2,1,figsize=(11,7))
    for ax,limits in zip(axes,[(0,.5),(4,5)]):
        ax.plot(t,v[:,2],label='Lab / PhysX reported velocity')
        ax.plot(t[1:],fd[:,2],label='Position backward difference (interval average)')
        ax.plot(t[1:-1],central[:,2],label='Position central difference',ls='--')
        ax.set_xlim(*limits);ax.set_ylabel('joint3 [rad/s]');ax.grid(alpha=.3);ax.legend()
    axes[1].set_ylim(-.15,.02)
    axes[-1].set_xlabel('Time after configured state application [s]')
    fig.tight_layout();fig.savefig(OUT/'joint3_velocity_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2))


if args.analyze:
    analyze()
    sys.exit(0)

OUT.mkdir(parents=True,exist_ok=True)
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True,device='cpu',rendering_mode='performance',multi_gpu=False).app
import numpy as np
import carb.settings
import omni.physx
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools, UsdUtils
from isaacsim.core.api.objects import GroundPlane
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control import apply_configured_arm_initial_state
from mobile_manipulator.scene import configure_planar_support, audit_planar_support


def arr(t):
    return t.detach().clone().cpu().numpy().copy()


sim = None
metadata = {}
try:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT,device='cpu'))
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    GroundPlane('/World/Ground',size=10.,z_position=0.)
    robot = Articulation(MOBILE_MANIPULATOR_CFG.copy())
    prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'),Usd.TraverseInstanceProxies()))
    root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    wheels = {f'support_{i}':str(p.GetPath()) for i,p in enumerate(p for p in prims
        if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI))}
    assert len(wheels)==4
    configure_planar_support(sim.stage,wheels)
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
    PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
    sim.reset()
    robot.update(DT)
    view = robot.root_physx_view
    robot.set_joint_position_target(view.get_dof_position_targets().clone())
    robot.set_joint_velocity_target(view.get_dof_velocity_targets().clone())
    applied = apply_configured_arm_initial_state(robot,ARM_CONTROL_CFG)
    ids = applied.joint_ids
    stage_id = UsdUtils.StageCache.Get().GetId(sim.stage).ToLongInt()
    sleep_path = PhysicsSchemaTools.sdfPathToInt(root.GetPath())
    physics = omni.physx.get_physx_simulation_interface()
    records = {}
    def save(key,value):
        records.setdefault(key,[]).append(value)
    def sample(phase):
        # Capture Lab BEFORE direct getters: tensor API reuses buffers and can alias Lab caches.
        save(phase+'_lab_q',arr(robot.data.joint_pos)[0,ids])
        save(phase+'_lab_v',arr(robot.data.joint_vel)[0,ids])
        save(phase+'_timestamps',np.array([robot.data._sim_timestamp,
            robot.data._joint_pos.timestamp,robot.data._joint_vel.timestamp]))
        save(phase+'_physx_q',arr(view.get_dof_positions())[0,ids])
        save(phase+'_physx_v',arr(view.get_dof_velocities())[0,ids])
    metadata = dict(dt_s=DT,steps=600,joint_names=robot.joint_names,arm_indices=ids,
        initialization=applied.verification,sleep_query_prim=str(root.GetPath()),
        sleep_query_stage_id=stage_id,device=robot.device,
        articulation_attributes={a.GetName():str(a.Get()) for a in root.GetAttributes()
                                 if a.GetName().startswith('physxArticulation:')},
        physics_scene=[{a.GetName():str(a.Get()) for a in p.GetAttributes()}
                       for p in sim.stage.Traverse() if p.IsA(UsdPhysics.Scene)],
        runtime_drive={k:arr(f())[0,ids].tolist() for k,f in dict(stiffness=view.get_dof_stiffnesses,
            damping=view.get_dof_dampings,max_force=view.get_dof_max_forces,
            velocity_limit=view.get_dof_max_velocities).items()})
    for step in range(1,601):
        robot.set_joint_position_target(applied.position,joint_ids=ids)
        robot.write_data_to_sim()
        save('target',arr(view.get_dof_position_targets())[0,ids])
        sample('before')
        sim.step(render=False)
        sample('stepped')
        robot.update(DT)
        sample('updated')
        save('root',arr(robot.data.root_state_w)[0])
        save('body_state',arr(robot.data.body_state_w)[0])
        save('sleeping',physics.is_sleeping(stage_id,sleep_path))
        if step%120==0:
            print('VELOCITY_AUDIT',step,'sleeping',records['sleeping'][-1],flush=True)
    np.savez_compressed(OUT/'trajectory.npz',**{k:np.asarray(v) for k,v in records.items()},
                        step=np.arange(1,601),time_s=np.arange(1,601)*DT)
    metadata['support_audit'] = audit_planar_support(sim.stage,wheels)
    metadata['completed'] = True
except BaseException:
    metadata['exception'] = traceback.format_exc()
    traceback.print_exc()
    raise
finally:
    dump(OUT/'run.json',metadata)
    if sim is not None:
        sim.clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
