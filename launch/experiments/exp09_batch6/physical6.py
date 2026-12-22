"""Instrument the frozen runner. Only the two empty-target controls add stationary holds."""
import sys,time
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import phys as base
from phys import runner,scene_cfg,cfg
from mobile_manipulator.control.mobile_base_nav import read_runtime_base_pose_world
original_auditor=runner.PhaseContactAuditor
execute=runner._execute_bundle_trial

class Trace(base.Trace):
    def poll(self):
        super().poll()
        rt=self.runtime
        a=rt.arm_command
        v=rt.robot.root_physx_view
        j=rt.ids
        self.rows[-1].update(cmd=v.get_dof_position_targets()[0,j].tolist(),
            generated=list(a.command),target=list(a.target),state=a.state,tick=a.steps,total=a.planned_steps,
            base=read_runtime_base_pose_world(rt),root=rt.robot.data.root_state_w[0,:7].tolist(),
            vel=rt.robot.data.joint_vel[0,j].tolist(),
            stiff=v.get_dof_stiffnesses()[0,j].tolist(),damp=v.get_dof_dampings()[0,j].tolist(),
            effort=v.get_dof_max_forces()[0,j].tolist(),
            gravity=v.get_gravity_compensation_forces()[0,-rt.robot.num_joints:][j].tolist())
    def summary(self):
        if self.key=="F1":
            (base.out/"F1_probe.json").rename(base.out/(current+".probe.json"))
        base.write(base.out/(current+'.trace.json'),dict(dt=self.runtime.dt,key=current,rows=self.rows))
        self.sub=None
        return original_auditor.summary(self)

def run(rt,cond,t):
    global current
    current=t['trial_id']
    if not t['dry']:
        return execute(rt,cond,t)
    start=time.perf_counter()
    runner.reset_shelf_scenario(rt,replace(cond.scenario,active_objects={}),render=False,settle_steps=35)
    pose=tuple(cond.scenario.base_pose)
    stats={}
    auditor=Trace(rt,rt.scene.specs[cond.scenario.target_object].prim_path)
    assert auditor.rows[0]['pos'][0]<0, 'target not parked'
    def step():
        runner._apply_optional_base_hold(rt,pose,stats)
        rt.step(render=False)
        auditor.poll()
    auditor.set_phase('preopen')
    cmd=float(runner._grasp_from_dict(t['grasp']).pregrasp_gripper_command())
    rt.submit_gripper_target(cmd)
    for _ in range(150):
        step()
        if abs(rt.actual_gripper_opening()-cmd)<.03:
            break
    for key,phase,settle in [('unfold_from_home','transit',6),('free_to_pregrasp','pregrasp',16),('approach_linear','approach',18)]:
        auditor.set_phase(phase)
        approach=phase=='approach'
        ok,reason=runner._execute_segment_waypoints(rt,runner._downsample_segment(t['segments'][key],.12 if approach else .14),
            auditor=auditor,speed=.35 if approach else 1.35,end_settle_steps=settle,mid_settle_steps=2,
            base_hold_pose_w=pose,hold_stats=stats)
        if not ok:
            break
        if phase!='transit':
            auditor.set_phase('dry_hold' if approach else 'probe_hold')
            for _ in range(120):
                step()
    return dict(trial_id=current,executed=False,success=False,tracking_completed=ok,failure_stage='TRACK_ONLY' if ok else phase,
        reason='target parked, no close' if ok else reason,contact_audit=auditor.summary(),wall_s=time.perf_counter()-start)

if __name__=='__main__':
    dest=Path(sys.argv[sys.argv.index('--out-json')+1])
    base.out=dest.parent
    assert not dest.exists()
    base.get_cfg=scene_cfg.get_scene_cfg
    base.get_conditions=runner.build_batch1_conditions
    base.old_xmax=runner._exact_mesh_max_x
    runner._exact_mesh_max_x=base.xmax
    runner.build_batch1_conditions=base.conditions
    runner.PhaseContactAuditor=Trace
    runner._execute_bundle_trial=run
    from isaaclab.app import AppLauncher
    original=AppLauncher.__init__
    def enable_queries(self,*args,**kwargs):
        original(self,*args,**kwargs)
        import isaaclab.sim as sim
        original_cfg=sim.SimulationCfg
        class QueryConfig(original_cfg):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw)
                self.enable_scene_query_support=True
        sim.SimulationCfg=QueryConfig
    AppLauncher.__init__=enable_queries
    with patch.object(scene_cfg,'get_scene_cfg',cfg):
        if 'mobile_manipulator.sim.runtime' in sys.modules:
            sys.modules['mobile_manipulator.sim.runtime'].get_scene_cfg=cfg
        raise SystemExit(runner.main())
