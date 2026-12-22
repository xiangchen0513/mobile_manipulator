"""One isolated run. Same runner as B6. Set only effort targets, undo before the next reset."""
from pathlib import Path
from unittest.mock import patch
import sys,json,subprocess
import numpy as np
import physical6 as prev
from physical6 import runner,base
dest=Path(sys.argv[sys.argv.index('--out-json')+1])
base.out=dest.parent
cfg=json.loads((base.out/'drive.json').read_text())
assert not dest.exists()
blocked=False
class TrialTrace(prev.Trace):
    def __init__(self,runtime,target_prim_prefix):
        global trace
        self.ff=prev.current.startswith(('FF_','pair_'))
        self.factor=0.
        self.ramp=0
        self.saturated=0
        self.hold=0
        self.stopping=False
        self.request=[0.]*6
        self.readback=[0.]*6
        trace=self
        super().__init__(runtime,target_prim_prefix)
        assert np.max(abs(np.array(self.rows[0]['actuation'])))<1e-6
    def poll(self):
        super().poll()
        r=self.rows[-1]
        rt=self.runtime
        v=rt.robot.root_physx_view
        j=rt.ids
        r.update(raw_vel=v.get_dof_velocities()[0,j].tolist(),raw_q=v.get_dof_positions()[0,j].tolist(),
            actuation=v.get_dof_actuation_forces()[0,j].tolist(),projected=v.get_dof_projected_joint_forces()[0,j].tolist(),
            factor=self.factor,request=self.request,readback=self.readback)
        if len(self.rows)<2:return
        self.hold=self.hold+1 if r['state']=='HOLD' else 0
        speed=np.max(abs(np.subtract(r['arm'],self.rows[-2]['arm'])))/rt.dt
        err=np.max(abs(np.subtract(r['arm'],r['cmd'])))
        ratio=max(abs(np.divide(r['projected'],r['effort'])))
        self.saturated=self.saturated+1 if ratio>=.99 else 0
        osc=False
        if self.hold>=24:
            q=np.array([x['arm'] for x in self.rows[-16:]])
            osc=bool(np.max(np.ptp(q,axis=0))>.015 and np.max((np.diff(q,axis=0)[1:]*np.diff(q,axis=0)[:-1]<0).sum(0))>=6)
        if (rt.contact_safety.stop_reason or self.saturated>=20 or osc or not np.isfinite(speed+err+ratio)
                or speed>cfg['step_limit_rad_s'] or err>cfg['peak_tracking_rad']):
            raise RuntimeError(('stop',r['phase'],r['step'],speed,err,ratio,osc,rt.contact_safety.stop_reason))
    def summary(self):
        if prev.current=='A_C02_2v' and self.phase=='dry_hold':
            rt=self.runtime
            for phase,ff in [('ff_static',True),('restored',False)]:
                self.set_phase(phase);self.ff=ff
                for _ in range(cfg['ramp_steps']+cfg['plateau']):
                    runner._apply_optional_base_hold(rt,hold,stats)
                    rt.step(render=False)
                    self.poll()
        return super().summary()

def run(rt,cond,t):
    global blocked,trace,hold,stats
    key=t['trial_id']
    if blocked:
        return dict(trial_id=key,executed=False,success=False,failure_stage='SKIP',reason='prior stop')
    if not t['dry']:
        rc=subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('guard7.py')),str(base.out)])
        if rc.returncode:
            return dict(trial_id=key,executed=False,success=False,failure_stage='VETO',reason='dry gate')
    trace=None
    hold=tuple(cond.scenario.base_pose);stats={}
    robot=rt.robot
    v=robot.root_physx_view
    j=rt.ids
    orig=robot.write_data_to_sim
    effort=robot.data.joint_effort_target[:,j].clone()
    assert float(effort.abs().max())==0.
    api=rt.sim._physics_context._physx_scene_api
    meta=dict(dt=rt.dt,solver=str(api.GetSolverTypeAttr().Get()),each=api.GetEnableExternalForcesEveryIterationAttr().Get(),
              gravity=list(rt.sim.cfg.gravity),joints=robot.joint_names,ids=j)
    base.write(base.out/(key+'.config.json'),meta)
    lim=v.get_dof_max_forces()[0,j]
    def write():
        if trace is None:return orig()
        if rt.contact_safety.stop_reason:
            robot.set_joint_effort_target(effort,joint_ids=j)
            return orig()
        trace.ramp=max(0,min(cfg['ramp_steps'],trace.ramp+(1 if trace.ff else -1)))
        trace.factor=trace.ramp/cfg['ramp_steps']
        cmd=v.get_gravity_compensation_forces()[:,-robot.num_joints:][:,j]*trace.factor
        if not float((cmd.abs()/lim).max())<cfg['feed_fraction']:
            raise RuntimeError('feedforward margin')
        robot.set_joint_effort_target(cmd,joint_ids=j)
        trace.request=cmd[0].tolist()
        orig()
        actual=v.get_dof_actuation_forces()[0,j]
        trace.readback=actual.tolist()
        if float((actual-cmd[0]).abs().max())>1e-4:
            raise RuntimeError(('effort mismatch',trace.request,trace.readback))
    try:
        with patch.object(robot,'write_data_to_sim',write):
            res=prev.run(rt,cond,t)
        if t['dry'] and not res['tracking_completed']:
            blocked=True
        return res
    except Exception:
        blocked=True
        if trace is not None:
            base.write(base.out/(key+'.abort.json'),dict(rows=trace.rows))
        raise
    finally:
        robot.set_joint_effort_target(effort,joint_ids=j)
        orig()
        base.write(base.out/(key+'.restore.json'),dict(target=v.get_dof_actuation_forces()[0,j].tolist()))
        trace=None

if __name__=='__main__':
    prev.Trace=TrialTrace
    runner.PhaseContactAuditor=TrialTrace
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
    raise SystemExit(runner.main())
