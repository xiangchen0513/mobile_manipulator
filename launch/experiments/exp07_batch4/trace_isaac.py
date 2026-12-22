"""单例只读旁路采样，复用原验证入口的全部控制和判据。"""
import sys
from pathlib import Path
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from launch.experiments.exp05_curobo import verify_task2c_physx_isaac as runner


class ContactTrace(runner.PhaseContactAuditor):
    def __init__(self,runtime,target_prim_prefix):
        super().__init__(runtime,target_prim_prefix)
        self.rows=[]
        self.key=next(k for k,v in runtime.scene.specs.items() if v.prim_path==target_prim_prefix)
        self.start=runtime.steps

    def poll(self):
        observer=self.runtime.collision_observer
        events=[ev for ev in observer.recent_events if ev['sequence']>self.last_seq
                and any(p.startswith(self.target_prefix) for p in ev['pair'])
                and any(p.startswith('/World/Robot/') for p in ev['pair'])]
        super().poll()
        rt=self.runtime
        if events or (rt.steps-self.start)%6==0:
            p,q=rt.scene.object_pose(self.key)
            self.rows.append(dict(step=int(rt.steps-self.start),phase=self.phase,pos=p.tolist(),quat=q.tolist(),
                opening=float(rt.actual_gripper_opening()),arm=list(map(float,rt.actual_arm_q())),
                events=[dict(pair=e['pair'],sequence=e['sequence'],contacts=e['contacts']) for e in events]))

    def summary(self):
        output=Path(sys.argv[sys.argv.index('--out-json')+1]).with_suffix('.trace.json')
        output.write_text(json.dumps(dict(dt=self.runtime.dt,rows=self.rows)))
        return super().summary()


if __name__=='__main__':
    bundle=json.loads(Path(sys.argv[sys.argv.index('--bundle-json')+1]).read_text())
    assert len(bundle['trials'])==1 and bundle['trials'][0]['trial_id']=='B4_C08_std_Self'
    runner.PhaseContactAuditor=ContactTrace
    raise SystemExit(runner.main())
