"""One small CPU PhysX run, unchanged exp05 controls and verdicts, read-only step trace."""
import sys,json
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch
import numpy as np
from launch.experiments.exp05_curobo import verify_task2c_physx_isaac as runner
from mobile_manipulator.scene import scene_cfg
from mobile_manipulator.scene.unified_shelf_scene import ShelfObjectSpec
from fixtures import designs

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,default=lambda x:x.tolist()))
def cfg(name):
    ref=get_cfg(name)
    specs=tuple(replace(ref.spec('box'),name=k,size=(.112,.112,.144),park_pos=(-3.65,y,.075),
        usd_path=str((out/(k+'.usda')).resolve())) for k,y in [('F0',-.4),('F1',.4)])
    return replace(ref,objects=ref.objects+specs)

def conditions():
    cases=list(get_conditions())
    c=next(x for x in cases if x.case_id.startswith('C06'))
    for k in ('F0','F1'):
        s=replace(c.scenario,scenario_id=k,target_object=k,target_class='unknown',active_objects={k:(1.05,-.035,0.)})
        cases.append(replace(c,case_id=k,scenario=s))
    return cases

def xmax(spec,pos,q):
    if spec.name not in ('F0','F1'):
        return old_xmax(spec,pos,q)
    pts=np.vstack([np.array(list(product([-1,1],repeat=3)))*h+c for c,h in designs[spec.name]])
    return float(pos[0]+((pts-[0,0,72])@runner.pose_matrix(pos,q)[0,:3]).max()/1000)

def probe(rt,key):
    import carb,omni.physx
    query=omni.physx.get_physx_scene_query_interface()
    path=rt.scene.specs[key].prim_path
    p,q=rt.scene.object_pose(key)
    R=runner.pose_matrix(p,q)[:3,:3]
    def check(x,y,z):
        hits=[]
        def cb(hit):
            obj=str(hit.get('collision','') if isinstance(hit,dict) else getattr(hit,'collision','') or getattr(hit,'rigid_body',''))
            if path in obj:
                hits.append(obj)
            return True
        pt=carb.Float3(*map(float,p+R@np.array([x,y,z])/1000))
        query.overlap_sphere(.0015,pt,cb,False)
        return hits
    grid=[[x,y,z,check(x,y,z)] for x,y,z in product(range(-18,19,3),range(60,122,4),range(-50,51,4))]
    state=rt.scene.objects[key].data.root_state_w[0].detach().cpu().numpy()
    view=rt.scene.objects[key].root_physx_view
    info=dict(path=path,pos=p,q=q,vel=state[7:],hole=grid,body=check(0,52,0),rod=check(0,135,0),
        lower=check(0,90,-63),upper=check(0,90,63),mass=view.get_masses().tolist(),
        com=view.get_coms().tolist(),inertia=view.get_inertias().tolist())
    write(out/(key+'_probe.json'),info)
    assert info['body'] and all(bool(info[k])==(key=='F1') for k in ('rod','lower','upper'))
    assert not any(v[3] for v in grid)
    assert np.linalg.norm(p-[1.05,-.035,.572])<.001 and abs(q[0])>.99999 and np.linalg.norm(state[7:10])<.01

class Trace(runner.PhaseContactAuditor):
    def __init__(self,runtime,target_prim_prefix):
        super().__init__(runtime,target_prim_prefix)
        self.key=next(k for k,v in runtime.scene.specs.items() if v.prim_path==target_prim_prefix)
        self.rows=[]
        self.imp=[]
        self.start=runtime.steps
        self.ids=runtime.robot.find_bodies(['xarm_link6','xarm_left_finger','xarm_right_finger'],preserve_order=True)[0]
        if self.key in ('F0','F1'):
            probe(runtime,self.key)
        self.sub=runtime.collision_observer.subscribe(self.forces)
        self.poll()
    def forces(self,headers,data):
        from pxr import PhysicsSchemaTools
        for h in headers:
            if not h.num_contact_data:
                continue
            pair=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in [h.collider0,h.collider1]]
            if not any(p.startswith(self.target_prefix) for p in pair) or not any('/Robot/' in p for p in pair):
                continue
            for pt in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                imp=getattr(pt,'impulse',None)
                if hasattr(imp,'x'):
                    imp=[float(imp.x),float(imp.y),float(imp.z)]
                elif imp is not None:
                    imp=float(imp)
                self.imp.append(dict(pair=pair,impulse=imp,sep=float(pt.separation),
                    position=[float(pt.position.x),float(pt.position.y),float(pt.position.z)]))
    def poll(self):
        rt=self.runtime
        events=[dict(pair=e['pair'],sequence=e['sequence'],contacts=e['contacts']) for e in rt.collision_observer.recent_events
                if e['sequence']>self.last_seq and any(p.startswith('/World/Robot/') for p in e['pair'])
                and not all(p.startswith('/World/Robot/') for p in e['pair']) and not any('/Ground' in p for p in e['pair'])]
        super().poll()
        pos,q=rt.scene.object_pose(self.key)
        self.rows.append(dict(step=int(rt.steps-self.start),phase=self.phase,pos=pos.tolist(),quat=q.tolist(),
            opening=float(rt.actual_gripper_opening()),arm=list(map(float,rt.actual_arm_q())),
            bodies=rt.robot.data.body_state_w[0,self.ids,:7].detach().cpu().tolist(),events=events,imp=self.imp))
        self.imp=[]
    def summary(self):
        write(out/(self.key+'.trace.json'),dict(dt=self.runtime.dt,key=self.key,rows=self.rows))
        self.sub=None
        return super().summary()

if __name__=='__main__':
    dest=Path(sys.argv[sys.argv.index('--out-json')+1])
    out=dest.parent
    assert not dest.exists()
    get_cfg=scene_cfg.get_scene_cfg
    get_conditions=runner.build_batch1_conditions
    old_xmax=runner._exact_mesh_max_x
    runner._exact_mesh_max_x=xmax
    runner.build_batch1_conditions=conditions
    runner.PhaseContactAuditor=Trace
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
