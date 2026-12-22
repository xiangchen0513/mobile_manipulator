"""6B. Full planner paths. No offline meshes or physics traces are accessed."""
from pathlib import Path
import sys,time,json
from functools import partial
from dataclasses import asdict
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from freeze import read,scene,GraspPose6D,boxes
from online import dump,GraspPlanner6D
from mobile_manipulator.planning import curobo_grasp_planner as cp
from mobile_manipulator.planning.curobo_xarm6_model import get_joint_limits_rad

def selfcheck(out):
    data={}
    for a in read(out/'set.json')['main']:
        c,kw=scene(a['scene'])
        g=GraspPose6D(**a['g'])
        p=GraspPlanner6D(table_height_m=c.floor_z_m)
        t=time.perf_counter()
        plan=p.plan(a['start'],g,a['base'],**kw,early_exit=True,allowed_flips=tuple(a['allowed']))
        data[a['tag']]=dict(ms=(time.perf_counter()-t)*1e3,plan=asdict(plan))
        print(a['tag'],plan.valid,plan.reason)
    dump(out/'self.json',data)

class Planner(cp.CuRoboGraspPlanner):
    """Optional known q_pre. Only the free segment is converted to c-space planning."""
    desired=None
    def plan_pose_free(self,q_start,eef_pos_w,eef_R_w,base_pose,**kw):
        if self.desired is None:
            return super().plan_pose_free(q_start,eef_pos_w,eef_R_w,base_pose,**kw)
        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
        self.planner.update_tool_pose_criteria({'xarm_link6':ToolPoseCriteria()})
        p,R=fk.tcp_world_pose(base_pose,self.desired,0.)
        if np.linalg.norm(p-eef_pos_w)>.005 or Rotation.from_matrix(R.T@eef_R_w).magnitude()>np.deg2rad(2.5):
            raise ValueError('known q_pre outside pose tolerance')
        if np.any(self.desired<self.limits_rad[:,0]) or np.any(self.desired>self.limits_rad[:,1]):
            raise ValueError('outside comfort')
        t=time.perf_counter()
        res=self.planner.plan_cspace(self._make_joint_state(self.desired),self._make_joint_state(q_start),**kw)
        ok=res is not None and bool(res.success.any())
        return ok,cp._extract_interpolated_np(res) if ok else None,(time.perf_counter()-t)*1000

fk=GraspPlanner6D(table_height_m=.5).ik

def trial(p,r,start,flips,known=None):
    c,kw=scene(r['scene'])
    g=GraspPose6D(**r['g'])
    p.desired=np.asarray(known) if known is not None else None
    p.load_scene_from_validator(kw['validator'],r['base'],{},online_target_spec=kw['target_object_spec'],
                                online_target_world_pose=kw['target_world_pose'],force=True)
    records=[]
    for flip in flips:
        timings=[]
        def timed(fn):
            def call(*args,**kwargs):
                p._torch.cuda.synchronize()
                t=time.perf_counter()
                res=fn(*args,**kwargs)
                p._torch.cuda.synchronize()
                timings.append((fn.__name__,(time.perf_counter()-t)*1000))
                return res
            return call
        t=time.perf_counter()
        with patch.object(p.planner,'plan_pose',timed(p.planner.plan_pose)),patch.object(p.planner,'plan_cspace',timed(p.planner.plan_cspace)):
            plan=p.plan_grasp(np.array(start),g,r['base'],**kw,allowed_flips=(flip,),reload_scene=False)
        dur=(time.perf_counter()-t)*1000
        segs=plan.segments
        rec=dict(uid=r['uid'],tag=r['tag'],flip=flip,start=start,timing=timings,ms=dur,
                 desired=known,result=asdict(plan))
        for name,qref in [('free_to_pregrasp','q_pregrasp'),('approach_linear','q_grasp')]:
            if name not in segs:
                continue
            q=segs[name][-1]
            pos,R=fk.tcp_world_pose(r['base'],q,g.tcp_offset_z_m)
            err=pos-np.asarray(g.grasp_center_w)
            if name=='free_to_pregrasp':
                err+=np.asarray(g.approach_dir_w)*g.pregrasp_backoff_m
            ref=(r.get('ref_plan') or {}).get(qref)
            rec[name]=dict(tcp_mm=1000*np.linalg.norm(err),deg=np.rad2deg(Rotation.from_matrix(g.rotation_matrix(flip).T@R).magnitude()),
                ref_dq_max=float(max(abs(q-ref))) if ref and r.get('ref_flip')==flip else None)
        if known is not None:
            rec['q_pre_preserved']=bool('free_to_pregrasp' in rec and rec['free_to_pregrasp']['ref_dq_max']<.01)
        records.append(rec)
        print(r['tag'],r['uid'].split('__')[-1],flip,plan.failure_stage,round(dur),flush=True)
        if plan.valid:
            break
    return records

def cu(out,part):
    def guard(event,args):
        if event=='open' and any(k in str(args[0]) for k in ['offline_gt','_geom.npz','trace.json','sections.json','verdicts.csv']):
            raise PermissionError(args[0])
    sys.addaudithook(guard)
    t=time.perf_counter()
    with patch.object(cp,'build_curobo_robot_config_dict',partial(cp.build_curobo_robot_config_dict,urdf_dir=out)):
        p=Planner(limit_mode='comfort',collision_sphere_buffer=.002)
    print('init',time.perf_counter()-t)
    dst=out/part
    dst.mkdir(exist_ok=True)
    def run(key,r,start,flips,known=None):
        f=dst/(key+'.json')
        if f.exists():
            return read(f)
        now=time.perf_counter()
        rows=trial(p,r,start,flips,known)
        record=dict(wall_ms=(time.perf_counter()-now)*1000,rows=rows)
        dump(f,record)
        return record
    try:
        if part=='online':
            for tag,rows in read(out/'online.json').items():
                for i,r in enumerate(rows):
                    info=run(tag+'_'+str(i+1),r,r['start'],r['allowed'])
                    if info['rows'][-1]['result']['valid']:
                        break
        else:
            for r in read(out/'set.json')['main']:
                tag=r['tag']
                if part=='pose':
                    run(tag,r,r['start'],r['allowed'])
                elif part=='front' and tag in ('C02_2v','C06_1v','C08_2v'):
                    run(tag,r,r['front'],r['allowed'])
                elif part=='joint' and tag in ('C02_2v','C06_1v','C08_2v','F1_34'):
                    run(tag,r,r['start'],[r['ref_flip']],r['ref_plan']['q_pregrasp'])
    finally:
        p.destroy()

if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='self':
        selfcheck(out)
    else:
        cu(out,sys.argv[2])
