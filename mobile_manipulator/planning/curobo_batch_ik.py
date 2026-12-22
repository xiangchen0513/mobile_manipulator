"""Independent pose IK for the local xArm6 model. No planner state or attachment is shared.
Only empty grippers and cuboid worlds are supported. Results still require independent checks.
"""
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
from .curobo_xarm6_model import (assert_project_local_curobo,build_curobo_robot_config_dict,
                                compute_parallel_finger_spheres_in_link6,get_joint_limits_rad)

@dataclass
class Query:
    uid: str
    base: tuple
    position: np.ndarray  # world flange
    rotation: np.ndarray
    gap: float
    boxes: list           # world cuboids p, R, size
    seeds: np.ndarray | None = None

    @classmethod
    def grasp(cls,uid,base,g,flip,pre,boxes,seeds=None):
        R=g.rotation_matrix(flip)
        p=np.asarray(g.grasp_center_w)-R[:,2]*(g.tcp_offset_z_m+(g.pregrasp_backoff_m if pre else 0))
        if not np.allclose(p,g.eef_position_w()-R[:,2]*(g.pregrasp_backoff_m if pre else 0),atol=1e-7):
            raise ValueError('inconsistent TCP')
        return cls(uid,base,p,R,g.resolved_pregrasp_opening_m(),boxes,seeds)

    def local(self):
        x,y,yaw=self.base
        A=Rotation.from_euler('z',-yaw).as_matrix()
        def pose(p,R):
            return (*map(float,A@(np.array(p)-[x,y,0])),*map(float,np.roll(Rotation.from_matrix(A@R).as_quat(),1)))
        return pose(self.position,self.rotation),tuple((pose(s['p'],s['R']),tuple(s['size'])) for s in self.boxes)

class BatchIK:
    """One CUDA solver per fixed capacity. Serial use only. Per-row explicit LM seeds."""
    def __init__(self,capacity,asset_dir,multi_env=False,num_seeds=32,seed=42,diagnostic='full',per_slot=False):
        assert_project_local_curobo()
        import torch
        from curobo.inverse_kinematics import InverseKinematics,InverseKinematicsCfg
        from curobo.scene import Scene,Cuboid
        if diagnostic not in ['raw','kin','self','full']:
            raise ValueError(diagnostic)
        self.torch=torch
        self.capacity=capacity
        self.multi=multi_env
        self.per_slot=per_slot and multi_env
        self.n=num_seeds
        self.mode=diagnostic
        mode='raw_hw_offline_diag_only' if diagnostic=='raw' else 'comfort'
        self.limits=get_joint_limits_rad(mode)
        self.default=np.random.default_rng(seed).uniform(*self.limits.T,size=(num_seeds,6)).astype('f')
        robot,_,_=build_curobo_robot_config_dict(limit_mode=mode,tool_frames=['xarm_link6'],
                    urdf_dir=asset_dir,collision_sphere_buffer=.002)
        self.dummy=Scene(cuboid=[Cuboid(name='far',dims=[.02]*3,pose=[0.,0.,-5.,1.,0.,0.,0.])])
        cfg=InverseKinematicsCfg.create(robot=robot,scene_model=self.dummy,
            collision_cache={'cuboid':48},max_batch_size=capacity,multi_env=multi_env,
            num_seeds=num_seeds,seed_solver_num_seeds=num_seeds,random_seed=seed,
            self_collision_check=diagnostic in ['self','full'],position_tolerance=.003,
            orientation_tolerance=np.deg2rad(1.5),optimizer_collision_activation_distance=.008)
        # Avoid a batch-level success count allowing easy seeds to suppress optimization of other rows.
        cfg.exit_early=False
        if multi_env:
            cfg.scene_collision_cfg.num_envs=capacity
        self.ik=InverseKinematics(cfg)
        self.cache={}
        self.gap=None
        self.stats=[]
        self._trace_lm()

    def _trace_lm(self):
        # The pinned library discards the LM permutation. Recompute the same stable ranking
        # and verify that it exactly reproduces the LM output before attributing seed indices.
        from curobo._src.util.tensor_util import stable_topk
        fn=self.ik.seed_ik_solver._select_top_solutions
        def trace(q,success,pos,rot,start,b,n,k):
            if start is not None or k!=n:
                raise RuntimeError('unexpected seed ranking')
            result=fn(q,success,pos,rot,start,b,n,k)
            cost=pos+rot
            cost[~success]+=1e10
            self.order=stable_topk(cost,k=k,largest=False)[1].reshape(b,n)
            self.match=(q.gather(1,self.order[...,None].expand(-1,-1,6))==result[1]).all()
            return result
        self.ik.seed_ik_solver._select_top_solutions=trace

    def _world(self,slot,items):
        from curobo.scene import Scene,Cuboid
        if self.mode!='full':
            items=()
        if len(items)>48:
            raise ValueError('collision cache overflow')
        if self.cache.get(slot)==items:
            return
        world=Scene(cuboid=[Cuboid(name=f'b{i}',dims=list(map(float,d)),pose=list(p)) for i,(p,d) in enumerate(items)]) if items else self.dummy
        self.ik.scene_collision_checker.load_collision_model(world,env_idx=slot)
        self.cache[slot]=items

    def solve(self,requests,*,verify_only=False):
        """Return all lanes per input in input order. Each values row is
        [q1..q6, success, feasible, pos_error_m, rot_error_rad, input_seed_index].
        verify_only scores explicit q seeds without moving them. This checks endpoints only.
        """
        if verify_only and any(r.seeds is None for r in requests):
            raise ValueError('explicit q required for verification')
        from curobo.types import GoalToolPose
        t=self.torch
        t.cuda.synchronize()
        start=perf_counter()
        batches=defaultdict(list)
        for i,r in enumerate(requests):
            pose,items=r.local()
            if not .002<=r.gap<=.088000001:
                raise ValueError('gap')
            key=(None if self.per_slot else r.gap,None if self.multi or self.mode!='full' else items)
            batches[key].append((i,r,pose,items))
        grouped=perf_counter()
        sol=[None]*len(requests)
        times=[]
        for (gap,_),group in batches.items():
            for j in range(0,len(group),self.capacity):
                sub=group[j:j+self.capacity]
                b=len(sub)
                t0=perf_counter()
                if self.per_slot:
                    model=self.ik.kinematics.config.kinematics_config
                    for slot,(_,r,_,_) in enumerate(sub):
                        for lr,s in zip(('left','right'),compute_parallel_finger_spheres_in_link6(r.gap)):
                            model.update_link_spheres('xarm_'+lr+'_finger',t.as_tensor(s,device='cuda'),config_idx=slot)
                elif gap!=self.gap:
                    k=self.ik.kinematics.config.kinematics_config
                    for lr,s in zip(('left','right'),compute_parallel_finger_spheres_in_link6(gap)):
                        k.update_link_spheres('xarm_'+lr+'_finger',t.as_tensor(s,device='cuda',dtype=t.float32))
                    self.gap=gap
                for slot in range(self.capacity if self.multi else 1):
                    self._world(slot,sub[slot if slot<b else 0][3])
                t.cuda.synchronize()
                t1=perf_counter()
                p=t.as_tensor(np.array([x[2] for x in sub]),device='cuda',dtype=t.float32)
                goal=GoalToolPose(tool_frames=['xarm_link6'],position=p[:,:3].contiguous().view(b,1,1,1,3),
                                  quaternion=p[:,3:].contiguous().view(b,1,1,1,4))
                seeds=np.array([r.seeds if r.seeds is not None else self.default for _,r,_,_ in sub],dtype='f')
                if seeds.shape!=(b,self.n,6) or not np.isfinite(seeds).all():
                    raise ValueError('invalid seeds')
                seed=t.as_tensor(seeds,device='cuda')
                t.cuda.synchronize()
                t2=perf_counter()
                result=self.ik.solve_pose(goal,seed_config=seed,return_seeds=self.n,run_optimizer=not verify_only)
                t.cuda.synchronize()
                t3=perf_counter()
                ids=result.debug_info['seed_idx'].reshape(-1,self.n)[:b]
                if not (ids//self.n==t.arange(b,device='cuda')[:,None]).all().item():
                    raise RuntimeError('seed row mismatch')
                if verify_only:
                    source=ids%self.n
                    if not t.equal(result.solution,seed.gather(1,source[...,None].expand(-1,-1,6))):
                        raise RuntimeError('verification modified input q')
                else:
                    if not self.match.item():
                        raise RuntimeError('unexpected LM ranking')
                    source=self.order[:b].gather(1,ids%self.n)
                vals=t.cat((result.solution,result.success[...,None],result.feasible[...,None],
                            result.position_error[...,None],result.rotation_error[...,None],source[...,None]),dim=2).cpu().numpy()
                for k,(ix,r,_,_) in enumerate(sub):
                    sol[ix]=dict(uid=r.uid,batch=len(times),slot=k,env=k if self.multi else 0,values=vals[k])
                times.append(dict(n=b,world_ms=(t1-t0)*1e3,solve_ms=(t3-t2)*1e3))
        self.stats.append(dict(group_ms=(grouped-start)*1e3,wall_ms=(perf_counter()-start)*1e3,
                               groups=len(batches),chunks=times))
        return sol
    def close(self):
        self.ik.destroy()
