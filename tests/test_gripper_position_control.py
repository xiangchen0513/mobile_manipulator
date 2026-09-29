"""Beta3 fixed free-space regression for G1 functional surrogate. No object grasp."""
from pathlib import Path
import sys,json,argparse,traceback,hashlib
R=next(p for p in Path(__file__).resolve().parents if (p/'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0,str(R))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=R/'generated/beta3_finalization/beta3')
args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cpu',multi_gpu=False).app
import numpy as np
import torch
import carb.settings,omni.physx
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools
from scipy.spatial.transform import Rotation
from isaaclab.assets import Articulation
import isaaclab.sim as sim_utils
from isaacsim.core.api.objects import GroundPlane
from mobile_manipulator.assets import MOBILE_MANIPULATOR_CFG
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG as CFG
from mobile_manipulator.control import apply_configured_arm_initial_state,PlanarBaseController
from mobile_manipulator.control.gripper_target import GripperTarget
from mobile_manipulator.scene import configure_planar_support
from tests.support.beta3_metrics import characterize,REPEATABILITY_RAD
DT=1/120
names=[CFG.driver_joint_name,*CFG.follower_joint_names]
result=dict(pass_test=False,status='RUNNING',geometry_model='xArm G1 functional surrogate for G2',
 mimic_parameters=dict(frequency=CFG.mimic_natural_frequency,damping=CFG.mimic_damping_ratio),
 common_action=dict(g_min=0,g_max=1,closed=0,open=1),stages={},metrics={},full_log_review_pending=True)
sim=None;sub=None;contacts=set()
def ar(x):return x.detach().cpu().numpy().copy()
def save():
 (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 (R/'generated/beta3_acceptance.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
try:
 sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT,device='cpu'))
 if sim._app_control_on_stop_handle is not None:
  sim._app_control_on_stop_handle.unsubscribe();sim._app_control_on_stop_handle=None
 GroundPlane('/World/Ground',size=10.,z_position=0.)
 robot=Articulation(MOBILE_MANIPULATOR_CFG.copy())
 prims=list(Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Robot'),Usd.TraverseInstanceProxies()))
 root=next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
 wheels={str(i):str(p.GetPath()) for i,p in enumerate(prims) if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI)}
 configure_planar_support(sim.stage,wheels)
 carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
 PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
 def contact(headers,data):
  for h in headers:
   if h.num_contact_data:contacts.add(tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in [h.collider0,h.collider1])))
 sub=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact)
 sim.reset();robot.update(DT);view=robot.root_physx_view
 ids,ordered=robot.find_joints(names,preserve_order=True);assert ordered==names
 limits=ar(view.get_dof_limits())[0,ids]
 body_ids=[robot.body_names.index(n) for n in ['xarm_link6','xarm_left_finger','xarm_right_finger']]
 gripper=GripperTarget(robot);base=PlanarBaseController(robot)
 metadata={}
 for n in names:
  p=next(p for p in prims if p.GetName()==n and p.IsA(UsdPhysics.Joint))
  metadata[n]=dict(schemas=list(p.GetAppliedSchemas()),attributes={a.GetName():str(a.Get()) for a in p.GetAttributes() if a.HasAuthoredValueOpinion()})
  if n!=CFG.driver_joint_name:
   for key,value in [('naturalFrequency',CFG.mimic_natural_frequency),('dampingRatio',CFG.mimic_damping_ratio),('gearing',-1),('offset',0)]:
    assert p.GetAttribute('physxMimicJoint:rotX:'+key).Get()==value
   assert p.GetRelationship('physxMimicJoint:rotX:referenceJoint').GetTargets()[0].name==CFG.driver_joint_name
   assert not any(x.startswith('PhysicsDriveAPI:') for x in p.GetAppliedSchemas())
 runtime=dict(joint_names=robot.joint_names,body_count=len(robot.body_names),joint_count=robot.num_joints,
   masses=ar(view.get_masses())[0].tolist(),total_mass=float(ar(view.get_masses()).sum()),
   limits=limits.tolist(),mimic_readback=metadata,
   driver_stiffness=float(view.get_dof_stiffnesses()[0,ids[0]]),driver_damping=float(view.get_dof_dampings()[0,ids[0]]),
   driver_max_force=float(view.get_dof_max_forces()[0,ids[0]]),driver_velocity_limit=float(view.get_dof_max_velocities()[0,ids[0]]),
   asset_sha256=hashlib.sha256((R/'assets/mobile_manipulator_v02_collisionfix.usd').read_bytes()).hexdigest())
 (out/'runtime_metadata.json').write_text(json.dumps(runtime,indent=2)+'\n')
 measured=json.loads((R/'generated/beta3_finalization/opening_measurement.json').read_text())
 pads=[measured['pads'][n]['centroid_local_m'] for n in ['xarm_left_finger','xarm_right_finger']]
 reset_verifications=[]
 def reset():
  state=robot.data.default_root_state.clone();state[:,7:]=0
  robot.write_root_pose_to_sim(state[:,:7]);robot.write_root_velocity_to_sim(state[:,7:])
  robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),torch.zeros_like(robot.data.default_joint_vel))
  robot.reset()
  applied=apply_configured_arm_initial_state(robot,ARM_CONTROL_CFG)
  gripper.reset();reset_verifications.append(applied.verification)
  return applied
 applied=reset();first={}
 stages=[('initial_reset',1,False,False),('open',1,False,False),('mid',.5,False,False),('close',0,False,False),('reopen',1,False,False)]
 for cycle in range(1,4):
  stages += [(f'repeat{cycle}_{label}',g,False,False) for label,g in [('open',1),('mid',.5),('close',0)]]
 stages += [('hold',0,False,False),('reset',1,False,False),('arm_coexistence',.5,True,False),('base_coexistence',0,False,True)]
 for label,g,arm_move,base_move in stages:
  if label=='reset':applied=reset()
  arm_q=applied.position.clone()
  if arm_move:arm_q[:,0]+=np.deg2rad(5);arm_q[:,3]+=np.deg2rad(2)
  gripper.set_target(g);qs=[];vs=[];poses=[];roots=[];commands=[];ownership=True
  for step in range(720):
   # Both command writers explicitly own disjoint subsets.
   old=robot.data.joint_pos_target[:,gripper.joint_ids].clone()
   robot.set_joint_position_target(arm_q,joint_ids=applied.joint_ids)
   ownership &= bool(torch.equal(old,robot.data.joint_pos_target[:,gripper.joint_ids]))
   old_arm=robot.data.joint_pos_target[:,applied.joint_ids].clone()
   gripper.apply();ownership &= bool(torch.equal(old_arm,robot.data.joint_pos_target[:,applied.joint_ids]))
   base.apply([.1 if base_move and step<240 else 0.,0.,0.])
   robot.write_data_to_sim();sim.step(render=False);robot.update(DT)
   qs.append(ar(robot.data.joint_pos)[0,ids]);vs.append(ar(robot.data.joint_vel)[0,ids]);poses.append(ar(robot.data.body_state_w)[0,body_ids,:7]);roots.append(ar(robot.data.root_state_w)[0]);commands.append(ar(robot.data.joint_pos_target)[0])
   if not all(np.isfinite(x).all() for x in [qs[-1],vs[-1],roots[-1]]):raise RuntimeError('NON_FINITE')
  q=np.array(qs);rp=np.abs(Rotation.from_quat(np.array(roots)[:,[4,5,6,3]]).as_euler('xyz',degrees=True)[:,:2]).max()
  m=characterize(q,gripper.joint_target,np.array(poses),limits,DT,pads)
  arm_ground=[p for p in contacts if any('Ground' in x for x in p) and not any(x in wheels.values() for x in p)]
  m['gates'].update(target_ownership=ownership,base_stability=bool(rp<10 and np.max(np.array(roots)[:,2])<.15),no_arm_ground_contact=not arm_ground)
  if label in ('open','mid','close'):first[g]=np.array(m['final_mean_q'])
  if label.startswith('repeat'):
   m['repeatability_error_rad']=float(np.abs(np.array(m['final_mean_q'])-first[g]).max());m['gates']['repeatability']=m['repeatability_error_rad']<=REPEATABILITY_RAD
  m['pass_test']=all(m['gates'].values());m['opening_command']=g;m['max_root_rp_deg']=float(rp)
  result['metrics'][label]=m;result['stages'][label]='PASS' if m['pass_test'] else 'FAIL'
  np.savez_compressed(out/(label+'.npz'),time=np.arange(1,721)*DT,q=q,raw_physx_joint_vel=vs,position_fd=np.diff(q,axis=0)/DT,body_poses=poses,root_state=roots,command=commands)
  print('BETA3_STAGE',label,result['stages'][label],json.dumps(m),flush=True)
  save()
  if not m['pass_test']:raise RuntimeError('Beta3 stage failed: '+label)
 result.update(pass_test=True,status='PASS_PENDING_LOG_REVIEW',runtime_metadata=runtime,
   reset_verifications=reset_verifications,contacts=list(contacts),limitations=['G1 functional surrogate','free-space only; self-collision disabled','no real G2/contact accuracy claim'])
except BaseException:
 result.update(pass_test=False,status='FAIL',reason=traceback.format_exc());traceback.print_exc();raise
finally:
 save();sub=None
 if sim:sim.clear_all_callbacks();sim_utils.SimulationContext.clear_instance()
 app.close(wait_for_replicator=False)
