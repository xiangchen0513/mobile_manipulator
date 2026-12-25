"""单环境运行核心。外部先创建 AppLauncher，再导入本模块；无 GUI/Socket 依赖。"""
from dataclasses import dataclass, replace
import json
import math
import numpy as np
import torch
import carb.settings
import omni.physx
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from scipy.spatial.transform import Rotation
from isaacsim.core.api.objects import GroundPlane
from isaaclab.assets import Articulation
import isaaclab.sim as sim_utils
from mobile_manipulator.project_paths import MERGED_FRAMES_PATH
from mobile_manipulator.config import BASE_COMMAND_LIMITS, ARM_CONTROL_CFG
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.config.launch_device import report_runtime_devices
from mobile_manipulator.config.gripper_cfg import get_gripper_cfg
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.assets import ARM_JOINT_NAMES
from mobile_manipulator.assets.mobile_manipulator_cfg import get_robot_cfg
from mobile_manipulator.control import PlanarBaseController, apply_configured_arm_initial_state
from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.control.gripper_target import GripperTarget
from mobile_manipulator.scene import configure_planar_support, audit_planar_support
from mobile_manipulator.scene.base_table_safety import BaseTableSafetyCfg, BaseTableSafetyGuard
from mobile_manipulator.scene.tabletop_scene import TabletopScene
from .commands import InProcessCommands
from .frames import RGBDFrame

DT = SIMULATION_CFG.physics_dt_s
WHEELS = ('front_left_link', 'front_right_link', 'back_left_link', 'back_right_link')


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def module_log(module, text):
    print(f'[{module}] {text}', flush=True)


@dataclass(frozen=True)
class RuntimeOptions:
    device: str
    gripper_type: str
    scene: str = 'empty'
    enable_camera: bool = False
    camera_cfg: object = None
    render: bool = True
    base_safety_mode: str = 'manual_safe'
    legacy_guard_enabled: bool = False
    report_target_contacts: bool = False
    settle_steps: int = 240
    strict_demo_asserts: bool = True
    initial_arm_q: tuple[float, ...] | list[float] | None = None


def _resolve_instance_arm_control_cfg(initial_arm_q):
    """校验可选实例级机械臂初态并返回实例私有 ArmControlCfg（绝不修改全局默认或裁剪越界角）。"""
    if initial_arm_q is None:
        return ARM_CONTROL_CFG
    if isinstance(initial_arm_q, (str, bytes, dict)):
        raise ValueError('initial_arm_q must be a 1-D sequence of 6 finite radian joint angles')
    raw_list = list(initial_arm_q)
    if len(raw_list) != 6 or any(isinstance(v, bool) for v in raw_list):
        raise ValueError(f'initial_arm_q must contain exactly 6 numeric joint angles in rad, got {initial_arm_q!r}')
    q_arr = np.asarray(raw_list, dtype=np.float64)
    if q_arr.shape != (6,) or not np.isfinite(q_arr).all():
        raise ValueError(f'initial_arm_q must have shape (6,) with all finite values in rad, got {initial_arm_q!r}')
    from mobile_manipulator.kinematics.chain import get_joint_limits_rad
    for mode_name, label in (('raw_hw_offline_diag_only', 'URDF hard'), ('comfort', 'comfort')):
        lims = get_joint_limits_rad(mode_name)
        viol = []
        for idx, jname in enumerate(ARM_CONTROL_CFG.joint_names):
            lo, hi = float(lims[idx, 0]), float(lims[idx, 1])
            qv = float(q_arr[idx])
            if qv < lo - 1e-6 or qv > hi + 1e-6:
                viol.append(f'{jname}={math.degrees(qv):.3f}deg not in [{math.degrees(lo):.2f},{math.degrees(hi):.2f}]deg')
        if viol:
            raise ValueError(f'initial_arm_q violates {label} limits (no clipping allowed): {"; ".join(viol)}')
    return replace(ARM_CONTROL_CFG, initial_joint_pos=tuple(float(v) for v in q_arr))


def _build_instance_robot_cfg(gripper_type, arm_cfg):
    """构造实例私有 ArticulationCfg 副本，仅在创建 Articulation 前替换 6 轴初值，不污染全局配置。"""
    robot_cfg = get_robot_cfg(gripper_type)
    if arm_cfg is not ARM_CONTROL_CFG:
        if hasattr(robot_cfg.init_state, 'copy'):
            robot_cfg.init_state = robot_cfg.init_state.copy()
        else:
            robot_cfg.init_state = replace(robot_cfg.init_state)
        robot_cfg.init_state.joint_pos = {
            **dict(robot_cfg.init_state.joint_pos),
            **arm_cfg.initial_joint_pos_dict,
        }
    return robot_cfg


class SimulationRuntime(InProcessCommands):
    def __init__(self, options, *, launch_request=None):
        self._arm_control_cfg = _resolve_instance_arm_control_cfg(options.initial_arm_q)
        self.initial_arm_q_source = (
            'default_arm_yaml' if options.initial_arm_q is None else 'runtime_options_initial_arm_q'
        )
        self.options = options
        self.dt = DT
        self._closed = False
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=options.device))
        self.device_report = report_runtime_devices(launch_request, self.sim) if launch_request else {}
        # Same verified local Lab 2.1.1 shutdown workaround as existing viewers/tests.
        if self.sim._app_control_on_stop_handle is not None:
            self.sim._app_control_on_stop_handle.unsubscribe()
            self.sim._app_control_on_stop_handle = None
        self.sim.set_camera_view([-2., -2., 1.6], [0., 0., .35])
        GroundPlane('/World/Ground', size=10., z_position=0.)
        light = sim_utils.DistantLightCfg(intensity=3000.)
        light.func('/World/Light', light)
        self.robot = Articulation(_build_instance_robot_cfg(options.gripper_type, self._arm_control_cfg))
        scene_cfg = get_scene_cfg(options.scene)
        from mobile_manipulator.scene.multi_object_scene import MultiObjectTableScene, MultiObjectTableSceneCfg
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfScene, UnifiedShelfSceneCfg
        if isinstance(scene_cfg, UnifiedShelfSceneCfg):
            self.scene = UnifiedShelfScene(self.sim.stage, scene_cfg)
        elif isinstance(scene_cfg, MultiObjectTableSceneCfg):
            self.scene = MultiObjectTableScene(self.sim.stage, scene_cfg)
        else:
            self.scene = TabletopScene(self.sim.stage, scene_cfg)
        self.wrist_camera = None
        if options.enable_camera:
            from mobile_manipulator.sensors.wrist_camera import WristCamera
            from mobile_manipulator.config.camera_cfg import WRIST_CAMERA_CFG
            self.wrist_camera = WristCamera(self.sim.stage, options.camera_cfg or WRIST_CAMERA_CFG)
            print('[CAMERA] wrist RGB + optical Z-depth enabled', flush=True)
        print(f'[SCENE] {options.scene}; robot spawn and planar support unchanged', flush=True)
        if options.report_target_contacts and self.scene.cfg is not None:
            PhysxSchema.PhysxContactReportAPI.Apply(
                self.sim.stage.GetPrimAtPath(self.scene.cfg.target_path)).CreateThresholdAttr(0.)
        if self.scene.cfg is not None:
            self.sim.set_camera_view([2., -2., 1.6], [.55, 0., .30])
        print('[INIT] robot spawned', flush=True)
        prims = list(Usd.PrimRange(self.sim.stage.GetPrimAtPath('/World/Robot'), Usd.TraverseInstanceProxies()))
        root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        frames = {f['frame']: f for f in json.loads(MERGED_FRAMES_PATH.read_text())['frames']}
        cache = UsdGeom.XformCache()
        root_matrix = np.asarray(cache.GetLocalToWorldTransform(root))
        self.wheels = {}
        for p in prims:
            if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI):
                position = (np.asarray(cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(root_matrix))[3,:3]
                names = [w for w in WHEELS if np.allclose(position, frames[w]['merged_transform']['translation'], atol=1e-5)]
                assert len(names) == 1
                self.wheels[names[0]] = str(p.GetPath())
        assert set(self.wheels) == set(WHEELS)
        # ALL ground collision enable/material overrides remain in the frozen formal helper.
        configure_planar_support(self.sim.stage, self.wheels)
        from mobile_manipulator.scene.wheel_visuals import MecanumWheelVisuals
        self.wheel_visuals = MecanumWheelVisuals(self.sim.stage, self.wheels)
        print('[INIT] planar support configured', flush=True)
        self.old_contact_setting = carb.settings.get_settings().get('/physics/disableContactProcessing')
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
        from mobile_manipulator.scene.contact_observation import enable_contact_reporting
        enable_contact_reporting(self.sim.stage)
        PhysxSchema.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        self.pairs = set()
        self.ground_identities = {}
        self.contact_sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact)
        self.sim.reset()
        self.robot.update(DT)
        print('[INIT] articulation initialized', flush=True)
        assert not self.robot.is_fixed_base
        self.ids, names = self.robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
        assert names == ARM_JOINT_NAMES
        view = self.robot.root_physx_view
        self.position_targets = view.get_dof_position_targets().clone()
        self.velocity_targets = view.get_dof_velocity_targets().clone()
        self.robot.set_joint_position_target(self.position_targets[:,self.ids],joint_ids=self.ids)
        self.robot.set_joint_velocity_target(self.velocity_targets[:,self.ids],joint_ids=self.ids)
        applied = apply_configured_arm_initial_state(self.robot, self._arm_control_cfg)
        self.ids = applied.joint_ids
        self.arm_home = applied.position
        self.position_targets[:, self.ids] = applied.position.to(
            device=self.position_targets.device, dtype=self.position_targets.dtype,
        )
        self.velocity_targets[:, self.ids] = applied.velocity.to(
            device=self.velocity_targets.device, dtype=self.velocity_targets.dtype,
        )
        self.arm_command = ArmTargetState(array(self.arm_home)[0].tolist())
        from mobile_manipulator.control.contact_safety import ContactSafety
        from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRoleResolver
        self.contact_policy = ContactPolicy(EntityRoleResolver.for_scene(self.scene.cfg), self.wheels.values())
        self.contact_safety = ContactSafety(policy=self.contact_policy)
        self.arm_command.safety = self.contact_safety
        self.gripper = GripperTarget(self.robot, get_gripper_cfg(options.gripper_type))
        self.gripper.reset()
        self.gripper.safety = self.contact_safety
        from mobile_manipulator.scene.gripper_visuals import ParallelGripperVisuals
        self.gripper_visuals = ParallelGripperVisuals(self.sim.stage, self.robot)
        self.gripper_visuals.update()
        self.scene.reset()
        if self.wrist_camera is not None:
            self.wrist_camera.reset()
        self.initial_arm_verification = applied.verification
        self.home = self.robot.data.joint_pos.clone()
        self.other_ids = [i for i in range(self.robot.num_joints) if i not in self.ids]
        self.arm_reset_verifications = []
        print('[INIT] configured arm state and hold applied', json.dumps(applied.verification), flush=True)
        self.controller = PlanarBaseController(self.robot, cfg=BASE_COMMAND_LIMITS)
        self.safety_guard = (BaseTableSafetyGuard(BaseTableSafetyCfg(
            table_front_edge_x=self.scene.cfg.table_front_edge_x)) if self.scene.cfg is not None else None)
        self.legacy_guard_enabled = options.legacy_guard_enabled
        self.legacy_base_staging = False
        self.collision_observer = None
        self.runtime_base_safety = None
        from mobile_manipulator.scene.contact_observation import ContactObservation
        self.collision_observer = ContactObservation(self.sim.stage,self.wheels.values(),robot=self.robot,
                                                    policy=self.contact_policy)
        if self.collision_observer.gpu_reports is not None:
            self.contact_sub = self.collision_observer.subscribe(self.on_contact)
        if self.scene.cfg is not None:
            from mobile_manipulator.scene.runtime_base_safety import RuntimeBaseSafety
            self.runtime_base_safety = RuntimeBaseSafety(self.sim.stage,self.collision_observer,
                                                        profile=options.base_safety_mode)
            print(f'[COLLISION] profile={options.base_safety_mode}; first contact allowed; retreat allowed',flush=True)
        self.last_base_command = [0.,0.,0.]
        self.collision_state = self.collision_observer.snapshot() if self.collision_observer is not None else {}
        self.last_safety = dict(triggered=False)
        self.last_safety_log = None
        self.body_local_bounds = self._collect_body_bounds()
        self.audit = audit_planar_support(self.sim.stage, self.wheels)
        self.settle_steps = int(options.settle_steps)
        self.reset_count = 0
        self.steps = 0
        self.max_arm_deg = 0.
        self.max_rp_deg = np.zeros(2)
        self.max_nonplanar = np.zeros(3)
        self.max_preserved_error = 0.
        self.reset_checks = []
        self.last_clamp_notice = None
        self.arm_joint_limits = array(view.get_dof_limits())[0,self.ids].tolist()
        self.arm_velocity_limits = array(view.get_dof_max_velocities())[0,self.ids].tolist()
        self._init_commands()
        self._camera_frame = None
        self._camera_accum_dt = 0.
        print('RUNTIME_CONTACT_CONFIG', json.dumps(self.audit), flush=True)

    def _collect_body_bounds(self):
        """Conservative authored USD body bounds used only by tabletop approach guard."""
        if self.safety_guard is None:
            return None
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        bounds = {}
        for prim in Usd.PrimRange(self.sim.stage.GetPrimAtPath('/World/Robot')):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                value = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                bounds[prim.GetName()] = (np.asarray(value.GetMin()), np.asarray(value.GetMax()))
        if set(bounds) != set(self.robot.body_names):
            raise RuntimeError('Cannot build complete robot geometry bounds for tabletop safety guard')
        return bounds


    def _robot_planar_envelope(self):
        """Return world +X robot envelope and planar radius from live rigid-body poses."""
        from itertools import product
        body_state = array(self.robot.data.body_state_w)[0]
        root_xy = array(self.robot.data.root_pos_w)[0,:2]
        front, radius = -float('inf'), 0.
        for index, name in enumerate(self.robot.body_names):
            lo, hi = self.body_local_bounds[name]
            corners = np.asarray(list(product(*zip(lo, hi))))
            state = body_state[index]
            rotation = Rotation.from_quat(state[[4,5,6,3]])
            world = rotation.apply(corners) + state[:3]
            front = max(front, float(world[:,0].max()))
            radius = max(radius, float(np.linalg.norm(world[:,:2]-root_xy, axis=1).max()))
        return front, radius


    def on_contact(self, headers, data):
        for h in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1)]
            for i,path in enumerate(paths):
                if not path.startswith('/World/Ground/'):
                    continue
                if h.num_contact_data:
                    actor = (h.actor0,h.actor1)[i]
                    self.ground_identities[path] = dict(collider=int((h.collider0,h.collider1)[i]),
                        actor=int(actor), actor_path=str(PhysicsSchemaTools.intToSdfPath(actor)), stage=int(h.stage_id))
                for wheel,collider in self.wheels.items():
                    if collider in paths:
                        if 'LOST' in str(h.type): self.pairs.discard((wheel,path))
                        elif h.num_contact_data: self.pairs.add((wheel,path))


    def reset(self, *, base_pose=None, target_pose=None, occluder_pose=None, active_target=None, object_poses=None):
        if self._closed:
            raise RuntimeError('runtime closed')
        # Official Lab run_articulation reset pattern; one-time state restore only.
        print('[RUNTIME] reset requested',flush=True)
        self._cancel_records('whole_scene_reset')
        self.base_command = [0., 0., 0.]
        self._cached_body_poses = None
        self._camera_frame = None
        self._camera_accum_dt = 0.
        self.contact_safety.reset()
        self.arm_command.reset(self._arm_control_cfg.initial_joint_pos)
        state = self.robot.data.default_root_state.clone()
        if base_pose is not None:
            # base_pose = (x, y, yaw_rad) in world frame; keep default z.
            bx, by, byaw = base_pose
            q_xyzw = Rotation.from_euler('z', float(byaw)).as_quat()
            state[:, 0] = float(bx)
            state[:, 1] = float(by)
            state[:, 3:7] = state.new_tensor([[q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]])
        state[:,7:] = 0.
        self.robot.write_root_pose_to_sim(state[:,:7])
        self.robot.write_root_velocity_to_sim(state[:,7:])
        self.robot.write_joint_state_to_sim(self.home[:,self.other_ids],
            torch.zeros_like(self.home[:,self.other_ids]), joint_ids=self.other_ids)
        self.robot.reset()
        self.robot.set_joint_position_target(self.position_targets[:,self.ids],joint_ids=self.ids)
        self.robot.set_joint_velocity_target(self.velocity_targets[:,self.ids],joint_ids=self.ids)
        applied = apply_configured_arm_initial_state(self.robot, self._arm_control_cfg)
        self.arm_home = applied.position
        self.gripper.reset()
        self.gripper_visuals.update()
        self.wheel_visuals.reset()
        from mobile_manipulator.scene.multi_object_scene import MultiObjectTableScene
        from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfScene
        if isinstance(self.scene, (MultiObjectTableScene, UnifiedShelfScene)):
            self.scene.reset(
                target_pose=target_pose,
                occluder_pose=occluder_pose,
                active_target=active_target,
                object_poses=object_poses,
            )
        else:
            self.scene.reset(target_pose=target_pose, occluder_pose=occluder_pose)
        if self.wrist_camera is not None:
            self.wrist_camera.reset()
        self.arm_reset_verifications.append(applied.verification)
        self.robot.update(DT)
        assert torch.equal(self.robot.data.root_vel_w, torch.zeros_like(self.robot.data.root_vel_w))
        self.pairs.clear()
        if self.collision_observer is not None:
            self.collision_observer.clear()
            if self.runtime_base_safety is not None:
                self.runtime_base_safety.clear()
        self.collision_state = self.collision_observer.snapshot() if self.collision_observer is not None else {}
        self.settle_steps = int(self.options.settle_steps)
        self.reset_count += 1
        print('DEMO_RESET: command/state cleared; settling under gravity', flush=True)
        print('[RUNTIME] reset complete; arm HOLD(home); gripper HOLD(open)',flush=True)


    def check_operation_safety(self, ticket=None):
        generation, epoch = ticket if ticket is not None else (None, None)
        self.contact_safety.check_operation(generation, epoch)


    def safety_ticket(self):
        return (self.contact_safety.generation, self.contact_safety.command_epoch)


    def update_contact_safety(self, obs_snap=None):
        if self.collision_observer is None:
            return
        snap_in = self.collision_observer.snapshot() if obs_snap is None else obs_snap
        first = self.contact_safety.observe(snap_in, self.steps * DT,
            self.actual_arm_q(),
            float(self.robot.data.joint_pos[0, self.gripper.joint_ids[0]]),
            array(self.robot.data.joint_vel)[0, self.ids].tolist())
        if first:
            self.arm_command.cancel(self.contact_safety.hold_q)
            self._cancel_records('COLLISION_FAILURE', kinds=('arm', 'gripper'), status='safety_stopped')
            # Discard requested gripper intent as well as its old actuator target.
            cfg = self.gripper.cfg
            self.gripper.opening = float(np.clip(
                (self.contact_safety.gripper_hold_q-cfg.closed_joint_position)
                / (cfg.open_joint_position-cfg.closed_joint_position), 0., 1.))
            hold = torch.tensor([self.contact_safety.hold_q], device=self.robot.device,
                                dtype=self.arm_home.dtype)
            self.robot.set_joint_position_target(hold, joint_ids=self.ids)
            self.robot.set_joint_velocity_target(torch.zeros_like(hold), joint_ids=self.ids)
            self.gripper.apply()
            self.robot.write_data_to_sim()
            self._on_contact_stop()
            module_log('COLLISION', 'SHARED CONTACT STOP '+str(self.contact_safety.last_collision_event))


    def collision_body_poses(self):
        from mobile_manipulator.scene.collision_geometry import pose_matrix
        poses = {name:pose_matrix(state[:3],state[3:7]) for name,state in
                 zip(self.robot.body_names,array(self.robot.data.body_state_w)[0])}
        poses.update(self.scene.collision_body_poses())
        return poses


    def snapshot(self):
        pose = array(self.robot.data.root_state_w)[0]
        rpy = Rotation.from_quat(pose[[4,5,6,3]]).as_euler('xyz')
        return dict(position=pose[:3].tolist(), rpy=rpy.tolist(), velocity=pose[7:].tolist(),
                    wheels=[any(w == name for w,_ in self.pairs) for name in WHEELS])


    def step(self, *, render=None):
        if self._closed:
            raise RuntimeError('runtime closed')
        do_render = (self.options.render or self.options.enable_camera) if render is None else bool(render)
        was_moving = self.arm_command.state == 'MOVING'
        current_arm_command = torch.tensor(self.contact_safety.arm_target(self.arm_command.advance()),device=self.robot.device,
                                          dtype=self.arm_home.dtype)[None,:]
        if was_moving and self.arm_command.state == 'HOLD':
            module_log('ARM','command complete; holding target')
            self._on_arm_complete()
        before = self.robot.data.root_vel_w.clone()
        command = self._base_input()
        self.last_requested_base_command = list(command)
        requested, _ = self.controller.compute(command)
        safe_command = array(requested)[0]
        if self.safety_guard is not None and (self.legacy_guard_enabled or self.legacy_base_staging):
            root = array(self.robot.data.root_state_w)[0]
            front, radius = self._robot_planar_envelope()
            safe_command, self.last_safety = self.safety_guard.apply(
                safe_command, float(Rotation.from_quat(root[[4,5,6,3]]).as_euler('xyz')[2]), front, radius)
            self.last_safety['requested_body_command'] = np.asarray(command, dtype=float).tolist()
            self.last_safety['applied_body_command'] = np.asarray(safe_command, dtype=float).tolist()
            if self.last_safety['triggered']:
                if self.last_safety_log is None:
                    module_log('BASE',f'SAFETY GUARD reason={self.last_safety["reason"]} '
                        f'front_x={front:.3f} requested={np.asarray(command).round(3).tolist()} '
                        f'applied={np.asarray(safe_command).round(3).tolist()}')
                self.last_safety_log = 'active'
            else:
                self.last_safety_log = None
        else:
            self.last_safety = dict(triggered=False)
        if self.runtime_base_safety is not None:
            root = array(self.robot.data.root_state_w)[0]
            pre_poses = getattr(self, '_cached_body_poses', None)
            if pre_poses is None:
                pre_poses = self.collision_body_poses()
            safe_command, self.last_runtime_safety = self.runtime_base_safety.apply(
                safe_command,
                float(Rotation.from_quat(root[[4, 5, 6, 3]]).as_euler('xyz')[2]),
                pre_poses,
                array(self.robot.data.root_com_pos_w)[0, :2],
            )
        final, written = self.controller.apply(safe_command)
        final_command = array(final)[0]
        self.last_base_command = final_command.tolist()
        if not np.allclose(command, final_command):
            notice = tuple(command)
            if notice != self.last_clamp_notice:
                module_log('BASE',f'COMMAND CLAMP: requested body={command}, final body={final_command.tolist()}')
            self.last_clamp_notice = notice
        else:
            self.last_clamp_notice = None
        error = float(torch.abs(written[:,2:5]-before[:,2:5]).max())
        self.max_preserved_error = max(self.max_preserved_error, error)
        assert error == 0.
        self.max_nonplanar = np.maximum(self.max_nonplanar, np.abs(array(before)[0,2:5]))
        self.robot.set_joint_position_target(current_arm_command, joint_ids=self.ids)
        self.gripper.apply()
        self.robot.write_data_to_sim()
        if self.steps == 0:
            print('[RUN] arm target written; first physics step reached', flush=True)
        self.sim.step(render=do_render)
        # 窗口关闭可在 render 中停止 timeline 并释放 PhysX view。
        if not self.sim.is_playing() or not self.robot.is_initialized:
            return None
        self.robot.update(DT)
        self.steps += 1
        if do_render:
            self.gripper_visuals.update()
            self.wheel_visuals.update(self.robot, DT)
        self.scene.update(DT)
        if self.wrist_camera is not None:
            self._camera_accum_dt += DT
            if do_render:
                self.wrist_camera.update(self._camera_accum_dt)
                self._camera_accum_dt = 0.
                self._capture_camera_frame()
        post_poses = None
        if self.collision_observer is not None or self.runtime_base_safety is not None:
            post_poses = self.collision_body_poses()
            self._cached_body_poses = post_poses
        if self.collision_observer is not None:
            self.collision_observer.update(DT, post_poses)
        snap = self.snapshot()
        obs_snap = self.collision_observer.snapshot() if self.collision_observer is not None else None
        if self.runtime_base_safety is not None:
            first = self.runtime_base_safety.observe(
                post_poses,
                self.last_base_command,
                dict(position=snap['position'], rpy=snap['rpy']),
            )
            self.collision_state = obs_snap
            if first:
                self.controller.apply([0., 0., 0.])  # 报告发生后、下一 physics step 前立即停。
                self.last_runtime_safety['immediate_stop_after_contact'] = True
        self.update_contact_safety(obs_snap=obs_snap)
        self._update_command_results()
        finite = bool(np.isfinite(array(self.robot.data.root_state_w)).all()
                      and np.isfinite(array(self.robot.data.joint_pos)).all())
        self.max_rp_deg = np.maximum(self.max_rp_deg, np.abs(np.rad2deg(snap['rpy'][:2])))
        arm_deg = float(torch.abs(self.robot.data.joint_pos[:,self.ids]-current_arm_command).max())*180/np.pi
        self.max_arm_deg = max(self.max_arm_deg, arm_deg)
        anomaly = None
        if not finite:
            anomaly = 'non_finite_state'
        elif max(self.max_rp_deg) >= 10 or arm_deg >= 5:
            anomaly = f'attitude_or_arm_abnormal(rp_deg={self.max_rp_deg.tolist()},arm_deg={arm_deg:.2f})'
        elif snap['position'][2] >= .15:
            anomaly = f'unexpected_root_lift(z={snap["position"][2]:.4f})'
        snap['anomaly'] = anomaly
        if self.options.strict_demo_asserts:
            assert finite
            assert max(self.max_rp_deg) < 10 and arm_deg < 5, 'Demo attitude/arm hold abnormal'
            assert snap['position'][2] < .15, 'Unexpected root lift'
        if self.settle_steps:
            self.settle_steps -= 1
            if self.settle_steps == 0:
                if self.options.strict_demo_asserts:
                    assert all(snap['wheels']), 'Normal support missing after settling'
                    assert set(self.ground_identities) == {'/World/Ground/collisionPlane'}
                self._on_ready()
                self.reset_checks.append(dict(reset_count=self.reset_count, **snap, arm_deviation_deg=arm_deg))
                print('DEMO_READY: physical ground=1; effective friction=0; all four wheels supported', flush=True)
        return snap

    @property
    def ready(self):
        return not self._closed and self.settle_steps == 0

    def _base_input(self):
        return list(self.base_command) if self.ready else [0., 0., 0.]

    def actual_arm_q(self):
        return array(self.robot.data.joint_pos)[0, self.ids].tolist()

    def snap_arm_q(self, q, *, settle_steps=4):
        """快速训练档专用：直接将机械臂关节写入已验证的无碰观察位姿并保持（不跳过后续真相机渲染）。"""
        q_list = [float(v) for v in q]
        q_tensor = torch.tensor([q_list], device=self.robot.device, dtype=self.arm_home.dtype)
        zeros = torch.zeros_like(q_tensor)
        self.arm_command.reset(q_list)
        self.robot.write_joint_state_to_sim(q_tensor, zeros, joint_ids=self.ids)
        self.robot.set_joint_position_target(q_tensor, joint_ids=self.ids)
        self.robot.set_joint_velocity_target(zeros, joint_ids=self.ids)
        self.robot.write_data_to_sim()
        self.robot.update(DT)
        self._cached_body_poses = None
        self._camera_frame = None
        for _ in range(int(settle_steps)):
            if self.step(render=False) is None:
                return False
        return True

    def actual_gripper_opening(self):
        q = float(self.robot.data.joint_pos[0, self.gripper.joint_ids[0]])
        cfg = self.gripper.cfg
        # 不 clamp 实际反馈；允许显示接触造成的限位外微小偏差。
        return (q-cfg.closed_joint_position)/(cfg.open_joint_position-cfg.closed_joint_position)

    def _hold_gripper_applied_target(self):
        cfg = self.gripper.cfg
        self.gripper.opening = float(np.clip(
            (self.gripper._applied_target-cfg.closed_joint_position)
            /(cfg.open_joint_position-cfg.closed_joint_position), 0., 1.))

    def robot_state(self):
        """实际反馈与目标分开；base 速度同时给出 world 与 body 表达。"""
        state = array(self.robot.data.root_state_w)[0]
        rotation = Rotation.from_quat(state[[4,5,6,3]])
        return dict(timestamp_sim_s=self.steps*DT, reset_generation=self.contact_safety.generation,
            valid=bool(self.robot.is_initialized and not self._closed), ready=self.ready,
            arm_joint_names=list(ARM_JOINT_NAMES), arm_q=self.actual_arm_q(),
            arm_qd=array(self.robot.data.joint_vel)[0,self.ids].tolist(),
            arm_target=list(self.arm_command.target), arm_command_state=self.arm_command.state,
            base_position_world_m=state[:3].tolist(), base_quaternion_wxyz=state[3:7].tolist(),
            base_velocity_world=state[7:].tolist(),
            base_velocity_body=np.concatenate((rotation.inv().apply(state[7:10]),
                                                rotation.inv().apply(state[10:13]))).tolist(),
            gripper_target=self.gripper.opening, gripper_actual=self.actual_gripper_opening(),
            joint_names=list(self.robot.joint_names),
            # 双侧机构偏差不能由一个归一化开度掩盖；保留所有实际关节反馈供诊断。
            joint_position=array(self.robot.data.joint_pos)[0].tolist(),
            contact_safety=self.contact_safety.snapshot(), base_safety=dict(self.last_runtime_safety)
            if hasattr(self, 'last_runtime_safety') else {})

    def control_limits(self):
        from dataclasses import asdict
        return dict(arm_joint_names=list(ARM_JOINT_NAMES),
                    arm_joint_limits=[list(v) for v in self.arm_joint_limits],
                    arm_velocity_limits=list(self.arm_velocity_limits),
                    base=asdict(BASE_COMMAND_LIMITS), gripper_range=[0., 1.])

    def _capture_camera_frame(self):
        camera = self.wrist_camera
        key = (self.contact_safety.generation, camera.epoch, camera.last_frame)
        if camera.sample_time_s is None or (self._camera_frame is not None and self._camera_frame.key == key):
            return
        data = camera.sensor.data
        rgb = array(data.output['rgb'])[0, :, :, :3]
        depth = array(data.output[camera.cfg.depth_type])[0, :, :, 0].astype(np.float32)
        # CameraData.quat_w_ros 是 optical(+x right,+y down,+z forward) -> world，wxyz。
        q = array(data.quat_w_ros)[0]
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        transform[:3,3] = array(data.pos_w)[0]
        inst_mask = None
        inst_labels = None
        if 'instance_id_segmentation_fast' in data.output:
            raw_seg = array(data.output['instance_id_segmentation_fast'])[0]
            if raw_seg.ndim == 3 and raw_seg.shape[-1] == 1:
                raw_seg = raw_seg[:, :, 0]
            inst_mask = raw_seg.astype(np.int32)
            raw_info = data.info[0].get('instance_id_segmentation_fast', {}) if getattr(data, 'info', None) else {}
            id_map = raw_info.get('idToLabels', {}) if isinstance(raw_info, dict) else {}
            inst_labels = {}
            for k, v in id_map.items():
                try:
                    inst_labels[int(k)] = str(v)
                except (TypeError, ValueError):
                    pass
        self._camera_frame = RGBDFrame(
            rgb, depth, np.isfinite(depth) & (depth > 0), array(data.intrinsic_matrices)[0],
            transform, self.steps*DT, camera.last_frame, self.contact_safety.generation,
            camera.epoch, np.asarray(self.actual_arm_q()),
            instance_id_mask=inst_mask, instance_id_to_labels=inst_labels)

    def read_rgbd(self, *, after_key=None):
        """最新完整采样副本；Reset 后/未采样/与 after_key 相同则返回 None。不隐式步进。"""
        from copy import deepcopy
        if self._closed or self._camera_frame is None or self._camera_frame.key == after_key:
            return None
        return deepcopy(self._camera_frame)

    def capture_rgbd(self, *, max_render_steps=8):
        """按需渲染：在 render=False 运动后，仅用极少数渲染步拿到当前位姿下的新鲜 RGB-D 帧。"""
        if self.wrist_camera is None:
            raise RuntimeError('wrist camera is not enabled')
        old_key = self._camera_frame.key if self._camera_frame is not None else None
        # 先渲染 1 步确保 Hydra 同步最新刚体/相机变换，再等到新帧 key 产出。
        for i in range(max_render_steps):
            if self.step(render=True) is None:
                return None
            if i >= 1:
                frame = self.read_rgbd(after_key=old_key)
                if frame is not None:
                    return frame
        return self.read_rgbd(after_key=old_key)

    # GUI 仅覆盖交互通知，核心中不持有任何窗口、键盘或通信服务。
    def _on_contact_stop(self):
        pass

    def _on_arm_complete(self):
        pass

    def _on_ready(self):
        pass

    def _on_commands_cancelled(self, reason):
        pass

    def close(self):
        if self._closed:
            return
        self.cancel_commands('runtime_close')
        if self.sim.is_playing() and self.robot.is_initialized:
            self.controller.apply([0.,0.,0.])
        self.contact_sub = None
        if self.collision_observer is not None:
            self.collision_observer.close()
        if self.old_contact_setting is not None:
            carb.settings.get_settings().set_bool('/physics/disableContactProcessing', self.old_contact_setting)
        self._camera_frame = None
        self._closed = True
        self.sim.clear_all_callbacks()
        sim_utils.SimulationContext.clear_instance()
