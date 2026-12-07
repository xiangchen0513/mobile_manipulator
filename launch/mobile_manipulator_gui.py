"""Mobile Manipulator Simulation Infrastructure v1.0 GUI / manual teleoperation."""
# Standalone execution: locate this component, independent of cwd/directory depth.
import sys
from pathlib import Path

if __package__ in (None, ""):
    MOBILE_MANIPULATOR_ROOT = next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "mobile_manipulator/project_paths.py").is_file()
    )
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT, KINEMATICS_URDF, MERGED_FRAMES_PATH

import argparse
import asyncio
import json
import math
import os
import time
import traceback

from mobile_manipulator.config import BASE_COMMAND_LIMITS, ARM_CONTROL_CFG
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG, validate_device
from mobile_manipulator.config.launch_device import prepare_launch, report_runtime_devices
from mobile_manipulator.config.camera_demo_cfg import OBSERVATION_POSE_NAMES
from mobile_manipulator.config.camera_cfg import CAMERA_PROFILE_NAMES, SIM_DEFAULT, get_wrist_camera_config
from mobile_manipulator.scene.scene_cfg import SCENE_NAMES, get_scene_cfg
from mobile_manipulator.config.gripper_cfg import get_gripper_cfg, resolve_gripper_type
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--render-gpu', type=int, default=None,
                    help='Independent RTX/Vulkan GPU index; conflicts with Kit activeGpu are rejected')
parser.add_argument('--scene', choices=SCENE_NAMES, default='empty', help='World preset; default preserves empty world')
parser.add_argument('--base-safety-mode',choices=('manual_safe','task','legacy'),default='manual_safe',
                    help='manual_safe: near slowdown; task: contact filtering only; legacy: old front-x guard')
parser.add_argument('--runtime-collision-check',choices=('contacts','mission01','mission02','occlusion'),default=None,
                    help='C3.6 developer diagnostic; run and exit')
parser.add_argument('--training-scene-check',choices=('profiles','workspace'),default=None,
                    help='C3.7 infrastructure diagnostic; run and exit without training')
parser.add_argument('--reuse-manual-contact-evidence',type=Path,default=None,
                    help='Developer retry only: reuse a completed C3.7 manual contact report')
parser.add_argument('--scene-check', action='store_true', help='Run C0 scene/control diagnostic and exit (tabletop40 only)')
parser.add_argument('--collision-workspace-check', action='store_true', help='Run C3.5 developer diagnostic and exit')
parser.add_argument('--collision-workspace-mode', choices=('audit','mission01','mission02','occlusion','contact'),default='audit')
parser.add_argument('--base-safety-check', action='store_true', help='Run three guarded tabletop40 approach/retreat/reset cycles')
parser.add_argument('--arm-safety-mission', action='store_true', help='Run a safe arm pose and joint-limit rejection demo')
parser.add_argument('--ground-truth-grasp-mission', action='store_true', help='Run the C2 tutorial grasp and leave the result visible')
parser.add_argument('--ground-truth-grasp-rgbd-mission', action='store_true', help='Shared C2 grasp with wrist RGB-D evidence')
parser.add_argument('--ground-truth-grasp-check', action='store_true', help='Run three automatic C2 grasp trials and exit')
parser.add_argument('--camera-check', action='store_true', help='Run C1 wrist RGB-D diagnostic; requires --enable_cameras')
parser.add_argument('--camera-visual-mission', action='store_true', help='Run tutorial capture of wrist RGB-D; requires --enable_cameras')
parser.add_argument('--occlusion-mission', action='store_true', help='Observe deterministic occlusion40 without executing a grasp')
parser.add_argument('--occlusion-check', action='store_true', help='Validate occlusion40 geometry, RGB-D and reset; exit')
parser.add_argument('--camera-profile', choices=CAMERA_PROFILE_NAMES, default=SIM_DEFAULT,
                    help='Wrist Camera profile; default sim_default')
parser.add_argument('--camera-preview', action='store_true', help='Open an additional live wrist-camera viewport')
parser.add_argument('--observation-pose', choices=OBSERVATION_POSE_NAMES, default=None,
                    help='Camera mission pose; defaults by camera profile')
parser.add_argument('--arm-speed-deg', type=float, default=None,
                    help='C1 diagnostic command speed override; default from ARM_CONTROL_CFG')
for name, value in [('linear-speed-min', .02), ('yaw-speed-min', .05)]:
    parser.add_argument('--'+name, type=float, default=value)
parser.add_argument('--status-hz', type=float, default=2.)
parser.add_argument('--arm-cartesian-speed', type=float,
                    default=ARM_CONTROL_CFG.arm_cartesian_teleop_speed_m_s,
                    help='Numpad Cartesian translation speed in m/s; default from arm_control_cfg')
parser.add_argument('--arm-cartesian-angular-speed-deg-s', type=float,
                    default=math.degrees(ARM_CONTROL_CFG.arm_cartesian_teleop_angular_speed_rad_s),
                    help='Numpad base-frame angular jog speed in deg/s (converted to rad/s)')
parser.add_argument('--arm-orientation-check', action='store_true',
                    help='C3.9 developer GUI orientation/gripper checks, then retain for manual input')
parser.add_argument('--arm-orientation-recovery-check', type=Path, default=None,
                    help='C3.9 developer followup using a prior orientation diagnostic directory')
parser.add_argument('--debug-input', action='store_true', help='Print raw Kit input and resolved demo actions')
parser.add_argument('--arm-cartesian-check', action='store_true', help='C3.8 automated control diagnostic, then retain GUI for physical input')
parser.add_argument('--arm-cartesian-contact-check', action='store_true', help='C3.8 safe contact-test setup; retain GUI for manual Numpad contact')
parser.add_argument('--arm-cartesian-stability-check', action='store_true', help='C3.8 hold/jog stability trace in free space')
parser.add_argument('--smoke', action='store_true', help='GUI event-injection smoke, writes separate report and exits')
parser.add_argument('--config-device-check', type=Path, default=None,
                    help='C3.10 developer smoke evidence directory; run and exit')
parser.add_argument('--safety-1-check', type=Path, default=None,
                    help='Safety-1 bounded regression evidence directory; run and exit')
parser.add_argument('--safety-1-suite', choices=('contacts', 'commands', 'mission01', 'mission02', 'mission03'),
                    default='contacts')
parser.add_argument('--safety-2a-check', type=Path, default=None,
                    help='Safety-2A bounded role-policy diagnostic evidence directory; run and exit')
parser.add_argument('--safety-2a-suite', choices=('roles', 'grasp'), default='roles')
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device=SIMULATION_CFG.device, rendering_mode=SIMULATION_CFG.rendering_mode, headless=False)
args = parser.parse_args()
GRIPPER_TYPE = resolve_gripper_type()  # 从统一配置读取一次，资产和控制使用相同选择。
try:
    validate_device(args.device)
except ValueError as exc:
    parser.error(str(exc))
_selected_camera_cfg = get_wrist_camera_config(args.camera_profile)
CAMERA_PREVIEW_ENABLED = args.camera_preview or _selected_camera_cfg.enable_camera_preview
CAMERA_CFG = get_wrist_camera_config(args.camera_profile, enable_camera_preview=CAMERA_PREVIEW_ENABLED)
ENABLE_WRIST_CAMERA = args.enable_cameras or CAMERA_PREVIEW_ENABLED  # AppLauncher consumes enable_cameras.
args.enable_cameras = ENABLE_WRIST_CAMERA  # preview 必须同时启用 AppLauncher 的 camera rendering。
if args.camera_profile != SIM_DEFAULT and not ENABLE_WRIST_CAMERA:
    parser.error('--camera-profile requires --enable_cameras or --camera-preview')
if args.arm_speed_deg is not None and (not args.camera_check or not math.isfinite(args.arm_speed_deg) or args.arm_speed_deg <= 0):
    parser.error('--arm-speed-deg requires --camera-check and a finite positive value')
if args.camera_check and (not args.enable_cameras or args.scene_check or args.smoke):
    parser.error('--camera-check requires --enable_cameras and excludes --scene-check/--smoke')
if args.camera_visual_mission and (
        not args.enable_cameras or args.scene != 'tabletop40' or args.smoke or args.scene_check
        or args.camera_check or args.base_safety_check or args.arm_safety_mission
        or args.ground_truth_grasp_mission or args.ground_truth_grasp_check):
    parser.error('--camera-visual-mission requires --scene tabletop40 --enable_cameras and runs by itself')
if args.ground_truth_grasp_rgbd_mission:
    if (args.scene != 'tabletop40' or not args.enable_cameras
            or any((args.camera_check, args.camera_visual_mission, args.scene_check, args.base_safety_check,
                    args.arm_safety_mission, args.ground_truth_grasp_mission, args.ground_truth_grasp_check,
                    args.occlusion_mission, args.occlusion_check, args.smoke))):
        parser.error('RGB-D grasp requires tabletop40 and --enable_cameras; runs by itself')
if args.occlusion_mission or args.occlusion_check:
    if (args.scene not in ('occlusion40','occlusion40_wide') or not args.enable_cameras or args.camera_profile != 'real_intrinsics'
            or args.observation_pose not in (None, 'real-intrinsics')
            or sum(bool(getattr(args, name)) for name in (
                'occlusion_mission', 'occlusion_check', 'camera_check', 'camera_visual_mission',
                'scene_check', 'base_safety_check', 'arm_safety_mission',
                'ground_truth_grasp_mission', 'ground_truth_grasp_check', 'smoke')) != 1):
        parser.error('occlusion mission/check requires occlusion40/occlusion40_wide, real_intrinsics and cameras; runs by itself')
if args.observation_pose is not None and not (args.camera_visual_mission or args.occlusion_mission or args.occlusion_check or args.ground_truth_grasp_rgbd_mission):
    parser.error('--observation-pose requires --camera-visual-mission')
if args.scene_check and (args.scene != 'tabletop40' or args.smoke):
    parser.error('--scene-check requires --scene tabletop40 and cannot combine with --smoke')
if args.base_safety_check and (args.scene != 'tabletop40' or args.smoke or args.scene_check or args.camera_check):
    parser.error('--base-safety-check requires --scene tabletop40 and excludes other checks')
if args.arm_safety_mission and (args.smoke or args.scene_check or args.camera_check or args.base_safety_check):
    parser.error('--arm-safety-mission excludes other checks')
if (args.ground_truth_grasp_mission or args.ground_truth_grasp_check) and (
        args.scene != 'tabletop40' or args.smoke or args.scene_check or args.camera_check
        or args.base_safety_check or args.arm_safety_mission or
        args.ground_truth_grasp_mission and args.ground_truth_grasp_check):
    parser.error('ground-truth grasp requires tabletop40 and runs by itself')
if (args.arm_cartesian_check or args.arm_cartesian_contact_check or args.arm_cartesian_stability_check or args.arm_orientation_check or args.arm_orientation_recovery_check) and (args.scene != 'occlusion40_wide' or not CAMERA_PREVIEW_ENABLED
        or args.camera_profile != 'real_intrinsics'):
    parser.error('--arm-cartesian-check requires occlusion40_wide and real_intrinsics camera preview')
if args.safety_2a_check and (args.safety_1_check or args.enable_cameras or
        args.scene != ('occlusion40' if args.safety_2a_suite == 'roles' else 'tabletop40')):
    parser.error('Safety-2A requires no cameras and occlusion40 (roles) or tabletop40 (grasp)')
if args.headless and not (args.safety_1_check or args.safety_2a_check):
    parser.error('This demo requires GUI (no --headless)')
if args.reuse_manual_contact_evidence is not None and (
        args.training_scene_check != 'profiles' or not args.reuse_manual_contact_evidence.is_file()):
    parser.error('--reuse-manual-contact-evidence requires profiles check and an existing report')
if args.training_scene_check:
    expected_scene = 'tabletop40' if args.training_scene_check == 'profiles' else 'tabletop40_wide'
    if args.scene != expected_scene or args.base_safety_mode != 'manual_safe' or any((
            args.runtime_collision_check,args.collision_workspace_check,args.smoke,args.scene_check,
            args.camera_check,args.camera_visual_mission,args.base_safety_check,args.arm_safety_mission,
            args.ground_truth_grasp_mission,args.ground_truth_grasp_check,args.ground_truth_grasp_rgbd_mission,
            args.occlusion_mission,args.occlusion_check)):
        parser.error('C3.7 check requires its matching scene, manual_safe entry and runs by itself')
if args.runtime_collision_check:
    expected_scene='occlusion40' if args.runtime_collision_check=='occlusion' else 'tabletop40'
    if args.scene!=expected_scene or args.base_safety_mode=='legacy' or any((args.smoke,args.scene_check,
            args.camera_check,args.camera_visual_mission,args.base_safety_check,args.arm_safety_mission,
            args.ground_truth_grasp_mission,args.ground_truth_grasp_check,args.ground_truth_grasp_rgbd_mission,
            args.occlusion_mission,args.occlusion_check,args.collision_workspace_check)):
        parser.error('runtime collision diagnostic requires its matching scene, manual_safe/task mode and runs by itself')
if args.collision_workspace_check:
    expected_scene = 'occlusion40' if args.collision_workspace_mode == 'occlusion' else 'tabletop40'
    if args.scene != expected_scene or any((args.smoke,args.scene_check,args.camera_check,args.camera_visual_mission,
            args.base_safety_check,args.arm_safety_mission,args.ground_truth_grasp_mission,
            args.ground_truth_grasp_check,args.ground_truth_grasp_rgbd_mission,args.occlusion_mission,args.occlusion_check)):
        parser.error('collision workspace diagnostic requires its matching scene and runs by itself')
if not 2 <= args.status_hz <= 5:
    parser.error('--status-hz must be between 2 and 5')
if not math.isfinite(args.arm_cartesian_speed) or args.arm_cartesian_speed <= 0:
    parser.error('--arm-cartesian-speed must be finite and positive (m/s)')
if not math.isfinite(args.arm_cartesian_angular_speed_deg_s) or args.arm_cartesian_angular_speed_deg_s <= 0:
    parser.error('--arm-cartesian-angular-speed-deg-s must be finite and positive')
args.arm_cartesian_angular_speed_rad_s = math.radians(args.arm_cartesian_angular_speed_deg_s)
if not (0 < args.linear_speed_min <= .2 <= BASE_COMMAND_LIMITS.linear_speed_setting_max < float('inf')
        and 0 < args.yaw_speed_min <= .4 <= BASE_COMMAND_LIMITS.yaw_speed_setting_max < float('inf')):
    parser.error('Finite positive demo speed bounds must contain initial .2/.4 speeds')
if os.environ.get("HEADLESS", "0") != "0" or os.environ.get("LIVESTREAM", "0") != "0" or args.livestream > 0:
    parser.error("GUI demo requires HEADLESS=0 and LIVESTREAM=0")
try:
    launch_request = prepare_launch(args)
except ValueError as exc:
    parser.error(str(exc))
launcher = AppLauncher(args, width=640, height=480,
                       window_width=960, window_height=720, multi_gpu=False)
app = launcher.app

import carb.settings
import numpy as np
import omni.physx
import torch
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from scipy.spatial.transform import Rotation
from isaacsim.core.api.objects import GroundPlane
from isaaclab.assets import Articulation
import isaaclab.sim as sim_utils
from mobile_manipulator.assets import ARM_JOINT_NAMES
from mobile_manipulator.assets.mobile_manipulator_cfg import get_robot_cfg
from mobile_manipulator.control import PlanarBaseController, apply_configured_arm_initial_state
from mobile_manipulator.scene import configure_planar_support, audit_planar_support
from mobile_manipulator.scene.base_table_safety import BaseTableSafetyCfg, BaseTableSafetyGuard
from mobile_manipulator.scene.tabletop_scene import TabletopScene
from mobile_manipulator.teleop.keyboard import DemoKeyboard, HELP
from mobile_manipulator.teleop.arm_cartesian import ArmCartesianTeleop, ARM_HELP
from mobile_manipulator.control.arm_target import ArmTargetState, DEFAULT_ARM_TARGET_SPEED_RAD_S
from mobile_manipulator.control.gripper_target import GripperTarget
from mobile_manipulator.teleop.runtime_command_server import RuntimeCommandServer, ADDRESS
from mobile_manipulator.teleop.module_log import module_log

DT = SIMULATION_CFG.physics_dt_s
WHEELS = ('front_left_link', 'front_right_link', 'back_left_link', 'back_right_link')


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


class Demo:
    def __init__(self):
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
        self.device_report = report_runtime_devices(launch_request, self.sim)
        # Same verified local Lab 2.1.1 shutdown workaround as existing viewers/tests.
        if self.sim._app_control_on_stop_handle is not None:
            self.sim._app_control_on_stop_handle.unsubscribe()
            self.sim._app_control_on_stop_handle = None
        self.sim.set_camera_view([-2., -2., 1.6], [0., 0., .35])
        GroundPlane('/World/Ground', size=10., z_position=0.)
        light = sim_utils.DistantLightCfg(intensity=3000.)
        light.func('/World/Light', light)
        self.robot = Articulation(get_robot_cfg(GRIPPER_TYPE))
        self.scene = TabletopScene(self.sim.stage, get_scene_cfg(args.scene))
        self.wrist_camera = None
        if ENABLE_WRIST_CAMERA:
            from mobile_manipulator.sensors.wrist_camera import WristCamera
            self.wrist_camera = WristCamera(self.sim.stage, CAMERA_CFG)
            print('[CAMERA] wrist RGB + optical Z-depth enabled', flush=True)
        print(f'[SCENE] {args.scene}; robot spawn and planar support unchanged', flush=True)
        if args.scene_check or args.ground_truth_grasp_mission or args.ground_truth_grasp_check or args.ground_truth_grasp_rgbd_mission:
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
        applied = apply_configured_arm_initial_state(self.robot, ARM_CONTROL_CFG)
        self.ids = applied.joint_ids
        self.arm_home = applied.position
        self.arm_command = ArmTargetState(array(self.arm_home)[0].tolist())
        from mobile_manipulator.control.contact_safety import ContactSafety
        from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRoleResolver
        self.contact_policy = ContactPolicy(EntityRoleResolver.for_scene(self.scene.cfg), self.wheels.values())
        self.contact_safety = ContactSafety(policy=self.contact_policy)
        self.arm_command.safety = self.contact_safety
        self.keyboard_gripper_target = None
        self.runtime_arm_command = None
        self.runtime_gripper_command = None
        self.arm_teleop = ArmCartesianTeleop(self.robot, self.ids, self.arm_command,
            KINEMATICS_URDF,
            speed_m_s=args.arm_cartesian_speed,
            angular_speed_rad_s=args.arm_cartesian_angular_speed_rad_s,
            on_gripper_target=self.queue_keyboard_gripper_target,
            safety=self.contact_safety, on_recover=self.request_arm_recovery)
        self.gripper = GripperTarget(self.robot, get_gripper_cfg(GRIPPER_TYPE))
        self.gripper.reset()
        self.gripper.safety = self.contact_safety
        from mobile_manipulator.scene.gripper_visuals import ParallelGripperVisuals
        self.gripper_visuals = ParallelGripperVisuals(self.sim.stage, self.robot)
        self.gripper_visuals.update()
        self.scene.reset()
        self.camera_preview_dock_task = None
        if self.wrist_camera is not None:
            self.wrist_camera.reset()
            if self.wrist_camera.cfg.enable_camera_preview:
                from omni.kit.viewport.window import ViewportWindow
                self.camera_preview_window = ViewportWindow(
                    'Wrist Camera Preview',
                    width=self.wrist_camera.cfg.width,
                    height=self.wrist_camera.cfg.height,
                )
                self.camera_preview_window.viewport_api.camera_path = self.wrist_camera.cfg.prim_path
                self.camera_preview_dock_task = asyncio.ensure_future(self._dock_camera_preview())
                print(f'[CAMERA] extra viewport follows {self.wrist_camera.cfg.prim_path}', flush=True)
            else:
                self.camera_preview_window = None
        else:
            self.camera_preview_window = None
        self.initial_arm_verification = applied.verification
        self.home = self.robot.data.joint_pos.clone()
        self.other_ids = [i for i in range(self.robot.num_joints) if i not in self.ids]
        self.arm_reset_verifications = []
        print('[INIT] configured arm state and hold applied', json.dumps(applied.verification), flush=True)
        self.controller = PlanarBaseController(self.robot, cfg=BASE_COMMAND_LIMITS)
        self.safety_guard = (BaseTableSafetyGuard(BaseTableSafetyCfg(
            table_front_edge_x=self.scene.cfg.table_front_edge_x)) if self.scene.cfg is not None else None)
        self.legacy_guard_enabled = args.base_safety_mode=='legacy' or args.base_safety_check or args.scene_check or args.collision_workspace_check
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
                                                        profile=args.base_safety_mode)
            print(f'[COLLISION] profile={args.base_safety_mode}; first contact allowed; retreat allowed',flush=True)
        self.external_base_command = None
        self.external_base_until = 0.
        self.last_base_command = [0.,0.,0.]
        self.collision_state = self.collision_observer.snapshot() if self.collision_observer is not None else {}
        self.last_safety = dict(triggered=False)
        self.last_safety_log = None
        self.body_local_bounds = self._collect_body_bounds()
        self.audit = audit_planar_support(self.sim.stage, self.wheels)
        self.keyboard = DemoKeyboard(args.linear_speed_min, args.yaw_speed_min, limits=BASE_COMMAND_LIMITS,
                                     debug_input=args.debug_input,on_clear=self.clear_external_base_command,
                                     arm_teleop=self.arm_teleop, headless=args.headless)
        print('[INIT] keyboard subscribed', flush=True)
        self.settle_steps = 240
        self.reset_count = 0
        self.steps = 0
        self.max_arm_deg = 0.
        self.max_rp_deg = np.zeros(2)
        self.max_nonplanar = np.zeros(3)
        self.max_preserved_error = 0.
        self.reset_checks = []
        self.last_status = time.monotonic()
        self.last_clamp_notice = None
        print(HELP, flush=True)
        print(ARM_HELP, flush=True)
        print(f'[ARM] Cartesian teleop speed: {self.arm_teleop.speed:g} m/s', flush=True)
        print(f'[ARM] Angular teleop speed: {self.arm_teleop.angular_speed:g} rad/s '
              f'({math.degrees(self.arm_teleop.angular_speed):g} deg/s)', flush=True)
        limits = self.controller.cfg
        print(f'Nominal base command limits:\nvx : ±{limits.vx_max:.2f} m/s\n'
              f'vy : ±{limits.vy_max:.2f} m/s\nwz : ±{limits.wz_max:.2f} rad/s\n'
              f'Maximum teleop setting: linear={limits.linear_speed_setting_max:.2f} m/s '
              f'yaw={limits.yaw_speed_setting_max:.2f} rad/s', flush=True)
        print('DEMO_CONTACT_CONFIG', json.dumps(self.audit), flush=True)
        # Only plain immutable limits cross into the transport; no robot/view handles.
        self.runtime_server = RuntimeCommandServer(
            array(view.get_dof_limits())[0,self.ids].tolist(),
            array(view.get_dof_max_velocities())[0,self.ids].tolist(),
            ARM_CONTROL_CFG.initial_joint_pos)
        self.runtime_server.publish_safety(self.contact_safety.snapshot())
        print(f'[RUNTIME] listening on {ADDRESS[0]}:{ADDRESS[1]} (localhost debug only)',flush=True)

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

    def reset(self):
        # Official Lab run_articulation reset pattern; one-time state restore only.
        print('[RUNTIME] reset requested',flush=True)
        self.runtime_server.clear()
        for c in (self.runtime_arm_command, self.runtime_gripper_command):
            if c is not None:
                self.runtime_server.record_result(c, 'cancelled', 'whole_scene_reset')
        self.runtime_arm_command = self.runtime_gripper_command = None
        self.contact_safety.reset()
        self.runtime_server.publish_safety(self.contact_safety.snapshot())
        self.arm_command.reset(ARM_CONTROL_CFG.initial_joint_pos)
        self.keyboard.clear()
        self.keyboard.enabled = False
        self.keyboard.reset_requested = False
        state = self.robot.data.default_root_state.clone()
        state[:,7:] = 0.
        self.robot.write_root_pose_to_sim(state[:,:7])
        self.robot.write_root_velocity_to_sim(state[:,7:])
        self.robot.write_joint_state_to_sim(self.home[:,self.other_ids],
            torch.zeros_like(self.home[:,self.other_ids]), joint_ids=self.other_ids)
        self.robot.reset()
        self.robot.set_joint_position_target(self.position_targets[:,self.ids],joint_ids=self.ids)
        self.robot.set_joint_velocity_target(self.velocity_targets[:,self.ids],joint_ids=self.ids)
        applied = apply_configured_arm_initial_state(self.robot, ARM_CONTROL_CFG)
        self.arm_home = applied.position
        self.gripper.reset()
        self.gripper_visuals.update()
        self.wheel_visuals.reset()
        self.scene.reset()
        if self.wrist_camera is not None:
            self.wrist_camera.reset()
        self.arm_teleop.recover_requested = False
        self.arm_teleop.recover_down = False
        self.arm_teleop.mode_switch_requests = 0
        self.arm_teleop.action_keys_down.clear()
        self.keyboard_gripper_target = None
        self.arm_teleop.sync(clear_error=True)
        self.arm_reset_verifications.append(applied.verification)
        self.robot.update(DT)
        assert torch.equal(self.robot.data.root_vel_w, torch.zeros_like(self.robot.data.root_vel_w))
        self.pairs.clear()
        if self.collision_observer is not None:
            self.collision_observer.clear()
            if self.runtime_base_safety is not None:
                self.runtime_base_safety.clear()
        self.collision_state = self.collision_observer.snapshot() if self.collision_observer is not None else {}
        self.settle_steps = 240
        self.reset_count += 1
        print('DEMO_RESET: command/state cleared; settling under gravity', flush=True)
        print('[RUNTIME] reset complete; arm HOLD(home); gripper HOLD(open)',flush=True)

    def queue_keyboard_gripper_target(self, value):
        from mobile_manipulator.control.contact_safety import SafetyStopError
        try:
            self.contact_safety.require('keyboard_gripper', kind='gripper', requested=value)
        except SafetyStopError as exc:
            module_log('SAFETY', 'gripper rejected: '+str(exc))
            return
        self.keyboard_gripper_target = value  # PRESS-edge only; latest keyboard target wins.

    def request_arm_recovery(self):
        normal_before = self.contact_safety.state == 'NORMAL'
        cleared = self.contact_safety.request_recovery(self.steps * DT)
        if normal_before:
            # Normal operator stop holds the last accepted q; repeated Num5 is idempotent.
            self.contact_safety.cancel_operation('operator_hold')
            self.arm_command.cancel(self.arm_command.command)
            if self.runtime_arm_command is not None:
                self.runtime_server.record_result(self.runtime_arm_command, 'cancelled', 'operator_hold')
                self.runtime_arm_command = None
        self.runtime_server.publish_safety(self.contact_safety.snapshot())
        module_log('SAFETY', 'Num5 '+('NORMAL' if cleared else 'RECOVERY_PENDING'))

    def check_operation_safety(self, ticket=None):
        generation, epoch = ticket if ticket is not None else (None, None)
        self.contact_safety.check_operation(generation, epoch)

    def safety_ticket(self):
        return (self.contact_safety.generation, self.contact_safety.command_epoch)

    def update_contact_safety(self):
        if self.collision_observer is None:
            return
        first = self.contact_safety.observe(self.collision_observer.snapshot(), self.steps * DT,
            self.arm_teleop.actual_q().tolist(),
            float(self.robot.data.joint_pos[0, self.gripper.joint_ids[0]]),
            array(self.robot.data.joint_vel)[0, self.ids].tolist())
        if first:
            self.arm_command.cancel(self.contact_safety.hold_q)
            self.arm_teleop.sync()
            self.arm_teleop.latch = 'collision'
            self.keyboard_gripper_target = None
            for c in (self.runtime_arm_command, self.runtime_gripper_command):
                if c is not None:
                    self.runtime_server.record_result(c, 'cancelled', 'COLLISION_FAILURE')
            self.runtime_arm_command = self.runtime_gripper_command = None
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
            module_log('COLLISION', 'SHARED CONTACT STOP '+str(self.contact_safety.last_collision_event))
        self.runtime_server.publish_safety(self.contact_safety.snapshot())

    def process_runtime_commands(self):
        # Called ONLY by the GUI simulation thread. Reset discards the entire batch.
        batch = self.runtime_server.drain()
        if self.keyboard.reset_requested or any(c['type']=='reset' for c in batch):
            self.reset()
            return
        from mobile_manipulator.control.contact_safety import SafetyStopError
        valid = []
        for c in batch:
            if c['type'] in ('arm_target', 'arm_home', 'gripper_target'):
                try:
                    if (c['safety_generation'], c['safety_epoch']) != self.safety_ticket():
                        raise SafetyStopError('stale safety generation/epoch')
                    self.contact_safety.require('runtime_'+c['type'], requested=c)
                except SafetyStopError as exc:
                    self.runtime_server.record_result(c, 'rejected', str(exc))
                    module_log('SAFETY', 'runtime rejected: '+str(exc))
                    continue
            valid.append(c)
        batch = valid
        arm_batch = [c for c in batch if c['type'] in ('arm_target','arm_home')]
        gripper_batch = [c for c in batch if c['type']=='gripper_target']
        for commands in (arm_batch, gripper_batch):
            for c in commands[:-1]:
                self.runtime_server.record_result(c, 'superseded')
        if arm_batch:
            command = arm_batch[-1]  # Latest wins independently for each subsystem.
            if self.runtime_arm_command is not None:
                self.runtime_server.record_result(self.runtime_arm_command, 'superseded')
            self.runtime_arm_command = command
            home = command['type']=='arm_home'
            target = ARM_CONTROL_CFG.initial_joint_pos if home else command['q']
            speed = DEFAULT_ARM_TARGET_SPEED_RAD_S if home else command['max_speed_rad_s']
            self.arm_teleop.sync(clear_error=True)
            self.arm_command.move(target,DT,speed, source='runtime_'+command['type'])
            self.runtime_server.record_result(command, 'executing')
            label = 'home command accepted' if home else 'accepted'
            module_log('ARM',f'{label}; mode=linear target_deg={np.rad2deg(target).tolist()}')
        if gripper_batch or self.keyboard_gripper_target is not None:
            keyboard_target = self.keyboard_gripper_target
            self.keyboard_gripper_target = None
            try:
                self.gripper.set_target(keyboard_target if keyboard_target is not None else gripper_batch[-1]['value'],
                                        source='keyboard_gripper' if keyboard_target is not None else 'runtime_gripper')
            except SafetyStopError as exc:
                module_log('SAFETY', 'gripper rejected: '+str(exc))
                if gripper_batch:
                    self.runtime_server.record_result(gripper_batch[-1], 'rejected', str(exc))
            else:
                if self.runtime_gripper_command is not None:
                    self.runtime_server.record_result(self.runtime_gripper_command, 'superseded')
                    self.runtime_gripper_command = None
                if gripper_batch:
                    command = gripper_batch[-1]
                    self.runtime_server.record_result(command, 'superseded' if keyboard_target is not None else 'executing')
                    if keyboard_target is None:
                        self.runtime_gripper_command = command
                module_log('GRIPPER',f'target g={self.gripper.opening:.3f}; accepted target, not a reach result')
                self.arm_teleop.events.append(dict(reason='gripper target', value=self.gripper.opening,
                    source='keyboard' if keyboard_target is not None else 'runtime', mode=self.arm_teleop.mode))
            self.arm_teleop.save()
        base_batch=[c for c in batch if c['type'] in ('base_velocity','base_stop')]
        if base_batch:
            self.keyboard.clear()
            command=base_batch[-1]
            if command['type']=='base_velocity' and self.keyboard.enabled:
                self.external_base_command=command['command']
                self.external_base_until=time.monotonic()+command['duration_s']

    def clear_external_base_command(self):
        self.external_base_command = None
        self.external_base_until = 0.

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

    def arm_recover_context(self):
        """Read-only evidence of states that Num5 must preserve before physics advances."""
        return dict(base=array(self.robot.data.root_state_w).tolist(),
            target=array(self.scene.target.data.root_state_w).tolist() if self.scene.target is not None else None,
            gripper_target=self.gripper.opening,
            other_joint_q=array(self.robot.data.joint_pos[:, self.other_ids]).tolist(),
            base_keyboard=self.keyboard.command(), reset_count=self.reset_count, steps=self.steps,
            camera_epoch=self.wrist_camera.epoch if self.wrist_camera is not None else None,
            camera_time_s=self.wrist_camera.time_s if self.wrist_camera is not None else None,
            camera_frame=self.wrist_camera.last_frame if self.wrist_camera is not None else None)

    def step(self):
        start = time.monotonic()
        self.process_runtime_commands()
        recover_before = self.arm_recover_context() if self.arm_teleop.recover_requested else None
        self.arm_teleop.step(DT, self.keyboard.enabled)
        if recover_before is not None:
            recover_after = self.arm_recover_context()
            self.arm_teleop.events[-1]['preserved_states'] = dict(
                before=recover_before, after=recover_after, unchanged=recover_before == recover_after)
            self.arm_teleop.save()
        was_moving = self.arm_command.state == 'MOVING'
        current_arm_command = torch.tensor(self.contact_safety.arm_target(self.arm_command.advance()),device=self.robot.device,
                                          dtype=self.arm_home.dtype)[None,:]
        if was_moving and self.arm_command.state == 'HOLD':
            module_log('ARM','command complete; holding target')
            if self.runtime_arm_command is not None:
                self.runtime_server.record_result(self.runtime_arm_command, 'command_complete')
                self.runtime_arm_command = None
        before = self.robot.data.root_vel_w.clone()
        command = self.keyboard.command()
        if any(command):
            self.clear_external_base_command()  # keyboard motion supersedes remote lease。
        elif self.external_base_command is not None and self.keyboard.enabled:
            if time.monotonic() < self.external_base_until:
                command=self.external_base_command
            else:
                self.clear_external_base_command()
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
            root=array(self.robot.data.root_state_w)[0]
            safe_command,self.last_runtime_safety=self.runtime_base_safety.apply(safe_command,
                float(Rotation.from_quat(root[[4,5,6,3]]).as_euler('xyz')[2]),self.collision_body_poses(),
                array(self.robot.data.root_com_pos_w)[0,:2])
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
        self.sim.step(render=not args.headless or ENABLE_WRIST_CAMERA)
        # 窗口关闭可在 render 中停止 timeline 并释放 PhysX view。
        if not app.is_running() or not self.sim.is_playing() or not self.robot.is_initialized:
            return None
        self.robot.update(DT)
        self.steps += 1
        self.gripper_visuals.update()
        self.wheel_visuals.update(self.robot, DT)
        self.scene.update(DT)
        if self.wrist_camera is not None:
            self.wrist_camera.update(DT)
        if self.collision_observer is not None:
            self.collision_observer.update(DT, self.collision_body_poses())
        snap = self.snapshot()
        if self.runtime_base_safety is not None:
            first=self.runtime_base_safety.observe(self.collision_body_poses(),self.last_base_command,
                                                  dict(position=snap['position'],rpy=snap['rpy']))
            self.collision_state=self.collision_observer.snapshot()
            if first:
                self.controller.apply([0.,0.,0.])  # 报告发生后、下一 physics step 前立即停。
                self.last_runtime_safety['immediate_stop_after_contact'] = True
        self.update_contact_safety()
        assert np.isfinite(array(self.robot.data.root_state_w)).all() and np.isfinite(array(self.robot.data.joint_pos)).all()
        self.max_rp_deg = np.maximum(self.max_rp_deg, np.abs(np.rad2deg(snap['rpy'][:2])))
        arm_deg = float(torch.abs(self.robot.data.joint_pos[:,self.ids]-current_arm_command).max())*180/np.pi
        self.max_arm_deg = max(self.max_arm_deg, arm_deg)
        assert max(self.max_rp_deg) < 10 and arm_deg < 5, 'Demo attitude/arm hold abnormal'
        assert snap['position'][2] < .15, 'Unexpected root lift'
        if self.settle_steps:
            self.settle_steps -= 1
            if self.settle_steps == 0:
                assert all(snap['wheels']), 'Normal support missing after settling'
                assert set(self.ground_identities) == {'/World/Ground/collisionPlane'}
                self.keyboard.clear()
                self.keyboard.enabled = True
                self.reset_checks.append(dict(reset_count=self.reset_count, **snap, arm_deviation_deg=arm_deg))
                print('DEMO_READY: physical ground=1; effective friction=0; all four wheels supported', flush=True)
        if time.monotonic()-self.last_status >= 1/args.status_hz:
            self.last_status = time.monotonic()
            v=snap['velocity']; p=snap['position']
            module_log('BASE',f'SPEED     : linear={self.keyboard.linear_speed:.3f} m/s yaw={self.keyboard.yaw_speed:.3f} rad/s\n'
                  f'REQ body  : {np.array(command).round(3)}\n'
                  f'CMD body  : {final_command.round(3)}\n'
                  f'VEL world : {np.array([v[0],v[1],v[5]]).round(3)}\n'
                  f'POSE      : x={p[0]:.3f} y={p[1]:.3f} yaw={np.rad2deg(snap["rpy"][2]):.1f} deg')
        # Wall-clock pacing only; physics dt/substeps/solver remain beta2 values.
        if not (args.safety_1_check or args.safety_2a_check or args.config_device_check or args.smoke or args.scene_check or args.camera_check or args.arm_cartesian_check or args.arm_orientation_check or args.arm_orientation_recovery_check):
            time.sleep(max(0., DT-(time.monotonic()-start)))
        return snap

    async def _dock_camera_preview(self):
        """等 UI 创建并完成布局后，将现有预览停靠到 Stage 的标签区域。"""
        try:
            import omni.kit.app
            import omni.ui as ui

            # Kit 4.5 的 Workspace handle/dock node 在后续 UI update 才就绪。
            for _ in range(10):
                await omni.kit.app.get_app().next_update_async()
                if self.camera_preview_window is None:
                    return
                preview = ui.Workspace.get_window(self.camera_preview_window.title)
                stage = ui.Workspace.get_window('Stage')
                if preview is not None and stage is not None and stage.dock_id:
                    preview.dock_in(stage, ui.DockPosition.SAME)
                    preview.focus()
                    print('[CAMERA] preview docked with Stage', flush=True)
                    return
            carb.log_warn('[CAMERA] preview/Stage docking window not ready; keeping floating preview')
        except Exception as exc:
            # 停靠只是可选布局；失败不能阻断相机或仿真启动。
            carb.log_warn(f'[CAMERA] preview docking failed; keeping floating preview: {exc}')

    def close(self):
        self.arm_teleop.save()
        self.runtime_server.close()
        if self.camera_preview_dock_task is not None:
            self.camera_preview_dock_task.cancel()
            self.camera_preview_dock_task = None
        if self.camera_preview_window is not None:
            self.camera_preview_window.destroy()
            self.camera_preview_window = None
        self.keyboard.clear()
        if self.sim.is_playing() and self.robot.is_initialized:
            self.controller.apply([0.,0.,0.])
        self.keyboard.close()
        self.contact_sub = None
        if self.collision_observer is not None:
            self.collision_observer.close()
        if self.old_contact_setting is not None:
            carb.settings.get_settings().set_bool('/physics/disableContactProcessing', self.old_contact_setting)


def main():
    demo = None
    try:
        demo = Demo()
        print('[RUN] entering GUI loop', flush=True)
        if args.safety_2a_check:
            from tools.diagnostics.check_safety_2a import run_check
            run_check(demo, app, args.safety_2a_check, suite=args.safety_2a_suite)
        elif args.safety_1_check:
            from tools.diagnostics.check_safety_1 import run_check
            run_check(demo, app, args.safety_1_check)
        elif args.arm_cartesian_check or args.arm_cartesian_contact_check or args.arm_cartesian_stability_check or args.arm_orientation_check or args.arm_orientation_recovery_check:
            from tools.diagnostics.check_arm_cartesian_teleop import run_check, prepare_contact, run_stability
            if args.arm_cartesian_stability_check:
                run_stability(demo, app)
            if args.arm_cartesian_check:
                run_check(demo, app, MOBILE_MANIPULATOR_ROOT)
                args.arm_cartesian_check = False  # Retained manual GUI uses normal pacing.
            if args.arm_orientation_check:
                from tools.diagnostics.check_arm_orientation_teleop import run_check
                run_check(demo, app, MOBILE_MANIPULATOR_ROOT)
                args.arm_orientation_check = False
            if args.arm_orientation_recovery_check:
                from tools.diagnostics.check_arm_orientation_teleop import run_recovery_check
                run_recovery_check(demo, app, MOBILE_MANIPULATOR_ROOT, args.arm_orientation_recovery_check)
                args.arm_orientation_recovery_check = None
            if args.arm_cartesian_contact_check:
                prepare_contact(demo, app, MOBILE_MANIPULATOR_ROOT)
            while app.is_running() and demo.sim.is_playing():
                demo.step()
        elif args.config_device_check:
            from tools.diagnostics.check_config_device import run_check
            run_check(demo, app, args.config_device_check, requested_device=args.device)
        elif args.training_scene_check:
            from tools.diagnostics.check_training_scene import run_check
            run_check(demo,app,MOBILE_MANIPULATOR_ROOT,args.training_scene_check,
                      manual_contact_evidence=args.reuse_manual_contact_evidence)
        elif args.runtime_collision_check:
            from tools.diagnostics.check_runtime_collision_safety import run_check
            run_check(demo,app,MOBILE_MANIPULATOR_ROOT,args.runtime_collision_check)
        elif args.collision_workspace_check:
            from tools.diagnostics.check_collision_workspace import run_check
            run_check(demo,app,MOBILE_MANIPULATOR_ROOT,args.collision_workspace_mode)
        elif args.ground_truth_grasp_rgbd_mission:
            from mobile_manipulator.tasks.ground_truth_grasp_rgbd import run
            result = run(demo, app, MOBILE_MANIPULATOR_ROOT, observation_pose=args.observation_pose)
            if result['pass_test']:
                while app.is_running() and demo.sim.is_playing():
                    demo.step()
        elif args.occlusion_mission or args.occlusion_check:
            from mobile_manipulator.tasks.occlusion_scene import run
            run(demo, app, MOBILE_MANIPULATOR_ROOT, check=args.occlusion_check)
            if args.occlusion_mission:
                while app.is_running() and demo.sim.is_playing():
                    demo.step()
        elif args.camera_check:
            from tools.diagnostics.check_wrist_camera import run_check
            run_check(demo, app, MOBILE_MANIPULATOR_ROOT, arm_speed_deg=args.arm_speed_deg)
        elif args.camera_visual_mission:
            from mobile_manipulator.sensors.wrist_camera_demo import run_wrist_camera_visual_mission
            run_wrist_camera_visual_mission(
                demo, app, MOBILE_MANIPULATOR_ROOT, observation_pose=args.observation_pose)
            while app.is_running() and demo.sim.is_playing():
                demo.step()
        elif args.scene_check:
            from tools.diagnostics.check_tabletop_scene import run_check
            run_check(demo, app, MOBILE_MANIPULATOR_ROOT)
        elif args.arm_safety_mission:
            from tools.diagnostics.check_arm_motion_safety import run_check
            run_check(demo, app, MOBILE_MANIPULATOR_ROOT)
        elif args.base_safety_check:
            from tools.diagnostics.check_base_table_safety import run_check
            run_check(demo, app, MOBILE_MANIPULATOR_ROOT)
        elif args.smoke:
            from tests.demo_gui_smoke import run_smoke
            run_smoke(demo, app, MOBILE_MANIPULATOR_ROOT)
        elif args.ground_truth_grasp_mission or args.ground_truth_grasp_check:
            from mobile_manipulator.tasks.ground_truth_grasp import run
            result = run(demo, app, MOBILE_MANIPULATOR_ROOT,
                         trials=3 if args.ground_truth_grasp_check else 1)
            if args.ground_truth_grasp_mission and result.get('pass_test'):
                print('[MISSION] grasp complete; close the Isaac window or press Ctrl+C when finished observing', flush=True)
                while app.is_running() and demo.sim.is_playing():
                    demo.step()
        else:
            stopped = False
            while app.is_running():
                if not demo.sim.is_playing():
                    demo.keyboard.clear_all()
                    stopped |= demo.sim.is_stopped()
                    app.update()
                    continue
                if stopped:
                    # Timeline STOP invalidates physics views; rebuild before normal reset.
                    demo.sim.reset()
                    demo.robot.update(DT)
                    if demo.collision_observer is not None:
                        demo.collision_observer.rebind_physics(demo.sim.stage, demo.robot)
                    demo.reset()
                    stopped = False
                demo.step()
    except KeyboardInterrupt:
        print('DEMO_CLOSING: Ctrl+C', flush=True)
    except Exception:
        # Print before Kit shutdown, which can exit before Python unwinds further.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if demo is not None:
            demo.close()
        sim = sim_utils.SimulationContext.instance()
        if sim is not None:
            sim.clear_all_callbacks()
            sim_utils.SimulationContext.clear_instance()
        print('DEMO_CLEANUP_COMPLETE', flush=True)
        app.close(wait_for_replicator=False)
        print('DEMO_CLOSED', flush=True)


if __name__ == '__main__':
    main()
