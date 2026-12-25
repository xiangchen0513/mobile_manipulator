"""Mobile Manipulator Simulation Infrastructure GUI / manual teleoperation.

公开场景仅支持 `empty`（默认安全空场）、`open_table_50` 与 `constrained_shelf_35`。
早期 M0 真值抓取与 40 cm 固定遮挡演示开关已随 `infra02` 退役。
"""
# Standalone execution: locate this component, independent of cwd/directory depth.
import sys
from pathlib import Path

if __package__ in (None, ""):
    MOBILE_MANIPULATOR_ROOT = next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "mobile_manipulator/project_paths.py").is_file()
    )
    sys.path.insert(0, str(MOBILE_MANIPULATOR_ROOT))
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT, KINEMATICS_URDF

import argparse
import asyncio
import math
import time
import traceback

from mobile_manipulator.config import BASE_COMMAND_LIMITS, ARM_CONTROL_CFG
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.config.camera_demo_cfg import OBSERVATION_POSE_NAMES
from mobile_manipulator.config.camera_cfg import CAMERA_PROFILE_NAMES, SIM_DEFAULT
from mobile_manipulator.scene.scene_cfg import SCENE_NAMES
from mobile_manipulator.config.gripper_cfg import resolve_gripper_type
from mobile_manipulator.sim.gui_cli import validate_gui_args
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
from mobile_manipulator.sim.gui_cli import configure_gui_parser
configure_gui_parser(parser, scene_choices=SCENE_NAMES)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device=SIMULATION_CFG.device, rendering_mode=SIMULATION_CFG.rendering_mode, headless=False)
args = parser.parse_args()
GRIPPER_TYPE = resolve_gripper_type()  # 从统一配置读取一次，资产和控制使用相同选择。
_resolved_cli = validate_gui_args(args, parser)
CAMERA_PREVIEW_ENABLED = _resolved_cli['camera_preview_enabled']
CAMERA_CFG = _resolved_cli['camera_cfg']
ENABLE_WRIST_CAMERA = _resolved_cli['enable_wrist_camera']
launch_request = _resolved_cli['launch_request']

launcher = AppLauncher(args, width=640, height=480,
                       window_width=960, window_height=720, multi_gpu=False)
app = launcher.app

import carb.settings
import numpy as np
import isaaclab.sim as sim_utils
from mobile_manipulator.teleop.keyboard import DemoKeyboard, HELP
from mobile_manipulator.teleop.arm_cartesian import ArmCartesianTeleop, ARM_HELP
from mobile_manipulator.control.arm_target import DEFAULT_ARM_TARGET_SPEED_RAD_S
from mobile_manipulator.teleop.runtime_command_server import RuntimeCommandServer
from mobile_manipulator.teleop.module_log import module_log
from mobile_manipulator.sim.runtime import SimulationRuntime, RuntimeOptions

DT = SIMULATION_CFG.physics_dt_s


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


class Demo(SimulationRuntime):
    def __init__(self):
        super().__init__(RuntimeOptions(
            device=args.device, gripper_type=GRIPPER_TYPE, scene=args.scene,
            enable_camera=ENABLE_WRIST_CAMERA, camera_cfg=CAMERA_CFG, render=not args.headless,
            base_safety_mode=args.base_safety_mode,
            legacy_guard_enabled=(args.base_safety_mode == 'legacy'),
            report_target_contacts=False),
            launch_request=launch_request)
        self.keyboard_gripper_target = None
        self.runtime_arm_command = self.runtime_gripper_command = None
        self.arm_teleop = ArmCartesianTeleop(self.robot, self.ids, self.arm_command,
            KINEMATICS_URDF,
            speed_m_s=args.arm_cartesian_speed,
            angular_speed_rad_s=args.arm_cartesian_angular_speed_rad_s,
            on_gripper_target=self.queue_keyboard_gripper_target,
            safety=self.contact_safety, on_recover=self.request_arm_recovery)
        self.camera_preview_dock_task = None
        if self.wrist_camera is not None:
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
        self.keyboard = DemoKeyboard(args.linear_speed_min, args.yaw_speed_min, limits=BASE_COMMAND_LIMITS,
                                     debug_input=args.debug_input, on_clear=self.clear_external_base_command,
                                     arm_teleop=self.arm_teleop, headless=args.headless)
        print('[INIT] keyboard subscribed', flush=True)
        self.external_base_command = None
        self.external_base_until = 0.
        self.last_status = time.monotonic()
        self.runtime_server = RuntimeCommandServer(self.arm_joint_limits, self.arm_velocity_limits,
                                                    ARM_CONTROL_CFG.initial_joint_pos)
        self.runtime_server.publish_safety(self.contact_safety.snapshot())
        print(HELP, flush=True)
        print(ARM_HELP, flush=True)

    def reset(self):
        self.runtime_server.clear()
        self._on_commands_cancelled('whole_scene_reset')
        self.keyboard.clear()
        self.keyboard.enabled = False
        self.keyboard.reset_requested = False
        super().reset()
        self.arm_teleop.recover_requested = False
        self.arm_teleop.recover_down = False
        self.arm_teleop.mode_switch_requests = 0
        self.arm_teleop.action_keys_down.clear()
        self.keyboard_gripper_target = None
        self.arm_teleop.sync(clear_error=True)
        self.runtime_server.publish_safety(self.contact_safety.snapshot())

    def _on_commands_cancelled(self, reason):
        for c in (self.runtime_arm_command, self.runtime_gripper_command):
            if c is not None:
                self.runtime_server.record_result(c, 'cancelled', reason)
        self.runtime_arm_command = self.runtime_gripper_command = None
        self.keyboard_gripper_target = None
        self.clear_external_base_command()

    def _on_contact_stop(self):
        self.arm_teleop.sync()
        self.arm_teleop.latch = 'collision'
        for c in (self.runtime_arm_command, self.runtime_gripper_command):
            if c is not None:
                self.runtime_server.record_result(c, 'cancelled', 'COLLISION_FAILURE')
        self.runtime_arm_command = self.runtime_gripper_command = None
        self.keyboard_gripper_target = None

    def _on_arm_complete(self):
        if self.runtime_arm_command is not None:
            self.runtime_server.record_result(self.runtime_arm_command, 'command_complete')
            self.runtime_arm_command = None

    def update_contact_safety(self):
        super().update_contact_safety()
        self.runtime_server.publish_safety(self.contact_safety.snapshot())

    def _on_ready(self):
        self.keyboard.clear()
        self.keyboard.enabled = True

    def _base_input(self):
        command = self.keyboard.command()
        if any(command):
            self.clear_external_base_command()
            return command
        if self.external_base_command is not None and self.keyboard.enabled:
            if time.monotonic() < self.external_base_until:
                return self.external_base_command
            self.clear_external_base_command()
        return super()._base_input()

    def queue_keyboard_gripper_target(self, value):
        from mobile_manipulator.control.contact_safety import SafetyStopError
        try:
            self.contact_safety.require('keyboard_gripper', kind='gripper', requested=value)
        except SafetyStopError as exc:
            module_log('SAFETY', 'gripper rejected: ' + str(exc))
            return
        self.keyboard_gripper_target = value

    def request_arm_recovery(self):
        normal_before = self.contact_safety.state == 'NORMAL'
        cleared = self.contact_safety.request_recovery(self.steps * DT)
        if normal_before:
            self.contact_safety.cancel_operation('operator_hold')
            self.arm_command.cancel(self.arm_command.command)
            self._cancel_records('operator_hold', kinds=('arm',))
            if self.runtime_arm_command is not None:
                self.runtime_server.record_result(self.runtime_arm_command, 'cancelled', 'operator_hold')
                self.runtime_arm_command = None
        self.runtime_server.publish_safety(self.contact_safety.snapshot())
        module_log('SAFETY', 'Num5 ' + ('NORMAL' if cleared else 'RECOVERY_PENDING'))

    def process_runtime_commands(self):
        batch = self.runtime_server.drain()
        if self.keyboard.reset_requested or any(c['type'] == 'reset' for c in batch):
            self.reset()
            return
        from mobile_manipulator.control.contact_safety import SafetyStopError
        valid = []
        for c in batch:
            if c['type'] in ('arm_target', 'arm_home', 'gripper_target'):
                try:
                    if (c['safety_generation'], c['safety_epoch']) != self.safety_ticket():
                        raise SafetyStopError('stale safety generation/epoch')
                    self.contact_safety.require('runtime_' + c['type'], requested=c)
                except SafetyStopError as exc:
                    self.runtime_server.record_result(c, 'rejected', str(exc))
                    module_log('SAFETY', 'runtime rejected: ' + str(exc))
                    continue
            valid.append(c)
        batch = valid
        arm_batch = [c for c in batch if c['type'] in ('arm_target', 'arm_home')]
        gripper_batch = [c for c in batch if c['type'] == 'gripper_target']
        for commands in (arm_batch, gripper_batch):
            for c in commands[:-1]:
                self.runtime_server.record_result(c, 'superseded')
        if arm_batch:
            command = arm_batch[-1]
            if self.runtime_arm_command is not None:
                self.runtime_server.record_result(self.runtime_arm_command, 'superseded')
            self.runtime_arm_command = command
            home = command['type'] == 'arm_home'
            target = ARM_CONTROL_CFG.initial_joint_pos if home else command['q']
            speed = DEFAULT_ARM_TARGET_SPEED_RAD_S if home else command['max_speed_rad_s']
            self.arm_teleop.sync(clear_error=True)
            self._cancel_records('socket_target', kinds=('arm',), status='superseded')
            self.arm_command.move(target, DT, speed, source='runtime_' + command['type'])
            self.runtime_server.record_result(command, 'executing')
            label = 'home command accepted' if home else 'accepted'
            module_log('ARM', f'{label}; mode=linear target_deg={np.rad2deg(target).tolist()}')
        if gripper_batch or self.keyboard_gripper_target is not None:
            keyboard_target = self.keyboard_gripper_target
            self.keyboard_gripper_target = None
            try:
                self._cancel_records('interactive_target', kinds=('gripper',), status='superseded')
                self.gripper.set_target(
                    keyboard_target if keyboard_target is not None else gripper_batch[-1]['value'],
                    source='keyboard_gripper' if keyboard_target is not None else 'runtime_gripper',
                )
            except SafetyStopError as exc:
                module_log('SAFETY', 'gripper rejected: ' + str(exc))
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
                module_log('GRIPPER', f'target g={self.gripper.opening:.3f}; accepted target, not a reach result')
                self.arm_teleop.events.append(dict(
                    reason='gripper target', value=self.gripper.opening,
                    source='keyboard' if keyboard_target is not None else 'runtime', mode=self.arm_teleop.mode,
                ))
            self.arm_teleop.save()
        base_batch = [c for c in batch if c['type'] in ('base_velocity', 'base_stop')]
        if base_batch:
            self.keyboard.clear()
            command = base_batch[-1]
            if command['type'] == 'base_velocity' and self.keyboard.enabled:
                self.external_base_command = command['command']
                self.external_base_until = time.monotonic() + command['duration_s']

    def clear_external_base_command(self):
        self.external_base_command = None
        self.external_base_until = 0.
        self.base_command = [0., 0., 0.]
        self._cancel_records('input_cleared', kinds=('base',))

    def arm_recover_context(self):
        return dict(
            base=array(self.robot.data.root_state_w).tolist(),
            target=array(self.scene.target.data.root_state_w).tolist() if self.scene.target is not None else None,
            gripper_target=self.gripper.opening,
            other_joint_q=array(self.robot.data.joint_pos[:, self.other_ids]).tolist(),
            base_keyboard=self.keyboard.command(), reset_count=self.reset_count, steps=self.steps,
            camera_epoch=self.wrist_camera.epoch if self.wrist_camera is not None else None,
            camera_time_s=self.wrist_camera.time_s if self.wrist_camera is not None else None,
            camera_frame=self.wrist_camera.last_frame if self.wrist_camera is not None else None,
        )

    async def _dock_camera_preview(self):
        try:
            import omni.kit.app
            import omni.ui as ui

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
            carb.log_warn(f'[CAMERA] preview docking failed; keeping floating preview: {exc}')

    def step(self):
        start = time.monotonic()
        self.process_runtime_commands()
        recover_before = self.arm_recover_context() if self.arm_teleop.recover_requested else None
        self.arm_teleop.step(DT, self.keyboard.enabled)
        if recover_before is not None:
            recover_after = self.arm_recover_context()
            self.arm_teleop.events[-1]['preserved_states'] = dict(
                before=recover_before, after=recover_after, unchanged=recover_before == recover_after,
            )
            self.arm_teleop.save()
        snap = super().step()
        if snap is None:
            return None
        command = self.last_requested_base_command
        final_command = np.asarray(self.last_base_command)
        if time.monotonic() - self.last_status >= 1 / args.status_hz:
            self.last_status = time.monotonic()
            v = snap['velocity']
            p = snap['position']
            module_log(
                'BASE',
                f'SPEED     : linear={self.keyboard.linear_speed:.3f} m/s yaw={self.keyboard.yaw_speed:.3f} rad/s\n'
                f'REQ body  : {np.array(command).round(3)}\n'
                f'CMD body  : {final_command.round(3)}\n'
                f'VEL world : {np.array([v[0], v[1], v[5]]).round(3)}\n'
                f'POSE      : x={p[0]:.3f} y={p[1]:.3f} yaw={np.rad2deg(snap["rpy"][2]):.1f} deg',
            )
        if not (args.config_device_check or args.smoke or args.camera_check):
            time.sleep(max(0., DT - (time.monotonic() - start)))
        return snap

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
        self.keyboard.close()
        super().close()


def main():
    demo = None
    try:
        demo = Demo()
        print('[RUN] entering GUI loop', flush=True)
        if args.config_device_check:
            from tools.diagnostics.check_config_device import run_check
            run_check(demo, app, args.config_device_check, requested_device=args.device)
        elif args.camera_check:
            from tools.diagnostics.check_wrist_camera import run_check
            run_check(demo, app, MOBILE_MANIPULATOR_ROOT, arm_speed_deg=args.arm_speed_deg,
                      observation_pose=args.observation_pose)
        elif args.arm_safety_mission:
            from tools.diagnostics.check_arm_motion_safety import run_check
            run_check(demo, app, MOBILE_MANIPULATOR_ROOT)
        elif args.smoke:
            from tests.demo_gui_smoke import run_smoke
            run_smoke(demo, app, MOBILE_MANIPULATOR_ROOT)
        else:
            stopped = False
            while app.is_running():
                if not demo.sim.is_playing():
                    demo.keyboard.clear_all()
                    stopped |= demo.sim.is_stopped()
                    app.update()
                    continue
                if stopped:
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
