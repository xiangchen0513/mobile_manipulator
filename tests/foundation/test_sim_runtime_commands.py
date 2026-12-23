"""只验证 RL-1b 新增命令契约及提取边界；不启动 Isaac。"""
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace

from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.control.contact_safety import ContactSafety, SafetyStopError
from mobile_manipulator.sim.commands import InProcessCommands

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())


class Harness(InProcessCommands):
    def __init__(self):
        self.dt, self.steps, self.settle_steps, self._closed = .01, 0, 0, False
        self.arm_joint_limits = [(-1., 1.)]*6
        self.arm_velocity_limits = [1.]*6
        self.contact_safety = ContactSafety()
        self.arm_command = ArmTargetState([0.]*6)
        self.arm_command.safety = self.contact_safety
        self.actual = [0.]*6
        self._init_commands()

    def safety_ticket(self):
        return self.contact_safety.generation, self.contact_safety.command_epoch

    def check_operation_safety(self, ticket=None):
        self.contact_safety.check_operation(*(ticket or (None, None)))

    def actual_arm_q(self):
        return list(self.actual)

    def _hold_gripper_applied_target(self):
        pass

    def _on_commands_cancelled(self, reason):
        self.cancel_reason = reason


class CommandsTest(unittest.TestCase):
    def test_target_generation_is_not_actual_arrival(self):
        r = Harness()
        key = r.submit_arm_target([.1]*6, speed=.2, tolerance_rad=.001)
        r.arm_command.cancel([.1]*6)  # 插值目标已完成，但反馈仍为零。
        r._update_command_results()
        self.assertEqual(r.command_result(key)['status'], 'target_generated')
        self.assertFalse(r.command_result(key)['actual_at_target'])
        r.actual = [.1]*6
        r._update_command_results()
        self.assertEqual(r.command_result(key)['status'], 'succeeded')

    def test_rejection_preserves_last_accepted_target(self):
        r = Harness()
        key = r.submit_arm_target([.1]*6, speed=.2)
        with self.assertRaises(ValueError):
            r.submit_arm_target([2.]*6)
        r.contact_safety.state = 'CONTACT_HOLD'
        with self.assertRaises(SafetyStopError):
            r.submit_arm_target([.2]*6)
        self.assertEqual(r.arm_command.target, (.1,)*6)
        self.assertEqual(r.command_result(key)['status'], 'executing')

    def test_cancel_and_reset_generation_reject_old_ticket(self):
        r = Harness()
        ticket = r.safety_ticket()
        key = r.submit_arm_target([.1]*6, speed=.2, ticket=ticket)
        r.cancel_commands()
        self.assertEqual(r.command_result(key)['status'], 'cancelled')
        with self.assertRaises(SafetyStopError):
            r.submit_arm_target([.1]*6, ticket=ticket)
        ticket = r.safety_ticket()
        r.contact_safety.reset()
        with self.assertRaises(SafetyStopError):
            r.submit_gripper_target(1., ticket=ticket)

    def test_timeout_uses_simulation_steps(self):
        r = Harness()
        key = r.submit_arm_target([.1]*6, speed=.2, tolerance_rad=.001, timeout_s=.05)
        r._update_command_results()
        self.assertEqual(r.command_result(key)['status'], 'executing')
        r.steps = 5
        r._update_command_results()
        self.assertEqual(r.command_result(key)['status'], 'timed_out')
        self.assertEqual(r.arm_command.state, 'HOLD')

    def test_base_has_no_wall_clock_lease(self):
        r = Harness()
        key = r.submit_base_velocity([.1, 0., 0.])
        r.last_base_command = [.05, 0., 0.]
        r.steps = 100000
        r._update_command_results()
        self.assertEqual(r.base_command, [.1, 0., 0.])
        self.assertEqual(r.command_result(key)['applied_body_velocity'], [.05, 0., 0.])
        copy = r.command_result(key)
        copy['target'][0] = 99
        self.assertEqual(r.command_result(key)['target'][0], .1)

    def test_core_is_independent_and_step_order_preserved(self):
        core = ast.parse((ROOT/'mobile_manipulator/sim/runtime.py').read_text())
        imports = [n.module or '' for n in ast.walk(core) if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any('teleop' in m or 'tasks' in m or 'launch.' in m for m in imports))
        cls = next(n for n in core.body if isinstance(n, ast.ClassDef) and n.name == 'SimulationRuntime')
        step = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'step')
        calls = [ast.unparse(n.func) for n in sorted(ast.walk(step), key=lambda n: (getattr(n, 'lineno', 0), getattr(n, 'col_offset', 0))) if isinstance(n, ast.Call)]
        critical = ['self.controller.apply', 'self.robot.set_joint_position_target', 'self.gripper.apply',
                    'self.robot.write_data_to_sim', 'self.sim.step', 'self.robot.update',
                    'self.wrist_camera.update', 'self.collision_observer.update', 'self.update_contact_safety']
        positions = [calls.index(name) for name in critical]
        self.assertEqual(positions, sorted(positions))
        gui = (ROOT/'launch/mobile_manipulator_gui.py').read_text()
        self.assertIn('class Demo(SimulationRuntime)', gui)
        self.assertNotIn('self.sim.step(', gui)
        reset = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'reset')
        reset_source = ast.unparse(reset)
        self.assertLess(reset_source.index('self._cancel_records'), reset_source.index('self.contact_safety.reset'))
        self.assertIn('self._camera_frame = None', reset_source)

    def test_gui_step_delegates_and_logs_core_list_state(self):
        # 仅执行实际 GUI.step 的编排方法，替换外部 App/输入对象，不启动 Isaac。
        import numpy as np
        import time
        source = ast.parse((ROOT/'launch/mobile_manipulator_gui.py').read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'Demo')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'step')
        class Parent:
            def step(self):
                self.core_steps += 1
                return dict(velocity=[0.]*6, position=[0.]*3, rpy=[0.]*3)
        flags = dict.fromkeys(('safety_1_check', 'safety_2a_check', 'config_device_check', 'smoke',
            'scene_check', 'camera_check', 'arm_cartesian_check', 'arm_orientation_check',
            'arm_orientation_recovery_check'), False)
        flags.update(smoke=True, status_hz=2.)
        module = ast.Module(body=[ast.ClassDef(name='Demo', bases=[ast.Name(id='Parent', ctx=ast.Load())],
            keywords=[], body=[method], decorator_list=[])], type_ignores=[])
        namespace = dict(Parent=Parent, np=np, time=time, DT=.01,
                         args=SimpleNamespace(**flags), module_log=lambda *args: None)
        exec(compile(ast.fix_missing_locations(module), '<GUI step adapter>', 'exec'), namespace)
        demo = namespace['Demo']()
        demo.core_steps, demo.last_status = 0, 0.
        demo.process_runtime_commands = lambda: None
        demo.arm_teleop = SimpleNamespace(recover_requested=False, step=lambda *args: None)
        demo.keyboard = SimpleNamespace(enabled=True, linear_speed=.2, yaw_speed=.4)
        demo.last_requested_base_command = demo.last_base_command = [0.,0.,0.]
        self.assertIsNotNone(demo.step())
        self.assertEqual(demo.core_steps, 1)


if __name__ == '__main__':
    unittest.main()
