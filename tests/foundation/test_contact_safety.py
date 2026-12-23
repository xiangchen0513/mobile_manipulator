"""Safety-1 无仿真行为测试；覆盖危险事件、命令源切换和任务失败。"""
import ast
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.control.contact_safety import ContactSafety, SafetyStopError, OperationCancelledError
from mobile_manipulator.control.gripper_target import GripperTarget
from mobile_manipulator.scene.contact_observation import ContactObservation, classify_contact
from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRoleResolver
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.teleop.runtime_command_server import RuntimeCommandServer
from mobile_manipulator.tasks.safety import task_step

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())


def contact(body='xarm_left_finger', obstacle='Table/Top/geometry', category='gripper_table'):
    return dict(pair=['/World/Robot/'+body+'/collisions', '/World/Scene/'+obstacle], category=category)


def snapshot(*rows, starts=None, recent=None, sequence=0, hazard_starts=0):
    return dict(active_pairs=list(rows), contact_starts=starts or {},
                recent_events=recent or [], event_sequence=sequence,
                manipulator_contact_starts=hazard_starts)


def server():
    result = RuntimeCommandServer.__new__(RuntimeCommandServer)
    result.lock = threading.Lock()
    result.closed = False
    result.pending = deque()
    result.command_results = deque(maxlen=32)
    result.next_id = 0
    result.safety_status = dict(state='NORMAL', generation=0, command_epoch=0)
    return result


def gui_method(name):
    """加载实际方法的 AST，避免导入启动 AppLauncher 的 CLI 模块。"""
    tree = ast.parse((ROOT/'launch/mobile_manipulator_gui.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Demo')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(DT=1/120, ARM_CONTROL_CFG=SimpleNamespace(initial_joint_pos=(0.,)*6),
                     DEFAULT_ARM_TARGET_SPEED_RAD_S=.5, module_log=lambda *a: None,
                     np=SimpleNamespace(rad2deg=lambda x: SimpleNamespace(tolist=lambda: x)))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(ROOT/'launch/mobile_manipulator_gui.py'), 'exec'), namespace)
    return namespace[name]


class ContactSafetyTests(unittest.TestCase):
    def setUp(self):
        self.safety = ContactSafety(policy=ContactPolicy(EntityRoleResolver.for_scene(get_scene_cfg('occlusion40'))))
        self.arm = ArmTargetState([0.]*6)
        self.arm.safety = self.safety

    def stop(self, *rows):
        first = self.safety.observe(snapshot(*(rows or (contact(),))), 1., [.1]*6, .4, [.02]*6)
        if first:
            self.arm.cancel(self.safety.hold_q)
        return first

    def test_moving_cancel_discards_target(self):
        self.arm.move([.5]*6, .01, source='runtime')
        self.assertEqual(self.arm.state, 'MOVING')
        self.assertTrue(self.stop())
        self.assertEqual(self.arm.state, 'HOLD')
        self.assertEqual(self.arm.target, (.1,)*6)
        for _ in range(20):
            self.assertEqual(self.arm.advance(), (.1,)*6)

    def test_all_arm_sources_blocked_before_mutation(self):
        self.stop()
        for source in ('keyboard_XYZ', 'keyboard_RPY', 'runtime_arm_target', 'home',
                       'observation', 'camera', 'mission01', 'mission02', 'mission03', 'policy'):
            with self.assertRaises(SafetyStopError):
                self.arm.move([.7]*6, .01, source=source)
            with self.assertRaises(SafetyStopError):
                self.arm.reset([.7]*6, source=source)
            self.assertEqual(self.arm.command, (.1,)*6)

    def test_repeat_stop_and_num5_are_idempotent(self):
        self.stop()
        for i in range(20):
            self.assertFalse(self.safety.observe(snapshot(contact()), 1+i*.01, [.2]*6, .5))
            self.assertFalse(self.safety.request_recovery(1+i*.01))
            self.assertEqual(self.safety.hold_q, (.1,)*6)
            self.assertEqual(self.safety.gripper_hold_q, .4)
        self.assertEqual(self.safety.hold_target_updates, 1)

    def test_one_lost_pair_does_not_unlock(self):
        a, b = contact(), contact('xarm_link6', 'Table/Leg_0_0/geometry', 'arm_table')
        self.stop(a, b)
        self.safety.observe(snapshot(b), 2., [.2]*6, .4)
        self.assertFalse(self.safety.request_recovery(2.))
        self.assertEqual(len(self.safety.active_contacts), 1)

    def test_clear_requires_dwell_fresh_observation_and_explicit_confirmation(self):
        self.stop()
        self.safety.observe(snapshot(), 2., [.1]*6, .4)
        self.assertFalse(self.safety.request_recovery(2.))
        self.assertFalse(self.safety.request_recovery(3.))  # stale feedback
        for i in range(1, 61):
            self.safety.observe(snapshot(), 2+i*.01, [.1]*6, .4)
        self.assertEqual(self.safety.state, 'RECOVERY_PENDING')  # no automatic unlock
        self.assertTrue(self.safety.request_recovery(2.6))
        self.arm.move([.2]*6, .01)

    def test_clear_sampling_gap_does_not_unlock(self):
        self.stop()
        self.safety.observe(snapshot(), 2., [.1]*6, .4)
        self.safety.observe(snapshot(), 2.6, [.1]*6, .4)
        self.assertFalse(self.safety.request_recovery(2.6))

    def test_recontact_resets_clear_dwell(self):
        self.stop()
        self.safety.observe(snapshot(), 2., [.1]*6, .4)
        self.safety.observe(snapshot(contact()), 2.49, [.1]*6, .4)
        self.safety.observe(snapshot(), 2.5, [.1]*6, .4)
        self.assertFalse(self.safety.request_recovery(2.6))

    def test_found_lost_same_step_stops(self):
        row = dict(contact(), sequence=1)
        self.assertTrue(self.safety.observe(snapshot(recent=[row], sequence=1), 1., [.1]*6, .4))
        self.assertEqual(self.safety.state, 'CONTACT_HOLD')

    def test_exhausted_event_history_still_stops(self):
        self.assertTrue(self.safety.observe(snapshot(hazard_starts=1), 1., [.1]*6, .4))

    def test_legitimate_fingers_and_target_table_do_not_stop(self):
        for body in ('xarm_left_finger', 'xarm_right_finger'):
            pair = contact(body, 'Target/geometry', 'TASK_FINGER_TARGET')
            self.assertEqual(classify_contact(*pair['pair']), 'TASK_FINGER_TARGET')
            self.assertFalse(self.safety.observe(snapshot(pair), 1., [.1]*6, .4))
        self.assertFalse(self.safety.observe(snapshot(dict(category='TASK_TARGET_TABLE', pair=[
            '/World/Scene/Target/geometry', '/World/Scene/Table/Top/geometry'])), 1., [.1]*6, .4))

    def test_housing_object_allowed_but_unknown_not_whitelisted(self):
        row = contact('xarm_xarm_gripper_base_link', 'Target/geometry', 'ROBOT_TARGET_OTHER')
        self.assertEqual(classify_contact(*row['pair']), 'ROBOT_TARGET_OTHER')
        self.assertFalse(self.stop(row))
        self.safety.reset()
        self.assertTrue(self.stop(contact('xarm_link6', 'Unknown/geometry', 'OTHER')))

    def test_gripper_gate_and_fixed_final_target(self):
        gripper = GripperTarget.__new__(GripperTarget)
        from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
        gripper.cfg, gripper.safety, gripper.opening = GRIPPER_CONTROL_CFG, self.safety, 0.
        self.stop()
        with self.assertRaises(SafetyStopError):
            gripper.set_target(1., source='runtime_gripper')
        self.assertEqual(gripper.joint_target, .4)
        gripper.opening = 1.  # even a direct stale field write cannot bypass final gate
        self.assertEqual(gripper.joint_target, .4)

    def test_task_does_not_treat_safety_hold_as_completion(self):
        demo = SimpleNamespace(check_operation_safety=lambda ticket: self.safety.check_operation(),
                               safety_ticket=lambda: (self.safety.generation, self.safety.command_epoch),
                               step=lambda: self.stop())
        with self.assertRaisesRegex(SafetyStopError, 'COLLISION_FAILURE'):
            task_step(demo)

    def test_reset_invalidates_operation_ticket(self):
        generation, epoch = self.safety.generation, self.safety.command_epoch
        self.stop()
        self.safety.reset()
        self.assertEqual(self.safety.state, 'NORMAL')
        self.assertIsNone(self.safety.hold_q)
        with self.assertRaisesRegex(OperationCancelledError, 'OPERATION_CANCELLED'):
            self.safety.check_operation(generation, epoch)

    def test_operator_stop_invalidates_queued_motion_without_collision(self):
        transport = server()
        transport.enqueue(dict(type='arm_home'))
        ticket = (self.safety.generation, self.safety.command_epoch)
        self.safety.cancel_operation('operator_hold')
        transport.publish_safety(self.safety.snapshot())
        self.assertFalse(transport.pending)
        self.assertIsNone(self.safety.last_collision_event)
        self.assertEqual(self.safety.state, 'NORMAL')
        with self.assertRaises(OperationCancelledError):
            self.safety.check_operation(*ticket)

    def test_task_step_detects_reset_during_execution(self):
        demo = SimpleNamespace(safety_ticket=lambda: (self.safety.generation, self.safety.command_epoch),
            check_operation_safety=lambda ticket: self.safety.check_operation(*ticket),
            step=self.safety.reset)
        with self.assertRaises(SafetyStopError):
            task_step(demo)

    def test_gui_num5_normal_holds_accepted_target_without_sampling(self):
        self.arm.move([.5]*6, .01)
        self.arm.advance()
        accepted = self.arm.command
        transport = server()
        demo = SimpleNamespace(contact_safety=self.safety, steps=120, arm_command=self.arm,
                               runtime_server=transport, runtime_arm_command=None,
                               _cancel_records=lambda *a, **kw: None)
        for _ in range(10):
            gui_method('request_arm_recovery')(demo)
            self.assertEqual(self.arm.command, accepted)
        self.assertEqual(self.arm.state, 'HOLD')
        self.assertEqual(self.safety.hold_target_updates,0)

    def test_runtime_queue_invalidated_and_new_commands_rejected(self):
        transport = server()
        transport.enqueue(dict(type='arm_home'))
        transport.enqueue(dict(type='gripper_target', value=0.))
        transport.enqueue(dict(type='base_stop'))
        self.stop()
        transport.publish_safety(self.safety.snapshot())
        self.assertEqual([c['type'] for c in transport.pending], ['base_stop'])
        self.assertFalse(transport.enqueue(dict(type='arm_home'))['ok'])
        self.assertFalse(transport.enqueue(dict(type='gripper_target', value=1.))['ok'])
        reply = transport.enqueue(dict(type='safety_status'))
        self.assertEqual(reply['safety']['state'], 'CONTACT_HOLD')
        self.assertEqual(len(reply['command_results']), 2)
        self.safety.reset()
        transport.publish_safety(self.safety.snapshot())
        self.assertFalse(transport.pending)

    def test_runtime_reset_pending_rejects_motion(self):
        transport = server()
        transport.enqueue(dict(type='arm_home'))
        transport.enqueue(dict(type='reset'))
        self.assertFalse(transport.enqueue(dict(type='arm_home'))['ok'])

    def test_gui_drained_stale_queue_cannot_execute_after_reset(self):
        transport = server()
        transport.enqueue(dict(type='arm_home'))
        drained = transport.drain()
        self.safety.reset()
        demo = SimpleNamespace(runtime_server=SimpleNamespace(drain=lambda: drained,
            record_result=transport.record_result), keyboard=SimpleNamespace(reset_requested=False),
            contact_safety=self.safety, safety_ticket=lambda: (self.safety.generation, self.safety.command_epoch),
            arm_command=self.arm, keyboard_gripper_target=None)
        gui_method('process_runtime_commands')(demo)
        self.assertEqual(self.arm.state, 'HOLD')
        self.assertEqual(transport.command_results[-1]['status'], 'rejected')

    def test_rejected_gripper_does_not_skip_base_stop(self):
        transport = server()
        transport.enqueue(dict(type='base_stop'))
        self.stop()
        cleared = []
        gripper = SimpleNamespace(set_target=lambda *a, **kw: self.safety.require('keyboard_gripper'))
        demo = SimpleNamespace(runtime_server=transport, contact_safety=self.safety,
            keyboard=SimpleNamespace(reset_requested=False, clear=lambda: cleared.append(True)),
            keyboard_gripper_target=0., gripper=gripper,
            arm_teleop=SimpleNamespace(save=lambda: None),
            _cancel_records=lambda *a, **kw: None)
        gui_method('process_runtime_commands')(demo)
        self.assertEqual(cleared, [True])

    def test_observer_lost_only_removes_one_pair_and_reset_clears(self):
        observer = ContactObservation.__new__(ContactObservation)
        observer.active = {}; observer.active_details = {}; observer.pair_details = {}
        observer.starts = Counter(); observer.ends = Counter(); observer.counts = Counter()
        observer.events = []; observer.unsafe_events = []; observer.latched = set()
        observer.latched_signals = set(); observer.support_colliders = (); observer.gpu_reports = None
        observer.recent_events = deque(maxlen=128); observer.event_sequence = 0
        observer.manipulator_contact_starts = 0
        observer.policy = self.safety.policy
        observer.policy_starts = Counter(); observer.observed_categories = set()
        a, b = contact(), contact('xarm_link6', 'Occluder/geometry', 'arm_occluder')
        def header(row, kind):
            return SimpleNamespace(collider0=row['pair'][0], collider1=row['pair'][1], type=kind,
                                   num_contact_data=0 if kind=='LOST' else 1, contact_data_offset=0)
        vec = SimpleNamespace(x=0., y=0., z=1.)
        points = [SimpleNamespace(position=vec, normal=vec, separation=-.0001)]
        with patch.dict('sys.modules', {'pxr': SimpleNamespace(PhysicsSchemaTools=SimpleNamespace(intToSdfPath=lambda x: x))}):
            observer._contact([header(a, 'FOUND'), header(b, 'FOUND')], points)
            observer._contact([header(a, 'LOST')], points)
        self.assertEqual(len(observer.snapshot()['active_pairs']), 1)
        self.assertTrue(observer.snapshot()['arm_occluder'])
        observer.clear()
        self.assertFalse(observer.snapshot()['active_pairs'])
        self.assertFalse(observer.snapshot()['recent_events'])

    def test_runtime_status_stays_within_protocol_limit(self):
        import json
        from mobile_manipulator.teleop.runtime_command_server import MAX_MESSAGE_BYTES
        transport = server()
        self.stop(*[contact('xarm_link6', 'Occluder'+str(i), 'arm_occluder') for i in range(20)])
        transport.publish_safety(self.safety.snapshot())
        for i in range(32):
            transport.command_results.append(dict(command_id=i,status='rejected',reason='contact_safety'))
        reply=transport.enqueue(dict(type='safety_status'))
        self.assertLess(len(json.dumps(reply).encode()), MAX_MESSAGE_BYTES)
        self.assertEqual(reply['safety']['active_unsafe_count'],20)
        self.assertTrue(reply['safety']['active_contacts_truncated'])


if __name__ == '__main__':
    unittest.main()
