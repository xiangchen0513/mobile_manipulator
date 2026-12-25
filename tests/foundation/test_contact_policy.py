"""Safety-2A 定向测试：语义角色、多接触、未知实体与真实报告路径的策略边界。"""
from collections import Counter, defaultdict, deque
import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mobile_manipulator.control.arm_target import ArmTargetState
from mobile_manipulator.control.contact_safety import ContactSafety, SafetyStopError
from mobile_manipulator.scene.contact_observation import ContactObservation
from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRole, EntityRoleResolver
from mobile_manipulator.scene.runtime_base_safety import RuntimeBaseSafety
from mobile_manipulator.scene.scene_cfg import SCENE_NAMES, TabletopSceneCfg, get_scene_cfg


ARM = '/World/Robot/xarm_link6/collisions'
BASE = '/World/Robot/base_footprint/collisions'
WHEEL = '/World/Robot/base_footprint/wheel_collision'
GROUND = '/World/Ground/collisionPlane'
SHELF = '/World/Storage/Shelf/Divider/geometry'
ITEM = '/World/Items/Block/geometry'
UNKNOWN = '/World/Items/Mystery/geometry'


def policy():
    roles = EntityRoleResolver([('/World/Storage/Shelf', 'Fixture'), ('/World/Items/Block', 'Object'),
                                ('/World/Items/Other', 'Object')])
    return ContactPolicy(roles, [WHEEL])


def observer(contact_policy):
    result = ContactObservation.__new__(ContactObservation)
    result.policy = contact_policy
    result.support_colliders = tuple(contact_policy.support_colliders)
    result.active = {}; result.active_details = {}; result.pair_details = {}
    result.starts = Counter(); result.ends = Counter(); result.counts = Counter()
    result.events = []; result.unsafe_events = []; result.latched = set(); result.latched_signals = set()
    result.recent_events = deque(maxlen=128); result.event_sequence = 0
    result.manipulator_contact_starts = 0
    result.policy_starts = Counter(); result.observed_categories = set()
    result.gpu_reports = None
    return result


def report(obs, pairs, kind='FOUND'):
    headers = [SimpleNamespace(collider0=a, collider1=b, type=kind,
                               num_contact_data=0 if kind == 'LOST' else 1, contact_data_offset=0)
               for a,b in pairs]
    v = SimpleNamespace(x=0., y=0., z=1.)
    data = [SimpleNamespace(position=v, normal=v, separation=.001)]
    with patch.dict('sys.modules', {'pxr': SimpleNamespace(
            PhysicsSchemaTools=SimpleNamespace(intToSdfPath=lambda p: p))}):
        obs._contact(headers, data)


class EntityRoleTests(unittest.TestCase):
    def test_all_presets_and_static_occluder_semantics(self):
        for name in SCENE_NAMES:
            with self.subTest(scene=name):
                cfg = get_scene_cfg(name)
                r = EntityRoleResolver.for_scene(cfg)
                self.assertEqual(r.resolve(ARM).role, EntityRole.ROBOT)
                self.assertEqual(r.resolve(GROUND).role, EntityRole.GROUND)
                if cfg is None:
                    self.assertEqual(r.resolve('/World/Scene/Target/geometry').role, EntityRole.UNKNOWN)
                    continue
                self.assertEqual(r.resolve(cfg.table_path+'/Top/geometry').role, EntityRole.FIXTURE)
                self.assertEqual(r.resolve(cfg.table_path+'/Leg_0_0/geometry').role, EntityRole.FIXTURE)
                self.assertEqual(r.resolve(cfg.target_path+'/geometry').role, EntityRole.OBJECT)
                if isinstance(cfg, TabletopSceneCfg):
                    if cfg.occluder is not None:
                        self.assertEqual(r.resolve(cfg.occluder.path+'/geometry').role, EntityRole.OBJECT)
                else:
                    self.assertTrue(cfg.objects)
                    for obj in cfg.objects:
                        self.assertEqual(r.resolve(obj.prim_path+'/geometry').role, EntityRole.OBJECT)

    def test_roles_follow_config_paths_without_color_or_coordinates(self):
        cfg = replace(get_scene_cfg('occlusion40'), table_path='/World/A', target_path='/World/B',
                      occluder=replace(get_scene_cfg('occlusion40').occluder, path='/World/C',
                                       diffuse_color=(1.,0.,0.), position=(50.,50.,50.)))
        r = EntityRoleResolver.for_scene(cfg)
        self.assertEqual(r.resolve('/World/A/geometry').role, EntityRole.FIXTURE)
        self.assertEqual(r.resolve('/World/C/geometry').role, EntityRole.OBJECT)
        self.assertEqual(r.resolve('/World/Scene/Target/geometry').role, EntityRole.UNKNOWN)

    def test_path_boundary_and_most_specific_entity(self):
        r = EntityRoleResolver([('/World/Box', 'Fixture'), ('/World/Box/Item', 'Object')])
        self.assertEqual(r.resolve('/World/Box/Item/geometry').role, EntityRole.OBJECT)
        self.assertEqual(r.resolve('/World/BoxCopy/geometry').role, EntityRole.UNKNOWN)
        with self.assertRaises(ValueError):
            EntityRoleResolver([('/World/Box', 'Object'), ('/World/Box', 'Fixture')])
        with self.assertRaises(ValueError):
            EntityRoleResolver([('/World/Box/../Item', 'Object')])

    def test_robot_and_ground_cannot_be_redeclared_as_safe_objects(self):
        for path in ('/World/Robot/xarm_link6', '/World/Ground/collisionPlane'):
            with self.assertRaisesRegex(ValueError,'Cannot override'):
                EntityRoleResolver([(path,'Object')])

    def test_rigid_body_representative_cannot_hide_unknown_or_fixture(self):
        r = EntityRoleResolver([('/World/Body/Safe','Object'), ('/World/Body/Protected','Fixture')])
        for other in ('/World/Body/Unknown/mesh','/World/Body/Protected/mesh'):
            with self.assertRaisesRegex(ValueError,'Ambiguous'):
                r.require_unambiguous_body(['/World/Body/Safe/mesh',other])
        r.require_unambiguous_body(['/World/Body/Safe/mesh0','/World/Body/Safe/mesh1'])

    def test_gpu_adapter_checks_identity_before_creating_tensor_view(self):
        # 执行真实 constructor 的 AST，用 fake view 验证拒绝发生在 GPU view 创建前。
        path = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())/'mobile_manipulator/scene/gpu_contact_reports.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GpuContactReports')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        shapes = [dict(enabled=True,body='Block',body_path='/World/Items/Block',group=None,path=ITEM)]
        calls = []
        view = SimpleNamespace(set_subspace_roots=lambda p:None,
            create_rigid_contact_view=lambda sensors,filters,**kw:calls.append((sensors,filters)))
        ns = dict(defaultdict=defaultdict,collect_collision_geometry=lambda stage:shapes,
            EntityRoleResolver=EntityRoleResolver,MAX_CONTACT_POINTS=512,
            tensors=SimpleNamespace(create_simulation_view=lambda backend:view),
            UsdUtils=SimpleNamespace(StageCache=SimpleNamespace(Get=lambda:SimpleNamespace(
                GetId=lambda stage:SimpleNamespace(ToLongInt=lambda:1)))))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
        robot = SimpleNamespace(body_names=['xarm_link6'])
        ns['__init__'](SimpleNamespace(),None,robot,[],roles=policy().roles)
        self.assertIn('/World/Items/Block',calls[0][0])
        safe = dict(shapes[0],path='/World/Items/Block/Allowed/geometry')
        unknown = dict(shapes[0],path='/World/Items/Block/Unknown/geometry')
        roles = EntityRoleResolver([('/World/Items/Block/Allowed','Object')])
        for rows in ([safe,unknown],[unknown,safe]):
            shapes[:] = rows; calls.clear()
            with self.assertRaisesRegex(ValueError,'Ambiguous'):
                ns['__init__'](SimpleNamespace(),None,robot,[],roles=roles)
            self.assertFalse(calls)


class ContactPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = policy()

    def test_fixture_matrix_both_orders_and_all_robot_groups(self):
        for body in (ARM, '/World/Robot/xarm_left_finger/collisions', BASE):
            for pair in ((body,SHELF), (SHELF,body)):
                with self.subTest(pair=pair):
                    d = self.policy.evaluate(pair)
                    self.assertTrue(d.base_filter)
                    self.assertEqual(d.shared_stop, body != BASE)

    def test_robot_object_all_parts_are_events_not_stops(self):
        for body in (ARM, BASE, '/World/Robot/xarm_left_finger/collisions',
                     '/World/Robot/xarm_xarm_gripper_base_link/collisions'):
            for pair in ((body, ITEM), (ITEM, body)):
                d = self.policy.evaluate(pair)
                self.assertFalse(d.shared_stop or d.base_filter)
                self.assertEqual(d.task_event, 'robot_object_contact')

    def test_objects_do_not_stop_robot_without_robot_contact(self):
        for pair in ((ITEM,SHELF),(SHELF,ITEM),(ITEM,'/World/Items/Other/geometry')):
            d = self.policy.evaluate(pair)
            self.assertFalse(d.shared_stop or d.base_filter)
            self.assertIsNotNone(d.task_event)

    def test_unknown_and_missing_identity_fail_closed(self):
        for pair in ((ARM,UNKNOWN),(UNKNOWN,ARM),(ARM,'/World/Items/BlockCopy/geometry'),
                     (ARM,'/World/Items/Block/../Mystery/geometry'), ()):
            self.assertTrue(self.policy.evaluate(pair).shared_stop)
        self.assertTrue(self.policy.evaluate((BASE,UNKNOWN)).base_filter)

    def test_support_is_exact_and_self_collision_remains_deferred(self):
        self.assertFalse(self.policy.evaluate((WHEEL,GROUND)).base_filter)
        self.assertTrue(self.policy.evaluate((WHEEL+'Copy',GROUND)).base_filter)
        self.assertTrue(self.policy.evaluate((ARM,GROUND)).shared_stop)
        d = self.policy.evaluate((ARM,BASE))
        self.assertTrue(d.self_collision_deferred)
        self.assertFalse(d.shared_stop or d.base_filter)

    def test_forged_category_and_decision_cannot_whitelist_unknown(self):
        s = ContactSafety(policy=self.policy)
        row = dict(pair=[ARM,UNKNOWN], category='TASK_FINGER_TARGET', policy={'shared_stop':False})
        self.assertTrue(s.observe({'active_pairs':[row]},1.,[0.]*6,.4))

    def test_mixed_contact_stops_regardless_of_pair_order(self):
        for pairs in (((ARM,ITEM),(ARM,SHELF)), ((ARM,SHELF),(ARM,ITEM))):
            obs = observer(self.policy); report(obs,pairs)
            s = ContactSafety(policy=self.policy)
            a = ArmTargetState([0.]*6); a.safety = s
            a.move([.1]*6,.01)
            self.assertTrue(s.observe(obs.snapshot(),1.,[.02]*6,.4))
            a.cancel(s.hold_q)
            self.assertEqual(a.state,'HOLD')
            self.assertEqual(len(s.active_contacts),1)
            self.assertEqual(s.active_contacts[0]['policy']['reason'],'robot_fixture')
            with self.assertRaises(SafetyStopError):
                a.move([.2]*6,.01)

    def test_object_found_lost_and_history_eviction_do_not_stop(self):
        obs = observer(self.policy)
        report(obs,[(ARM,ITEM)]); report(obs,[(ARM,ITEM)],'LOST')
        report(obs,[(ITEM,SHELF)]*140)
        s = ContactSafety(policy=self.policy)
        self.assertFalse(s.observe(obs.snapshot(),1.,[0.]*6,.4))
        self.assertEqual(obs.manipulator_contact_starts,0)
        self.assertEqual(obs.policy_starts['robot_object_contact'],1)

    def test_fixture_found_lost_survives_history_eviction(self):
        obs = observer(self.policy)
        report(obs,[(ARM,SHELF)]); report(obs,[(ARM,SHELF)],'LOST')
        report(obs,[(ITEM,SHELF)]*140)
        self.assertFalse(any(r['policy']['shared_stop'] for r in obs.recent_events))
        self.assertTrue(ContactSafety(policy=self.policy).observe(obs.snapshot(),1.,[0.]*6,.4))

    def test_base_consumes_fixture_only_and_keeps_contact_geometry(self):
        obs = observer(self.policy)
        report(obs,[(BASE,ITEM)])
        self.assertFalse(obs.active_details)
        base = RuntimeBaseSafety.__new__(RuntimeBaseSafety)
        base.observer=obs; base.active_seen=set(); base.latches={}; base.events=[]; base.by_path={}
        self.assertFalse(base.observe({},[.1,0.,0.],{}))
        self.assertFalse(base.latches)
        self.assertEqual(obs.snapshot()['active_contact_details'][0]['contacts'][0]['separation_m'],.001)
        self.assertFalse(obs.snapshot()['unsafe_collision_any'])
        report(obs,[(BASE,SHELF)])
        self.assertEqual(len(obs.active_details),1)
        self.assertTrue(obs.snapshot()['unsafe_collision_any'])

    def test_allowing_object_does_not_release_existing_fixture_hold(self):
        s = ContactSafety(policy=self.policy)
        obs = observer(self.policy); report(obs,[(ARM,SHELF)])
        s.observe(obs.snapshot(),1.,[.1]*6,.4)
        report(obs,[(ARM,SHELF)],'LOST'); report(obs,[(ARM,ITEM)])
        s.observe(obs.snapshot(),1.01,[.2]*6,.5)
        self.assertEqual(s.hold_q,(.1,)*6)
        self.assertFalse(s.request_recovery(1.01))
        for i in range(1,61):
            s.observe(obs.snapshot(),1.01+i*.01,[.2]*6,.5)
        self.assertEqual(s.state,'RECOVERY_PENDING')
        self.assertTrue(s.request_recovery(s.observed_time))
        obs.clear()
        self.assertEqual(obs.manipulator_contact_starts,0)
        self.assertFalse(obs.policy_starts)

    def test_standalone_teleop_uses_roles_and_evicted_hazard_counter(self):
        # 加载实际 fallback 方法，避免导入会要求 IsaacLab 的 Teleop 构造器。
        path = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())/'mobile_manipulator/teleop/arm_cartesian.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ArmCartesianTeleop')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'observe_contact')
        ns = {}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
        teleop = SimpleNamespace(safety=None,active=True,contact_starts={},events=[],save=lambda:None)
        teleop.hold = lambda reason,error: teleop.events.append({'reason':reason,'error':error})
        obs = observer(self.policy)
        report(obs,[(ARM,ITEM)])
        ns['observe_contact'](teleop,obs)
        self.assertFalse(teleop.events)
        report(obs,[(ARM,SHELF)]); report(obs,[(ARM,SHELF)],'LOST')
        report(obs,[(ITEM,SHELF)]*140)
        ns['observe_contact'](teleop,obs)
        self.assertEqual(teleop.events[-1]['error'],'collision')


if __name__ == '__main__':
    unittest.main()
