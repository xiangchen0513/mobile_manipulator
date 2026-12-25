"""平行夹爪配置/真实 USD 静态检查；不启动 Isaac 或改变旧 Beta3 判据。"""
from pathlib import Path
import unittest
from mobile_manipulator.config.gripper_cfg import get_gripper_cfg
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
from mobile_manipulator.control.gripper_target import GripperTarget, opening_to_joint, validate_gripper_target
from mobile_manipulator.control.contact_safety import ContactSafety, SafetyStopError

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())


class ParallelConfigurationTests(unittest.TestCase):
    def test_default_and_action_units(self):
        from unittest.mock import patch
        from mobile_manipulator.config import gripper_cfg
        for kind in gripper_cfg.GRIPPER_TYPES:
            with patch.object(gripper_cfg, 'GRIPPER_TYPE', kind):
                self.assertEqual(gripper_cfg.resolve_gripper_type(), kind)
                self.assertIs(get_gripper_cfg(), get_gripper_cfg(kind))
        with patch.object(gripper_cfg, 'GRIPPER_TYPE', 'invalid'):
            with self.assertRaises(ValueError): get_gripper_cfg()
        self.assertIs(get_gripper_cfg('legacy_g1'), GRIPPER_CONTROL_CFG)
        cfg = get_gripper_cfg('parallel')
        for g, gap in ((0, .002), (.5, .045), (1, .088)):
            self.assertAlmostEqual(cfg.minimum_gap + 2*opening_to_joint(g, cfg), gap)
            self.assertAlmostEqual(opening_to_joint(g), .85*(1-g))
        with self.assertRaises(ValueError): get_gripper_cfg('unknown')
        for value in (-1, 2, float('nan'), True):
            with self.assertRaises(ValueError): validate_gripper_target(value)

    def test_shared_hold_accepts_prismatic_coordinate_without_policy_change(self):
        safety = ContactSafety()
        row = dict(pair=['/World/Robot/xarm_left_finger/parallel_shape', '/World/Unknown'])
        self.assertTrue(safety.observe(dict(active_pairs=[row]), 0., [0.]*6, .0215))
        self.assertAlmostEqual(safety.gripper_target(.043), .0215)
        with self.assertRaises(SafetyStopError): safety.require('parallel_test', kind='gripper')

    def test_legacy_corridor_evidence_is_not_reused_for_new_geometry(self):
        from types import SimpleNamespace
        from mobile_manipulator.scene.occlusion_geometry import check_legacy_g1_corridor_obstruction
        demo = SimpleNamespace(gripper=SimpleNamespace(cfg=get_gripper_cfg('parallel')))
        with self.assertRaisesRegex(RuntimeError, 'legacy_g1 finger geometry'):
            check_legacy_g1_corridor_obstruction(demo, ROOT)

    def test_target_slew_reset_and_hold_ownership(self):
        import torch
        class Robot:
            device = 'cpu'
            def __init__(self,cfg):
                self.names=['arm',cfg.driver_joint_name,*cfg.follower_joint_names]
                self.targets=torch.full((1,len(self.names)),.123)
                self.states=self.targets.clone()
                self.root_physx_view=self
                self.cfg=cfg
            def find_joints(self,names,preserve_order=True):
                return [self.names.index(n) for n in names],names
            def get_dof_limits(self):
                return torch.tensor([[[-1.,1.]]+[[self.cfg.q_min,self.cfg.q_max]]*(len(self.names)-1)])
            def set_joint_position_target(self,q,joint_ids): self.targets[:,joint_ids]=q
            def write_joint_state_to_sim(self,q,v,joint_ids): self.states[:,joint_ids]=q
        for kind in ('legacy_g1','parallel'):
            cfg=get_gripper_cfg(kind);robot=Robot(cfg);control=GripperTarget(robot,cfg)
            control.reset()
            control.set_target(0.);control.apply(dt=.01)
            expected=.85 if kind=='legacy_g1' else .043-.04*.01
            self.assertAlmostEqual(float(robot.targets[0,1]),expected,places=6)
            self.assertAlmostEqual(float(robot.targets[0,0]),.123,places=6)
            self.assertTrue(torch.allclose(robot.targets[0,2:],torch.full_like(robot.targets[0,2:],.123)))
            if kind=='parallel': self.assertTrue(torch.allclose(robot.states[0,1:],torch.tensor([.043,.043])))
            control.safety=ContactSafety()
            control.safety.observe(dict(active_pairs=[dict(pair=['/World/Robot/xarm_left_finger/parallel_shape','/World/Unknown'])]),0.,[0.]*6,.02)
            control.apply(dt=.01)
            self.assertAlmostEqual(float(robot.targets[0,1]),.02,places=6)


class ParallelUsdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pxr import Usd, UsdGeom, UsdPhysics
        cls.Usd, cls.UsdGeom, cls.Physics = Usd, UsdGeom, UsdPhysics
        cls.old = Usd.Stage.Open(str(ROOT/'assets/mobile_manipulator_v02_collisionfix.usd'))
        cls.new = Usd.Stage.Open(str(ROOT/'description/parallel_gripper.usda'))
        cls.cfg = get_gripper_cfg('parallel')

    def test_dofs_and_finite_driver(self):
        p = self.Physics
        joints = [v for v in self.new.Traverse() if v.IsA(p.Joint)]
        self.assertEqual(len(joints), 8)
        self.assertEqual(sum(v.IsA(p.PrismaticJoint) for v in joints), 2)
        self.assertEqual(sum(v.HasAPI(p.RigidBodyAPI) for v in self.new.Traverse()), 9)
        for name in (self.cfg.driver_joint_name, *self.cfg.follower_joint_names):
            prim = self.new.GetPrimAtPath('/car_with_xarm/joints/'+name)
            joint = p.PrismaticJoint(prim)
            self.assertEqual(joint.GetAxisAttr().Get(), 'Y')
            self.assertAlmostEqual(joint.GetLowerLimitAttr().Get(), 0.)
            self.assertAlmostEqual(joint.GetUpperLimitAttr().Get(), .043)
            from pxr import Gf
            sign = 1 if name == self.cfg.driver_joint_name else -1
            self.assertEqual(joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get())
            axis = Gf.Rotation(joint.GetLocalRot0Attr().Get()).TransformDir(Gf.Vec3d(0,1,0))
            self.assertAlmostEqual(axis[1], sign)
        driver = self.new.GetPrimAtPath('/car_with_xarm/joints/'+self.cfg.driver_joint_name)
        api = p.DriveAPI(driver, 'linear')
        self.assertEqual(api.GetTypeAttr().Get(), 'force')
        self.assertEqual(api.GetMaxForceAttr().Get(), self.cfg.max_force)
        self.assertEqual(api.GetStiffnessAttr().Get(), 2000.)
        follower = self.new.GetPrimAtPath('/car_with_xarm/joints/'+self.cfg.follower_joint_names[0])
        self.assertFalse(follower.HasAPI(p.DriveAPI, 'linear'))
        self.assertIn('PhysxMimicJointAPI:rotX', str(follower.GetMetadata('apiSchemas')))
        self.assertEqual(follower.GetRelationship('physxMimicJoint:rotX:referenceJoint').GetTargets(), [driver.GetPath()])
        self.assertEqual(follower.GetAttribute('physxMimicJoint:rotX:gearing').Get(), -1.)

    def test_geometry_mass_and_mount(self):
        import numpy as np
        xf = self.UsdGeom.XformCache()
        base = self.new.GetPrimAtPath('/car_with_xarm/xarm_link6')
        for side, sign in (('left',1), ('right',-1)):
            prim = self.new.GetPrimAtPath('/car_with_xarm/xarm_'+side+'_finger')
            rel = np.array(xf.GetLocalToWorldTransform(prim)*xf.GetLocalToWorldTransform(base).GetInverse())
            self.assertTrue(np.allclose(rel[:3,:3], np.eye(3), atol=1e-7))
            center_y = (self.cfg.minimum_gap+self.cfg.finger_size[1])/2+self.cfg.q_max
            self.assertTrue(np.allclose(rel[3,:3], [0, sign*center_y, .1285], atol=1e-7))
            mass = self.Physics.MassAPI(prim)
            self.assertAlmostEqual(mass.GetMassAttr().Get(), .048304)
            self.assertTrue(all(v > 0 for v in mass.GetDiagonalInertiaAttr().Get()))
            x,y,z = self.cfg.finger_size
            expected = self.cfg.finger_mass/12*np.array([y*y+z*z,x*x+z*z,x*x+y*y])
            self.assertTrue(np.allclose(mass.GetDiagonalInertiaAttr().Get(), expected, rtol=1e-6, atol=0))
            colliders = [v for v in self.Usd.PrimRange(prim, self.Usd.TraverseInstanceProxies())
                         if v.HasAPI(self.Physics.CollisionAPI)]
            self.assertEqual(len(colliders), 1)
            self.assertEqual(colliders[0].GetName(), 'parallel_shape')
        self.assertEqual(self.cfg.tcp_position, (0.,0.,.172))

    def test_g1_visual_and_new_collision_are_aligned_without_extra_physics(self):
        import numpy as np
        xf = self.UsdGeom.XformCache()
        for side in ('left', 'right'):
            path = '/car_with_xarm/xarm_'+side+'_finger'
            visual = self.new.GetPrimAtPath(path+f'/visuals/{side}_finger/mesh')
            old = self.old.GetPrimAtPath(visual.GetPath())
            collider = self.new.GetPrimAtPath(path+'/parallel_shape')
            self.assertTrue(np.array_equal(self.UsdGeom.Mesh(visual).GetPointsAttr().Get(),
                                           self.UsdGeom.Mesh(old).GetPointsAttr().Get()))
            self.assertTrue(np.array_equal(self.UsdGeom.Mesh(visual).GetPointsAttr().Get(),
                                           self.UsdGeom.Mesh(collider).GetPointsAttr().Get()))
            self.assertTrue(np.allclose(xf.GetLocalToWorldTransform(visual),
                                        xf.GetLocalToWorldTransform(collider), atol=1e-8))
            self.assertEqual(self.Physics.MeshCollisionAPI(collider).GetApproximationAttr().Get(), 'convexHull')
            self.assertEqual(self.UsdGeom.Imageable(collider).GetPurposeAttr().Get(), 'guide')
            self.assertFalse(self.new.GetPrimAtPath(path+'/collisions').IsActive())
            for p in self.Usd.PrimRange(self.new.GetPrimAtPath(path+'/visuals'), self.Usd.TraverseInstanceProxies()):
                self.assertFalse(p.HasAPI(self.Physics.CollisionAPI))
                self.assertFalse(p.HasAPI(self.Physics.RigidBodyAPI))

    def test_base_arm_camera_and_legacy_attributes_unchanged(self):
        legacy = GRIPPER_CONTROL_CFG
        excluded = ('/car_with_xarm/xarm_left_finger', '/car_with_xarm/xarm_right_finger',
                    *('/car_with_xarm/xarm_'+s+'_'+k for s in ('left','right') for k in ('inner_knuckle','outer_knuckle')),
                    *('/car_with_xarm/joints/'+n for n in (legacy.driver_joint_name,*legacy.follower_joint_names)))
        for old in self.old.Traverse():
            path = str(old.GetPath())
            if any(path==x or path.startswith(x+'/') for x in excluded): continue
            new = self.new.GetPrimAtPath(path)
            self.assertTrue(new.IsValid(),path)
            self.assertEqual(old.GetTypeName(),new.GetTypeName(),path)
            for attr in old.GetAttributes():
                self.assertEqual(str(attr.Get()),str(new.GetAttribute(attr.GetName()).Get()),path+'/'+attr.GetName())
            for rel in old.GetRelationships():
                self.assertEqual(rel.GetTargets(),new.GetRelationship(rel.GetName()).GetTargets(),path)


if __name__ == '__main__':
    unittest.main()
