"""B1 定向检查；使用离线 USD Python 环境，无需启动 Isaac。"""
from pathlib import Path
import unittest
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from mobile_manipulator.scene.wheel_visuals import (
    MecanumWheelVisuals, WHEEL_NAMES, wheel_rates, center_planar_velocity)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
BODY = '/car_with_xarm/base_footprint'
POSITIONS = np.array([[.186,.239],[.186,-.239],[-.186,.239],[-.186,-.239]])


def wheel_paths(stage):
    cache = UsdGeom.XformCache()
    paths = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Cylinder) and prim.HasAPI(UsdPhysics.CollisionAPI):
            xy = np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation())[:2]
            for name, position in zip(WHEEL_NAMES, POSITIONS):
                if np.allclose(xy, position, atol=1e-5):
                    paths[name] = str(prim.GetPath())
    return paths


def physics_signature(stage):
    """包含原层级、物理 API/属性及碰撞几何，只排除本轮允许编辑的视觉分支。"""
    return {str(p.GetPath()): (p.GetTypeName(), p.IsActive(), p.GetAppliedSchemas(),
            {a.GetName(): str(a.Get()) for a in p.GetAttributes()},
            {r.GetName(): str(r.GetTargets()) for r in p.GetRelationships()})
            for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if not str(p.GetPath()).startswith(BODY+'/visuals')}


class WheelVisualTests(unittest.TestCase):
    def test_directions_and_superposition(self):
        for command, expected in [([0,0,0],[0,0,0,0]), ([1,0,0],[1,1,1,1]),
                ([-1,0,0],[-1,-1,-1,-1]), ([0,1,0],[-1,1,1,-1]),
                ([0,-1,0],[1,-1,-1,1]), ([0,0,1],[-.425,.425,-.425,.425]),
                ([0,0,-1],[.425,-.425,.425,-.425]),
                ([.1,.06,.2],[-.045,.245,.075,.125])]:
            with self.subTest(command=command):
                np.testing.assert_allclose(wheel_rates(command, POSITIONS, .0753), np.array(expected)/.0753, atol=1e-12)

    def test_com_to_center_and_yaw(self):
        state = np.zeros(13)
        state[3] = state[6] = np.sqrt(.5)  # yaw +90°
        state[7:10] = [.1,.2,0]
        state[12] = 1
        # COM 在矩形中心 world +X 0.1 m；中心速度为 (.1,.1)。
        np.testing.assert_allclose(center_planar_velocity(state, [.1,0,0], [0,0,0]), [.1,-.1,1], atol=1e-12)

    def test_stage_isolation_reset_and_legacy(self):
        for asset in ['description/parallel_gripper.usda', 'assets/mobile_manipulator_v02_collisionfix.usd']:
            with self.subTest(asset=asset):
                stage = Usd.Stage.Open(str(ROOT/asset))
                before = physics_signature(stage)
                cache = UsdGeom.XformCache()
                mesh_path = BODY+'/visuals/front_left_link/mesh'
                world_before = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(mesh_path))
                wheels = MecanumWheelVisuals(stage, wheel_paths(stage), root=BODY)
                cache.Clear()
                self.assertEqual(world_before, cache.GetLocalToWorldTransform(stage.GetPrimAtPath(mesh_path)))
                wheels.advance([.1,0,0], .1)
                np.testing.assert_allclose(wheels.angles, np.full(4,.01/.0753), atol=1e-8)
                self.assertNotEqual(wheels.ops[0].Get(), wheels.initial[0])
                self.assertEqual(before, physics_signature(stage))
                held = wheels.angles.copy()
                wheels.advance([1e-6,0,0], 10.)
                np.testing.assert_array_equal(held, wheels.angles)
                wheels.reset()
                np.testing.assert_array_equal(wheels.angles, np.zeros(4))
                for op, original in zip(wheels.ops, wheels.initial):
                    self.assertEqual(op.Get(), original)


if __name__ == '__main__':
    unittest.main()
