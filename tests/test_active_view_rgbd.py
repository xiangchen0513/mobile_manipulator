"""只覆盖 RL-2 新增纯感知计算，不启动 Isaac。"""
import unittest
import numpy as np
from mobile_manipulator.perception.rgbd import (
    PerceptionConfig, perceive, backproject, transform_points, VoxelAccumulator, describe_points)


class RGBDTests(unittest.TestCase):
    def test_rgb_hsv_and_invalid_depth(self):
        rgb = np.zeros((10, 12, 3), np.uint8)
        rgb[1:5, 1:5] = [220, 25, 15]
        rgb[5:9, 7:11] = [20, 60, 180]
        rgb[0, 0] = [255, 0, 0]  # isolated noise removed
        depth = np.ones((10, 12), dtype=np.float32)
        depth[1, 1] = np.nan; depth[2, 2] = 0
        result = perceive(rgb, depth, np.eye(3), np.eye(4), PerceptionConfig())
        self.assertEqual(result['target']['visible_pixels'], 16)
        self.assertEqual(result['target']['valid_depth_pixels'], 14)
        self.assertEqual(result['obstacle']['visible_pixels'], 16)
        self.assertTrue(result['target']['valid'])
        self.assertAlmostEqual(result['target']['valid_depth_ratio'], 14/16)
        self.assertFalse(perceive(np.zeros_like(rgb), depth, np.eye(3), np.eye(4))['target']['valid'])

    def test_optical_z_and_column_transform(self):
        depth = np.array([[2., 2.], [np.inf, -1.]])
        K = np.array([[2., 0, .5], [0, 4., .5], [0, 0, 1.]])
        p = backproject(depth, K, np.ones((2, 2), bool))
        np.testing.assert_allclose(p, [[-.5, -.25, 2], [.5, -.25, 2]])
        T = np.array([[0., -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        np.testing.assert_allclose(transform_points(p, T), [[1.25, 1.5, 5], [1.25, 2.5, 5]])
        self.assertNotEqual(np.linalg.norm(p[0]), p[0, 2])  # Z is not range

    def test_path_checks_intermediate_states_and_reports_rejection(self):
        from types import SimpleNamespace
        from mobile_manipulator.tasks.active_view.path_check import FixedScenePathCheck, PathRejected
        checker = FixedScenePathCheck.__new__(FixedScenePathCheck)
        checker.cfg = SimpleNamespace(speed_rad_s=.35, path_sample_rad=.1,
                                      clearance_m=.03, self_clearance_m=.005)
        checker.runtime = SimpleNamespace(arm_joint_limits=[[-2., 2.]]*6, arm_velocity_limits=[1.]*6)
        checker.robot_shapes = [dict(path='robot', body='xarm_link4', local_min=[-.1]*3, local_max=[.1]*3)]
        checker.scene_shapes = [dict(path='obstacle', body=None, local_min=[-.1]*3, local_max=[.1]*3)]
        def bodies(q):
            T = np.eye(4); T[0, 3] = q[0]
            return {'xarm_link4': T}
        checker.bodies = bodies
        with self.assertRaises(PathRejected) as raised:
            checker.check([-1., 0, 0, 0, 0, 0], [1., 0, 0, 0, 0, 0])
        self.assertEqual(raised.exception.report['samples'], 21)
        self.assertLess(raised.exception.report['external_clearance_lower_bound_m'], 0)
        # Both endpoints clear, but the middle crosses the obstacle.
        checker.check([-1., 0, 0, 0, 0, 0], [-.8, 0, 0, 0, 0, 0])

    def test_voxels_frames_and_generation(self):
        acc = VoxelAccumulator(.005)
        first = acc.add([[.001, .001, .001], [.002, .002, .002]], view_id='V0', generation=0)
        self.assertEqual(first['cumulative_voxels'], 1)
        np.testing.assert_allclose(acc.points, [[.0015]*3])
        second = acc.add([[.001, .001, .001], [.01, 0, 0]], view_id='V1', generation=0)
        self.assertEqual(second['new_voxels'], 1)
        self.assertEqual(second['visited'], ['V0', 'V1'])
        self.assertTrue(describe_points(acc.points)['valid'])
        reset = acc.add([], view_id='V0', generation=1)
        self.assertEqual(reset['cumulative_voxels'], 0)
        self.assertEqual(reset['visited'], ['V0'])
        self.assertFalse(describe_points(acc.points)['valid'])
        with self.assertRaises(ValueError):
            acc.add([[0, 0, 0]], view_id='old', generation=0)


if __name__ == '__main__':
    unittest.main()
