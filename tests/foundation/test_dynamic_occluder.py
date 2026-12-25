"""动态蓝块的配置、双物体 reset、live OBB 与 GPU 注册定向检查；不启动 Isaac。"""
import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from mobile_manipulator.scene.collision_geometry import world_box, clearance
from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRoleResolver
from mobile_manipulator.scene.scene_cfg import SCENE_NAMES, TabletopSceneCfg, get_scene_cfg


ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())


def source_class(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]


class Body:
    def __init__(self, path, position):
        self.cfg = SimpleNamespace(prim_path=path)
        default = torch.tensor([[*position, 1., 0., 0., 0., *([0.] * 6)]])
        self.data = SimpleNamespace(default_root_state=default, root_state_w=default.clone())
        self.writes = 0
        self.resets = 0
        self.updates = []

    def write_root_state_to_sim(self, state):
        self.writes += 1
        self.data.root_state_w = state.clone()

    def reset(self):
        self.resets += 1

    def update(self, dt):
        self.updates.append(dt)


class DynamicOccluderTests(unittest.TestCase):
    def scene(self, name='experiment1_table50'):
        cls = source_class('mobile_manipulator/scene/legacy/tabletop_scene.py', 'TabletopScene',
                           {'__package__': 'mobile_manipulator.scene.legacy'})
        scene = cls.__new__(cls)
        scene.cfg = cfg = get_scene_cfg(name)
        scene.target = Body(cfg.target_path, cfg.target_position) if cfg else None
        scene.occluder = Body(cfg.occluder.path, cfg.occluder.spawn_position) if cfg and cfg.occluder else None
        return scene

    def test_presets_keep_layout_and_object_roles(self):
        for name in SCENE_NAMES:
            cfg = get_scene_cfg(name)
            if not isinstance(cfg, TabletopSceneCfg) or cfg.occluder is None:
                continue
            with self.subTest(scene=name):
                blue = cfg.occluder
                self.assertEqual(blue.size, (.045, .08, .12))
                self.assertEqual(blue.position[:2], (.95, .04))
                self.assertEqual(cfg.target_position[:2], (1., 0.))
                self.assertEqual(blue.diffuse_color, (.08, .25, .65))
                self.assertAlmostEqual(blue.mass, .216)
                self.assertAlmostEqual(blue.spawn_position[2] - blue.size[2]/2,
                                       cfg.table_height + .002)
                policy = ContactPolicy(EntityRoleResolver.for_scene(cfg))
                for robot in ('xarm_link6', 'xarm_left_finger', 'base_footprint'):
                    result = policy.evaluate([f'/World/Robot/{robot}/collisions', blue.path+'/geometry/mesh'])
                    self.assertFalse(result.shared_stop or result.base_filter)
                    self.assertEqual(result.task_event, 'robot_object_contact')
                self.assertTrue(policy.evaluate(['/World/Robot/xarm_link6/collisions',
                                                 cfg.table_path+'/Top/geometry/mesh']).shared_stop)

    def test_reset_restores_both_poses_and_six_velocities_without_mutating_defaults(self):
        scene = self.scene()
        for obj in (scene.target, scene.occluder):
            obj.data.root_state_w[:] = 3.
        scene.reset()
        for obj in (scene.target, scene.occluder):
            torch.testing.assert_close(obj.data.root_state_w, obj.data.default_root_state)
            self.assertEqual(torch.count_nonzero(obj.data.root_state_w[:, 7:]), 0)
            self.assertEqual((obj.writes, obj.resets, obj.updates), (1, 1, [0.]))

    def test_update_never_restores_moved_body_and_obb_follows_translation_and_rotation(self):
        scene = self.scene()
        blue = scene.occluder
        blue.data.root_state_w[0, :3] = torch.tensor([.95, .20, .56])
        blue.data.root_state_w[0, 3:7] = torch.tensor([2**-.5, 0., 0., 2**-.5])
        before = blue.data.root_state_w.clone()
        scene.update(1/120)
        torch.testing.assert_close(blue.data.root_state_w, before)
        self.assertEqual(blue.writes, 0)
        shape = dict(body='Occluder', local_min=[-.0225, -.04, -.06],
                     local_max=[.0225, .04, .06], enabled=True, group=None,
                     path='/World/Scene/Occluder/geometry/mesh')
        poses = scene.collision_body_poses()
        center, rotation, _ = world_box(shape, poses)
        np.testing.assert_allclose(center, [.95, .20, .56], atol=1e-6)
        np.testing.assert_allclose(rotation[:, 0], [0., 1., 0.], atol=1e-6)
        robot = dict(body=None, local_min=[.94, -.05, .55], local_max=[.96, -.03, .57],
                     enabled=True, group='arm', path='/World/Robot/xarm_link6/collisions')
        far = clearance([robot, shape], poses, obstacles=('Occluder',))['clearance_lower_bound_m']
        blue.data.root_state_w[0, 1] = .04
        near = clearance([robot, shape], scene.collision_body_poses(),
                         obstacles=('Occluder',))['clearance_lower_bound_m']
        self.assertGreater(far - near, .1)

    def test_empty_and_no_occluder_lifecycle(self):
        for name in ('empty', 'tabletop40', 'tabletop40_wide'):
            scene = self.scene(name)
            scene.reset()
            scene.update(.01)
            self.assertNotIn('Occluder', scene.collision_body_poses())

    def test_gpu_registers_both_dynamic_objects_as_sensor_and_body_filter(self):
        cfg = get_scene_cfg('experiment1_table50')
        shapes = [dict(enabled=True, body=path.rsplit('/', 1)[-1], body_path=path,
                       group=None, path=path+'/geometry/mesh')
                  for path in (cfg.target_path, cfg.occluder.path)]
        calls = []
        view = SimpleNamespace(set_subspace_roots=lambda p: None,
            create_rigid_contact_view=lambda sensors, filters, **kw: calls.append((sensors, filters)))
        cls = source_class('mobile_manipulator/scene/gpu_contact_reports.py', 'GpuContactReports',
            dict(defaultdict=defaultdict, collect_collision_geometry=lambda stage: shapes,
                 EntityRoleResolver=EntityRoleResolver, MAX_CONTACT_POINTS=512,
                 tensors=SimpleNamespace(create_simulation_view=lambda backend: view),
                 UsdUtils=SimpleNamespace(StageCache=SimpleNamespace(Get=lambda: SimpleNamespace(
                     GetId=lambda stage: SimpleNamespace(ToLongInt=lambda: 1))))))
        adapter = cls(None, SimpleNamespace(body_names=['xarm_link6']), [],
                      roles=EntityRoleResolver.for_scene(cfg))
        for path in (cfg.target_path, cfg.occluder.path):
            self.assertIn(path, calls[0][0])
            self.assertTrue(all(path in filters for filters in calls[0][1]))
            self.assertEqual(adapter.filter_colliders[path], path+'/geometry/mesh')


if __name__ == '__main__':
    unittest.main()
