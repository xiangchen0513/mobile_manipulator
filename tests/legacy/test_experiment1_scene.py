"""论文场景的几何关系、旧 preset 兼容性及不可变配置检查；无需 Isaac。"""
import contextlib
from dataclasses import FrozenInstanceError, asdict, replace
import io
import unittest

from mobile_manipulator.scene.catalog import PUBLIC_SCENE_NAMES, resolve_legacy_scene_cfg
from mobile_manipulator.scene.scene_cfg import SCENE_NAMES, get_scene_cfg
from mobile_manipulator.sim.gui_cli import build_gui_parser


class Experiment1SceneTests(unittest.TestCase):
    def setUp(self):
        self.cfg = get_scene_cfg('experiment1_table50')
        self.old = get_scene_cfg('occlusion40_wide')

    def test_table_surfaces_and_connected_legs(self):
        center = self.cfg.table_center[2]
        self.assertAlmostEqual(center, .49)
        self.assertAlmostEqual(center + self.cfg.tabletop_thickness / 2, .50)
        self.assertAlmostEqual(center - self.cfg.tabletop_thickness / 2, .48)
        self.assertAlmostEqual(self.cfg.table_height - self.cfg.tabletop_thickness, .48)
        self.assertEqual((self.cfg.table_depth, self.cfg.table_width), (.60, 1.60))

    def test_objects_follow_table_with_original_xy_and_clearance(self):
        self.assertEqual(self.cfg.target_position[:2], self.old.target_position[:2])
        self.assertEqual(self.cfg.occluder.position[:2], self.old.occluder.position[:2])
        self.assertAlmostEqual(self.cfg.target_position[2], .527)
        self.assertAlmostEqual(self.cfg.target_position[2] - self.cfg.target_size[2] / 2,
                               self.cfg.table_height + self.old.target_clearance)
        self.assertAlmostEqual(self.cfg.occluder.position[2], .56)
        self.assertAlmostEqual(self.cfg.occluder.position[2] - self.cfg.occluder.size[2] / 2, .50)

    def test_only_requested_geometry_changes_and_old_presets_remain(self):
        expected = asdict(self.old)
        expected.update(table_height=.50, tabletop_thickness=.02)
        expected['occluder']['position'] = (.95, .04, .56)
        actual = asdict(self.cfg)
        # 浮点 .50 + .12/2 可能不是字面值 .56 的同一二进制值。
        self.assertAlmostEqual(actual['occluder']['position'][2], expected['occluder']['position'][2])
        actual['occluder']['position'] = expected['occluder']['position']
        self.assertEqual(actual, expected)
        for name in ('tabletop40', 'occlusion40', 'tabletop40_wide', 'occlusion40_wide'):
            old = get_scene_cfg(name)
            self.assertEqual((old.table_height, old.tabletop_thickness), (.40, .04))
            self.assertAlmostEqual(old.table_center[2], .38)
            self.assertAlmostEqual(old.target_position[2], .427)
            if old.occluder:
                self.assertEqual(old.occluder.position, (.95, .04, .46))

    def test_configuration_is_independent_and_immutable(self):
        other = get_scene_cfg('experiment1_table50')
        self.assertIsNot(self.cfg, other)
        self.assertIsNot(self.cfg.occluder, self.old.occluder)
        with self.assertRaises(FrozenInstanceError):
            self.cfg.table_height = .60
        changed = replace(self.cfg, occluder=replace(self.cfg.occluder, size=(.1, .2, .3)))
        self.assertEqual(self.old.occluder.size, (.045, .08, .12))
        self.assertEqual(other.occluder.size, self.old.occluder.size)
        self.assertNotEqual(changed.occluder.size, other.occluder.size)
        self.assertEqual(self.cfg.entity_roles, self.old.entity_roles)

    def test_gui_scene_choice_uses_registered_names(self):
        # 历史预设保留隔离回读能力，不再作为正式 GUI 公开场景暴露
        self.assertEqual(SCENE_NAMES, PUBLIC_SCENE_NAMES)
        self.assertEqual(SCENE_NAMES, ('empty', 'open_table_50', 'constrained_shelf_35'))
        self.assertNotIn('experiment1_table50', SCENE_NAMES)
        self.assertNotIn('experiment2_shelf', SCENE_NAMES)
        self.assertEqual(asdict(resolve_legacy_scene_cfg('experiment1_table50')), asdict(self.cfg))

        parser = build_gui_parser()
        for pub_name in SCENE_NAMES:
            self.assertEqual(parser.parse_args(['--scene', pub_name]).scene, pub_name)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            parser.parse_args(['--scene', 'experiment1_table50'])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
