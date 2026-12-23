"""论文场景的几何关系、旧 preset 兼容性及不可变配置检查；无需 Isaac。"""
import ast
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
import unittest

from mobile_manipulator.scene.scene_cfg import SCENE_NAMES, get_scene_cfg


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
        self.assertIn('experiment1_table50', SCENE_NAMES)
        self.assertNotIn('experiment2_shelf', SCENE_NAMES)
        root = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
        tree = ast.parse((root / 'launch/mobile_manipulator_gui.py').read_text())
        option = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument'
                      and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == '--scene')
        choices = next(k.value for k in option.keywords if k.arg == 'choices')
        self.assertIsInstance(choices, ast.Name)
        self.assertEqual(choices.id, 'SCENE_NAMES')


if __name__ == '__main__':
    unittest.main()
