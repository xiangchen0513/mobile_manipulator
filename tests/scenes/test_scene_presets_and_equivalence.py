"""场景重构等价性、正式场景主入口与历史兼容回归测试（纯 CPU，零 Isaac 依赖）。"""
from __future__ import annotations

import dataclasses
import importlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.scene.scene_cfg import (
    FORMAL_SCENE_ALIASES,
    FORMAL_SCENE_IDS,
    LEGACY_SCENE_NAMES,
    SCENE_NAMES,
    SCENE_PRESET_REGISTRY,
    build_constrained_shelf_scene_cfg,
    build_open_table_scene_cfg,
    get_scene_cfg,
    get_scene_preset_info,
    list_scene_presets,
    render_scene_presets_markdown,
)

BASELINE_PATH = (
    ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/scene_and_tasks_baseline.json'
)


def _j(x):
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _j(dataclasses.asdict(x))
    return str(x)


class TestFormalScenePresetsAndEquivalence(unittest.TestCase):
    def test_formal_aliases_and_parameterized_builders(self) -> None:
        self.assertEqual(FORMAL_SCENE_IDS, ('exp04_table50_mixed', 'exp04_rack35_mixed'))
        self.assertIsNone(get_scene_cfg('empty'))

        t_alias = get_scene_cfg('open_table_50')
        t_canon = get_scene_cfg('exp04_table50_mixed')
        t_built = build_open_table_scene_cfg()
        self.assertEqual(t_alias, t_canon)
        self.assertEqual(t_built, t_canon)
        self.assertEqual(t_built.rack_style, 'open_table')
        self.assertAlmostEqual(t_built.shelf_floor_height, 0.50)

        s_alias = get_scene_cfg('constrained_shelf_35')
        s_canon = get_scene_cfg('exp04_rack35_mixed')
        s_built = build_constrained_shelf_scene_cfg()
        self.assertEqual(s_alias, s_canon)
        self.assertEqual(s_built, s_canon)
        self.assertEqual(s_built.rack_style, 'three_tier_warehouse')
        self.assertAlmostEqual(s_built.shelf_floor_height, 0.50)
        self.assertAlmostEqual(s_built.shelf_clearance_m, 0.35)

        # Asset pack & clearance variants match existing presets field-for-field
        self.assertEqual(build_open_table_scene_cfg(asset_pack='ycb'), get_scene_cfg('exp04_table50_ycb'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='ycb'), get_scene_cfg('exp04_rack35_ycb'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='ycb'), get_scene_cfg('exp04_rack30_ycb'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='builtin'), get_scene_cfg('exp04_rack35'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='builtin'), get_scene_cfg('exp04_rack30'))

        # Custom geometry parameterization works cleanly
        custom = build_constrained_shelf_scene_cfg(clearance_m=0.32, asset_pack='mixed', include_side_walls=False)
        self.assertAlmostEqual(custom.shelf_clearance_m, 0.32)
        self.assertFalse(custom.include_side_walls)

        with self.assertRaises(ValueError):
            get_scene_cfg('nonexistent_scene_xyz')

    def test_registry_covers_all_22_presets_uniquely(self) -> None:
        reg_ids = [p.scene_id for p in SCENE_PRESET_REGISTRY]
        self.assertEqual(len(reg_ids), len(set(reg_ids)))
        self.assertEqual(set(reg_ids), set(SCENE_NAMES))
        self.assertEqual(len(list_scene_presets(status='formal')), 2)
        self.assertEqual(len(list_scene_presets(status='debug')), 1)
        self.assertEqual(len(list_scene_presets(status='active_variant')), 5)
        self.assertEqual(len(list_scene_presets(status='legacy')), len(LEGACY_SCENE_NAMES))
        self.assertEqual(get_scene_preset_info('open_table_50').scene_id, 'exp04_table50_mixed')
        self.assertEqual(get_scene_preset_info('constrained_shelf_35').scene_id, 'exp04_rack35_mixed')
        md = render_scene_presets_markdown()
        for name in SCENE_NAMES:
            self.assertIn(f'`{name}`', md)

    def test_legacy_shims_preserve_identity(self) -> None:
        from mobile_manipulator.scene import multi_object_scene as mos_old
        from mobile_manipulator.scene.legacy import multi_object_scene as mos_new
        from mobile_manipulator.scene import object_specs
        from mobile_manipulator.scene import unified_shelf_scene as uss

        self.assertIs(mos_old, mos_new)
        self.assertIs(mos_old.SceneObjectSpec, object_specs.SceneObjectSpec)
        self.assertIs(uss.SceneObjectSpec, object_specs.SceneObjectSpec)
        self.assertIs(uss.ShelfObjectSpec, object_specs.ShelfObjectSpec)

        # Verify task legacy shims point directly to canonical legacy modules
        for mod_name in ('ground_truth_grasp', 'ground_truth_grasp_rgbd', 'occlusion_scene', 'visual_grasp'):
            old_m = importlib.import_module(f'mobile_manipulator.tasks.{mod_name}')
            new_m = importlib.import_module(f'mobile_manipulator.tasks.legacy.{mod_name}')
            self.assertIs(old_m, new_m)

    def test_all_22_scenes_and_benchmark_scenarios_match_pre_refactor_baseline(self) -> None:
        if not BASELINE_PATH.exists():
            self.skipTest('Pre-refactor scene baseline not present')
        base = json.loads(BASELINE_PATH.read_text(encoding='utf-8'))
        self.assertEqual(list(SCENE_NAMES), base['scene_names'])

        for name in SCENE_NAMES:
            with self.subTest(scene=name):
                cfg = get_scene_cfg(name)
                if cfg is None:
                    self.assertIsNone(base['scenes'][name])
                    continue
                entry = dict(
                    cfg_class=type(cfg).__name__,
                    cfg_dict=_j(cfg),
                    entity_roles=_j(cfg.entity_roles),
                    target_path=getattr(cfg, 'target_path', None),
                    table_center=_j(getattr(cfg, 'table_center', None)),
                    target_position=_j(getattr(cfg, 'target_position', None)),
                    static_box_specs=_j(cfg.static_box_specs()) if hasattr(cfg, 'static_box_specs') else None,
                    table_front_edge_x=getattr(cfg, 'table_front_edge_x', None),
                )
                if hasattr(cfg, 'objects'):
                    entry['objects_summary'] = [
                        dict(
                            name=o.name,
                            prim_path=o.prim_path,
                            shape=o.shape,
                            size=list(o.size),
                            mass=o.mass,
                            park_pos=list(o.park_pos),
                            is_obstacle=o.is_obstacle,
                            semantic_class=getattr(o, 'resolved_semantic_class', None),
                            usd_path=getattr(o, 'usd_path', None),
                            asset_source=getattr(o, 'asset_source', 'builtin'),
                        )
                        for o in cfg.objects
                    ]
                self.assertEqual(entry, base['scenes'][name])

        # Verify benchmark scenarios (S1-S7, M2D, sealed H1-H4, rack_dev 20, C01-C10, randomized JSONs)
        from mobile_manipulator.tasks import shelf_scenarios as ss
        from mobile_manipulator.tasks import rack_dev_scenarios as rds
        from mobile_manipulator.tasks.randomized_shelf_scenarios import load_randomized_scenarios_json
        from launch.experiments.exp04_batch1_diag import batch1_scenarios as b1

        self.assertEqual(_j(ss.SHELF_VIEWPOINTS_Q_RAD), base['scenarios']['shelf_viewpoints'])
        self.assertEqual(_j(ss.build_m2c_s1_s7_scenarios()), base['scenarios']['m2c_s1_s7'])
        self.assertEqual(_j(ss.build_m2d_benchmark_scenarios()), base['scenarios']['m2d_benchmark'])
        self.assertEqual(_j(ss.build_m2d_heldout_unseen_scenarios()), base['scenarios']['m2d_heldout_h1_h4'])
        self.assertEqual(_j(rds.build_exp04_rack_dev_v01_scenarios()), base['scenarios']['rack_dev_v01'])
        self.assertEqual(_j(b1.build_batch1_conditions()), base['scenarios']['batch1_conditions'])
        self.assertEqual(
            _j(b1.build_mug_manual_existence_probes((1.04, 0.0, 0.54), 0.0)),
            base['scenarios']['batch1_mug_probes'],
        )
        for jf, expected in base['scenarios']['randomized_jsons'].items():
            sc, _, hdr = load_randomized_scenarios_json(ROOT / 'mobile_manipulator/tasks/data' / jf)
            sc_sym, _, _ = load_randomized_scenarios_json(ROOT / 'mobile_manipulator/tasks' / jf)
            self.assertEqual(_j(sc), expected['scenarios'])
            self.assertEqual(_j(sc_sym), expected['scenarios'])
            self.assertEqual(_j(hdr), expected['header'])


if __name__ == '__main__':
    unittest.main()
