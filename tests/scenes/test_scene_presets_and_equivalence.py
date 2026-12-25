"""场景收敛等价性、两类正式场景主入口与历史回读兼容回归测试（纯 CPU，零 Isaac 依赖）。"""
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

from mobile_manipulator.scene.constrained_shelf import ConstrainedShelfSceneCfg
from mobile_manipulator.scene.open_table import OpenTableSceneCfg
from mobile_manipulator.scene.scene_cfg import (
    FORMAL_SCENE_NAMES,
    HISTORICAL_ALL_SCENE_NAMES,
    LEGACY_SCENE_NAMES,
    PUBLIC_SCENE_NAMES,
    SCENE_NAMES,
    SCENE_PRESET_REGISTRY,
    build_constrained_shelf_scene_cfg,
    build_open_table_scene_cfg,
    get_formal_scene_cfg,
    get_scene_cfg,
    get_scene_preset_info,
    list_scene_presets,
    render_scene_presets_markdown,
    resolve_legacy_scene_cfg,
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
    def test_public_scene_list_converged_to_two_formal_plus_empty(self) -> None:
        self.assertEqual(FORMAL_SCENE_NAMES, ('open_table_50', 'constrained_shelf_35'))
        self.assertEqual(PUBLIC_SCENE_NAMES, ('empty', 'open_table_50', 'constrained_shelf_35'))
        self.assertEqual(SCENE_NAMES, PUBLIC_SCENE_NAMES)
        self.assertIsNone(get_formal_scene_cfg('empty'))
        self.assertIsNone(get_scene_cfg('empty'))

        t_formal = get_formal_scene_cfg('open_table_50')
        t_alias = get_scene_cfg('exp04_table50_mixed')
        t_built = build_open_table_scene_cfg()
        self.assertIsInstance(t_formal, OpenTableSceneCfg)
        self.assertEqual(t_formal, t_alias)
        self.assertEqual(t_built, t_formal)
        self.assertEqual(t_built.rack_style, 'open_table')
        self.assertAlmostEqual(t_built.support_height_m, 0.50)
        self.assertEqual(len(t_built.static_box_specs()), 5)
        self.assertEqual(len(t_built.objects), 20)

        s_formal = get_formal_scene_cfg('constrained_shelf_35')
        s_alias = get_scene_cfg('exp04_rack35_mixed')
        s_built = build_constrained_shelf_scene_cfg()
        self.assertIsInstance(s_formal, ConstrainedShelfSceneCfg)
        self.assertEqual(s_formal, s_alias)
        self.assertEqual(s_built, s_formal)
        self.assertEqual(s_built.rack_style, 'three_tier_warehouse')
        self.assertAlmostEqual(s_built.support_height_m, 0.50)
        self.assertAlmostEqual(s_built.clearance_m, 0.35)
        self.assertAlmostEqual(s_built.front_edge_x_m, 0.90)
        self.assertEqual(len(s_built.static_box_specs()), 37)
        self.assertEqual(len(s_built.objects), 20)

        # 参数化变体与历史别名等价
        self.assertEqual(build_open_table_scene_cfg(asset_pack='ycb'), resolve_legacy_scene_cfg('exp04_table50_ycb'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='ycb'), resolve_legacy_scene_cfg('exp04_rack35_ycb'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='ycb'), resolve_legacy_scene_cfg('exp04_rack30_ycb'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='builtin'), resolve_legacy_scene_cfg('exp04_rack35'))
        self.assertEqual(build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='builtin'), resolve_legacy_scene_cfg('exp04_rack30'))

        # get_formal_scene_cfg 严格拒绝历史名与未知值
        for bad in ('tabletop40', 'occlusion40', 'exp04_rack35', 'nonexistent_scene_xyz'):
            with self.assertRaises(ValueError):
                get_formal_scene_cfg(bad)
        with self.assertRaises(ValueError):
            get_scene_cfg('nonexistent_scene_xyz')

    def test_registry_and_markdown_cover_formal_and_historical_audit(self) -> None:
        reg_ids = [p.scene_id for p in SCENE_PRESET_REGISTRY]
        self.assertEqual(len(reg_ids), len(set(reg_ids)))
        self.assertEqual([p.scene_id for p in list_scene_presets()], ['open_table_50', 'constrained_shelf_35', 'empty'])
        self.assertEqual(len(list_scene_presets(status='formal')), 2)
        self.assertEqual(len(list_scene_presets(status='debug')), 1)
        self.assertEqual(len(list_scene_presets(status='historical_variant')), 5)
        self.assertEqual(len(list_scene_presets(status='legacy')), len(LEGACY_SCENE_NAMES))
        self.assertEqual(get_scene_preset_info('open_table_50').scene_id, 'open_table_50')
        self.assertEqual(get_scene_preset_info('exp04_table50_mixed').scene_id, 'open_table_50')
        self.assertEqual(get_scene_preset_info('constrained_shelf_35').scene_id, 'constrained_shelf_35')
        self.assertEqual(get_scene_preset_info('exp04_rack35_mixed').scene_id, 'constrained_shelf_35')
        md = render_scene_presets_markdown()
        for name in ('open_table_50', 'constrained_shelf_35', 'empty'):
            self.assertIn(f'`{name}`', md)

    def test_retired_m0_shims_removed_and_kept_shims_preserve_identity(self) -> None:
        # 四个已退役顶层任务转发与 tabletop_scene 顶层转发已物理移除
        for retired in (
            'mobile_manipulator.tasks.ground_truth_grasp',
            'mobile_manipulator.tasks.ground_truth_grasp_rgbd',
            'mobile_manipulator.tasks.occlusion_scene',
            'mobile_manipulator.tasks.visual_grasp',
            'mobile_manipulator.scene.tabletop_scene',
        ):
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(retired)

        # 冻结 exp03a/03b 与 tasks/scenarios 兼容入口维持单一对象身份
        from mobile_manipulator.scene import multi_object_scene as mos_old
        from mobile_manipulator.scene.legacy import multi_object_scene as mos_new
        from mobile_manipulator.scene import object_specs
        from mobile_manipulator.scene import unified_shelf_scene as uss
        from mobile_manipulator.scene.shared.assets import BUILTIN_OBJECT_SPECS

        self.assertIs(mos_old, mos_new)
        self.assertIs(mos_old.SceneObjectSpec, object_specs.SceneObjectSpec)
        self.assertIs(uss.SceneObjectSpec, object_specs.SceneObjectSpec)
        self.assertIs(uss.ShelfObjectSpec, object_specs.ShelfObjectSpec)
        self.assertIs(uss.EXP03C_DEFAULT_OBJECTS, BUILTIN_OBJECT_SPECS)

        for mod_name in ('shelf_scenarios', 'rack_dev_scenarios', 'randomized_shelf_scenarios'):
            old_m = importlib.import_module(f'mobile_manipulator.tasks.{mod_name}')
            new_m = importlib.import_module(f'mobile_manipulator.tasks.scenarios.{mod_name}')
            self.assertIs(old_m, new_m)

    def test_all_22_historical_scenes_geometry_objects_roles_match_pre_refactor_baseline(self) -> None:
        if not BASELINE_PATH.exists():
            self.skipTest('Pre-refactor scene baseline not present')
        base = json.loads(BASELINE_PATH.read_text(encoding='utf-8'))
        self.assertEqual(list(HISTORICAL_ALL_SCENE_NAMES), base['scene_names'])

        for name in HISTORICAL_ALL_SCENE_NAMES:
            with self.subTest(scene=name):
                cfg = get_scene_cfg(name)
                b_entry = base['scenes'][name]
                if cfg is None:
                    self.assertIsNone(b_entry)
                    continue
                self.assertEqual(_j(cfg.entity_roles), b_entry['entity_roles'])
                self.assertEqual(getattr(cfg, 'target_path', None), b_entry['target_path'])
                self.assertEqual(_j(getattr(cfg, 'table_center', None)), b_entry['table_center'])
                self.assertEqual(_j(getattr(cfg, 'target_position', None)), b_entry['target_position'])
                self.assertEqual(
                    _j(cfg.static_box_specs()) if hasattr(cfg, 'static_box_specs') else None,
                    b_entry['static_box_specs'],
                )
                self.assertEqual(getattr(cfg, 'table_front_edge_x', None), b_entry['table_front_edge_x'])
                if hasattr(cfg, 'objects'):
                    got_objs = [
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
                    self.assertEqual(got_objs, b_entry['objects_summary'])

        # 验证全部基准与随机任务布局（含 C01–C10、开发与封存 H1–H4 身份）与重构前逐字段一致
        from mobile_manipulator.tasks.scenarios import shelf_scenarios as ss
        from mobile_manipulator.tasks.scenarios import rack_dev_scenarios as rds
        from mobile_manipulator.tasks.scenarios.randomized_shelf_scenarios import load_randomized_scenarios_json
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
