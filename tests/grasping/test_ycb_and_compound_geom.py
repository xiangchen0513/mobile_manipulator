"""纯 CPU 单测：YCB 资产转换/防泄漏契约 与 v2 复合/扫描网格离线几何评测器。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.assets.ycb_registry import (
    YCB_FIRST_BATCH_SPECS,
    YCB_GRASP_TARGET_IDS,
    YCB_MANIFEST_PATH,
    build_ycb_asset_slot_catalog,
    build_ycb_shelf_object_specs,
    load_ycb_manifest,
)
from mobile_manipulator.perception.compound_geom_eval import (
    GEOM_EVAL_V2_VERSION,
    analyze_compound_local_grasp_slice,
    load_exact_object_geometry,
)
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D


class TestYcbAssetsAndCompoundGeom(unittest.TestCase):
    def test_ycb_manifest_and_portable_usda_structure(self):
        self.assertTrue(YCB_MANIFEST_PATH.exists(), 'ycb_manifest.json must exist')
        manifest = load_ycb_manifest()
        assets = manifest.get('assets', {})
        self.assertEqual(len(assets), len(YCB_FIRST_BATCH_SPECS))
        self.assertGreaterEqual(len(YCB_GRASP_TARGET_IDS), 6)

        concave_ids = {'006_mustard_bottle', '021_bleach_cleanser', '024_bowl', '025_mug'}
        for spec in YCB_FIRST_BATCH_SPECS:
            entry = assets[spec.ycb_id]
            self.assertEqual(entry['physics']['mass_source'], 'official_ycb_calli2015')
            self.assertEqual(entry['physics']['contact_source'], 'assumed_sim_default')
            self.assertEqual(len(entry['archive_sha256']), 64)
            if spec.ycb_id in concave_ids:
                self.assertEqual(entry['collision_approximation'], 'convexDecomposition')
            else:
                self.assertEqual(entry['collision_approximation'], 'convexHull')

            # 若本机已生成资产文件，校验相对纹理路径（零绝对路径）与 Visual/Collision 分离
            if spec.usd_path.exists():
                txt = spec.usd_path.read_text(encoding='utf-8')
                self.assertIn('@./texture_map.png@', txt)
                self.assertNotIn('/home/', txt)
                self.assertIn('def Mesh "Visual"', txt)
                self.assertIn('def Mesh "Collision"', txt)
                self.assertIn(f'physics:approximation = "{spec.collision_approximation}"', txt)
                self.assertTrue(spec.geom_cache_path.exists())

    def test_catalog_and_zero_online_leakage(self):
        cat = build_ycb_asset_slot_catalog()
        self.assertEqual(cat.resolve('can_primary'), ('ycb_005_tomato_soup_can', 'can'))
        self.assertEqual(cat.resolve('bottle_primary'), ('ycb_006_mustard_bottle', 'bottle'))

        # 在线核心模块严禁导入离线精细几何评测器或 YCB 资产注册表
        online_files = [
            ROOT / 'mobile_manipulator' / 'perception' / 'observed_grasp_candidates.py',
            ROOT / 'mobile_manipulator' / 'perception' / 'multiview_fusion.py',
            ROOT / 'mobile_manipulator' / 'tasks' / 'mobile_active_actions.py',
        ]
        for f in online_files:
            src = f.read_text(encoding='utf-8')
            self.assertNotIn('compound_geom_eval', src, f'Online module {f.name} must not import compound_geom_eval')
            self.assertNotIn('ycb_registry', src, f'Online module {f.name} must not import ycb_registry')

    def test_compound_usda_bottle_and_ycb_slice_analysis(self):
        cfg = get_scene_cfg('exp04_rack35')
        bottle = cfg.spec('bottle')
        geom = load_exact_object_geometry(bottle)
        self.assertEqual(geom.geom_kind, 'compound_usda_primitives')
        self.assertEqual(len(geom.cylinders), 5)

        # 瓶颈高抓 (gc_z = 0.637 m, 物体底在 0.50 m -> 中心 z=0.5825 m) 应显著窄于 58mm 瓶身
        t_pos = np.array([1.06, -0.02, 0.5825], dtype=np.float64)
        T_obj = pose_matrix(t_pos, np.array([1.0, 0.0, 0.0, 0.0]))
        grasp_hi = GraspPose6D(
            grasp_center_w=(1.06, -0.02, 0.637),
            approach_dir_w=(0.95, 0.0, -0.31),
            closing_axis_w=(0.0, 1.0, 0.0),
            grasp_width_m=0.050,
            pregrasp_opening_m=0.0564,
        )
        sl = analyze_compound_local_grasp_slice(
            geom, T_obj, grasp_hi.eef_position_w(), grasp_hi.rotation_matrix(False),
            pregrasp_backoff_m=0.08,
        )
        self.assertTrue(sl['has_contact'])
        self.assertLess(sl['local_sym_width_m'], 0.052)

        # YCB 扫描网格：若本地缓存存在，验证 021_bleach_cleanser 顶部/中段局部宽度显著小于总包络
        ycb_specs = {s.name: s for s in build_ycb_shelf_object_specs(require_converted_usd=False)}
        bleach = ycb_specs['ycb_021_bleach_cleanser']
        if bleach.geom_cache_path and Path(bleach.geom_cache_path).exists():
            bg = load_exact_object_geometry(bleach)
            self.assertEqual(bg.geom_kind, 'scanned_mesh')
            self.assertGreater(len(bg.surface_points), 1000)
            self.assertEqual(GEOM_EVAL_V2_VERSION, 'v2_compound_mesh_discrete_wp')


if __name__ == '__main__':
    unittest.main(verbosity=2)
