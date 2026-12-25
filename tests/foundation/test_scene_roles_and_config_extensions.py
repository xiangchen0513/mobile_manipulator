"""基础平台补充离线单测：按场景类型检查语义角色 + 显式核验相机配置新增字段 extra_data_types。

设计目的（配合 exp11 第二轮验收补强）：
- 不修改历史 tests/foundation/test_contact_policy.py、test_dynamic_occluder.py 或 test_configuration.py，
  也不删除旧断言、不重写历史 tests/data/configuration_before_yaml.json 快照；
- 以独立补测形式：
  1) 覆盖全部 22 个 SCENE_NAMES（及正式别名 open_table_50 / constrained_shelf_35），按实际场景配置类型
     （None / TabletopSceneCfg / MultiObjectTableSceneCfg / UnifiedShelfSceneCfg）逐项验证 EntityRoleResolver
     与 ContactPolicy 语义角色及未知实体 fail-closed 行为；
  2) 显式核验 WristCameraConfig.extra_data_types 新增字段及其默认值，同时证明剔除该新增字段后其余所有
     配置项、类型与签名与历史快照 configuration_before_yaml.json 100% 一致（零意外漂移）。
"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
import sys
import unittest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config.camera_cfg import (
    CAMERA_PROFILE_NAMES,
    WRIST_CAMERA_CFG,
    get_wrist_camera_config,
)
from mobile_manipulator.scene.constrained_shelf import ConstrainedShelfSceneCfg
from mobile_manipulator.scene.contact_policy import ContactPolicy, EntityRole, EntityRoleResolver
from mobile_manipulator.scene.legacy.multi_object_scene import MultiObjectTableSceneCfg
from mobile_manipulator.scene.legacy.presets import TabletopSceneCfg
from mobile_manipulator.scene.open_table import OpenTableSceneCfg
from mobile_manipulator.scene.scene_cfg import (
    HISTORICAL_ALL_SCENE_NAMES,
    SCENE_NAMES,
    get_scene_cfg,
)
from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
from tests.foundation.test_configuration import snapshot

ARM = '/World/Robot/xarm_link6/collisions'
FINGER = '/World/Robot/xarm_left_finger/collisions'
BASE = '/World/Robot/base_footprint/collisions'
GROUND = '/World/Ground/collisionPlane'
UNKNOWN = '/World/Scene/UnregisteredObstacle/geometry'


class SceneRolesByConfigTypeTests(unittest.TestCase):
    def test_all_22_presets_and_formal_aliases_by_scene_type(self) -> None:
        all_names = list(dict.fromkeys([*SCENE_NAMES, *HISTORICAL_ALL_SCENE_NAMES]))
        for name in all_names:
            with self.subTest(scene=name):
                cfg = get_scene_cfg(name)
                resolver = EntityRoleResolver.for_scene(cfg)
                policy = ContactPolicy(resolver)

                # Robot & ground invariants across every scene type
                self.assertEqual(resolver.resolve(ARM).role, EntityRole.ROBOT)
                self.assertEqual(resolver.resolve(GROUND).role, EntityRole.GROUND)
                # Unknown entity must fail closed (shared_stop for arm, base_filter for base)
                self.assertEqual(resolver.resolve(UNKNOWN).role, EntityRole.UNKNOWN)
                self.assertTrue(policy.evaluate((ARM, UNKNOWN)).shared_stop)
                self.assertTrue(policy.evaluate((BASE, UNKNOWN)).base_filter)

                if cfg is None:
                    self.assertEqual(resolver.resolve('/World/Scene/Target/geometry').role, EntityRole.UNKNOWN)
                    continue

                if isinstance(cfg, TabletopSceneCfg):
                    self.assertEqual(resolver.resolve(cfg.table_path + '/Top/geometry').role, EntityRole.FIXTURE)
                    self.assertEqual(resolver.resolve(cfg.target_path + '/geometry').role, EntityRole.OBJECT)
                    self.assertTrue(policy.evaluate((ARM, cfg.table_path + '/Top/geometry')).shared_stop)
                    self.assertFalse(policy.evaluate((FINGER, cfg.target_path + '/geometry')).shared_stop)
                    if cfg.occluder is not None:
                        self.assertEqual(resolver.resolve(cfg.occluder.path + '/geometry').role, EntityRole.OBJECT)
                        self.assertFalse(policy.evaluate((ARM, cfg.occluder.path + '/geometry')).shared_stop)
                elif isinstance(cfg, MultiObjectTableSceneCfg):
                    self.assertEqual(resolver.resolve(cfg.table_path + '/Top/geometry').role, EntityRole.FIXTURE)
                    self.assertTrue(policy.evaluate((ARM, cfg.table_path + '/Top/geometry')).shared_stop)
                    if cfg.shelf_clearance_m is not None:
                        self.assertEqual(resolver.resolve('/World/Scene/ShelfTop/geometry').role, EntityRole.FIXTURE)
                        self.assertTrue(policy.evaluate((ARM, '/World/Scene/ShelfTop/geometry')).shared_stop)
                    self.assertGreater(len(cfg.objects), 0)
                    for obj in cfg.objects:
                        self.assertEqual(resolver.resolve(obj.prim_path + '/geometry').role, EntityRole.OBJECT)
                        self.assertFalse(policy.evaluate((FINGER, obj.prim_path + '/geometry')).shared_stop)
                elif isinstance(cfg, (OpenTableSceneCfg, ConstrainedShelfSceneCfg, UnifiedShelfSceneCfg)):
                    self.assertEqual(resolver.resolve(cfg.table_path + '/Floor/geometry').role, EntityRole.FIXTURE)
                    self.assertTrue(policy.evaluate((ARM, cfg.table_path + '/Floor/geometry')).shared_stop)
                    self.assertGreater(len(cfg.objects), 0)
                    for obj in cfg.objects:
                        self.assertEqual(resolver.resolve(obj.prim_path + '/geometry').role, EntityRole.OBJECT)
                        self.assertFalse(policy.evaluate((FINGER, obj.prim_path + '/geometry')).shared_stop)
                else:
                    self.fail(f'Unexpected scene config class for {name!r}: {type(cfg).__name__}')


class CameraConfigExtensionAuditTests(unittest.TestCase):
    def test_extra_data_types_extension_is_sole_difference_from_pre_migration_snapshot(self) -> None:
        # 1) Explicit validation of the added WristCameraConfig.extra_data_types field
        self.assertEqual(WRIST_CAMERA_CFG.extra_data_types, ())
        for profile in CAMERA_PROFILE_NAMES:
            for preview in (None, False, True):
                cfg = get_wrist_camera_config(profile, preview)
                self.assertEqual(cfg.extra_data_types, ())
        custom = dataclasses.replace(WRIST_CAMERA_CFG, extra_data_types=('instance_segmentation_fast',))
        self.assertEqual(custom.extra_data_types, ('instance_segmentation_fast',))

        # 2) Strip ONLY extra_data_types from snapshot() and confirm 100% match with legacy fixture
        expected = json.loads((ROOT / 'tests' / 'data' / 'configuration_before_yaml.json').read_text(encoding='utf-8'))
        cur = copy.deepcopy(snapshot())

        self.assertEqual(set(cur.keys()), set(expected.keys()))
        # Confirm extra_data_types is present in WRIST_CAMERA_CFG and all 9 camera_factory entries
        stripped_keys: list[str] = []
        for key in ('camera_cfg.WRIST_CAMERA_CFG',) + tuple(
            f'camera_factory.{p}.{pv}' for p in CAMERA_PROFILE_NAMES for pv in (None, False, True)
        ):
            self.assertIn('extra_data_types', cur[key])
            self.assertEqual(cur[key].pop('extra_data_types'), 'tuple:()')
            stripped_keys.append(key)

        sig_key = 'camera_cfg.WristCameraConfig.signature'
        expected_suffix = ", extra_data_types: tuple[str, ...] = ()) -> None"
        self.assertIn(expected_suffix, cur[sig_key])
        cur[sig_key] = cur[sig_key].replace(expected_suffix, ') -> None', 1)
        stripped_keys.append(sig_key)

        self.assertEqual(len(stripped_keys), 11)
        self.assertEqual(cur, expected, msg='Unexpected config drift beyond WristCameraConfig.extra_data_types!')


if __name__ == '__main__':
    unittest.main()
