"""纯 CPU 单测：参数化感知退化（N0–N3）确定性与防旁路泄漏。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.segmenter import DegradedSegmenter, OracleSegmenter
from mobile_manipulator.perception.sensor_degradation import (
    _derive_seed,
    degrade_depth_map,
    get_degradation_spec,
)


class TestSensorDegradationPipeline(unittest.TestCase):
    def test_degradation_n0_to_n3_determinism_and_non_bypass(self):
        h, w = 120, 160
        depth = np.full((h, w), 0.75, dtype=np.float32)
        depth[30:90, 50:110] = 0.62
        valid = np.ones((h, w), dtype=bool)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        t_mask = np.zeros((h, w), dtype=bool)
        t_mask[35:85, 55:105] = True
        o_mask = np.zeros((h, w), dtype=bool)
        o_mask[35:85, 20:45] = True

        # N0_clean 严格无退化
        sp0 = get_degradation_spec('N0_clean')
        d0, v0, m0 = degrade_depth_map(depth, valid, sp0.depth_cfg, rng=np.random.default_rng(1))
        self.assertFalse(m0['depth_degraded'])
        np.testing.assert_allclose(d0, depth)
        self.assertTrue(np.array_equal(v0, valid))

        # N1_moderate 退化深度且同种子可复现，不修改原数组
        sp1 = get_degradation_spec('N1_moderate')
        d1a, v1a, m1a = degrade_depth_map(depth, valid, sp1.depth_cfg, rng=np.random.default_rng(_derive_seed(101, 'k')))
        d1b, v1b, _ = degrade_depth_map(depth, valid, sp1.depth_cfg, rng=np.random.default_rng(_derive_seed(101, 'k')))
        self.assertTrue(m1a['depth_degraded'])
        np.testing.assert_array_equal(d1a, d1b)
        np.testing.assert_array_equal(v1a, v1b)
        self.assertGreater(float(np.abs(d1a[v1a] - depth[v1a]).mean()), 1e-4)

        # DegradedSegmenter(N2/N3) 与 OracleSegmenter(N0/N1) 行为隔离
        ora = OracleSegmenter(min_target_pixels=50).predict(
            rgb=rgb, target_class='can',
            context=dict(oracle_target_mask=t_mask, oracle_obstacle_mask=o_mask),
        )
        deg = DegradedSegmenter(condition_id='N3_moderate', seed=101, min_target_pixels=50).predict(
            rgb=rgb, target_class='can',
            context=dict(oracle_target_mask=t_mask, oracle_obstacle_mask=o_mask, trial_key='sc1::v1'),
        )
        self.assertEqual(int(ora.target_mask.sum()), int(t_mask.sum()))
        self.assertTrue(deg.segmentation_metadata['degradation_diag']['mask_degraded'])
        self.assertFalse(np.array_equal(ora.target_mask, deg.target_mask))

        # 源码静态审计：确认 mobile_baselines._execute_resolved_view 在退化模式下向 fusion.update 传入 online_frame
        src = (ROOT / 'mobile_manipulator' / 'tasks' / 'mobile_baselines.py').read_text(encoding='utf-8')
        self.assertIn('upd = fusion.update(online_frame, seg)', src)
        self.assertNotIn('upd = fusion.update(frame, seg)', src)
        self.assertIn('if k != spec.target_object and k in spec.active_objects', src)

    def test_executor_speed_profiles_consistency_and_traceability(self):
        from mobile_manipulator.tasks.mobile_baselines import EXECUTOR_SPEED_PROFILES

        d = EXECUTOR_SPEED_PROFILES['default']
        fs = EXECUTOR_SPEED_PROFILES['freespace_only']
        leg = EXECUTOR_SPEED_PROFILES['legacy_fast_all']
        # freespace_only 仅加速自由空间(view/transit)，接触段(approach/lift)与 default 严格相等
        self.assertEqual(fs['approach_arm_speed'], d['approach_arm_speed'])
        self.assertEqual(fs['lift_arm_speed'], d['lift_arm_speed'])
        self.assertGreater(fs['view_arm_speed'], d['view_arm_speed'])
        self.assertGreater(fs['transit_arm_speed'], d['transit_arm_speed'])
        self.assertEqual(fs['version_suffix'], '_freespace_only')
        # 历史兼容版本名与参数严格保留不可静默篡改
        self.assertEqual(leg['version_suffix'], '_fast_freespace')
        self.assertEqual(leg['approach_arm_speed'], 0.45)
        self.assertEqual(leg['lift_arm_speed'], 0.45)


if __name__ == '__main__':
    unittest.main(verbosity=2)
