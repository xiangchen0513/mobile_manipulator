"""Pure-CPU unit tests for exp04 executor direct-to-transit transition, failure taxonomy, and unique resume IDs."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    UsdCollisionValidator,
    build_observed_box_shape,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.mobile_baselines import (
    check_direct_to_transit_safe,
    classify_episode_failure_category,
)
from mobile_manipulator.tasks.rack_dev_scenarios import (
    AssetSlotCatalog,
    build_exp04_rack_dev_v01_scenarios,
    mirror_rack_dev_scenario,
)
from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD


class TestExp04ExecutorAndLogging(unittest.TestCase):
    def test_direct_to_transit_clear_and_blocked_fallback(self):
        cfg = get_scene_cfg('exp04_rack35')
        static_shapes = build_static_fixture_shapes(cfg)
        base_w = (0.32, 0.0, 0.0)
        q_view = np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64)
        # Typical canonical transit pose facing +X (same formula as GraspPlanner6D.plan)
        q_transit = np.array([0.0, np.deg2rad(-55.0), np.deg2rad(-60.0), 0.0, np.deg2rad(85.0), 0.0], dtype=np.float64)

        val_clear = UsdCollisionValidator.from_observed_scene(static_shapes, ())
        ok_clear, clr_clear, reason_clear = check_direct_to_transit_safe(
            q_view, q_transit, base_w, val_clear, pregrasp_opening_m=0.080,
        )
        self.assertTrue(ok_clear, f'Expected clear direct transition, got {reason_clear}')
        self.assertGreaterEqual(clr_clear, 0.008)

        # Place an observed obstacle directly in the wrist sweep space -> must reject and trigger home fallback
        blocking_obs = build_observed_box_shape('test_blocker', (0.62, -0.15, 0.55), (0.86, 0.15, 0.80))
        val_blocked = UsdCollisionValidator.from_observed_scene(static_shapes, (blocking_obs,))
        ok_blk, clr_blk, reason_blk = check_direct_to_transit_safe(
            q_view, q_transit, base_w, val_blocked, pregrasp_opening_m=0.080,
        )
        self.assertFalse(ok_blk)
        self.assertLess(clr_blk, 0.008)
        self.assertIn('external_collision_risk', reason_blk)

    def test_failure_category_taxonomy(self):
        self.assertEqual(
            classify_episode_failure_category(
                success=True, executed_grasp=True, physical_collision=False,
                failure_stage='PASS', forced_termination_reason=None,
                target_ever_found=True, final_num_planned=16,
            ),
            'success',
        )
        self.assertEqual(
            classify_episode_failure_category(
                success=False, executed_grasp=True, physical_collision=True,
                failure_stage='L6_lift_achieved', forced_termination_reason=None,
                target_ever_found=True, final_num_planned=16,
            ),
            'collision',
        )
        self.assertEqual(
            classify_episode_failure_category(
                success=False, executed_grasp=False, physical_collision=False,
                failure_stage='L0_target_not_found', forced_termination_reason='max_steps_fallback',
                target_ever_found=False, final_num_planned=0,
            ),
            'target_not_found',
        )
        self.assertEqual(
            classify_episode_failure_category(
                success=False, executed_grasp=False, physical_collision=False,
                failure_stage='no_feasible_grasp', forced_termination_reason=None,
                target_ever_found=True, final_num_planned=0,
            ),
            'no_candidates',
        )
        self.assertEqual(
            classify_episode_failure_category(
                success=False, executed_grasp=False, physical_collision=False,
                failure_stage='no_feasible_grasp', forced_termination_reason=None,
                target_ever_found=True, final_num_planned=16,
            ),
            'planning_rejected',
        )
        self.assertEqual(
            classify_episode_failure_category(
                success=False, executed_grasp=False, physical_collision=False,
                failure_stage='no_feasible_grasp', forced_termination_reason='max_steps_fallback',
                target_ever_found=True, final_num_planned=16,
            ),
            'budget_exhausted',
        )
        self.assertEqual(
            classify_episode_failure_category(
                success=False, executed_grasp=True, physical_collision=False,
                failure_stage='L5_contact_established', forced_termination_reason=None,
                target_ever_found=True, final_num_planned=16,
            ),
            'execution_failed',
        )

    def test_20_rack_dev_scenarios_integrity_and_catalog_decoupling(self):
        cfg = get_scene_cfg('exp04_rack35')
        self.assertEqual(cfg.rack_style, 'three_tier_warehouse')
        specs, metas = build_exp04_rack_dev_v01_scenarios(scene_name='exp04_rack35')
        self.assertEqual(len(specs), 20)
        self.assertEqual(len(metas), 20)
        # Ensure unique IDs, single target-class instance per task, inside shelf, non-overlapping
        seen_ids = set()
        from launch.experiments.exp04_rack_dev.grade_rack_dev_scenarios import check_layout_geometry
        for sp in specs:
            self.assertNotIn(sp.scenario_id, seen_ids)
            seen_ids.add(sp.scenario_id)
            self.assertEqual(sp.scene_name, 'exp04_rack35')
            self.assertIn(sp.target_object, sp.active_objects)
            # Target semantic class must appear exactly once among active objects
            cls_hits = [nm for nm in sp.active_objects if cfg.spec(nm).resolved_semantic_class == sp.target_class]
            self.assertEqual(cls_hits, [sp.target_object], f'Duplicate target class in {sp.scenario_id}: {cls_hits}')
            lay = check_layout_geometry(cfg, sp)
            self.assertTrue(lay['layout_ok'], f'Layout error in {sp.scenario_id}: {lay["layout_issues"]}')

        # Verify AssetSlotCatalog allows swapping object assets cleanly without altering layouts
        alt_cat = AssetSlotCatalog(
            catalog_name='alt_test',
            role_to_object={
                'bottle_primary': ('bottle_slim', 'bottle'),
                'bottle_alt': ('bottle', 'bottle'),
                'can_primary': ('can_wide', 'can'),
                'can_alt': ('can', 'can'),
                'box_primary': ('box_tall', 'box'),
                'box_alt': ('box', 'box'),
                'barrier_tall': ('barrier_tall', 'barrier'),
                'barrier_wide': ('barrier_wide', 'barrier'),
            },
        )
        alt_specs, _ = build_exp04_rack_dev_v01_scenarios(scene_name='exp04_rack35', catalog=alt_cat, task_codes=('01A',))
        self.assertEqual(alt_specs[0].target_object, 'bottle_slim')
        self.assertEqual(alt_specs[0].target_class, 'bottle')

        # Verify Y-mirror swaps oblique views and negates Y
        m = mirror_rack_dev_scenario(specs[0])
        self.assertAlmostEqual(m.active_objects['bottle'][1], -specs[0].active_objects['bottle'][1])
        self.assertEqual(m.view_sequence[0], 'SV_right_oblique')


if __name__ == '__main__':
    unittest.main(verbosity=2)
