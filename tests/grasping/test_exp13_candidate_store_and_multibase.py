"""exp13 任务 13C 单元测试：候选库 ID/舍入/分支/翻转/PhysX 保护与多站位变换往返。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp13_refactor_regression.run_13c_multibase_and_store import (
    _check_candidate_store_stress,
    _check_synthetic_transform_roundtrip,
)


class Test13CCandidateStoreAndMultibase(unittest.TestCase):
    def test_synthetic_nonid_task_frame_and_se2_roundtrip(self) -> None:
        res = _check_synthetic_transform_roundtrip()
        self.assertTrue(res['passed'])
        self.assertLess(res['max_cam_world_task_world_point_err_m'], 1e-12)
        self.assertLess(res['max_se2_base_pos_roundtrip_m'], 1e-12)

    def test_candidate_store_collisions_rounding_branches_flips_and_physx_protection(self) -> None:
        res = _check_candidate_store_stress()
        self.assertTrue(res['passed'])
        self.assertTrue(res['cross_scene_same_local_id_blocked'])
        self.assertTrue(res['cross_method_same_local_id_blocked'])
        self.assertTrue(res['near_neighbor_rounding_collision_blocked'])
        self.assertTrue(res['physx_label_overwrite_by_non_physx_blocked'])
        self.assertGreater(res['upstream_generator_global_id_audit']['c02_vs_c10_offcenter_local_id_overlap_count'], 0)
        self.assertGreater(res['upstream_generator_global_id_audit']['c06_vs_c08_offcenter_local_id_overlap_count'], 0)
        self.assertGreater(res['upstream_generator_global_id_audit']['c02_vs_c08_edgegrasp_local_id_overlap_count'], 0)

    def test_candidate_store_identity_mutation_physx_isolation_and_exp06_compat(self) -> None:
        from launch.experiments.exp13_refactor_regression.run_13bc_gating_and_store_audit import (
            _audit_candidate_store_identity_and_legacy,
        )
        res = _audit_candidate_store_identity_and_legacy()
        self.assertTrue(res['all_passed'])
        self.assertEqual(len(res['identity_mutation_counterexamples']), 9)
        self.assertTrue(all(m['rejected'] for m in res['identity_mutation_counterexamples']))
        self.assertTrue(res['disallowed_flip_eval_rejected'])
        self.assertEqual(res['synthetic_physx_pass_isolation_in_memory']['default_query_physx_pass_count'], 0)
        self.assertEqual(res['synthetic_physx_pass_isolation_after_save_load']['default_query_physx_pass_count'], 0)
        self.assertEqual(res['synthetic_physx_pass_isolation_after_save_load']['reg_candidate_physx_pass_count'], 0)
        self.assertTrue(res['post_reload_mutation_rejected'])
        self.assertEqual(res['legacy_exp06_store_compat']['n_candidates'], 11545)
        self.assertEqual(res['legacy_exp06_store_compat']['n_evaluations'], 11557)


if __name__ == '__main__':
    unittest.main()
