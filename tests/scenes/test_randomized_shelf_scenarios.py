"""纯 CPU 单测：可复现随机货架开发场景生成器与 JSON 序列化往返。"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.tasks.randomized_shelf_scenarios import (
    RandomShelfGenConfig,
    check_scenario_target_class_uniqueness,
    generate_randomized_shelf_scenarios,
    load_randomized_scenarios_json,
    save_randomized_scenarios_json,
)


class TestRandomizedShelfScenarios(unittest.TestCase):
    def test_randomized_shelf_generator_determinism_and_roundtrip(self):
        cfg = RandomShelfGenConfig(
            scene_name='exp04_rack35_mixed',
            seed=4242,
            num_scenarios=12,
            max_attempts=300,
            enforce_unique_target_class=True,
        )
        sc1, m1, st1 = generate_randomized_shelf_scenarios(cfg)
        sc2, m2, _ = generate_randomized_shelf_scenarios(cfg)
        self.assertEqual(len(sc1), 12)
        self.assertEqual([s.scenario_id for s in sc1], [s.scenario_id for s in sc2])
        self.assertEqual([s.active_objects for s in sc1], [s.active_objects for s in sc2])
        self.assertTrue(all(m.min_neighbor_gap_mm >= 17.5 for m in m1))
        self.assertTrue(all(m.dataset_split == 'dev_random_v02_single_class' for m in m1))
        # 单目标类别唯一性严格校验
        for sc, mt in zip(sc1, m1):
            is_u, same_n = check_scenario_target_class_uniqueness(sc)
            self.assertTrue(is_u, f'Same-class neighbor leaked: {sc.scenario_id} -> {same_n}')
            self.assertEqual(mt.same_class_neighbors, ())
            self.assertEqual(mt.target_class_multiplicity, 'single_instance')

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / 'rand_test.json'
            save_randomized_scenarios_json(fp, sc1, m1, st1)
            sc_l, m_l, _ = load_randomized_scenarios_json(fp)
            self.assertEqual([s.scenario_id for s in sc_l], [s.scenario_id for s in sc1])
            self.assertEqual([m.layout_family for m in m_l], [m.layout_family for m in m1])
            self.assertTrue(all(m.target_class_multiplicity == 'single_instance' for m in m_l))

    def test_v01_manifests_marked_multi_instance_on_load_without_modifying_files(self):
        p_mix = ROOT / 'mobile_manipulator' / 'tasks' / 'random_shelf_dev_v01_mixed36.json'
        p_ycb = ROOT / 'mobile_manipulator' / 'tasks' / 'random_shelf_dev_v01_ycb36.json'
        if p_mix.exists():
            _, mm, _ = load_randomized_scenarios_json(p_mix)
            n_multi = sum(1 for m in mm if m.target_class_multiplicity == 'multi_instance')
            self.assertEqual(n_multi, 20)
        if p_ycb.exists():
            _, my, _ = load_randomized_scenarios_json(p_ycb)
            n_multi_y = sum(1 for m in my if m.target_class_multiplicity == 'multi_instance')
            self.assertEqual(n_multi_y, 10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
