"""纯 CPU 单测：可复现随机货架开发场景生成器与 JSON 序列化往返。"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.tasks.randomized_shelf_scenarios import (
    RandomShelfGenConfig,
    generate_randomized_shelf_scenarios,
    load_randomized_scenarios_json,
    save_randomized_scenarios_json,
)


class TestRandomizedShelfScenarios(unittest.TestCase):
    def test_randomized_shelf_generator_determinism_and_roundtrip(self):
        cfg = RandomShelfGenConfig(
            scene_name='exp04_rack35_mixed',
            seed=4242,
            num_scenarios=8,
            max_attempts=200,
        )
        sc1, m1, st1 = generate_randomized_shelf_scenarios(cfg)
        sc2, m2, _ = generate_randomized_shelf_scenarios(cfg)
        self.assertEqual(len(sc1), 8)
        self.assertEqual([s.scenario_id for s in sc1], [s.scenario_id for s in sc2])
        self.assertEqual([s.active_objects for s in sc1], [s.active_objects for s in sc2])
        self.assertTrue(all(m.min_neighbor_gap_mm >= 17.5 for m in m1))
        self.assertTrue(all(m.dataset_split == 'dev_random_v01' for m in m1))

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / 'rand_test.json'
            save_randomized_scenarios_json(fp, sc1, m1, st1)
            sc_l, m_l, _ = load_randomized_scenarios_json(fp)
            self.assertEqual([s.scenario_id for s in sc_l], [s.scenario_id for s in sc1])
            self.assertEqual([m.layout_family for m in m_l], [m.layout_family for m in m1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
