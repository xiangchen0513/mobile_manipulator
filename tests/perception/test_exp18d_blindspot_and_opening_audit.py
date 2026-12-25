#!/usr/bin/env python3
"""exp18D 定向验证测试（python3 -O -B 可执行，纯 CPU 离线，零 exp19 与零真值补图耦合）。"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXP18_LAUNCH = ROOT / "launch/experiments/exp18_sync_observation"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP18_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP18_LAUNCH))

import run_exp18d_blindspot_and_opening_audit as exp18d_mod


class TestExp18DBlindspotAndOpeningAudit(unittest.TestCase):
    def test_01_strict_zero_exp19_and_zero_sim_gt_usage(self) -> None:
        src = (EXP18_LAUNCH / "run_exp18d_blindspot_and_opening_audit.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        doc_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    doc_nodes.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("exp19", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("exp19", (node.module or "").lower())
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
                if node.value in ("reads_exp19_data", "imports_exp19_code", "reads_posthoc_sim_gt"):
                    continue
                self.assertNotIn("exp19", node.value.lower())
                self.assertNotIn("posthoc_only_sim_gt", node.value.lower())

    def test_02_refuses_overwrite_nonempty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "existing.txt").write_text("do not overwrite\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp18d_mod.run_exp18d_audit(d)

    def test_03_end_to_end_audit_invariants_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "exp18d_tmp"
            res = exp18d_mod.run_exp18d_audit(out_dir)
            chk = exp18d_mod.verify_sha256_manifest(out_dir / "manifest.sha256")
            self.assertTrue(chk["ok"])

            cov = json.loads((out_dir / "18d_trajectory_coverage_and_spheres.json").read_text(encoding="utf-8"))
            rep = json.loads((out_dir / "18d_reprojection_blindspot_audit.json").read_text(encoding="utf-8"))
            op = json.loads((out_dir / "18d_gripper_opening_scan.json").read_text(encoding="utf-8"))
            err = json.loads((out_dir / "18d_r4_errata_and_machine_facts.json").read_text(encoding="utf-8"))

            self.assertFalse(cov["eligible_for_physical_submission"])
            self.assertFalse(rep["eligible_for_physical_submission"])
            self.assertFalse(op["eligible_for_physical_submission"])
            self.assertFalse(op["execution_command_generated"])

            # 1) 对照 Codex 四条轨迹整组自由计数
            by_cid = {r["candidate_id"]: r for r in cov["codex_cross_check_verified"]["all_4_trajectories_all_free_summary"]}
            self.assertEqual(by_cid["edgegrasp_std_0030"]["fingers_all_free_samples_1v_to_2v"], [0, 117])
            self.assertEqual(by_cid["edgegrasp_std_0035"]["fingers_all_free_samples_1v_to_2v"], [0, 32])
            self.assertEqual(by_cid["edgegrasp_std_0025"]["fingers_all_free_samples_1v_to_2v"], [0, 102])
            self.assertEqual(by_cid["edgegrasp_std_0037"]["fingers_all_free_samples_1v_to_2v"], [0, 87])
            for row in by_cid.values():
                self.assertEqual(row["wrist_all_free_samples_1v_to_2v"], [0, 0])

            # 2) 球 137 退化样本 (84-86) 必现且定位唯一正距离高估体素 (29, 38, 28)
            reg = rep["sphere_137_samples_84_86_regression"]
            self.assertEqual(reg["samples_affected"], [84, 85, 86])
            self.assertEqual(reg["single_degraded_voxel_ijk"], [29, 38, 28])
            self.assertIn("positive_overestimate", reg["single_degraded_voxel_detail"]["b2_2v_inconsistent_subtypes"])
            self.assertFalse(reg["nearest_nonpos_was_observed_in_1v"])

            # 3) 代表性相交体素覆盖起点 0、中段 84-86、终点 167
            rep_s = {r["sample_idx"] for r in rep["representative_voxels_fixed_rule"]}
            for req_s in (0, 84, 85, 86, 167):
                self.assertIn(req_s, rep_s)

            # 4) 开度扫描步长 <= 2 mm，含两端，未曾核验，不能放行
            self.assertFalse(op["prior_pipeline_opening_transition_verified"])
            self.assertLessEqual(op["fixed_pose_context"]["step_interval_mm"], 2.0)
            self.assertAlmostEqual(op["scan_rows"][0]["opening_mm"], 88.0, places=2)
            self.assertAlmostEqual(op["scan_rows"][-1]["opening_mm"], 61.77, places=2)
            self.assertFalse(op["summary_across_scan"]["opening_transition_can_be_cleared_offline"])

            # 5) 勘误机器事实
            self.assertAlmostEqual(err["machine_min_comfort_margin_deg"], 3.161, places=3)
            self.assertEqual(err["launch_count_total"], 2)
            self.assertEqual(err["completed_episodes"], 1)
            self.assertEqual(err["max_arm_segment_steps_actual"], 1091)

            # 6) 两张图均存在且非空
            self.assertTrue((out_dir / "viz/exp18d_part_along_trajectory_coverage.png").stat().st_size > 10000)
            self.assertTrue((out_dir / "viz/exp18d_reprojection_blindspot_diagnosis.png").stat().st_size > 10000)


if __name__ == "__main__":
    unittest.main()
