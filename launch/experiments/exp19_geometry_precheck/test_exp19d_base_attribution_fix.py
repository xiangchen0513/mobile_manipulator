#!/usr/bin/env python3
"""exp19D 定向验证测试（python3 -O -B 可执行，严格零 exp18 耦合）。"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
EXP19_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP19_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP19_LAUNCH))

import run_exp19_geometry_precheck as exp19a_mod
import run_exp19d_base_attribution_fix as exp19d_mod


class TestExp19DBaseAttributionFix(unittest.TestCase):
    def test_01_strict_zero_exp18_imports_or_reads(self) -> None:
        src = (EXP19_LAUNCH / "run_exp19d_base_attribution_fix.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("exp18", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("exp18", (node.module or "").lower())
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"') or stripped.startswith("'"):
                continue
            if "exp18_isolation_declared" in stripped or "exp18_data" in stripped or "exp18_code" in stripped:
                continue
            self.assertNotIn("exp18_sync_observation", stripped)

    def test_02_refuses_overwrite_nonempty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "existing.txt").write_text("keep\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp19d_mod.run_exp19d_audit(d)

    def test_03_full_quadrant_and_regression_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "exp19d_tmp"
            res = exp19d_mod.run_exp19d_audit(out_dir)
            chk = exp19a_mod.verify_sha256_manifest(out_dir / "manifest.sha256")
            self.assertTrue(chk["ok"])

            rep = json.loads((out_dir / "19d_base_attribution_fix_report.json").read_text(encoding="utf-8"))
            self.assertFalse(rep["eligible_for_physical_submission"])
            self.assertTrue(rep["public_verifier_unchanged"])
            self.assertTrue(rep["arm_pose_invariance_verified"]["base_external_identical_for_no_ext_hit_q0_vs_q_ce"])
            self.assertTrue(rep["arm_pose_invariance_verified"]["base_external_identical_for_yes_ext_hit_q0_vs_q_ce"])

            q_by_id = {c["case_id"]: c for c in rep["quadrant_matrix_2x2_and_controls"]}
            r_by_id = {c["case_id"]: c for c in rep["original_13_scenarios_regression"]}

            # Q00: 无外碰 × 无自碰
            q00 = q_by_id["Q00_no_ext_hit__no_self_hit__q0_clean_static_declared"]
            self.assertTrue(q00["new_exp19d"]["separated_check"]["base_external"]["base_external_ok"])
            self.assertTrue(q00["new_exp19d"]["separated_check"]["arm_self"]["arm_self_ok"])
            self.assertEqual(q00["new_exp19d"]["separated_check"]["combined_veto"]["veto_sources"], [])

            # Q01: Codex 反例 -> 旧函数误归因，新函数保持总拒绝但仅归因 self_collision，零底盘外部违规
            q01 = q_by_id["Q01_no_ext_hit__yes_self_hit__codex_ce_clean_static_declared"]
            self.assertFalse(q01["old_exp19c"]["base_static_ok"])
            self.assertIn("base_static_fixture_collision", q01["old_exp19c"]["merged_conflict_categories"])
            self.assertTrue(q01["new_exp19d"]["separated_check"]["base_external"]["base_external_ok"])
            self.assertEqual(q01["new_exp19d"]["separated_check"]["base_external"]["base_external_violation_count"], 0)
            self.assertAlmostEqual(
                q01["new_exp19d"]["separated_check"]["base_external"]["min_base_external_clearance_mm"],
                312.977,
                places=2,
            )
            self.assertFalse(q01["new_exp19d"]["separated_check"]["arm_self"]["arm_self_ok"])
            self.assertLess(q01["new_exp19d"]["separated_check"]["arm_self"]["min_self_clearance_mm"], -20.0)
            self.assertEqual(q01["new_exp19d"]["merged_verdict"]["merged_status"], "CONFIRMED_CONFLICT")
            self.assertIn("self_collision", q01["new_exp19d"]["merged_verdict"]["merged_conflict_categories"])
            self.assertNotIn(
                "base_static_fixture_collision",
                q01["new_exp19d"]["merged_verdict"]["merged_conflict_categories"],
            )

            # Q10: 有外碰 × 无自碰
            q10 = q_by_id["Q10_yes_ext_hit__no_self_hit__q0_oob_base_clean_static_declared"]
            self.assertFalse(q10["new_exp19d"]["separated_check"]["base_external"]["base_external_ok"])
            self.assertTrue(q10["new_exp19d"]["separated_check"]["arm_self"]["arm_self_ok"])
            self.assertEqual(
                q10["new_exp19d"]["separated_check"]["combined_veto"]["veto_sources"],
                ["base_external_static_collision"],
            )
            self.assertEqual(q10["new_exp19d"]["merged_verdict"]["merged_status"], "CONFIRMED_CONFLICT")

            # Q11: 有外碰 × 有自碰 -> 双来源同时保留
            q11 = q_by_id["Q11_yes_ext_hit__yes_self_hit__codex_ce_oob_base_clean_static_declared"]
            self.assertEqual(
                q11["new_exp19d"]["separated_check"]["combined_veto"]["veto_sources"],
                ["base_external_static_collision", "arm_self_collision"],
            )
            confs_11 = q11["new_exp19d"]["merged_verdict"]["merged_conflict_categories"]
            self.assertIn("base_static_fixture_collision", confs_11)
            self.assertIn("self_collision", confs_11)

            # 原 13 组核心回归点
            self.assertEqual(
                r_by_id["S1_base_exact_cube_known_static__require_sensor"]["new_exp19d"]["merged_verdict"]["merged_status"],
                "CONFIRMED_CONFLICT",
            )
            self.assertEqual(
                r_by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["unresolved_gap_tag"],
                "UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE",
            )
            self.assertEqual(
                r_by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["new_exp19d"]["separated_check"]["base_external"]["static_check_scope"],
                "no_static_fixtures_provided",
            )
            self.assertFalse(
                r_by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["new_exp19d"]["separated_check"]["base_external"]["covers_unknown_space"]
            )
            self.assertEqual(
                r_by_id["S6b_eval_only_unmodeled_hit_base__clean_static_declared"]["unresolved_gap_tag"],
                "UNRESOLVED_UNMODELED_OOB_NO_OMNIDIRECTIONAL_SENSOR",
            )
            self.assertEqual(
                r_by_id["S8_input_invalid_monotonicity_guard"]["new_exp19d"]["merged_verdict"]["merged_status"],
                "INPUT_INVALID",
            )
            self.assertEqual(
                r_by_id["S8b_input_invalid_priority_even_under_self_and_base_conflict"]["new_exp19d"]["merged_verdict"]["merged_status"],
                "INPUT_INVALID",
            )


if __name__ == "__main__":
    unittest.main()
