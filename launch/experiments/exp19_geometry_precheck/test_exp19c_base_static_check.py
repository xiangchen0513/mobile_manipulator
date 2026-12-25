#!/usr/bin/env python3
"""exp19C 显式底盘静态补查、单调否决与边缘带复算定向 CPU 测试（python3 -O 安全，零 exp18 耦合）。"""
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

import run_exp19_geometry_precheck as exp19a
import run_exp19c_base_static_check as exp19c


class TestExp19CBaseStaticCheck(unittest.TestCase):
    """验证 exp19C 隔离性、拒绝覆写、底盘 6 形状静检、单调否决与 95 次边缘带复算。"""

    def test_01_strict_zero_exp18_imports_or_reads(self) -> None:
        src = (EXP19_LAUNCH / "run_exp19c_base_static_check.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("exp18", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("exp18", (node.module or "").lower())
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "exp18_sync_observation" in node.value or "20261224_154500" in node.value:
                    self.fail(f"Forbidden exp18 reference: {node.value!r}")

    def test_02_refuses_to_overwrite_existing_nonempty_output_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exp19c_guard_") as td:
            d = Path(td)
            (d / "existing.txt").write_text("frozen\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp19c.run_exp19c_audit(d)

    def test_03_full_exp19c_audit_end_to_end_and_monotonicity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exp19c_run_") as td:
            out_dir = Path(td) / "fresh_exp19c"
            res = exp19c.run_exp19c_audit(out_dir)
            # 校验刚生成的 manifest.sha256
            self.assertTrue(exp19a.verify_sha256_manifest(out_dir / "manifest.sha256")["ok"])

            rep = res["report_19c"]
            self.assertFalse(rep["eligible_for_physical_submission"])
            self.assertTrue(rep["fixed_base_pose_only"])
            self.assertTrue(rep["public_verifier_unchanged"])

            probe = rep["reproduced_base_cube_probe"]
            self.assertAlmostEqual(probe["exact_base_cube_obb_sep_mm"], -5.834, delta=0.02)
            self.assertAlmostEqual(probe["exact_170_sphere_min_clearance_mm"], 5.6834, delta=0.02)
            self.assertEqual(probe["full_20mm_grid_negative_voxels"], 8)

            by_id = {s["scenario_id"]: s for s in rep["scenarios"]}
            # S1: 底盘 Cube 原核验误放 -> 显式底盘补查否决为 CONFIRMED_CONFLICT，6 个形状全部参与
            s1 = by_id["S1_base_exact_cube_known_static__require_sensor"]
            self.assertEqual(s1["original_verifier"]["overall_status"], "LIMITED_OFFLINE_PASS")
            self.assertEqual(s1["merged_verdict"]["merged_status"], "CONFIRMED_CONFLICT")
            self.assertFalse(s1["merged_verdict"]["merged_allow_offline_pregrasp_pass"])
            self.assertEqual(s1["explicit_base_static_check"]["n_base_shapes_checked"], 6)
            self.assertTrue(all(r["participated_in_base_static_check"] for r in s1["explicit_base_static_check"]["per_shape_participation"]))
            # 轮子 OBB 保守性显式注明
            wheel_rows = [r for r in s1["explicit_base_static_check"]["per_shape_participation"] if r["usd_type"] == "Cylinder"]
            self.assertEqual(len(wheel_rows), 4)
            self.assertTrue(all("31.71" in r["conservatism_note"] for r in wheel_rows))

            # S2a/b/c: 图外已知静态障碍穿底盘全部被否决为 CONFIRMED_CONFLICT，且真实 B2 保留未知项
            for sid in (
                "S2a_oob_known_static_hit_base__clean_static_declared",
                "S2b_oob_known_static_hit_base__clean_require_sensor",
                "S2c_oob_known_static_hit_base__real_b2_require_sensor",
            ):
                self.assertEqual(by_id[sid]["merged_verdict"]["merged_status"], "CONFIRMED_CONFLICT")
            self.assertIn(
                "in_bounds_unknown_voxels",
                by_id["S2c_oob_known_static_hit_base__real_b2_require_sensor"]["merged_verdict"]["merged_evidence_subcategories"],
            )

            # S3 后臂阳性、S4a 远离阴性（不提升）、S5 仅 ESDF 未解决、S6 未建模零泄漏、S7 0038 保留未知、S8 INPUT_INVALID 不提升
            self.assertEqual(by_id["S3_oob_known_static_hit_rear_arm__require_sensor"]["merged_verdict"]["merged_status"], "CONFIRMED_CONFLICT")
            self.assertEqual(by_id["S4a_oob_known_static_far_away__clean_require_sensor"]["merged_verdict"]["merged_status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["merged_verdict"]["merged_status"], "LIMITED_OFFLINE_PASS")
            self.assertEqual(by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["unresolved_gap_tag"], "UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE")
            self.assertEqual(
                by_id["S6a_eval_only_unmodeled_hit_base__clean_require_sensor"]["online_input_sha256"],
                by_id["S4a_oob_known_static_far_away__clean_require_sensor"]["online_input_sha256"],
            )
            self.assertEqual(by_id["S6a_eval_only_unmodeled_hit_base__clean_require_sensor"]["merged_verdict"]["merged_status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(by_id["S7a_real_0038_b2_61wp__require_sensor"]["merged_verdict"]["merged_status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(by_id["S7b_real_0038_b2_61wp__static_declared"]["merged_verdict"]["merged_status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(by_id["S8_input_invalid_monotonicity_guard"]["merged_verdict"]["merged_status"], "INPUT_INVALID")

            # 边缘带复算精确数值
            ba = res["boundary_audit"]
            self.assertEqual(ba["n_continuous_samples"], 152)
            self.assertEqual(ba["n_total_sphere_checks"], 25840)
            self.assertEqual(ba["union_out_of_bounds_checks"], 13859)
            self.assertEqual(ba["distinct_out_of_bounds_spheres"], 102)
            self.assertEqual(ba["edge_shell_difference"]["n_checks_in_5mm_shell"], 95)
            self.assertTrue(ba["edge_shell_difference"]["all_95_checks_also_exceed_physical_box_with_raw_sphere"])
            self.assertEqual(ba["definition_1_interpolation_domain_center_physical_sphere"]["center_oob"], 13574)
            self.assertEqual(ba["definition_2_unified_physical_box"]["center_oob"], 13479)


if __name__ == "__main__":
    unittest.main(verbosity=2)
