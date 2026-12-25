#!/usr/bin/env python3
"""exp19_geometry_precheck 定向纯 CPU 回归测试（python3 -O 安全，零 exp18 依赖）。"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP19_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP19_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP19_LAUNCH))

import run_exp19_geometry_precheck as exp19


DEFAULT_OUT_DIR = ROOT / "generated/experiments/exp19_geometry_precheck/20261224_144000_exp19_geometry_precheck"


class TestExp19GeometryPrecheck(unittest.TestCase):
    """验证 19A/19B 几何计算精度、反例一致性、exp18 零耦合与归档完整性。"""

    def test_01_strict_zero_exp18_imports_or_reads(self) -> None:
        src = (EXP19_LAUNCH / "run_exp19_geometry_precheck.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("exp18", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                self.assertNotIn("exp18", mod)
        # 检查非注释字符串字面量中不含 exp18 路径引用（仅允许隔离声明键名 exp18_isolation_declared）
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                if "exp18_sync_observation" in val or "20261224_135500" in val or "20261224_130000" in val:
                    self.fail(f"Forbidden exp18 path literal detected: {val!r}")

    def test_02_exact_obb_intersection_volume_analytical(self) -> None:
        eye = np.eye(3, dtype=np.float64)
        # 相同单位盒 -> 体积 = 8 * 0.5^3 = 1.0
        b1 = (np.zeros(3), eye, np.array([0.5, 0.5, 0.5]))
        self.assertAlmostEqual(exp19.exact_obb_intersection_volume_m3(b1, b1), 1.0, places=9)
        # 平移交叠 [0.2, 0.5] x [-0.5, 0.5] x [-0.5, 0.5] -> 0.3 * 1.0 * 1.0 = 0.3
        b2 = (np.array([0.7, 0.0, 0.0]), eye, np.array([0.5, 0.5, 0.5]))
        self.assertAlmostEqual(exp19.exact_obb_intersection_volume_m3(b1, b2), 0.3, places=9)
        # 完全分离 -> 0.0
        b3 = (np.array([2.0, 0.0, 0.0]), eye, np.array([0.5, 0.5, 0.5]))
        self.assertEqual(exp19.exact_obb_intersection_volume_m3(b1, b3), 0.0)

    def test_03_19a_codex_probe_and_counterexamples_archived(self) -> None:
        self.assertTrue(DEFAULT_OUT_DIR.is_dir(), f"Missing archive dir: {DEFAULT_OUT_DIR}")
        manifest_res = exp19.verify_sha256_manifest(DEFAULT_OUT_DIR / "manifest.sha256")
        self.assertTrue(manifest_res["ok"])

        r19a = json.loads((DEFAULT_OUT_DIR / "19a_collision_sphere_fidelity.json").read_text(encoding="utf-8"))
        ce19a = json.loads((DEFAULT_OUT_DIR / "19a_miss_collision_counterexamples.json").read_text(encoding="utf-8"))

        self.assertFalse(r19a["eligible_for_physical_submission"])
        inv = r19a["sphere_model_inventory"]
        self.assertEqual(inv["total_active_robot_spheres"], 170)
        self.assertEqual(inv["excluded_disabled_attached_object_slots"], 27)
        self.assertEqual(len(inv["base_footprint_enabled_subshapes"]), 6)
        # 验证非手指 +2.0 mm vs 手指 0.0 mm 缓冲差异
        self.assertAlmostEqual(inv["buffer_by_link"]["xarm_link6"]["applied_verifier_buffer_min_mm"], 2.0, places=3)
        self.assertAlmostEqual(inv["buffer_by_link"]["xarm_left_finger"]["applied_verifier_buffer_max_mm"], 0.0, places=3)
        self.assertAlmostEqual(inv["buffer_by_link"]["xarm_right_finger"]["applied_verifier_buffer_max_mm"], 0.0, places=3)

        # Codex 先验探针独立复算在 0.02 mm 内一致
        probe = r19a["codex_prior_probe_reproduction"]["reproduced_wp0_57p45mm"]
        self.assertAlmostEqual(probe["left_finger_corner_gap_all_170_mm"], 5.84, delta=0.02)
        self.assertAlmostEqual(probe["right_finger_corner_gap_all_170_mm"], 5.84, delta=0.02)
        self.assertAlmostEqual(probe["wrist_link6_corner_gap_all_170_mm"], 9.91, delta=0.02)

        # 确定性 1-Lipschitz 严格上界始终 >= 离散采样最大值
        for row in r19a["primary_wp0_57p45mm_per_shape_audit"]:
            for key in ("same_link_spheres", "all_170_spheres"):
                sub = row[key]
                self.assertGreaterEqual(sub["strict_continuous_upper_bound_mm"], sub["overall_discrete_max_gap_mm"])

        # 校验 3 个漏碰反例 + 1 个明确相交对照 + 1 个明确分离对照
        by_id = {c["case_id"]: c for c in ce19a["counterexamples_and_controls"]}
        for cid in ("finger_corner_thin_plate_miss", "wrist_corner_neighbor_miss", "base_exact_cube_corner_miss"):
            gm = by_id[cid]["geometry_metrics"]
            self.assertGreater(gm["exact_obb_overlap_volume_mm3"], 0.0)
            self.assertLess(gm["obb_sat_separation_mm"], 0.0)
            self.assertGreater(gm["all_170_spheres_min_clearance_mm"], 0.0)
            self.assertEqual(
                by_id[cid]["full_verifier_verdicts"]["esdf_only_dynamic_obstacle__static_declared"]["overall_status"],
                "LIMITED_OFFLINE_PASS",
            )
        # 夹指与腕部入 static_fixture 后被 OBB 拦截，而底盘 Cube 仍漏检（因静态循环跳过 base）
        self.assertEqual(
            by_id["finger_corner_thin_plate_miss"]["full_verifier_verdicts"]["same_obstacle_as_static_fixture__static_declared"]["overall_status"],
            "CONFIRMED_CONFLICT",
        )
        self.assertEqual(
            by_id["wrist_corner_neighbor_miss"]["full_verifier_verdicts"]["same_obstacle_as_static_fixture__static_declared"]["overall_status"],
            "CONFIRMED_CONFLICT",
        )
        self.assertEqual(
            by_id["base_exact_cube_corner_miss"]["full_verifier_verdicts"]["same_obstacle_as_static_fixture__static_declared"]["overall_status"],
            "LIMITED_OFFLINE_PASS",
        )
        # 明确相交与明确分离对照
        self.assertLess(by_id["finger_clearly_intersecting_control"]["geometry_metrics"]["all_170_spheres_min_clearance_mm"], 0.0)
        self.assertEqual(
            by_id["finger_clearly_intersecting_control"]["full_verifier_verdicts"]["esdf_only_dynamic_obstacle__static_declared"]["overall_status"],
            "CONFIRMED_CONFLICT",
        )
        self.assertEqual(by_id["finger_clearly_separated_control"]["geometry_metrics"]["exact_obb_overlap_volume_mm3"], 0.0)
        self.assertGreater(by_id["finger_clearly_separated_control"]["geometry_metrics"]["obb_sat_separation_mm"], 10.0)

    def test_04_19b_oob_partition_coverage_and_analytical_controls(self) -> None:
        r19b = json.loads((DEFAULT_OUT_DIR / "19b_outside_grid_safety_audit.json").read_text(encoding="utf-8"))
        c19b = json.loads((DEFAULT_OUT_DIR / "19b_analytical_controls.json").read_text(encoding="utf-8"))
        self.assertFalse(r19b["eligible_for_physical_submission"])

        # 三类 OOB 严格互斥之和 == vol_out_of_bounds_total，且全机器人汇总等于各连杆之和
        sum_checks = 0
        sum_oob = 0
        for ln, row in r19b["by_link_breakdown"].items():
            self.assertEqual(
                row["center_out_of_bounds"]
                + row["center_in_bounds_raw_sphere_overhang_oob"]
                + row["swept_pad_only_overhang_oob"],
                row["vol_out_of_bounds_total"],
                f"OOB partition mismatch on {ln}",
            )
            sum_checks += row["n_checks_total"]
            sum_oob += row["vol_out_of_bounds_total"]
        wb = r19b["whole_robot_breakdown"]
        self.assertEqual(sum_checks, wb["n_checks_total"])
        self.assertEqual(sum_oob, wb["vol_out_of_bounds_total"])
        self.assertGreater(wb["swept_pad_only_overhang_oob"], 0)
        self.assertGreater(wb["overlap_oob_and_unknown_in_bounds"], 0)

        # 验证自碰配对总数 C(9,2) = 36 = 15 checked + 21 ignored
        sc = r19b["true_check_coverage_matrix"]["self_collision_obb"]
        self.assertEqual(sc["checked_unordered_pairs_count"], 15)
        self.assertEqual(sc["ignored_unordered_pairs_count"], 21)

        # 验证 19B 解析对照：底盘图外已知静态障被跳过、后臂被拦截、未建模障碍与远障在线逐字节不可区分
        def _ctrl(bg: str, cid: str) -> dict:
            return next(x for x in c19b["controls"] if x["esdf_background"] == bg and x["control_id"] == cid)

        c1_clean = _ctrl("clean_synthetic_known_free_local_grid", "C1_known_static_near_base_oob")
        c2_clean = _ctrl("clean_synthetic_known_free_local_grid", "C2_known_static_near_rear_arm_oob")
        c3_clean = _ctrl("clean_synthetic_known_free_local_grid", "C3_known_static_far_away_oob")
        c4_clean = _ctrl("clean_synthetic_known_free_local_grid", "C4_unmodeled_near_rear_arm_eval_only_oob")
        c5_clean = _ctrl("clean_synthetic_known_free_local_grid", "C5_unmodeled_near_base_eval_only_oob")

        self.assertTrue(c1_clean["eval_only_oracle"]["oracle_true_physical_collision"])
        self.assertEqual(c1_clean["online_policy_results"]["static_fixture_only_declared"]["branches"]["static_fixture_violations"], 0)
        self.assertEqual(c1_clean["online_policy_results"]["static_fixture_only_declared"]["overall_status"], "LIMITED_OFFLINE_PASS")
        self.assertEqual(c1_clean["online_policy_results"]["require_sensor_evidence"]["overall_status"], "INSUFFICIENT_EVIDENCE")

        self.assertEqual(c2_clean["online_policy_results"]["require_sensor_evidence"]["overall_status"], "CONFIRMED_CONFLICT")
        self.assertEqual(c2_clean["online_policy_results"]["static_fixture_only_declared"]["overall_status"], "CONFIRMED_CONFLICT")

        for cu in (c4_clean, c5_clean):
            self.assertTrue(cu["eval_only_oracle"]["oracle_true_physical_collision"])
            self.assertEqual(cu["online_input_sha256"], c3_clean["online_input_sha256"])
            self.assertEqual(cu["online_policy_results"], c3_clean["online_policy_results"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
