"""exp21E 纯 CPU 定向单元测试（python3 -O -B）：
覆盖 E1 全部三项修复（真实 O->F1 同步回读与 10 类 S1–S5 跨幕/篡改/F0冒充F1负例 + 后续零调用计数；
严苛 120 Hz 连续 240 拍保持与四维解耦事后评测 10 项正反例；方式 B 2 mm 开度全量公共球体积扫描与微抬前偏离拦截），
以及零 Isaac/零公共源码改动静态审计。
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = ROOT / "launch/experiments/exp21_offline_exec_prep"
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp21e1_fixes_and_opening_audit as mod_21e1
import exp21e2_real_backend_pipeline as mod_21e2


class TestExp21ERealBackendCloseoutCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx_20a = mod_20a.load_and_verify_exp20a_context()

    def test_01_e1_real_o_f1_sync_roundtrip_and_dual_run_id_separation(self) -> None:
        """真实 exp18 R4 原始帧 O->F1 同步回读成功，且显式分离源 capture_run_id 与本次 processing_run_id。"""
        proc_id = "ut_exp21e_proc_01"
        s1 = mod_21e1.load_and_verify_real_o_f1_frames_21e(
            source_frames_dir=mod_21e1.EXP18_R4_FRAMES_DIR,
            processing_run_id=proc_id,
        )
        self.assertTrue(s1["ok"], msg=s1.get("errors"))
        self.assertEqual(s1["replay_mode"], "historical_real_capture_replay")
        self.assertEqual(s1["source_capture_run_id"], "exp18b_20261224_162102_28b0de44")
        self.assertEqual(s1["processing_run_id"], proc_id)
        self.assertNotEqual(s1["source_capture_run_id"], s1["processing_run_id"])
        self.assertEqual(s1["view_order"], ["O", "F1"])
        self.assertLess(s1["frames"]["O"]["sample_step"], s1["frames"]["F1"]["sample_step"])
        self.assertLess(s1["frames"]["O"]["camera_frame_id"], s1["frames"]["F1"]["camera_frame_id"])
        self.assertEqual(s1["frames"]["O"]["reset_generation"], s1["frames"]["F1"]["reset_generation"])
        self.assertLess(s1["o_to_f1_base_drift_xy_mm"], 20.0)
        self.assertLess(s1["o_to_f1_base_drift_yaw_deg"], 3.0)

    def test_02_e1_provenance_10_negative_cases_first_stage_stop_zero_downstream(self) -> None:
        """全部 10 项 S1–S5 绑定负例（含 F0 冒充 F1、跨幕、换序、错候选、同名替换、仅重算外层摘要）首错即停且下游调用计数为 0。"""
        rep = mod_21e2.run_e1_provenance_negative_suite()
        self.assertTrue(rep["all_cases_passed"], msg=json.dumps(rep["cases"], ensure_ascii=False, indent=2))
        self.assertEqual(rep["n_cases"], 11)
        self.assertEqual(rep["n_cases_passed"], 11)
        by_id = {c["case_id"]: c for c in rep["cases"]}
        # F0 改名冒充 F1 在 S1 拦截且 S2–S5=0
        self.assertEqual(by_id["N01_f0_masquerading_as_f1_renamed"]["stopped_at_stage"], "S1_capture_and_sync_verify")
        self.assertEqual(by_id["N01_f0_masquerading_as_f1_renamed"]["stage_call_counts"]["S2"], 0)
        # S2 跨幕在 S2 拦截且 S3–S5=0
        self.assertEqual(by_id["N03_s2_cross_episode_processing_run_id"]["stopped_at_stage"], "S2_seg_filter_and_proxy")
        self.assertEqual(by_id["N03_s2_cross_episode_processing_run_id"]["stage_call_counts"]["S3"], 0)
        # S5 改 q_start 并仅重算外层摘要仍被 S5 内部重算拦截
        self.assertEqual(by_id["N09_s5_tamper_q_start_recompute_outer_digests_only"]["stopped_at_stage"], "S5_curobo_full_plan")

    def test_03_e1_strict_continuous_hold_posthoc_10_cases_and_online_dt(self) -> None:
        """封堵首尾 2 条、重复拍、缺拍、时间跳变、居中 NaN、换物、未关联目标、S10 失败及四维判定解耦。"""
        rep = mod_21e1.run_21e1_posthoc_counterexample_suite()
        self.assertTrue(rep["all_cases_passed"], msg=json.dumps(rep["cases"], ensure_ascii=False, indent=2))
        self.assertEqual(rep["n_cases"], 10)
        self.assertEqual(rep["n_cases_passed"], 10)
        by_id = {c["case_id"]: c for c in rep["cases"]}
        self.assertTrue(by_id["P01_valid_240_ticks_linked_positive"]["category_grasp_success"])
        for bad_id in (
            "P02_codex_only_endpoints_2_rows",
            "P03_codex_duplicate_row",
            "P04_missing_middle_tick_gap",
            "P05_time_jump_mid_hold",
            "P06_codex_nan_middle_lift",
            "P07_entity_switched_in_hold_row",
            "P09_s10_real_slip_60mm_fail",
        ):
            self.assertFalse(by_id[bad_id]["mechanical_hold_ok"], msg=bad_id)
            self.assertFalse(by_id[bad_id]["category_grasp_success"], msg=bad_id)
        # 未关联目标身份：机械保持成立但目标身份未关联 -> 绝不报按类成功！
        self.assertTrue(by_id["P08_unlinked_target_identity_insufficient"]["mechanical_hold_ok"])
        self.assertFalse(by_id["P08_unlinked_target_identity_insufficient"]["target_identity_linked"])
        self.assertFalse(by_id["P08_unlinked_target_identity_insufficient"]["category_grasp_success"])

        # 在线步长连续性检查
        ok_dt = mod_21e1.verify_online_execution_dt_continuity_21e([{"sim_step": i + 1, "sim_time_s": (i + 1) / 120.0} for i in range(10)])
        self.assertTrue(ok_dt["ok"])
        bad_dt = mod_21e1.verify_online_execution_dt_continuity_21e([{"sim_step": 1, "sim_time_s": 1 / 120.0}, {"sim_step": 2, "sim_time_s": 5 / 120.0}])
        self.assertFalse(bad_dt["ok"])

    def test_04_e1_opening_gap_2mm_public_volume_sweep_and_mismatch_policy(self) -> None:
        """核验旧 0035/0037 名义开度至 2.0 mm 离散公共球体积 + 几何补算及微抬前受阻开度偏差拦截策略。"""
        rep = mod_21e1.audit_opening_gap_and_2mm_sweep_21e(ctx_20a=self.ctx_20a)
        self.assertTrue(rep["all_policy_checks_passed"])
        c35 = rep["candidates"]["single_view_F1::edgegrasp_std_0035"]
        c37 = rep["candidates"]["dual_view_O_F1::edgegrasp_std_0037"]
        self.assertAlmostEqual(c35["nominal_close_end_mm"], 39.34, places=2)
        self.assertAlmostEqual(c37["nominal_close_end_mm"], 33.81, places=2)
        self.assertAlmostEqual(c35["method_b_cmd_zero_unloaded_gap_mm"], 2.0, places=2)
        self.assertAlmostEqual(c35["method_b_empty_abort_g005_gap_mm"], 6.3, places=2)
        self.assertLessEqual(c35["sweep_step_interval_mm"], 2.0)
        self.assertLessEqual(c37["sweep_step_interval_mm"], 2.0)
        self.assertGreater(c35["fingers_vol_summary"]["total_sphere_evals"], 0)
        self.assertGreater(c37["fingers_vol_summary"]["total_sphere_evals"], 0)
        self.assertFalse(rep["eligible_for_physical_submission"])

    def test_05_static_ast_zero_isaac_in_exp21e_scripts(self) -> None:
        """静态审计 exp21E 全部脚本零 Isaac 导入且不包含 posthoc_only_sim_gt_state.json 读取。"""
        banned = {"isaacsim", "isaaclab", "omni", "pxr", "carb"}
        for fn in (
            "exp21e1_fixes_and_opening_audit.py",
            "worker_21e_gpu_stages.py",
            "exp21e2_real_backend_pipeline.py",
        ):
            src = (EXP21_LAUNCH / fn).read_text(encoding="utf-8")
            self.assertNotIn("posthoc_only_sim_gt_state.json", src, f"Forbidden sim GT file in {fn}")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned)


if __name__ == "__main__":
    unittest.main()
