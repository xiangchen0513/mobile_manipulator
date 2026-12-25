"""exp21C 纯 CPU 定向单元测试：覆盖 21C1 真实公共接口平行夹爪与全部 17 项反例、21C2 全量 120 Hz 无跳步与数据驱动裁决、21C3 顺序影响与零 Isaac 依赖。"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = ROOT / "launch/experiments/exp21_offline_exec_prep"
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp21c1_public_parallel_executor as mod_21c1
import exp21c2_full_simplified_verify as mod_21c2
import exp21c3_order_impact_check as mod_21c3
import run_exp21c_pipeline as mod_21c_pipe


class TestExp21CPublicExecAndVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx_20a = mod_20a.load_and_verify_exp20a_context()
        cls.synth_plan, cls.synth_att = mod_21c_pipe.build_verified_synth_plan_for_21c1(cls.ctx_20a)

    def test_01_c1_parallel_gripper_math_equiv_and_exp13_readonly_parser(self) -> None:
        """核验 C06 平行夹爪镜像与 GripperTarget 源码数值精确等价，并核验 exp13 C02 只读接触解析对照。"""
        eq = mod_21c1.verify_gripper_target_math_equivalence()
        self.assertTrue(eq["math_equivalent"])
        self.assertEqual(eq["cfg_bounds_m"], [0.0, 0.043])
        self.assertEqual(eq["cfg_max_target_speed_m_s"], 0.04)
        self.assertEqual(eq["ticks_to_retarget_038_from_0"], 50)

        exp13 = mod_21c1.parse_exp13_c02_readonly_contact_baseline()
        self.assertTrue(exp13["exists"])
        self.assertFalse(exp13["used_target_gt_pos_for_control"])
        self.assertEqual(exp13["phases"]["close"]["bilateral_contact_steps"], 148)
        self.assertEqual(exp13["phases"]["micro_lift"]["bilateral_contact_steps"], 78)
        self.assertEqual(exp13["phases"]["extract"]["bilateral_contact_steps"], 628)
        self.assertEqual(exp13["phases"]["post_lift"]["bilateral_contact_steps"], 185)
        self.assertEqual(exp13["phases"]["hold"]["bilateral_contact_steps"], 240)
        self.assertEqual(exp13["phases"]["hold"]["unique_gripper_targets"], [0.0])

    def test_02_c1_public_interface_all_17_cases_closure_modes_and_lag_distinction(self) -> None:
        """在真实 InProcessCommands + ArmTargetState + ContactSafety + PARALLEL_GRIPPER_CFG 上通过 17 项场景、方式 A/B 与取消滞后对照。"""
        rep = mod_21c1.run_21c1_full_suite(synth_plan=self.synth_plan, synth_attestation=self.synth_att)
        self.assertTrue(rep["all_cases_passed"])
        self.assertEqual(rep["n_cases"], 17)
        self.assertEqual(rep["n_cases_passed"], 17)

        # 方式 A vs 方式 B 核心物理机制差异
        mA = rep["closure_mode_comparison"]["method_A_retarget_to_actual_g"]
        mB = rep["closure_mode_comparison"]["method_B_keep_zero_target_no_timeout_with_task_monitor"]
        self.assertEqual(mA["first_tick_status_after_retarget"], "executing")
        self.assertEqual(mA["ticks_until_succeeded"], 50)
        self.assertAlmostEqual(mA["drive_pos_err_after_mm"], 0.0, places=4)
        self.assertEqual(mB["close_cmd_status_after_180_ticks"], "target_generated")
        self.assertFalse(mB["timed_out_occurred"])
        self.assertGreater(mB["drive_pos_err_preserved_mm"], 15.0)

        # 取消后指令冻结 vs 滞后反馈收敛清晰分离
        lag = rep["cancel_cmd_freeze_vs_feedback_convergence"]
        self.assertEqual(lag["alpha_1.0"]["cmd_frozen_dq_5ticks_rad"], 0.0)
        self.assertEqual(lag["alpha_1.0"]["measured_feedback_dq_5ticks_rad"], 0.0)
        self.assertEqual(lag["alpha_0.2"]["cmd_frozen_dq_5ticks_rad"], 0.0)
        self.assertAlmostEqual(lag["alpha_0.2"]["measured_feedback_dq_5ticks_rad"], 0.016307357, places=6)

        # Codex 新增反例：接管步漂移与回执缺失均须 0 发 micro_lift 命令
        by_id = {c["case_id"]: c for c in rep["cases"]}
        self.assertEqual(by_id["C05_handover_step_drift_30mm_zero_micro_lift"]["micro_lift_commands_count"], 0)
        self.assertEqual(by_id["C06_handover_receipt_keyerror_no_crash_zero_micro_lift"]["micro_lift_commands_count"], 0)
        self.assertFalse(by_id["C04_micro_lift_contact_loss_drop_001"]["completed_all_stages"])
        self.assertFalse(by_id["C04b_micro_lift_contact_loss_only_g_unchanged"]["completed_all_stages"])
        self.assertFalse(by_id["C07_live_reverify_false_empty_reasons"]["dispatched"])
        self.assertFalse(by_id["C08_one_tick_transient_contact_only"]["completed_all_stages"])
        self.assertFalse(by_id["C16_external_superseded_mixed_ownership"]["public_cancel_called"])

    def test_03_c2_full_120hz_simplified_verify_zero_skip_and_data_driven_verdict(self) -> None:
        """核验 0035/0037 全量 120 Hz 无跳步重核、精准复现 126/127 与 120/121、数据驱动裁决及 4 份真实计划零下发。"""
        rep = mod_21c2.run_21c2_full_suite(ctx_20a=self.ctx_20a)
        self.assertTrue(rep["all_checks_passed"])

        c35 = rep["candidates"]["single_view_F1::edgegrasp_std_0035"]
        c37 = rep["candidates"]["dual_view_O_F1::edgegrasp_std_0037"]
        self.assertEqual(c35["audit"]["skipped_via_points"], 0)
        self.assertEqual(c37["audit"]["skipped_via_points"], 0)
        self.assertEqual(c35["timing_breakdown"]["arm_target_state_120hz_ticks"], 2343)
        self.assertEqual(c37["timing_breakdown"]["arm_target_state_120hz_ticks"], 2082)
        self.assertEqual(c35["orig_vs_simplified_veto_comparison"]["simp_120hz_micro_lift_direct_overlap"], "126/127")
        self.assertEqual(c37["orig_vs_simplified_veto_comparison"]["simp_120hz_micro_lift_direct_overlap"], "120/121")
        self.assertEqual(c35["verdict"]["final_status"], "CONFIRMED_CONFLICT")
        self.assertEqual(c37["verdict"]["final_status"], "CONFIRMED_CONFLICT")
        self.assertTrue(all(u["zero_dispatch_verified"] for u in rep["unified_entry_zero_dispatch_checks"]))
        self.assertEqual(len(rep["unified_entry_zero_dispatch_checks"]), 4)
        self.assertTrue(rep["verdict_dynamic_sensitivity_probes"]["all_dynamic_probes_ok"])
        self.assertTrue(rep["synthetic_avoidance_shortcut_120hz_check"]["shortcut_rejected_as_required"])

    def test_04_c3_order_impact_four_flips_and_verdict_invariance(self) -> None:
        """仅用已有两图复算 O->F1 vs F1->O：验证 4 个占据翻转格及 0037 简化路径总体安全裁决不变。"""
        rep = mod_21c3.run_21c3_order_impact_analysis(ctx_20a=self.ctx_20a)
        self.assertEqual(rep["global_grid_order_comparison"]["flag_stats"]["eff_obs"]["flip_count"], 0)
        self.assertEqual(rep["global_grid_order_comparison"]["flag_stats"]["locally_credible_mask"]["flip_count"], 3849)
        self.assertEqual(len(rep["four_occupancy_flip_voxels"]), 4)
        for v in rep["four_occupancy_flip_voxels"]:
            self.assertGreater(v["min_dist_to_0037_traj_mm"]["to_fingers_sphere_centers_mm"], 40.0)
        imp = rep["candidate_0037_simplified_120hz_impact"]
        self.assertFalse(imp["overall_safety_verdict_changed"])
        self.assertEqual(imp["delta_F1_to_O_minus_O_to_F1_union_box"]["direct_overlap_steps"], 0)
        self.assertEqual(imp["delta_F1_to_O_minus_O_to_F1_union_box"]["unknown_steps"], 0)
        self.assertEqual(imp["delta_F1_to_O_minus_O_to_F1_parts"]["fingers"]["direct_conflict"], 0)

    def test_05_zero_isaac_or_private_api_args_in_exp21c_scripts(self) -> None:
        """静态检查 exp21C 全部 4 个脚本零 Isaac 依赖、零向公共命令传 note/only_owned_ids、零读取 eval_target_pos_w 控制。"""
        banned = {"isaacsim", "isaaclab", "omni", "pxr", "carb"}
        for fn in (
            "exp21c1_public_parallel_executor.py",
            "exp21c2_full_simplified_verify.py",
            "exp21c3_order_impact_check.py",
            "run_exp21c_pipeline.py",
        ):
            src = (EXP21_LAUNCH / fn).read_text(encoding="utf-8")
            self.assertNotIn("only_owned_ids=", src, f"Forbidden private arg in {fn}")
            self.assertNotIn("eval_target_pos_w", src.replace("绝不读取 `eval_target_pos_w`", "").replace("绝不将 `eval_target_pos_w`", "").replace("no_eval_target_pos_w_used_for_control", ""), f"Forbidden eval_target_pos_w usage in {fn}")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned)


if __name__ == "__main__":
    unittest.main()
