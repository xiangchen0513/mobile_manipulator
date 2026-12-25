"""exp21B 纯 CPU 定向单元测试：覆盖 21B1 全部 16 项反例与真实计划联合盒门控、21B2 真实公共控制语义与绕障捷径拒绝、21B3 CPU 精确归因与零 Isaac 依赖。"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = ROOT / "launch/experiments/exp21_offline_exec_prep"
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp21b2_public_ctrl_and_simplify as mod_21b2
import exp21b3_voxel_attribution_and_gpu_worker as mod_21b3
import run_exp21a_offline_prep as mod_21a_prep
import run_exp21b_pipeline as mod_21b_pipe
from mobile_manipulator.control.arm_target import compute_motion_duration
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


class TestExp21BExecAndMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx_20a = mod_20a.load_and_verify_exp20a_context()

    def test_01_b1_all_16_cases_and_real_frozen_union_veto_checks(self) -> None:
        """一次性核验 21B1 全部 16 项反例（含步528→872修复、1/5步零残余中止、凭证篡改拦截）及 0035/0037 联合盒否决传递。"""
        with tempfile.TemporaryDirectory(prefix="exp21b_unit_b1_") as td:
            rep = mod_21b_pipe.run_21b1_before_vs_after_suite(ctx_20a=self.ctx_20a, out_dir=Path(td))
        self.assertTrue(rep["all_cases_passed"])
        self.assertEqual(rep["n_cases"], 16)
        self.assertEqual(rep["n_cases_passed"], 16)

        by_id = {c["case_id"]: c for c in rep["cases"]}
        # C01 正常例无隐性超时且完成全部阶段
        self.assertTrue(by_id["C01_normal_synth_no_hidden_timeout"]["completed_all_stages"])
        self.assertEqual(by_id["C01_normal_synth_no_hidden_timeout"]["hidden_receipt_failures"], [])
        # C14/C15/C16 中止后零残余推进（1步与5步空推进 dq == 0.0）
        for cid in (
            "C14_base_drift_abort_stops_old_arm_cmd",
            "C15_receipt_evicted_abort_stops_old_arm_cmd",
            "C16_external_superseded_does_not_cancel_external_owner",
        ):
            self.assertEqual(by_id[cid]["post_abort_commands_count"], 0)
            self.assertTrue(by_id[cid]["old_commands_stopped"])
            self.assertEqual(by_id[cid]["dq_after_1_empty_tick"], 0.0)
            self.assertEqual(by_id[cid]["dq_after_5_empty_ticks"], 0.0)
        # 真实 0035/0037 拒绝下发、显式携带联合盒直接重叠、且缺联合盒时被拒
        rchecks = rep["real_frozen_plans_union_veto_checks"]
        self.assertEqual(len(rchecks), 2)
        for r in rchecks:
            self.assertTrue(r["passed"])
            self.assertFalse(r["dispatched"])
            self.assertEqual(r["dispatched_commands_count"], 0)
            self.assertTrue(r["union_box_direct_overlap_carried"])
            self.assertTrue(r["missing_union_box_rejected"])

    def test_02_b2_real_public_control_semantics_all_7_pass(self) -> None:
        """复用真实 public InProcessCommands + ArmTargetState + ContactSafety 验证 7 项控制语义。"""
        rep = mod_21b2.run_public_control_semantics_tests(
            self.ctx_20a["f1_q_actual"],
            self.ctx_20a["f1_base_pose"],
        )
        self.assertTrue(rep["all_passed"])
        self.assertEqual(len(rep["tests"]), 7)
        self.assertTrue(
            rep["tests"]["T4_120hz_base_hold_long_cmd_receipt_eviction"][
                "evicted_immediately_after_completion_by_120hz_base_cmds"
            ]
        )
        self.assertEqual(rep["tests"]["T6_contact_safety_stop_zero_residual_motion"]["dq_after_5_empty_ticks_rad"], 0.0)
        self.assertEqual(rep["tests"]["T7_public_cancel_zero_residual_motion"]["dq_after_1_tick_rad"], 0.0)
        self.assertEqual(rep["tests"]["T7_public_cancel_zero_residual_motion"]["dq_after_5_ticks_rad"], 0.0)

    def test_03_b2_frozen_0035_0037_dense_209_increments_104_5s_and_shortcut_rejection(self) -> None:
        """核验 0035/0037 稠密路径确为 209 段 / 104.5 s，且固定规则保留绕障弯弧而 2 段捷径穿障被拒。"""
        exp20_dir = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/20b/plans"
        speeds = {
            "free_to_pregrasp": 0.85,
            "approach_linear": 0.35,
            "micro_lift": 0.35,
            "shelf_extract": 0.35,
            "post_lift": 0.35,
        }
        for fn in (
            "exp20b__single_view_F1__edgegrasp_std_0035__full_plan.npz",
            "exp20b__dual_view_O_F1__edgegrasp_std_0037__full_plan.npz",
        ):
            with np.load(exp20_dir / fn, allow_pickle=False) as z:
                inc = 0
                dur = 0.0
                for sn, spd in speeds.items():
                    q = np.asarray(z[f"seg__{sn}"], dtype=np.float64)
                    inc += len(q) - 1
                    dur += sum(compute_motion_duration(u.tolist(), v.tolist(), spd) for u, v in zip(q[:-1], q[1:]))
            self.assertEqual(inc, 209)
            self.assertAlmostEqual(dur, 104.5, places=3)

        # 合成绕障路径：固定 DP 规则保留弯弧通过，2 段捷径穿障被独立核验器拒绝
        sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
        bp_syn = self.ctx_20a["f1_base_pose"]
        dense_segs, _, _, _ = mod_21a_prep.build_synthetic_shelf_fixture_segments(self.ctx_20a["f1_q_actual"])
        free_grid = mod_21a_prep.build_clean_synthetic_free_grid()
        cred_free = audit_esdf_local_credibility(free_grid)
        val_empty = UsdCollisionValidator.from_observed_scene([], [])
        q_chord_mid = 0.5 * (dense_segs["free_to_pregrasp"][0] + dense_segs["free_to_pregrasp"][10])
        T6_c = val_empty.link6_world_pose(bp_syn, q_chord_mid)
        p_obs = T6_c[:3, 3] + T6_c[:3, 2] * 0.142
        val_pillar = UsdCollisionValidator.from_observed_scene(
            [
                {
                    "path": "/World/Scene/SynthAvoidancePillar/geometry/mesh",
                    "body": None,
                    "bounds_frame": "world",
                    "local_min": (p_obs - 0.015).tolist(),
                    "local_max": (p_obs + 0.015).tolist(),
                    "enabled": True,
                }
            ],
            [],
        )
        q_dp, _ = mod_21b2.simplify_segment_fixed_rule(dense_segs["free_to_pregrasp"])
        q_shortcut = mod_20c.build_executor_dispatched_polyline(dense_segs["free_to_pregrasp"], mode="pregrasp_transit_2seg")
        base_ok = {"base_external_ok": True, "min_base_external_clearance_mm": 500.0, "closest_base_external_pair": None}
        re_dp = mod_20c.verify_motion_segment_independent(
            stage_name="unit_dp",
            q_traj_rad=q_dp,
            base_pose_w=bp_syn,
            finger_gap_m=0.06,
            validator=val_pillar,
            esdf_grid=free_grid,
            cred_audit=cred_free,
            sph_model=sph,
            static_clearance_m=0.003,
            base_external_static_result=base_ok,
        )
        re_sc = mod_20c.verify_motion_segment_independent(
            stage_name="unit_shortcut",
            q_traj_rad=q_shortcut,
            base_pose_w=bp_syn,
            finger_gap_m=0.06,
            validator=val_pillar,
            esdf_grid=free_grid,
            cred_audit=cred_free,
            sph_model=sph,
            static_clearance_m=0.003,
            base_external_static_result=base_ok,
        )
        self.assertTrue(re_dp["independent_geom_ok"])
        self.assertFalse(re_sc["independent_geom_ok"])

    def test_04_b3_cpu_voxel_attribution_and_adj_obstacle_dilation_loss(self) -> None:
        """核验 [40,46,11] / [42,45,11] CPU 像素投影精确归因与合成贴边邻物前缘 100% 误删风险。"""
        frames_data = mod_21b3._load_o_and_f1_bound_frames()
        grid_1v = load_esdf_grid_npz(mod_21b3.EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_1v_F1_filtered.npz")
        grid_2v = load_esdf_grid_npz(mod_21b3.EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_2v_O_F1_filtered.npz")
        attr = mod_21b3.compute_voxel_detailed_attribution_cpu(grid_1v=grid_1v, grid_2v=grid_2v, frames_data=frames_data)
        v40 = attr["voxels"]["[40,46,11]"]
        v42 = attr["voxels"]["[42,45,11]"]
        self.assertEqual(v40["per_view_projection"]["F1"]["center_signed_edge_dist_px"], 1.0)
        self.assertFalse(v40["per_view_projection"]["F1"]["center_in_target_mask"])
        self.assertTrue(v40["per_view_projection"]["O"]["center_in_target_mask"])
        self.assertTrue(v42["per_view_projection"]["F1"]["center_in_target_mask"])
        self.assertEqual(v42["per_view_projection"]["O"]["center_signed_edge_dist_px"], 1.0)
        self.assertLess(v42["per_view_projection"]["O"]["center_depth_minus_z_mm"], 0.0)

        adj = mod_21b3.run_synthetic_adjacent_obstacle_dilation_loss_cpu(frames_data)
        zero_gap_rows = [r for r in adj["cases"] if r["gap_mm"] == 0.0]
        self.assertEqual(len(zero_gap_rows), 3)
        for r in zero_gap_rows:
            self.assertEqual(r["dilate1px_front_edge_deleted_ratio"], 1.0)
            self.assertEqual(r["dilate2px_front_edge_deleted_ratio"], 1.0)

    def test_05_zero_isaac_or_sim_gt_imports_in_exp21b_scripts(self) -> None:
        """静态 AST 检查 exp21B 全部 4 个实验脚本零 Isaac / pxr / carb 依赖。"""
        banned = {"isaacsim", "isaaclab", "omni", "pxr", "carb"}
        for fn in (
            "exp21b1_verified_executor.py",
            "exp21b2_public_ctrl_and_simplify.py",
            "exp21b3_voxel_attribution_and_gpu_worker.py",
            "run_exp21b_pipeline.py",
        ):
            tree = ast.parse((EXP21_LAUNCH / fn).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned, f"Banned import in {fn}: {a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, f"Banned import in {fn}: {node.module}")


if __name__ == "__main__":
    unittest.main()
