#!/usr/bin/env python3
"""exp21A 纯 CPU 离线执行准备定向验收测试（python3 -O -B 可执行，零 Isaac、零 GPU、零真实下发）。

覆盖任务书 21A 全部强制验收项：
1. 零仿真真值 / 零 Isaac 导入隔离检查；
2. 真实 20D 冻结计划 0035 与 0037 在许可门禁处硬停止、记录零命令下发；
3. 合法合成夹具完整 8 阶段按序执行、反馈到位、零物理提交资格；
4. 先压缩再重核的绕障反例被门禁拦截（零下发，严禁继承稠密通过标志）；
5. 篡改单航点 / 替换开度 / 替换地图 / 未知 retract_mode（严禁回退 vertical）全部零下发拦截；
6. target_generated 严禁视作 succeeded，以及超时、取消、底盘漂移、接触保护、回执淘汰、覆盖、闭空与持物滑落全中止且中止后零追加动作。
"""
from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = ROOT / "launch/experiments/exp21_offline_exec_prep"
for p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp20a_inputs_and_errata as mod_20a
import exp21a_exec_plan as plan_mod
import exp21a_mock_runtime as rt_mod
import run_exp21a_offline_prep as prep_mod
from mobile_manipulator.planning.pregrasp_safety_verifier import get_cached_sphere_model
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


class TestExp21AOfflineExecPrepCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx_20a = mod_20a.load_and_verify_exp20a_context()
        cls.sph_model = get_cached_sphere_model(0.002)
        cls.bp = cls.ctx_20a["f1_base_pose"]
        cls.dense_segs, cls.q_start, cls.open_pre, cls.open_close = prep_mod.build_synthetic_shelf_fixture_segments(
            cls.ctx_20a["f1_q_actual"]
        )
        cls.free_grid = prep_mod.build_clean_synthetic_free_grid()
        val_empty = UsdCollisionValidator.from_observed_scene([], [])
        q_mid = 0.5 * (cls.dense_segs["free_to_pregrasp"][0] + cls.dense_segs["free_to_pregrasp"][10])
        T6 = val_empty.link6_world_pose(cls.bp, q_mid)
        p_obs = T6[:3, 3] + T6[:3, 2] * 0.142
        cls.val_pillar = UsdCollisionValidator.from_observed_scene(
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
        cls.p_dense_valid = plan_mod.compile_synthetic_fixture_plan(
            plan_id="unittest_synth_dense_valid",
            base_pose_w=cls.bp,
            q_start_rad=cls.q_start,
            dense_segs=cls.dense_segs,
            open_pre_mm=cls.open_pre,
            open_close_mm=cls.open_close,
            validator=cls.val_pillar,
            esdf_grid=cls.free_grid,
            sph_model=cls.sph_model,
            compile_mode="full_dense_segments",
        )
        cls.executor = rt_mod.OfflineVerifiedPlanExecutor()

    def test_01_strict_zero_isaac_and_zero_sim_gt_imports(self) -> None:
        for fname in ("exp21a_exec_plan.py", "exp21a_mock_runtime.py", "run_exp21a_offline_prep.py"):
            src = (EXP21_LAUNCH / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod_name = getattr(node, "module", "") or ""
                    names = [a.name for a in node.names]
                    joined = " ".join([mod_name] + names).lower()
                    self.assertNotIn("isaacsim", joined)
                    self.assertNotIn("omni.", joined)
                    self.assertNotIn("isaaclab", joined)

    def test_02_synth_dense_complete_and_compressed_avoidance_blocked(self) -> None:
        rt_ok = rt_mod.MockFeedbackRuntime(initial_arm_q=self.q_start, initial_base_pose_w=self.bp, initial_opening_norm=1.0)
        tr_ok = self.executor.execute_plan_offline(
            self.p_dense_valid, rt_ok, expected_map_version_hash=self.p_dense_valid["map_version_hash"]
        )
        self.assertTrue(tr_ok["completed_all_stages"])
        self.assertEqual([s["stage_id"] for s in tr_ok["stage_trace"]], list(plan_mod.EXPECTED_STAGE_ORDER))
        self.assertEqual(tr_ok["post_abort_commands_count"], 0)
        self.assertFalse(tr_ok["eligible_for_physical_submission"])
        self.assertFalse(tr_ok["verifies_real_physics_tracking"])

        p_cmp = plan_mod.compile_synthetic_fixture_plan(
            plan_id="unittest_synth_compressed_avoidance",
            base_pose_w=self.bp,
            q_start_rad=self.q_start,
            dense_segs=self.dense_segs,
            open_pre_mm=self.open_pre,
            open_close_mm=self.open_close,
            validator=self.val_pillar,
            esdf_grid=self.free_grid,
            sph_model=self.sph_model,
            compile_mode="compressed_then_reverified",
        )
        self.assertFalse(p_cmp["verification_gate"]["final_geom_ok"])
        rt_cmp = rt_mod.MockFeedbackRuntime(initial_arm_q=self.q_start, initial_base_pose_w=self.bp, initial_opening_norm=1.0)
        tr_cmp = self.executor.execute_plan_offline(p_cmp, rt_cmp, expected_map_version_hash=p_cmp["map_version_hash"])
        self.assertFalse(tr_cmp["dispatched"])
        self.assertEqual(tr_cmp["dispatched_commands_count"], 0)

    def test_03_tamper_waypoint_opening_map_and_unknown_retract_mode_zero_dispatch(self) -> None:
        # 1) 改一个航点 (+0.001 rad)
        p1 = deepcopy(self.p_dense_valid)
        p1["stages"][1]["waypoints_rad"][3][0] += 0.001
        # 2) 替换开度
        p2 = deepcopy(self.p_dense_valid)
        p2["stages"][0]["opening_mm_curve"][-1] = 48.0
        # 3) 替换地图哈希
        p3 = deepcopy(self.p_dense_valid)
        p3["map_version_hash"] = "1111222233334444"
        # 4) 未知货架模式（即使重算摘要也必须拒绝且绝不回退 vertical）
        p4 = deepcopy(self.p_dense_valid)
        p4["retract_mode"] = "shelf_horizontal"
        p4["canonical_payload_sha256"] = plan_mod.compute_canonical_plan_sha256(p4)
        # 5) vertical 模式同样拒绝
        p5 = deepcopy(self.p_dense_valid)
        p5["retract_mode"] = "vertical"
        p5["canonical_payload_sha256"] = plan_mod.compute_canonical_plan_sha256(p5)

        for idx, p_bad in enumerate((p1, p2, p3, p4, p5), start=1):
            rt = rt_mod.MockFeedbackRuntime(initial_arm_q=self.q_start, initial_base_pose_w=self.bp, initial_opening_norm=1.0)
            tr = self.executor.execute_plan_offline(
                p_bad, rt, expected_map_version_hash=self.p_dense_valid["map_version_hash"]
            )
            self.assertFalse(tr["dispatched"], f"Tamper case {idx} should not dispatch: {tr}")
            self.assertEqual(tr["dispatched_commands_count"], 0, f"Tamper case {idx} must emit 0 commands")

    def test_04_all_runtime_faults_and_target_generated_not_succeeded_zero_post_abort(self) -> None:
        faults = [
            ({"type": "target_generated_not_reached", "stage": "1_free_to_pregrasp"}, "target_generated_not_actually_reached"),
            ({"type": "timeout", "stage": "2_approach_linear"}, "timed_out"),
            ({"type": "cancel", "stage": "1_free_to_pregrasp"}, "cancelled"),
            ({"type": "base_drift", "stage": "5_shelf_extract", "drift_x_m": 0.025}, "base_drift_exceeded"),
            ({"type": "contact_safety_stop", "stage": "4_micro_lift"}, "contact_safety_stop"),
            ({"type": "receipt_evicted", "stage": "2_approach_linear"}, "receipt_evicted"),
            ({"type": "superseded", "stage": "5_shelf_extract"}, "superseded"),
            ({"type": "target_lost_empty_close", "stage": "3_closing"}, "target_lost_gripper_closed_empty"),
            ({"type": "target_lost_knocked", "stage": "3_closing"}, "target_lost_knocked_during_close"),
            ({"type": "target_lost_hold_slip", "stage": "7_hold_2s"}, "target_lost_slipped_during_2s_hold"),
        ]
        for fspec, substr in faults:
            rt = rt_mod.MockFeedbackRuntime(
                initial_arm_q=self.q_start,
                initial_base_pose_w=self.bp,
                initial_opening_norm=1.0,
                fault_spec=fspec,
            )
            tr = self.executor.execute_plan_offline(
                self.p_dense_valid, rt, expected_map_version_hash=self.p_dense_valid["map_version_hash"]
            )
            self.assertFalse(tr["completed_all_stages"], f"Fault {fspec} must abort!")
            self.assertIn(substr, str(tr["abort_reason"]), f"Unexpected abort reason for {fspec}: {tr['abort_reason']}")
            self.assertEqual(tr["post_abort_commands_count"], 0, f"Fault {fspec} must emit 0 post-abort actions!")

    def test_05_real_20d_0035_and_0037_stopped_at_permission_gate_zero_dispatch(self) -> None:
        exp20d_dir = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck"
        if not (exp20d_dir / "manifest.sha256").is_file():
            self.skipTest("exp20D frozen archive not present yet")
        rep_20b = json.loads((prep_mod.FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
        rep_20d = json.loads((exp20d_dir / "20d_recheck_report.json").read_text(encoding="utf-8"))
        for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
            gctx = self.ctx_20a["groups_ctx"][gkey]
            grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
            prec = next(c for c in rep_20b["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
            ev20d = next(c for c in rep_20d["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
            t_sha = self.ctx_20a["groups_summary"][gkey]["predicted_target_proxy_sha256"]
            p_real = plan_mod.compile_real_20d_plan_to_exp21a(
                plan_npz_path=prep_mod.FROZEN_EXP20_DIR / prec["plan_npz_rel"],
                plan_record=prec,
                eval_20d=ev20d,
                grasp=grasp,
                target_proxy_sha256=t_sha,
                f1_q_actual=self.ctx_20a["f1_q_actual"],
                f1_base_pose=self.ctx_20a["f1_base_pose"],
                f1_opening_m=self.ctx_20a["f1_opening_m"],
            )
            rt = rt_mod.MockFeedbackRuntime(
                initial_arm_q=self.ctx_20a["f1_q_actual"],
                initial_base_pose_w=self.ctx_20a["f1_base_pose"],
                initial_opening_norm=1.0,
            )
            tr = self.executor.execute_plan_offline(
                p_real, rt, expected_map_version_hash=prec["map_version_hash"], expected_target_proxy_sha256=t_sha
            )
            self.assertFalse(tr["dispatched"])
            self.assertEqual(tr["dispatched_commands_count"], 0)
            self.assertEqual(tr["aborted_at_stage"], "PRE_DISPATCH_GATE")
            self.assertFalse(tr["eligible_for_physical_submission"])


if __name__ == "__main__":
    unittest.main()
