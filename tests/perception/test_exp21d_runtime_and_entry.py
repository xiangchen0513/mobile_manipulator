"""exp21D 纯 CPU 定向单元测试：覆盖 21D1 真实 SimulationRuntime 接口适配与 13 项场景、
21D2 统一编译/公共球体积核验/严苛缺项即判 INPUT_INVALID/四旧计划零格式错零下发/单变量隔离反例、
21D3 统一单幕入口干跑及禁用冻结计划/Oracle 策略，以及静态零 Isaac/零虚构宿主字段审计。
"""
from __future__ import annotations

import ast
import json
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
import exp21d1_runtime_adapter_executor as mod_21d1
import exp21d2_unified_compile_and_verify as mod_21d2
import exp21d3_single_episode_entry as mod_21d3
mod_20c = mod_21d2.mod_20c
audit_esdf_local_credibility = mod_21d2.audit_esdf_local_credibility
gripper_gap_to_command = mod_21d2.gripper_gap_to_command


class TestExp21DRuntimeAndEntry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx_20a = mod_20a.load_and_verify_exp20a_context()
        cls.sb = mod_21d2._build_synthetic_clean_bundle(cls.ctx_20a)
        cls.sph = mod_21d2.get_cached_sphere_model(mod_21d2.PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
        cls.synth_ok = mod_21d2.compile_and_verify_unified_plan_21d2(
            plan_id="ut_exp21d_synth_clean",
            source_mode="synthetic_fixture_offline_only",
            group_key="synthetic_clean",
            candidate_id="synth_ut_0001",
            selected_flip_180=False,
            path_compilation_mode="fixed_dp_simplified",
            raw_segments=cls.sb["dense_segs"],
            open_pre_mm=cls.sb["open_pre_mm"],
            open_close_mm=cls.sb["open_close_mm"],
            held_T_link6_obj=cls.sb["held_T"],
            held_local_min_m=cls.sb["held_lmin"],
            held_local_max_m=cls.sb["held_lmax"],
            target_spec=cls.sb["target_spec"],
            target_T=cls.sb["target_T"],
            target_proxy_dict=cls.sb["target_proxy_dict"],
            target_points_w=cls.sb["target_points_w"],
            grasp=None,
            obs_corrected=None,
            validator=cls.sb["validator"],
            static_fixture_shapes=cls.sb["static_shapes"],
            esdf_grid=cls.sb["esdf_grid"],
            cred_audit=cls.sb["cred_audit"],
            sph_model=cls.sph,
            f1_q_actual=cls.sb["q_start"],
            f1_base_pose=cls.sb["base_pose_w"],
            f1_opening_m=cls.sb["opening_m"],
            map_key=cls.sb["map_key"],
            target_proxy_sha256=cls.sb["target_proxy_sha256"],
            apply_fixed_dp_simplify=True,
            allow_mock_dispatch_if_limited_pass=True,
            eval_grid_mode="all_waypoints_plus_midpoints",
        )

    def test_01_d1_real_runtime_contract_shape_and_all_13_cases(self) -> None:
        """核验 StrictSimulationRuntimeCpuDouble 仅暴露真实 SimulationRuntime 接口，且 13/13 场景全部通过。"""
        rt = mod_21d1.StrictSimulationRuntimeCpuDouble(
            initial_arm_q=self.sb["q_start"].tolist(),
            initial_base_pose_2d=list(self.sb["base_pose_w"]),
        )
        # 绝不暴露自定义 CPU 宿主独有字段/方法
        self.assertFalse(hasattr(rt, "base_pose_w"))
        self.assertFalse(hasattr(rt, "collision_snapshot"))
        self.assertFalse(hasattr(rt, "notify_sim_stage_for_fault_injection_only"))
        self.assertFalse(hasattr(rt, "read_online_target_observation"))

        st = rt.robot_state()
        for k in (
            "valid",
            "ready",
            "reset_generation",
            "timestamp_sim_s",
            "base_position_world_m",
            "base_quaternion_wxyz",
            "arm_q",
            "arm_target",
            "gripper_actual",
            "gripper_target",
            "contact_safety",
        ):
            self.assertIn(k, st)
        self.assertNotIn("base_pose_w", st)

        # 统一合成正例通过 21D2 后，直接送入 21D1 全部 13 项真实接口反例与正例
        self.assertEqual(self.synth_ok["verdict"]["final_status"], mod_21d2.STATUS_LIMITED_OFFLINE_PASS)
        rep = mod_21d1.run_21d1_runtime_adapter_suite(
            synth_plan=self.synth_ok["plan_dict"],
            synth_attestation=self.synth_ok["attestation"],
        )
        self.assertTrue(rep["all_cases_passed"], msg=json.dumps(rep["cases"], ensure_ascii=False, indent=2))
        self.assertEqual(rep["n_cases"], 13)
        self.assertEqual(rep["n_cases_passed"], 13)
        by_id = {c["case_id"]: c for c in rep["cases"]}
        self.assertTrue(by_id["D1_01_normal_as_real_runtime_shape"]["completed_all_stages"])
        self.assertTrue(by_id["D1_01_normal_as_real_runtime_shape"]["posthoc_overall_pass"])
        self.assertFalse(by_id["D1_02_full_sensor_no_online_tracker_insufficient_stop"]["completed_all_stages"])
        self.assertIn("insufficient_online_target_tracker", str(by_id["D1_02_full_sensor_no_online_tracker_insufficient_stop"]["abort_reason"]))
        self.assertFalse(by_id["D1_03_codex_switch_entity_target_to_obs_can"]["completed_all_stages"])
        self.assertFalse(by_id["D1_04_codex_invalid_valid_ready_false_cs_none"]["completed_all_stages"])
        self.assertEqual(by_id["D1_04_codex_invalid_valid_ready_false_cs_none"]["dispatched_commands_count"], 0)
        self.assertFalse(by_id["D1_05_codex_step_returns_none_at_10"]["completed_all_stages"])
        self.assertTrue(by_id["D1_13_switch_between_two_allowed_obj_entities"]["contact_entity_switched"])
        self.assertTrue(all(c["post_abort_commands_count"] == 0 for c in rep["cases"]))

    def test_02_d2_fail_closed_input_anomalies_and_real_0035_zero_format_errors(self) -> None:
        """核验 derive_verdict_strict_21d2 6 项缺项/NaN 均判 INPUT_INVALID，且真实 0035 零格式错、零下发、口径纠正。"""
        base_a = self.synth_ok["audit"]
        anom_inputs = {
            "empty_per_segment": {**base_a, "per_segment": {}},
            "missing_union_sat": {
                **base_a,
                "per_segment": {k: {**v, "full_120hz_union_box_sat": None} for k, v in base_a["per_segment"].items()},
            },
            "missing_opening_b2": {
                **base_a,
                "opening_stages": {k: {**v, "b2_volume_by_part": None} for k, v in base_a["opening_stages"].items()},
            },
            "missing_fingers": {
                **base_a,
                "per_segment": {
                    **base_a["per_segment"],
                    "micro_lift": {
                        **base_a["per_segment"]["micro_lift"],
                        "full_120hz_b2_volume": {
                            **base_a["per_segment"]["micro_lift"]["full_120hz_b2_volume"],
                            "by_part": {
                                pk: pv
                                for pk, pv in base_a["per_segment"]["micro_lift"]["full_120hz_b2_volume"]["by_part"].items()
                                if pk != "fingers"
                            },
                        },
                    },
                },
            },
            "nan_min_self": {
                **base_a,
                "per_segment": {
                    **base_a["per_segment"],
                    "micro_lift": {**base_a["per_segment"]["micro_lift"], "min_self_mm": float("nan")},
                },
            },
            "empty_dict": {},
        }
        for name, aud in anom_inputs.items():
            v = mod_21d2.derive_verdict_strict_21d2(aud)
            self.assertEqual(v["final_status"], mod_21d2.STATUS_INPUT_INVALID, msg=name)
            self.assertFalse(v["independent_geom_ok"], msg=name)
            self.assertFalse(v["eligible_for_physical_submission"], msg=name)

        # 真实冻结 0035 经统一编译器 -> 真实公共 evaluate_spheres_against_esdf_volume -> 21D1 执行器（零格式错、零下发）
        rep_20b = json.loads((mod_21d2.FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
        gkey, cid = "single_view_F1", "edgegrasp_std_0035"
        prec = next(r for r in rep_20b["groups"][gkey]["candidates"] if r["candidate_id"] == cid)
        gctx = self.ctx_20a["groups_ctx"][gkey]
        grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
        t_sha = str(self.ctx_20a["groups_summary"][gkey]["predicted_target_proxy_sha256"])
        plan_npz = mod_21d2.FROZEN_EXP20_DIR / prec["plan_npz_rel"]
        binding = mod_20c.validate_plan_binding_and_semantics_20d(
            plan_npz_path=plan_npz,
            plan_record=prec,
            grasp=grasp,
            obs_corrected=gctx["obs_corrected"],
            target_spec=gctx["target_spec"],
            target_T=gctx["target_T"],
            target_proxy_dict=gctx["target_proxy_dict"],
            validator=gctx["validator"],
            esdf_grid=gctx["esdf_grid"],
            f1_q_actual=self.ctx_20a["f1_q_actual"],
            f1_base_pose=self.ctx_20a["f1_base_pose"],
            f1_opening_m=self.ctx_20a["f1_opening_m"],
        )
        with np.load(plan_npz, allow_pickle=False) as z:
            raw_segs = {s: np.asarray(z[f"seg__{s}"], dtype=np.float64) for s in mod_21d2.REQUIRED_MOTION_SEGMENTS}
            op_pre = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
            op_cls = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
            h_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
            h_lo = np.asarray(z["held_local_min_m"], dtype=np.float64)
            h_hi = np.asarray(z["held_local_max_m"], dtype=np.float64)

        res35 = mod_21d2.compile_and_verify_unified_plan_21d2(
            plan_id="ut_real_0035_simp",
            source_mode="real_frozen_20d",
            group_key=gkey,
            candidate_id=cid,
            selected_flip_180=bool(prec["selected_flip_180"]),
            path_compilation_mode="fixed_dp_simplified",
            raw_segments=raw_segs,
            open_pre_mm=op_pre,
            open_close_mm=op_cls,
            held_T_link6_obj=h_T,
            held_local_min_m=h_lo,
            held_local_max_m=h_hi,
            target_spec=gctx["target_spec"],
            target_T=gctx["target_T"],
            target_proxy_dict=gctx["target_proxy_dict"],
            target_points_w=gctx["obs_corrected"].target_points_w,
            grasp=grasp,
            obs_corrected=gctx["obs_corrected"],
            validator=gctx["validator"],
            static_fixture_shapes=gctx["static_37"],
            esdf_grid=gctx["esdf_grid"],
            cred_audit=audit_esdf_local_credibility(gctx["esdf_grid"]),
            sph_model=self.sph,
            f1_q_actual=self.ctx_20a["f1_q_actual"],
            f1_base_pose=self.ctx_20a["f1_base_pose"],
            f1_opening_m=self.ctx_20a["f1_opening_m"],
            map_key=str(prec["map_key"]),
            target_proxy_sha256=t_sha,
            input_binding_ok=bool(binding["valid"]),
            input_binding_errors=list(binding["all_reasons"]),
            apply_fixed_dp_simplify=True,
            allow_mock_dispatch_if_limited_pass=False,
            eval_grid_mode="all_waypoints_plus_midpoints",
        )
        self.assertEqual(res35["audit"]["map_dimensions_xyz_m"], [0.8, 0.8, 0.6])
        self.assertEqual(res35["audit"]["total_120hz_cmd_ticks"], 2343)
        self.assertEqual(res35["verdict"]["final_status"], mod_21d2.STATUS_CONFIRMED_CONFLICT)
        self.assertTrue(res35["verdict"]["has_b2_direct_conflict"])
        self.assertTrue(res35["verdict"]["has_b2_insufficient_evidence"])
        self.assertGreater(res35["audit"]["link_volume_coverage_totals"]["xarm_link4"]["center_oob"], 0)
        self.assertGreater(res35["audit"]["link_volume_coverage_totals"]["xarm_link6"]["volume_oob"], 0)

        rt35 = mod_21d1.StrictSimulationRuntimeCpuDouble(
            initial_arm_q=self.ctx_20a["f1_q_actual"].tolist(),
            initial_base_pose_2d=list(self.ctx_20a["f1_base_pose"]),
            initial_opening=gripper_gap_to_command(float(self.ctx_20a["f1_opening_m"])),
        )
        ex35 = mod_21d1.RuntimeAdaptedGraspExecutor21D1().execute_plan(
            plan_dict=res35["plan_dict"],
            attestation=res35["attestation"],
            runtime=rt35,
            expected_map_version_hash=str(gctx["esdf_grid"].map_version_hash()),
            expected_target_proxy_sha256=t_sha,
        )
        self.assertFalse(ex35["dispatched"])
        self.assertEqual(ex35["dispatched_commands_count"], 0)
        self.assertTrue(any("ext=0" in e for e in ex35["gate_errors"]), msg=ex35["gate_errors"])
        for bad_tok in ("invalid_retract_mode", "final_dispatched_waypoints_not_independently_verified", "status=None", "ext=None"):
            self.assertFalse(any(bad_tok in e for e in ex35["gate_errors"]), msg=ex35["gate_errors"])

    def test_03_d2_single_variable_isolation_same_entry(self) -> None:
        """核验纯许可、纯几何早停、纯 B2 直接冲突、纯 B2 未知缺证四类单变量隔离探针共用同一编译核验入口。"""
        # 1) 纯许可拒绝
        res_perm = mod_21d2.compile_and_verify_unified_plan_21d2(
            plan_id="ut_perm_only",
            source_mode="synthetic_fixture_offline_only",
            group_key="synthetic_clean",
            candidate_id="synth_ut_0001",
            selected_flip_180=False,
            path_compilation_mode="fixed_dp_simplified",
            raw_segments=self.sb["dense_segs"],
            open_pre_mm=self.sb["open_pre_mm"],
            open_close_mm=self.sb["open_close_mm"],
            held_T_link6_obj=self.sb["held_T"],
            held_local_min_m=self.sb["held_lmin"],
            held_local_max_m=self.sb["held_lmax"],
            target_spec=self.sb["target_spec"],
            target_T=self.sb["target_T"],
            target_proxy_dict=self.sb["target_proxy_dict"],
            target_points_w=self.sb["target_points_w"],
            grasp=None,
            obs_corrected=None,
            validator=self.sb["validator"],
            static_fixture_shapes=self.sb["static_shapes"],
            esdf_grid=self.sb["esdf_grid"],
            cred_audit=self.sb["cred_audit"],
            sph_model=self.sph,
            f1_q_actual=self.sb["q_start"],
            f1_base_pose=self.sb["base_pose_w"],
            f1_opening_m=self.sb["opening_m"],
            map_key=self.sb["map_key"],
            target_proxy_sha256=self.sb["target_proxy_sha256"],
            apply_fixed_dp_simplify=True,
            allow_mock_dispatch_if_limited_pass=False,
            eval_grid_mode="all_waypoints_plus_midpoints",
        )
        self.assertEqual(res_perm["verdict"]["final_status"], mod_21d2.STATUS_LIMITED_OFFLINE_PASS)
        rt = mod_21d1.StrictSimulationRuntimeCpuDouble(
            initial_arm_q=self.sb["q_start"].tolist(), initial_base_pose_2d=list(self.sb["base_pose_w"])
        )
        ex = mod_21d1.RuntimeAdaptedGraspExecutor21D1().execute_plan(
            plan_dict=res_perm["plan_dict"],
            attestation=res_perm["attestation"],
            runtime=rt,
            expected_map_version_hash=str(self.sb["esdf_grid"].map_version_hash()),
            expected_target_proxy_sha256=str(self.sb["target_proxy_sha256"]),
        )
        self.assertFalse(ex["dispatched"])
        self.assertTrue(all(("permission_gate" in e or "attestation_forbids_dispatch" in e) for e in ex["gate_errors"]))

        # 2) 纯几何早停并标明 untested_segments
        segs_sc = dict(self.sb["dense_segs"])
        segs_sc["free_to_pregrasp"] = mod_20c.build_executor_dispatched_polyline(self.sb["dense_segs"]["free_to_pregrasp"], mode="pregrasp_transit_2seg")
        res_geom = mod_21d2.compile_and_verify_unified_plan_21d2(
            plan_id="ut_geom_early",
            source_mode="synthetic_fixture_offline_only",
            group_key="synthetic_clean",
            candidate_id="synth_geom",
            selected_flip_180=False,
            path_compilation_mode="shortcut_2seg_probe",
            raw_segments=segs_sc,
            open_pre_mm=self.sb["open_pre_mm"],
            open_close_mm=self.sb["open_close_mm"],
            held_T_link6_obj=self.sb["held_T"],
            held_local_min_m=self.sb["held_lmin"],
            held_local_max_m=self.sb["held_lmax"],
            target_spec=self.sb["target_spec"],
            target_T=self.sb["target_T"],
            target_proxy_dict=self.sb["target_proxy_dict"],
            target_points_w=self.sb["target_points_w"],
            grasp=None,
            obs_corrected=None,
            validator=self.sb["validator"],
            static_fixture_shapes=self.sb["static_shapes"],
            esdf_grid=self.sb["esdf_grid"],
            cred_audit=self.sb["cred_audit"],
            sph_model=self.sph,
            f1_q_actual=self.sb["q_start"],
            f1_base_pose=self.sb["base_pose_w"],
            f1_opening_m=self.sb["opening_m"],
            map_key=self.sb["map_key"],
            target_proxy_sha256=self.sb["target_proxy_sha256"],
            apply_fixed_dp_simplify=False,
            early_reject_on_deterministic_conflict=True,
            eval_grid_mode="all_waypoints_plus_midpoints",
        )
        self.assertEqual(res_geom["verdict"]["final_status"], "GEOMETRY_CONFLICT")
        self.assertFalse(res_geom["verdict"]["independent_geom_ok"])
        self.assertGreater(len(res_geom["audit"]["untested_segments_due_to_early_reject"]), 0)
        # 反例：若人为声明 early_rejected_incomplete=True 却没有任何确定性冲突，仍须判 INPUT_INVALID，绝不能给出 PASS！
        v_fake_early = mod_21d2.derive_verdict_strict_21d2({
            **self.synth_ok["audit"],
            "early_rejected_incomplete": True,
            "untested_segments_due_to_early_reject": ["post_lift"],
            "per_segment": {k: v for k, v in self.synth_ok["audit"]["per_segment"].items() if k != "post_lift"},
        })
        self.assertEqual(v_fake_early["final_status"], mod_21d2.STATUS_INPUT_INVALID)
        self.assertFalse(v_fake_early["independent_geom_ok"])

    def test_04_d3_single_episode_entry_early_exits_and_policy_guards(self) -> None:
        """核验 21D3 统一单幕入口的缺 F1、错幕、规划失败、Oracle/冻结计划禁令，以及范围对照表字段。"""
        with tempfile.TemporaryDirectory(prefix="exp21d3_ut_") as td:
            out_root = Path(td)

            def _good_cap(c: mod_21d3.EpisodeRunConfig) -> dict:
                return {
                    "frames": {
                        "O": {"run_id": c.run_id, "rel_path": "captures/O/frame.npz", "sync_verified": True, "eligible_as_trusted_planning_start": True},
                        "F1": {
                            "run_id": c.run_id, "rel_path": "captures/F1/frame.npz",
                            "sync_verified": True, "eligible_as_trusted_planning_start": True,
                            "q_arm_rad": self.sb["q_start"].tolist(), "base_pose_2d": list(self.sb["base_pose_w"]), "opening_m": self.sb["opening_m"],
                        },
                    }
                }

            # 1) 缺 F1 -> S1 提前退出
            cfg_miss = mod_21d3.EpisodeRunConfig(run_id="ut_ep_miss_f1", run_dir=out_root / "miss")
            entry_miss = mod_21d3.SingleEpisodePipelineEntry21D3(
                cfg=cfg_miss,
                capture_backend=lambda c: {"frames": {"O": {"run_id": c.run_id, "rel_path": "captures/O/frame.npz", "sync_verified": True, "eligible_as_trusted_planning_start": True}}},
                seg_filter_backend=lambda c, cap: {"ok": False},
                map_b2_backend=lambda c, cap, seg: {"ok": False},
                candidate_backend=lambda c, seg: {"ok": False},
                planner_backend=lambda c, cand, b2: {"ok": False},
                runtime_factory=lambda c, cv: (None, None, []),
            )
            r_miss = entry_miss.run()
            self.assertEqual(r_miss["outcome"], "EARLY_EXIT_CAPTURE_INCOMPLETE")
            self.assertEqual(r_miss["real_physics_steps_advanced"], 0)
            self.assertFalse(r_miss["eligible_for_physical_submission"])

            # 2) 错幕 run_id -> S1 提前退出
            cfg_wrong = mod_21d3.EpisodeRunConfig(run_id="ut_ep_expected", run_dir=out_root / "wrong")
            entry_wrong = mod_21d3.SingleEpisodePipelineEntry21D3(
                cfg=cfg_wrong,
                capture_backend=lambda c: {
                    "frames": {
                        "O": {"run_id": c.run_id, "rel_path": "captures/O/frame.npz", "sync_verified": True, "eligible_as_trusted_planning_start": True},
                        "F1": {"run_id": "ut_ep_OTHER_EPISODE", "rel_path": "captures/F1/frame.npz", "sync_verified": True, "eligible_as_trusted_planning_start": True},
                    }
                },
                seg_filter_backend=lambda c, cap: {"ok": False},
                map_b2_backend=lambda c, cap, seg: {"ok": False},
                candidate_backend=lambda c, seg: {"ok": False},
                planner_backend=lambda c, cand, b2: {"ok": False},
                runtime_factory=lambda c, cv: (None, None, []),
            )
            r_wrong = entry_wrong.run()
            self.assertEqual(r_wrong["outcome"], "EARLY_EXIT_WRONG_EPISODE_BINDING")

            # 3) 禁止仿真真值/Oracle 掩膜回退 -> S2 拦截
            cfg_oracle = mod_21d3.EpisodeRunConfig(run_id="ut_ep_oracle", run_dir=out_root / "oracle")
            entry_oracle = mod_21d3.SingleEpisodePipelineEntry21D3(
                cfg=cfg_oracle,
                capture_backend=_good_cap,
                seg_filter_backend=lambda c, cap: {"ok": True, "used_sim_gt_mask": True, "target_proxy_sha256": "x"},
                map_b2_backend=lambda c, cap, seg: {"ok": False},
                candidate_backend=lambda c, seg: {"ok": False},
                planner_backend=lambda c, cand, b2: {"ok": False},
                runtime_factory=lambda c, cv: (None, None, []),
            )
            r_oracle = entry_oracle.run()
            self.assertEqual(r_oracle["outcome"], "EARLY_EXIT_POLICY_VIOLATION")

            # 4) 禁止加载冻结计划 -> S5 拦截
            cfg_frz = mod_21d3.EpisodeRunConfig(run_id="ut_ep_frozen", run_dir=out_root / "frozen")
            entry_frz = mod_21d3.SingleEpisodePipelineEntry21D3(
                cfg=cfg_frz,
                capture_backend=_good_cap,
                seg_filter_backend=lambda c, cap: {"ok": True, "used_sim_gt_mask": False, "used_oracle": False, "target_proxy_sha256": self.sb["target_proxy_sha256"], "target_spec": self.sb["target_spec"], "target_T": self.sb["target_T"], "target_proxy_dict": self.sb["target_proxy_dict"], "target_points_w": self.sb["target_points_w"]},
                map_b2_backend=lambda c, cap, seg: {"ok": True, "run_id": c.run_id, "view_order": ["O", "F1"], "esdf_grid": self.sb["esdf_grid"], "validator": self.sb["validator"], "static_shapes": self.sb["static_shapes"], "map_key": self.sb["map_key"]},
                candidate_backend=lambda c, seg: {"ok": True, "selected_candidate": {"candidate_id": "c1", "selected_flip_180": False}},
                planner_backend=lambda c, cand, b2: {"ok": True, "loaded_from_frozen_archive": True},
                runtime_factory=lambda c, cv: (None, None, []),
            )
            r_frz = entry_frz.run()
            self.assertEqual(r_frz["outcome"], "EARLY_EXIT_PLANNER_FAILED")

        # 5) 未来受控 C06 与严格全传感双栏对比完整存在且默认禁止物理执行
        tbl = mod_21d3.build_scope_comparison_table()
        self.assertFalse(tbl["default_physical_execution_allowed"])
        self.assertGreaterEqual(len(tbl["scope_A_controlled_c06_known_static_single_target"]["verifiable_mechanical_questions"]), 3)
        self.assertGreaterEqual(len(tbl["scope_B_strict_full_sensor_autonomy"]["unmet_requirements_blocking_autonomous_claim"]), 3)

    def test_05_static_ast_zero_isaac_and_zero_custom_runtime_hooks(self) -> None:
        """静态 AST 审计 exp21D 全部 4 份脚本：零 Isaac 导入、零 eval_target_pos_w、零虚构宿主属性/方法调用。"""
        banned_imports = {"isaacsim", "isaaclab", "omni", "pxr", "carb"}
        banned_code_symbols = {
            "eval_target_pos_w",
            "notify_sim_stage_for_fault_injection_only",
            "read_online_target_observation",
            "collision_snapshot",
            "only_owned_ids",
        }
        for fn in (
            "exp21d1_runtime_adapter_executor.py",
            "exp21d2_unified_compile_and_verify.py",
            "exp21d3_single_episode_entry.py",
            "run_exp21d_pipeline.py",
        ):
            src = (EXP21_LAUNCH / fn).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned_imports)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned_imports)
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, banned_code_symbols, f"Forbidden attr {node.attr} in {fn}")
                elif isinstance(node, ast.Name):
                    self.assertNotIn(node.id, banned_code_symbols, f"Forbidden name {node.id} in {fn}")
                elif isinstance(node, ast.keyword) and node.arg is not None:
                    self.assertNotIn(node.arg, banned_code_symbols, f"Forbidden kwarg {node.arg} in {fn}")


if __name__ == "__main__":
    unittest.main()
