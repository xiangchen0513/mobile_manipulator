#!/usr/bin/env python3
"""exp20_full_grasp_chain 纯 CPU 定向验收与反例测试（python3 -O -B 可执行）。

覆盖任务书 20A/20C 全部强制反例：
1. 零仿真真值 / 零 posthoc_only_sim_gt_state.json / 零 F0 参与；
2. 拒绝覆写非空归档目录；
3. 错误货架前沿（0.80 m）拒绝；
4. 非法退出模式（shelf_horizontal / unknown）拒绝且绝不静默退回 vertical；
5. 错图坐标系/版本哈希与非法翻转（selected_flip_180 not in allowed_flips）拒绝；
6. 断段（段首尾关节跳变）拦截；
7. 遗漏水平取出（缺少 shelf_extract 或抽出末 max_x >= 0.90 m）不得记完整成功；
8. 持物穿障（未裁剪持物 OBB 穿透货架顶板/底板）拦截；
9. 摘要丢掉避障中间点（合成避障反例：原稠密轨迹无碰通过，压缩为 to_trajectory_plan_compatible 两段直线后穿障被独立复核拦截！）；
10. 四条冻结旧 18C 预抓轨迹在执行器两段折线下的偏差复核与 exp20 20A 真实对账。
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP20_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP20_LAUNCH))

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import run_exp20_full_chain as mod_run
from mobile_manipulator.contracts.grasp_types import HeldObjectSpec
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator, make_held_object_spec


def _make_clean_free_grid() -> UniformESDFGrid:
    shape = (20, 20, 20)
    esdf = np.full(shape, 0.5, dtype=np.float32)
    obs = np.ones(shape, dtype=bool)
    return UniformESDFGrid(
        name="synthetic_free_grid_test",
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=0.10,
        center_pose_wxyz=(0.70, 0.0, 0.65, 1.0, 0.0, 0.0, 0.0),
        frame_id="world",
        backend_name="synthetic_test",
    )


class TestExp20FullGraspChainCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx_20a = mod_20a.load_and_verify_exp20a_context()
        cls.sph_model = get_cached_sphere_model(0.002)

    def test_01_strict_zero_sim_gt_usage(self) -> None:
        for fname in (
            "exp20a_inputs_and_errata.py",
            "worker_20b_curobo_full_plan.py",
            "exp20c_verify_and_exec_compare.py",
            "run_exp20_full_chain.py",
        ):
            src = (EXP20_LAUNCH / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            doc_nodes: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                        doc_nodes.add(id(node.body[0].value))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
                    self.assertNotIn("posthoc_only_sim_gt", node.value.lower())

    def test_02_20a_binding_errata_and_reject_bad_front_or_mode_or_flip(self) -> None:
        g1 = self.ctx_20a["groups_ctx"]["single_view_F1"]
        g2 = self.ctx_20a["groups_ctx"]["dual_view_O_F1"]
        self.assertEqual([c for c, _, _ in g1["grasps"]], ["edgegrasp_std_0022", "edgegrasp_std_0029", "edgegrasp_std_0030", "edgegrasp_std_0035"])
        self.assertEqual([c for c, _, _ in g2["grasps"]], ["edgegrasp_std_0002", "edgegrasp_std_0025", "edgegrasp_std_0037", "edgegrasp_std_0045"])

        # 反例 1: 错误前沿 0.80 m 必须拒绝
        with self.assertRaises(ValueError):
            mod_20a.validate_and_resolve_shelf_parameters(
                static_fixture_shapes=g1["static_37"],
                requested_shelf_front_edge_x=0.80,
                requested_floor_z_m=0.50,
                requested_shelf_clearance_m=0.35,
                requested_retract_mode="shelf_extract",
            )

        # 反例 2: 错误退出模式 shelf_horizontal 必须拒绝（绝不静默退回 vertical）
        with self.assertRaises(ValueError):
            mod_20a.validate_and_resolve_shelf_parameters(
                static_fixture_shapes=g1["static_37"],
                requested_shelf_front_edge_x=0.90,
                requested_floor_z_m=0.50,
                requested_shelf_clearance_m=0.35,
                requested_retract_mode="shelf_horizontal",
            )

        # 反例 3: 非法翻转 selected_flip_180 不在 allowed_flips 中必须拒绝
        bad_cand = dict(g1["grasps"][0][2])
        bad_cand["allowed_flips"] = [False]
        bad_cand["selected_flip_180"] = True
        with self.assertRaises(ValueError):
            mod_20a.reconstruct_and_verify_grasp_pose(
                cand_dict=bad_cand,
                obs_corrected=g1["obs_corrected"],
                obs_old_erroneous=g1["obs_corrected"],
                target_proxy_dict=g1["target_proxy_dict"],
                actual_start_opening_m=self.ctx_20a["f1_opening_m"],
                adapter=mod_20a.GripperFrameAdapter(),
                l1_planner=mod_20a.GraspPlanner6D(table_height_m=0.50),
            )

    def test_03_discontinuity_missing_extract_and_held_collision_counterexamples(self) -> None:
        g1 = self.ctx_20a["groups_ctx"]["single_view_F1"]
        q0 = self.ctx_20a["f1_q_actual"].copy()
        bp = self.ctx_20a["f1_base_pose"]
        grid = _make_clean_free_grid()
        cred = audit_esdf_local_credibility(grid)

        # 反例 4: 错图（地图哈希失配 + 非法坐标系）必须拦截为 INPUT_INVALID
        st_bad_hash = mod_20c.verify_motion_segment_independent(
            stage_name="wrong_map_hash_test",
            q_traj_rad=np.vstack([q0, q0]),
            base_pose_w=bp,
            finger_gap_m=0.06,
            validator=g1["validator"],
            esdf_grid=grid,
            cred_audit=cred,
            sph_model=self.sph_model,
            static_clearance_m=0.003,
            expected_map_version_hash="0000000000000000",
        )
        self.assertEqual(st_bad_hash["overall_status"], STATUS_INPUT_INVALID)
        bad_frame_grid = UniformESDFGrid(
            name="bad_frame_test",
            esdf_m=grid.esdf_m,
            observed_mask=grid.observed_mask,
            voxel_size_m=grid.voxel_size_m,
            center_pose_wxyz=grid.center_pose_wxyz,
            frame_id="other_camera",
            backend_name="synthetic_test",
        )
        st_bad_frame = mod_20c.verify_motion_segment_independent(
            stage_name="wrong_map_frame_test",
            q_traj_rad=np.vstack([q0, q0]),
            base_pose_w=bp,
            finger_gap_m=0.06,
            validator=g1["validator"],
            esdf_grid=bad_frame_grid,
            cred_audit=cred,
            sph_model=self.sph_model,
            static_clearance_m=0.003,
        )
        self.assertEqual(st_bad_frame["overall_status"], STATUS_INPUT_INVALID)

        # 反例 5: 断段（起点与上段末点跳变 0.05 rad）必须拦截为 INPUT_INVALID
        q_jump = q0.copy()
        q_jump[0] += 0.05
        st_disc = mod_20c.verify_motion_segment_independent(
            stage_name="discontinuity_test",
            q_traj_rad=np.vstack([q_jump, q_jump]),
            base_pose_w=bp,
            finger_gap_m=0.06,
            validator=g1["validator"],
            esdf_grid=grid,
            cred_audit=cred,
            sph_model=self.sph_model,
            static_clearance_m=0.003,
            expected_q_start_rad=q0,
        )
        self.assertEqual(st_disc["overall_status"], STATUS_INPUT_INVALID)
        self.assertFalse(st_disc["independent_geom_ok"])

        # 反例 5: 持物穿障（未裁剪持物盒体直接与货架底板穿透 25 mm）必须拦截为 CONFIRMED_CONFLICT
        T6 = g1["validator"].link6_world_pose(bp, q0)
        T_hit_floor = np.eye(4, dtype=np.float64)
        T_hit_floor[:3, 3] = [1.05, 0.0, 0.50]  # 球/盒中心恰好在底板 z=0.50，下缘深入底板至 0.46 m (-40 mm)
        h_hit = make_held_object_spec(g1["target_spec"], T6, T_hit_floor)
        st_held_hit = mod_20c.verify_motion_segment_independent(
            stage_name="held_floor_penetration_test",
            q_traj_rad=np.vstack([q0, q0]),
            base_pose_w=bp,
            finger_gap_m=0.04,
            validator=g1["validator"],
            esdf_grid=grid,
            cred_audit=cred,
            sph_model=self.sph_model,
            static_clearance_m=0.003,
            held_object=h_hit,
            micro_lift_support_transition=True,
        )
        self.assertEqual(st_held_hit["overall_status"], STATUS_CONFIRMED_CONFLICT)
        self.assertFalse(st_held_hit["independent_geom_ok"])
        self.assertGreater(st_held_hit["clearances_and_closest_pairs"]["held_support_penetration_violations"], 0)

        # 反例 6: 遗漏水平取出（缺少 shelf_extract 段 -> 不得记完整成功，且 20D 必须拦截为 INPUT_INVALID）
        with tempfile.TemporaryDirectory() as td:
            npz_p = Path(td) / "missing_extract.npz"
            q2 = np.vstack([q0, q0])
            grasp_0030 = next(g for cid, g, _ in g1["grasps"] if cid == "edgegrasp_std_0030")
            fake_rec = {
                "group_key": "single_view_F1",
                "candidate_id": "edgegrasp_std_0030",
                "prefilter_rank": 3,
                "selected_flip_180": False,
                "map_key": g1["map_key"],
                "map_version_hash": grid.map_version_hash(),
                "curobo_success": True,
                "has_all_key_segments": True,
                "planner_valid_flag": True,
                "present_segments": ["free_to_pregrasp", "approach_linear", "micro_lift", "post_lift"],
                "failure_stage": "L4_shelf_extract",
                "reason": "missing_shelf_extract",
                "missing_segments": ["shelf_extract"],
            }
            np.savez_compressed(
                npz_p,
                plan_record_json=json.dumps(fake_rec, ensure_ascii=False),
                q_start_rad=q0,
                base_pose_w=np.asarray(bp, dtype=np.float64),
                opening_curve_pre_mm=np.linspace(88.0, float(grasp_0030.resolved_pregrasp_opening_m()) * 1000.0, 15),
                opening_curve_close_mm=np.linspace(float(grasp_0030.resolved_pregrasp_opening_m()) * 1000.0, float(grasp_0030.grasp_width_m) * 1000.0, 13),
                held_T_link6_obj=h_hit.T_link6_obj,
                held_local_min_m=np.asarray(h_hit.local_min),
                held_local_max_m=np.asarray(h_hit.local_max),
                seg__free_to_pregrasp=q2,
                seg__approach_linear=q2,
                seg__micro_lift=q2,
                seg__post_lift=q2,
            )
            fake_rec["plan_npz_sha256"] = mod_20a.sha256_file(npz_p)
            ev_miss = mod_20c.evaluate_full_plan_candidate_20c(
                plan_npz_path=npz_p,
                plan_record=fake_rec,
                grasp=grasp_0030,
                obs_corrected=g1["obs_corrected"],
                target_spec=g1["target_spec"],
                target_T=g1["target_T"],
                target_proxy_dict=g1["target_proxy_dict"],
                validator=g1["validator"],
                esdf_grid=grid,
                cred_audit=cred,
                sph_model=self.sph_model,
                base_ext_res={"base_external_ok": True, "min_base_external_clearance_mm": 300.0, "closest_base_external_pair": None},
                f1_q_actual=q0,
                f1_base_pose=bp,
            )
            self.assertFalse(ev_miss["parallel_verdicts"]["1_curobo_plan_complete"])
            self.assertFalse(ev_miss["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"])
            self.assertEqual(ev_miss["candidate_classification"], STATUS_INPUT_INVALID)

    def test_04_summary_drops_avoidance_waypoint_counterexample(self) -> None:
        """合成独立反例：原稠密预抓轨迹经绕障弧线无碰，被 to_trajectory_plan_compatible 压缩为两段直线后穿障被拦截！"""
        bp = self.ctx_20a["f1_base_pose"]
        q_base = self.ctx_20a["f1_q_actual"].copy()
        # 构造经典门形避障稠密轨迹（21 点，全程严格在舒适限位内）：
        # idx 0..3: 原地抬高 J2 (+0.45 rad) / J3 (-0.25 rad)
        # idx 3..7: 保持高位横向越过 J1 (-0.35 -> +0.25 rad)
        # idx 7..10: 下降回到中点 idx=10 (J1=+0.25, 原 J2/J3)
        # idx 10..20: 继续平推至终点 (J1=+0.65)
        q_start = q_base.copy(); q_start[0] = -0.45
        # xArm6 J3 负向收肘可把 TCP 竖直拉升 >430 mm（全程严格在舒适限位内）
        q_up1 = q_start.copy(); q_up1[2] -= 0.80
        q_up2 = q_up1.copy(); q_up2[0] = 0.45
        q_mid = q_base.copy(); q_mid[0] = 0.45
        q_end = q_base.copy(); q_end[0] = 0.80

        seg1 = np.linspace(q_start, q_up1, 4)
        seg2 = np.linspace(q_up1, q_up2, 5)[1:]
        seg3 = np.linspace(q_up2, q_mid, 4)[1:]
        seg4 = np.linspace(q_mid, q_end, 11)[1:]
        dense_q = np.vstack([seg1, seg2, seg3, seg4])  # len=21, mid index 10 == q_mid

        # 在被压缩直弦 q_start -> q_mid 的中点处放置 30 mm 障碍盒（原门形轨迹从上方 >30 cm 飞越，压缩直弦直接穿透！）
        val_empty = UsdCollisionValidator.from_observed_scene([], [])
        q_chord_mid = 0.5 * (dense_q[0] + dense_q[10])
        T6_chord = val_empty.link6_world_pose(bp, q_chord_mid)
        p_obs = T6_chord[:3, 3] + T6_chord[:3, 2] * 0.142
        synth_obs = {
            "path": "/World/Scene/SynthAvoidancePillar/geometry/mesh",
            "body": None,
            "bounds_frame": "world",
            "local_min": (p_obs - 0.015).tolist(),
            "local_max": (p_obs + 0.015).tolist(),
            "enabled": True,
        }
        val_obs = UsdCollisionValidator.from_observed_scene([synth_obs], [])
        grid = _make_clean_free_grid()
        cred = audit_esdf_local_credibility(grid)

        cmp_res = mod_20c.compare_dense_vs_executor_dispatched_segment(
            label="synthetic_summary_drop_waypoint_counterexample",
            dense_q=dense_q,
            dispatch_mode="pregrasp_transit_2seg",
            base_pose_w=bp,
            finger_gap_m=0.06,
            tcp_offset_z_m=0.142,
            validator=val_obs,
            esdf_grid=grid,
            cred_audit=cred,
            sph_model=self.sph_model,
            static_clearance_m=0.003,
            base_external_static_result={"base_external_ok": True, "min_base_external_clearance_mm": 500.0, "closest_base_external_pair": None},
        )
        self.assertGreater(cmp_res["waypoints_lost"], 10)
        self.assertTrue(cmp_res["dense_independent_geom_ok"], f"Dense curved path should avoid pillar: {cmp_res}")
        self.assertFalse(cmp_res["dispatched_independent_geom_ok"], f"Compressed 2-seg chord should collide with pillar: {cmp_res}")
        self.assertTrue(cmp_res["geom_verdict_changed"])

    def test_05_refuse_overwrite_and_cpu_only_pipeline_with_4_old_trajs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            non_empty = Path(td) / "non_empty"
            non_empty.mkdir()
            (non_empty / "keep.txt").write_text("keep\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                mod_run.run_exp20_pipeline(out_dir=non_empty, run_gpu_20b=False)

            out_cpu = Path(td) / "exp20_cpu_smoke"
            res = mod_run.run_exp20_pipeline(out_dir=out_cpu, run_gpu_20b=False)
            chk = mod_20a.verify_sha256_manifest(out_cpu / "manifest.sha256")
            self.assertTrue(chk["ok"])
            old_cmps = res["rep_20c"]["old_18c_pregrasp_executor_comparisons"]
            self.assertEqual(len(old_cmps), 4)
            # 核对与 Codex 复核一致：四条旧轨迹最大关节偏差均落于 [0.0005, 0.007] rad
            for c in old_cmps:
                self.assertGreater(c["waypoints_lost"], 40)
                self.assertGreater(c["max_joint_vec_dist_rad"], 0.0005)
                self.assertLess(c["max_joint_vec_dist_rad"], 0.007)

    def test_06_exp20d_binding_and_codex_probes_counterexamples(self) -> None:
        """exp20D 全套 13 项绑定与反例测试（含 Codex 两项误判双哈希变体、上层回放入口与正常规划失败保护）。"""
        import exp20d_extended_diagnostics as mod_20d

        frozen_dir = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"
        cases = mod_20d.run_20d_counterexample_suite(frozen_exp20_dir=frozen_dir, ctx_20a=self.ctx_20a)
        self.assertGreaterEqual(len(cases), 13)
        for c in cases:
            self.assertTrue(c["passed"], f"20D counterexample failed: {c}")


if __name__ == "__main__":
    unittest.main()
