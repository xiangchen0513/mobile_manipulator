#!/usr/bin/env python3
"""exp21B 统一离线编排入口（21B1 假成功与中止修复 + 21B2 公共控制语义与分段简化重核 + 21B3 体素归因与 8 图对照）。

支持两阶段运行，严格最小化 GPU 依赖：
- `--stage cpu_b1_b2_b3_prep`：纯 CPU 执行 21B1（含 21A 基线 vs 21B1 修正版对照）、21B2（真实 InProcessCommands/ArmTargetState + 0035/0037 耗时与分段简化重核 + 合成绕障捷径负例）与 21B3 纯 CPU 体素归因 + 合成贴边邻物负例；
- （独立单次 GPU 步：`env_nvblox` 运行 `exp21b3_voxel_attribution_and_gpu_worker.py` 生成 8 张对照图）
- `--stage finalize_after_gpu`：纯 CPU 读取 8 张对照图完成微抬联合盒重叠复核、局部投影叠图可视化、完整准入清单与 manifest.sha256 封存。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp21a_exec_plan as mod_21a_plan
import exp21a_mock_runtime as mod_21a_rt
import exp21b1_verified_executor as mod_21b1
import exp21b2_public_ctrl_and_simplify as mod_21b2
import exp21b3_voxel_attribution_and_gpu_worker as mod_21b3
import run_exp21a_offline_prep as mod_21a_prep
from mobile_manipulator.contracts.gripper_geometry import OFFLINE_USD_COLLIDERS_PATH, gripper_gap_to_command
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"
FROZEN_EXP20D_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck"
FROZEN_EXP21A_DIR = ROOT / "generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep"


def run_21b1_before_vs_after_suite(*, ctx_20a: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """复现 Codex exec_check.py 全部 21A 缺陷反例并在 21B1 修正版上做同口径对照，同时核验真实 0035/0037 联合盒否决传递。"""
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    bp_syn = ctx_20a["f1_base_pose"]
    dense_segs, q_start_syn, open_pre_syn, open_close_syn = mod_21a_prep.build_synthetic_shelf_fixture_segments(ctx_20a["f1_q_actual"])
    free_grid = mod_21a_prep.build_clean_synthetic_free_grid()
    val_empty = UsdCollisionValidator.from_observed_scene([], [])
    q_chord_mid = 0.5 * (dense_segs["free_to_pregrasp"][0] + dense_segs["free_to_pregrasp"][10])
    T6_chord = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_obs = T6_chord[:3, 3] + T6_chord[:3, 2] * 0.142
    val_pillar = UsdCollisionValidator.from_observed_scene(
        [{"path": "/World/Scene/SynthAvoidancePillar/geometry/mesh", "body": None, "bounds_frame": "world", "local_min": (p_obs - 0.015).tolist(), "local_max": (p_obs + 0.015).tolist(), "enabled": True}],
        [],
    )
    synth_plan = mod_21a_plan.compile_synthetic_fixture_plan(
        plan_id="exp21b1_synth_dense_valid",
        base_pose_w=bp_syn,
        q_start_rad=q_start_syn,
        dense_segs=dense_segs,
        open_pre_mm=open_pre_syn,
        open_close_mm=open_close_syn,
        validator=val_pillar,
        esdf_grid=free_grid,
        sph_model=sph,
        compile_mode="full_dense_segments",
    )
    synth_att = mod_21b1.attach_synthetic_attestation(synth_plan)

    ex_old = mod_21a_rt.OfflineVerifiedPlanExecutor()
    ex_new = mod_21b1.RevisedVerifiedPlanExecutor21B1()

    # 1) 14 项正例/反例对照（涵盖 Codex 全部 9 项 + 单侧接触/无接触证据/保持缺观测/2项残余推进空步检验）
    comparisons = []

    def _run_21b1_case(case_id: str, expected_ok: bool, *, mutate_plan=None, q_init_offset=0.0, init_open=1.0, fault_spec=None, expect_substr: str = "", check_empty_ticks: bool = False) -> dict[str, Any]:
        p = deepcopy(synth_plan)
        att = deepcopy(synth_att)
        if mutate_plan is not None:
            mutate_plan(p, att)
        q0 = np.array(p["f1_q_start_rad"], dtype=np.float64)
        q0[0] += float(q_init_offset)
        rt = mod_21b1.RevisedMockFeedbackRuntime21B1(
            initial_arm_q=q0, initial_base_pose_w=p["base_pose_w"], initial_opening_norm=init_open, fault_spec=fault_spec
        )
        tr = ex_new.execute_plan_offline(
            p, att, rt, expected_map_version_hash=synth_plan["map_version_hash"], expected_target_proxy_sha256=synth_plan["target_proxy_sha256"]
        )
        dq1 = dq5 = None
        if check_empty_ticks:
            q_snap = rt.q_actual.copy()
            rt.step()
            dq1 = float(np.max(np.abs(rt.q_actual - q_snap)))
            for _ in range(4):
                rt.step()
            dq5 = float(np.max(np.abs(rt.q_actual - q_snap)))
        if expected_ok:
            passed = bool(
                tr["completed_all_stages"]
                and len(tr["hidden_receipt_failures"]) == 0
                and tr["post_abort_commands_count"] == 0
                and tr["old_commands_stopped"]
                and tr["active_commands_at_exit"] == {}
                and tr["eligible_for_physical_submission"] is False
            )
        else:
            passed = bool(
                (not tr["completed_all_stages"])
                and tr["post_abort_commands_count"] == 0
                and (not expect_substr or expect_substr in str(tr["abort_reason"]))
                and ((not check_empty_ticks) or (dq1 == 0.0 and dq5 == 0.0 and tr["old_commands_stopped"]))
            )
        return {
            "case_id": case_id,
            "passed": passed,
            "gate_passed": tr["gate_check"]["gate_passed"],
            "dispatched": tr["dispatched"],
            "completed_all_stages": tr["completed_all_stages"],
            "hidden_receipt_failures": tr["hidden_receipt_failures"],
            "aborted_at_stage": tr["aborted_at_stage"],
            "abort_reason": tr["abort_reason"],
            "post_abort_commands_count": tr["post_abort_commands_count"],
            "old_commands_stopped": tr["old_commands_stopped"],
            "dq_after_1_empty_tick": dq1,
            "dq_after_5_empty_ticks": dq5,
            "closing_cmd_lifecycle": tr.get("closing_cmd_lifecycle"),
            "steps": rt.steps,
        }

    # 先测正常例（记录闭合生命周期，证明零隐性超时、零活动残留）
    normal_res = _run_21b1_case("C01_normal_synth_no_hidden_timeout", True)
    comparisons.append({**normal_res, "old_21a_behavior": "闭合命令步528变target_generated并于步872在外抬阶段隐性timed_out，仍报成功"})

    # 测量正常例步数以精确在最后一步注入 30 mm 漂移！
    normal_final_step = int(normal_res["steps"])

    comparisons.append({**_run_21b1_case("C02_wrong_start_q_020rad", False, q_init_offset=0.20, expect_substr="runtime_actual_q_mismatch_plan_start"), "old_21a_behavior": "未校验起点q，误放行并报完成"})
    comparisons.append({**_run_21b1_case("C03_wrong_opening_020", False, init_open=0.20, expect_substr="runtime_start_opening_mismatch"), "old_21a_behavior": "未校验初始开度，误放行并报完成"})
    comparisons.append({
        **_run_21b1_case(
            "C04_new_wp_0002rad_with_recomputed_plan_digest",
            False,
            mutate_plan=lambda p, att: (p["stages"][1]["waypoints_rad"][1].__setitem__(0, p["stages"][1]["waypoints_rad"][1][0] + 0.002), p.__setitem__("canonical_payload_sha256", mod_21a_plan.compute_canonical_plan_sha256(p))),
            expect_substr="plan_payload_modified_after_verification",
        ),
        "old_21a_behavior": "重算计划自身摘要后沿用旧通过布尔值，误放行",
    })
    comparisons.append({
        **_run_21b1_case(
            "C05_invalid_cmd_units_g022_keep_mm_recomputed_digest",
            False,
            mutate_plan=lambda p, att: (p["stages"][0]["g_cmd_curve"].__setitem__(-1, 0.22), p.__setitem__("canonical_payload_sha256", mod_21a_plan.compute_canonical_plan_sha256(p))),
            expect_substr="opening_mm_vs_g_cmd_unit_mismatch",
        ),
        "old_21a_behavior": "重算摘要后以错误 g_cmd=0.22 下发并报完成",
    })
    comparisons.append({**_run_21b1_case("C06_close_no_motion_stuck_at_preopen", False, fault_spec={"type": "close_no_motion", "stage": "3_closing"}, expect_substr="close_no_motion_progress"), "old_21a_behavior": "开度>0.06 自动置已夹持并报完成"})
    comparisons.append({**_run_21b1_case("C07_close_rejected_status", False, fault_spec={"type": "close_rejected", "stage": "3_closing"}, expect_substr="close_rejected"), "old_21a_behavior": "忽略 rejected 状态并报完成"})
    comparisons.append({**_run_21b1_case("C08_close_unilateral_contact_only", False, fault_spec={"type": "close_unilateral_only", "stage": "3_closing"}, expect_substr="close_unilateral_contact_only"), "old_21a_behavior": "未区分单/双侧接触"})
    comparisons.append({**_run_21b1_case("C09_close_missing_contact_evidence", False, fault_spec={"type": "close_no_contact_evidence", "stage": "3_closing"}, expect_substr="close_insufficient_contact_evidence"), "old_21a_behavior": "仅凭开度>0.06 自动置持物"})
    comparisons.append({**_run_21b1_case("C10_close_empty_to_2mm", False, fault_spec={"type": "target_lost_empty_close", "stage": "3_closing"}, expect_substr="target_lost_gripper_closed_empty"), "old_21a_behavior": "已拦截（21B1 保持拒绝且禁盲抬/开爪）"})
    comparisons.append({**_run_21b1_case("C11_hold_reentry_x_102m", False, fault_spec={"type": "hold_reentry", "stage": "7_hold_2s"}, expect_substr="hold_object_reentered_shelf"), "old_21a_behavior": "保持期漏检出界，误报完成"})
    comparisons.append({**_run_21b1_case("C12_last_step_drift_30mm", False, fault_spec={"type": "base_drift", "stage": "7_hold_2s", "drift_x_m": 0.030, "only_on_last_hold_step": True, "trigger_step": normal_final_step}, expect_substr="base_drift_exceeded"), "old_21a_behavior": "最后一步 step() 后未复检漂移，误报完成"})
    comparisons.append({**_run_21b1_case("C13_hold_missing_online_target_obs", False, fault_spec={"type": "none", "online_target_obs_available": False}, expect_substr="insufficient_online_"), "old_21a_behavior": "直接读取模拟真值，未区分缺观测"})
    comparisons.append({**_run_21b1_case("C14_base_drift_abort_stops_old_arm_cmd", False, fault_spec={"type": "base_drift", "stage": "5_shelf_extract", "drift_x_m": 0.028}, expect_substr="base_drift_exceeded", check_empty_ticks=True), "old_21a_behavior": "中止后 arm_moving=True，空推1步 dq=0.002917 rad"})
    comparisons.append({**_run_21b1_case("C15_receipt_evicted_abort_stops_old_arm_cmd", False, fault_spec={"type": "receipt_evicted", "stage": "1_free_to_pregrasp"}, expect_substr="receipt_evicted", check_empty_ticks=True), "old_21a_behavior": "中止后 arm_moving=True，空推1步 dq=0.007083 rad"})
    comparisons.append({**_run_21b1_case("C16_external_superseded_does_not_cancel_external_owner", False, fault_spec={"type": "superseded", "stage": "5_shelf_extract"}, expect_substr="command_superseded", check_empty_ticks=True), "old_21a_behavior": "未验证不误取消外部接管命令"})

    # 2) 真实冻结 0035 与 0037 编译与联合盒直接重叠传递校验（含缺联合盒拒绝反例）
    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    rep_20d = json.loads((FROZEN_EXP20D_DIR / "20d_recheck_report.json").read_text(encoding="utf-8"))
    real_plan_checks = []
    for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
        gctx = ctx_20a["groups_ctx"][gkey]
        grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
        prec = next(c for c in rep_20b["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
        ev20d = next(c for c in rep_20d["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
        ub_20d = rep_20d["held_union_and_b2_voxel_box_audits"][f"{gkey}::{cid}"]
        t_sha = ctx_20a["groups_summary"][gkey]["predicted_target_proxy_sha256"]

        p_real, att_real = mod_21b1.compile_real_20d_plan_to_exp21b(
            plan_npz_path=FROZEN_EXP20_DIR / prec["plan_npz_rel"],
            plan_record=prec,
            eval_20d=ev20d,
            union_box_audit_20d=ub_20d,
            grasp=grasp,
            target_proxy_sha256=t_sha,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )
        rt_r = mod_21b1.RevisedMockFeedbackRuntime21B1(
            initial_arm_q=ctx_20a["f1_q_actual"],
            initial_base_pose_w=ctx_20a["f1_base_pose"],
            initial_opening_norm=gripper_gap_to_command(ctx_20a["f1_opening_m"]),
        )
        tr_r = ex_new.execute_plan_offline(
            p_real, att_real, rt_r, expected_map_version_hash=prec["map_version_hash"], expected_target_proxy_sha256=t_sha
        )
        # 缺联合盒审计不得称已完整核验测试
        p_no_ub, att_no_ub = mod_21b1.compile_real_20d_plan_to_exp21b(
            plan_npz_path=FROZEN_EXP20_DIR / prec["plan_npz_rel"],
            plan_record=prec,
            eval_20d=ev20d,
            union_box_audit_20d=None,
            grasp=grasp,
            target_proxy_sha256=t_sha,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )
        tr_no_ub = ex_new.execute_plan_offline(
            p_no_ub, att_no_ub, rt_r, expected_map_version_hash=prec["map_version_hash"], expected_target_proxy_sha256=t_sha
        )
        real_plan_checks.append({
            "plan_id": p_real["plan_id"],
            "dispatched": tr_r["dispatched"],
            "dispatched_commands_count": tr_r["dispatched_commands_count"],
            "union_box_direct_overlap_carried": bool(
                any("union_box_b2_direct_overlap" in r for r in tr_r["gate_check"]["errors"])
                and p_real["verification_gate"]["union_box_audit_summary"]["micro_lift_direct_overlap_samples"] == 76
            ),
            "missing_union_box_rejected": bool("missing_union_box_audit_incomplete_verification" in tr_no_ub["gate_check"]["errors"]),
            "gate_errors": tr_r["gate_check"]["errors"],
            "passed": bool(
                (not tr_r["dispatched"])
                and tr_r["dispatched_commands_count"] == 0
                and any("union_box_b2_direct_overlap" in r for r in tr_r["gate_check"]["errors"])
                and ("missing_union_box_audit_incomplete_verification" in tr_no_ub["gate_check"]["errors"])
            ),
        })

    out_obj = {
        "schema": "exp21b1_before_vs_after_report_v1",
        "step_528_to_872_root_cause_explanation": (
            "在 21A 正常例中，3_closing 于步 513 提交了 submit_gripper_target(0.0, timeout_s=3.0)；"
            "夹爪受模拟杯壁阻挡停在 0.38（步 528），因 |0.38 - 0.0| > 0.03 进入 target_generated 而未弹出 _active['gripper']。"
            "21A 离开 3_closing 时未收尾或接管该命令，使其滞留至 4.275 + 3.0 = 7.275 s（步 872，外抬阶段）触发 timed_out。"
            "21B1 在确认闭合进展、独立双侧接触源与开度稳定后，下发无超时稳态夹持接管命令（handover hold），在进入微抬前清零悬空计时器；"
            "同时明示真实物理持力需求与公共 InProcessCommands 超时/到位规则的最小接口改造建议。"
        ),
        "all_cases_passed": bool(all(c["passed"] for c in comparisons) and all(r["passed"] for r in real_plan_checks)),
        "n_cases": len(comparisons),
        "n_cases_passed": sum(1 for c in comparisons if c["passed"]),
        "cases": comparisons,
        "real_frozen_plans_union_veto_checks": real_plan_checks,
    }
    (out_dir / "21b1_exec_fixes_report.json").write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_obj


def run_21b2_suite(*, ctx_20a: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    """执行 21B2：真实公共控制接口验证 + 0035/0037 时长核算与固定规则分段简化完整重核 + 合成绕障捷径负例。"""
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    pub_ctrl = mod_21b2.run_public_control_semantics_tests(ctx_20a["f1_q_actual"], ctx_20a["f1_base_pose"])

    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    real_simplify = {}
    for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
        gctx = ctx_20a["groups_ctx"][gkey]
        grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
        prec = next(c for c in rep_20b["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
        cred = audit_esdf_local_credibility(gctx["esdf_grid"])
        base_ext = mod_20c.check_fixed_base_external_static_separated(base_pose_w=ctx_20a["f1_base_pose"], static_fixture_shapes=gctx["static_37"])
        real_simplify[f"{gkey}::{cid}"] = mod_21b2.analyze_real_plan_timing_and_simplification(
            plan_npz_path=FROZEN_EXP20_DIR / prec["plan_npz_rel"],
            plan_record=prec,
            grasp=grasp,
            obs_corrected=gctx["obs_corrected"],
            target_spec=gctx["target_spec"],
            target_T=gctx["target_T"],
            target_proxy_dict=gctx["target_proxy_dict"],
            target_points_w=gctx["obs_corrected"].target_points_w,
            validator=gctx["validator"],
            esdf_grid=gctx["esdf_grid"],
            cred_audit=cred,
            sph_model=sph,
            base_ext_res=base_ext,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )

    # 复测合成绕障路径：固定规则保留绕障弯弧通过，而激进捷径（丢弃绕障中段）必须被独立重核拒绝！
    bp_syn = ctx_20a["f1_base_pose"]
    dense_segs, q_start_syn, _, _ = mod_21a_prep.build_synthetic_shelf_fixture_segments(ctx_20a["f1_q_actual"])
    free_grid = mod_21a_prep.build_clean_synthetic_free_grid()
    cred_free = audit_esdf_local_credibility(free_grid)
    val_empty = UsdCollisionValidator.from_observed_scene([], [])
    q_chord_mid = 0.5 * (dense_segs["free_to_pregrasp"][0] + dense_segs["free_to_pregrasp"][10])
    T6_c = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_obs = T6_c[:3, 3] + T6_c[:3, 2] * 0.142
    val_pillar = UsdCollisionValidator.from_observed_scene(
        [{"path": "/World/Scene/SynthAvoidancePillar/geometry/mesh", "body": None, "bounds_frame": "world", "local_min": (p_obs - 0.015).tolist(), "local_max": (p_obs + 0.015).tolist(), "enabled": True}],
        [],
    )
    q_dp, idxs_dp = mod_21b2.simplify_segment_fixed_rule(dense_segs["free_to_pregrasp"])
    q_shortcut = mod_20c.build_executor_dispatched_polyline(dense_segs["free_to_pregrasp"], mode="pregrasp_transit_2seg")
    base_ok = {"base_external_ok": True, "min_base_external_clearance_mm": 500.0, "closest_base_external_pair": None}
    re_dp = mod_20c.verify_motion_segment_independent(
        stage_name="synth_dp_fixed_rule", q_traj_rad=q_dp, base_pose_w=bp_syn, finger_gap_m=0.06, validator=val_pillar, esdf_grid=free_grid, cred_audit=cred_free, sph_model=sph, static_clearance_m=0.003, base_external_static_result=base_ok
    )
    re_sc = mod_20c.verify_motion_segment_independent(
        stage_name="synth_shortcut_2seg", q_traj_rad=q_shortcut, base_pose_w=bp_syn, finger_gap_m=0.06, validator=val_pillar, esdf_grid=free_grid, cred_audit=cred_free, sph_model=sph, static_clearance_m=0.003, base_external_static_result=base_ok
    )
    synth_avoid_cmp = {
        "dense_waypoints": int(len(dense_segs["free_to_pregrasp"])),
        "fixed_dp_rule_waypoints": int(len(q_dp)),
        "fixed_dp_kept_indices": idxs_dp,
        "fixed_dp_geom_ok": bool(re_dp["independent_geom_ok"]),
        "shortcut_2seg_waypoints": int(len(q_shortcut)),
        "shortcut_2seg_geom_ok": bool(re_sc["independent_geom_ok"]),
        "shortcut_rejected_as_required": bool(re_dp["independent_geom_ok"] and (not re_sc["independent_geom_ok"])),
    }

    out_obj = {
        "schema": "exp21b2_public_control_and_simplification_v1",
        "eligible_for_physical_submission": False,
        "public_control_semantics": pub_ctrl,
        "real_plans_timing_and_simplification": real_simplify,
        "synthetic_avoidance_simplification_vs_shortcut": synth_avoid_cmp,
        "public_interface_minimal_recommendations": [
            {
                "item": "1. 连续轨迹多航点平滑段接口（或支持非停顿过渡）",
                "basis": "ArmTargetState.move() 每次强制 MIN_DURATION_S=0.5 s 且从上一指令停顿启动，导致 0035/0037 的 209 段稠密轨迹仅命令生成即需 104.5 s；采用固定规则分段简化并重核后可降至约 10–15 s，而若未来需跟踪密集避障段，建议在公共侧提供带时间参数的连续航点跟踪器而非逐点停顿调用 move()。",
            },
            {
                "item": "2. 闭合接触持力与超时解耦语义",
                "basis": "公共 InProcessCommands 对有 timeout_s 的夹爪闭合命令（目标 0.0）在遇物体阻挡停稳后持续标 target_generated 并最终 timed_out；建议支持“经独立接触确认后显式转入无超时接触保持态”，避免晚到超时且不削弱 ContactSafety。",
            },
            {
                "item": "3. 120 Hz 电子驻车不污染 128 容量命令回执表",
                "basis": "T4 实证每步调用 submit_base_velocity 会在长臂命令完成弹出 active 后 1 步内淘汰其回执；持续驻车应复用 runtime.base_command 通道或将 base 速度历史与 arm/gripper 离散命令回执分表存储。",
            },
        ],
    }
    (out_dir / "21b2_public_ctrl_and_simplify_report.json").write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_obj


def render_21b_visualizations(
    *,
    out_dir: Path,
    rep_b1: Mapping[str, Any],
    rep_b2: Mapping[str, Any],
    frames_data: Mapping[str, Mapping[str, Any]],
    gpu_maps_eval: Mapping[str, Any] | None,
    synth_adj_loss: Mapping[str, Any],
) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk_candidates = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((f for f in cjk_candidates if f in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # === 图 1：21B3 局部叠图（F1 & O 目标掩膜边缘 +1/+2 px 外扩 + [40,46,11]/[42,45,11] 投影）+ 8图 ESDF 对照 + 贴边障碍误删曲线 ===
    fig = plt.figure(figsize=(18.5, 6.2), dpi=170)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.22)

    grid_2v = load_esdf_grid_npz(mod_21b3.EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_2v_O_F1_filtered.npz")
    centers_all = grid_2v.voxel_centers_in_frame()
    vs = float(grid_2v.voxel_size_m)
    half_vs = 0.5 * vs

    for idx_v, tag in enumerate(("F1", "O")):
        ax = fig.add_subplot(gs[0, idx_v])
        fd = frames_data[tag]
        fr = fd["frame"]
        rgb = np.asarray(fr["rgb"])
        tmask = fd["exclude_mask_orig"]
        d1 = mod_21b3._dilate_mask_euclid(tmask, 1)
        d2 = mod_21b3._dilate_mask_euclid(tmask, 2)
        T = np.asarray(fr["T_world_optical"], dtype=np.float64)
        K = np.asarray(fr["K"], dtype=np.float64)

        pts_uv = {}
        for v_ijk in mod_21b3.TARGET_VOXELS:
            vc = np.asarray(centers_all[v_ijk], dtype=np.float64)
            pc = (vc - T[:3, 3]) @ T[:3, :3]
            uv = (K @ pc)[:2] / pc[2]
            pts_uv[v_ijk] = uv
        cu_mid = int(round(np.mean([p[0] for p in pts_uv.values()])))
        cv_mid = int(round(np.mean([p[1] for p in pts_uv.values()])))
        win = 36
        H_img, W_img = tmask.shape
        x0, x1 = max(0, cu_mid - win), min(W_img, cu_mid + win)
        y0, y1 = max(0, cv_mid - win), min(H_img, cv_mid + win)

        ax.imshow(rgb[y0:y1, x0:x1], extent=[x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5])
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), tmask[y0:y1, x0:x1].astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=1.5)
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), d1[y0:y1, x0:x1].astype(float), levels=[0.5], colors=["#FFD600"], linewidths=1.1, linestyles="--")
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), d2[y0:y1, x0:x1].astype(float), levels=[0.5], colors=["#FF3D00"], linewidths=1.1, linestyles=":")

        for v_ijk, col, mk, offset_xy in (
            ((40, 46, 11), "#FF1744", "o", (5, -10)),
            ((42, 45, 11), "#D500F9", "s", (5, 8)),
        ):
            uv = pts_uv[v_ijk]
            vc = np.asarray(centers_all[v_ijk], dtype=np.float64)
            corners = vc[None, :] + np.array(list(product((-half_vs, half_vs), repeat=3)), dtype=np.float64)
            c_uv = []
            for cp in corners:
                cpc = (cp - T[:3, 3]) @ T[:3, :3]
                c_uv.append((K @ cpc)[:2] / cpc[2])
            c_uv = np.asarray(c_uv)
            ax.scatter(c_uv[:, 0], c_uv[:, 1], s=14, c=col, alpha=0.55, marker=".")
            ax.scatter([uv[0]], [uv[1]], s=60, c=col, edgecolors="white", linewidths=1.1, marker=mk, zorder=6)
            ax.annotate(
                f"{list(v_ijk)}",
                (uv[0], uv[1]),
                xytext=offset_xy,
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc=col, alpha=0.85, ec="none"),
            )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xlabel("像素 u（青=原掩膜 黄虚=+1px 红点=+2px）", fontsize=8.4)
        ax.set_ylabel("像素 v", fontsize=8.4)
        ax.set_title(f"{'A' if idx_v == 0 else 'B'}. {tag} 视图残余体素中心与 8 角点投影", fontsize=10.0, fontweight="bold")

    # Panel C: 合成贴边邻物前缘像素误删比例 vs 障碍间距（+1/+2 px 外扩负例）
    ax_c = fig.add_subplot(gs[0, 2])
    for tag, lbl, col, ls_s in (
        ("F1", "F1 (0.34m)", "#2980B9", "-"),
        ("O", "O (0.49m)", "#D35400", "--"),
        ("shelf_front_0.80m_K_F1", "货架前 (0.80m)", "#27AE60", "-."),
    ):
        sub = [r for r in synth_adj_loss["cases"] if r["camera_view"] == tag]
        gs_mm = [r["gap_mm"] for r in sub]
        ax_c.plot(gs_mm, [r["dilate1px_front_edge_deleted_ratio"] * 100.0 for r in sub], color=col, ls=ls_s, marker="o", lw=1.7, ms=4.5, label=f"{lbl} +1px前缘误删")
        ax_c.plot(gs_mm, [r["dilate2px_front_edge_deleted_ratio"] * 100.0 for r in sub], color=col, ls=":", marker="s", lw=1.5, ms=4.0, label=f"{lbl} +2px前缘误删")
    ax_c.set_xlabel("邻物距目标投影轮廓间隙 (mm)", fontsize=8.8)
    ax_c.set_ylabel("邻物最近表面前缘误删比例 (%)", fontsize=8.8)
    ax_c.set_ylim(-5, 115)
    ax_c.set_title("C. 合成贴边障碍负例：掩膜外扩吞噬真实邻物风险", fontsize=9.8, fontweight="bold")
    ax_c.legend(loc="upper right", fontsize=6.9, ncol=1)
    ax_c.grid(True, alpha=0.25, ls=":")

    fig.suptitle("exp21B3：微抬残余体素 [40,46,11] / [42,45,11] 局部掩膜投影与外扩误删邻物负例", fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = viz_dir / "exp21b3_voxel_projection_and_adj_loss.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved["b3_projection_and_adj_loss"] = str(p1.relative_to(out_dir))

    # === 图 2：21B2 稠密 vs 固定规则分段简化时长/偏差对照 + 21B3 8图 ESDF 对照 ===
    fig2, axes2 = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=170)
    ax_t = axes2[0]
    cids = ["single_view_F1::edgegrasp_std_0035", "dual_view_O_F1::edgegrasp_std_0037"]
    x_pos = np.arange(len(cids))
    d_durs = [rep_b2["real_plans_timing_and_simplification"][k]["dense_public_arm_duration_s"] for k in cids]
    s_durs = [rep_b2["real_plans_timing_and_simplification"][k]["simplified_public_arm_duration_s"] for k in cids]
    s_incs = [rep_b2["real_plans_timing_and_simplification"][k]["simplified_total_increments"] for k in cids]
    b1 = ax_t.bar(x_pos - 0.18, d_durs, width=0.32, color="#7F8C8D", label="原稠密路径（209 段，公共接口时长）")
    b2 = ax_t.bar(x_pos + 0.18, s_durs, width=0.32, color="#2E86C1", label=f"固定规则简化（DP={mod_21b2.FIXED_DP_TOL_RAD} rad）")
    for b, v in zip(b1, d_durs):
        ax_t.text(b.get_x() + b.get_width() * 0.5, v + 1.5, f"{v:.1f}s\n(209段)", ha="center", va="bottom", fontsize=8.2)
    for b, v, ni in zip(b2, s_durs, s_incs):
        ax_t.text(b.get_x() + b.get_width() * 0.5, v + 1.5, f"{v:.1f}s\n({ni}段)", ha="center", va="bottom", fontsize=8.2)
    ax_t.set_xticks(x_pos)
    ax_t.set_xticklabels(["单视 0035（仍拒执行）", "双视 0037（仍拒执行）"], fontsize=9.2)
    ax_t.set_ylim(0, 144)
    ax_t.set_ylabel("ArmTargetState 理论命令生成总时长 (s)", fontsize=9.0)
    ax_t.set_title("A. 21B2 公共控制接口时长对比（原否决全部保留）", fontsize=10.2, fontweight="bold")
    ax_t.legend(loc="upper right", fontsize=8.0)
    ax_t.grid(axis="y", alpha=0.25, ls=":")

    ax_g = axes2[1]
    if gpu_maps_eval is not None and gpu_maps_eval.get("maps"):
        mnames = [s["map_name"] for s in mod_21b3.GPU_8_MAP_SPECS if s["map_name"] in gpu_maps_eval["maps"]]
        y_m = np.arange(len(mnames))[::-1]
        for idx_row, (yi, m) in enumerate(zip(y_m, mnames)):
            v1 = gpu_maps_eval["maps"][m]["target_voxels"]["[40,46,11]"]
            v2 = gpu_maps_eval["maps"][m]["target_voxels"]["[42,45,11]"]
            a1, o1 = float(v1["esdf_mm"]), bool(v1["eff_obs"])
            a2, o2 = float(v2["esdf_mm"]), bool(v2["eff_obs"])
            # 观测体素绘制真实 ESDF 值（-0.0 mm 用窄柱标注于 0 处）；未观测/哨兵值绘灰斜纹块置于右侧，避免 10000 mm 压扁坐标轴
            if o1:
                w1 = a1 if abs(a1) > 0.5 else -1.2
                ax_g.barh(yi + 0.17, w1, height=0.30, color="#E74C3C", alpha=0.88,
                          label="[40,46,11] 已观测 ESDF (mm)" if idx_row == 0 else None)
            else:
                ax_g.barh(yi + 0.17, 14.0, left=2.0, height=0.30, color="#D5D8DC", edgecolor="#E74C3C", hatch="///", alpha=0.85,
                          label="[40,46,11] 未观测/转未知" if idx_row == 1 else None)
            if o2:
                w2 = a2 if abs(a2) > 0.5 else -1.2
                ax_g.barh(yi - 0.17, w2, height=0.30, color="#8E44AD", alpha=0.88,
                          label="[42,45,11] 已观测 ESDF (mm)" if idx_row == 1 else None)
            else:
                ax_g.barh(yi - 0.17, 14.0, left=2.0, height=0.30, color="#EBDEF0", edgecolor="#8E44AD", hatch="///", alpha=0.85,
                          label="[42,45,11] 未观测/转未知" if idx_row == 0 else None)
            s1 = f"{a1:.1f}mm" if o1 else "未知(未观)"
            s2 = f"{a2:.1f}mm" if o2 else (f"未知(原值{a2:.0f})" if abs(a2) < 9000 else "未知(未观)")
            sat_u = gpu_maps_eval["maps"][m].get("micro_lift_union_check", {}).get("sat_overlap_samples", "-")
            ax_g.text(17.5, yi, f"[40]={s1} | [42]={s2} | 微抬叠={sat_u}", va="center", fontsize=7.6)
        ax_g.axvline(0.0, color="#2C3E50", lw=1.2, ls="--")
        ax_g.set_yticks(y_m)
        ax_g.set_yticklabels(mnames, fontsize=8.3)
        ax_g.set_xlim(-46, 86)
        ax_g.set_xticks([-40, -30, -20, -10, 0])
        ax_g.set_xlabel("已观测 ESDF (mm) | 右侧斜纹 = 未观测/转未知（绝非自由）", fontsize=8.5)
        ax_g.set_title("B. 21B3 GPU 8图建图对照（归因专用外扩不作默认策略）", fontsize=9.8, fontweight="bold")
        ax_g.legend(loc="lower left", fontsize=7.2, framealpha=0.92)
        ax_g.grid(axis="x", alpha=0.25, ls=":")
    else:
        ax_g.text(0.5, 0.5, "GPU 8-map 未运行（仅 CPU 归因）", ha="center", va="center", fontsize=11)
        ax_g.axis("off")

    fig2.tight_layout()
    p2 = viz_dir / "exp21b_timing_and_gpu_8map_comparison.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)
    saved["b2_b3_timing_and_gpu_8map"] = str(p2.relative_to(out_dir))
    return saved


def build_c06_single_episode_minimal_checklist() -> dict[str, Any]:
    """给出后续受控 C06 单幕仿真的最小准入清单（严格区分受控已知静障假设与全传感口径，保留未覆盖区）。"""
    return {
        "policy_warning": "本清单仅作评审参考，严禁自行启用假设或启动 Isaac 仿真。",
        "controlled_known_static_assumption_scope": [
            "显式声明采用已知 exp04_rack35_mixed 37 静障盒 + 固定底盘 6 形状外部静障检查，仅适用于无额外未建模动态障碍的受控 C06 单目标单幕验证；",
            "显式保留机械臂后段（link1–link4）与底盘 100% 位于局部 B2 盒外、腕部近距/相机后方无传感覆盖的未覆盖区域声明，绝不将其标注为全向无盲区。",
        ],
        "full_sensor_evidence_scope_still_missing": [
            "腕部盲区仍需额外视角补观，后臂与底盘动态障碍仍需底盘广角深度或 3D LiDAR（与实车 MID360 对齐）外部传感接入。",
        ],
        "minimum_gates_before_first_controlled_c06_episode": [
            "1. 公共侧薄执行入口（待授权）：支持消费经独立重核与凭证绑定的固定规则简化/稠密最终航点表，消除 95% 航点丢失与 104.5 s 逐点停顿开销；",
            "2. 公共侧闭合与中止收尾语义（待授权）：修复 target_generated 与 succeeded 混淆、支持接触确认后的无超时持力收尾、中止时通过公开 cancel_commands 真正停止机械臂/夹爪推进，保持期每步（含末步）检验出界与漂移；",
            "3. 同幕新鲜在线闭环：禁止复放旧 F1 文件或旧轨迹；必须当幕同步采图 -> 预测分割 -> 本体过滤 -> B2 建图 -> 候选 -> 完整规划 -> 含 19D 底盘与 20D 联合盒的独立重核 -> 凭证绑定；",
            "4. 残余体素与物理验证边界：保留 [40,46,11]/[42,45,11] 边界体素的诚实记录（不以盲目外扩掩膜作为默认策略），将真实物理接触建立、摩擦滑移、2 s 稳定保持与 ContactSafety 全程开启作为单幕首要观测指标。",
        ],
    }


def write_manifests(*, out_dir: Path, ctx_20a: Mapping[str, Any]) -> None:
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    src_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        ROOT / "mobile_manipulator/sim/commands.py",
        ROOT / "mobile_manipulator/control/arm_target.py",
        ROOT / "mobile_manipulator/control/gripper_target.py",
        ROOT / "mobile_manipulator/control/contact_safety.py",
        ROOT / "mobile_manipulator/perception/mappers/nvblox_mapper.py",
        EXP21_LAUNCH / "exp21a_exec_plan.py",
        EXP21_LAUNCH / "exp21a_mock_runtime.py",
        EXP21_LAUNCH / "exp21b1_verified_executor.py",
        EXP21_LAUNCH / "exp21b2_public_ctrl_and_simplify.py",
        EXP21_LAUNCH / "exp21b3_voxel_attribution_and_gpu_worker.py",
        EXP21_LAUNCH / "run_exp21b_pipeline.py",
    ]
    input_manifest = {
        "schema": "exp21b_input_and_source_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "isolation_declared": {
            "isaac_launches": 0,
            "real_commands_sent": 0,
            "public_source_modified": False,
            "f0_excluded": True,
            "uses_sim_gt_or_oracle": False,
        },
        "source_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in src_files
        ],
    }
    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json"))
    entries = [{"path": p.relative_to(out_dir).as_posix(), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)} for p in files]
    om = {
        "schema": "exp21b_output_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "output_dir": str(out_dir.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(out_dir),
        "n_files": len(entries),
        "git_head": git_head,
        "files": entries,
    }
    om_p = out_dir / "output_manifest.json"
    om_p.write_text(json.dumps(om, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha_lines = [f"{e['sha256']}  {e['path']}" for e in entries]
    sha_lines.append(f"{mod_20a.sha256_file(om_p)}  output_manifest.json")
    (out_dir / "manifest.sha256").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="exp21B 离线执行一致性与地图残余归因编排入口")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--stage", type=str, required=True, choices=("cpu_b1_b2_b3_prep", "finalize_after_gpu"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    if (out_dir / "manifest.sha256").is_file():
        raise FileExistsError(f"Refusing to overwrite finalized archive: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx_20a = mod_20a.load_and_verify_exp20a_context()
    frames_data = mod_21b3._load_o_and_f1_bound_frames()

    if args.stage == "cpu_b1_b2_b3_prep":
        rep_b1 = run_21b1_before_vs_after_suite(ctx_20a=ctx_20a, out_dir=out_dir)
        if not rep_b1["all_cases_passed"]:
            bad = [c["case_id"] for c in rep_b1["cases"] if not c["passed"]]
            raise RuntimeError(f"21B1 failed cases: {bad}")
        rep_b2 = run_21b2_suite(ctx_20a=ctx_20a, out_dir=out_dir)
        if not rep_b2["public_control_semantics"]["all_passed"]:
            raise RuntimeError("21B2 public control semantics tests failed")
        if not rep_b2["synthetic_avoidance_simplification_vs_shortcut"]["shortcut_rejected_as_required"]:
            raise RuntimeError("21B2 synthetic shortcut negative check failed")

        grid_1v = load_esdf_grid_npz(mod_21b3.EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_1v_F1_filtered.npz")
        grid_2v = load_esdf_grid_npz(mod_21b3.EXP18_R4_DIR / "18c/maps/b2_nvblox/B2_2v_O_F1_filtered.npz")
        vox_attr = mod_21b3.compute_voxel_detailed_attribution_cpu(grid_1v=grid_1v, grid_2v=grid_2v, frames_data=frames_data)
        synth_adj = mod_21b3.run_synthetic_adjacent_obstacle_dilation_loss_cpu(frames_data)
        (out_dir / "21b3_cpu_attribution_and_adj_loss.json").write_text(
            json.dumps({"voxel_attribution": vox_attr, "synthetic_adjacent_obstacle_loss": synth_adj}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[21B-CPU] B1={rep_b1['n_cases_passed']}/{rep_b1['n_cases']} OK | B2 pub_ctrl={rep_b2['public_control_semantics']['all_passed']} OK | B3 CPU attr OK")
        return 0

    # finalize_after_gpu
    rep_b1 = json.loads((out_dir / "21b1_exec_fixes_report.json").read_text(encoding="utf-8"))
    rep_b2 = json.loads((out_dir / "21b2_public_ctrl_and_simplify_report.json").read_text(encoding="utf-8"))
    b3_cpu = json.loads((out_dir / "21b3_cpu_attribution_and_adj_loss.json").read_text(encoding="utf-8"))
    gpu_raw_p = out_dir / "b3_gpu_8map_raw_report.json"
    gpu_eval: dict[str, Any] | None = None
    if gpu_raw_p.is_file():
        gpu_eval = json.loads(gpu_raw_p.read_text(encoding="utf-8"))
        # 对全部 8 张重建图补算 0035（单视）或 0037（双视/O）的微抬联合盒 SAT 重叠！
        g1 = ctx_20a["groups_ctx"]["single_view_F1"]
        g2 = ctx_20a["groups_ctx"]["dual_view_O_F1"]
        bp = np.asarray(ctx_20a["f1_base_pose"], dtype=np.float64)
        for mname, mrec in gpu_eval["maps"].items():
            gobj = load_esdf_grid_npz(out_dir / mrec["grid_file_rel"])
            is_1v_f1 = mrec["views"] == ["F1"]
            gctx = g1 if is_1v_f1 else g2
            cid = "0035" if is_1v_f1 else "0037"
            gkey = "single_view_F1" if is_1v_f1 else "dual_view_O_F1"
            mrec["micro_lift_union_check"] = mod_21b3.evaluate_grid_on_micro_lift_union_box(
                grid=gobj, cid=cid, group_key=gkey, validator=gctx["validator"], bp=bp, target_T=gctx["target_T"], pts_w=gctx["obs_corrected"].target_points_w
            )
            # 也额外对全部 8 图统一评估 0037 联合盒以便跨单/双视直接对照
            mrec["micro_lift_union_check_0037_common"] = mod_21b3.evaluate_grid_on_micro_lift_union_box(
                grid=gobj, cid="0037", group_key="dual_view_O_F1", validator=g2["validator"], bp=bp, target_T=g2["target_T"], pts_w=g2["obs_corrected"].target_points_w
            )

    viz_saved = render_21b_visualizations(
        out_dir=out_dir,
        rep_b1=rep_b1,
        rep_b2=rep_b2,
        frames_data=frames_data,
        gpu_maps_eval=gpu_eval,
        synth_adj_loss=b3_cpu["synthetic_adjacent_obstacle_loss"],
    )

    final_doc = {
        "schema": "exp21b_complete_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "b1_summary": {"all_cases_passed": rep_b1["all_cases_passed"], "n_cases": rep_b1["n_cases"], "n_cases_passed": rep_b1["n_cases_passed"]},
        "b2_summary": {
            "public_control_all_passed": rep_b2["public_control_semantics"]["all_passed"],
            "shortcut_rejected": rep_b2["synthetic_avoidance_simplification_vs_shortcut"]["shortcut_rejected_as_required"],
            "0035_dense_vs_simp_s": [
                rep_b2["real_plans_timing_and_simplification"]["single_view_F1::edgegrasp_std_0035"]["dense_public_arm_duration_s"],
                rep_b2["real_plans_timing_and_simplification"]["single_view_F1::edgegrasp_std_0035"]["simplified_public_arm_duration_s"],
            ],
            "0037_dense_vs_simp_s": [
                rep_b2["real_plans_timing_and_simplification"]["dual_view_O_F1::edgegrasp_std_0037"]["dense_public_arm_duration_s"],
                rep_b2["real_plans_timing_and_simplification"]["dual_view_O_F1::edgegrasp_std_0037"]["simplified_public_arm_duration_s"],
            ],
        },
        "b3_cpu_attribution": b3_cpu["voxel_attribution"],
        "b3_synthetic_adjacent_obstacle_loss": b3_cpu["synthetic_adjacent_obstacle_loss"],
        "b3_gpu_8map_ablation": gpu_eval,
        "c06_single_episode_minimal_checklist": build_c06_single_episode_minimal_checklist(),
        "visualizations": viz_saved,
    }
    (out_dir / "21b_complete_report.json").write_text(json.dumps(final_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_manifests(out_dir=out_dir, ctx_20a=ctx_20a)
    print(f"[21B-FINAL] Frozen manifest written to {out_dir / 'manifest.sha256'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
