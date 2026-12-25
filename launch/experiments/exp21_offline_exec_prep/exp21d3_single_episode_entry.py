#!/usr/bin/env python3
"""exp21D3：可复用的同幕单目标抓取统一实验入口（本轮仅运行 CPU dry-run，禁止导入 Isaac、禁止 GPU、禁止回退旧冻结计划或 Oracle）。

完整贯通 10 级同幕流水线调用关系（复用 exp18 / exp20 数据结构与工作进程边界）：
  S1_capture_sync_O_to_F1        -> 同幕同步采集 O 与 F1（新 run_id、相对路径、严防缺 F1 与错幕混用）
  S2_predict_seg_and_robot_filter-> env_vision_seg 预测分割（YOLOE）+ 机器人本体深度过滤
  S3_bind_O_to_F1_and_build_b2   -> 跨帧绑定 + env_nvblox 按 O->F1 顺序构建 B2 ESDF
  S4_generate_grasp_candidates   -> env_edgegrasp 抓姿候选生成与前筛
  S5_full_grasp_plan             -> env_curobo 完整 7 段抓取规划
  S6_fixed_dp_simplify           -> 固定确定性规则（DP_TOL=0.015, MAX_CHORD=0.12 rad）简化（不依赖旧索引）
  S7_unified_120hz_verify_compile-> 调用 21D2 统一编译器 + 公共 evaluate_spheres_against_esdf_volume + 15轴联合盒 SAT + 20C/20D/19D
  S8_permission_gate             -> 严格全传感许可门控（默认禁止物理运行，严禁未知转自由/忽略直接重叠）
  S9_execute_on_runtime_adapter  -> 调用 21D1 SimulationRuntimeContractAdapter + 方式 B 持续监测
  S10_posthoc_evaluation         -> 独立事后评估（目标出界/抬升/2s 保持/接触锁定日志，绝不参与在线控制）

硬纪律：
- 严禁在在线路径加载冻结计划或回退 Oracle；
- 本轮全部模拟后端均显式标明 `backend_mode='cpu_dry_run_mock_backends'`，明确记录未验证的真实接口、各 conda 环境切换、
  物理步是否推进、预计显存与墙钟耗时；未实现环节绝不用固定成功返回冒充。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp21d1_runtime_adapter_executor as mod_21d1
import exp21d2_unified_compile_and_verify as mod_21d2
from mobile_manipulator.contracts.gripper_geometry import gripper_gap_to_command
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)


# 真实隔离环境与既有工作进程映射表（供下一幕真实授权运行时直接复用，本轮 dry-run 绝不启动 GPU 或 Isaac）
REAL_STAGE_BACKEND_SPECS: dict[str, dict[str, Any]] = {
    "S1_capture_sync_O_to_F1": {
        "real_env": "isaac_sim_python",
        "real_worker_ref": "launch/experiments/exp18_sync_observation/run_18b_sync_observe_c06_isaac.py",
        "est_vram_mb": 3200,
        "est_wall_s": 45.0,
        "unverified_in_cpu_dry_run": "真实 Isaac Sim PhysX 渲染帧率、腕部相机同步帧计数与实机级驻车稳态",
    },
    "S2_predict_seg_and_robot_filter": {
        "real_env": "env_vision_seg",
        "real_worker_ref": "launch/experiments/exp18_sync_observation/worker_18c_stages.py::stage_seg",
        "est_vram_mb": 1100,
        "est_wall_s": 8.0,
        "unverified_in_cpu_dry_run": "同幕新鲜渲染图上的 YOLOE broad 实际掩膜边缘与本体深度遮挡",
    },
    "S3_bind_O_to_F1_and_build_b2": {
        "real_env": "env_nvblox",
        "real_worker_ref": "launch/experiments/exp18_sync_observation/worker_18c_stages.py::stage_map_b2",
        "est_vram_mb": 850,
        "est_wall_s": 4.5,
        "unverified_in_cpu_dry_run": "同幕新鲜深度经 nvblox_torch GPU 融合的真实边界体素与后端总显存占用",
    },
    "S4_generate_grasp_candidates": {
        "real_env": "env_edgegrasp",
        "real_worker_ref": "launch/experiments/exp18_sync_observation/worker_18c_stages.py::stage_edgegrasp",
        "est_vram_mb": 1400,
        "est_wall_s": 12.0,
        "unverified_in_cpu_dry_run": "同幕预测点云上的 EdgeGraspNet ckpt-180 抓姿生成召回率与 15G 前筛",
    },
    "S5_full_grasp_plan": {
        "real_env": "env_curobo",
        "real_worker_ref": "launch/experiments/exp20_full_grasp_chain/worker_20b_curobo_full_plan.py",
        "est_vram_mb": 2100,
        "est_wall_s": 35.0,
        "unverified_in_cpu_dry_run": "同幕新候选上的 cuRobo 完整 7 段规划收敛与真实 GPU 显存峰值",
    },
    "S6_fixed_dp_simplify": {
        "real_env": "cpu_host_python",
        "real_worker_ref": "launch/experiments/exp21_offline_exec_prep/exp21b2_public_ctrl_and_simplify.py::simplify_segment_fixed_rule",
        "est_vram_mb": 0,
        "est_wall_s": 0.05,
        "unverified_in_cpu_dry_run": None,
    },
    "S7_unified_120hz_verify_compile": {
        "real_env": "cpu_host_python",
        "real_worker_ref": "launch/experiments/exp21_offline_exec_prep/exp21d2_unified_compile_and_verify.py::compile_and_verify_unified_plan_21d2",
        "est_vram_mb": 0,
        "est_wall_s": 35.0,
        "unverified_in_cpu_dry_run": None,
    },
    "S8_permission_gate": {
        "real_env": "cpu_host_python",
        "real_worker_ref": "launch/experiments/exp21_offline_exec_prep/exp21b1_verified_executor.py::verify_plan_and_runtime_preconditions_21b1",
        "est_vram_mb": 0,
        "est_wall_s": 0.01,
        "unverified_in_cpu_dry_run": None,
    },
    "S9_execute_on_runtime_adapter": {
        "real_env": "isaac_sim_python",
        "real_worker_ref": "launch/experiments/exp21_offline_exec_prep/exp21d1_runtime_adapter_executor.py::RuntimeAdaptedGraspExecutor21D1",
        "est_vram_mb": 3200,
        "est_wall_s": 25.0,
        "unverified_in_cpu_dry_run": "真实 PhysX 动力学下的接触建立、指垫摩擦滑移、惯性过冲、ContactSafety 实测触发与 2 s 物理保持",
    },
    "S10_posthoc_evaluation": {
        "real_env": "cpu_host_python",
        "real_worker_ref": "launch/experiments/exp21_offline_exec_prep/exp21d1_runtime_adapter_executor.py::evaluate_episode_posthoc",
        "est_vram_mb": 0,
        "est_wall_s": 0.1,
        "unverified_in_cpu_dry_run": "真实仿真物体刚体世界位姿与邻物扰动事后采集回放",
    },
}


@dataclass
class EpisodeRunConfig:
    run_id: str
    run_dir: Path
    scene_id: str = "C06"
    target_class: str = "mug"
    backend_mode: str = "cpu_dry_run_mock_backends"  # 仅允许 cpu_dry_run_mock_backends；真实物理默认硬禁用！
    allow_physical_execution: bool = False           # 默认严禁实际物理运行！
    require_online_target_tracker_for_hold: bool = True
    # 严禁在在线路径加载冻结计划或回退 Oracle
    forbid_frozen_plan_loading: bool = True
    forbid_oracle_fallback: bool = True


class SingleEpisodePipelineEntry21D3:
    """真正可复用的单幕实验总入口：将 S1–S10 全部数据与控制流统一在一处，本轮只挂接 CPU dry-run 模拟后端。"""

    def __init__(
        self,
        *,
        cfg: EpisodeRunConfig,
        capture_backend: Callable[[EpisodeRunConfig], dict[str, Any]],
        seg_filter_backend: Callable[[EpisodeRunConfig, Mapping[str, Any]], dict[str, Any]],
        map_b2_backend: Callable[[EpisodeRunConfig, Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
        candidate_backend: Callable[[EpisodeRunConfig, Mapping[str, Any]], dict[str, Any]],
        planner_backend: Callable[[EpisodeRunConfig, Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
        runtime_factory: Callable[[EpisodeRunConfig, Mapping[str, Any]], tuple[Any, Callable | None, list[dict[str, Any]]]],
        allow_mock_dispatch_for_dry_run_synth: bool = False,
    ) -> None:
        if cfg.allow_physical_execution:
            raise PermissionError("Physical execution is disabled by default in exp21D; explicit authorization required.")
        if cfg.backend_mode != "cpu_dry_run_mock_backends":
            raise ValueError(f"exp21D only permits backend_mode='cpu_dry_run_mock_backends', got {cfg.backend_mode!r}")
        if not (cfg.forbid_frozen_plan_loading and cfg.forbid_oracle_fallback):
            raise ValueError("Frozen plan loading and Oracle fallback are strictly forbidden in online single-episode entry.")
        self.cfg = cfg
        self._capture_backend = capture_backend
        self._seg_filter_backend = seg_filter_backend
        self._map_b2_backend = map_b2_backend
        self._candidate_backend = candidate_backend
        self._planner_backend = planner_backend
        self._runtime_factory = runtime_factory
        self._allow_mock_dispatch = bool(allow_mock_dispatch_for_dry_run_synth)

    def run(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.cfg.run_dir.mkdir(parents=True, exist_ok=True)
        sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
        trace: list[dict[str, Any]] = []

        def _finish(outcome: str, stopped_stage: str, reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
            executed_ids = {s["stage"] for s in trace}
            unverified_real_interfaces = [
                {"stage": st_id, "real_env": spec["real_env"], "real_worker_ref": spec["real_worker_ref"], "unverified_in_cpu_dry_run": spec["unverified_in_cpu_dry_run"]}
                for st_id, spec in REAL_STAGE_BACKEND_SPECS.items()
                if spec["unverified_in_cpu_dry_run"] is not None
            ]
            est_peak_vram_mb = max(spec["est_vram_mb"] for spec in REAL_STAGE_BACKEND_SPECS.values())
            est_total_real_wall_s = round(sum(spec["est_wall_s"] for spec in REAL_STAGE_BACKEND_SPECS.values()), 1)
            return {
                "schema": "exp21d3_single_episode_run_record_v1",
                "run_id": self.cfg.run_id,
                "scene_id": self.cfg.scene_id,
                "backend_mode": self.cfg.backend_mode,
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
                "real_physics_steps_advanced": 0,  # 纯 CPU dry-run，真实 Isaac 物理步恒为 0！
                "frozen_plan_loaded": False,
                "oracle_fallback_used": False,
                "outcome": outcome,
                "stopped_at_stage": stopped_stage,
                "stop_reason": reason,
                "stages_executed": trace,
                "stages_not_executed": [k for k in REAL_STAGE_BACKEND_SPECS if k not in executed_ids],
                "real_env_switch_plan": [
                    {"stage": k, "real_env": v["real_env"], "est_vram_mb": v["est_vram_mb"], "est_wall_s": v["est_wall_s"]}
                    for k, v in REAL_STAGE_BACKEND_SPECS.items()
                ],
                "estimated_real_peak_vram_mb": est_peak_vram_mb,
                "estimated_real_wall_s": est_total_real_wall_s,
                "unverified_real_interfaces": unverified_real_interfaces,
                "dry_run_wall_s": round(time.perf_counter() - t0, 3),
                **(extra or {}),
            }

        # --- S1: 同幕同步采集 O -> F1（必须含 run_id、相对路径、O 与 F1 帧同步绑定校验） ---
        cap = self._capture_backend(self.cfg)
        frames = cap.get("frames") or {}
        if "O" not in frames or "F1" not in frames:
            missing = [k for k in ("O", "F1") if k not in frames]
            trace.append({"stage": "S1_capture_sync_O_to_F1", "ok": False, "backend": "mock_cpu_dry_run", "reason": f"missing_required_frames({missing})"})
            return _finish("EARLY_EXIT_CAPTURE_INCOMPLETE", "S1_capture_sync_O_to_F1", f"missing_required_frames({missing})")
        # 严格校验两帧均属于当前同幕 run_id 且相对路径合法，拦截跨幕错绑！
        for tag in ("O", "F1"):
            fr = frames[tag]
            if str(fr.get("run_id")) != self.cfg.run_id:
                msg = f"wrong_episode_run_id_in_frame({tag}:got={fr.get('run_id')!r},expected={self.cfg.run_id!r})"
                trace.append({"stage": "S1_capture_sync_O_to_F1", "ok": False, "backend": "mock_cpu_dry_run", "reason": msg})
                return _finish("EARLY_EXIT_WRONG_EPISODE_BINDING", "S1_capture_sync_O_to_F1", msg)
            if not fr.get("rel_path") or Path(str(fr["rel_path"])).is_absolute():
                msg = f"invalid_relative_path_for_frame({tag}:{fr.get('rel_path')!r})"
                trace.append({"stage": "S1_capture_sync_O_to_F1", "ok": False, "backend": "mock_cpu_dry_run", "reason": msg})
                return _finish("EARLY_EXIT_INVALID_CAPTURE_PATH", "S1_capture_sync_O_to_F1", msg)
            if not (fr.get("sync_verified") and fr.get("eligible_as_trusted_planning_start")):
                msg = f"untrusted_sync_frame({tag})"
                trace.append({"stage": "S1_capture_sync_O_to_F1", "ok": False, "backend": "mock_cpu_dry_run", "reason": msg})
                return _finish("EARLY_EXIT_UNTRUSTED_FRAME", "S1_capture_sync_O_to_F1", msg)
        f1_state = frames["F1"]
        trace.append({
            "stage": "S1_capture_sync_O_to_F1", "ok": True, "backend": "mock_cpu_dry_run",
            "run_id": self.cfg.run_id, "view_order": ["O", "F1"],
            "frame_rel_paths": {"O": frames["O"]["rel_path"], "F1": frames["F1"]["rel_path"]},
        })

        # --- S2: 预测分割与本体深度过滤（env_vision_seg） ---
        seg = self._seg_filter_backend(self.cfg, cap)
        if not seg.get("ok"):
            reason = str(seg.get("reason") or "seg_or_robot_filter_failed")
            trace.append({"stage": "S2_predict_seg_and_robot_filter", "ok": False, "backend": "mock_cpu_dry_run", "reason": reason})
            return _finish("EARLY_EXIT_PERCEPTION_FAILED", "S2_predict_seg_and_robot_filter", reason)
        if seg.get("used_sim_gt_mask") or seg.get("used_oracle"):
            trace.append({"stage": "S2_predict_seg_and_robot_filter", "ok": False, "backend": "mock_cpu_dry_run", "reason": "forbidden_gt_or_oracle_mask"})
            return _finish("EARLY_EXIT_POLICY_VIOLATION", "S2_predict_seg_and_robot_filter", "forbidden_gt_or_oracle_mask")
        trace.append({"stage": "S2_predict_seg_and_robot_filter", "ok": True, "backend": "mock_cpu_dry_run", "target_proxy_sha256": seg["target_proxy_sha256"]})

        # --- S3: O->F1 绑定与 B2 建图（env_nvblox） ---
        b2 = self._map_b2_backend(self.cfg, cap, seg)
        if not b2.get("ok") or list(b2.get("view_order") or []) != ["O", "F1"] or str(b2.get("run_id")) != self.cfg.run_id:
            reason = str(b2.get("reason") or "map_b2_build_or_binding_failed")
            trace.append({"stage": "S3_bind_O_to_F1_and_build_b2", "ok": False, "backend": "mock_cpu_dry_run", "reason": reason})
            return _finish("EARLY_EXIT_MAP_BINDING_FAILED", "S3_bind_O_to_F1_and_build_b2", reason)
        esdf_grid = b2["esdf_grid"]
        cred_audit = audit_esdf_local_credibility(esdf_grid)
        trace.append({"stage": "S3_bind_O_to_F1_and_build_b2", "ok": True, "backend": "mock_cpu_dry_run", "map_version_hash": esdf_grid.map_version_hash(), "view_order": ["O", "F1"]})

        # --- S4: 抓姿候选生成（env_edgegrasp） ---
        cand = self._candidate_backend(self.cfg, seg)
        if not cand.get("ok") or not cand.get("selected_candidate"):
            reason = str(cand.get("reason") or "no_valid_grasp_candidate")
            trace.append({"stage": "S4_generate_grasp_candidates", "ok": False, "backend": "mock_cpu_dry_run", "reason": reason})
            return _finish("EARLY_EXIT_NO_CANDIDATE", "S4_generate_grasp_candidates", reason)
        trace.append({"stage": "S4_generate_grasp_candidates", "ok": True, "backend": "mock_cpu_dry_run", "candidate_id": cand["selected_candidate"]["candidate_id"]})

        # --- S5: 完整 7 段抓取规划（env_curobo） ---
        plan_out = self._planner_backend(self.cfg, cand, b2)
        if not plan_out.get("ok") or plan_out.get("loaded_from_frozen_archive"):
            reason = str(plan_out.get("reason") or "planner_generation_failed")
            trace.append({"stage": "S5_full_grasp_plan", "ok": False, "backend": "mock_cpu_dry_run", "reason": reason})
            return _finish("EARLY_EXIT_PLANNER_FAILED", "S5_full_grasp_plan", reason)
        trace.append({"stage": "S5_full_grasp_plan", "ok": True, "backend": "mock_cpu_dry_run", "n_segments": len(plan_out["raw_segments"])})

        # --- S6 + S7: 固定 DP 简化 + 统一 21D2 全量 120 Hz 球体积/20C/20D/19D 重核与规范编译 ---
        cv = mod_21d2.compile_and_verify_unified_plan_21d2(
            plan_id=f"{self.cfg.run_id}::{cand['selected_candidate']['candidate_id']}",
            source_mode="synthetic_fixture_offline_only",  # 本轮 dry-run 明确标合成，非物理！
            group_key=f"{self.cfg.run_id}_O_F1",
            candidate_id=str(cand["selected_candidate"]["candidate_id"]),
            selected_flip_180=bool(cand["selected_candidate"].get("selected_flip_180", False)),
            path_compilation_mode="fixed_dp_simplified",
            raw_segments=plan_out["raw_segments"],
            open_pre_mm=plan_out["open_pre_mm"],
            open_close_mm=plan_out["open_close_mm"],
            held_T_link6_obj=plan_out["held_T"],
            held_local_min_m=plan_out["held_lmin"],
            held_local_max_m=plan_out["held_lmax"],
            target_spec=seg["target_spec"],
            target_T=seg["target_T"],
            target_proxy_dict=seg["target_proxy_dict"],
            target_points_w=seg["target_points_w"],
            grasp=None,
            obs_corrected=None,
            validator=b2["validator"],
            static_fixture_shapes=b2["static_shapes"],
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph,
            f1_q_actual=np.asarray(f1_state["q_arm_rad"], dtype=np.float64),
            f1_base_pose=tuple(float(v) for v in f1_state["base_pose_2d"]),
            f1_opening_m=float(f1_state["opening_m"]),
            map_key=str(b2["map_key"]),
            target_proxy_sha256=str(seg["target_proxy_sha256"]),
            apply_fixed_dp_simplify=True,
            expected_saved_kept_indices=None,  # 绝不依赖旧索引！
            allow_mock_dispatch_if_limited_pass=self._allow_mock_dispatch,
        )
        trace.append({"stage": "S6_fixed_dp_simplify", "ok": True, "backend": "real_cpu_deterministic", "total_120hz_ticks": cv["audit"]["total_120hz_cmd_ticks"]})
        trace.append({
            "stage": "S7_unified_120hz_verify_compile", "ok": bool(cv["verdict"]["final_status"] == STATUS_LIMITED_OFFLINE_PASS),
            "backend": "real_cpu_public_volume_verifier", "verdict_status": cv["verdict"]["final_status"],
            "n_veto_reasons": cv["verdict"]["n_veto_reasons"], "verify_wall_s": cv["audit"]["verify_wall_s"],
        })

        # --- S8: 门控裁决（凡非 LIMITED_OFFLINE_PASS 或无许可 -> 零下发提前退出！） ---
        if cv["verdict"]["final_status"] != STATUS_LIMITED_OFFLINE_PASS:
            trace.append({"stage": "S8_permission_gate", "ok": False, "backend": "real_cpu_gate", "reason": f"blocked_by_verdict({cv['verdict']['final_status']})"})
            return _finish(
                f"EARLY_EXIT_VERIFIER_BLOCKED_{cv['verdict']['final_status']}",
                "S8_permission_gate",
                f"verdict={cv['verdict']['final_status']}; first_vetos={cv['verdict']['all_veto_reasons'][:4]}",
                extra={"verdict": cv["verdict"], "dispatched_commands_count": 0},
            )
        trace.append({"stage": "S8_permission_gate", "ok": True, "backend": "real_cpu_gate", "plan_sha256": cv["plan_dict"]["canonical_payload_sha256"]})

        # --- S9: 挂接真实 SimulationRuntime 接口薄适配执行器（本轮仅 CPU 替身 dry-run） ---
        rt, online_obs_cb, posthoc_trace = self._runtime_factory(self.cfg, cv)

        def _rec_posthoc(stage_name: str, st: Mapping[str, Any]) -> None:
            if hasattr(rt, "posthoc_target_pos_w"):
                posthoc_trace.append({
                    "stage": stage_name,
                    "sim_time_s": float(st["timestamp_sim_s"]),
                    "target_max_x_m": float(rt.posthoc_target_pos_w[0] + rt.posthoc_target_half_x_m),
                    "target_lift_dz_m": float(rt.posthoc_target_pos_w[2] - rt.posthoc_target_z0_m),
                })

        exec_res = mod_21d1.RuntimeAdaptedGraspExecutor21D1().execute_plan(
            plan_dict=cv["plan_dict"],
            attestation=cv["attestation"],
            runtime=rt,
            expected_map_version_hash=str(esdf_grid.map_version_hash()),
            expected_target_proxy_sha256=str(seg["target_proxy_sha256"]),
            online_target_observer=online_obs_cb,
            require_online_target_tracker_for_hold=self.cfg.require_online_target_tracker_for_hold,
            posthoc_recorder=_rec_posthoc,
        )
        trace.append({
            "stage": "S9_execute_on_runtime_adapter", "ok": bool(exec_res["completed_all_stages"]),
            "backend": "mock_cpu_runtime_double_via_real_InProcessCommands",
            "completed": exec_res["completed_all_stages"], "abort_reason": exec_res["abort_reason"],
            "dispatched_commands_count": exec_res["dispatched_commands_count"],
            "post_abort_commands_count": exec_res["post_abort_commands_count"],
            "mock_cpu_steps": exec_res["total_steps"],
        })

        # --- S10: 独立事后评估 ---
        posthoc = mod_21d1.evaluate_episode_posthoc(exec_result=exec_res, posthoc_target_trajectory=posthoc_trace)
        trace.append({
            "stage": "S10_posthoc_evaluation", "ok": bool(posthoc["posthoc_overall_pass"]),
            "backend": "real_cpu_posthoc_evaluator", "posthoc_overall_pass": posthoc["posthoc_overall_pass"],
            "reason": posthoc["reason"],
        })

        if not exec_res["completed_all_stages"]:
            return _finish(
                "EARLY_EXIT_RUNTIME_ABORT",
                "S9_execute_on_runtime_adapter",
                str(exec_res["abort_reason"]),
                extra={"exec_summary": exec_res, "posthoc_eval": posthoc},
            )
        return _finish(
            "DRY_RUN_SYNTH_CHAIN_COMPLETED",
            "S10_posthoc_evaluation",
            "ok_cpu_dry_run_only_not_physical",
            extra={"exec_summary": exec_res, "posthoc_eval": posthoc},
        )


def build_scope_comparison_table() -> dict[str, Any]:
    """单独分栏列出未来受控 C06 已知静障条件可验证的机械问题 vs 严格全传感安全口径（默认禁止实际运行）。"""
    return {
        "default_physical_execution_allowed": False,
        "scope_A_controlled_c06_known_static_single_target": {
            "preconditions": [
                "已知 exp04_rack35_mixed 货架 37 静障盒 + 19D 固定底盘 6 形状静态检查；",
                "无活动邻物、无额外未建模动态障碍、固定底盘作业站位（20 mm / 3° 硬中止）；",
                "必须经 Codex 书面批准方可启用，且结果严禁标称为全传感自主通过。",
            ],
            "verifiable_mechanical_questions": [
                "M1: 固定规则简化轨迹（约 34–38 增量，~17–20 s 命令生成）在真实 PhysX 与加速度驱动下的关节动态跟踪误差与无静障碰撞性；",
                "M2: C06 平行夹爪方式 B（target=0.0, timeout_s=None + 连续 15 步双侧同实体锁定）对杯体的真实接触建立、夹紧稳定性、微抬/抽出摩擦滑移与防闭空监测；",
                "M3: ContactSafety 全程开启与 120 Hz 公开驻车在抓取-抽出-外抬-2 s 保持全过程下的实际稳定性与底盘漂移幅度；",
                "M4: 同幕现采 O->F1 -> 预测分割 -> 本体过滤 -> B2 -> 候选 -> 规划 -> 简化 -> 全量 120 Hz 重核 -> 执行的真实端到端墙钟耗时与显存切换开销。",
            ],
        },
        "scope_B_strict_full_sensor_autonomy": {
            "unmet_requirements_blocking_autonomous_claim": [
                "S1: 局部 B2 地图仅 0.80×0.80×0.60 m，底盘与 link1–link3 球心 100% 在图外，link4 约 56–60% 球心在图外（含各段首点），link6 球体仍有 291–578 次越界；需后臂/底盘外部深度或 3D LiDAR 传感；",
                "S2: 腕部/夹指盲区仍有大量未知与局部不一致体素，须主动补观，严禁将未知转自由；",
                "S3: 预测联合盒与 B2 地图微抬直接重叠（0035: 126/127, 0037: 120/121）属掩膜边缘漏覆盖与三维包络的真实耦合冲突，严禁靠二维盲目膨胀或忽略直接重叠绕过；",
                "S4: 尚无真实在线目标跟踪器，无法在线把仿真接触实体与预测目标关联或实时核验保持期出界与抬升（全传感模式须缺证停止，出界与 2 s 保持目前仅能事后评测）；",
                "S5: 仿真 active_pairs 仅提供碰撞体路径身份而非真实夹持力/指垫受力，不可用于类别识别；",
                "S6: 公共 InProcessCommands 无按 command_id 细粒度取消接口（混合所有权发生外部 superseded 时只能退让）。",
            ],
        },
    }


def run_21d3_dry_run_suite(
    *,
    synth_bundle: Mapping[str, Any],
    out_root: Path,
) -> dict[str, Any]:
    """在同一单幕实验入口上运行 7 条 CPU dry-run 场景（1 条合法合成全流程 + 6 条各类提前退出）。"""
    sb = synth_bundle

    def _run_scenario(
        scen_id: str,
        *,
        expect_outcome: str,
        expect_stopped_stage: str,
        missing_f1: bool = False,
        wrong_f1_run_id: bool = False,
        planner_fail: bool = False,
        inject_b2_occ: bool = False,
        runtime_abort_switch: bool = False,
        no_online_tracker: bool = False,
    ) -> dict[str, Any]:
        run_id = f"dryrun_21d3_{scen_id}"
        run_dir = out_root / "d3_dry_runs" / run_id

        def _cap(cfg: EpisodeRunConfig) -> dict[str, Any]:
            frames: dict[str, Any] = {
                "O": {"run_id": cfg.run_id, "rel_path": "frames/O_sync.npz", "sync_verified": True, "eligible_as_trusted_planning_start": True},
            }
            if not missing_f1:
                frames["F1"] = {
                    "run_id": "other_episode_999" if wrong_f1_run_id else cfg.run_id,
                    "rel_path": "frames/F1_sync.npz",
                    "sync_verified": True,
                    "eligible_as_trusted_planning_start": True,
                    "q_arm_rad": sb["q_start"].tolist(),
                    "base_pose_2d": list(sb["base_pose_w"]),
                    "opening_m": sb["opening_m"],
                }
            return {"frames": frames}

        def _seg(cfg: EpisodeRunConfig, _cap_res: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "ok": True,
                "used_sim_gt_mask": False,
                "used_oracle": False,
                "target_spec": sb["target_spec"],
                "target_T": sb["target_T"],
                "target_proxy_dict": sb["target_proxy_dict"],
                "target_points_w": sb["target_points_w"],
                "target_proxy_sha256": sb["target_proxy_sha256"],
            }

        def _b2(cfg: EpisodeRunConfig, _cap_res: Mapping[str, Any], _seg_res: Mapping[str, Any]) -> dict[str, Any]:
            grid = sb["esdf_grid"]
            if inject_b2_occ:
                esdf_o = grid.esdf_m.copy()
                p_ml0 = (sb["validator"].link6_world_pose(sb["base_pose_w"], sb["dense_segs"]["micro_lift"][0]) @ sb["held_T"])[:3, 3]
                nx, ny, nz = grid.shape_xyz
                T_inv = np.linalg.inv(grid.pose_matrix())
                loc = T_inv[:3, :3] @ p_ml0 + T_inv[:3, 3]
                ijk = np.clip(np.rint(loc / grid.voxel_size_m + 0.5 * np.array([nx - 1, ny - 1, nz - 1])).astype(int), 0, [nx - 1, ny - 1, nz - 1])
                esdf_o[ijk[0], ijk[1], ijk[2]] = -0.01
                from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
                grid = UniformESDFGrid(
                    name="dryrun_b2_occ_grid",
                    esdf_m=esdf_o,
                    observed_mask=grid.observed_mask.copy(),
                    voxel_size_m=grid.voxel_size_m,
                    center_pose_wxyz=grid.center_pose_wxyz,
                    frame_id="world",
                    backend_name="synthetic_offline_fixture",
                    camera_free_mask=grid.camera_free_mask.copy(),
                    camera_surface_band_mask=grid.camera_surface_band_mask.copy(),
                )
            return {
                "ok": True,
                "run_id": cfg.run_id,
                "view_order": ["O", "F1"],
                "map_key": "dryrun_b2_occ" if inject_b2_occ else sb["map_key"],
                "esdf_grid": grid,
                "validator": sb["validator"],
                "static_shapes": sb["static_shapes"],
            }

        def _cand(_cfg: EpisodeRunConfig, _seg_res: Mapping[str, Any]) -> dict[str, Any]:
            return {"ok": True, "selected_candidate": {"candidate_id": "synth_ep_cand_01", "selected_flip_180": False}}

        def _plan(_cfg: EpisodeRunConfig, _cand_res: Mapping[str, Any], _b2_res: Mapping[str, Any]) -> dict[str, Any]:
            if planner_fail:
                return {"ok": False, "loaded_from_frozen_archive": False, "reason": "curobo_L3_transit_pregrasp_failed"}
            return {
                "ok": True,
                "loaded_from_frozen_archive": False,
                "raw_segments": sb["dense_segs"],
                "open_pre_mm": sb["open_pre_mm"],
                "open_close_mm": sb["open_close_mm"],
                "held_T": sb["held_T"],
                "held_lmin": sb["held_lmin"],
                "held_lmax": sb["held_lmax"],
            }

        def _rt_factory(_cfg: EpisodeRunConfig, cv_res: Mapping[str, Any]):
            pdict = cv_res["plan_dict"]
            q_grasp_t = np.asarray(pdict["stages"][2]["waypoints_rad"][-1], dtype=np.float64)
            q_ext_t = np.asarray(pdict["stages"][5]["waypoints_rad"][-1], dtype=np.float64)
            q_pl_t = np.asarray(pdict["stages"][6]["waypoints_rad"][-1], dtype=np.float64)
            posthoc_trace: list[dict[str, Any]] = []

            def _hook(rt: mod_21d1.StrictSimulationRuntimeCpuDouble, _step: int) -> None:
                if float(np.max(np.abs(rt.q_actual - q_grasp_t))) < 0.015 and rt.gripper.opening == 0.0:
                    rt.sim_object_in_gripper_pocket = True
                if rt.sim_object_in_gripper_pocket and rt.actual_gripper_opening() <= 0.39:
                    if runtime_abort_switch and float(np.linalg.norm(rt.q_actual - q_grasp_t)) > 0.03:
                        rt.sim_override_active_pairs = [
                            {"pair": [mod_21d1.LEFT_FINGER_COLLIDER, "/World/Scene/Obs_can/geometry/mesh"], "category": "OTHER"},
                            {"pair": [mod_21d1.RIGHT_FINGER_COLLIDER, "/World/Scene/Obs_can/geometry/mesh"], "category": "OTHER"},
                        ]
                    if float(np.max(np.abs(rt.q_actual - q_ext_t))) < 0.05:
                        rt.posthoc_target_pos_w[0] = 0.815
                        rt.posthoc_target_pos_w[2] = rt.posthoc_target_z0_m + 0.04
                    if float(np.max(np.abs(rt.q_actual - q_pl_t))) < 0.05:
                        rt.posthoc_target_pos_w[0] = 0.815
                        rt.posthoc_target_pos_w[2] = rt.posthoc_target_z0_m + 0.16

            rt = mod_21d1.StrictSimulationRuntimeCpuDouble(
                initial_arm_q=sb["q_start"].tolist(),
                initial_base_pose_2d=list(sb["base_pose_w"]),
                initial_opening=gripper_gap_to_command(sb["opening_m"]),
                test_step_hook=_hook,
            )
            if no_online_tracker:
                return rt, None, posthoc_trace

            def _obs(_st: Mapping[str, Any], _stname: str) -> dict[str, Any]:
                return {
                    "available": True,
                    "source": "synthetic_online_observer_for_dry_run_only",
                    "estimated_lift_dz_m": float(rt.posthoc_target_pos_w[2] - rt.posthoc_target_z0_m),
                    "estimated_obj_max_x_m": float(rt.posthoc_target_pos_w[0] + rt.posthoc_target_half_x_m),
                }
            return rt, _obs, posthoc_trace

        entry = SingleEpisodePipelineEntry21D3(
            cfg=EpisodeRunConfig(run_id=run_id, run_dir=run_dir),
            capture_backend=_cap,
            seg_filter_backend=_seg,
            map_b2_backend=_b2,
            candidate_backend=_cand,
            planner_backend=_plan,
            runtime_factory=_rt_factory,
            allow_mock_dispatch_for_dry_run_synth=True,
        )
        rec = entry.run()
        passed = bool(
            rec["outcome"] == expect_outcome
            and rec["stopped_at_stage"] == expect_stopped_stage
            and rec["real_physics_steps_advanced"] == 0
            and rec["eligible_for_physical_submission"] is False
            and rec["frozen_plan_loaded"] is False
            and rec["oracle_fallback_used"] is False
        )
        return {
            "scenario_id": scen_id,
            "passed": passed,
            "outcome": rec["outcome"],
            "stopped_at_stage": rec["stopped_at_stage"],
            "stop_reason": rec["stop_reason"],
            "n_stages_executed": len(rec["stages_executed"]),
            "stages_not_executed": rec["stages_not_executed"],
            "real_physics_steps_advanced": rec["real_physics_steps_advanced"],
            "posthoc_pass": (rec.get("posthoc_eval") or {}).get("posthoc_overall_pass"),
            "dry_run_wall_s": rec["dry_run_wall_s"],
        }

    scenarios = [
        _run_scenario("E01_synth_full_chain_ok", expect_outcome="DRY_RUN_SYNTH_CHAIN_COMPLETED", expect_stopped_stage="S10_posthoc_evaluation"),
        _run_scenario("E02_missing_f1_early_exit", expect_outcome="EARLY_EXIT_CAPTURE_INCOMPLETE", expect_stopped_stage="S1_capture_sync_O_to_F1", missing_f1=True),
        _run_scenario("E03_wrong_episode_run_id_early_exit", expect_outcome="EARLY_EXIT_WRONG_EPISODE_BINDING", expect_stopped_stage="S1_capture_sync_O_to_F1", wrong_f1_run_id=True),
        _run_scenario("E04_planner_failed_early_exit", expect_outcome="EARLY_EXIT_PLANNER_FAILED", expect_stopped_stage="S5_full_grasp_plan", planner_fail=True),
        _run_scenario("E05_b2_conflict_blocked_early_exit", expect_outcome="EARLY_EXIT_VERIFIER_BLOCKED_CONFIRMED_CONFLICT", expect_stopped_stage="S8_permission_gate", inject_b2_occ=True),
        _run_scenario("E06_runtime_abort_switch_entity", expect_outcome="EARLY_EXIT_RUNTIME_ABORT", expect_stopped_stage="S9_execute_on_runtime_adapter", runtime_abort_switch=True),
        _run_scenario("E07_full_sensor_no_online_tracker_stop", expect_outcome="EARLY_EXIT_RUNTIME_ABORT", expect_stopped_stage="S9_execute_on_runtime_adapter", no_online_tracker=True),
    ]

    return {
        "schema": "exp21d3_single_episode_dry_run_report_v1",
        "backend_mode": "cpu_dry_run_mock_backends",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "n_scenarios": len(scenarios),
        "n_scenarios_passed": sum(1 for s in scenarios if s["passed"]),
        "all_scenarios_passed": bool(all(s["passed"] for s in scenarios)),
        "scenarios": scenarios,
        "real_stage_backend_specs": REAL_STAGE_BACKEND_SPECS,
        "scope_comparison_controlled_vs_full_sensor": build_scope_comparison_table(),
    }
