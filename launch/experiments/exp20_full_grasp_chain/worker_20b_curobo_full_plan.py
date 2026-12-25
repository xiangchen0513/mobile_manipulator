#!/usr/bin/env python3
"""exp20B: 复用现有 CuRoboGraspPlanner.plan_grasp 生成货架完整分段抓取计划（env_curobo GPU worker）。

硬约束与透明边界：
1. 仅读取 20A 核验通过的冻结感知输入（单视 F1 与双视 O+F1 各前 4 候选，总计严格 <= 8 候选）；
2. 每个候选仅调用一次 CuRoboGraspPlanner.plan_grasp，锁定 selected_flip_180、seed=42、
   max_free_attempts=2，其余内部段重试采用现有默认（approach=3, micro_lift=3, shelf_extract=3, post_lift=3）；
3. 显式标注场景模式：CuRoboGraspPlanner.load_scene_from_validator 仅支持 Cuboid（37 已知静态货架盒 +
   聚类观测障碍盒 + 预抓阶段预测目标代理盒），B2 三维 ESDF 未进入 GPU 优化，由 20C 做同源 B2 独立复核；
4. 强制启用 require_held_object_check=True 与 check_closing_sweep=True，记录底部裁剪（micro_lift 8 mm / extract 0 mm），
   完整保存各段稠密轨迹、开度离散曲线、目标/实际 FK、持物相对变换、摘要对象与规划日志；
5. 全程 eligible_for_physical_submission=False，physical_executed=None，physical_success=None。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP20_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP20_LAUNCH))

from exp20a_inputs_and_errata import (
    EXP18_R4_FROZEN_DIR,
    load_and_verify_exp20a_context,
    sha256_file,
)
from mobile_manipulator.contracts.grasp_types import object_world_max_x
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec, _rotmat_to_wxyz
from mobile_manipulator.planning.grasp_planners import create_grasp_planner
from mobile_manipulator.scene.usd_collision_validator import make_held_object_spec


def _validation_to_dict(v) -> dict[str, Any] | None:
    if v is None:
        return None
    return {
        "valid": bool(v.valid),
        "min_external_clearance_mm": round(float(v.min_external_clearance_m) * 1000.0, 3),
        "min_self_clearance_mm": round(float(v.min_self_clearance_m) * 1000.0, 3),
        "closest_external_pair": list(v.closest_external_pair) if v.closest_external_pair else None,
        "closest_self_pair": list(v.closest_self_pair) if v.closest_self_pair else None,
        "samples_checked": int(v.samples_checked),
        "stage": str(v.stage),
        "reason": str(v.reason),
    }


def _build_opening_curve_mm(start_mm: float, end_mm: float, max_step_mm: float = 2.0) -> np.ndarray:
    span = abs(float(end_mm) - float(start_mm))
    n_int = max(1, int(math.ceil(span / float(max_step_mm))))
    return np.linspace(float(start_mm), float(end_mm), n_int + 1, dtype=np.float64)


def _compute_stage_fk_targets(
    grasp,
    selected_flip: bool,
) -> dict[str, dict[str, Any]]:
    """严格按 CuRoboGraspPlanner.plan_grasp (L644-804) 公式计算各阶段名义目标 EEF 位姿。"""
    app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
    app /= max(float(np.linalg.norm(app)), 1e-9)
    R_w = grasp.rotation_matrix(flip_180=bool(selected_flip))
    eef_grasp_w = grasp.eef_position_w()
    eef_pre_w = eef_grasp_w - app * float(grasp.pregrasp_backoff_m)
    eef_micro_w = eef_grasp_w + np.array([0.0, 0.0, float(grasp.micro_lift_m)], dtype=np.float64)

    cur_tcp_x = float(grasp.grasp_center_w[0])
    target_out_x = min(cur_tcp_x, float(grasp.extract_clear_x_m))
    dx_needed = max(0.0, cur_tcp_x - target_out_x)
    app_xy_norm = math.hypot(float(app[0]), float(app[1]))
    if app_xy_norm > 0.15 and float(app[0]) > 0.10:
        ux = -float(app[0]) / app_xy_norm
        uy = -float(app[1]) / app_xy_norm
        path_len = dx_needed / max(abs(ux), 0.70)
        ext_vec = np.array([ux * path_len, uy * path_len, 0.0], dtype=np.float64)
    else:
        ext_vec = np.array([-dx_needed, 0.0, 0.0], dtype=np.float64)
    eef_ext_w = eef_micro_w + ext_vec
    eef_post_w = eef_ext_w + np.array([0.0, 0.0, float(grasp.post_extract_lift_m) - float(grasp.micro_lift_m)], dtype=np.float64)

    def _pack(p: np.ndarray) -> dict[str, Any]:
        return {
            "eef_pos_w": [round(float(v), 6) for v in p],
            "eef_R_w": [[round(float(x), 7) for x in row] for row in R_w],
        }

    return {
        "free_to_pregrasp": _pack(eef_pre_w),
        "approach_linear": _pack(eef_grasp_w),
        "micro_lift": _pack(eef_micro_w),
        "shelf_extract": _pack(eef_ext_w),
        "post_lift": _pack(eef_post_w),
        "_meta": {
            "extract_vec_w": [round(float(v), 6) for v in ext_vec],
            "extract_is_oblique": bool(abs(float(ext_vec[1])) > 0.015),
            "dx_needed_m": round(float(dx_needed), 6),
        },
    }


def _evaluate_actual_stage_fk(validator, base_pose, q_end: np.ndarray, target_pos: list[float], target_R: list[list[float]]) -> dict[str, Any]:
    T6 = validator.link6_world_pose(base_pose, q_end)
    p_act = T6[:3, 3]
    R_act = T6[:3, :3]
    p_tgt = np.asarray(target_pos, dtype=np.float64)
    R_tgt = np.asarray(target_R, dtype=np.float64)
    pos_err_mm = float(np.linalg.norm(p_act - p_tgt) * 1000.0)
    rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(R_tgt @ R_act.T))))
    return {
        "actual_eef_pos_w": [round(float(v), 6) for v in p_act],
        "actual_eef_R_w": [[round(float(x), 7) for x in row] for row in R_act],
        "pos_err_mm": round(pos_err_mm, 4),
        "rot_err_deg": round(rot_err_deg, 4),
    }


def run_20b_gpu_batch(
    *,
    out_dir: Path,
    r4_dir: Path = EXP18_R4_FROZEN_DIR,
    seed: int = 42,
    max_free_attempts: int = 2,
) -> dict[str, Any]:
    """在 env_curobo 下执行单次离线完整抓取规划批次（单视 4 + 双视 4 = 8 候选）。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable in env_curobo!")

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.cuda.reset_peak_memory_stats()

    ctx = load_and_verify_exp20a_context(r4_dir=r4_dir)
    f1_q = ctx["f1_q_actual"]
    f1_bp = ctx["f1_base_pose"]
    f1_open_mm = float(ctx["f1_opening_m"]) * 1000.0

    out_20b = out_dir / "20b"
    plans_dir = out_20b / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    # 通过统一规划接口构造 CuRoboGraspPlannerAdapter（保留内部 CuRoboGraspPlanner.plan_grasp 完整能力）
    t_init0 = time.perf_counter()
    unified_adapter = create_grasp_planner(
        "curobo_grasp_planner",
        table_height_m=0.50,
        limit_mode="comfort",
        collision_sphere_buffer=0.002,
        warmup_iterations=2,
        include_target_in_pregrasp_scene=True,
        use_cuda_graph=False,
    )
    planner_init_s = round(time.perf_counter() - t_init0, 3)
    curobo_planner = unified_adapter.planner

    groups_out: dict[str, Any] = {}
    total_calls = 0

    for gkey in ("single_view_F1", "dual_view_O_F1"):
        gctx = ctx["groups_ctx"][gkey]
        validator = gctx["validator"]
        target_spec = gctx["target_spec"]
        target_T = gctx["target_T"]
        grasps = gctx["grasps"]
        if len(grasps) > 4:
            raise RuntimeError(f"Budget violation: group {gkey} has {len(grasps)} > 4 candidates!")

        # 显式先加载本组场景盒体（37 已知静障 + 观测聚类障碍盒 + 预测目标代理盒）
        n_cuboids_loaded = curobo_planner.load_scene_from_validator(
            validator,
            f1_bp,
            {},
            exclude_scene_prefixes=(),
            online_target_spec=target_spec,
            online_target_world_pose=target_T,
            force=True,
        )

        cand_reports: list[dict[str, Any]] = []
        for idx_c, (cid, grasp, cdict) in enumerate(grasps):
            total_calls += 1
            if total_calls > 8:
                raise RuntimeError("Budget violation: exceeded 8 total plan_grasp calls!")

            selected_flip = bool(cdict["selected_flip_180"])
            # 确认允许的翻转并锁死单次调用仅尝试原 selected_flip_180
            if selected_flip not in tuple(bool(v) for v in cdict["allowed_flips"]):
                raise ValueError(f"Illegal selected_flip_180={selected_flip} for {cid}")

            # 固定种子（逐候选确定性，不可靠换种子刷结果）
            random.seed(int(seed))
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))

            t_c0 = time.perf_counter()
            res = curobo_planner.plan_grasp(
                f1_q,
                grasp,
                f1_bp,
                validator=validator,
                scene_body_poses={},
                target_prim_prefix="",
                target_object_spec=target_spec,
                target_world_pose=target_T,
                pregrasp_clearance_m=0.005,
                approach_clearance_m=0.003,
                extract_clearance_m=0.003,
                allowed_flips=(selected_flip,),
                held_object_proxy_source="pred_target_est_geometry",
                require_held_object_check=True,
                check_closing_sweep=True,
                max_free_attempts=int(max_free_attempts),
                enable_graph_attempt=1,
                include_target_in_pregrasp_scene=True,
                reload_scene=(idx_c == 0),
            )
            wall_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
            tp_compat = res.to_trajectory_plan_compatible()

            # 构造开度变化离散曲线（<= 2 mm 步长，含两端）
            pre_open_mm = float(grasp.resolved_pregrasp_opening_m()) * 1000.0
            grasp_w_mm = float(grasp.grasp_width_m) * 1000.0
            open_curve_pre_mm = _build_opening_curve_mm(f1_open_mm, pre_open_mm, max_step_mm=2.0)
            open_curve_close_mm = _build_opening_curve_mm(pre_open_mm, grasp_w_mm, max_step_mm=2.0)

            stage_targets = _compute_stage_fk_targets(grasp, selected_flip)
            stage_fk_actual: dict[str, Any] = {}
            seg_shapes: dict[str, list[int]] = {}
            for sname in ("unfold_from_home", "free_to_pregrasp", "approach_linear", "micro_lift", "shelf_extract", "post_lift"):
                arr = res.segments.get(sname)
                if arr is not None and len(arr) > 0:
                    seg_shapes[sname] = [int(arr.shape[0]), int(arr.shape[1])]
                    if sname in stage_targets:
                        stage_fk_actual[sname] = _evaluate_actual_stage_fk(
                            validator,
                            f1_bp,
                            arr[-1],
                            stage_targets[sname]["eef_pos_w"],
                            stage_targets[sname]["eef_R_w"],
                        )

            # 若已到达 approach_linear 末端，计算精确刚体持物相对变换 T_link6_obj 与各抽出/抬升端点的预测物体包络
            held_info: dict[str, Any] = {
                "available": False,
                "proxy_source": "pred_target_est_geometry",
                "micro_lift_gpu_bottom_trim_m": 0.008,
                "shelf_extract_gpu_bottom_trim_m": 0.0,
                "post_lift_gpu_bottom_trim_m": 0.0,
                "independent_audit_uses_untrimmed_obb": True,
                "geometry_prediction_only_note": "持物相对变换仅基于预测目标代理几何刚体假设，严禁据此认定真实物理夹住或无滑移。",
            }
            held_T_l6_obj = np.full((4, 4), np.nan, dtype=np.float64)
            held_lmin = np.full((3,), np.nan, dtype=np.float64)
            held_lmax = np.full((3,), np.nan, dtype=np.float64)
            if "approach_linear" in res.segments and len(res.segments["approach_linear"]) > 0:
                q_g_end = res.segments["approach_linear"][-1]
                T6_g = validator.link6_world_pose(f1_bp, q_g_end)
                hspec = make_held_object_spec(target_spec, T6_g, target_T)
                held_T_l6_obj = np.asarray(hspec.T_link6_obj, dtype=np.float64)
                held_lmin = np.asarray(hspec.local_min, dtype=np.float64)
                held_lmax = np.asarray(hspec.local_max, dtype=np.float64)
                held_info.update(
                    {
                        "available": True,
                        "name": str(hspec.name),
                        "local_min_m": [round(float(v), 6) for v in held_lmin],
                        "local_max_m": [round(float(v), 6) for v in held_lmax],
                        "T_link6_obj": [[round(float(x), 7) for x in row] for row in held_T_l6_obj],
                        "init_obj_center_w": [round(float(v), 6) for v in target_T[:3, 3]],
                    }
                )
                # 预测微抬/抽出/外抬末点的物体整体 max_x、距 0.90 m 前沿净空与抬升 dz
                for sk in ("micro_lift", "shelf_extract", "post_lift"):
                    if sk in res.segments and len(res.segments[sk]) > 0:
                        T6_k = validator.link6_world_pose(f1_bp, res.segments[sk][-1])
                        T_obj_k = T6_k @ held_T_l6_obj
                        q_wxyz = _rotmat_to_wxyz(T_obj_k[:3, :3])
                        max_x_k = float(object_world_max_x(target_spec, T_obj_k[:3, 3], q_wxyz))
                        clr_front_k = float(grasp.shelf_front_edge_x) - max_x_k
                        dz_k = float(T_obj_k[2, 3] - target_T[2, 3])
                        held_info[f"{sk}_end_predicted_object"] = {
                            "center_w": [round(float(v), 6) for v in T_obj_k[:3, 3]],
                            "max_x_m": round(max_x_k, 5),
                            "clearance_outside_shelf_front_mm": round(clr_front_k * 1000.0, 3),
                            "fully_outside_shelf_front": bool(clr_front_k > 0.0),
                            "lift_dz_mm": round(dz_k * 1000.0, 3),
                        }

            # 检查是否具备完整关键段（预抓 + 进指 + 微抬 + 水平抽出 + 架外抬升）
            required_motion_segs = ("free_to_pregrasp", "approach_linear", "micro_lift", "shelf_extract", "post_lift")
            present_segs = [s for s in required_motion_segs if s in res.segments and len(res.segments[s]) > 0]
            missing_segs = [s for s in required_motion_segs if s not in present_segs]
            has_all_key_segments = (len(missing_segs) == 0)

            # 统计各逻辑段状态（未到达段显式标 not_reached）
            stage_status_7 = {
                "0_pre_opening_transition": "discrete_curve_prepared_unverified_by_gpu_planner",
                "1_free_to_pregrasp": res.curobo_stage_status.get("free_to_pregrasp", "not_reached"),
                "2_approach_linear": res.curobo_stage_status.get("approach_linear", "not_reached"),
                "3_closing_sweep": (
                    "checked_ok"
                    if (res.closing_validation is not None and res.closing_validation.valid)
                    else ("checked_failed" if res.closing_validation is not None else "not_reached")
                ),
                "4_micro_lift": res.curobo_stage_status.get("micro_lift", "not_reached"),
                "5_shelf_extract": res.curobo_stage_status.get("shelf_extract", "not_reached"),
                "6_post_lift": res.curobo_stage_status.get("post_lift", "not_reached"),
            }

            tp_summary = {
                "valid": bool(tp_compat.valid),
                "reason": str(tp_compat.reason),
                "retract_mode": str(tp_compat.retract_mode),
                "flipped_180": bool(tp_compat.flipped_180),
                "q_transit": list(tp_compat.q_transit) if tp_compat.q_transit is not None else None,
                "q_pregrasp": list(tp_compat.q_pregrasp) if tp_compat.q_pregrasp is not None else None,
                "q_grasp": list(tp_compat.q_grasp) if tp_compat.q_grasp is not None else None,
                "q_micro_lift": list(tp_compat.q_micro_lift) if tp_compat.q_micro_lift is not None else None,
                "q_extract_waypoints": [list(w) for w in tp_compat.q_extract_waypoints],
                "q_lift": list(tp_compat.q_lift) if tp_compat.q_lift is not None else None,
            }

            plan_record = {
                "group_key": gkey,
                "map_key": gctx["map_key"],
                "map_version_hash": gctx["esdf_grid"].map_version_hash(),
                "candidate_id": cid,
                "prefilter_rank": int(cdict.get("prefilter_rank", 0)),
                "selected_flip_180": selected_flip,
                "used_home_unfold": bool(res.used_home_unfold),
                "gpu_planning_scene_mode": "cuboid_static_plus_target_proxy_only_no_esdf_in_gpu",
                "curobo_success": bool(res.curobo_success),
                "curobo_internal_obb_audit_valid": bool(res.independent_audit_valid),
                "planner_valid_flag": bool(res.valid),
                "has_all_key_segments": bool(has_all_key_segments),
                "present_segments": present_segs,
                "missing_segments": missing_segs,
                "failure_stage": str(res.failure_stage),
                "reason": str(res.reason),
                "stage_status_7": stage_status_7,
                "curobo_raw_stage_status": dict(res.curobo_stage_status),
                "segment_shapes": seg_shapes,
                "opening_curves_meta": {
                    "f1_start_opening_mm": round(f1_open_mm, 4),
                    "pregrasp_opening_mm": round(pre_open_mm, 4),
                    "grasp_width_mm": round(grasp_w_mm, 4),
                    "pre_curve_n_samples": int(len(open_curve_pre_mm)),
                    "pre_curve_step_mm": round(float(abs(open_curve_pre_mm[1] - open_curve_pre_mm[0])), 4),
                    "close_curve_n_samples": int(len(open_curve_close_mm)),
                    "close_curve_step_mm": round(float(abs(open_curve_close_mm[1] - open_curve_close_mm[0])), 4),
                },
                "tcp_pos_err_mm": round(float(res.tcp_pos_err_m) * 1000.0, 4),
                "tcp_rot_err_deg": round(float(res.tcp_rot_err_deg), 4),
                "min_joint_margin_deg": round(float(res.min_joint_margin_deg), 4),
                "comfort_metrics": dict(res.comfort_metrics),
                "stage_fk_targets": {k: v for k, v in stage_targets.items() if k != "_meta"},
                "extract_plan_meta": stage_targets["_meta"],
                "stage_fk_actual": stage_fk_actual,
                "held_object_info": held_info,
                "planner_internal_validations": {
                    "unfold": _validation_to_dict(res.unfold_validation),
                    "pregrasp": _validation_to_dict(res.pregrasp_validation),
                    "approach": _validation_to_dict(res.approach_validation),
                    "closing": _validation_to_dict(res.closing_validation),
                    "extract": _validation_to_dict(res.extract_validation),
                },
                "trajectory_plan_compatible_summary": tp_summary,
                "timings_ms": {**dict(res.timings_ms), "wrapper_wall_ms": wall_ms},
                "eligible_for_physical_submission": False,
                "physical_executed": None,
                "physical_success": None,
            }

            # 独立保存每个候选的完整分段原始数据至新目录 20b/plans/（与原 18C 轨迹完全分离）
            npz_path = plans_dir / f"exp20b__{gkey}__{cid}__full_plan.npz"
            save_arrays: dict[str, Any] = {
                "q_start_rad": f1_q.astype(np.float64),
                "base_pose_w": np.asarray(f1_bp, dtype=np.float64),
                "opening_curve_pre_mm": open_curve_pre_mm,
                "opening_curve_close_mm": open_curve_close_mm,
                "held_T_link6_obj": held_T_l6_obj,
                "held_local_min_m": held_lmin,
                "held_local_max_m": held_lmax,
                "plan_record_json": np.array(json.dumps(plan_record, indent=2, ensure_ascii=False)),
            }
            for sname, sarr in res.segments.items():
                if sarr is not None and len(sarr) > 0:
                    save_arrays[f"seg__{sname}"] = np.asarray(sarr, dtype=np.float64)
            np.savez_compressed(npz_path, **save_arrays)
            plan_record["plan_npz_rel"] = str(npz_path.relative_to(out_dir))
            plan_record["plan_npz_sha256"] = sha256_file(npz_path)

            cand_reports.append(plan_record)
            print(
                f"[20B] {gkey:15s} | {cid:18s} | curobo_ok={str(res.curobo_success):5s} "
                f"| obb_ok={str(res.independent_audit_valid):5s} | segs={len(present_segs)}/5 "
                f"| fail={res.failure_stage:22s} | wall={wall_ms:.0f}ms",
                flush=True,
            )

        groups_out[gkey] = {
            "group_key": gkey,
            "map_key": gctx["map_key"],
            "map_version_hash": gctx["esdf_grid"].map_version_hash(),
            "n_cuboids_loaded_in_gpu_scene": int(n_cuboids_loaded),
            "n_static_fixture_shapes": int(len(gctx["static_37"])),
            "n_clustered_observed_obstacle_boxes": int(len(gctx["obs_shapes"])),
            "esdf_loaded_in_gpu_optimizer": False,
            "scene_geometry_by_stage": {
                "1_free_to_pregrasp": "37 known static shelf cuboids + clustered observed obstacles (0) + predicted_target_proxy cuboid (enabled); NO B2 ESDF in GPU",
                "2_approach_linear": "37 known static shelf cuboids + clustered observed obstacles (0); predicted_target_proxy cuboid disabled (replaced by 20C online pointcloud/palm check); NO B2 ESDF in GPU",
                "4_micro_lift": "37 known static shelf cuboids + clustered observed obstacles (0) + attached predicted_target_proxy spheres (bottom_trim_m=0.008 m in GPU; untrimmed 0.0 m in 20C audit); NO B2 ESDF in GPU",
                "5_shelf_extract": "37 known static shelf cuboids + clustered observed obstacles (0) + attached predicted_target_proxy spheres (bottom_trim_m=0.0 m); NO B2 ESDF in GPU",
                "6_post_lift": "37 known static shelf cuboids + clustered observed obstacles (0) + attached predicted_target_proxy spheres (bottom_trim_m=0.0 m); NO B2 ESDF in GPU",
            },
            "n_candidates_evaluated": len(cand_reports),
            "n_curobo_complete_segments": sum(1 for r in cand_reports if r["curobo_success"] and r["has_all_key_segments"]),
            "n_curobo_internal_obb_valid": sum(1 for r in cand_reports if r["planner_valid_flag"] and r["has_all_key_segments"]),
            "candidates": cand_reports,
        }

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    curobo_ver = str(unified_adapter.curobo_version)
    curobo_path = str(unified_adapter.curobo_path)
    unified_adapter.close()
    gc.collect()
    torch.cuda.empty_cache()

    rep_20b = {
        "schema": "exp20b_curobo_full_plan_batch_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "protocol": {
            "planner_backend_id": "curobo_grasp_planner",
            "curobo_version": curobo_ver,
            "curobo_path": curobo_path,
            "seed": int(seed),
            "limit_mode": "comfort",
            "max_free_attempts": int(max_free_attempts),
            "internal_stage_attempts_default": {
                "approach_linear": 3,
                "micro_lift": 3,
                "shelf_extract": 3,
                "post_lift": 3,
            },
            "clearances_m": {
                "pregrasp_clearance_m": 0.005,
                "approach_clearance_m": 0.003,
                "extract_clearance_m": 0.003,
                "self_clearance_m": 0.003,
            },
            "flip_policy": "locked_to_frozen_selected_flip_180_only",
            "total_candidates_called": int(total_calls),
            "max_budget_candidates": 8,
            "gpu_planning_scene_mode": "cuboid_static_plus_target_proxy_only_no_esdf_in_gpu",
            "planner_init_s": planner_init_s,
            "peak_vram_mb": peak_vram_mb,
        },
        "groups": groups_out,
    }
    (out_20b / "20b_full_plan_report.json").write_text(
        json.dumps(rep_20b, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[20B] Done total_calls={total_calls} peak_vram={peak_vram_mb}MB", flush=True)
    return rep_20b


def main() -> int:
    ap = argparse.ArgumentParser(description="exp20B cuRobo 完整分段抓取规划 GPU worker（<= 8 候选）。")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-free-attempts", type=int, default=2)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    run_20b_gpu_batch(out_dir=out_dir, seed=args.seed, max_free_attempts=args.max_free_attempts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
