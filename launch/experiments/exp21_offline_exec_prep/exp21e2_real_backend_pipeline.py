#!/usr/bin/env python3
"""exp21E 统一离线后端入口（串联 S1–S8，支持 CPU E1 预检、真实 O->F1 离线 GPU 批次与 E2-3 首次微抬冲突反投影归因）。

设计边界：
1. 只读真实历史同步帧目录（O 与 F1），显式标注 `historical_real_capture_replay`，绝不读取 F0/真值/旧缓存；
2. 逐级重算 S1–S7 内容摘要，任何缺字段/跨幕/换图/错候选/同名替换/F0 冒充 F1/仅重算外层摘要均在首个可发现阶段停止且下游调用次数严格为 0；
3. 真实路径在 S6–S7 强制执行 20D 真实 `grasp` 与 `obs_corrected` 绑定检查、固定 DP 简化与全量 120 Hz 公共球体积 + 联合盒 SAT 重核，止于 S8（零下发、禁用模拟许可）；
4. 对新结果首次微抬冲突（若存在）自动反投影至 O/F1 原始深度、本体掩膜与预测掩膜边缘，分清盒角/格心/遮挡/不一致，绝不预设旧两格或删障碍；
5. 全程 `eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[3]
EXP18_DIR = ROOT / "launch/experiments/exp18_sync_observation"
EXP20_DIR = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP18_DIR), str(EXP20_DIR), str(EXP21_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp20d_extended_diagnostics as mod_20d
import exp21d1_runtime_adapter_executor as mod_21d1
import exp21d2_unified_compile_and_verify as mod_21d2
import exp21e1_fixes_and_opening_audit as mod_21e1
from mobile_manipulator.contracts.gripper_geometry import gripper_gap_to_command
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    compute_target_points_sha256,
    compute_target_proxy_sha256,
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.grasping.interface import (
    GraspObservationInput,
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
)
from mobile_manipulator.perception.geometry_fit import cluster_observed_obstacles
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, load_esdf_grid_npz
from mobile_manipulator.perception.robot_body_filter import (
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import (
    validate_and_bind_frame_perception,
    verify_multiview_target_identity,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    build_static_fixture_shapes,
)


_cjk_candidates = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "SimHei"]
_avail_fonts = {f.name for f in font_manager.fontManager.ttflist}
_chosen_font = next((f for f in _cjk_candidates if f in _avail_fonts), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [_chosen_font, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C06_SCENE_NAME = "exp04_rack35_mixed"
C06_CASE_ID = "C06"


# ---------------------------------------------------------------------------
# 1. CPU S1 加载与 S2-Prepare（本体过滤 + 15H 绑定 + 跨视身份 + 双视点云与代理）
# ---------------------------------------------------------------------------

def run_cpu_s1_verify_frames(
    *,
    run_dir: Path,
    source_frames_dir: Path = mod_21e1.EXP18_R4_FRAMES_DIR,
    o_rel_path: str = mod_21e1.DEFAULT_O_FRAME_REL,
    f1_rel_path: str = mod_21e1.DEFAULT_F1_FRAME_REL,
    processing_run_id: str,
    expected_scene_id: str = "C06",
    expected_target_class: str = "mug",
) -> dict[str, Any]:
    s1 = mod_21e1.load_and_verify_real_o_f1_frames_21e(
        source_frames_dir=source_frames_dir,
        o_rel_path=o_rel_path,
        f1_rel_path=f1_rel_path,
        expected_scene_id=expected_scene_id,
        expected_target_class=expected_target_class,
        processing_run_id=processing_run_id,
    )
    if not s1["ok"]:
        raise RuntimeError(f"S1 real frame verification failed: {s1['errors']}")

    s1_dir = run_dir / "s1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    # 写盘前剥离内存数组，仅留元数据与内容摘要
    s1_disk = {k: v for k, v in s1.items() if k != "frames"}
    s1_disk["frames"] = {
        tag: {fk: fv for fk, fv in finfo.items() if fk != "loaded_frame"}
        for tag, finfo in s1["frames"].items()
    }
    (s1_dir / "s1_verified_frames.json").write_text(json.dumps(s1_disk, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return s1_disk


def run_cpu_s2_prepare_bound_perception(*, run_dir: Path) -> dict[str, Any]:
    """在 env_vision_seg 完成新鲜 YOLOE 预测后，纯 CPU 执行本体过滤、15H 绑定、跨视身份检查与双视点云/代理构建。"""
    t0 = time.perf_counter()
    s1_doc = json.loads((run_dir / "s1/s1_verified_frames.json").read_text(encoding="utf-8"))
    seg_doc = json.loads((run_dir / "s2/seg/s2_fresh_seg_summary.json").read_text(encoding="utf-8"))
    src_dir = Path(s1_doc["source_frames_dir"]).resolve()

    if str(seg_doc["source_capture_run_id"]) != str(s1_doc["source_capture_run_id"]) or str(seg_doc["processing_run_id"]) != str(s1_doc["processing_run_id"]):
        raise RuntimeError("S2-prepare refusing cross-episode seg summary!")
    if str(seg_doc["s1_binding_sha256"]) != str(s1_doc["s1_binding_sha256"]):
        raise RuntimeError("S2-prepare s1_binding_sha256 mismatch!")

    static_37 = build_static_fixture_shapes(get_scene_cfg(C06_SCENE_NAME))
    shelf_params = mod_20a.validate_and_resolve_shelf_parameters(
        static_fixture_shapes=static_37,
        requested_shelf_front_edge_x=0.90,
        requested_floor_z_m=0.50,
        requested_shelf_clearance_m=0.35,
        requested_retract_mode="shelf_extract",
    )

    per_frame_bound: dict[str, Any] = {}
    rf_mask_shas: dict[str, str] = {}
    pred_files_meta: dict[str, Any] = {}
    loaded_recs = []

    for tag in ("O", "F1"):
        finfo = s1_doc["frames"][tag]
        srec = seg_doc["records"][tag]
        raw_p = (src_dir / finfo["rel_path"]).resolve()
        pred_p = (run_dir / srec["pred_npz_rel"]).resolve()
        fr = load_replay_frame_readonly(raw_p, view_name=finfo["pose_name"], frame_id=finfo["frame_id"], require_synchronized_frame=True)
        pred = load_prediction_npz_readonly(pred_p)
        if not pred.get("exists"):
            raise FileNotFoundError(f"Missing fresh pred NPZ: {pred_p}")
        with np.load(pred_p, allow_pickle=False) as zp:
            obs_mask = np.asarray(zp["obstacle_mask"], dtype=bool)
        gstate = fr["derived_gripper_capture_state"]
        rf_res = filter_robot_body_depth(
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            base_pose_w=fr["base_pose_w"],
            q_arm_rad=fr["q_view_actual"],
            gripper_state=gstate,
            pred_target_mask=pred.get("pred_target_mask"),
            config=RobotBodyFilterConfig(
                allow_inferred_opening_exclusion=False,
                allow_wrist_rigid_fallback_on_base_drift=False,
            ),
        )
        expected_src_str = str(raw_p.relative_to(ROOT)) if raw_p.is_relative_to(ROOT) else str(raw_p)
        val_rec = validate_and_bind_frame_perception(
            expected_frame_id=str(finfo["frame_id"]),
            expected_target_class=str(s1_doc["target_class"]),
            expected_match_mode="broad",
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            pred_target_mask=pred.get("pred_target_mask"),
            pred_meta=pred.get("pred_meta"),
            expected_source_file=expected_src_str,
            pred_file_path=pred.get("file_path"),
            depth_min_m=0.05,
            depth_max_m=2.20,
            floor_z_m=float(shelf_params["floor_z_m"]),
            min_target_3d_points=30,
            robot_filter_result=rf_res,
        )
        rf_sha = hashlib.sha256(np.ascontiguousarray(rf_res["robot_confirmed_mask"], dtype=np.uint8).tobytes()).hexdigest()
        rf_mask_shas[tag] = rf_sha
        tmask_sha = hashlib.sha256(np.ascontiguousarray(pred["pred_target_mask"], dtype=np.uint8).tobytes()).hexdigest()
        pred_files_meta[tag] = {
            "pred_npz_rel": srec["pred_npz_rel"],
            "pred_npz_sha256": mod_21e1.sha256_file_bytes(pred_p),
            "target_mask_sha256": tmask_sha,
        }
        per_frame_bound[tag] = {
            "tag": tag,
            "frame_id": finfo["frame_id"],
            "expected_source_file": expected_src_str,
            "pred_npz_rel": srec["pred_npz_rel"],
            "pred_npz_sha256": pred_files_meta[tag]["pred_npz_sha256"],
            "robot_filter_mask_sha256": rf_sha,
            "robot_filter_summary": rf_res["summary"],
            "bound_record": val_rec["bound_record"],
            "allow_target_exclusion_after_mv": True,
        }
        loaded_recs.append({"tag": tag, "fr": fr, "pred": pred, "obs_mask": obs_mask, "rf": rf_res, "val": val_rec})

    # 跨视身份核验 O vs F1（严禁把不同物体当同一双视目标）
    mv_check = verify_multiview_target_identity([loaded_recs[0]["val"], loaded_recs[1]["val"]])
    if not mv_check.get("identity_confirmed", False):
        raise RuntimeError(f"S2 multiview target identity check failed: {mv_check}")

    f1_fr = loaded_recs[1]["fr"]
    start_base = tuple(float(v) for v in f1_fr["base_pose_w"])
    ule = UnifiedLocalEnvironment(
        static_fixture_shapes=list(static_37),
        floor_z_m=float(shelf_params["floor_z_m"]),
        shelf_front_edge_x=float(shelf_params["shelf_front_edge_x_m"]),
        shelf_clearance_m=float(shelf_params["shelf_clearance_m"]),
        retract_mode=str(shelf_params["retract_mode"]),
        target_class=str(s1_doc["target_class"]),
        initial_base_pose_w=start_base,
    )
    cam_poses_w = []
    for r in loaded_recs:
        fr = r["fr"]
        rf = r["rf"]
        val = r["val"]
        ule.ingest_view(
            depth_m=rf["filtered_env_depth_m"],
            valid_depth=rf["env_valid_depth_after_robot_filter"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            target_mask=val["exclude_mask"],
            obstacle_mask=r["obs_mask"] & (~rf["robot_confirmed_mask"]),
            base_pose_w=tuple(float(v) for v in fr["base_pose_w"]),
            rgb=fr["rgb"],
            q_view_actual=fr["q_view_actual"],
            view_name=f"{r['tag']}_{fr['view_name']}",
            mask_source=f"exp21e_fresh::{r['tag']}_yoloe_broad_robot_filtered",
            target_confidence=float((r["pred"]["pred_meta"] or {}).get("target_confidence", 0.0)),
        )
        cam_poses_w.append(np.asarray(fr["T_world_optical"], dtype=np.float64))

    obs = ule.build_grasp_observation(base_pose_w=start_base, include_est_geometry=True)
    est = obs.est_geometry
    est_dict = None
    proxy_dict = None
    if est is not None and est.valid and est.est_center_w is not None and est.est_size_xyz is not None:
        est_spec = est.to_estimated_spec("pred_target_est_geom")
        est_T = est.world_pose_matrix()
        est_dict = {
            "valid": True,
            "est_shape": str(est.est_shape),
            "est_center_w": [round(float(v), 6) for v in est.est_center_w],
            "est_size_xyz": [round(float(v), 6) for v in est.est_size_xyz],
            "est_yaw_rad": round(float(est.est_yaw_rad), 6),
            "width_uncertainty_m": round(float(est.width_uncertainty_m), 5),
            "valid_points": int(est.valid_points),
            "fit_residual_mm": round(float(est.fit_residual_mm), 3),
            "world_pose_4x4": [[round(float(x), 7) for x in row] for row in est_T],
        }
        proxy_dict = {
            "source": "pred_target_est_geometry",
            "shape": str(est_spec.shape),
            "size_xyz": [round(float(v), 6) for v in est_spec.size],
            "radius_m": round(float(est_spec.radius), 6) if est_spec.shape == "cylinder" else None,
            "world_pose_4x4": [[round(float(x), 7) for x in row] for row in est_T],
        }
    else:
        pc_spec, pc_T, pc_meta = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=0.50, name="pred_target_pc_aabb")
        if pc_spec is not None and pc_T is not None:
            proxy_dict = {
                "source": str(pc_meta["source"]),
                "shape": str(pc_spec.shape),
                "size_xyz": [round(float(v), 6) for v in pc_spec.size],
                "radius_m": None,
                "world_pose_4x4": [[round(float(x), 7) for x in row] for row in pc_T],
            }

    s2_dir = run_dir / "s2"
    dual_npz = s2_dir / "dual_view_O_F1_pred_input.npz"
    np.savez_compressed(
        dual_npz,
        target_points_w=obs.target_points_w.astype(np.float64),
        obstacle_points_w=obs.obstacle_points_w.astype(np.float64),
        T_world_camera_latest=np.asarray(f1_fr["T_world_optical"], dtype=np.float64),
        camera_poses_w=np.stack(cam_poses_w, axis=0).astype(np.float64),
        base_pose_w=np.asarray(start_base, dtype=np.float64),
        q_view_actual=np.asarray(f1_fr["q_view_actual"], dtype=np.float64),
    )

    tpts_sha = compute_target_points_sha256(obs.target_points_w)
    tproxy_sha = compute_target_proxy_sha256(proxy_dict)
    s2_chain_sha = mod_21e1.sha256_canonical_json({
        "s1_binding_sha256": s1_doc["s1_binding_sha256"],
        "pred_shas": {tag: f"{pred_files_meta[tag]['pred_npz_sha256']}:{pred_files_meta[tag]['target_mask_sha256']}" for tag in ("O", "F1")},
        "robot_filter_mask_sha256s": rf_mask_shas,
        "target_points_sha256": tpts_sha,
        "target_proxy_sha256": tproxy_sha,
    })

    out_doc = {
        "schema": "exp21e_s2_bound_perception_v1",
        "ok": True,
        "used_sim_gt_mask": False,
        "used_oracle": False,
        "source_capture_run_id": s1_doc["source_capture_run_id"],
        "processing_run_id": s1_doc["processing_run_id"],
        "target_class": s1_doc["target_class"],
        "s1_binding_sha256": s1_doc["s1_binding_sha256"],
        "s2_binding_sha256": s2_chain_sha,
        "per_frame_pred_files": pred_files_meta,
        "per_frame_bound": per_frame_bound,
        "robot_filter_mask_sha256s": rf_mask_shas,
        "multiview_identity_check": mv_check,
        "shelf_params": shelf_params,
        "static_fixture_shapes": static_37,
        "n_target_points_w": int(len(obs.target_points_w)),
        "n_obstacle_points_w": int(len(obs.obstacle_points_w)),
        "target_points_sha256": tpts_sha,
        "target_proxy_sha256": tproxy_sha,
        "est_geometry": est_dict,
        "predicted_target_proxy": proxy_dict,
        "dual_input_npz_rel": str(dual_npz.relative_to(run_dir)),
        "dual_input_npz_sha256": mod_21e1.sha256_file_bytes(dual_npz),
        "prepare_wall_s": round(time.perf_counter() - t0, 3),
    }
    (s2_dir / "s2_bound_perception.json").write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_doc


# ---------------------------------------------------------------------------
# 2. E2-3: 新结果首次微抬冲突自动反投影归因（绝不预设旧两格、不删障碍、不换序）
# ---------------------------------------------------------------------------

def analyze_first_micro_lift_conflict_with_frame_backprojection(
    *,
    candidate_id: str,
    q_ml_120hz: np.ndarray,
    base_pose_w: tuple[float, float, float],
    validator: UsdCollisionValidator,
    held_T_link6_obj: np.ndarray,
    union_lmin: np.ndarray,
    union_lmax: np.ndarray,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    s1_doc: Mapping[str, Any],
    s2_doc: Mapping[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    """对任意在微抬段检出联合盒 B2 直接重叠的新候选，自动定位全部命中格、首次相交时刻，并反投影至 O/F1 原始深度与掩膜边缘。"""
    vs = float(esdf_grid.voxel_size_m)
    nx, ny, nz = esdf_grid.shape_xyz
    T_grid = esdf_grid.pose_matrix()
    T_inv = np.linalg.inv(T_grid)
    mid_ijk = 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)

    eff_obs = np.asarray(cred_audit["eff_obs"], dtype=bool)
    loc_inc = np.asarray(cred_audit["locally_inconsistent_mask"], dtype=bool)
    nonpos_mask = eff_obs & (esdf_grid.esdf_m <= 1e-6)
    nonpos_ijks = np.argwhere(nonpos_mask)
    if len(nonpos_ijks) == 0:
        return {"candidate_id": candidate_id, "has_micro_lift_conflict": False, "hit_voxels": []}
    nonpos_centers_loc = (nonpos_ijks.astype(np.float64) - mid_ijk[None, :]) * vs

    loc_c = 0.5 * (union_lmin + union_lmax)
    loc_half = 0.5 * (union_lmax - union_lmin)

    hit_records: dict[tuple[int, int, int], dict[str, Any]] = {}
    first_conflict_tick: int | None = None

    for t in range(len(q_ml_120hz)):
        T6 = validator.link6_world_pose(base_pose_w, q_ml_120hz[t])
        T_obj = T6 @ held_T_link6_obj
        obb_c_w = T_obj[:3, 3] + T_obj[:3, :3] @ loc_c
        obb_R_w = T_obj[:3, :3]
        c_loc = T_inv[:3, :3] @ obb_c_w + T_inv[:3, 3]
        R_loc = T_inv[:3, :3] @ obb_R_w

        sat_hit = mod_20d._obb_intersects_axis_aligned_voxels_sat(
            obb_center_local=c_loc,
            obb_R_local=R_loc,
            obb_half=loc_half,
            voxel_centers_local=nonpos_centers_loc,
            voxel_half=0.5 * vs,
        )
        if not np.any(sat_hit):
            continue
        if first_conflict_tick is None:
            first_conflict_tick = int(t)
        for idx_hit in np.flatnonzero(sat_hit):
            ijk = tuple(int(v) for v in nonpos_ijks[idx_hit])
            vc_loc = nonpos_centers_loc[idx_hit]
            # 区分：格心直接落入 OBB 内部 vs 仅盒角/棱面 SAT 擦边相交！
            rel_in_obb = R_loc.T @ (vc_loc - c_loc)
            center_inside_obb = bool(np.all(np.abs(rel_in_obb) <= loc_half + 1e-9))
            corner_or_face_sat_only = not center_inside_obb
            if ijk not in hit_records:
                vc_w = T_grid[:3, :3] @ vc_loc + T_grid[:3, 3]
                hit_records[ijk] = {
                    "ijk": list(ijk),
                    "world_center_m": [round(float(v), 5) for v in vc_w],
                    "raw_esdf_mm": round(float(esdf_grid.esdf_m[ijk]) * 1000.0, 3),
                    "locally_credible": bool(not loc_inc[ijk]),
                    "locally_inconsistent": bool(loc_inc[ijk]),
                    "camera_surface_band": bool(esdf_grid.camera_surface_band_mask[ijk]) if esdf_grid.camera_surface_band_mask is not None else None,
                    "camera_free": bool(esdf_grid.camera_free_mask[ijk]) if esdf_grid.camera_free_mask is not None else None,
                    "first_hit_tick_120hz": int(t),
                    "first_hit_time_s": round(float(t) / 120.0, 4),
                    "total_hit_ticks": 0,
                    "center_inside_obb_ticks": 0,
                    "corner_or_face_sat_only_ticks": 0,
                }
            hit_records[ijk]["total_hit_ticks"] += 1
            if center_inside_obb:
                hit_records[ijk]["center_inside_obb_ticks"] += 1
            else:
                hit_records[ijk]["corner_or_face_sat_only_ticks"] += 1

    if not hit_records:
        return {"candidate_id": candidate_id, "has_micro_lift_conflict": False, "hit_voxels": []}

    # 反投影至 O 与 F1 原始 RGB-D、本体掩膜与预测掩膜边缘
    src_dir = Path(s1_doc["source_frames_dir"]).resolve()
    frame_bundles: dict[str, Any] = {}
    for tag in ("O", "F1"):
        finfo = s1_doc["frames"][tag]
        fspec = s2_doc["per_frame_bound"][tag]
        fr = load_replay_frame_readonly((src_dir / finfo["rel_path"]).resolve(), view_name=finfo["pose_name"], frame_id=finfo["frame_id"], require_synchronized_frame=True)
        pred = load_prediction_npz_readonly((run_dir / fspec["pred_npz_rel"]).resolve())
        rf = filter_robot_body_depth(
            depth_m=fr["depth_m"], valid_depth=fr["valid_depth"], K=fr["K"],
            T_world_optical=fr["T_world_optical"], base_pose_w=fr["base_pose_w"],
            q_arm_rad=fr["q_view_actual"], gripper_state=fr["derived_gripper_capture_state"],
            pred_target_mask=pred["pred_target_mask"],
            config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
        )
        tmask = np.asarray(pred["pred_target_mask"], dtype=bool)
        # 掩膜外像素到预测掩膜边界的距离（px），以及掩膜内像素到边界的负距离
        dist_out_px = distance_transform_edt(~tmask)
        dist_in_px = distance_transform_edt(tmask)
        frame_bundles[tag] = {
            "K": np.asarray(fr["K"], dtype=np.float64),
            "T_opt_w": np.linalg.inv(np.asarray(fr["T_world_optical"], dtype=np.float64)),
            "depth_m": np.asarray(fr["depth_m"], dtype=np.float64),
            "valid_depth": np.asarray(fr["valid_depth"], dtype=bool),
            "tmask": tmask,
            "rmask": np.asarray(rf["robot_confirmed_mask"], dtype=bool),
            "dist_out_px": dist_out_px,
            "dist_in_px": dist_in_px,
        }

    hit_list = []
    for ijk in sorted(hit_records.keys()):
        rec = dict(hit_records[ijk])
        pw = np.asarray(rec["world_center_m"], dtype=np.float64)
        proj_by_view: dict[str, Any] = {}
        for tag, fb in frame_bundles.items():
            p_cam = fb["T_opt_w"][:3, :3] @ pw + fb["T_opt_w"][:3, 3]
            H, W = fb["depth_m"].shape
            if p_cam[2] <= 0.05:
                proj_by_view[tag] = {"in_front_of_camera": False}
                continue
            uv = fb["K"] @ p_cam
            u = float(uv[0] / uv[2])
            v = float(uv[1] / uv[2])
            ui, vi = int(round(u)), int(round(v))
            in_img = bool(0 <= ui < W and 0 <= vi < H)
            if not in_img:
                proj_by_view[tag] = {"in_image": False, "u": round(u, 2), "v": round(v, 2)}
                continue
            d_meas = float(fb["depth_m"][vi, ui])
            v_dep = bool(fb["valid_depth"][vi, ui])
            dz_mm = round((float(p_cam[2]) - d_meas) * 1000.0, 2) if v_dep and math.isfinite(d_meas) else None
            in_tmask = bool(fb["tmask"][vi, ui])
            in_rmask = bool(fb["rmask"][vi, ui])
            d_edge_px = round(float(-fb["dist_in_px"][vi, ui] if in_tmask else fb["dist_out_px"][vi, ui]), 2)
            # 归因类别：遮挡（前方有更近深度） / 掩膜外缘漏覆盖（距掩膜 <= 8 px 且深度一致） / 独立背景/静障 / 证据不一致
            if not v_dep:
                interp_cat = "invalid_depth_pixel"
            elif dz_mm is not None and dz_mm > 25.0:
                interp_cat = "occluded_behind_closer_surface"
            elif in_rmask:
                interp_cat = "projected_on_robot_body_mask"
            elif in_tmask:
                interp_cat = "inside_pred_target_mask_residual_or_surface_band"
            elif abs(dz_mm or 999.0) <= 25.0 and 0.0 < d_edge_px <= 10.0:
                interp_cat = "outside_target_mask_edge_depth_consistent"
            elif dz_mm is not None and dz_mm < -25.0:
                interp_cat = "in_front_of_measured_depth_map_inconsistent"
            else:
                interp_cat = "independent_env_surface_far_from_mask"

            proj_by_view[tag] = {
                "in_image": True,
                "u_px": round(u, 2),
                "v_px": round(v, 2),
                "voxel_cam_z_mm": round(float(p_cam[2]) * 1000.0, 2),
                "measured_depth_mm": round(d_meas * 1000.0, 2) if v_dep else None,
                "voxel_minus_meas_depth_mm": dz_mm,
                "in_pred_target_mask": in_tmask,
                "in_robot_mask": in_rmask,
                "signed_dist_to_target_mask_edge_px": d_edge_px,
                "attribution_category": interp_cat,
            }
        rec["frame_backprojections"] = proj_by_view
        rec["interaction_geometry_type"] = (
            "voxel_center_inside_union_obb"
            if rec["center_inside_obb_ticks"] > 0
            else "box_corner_or_face_sat_intersection_only"
        )
        hit_list.append(rec)

    return {
        "candidate_id": candidate_id,
        "has_micro_lift_conflict": True,
        "first_conflict_tick_120hz": first_conflict_tick,
        "first_conflict_time_s": round(float(first_conflict_tick) / 120.0, 4) if first_conflict_tick is not None else None,
        "n_distinct_hit_voxels": len(hit_list),
        "hit_voxels": hit_list,
    }


# ---------------------------------------------------------------------------
# 3. 统一单幕入口（支持 E1 注入反例测试 + E2 真实 S1–S8 离线全量重核与门控）
# ---------------------------------------------------------------------------

class RealOfflineSingleEpisodeEntry21E:
    """统一单幕实验入口：强制分离 source_capture_run_id 与 processing_run_id，逐级重算内容摘要并在首错阶段零下游中止。"""

    def __init__(
        self,
        *,
        run_dir: Path,
        processing_run_id: str,
        s1_fn: Callable[[], dict[str, Any]],
        s2_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
        s3_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
        s4_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
        s5_fn: Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.processing_run_id = str(processing_run_id)
        self._s1_fn = s1_fn
        self._s2_fn = s2_fn
        self._s3_fn = s3_fn
        self._s4_fn = s4_fn
        self._s5_fn = s5_fn

    def run_provenance_gated_s1_to_s5(self) -> dict[str, Any]:
        """运行 S1–S5 并逐级重算内容摘要，任一级不符立即停止且保证后续阶段调用计数严格为 0。"""
        calls = {"S1": 0, "S2": 0, "S3": 0, "S4": 0, "S5": 0}
        trace: list[dict[str, Any]] = []

        def _stop(stage: str, errors: list[str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
            return {
                "ok": False,
                "stopped_at_stage": stage,
                "errors": list(errors),
                "stage_call_counts": dict(calls),
                "trace": trace,
                **(extra or {}),
            }

        # S1
        calls["S1"] += 1
        s1 = self._s1_fn()
        if not s1.get("ok"):
            trace.append({"stage": "S1", "ok": False, "errors": s1.get("errors", [])})
            return _stop("S1_capture_and_sync_verify", list(s1.get("errors") or ["s1_failed"]))
        trace.append({"stage": "S1", "ok": True, "source_capture_run_id": s1["source_capture_run_id"], "s1_binding_sha256": s1["s1_binding_sha256"]})

        # S2
        calls["S2"] += 1
        s2 = self._s2_fn(s1)
        s2_ok, s2_errs, s2_ver = mod_21e1.verify_s2_provenance_and_recompute(s1=s1, s2=s2, run_dir=self.run_dir)
        if not s2_ok:
            trace.append({"stage": "S2", "ok": False, "errors": s2_errs})
            return _stop("S2_seg_filter_and_proxy", s2_errs)
        trace.append({"stage": "S2", "ok": True, "s2_binding_sha256": s2_ver["s2_binding_sha256"]})

        # S3
        calls["S3"] += 1
        s3 = self._s3_fn(s1, s2)
        s3_ok, s3_errs, s3_ver = mod_21e1.verify_s3_provenance_and_recompute(s1=s1, s2_verified=s2_ver, s3=s3, run_dir=self.run_dir)
        if not s3_ok:
            trace.append({"stage": "S3", "ok": False, "errors": s3_errs})
            return _stop("S3_b2_map_O_to_F1", s3_errs)
        trace.append({"stage": "S3", "ok": True, "s3_binding_sha256": s3_ver["s3_binding_sha256"], "map_version_hash": s3_ver["map_version_hash"]})

        # S4
        calls["S4"] += 1
        s4 = self._s4_fn(s1, s2)
        s4_ok, s4_errs, s4_ver = mod_21e1.verify_s4_provenance_and_recompute(s1=s1, s2_verified=s2_ver, s4=s4, run_dir=self.run_dir)
        if not s4_ok:
            trace.append({"stage": "S4", "ok": False, "errors": s4_errs})
            return _stop("S4_edgegrasp_candidates", s4_errs)
        trace.append({"stage": "S4", "ok": True, "s4_binding_sha256": s4_ver["s4_binding_sha256"], "n_candidates": len(s4_ver["candidates"])})

        # S5
        calls["S5"] += 1
        s5 = self._s5_fn(s1, s2, s3, s4)
        if not s5.get("ok"):
            trace.append({"stage": "S5", "ok": False, "errors": [str(s5.get("reason") or "s5_failed")]})
            return _stop("S5_curobo_full_plan", [str(s5.get("reason") or "s5_failed")])
        cand_rows = list(s5.get("candidates") or [])
        if len(cand_rows) == 0 or len(cand_rows) > 4:
            return _stop("S5_curobo_full_plan", [f"invalid_s5_candidate_count({len(cand_rows)})"])
        s5_ver_list = []
        for crow in cand_rows:
            c_ok, c_errs, c_ver = mod_21e1.verify_s5_candidate_plan_provenance(
                s1=s1, s2_verified=s2_ver, s3_verified=s3_ver, s4_verified=s4_ver, s5_cand=crow, run_dir=self.run_dir
            )
            if not c_ok:
                trace.append({"stage": "S5", "ok": False, "candidate_id": crow.get("candidate_id"), "errors": c_errs})
                return _stop("S5_curobo_full_plan", c_errs)
            s5_ver_list.append(c_ver)
        trace.append({"stage": "S5", "ok": True, "n_plans_verified": len(s5_ver_list)})

        return {
            "ok": True,
            "stopped_at_stage": None,
            "errors": [],
            "stage_call_counts": dict(calls),
            "trace": trace,
            "s1": s1,
            "s2": s2,
            "s2_verified": s2_ver,
            "s3": s3,
            "s3_verified": s3_ver,
            "s4": s4,
            "s4_verified": s4_ver,
            "s5": s5,
            "s5_verified_list": s5_ver_list,
        }


def run_e2_cpu_s6_to_s8_verify_and_gate(
    *,
    run_dir: Path,
    worker_exec_logs: Mapping[str, Any],
) -> dict[str, Any]:
    """在真实 S1–S5 产物全部落盘后，通过统一入口执行严格 S1–S5 内容重算绑定 + S6–S7 全量 120 Hz 核验 + E2-3 冲突反投影 + S8 零下发门控。"""
    t0 = time.perf_counter()
    s1_disk = json.loads((run_dir / "s1/s1_verified_frames.json").read_text(encoding="utf-8"))
    s2_disk = json.loads((run_dir / "s2/s2_bound_perception.json").read_text(encoding="utf-8"))
    s3_disk = json.loads((run_dir / "s3/maps/s3_map_b2_report.json").read_text(encoding="utf-8"))
    s4_disk = json.loads((run_dir / "s4/candidates/s4_edgegrasp_report.json").read_text(encoding="utf-8"))
    s5_disk = json.loads((run_dir / "s5/s5_full_plan_report.json").read_text(encoding="utf-8"))

    # 加载双视点云数组用于 S2 重算核验（绝不跳过数组摘要重算！）
    with np.load((run_dir / s2_disk["dual_input_npz_rel"]).resolve(), allow_pickle=False) as z_in:
        t_pts = np.asarray(z_in["target_points_w"], dtype=np.float64)
        o_pts = np.asarray(z_in["obstacle_points_w"], dtype=np.float64)
        T_cam_latest = np.asarray(z_in["T_world_camera_latest"], dtype=np.float64)
        cam_poses_all = np.asarray(z_in["camera_poses_w"], dtype=np.float64)

    s2_with_arrs = {
        **s2_disk,
        "target_points_w": t_pts,
        "target_proxy_dict": s2_disk["predicted_target_proxy"],
    }
    entry = RealOfflineSingleEpisodeEntry21E(
        run_dir=run_dir,
        processing_run_id=str(s1_disk["processing_run_id"]),
        s1_fn=lambda: mod_21e1.load_and_verify_real_o_f1_frames_21e(
            source_frames_dir=Path(s1_disk["source_frames_dir"]),
            o_rel_path=str(s1_disk["frames"]["O"]["rel_path"]),
            f1_rel_path=str(s1_disk["frames"]["F1"]["rel_path"]),
            expected_scene_id=str(s1_disk["scene_id"]),
            expected_target_class=str(s1_disk["target_class"]),
            processing_run_id=str(s1_disk["processing_run_id"]),
            expected_source_capture_run_id=str(s1_disk["source_capture_run_id"]),
        ),
        s2_fn=lambda _s1: s2_with_arrs,
        s3_fn=lambda _s1, _s2: s3_disk,
        s4_fn=lambda _s1, _s2: s4_disk,
        s5_fn=lambda _s1, _s2, _s3, _s4: s5_disk,
    )
    prov_res = entry.run_provenance_gated_s1_to_s5()
    if not prov_res["ok"]:
        raise RuntimeError(f"E2 S1-S5 provenance verification failed at {prov_res['stopped_at_stage']}: {prov_res['errors']}")

    esdf_grid: UniformESDFGrid = prov_res["s3_verified"]["esdf_grid"]
    cred_audit = audit_esdf_local_credibility(esdf_grid)
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    exec_21d1 = mod_21d1.RuntimeAdaptedGraspExecutor21D1()

    f1_q = np.asarray(s1_disk["frames"]["F1"]["q_arm_rad"], dtype=np.float64).reshape(6)
    f1_bp = tuple(float(v) for v in s1_disk["frames"]["F1"]["base_pose_w"])
    f1_open_m = float(s1_disk["frames"]["F1"]["opening_m"])
    static_37 = list(s2_disk["static_fixture_shapes"])
    obs_shapes = cluster_observed_obstacles(o_pts, static_37) if len(o_pts) > 0 else []
    validator = UsdCollisionValidator.from_observed_scene(static_37, obs_shapes)

    target_proxy_dict = s2_disk["predicted_target_proxy"]
    target_spec, target_T = mod_20a._reconstruct_target_spec_and_pose(target_proxy_dict)
    est_obj = mod_20a._reconstruct_est_geometry(s2_disk["est_geometry"]) if s2_disk.get("est_geometry") else None
    obs_corr = GraspObservationInput(
        target_points_w=t_pts,
        obstacle_points_w=o_pts,
        base_pose_w=f1_bp,
        camera_poses_w=tuple(cam_poses_all[i] for i in range(len(cam_poses_all))),
        floor_z_m=float(s2_disk["shelf_params"]["floor_z_m"]),
        shelf_front_edge_x=float(s2_disk["shelf_params"]["shelf_front_edge_x_m"]),
        shelf_clearance_m=float(s2_disk["shelf_params"]["shelf_clearance_m"]),
        retract_mode=str(s2_disk["shelf_params"]["retract_mode"]),
        target_class=str(s1_disk["target_class"]),
        est_geometry=est_obj,
        T_world_camera_latest=T_cam_latest,
    )
    adapter_gf = GripperFrameAdapter()
    l1_planner = GraspPlanner6D()
    cands_by_id = {str(c["candidate_id"]): c for c in prov_res["s4_verified"]["candidates"]}

    s6_s8_dir = run_dir / "s6_s8"
    s6_s8_dir.mkdir(parents=True, exist_ok=True)
    candidate_results: list[dict[str, Any]] = []
    first_ml_conflict_diag: dict[str, Any] | None = None

    for crow in s5_disk["candidates"]:
        cid = str(crow["candidate_id"])
        cdict = cands_by_id[cid]
        grasp, _gm = mod_20a.reconstruct_and_verify_grasp_pose(
            cand_dict=cdict,
            obs_corrected=obs_corr,
            obs_old_erroneous=obs_corr,
            target_proxy_dict=target_proxy_dict,
            actual_start_opening_m=f1_open_m,
            adapter=adapter_gf,
            l1_planner=l1_planner,
        )
        plan_npz_abs = (run_dir / crow["plan_npz_rel"]).resolve()

        # 逐候选分类保留：未生成完整 5 段 -> 保留真实失败阶段与未测试段，零下发
        if not (crow.get("curobo_success") and crow.get("has_all_key_segments")):
            candidate_results.append({
                "candidate_id": cid,
                "prefilter_rank": crow["prefilter_rank"],
                "selected_flip_180": bool(crow["selected_flip_180"]),
                "plan_complete_5_segments": False,
                "planner_failure_stage": crow.get("failure_stage"),
                "planner_reason": crow.get("reason"),
                "present_segments": crow.get("present_segments"),
                "missing_segments": crow.get("missing_segments"),
                "s6_s7_status": "NOT_TESTED_INCOMPLETE_PLANNER_OUTPUT",
                "s8_gate_dispatched": False,
                "s8_dispatched_commands_count": 0,
                "eligible_for_physical_submission": False,
            })
            continue

        # 真实分支强制执行 20D 语义绑定校验（使用真实 grasp 与 obs_corrected，禁止默认 True！）
        binding_20d = mod_20c.validate_plan_binding_and_semantics_20d(
            plan_npz_path=plan_npz_abs,
            plan_record=crow,
            grasp=grasp,
            obs_corrected=obs_corr,
            target_spec=target_spec,
            target_T=target_T,
            target_proxy_dict=target_proxy_dict,
            validator=validator,
            esdf_grid=esdf_grid,
            f1_q_actual=f1_q,
            f1_base_pose=f1_bp,
            f1_opening_m=f1_open_m,
        )
        with np.load(plan_npz_abs, allow_pickle=False) as z:
            raw_segs = {s: np.asarray(z[f"seg__{s}"], dtype=np.float64) for s in mod_21d2.REQUIRED_MOTION_SEGMENTS}
            op_pre = np.asarray(z["opening_curve_pre_mm"], dtype=np.float64)
            op_cls = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
            h_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
            h_lo = np.asarray(z["held_local_min_m"], dtype=np.float64)
            h_hi = np.asarray(z["held_local_max_m"], dtype=np.float64)

        # S6 + S7: 固定 DP 简化 + 规范化最终指令全量 120 Hz 完整核验（严禁启用模拟许可！）
        res_cv = mod_21d2.compile_and_verify_unified_plan_21d2(
            plan_id=f"exp21e_real_O_F1::{s1_disk['processing_run_id']}::{cid}",
            source_mode="real_offline_rgbd_replay_only",
            group_key="dual_view_O_F1",
            candidate_id=cid,
            selected_flip_180=bool(crow["selected_flip_180"]),
            path_compilation_mode="fixed_dp_simplified",
            raw_segments=raw_segs,
            open_pre_mm=op_pre,
            open_close_mm=op_cls,
            held_T_link6_obj=h_T,
            held_local_min_m=h_lo,
            held_local_max_m=h_hi,
            target_spec=target_spec,
            target_T=target_T,
            target_proxy_dict=target_proxy_dict,
            target_points_w=t_pts,
            grasp=grasp,
            obs_corrected=obs_corr,
            validator=validator,
            static_fixture_shapes=static_37,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph,
            f1_q_actual=f1_q,
            f1_base_pose=f1_bp,
            f1_opening_m=f1_open_m,
            map_key=str(s3_disk["map_key"]),
            target_proxy_sha256=str(s2_disk["target_proxy_sha256"]),
            input_binding_ok=bool(binding_20d["valid"]),
            input_binding_errors=list(binding_20d["all_reasons"]),
            apply_fixed_dp_simplify=True,
            expected_saved_kept_indices=None,
            allow_mock_dispatch_if_limited_pass=False,  # 真实输入路径严禁启用模拟许可！
            eval_grid_mode="full_120hz",
        )

        # 保存编译后的规范计划与核验凭证
        (s6_s8_dir / f"compiled_plan__{cid}.json").write_text(
            json.dumps({"plan_dict": res_cv["plan_dict"], "attestation": res_cv["attestation"], "verdict": res_cv["verdict"]}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # S8 门控校验（经真实 21D1 适配器 + 21E 真实回放门控检查零格式错、零下发，真实回放止于 S8！）
        rt_gate = mod_21d1.StrictSimulationRuntimeCpuDouble(
            initial_arm_q=f1_q.tolist(),
            initial_base_pose_2d=list(f1_bp),
            initial_opening=gripper_gap_to_command(f1_open_m),
        )
        ex_gate = mod_21e1.evaluate_s8_real_replay_gate_21e(
            plan_dict=res_cv["plan_dict"],
            attestation=res_cv["attestation"],
            runtime=rt_gate,
            expected_map_version_hash=str(esdf_grid.map_version_hash()),
            expected_target_proxy_sha256=str(s2_disk["target_proxy_sha256"]),
        )

        # E2-3: 若该候选微抬段存在联合盒直接重叠且尚未保存首次冲突归因，执行完整 O/F1 反投影诊断！
        ml_sat = res_cv["audit"]["per_segment"]["micro_lift"]["full_120hz_union_box_sat"]
        ml_conflict_diag = None
        if int(ml_sat["direct_overlap_steps"]) > 0 and first_ml_conflict_diag is None:
            # 用最终规范化后的 micro_lift 航点重生成精确 120 Hz 序列与未裁剪联合盒
            st_ml = next(s for s in res_cv["plan_dict"]["stages"] if s["stage_id"] == "4_micro_lift")
            q_ml_norm = np.asarray(st_ml["waypoints_rad"], dtype=np.float64)
            q_ml_120, _ = mod_21d2.mod_21c2.generate_full_120hz_arm_sequence(q_ml_norm, speed_rad_s=float(st_ml["speed_rad_s"]))
            T6_g = validator.link6_world_pose(f1_bp, np.asarray(next(s for s in res_cv["plan_dict"]["stages"] if s["stage_id"] == "2_approach_linear")["waypoints_rad"][-1], dtype=np.float64))
            T_obj_g = T6_g @ h_T
            pts_fin = t_pts[np.all(np.isfinite(t_pts), axis=1)]
            loc_pts = (pts_fin - T_obj_g[:3, 3][None, :]) @ T_obj_g[:3, :3]
            union_lmin = np.minimum(h_lo, loc_pts.min(axis=0))
            union_lmax = np.maximum(h_hi, loc_pts.max(axis=0))
            ml_conflict_diag = analyze_first_micro_lift_conflict_with_frame_backprojection(
                candidate_id=cid,
                q_ml_120hz=q_ml_120,
                base_pose_w=f1_bp,
                validator=validator,
                held_T_link6_obj=h_T,
                union_lmin=union_lmin,
                union_lmax=union_lmax,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                s1_doc=s1_disk,
                s2_doc=s2_disk,
                run_dir=run_dir,
            )
            first_ml_conflict_diag = ml_conflict_diag

        g_errs = list(ex_gate.get("gate_errors") or [])
        bad_fmt = any(
            tok in e
            for e in g_errs
            for tok in (
                "invalid_retract_mode",
                "final_dispatched_waypoints_not_independently_verified",
                "status=None",
                "ext=None",
                "unknown_plan_source_mode",
            )
        )
        candidate_results.append({
            "candidate_id": cid,
            "prefilter_rank": crow["prefilter_rank"],
            "selected_flip_180": bool(crow["selected_flip_180"]),
            "plan_complete_5_segments": True,
            "binding_20d_valid": bool(binding_20d["valid"]),
            "binding_20d_reasons": list(binding_20d["all_reasons"]),
            "total_120hz_cmd_ticks": res_cv["audit"]["total_120hz_cmd_ticks"],
            "arm_target_state_120hz_cmd_gen_s": res_cv["audit"]["arm_target_state_120hz_cmd_gen_s"],
            "verify_wall_s": res_cv["audit"]["verify_wall_s"],
            "skipped_via_points": res_cv["audit"]["skipped_via_points"],
            "verdict_status": res_cv["verdict"]["final_status"],
            "independent_geom_ok": res_cv["verdict"]["independent_geom_ok"],
            "has_b2_direct_conflict": res_cv["verdict"]["has_b2_direct_conflict"],
            "has_b2_insufficient_evidence": res_cv["verdict"]["has_b2_insufficient_evidence"],
            "geom_errors": res_cv["verdict"]["geom_errors"],
            "b2_direct_errors": res_cv["verdict"]["b2_direct_errors"],
            "micro_lift_union_sat_overlap": f"{ml_sat['direct_overlap_steps']}/{ml_sat['n_120hz_steps']}",
            "extract_union_sat_overlap": f"{res_cv['audit']['per_segment']['shelf_extract']['full_120hz_union_box_sat']['direct_overlap_steps']}/{res_cv['audit']['per_segment']['shelf_extract']['full_120hz_union_box_sat']['n_120hz_steps']}",
            "post_lift_union_sat_overlap": f"{res_cv['audit']['per_segment']['post_lift']['full_120hz_union_box_sat']['direct_overlap_steps']}/{res_cv['audit']['per_segment']['post_lift']['full_120hz_union_box_sat']['n_120hz_steps']}",
            "extract_exit_clearances_mm": res_cv["audit"]["extract_exit_clearances_mm"],
            "post_lift_dz_mm": res_cv["audit"]["post_lift_dz_mm"],
            "approach_alternative_check": res_cv["audit"]["approach_alternative_check"],
            "link_volume_coverage_totals": res_cv["audit"]["link_volume_coverage_totals"],
            "canonical_payload_sha256": res_cv["plan_dict"]["canonical_payload_sha256"],
            "s8_gate_passed": ex_gate["gate_passed"],
            "s8_gate_dispatched": ex_gate["dispatched"],
            "s8_dispatched_commands_count": ex_gate["dispatched_commands_count"],
            "s8_gate_errors": g_errs,
            "s8_zero_format_errors": not bad_fmt,
            "eligible_for_physical_submission": False,
        })

    e2_summary = {
        "schema": "exp21e2_real_offline_backend_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "replay_mode": "historical_real_capture_replay",
        "stopped_at_stage": "S8_permission_gate",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "real_physics_steps_advanced": 0,
        "source_capture_run_id": s1_disk["source_capture_run_id"],
        "processing_run_id": s1_disk["processing_run_id"],
        "target_class": s1_disk["target_class"],
        "view_order": ["O", "F1"],
        "s1_to_s5_provenance_chain": {
            "ok": True,
            "s1_binding_sha256": s1_disk["s1_binding_sha256"],
            "s2_binding_sha256": prov_res["s2_verified"]["s2_binding_sha256"],
            "s3_binding_sha256": prov_res["s3_verified"]["s3_binding_sha256"],
            "s4_binding_sha256": prov_res["s4_verified"]["s4_binding_sha256"],
            "map_version_hash": prov_res["s3_verified"]["map_version_hash"],
            "target_points_sha256": prov_res["s2_verified"]["target_points_sha256"],
            "target_proxy_sha256": prov_res["s2_verified"]["target_proxy_sha256"],
            "stage_call_counts": prov_res["stage_call_counts"],
        },
        "worker_execution_logs": dict(worker_exec_logs),
        "stage_summaries": {
            "S1": {"o_to_f1_base_drift_xy_mm": s1_disk["o_to_f1_base_drift_xy_mm"], "o_to_f1_base_drift_yaw_deg": s1_disk["o_to_f1_base_drift_yaw_deg"]},
            "S2": {
                "n_target_points_w": s2_disk["n_target_points_w"],
                "n_obstacle_points_w": s2_disk["n_obstacle_points_w"],
                "multiview_same_target": s2_disk["multiview_identity_check"].get("identity_confirmed"),
                "prepare_wall_s": s2_disk["prepare_wall_s"],
            },
            "S3": {"observed_voxels": s3_disk["observed_voxels"], "map_version_hash": s3_disk["map_version_hash"], "wall_s": s3_disk["wall_s"], "peak_vram_allocated_mb": s3_disk["peak_vram_allocated_mb"]},
            "S4": {"funnel": s4_disk["funnel"], "selected_candidate_ids": s4_disk["selected_candidate_ids"], "wall_s": s4_disk["wall_s"], "peak_vram_allocated_mb": s4_disk["peak_vram_allocated_mb"]},
            "S5": {
                "gpu_planning_scene_mode": s5_disk["gpu_planning_scene_mode"],
                "n_candidates_called": s5_disk["n_candidates_called"],
                "n_complete_5_segments": sum(1 for r in candidate_results if r["plan_complete_5_segments"]),
                "wall_s": s5_disk["wall_s"],
                "peak_vram_allocated_mb": s5_disk["peak_vram_allocated_mb"],
            },
            "S6_S8": {
                "n_verified_full_120hz": sum(1 for r in candidate_results if r["plan_complete_5_segments"]),
                "all_zero_dispatch": all(r["s8_dispatched_commands_count"] == 0 for r in candidate_results),
                "all_zero_format_errors": all(r.get("s8_zero_format_errors", True) for r in candidate_results),
                "s6_s8_wall_s": round(time.perf_counter() - t0, 3),
            },
        },
        "candidates": candidate_results,
        "first_micro_lift_conflict_attribution": first_ml_conflict_diag,
    }
    (run_dir / "e2_real_offline_backend_report.json").write_text(json.dumps(e2_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return e2_summary


# ---------------------------------------------------------------------------
# 4. E1 跨幕/篡改/伪造 F0->F1 负例套件（核验首错即停 + 下游调用数严格为 0）
# ---------------------------------------------------------------------------

def run_e1_provenance_negative_suite() -> dict[str, Any]:
    """在真实 exp18 R4 原始帧及临时隔离工作目录上，逐项测试 10 类同幕绑定负例，验证首个可发现阶段停止且后续调用计数=0。"""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="exp21e1_prov_") as td:
        base_td = Path(td)
        # 构造一份合法的 S1–S5 最小磁盘夹具（基于真实 O/F1 原始帧，绝不改动历史目录！）
        good_dir = base_td / "good_run"
        good_dir.mkdir(parents=True, exist_ok=True)
        proc_id = "proc_e1_neg_suite_01"
        s1_good = mod_21e1.load_and_verify_real_o_f1_frames_21e(
            source_frames_dir=mod_21e1.EXP18_R4_FRAMES_DIR,
            processing_run_id=proc_id,
        )
        assert s1_good["ok"], s1_good["errors"]

        # 创建合法磁盘 pred NPZs, B2 NPZ, candidates JSON, plan NPZ
        (good_dir / "s2").mkdir(parents=True, exist_ok=True)
        (good_dir / "s3").mkdir(parents=True, exist_ok=True)
        (good_dir / "s4").mkdir(parents=True, exist_ok=True)
        (good_dir / "s5").mkdir(parents=True, exist_ok=True)

        pred_files = {}
        rf_shas = {"O": "rf_sha_o_fixed", "F1": "rf_sha_f1_fixed"}
        for tag in ("O", "F1"):
            mask = np.zeros((16, 16), dtype=bool)
            mask[4:10, 4:10] = True
            t_sha = hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()
            p_path = good_dir / f"s2/{tag}_pred.npz"
            meta = {
                "source_file_sha256": s1_good["frames"][tag]["file_sha256"],
                "target_class": "mug",
                "target_found": True,
                "target_confidence": 0.9,
            }
            np.savez_compressed(p_path, target_mask=mask, obstacle_mask=~mask, meta_json=np.array(json.dumps(meta)))
            pred_files[tag] = {
                "pred_npz_rel": f"s2/{tag}_pred.npz",
                "pred_npz_sha256": mod_21e1.sha256_file_bytes(p_path),
                "target_mask_sha256": t_sha,
            }
        t_pts = np.array([[1.0, 0.0, 0.55], [1.02, 0.01, 0.57], [0.99, -0.01, 0.56]], dtype=np.float64)
        t_proxy = {"source": "pred", "shape": "cuboid", "size_xyz": [0.06, 0.06, 0.07], "world_pose_4x4": np.eye(4).tolist()}
        t_pts_sha = compute_target_points_sha256(t_pts)
        t_proxy_sha = compute_target_proxy_sha256(t_proxy)
        s2_chain_sha = mod_21e1.sha256_canonical_json({
            "s1_binding_sha256": s1_good["s1_binding_sha256"],
            "pred_shas": {tag: f"{pred_files[tag]['pred_npz_sha256']}:{pred_files[tag]['target_mask_sha256']}" for tag in ("O", "F1")},
            "robot_filter_mask_sha256s": rf_shas,
            "target_points_sha256": t_pts_sha,
            "target_proxy_sha256": t_proxy_sha,
        })
        s2_good = {
            "ok": True, "used_sim_gt_mask": False, "used_oracle": False,
            "source_capture_run_id": s1_good["source_capture_run_id"],
            "processing_run_id": proc_id, "target_class": "mug",
            "s1_binding_sha256": s1_good["s1_binding_sha256"],
            "s2_binding_sha256": s2_chain_sha,
            "per_frame_pred_files": pred_files,
            "robot_filter_mask_sha256s": rf_shas,
            "target_points_w": t_pts, "target_points_sha256": t_pts_sha,
            "target_proxy_dict": t_proxy, "target_proxy_sha256": t_proxy_sha,
        }

        from mobile_manipulator.perception.mappers.esdf_grid import save_esdf_grid_npz
        grid = UniformESDFGrid(
            name="e1_test_grid",
            esdf_m=np.full((6, 6, 6), 0.2, dtype=np.float32),
            observed_mask=np.ones((6, 6, 6), dtype=bool),
            voxel_size_m=0.05,
            center_pose_wxyz=(1.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0),
            frame_id="world",
            backend_name="test_only",
        )
        grid.metadata["view_sequence"] = ["O", "F1"]
        grid.metadata["source_frame_sha256s"] = [s1_good["frames"]["O"]["file_sha256"], s1_good["frames"]["F1"]["file_sha256"]]
        grid.metadata["robot_body_mask_applied"] = True
        map_p = save_esdf_grid_npz(grid, good_dir / "s3/b2.npz")
        map_sha = mod_21e1.sha256_file_bytes(map_p)
        mhash = str(grid.map_version_hash())
        s3_chain_sha = mod_21e1.sha256_canonical_json({
            "s2_binding_sha256": s2_chain_sha, "view_order": ["O", "F1"], "map_npz_sha256": map_sha, "map_version_hash": mhash,
        })
        s3_good = {
            "ok": True, "source_capture_run_id": s1_good["source_capture_run_id"],
            "processing_run_id": proc_id, "s1_binding_sha256": s1_good["s1_binding_sha256"],
            "s2_binding_sha256": s2_chain_sha, "s3_binding_sha256": s3_chain_sha,
            "view_order": ["O", "F1"], "map_npz_rel": "s3/b2.npz", "map_npz_sha256": map_sha, "map_version_hash": mhash,
        }

        cand_list = [{"candidate_id": "cand_001", "selected_flip_180": False, "grasp_width_m": 0.038, "pregrasp_opening_m": 0.062}]
        cfile_p = good_dir / "s4/cands.json"
        cfile_p.write_text(json.dumps({"inference_meta": {"input_target_points_sha256": t_pts_sha}, "frozen_candidates": cand_list}), encoding="utf-8")
        cfile_sha = mod_21e1.sha256_file_bytes(cfile_p)
        s4_chain_sha = mod_21e1.sha256_canonical_json({
            "s2_binding_sha256": s2_chain_sha, "candidates_json_sha256": cfile_sha, "candidate_fingerprints": cand_list,
        })
        s4_good = {
            "ok": True, "source_capture_run_id": s1_good["source_capture_run_id"],
            "processing_run_id": proc_id, "target_class": "mug",
            "s2_binding_sha256": s2_chain_sha, "input_target_points_sha256": t_pts_sha,
            "s4_binding_sha256": s4_chain_sha, "candidates_json_rel": "s4/cands.json", "candidates_json_sha256": cfile_sha,
        }

        plan_p = good_dir / "s5/plan.npz"
        inner_rec = {
            "candidate_id": "cand_001", "map_version_hash": mhash,
            "source_capture_run_id": s1_good["source_capture_run_id"], "processing_run_id": proc_id,
        }
        np.savez_compressed(
            plan_p,
            q_start_rad=np.asarray(s1_good["frames"]["F1"]["q_arm_rad"], dtype=np.float64),
            base_pose_w=np.asarray(s1_good["frames"]["F1"]["base_pose_w"], dtype=np.float64),
            plan_record_json=np.array(json.dumps(inner_rec)),
        )
        plan_sha = mod_21e1.sha256_file_bytes(plan_p)
        s5_chain_sha = mod_21e1.sha256_canonical_json({
            "s3_binding_sha256": s3_chain_sha, "s4_binding_sha256": s4_chain_sha,
            "candidate_id": "cand_001", "selected_flip_180": False, "plan_npz_sha256": plan_sha,
        })
        s5_good = {
            "ok": True,
            "candidates": [{
                "source_capture_run_id": s1_good["source_capture_run_id"], "processing_run_id": proc_id,
                "s3_binding_sha256": s3_chain_sha, "s4_binding_sha256": s4_chain_sha,
                "map_version_hash": mhash, "target_proxy_sha256": t_proxy_sha,
                "candidate_id": "cand_001", "selected_flip_180": False,
                "plan_npz_rel": "s5/plan.npz", "plan_npz_sha256": plan_sha, "s5_binding_sha256": s5_chain_sha,
            }],
        }

        def _run_neg(cid: str, *, rdir: Path = good_dir, s1_f=None, s2_f=None, s3_f=None, s4_f=None, s5_f=None, exp_ok: bool, exp_stop: str | None, exp_zero_stages: tuple[str, ...]) -> None:
            ent = RealOfflineSingleEpisodeEntry21E(
                run_dir=rdir, processing_run_id=proc_id,
                s1_fn=s1_f or (lambda: s1_good),
                s2_fn=s2_f or (lambda _s1: s2_good),
                s3_fn=s3_f or (lambda _s1, _s2: s3_good),
                s4_fn=s4_f or (lambda _s1, _s2: s4_good),
                s5_fn=s5_f or (lambda _s1, _s2, _s3, _s4: s5_good),
            )
            out = ent.run_provenance_gated_s1_to_s5()
            downstream_zero = all(out["stage_call_counts"][st] == 0 for st in exp_zero_stages)
            passed = bool(out["ok"] == exp_ok and out["stopped_at_stage"] == exp_stop and downstream_zero)
            results.append({
                "case_id": cid, "passed": passed, "ok": out["ok"],
                "stopped_at_stage": out["stopped_at_stage"],
                "stage_call_counts": out["stage_call_counts"],
                "first_error": out["errors"][0] if out["errors"] else None,
            })

        # 0) 合法基准全通过
        _run_neg("N00_valid_chain_all_bound", exp_ok=True, exp_stop=None, exp_zero_stages=())

        # 1) F0 改名为 F1_SV_front_mid.npz 冒充 F1 -> S1 拦截，S2–S5=0！
        fake_f0_dir = base_td / "fake_f0_as_f1"
        fake_f0_dir.mkdir()
        shutil.copy2(mod_21e1.EXP18_R4_FRAMES_DIR / "O_15g_left_oblique_top0.npz", fake_f0_dir / "O_15g_left_oblique_top0.npz")
        shutil.copy2(mod_21e1.EXP18_R4_FRAMES_DIR / "F0_SV_front_mid.npz", fake_f0_dir / "F1_SV_front_mid.npz")
        _run_neg(
            "N01_f0_masquerading_as_f1_renamed",
            s1_f=lambda: mod_21e1.load_and_verify_real_o_f1_frames_21e(source_frames_dir=fake_f0_dir, processing_run_id=proc_id),
            exp_ok=False, exp_stop="S1_capture_and_sync_verify", exp_zero_stages=("S2", "S3", "S4", "S5"),
        )

        # 2) 越权相对路径 ../ 逃逸源目录 -> S1 拦截，S2–S5=0
        _run_neg(
            "N02_path_escapes_declared_source_dir",
            s1_f=lambda: mod_21e1.load_and_verify_real_o_f1_frames_21e(source_frames_dir=mod_21e1.EXP18_R4_FRAMES_DIR, o_rel_path="../frames/O_15g_left_oblique_top0.npz", processing_run_id=proc_id),
            exp_ok=False, exp_stop="S1_capture_and_sync_verify", exp_zero_stages=("S2", "S3", "S4", "S5"),
        )

        # 3) S2 注入异幕 processing_run_id（Codex probe.py）-> S2 拦截，S3–S5=0
        _run_neg(
            "N03_s2_cross_episode_processing_run_id",
            s2_f=lambda _s1: {**s2_good, "processing_run_id": "another_episode"},
            exp_ok=False, exp_stop="S2_seg_filter_and_proxy", exp_zero_stages=("S3", "S4", "S5"),
        )

        # 4) S2 篡改目标点云内容后仅重算外层 s2_binding_sha256（未更新内部 target_points_sha256）-> S2 拦截，S3–S5=0
        tampered_pts = t_pts.copy()
        tampered_pts[0, 0] += 0.05
        _run_neg(
            "N04_s2_tamper_points_recompute_outer_only",
            s2_f=lambda _s1: {**s2_good, "target_points_w": tampered_pts},
            exp_ok=False, exp_stop="S2_seg_filter_and_proxy", exp_zero_stages=("S3", "S4", "S5"),
        )

        # 5) S2 同名文件替换（改写磁盘 O_pred.npz 掩膜内容但保留原名）-> S2 拦截，S3–S5=0
        rep_dir = base_td / "same_name_replace"
        shutil.copytree(good_dir, rep_dir)
        alt_mask = np.ones((16, 16), dtype=bool)
        np.savez_compressed(rep_dir / "s2/O_pred.npz", target_mask=alt_mask, obstacle_mask=~alt_mask, meta_json=np.array(json.dumps({"source_file_sha256": s1_good["frames"]["O"]["file_sha256"], "target_class": "mug"})))
        _run_neg(
            "N05_s2_same_name_file_replaced_on_disk",
            rdir=rep_dir,
            exp_ok=False, exp_stop="S2_seg_filter_and_proxy", exp_zero_stages=("S3", "S4", "S5"),
        )

        # 6) S3 调换融合顺序 F1->O -> S3 拦截，S4–S5=0
        _run_neg(
            "N06_s3_swapped_view_order_F1_to_O",
            s3_f=lambda _s1, _s2: {**s3_good, "view_order": ["F1", "O"]},
            exp_ok=False, exp_stop="S3_b2_map_O_to_F1", exp_zero_stages=("S4", "S5"),
        )

        # 7) S4 缺字段 / 异幕 source_capture_run_id -> S4 拦截，S5=0
        _run_neg(
            "N07_s4_cross_source_capture_run_id",
            s4_f=lambda _s1, _s2: {**s4_good, "source_capture_run_id": "exp18b_OTHER_CAPTURE"},
            exp_ok=False, exp_stop="S4_edgegrasp_candidates", exp_zero_stages=("S5",),
        )

        # 8) S5 错候选 + 错地图摘要（Codex probe.py）-> S5 拦截
        _run_neg(
            "N08_s5_wrong_candidate_and_wrong_map_hash",
            s5_f=lambda _s1, _s2, _s3, _s4: {"ok": True, "candidates": [{**s5_good["candidates"][0], "candidate_id": "different_candidate", "map_version_hash": "wrong_map"}]},
            exp_ok=False, exp_stop="S5_curobo_full_plan", exp_zero_stages=(),
        )

        # 9) S5 篡改磁盘 plan.npz 起点关节并仅重算外层 plan_npz_sha256 & s5_binding_sha256 -> S5 内部重算拦截！
        tamp_s5_dir = base_td / "tamp_s5_outer_recomp"
        shutil.copytree(good_dir, tamp_s5_dir)
        q_bad = np.asarray(s1_good["frames"]["F1"]["q_arm_rad"], dtype=np.float64) + 0.05
        np.savez_compressed(tamp_s5_dir / "s5/plan.npz", q_start_rad=q_bad, base_pose_w=np.asarray(s1_good["frames"]["F1"]["base_pose_w"]), plan_record_json=np.array(json.dumps(inner_rec)))
        new_psha = mod_21e1.sha256_file_bytes(tamp_s5_dir / "s5/plan.npz")
        new_s5_bind = mod_21e1.sha256_canonical_json({
            "s3_binding_sha256": s3_chain_sha, "s4_binding_sha256": s4_chain_sha,
            "candidate_id": "cand_001", "selected_flip_180": False, "plan_npz_sha256": new_psha,
        })
        _run_neg(
            "N09_s5_tamper_q_start_recompute_outer_digests_only",
            rdir=tamp_s5_dir,
            s5_f=lambda _s1, _s2, _s3, _s4: {"ok": True, "candidates": [{**s5_good["candidates"][0], "plan_npz_sha256": new_psha, "s5_binding_sha256": new_s5_bind}]},
            exp_ok=False, exp_stop="S5_curobo_full_plan", exp_zero_stages=(),
        )

        # 10) S5 声明加载冻结旧计划 -> S5 拦截
        _run_neg(
            "N10_s5_forbidden_frozen_plan_loading",
            s5_f=lambda _s1, _s2, _s3, _s4: {"ok": True, "candidates": [{**s5_good["candidates"][0], "loaded_from_frozen_archive": True}]},
            exp_ok=False, exp_stop="S5_curobo_full_plan", exp_zero_stages=(),
        )

    return {
        "schema": "exp21e1_provenance_negative_suite_v1",
        "n_cases": len(results),
        "n_cases_passed": sum(1 for r in results if r["passed"]),
        "all_cases_passed": bool(all(r["passed"] for r in results)),
        "cases": results,
    }


# ---------------------------------------------------------------------------
# 5. E3 可视化与未来同实例单幕运行协议
# ---------------------------------------------------------------------------

def build_future_single_episode_runtime_reuse_protocol() -> dict[str, Any]:
    """E3: 未来单幕复用同一 SimulationRuntime 实例、保持 F1 状态、记录等待期物理步、显存检查与最少剩余条件。"""
    return {
        "schema": "exp21e3_future_single_episode_protocol_v1",
        "default_physical_execution_allowed": False,
        "same_runtime_instance_reuse": {
            "pattern": "主进程常驻唯一 SimulationRuntime 实例（isaac_sim_python）；S1 同步采集 O->F1 后不关闭、不重置（reset_generation 恒定），通过子进程依次串行唤起 S2(env_vision_seg) -> S3(env_nvblox) -> S4(env_edgegrasp) -> S5(env_curobo) -> S6–S8(CPU 核验与门控)，每阶段退出即释放显存；若 S8 获书面授权放行，直接在同实例调用 S9(RuntimeAdaptedGraspExecutor21D1)。",
            "keep_f1_state_during_planning_wait": [
                "选项 A（默认推荐·暂停物理步）：S1 采完 F1 并校验后暂停调用 runtime.step()，记录 F1 时刻 sim_step / reset_generation / q_arm / base_pose / gripper_actual；恢复执行前再次校验 robot_state() 与 F1 快照零漂移（|dq|<=1e-3 rad, |dxy|<=1 mm, reset_generation 不变）。",
                "选项 B（若保持物理步推进）：等待期每拍持续下发冻结 F1 目标臂位与 120 Hz 公开驻车速度，独立计数 wait_period_physics_steps 并写入连续 JSONL 日志；若等待期发生漂移 >20 mm / 3°、ContactSafety 非 NORMAL 或 reset 跳变，立即取消并中止，绝不沿用过期 F1 计划。",
            ],
            "vram_headroom_check_before_each_worker": {
                "rtx_2060_6gb_host_note": "本机 RTX 2060 仅 6,144 MiB 显存：Isaac Sim 常驻约占 2.8–3.5 GB，剩余约 2.1–2.8 GB；在 6 GB 笔记本上同驻 Isaac + 顺序 GPU 子进程须在每次唤起子进程前以 nvidia-smi 查询 free VRAM >= worker_required_mb + 600 MB 安全余量，不足则拒启或迁至 8 GB (3070 Ti) / 24 GB (3090) 服务器执行。",
                "per_worker_budget_mb": {"env_vision_seg": 1200, "env_nvblox": 950, "env_edgegrasp": 1500, "env_curobo": 2200},
            },
        },
        "minimal_remaining_conditions_for_controlled_single_episode": [
            "C1（书面范围声明）：仅在 Codex 书面授权下针对已知 37 静障、无活动邻物、固定站位单目标 C06 场景启用受控机械验证，且严禁将结果标称为全传感自主通过；",
            "C2（微抬冲突处置决策）：明确本轮真实 O->F1 完整路径是否仍触发微抬联合盒与 B2 地图直接重叠——若存在直接重叠，必须先确定传感/分割/建图根治方案或书面界定受控例外，严禁静默删格或把未知算自由；",
            "C3（微抬前实际受阻开度门控接入）：在 S9 闭合确认后、发 4_micro_lift 前强制执行 check_actual_closing_opening_vs_nominal_before_micro_lift（实测开度偏离名义 > ±3 mm 时立即中止或现场重核持物三段）；",
            "C4（单卡显存宿主确认）：6 GB RTX 2060 上若同时常驻 Isaac Sim 与 cuRobo 存在 OOM 风险，须先核验实测空闲显存或切至实验室 8 GB / 24 GB 服务器；",
            "C5（独立事后评测接入）：S10 必须按 evaluate_episode_posthoc_21e 逐拍校验 >=240 连续 120 Hz 保持记录，分报机械保持成立与目标身份关联，绝不缺证报按类成功。",
        ],
    }


def render_exp21e_pipeline_diagram(*, e2_rep: Mapping[str, Any], out_dir: Path) -> str:
    """绘制 E3：从真实 O->F1 RGB-D 到 S8 门控的端到端流水线图，标注每级实际输入、耗时、显存、候选数、首阻塞与未测项。"""
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    s_sum = e2_rep["stage_summaries"]
    wlogs = e2_rep.get("worker_execution_logs") or {}
    cands = e2_rep["candidates"]
    n_c4 = len(s_sum["S4"]["selected_candidate_ids"])
    n_c5 = s_sum["S5"]["n_complete_5_segments"]

    # 汇总首个阻塞原因
    first_blocker = "S8 门控零下发"
    short_s8_blocker = "零下发阻断"
    for c in cands:
        if c["plan_complete_5_segments"] and c["verdict_status"] != STATUS_LIMITED_OFFLINE_PASS:
            cid_short = c["candidate_id"].replace("edgegrasp_std_", "")
            first_blocker = f"{c['candidate_id']}: {c['verdict_status']} (微抬联合盒 {c['micro_lift_union_sat_overlap']})"
            short_s8_blocker = f"{cid_short}: {c['verdict_status']}"
            break
    if n_c5 == 0:
        first_blocker = "S5 全部候选未能生成完整 5 段轨迹"
        short_s8_blocker = "S5 无完整 5 段"

    stages_vis = [
        ("S1 同步帧回读\n(CPU)", f"真实 O+F1 NPZ\n漂移 {s_sum['S1']['o_to_f1_base_drift_xy_mm']:.2f}mm", 0.1, 0, "#2E86C1", "已实测"),
        ("S2 分割+过滤\n(env_vision_seg)", f"YOLOE broad mug\n点云 {s_sum['S2']['n_target_points_w']} 点", float(wlogs.get("S2_seg", {}).get("wall_s", 0.0)) + float(s_sum["S2"]["prepare_wall_s"]), float(wlogs.get("S2_seg", {}).get("peak_vram_allocated_mb", 0.0)), "#2E86C1", "已实测"),
        ("S3 B2 建图\n(env_nvblox)", f"顺序 O→F1\n有效格 {s_sum['S3']['observed_voxels']}", float(s_sum["S3"]["wall_s"]), float(s_sum["S3"]["peak_vram_allocated_mb"]), "#2E86C1", "已实测"),
        ("S4 抓姿候选\n(env_edgegrasp)", f"原始 {s_sum['S4']['funnel']['n_raw_proposals']}\n前筛保留 {n_c4}/4", float(s_sum["S4"]["wall_s"]), float(s_sum["S4"]["peak_vram_allocated_mb"]), "#2E86C1", "已实测"),
        ("S5 完整规划\n(env_curobo)", f"仅盒体(无ESDF)\n完整5段 {n_c5}/{n_c4}", float(s_sum["S5"]["wall_s"]), float(s_sum["S5"]["peak_vram_allocated_mb"]), "#2E86C1" if n_c5 > 0 else "#E67E22", "已实测"),
        ("S6-S7 简化+核验\n(CPU 120Hz)", f"固定DP+20D+球体积\n已全量核验 {n_c5} 条", float(s_sum["S6_S8"]["s6_s8_wall_s"]), 0.0, "#D35400", "已实测"),
        ("S8 门控停止\n(CPU)", f"零格式错·零下发\n{short_s8_blocker}", 0.05, 0.0, "#C0392B", "停止点"),
        ("S9-S10 物理执行\n(Isaac 未启动)", "本轮离线禁止物理\n真实物理步 = 0", 0.0, 0.0, "#95A5A6", "未测项"),
    ]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(16.0, 7.6), dpi=170, gridspec_kw={"height_ratios": [1.15, 1.0]})

    # 上图：RGB-D -> S8 流水线框图
    ax_top.set_xlim(-0.2, len(stages_vis) - 0.1)
    ax_top.set_ylim(0, 10)
    ax_top.axis("off")
    ax_top.set_title(
        f"exp21E 真实 O→F1 原始 RGB-D 到 S8 门控完整离线后端链路（源采集 {e2_rep['source_capture_run_id']} · 止于 S8 零下发）",
        fontsize=11.0, fontweight="bold", pad=8,
    )
    for i, (title, detail, wall_s, vram_mb, col, badge) in enumerate(stages_vis):
        rect = plt.Rectangle((i + 0.04, 2.2), 0.86, 6.2, facecolor=col, edgecolor="#2C3E50", lw=1.2, alpha=0.88)
        ax_top.add_patch(rect)
        ax_top.text(i + 0.47, 7.65, badge, ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        ax_top.text(i + 0.47, 6.25, title, ha="center", va="center", fontsize=8.3, color="white", fontweight="bold")
        ax_top.text(i + 0.47, 4.15, detail, ha="center", va="center", fontsize=7.5, color="white")
        meta_s = f"{wall_s:.1f}s" + (f" | {vram_mb:.0f}MB" if vram_mb > 0 else " | CPU")
        ax_top.text(i + 0.47, 2.65, meta_s, ha="center", va="center", fontsize=7.3, color="#FDFEFE")
        if i < len(stages_vis) - 1:
            ax_top.annotate("", xy=(i + 1.03, 5.3), xytext=(i + 0.91, 5.3), arrowprops=dict(arrowstyle="->", lw=1.6, color="#34495E"))
    ax_top.text(
        0.05, 0.9,
        f"首个阻塞：{first_blocker}    |    全部候选 S8 下发命令数 = 0    |    eligible_for_physical_submission = False",
        fontsize=9.0, fontweight="bold", color="#922B21",
    )

    # 下图：各阶段实际耗时与 GPU 峰值显存柱状对比
    labels = [s[0].split("\n")[0] for s in stages_vis[:-1]]
    walls = [s[2] for s in stages_vis[:-1]]
    vrams = [s[3] for s in stages_vis[:-1]]
    x = np.arange(len(labels))
    ax_v = ax_bot.twinx()
    b1 = ax_bot.bar(x - 0.18, walls, width=0.35, color="#2980B9", alpha=0.88, label="实际阶段墙钟耗时 (s)")
    b2 = ax_v.bar(x + 0.18, vrams, width=0.35, color="#8E44AD", alpha=0.80, label="PyTorch 峰值显存 (MB)")
    for b, v in zip(b1, walls):
        if v > 0:
            ax_bot.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.8)
    for b, v in zip(b2, vrams):
        if v > 0:
            ax_v.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}MB", ha="center", va="bottom", fontsize=7.8, color="#6C3483")
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels, fontsize=8.8)
    ax_bot.set_ylabel("墙钟耗时 (s)", fontsize=9.0, color="#2980B9")
    ax_v.set_ylabel("PyTorch 峰值分配显存 (MB)", fontsize=9.0, color="#8E44AD")
    ax_bot.set_ylim(0, max(walls) * 1.25 + 5.0)
    ax_v.set_ylim(0, max(vrams + [500.0]) * 1.25)
    ax_bot.grid(axis="y", alpha=0.25, ls=":")
    ax_bot.set_title("各真实隔离环境阶段墙钟耗时与 GPU 峰值显存统计（RTX 2060 6 GB 串行退出释放）", fontsize=9.8, fontweight="bold")
    h1, l1 = ax_bot.get_legend_handles_labels()
    h2, l2 = ax_v.get_legend_handles_labels()
    ax_bot.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3)

    fig.tight_layout()
    p = viz_dir / "exp21e_rgbd_to_gate_pipeline.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return str(p.relative_to(out_dir))


def write_exp21e_manifests(out_dir: Path) -> None:
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    in_paths = [
        "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/18b/frames/O_15g_left_oblique_top0.npz",
        "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/18b/frames/F1_SV_front_mid.npz",
        "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/manifest.sha256",
        "mobile_manipulator/sim/runtime.py",
        "mobile_manipulator/sim/commands.py",
        "mobile_manipulator/perception/sync_capture.py",
        "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        "launch/experiments/exp21_offline_exec_prep/exp21e1_fixes_and_opening_audit.py",
        "launch/experiments/exp21_offline_exec_prep/worker_21e_gpu_stages.py",
        "launch/experiments/exp21_offline_exec_prep/exp21e2_real_backend_pipeline.py",
    ]
    im = {
        "schema": "exp21e_input_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "git_head": git_head,
        "python_version": sys.version.split()[0],
        "source_files": [
            {"path": p, "sha256": mod_21e1.sha256_file_bytes(ROOT / p)}
            for p in in_paths
            if (ROOT / p).is_file()
        ],
    }
    (out_dir / "input_manifest.json").write_text(json.dumps(im, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json"))
    entries = [{"path": p.relative_to(out_dir).as_posix(), "sha256": mod_21e1.sha256_file_bytes(p), "size_bytes": int(p.stat().st_size)} for p in files]
    om = {
        "schema": "exp21e_output_manifest_v1",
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
    sha_lines.append(f"{mod_21e1.sha256_file_bytes(om_p)}  output_manifest.json")
    (out_dir / "manifest.sha256").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="exp21E 真实后端联通与同幕核验统一入口")
    ap.add_argument("--stage", choices=("cpu_e1_and_s1", "cpu_s2_prepare", "cpu_e2_finalize"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--processing-run-id", type=str, default="exp21e_real_of1_20261224")
    ap.add_argument("--worker-logs-json", type=Path, default=None)
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir).resolve()

    if args.stage == "cpu_e1_and_s1":
        if (out_dir / "manifest.sha256").is_file():
            raise FileExistsError(f"Refusing to overwrite finalized archive: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        ctx_20a = mod_20a.load_and_verify_exp20a_context()
        e1_prov = run_e1_provenance_negative_suite()
        e1_posthoc = mod_21e1.run_21e1_posthoc_counterexample_suite()
        e1_opening = mod_21e1.audit_opening_gap_and_2mm_sweep_21e(ctx_20a=ctx_20a)
        e1_rep = {
            "schema": "exp21e1_complete_report_v1",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "provenance_negative_suite": e1_prov,
            "posthoc_continuous_hold_suite": e1_posthoc,
            "opening_gap_and_2mm_sweep": e1_opening,
            "all_e1_passed": bool(
                e1_prov["all_cases_passed"]
                and e1_posthoc["all_cases_passed"]
                and e1_opening["all_policy_checks_passed"]
            ),
        }
        (out_dir / "e1_fixes_and_opening_report.json").write_text(json.dumps(e1_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        s1_disk = run_cpu_s1_verify_frames(run_dir=out_dir, processing_run_id=str(args.processing_run_id))
        print(
            f"[21E-CPU-E1+S1] prov={e1_prov['n_cases_passed']}/{e1_prov['n_cases']} "
            f"| posthoc={e1_posthoc['n_cases_passed']}/{e1_posthoc['n_cases']} "
            f"| opening_policy={e1_opening['all_policy_checks_passed']} "
            f"| S1_src_cap={s1_disk['source_capture_run_id']}",
            flush=True,
        )
        if not e1_rep["all_e1_passed"]:
            return 1
        return 0

    if args.stage == "cpu_s2_prepare":
        s2_doc = run_cpu_s2_prepare_bound_perception(run_dir=out_dir)
        print(
            f"[21E-CPU-S2-Prepare] t_pts={s2_doc['n_target_points_w']} | o_pts={s2_doc['n_obstacle_points_w']} "
            f"| mv_same={s2_doc['multiview_identity_check']['identity_confirmed']}",
            flush=True,
        )
        return 0

    if args.stage == "cpu_e2_finalize":
        if (out_dir / "manifest.sha256").is_file():
            raise FileExistsError(f"Refusing to overwrite finalized archive: {out_dir}")
        wlogs = json.loads(args.worker_logs_json.read_text(encoding="utf-8")) if (args.worker_logs_json and args.worker_logs_json.is_file()) else {}
        e2_rep = run_e2_cpu_s6_to_s8_verify_and_gate(run_dir=out_dir, worker_exec_logs=wlogs)
        viz_rel = render_exp21e_pipeline_diagram(e2_rep=e2_rep, out_dir=out_dir)
        reuse_proto = build_future_single_episode_runtime_reuse_protocol()
        (out_dir / "e3_future_single_episode_protocol.json").write_text(json.dumps(reuse_proto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        e1_rep = json.loads((out_dir / "e1_fixes_and_opening_report.json").read_text(encoding="utf-8"))
        master = {
            "schema": "exp21e_complete_report_v1",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "real_physics_steps_advanced": 0,
            "e1_summary": {
                "all_e1_passed": e1_rep["all_e1_passed"],
                "provenance_cases": f"{e1_rep['provenance_negative_suite']['n_cases_passed']}/{e1_rep['provenance_negative_suite']['n_cases']}",
                "posthoc_cases": f"{e1_rep['posthoc_continuous_hold_suite']['n_cases_passed']}/{e1_rep['posthoc_continuous_hold_suite']['n_cases']}",
                "opening_policy_passed": e1_rep["opening_gap_and_2mm_sweep"]["all_policy_checks_passed"],
            },
            "e2_summary": {
                "source_capture_run_id": e2_rep["source_capture_run_id"],
                "processing_run_id": e2_rep["processing_run_id"],
                "n_candidates_selected": len(e2_rep["stage_summaries"]["S4"]["selected_candidate_ids"]),
                "n_complete_5_segments": e2_rep["stage_summaries"]["S5"]["n_complete_5_segments"],
                "all_zero_dispatch": e2_rep["stage_summaries"]["S6_S8"]["all_zero_dispatch"],
                "all_zero_format_errors": e2_rep["stage_summaries"]["S6_S8"]["all_zero_format_errors"],
                "has_first_micro_lift_conflict_attribution": e2_rep["first_micro_lift_conflict_attribution"] is not None,
            },
            "visualization_rel": viz_rel,
        }
        (out_dir / "21e_complete_report.json").write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_exp21e_manifests(out_dir)
        print(f"[21E-FINAL] Frozen archive sealed at {out_dir / 'manifest.sha256'}", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
