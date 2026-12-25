#!/usr/bin/env python3
"""exp20A: 冻结感知输入绑定、货架退出参数勘误、GraspPose6D 复建与旧预抓轨迹对账（纯 CPU）。

严格约束：
1. 只读 exp18 第四轮冻结归档（20261224_154500_exp18_r4_complete）中的 O、F1 原始帧、
   18C 两组预测产物、B2 局部图、前 4 冻结候选与旧预抓轨迹；F0 显式不参与；
2. 严禁读取仿真目标真值、事后物体状态（posthoc_only_sim_gt_state.json）或动态物体列表；
3. 严禁修改历史归档文件；所有勘误仅在 exp20 新目录内显式构造、追溯旧值并验证依据；
4. 任何货架几何不一致、非法 retract_mode（绝不静默退回 vertical）、错图或非法翻转一律拒绝；
5. 全程 eligible_for_physical_submission = False，physical_executed = None，physical_success = None。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    MAX_SAFE_GRASP_WIDTH_M,
    PARALLEL_FINGER_MAX_GAP_M,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec
from mobile_manipulator.contracts.online_geometry import (
    EstimatedObjectSpec,
    SingleViewGeometryEstimate,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    compute_target_points_sha256,
    compute_target_proxy_sha256,
    load_replay_frame_readonly,
)
from mobile_manipulator.grasping.interface import (
    GraspObservationInput,
    GripperFrameAdapter,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
from mobile_manipulator.perception.geometry_fit import cluster_observed_obstacles
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.formal_scenes import build_constrained_shelf_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


EXP18_R4_FROZEN_DIR = (
    ROOT / "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete"
)

ALLOWED_SHELF_RETRACT_MODE = "shelf_extract"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array_canonical(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def verify_sha256_manifest(manifest_path: Path) -> dict[str, Any]:
    base_dir = manifest_path.parent
    checked = 0
    mismatches: list[str] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        rel = rel.lstrip("*").strip()
        target = base_dir / rel
        if not target.is_file():
            mismatches.append(f"MISSING:{rel}")
            continue
        if sha256_file(target) != expected:
            mismatches.append(f"HASH_MISMATCH:{rel}")
        checked += 1
    if mismatches:
        raise RuntimeError(f"Frozen manifest verification failed ({manifest_path}): {mismatches[:5]}")
    rel_str = str(manifest_path.relative_to(ROOT)) if manifest_path.is_relative_to(ROOT) else str(manifest_path)
    return {"manifest": rel_str, "checked_files": checked, "ok": True}


def validate_and_resolve_shelf_parameters(
    *,
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    requested_shelf_front_edge_x: float,
    requested_floor_z_m: float,
    requested_shelf_clearance_m: float,
    requested_retract_mode: str,
    tol_m: float = 1e-4,
) -> dict[str, Any]:
    """严格核验货架前沿、底板高度、净空与退出模式；不一致或非法模式一律报错，绝不静默退回 vertical。"""
    if str(requested_retract_mode).strip() != ALLOWED_SHELF_RETRACT_MODE:
        raise ValueError(
            f"Unsupported or unsafe retract_mode={requested_retract_mode!r} for constrained shelf "
            f"(must be explicitly {ALLOWED_SHELF_RETRACT_MODE!r}; refusing silent fallback to 'vertical')."
        )

    shelf_cfg = build_constrained_shelf_scene_cfg()
    cfg_front_x = float(shelf_cfg.shelf_front_edge_x)
    cfg_floor_z = float(shelf_cfg.shelf_floor_height)
    cfg_clear_m = float(shelf_cfg.shelf_clearance_m)
    cfg_ceil_bot_z = float(shelf_cfg.ceiling_bottom_z)

    by_path = {str(s["path"]): s for s in static_fixture_shapes if "path" in s}
    req_paths = (
        "/World/Scene/Shelf/Floor/geometry/mesh",
        "/World/Scene/Shelf/Ceiling/geometry/mesh",
        "/World/Scene/Shelf/Post_FL/geometry/mesh",
        "/World/Scene/Shelf/Post_FR/geometry/mesh",
    )
    missing = [p for p in req_paths if p not in by_path]
    if missing:
        raise ValueError(f"Missing required shelf static fixture shapes: {missing}")

    def _aabb_world(shape: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        c, R, h = world_box(shape, {})
        ext = np.abs(R) @ h
        return c - ext, c + ext

    fl_lo, fl_hi = _aabb_world(by_path["/World/Scene/Shelf/Floor/geometry/mesh"])
    ce_lo, ce_hi = _aabb_world(by_path["/World/Scene/Shelf/Ceiling/geometry/mesh"])
    pfl_lo, _ = _aabb_world(by_path["/World/Scene/Shelf/Post_FL/geometry/mesh"])
    pfr_lo, _ = _aabb_world(by_path["/World/Scene/Shelf/Post_FR/geometry/mesh"])

    geom_front_x_floor = float(fl_lo[0])
    geom_front_x_ceil = float(ce_lo[0])
    geom_front_x_posts = min(float(pfl_lo[0]), float(pfr_lo[0]))
    geom_floor_top_z = float(fl_hi[2])
    geom_ceil_bot_z = float(ce_lo[2])
    geom_clearance_m = geom_ceil_bot_z - geom_floor_top_z

    checks = [
        ("cfg_vs_floor_front_x", abs(cfg_front_x - geom_front_x_floor)),
        ("cfg_vs_ceil_front_x", abs(cfg_front_x - geom_front_x_ceil)),
        ("cfg_vs_posts_front_x", abs(cfg_front_x - geom_front_x_posts)),
        ("cfg_vs_floor_top_z", abs(cfg_floor_z - geom_floor_top_z)),
        ("cfg_vs_ceil_bottom_z", abs(cfg_ceil_bot_z - geom_ceil_bot_z)),
        ("cfg_vs_geom_clearance_m", abs(cfg_clear_m - geom_clearance_m)),
        ("requested_vs_verified_front_x", abs(float(requested_shelf_front_edge_x) - cfg_front_x)),
        ("requested_vs_verified_floor_z", abs(float(requested_floor_z_m) - cfg_floor_z)),
        ("requested_vs_verified_clearance_m", abs(float(requested_shelf_clearance_m) - cfg_clear_m)),
    ]
    bad = [(name, val) for name, val in checks if val > float(tol_m)]
    if bad:
        raise ValueError(f"Shelf geometry parameter mismatch against exp04_rack35_mixed / 37 static boxes: {bad}")

    return {
        "verified": True,
        "scene_config_source": "mobile_manipulator.scene.formal_scenes.build_constrained_shelf_scene_cfg (exp04_rack35_mixed)",
        "shelf_front_edge_x_m": round(cfg_front_x, 6),
        "floor_z_m": round(cfg_floor_z, 6),
        "ceiling_bottom_z_m": round(cfg_ceil_bot_z, 6),
        "shelf_clearance_m": round(cfg_clear_m, 6),
        "retract_mode": ALLOWED_SHELF_RETRACT_MODE,
        "static_box_verification": {
            "floor_x_range_m": [round(float(fl_lo[0]), 6), round(float(fl_hi[0]), 6)],
            "floor_z_range_m": [round(float(fl_lo[2]), 6), round(float(fl_hi[2]), 6)],
            "ceiling_x_range_m": [round(float(ce_lo[0]), 6), round(float(ce_hi[0]), 6)],
            "ceiling_z_range_m": [round(float(ce_lo[2]), 6), round(float(ce_hi[2]), 6)],
            "post_front_x_min_m": round(geom_front_x_posts, 6),
            "n_static_fixture_shapes": int(len(static_fixture_shapes)),
        },
    }


def _reconstruct_est_geometry(est_dict: Mapping[str, Any]) -> SingleViewGeometryEstimate:
    return SingleViewGeometryEstimate(
        valid=bool(est_dict["valid"]),
        est_shape=str(est_dict["est_shape"]),
        est_center_w=np.asarray(est_dict["est_center_w"], dtype=np.float64),
        est_size_xyz=tuple(float(v) for v in est_dict["est_size_xyz"]),
        est_yaw_rad=float(est_dict.get("est_yaw_rad", 0.0)),
        width_uncertainty_m=float(est_dict.get("width_uncertainty_m", 0.008)),
        valid_points=int(est_dict.get("valid_points", 0)),
        fit_residual_mm=float(est_dict.get("fit_residual_mm", 0.0)),
    )


def _reconstruct_target_spec_and_pose(proxy_dict: Mapping[str, Any]) -> tuple[EstimatedObjectSpec, np.ndarray]:
    shape = str(proxy_dict["shape"])
    size_xyz = tuple(float(v) for v in proxy_dict["size_xyz"])
    T = np.asarray(proxy_dict["world_pose_4x4"], dtype=np.float64).reshape(4, 4)
    spec = EstimatedObjectSpec(name="pred_target_proxy", shape=shape, size=size_xyz)
    return spec, T


def reconstruct_and_verify_grasp_pose(
    *,
    cand_dict: Mapping[str, Any],
    obs_corrected: GraspObservationInput,
    obs_old_erroneous: GraspObservationInput,
    target_proxy_dict: Mapping[str, Any],
    actual_start_opening_m: float,
    adapter: GripperFrameAdapter,
    l1_planner: GraspPlanner6D,
) -> tuple[GraspPose6D, dict[str, Any]]:
    """从冻结候选记录复建 GraspPose6D，按仓库 GripperFrameAdapter 精确核对 EEF/R/TCP/开度/翻转与勘误差异。"""
    cid = str(cand_dict["candidate_id"])
    gc_w = np.asarray(cand_dict["grasp_center_w"], dtype=np.float64).reshape(3)
    app_w = np.asarray(cand_dict["approach_dir_w"], dtype=np.float64).reshape(3)
    cls_w = np.asarray(cand_dict["closing_axis_w"], dtype=np.float64).reshape(3)
    app_w = app_w / max(float(np.linalg.norm(app_w)), 1e-12)
    cls_w = cls_w - float(np.dot(cls_w, app_w)) * app_w
    cls_w = cls_w / max(float(np.linalg.norm(cls_w)), 1e-12)

    width_m = float(cand_dict["grasp_width_m"])
    pre_open_m = float(cand_dict["pregrasp_opening_m"])
    backoff_m = float(cand_dict["pregrasp_backoff_m"])
    tcp_z_m = float(cand_dict["tcp_offset_z_m"])

    allowed_flips = tuple(bool(v) for v in cand_dict["allowed_flips"])
    selected_flip = bool(cand_dict["selected_flip_180"])
    if selected_flip not in allowed_flips:
        raise ValueError(
            f"Candidate {cid}: selected_flip_180={selected_flip} is NOT in allowed_flips={allowed_flips}!"
        )

    # 严格按 GripperFrameAdapter._compute_tail_extract_clear_x 计算勘误前(0.80)与勘误后(0.90)出架目标 X
    extract_clear_x_old = adapter._compute_tail_extract_clear_x(gc_w, obs_old_erroneous)
    extract_clear_x_new = adapter._compute_tail_extract_clear_x(gc_w, obs_corrected)
    extract_delta_mm = round((extract_clear_x_new - extract_clear_x_old) * 1000.0, 4)

    # 计算该组预测物体后缘（est_geometry + 点云 p99）与相对抓心的尾长
    ec_x = float(obs_corrected.est_geometry.est_center_w[0])
    dx, dy, _ = obs_corrected.est_geometry.est_size_xyz
    yaw = float(obs_corrected.est_geometry.est_yaw_rad)
    hx = 0.5 * (abs(math.cos(yaw)) * float(dx) + abs(math.sin(yaw)) * float(dy))
    est_back_x_geom = ec_x + hx
    pc_p99_x = float(np.percentile(obs_corrected.target_points_w[:, 0], 99))
    est_back_x_used = max(float(gc_w[0]) + 0.030, est_back_x_geom, pc_p99_x)
    rear_tail_x = max(0.0, est_back_x_used - float(gc_w[0]))

    # 后续阶段参数严格沿用 GripperFrameAdapter.adapt() (interface.py L442-458) 默认值并显式标注来源
    subsequent_stage_params_source = "mobile_manipulator.grasping.interface.GripperFrameAdapter.adapt_defaults"
    grasp = GraspPose6D(
        grasp_center_w=(float(gc_w[0]), float(gc_w[1]), float(gc_w[2])),
        approach_dir_w=(float(app_w[0]), float(app_w[1]), float(app_w[2])),
        closing_axis_w=(float(cls_w[0]), float(cls_w[1]), float(cls_w[2])),
        grasp_width_m=width_m,
        label=f"{cand_dict.get('source_method', 'edgegrasp_std')}:{cid}",
        pregrasp_opening_m=pre_open_m,
        pregrasp_backoff_m=backoff_m,
        lift_height_m=0.13,
        tcp_offset_z_m=tcp_z_m,
        retract_mode=obs_corrected.retract_mode,  # 'shelf_extract'
        micro_lift_m=0.04,
        shelf_front_edge_x=float(obs_corrected.shelf_front_edge_x),  # 0.90 m
        extract_clear_x_m=float(extract_clear_x_new),
        extract_step_m=0.03,
        post_extract_lift_m=0.12,
        shelf_extract_min_clearance_m=0.0,
    )

    # 反算 EEF、旋转矩阵、TCP、预抓位，与冻结记录逐项对账
    rec_eef_grasp = grasp.eef_position_w()
    rec_eef_pre = rec_eef_grasp - app_w * backoff_m
    rec_R = grasp.rotation_matrix(flip_180=selected_flip)
    rec_tcp = rec_eef_grasp + rec_R[:, 2] * tcp_z_m

    frz_eef_grasp = np.asarray(cand_dict["eef_grasp_pos_w"], dtype=np.float64)
    frz_eef_pre = np.asarray(cand_dict["eef_pregrasp_pos_w"], dtype=np.float64)
    frz_R = np.asarray(cand_dict["eef_R_w"], dtype=np.float64)

    err_eef_grasp_mm = float(np.linalg.norm(rec_eef_grasp - frz_eef_grasp) * 1000.0)
    err_eef_pre_mm = float(np.linalg.norm(rec_eef_pre - frz_eef_pre) * 1000.0)
    err_tcp_mm = float(np.linalg.norm(rec_tcp - gc_w) * 1000.0)
    err_R_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(rec_R @ frz_R.T))))
    resolved_pre_open_m = float(grasp.resolved_pregrasp_opening_m())
    err_open_mm = float(abs(resolved_pre_open_m - pre_open_m) * 1000.0)

    if err_eef_grasp_mm > 0.05 or err_eef_pre_mm > 0.05 or err_tcp_mm > 0.05 or err_R_deg > 0.05:
        raise RuntimeError(
            f"Candidate {cid} GraspPose6D reconstruction mismatch: "
            f"eef_g={err_eef_grasp_mm:.4f}mm eef_p={err_eef_pre_mm:.4f}mm tcp={err_tcp_mm:.4f}mm R={err_R_deg:.4f}deg"
        )

    l1_ok, l1_reason = l1_planner.check_geometry_applicable(grasp)
    # 检查货架退出参数勘误是否影响之前候选在线碰撞审计与合法翻转
    col_old = check_adapted_grasp_online_collisions(grasp, obs_old_erroneous, allowed_flips=(False, True))
    col_new = check_adapted_grasp_online_collisions(grasp, obs_corrected, allowed_flips=(False, True))
    flips_unchanged = (
        tuple(col_old["allowed_flips"]) == tuple(col_new["allowed_flips"]) == allowed_flips
    )
    if not flips_unchanged:
        raise RuntimeError(f"Candidate {cid} allowed_flips changed after errata: {col_old} vs {col_new}")

    proxy_diam_mm = round(
        float(2.0 * target_proxy_dict["radius_m"]) * 1000.0
        if "radius_m" in target_proxy_dict
        else float(max(target_proxy_dict["size_xyz"][:2])) * 1000.0,
        3,
    )

    audit = {
        "candidate_id": cid,
        "prefilter_rank": int(cand_dict.get("prefilter_rank", 0)),
        "generator_orig_rank": int(cand_dict.get("generator_orig_rank", 0)),
        "raw_quality_score": float(cand_dict.get("raw_quality_score", 0.0)),
        "rm4d_score": float(cand_dict.get("rm4d_score", 0.0)),
        "allowed_flips": list(allowed_flips),
        "selected_flip_180": selected_flip,
        "selected_flip_in_allowed_flips": True,
        "l1_geometry_applicable": bool(l1_ok),
        "l1_reason": str(l1_reason),
        "reconciliation_errors": {
            "eef_grasp_pos_err_mm": round(err_eef_grasp_mm, 5),
            "eef_pregrasp_pos_err_mm": round(err_eef_pre_mm, 5),
            "tcp_center_err_mm": round(err_tcp_mm, 5),
            "eef_rot_err_deg": round(err_R_deg, 5),
            "resolved_vs_frozen_pregrasp_opening_err_mm": round(err_open_mm, 5),
            "reconciliation_passed": True,
        },
        "width_and_envelope_distinction_mm": {
            "candidate_local_grasp_width_mm": round(width_m * 1000.0, 3),
            "candidate_pregrasp_opening_mm": round(pre_open_m * 1000.0, 3),
            "resolved_pregrasp_opening_mm": round(resolved_pre_open_m * 1000.0, 3),
            "actual_f1_start_opening_mm": round(actual_start_opening_m * 1000.0, 3),
            "gripper_max_mechanical_opening_mm": round(PARALLEL_FINGER_MAX_GAP_M * 1000.0, 3),
            "gripper_max_safe_planning_width_mm": round(MAX_SAFE_GRASP_WIDTH_M * 1000.0, 3),
            "whole_mug_predicted_proxy_diameter_mm": proxy_diam_mm,
            "note": (
                "候选局部夹宽 (~33-42 mm) 为 EdgeGrasp 沿杯壁/杯口局部厚度，显著小于整杯预测代理直径 (~80.8 mm)；"
                "因此闭合持物阶段整杯代理包络仅用于外部货架/环境扫掠核验，绝不可在接近/闭合阶段当作夹指内腔障碍。"
            ),
        },
        "shelf_extract_param_errata": {
            "old_shelf_front_edge_x_m": float(obs_old_erroneous.shelf_front_edge_x),
            "corrected_shelf_front_edge_x_m": float(obs_corrected.shelf_front_edge_x),
            "old_retract_mode": str(obs_old_erroneous.retract_mode),
            "corrected_retract_mode": str(obs_corrected.retract_mode),
            "est_object_back_x_geom_m": round(est_back_x_geom, 5),
            "target_pc_p99_x_m": round(pc_p99_x, 5),
            "est_back_x_used_m": round(est_back_x_used, 5),
            "rear_tail_from_grasp_center_mm": round(rear_tail_x * 1000.0, 3),
            "extract_safety_margin_mm": round(adapter.extract_safety_margin_m * 1000.0, 3),
            "old_extract_clear_x_m": round(extract_clear_x_old, 5),
            "corrected_extract_clear_x_m": round(extract_clear_x_new, 5),
            "extract_clear_x_delta_mm": extract_delta_mm,
            "geometry_and_flips_unchanged_by_errata": True,
        },
        "subsequent_stage_params": {
            "source": subsequent_stage_params_source,
            "pregrasp_backoff_m": backoff_m,
            "tcp_offset_z_m": tcp_z_m,
            "micro_lift_m": grasp.micro_lift_m,
            "extract_step_m": grasp.extract_step_m,
            "post_extract_lift_m": grasp.post_extract_lift_m,
            "lift_height_m": grasp.lift_height_m,
            "shelf_extract_min_clearance_m": grasp.shelf_extract_min_clearance_m,
        },
        "online_collision_audit_recomputed": {
            "ok": bool(col_new["ok"]),
            "allowed_flips": list(col_new["allowed_flips"]),
            "palm_gap_mm": col_new.get("palm_gap_mm"),
            "palm_target_hits": col_new.get("palm_target_hits"),
            "finger_approach_target_hits": col_new.get("finger_approach_target_hits"),
            "closing_obs_hits": col_new.get("closing_obs_hits"),
            "expected_clamping_target_points": col_new.get("expected_clamping_target_points"),
        },
    }
    return grasp, audit


def load_and_verify_exp20a_context(
    *,
    r4_dir: Path = EXP18_R4_FROZEN_DIR,
) -> dict[str, Any]:
    """执行 20A 全部冻结输入绑定、货架勘误、GraspPose6D 复建与旧预抓轨迹核验（纯 CPU，零写盘）。"""
    r4_manifest_chk = verify_sha256_manifest(r4_dir / "manifest.sha256")

    # 1) 加载同幕 O 与 F1 帧（F0 显式不参与）
    o_path = r4_dir / "18b/frames/O_15g_left_oblique_top0.npz"
    f1_path = r4_dir / "18b/frames/F1_SV_front_mid.npz"
    o_fr = load_replay_frame_readonly(
        o_path,
        view_name="O_15g_left_oblique_top0",
        frame_id="exp18b_c06__O__15g_left_oblique_top0",
        require_synchronized_frame=True,
    )
    f1_fr = load_replay_frame_readonly(
        f1_path,
        view_name="F1_SV_front_mid",
        frame_id="exp18b_c06__F1__SV_front_mid",
        require_synchronized_frame=True,
    )
    for tag, fr in (("O", o_fr), ("F1", f1_fr)):
        if not (fr["sync_roundtrip_verified"] and fr["sync_verified"] and fr["eligible_as_trusted_planning_start"]):
            raise RuntimeError(f"Frame {tag} failed sync/trusted start check!")

    f1_q_actual = np.asarray(f1_fr["q_view_actual"], dtype=np.float64).reshape(6)
    f1_base_pose = tuple(float(v) for v in f1_fr["base_pose_w"])
    f1_opening_m = float(f1_fr["derived_gripper_capture_state"].opening_m)
    frame_shas = {"O": sha256_file(o_path), "F1": sha256_file(f1_path)}

    adapter = GripperFrameAdapter()
    l1_planner = GraspPlanner6D(table_height_m=0.50)

    group_specs = [
        ("single_view_F1", "B2_1v_F1_filtered", ["F1"]),
        ("dual_view_O_F1", "B2_2v_O_F1_filtered", ["O", "F1"]),
    ]

    groups_ctx: dict[str, Any] = {}
    groups_summary: dict[str, Any] = {}
    input_diff_records: list[dict[str, Any]] = []
    all_input_files: list[Path] = [o_path, f1_path]

    for gkey, mkey, expected_tags in group_specs:
        im_path = r4_dir / f"18c/inputs/{gkey}_pred_input.json"
        npz_path = r4_dir / f"18c/inputs/{gkey}_pred_input.npz"
        cand_path = r4_dir / f"18c/candidates/{gkey}__edgegrasp_std.json"
        map_path = r4_dir / f"18c/maps/b2_nvblox/{mkey}.npz"
        all_input_files.extend([im_path, npz_path, cand_path, map_path])

        im = json.loads(im_path.read_text(encoding="utf-8"))
        cobj = json.loads(cand_path.read_text(encoding="utf-8"))
        esdf_g = load_esdf_grid_npz(map_path)

        # 校验视图顺序（严格不含 F0）
        if list(im.get("views_in_order", [])) != expected_tags:
            raise RuntimeError(f"Group {gkey} unexpected views_in_order={im.get('views_in_order')} != {expected_tags}")
        if "F0" in str(im.get("view_names_order", [])):
            raise RuntimeError(f"Group {gkey} must NOT include F0!")

        # 校验点云、起点与代理哈希
        with np.load(npz_path, allow_pickle=False) as z:
            t_pts = np.asarray(z["target_points_w"], dtype=np.float64)
            o_pts = np.asarray(z["obstacle_points_w"], dtype=np.float64)
            q_in = np.asarray(z["q_view_actual"], dtype=np.float64).reshape(6)
            bp_in = tuple(float(v) for v in np.asarray(z["base_pose_w"], dtype=np.float64).reshape(3))
            cam_poses = np.asarray(z["camera_poses_w"], dtype=np.float64)
            T_cam_latest = np.asarray(z["T_world_camera_latest"], dtype=np.float64)

        if float(np.max(np.abs(q_in - f1_q_actual))) > 1e-6:
            raise RuntimeError(f"Group {gkey} q_view_actual != F1 actual q")
        if float(np.max(np.abs(np.asarray(bp_in) - np.asarray(f1_base_pose)))) > 1e-6:
            raise RuntimeError(f"Group {gkey} base_pose_w != F1 actual base_pose_w")

        t_pts_sha = compute_target_points_sha256(t_pts)
        if t_pts_sha != str(im["target_points_sha256"]):
            raise RuntimeError(f"Group {gkey} target_points_sha256 mismatch!")
        if t_pts_sha != str(cobj["inference_meta"]["input_target_points_sha256"]):
            raise RuntimeError(f"Group {gkey} candidate input_target_points_sha256 mismatch!")
        proxy_d = im["predicted_target_proxy"]
        proxy_sha = compute_target_proxy_sha256(proxy_d)
        if proxy_sha != str(im["predicted_target_proxy_sha256"]):
            raise RuntimeError(f"Group {gkey} predicted_target_proxy_sha256 mismatch!")

        # 校验 B2 地图来源哈希与坐标系/单位
        if esdf_g.frame_id != "world" or esdf_g.units != "m":
            raise RuntimeError(f"Group {gkey} map frame/units invalid: {esdf_g.frame_id}, {esdf_g.units}")
        exp_map_src_shas = [frame_shas[t] for t in expected_tags]
        if list(esdf_g.metadata.get("source_frame_sha256s", [])) != exp_map_src_shas:
            raise RuntimeError(f"Group {gkey} B2 map source_frame_sha256s mismatch!")

        static_37 = list(im["static_fixture_shapes"])
        # 记录勘误前后货架退出参数差异，并独立核验 exp04_rack35_mixed 与 37 静障盒
        old_front_x = float(im["shelf_front_edge_x"])
        old_retract = str(im["retract_mode"])
        old_floor_z = float(im["floor_z_m"])
        old_clear_m = float(im["shelf_clearance_m"])

        shelf_verified = validate_and_resolve_shelf_parameters(
            static_fixture_shapes=static_37,
            requested_shelf_front_edge_x=0.90,
            requested_floor_z_m=0.50,
            requested_shelf_clearance_m=0.35,
            requested_retract_mode=ALLOWED_SHELF_RETRACT_MODE,
        )
        input_diff_records.append(
            {
                "group_key": gkey,
                "frozen_source_file": str(im_path.relative_to(ROOT)),
                "frozen_file_modified": False,
                "field_errata": [
                    {
                        "field": "shelf_front_edge_x",
                        "frozen_18c_value": old_front_x,
                        "exp20_corrected_value": shelf_verified["shelf_front_edge_x_m"],
                        "delta_mm": round((shelf_verified["shelf_front_edge_x_m"] - old_front_x) * 1000.0, 3),
                        "basis": "exp04_rack35_mixed 配置与 37 冻结静态盒 Floor/Ceiling/Post_FL/Post_FR 实际前沿均为 x=0.90 m",
                    },
                    {
                        "field": "retract_mode",
                        "frozen_18c_value": old_retract,
                        "exp20_corrected_value": shelf_verified["retract_mode"],
                        "basis": "CuRoboGraspPlanner.plan_grasp (L728) 与 execute_grasp_6dof (L393) 仅识别 'shelf_extract'，'shelf_horizontal' 会落入 else 触发开放桌面垂直抬升",
                    },
                ],
                "unchanged_verified_fields": {
                    "floor_z_m": old_floor_z,
                    "shelf_clearance_m": old_clear_m,
                    "n_static_fixture_shapes": len(static_37),
                },
            }
        )

        # 检查在线观测障碍点云聚类（0 点 -> 0 盒；同时记录 B2 图中剔除静态货架后的残留边缘体素数）
        obs_shapes = cluster_observed_obstacles(o_pts, table_height_m=shelf_verified["floor_z_m"]) if len(o_pts) > 0 else []
        validator = UsdCollisionValidator.from_observed_scene(static_37, obs_shapes)

        est_geom = _reconstruct_est_geometry(im["est_geometry"])
        target_spec, target_T = _reconstruct_target_spec_and_pose(proxy_d)

        obs_old = GraspObservationInput(
            target_points_w=t_pts,
            obstacle_points_w=o_pts,
            base_pose_w=f1_base_pose,
            camera_poses_w=tuple(cam_poses[i] for i in range(len(cam_poses))),
            floor_z_m=old_floor_z,
            shelf_front_edge_x=old_front_x,
            shelf_clearance_m=old_clear_m,
            retract_mode=old_retract,
            target_class="mug",
            est_geometry=est_geom,
            T_world_camera_latest=T_cam_latest,
        )
        obs_corrected = GraspObservationInput(
            target_points_w=t_pts,
            obstacle_points_w=o_pts,
            base_pose_w=f1_base_pose,
            camera_poses_w=tuple(cam_poses[i] for i in range(len(cam_poses))),
            floor_z_m=shelf_verified["floor_z_m"],
            shelf_front_edge_x=shelf_verified["shelf_front_edge_x_m"],
            shelf_clearance_m=shelf_verified["shelf_clearance_m"],
            retract_mode=shelf_verified["retract_mode"],
            target_class="mug",
            est_geometry=est_geom,
            T_world_camera_latest=T_cam_latest,
        )

        # 复建前 4 冻结候选 GraspPose6D 并逐项对账
        frozen_cands = list(cobj["frozen_candidates"])
        if len(frozen_cands) != 4:
            raise RuntimeError(f"Expected 4 frozen candidates in {gkey}, got {len(frozen_cands)}")

        grasps: list[tuple[str, GraspPose6D, dict[str, Any]]] = []
        cand_audits: list[dict[str, Any]] = []
        for cdict in frozen_cands:
            gpose, caud = reconstruct_and_verify_grasp_pose(
                cand_dict=cdict,
                obs_corrected=obs_corrected,
                obs_old_erroneous=obs_old,
                target_proxy_dict=proxy_d,
                actual_start_opening_m=f1_opening_m,
                adapter=adapter,
                l1_planner=l1_planner,
            )
            grasps.append((str(cdict["candidate_id"]), gpose, cdict))
            cand_audits.append(caud)

        # 核验该组已有 18C 成功预抓轨迹的起点与终点
        old_traj_checks: list[dict[str, Any]] = []
        for cid, gpose, cdict in grasps:
            tp = r4_dir / f"18c/trajectories/C06_18c__{gkey}__{cid}__{mkey}.npz"
            if not tp.is_file():
                continue
            all_input_files.append(tp)
            with np.load(tp, allow_pickle=False) as tz:
                qt = np.asarray(tz["q_traj_rad"], dtype=np.float64)
                bp_t = tuple(float(v) for v in np.asarray(tz["base_pose_w"], dtype=np.float64).reshape(3))
                gap_t = float(np.asarray(tz["pregrasp_opening_m"]).item())
                prov_t = json.loads(str(tz["provenance_json"].item()))
            T6_end = validator.link6_world_pose(bp_t, qt[-1])
            app = np.asarray(gpose.approach_dir_w, dtype=np.float64)
            app /= np.linalg.norm(app)
            exp_pre_pos = gpose.eef_position_w() - app * float(gpose.pregrasp_backoff_m)
            exp_R = gpose.rotation_matrix(flip_180=bool(cdict["selected_flip_180"]))
            q0_err_rad = float(np.max(np.abs(qt[0] - f1_q_actual)))
            end_pos_err_mm = float(np.linalg.norm(T6_end[:3, 3] - exp_pre_pos) * 1000.0)
            end_rot_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(exp_R @ T6_end[:3, :3].T))))
            if q0_err_rad > 1e-5 or end_pos_err_mm > 6.0 or end_rot_err_deg > 3.0:
                raise RuntimeError(
                    f"Old 18C pregrasp traj check failed for {tp.name}: "
                    f"q0={q0_err_rad} pos={end_pos_err_mm}mm rot={end_rot_err_deg}deg"
                )
            old_traj_checks.append(
                {
                    "candidate_id": cid,
                    "trajectory_file": str(tp.relative_to(ROOT)),
                    "trajectory_sha256": sha256_file(tp),
                    "n_waypoints": int(len(qt)),
                    "pregrasp_opening_mm": round(gap_t * 1000.0, 3),
                    "start_q_max_err_rad": round(q0_err_rad, 8),
                    "end_eef_pos_err_mm": round(end_pos_err_mm, 4),
                    "end_eef_rot_err_deg": round(end_rot_err_deg, 4),
                    "source_map_hash_matches": bool(prov_t.get("esdf_map_version_hash") == esdf_g.map_version_hash()),
                    "source_obs_shas_match": bool(prov_t.get("observation_frame_sha256s") == exp_map_src_shas),
                    "is_original_first_solution": bool(
                        (gkey == "single_view_F1" and cid == "edgegrasp_std_0030")
                        or (gkey == "dual_view_O_F1" and cid == "edgegrasp_std_0025")
                    ),
                }
            )

        # 统计 B2 图中剔除已知 37 静障后的残留环境占用体素数（完全基于本组 B2 观测，不删不改）
        static_boxes_w = [world_box(s, {}) for s in static_37]
        eff_obs = esdf_g._effective_voxel_observed_mask()
        occ = eff_obs & (esdf_g.esdf_m <= 0.0)
        pts_occ = esdf_g.voxel_centers_in_frame()[occ]
        near_st = np.zeros(len(pts_occ), dtype=bool)
        for c_s, R_s, h_s in static_boxes_w:
            rel = np.abs((pts_occ - c_s[None, :]) @ R_s) - h_s[None, :]
            near_st |= (np.linalg.norm(np.maximum(rel, 0.0), axis=1) <= 0.025)
        n_non_static_b2_occ = int((~near_st).sum())

        groups_ctx[gkey] = {
            "group_key": gkey,
            "map_key": mkey,
            "im": im,
            "cobj": cobj,
            "esdf_grid": esdf_g,
            "static_37": static_37,
            "obs_shapes": obs_shapes,
            "validator": validator,
            "target_spec": target_spec,
            "target_T": target_T,
            "target_proxy_dict": proxy_d,
            "obs_corrected": obs_corrected,
            "grasps": grasps,
            "shelf_verified": shelf_verified,
            "bound_record_f1": im["per_frame_reports"][-1]["bound_record"],
            "old_traj_checks": old_traj_checks,
        }
        groups_summary[gkey] = {
            "group_key": gkey,
            "map_key": mkey,
            "views_in_order": expected_tags,
            "f0_excluded": True,
            "map_version_hash": esdf_g.map_version_hash(),
            "map_observed_voxels": int(eff_obs.sum()),
            "map_occupied_voxels": int(occ.sum()),
            "map_non_static_occupied_voxels_gt25mm": n_non_static_b2_occ,
            "n_target_points_w": int(len(t_pts)),
            "target_points_sha256": t_pts_sha,
            "n_obstacle_points_w": int(len(o_pts)),
            "n_clustered_obstacle_boxes": int(len(obs_shapes)),
            "predicted_target_proxy": proxy_d,
            "predicted_target_proxy_sha256": proxy_sha,
            "shelf_verified": shelf_verified,
            "candidate_order": [cid for cid, _, _ in grasps],
            "candidates_reconciliation": cand_audits,
            "old_18c_pregrasp_trajectories_verified": old_traj_checks,
        }

    return {
        "r4_manifest_check": r4_manifest_chk,
        "f1_q_actual": f1_q_actual,
        "f1_base_pose": f1_base_pose,
        "f1_opening_m": f1_opening_m,
        "frame_shas": frame_shas,
        "groups_ctx": groups_ctx,
        "groups_summary": groups_summary,
        "input_diff_manifest": {
            "schema": "exp20a_input_diff_manifest_v1",
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
            "historical_files_unmodified": True,
            "f0_excluded": True,
            "sim_gt_excluded": True,
            "records": input_diff_records,
        },
        "input_files": sorted(set(all_input_files)),
    }


def main() -> int:
    ctx = load_and_verify_exp20a_context()
    for gkey, gsum in ctx["groups_summary"].items():
        print(
            f"[20A] {gkey:16s} | map={gsum['map_version_hash']} | cands={gsum['candidate_order']} "
            f"| old_trajs={[t['candidate_id'] for t in gsum['old_18c_pregrasp_trajectories_verified']]} "
            f"| non_static_b2_occ={gsum['map_non_static_occupied_voxels_gt25mm']}"
        )
        for c in gsum["candidates_reconciliation"]:
            se = c["shelf_extract_param_errata"]
            print(
                f"      {c['candidate_id']} flip={c['selected_flip_180']} "
                f"w={c['width_and_envelope_distinction_mm']['candidate_local_grasp_width_mm']:.2f}mm "
                f"pre={c['width_and_envelope_distinction_mm']['candidate_pregrasp_opening_mm']:.2f}mm "
                f"proxyD={c['width_and_envelope_distinction_mm']['whole_mug_predicted_proxy_diameter_mm']:.2f}mm "
                f"ext_x: {se['old_extract_clear_x_m']:.4f} -> {se['corrected_extract_clear_x_m']:.4f} (+{se['extract_clear_x_delta_mm']:.1f}mm)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
