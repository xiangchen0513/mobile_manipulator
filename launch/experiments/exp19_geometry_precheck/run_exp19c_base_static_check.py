#!/usr/bin/env python3
"""exp19C: 实验侧显式底盘静态碰撞补查、单调否决合并与局部图物理盒/插值域边缘带复算（纯 CPU）。

严格隔离约束：
1. 只读 exp17 冻结 17b（B2 C06 0038）、exp19 冻结反例（20261224_144000）、公共源码与冻结几何资产；
2. 零 exp18 数据读取、零 exp18 脚本导入、零公共源码修改、零 Isaac/GPU；
3. 拒绝覆盖已有非空输出目录，默认自动创建全新时间戳目录；
4. 显式底盘静态补查仅覆盖固定底盘位姿下的已知静态结构（维持 2.0 mm 门限），且只能单调否决或保留原裁决，
   绝不能将 INPUT_INVALID / CONFIRMED_CONFLICT / INSUFFICIENT_EVIDENCE 提升为通过；
5. 全程保持 eligible_for_physical_submission = False。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP19_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP19_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP19_LAUNCH))

import run_exp19_geometry_precheck as exp19a_mod
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import OFFLINE_USD_COLLIDERS_PATH
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import compute_target_proxy_sha256
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    OUTSIDE_GRID_POLICY_STATIC_DECLARED,
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)


EXP19_FROZEN_PRECHECK_DIR = (
    ROOT / "generated/experiments/exp19_geometry_precheck/20261224_144000_exp19_geometry_precheck"
)
EXP19_FROZEN_CE_PATH = EXP19_FROZEN_PRECHECK_DIR / "19a_miss_collision_counterexamples.json"


def check_fixed_base_static_obstacles(
    *,
    base_pose_w: Sequence[float],
    q_ref_rad: np.ndarray,
    finger_gap_m: float,
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    static_clearance_m: float = 0.002,
) -> dict[str, Any]:
    """在固定底盘位姿下显式检查全部 6 个 base_footprint 子形状相对已知静态结构的 15 轴 OBB 净空。

    严格复用 UsdCollisionValidator.from_observed_scene（保留无动态真值泄漏护栏）与 2.0 mm 静态门限；
    分列 6 个子形状的参与情况与盒近似保守性说明；仅验证固定底盘位姿。
    """
    bp = tuple(float(v) for v in base_pose_w)
    q_ref = np.asarray(q_ref_rad, dtype=np.float64).reshape(6)
    validator = UsdCollisionValidator.from_observed_scene(list(static_fixture_shapes), [])

    # 1) 交叉校验：直接调用公开 validator.check_path(..., check_groups=('base',))
    path_res = validator.check_path(
        q_ref,
        q_ref,
        bp,
        {},
        stage="exp19c_explicit_fixed_base_static_check",
        check_groups=("base",),
        external_clearance_m=float(static_clearance_m),
        self_clearance_m=0.003,
        finger_gap_m=float(finger_gap_m),
    )

    # 2) 逐子形状精确分解（全部 6 个 group=='base' 启用子形状）
    poses = validator._robot_body_poses(bp, q_ref, finger_gap_m=float(finger_gap_m))
    static_boxes = [(str(s["path"]), world_box(s, {})) for s in validator.scene_shapes]
    raw_colliders = json.loads(OFFLINE_USD_COLLIDERS_PATH.read_text(encoding="utf-8"))
    meta_by_path = {str(s["path"]): s for s in raw_colliders["robot_shapes"]}

    per_shape_rows: list[dict[str, Any]] = []
    overall_min_m = float("inf")
    overall_closest_pair: list[str] | None = None

    for path_r, body_r, grp_r, c_loc, h_loc, _rad_r in validator._robot_meta:
        if grp_r != "base":
            continue
        mat = poses[body_r]
        box_a = (mat[:3, :3] @ c_loc + mat[:3, 3], mat[:3, :3], h_loc)
        min_s = float("inf")
        closest_static = None
        for path_b, box_b in static_boxes:
            sep = float(_fast_box_separation(box_a, box_b))
            if sep < min_s:
                min_s = sep
                closest_static = path_b
        if min_s < overall_min_m:
            overall_min_m = min_s
            overall_closest_pair = [str(path_r), str(closest_static)] if closest_static is not None else None
        raw_sh = meta_by_path.get(str(path_r), {})
        usd_type = str(raw_sh.get("type", "unknown"))
        if usd_type == "Cube":
            cons_note = "USD 原生 Cube 车体，OBB 零参考盒保守性，穿透即真实物理盒穿透"
        elif usd_type == "Cylinder":
            cons_note = (
                "USD 原生 Cylinder 轮子（R=75.30 mm, 宽 42.0 mm）；缓存按外接 32 边形导出局部 OBB，"
                "XZ 四个盒角超出真实圆柱 31.71 mm，负间距需区分真实轮缘接触与盒角保守性"
            )
        else:
            cons_note = (
                "USD Xform 合并网格（mid360/mesh + link_base/mesh, convexHull），"
                "单 OBB 包含两零件间空腔，存在明显参考盒保守性"
            )
        violated = bool(math.isfinite(min_s) and min_s < float(static_clearance_m))
        per_shape_rows.append(
            {
                "shape_path": str(path_r),
                "body": str(body_r),
                "group": str(grp_r),
                "usd_type": usd_type,
                "approximation": raw_sh.get("approximation"),
                "participated_in_base_static_check": True,
                "min_static_clearance_mm": round(min_s * 1000.0, 4) if math.isfinite(min_s) else None,
                "closest_static_path": closest_static,
                "violated_threshold": violated,
                "conservatism_note": cons_note,
            }
        )

    if len(per_shape_rows) != 6:
        raise RuntimeError(f"Expected exactly 6 enabled base shapes, got {len(per_shape_rows)}")
    # 核对逐子形状最小值与 UsdCollisionValidator.check_path(check_groups=('base',)) 完全一致
    if math.isfinite(overall_min_m) and math.isfinite(float(path_res.min_external_clearance_m)):
        if abs(overall_min_m - float(path_res.min_external_clearance_m)) > 1e-6:
            raise RuntimeError(
                f"Per-shape min ({overall_min_m}) differs from check_path ({path_res.min_external_clearance_m})"
            )

    base_ok = bool(path_res.valid and (not any(r["violated_threshold"] for r in per_shape_rows)))
    return {
        "fixed_base_pose_only": True,
        "base_pose_w": [round(v, 6) for v in bp],
        "static_clearance_threshold_mm": round(float(static_clearance_m) * 1000.0, 3),
        "n_static_fixtures_checked": len(static_boxes),
        "n_base_shapes_checked": len(per_shape_rows),
        "base_static_ok": base_ok,
        "min_base_static_clearance_mm": round(overall_min_m * 1000.0, 4) if math.isfinite(overall_min_m) else None,
        "closest_base_static_pair": overall_closest_pair,
        "validator_check_path_valid": bool(path_res.valid),
        "per_shape_participation": per_shape_rows,
    }


def merge_verifier_with_base_static_check(
    original_result: Mapping[str, Any],
    base_check: Mapping[str, Any],
) -> dict[str, Any]:
    """单调否决合并器：只允许否决或保留原裁决，绝不允许将失败/不足/无效提升为通过。"""
    orig_status = str(original_result["overall_status"])
    orig_allow = bool(original_result.get("allow_offline_pregrasp_pass", False))
    issue_cats = list(original_result.get("issue_categories") or [])
    ev_subcats = list(original_result.get("evidence_subcategories") or [])
    conf_cats = list(original_result.get("conflict_categories") or [])
    base_ok = bool(base_check["base_static_ok"])

    if orig_status == STATUS_INPUT_INVALID:
        merged_status = STATUS_INPUT_INVALID
        merged_allow = False
        merge_action = "preserved_input_invalid_no_upgrade"
    elif not base_ok:
        merged_status = STATUS_CONFIRMED_CONFLICT
        merged_allow = False
        if STATUS_CONFIRMED_CONFLICT not in issue_cats:
            issue_cats.insert(0, STATUS_CONFIRMED_CONFLICT)
        if "base_static_fixture_collision" not in conf_cats:
            conf_cats.append("base_static_fixture_collision")
        if "direct_geometric_or_limit_conflict" not in ev_subcats:
            ev_subcats.insert(0, "direct_geometric_or_limit_conflict")
        if "base_static_fixture_obb_violation" not in ev_subcats:
            ev_subcats.append("base_static_fixture_obb_violation")
        merge_action = (
            "vetoed_to_confirmed_conflict_from_" + orig_status.lower()
            if orig_status != STATUS_CONFIRMED_CONFLICT
            else "confirmed_conflict_augmented_with_base_violation"
        )
    else:
        merged_status = orig_status
        merged_allow = orig_allow
        merge_action = "preserved_original_verdict"

    # 运行时硬单调性自检（-O 安全）：绝不放宽原结果！
    if orig_status in (STATUS_INPUT_INVALID, STATUS_CONFIRMED_CONFLICT, STATUS_INSUFFICIENT_EVIDENCE):
        if merged_status == STATUS_LIMITED_OFFLINE_PASS or merged_allow:
            raise RuntimeError(f"Monotonicity violation: orig={orig_status} upgraded to {merged_status}!")
    if not orig_allow and merged_allow:
        raise RuntimeError("Monotonicity violation: allow_offline_pregrasp_pass flipped False->True!")

    return {
        "original_status": orig_status,
        "original_allow_offline_pregrasp_pass": orig_allow,
        "base_static_ok": base_ok,
        "min_base_static_clearance_mm": base_check["min_base_static_clearance_mm"],
        "closest_base_static_pair": base_check["closest_base_static_pair"],
        "merged_status": merged_status,
        "merged_allow_offline_pregrasp_pass": bool(merged_allow),
        "eligible_for_physical_submission": False,
        "merge_action": merge_action,
        "merged_issue_categories": issue_cats,
        "merged_evidence_subcategories": ev_subcats,
        "merged_conflict_categories": conf_cats,
    }


def compute_boundary_and_shell_reconciliation(
    *,
    q_traj_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    pregrasp_opening_m: float,
    esdf_grid,
    cfg: PregraspSafetyVerifierConfig,
) -> dict[str, Any]:
    """精确区分物理盒边界与三线性插值域边界，复算 95 次 5 mm 边缘带差异与 13,859 次越界并集。"""
    sph_model = get_cached_sphere_model(cfg.collision_sphere_buffer_m)
    samples = exp19a_mod.build_exact_continuous_samples(sph_model, q_traj_rad, base_pose_w, pregrasp_opening_m, cfg)
    n_samples = len(samples)
    centers_all = np.stack([s["spheres_w"][:, :3] for s in samples], axis=0)  # (S, 170, 3)
    radii_all = np.stack([s["spheres_w"][:, 3] for s in samples], axis=0)     # (S, 170)
    pads_all = np.stack([s["swept_pad_m"] for s in samples], axis=0)          # (S, 170)

    cw = np.asarray(esdf_grid.center_pose_wxyz[:3], dtype=np.float64)
    vs = float(esdf_grid.voxel_size_m)
    half_span = 0.5 * np.asarray(esdf_grid.shape_xyz, dtype=np.float64) * vs  # [0.4, 0.4, 0.3]
    half_vs = 0.5 * vs                                                        # 0.005 m

    # margin > 0 表示在物理盒内部；0 <= margin < 0.005 表示位于 5 mm 插值边缘带内
    margin_axes = half_span[None, None, :] - np.abs(centers_all - cw[None, None, :])  # (S, 170, 3)
    min_margin = np.min(margin_axes, axis=2)                                          # (S, 170)

    # 口径 1：球心用三线性可插值域（最外层体素中心 half_span - 0.5*vs），球体用物理盒（与原核验器一致）
    q_det = esdf_grid.query_points_detailed(centers_all.reshape(-1, 3))
    interp_oob_query = (~q_det["in_bounds"]).reshape(n_samples, sph_model.num_spheres)
    interp_oob_formula = min_margin < (half_vs - 1e-12)
    # 检查公式与 query_points_detailed 的 in_bounds 精确一致
    if not np.array_equal(interp_oob_query, interp_oob_formula):
        diff_cnt = int(np.sum(interp_oob_query != interp_oob_formula))
        raise RuntimeError(f"Interpolation domain mismatch vs query_points_detailed: diff_cnt={diff_cnt}")

    # 口径 2：球心与球体均用物理盒 half_span
    phys_ctr_oob = min_margin < -1e-9
    raw_sphere_oob = min_margin < (radii_all - 1e-9)
    swept_sphere_oob = min_margin < (radii_all + pads_all - 1e-9)

    shell_mask = interp_oob_query & (~phys_ctr_oob)
    shell_count = int(shell_mask.sum())
    union_interp = interp_oob_query | raw_sphere_oob | swept_sphere_oob
    union_phys = phys_ctr_oob | raw_sphere_oob | swept_sphere_oob

    if not np.array_equal(union_interp, union_phys):
        raise RuntimeError("Union mismatch between interpolation-domain and physical-box definitions!")
    union_total = int(union_phys.sum())
    distinct_balls = int(union_phys.any(axis=0).sum())

    # 验证这 95 次边缘带检查是否全部同时触发 raw_sphere_oob（因全部球半径 r >= 7.982 mm > 5.0 mm）
    shell_all_raw_oob = bool(np.all(raw_sphere_oob[shell_mask]))
    # 拆解 95 次边缘带所属连杆与坐标轴
    shell_by_link: dict[str, int] = {}
    shell_by_sphere: dict[str, int] = {}
    shell_examples: list[dict[str, Any]] = []
    si_arr, ki_arr = np.nonzero(shell_mask)
    for si, ki in zip(si_arr.tolist(), ki_arr.tolist()):
        ln = sph_model.sphere_link_names[ki]
        shell_by_link[ln] = shell_by_link.get(ln, 0) + 1
        sk = f"{ln}#sph{ki}"
        shell_by_sphere[sk] = shell_by_sphere.get(sk, 0) + 1
        if len(shell_examples) < 5:
            shell_examples.append(
                {
                    "sample_idx": int(si),
                    "link": ln,
                    "sphere_idx": int(ki),
                    "world_pos_m": [round(float(v), 6) for v in centers_all[si, ki]],
                    "dist_to_physical_box_mm": round(float(min_margin[si, ki]) * 1000.0, 4),
                    "sphere_radius_mm": round(float(radii_all[si, ki]) * 1000.0, 3),
                    "raw_sphere_exceeds_physical_box": bool(raw_sphere_oob[si, ki]),
                }
            )

    # 运行时硬核验 Codex 独立复核数字（-O 安全）
    interp_center_n = int(interp_oob_query.sum())
    interp_raw_only_n = int((raw_sphere_oob & (~interp_oob_query)).sum())
    interp_swp_only_n = int((swept_sphere_oob & (~raw_sphere_oob)).sum())
    phys_center_n = int(phys_ctr_oob.sum())
    phys_raw_only_n = int((raw_sphere_oob & (~phys_ctr_oob)).sum())
    phys_swp_only_n = int((swept_sphere_oob & (~raw_sphere_oob)).sum())

    if not (
        n_samples == 152
        and centers_all.shape[0] * centers_all.shape[1] == 25840
        and union_total == 13859
        and distinct_balls == 102
        and shell_count == 95
        and interp_center_n == 13574
        and interp_raw_only_n == 272
        and interp_swp_only_n == 13
        and phys_center_n == 13479
        and phys_raw_only_n == 367
        and phys_swp_only_n == 13
    ):
        raise RuntimeError(
            f"Boundary reconciliation unexpected counts: union={union_total}, distinct={distinct_balls}, "
            f"shell={shell_count}, interp=({interp_center_n},{interp_raw_only_n},{interp_swp_only_n}), "
            f"phys=({phys_center_n},{phys_raw_only_n},{phys_swp_only_n})"
        )

    return {
        "schema": "exp19c_boundary_and_shell_reconciliation_v1",
        "eligible_for_physical_submission": False,
        "grid_voxel_size_mm": round(vs * 1000.0, 3),
        "physical_box_half_span_m": [round(float(v), 4) for v in half_span],
        "trilinear_interpolation_half_span_m": [round(float(v - half_vs), 4) for v in half_span],
        "edge_shell_thickness_mm": round(half_vs * 1000.0, 3),
        "n_continuous_samples": n_samples,
        "n_total_sphere_checks": int(n_samples * sph_model.num_spheres),
        "union_out_of_bounds_checks": union_total,
        "distinct_out_of_bounds_spheres": distinct_balls,
        "definition_1_interpolation_domain_center_physical_sphere": {
            "description": "球心按三线性可插值域（最外层体素中心 half_span - 5 mm），球体按物理盒 half_span（与原核验器及原报告一致）",
            "center_oob": interp_center_n,
            "raw_sphere_only_oob": interp_raw_only_n,
            "swept_pad_only_oob": interp_swp_only_n,
            "union_total": union_total,
        },
        "definition_2_unified_physical_box": {
            "description": "球心与球体均按物理盒 half_span（[±0.40, ±0.40, ±0.30] m）",
            "center_oob": phys_center_n,
            "raw_sphere_only_oob": phys_raw_only_n,
            "swept_pad_only_oob": phys_swp_only_n,
            "union_total": union_total,
        },
        "edge_shell_difference": {
            "n_checks_in_5mm_shell": shell_count,
            "all_95_checks_also_exceed_physical_box_with_raw_sphere": shell_all_raw_oob,
            "min_active_robot_sphere_radius_mm": round(float(np.min(radii_all)) * 1000.0, 3),
            "cannot_be_counted_as_known_free_note": (
                "这 95 次检查的球心位于物理盒内距边界 < 5 mm 的边缘带，既无法完成 8 角点三线性插值，"
                "且因全机器人最小球半径 7.982 mm > 5.0 mm，其原始球体亦 100% 越出物理盒，绝不可判为已知自由。"
            ),
            "by_link": shell_by_link,
            "by_sphere": shell_by_sphere,
            "sample_examples": shell_examples,
        },
    }


def run_exp19c_audit(out_dir: Path) -> dict[str, Any]:
    """执行完整 exp19C 审计并写出原始 JSON、输入/输出清单与 manifest.sha256。"""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 校验冻结输入清单（exp17 + exp19 原始反例，绝不读 exp18）
    exp17_check = exp19a_mod.verify_sha256_manifest(exp19a_mod.EXP17_ROOT / "manifest.sha256")
    exp19_prev_check = exp19a_mod.verify_sha256_manifest(EXP19_FROZEN_PRECHECK_DIR / "manifest.sha256")

    ctx = exp19a_mod.load_and_verify_frozen_inputs()
    frozen_ce = json.loads(EXP19_FROZEN_CE_PATH.read_text(encoding="utf-8"))
    base_cube_case = next(
        c for c in frozen_ce["counterexamples_and_controls"] if c["case_id"] == "base_exact_cube_corner_miss"
    )
    lo_cube = np.asarray(base_cube_case["obstacle_world_aabb"]["local_min_m"], dtype=np.float64)
    hi_cube = np.asarray(base_cube_case["obstacle_world_aabb"]["local_max_m"], dtype=np.float64)

    q_traj = ctx["q_traj_rad"]
    q0 = q_traj[0]
    q_static_2wp = np.vstack([q0, q0])
    bp = ctx["base_pose_w"]
    gap_m = ctx["pregrasp_opening_m"]
    esdf_b2 = ctx["esdf_grid"]
    pred_input = ctx["pred_input"]
    static_37 = list(pred_input["static_fixture_shapes"])
    target_proxy = pred_input["predicted_target_proxy"]
    bound_rec = pred_input["per_frame_report"]["bound_record"]

    # 独立复算底盘 Cube 交叠与 170 球净空（验证 -5.834 mm / +5.683 mm）
    sph_model = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    sph0, _ = sph_model.compute_world_spheres(q0, bp, gap_m)
    obs_cube_shape = exp19a_mod.make_world_aabb_shape("/World/Scene/Exp19C/BaseCubeCorner/geometry/mesh", lo_cube, hi_cube)
    obs_cube_obb = world_box(obs_cube_shape, {})
    exact_cube_sph_clr_mm = float(
        np.min(np.linalg.norm(sph0[:, :3] - np.clip(sph0[:, :3], lo_cube, hi_cube), axis=1) - sph0[:, 3]) * 1000.0
    )

    # 构造全覆盖 20 mm 解析网格（同 Codex review19.py，保留默认 require_sensor_evidence 与预测目标代理！）
    grid_full_20mm_cube = exp19a_mod.build_synthetic_esdf_grid(
        center_w=(0.55, 0.0, 0.45),
        shape_xyz=(80, 60, 60),
        voxel_size_m=0.02,
        obstacle_aabbs_w=[(lo_cube, hi_cube)],
        name="exp19c_full_20mm_base_cube_esdf",
    )
    neg_voxels_cube_20mm = int((grid_full_20mm_cube.esdf_m < 0.0).sum())

    # 构造 C06 清洁局部图（相同 80x80x60 10 mm 边界，零未知，用于隔离图外策略对照）
    clean_c06_grid = exp19a_mod.build_synthetic_esdf_grid(
        center_w=esdf_b2.center_pose_wxyz[:3],
        shape_xyz=tuple(int(v) for v in esdf_b2.shape_xyz),
        voxel_size_m=float(esdf_b2.voxel_size_m),
        obstacle_aabbs_w=[],
        name="exp19c_clean_known_free_c06_local_grid",
    )

    # 图外障碍定义（严格沿用 exp19 几何，零评估真值进入在线分支）
    validator_tmp = UsdCollisionValidator.from_observed_scene(static_37, [])
    poses0 = validator_tmp._robot_body_poses(bp, q0, finger_gap_m=gap_m)
    colliders_raw = ctx["colliders_raw"]
    enabled_robot_shapes = [s for s in colliders_raw["robot_shapes"] if s.get("enabled") and "local_min" in s]
    link2_sh = next(s for s in enabled_robot_shapes if str(s["body"]) == "xarm_link2")
    l2_c = world_box(link2_sh, poses0)[0]

    obs_oob_base = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19C/OOBStaticHitBase/geometry/mesh",
        np.array([0.08, -0.10, 0.04]),
        np.array([0.24, 0.10, 0.14]),
    )
    obs_oob_arm = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19C/OOBStaticHitRearArm/geometry/mesh",
        np.array([l2_c[0] - 0.05, l2_c[1] - 0.05, l2_c[2] - 0.05]),
        np.array([l2_c[0] + 0.05, l2_c[1] + 0.05, l2_c[2] + 0.05]),
    )
    obs_oob_far = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19C/OOBStaticFarAway/geometry/mesh",
        np.array([-1.60, 1.40, 0.20]),
        np.array([-1.40, 1.60, 0.40]),
    )

    def _eval_oracle(obs_shape: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if obs_shape is None:
            return None
        obb = world_box(obs_shape, {})
        by_grp = {"base": float("inf"), "arm": float("inf"), "gripper": float("inf")}
        for sh in enabled_robot_shapes:
            sep = float(_fast_box_separation(world_box(sh, poses0), obb))
            g = str(sh["group"])
            if sep < by_grp[g]:
                by_grp[g] = sep
        min_all = min(by_grp.values())
        return {
            "eval_only_not_used_online": True,
            "oracle_min_base_sep_mm": round(by_grp["base"] * 1000.0, 4),
            "oracle_min_arm_sep_mm": round(by_grp["arm"] * 1000.0, 4),
            "oracle_min_gripper_sep_mm": round(by_grp["gripper"] * 1000.0, 4),
            "oracle_true_physical_collision": bool(min_all < 0.0),
        }

    def _run_scenario(
        scenario_id: str,
        category: str,
        *,
        q_in: np.ndarray,
        esdf_in,
        static_in: list[dict[str, Any]],
        policy: str,
        expected_hash: str | None = None,
        eval_only_obs: Mapping[str, Any] | None = None,
        include_bound_rec: bool = True,
        unresolved_tag: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        cfg = PregraspSafetyVerifierConfig(outside_grid_policy=policy)
        orig = verify_pregrasp_trajectory(
            q_traj_rad=q_in,
            base_pose_w=bp,
            pregrasp_opening_m=gap_m,
            esdf_grid=esdf_in,
            static_fixture_shapes=static_in,
            predicted_target_proxy=target_proxy,
            q_start_expected_rad=q_in[0],
            joint_names=ARM_CONTROL_CFG.joint_names,
            bound_perception_record=bound_rec if include_bound_rec else None,
            expected_map_version_hash=(esdf_in.map_version_hash() if expected_hash is None else expected_hash),
            config=cfg,
        )
        bchk = check_fixed_base_static_obstacles(
            base_pose_w=bp,
            q_ref_rad=q_in[0],
            finger_gap_m=gap_m,
            static_fixture_shapes=static_in,
            static_clearance_m=cfg.static_clearance_m,
        )
        merged = merge_verifier_with_base_static_check(orig, bchk)
        online_sha = exp19a_mod.sha256_json_canonical(
            {
                "map_hash": esdf_in.map_version_hash(),
                "static_fixture_shapes": static_in,
                "policy": policy,
                "n_wp": int(len(q_in)),
            }
        )
        return {
            "scenario_id": scenario_id,
            "category": category,
            "outside_grid_policy": policy,
            "online_input_sha256": online_sha,
            "eval_only_oracle": _eval_oracle(eval_only_obs),
            "original_verifier": {
                "overall_status": orig["overall_status"],
                "allow_offline_pregrasp_pass": orig["allow_offline_pregrasp_pass"],
                "issue_categories": orig.get("issue_categories", []),
                "evidence_subcategories": orig.get("evidence_subcategories", []),
                "conflict_categories": orig.get("conflict_categories", []),
                "input_invalid_reasons": orig.get("input_invalid_reasons", []),
                "static_fixture_violations": (orig.get("conflicts_summary") or {}).get("static_fixture_violations"),
                "min_static_fixture_clearance_mm": (orig.get("clearances_and_margins") or {}).get("min_static_fixture_clearance_mm"),
                "esdf_confirmed_collision_samples": (orig.get("conflicts_summary") or {}).get("esdf_confirmed_collision_samples"),
            },
            "explicit_base_static_check": bchk,
            "merged_verdict": merged,
            "unresolved_gap_tag": unresolved_tag,
            "note": note,
        }

    scenarios = [
        # S1: 原生盒穿透（底盘 Cube，公共默认 require_sensor + 原预测目标代理 + 全覆盖 20 mm 网格，入 static_fixture）
        _run_scenario(
            "S1_base_exact_cube_known_static__require_sensor",
            "native_cube_known_static",
            q_in=q_static_2wp,
            esdf_in=grid_full_20mm_cube,
            static_in=[obs_cube_shape],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_cube_shape,
            include_bound_rec=False,
            note="复现底盘原生 Cube 角部 -5.834 mm 穿透与球净空 +5.683 mm（8 负格点）；公共默认策略下原核验误放，显式底盘补查成功否决为 CONFIRMED_CONFLICT。",
        ),
        # S2a/b/c: 图外已知障碍穿底盘（清洁局部图双策略 + 真实 B2 图保留未知）
        _run_scenario(
            "S2a_oob_known_static_hit_base__clean_static_declared",
            "oob_known_static_base_hit",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            eval_only_obs=obs_oob_base,
            note="图外已知静态障碍穿透底盘 -112.1 mm（远离臂/指）；原核验 static_declared 误放 LIMITED_OFFLINE_PASS，显式底盘补查否决为 CONFIRMED_CONFLICT。",
        ),
        _run_scenario(
            "S2b_oob_known_static_hit_base__clean_require_sensor",
            "oob_known_static_base_hit",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_oob_base,
            note="图外已知静态障碍穿透底盘，原核验仅报 INSUFFICIENT_EVIDENCE（未识别碰撞），补查升级为 CONFIRMED_CONFLICT 且保留图外不足项。",
        ),
        _run_scenario(
            "S2c_oob_known_static_hit_base__real_b2_require_sensor",
            "oob_known_static_base_hit",
            q_in=q_static_2wp,
            esdf_in=esdf_b2,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_oob_base,
            note="真实 B2 图（保留全部图内未知与不一致）：原核验被未知掩盖为 INSUFFICIENT_EVIDENCE，补查检出底盘穿透并合并为 CONFIRMED_CONFLICT（不丢弃未知项）。",
        ),
        # S3: 后臂阳性对照（图外已知障碍穿后臂 link2）
        _run_scenario(
            "S3_oob_known_static_hit_rear_arm__require_sensor",
            "rear_arm_positive_control",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_arm],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_oob_arm,
            note="后臂阳性对照：原核验静态循环已捕获 arm 冲突，补查底盘通过但单调合并严格保留 CONFIRMED_CONFLICT。",
        ),
        # S4a/b: 远离阴性对照（双策略，验证绝不把 INSUFFICIENT_EVIDENCE 提升为通过）
        _run_scenario(
            "S4a_oob_known_static_far_away__clean_require_sensor",
            "far_away_negative_control",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_oob_far,
            note="远离阴性对照（require_sensor）：显式底盘静态通过，但单调合并严格保留原 INSUFFICIENT_EVIDENCE，绝不提升为通过。",
        ),
        _run_scenario(
            "S4b_oob_known_static_far_away__clean_static_declared",
            "far_away_negative_control",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            eval_only_obs=obs_oob_far,
            note="远离阴性对照（static_declared）：底盘与臂均无静态冲突，保留 LIMITED_OFFLINE_PASS（仍不可物理提交）。",
        ),
        # S5: 仅 ESDF 可见障碍（底盘 Cube 未列入 static_fixture）-> 明确标为未解决！
        _run_scenario(
            "S5_esdf_only_base_cube_not_in_static__require_sensor",
            "esdf_only_unresolved_gap",
            q_in=q_static_2wp,
            esdf_in=grid_full_20mm_cube,
            static_in=[],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_cube_shape,
            include_bound_rec=False,
            unresolved_tag="UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE",
            note="仅 ESDF 可见的底盘 Cube 角部穿透（未列入 static_fixture）：170 球净空 +5.683 mm，原核验与静态补查均无法捕获，明确标为未解决。",
        ),
        # S6a/b: 仅评估端知道的图外未建模障碍（绝不传入在线输入！在线输入哈希与 S4 完全一致）
        _run_scenario(
            "S6a_eval_only_unmodeled_hit_base__clean_require_sensor",
            "eval_only_unmodeled_oob",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=obs_oob_base,
            unresolved_tag="PROTECTED_BY_REQUIRE_SENSOR_REFUSAL_NOT_DETECTED",
            note="仅评估端知道的图外底盘障碍（在线输入与 S4a 逐字节一致）：require_sensor 仍靠图外拒放保底（INSUFFICIENT_EVIDENCE），但在线侧无法检出冲突。",
        ),
        _run_scenario(
            "S6b_eval_only_unmodeled_hit_base__clean_static_declared",
            "eval_only_unmodeled_oob",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            eval_only_obs=obs_oob_base,
            unresolved_tag="UNRESOLVED_UNMODELED_OOB_NO_OMNIDIRECTIONAL_SENSOR",
            note="仅评估端知道的图外底盘障碍（在线输入与 S4b 逐字节一致）：static_declared 下仍误放 LIMITED_OFFLINE_PASS，证明静态补查无法替代图外全向传感。",
        ),
        # S7a/b: 原始冻结 61 航点 0038 轨迹在真实 B2 图下的双策略对照（保留未知，绝不提升）
        _run_scenario(
            "S7a_real_0038_b2_61wp__require_sensor",
            "real_0038_trajectory",
            q_in=q_traj,
            esdf_in=esdf_b2,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            eval_only_obs=None,
            note="原始 0038 61 航点轨迹（B2 图，require_sensor）：6 个底盘形状对 37 个货架静态结构全部通过（最小约 312.8 mm），合并结果严格保留 INSUFFICIENT_EVIDENCE 与全部未知项。",
        ),
        _run_scenario(
            "S7b_real_0038_b2_61wp__static_declared",
            "real_0038_trajectory",
            q_in=q_traj,
            esdf_in=esdf_b2,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            eval_only_obs=None,
            note="原始 0038 61 航点轨迹（B2 图，static_declared）：显式底盘静态通过，合并结果仍严格保留 INSUFFICIENT_EVIDENCE 与全部图内未知/不一致项。",
        ),
        # S8: 单调性补充检验（INPUT_INVALID 绝不可被提升）
        _run_scenario(
            "S8_input_invalid_monotonicity_guard",
            "monotonicity_input_invalid",
            q_in=q_static_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            expected_hash="0000000000000000",
            eval_only_obs=None,
            note="单调性验证：地图版本哈希失配导致原核验 INPUT_INVALID，即便底盘静态检查通过亦严格保留 INPUT_INVALID。",
        ),
    ]

    # 运行时硬断言校验核心不变量（-O 安全）
    by_id = {s["scenario_id"]: s for s in scenarios}
    s1 = by_id["S1_base_exact_cube_known_static__require_sensor"]
    if not (
        abs(s1["explicit_base_static_check"]["min_base_static_clearance_mm"] - (-5.834)) < 0.02
        and abs(exact_cube_sph_clr_mm - 5.6834) < 0.02
        and neg_voxels_cube_20mm == 8
        and s1["original_verifier"]["overall_status"] == STATUS_LIMITED_OFFLINE_PASS
        and s1["merged_verdict"]["merged_status"] == STATUS_CONFIRMED_CONFLICT
    ):
        raise RuntimeError(f"S1 invariant failed: {s1}")

    if by_id["S2a_oob_known_static_hit_base__clean_static_declared"]["merged_verdict"]["merged_status"] != STATUS_CONFIRMED_CONFLICT:
        raise RuntimeError("S2a must be vetoed to CONFIRMED_CONFLICT")
    if by_id["S3_oob_known_static_hit_rear_arm__require_sensor"]["merged_verdict"]["merged_status"] != STATUS_CONFIRMED_CONFLICT:
        raise RuntimeError("S3 must remain CONFIRMED_CONFLICT")
    if by_id["S4a_oob_known_static_far_away__clean_require_sensor"]["merged_verdict"]["merged_status"] != STATUS_INSUFFICIENT_EVIDENCE:
        raise RuntimeError("S4a must preserve INSUFFICIENT_EVIDENCE")
    if by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["merged_verdict"]["merged_status"] != STATUS_LIMITED_OFFLINE_PASS:
        raise RuntimeError("S5 expected to honestly show ESDF-only gap remains unresolved")
    if by_id["S6a_eval_only_unmodeled_hit_base__clean_require_sensor"]["online_input_sha256"] != by_id["S4a_oob_known_static_far_away__clean_require_sensor"]["online_input_sha256"]:
        raise RuntimeError("S6a online input hash must match S4a exactly (zero eval leakage)")
    if by_id["S6b_eval_only_unmodeled_hit_base__clean_static_declared"]["online_input_sha256"] != by_id["S4b_oob_known_static_far_away__clean_static_declared"]["online_input_sha256"]:
        raise RuntimeError("S6b online input hash must match S4b exactly (zero eval leakage)")
    if by_id["S7a_real_0038_b2_61wp__require_sensor"]["merged_verdict"]["merged_status"] != STATUS_INSUFFICIENT_EVIDENCE:
        raise RuntimeError("S7a must preserve INSUFFICIENT_EVIDENCE")
    if by_id["S7b_real_0038_b2_61wp__static_declared"]["merged_verdict"]["merged_status"] != STATUS_INSUFFICIENT_EVIDENCE:
        raise RuntimeError("S7b must preserve INSUFFICIENT_EVIDENCE")
    if by_id["S8_input_invalid_monotonicity_guard"]["merged_verdict"]["merged_status"] != STATUS_INPUT_INVALID:
        raise RuntimeError("S8 must preserve INPUT_INVALID")

    # 3) 物理盒边界 vs 三线性插值域边缘带精确复算（95 次差异与 13,859 次越界并集）
    boundary_audit = compute_boundary_and_shell_reconciliation(
        q_traj_rad=q_traj,
        base_pose_w=bp,
        pregrasp_opening_m=gap_m,
        esdf_grid=esdf_b2,
        cfg=PregraspSafetyVerifierConfig(),
    )

    # 4) 写出输入清单、主报告、边界复算、输出清单与 manifest.sha256
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    in_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        exp19a_mod.TRAJ_0038_B2_PATH,
        exp19a_mod.MAP_C06_B2_PATH,
        exp19a_mod.PRED_INPUT_C06_PATH,
        EXP19_FROZEN_CE_PATH,
        ROOT / "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        ROOT / "mobile_manipulator/scene/usd_collision_validator.py",
        ROOT / "mobile_manipulator/perception/mappers/esdf_grid.py",
    ]
    input_manifest = {
        "schema": "exp19c_base_static_check_input_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "exp17_manifest_check": exp17_check,
        "exp19_frozen_precheck_manifest_check": exp19_prev_check,
        "exp18_isolation_declared": {"reads_exp18_data": False, "imports_exp18_code": False},
        "reproduced_base_cube_probe": {
            "exact_170_sphere_min_clearance_mm": round(exact_cube_sph_clr_mm, 4),
            "exact_base_cube_obb_sep_mm": s1["explicit_base_static_check"]["min_base_static_clearance_mm"],
            "full_20mm_grid_negative_voxels": neg_voxels_cube_20mm,
            "predicted_target_proxy_sha256": compute_target_proxy_sha256(target_proxy),
        },
        "input_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": exp19a_mod.sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in in_files
        ],
    }

    report_19c = {
        "schema": "exp19c_base_static_check_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "fixed_base_pose_only": True,
        "public_verifier_unchanged": True,
        "reproduced_base_cube_probe": input_manifest["reproduced_base_cube_probe"],
        "scenarios": scenarios,
    }

    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "19c_base_static_check_report.json").write_text(json.dumps(report_19c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "19c_boundary_and_shell_audit.json").write_text(json.dumps(boundary_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exp19a_mod.write_output_manifest_and_sha256(out_dir, input_manifest)
    return {
        "out_dir": str(out_dir),
        "report_19c": report_19c,
        "boundary_audit": boundary_audit,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="exp19C 显式底盘静态碰撞补查与物理盒/插值域边缘带复算（纯 CPU）。")
    ap.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="全新输出目录（若已存在且非空则拒绝覆盖；默认自动新建时间戳目录）",
    )
    args = ap.parse_args()
    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (ROOT / out_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "generated/experiments/exp19_geometry_precheck" / f"{ts}_exp19c_base_static_check"

    res = run_exp19c_audit(out_dir)
    rep = res["report_19c"]
    ba = res["boundary_audit"]
    print(f"EXP19C_BASE_STATIC_OK out_dir={out_dir} scenarios={len(rep['scenarios'])}")
    print(
        f"  Base Cube probe: obb_sep={rep['reproduced_base_cube_probe']['exact_base_cube_obb_sep_mm']}mm "
        f"sph_clr=+{rep['reproduced_base_cube_probe']['exact_170_sphere_min_clearance_mm']}mm "
        f"neg_vox_20mm={rep['reproduced_base_cube_probe']['full_20mm_grid_negative_voxels']}"
    )
    for sc in rep["scenarios"]:
        ov = sc["original_verifier"]["overall_status"]
        mv = sc["merged_verdict"]["merged_status"]
        bmm = sc["explicit_base_static_check"]["min_base_static_clearance_mm"]
        print(f"  {sc['scenario_id']:55s} | orig={ov:21s} -> merged={mv:21s} | base_min={bmm}mm | gap={sc['unresolved_gap_tag']}")
    print(
        f"  Boundary shell: union={ba['union_out_of_bounds_checks']} distinct={ba['distinct_out_of_bounds_spheres']} "
        f"shell_5mm={ba['edge_shell_difference']['n_checks_in_5mm_shell']} "
        f"(interp={ba['definition_1_interpolation_domain_center_physical_sphere']['center_oob']}/"
        f"{ba['definition_1_interpolation_domain_center_physical_sphere']['raw_sphere_only_oob']}/"
        f"{ba['definition_1_interpolation_domain_center_physical_sphere']['swept_pad_only_oob']} vs "
        f"phys={ba['definition_2_unified_physical_box']['center_oob']}/"
        f"{ba['definition_2_unified_physical_box']['raw_sphere_only_oob']}/"
        f"{ba['definition_2_unified_physical_box']['swept_pad_only_oob']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
