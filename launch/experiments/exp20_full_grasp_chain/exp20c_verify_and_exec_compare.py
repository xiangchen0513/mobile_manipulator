#!/usr/bin/env python3
"""exp20C: 完整抓取分段计划独立几何与感知安全核验、执行路径一致性对照与侧视可视化（纯 CPU）。

核心原则：
1. 严格区分并列输出四类状态：
   - 规划器完整分段生成（curobo_plan_complete）
   - 独立未裁剪 OBB + 连续性 + 限位 + 抽出/抬升几何核验（independent_geom_ok）
   - 同源 B2 ESDF 感知安全证据（require_sensor_evidence，严禁将未知提升为自由）
   - 物理执行资格（始终 eligible_for_physical_submission=False，physical_executed=None，physical_success=None）；
2. 复用公共预抓核验逻辑（连续自适应细分 + 真实 FK 中点 + 半步扫掠膨胀 + 17A 局部可信度审计）、
   18D 同口径开度离散扫描（<= 2 mm 步长）与 19D 同口径固定底盘 6 形状外部静障与自碰归因分离；
3. 持物微抬/水平抽出/货架外抬升全部采用**未裁剪持物包络（bottom_trim_m = 0.0）**进行独立 OBB 与 B2 ESDF 核验，
   显式区分微抬起离底板接触与任意穿底板，严禁允许任意穿底板，严禁把整杯代理同时当环境障碍和已持物；
4. 离线重建 execute_grasp_6dof 实际下发折线，对 4 条冻结旧 18C 预抓轨迹及全部可用 20B 新计划逐段对比航点损失、
   关节偏差、TCP 偏差，并对压缩/直线插值后的执行路径重新独立核验，绝不复用原路径通过标志。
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
EXP20_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP20_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP20_LAUNCH))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.grasp_types import (
    GraspPose6D,
    HeldObjectSpec,
    object_world_max_x,
)
from mobile_manipulator.contracts.gripper_geometry import (
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
    OFFLINE_USD_COLLIDERS_PATH,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
)
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec, _rotmat_to_wxyz
from mobile_manipulator.grasping.interface import (
    GraspObservationInput,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.kinematics.chain import get_joint_limits_rad
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, exact_aabb_sdf
from mobile_manipulator.planning.curobo.esdf_scene_adapter import _resolve_esdf_grid_for_base_pose
from mobile_manipulator.planning.curobo.xarm6_model import (
    ATTACHED_OBJECT_MAX_SPHERES,
    compute_held_object_spheres_in_link6,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    PART_NAMES,
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    evaluate_spheres_against_esdf_volume,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)


REQUIRED_SHELF_MOTION_SEGMENTS: tuple[str, ...] = (
    "free_to_pregrasp",
    "approach_linear",
    "micro_lift",
    "shelf_extract",
    "post_lift",
)


def _base_root_transform(base_pose_w: Sequence[float]) -> np.ndarray:
    bx, by, byaw = float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])
    cy, sy = math.cos(byaw), math.sin(byaw)
    return np.array(
        [
            [cy, -sy, 0.0, bx],
            [sy, cy, 0.0, by],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def check_fixed_base_external_static_separated(
    *,
    base_pose_w: Sequence[float],
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    static_clearance_m: float = 0.002,
) -> dict[str, Any]:
    """与 exp19D 严格同口径的固定底盘 6 形状外部静态 OBB 检查（与臂姿无关，绝不混入自碰）。"""
    bp = tuple(float(v) for v in base_pose_w)
    validator = UsdCollisionValidator.from_observed_scene(list(static_fixture_shapes), [])
    T_base = _base_root_transform(bp)
    static_boxes = [(str(s["path"]), world_box(s, {})) for s in validator.scene_shapes]

    min_m = float("inf")
    closest_pair: list[str] | None = None
    n_base = 0
    n_viol = 0
    for path_r, body_r, grp_r, c_loc, h_loc, _rad_r in validator._robot_meta:
        if grp_r != "base":
            continue
        n_base += 1
        box_a = (T_base[:3, :3] @ c_loc + T_base[:3, 3], T_base[:3, :3], h_loc)
        min_s = float("inf")
        best_b = None
        for path_b, box_b in static_boxes:
            sep = float(_fast_box_separation(box_a, box_b))
            if sep < min_s:
                min_s = sep
                best_b = path_b
        if min_s < min_m:
            min_m = min_s
            closest_pair = [str(path_r), str(best_b)] if best_b is not None else None
        if math.isfinite(min_s) and min_s < float(static_clearance_m):
            n_viol += 1
    if n_base != 6:
        raise RuntimeError(f"Expected 6 base shapes, got {n_base}")
    return {
        "fixed_base_pose_only": True,
        "independent_of_arm_pose": True,
        "n_base_shapes_checked": n_base,
        "n_static_fixtures_checked": len(static_boxes),
        "static_clearance_threshold_mm": round(float(static_clearance_m) * 1000.0, 3),
        "base_external_ok": bool(n_viol == 0),
        "violation_count": int(n_viol),
        "min_base_external_clearance_mm": round(min_m * 1000.0, 4) if math.isfinite(min_m) else None,
        "closest_base_external_pair": closest_pair,
    }


def _check_arm_static_self_and_held_single(
    validator: UsdCollisionValidator,
    static_boxes: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray], float]],
    base_pose_w: tuple[float, float, float],
    q_rad: np.ndarray,
    finger_gap_m: float,
    *,
    static_clearance_m: float,
    self_clearance_m: float,
    held_object: HeldObjectSpec | None = None,
    support_prefixes: tuple[str, ...] = ("/World/Scene/Table/Top", "/World/Scene/Shelf/Floor"),
) -> dict[str, Any]:
    """逐构型精确 15 轴 OBB SAT 检查：分列臂/指外部静障、机械臂自碰、未裁剪持物对非底板与对底板净空。"""
    poses = validator._robot_body_poses(base_pose_w, q_rad, finger_gap_m=finger_gap_m)
    all_r = []
    for path_r, body_r, grp_r, c_loc, h_loc, rad_r in validator._robot_meta:
        mat = poses[body_r]
        wb = (mat[:3, :3] @ c_loc + mat[:3, 3], mat[:3, :3], h_loc)
        all_r.append((path_r, body_r, grp_r, wb, rad_r))

    min_arm_ext = float("inf")
    arm_ext_pair = None
    for path_a, _, grp_a, box_a, rad_a in all_r:
        if grp_a not in ("arm", "gripper"):
            continue
        ca = box_a[0]
        for path_b, box_b, rad_b in static_boxes:
            if math.isfinite(min_arm_ext):
                d = box_b[0] - ca
                if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b >= min_arm_ext:
                    continue
            sep = _fast_box_separation(box_a, box_b)
            if sep < min_arm_ext:
                min_arm_ext = sep
                arm_ext_pair = [str(path_a), str(path_b)]

    min_self = float("inf")
    self_pair = None
    for path_a, body_a, _, box_a, rad_a in all_r:
        is_tool = body_a in ("xarm_link6", "xarm_left_finger", "xarm_right_finger")
        is_mid = body_a in ("xarm_link3", "xarm_link4", "xarm_link5")
        if not (is_tool or is_mid):
            continue
        ca = box_a[0]
        for path_b, body_b, _, box_b, rad_b in all_r:
            check_pair = (
                (is_tool and body_b in ("base_footprint", "xarm_link1", "xarm_link2", "xarm_link3"))
                or (is_mid and body_b == "base_footprint")
            )
            if not check_pair:
                continue
            d = box_b[0] - ca
            if math.isfinite(min_self) and math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b >= min_self:
                continue
            sep = _fast_box_separation(box_a, box_b)
            if sep < min_self:
                min_self = sep
                self_pair = [str(path_a), str(path_b)]

    min_held_non_support = float("inf")
    held_non_support_pair = None
    min_held_support = float("inf")
    held_support_pair = None
    if held_object is not None:
        lo = np.asarray(held_object.local_min, dtype=np.float64)
        hi = np.asarray(held_object.local_max, dtype=np.float64)
        c_loc = 0.5 * (lo + hi)
        h_loc = 0.5 * (hi - lo)
        T_obj = poses["xarm_link6"] @ held_object.T_link6_obj
        box_obj = (T_obj[:3, :3] @ c_loc + T_obj[:3, 3], T_obj[:3, :3], h_loc)
        h_path = f"/HeldObject/{held_object.name}"
        for path_b, box_b, _rad_b in static_boxes:
            sep = _fast_box_separation(box_obj, box_b)
            is_sup = any(path_b.startswith(sp) for sp in support_prefixes)
            if is_sup:
                if sep < min_held_support:
                    min_held_support = sep
                    held_support_pair = [h_path, str(path_b)]
            else:
                if sep < min_held_non_support:
                    min_held_non_support = sep
                    held_non_support_pair = [h_path, str(path_b)]

    return {
        "arm_static_ok": bool((min_arm_ext >= float(static_clearance_m)) if math.isfinite(min_arm_ext) else True),
        "min_arm_static_m": float(min_arm_ext) if math.isfinite(min_arm_ext) else 10.0,
        "closest_arm_static_pair": arm_ext_pair,
        "self_ok": bool((min_self >= float(self_clearance_m)) if math.isfinite(min_self) else True),
        "min_self_m": float(min_self) if math.isfinite(min_self) else 10.0,
        "closest_self_pair": self_pair,
        "min_held_non_support_m": float(min_held_non_support) if math.isfinite(min_held_non_support) else 10.0,
        "closest_held_non_support_pair": held_non_support_pair,
        "min_held_support_m": float(min_held_support) if math.isfinite(min_held_support) else 10.0,
        "closest_held_support_pair": held_support_pair,
        "T_link6_w": poses["xarm_link6"],
    }


def _build_continuous_samples_with_held(
    sph_model: RobotSphereKinematicsModel,
    q_traj_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    finger_gap_m: float,
    cfg: PregraspSafetyVerifierConfig,
    *,
    held_local_spheres_l6: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """连续自适应细分（复用公共 PregraspSafetyVerifierConfig 参数），同步为持物未裁剪球体构造真实 FK 中点与扫掠膨胀。"""
    q_arr = np.asarray(q_traj_rad, dtype=np.float64).reshape(-1, 6)
    n_wp = int(len(q_arr))

    def _fk_all(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        sph_w, T6 = sph_model.compute_world_spheres(q_vec, base_pose_w, finger_gap_m)
        if held_local_spheres_l6 is not None and len(held_local_spheres_l6) > 0:
            hs_w = np.empty_like(held_local_spheres_l6, dtype=np.float64)
            hs_w[:, :3] = held_local_spheres_l6[:, :3] @ T6[:3, :3].T + T6[:3, 3][None, :]
            hs_w[:, 3] = held_local_spheres_l6[:, 3]
        else:
            hs_w = None
        return sph_w, T6, hs_w

    wp_data = [_fk_all(q_arr[i]) for i in range(n_wp)]
    n_h = 0 if held_local_spheres_l6 is None else int(len(held_local_spheres_l6))
    samples: list[dict[str, Any]] = [
        {
            "sample_idx": 0,
            "seg_idx": 0,
            "is_waypoint": True,
            "waypoint_idx": 0,
            "q_rad": q_arr[0],
            "spheres_w": wp_data[0][0],
            "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
            "held_spheres_w": wp_data[0][2],
            "held_swept_pad_m": np.zeros((n_h,), dtype=np.float64) if n_h > 0 else None,
        }
    ]
    for seg_i in range(n_wp - 1):
        qa, qb = q_arr[seg_i], q_arr[seg_i + 1]
        dq = float(np.max(np.abs(qb - qa)))
        raw_disp = float(np.max(np.linalg.norm(wp_data[seg_i + 1][0][:, :3] - wp_data[seg_i][0][:, :3], axis=1)))
        if n_h > 0:
            h_disp = float(np.max(np.linalg.norm(wp_data[seg_i + 1][2][:, :3] - wp_data[seg_i][2][:, :3], axis=1)))
            raw_disp = max(raw_disp, h_disp)
        n_sub = max(
            1,
            int(math.ceil(raw_disp / float(cfg.max_sphere_step_m))),
            int(math.ceil(dq / float(cfg.max_joint_step_rad))),
        )
        prev_q, prev_sph, prev_h = qa, wp_data[seg_i][0], wp_data[seg_i][2]
        for sub_k in range(1, n_sub + 1):
            alpha = float(sub_k) / float(n_sub)
            is_end = (sub_k == n_sub)
            q_cur = qb if is_end else ((1.0 - alpha) * qa + alpha * qb)
            if is_end:
                sph_cur, _, h_cur = wp_data[seg_i + 1]
            else:
                sph_cur, _, h_cur = _fk_all(q_cur)
            q_mid = 0.5 * (prev_q + q_cur)
            sph_mid, _, h_mid = _fk_all(q_mid)
            pad_r = np.maximum(
                np.linalg.norm(sph_mid[:, :3] - prev_sph[:, :3], axis=1),
                np.linalg.norm(sph_mid[:, :3] - sph_cur[:, :3], axis=1),
            )
            pad_h = (
                np.maximum(
                    np.linalg.norm(h_mid[:, :3] - prev_h[:, :3], axis=1),
                    np.linalg.norm(h_mid[:, :3] - h_cur[:, :3], axis=1),
                )
                if n_h > 0
                else None
            )
            samples.append(
                {
                    "sample_idx": len(samples),
                    "seg_idx": seg_i,
                    "is_waypoint": False,
                    "waypoint_idx": None,
                    "q_rad": q_mid,
                    "spheres_w": sph_mid,
                    "swept_pad_m": pad_r,
                    "held_spheres_w": h_mid,
                    "held_swept_pad_m": pad_h,
                }
            )
            if is_end:
                samples.append(
                    {
                        "sample_idx": len(samples),
                        "seg_idx": seg_i,
                        "is_waypoint": True,
                        "waypoint_idx": seg_i + 1,
                        "q_rad": q_cur,
                        "spheres_w": sph_cur,
                        "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
                        "held_spheres_w": h_cur,
                        "held_swept_pad_m": np.zeros((n_h,), dtype=np.float64) if n_h > 0 else None,
                    }
                )
            prev_q, prev_sph, prev_h = q_cur, sph_cur, h_cur
    return samples


def verify_motion_segment_independent(
    *,
    stage_name: str,
    q_traj_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    finger_gap_m: float,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    static_clearance_m: float,
    self_clearance_m: float = 0.003,
    target_proxy_dict: Mapping[str, Any] | None = None,
    check_target_proxy_as_obstacle: bool = False,
    held_object: HeldObjectSpec | None = None,
    micro_lift_support_transition: bool = False,
    expected_q_start_rad: np.ndarray | None = None,
    expected_map_version_hash: str | None = None,
    base_external_static_result: Mapping[str, Any] | None = None,
    require_held_object: bool = False,
    cfg: PregraspSafetyVerifierConfig | None = None,
) -> dict[str, Any]:
    """对单个连续关节运动段执行独立未裁剪 OBB + 舒适限位 + 连续性 + B2 ESDF 全部位/持物扫掠核验。"""
    vcfg = cfg if cfg is not None else PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR)
    q_arr = np.asarray(q_traj_rad, dtype=np.float64)
    invalid_reasons: list[str] = []
    if q_arr.ndim != 2 or q_arr.shape[1] != 6 or q_arr.shape[0] < 2:
        invalid_reasons.append(f"invalid_segment_shape({q_arr.shape})")
    elif not np.isfinite(q_arr).all():
        invalid_reasons.append("nonfinite_joint_values")
    if not (math.isfinite(float(finger_gap_m)) and (PARALLEL_FINGER_MIN_GAP_M - 1e-4) <= float(finger_gap_m) <= (PARALLEL_FINGER_MAX_GAP_M + 1e-4)):
        invalid_reasons.append(f"invalid_finger_gap_m({finger_gap_m})")
    if require_held_object and held_object is None:
        invalid_reasons.append("required_held_object_missing_or_invalid")
    if expected_q_start_rad is not None and len(invalid_reasons) == 0:
        dq_cont = float(np.max(np.abs(q_arr[0] - np.asarray(expected_q_start_rad, dtype=np.float64).reshape(6))))
        if dq_cont > 1e-3:
            invalid_reasons.append(f"segment_discontinuity_start(max_diff_rad={dq_cont:.6f})")
    if expected_map_version_hash is not None and str(esdf_grid.map_version_hash()) != str(expected_map_version_hash):
        invalid_reasons.append(
            f"esdf_map_version_hash_mismatch(expected={expected_map_version_hash},actual={esdf_grid.map_version_hash()})"
        )
    try:
        _ = _resolve_esdf_grid_for_base_pose(esdf_grid, base_pose_w)
    except ValueError as exc:
        invalid_reasons.append(f"esdf_frame_or_base_pose_mismatch({exc})")
    if check_target_proxy_as_obstacle and held_object is not None:
        raise ValueError("Refusing contradictory audit: target_proxy cannot be both obstacle and held object!")

    if invalid_reasons:
        return {
            "stage_name": stage_name,
            "present": True,
            "input_valid": False,
            "input_invalid_reasons": invalid_reasons,
            "independent_geom_ok": False,
            "perception_b2_status": STATUS_INPUT_INVALID,
            "perception_status": STATUS_INPUT_INVALID,
            "overall_status": STATUS_INPUT_INVALID,
            "eligible_for_physical_submission": False,
        }

    # 构造未裁剪持物扫掠球体（bottom_trim_m = 0.0，严格全包络！）
    held_local_sph = None
    if held_object is not None:
        held_local_sph = compute_held_object_spheres_in_link6(
            held_object.local_min,
            held_object.local_max,
            held_object.T_link6_obj,
            max_spheres=ATTACHED_OBJECT_MAX_SPHERES,
            bottom_trim_m=0.0,
        ).astype(np.float64)

    samples = _build_continuous_samples_with_held(
        sph_model,
        q_arr,
        base_pose_w,
        finger_gap_m,
        vcfg,
        held_local_spheres_l6=held_local_sph,
    )

    lim_comfort = get_joint_limits_rad("comfort")
    lim_hw = get_joint_limits_rad("raw_hw_offline_diag_only")
    static_boxes = [(str(s["path"]), world_box(s, {}), float(np.linalg.norm(world_box(s, {})[2]))) for s in validator.scene_shapes]

    target_parsed = None
    if check_target_proxy_as_obstacle and target_proxy_dict is not None:
        T_t = np.asarray(target_proxy_dict["world_pose_4x4"], dtype=np.float64).reshape(4, 4)
        dims_t = np.maximum(np.asarray(target_proxy_dict["size_xyz"], dtype=np.float64).reshape(3), 0.008)
        target_parsed = (T_t[:3, 3], T_t[:3, :3], dims_t)

    parts_arr = np.array(sph_model.sphere_parts)
    part_idxs = {p: np.where(parts_arr == p)[0] for p in PART_NAMES}
    b2_part_stats = {
        p: {"total": 0, "known_free": 0, "direct_conflict": 0, "unknown_in_bounds": 0, "out_of_bounds": 0, "map_inconsistent": 0, "swept_envelope_risk": 0}
        for p in (*PART_NAMES, "held_object")
    }

    min_comfort_deg = float("inf")
    min_hw_deg = float("inf")
    comfort_viols = 0
    hw_viols = 0
    arm_static_viols = 0
    self_viols = 0
    target_proxy_viols = 0
    held_non_support_viols = 0
    held_support_penetration_viols = 0
    held_support_end_viols = 0

    min_arm_static_m = float("inf")
    closest_arm_static_pair = None
    min_self_m = float("inf")
    closest_self_pair = None
    min_target_proxy_m = float("inf")
    min_held_non_support_m = float("inf")
    closest_held_non_support_pair = None
    min_held_support_m = float("inf")
    closest_held_support_pair = None
    held_support_start_mm = None
    held_support_end_mm = None
    first_geom_conflict: dict[str, Any] | None = None
    first_b2_conflict: dict[str, Any] | None = None
    first_b2_insufficient: dict[str, Any] | None = None

    n_samples = len(samples)
    for si, samp in enumerate(samples):
        q = samp["q_rad"]
        sph_w = samp["spheres_w"]
        pad_m = samp["swept_pad_m"]
        is_last_sample = (si == n_samples - 1)

        # 1) 关节限位
        cm = np.minimum(q - lim_comfort[:, 0], lim_comfort[:, 1] - q)
        hm = np.minimum(q - lim_hw[:, 0], lim_hw[:, 1] - q)
        min_comfort_deg = min(min_comfort_deg, float(np.rad2deg(np.min(cm))))
        min_hw_deg = min(min_hw_deg, float(np.rad2deg(np.min(hm))))
        if float(np.min(hm)) < -float(vcfg.limit_tol_rad):
            hw_viols += 1
            if first_geom_conflict is None:
                first_geom_conflict = {"sample_idx": si, "category": "joint_hw_limit_violation", "min_margin_deg": round(float(np.rad2deg(np.min(hm))), 3)}
        if float(np.min(cm)) < -float(vcfg.limit_tol_rad):
            comfort_viols += 1
            if first_geom_conflict is None:
                first_geom_conflict = {"sample_idx": si, "category": "joint_comfort_limit_violation", "min_margin_deg": round(float(np.rad2deg(np.min(cm))), 3)}

        # 2) 臂/指外部静态 OBB + 机械臂自碰 OBB + 未裁剪持物 OBB
        ss = _check_arm_static_self_and_held_single(
            validator,
            static_boxes,
            base_pose_w,
            q,
            finger_gap_m,
            static_clearance_m=static_clearance_m,
            self_clearance_m=self_clearance_m,
            held_object=held_object,
        )
        if ss["min_arm_static_m"] < min_arm_static_m:
            min_arm_static_m = ss["min_arm_static_m"]
            closest_arm_static_pair = ss["closest_arm_static_pair"]
        if ss["min_self_m"] < min_self_m:
            min_self_m = ss["min_self_m"]
            closest_self_pair = ss["closest_self_pair"]

        if not ss["arm_static_ok"]:
            arm_static_viols += 1
            if first_geom_conflict is None:
                first_geom_conflict = {"sample_idx": si, "category": "arm_static_fixture_collision", "clearance_mm": round(ss["min_arm_static_m"] * 1000.0, 3), "pair": ss["closest_arm_static_pair"]}
        if not ss["self_ok"]:
            self_viols += 1
            if first_geom_conflict is None:
                first_geom_conflict = {"sample_idx": si, "category": "arm_self_collision", "clearance_mm": round(ss["min_self_m"] * 1000.0, 3), "pair": ss["closest_self_pair"]}

        if held_object is not None:
            if ss["min_held_non_support_m"] < min_held_non_support_m:
                min_held_non_support_m = ss["min_held_non_support_m"]
                closest_held_non_support_pair = ss["closest_held_non_support_pair"]
            if ss["min_held_support_m"] < min_held_support_m:
                min_held_support_m = ss["min_held_support_m"]
                closest_held_support_pair = ss["closest_held_support_pair"]
            if si == 0:
                held_support_start_mm = round(ss["min_held_support_m"] * 1000.0, 3)
            if is_last_sample:
                held_support_end_mm = round(ss["min_held_support_m"] * 1000.0, 3)

            if ss["min_held_non_support_m"] < float(static_clearance_m):
                held_non_support_viols += 1
                if first_geom_conflict is None:
                    first_geom_conflict = {"sample_idx": si, "category": "held_object_static_collision", "clearance_mm": round(ss["min_held_non_support_m"] * 1000.0, 3), "pair": ss["closest_held_non_support_pair"]}

            if micro_lift_support_transition:
                # 微抬阶段用未裁剪 OBB：严禁任意穿底板（容差 -1.0 mm 仅容许静置拟合量化误差，且末点必须 >= static_clearance_m）
                if ss["min_held_support_m"] < -0.001:
                    held_support_penetration_viols += 1
                    if first_geom_conflict is None:
                        first_geom_conflict = {"sample_idx": si, "category": "held_object_floor_penetration_in_micro_lift", "clearance_mm": round(ss["min_held_support_m"] * 1000.0, 3), "pair": ss["closest_held_support_pair"]}
                if is_last_sample and ss["min_held_support_m"] < float(static_clearance_m):
                    held_support_end_viols += 1
                    if first_geom_conflict is None:
                        first_geom_conflict = {"sample_idx": si, "category": "held_object_floor_clearance_not_achieved_at_micro_lift_end", "clearance_mm": round(ss["min_held_support_m"] * 1000.0, 3), "pair": ss["closest_held_support_pair"]}
            else:
                # shelf_extract / post_lift：全程严格执行 static_clearance_m，绝不豁免底板！
                if ss["min_held_support_m"] < float(static_clearance_m):
                    held_support_penetration_viols += 1
                    if first_geom_conflict is None:
                        first_geom_conflict = {"sample_idx": si, "category": "held_object_support_collision", "clearance_mm": round(ss["min_held_support_m"] * 1000.0, 3), "pair": ss["closest_held_support_pair"]}

        # 3) 预测目标代理障碍检查（仅 pregrasp 阶段启用）
        if target_parsed is not None:
            tc_w, tR_w, tdims = target_parsed
            rel_t = (sph_w[:, :3] - tc_w[None, :]) @ tR_w
            sd_t = exact_aabb_sdf(rel_t, (0.0, 0.0, 0.0), tdims) - (sph_w[:, 3] + pad_m)
            min_t = float(np.min(sd_t))
            min_target_proxy_m = min(min_target_proxy_m, min_t)
            if min_t < -1e-9:
                target_proxy_viols += 1
                if first_geom_conflict is None:
                    ti = int(np.argmin(sd_t))
                    first_geom_conflict = {"sample_idx": si, "category": "predicted_target_proxy_collision", "clearance_mm": round(min_t * 1000.0, 3), "part": sph_model.sphere_parts[ti], "sphere_idx": ti}

        # 4) 原始 B2 ESDF 全机器人 170 球核验
        ev = evaluate_spheres_against_esdf_volume(
            esdf_grid, sph_w[:, :3], sph_w[:, 3], swept_pad_m=pad_m, credibility_audit=cred_audit
        )
        for p, idxs in part_idxs.items():
            st = b2_part_stats[p]
            st["total"] += int(len(idxs))
            st["known_free"] += int(ev["vol_known_free"][idxs].sum())
            st["direct_conflict"] += int(ev["vol_direct_overlap"][idxs].sum())
            st["unknown_in_bounds"] += int(ev["vol_unknown_in_bounds"][idxs].sum())
            st["out_of_bounds"] += int(ev["vol_out_of_bounds"][idxs].sum())
            st["map_inconsistent"] += int(ev["vol_map_inconsistent"][idxs].sum())
            st["swept_envelope_risk"] += int(ev["vol_swept_envelope_risk"][idxs].sum())
        if ev["vol_direct_overlap"].any() and first_b2_conflict is None:
            ci = int(np.nonzero(ev["vol_direct_overlap"])[0][0])
            first_b2_conflict = {
                "sample_idx": si,
                "part": sph_model.sphere_parts[ci],
                "link": sph_model.sphere_link_names[ci],
                "sphere_idx": ci,
                "world_pos_m": [round(float(v), 5) for v in sph_w[ci, :3]],
                "source": ev["collision_evidence_source"][ci],
                "min_raw_esdf_mm": round(float(ev["vol_min_raw_esdf_m"][ci]) * 1000.0, 3) if math.isfinite(float(ev["vol_min_raw_esdf_m"][ci])) else None,
            }
        if first_b2_insufficient is None:
            tz_idx = np.concatenate([part_idxs["fingers"], part_idxs["wrist"]])
            tz_bad = tz_idx[~ev["vol_known_free"][tz_idx]]
            if len(tz_bad) > 0:
                bi = int(tz_bad[0])
                first_b2_insufficient = {
                    "sample_idx": si,
                    "part": sph_model.sphere_parts[bi],
                    "link": sph_model.sphere_link_names[bi],
                    "sphere_idx": bi,
                    "unknown": bool(ev["vol_unknown_in_bounds"][bi]),
                    "inconsistent": bool(ev["vol_map_inconsistent"][bi]),
                    "swept_risk": bool(ev["vol_swept_envelope_risk"][bi]),
                    "oob": bool(ev["vol_out_of_bounds"][bi]),
                }

        # 5) 原始 B2 ESDF 持物未裁剪扫掠球核验（微抬/抽出/外抬阶段）
        if samp["held_spheres_w"] is not None:
            hs_w = samp["held_spheres_w"]
            hp_m = samp["held_swept_pad_m"]
            ev_h = evaluate_spheres_against_esdf_volume(
                esdf_grid, hs_w[:, :3], hs_w[:, 3], swept_pad_m=hp_m, credibility_audit=cred_audit
            )
            sh = b2_part_stats["held_object"]
            sh["total"] += int(len(hs_w))
            sh["known_free"] += int(ev_h["vol_known_free"].sum())
            sh["direct_conflict"] += int(ev_h["vol_direct_overlap"].sum())
            sh["unknown_in_bounds"] += int(ev_h["vol_unknown_in_bounds"].sum())
            sh["out_of_bounds"] += int(ev_h["vol_out_of_bounds"].sum())
            sh["map_inconsistent"] += int(ev_h["vol_map_inconsistent"].sum())
            sh["swept_envelope_risk"] += int(ev_h["vol_swept_envelope_risk"].sum())
            if ev_h["vol_direct_overlap"].any() and first_b2_conflict is None:
                hi = int(np.nonzero(ev_h["vol_direct_overlap"])[0][0])
                first_b2_conflict = {
                    "sample_idx": si,
                    "part": "held_object",
                    "link": f"held:{held_object.name}",
                    "sphere_idx": hi,
                    "world_pos_m": [round(float(v), 5) for v in hs_w[hi, :3]],
                    "source": ev_h["collision_evidence_source"][hi],
                    "min_raw_esdf_mm": round(float(ev_h["vol_min_raw_esdf_m"][hi]) * 1000.0, 3) if math.isfinite(float(ev_h["vol_min_raw_esdf_m"][hi])) else None,
                }

    base_ext_ok = True if base_external_static_result is None else bool(base_external_static_result["base_external_ok"])
    if not base_ext_ok and first_geom_conflict is None:
        first_geom_conflict = {
            "sample_idx": 0,
            "category": "base_external_static_collision",
            "clearance_mm": base_external_static_result["min_base_external_clearance_mm"],
            "pair": base_external_static_result["closest_base_external_pair"],
        }

    geom_ok = bool(
        base_ext_ok
        and comfort_viols == 0
        and hw_viols == 0
        and arm_static_viols == 0
        and self_viols == 0
        and target_proxy_viols == 0
        and held_non_support_viols == 0
        and held_support_penetration_viols == 0
        and held_support_end_viols == 0
    )

    any_b2_conflict = any(b2_part_stats[p]["direct_conflict"] > 0 for p in b2_part_stats)
    any_b2_gap = any(
        (b2_part_stats[p]["unknown_in_bounds"] > 0)
        or (b2_part_stats[p]["out_of_bounds"] > 0)
        or (b2_part_stats[p]["map_inconsistent"] > 0)
        or (b2_part_stats[p]["swept_envelope_risk"] > 0)
        for p in b2_part_stats
    )
    if any_b2_conflict:
        b2_status = STATUS_CONFIRMED_CONFLICT
    elif any_b2_gap:
        b2_status = STATUS_INSUFFICIENT_EVIDENCE
    else:
        b2_status = STATUS_LIMITED_OFFLINE_PASS

    if (not geom_ok) or any_b2_conflict:
        overall = STATUS_CONFIRMED_CONFLICT
    elif any_b2_gap:
        overall = STATUS_INSUFFICIENT_EVIDENCE
    else:
        overall = STATUS_LIMITED_OFFLINE_PASS

    return {
        "stage_name": stage_name,
        "present": True,
        "input_valid": True,
        "n_waypoints": int(len(q_arr)),
        "n_continuous_samples": int(n_samples),
        "finger_gap_mm": round(float(finger_gap_m) * 1000.0, 3),
        "thresholds_mm": {
            "static_clearance_mm": round(float(static_clearance_m) * 1000.0, 3),
            "self_clearance_mm": round(float(self_clearance_m) * 1000.0, 3),
            "micro_lift_support_transition_mode": bool(micro_lift_support_transition),
            "held_object_untrimmed_bottom_trim_mm": 0.0 if held_object is not None else None,
        },
        "independent_geom_ok": geom_ok,
        "perception_b2_status": b2_status,
        "overall_status": overall,
        "eligible_for_physical_submission": False,
        "limits": {
            "min_comfort_margin_deg": round(min_comfort_deg, 3),
            "min_hw_margin_deg": round(min_hw_deg, 3),
            "comfort_violations": int(comfort_viols),
            "hw_violations": int(hw_viols),
        },
        "clearances_and_closest_pairs": {
            "base_external_static_ok": base_ext_ok,
            "min_arm_static_mm": round(min_arm_static_m * 1000.0, 3) if math.isfinite(min_arm_static_m) else None,
            "closest_arm_static_pair": closest_arm_static_pair,
            "arm_static_violations": int(arm_static_viols),
            "min_self_mm": round(min_self_m * 1000.0, 3) if math.isfinite(min_self_m) else None,
            "closest_self_pair": closest_self_pair,
            "self_violations": int(self_viols),
            "min_target_proxy_mm": round(min_target_proxy_m * 1000.0, 3) if (target_parsed is not None and math.isfinite(min_target_proxy_m)) else None,
            "target_proxy_violations": int(target_proxy_viols),
            "min_held_non_support_mm": round(min_held_non_support_m * 1000.0, 3) if (held_object is not None and math.isfinite(min_held_non_support_m)) else None,
            "closest_held_non_support_pair": closest_held_non_support_pair,
            "held_non_support_violations": int(held_non_support_viols),
            "min_held_support_mm": round(min_held_support_m * 1000.0, 3) if (held_object is not None and math.isfinite(min_held_support_m)) else None,
            "closest_held_support_pair": closest_held_support_pair,
            "held_support_start_mm": held_support_start_mm,
            "held_support_end_mm": held_support_end_mm,
            "held_support_penetration_violations": int(held_support_penetration_viols),
            "held_support_end_violations": int(held_support_end_viols),
        },
        "b2_esdf_by_part": b2_part_stats,
        "first_geom_conflict": first_geom_conflict,
        "first_b2_conflict": first_b2_conflict,
        "first_b2_task_zone_insufficient": first_b2_insufficient,
    }


def verify_discrete_opening_stage(
    *,
    stage_name: str,
    q_fixed_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    opening_curve_mm: np.ndarray,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    static_clearance_m: float,
    target_proxy_dict: Mapping[str, Any] | None = None,
    check_target_proxy_as_obstacle: bool = False,
    check_closing_sweep_envelope: bool = False,
    expected_start_mm: float | None = None,
    expected_end_mm: float | None = None,
    expected_direction: str | None = None,
    expected_map_version_hash: str | None = None,
    endpoint_tol_mm: float = 0.5,
) -> dict[str, Any]:
    """核验 0_pre_opening_transition 或 3_closing_sweep 离散开度曲线（步长 <= 2 mm，强制校验端点、方向、机械范围与地图绑定）。"""
    invalid_reasons: list[str] = []
    q_arr = np.asarray(q_fixed_rad, dtype=np.float64).reshape(-1)
    if q_arr.shape != (6,) or not np.isfinite(q_arr).all():
        invalid_reasons.append(f"invalid_fixed_q(shape={q_arr.shape})")
    bp_arr = np.asarray(base_pose_w, dtype=np.float64).reshape(-1)
    if bp_arr.shape != (3,) or not np.isfinite(bp_arr).all():
        invalid_reasons.append(f"invalid_base_pose_w(shape={bp_arr.shape})")
    if expected_map_version_hash is not None and str(esdf_grid.map_version_hash()) != str(expected_map_version_hash):
        invalid_reasons.append(
            f"esdf_map_version_hash_mismatch(expected={expected_map_version_hash},actual={esdf_grid.map_version_hash()})"
        )
    try:
        _ = _resolve_esdf_grid_for_base_pose(esdf_grid, base_pose_w)
    except ValueError as exc:
        invalid_reasons.append(f"esdf_frame_or_base_pose_mismatch({exc})")

    gaps_mm = np.asarray(opening_curve_mm, dtype=np.float64).reshape(-1)
    min_mech_mm = float(PARALLEL_FINGER_MIN_GAP_M) * 1000.0
    max_mech_mm = float(PARALLEL_FINGER_MAX_GAP_M) * 1000.0
    step_mm = float("nan")
    if len(gaps_mm) < 2:
        invalid_reasons.append(f"opening_curve_too_short(len={len(gaps_mm)})")
    elif not np.isfinite(gaps_mm).all():
        invalid_reasons.append("opening_curve_nonfinite")
    else:
        if float(np.min(gaps_mm)) < min_mech_mm - 1e-3 or float(np.max(gaps_mm)) > max_mech_mm + 1e-3:
            invalid_reasons.append(
                f"opening_curve_out_of_mechanical_range(min={float(np.min(gaps_mm)):.3f},max={float(np.max(gaps_mm)):.3f},range=[{min_mech_mm:.1f},{max_mech_mm:.1f}])"
            )
        diffs = np.diff(gaps_mm)
        step_mm = float(np.max(np.abs(diffs)))
        if step_mm > 2.0 + 1e-6:
            invalid_reasons.append(f"opening_curve_step_exceeds_2mm(max_step_mm={step_mm:.4f})")
        if expected_start_mm is not None and abs(float(gaps_mm[0]) - float(expected_start_mm)) > float(endpoint_tol_mm):
            invalid_reasons.append(
                f"opening_curve_start_mismatch(actual={float(gaps_mm[0]):.3f}mm,expected={float(expected_start_mm):.3f}mm)"
            )
        if expected_end_mm is not None and abs(float(gaps_mm[-1]) - float(expected_end_mm)) > float(endpoint_tol_mm):
            invalid_reasons.append(
                f"opening_curve_end_mismatch(actual={float(gaps_mm[-1]):.3f}mm,expected={float(expected_end_mm):.3f}mm)"
            )
        if expected_direction == "closing":
            if float(gaps_mm[0] - gaps_mm[-1]) <= 1.0:
                invalid_reasons.append(
                    f"closing_curve_did_not_close(start={float(gaps_mm[0]):.3f}mm,end={float(gaps_mm[-1]):.3f}mm)"
                )
            if bool(np.any(diffs > 1e-4)):
                invalid_reasons.append(
                    f"closing_curve_non_monotonic_closing(max_positive_diff_mm={float(np.max(diffs)):.4f})"
                )
        elif expected_direction == "opening":
            if float(gaps_mm[-1] - gaps_mm[0]) <= 1.0:
                invalid_reasons.append(
                    f"opening_curve_did_not_open(start={float(gaps_mm[0]):.3f}mm,end={float(gaps_mm[-1]):.3f}mm)"
                )
            if bool(np.any(diffs < -1e-4)):
                invalid_reasons.append(
                    f"opening_curve_non_monotonic_opening(min_negative_diff_mm={float(np.min(diffs)):.4f})"
                )
        elif expected_direction == "monotonic":
            if float(gaps_mm[0]) > float(gaps_mm[-1]) + 1e-4 and bool(np.any(diffs > 1e-4)):
                invalid_reasons.append(
                    f"opening_curve_non_monotonic_decreasing(max_positive_diff_mm={float(np.max(diffs)):.4f})"
                )
            elif float(gaps_mm[-1]) > float(gaps_mm[0]) + 1e-4 and bool(np.any(diffs < -1e-4)):
                invalid_reasons.append(
                    f"opening_curve_non_monotonic_increasing(min_negative_diff_mm={float(np.min(diffs)):.4f})"
                )

    if invalid_reasons:
        return {
            "stage_name": stage_name,
            "present": True,
            "input_valid": False,
            "input_invalid_reasons": invalid_reasons,
            "start_opening_mm": round(float(gaps_mm[0]), 4) if len(gaps_mm) >= 1 and math.isfinite(float(gaps_mm[0])) else None,
            "end_opening_mm": round(float(gaps_mm[-1]), 4) if len(gaps_mm) >= 1 and math.isfinite(float(gaps_mm[-1])) else None,
            "n_discrete_samples": int(len(gaps_mm)),
            "max_step_mm": round(step_mm, 4) if math.isfinite(step_mm) else None,
            "independent_geom_ok": False,
            "perception_b2_status": STATUS_INPUT_INVALID,
            "perception_status": STATUS_INPUT_INVALID,
            "overall_status": STATUS_INPUT_INVALID,
            "eligible_for_physical_submission": False,
        }

    parts_arr = np.array(sph_model.sphere_parts)
    f_idx = np.where(parts_arr == "fingers")[0]
    T_t, dims_t = None, None
    if check_target_proxy_as_obstacle and target_proxy_dict is not None:
        T_t = np.asarray(target_proxy_dict["world_pose_4x4"], dtype=np.float64).reshape(4, 4)
        dims_t = np.maximum(np.asarray(target_proxy_dict["size_xyz"], dtype=np.float64).reshape(3), 0.008)

    min_static_mm = float("inf")
    min_self_mm = float("inf")
    min_tgt_mm = float("inf")
    geom_viols = 0
    b2_totals = {"total": 0, "known_free": 0, "direct_conflict": 0, "unknown_in_bounds": 0, "out_of_bounds": 0, "map_inconsistent": 0, "swept_envelope_risk": 0}
    free_range = [999, -1]

    for gap_mm in gaps_mm.tolist():
        gap_m = float(gap_mm) / 1000.0
        res = validator.check_path(
            q_fixed_rad,
            q_fixed_rad,
            base_pose_w,
            {},
            stage=f"exp20c_{stage_name}",
            check_groups=("gripper",),
            external_clearance_m=float(static_clearance_m),
            self_clearance_m=0.003,
            finger_gap_m=gap_m,
        )
        min_static_mm = min(min_static_mm, float(res.min_external_clearance_m) * 1000.0)
        min_self_mm = min(min_self_mm, float(res.min_self_clearance_m) * 1000.0)
        if not res.valid:
            geom_viols += 1

        sph_w, _ = sph_model.compute_world_spheres(q_fixed_rad, base_pose_w, gap_m)
        f_sph = sph_w[f_idx]
        if T_t is not None and dims_t is not None:
            rel = (f_sph[:, :3] - T_t[:3, 3][None, :]) @ T_t[:3, :3]
            mt = float(np.min(exact_aabb_sdf(rel, (0.0, 0.0, 0.0), dims_t) - f_sph[:, 3]) * 1000.0)
            min_tgt_mm = min(min_tgt_mm, mt)
            if mt < -1e-6:
                geom_viols += 1

        ev = evaluate_spheres_against_esdf_volume(
            esdf_grid, f_sph[:, :3], f_sph[:, 3], swept_pad_m=0.0, credibility_audit=cred_audit
        )
        nf = int(ev["vol_known_free"].sum())
        free_range[0] = min(free_range[0], nf)
        free_range[1] = max(free_range[1], nf)
        b2_totals["total"] += int(len(f_idx))
        b2_totals["known_free"] += nf
        b2_totals["direct_conflict"] += int(ev["vol_direct_overlap"].sum())
        b2_totals["unknown_in_bounds"] += int(ev["vol_unknown_in_bounds"].sum())
        b2_totals["out_of_bounds"] += int(ev["vol_out_of_bounds"].sum())
        b2_totals["map_inconsistent"] += int(ev["vol_map_inconsistent"].sum())
        b2_totals["swept_envelope_risk"] += int(ev["vol_swept_envelope_risk"].sum())

    closing_env = None
    if check_closing_sweep_envelope:
        cv = validator.check_gripper_closing_sweep(
            q_fixed_rad,
            base_pose_w,
            {},
            pregrasp_opening_m=float(gaps_mm[0]) / 1000.0,
            external_clearance_m=float(static_clearance_m),
            stage="exp20c_closing_sweep_envelope",
        )
        closing_env = {
            "valid": bool(cv.valid),
            "min_external_clearance_mm": round(float(cv.min_external_clearance_m) * 1000.0, 3),
            "closest_external_pair": list(cv.closest_external_pair) if cv.closest_external_pair else None,
            "reason": str(cv.reason),
        }
        if not cv.valid:
            geom_viols += 1

    geom_ok = bool(geom_viols == 0)
    if b2_totals["direct_conflict"] > 0:
        b2_st = STATUS_CONFIRMED_CONFLICT
    elif b2_totals["unknown_in_bounds"] > 0 or b2_totals["out_of_bounds"] > 0 or b2_totals["map_inconsistent"] > 0:
        b2_st = STATUS_INSUFFICIENT_EVIDENCE
    else:
        b2_st = STATUS_LIMITED_OFFLINE_PASS
    overall = STATUS_CONFIRMED_CONFLICT if (not geom_ok or b2_st == STATUS_CONFIRMED_CONFLICT) else b2_st

    return {
        "stage_name": stage_name,
        "present": True,
        "input_valid": True,
        "start_opening_mm": round(float(gaps_mm[0]), 4),
        "end_opening_mm": round(float(gaps_mm[-1]), 4),
        "n_discrete_samples": int(len(gaps_mm)),
        "max_step_mm": round(step_mm, 4),
        "independent_geom_ok": geom_ok,
        "perception_b2_status": b2_st,
        "overall_status": overall,
        "eligible_for_physical_submission": False,
        "min_gripper_static_mm": round(min_static_mm, 3),
        "min_gripper_self_mm": round(min_self_mm, 3),
        "min_target_proxy_mm": round(min_tgt_mm, 3) if (check_target_proxy_as_obstacle and math.isfinite(min_tgt_mm)) else None,
        "closing_sweep_envelope": closing_env,
        "fingers_free_range_per_sample": free_range,
        "b2_esdf_fingers": b2_totals,
        "unverified_continuous_interval_note": (
            f"离散扫描步长 {step_mm:.2f} mm (<=2.0 mm)，未构造相邻开度间连续扫掠包络，"
            "且未建模真实物理接触力、摩擦、物体微滑移与夹爪机械背隙。"
        ),
    }


def build_executor_dispatched_polyline(
    dense_q: np.ndarray,
    *,
    mode: str,
    extract_downsample_step_rad: float = 0.06,
) -> np.ndarray:
    """按 CuRoboGraspPlanResult.to_trajectory_plan_compatible() 与 execute_grasp_6dof 语义重建实际下发航点序列。"""
    arr = np.asarray(dense_q, dtype=np.float64).reshape(-1, 6)
    if len(arr) < 2:
        return arr.copy()
    if mode == "pregrasp_transit_2seg":
        # to_trajectory_plan_compatible (grasp_planner.py L178-181) + execute_grasp_6dof (L351, L356):
        # q_start -> q_transit (dense[len//2]) -> q_pregrasp (dense[-1])
        mid = len(arr) // 2
        return np.vstack([arr[0], arr[mid], arr[-1]])
    if mode == "single_linear_endpoints":
        # execute_grasp_6dof 对 approach / micro_lift / post_lift 仅下发单个终点 q_target
        return np.vstack([arr[0], arr[-1]])
    if mode == "extract_downsampled_006":
        # to_trajectory_plan_compatible (grasp_planner.py L197): _downsample_waypoints(..., max_step_rad=0.06)
        out = [arr[0].copy()]
        for i in range(1, len(arr) - 1):
            if float(np.max(np.abs(arr[i] - out[-1]))) >= float(extract_downsample_step_rad):
                out.append(arr[i].copy())
        if float(np.max(np.abs(arr[-1] - out[-1]))) > 1e-6:
            out.append(arr[-1].copy())
        return np.vstack(out)
    raise ValueError(f"Unknown executor dispatch mode: {mode!r}")


def _min_distance_point_to_polyline(pts: np.ndarray, poly: np.ndarray) -> tuple[float, float, np.ndarray]:
    """计算 pts 中每个点到关节折线 poly 的最近点，返回 (最大 L2 向量距, 最大单轴距, 最近点数组)。"""
    n_p = len(pts)
    best_sq = np.full((n_p,), np.inf, dtype=np.float64)
    best_proj = np.zeros_like(pts)
    for i in range(len(poly) - 1):
        a = poly[i]
        b = poly[i + 1]
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        if ab_sq < 1e-18:
            t = np.zeros((n_p,), dtype=np.float64)
        else:
            t = np.clip(((pts - a[None, :]) @ ab) / ab_sq, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        d_sq = np.sum((pts - proj) ** 2, axis=1)
        better = d_sq < best_sq
        best_sq[better] = d_sq[better]
        best_proj[better] = proj[better]
    max_l2 = float(np.sqrt(np.max(best_sq)))
    max_inf = float(np.max(np.abs(pts - best_proj)))
    return max_l2, max_inf, best_proj


def compare_dense_vs_executor_dispatched_segment(
    *,
    label: str,
    dense_q: np.ndarray,
    dispatch_mode: str,
    base_pose_w: tuple[float, float, float],
    finger_gap_m: float,
    tcp_offset_z_m: float,
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    static_clearance_m: float,
    target_proxy_dict: Mapping[str, Any] | None = None,
    check_target_proxy_as_obstacle: bool = False,
    held_object: HeldObjectSpec | None = None,
    micro_lift_support_transition: bool = False,
    base_external_static_result: Mapping[str, Any] | None = None,
    precomputed_dense_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """比较稠密规划段与执行器实际下发折线的航点损失、关节偏差、TCP 偏差，并对下发折线重新独立核验。"""
    arr = np.asarray(dense_q, dtype=np.float64).reshape(-1, 6)
    dispatched_q = build_executor_dispatched_polyline(arr, mode=dispatch_mode)

    max_l2_rad, max_inf_rad, nearest_q = _min_distance_point_to_polyline(arr, dispatched_q)

    # 逐航点计算原航点与折线最近点之间的 TCP 位置偏差 (mm) 与姿态偏差 (deg)
    max_tcp_pos_mm = 0.0
    max_tcp_rot_deg = 0.0
    for q_orig, q_near in zip(arr, nearest_q):
        T_o = validator.link6_world_pose(base_pose_w, q_orig)
        T_n = validator.link6_world_pose(base_pose_w, q_near)
        tcp_o = T_o[:3, 3] + T_o[:3, 2] * float(tcp_offset_z_m)
        tcp_n = T_n[:3, 3] + T_n[:3, 2] * float(tcp_offset_z_m)
        max_tcp_pos_mm = max(max_tcp_pos_mm, float(np.linalg.norm(tcp_o - tcp_n) * 1000.0))
        max_tcp_rot_deg = max(max_tcp_rot_deg, float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(T_o[:3, :3] @ T_n[:3, :3].T)))))

    dense_audit = (
        dict(precomputed_dense_audit)
        if precomputed_dense_audit is not None
        else verify_motion_segment_independent(
            stage_name=f"{label}_dense",
            q_traj_rad=arr,
            base_pose_w=base_pose_w,
            finger_gap_m=finger_gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=static_clearance_m,
            target_proxy_dict=target_proxy_dict,
            check_target_proxy_as_obstacle=check_target_proxy_as_obstacle,
            held_object=held_object,
            micro_lift_support_transition=micro_lift_support_transition,
            base_external_static_result=base_external_static_result,
        )
    )
    # 严禁复用原路径通过标志：对压缩/插值后的实际下发折线重新独立跑全量核验！
    dispatched_audit = verify_motion_segment_independent(
        stage_name=f"{label}_dispatched",
        q_traj_rad=dispatched_q,
        base_pose_w=base_pose_w,
        finger_gap_m=finger_gap_m,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=static_clearance_m,
        target_proxy_dict=target_proxy_dict,
        check_target_proxy_as_obstacle=check_target_proxy_as_obstacle,
        held_object=held_object,
        micro_lift_support_transition=micro_lift_support_transition,
        base_external_static_result=base_external_static_result,
    )

    n_orig = int(len(arr))
    n_disp = int(len(dispatched_q))
    loss_n = max(0, n_orig - n_disp)
    return {
        "label": label,
        "dispatch_mode": dispatch_mode,
        "original_waypoints": n_orig,
        "dispatched_waypoints": n_disp,
        "waypoints_lost": loss_n,
        "waypoints_lost_ratio": round(float(loss_n) / max(1, n_orig), 4),
        "max_joint_vec_dist_rad": round(max_l2_rad, 6),
        "max_single_joint_diff_deg": round(float(math.degrees(max_inf_rad)), 4),
        "max_tcp_pos_dev_mm": round(max_tcp_pos_mm, 4),
        "max_tcp_rot_dev_deg": round(max_tcp_rot_deg, 4),
        "representation_equivalent": bool(loss_n == 0 and max_l2_rad < 1e-6),
        "dense_independent_geom_ok": bool(dense_audit["independent_geom_ok"]),
        "dispatched_independent_geom_ok": bool(dispatched_audit["independent_geom_ok"]),
        "dense_overall_status": str(dense_audit["overall_status"]),
        "dispatched_overall_status": str(dispatched_audit["overall_status"]),
        "geom_verdict_changed": bool(dense_audit["independent_geom_ok"] != dispatched_audit["independent_geom_ok"]),
        "overall_verdict_changed": bool(dense_audit["overall_status"] != dispatched_audit["overall_status"]),
        "dense_min_arm_static_mm": dense_audit["clearances_and_closest_pairs"]["min_arm_static_mm"],
        "dispatched_min_arm_static_mm": dispatched_audit["clearances_and_closest_pairs"]["min_arm_static_mm"],
        "dense_min_target_proxy_mm": dense_audit["clearances_and_closest_pairs"]["min_target_proxy_mm"],
        "dispatched_min_target_proxy_mm": dispatched_audit["clearances_and_closest_pairs"]["min_target_proxy_mm"],
        "dispatched_first_geom_conflict": dispatched_audit["first_geom_conflict"],
    }


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_rigid_se3(T: np.ndarray) -> tuple[bool, str]:
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4):
        return False, f"invalid_shape({arr.shape})"
    if not np.isfinite(arr).all():
        return False, "nonfinite_entries"
    bot_err = float(np.max(np.abs(arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    if bot_err > 1e-5:
        return False, f"invalid_bottom_row(max_err={bot_err:.2e})"
    R = arr[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    if ortho_err > 1e-4 or det_err > 1e-4:
        return False, f"non_orthonormal_rotation(ortho_err={ortho_err:.2e},det_err={det_err:.2e})"
    return True, "ok"


def validate_plan_binding_and_semantics_20d(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    grasp: GraspPose6D,
    obs_corrected: GraspObservationInput | None = None,
    target_spec,
    target_T: np.ndarray,
    target_proxy_dict: Mapping[str, Any],
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float = PARALLEL_FINGER_MAX_GAP_M,
    allowed_flips: Sequence[bool] | None = None,
    verify_file_sha256: bool = True,
) -> dict[str, Any]:
    """exp20D 前置绑定与语义守门：严格区分文件摘要不符与重算摘要后内容仍不合法两种情形。"""
    file_hash_errors: list[str] = []
    content_errors: list[str] = []

    if not plan_npz_path.is_file():
        return {
            "valid": False,
            "file_hash_valid": False,
            "content_valid": False,
            "file_hash_errors": [f"plan_npz_not_found({plan_npz_path})"],
            "content_errors": ["plan_npz_not_found"],
            "all_reasons": [f"plan_npz_not_found({plan_npz_path})"],
            "held_required": False,
            "held_binding_state": "missing_file",
            "held_spec": None,
            "loaded": None,
        }

    actual_sha = _sha256_path(plan_npz_path)
    expected_sha = plan_record.get("plan_npz_sha256")
    if verify_file_sha256:
        if not expected_sha:
            file_hash_errors.append("missing_expected_plan_npz_sha256_in_plan_record")
        elif str(expected_sha) != actual_sha:
            file_hash_errors.append(
                f"plan_npz_sha256_mismatch(expected={expected_sha},actual={actual_sha})"
            )

    with np.load(plan_npz_path, allow_pickle=False) as z:
        z_files = set(z.files)
        raw_arrays = {k: np.asarray(z[k]) for k in z.files}

    req_npz_keys = (
        "plan_record_json",
        "q_start_rad",
        "base_pose_w",
        "opening_curve_pre_mm",
        "opening_curve_close_mm",
        "held_T_link6_obj",
        "held_local_min_m",
        "held_local_max_m",
    )
    for rk in req_npz_keys:
        if rk not in z_files:
            content_errors.append(f"missing_required_npz_key({rk})")

    emb_rec: dict[str, Any] = {}
    if "plan_record_json" in raw_arrays:
        try:
            emb_val = json.loads(str(raw_arrays["plan_record_json"].item() if raw_arrays["plan_record_json"].ndim == 0 else raw_arrays["plan_record_json"]))
            if not isinstance(emb_val, dict):
                content_errors.append("embedded_plan_record_json_not_dict")
            else:
                emb_rec = emb_val
        except Exception as exc:
            content_errors.append(f"invalid_embedded_plan_record_json({exc})")

    # 1) 归属、候选、名次、翻转、货架退出模式与地图版本绑定
    for fld in ("group_key", "candidate_id", "prefilter_rank", "selected_flip_180", "map_key", "map_version_hash"):
        if fld in plan_record and fld in emb_rec and plan_record[fld] != emb_rec[fld]:
            content_errors.append(
                f"record_vs_npz_mismatch({fld}:record={plan_record[fld]!r},npz={emb_rec[fld]!r})"
            )

    expected_map_hash = plan_record.get("map_version_hash") or emb_rec.get("map_version_hash")
    actual_map_hash = str(esdf_grid.map_version_hash())
    if not expected_map_hash:
        content_errors.append("missing_map_version_hash_in_plan_record")
    elif str(expected_map_hash) != actual_map_hash:
        content_errors.append(
            f"map_version_hash_mismatch(plan={expected_map_hash},esdf_grid={actual_map_hash})"
        )
    try:
        _ = _resolve_esdf_grid_for_base_pose(esdf_grid, f1_base_pose)
    except ValueError as exc:
        content_errors.append(f"esdf_frame_or_base_pose_mismatch({exc})")

    sel_flip = plan_record.get("selected_flip_180")
    if sel_flip is None:
        content_errors.append("missing_selected_flip_180")
    else:
        if allowed_flips is not None:
            af_tuple = tuple(bool(x) for x in allowed_flips)
            if bool(sel_flip) not in af_tuple:
                content_errors.append(
                    f"selected_flip_not_in_allowed_flips(selected={bool(sel_flip)},allowed={af_tuple})"
                )
        elif obs_corrected is not None:
            oc_af = check_adapted_grasp_online_collisions(grasp, obs_corrected)
            af_tuple = tuple(bool(x) for x in oc_af.get("allowed_flips", ()))
            if bool(sel_flip) not in af_tuple:
                content_errors.append(
                    f"selected_flip_not_in_derived_allowed_flips(selected={bool(sel_flip)},allowed={af_tuple})"
                )

    if str(grasp.retract_mode) != "shelf_extract":
        content_errors.append(f"invalid_grasp_retract_mode({grasp.retract_mode!r},expected='shelf_extract')")
    if abs(float(grasp.shelf_front_edge_x) - 0.90) > 1e-6:
        content_errors.append(f"invalid_shelf_front_edge_x({float(grasp.shelf_front_edge_x):.6f},expected=0.90)")

    # 2) F1 实测起点与底盘位姿绑定
    if "q_start_rad" in raw_arrays:
        q_npz = np.asarray(raw_arrays["q_start_rad"], dtype=np.float64).reshape(-1)
        if q_npz.shape != (6,) or not np.isfinite(q_npz).all():
            content_errors.append(f"invalid_npz_q_start_rad(shape={q_npz.shape})")
        else:
            dq0 = float(np.max(np.abs(q_npz - np.asarray(f1_q_actual, dtype=np.float64).reshape(6))))
            if dq0 > 1e-4:
                content_errors.append(f"npz_q_start_mismatch_f1(max_diff_rad={dq0:.6f})")
    if "base_pose_w" in raw_arrays:
        bp_npz = np.asarray(raw_arrays["base_pose_w"], dtype=np.float64).reshape(-1)
        if bp_npz.shape != (3,) or not np.isfinite(bp_npz).all():
            content_errors.append(f"invalid_npz_base_pose_w(shape={bp_npz.shape})")
        else:
            dbp = float(np.max(np.abs(bp_npz - np.asarray(f1_base_pose, dtype=np.float64).reshape(3))))
            if dbp > 1e-4:
                content_errors.append(f"npz_base_pose_mismatch_f1(max_diff={dbp:.6f})")

    # 3) 跨候选交叉核对（开度元数据 + FK 目标位置对账）
    pre_gap_mm = float(grasp.resolved_pregrasp_opening_m()) * 1000.0
    grasp_gap_mm = float(grasp.grasp_width_m) * 1000.0
    f1_open_mm = float(f1_opening_m) * 1000.0
    for src_tag, rdict in (("record", plan_record), ("npz", emb_rec)):
        om = rdict.get("opening_curves_meta")
        if isinstance(om, Mapping):
            if "pregrasp_opening_mm" in om and abs(float(om["pregrasp_opening_mm"]) - pre_gap_mm) > 0.5:
                content_errors.append(
                    f"cross_candidate_pregrasp_opening_mismatch({src_tag}={float(om['pregrasp_opening_mm']):.3f},grasp={pre_gap_mm:.3f})"
                )
            if "grasp_width_mm" in om and abs(float(om["grasp_width_mm"]) - grasp_gap_mm) > 0.5:
                content_errors.append(
                    f"cross_candidate_grasp_width_mismatch({src_tag}={float(om['grasp_width_mm']):.3f},grasp={grasp_gap_mm:.3f})"
                )
        fk_t = rdict.get("stage_fk_targets")
        if isinstance(fk_t, Mapping) and "approach_linear" in fk_t:
            p_rec = np.asarray(fk_t["approach_linear"]["eef_pos_w"], dtype=np.float64).reshape(3)
            app_u = np.asarray(grasp.approach_dir_w, dtype=np.float64).reshape(3)
            app_u = app_u / max(float(np.linalg.norm(app_u)), 1e-12)
            p_gr = np.asarray(grasp.grasp_center_w, dtype=np.float64).reshape(3) - app_u * float(grasp.tcp_offset_z_m)
            dp_mm = float(np.linalg.norm(p_rec - p_gr) * 1000.0)
            if dp_mm > 2.0:
                content_errors.append(
                    f"cross_candidate_approach_target_mismatch({src_tag}_pos_err={dp_mm:.3f}mm)"
                )

    # 4) 分段集合、顺序、尺寸、有限性、段间连续性与终点 FK 核验
    segs: dict[str, np.ndarray] = {}
    for k in sorted(z_files):
        if not k.startswith("seg__"):
            continue
        sn = k[len("seg__"):]
        if sn not in REQUIRED_SHELF_MOTION_SEGMENTS:
            content_errors.append(f"unexpected_segment_key({sn})")
            continue
        arr = np.asarray(raw_arrays[k], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] < 2:
            content_errors.append(f"invalid_segment_shape({sn}:{arr.shape})")
        elif not np.isfinite(arr).all():
            content_errors.append(f"nonfinite_segment_values({sn})")
        segs[sn] = arr

    actual_present = [s for s in REQUIRED_SHELF_MOTION_SEGMENTS if s in segs]
    rec_present = plan_record.get("present_segments")
    if isinstance(rec_present, list) and list(rec_present) != actual_present:
        content_errors.append(
            f"present_segments_mismatch(record={rec_present},npz={actual_present})"
        )
    emb_present = emb_rec.get("present_segments")
    if isinstance(emb_present, list) and list(emb_present) != actual_present:
        content_errors.append(
            f"present_segments_mismatch_embedded(npz_meta={emb_present},npz_arrays={actual_present})"
        )
    rec_shapes = plan_record.get("segment_shapes")
    if isinstance(rec_shapes, Mapping):
        for sn, arr in segs.items():
            if sn in rec_shapes and list(arr.shape) != list(rec_shapes[sn]):
                content_errors.append(f"segment_shape_mismatch({sn}:record={rec_shapes[sn]},npz={list(arr.shape)})")

    # 必须是 REQUIRED_SHELF_MOTION_SEGMENTS 的连续前缀（不可缺中段如 shelf_extract 而含 post_lift）
    for idx_s, sn in enumerate(REQUIRED_SHELF_MOTION_SEGMENTS):
        if sn in segs:
            for prev_s in REQUIRED_SHELF_MOTION_SEGMENTS[:idx_s]:
                if prev_s not in segs:
                    content_errors.append(f"non_prefix_segment_present({sn}_without_{prev_s})")
    if (bool(plan_record.get("curobo_success")) or bool(plan_record.get("has_all_key_segments"))) and len(actual_present) != len(REQUIRED_SHELF_MOTION_SEGMENTS):
        missing_s = [s for s in REQUIRED_SHELF_MOTION_SEGMENTS if s not in segs]
        content_errors.append(f"claimed_complete_plan_missing_segments({missing_s})")

    # 段首尾连续性 + 终点 FK 对账
    fk_targets = plan_record.get("stage_fk_targets") if isinstance(plan_record.get("stage_fk_targets"), Mapping) else {}
    prev_q = np.asarray(f1_q_actual, dtype=np.float64).reshape(6)
    for sn in actual_present:
        arr = segs[sn]
        if arr.ndim == 2 and arr.shape[1] == 6 and arr.shape[0] >= 2 and np.isfinite(arr).all():
            dq_seam = float(np.max(np.abs(arr[0] - prev_q)))
            if dq_seam > 1e-3:
                content_errors.append(f"segment_seam_discontinuity({sn}:max_diff_rad={dq_seam:.6f})")
            prev_q = arr[-1]
            if sn in fk_targets and isinstance(fk_targets[sn], Mapping):
                p_t = np.asarray(fk_targets[sn]["eef_pos_w"], dtype=np.float64).reshape(3)
                R_t = np.asarray(fk_targets[sn]["eef_R_w"], dtype=np.float64).reshape(3, 3)
                T_end = validator.link6_world_pose(f1_base_pose, arr[-1])
                dp_mm = float(np.linalg.norm(T_end[:3, 3] - p_t) * 1000.0)
                drot_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(T_end[:3, :3] @ R_t.T))))
                if dp_mm > 2.0 or drot_deg > 1.0:
                    content_errors.append(
                        f"segment_fk_target_mismatch({sn}:pos_err={dp_mm:.3f}mm,rot_err={drot_deg:.3f}deg)"
                    )

    # 5) 开度曲线严格语义核验（预开度始终校验；闭合曲线在到达抓取位或宣称完整时强制校验闭合方向与端点）
    open_pre_mm = np.asarray(raw_arrays.get("opening_curve_pre_mm", np.array([])), dtype=np.float64).reshape(-1)
    open_close_mm = np.asarray(raw_arrays.get("opening_curve_close_mm", np.array([])), dtype=np.float64).reshape(-1)
    if len(open_pre_mm) < 2 or not np.isfinite(open_pre_mm).all():
        content_errors.append("invalid_or_nonfinite_opening_curve_pre_mm")
    else:
        if float(np.min(open_pre_mm)) < 2.0 - 1e-3 or float(np.max(open_pre_mm)) > 88.0 + 1e-3:
            content_errors.append("opening_curve_pre_out_of_mechanical_range")
        if float(np.max(np.abs(np.diff(open_pre_mm)))) > 2.0 + 1e-6:
            content_errors.append(f"opening_curve_pre_step_gt_2mm({float(np.max(np.abs(np.diff(open_pre_mm)))):.3f})")
        if abs(float(open_pre_mm[0]) - f1_open_mm) > 0.5:
            content_errors.append(
                f"opening_curve_pre_start_mismatch(actual={float(open_pre_mm[0]):.3f}mm,expected={f1_open_mm:.3f}mm)"
            )
        if abs(float(open_pre_mm[-1]) - pre_gap_mm) > 0.5:
            content_errors.append(
                f"opening_curve_pre_end_mismatch(actual={float(open_pre_mm[-1]):.3f}mm,expected={pre_gap_mm:.3f}mm)"
            )
        if float(open_pre_mm[0]) > float(open_pre_mm[-1]) + 1e-4 and bool(np.any(np.diff(open_pre_mm) > 1e-4)):
            content_errors.append("opening_curve_pre_non_monotonic")

    closing_required = ("approach_linear" in segs) or any(s in segs for s in ("micro_lift", "shelf_extract", "post_lift")) or bool(plan_record.get("curobo_success"))
    if len(open_close_mm) < 2 or not np.isfinite(open_close_mm).all():
        content_errors.append("invalid_or_nonfinite_opening_curve_close_mm")
    else:
        if float(np.min(open_close_mm)) < 2.0 - 1e-3 or float(np.max(open_close_mm)) > 88.0 + 1e-3:
            content_errors.append("opening_curve_close_out_of_mechanical_range")
        if float(np.max(np.abs(np.diff(open_close_mm)))) > 2.0 + 1e-6:
            content_errors.append(f"opening_curve_close_step_gt_2mm({float(np.max(np.abs(np.diff(open_close_mm)))):.3f})")
        if closing_required:
            if abs(float(open_close_mm[0]) - pre_gap_mm) > 0.5:
                content_errors.append(
                    f"opening_curve_close_start_mismatch(actual={float(open_close_mm[0]):.3f}mm,expected={pre_gap_mm:.3f}mm)"
                )
            if abs(float(open_close_mm[-1]) - grasp_gap_mm) > 0.5:
                content_errors.append(
                    f"opening_curve_close_end_mismatch(actual={float(open_close_mm[-1]):.3f}mm,expected={grasp_gap_mm:.3f}mm)"
                )
            if float(open_close_mm[0] - open_close_mm[-1]) <= 1.0:
                content_errors.append(
                    f"opening_curve_close_did_not_close(start={float(open_close_mm[0]):.3f}mm,end={float(open_close_mm[-1]):.3f}mm)"
                )
            if bool(np.any(np.diff(open_close_mm) > 1e-4)):
                content_errors.append("opening_curve_close_wrong_direction_or_non_monotonic")

    # 6) 持物相对变换与代理范围重新推导校验（严格区分正常规划失败缺持物 vs 持物异常/篡改/缩小代理）
    held_info_avail = bool((plan_record.get("held_object_info") or {}).get("available", False))
    held_required = (
        any(s in segs for s in ("micro_lift", "shelf_extract", "post_lift"))
        or bool(plan_record.get("curobo_success"))
        or bool(plan_record.get("has_all_key_segments"))
        or held_info_avail
    )
    held_spec: HeldObjectSpec | None = None
    held_binding_state = "legitimately_not_generated_planner_failed"
    held_derivation_diff: dict[str, Any] = {}

    if held_required:
        held_T = np.asarray(raw_arrays.get("held_T_link6_obj", np.full((4, 4), np.nan)), dtype=np.float64)
        held_lmin = np.asarray(raw_arrays.get("held_local_min_m", np.full((3,), np.nan)), dtype=np.float64)
        held_lmax = np.asarray(raw_arrays.get("held_local_max_m", np.full((3,), np.nan)), dtype=np.float64)
        rigid_ok, rigid_msg = _validate_rigid_se3(held_T)
        if not rigid_ok:
            content_errors.append(f"invalid_held_T_link6_obj({rigid_msg})")
        lbox_ok = True
        if held_lmin.shape != (3,) or held_lmax.shape != (3,) or not (np.isfinite(held_lmin).all() and np.isfinite(held_lmax).all()):
            content_errors.append("invalid_or_nonfinite_held_local_bounds")
            lbox_ok = False
        elif bool(np.any(held_lmax - held_lmin <= 1e-3)):
            content_errors.append("degenerate_held_local_bounds")
            lbox_ok = False
        else:
            exp_half = 0.5 * np.maximum(np.asarray(target_proxy_dict["size_xyz"], dtype=np.float64).reshape(3), 0.008)
            shrink_min_mm = float(np.max(held_lmin - (-exp_half)) * 1000.0)
            shrink_max_mm = float(np.max(exp_half - held_lmax) * 1000.0)
            held_derivation_diff["proxy_half_shrink_min_mm"] = round(shrink_min_mm, 4)
            held_derivation_diff["proxy_half_shrink_max_mm"] = round(shrink_max_mm, 4)
            if shrink_min_mm > 0.5 or shrink_max_mm > 0.5:
                content_errors.append(
                    f"shrunk_held_local_proxy_box(shrink_min_mm={shrink_min_mm:.3f},shrink_max_mm={shrink_max_mm:.3f})"
                )
                lbox_ok = False

        if rigid_ok and "approach_linear" in segs and segs["approach_linear"].ndim == 2 and segs["approach_linear"].shape[1] == 6 and np.isfinite(segs["approach_linear"]).all():
            T_l6_grasp = validator.link6_world_pose(f1_base_pose, segs["approach_linear"][-1])
            T_exp = np.linalg.inv(T_l6_grasp) @ np.asarray(target_T, dtype=np.float64).reshape(4, 4)
            t_err_mm = float(np.linalg.norm(held_T[:3, 3] - T_exp[:3, 3]) * 1000.0)
            r_err_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(held_T[:3, :3] @ T_exp[:3, :3].T))))
            held_derivation_diff["derived_vs_stored_trans_err_mm"] = round(t_err_mm, 4)
            held_derivation_diff["derived_vs_stored_rot_err_deg"] = round(r_err_deg, 4)
            if t_err_mm > 2.0 or r_err_deg > 0.5:
                content_errors.append(
                    f"held_T_link6_obj_mismatch_derived_fk(trans_err={t_err_mm:.3f}mm,rot_err={r_err_deg:.3f}deg)"
                )
                rigid_ok = False

        if rigid_ok and lbox_ok:
            held_spec = HeldObjectSpec(
                name=str(target_spec.name),
                local_min=tuple(float(v) for v in held_lmin),
                local_max=tuple(float(v) for v in held_lmax),
                T_link6_obj=held_T,
            )
            held_binding_state = "verified_consistent_with_grasp_fk_and_proxy"
        else:
            held_binding_state = "invalid_or_inconsistent_held_object"

    all_reasons = list(file_hash_errors) + list(content_errors)
    return {
        "valid": bool(len(all_reasons) == 0),
        "file_hash_valid": bool(len(file_hash_errors) == 0),
        "content_valid": bool(len(content_errors) == 0),
        "actual_plan_npz_sha256": actual_sha,
        "expected_plan_npz_sha256": expected_sha,
        "expected_map_version_hash": expected_map_hash,
        "actual_map_version_hash": actual_map_hash,
        "file_hash_errors": file_hash_errors,
        "content_errors": content_errors,
        "all_reasons": all_reasons,
        "held_required": bool(held_required),
        "held_binding_state": held_binding_state,
        "held_derivation_diff": held_derivation_diff,
        "held_spec": held_spec,
        "loaded": {
            "open_pre_mm": open_pre_mm,
            "open_close_mm": open_close_mm,
            "segs": segs,
        },
    }


def evaluate_full_plan_candidate_20c(
    *,
    plan_npz_path: Path,
    plan_record: Mapping[str, Any],
    grasp: GraspPose6D,
    obs_corrected: GraspObservationInput,
    target_spec,
    target_T: np.ndarray,
    target_proxy_dict: Mapping[str, Any],
    validator: UsdCollisionValidator,
    esdf_grid: UniformESDFGrid,
    cred_audit: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    base_ext_res: Mapping[str, Any],
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    f1_opening_m: float = PARALLEL_FINGER_MAX_GAP_M,
    allowed_flips: Sequence[bool] | None = None,
    verify_file_sha256: bool = True,
) -> dict[str, Any]:
    """对单条 20B 完整规划候选执行 20D 前置绑定校验 + 全部 7 段独立核验 + 执行路径对照。"""
    binding = validate_plan_binding_and_semantics_20d(
        plan_npz_path=plan_npz_path,
        plan_record=plan_record,
        grasp=grasp,
        obs_corrected=obs_corrected,
        target_spec=target_spec,
        target_T=target_T,
        target_proxy_dict=target_proxy_dict,
        validator=validator,
        esdf_grid=esdf_grid,
        f1_q_actual=f1_q_actual,
        f1_base_pose=f1_base_pose,
        f1_opening_m=f1_opening_m,
        allowed_flips=allowed_flips,
        verify_file_sha256=verify_file_sha256,
    )
    binding_summary = {k: v for k, v in binding.items() if k not in ("held_spec", "loaded")}

    if not binding["valid"] or binding["loaded"] is None:
        return {
            "group_key": plan_record.get("group_key"),
            "candidate_id": plan_record.get("candidate_id"),
            "prefilter_rank": plan_record.get("prefilter_rank"),
            "candidate_classification": STATUS_INPUT_INVALID,
            "input_binding_audit": binding_summary,
            "parallel_verdicts": {
                "1_curobo_plan_complete": False,
                "2_curobo_internal_obb_valid": False,
                "3_independent_untrimmed_geom_audit_ok": False,
                "4_perception_b2_safety_status": STATUS_INPUT_INVALID,
                "5_eligible_for_physical_submission": False,
                "6_physical_executed": None,
                "7_physical_success": None,
            },
            "unverified_physics_items": ["contact_establishment", "friction_and_slip", "2s_hold_stability"],
            "first_blocker": {
                "layer": "input_binding_or_integrity",
                "file_hash_valid": bool(binding["file_hash_valid"]),
                "content_valid": bool(binding["content_valid"]),
                "file_hash_errors": list(binding["file_hash_errors"]),
                "content_errors": list(binding["content_errors"]),
                "all_reasons": list(binding["all_reasons"]),
            },
            "extract_end_object_envelope_check": {"evaluated": False, "fully_outside_shelf_front": False},
            "post_lift_end_object_envelope_check": {"evaluated": False, "fully_outside_shelf_front": False, "lift_ge_100mm": False},
            "stage_audits": {},
            "executor_path_comparisons": [],
        }

    open_pre_mm = binding["loaded"]["open_pre_mm"]
    open_close_mm = binding["loaded"]["open_close_mm"]
    segs = binding["loaded"]["segs"]
    held_spec: HeldObjectSpec | None = binding["held_spec"]
    expected_map_hash = str(binding["expected_map_version_hash"])

    pre_gap_m = float(grasp.resolved_pregrasp_opening_m())
    grasp_gap_m = float(grasp.grasp_width_m)

    stage_audits: dict[str, Any] = {}
    exec_comparisons: list[dict[str, Any]] = []

    # 0) 预开度转换（88.00 -> pregrasp_opening_m）
    stage_audits["0_pre_opening_transition"] = verify_discrete_opening_stage(
        stage_name="0_pre_opening_transition",
        q_fixed_rad=f1_q_actual,
        base_pose_w=f1_base_pose,
        opening_curve_mm=open_pre_mm,
        validator=validator,
        esdf_grid=esdf_grid,
        cred_audit=cred_audit,
        sph_model=sph_model,
        static_clearance_m=0.002,
        target_proxy_dict=target_proxy_dict,
        check_target_proxy_as_obstacle=True,
        check_closing_sweep_envelope=False,
        expected_start_mm=float(f1_opening_m) * 1000.0,
        expected_end_mm=pre_gap_m * 1000.0,
        expected_direction="monotonic",
        expected_map_version_hash=expected_map_hash,
    )

    # 1) free_to_pregrasp
    prev_end_q = f1_q_actual
    if "free_to_pregrasp" in segs:
        st_pre = verify_motion_segment_independent(
            stage_name="1_free_to_pregrasp",
            q_traj_rad=segs["free_to_pregrasp"],
            base_pose_w=f1_base_pose,
            finger_gap_m=pre_gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=0.005,
            target_proxy_dict=target_proxy_dict,
            check_target_proxy_as_obstacle=True,
            held_object=None,
            expected_q_start_rad=prev_end_q,
            expected_map_version_hash=expected_map_hash,
            base_external_static_result=base_ext_res,
        )
        stage_audits["1_free_to_pregrasp"] = st_pre
        exec_comparisons.append(
            compare_dense_vs_executor_dispatched_segment(
                label=f"{plan_record['group_key']}__{plan_record['candidate_id']}__free_to_pregrasp",
                dense_q=segs["free_to_pregrasp"],
                dispatch_mode="pregrasp_transit_2seg",
                base_pose_w=f1_base_pose,
                finger_gap_m=pre_gap_m,
                tcp_offset_z_m=grasp.tcp_offset_z_m,
                validator=validator,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                sph_model=sph_model,
                static_clearance_m=0.005,
                target_proxy_dict=target_proxy_dict,
                check_target_proxy_as_obstacle=True,
                base_external_static_result=base_ext_res,
                precomputed_dense_audit=st_pre,
            )
        )
        prev_end_q = segs["free_to_pregrasp"][-1]
    else:
        stage_audits["1_free_to_pregrasp"] = {"stage_name": "1_free_to_pregrasp", "present": False, "reason": "not_generated_by_planner"}

    # 2) approach_linear（禁用过粗整杯代理，单列在线目标点云/掌部替代核验 + 背面未知缺口）
    if "approach_linear" in segs:
        st_app = verify_motion_segment_independent(
            stage_name="2_approach_linear",
            q_traj_rad=segs["approach_linear"],
            base_pose_w=f1_base_pose,
            finger_gap_m=pre_gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=0.003,
            target_proxy_dict=None,
            check_target_proxy_as_obstacle=False,
            held_object=None,
            expected_q_start_rad=prev_end_q,
            expected_map_version_hash=expected_map_hash,
            base_external_static_result=base_ext_res,
        )
        # 替代检查：用实际 approach 轨迹上逐点掌部 OBB vs 目标代理 OBB 及在线观测目标点云提前碰检查
        t_obb = (target_T[:3, 3], target_T[:3, :3], 0.5 * np.asarray(target_proxy_dict["size_xyz"], dtype=np.float64))
        min_palm_target_obb_mm = float("inf")
        for q_a in segs["approach_linear"]:
            T6_a = validator.link6_world_pose(f1_base_pose, q_a)
            palm_box = (T6_a[:3, 3] + T6_a[:3, :3] @ LINK6_COLLIDER_CENTER, T6_a[:3, :3], LINK6_COLLIDER_HALF)
            min_palm_target_obb_mm = min(min_palm_target_obb_mm, float(_fast_box_separation(palm_box, t_obb) * 1000.0))
        online_col = check_adapted_grasp_online_collisions(
            grasp,
            obs_corrected,
            allowed_flips=(bool(plan_record["selected_flip_180"]),),
        )
        alt_ok = bool(online_col["ok"] and min_palm_target_obb_mm >= 1.0)
        st_app["disabled_coarse_target_proxy_alternative_check"] = {
            "coarse_target_proxy_disabled_for_approach": True,
            "online_pointcloud_collision_ok": bool(online_col["ok"]),
            "palm_target_hits": int(online_col["palm_target_hits"]),
            "finger_approach_target_hits": int(online_col["finger_approach_target_hits"]),
            "expected_clamping_target_points": int(online_col["expected_clamping_target_points"]),
            "actual_traj_min_palm_to_target_obb_mm": round(min_palm_target_obb_mm, 3),
            "alternative_check_ok": alt_ok,
            "evidence_gap_note": "在线替代检查仅覆盖观测到的目标前侧表面点云与拟合整杯 OBB，未观测背面/被遮挡杯壁几何仍缺直接传感证据。",
        }
        if not alt_ok:
            st_app["independent_geom_ok"] = False
            st_app["overall_status"] = STATUS_CONFIRMED_CONFLICT
            if st_app.get("first_geom_conflict") is None:
                st_app["first_geom_conflict"] = {"category": "approach_palm_or_finger_hits_observed_target", "min_palm_mm": round(min_palm_target_obb_mm, 3)}
        stage_audits["2_approach_linear"] = st_app
        exec_comparisons.append(
            compare_dense_vs_executor_dispatched_segment(
                label=f"{plan_record['group_key']}__{plan_record['candidate_id']}__approach_linear",
                dense_q=segs["approach_linear"],
                dispatch_mode="single_linear_endpoints",
                base_pose_w=f1_base_pose,
                finger_gap_m=pre_gap_m,
                tcp_offset_z_m=grasp.tcp_offset_z_m,
                validator=validator,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                sph_model=sph_model,
                static_clearance_m=0.003,
                base_external_static_result=base_ext_res,
                precomputed_dense_audit=st_app,
            )
        )
        prev_end_q = segs["approach_linear"][-1]

        # 3) closing_sweep（固定 q_grasp_end，强制校验 pregrasp_opening_m -> grasp_width_m 真实闭合！）
        st_cls = verify_discrete_opening_stage(
            stage_name="3_closing_sweep",
            q_fixed_rad=prev_end_q,
            base_pose_w=f1_base_pose,
            opening_curve_mm=open_close_mm,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=0.003,
            target_proxy_dict=None,
            check_target_proxy_as_obstacle=False,
            check_closing_sweep_envelope=True,
            expected_start_mm=pre_gap_m * 1000.0,
            expected_end_mm=grasp_gap_m * 1000.0,
            expected_direction="closing",
            expected_map_version_hash=expected_map_hash,
        )
        st_cls["expected_clamping_contact_note"] = (
            "闭合阶段仅允许两指内腔预期夹持区域接触目标（本候选内腔观测目标点="
            f"{online_col['expected_clamping_target_points']}）；真实力闭环、摩擦与滑移未验证。"
        )
        stage_audits["3_closing_sweep"] = st_cls
    else:
        stage_audits["2_approach_linear"] = {"stage_name": "2_approach_linear", "present": False, "reason": "not_generated_by_planner"}
        stage_audits["3_closing_sweep"] = {"stage_name": "3_closing_sweep", "present": False, "reason": "approach_not_reached"}

    # 4) micro_lift（闭合指宽 + 强制未裁剪持物 OBB + 原始 B2 持物扫掠）
    if "micro_lift" in segs:
        st_ml = verify_motion_segment_independent(
            stage_name="4_micro_lift",
            q_traj_rad=segs["micro_lift"],
            base_pose_w=f1_base_pose,
            finger_gap_m=grasp_gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=0.003,
            held_object=held_spec,
            micro_lift_support_transition=True,
            expected_q_start_rad=prev_end_q,
            expected_map_version_hash=expected_map_hash,
            base_external_static_result=base_ext_res,
            require_held_object=True,
        )
        stage_audits["4_micro_lift"] = st_ml
        exec_comparisons.append(
            compare_dense_vs_executor_dispatched_segment(
                label=f"{plan_record['group_key']}__{plan_record['candidate_id']}__micro_lift",
                dense_q=segs["micro_lift"],
                dispatch_mode="single_linear_endpoints",
                base_pose_w=f1_base_pose,
                finger_gap_m=grasp_gap_m,
                tcp_offset_z_m=grasp.tcp_offset_z_m,
                validator=validator,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                sph_model=sph_model,
                static_clearance_m=0.003,
                held_object=held_spec,
                micro_lift_support_transition=True,
                base_external_static_result=base_ext_res,
                precomputed_dense_audit=st_ml,
            )
        )
        prev_end_q = segs["micro_lift"][-1]
    else:
        stage_audits["4_micro_lift"] = {"stage_name": "4_micro_lift", "present": False, "reason": "not_generated_by_planner"}

    # 5) shelf_extract（闭合指宽 + 强制未裁剪持物 OBB 全程禁碰底板 + 抽出末点 max_x 出界检验）
    extract_geom_check = {"evaluated": False, "fully_outside_shelf_front": False}
    if "shelf_extract" in segs:
        st_se = verify_motion_segment_independent(
            stage_name="5_shelf_extract",
            q_traj_rad=segs["shelf_extract"],
            base_pose_w=f1_base_pose,
            finger_gap_m=grasp_gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=0.003,
            held_object=held_spec,
            micro_lift_support_transition=False,
            expected_q_start_rad=prev_end_q,
            expected_map_version_hash=expected_map_hash,
            base_external_static_result=base_ext_res,
            require_held_object=True,
        )
        if held_spec is not None and st_se.get("input_valid", True):
            T6_end = validator.link6_world_pose(f1_base_pose, segs["shelf_extract"][-1])
            T_obj_end = T6_end @ held_spec.T_link6_obj
            q_wxyz = _rotmat_to_wxyz(T_obj_end[:3, :3])
            max_x_end = float(object_world_max_x(target_spec, T_obj_end[:3, 3], q_wxyz))
            clr_front_mm = (float(grasp.shelf_front_edge_x) - max_x_end) * 1000.0
            dz_end_mm = (float(T_obj_end[2, 3]) - float(target_T[2, 3])) * 1000.0
            out_ok = bool(clr_front_mm > 0.0)
            extract_geom_check = {
                "evaluated": True,
                "shelf_front_edge_x_m": float(grasp.shelf_front_edge_x),
                "predicted_obj_max_x_m": round(max_x_end, 5),
                "clearance_outside_shelf_front_mm": round(clr_front_mm, 3),
                "fully_outside_shelf_front": out_ok,
                "lift_dz_mm": round(dz_end_mm, 3),
            }
            st_se["extract_end_object_envelope_check"] = extract_geom_check
            if not out_ok:
                st_se["independent_geom_ok"] = False
                st_se["overall_status"] = STATUS_CONFIRMED_CONFLICT
                if st_se.get("first_geom_conflict") is None:
                    st_se["first_geom_conflict"] = {"category": "held_object_not_fully_extracted_from_shelf", "max_x_m": round(max_x_end, 5), "clearance_mm": round(clr_front_mm, 3)}
        stage_audits["5_shelf_extract"] = st_se
        exec_comparisons.append(
            compare_dense_vs_executor_dispatched_segment(
                label=f"{plan_record['group_key']}__{plan_record['candidate_id']}__shelf_extract",
                dense_q=segs["shelf_extract"],
                dispatch_mode="extract_downsampled_006",
                base_pose_w=f1_base_pose,
                finger_gap_m=grasp_gap_m,
                tcp_offset_z_m=grasp.tcp_offset_z_m,
                validator=validator,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                sph_model=sph_model,
                static_clearance_m=0.003,
                held_object=held_spec,
                micro_lift_support_transition=False,
                base_external_static_result=base_ext_res,
                precomputed_dense_audit=st_se,
            )
        )
        prev_end_q = segs["shelf_extract"][-1]
    else:
        stage_audits["5_shelf_extract"] = {"stage_name": "5_shelf_extract", "present": False, "reason": "not_generated_by_planner"}

    # 6) post_lift（架外抬升 >= 100 mm 且全程物体仍完全位于 0.90 m 前沿外）
    post_lift_geom_check = {"evaluated": False, "fully_outside_shelf_front": False, "lift_ge_100mm": False}
    if "post_lift" in segs:
        st_pl = verify_motion_segment_independent(
            stage_name="6_post_lift",
            q_traj_rad=segs["post_lift"],
            base_pose_w=f1_base_pose,
            finger_gap_m=grasp_gap_m,
            validator=validator,
            esdf_grid=esdf_grid,
            cred_audit=cred_audit,
            sph_model=sph_model,
            static_clearance_m=0.003,
            held_object=held_spec,
            micro_lift_support_transition=False,
            expected_q_start_rad=prev_end_q,
            expected_map_version_hash=expected_map_hash,
            base_external_static_result=base_ext_res,
            require_held_object=True,
        )
        if held_spec is not None and st_pl.get("input_valid", True):
            T6_end = validator.link6_world_pose(f1_base_pose, segs["post_lift"][-1])
            T_obj_end = T6_end @ held_spec.T_link6_obj
            q_wxyz = _rotmat_to_wxyz(T_obj_end[:3, :3])
            max_x_end = float(object_world_max_x(target_spec, T_obj_end[:3, 3], q_wxyz))
            clr_front_mm = (float(grasp.shelf_front_edge_x) - max_x_end) * 1000.0
            dz_end_mm = (float(T_obj_end[2, 3]) - float(target_T[2, 3])) * 1000.0
            out_ok = bool(clr_front_mm > 0.0)
            dz_ok = bool(dz_end_mm >= 100.0)
            post_lift_geom_check = {
                "evaluated": True,
                "shelf_front_edge_x_m": float(grasp.shelf_front_edge_x),
                "predicted_obj_max_x_m": round(max_x_end, 5),
                "clearance_outside_shelf_front_mm": round(clr_front_mm, 3),
                "fully_outside_shelf_front": out_ok,
                "lift_dz_mm": round(dz_end_mm, 3),
                "lift_ge_100mm": dz_ok,
            }
            st_pl["post_lift_end_object_envelope_check"] = post_lift_geom_check
            if not (out_ok and dz_ok):
                st_pl["independent_geom_ok"] = False
                st_pl["overall_status"] = STATUS_CONFIRMED_CONFLICT
                if st_pl.get("first_geom_conflict") is None:
                    st_pl["first_geom_conflict"] = {
                        "category": "post_lift_envelope_or_height_insufficient",
                        "clearance_mm": round(clr_front_mm, 3),
                        "lift_dz_mm": round(dz_end_mm, 3),
                    }
        stage_audits["6_post_lift"] = st_pl
        exec_comparisons.append(
            compare_dense_vs_executor_dispatched_segment(
                label=f"{plan_record['group_key']}__{plan_record['candidate_id']}__post_lift",
                dense_q=segs["post_lift"],
                dispatch_mode="single_linear_endpoints",
                base_pose_w=f1_base_pose,
                finger_gap_m=grasp_gap_m,
                tcp_offset_z_m=grasp.tcp_offset_z_m,
                validator=validator,
                esdf_grid=esdf_grid,
                cred_audit=cred_audit,
                sph_model=sph_model,
                static_clearance_m=0.003,
                held_object=held_spec,
                micro_lift_support_transition=False,
                base_external_static_result=base_ext_res,
                precomputed_dense_audit=st_pl,
            )
        )
    else:
        stage_audits["6_post_lift"] = {"stage_name": "6_post_lift", "present": False, "reason": "not_generated_by_planner"}

    # 汇总四项并列裁决与五类互斥归类（禁止混淆！）
    all_key_segs_present = all(s in segs and len(segs[s]) >= 2 for s in REQUIRED_SHELF_MOTION_SEGMENTS)
    curobo_plan_complete = bool(plan_record["curobo_success"] and all_key_segs_present)
    present_stage_objs = [stage_audits[k] for k in stage_audits if stage_audits[k].get("present")]
    any_stage_invalid = any(
        (not s.get("input_valid", True)) or (s.get("overall_status") == STATUS_INPUT_INVALID)
        for s in present_stage_objs
    )
    independent_geom_ok = bool(
        (not any_stage_invalid)
        and all_key_segs_present
        and bool(extract_geom_check.get("evaluated"))
        and bool(post_lift_geom_check.get("evaluated"))
        and all(bool(s.get("independent_geom_ok", False)) for s in present_stage_objs)
    )
    if any_stage_invalid:
        perception_overall = STATUS_INPUT_INVALID
    elif any(s.get("perception_b2_status") == STATUS_CONFIRMED_CONFLICT for s in present_stage_objs):
        perception_overall = STATUS_CONFIRMED_CONFLICT
    elif (not all_key_segs_present) or any(s.get("perception_b2_status") == STATUS_INSUFFICIENT_EVIDENCE for s in present_stage_objs):
        perception_overall = STATUS_INSUFFICIENT_EVIDENCE
    else:
        perception_overall = STATUS_LIMITED_OFFLINE_PASS

    if any_stage_invalid:
        cand_class = STATUS_INPUT_INVALID
    elif not all_key_segs_present:
        cand_class = "PLANNER_GENERATION_FAILED"
    elif not independent_geom_ok:
        cand_class = "GEOMETRIC_CONFLICT"
    elif perception_overall == STATUS_CONFIRMED_CONFLICT:
        cand_class = "PERCEPTION_CONFIRMED_CONFLICT"
    elif perception_overall == STATUS_INSUFFICIENT_EVIDENCE:
        cand_class = "PERCEPTION_INSUFFICIENT_EVIDENCE"
    else:
        cand_class = STATUS_LIMITED_OFFLINE_PASS

    # 首个阻塞（输入无效 > 缺失规划段 > 独立几何冲突 > B2 冲突 > B2 证据不足）
    first_blocker: dict[str, Any] | None = None
    if any_stage_invalid:
        for sk in ("0_pre_opening_transition", "1_free_to_pregrasp", "2_approach_linear", "3_closing_sweep", "4_micro_lift", "5_shelf_extract", "6_post_lift"):
            st = stage_audits[sk]
            if st.get("present") and ((not st.get("input_valid", True)) or st.get("overall_status") == STATUS_INPUT_INVALID):
                first_blocker = {"layer": "input_binding_or_integrity", "stage": sk, "detail": st.get("input_invalid_reasons")}
                break
    elif not all_key_segs_present:
        first_blocker = {
            "layer": "planner_generation",
            "failure_stage": plan_record["failure_stage"],
            "reason": plan_record["reason"],
            "missing_segments": plan_record["missing_segments"],
        }
    else:
        for sk in ("0_pre_opening_transition", "1_free_to_pregrasp", "2_approach_linear", "3_closing_sweep", "4_micro_lift", "5_shelf_extract", "6_post_lift"):
            st = stage_audits[sk]
            if not st.get("independent_geom_ok", False):
                first_blocker = {"layer": "independent_geometry_audit", "stage": sk, "detail": st.get("first_geom_conflict") or st.get("closing_sweep_envelope")}
                break
        if first_blocker is None:
            for sk in ("0_pre_opening_transition", "1_free_to_pregrasp", "2_approach_linear", "3_closing_sweep", "4_micro_lift", "5_shelf_extract", "6_post_lift"):
                st = stage_audits[sk]
                if st.get("perception_b2_status") == STATUS_CONFIRMED_CONFLICT:
                    first_blocker = {"layer": "b2_esdf_confirmed_conflict", "stage": sk, "detail": st.get("first_b2_conflict")}
                    break
        if first_blocker is None:
            for sk in ("0_pre_opening_transition", "1_free_to_pregrasp", "2_approach_linear", "3_closing_sweep", "4_micro_lift", "5_shelf_extract", "6_post_lift"):
                st = stage_audits[sk]
                if st.get("perception_b2_status") == STATUS_INSUFFICIENT_EVIDENCE:
                    first_blocker = {"layer": "b2_esdf_insufficient_evidence", "stage": sk, "detail": st.get("first_b2_task_zone_insufficient") or "unknown_in_bounds_or_oob"}
                    break

    return {
        "group_key": plan_record["group_key"],
        "candidate_id": plan_record["candidate_id"],
        "prefilter_rank": plan_record["prefilter_rank"],
        "candidate_classification": cand_class,
        "input_binding_audit": binding_summary,
        "parallel_verdicts": {
            "1_curobo_plan_complete": curobo_plan_complete,
            "2_curobo_internal_obb_valid": bool(plan_record["planner_valid_flag"] and all_key_segs_present and not any_stage_invalid),
            "3_independent_untrimmed_geom_audit_ok": independent_geom_ok,
            "4_perception_b2_safety_status": perception_overall,
            "5_eligible_for_physical_submission": False,
            "6_physical_executed": None,
            "7_physical_success": None,
        },
        "unverified_physics_items": ["contact_establishment", "friction_and_slip", "2s_hold_stability"],
        "first_blocker": first_blocker,
        "extract_end_object_envelope_check": extract_geom_check,
        "post_lift_end_object_envelope_check": post_lift_geom_check,
        "stage_audits": stage_audits,
        "executor_path_comparisons": exec_comparisons,
    }


def build_exp21_executor_interface_recommendations() -> list[dict[str, str]]:
    """保持离线核验路径与未来 exp21 物理执行路径严格一致的最小接口建议（本轮不改执行器）。"""
    return [
        {
            "item": "1. 执行器直接消费稠密/显式核验后的完整 segments 航点表",
            "detail": (
                "在 execute_grasp_6dof 或新增薄包装入口中，优先按预核验的完整分段数组 "
                "(free_to_pregrasp / approach_linear / micro_lift / shelf_extract / post_lift) 顺序跟踪，"
                "而非退化为 to_trajectory_plan_compatible() 的两段折线 (q_transit, q_pregrasp) 和单端点直线。"
            ),
        },
        {
            "item": "2. 若必须降采样下发，先降采样、再由独立核验器对实际下发折线重新审计并绑定哈希",
            "detail": (
                "任何经过 _downsample_waypoints 或两段压缩得到的下发航点序列，必须重新走一次独立 OBB + ESDF 连续细分核验，"
                "并在执行入口校验 trajectory_sha256，严禁将稠密轨迹的通过标志直接继承给压缩折线。"
            ),
        },
        {
            "item": "3. 显式纳入开度变化段与货架模式硬门禁",
            "detail": (
                "执行器启动前应校验 retract_mode == 'shelf_extract' 与 shelf_front_edge_x == 0.90 m 一致（未知模式直接拒绝而非回退 vertical），"
                "并对 88 mm -> pregrasp_opening_m 的预开度过渡段执行统一碰撞门禁。"
            ),
        },
    ]


def render_exp20_side_view_and_summary(
    *,
    out_dir: Path,
    ctx_20a: Mapping[str, Any],
    rep_20b: Mapping[str, Any] | None,
    rep_20c: Mapping[str, Any],
    plan_base_dir: Path | None = None,
) -> str:
    """绘制 X-Z 货架侧视图（含货架底/顶板、前沿 0.90 m、预测杯体、单/双视代表完整轨迹与持物抽出包络）及候选×阶段矩阵图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle

    cjk_candidates = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((f for f in cjk_candidates if f in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16.0, 7.8), dpi=170)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22)

    # 左图：X-Z 货架侧视图
    ax_xz = fig.add_subplot(gs[0, 0])
    # 货架结构（真实 exp04_rack35_mixed：前沿 0.90 m，深度 0.45 m，底板 0.48-0.50 m，顶板 0.85-0.87 m，背板 1.35-1.37 m）
    ax_xz.add_patch(Rectangle((0.90, 0.48), 0.45, 0.02, fc="#7F8C8D", ec="#2C3E50", lw=1.1, label="货架操作层底板/顶板/背板 (前沿 x=0.90 m)"))
    ax_xz.add_patch(Rectangle((0.90, 0.85), 0.45, 0.02, fc="#7F8C8D", ec="#2C3E50", lw=1.1))
    ax_xz.add_patch(Rectangle((1.35, 0.48), 0.02, 0.39, fc="#7F8C8D", ec="#2C3E50", lw=1.1))
    ax_xz.axvline(0.90, color="#C0392B", lw=1.6, ls="--", label="真实货架前沿 x=0.90 m（旧 18C 误记 0.80 m）")
    ax_xz.axvline(0.80, color="#95A5A6", lw=1.1, ls=":", label="旧 18C 勘误前前沿 x=0.80 m（参考）")

    # 预测目标代理（使用单视预测杯体）
    p1 = ctx_20a["groups_ctx"]["single_view_F1"]["target_proxy_dict"]
    tc = np.asarray(p1["world_pose_4x4"], dtype=np.float64)[:3, 3]
    ts = np.asarray(p1["size_xyz"], dtype=np.float64)
    ax_xz.add_patch(
        Rectangle(
            (tc[0] - 0.5 * ts[0], tc[2] - 0.5 * ts[2]),
            ts[0],
            ts[2],
            fc="#F5B7B1",
            ec="#922B21",
            lw=1.3,
            alpha=0.82,
            label="初始预测目标代理 (mug 圆柱包络)",
        )
    )

    # 绘制单视/双视中第一条完整轨迹（若无完整则画可达段最多者）的 TCP X-Z 路径及抽出/外抬末物体包络
    seg_colors = {
        "free_to_pregrasp": "#2980B9",
        "approach_linear": "#16A085",
        "micro_lift": "#F39C12",
        "shelf_extract": "#8E44AD",
        "post_lift": "#27AE60",
    }
    seg_cn = {
        "free_to_pregrasp": "预抓",
        "approach_linear": "进指",
        "micro_lift": "微抬",
        "shelf_extract": "水平抽出",
        "post_lift": "架外抬升",
    }
    plotted_any = False
    legend_segs_done = False
    if rep_20b is not None:
        bp = ctx_20a["f1_base_pose"]
        for gkey, ls_style, tag_cn in (("single_view_F1", "-", "1v"), ("dual_view_O_F1", "--", "2v")):
            g_cands = rep_20b["groups"][gkey]["candidates"]
            best_c = next((c for c in g_cands if c["curobo_success"] and c["has_all_key_segments"]), None)
            if best_c is None and g_cands:
                best_c = max(g_cands, key=lambda c: len(c["present_segments"]))
            if best_c is None:
                continue
            npz_p = (plan_base_dir if plan_base_dir is not None else out_dir) / best_c["plan_npz_rel"]
            gctx = ctx_20a["groups_ctx"][gkey]
            validator = gctx["validator"]
            grasp = next(g for cid, g, _ in gctx["grasps"] if cid == best_c["candidate_id"])
            with np.load(npz_p, allow_pickle=False) as z:
                held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)
                for sk in REQUIRED_SHELF_MOTION_SEGMENTS:
                    k_arr = f"seg__{sk}"
                    if k_arr not in z.files:
                        continue
                    q_seg = np.asarray(z[k_arr], dtype=np.float64)
                    tcps = []
                    for qv in q_seg:
                        T6 = validator.link6_world_pose(bp, qv)
                        tcps.append(T6[:3, 3] + T6[:3, 2] * float(grasp.tcp_offset_z_m))
                    tcps = np.asarray(tcps)
                    lbl = f"{seg_cn[sk]} ({tag_cn}:{best_c['candidate_id'].replace('edgegrasp_std_', '')})" if not legend_segs_done else None
                    ax_xz.plot(tcps[:, 0], tcps[:, 2], color=seg_colors[sk], lw=2.3 if ls_style == "-" else 1.8, ls=ls_style, label=lbl, zorder=5)
                    plotted_any = True
                # 绘制抽出末与外抬末的预测持物包络框（仅单视代表或首位完整解画实框防杂乱）
                if tag_cn == "1v" and np.isfinite(held_T).all():
                    for sk, ec_col, fc_col, lbl_b in (
                        ("shelf_extract", "#6C3483", "#D7BDE2", "抽出末预测持物包络"),
                        ("post_lift", "#1E8449", "#A9DFBF", "架外抬升末预测持物包络"),
                    ):
                        if f"seg__{sk}" in z.files:
                            T6_e = validator.link6_world_pose(bp, z[f"seg__{sk}"][-1])
                            T_o = T6_e @ held_T
                            c_o = T_o[:3, 3]
                            ax_xz.add_patch(
                                Rectangle(
                                    (c_o[0] - 0.5 * ts[0], c_o[2] - 0.5 * ts[2]),
                                    ts[0],
                                    ts[2],
                                    fc=fc_col,
                                    ec=ec_col,
                                    lw=1.3,
                                    alpha=0.55,
                                    label=lbl_b,
                                    zorder=4,
                                )
                            )
            legend_segs_done = True

    ax_xz.set_xlim(0.55, 1.40)
    ax_xz.set_ylim(0.42, 0.96)
    ax_xz.set_xlabel("World X (m) — 机器人前方（货架前沿 x=0.90 m）", fontsize=9.8)
    ax_xz.set_ylabel("World Z (m) — 高度（底板 0.50 m，顶板 0.85 m）", fontsize=9.8)
    ax_xz.set_title("A. C06 货架侧视图（X–Z）：TCP 完整分段路径与预测持物出架包络", fontsize=10.8, fontweight="bold")
    ax_xz.grid(True, alpha=0.28, ls=":")
    ax_xz.legend(loc="lower left", fontsize=7.5, ncol=2, framealpha=0.94)

    # 右图：8 候选 × 7 阶段独立核验状态热力矩阵
    ax_m = fig.add_subplot(gs[0, 1])
    stages_keys = [
        ("0_pre_opening_transition", "预开度"),
        ("1_free_to_pregrasp", "预抓"),
        ("2_approach_linear", "进指"),
        ("3_closing_sweep", "闭合"),
        ("4_micro_lift", "微抬"),
        ("5_shelf_extract", "水平抽出"),
        ("6_post_lift", "架外抬升"),
    ]
    rows_20c = []
    for gkey in ("single_view_F1", "dual_view_O_F1"):
        rows_20c.extend(rep_20c["groups"].get(gkey, {}).get("candidates", []))

    # 状态编码：0=未到达/规划失败(灰), 1=独立几何冲突或B2冲突或输入无效(红), 2=几何过但B2证据不足(琥珀), 3=几何与B2均有限通过(绿)
    mat = np.zeros((max(1, len(rows_20c)), len(stages_keys)), dtype=int)
    y_labels = []
    cell_txts = []
    for ri, crow in enumerate(rows_20c):
        g_short = "1v" if crow["group_key"] == "single_view_F1" else "2v"
        y_labels.append(f"{g_short}:{crow['candidate_id'].replace('edgegrasp_std_', '')}")
        r_txts = []
        cand_invalid = crow.get("candidate_classification") == STATUS_INPUT_INVALID
        for ci, (sk, _) in enumerate(stages_keys):
            st = crow["stage_audits"].get(sk, {})
            if cand_invalid:
                mat[ri, ci] = 1
                r_txts.append("输入\n无效")
            elif not st.get("present", False):
                mat[ri, ci] = 0
                r_txts.append("未达")
            elif (not st.get("input_valid", True)) or st.get("overall_status") == STATUS_INPUT_INVALID:
                mat[ri, ci] = 1
                r_txts.append("输入\n无效")
            elif (not st.get("independent_geom_ok", False)) or st.get("perception_b2_status") == STATUS_CONFIRMED_CONFLICT:
                mat[ri, ci] = 1
                r_txts.append("几何碰" if not st.get("independent_geom_ok", False) else "B2碰")
            elif st.get("perception_b2_status") == STATUS_INSUFFICIENT_EVIDENCE:
                mat[ri, ci] = 2
                r_txts.append("几过\n缺证")
            else:
                mat[ri, ci] = 3
                r_txts.append("有限过")
        cell_txts.append(r_txts)

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#D5D8DC", "#E74C3C", "#F5B041", "#2ECC71"])
    ax_m.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    for ri in range(len(rows_20c)):
        for ci in range(len(stages_keys)):
            ax_m.text(
                ci,
                ri,
                cell_txts[ri][ci],
                ha="center",
                va="center",
                fontsize=8.1,
                fontweight="bold",
                color="white" if mat[ri, ci] == 1 else "#1C2833",
            )
    ax_m.set_xticks(np.arange(len(stages_keys)))
    ax_m.set_xticklabels([cn for _, cn in stages_keys], fontsize=8.8)
    ax_m.set_yticks(np.arange(len(rows_20c)))
    ax_m.set_yticklabels(y_labels, fontsize=8.8)
    ax_m.set_xticks(np.arange(-0.5, len(stages_keys), 1), minor=True)
    ax_m.set_yticks(np.arange(-0.5, len(rows_20c), 1), minor=True)
    ax_m.grid(which="minor", color="white", lw=1.6)
    ax_m.tick_params(which="minor", bottom=False, left=False)
    ax_m.set_title("B. 8 冻结候选 × 7 阶段独立核验矩阵（灰=未达 红=冲突 黄=几过/缺证 绿=有限过）", fontsize=9.8, fontweight="bold")

    fig.suptitle(
        "exp20：基于 exp18 第四轮预测感知的 C06 货架完整抓取规划与独立安全核验（离线，eligible_for_physical_submission=False）",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    out_png = viz_dir / "exp20_shelf_side_view_and_stage_matrix.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png.relative_to(out_dir))
