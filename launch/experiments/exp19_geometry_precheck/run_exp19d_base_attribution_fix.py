#!/usr/bin/env python3
"""exp19D: 固定底盘外部静态碰撞与机械臂自碰撞归因分离与四格对照验证（纯 CPU）。

严格隔离约束：
1. 只读 exp17 冻结 17b（B2 C06 0038）、exp19 冻结反例（20261224_144000 / 20261224_164000）、
   公共源码与冻结几何资产；零 exp18 读取、零 exp18 导入、零公共源码修改、零 Isaac/GPU；
2. 保留 exp19C 旧函数（run_exp19c_base_static_check.check_fixed_base_static_obstacles 与
   merge_verifier_with_base_static_check）原样不动，直接复现 Codex 发现的误归因反例，再与
   exp19D 分离补查逐项对照；
3. 严格拆分：
   - base_external：仅检查固定底盘 6 个 base_footprint 子形状相对已知静态结构的 15 轴 OBB 净空
     （2.0 mm 门限），数学上与机械臂关节角 q_arm 和夹爪开度无关；
   - arm_self：完整保留公开 UsdCollisionValidator.check_path 的原自碰判据、最近对与原因，
     绝不通过去掉自碰消除误报；
   - combined_veto：仅按实际来源独立汇总否决原因，合并器严格单调且 INPUT_INVALID 优先；
4. 未提供静态障碍时显式报告检查范围，不声称覆盖未知空间或仅 ESDF 障碍；
5. 自动新建时间戳目录并拒绝覆盖已有非空归档；全程 eligible_for_physical_submission = False。
"""
from __future__ import annotations

import argparse
from datetime import datetime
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
import run_exp19c_base_static_check as exp19c_mod
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import OFFLINE_USD_COLLIDERS_PATH
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import compute_target_proxy_sha256
from mobile_manipulator.kinematics.chain import get_joint_limits_rad
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    OUTSIDE_GRID_POLICY_STATIC_DECLARED,
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    verify_pregrasp_trajectory,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)


EXP19C_FROZEN_DIR = (
    ROOT / "generated/experiments/exp19_geometry_precheck/20261224_164000_exp19c_base_static_check"
)

# Codex 独立复核报告（docs/reviews/2026-12/20261224_1649_exp18_r4_exp19c.md）给出的舒适限位内离线自碰反例关节角（rad）
CODEX_SELF_COLLISION_COUNTEREXAMPLE_Q_RAD = np.array(
    [0.129401849, 0.538019702, -1.140624484, -0.196062899, 1.920113203, -1.394980571],
    dtype=np.float64,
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


def check_fixed_base_external_static_only(
    *,
    base_pose_w: Sequence[float],
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    static_clearance_m: float = 0.002,
) -> dict[str, Any]:
    """仅检查固定底盘 6 个 base_footprint 子形状相对已知静态结构的 15 轴 OBB 外部净空。

    关键设计不变量：
    - 输入不接受机械臂关节角 q_arm 或夹爪开度，静态环境不变时输出严格不随臂姿变化；
    - 复用 UsdCollisionValidator.from_observed_scene 保留无动态真值泄漏护栏；
    - 与公开 validator.check_path(..., check_groups=('base',)) 的 min_external_clearance_m
      交叉核对（仅核对外部字段，绝不混入 path_res.valid 中的自碰结果）；
    - 未提供静态障碍时显式声明检查范围，绝不声称覆盖未知空间或 ESDF 障碍。
    """
    bp = tuple(float(v) for v in base_pose_w)
    if len(bp) != 3 or not all(math.isfinite(v) for v in bp):
        raise ValueError(f"Invalid base_pose_w: {base_pose_w!r}")

    validator = UsdCollisionValidator.from_observed_scene(list(static_fixture_shapes), [])
    T_base = _base_root_transform(bp)
    static_boxes = [(str(s["path"]), world_box(s, {})) for s in validator.scene_shapes]
    raw_colliders = json.loads(OFFLINE_USD_COLLIDERS_PATH.read_text(encoding="utf-8"))
    meta_by_path = {str(s["path"]): s for s in raw_colliders["robot_shapes"]}

    per_shape_rows: list[dict[str, Any]] = []
    overall_min_m = float("inf")
    overall_closest_pair: list[str] | None = None

    for path_r, body_r, grp_r, c_loc, h_loc, _rad_r in validator._robot_meta:
        if grp_r != "base":
            continue
        if body_r != "base_footprint":
            raise RuntimeError(f"Unexpected base-group body name: {body_r!r}")
        box_a = (T_base[:3, :3] @ c_loc + T_base[:3, 3], T_base[:3, :3], h_loc)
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
                "participated_in_base_external_check": True,
                "min_external_clearance_mm": round(min_s * 1000.0, 4) if math.isfinite(min_s) else None,
                "closest_static_path": closest_static,
                "violated_threshold": violated,
                "conservatism_note": cons_note,
            }
        )

    if len(per_shape_rows) != 6:
        raise RuntimeError(f"Expected exactly 6 enabled base shapes, got {len(per_shape_rows)}")

    # 用标称零位交叉校验公开 validator.check_path(..., check_groups=('base',)) 的外部净空字段（绝不读取 valid 中的自碰）
    q_dummy = np.zeros(6, dtype=np.float64)
    ext_cross = validator.check_path(
        q_dummy,
        q_dummy,
        bp,
        {},
        stage="exp19d_base_external_cross_check",
        check_groups=("base",),
        external_clearance_m=float(static_clearance_m),
        self_clearance_m=0.003,
        finger_gap_m=0.05,
    )
    if len(static_boxes) > 0:
        if abs(overall_min_m - float(ext_cross.min_external_clearance_m)) > 1e-6:
            raise RuntimeError(
                f"Base external min mismatch: direct={overall_min_m} vs check_path={ext_cross.min_external_clearance_m}"
            )
        if overall_closest_pair != (list(ext_cross.closest_external_pair) if ext_cross.closest_external_pair else None):
            raise RuntimeError(
                f"Base closest external pair mismatch: {overall_closest_pair} vs {ext_cross.closest_external_pair}"
            )

    n_viol = sum(1 for r in per_shape_rows if r["violated_threshold"])
    base_ext_ok = bool(n_viol == 0)
    if len(static_boxes) == 0:
        check_scope = "no_static_fixtures_provided"
        scope_note = (
            "未提供任何已知静态障碍（n_static_fixtures_checked=0）；"
            "base_external_ok=True 仅表示静态列表中零违规，绝不表示未知空间、ESDF 障碍或未建模障碍安全。"
        )
        ext_reason = "no_static_fixtures_provided_unchecked_unknown_and_esdf"
    else:
        check_scope = "fixed_base_known_static_fixtures_only"
        scope_note = (
            f"仅在固定底盘位姿下检查全部 6 个 base_footprint 形状对 {len(static_boxes)} 个已声明静态结构的"
            f" 15 轴 OBB 外部净空（门限 {static_clearance_m * 1000.0:.1f} mm）；不覆盖未知空间、仅 ESDF 障碍或未建模障碍。"
        )
        ext_reason = (
            "ok"
            if base_ext_ok
            else f"base_external_static_collision({overall_min_m * 1000.0:.3f}mm:{overall_closest_pair})"
        )

    return {
        "fixed_base_pose_only": True,
        "independent_of_arm_pose": True,
        "static_check_scope": check_scope,
        "covers_unknown_space": False,
        "covers_esdf_only_obstacles": False,
        "covers_unmodeled_obstacles": False,
        "scope_note": scope_note,
        "base_pose_w": [round(v, 6) for v in bp],
        "static_clearance_threshold_mm": round(float(static_clearance_m) * 1000.0, 3),
        "n_static_fixtures_checked": len(static_boxes),
        "n_base_shapes_checked": len(per_shape_rows),
        "base_external_ok": base_ext_ok,
        "base_external_violation_count": int(n_viol),
        "min_base_external_clearance_mm": round(overall_min_m * 1000.0, 4) if math.isfinite(overall_min_m) else None,
        "closest_base_external_pair": overall_closest_pair,
        "base_external_reason": ext_reason,
        "per_shape_participation": per_shape_rows,
    }


def check_arm_self_collision_only(
    *,
    base_pose_w: Sequence[float],
    q_traj_or_single_rad: np.ndarray,
    finger_gap_m: float,
    self_clearance_m: float = 0.003,
) -> dict[str, Any]:
    """独立执行机械臂/夹爪自碰撞检查，完整保留公开 UsdCollisionValidator.check_path 的原自碰判据。

    通过空静态场景（scene_shapes=[]）调用公开 check_path，确保外部违规绝不掩盖自碰判据、最近对与原因；
    同时兼容单构型 (6,) 与多航点轨迹 (N, 6)。
    """
    bp = tuple(float(v) for v in base_pose_w)
    q_arr = np.asarray(q_traj_or_single_rad, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr.reshape(1, 6)
    if q_arr.ndim != 2 or q_arr.shape[1] != 6 or q_arr.shape[0] < 1:
        raise ValueError(f"Expected q shape (6,) or (N, 6), got {q_arr.shape}")

    validator_empty = UsdCollisionValidator.from_observed_scene([], [])
    segs: list[tuple[np.ndarray, np.ndarray]] = (
        [(q_arr[0], q_arr[0])]
        if len(q_arr) == 1
        else [(q_arr[i], q_arr[i + 1]) for i in range(len(q_arr) - 1)]
    )

    arm_self_ok = True
    min_self_m = float("inf")
    closest_pair: list[str] | None = None
    first_viol_reason: str | None = None
    first_viol_pair: list[str] | None = None
    first_viol_seg: int | None = None
    total_samples = 0

    for seg_i, (qa, qb) in enumerate(segs):
        res = validator_empty.check_path(
            qa,
            qb,
            bp,
            {},
            stage=f"exp19d_arm_self_seg{seg_i}",
            check_groups=(),
            external_clearance_m=0.002,
            self_clearance_m=float(self_clearance_m),
            finger_gap_m=float(finger_gap_m),
        )
        total_samples += int(res.samples_checked)
        if float(res.min_self_clearance_m) < min_self_m:
            min_self_m = float(res.min_self_clearance_m)
            closest_pair = list(res.closest_self_pair) if res.closest_self_pair else None
        if not res.valid:
            arm_self_ok = False
            if first_viol_reason is None:
                first_viol_reason = str(res.reason)
                first_viol_pair = list(res.closest_self_pair) if res.closest_self_pair else None
                first_viol_seg = int(seg_i)

    return {
        "criterion_source": "UsdCollisionValidator.check_path(empty_scene_self_collision_only)",
        "self_clearance_threshold_mm": round(float(self_clearance_m) * 1000.0, 3),
        "n_waypoints": int(len(q_arr)),
        "n_segments_checked": int(len(segs)),
        "total_samples_checked": int(total_samples),
        "arm_self_ok": bool(arm_self_ok),
        "min_self_clearance_mm": round(min_self_m * 1000.0, 4) if math.isfinite(min_self_m) else None,
        "closest_self_pair": closest_pair,
        "first_violation_seg_idx": first_viol_seg,
        "first_violation_pair": first_viol_pair,
        "arm_self_reason": "ok" if arm_self_ok else str(first_viol_reason),
    }


def check_fixed_base_external_and_arm_self(
    *,
    base_pose_w: Sequence[float],
    q_traj_or_single_rad: np.ndarray,
    finger_gap_m: float,
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    static_clearance_m: float = 0.002,
    self_clearance_m: float = 0.003,
) -> dict[str, Any]:
    """exp19D 修订版实验侧补查：显式拆分固定底盘对外净空、机械臂自碰与综合否决。"""
    base_ext = check_fixed_base_external_static_only(
        base_pose_w=base_pose_w,
        static_fixture_shapes=static_fixture_shapes,
        static_clearance_m=static_clearance_m,
    )
    arm_self = check_arm_self_collision_only(
        base_pose_w=base_pose_w,
        q_traj_or_single_rad=q_traj_or_single_rad,
        finger_gap_m=finger_gap_m,
        self_clearance_m=self_clearance_m,
    )
    veto_sources: list[str] = []
    if not base_ext["base_external_ok"]:
        veto_sources.append("base_external_static_collision")
    if not arm_self["arm_self_ok"]:
        veto_sources.append("arm_self_collision")
    combined_ok = bool(base_ext["base_external_ok"] and arm_self["arm_self_ok"])
    return {
        "schema": "exp19d_separated_base_external_and_arm_self_v1",
        "eligible_for_physical_submission": False,
        "base_external": base_ext,
        "arm_self": arm_self,
        "combined_veto": {
            "combined_ok": combined_ok,
            "veto_triggered": not combined_ok,
            "veto_sources": veto_sources,
            "base_external_ok": bool(base_ext["base_external_ok"]),
            "arm_self_ok": bool(arm_self["arm_self_ok"]),
        },
    }


def merge_verifier_with_separated_check(
    original_result: Mapping[str, Any],
    sep_check: Mapping[str, Any],
) -> dict[str, Any]:
    """单调否决合并器（归因分离版）：绝不将失败/不足/无效提升为通过，且绝不把自碰误记为底盘外部静障碰撞。"""
    orig_status = str(original_result["overall_status"])
    orig_allow = bool(original_result.get("allow_offline_pregrasp_pass", False))
    issue_cats = list(original_result.get("issue_categories") or [])
    ev_subcats = list(original_result.get("evidence_subcategories") or [])
    conf_cats = list(original_result.get("conflict_categories") or [])

    base_ext = sep_check["base_external"]
    arm_self = sep_check["arm_self"]
    base_ext_ok = bool(base_ext["base_external_ok"])
    arm_self_ok = bool(arm_self["arm_self_ok"])
    veto_sources = list(sep_check["combined_veto"]["veto_sources"])

    added_conflict_categories: list[str] = []
    added_evidence_subcategories: list[str] = []

    if orig_status == STATUS_INPUT_INVALID:
        merged_status = STATUS_INPUT_INVALID
        merged_allow = False
        merge_action = "preserved_input_invalid_no_upgrade"
    elif (not base_ext_ok) or (not arm_self_ok):
        merged_status = STATUS_CONFIRMED_CONFLICT
        merged_allow = False
        if STATUS_CONFIRMED_CONFLICT not in issue_cats:
            issue_cats.insert(0, STATUS_CONFIRMED_CONFLICT)
        if "direct_geometric_or_limit_conflict" not in ev_subcats:
            ev_subcats.insert(0, "direct_geometric_or_limit_conflict")

        if not base_ext_ok:
            if "base_static_fixture_collision" not in conf_cats:
                conf_cats.append("base_static_fixture_collision")
                added_conflict_categories.append("base_static_fixture_collision")
            if "base_static_fixture_obb_violation" not in ev_subcats:
                ev_subcats.append("base_static_fixture_obb_violation")
                added_evidence_subcategories.append("base_static_fixture_obb_violation")

        if not arm_self_ok:
            if "self_collision" not in conf_cats:
                conf_cats.append("self_collision")
                added_conflict_categories.append("self_collision")
            if "arm_self_collision_obb_violation" not in ev_subcats:
                ev_subcats.append("arm_self_collision_obb_violation")
                added_evidence_subcategories.append("arm_self_collision_obb_violation")

        src_tag = "+".join(veto_sources)
        merge_action = (
            f"vetoed_to_confirmed_conflict_by_{src_tag}_from_{orig_status.lower()}"
            if orig_status != STATUS_CONFIRMED_CONFLICT
            else f"confirmed_conflict_retained_with_{src_tag}"
        )
    else:
        merged_status = orig_status
        merged_allow = orig_allow
        merge_action = "preserved_original_verdict"

    # 运行时硬不变量检验（-O 安全）：
    # 1) 严禁单调性倒退（绝不把拒绝提升为允许）
    if orig_status in (STATUS_INPUT_INVALID, STATUS_CONFIRMED_CONFLICT, STATUS_INSUFFICIENT_EVIDENCE):
        if merged_status == STATUS_LIMITED_OFFLINE_PASS or merged_allow:
            raise RuntimeError(f"Monotonicity violation: orig={orig_status} -> merged={merged_status}")
    if (not orig_allow) and merged_allow:
        raise RuntimeError("Monotonicity violation: allow_offline_pregrasp_pass flipped False->True")
    # 2) 严禁归因污染：底盘外部无违规时绝不可写入 base_static_fixture_collision
    if base_ext_ok and ("base_static_fixture_collision" in conf_cats):
        raise RuntimeError("Attribution bug: base_static_fixture_collision recorded when base_external_ok=True!")

    return {
        "original_status": orig_status,
        "original_allow_offline_pregrasp_pass": orig_allow,
        "base_external_ok": base_ext_ok,
        "arm_self_ok": arm_self_ok,
        "combined_ok": bool(base_ext_ok and arm_self_ok),
        "veto_sources": veto_sources,
        "min_base_external_clearance_mm": base_ext["min_base_external_clearance_mm"],
        "closest_base_external_pair": base_ext["closest_base_external_pair"],
        "min_self_clearance_mm": arm_self["min_self_clearance_mm"],
        "closest_self_pair": arm_self["closest_self_pair"],
        "merged_status": merged_status,
        "merged_allow_offline_pregrasp_pass": bool(merged_allow),
        "eligible_for_physical_submission": False,
        "merge_action": merge_action,
        "added_conflict_categories": added_conflict_categories,
        "added_evidence_subcategories": added_evidence_subcategories,
        "merged_issue_categories": issue_cats,
        "merged_evidence_subcategories": ev_subcats,
        "merged_conflict_categories": conf_cats,
    }


def build_minimal_public_integration_plan() -> list[dict[str, Any]]:
    """若将来经 Codex 评审决定接入公共 pregrasp_safety_verifier.py，所需的最小改动清单（本轮绝不改动公共源码）。"""
    return [
        {
            "step": 1,
            "target_file": "mobile_manipulator/planning/pregrasp_safety_verifier.py",
            "location": "_check_static_and_self_single_config (L884-L963) 及 verify_pregrasp_trajectory (L1379-L1484)",
            "minimal_change": (
                "保持逐采样点循环中 _check_static_and_self_single_config 仅查 ('arm','gripper') 外部静障与自碰不变，"
                "在循环外对固定 base_pose_w 一次性计算全部 6 个 base_footprint 子形状相对 static_boxes 的 15 轴 OBB 净空"
                "（2.0 mm 门限），避免在 150+ 样本上重复做相同底盘静态检查，且从源头上使底盘外部净空不依赖臂姿。"
            ),
        },
        {
            "step": 2,
            "target_file": "mobile_manipulator/planning/pregrasp_safety_verifier.py",
            "location": "conflicts_summary / all_conflict_categories / first_conflict / clearances_and_margins (L1337-L1484, L1911-L1920)",
            "minimal_change": (
                "新增独立冲突项 base_static_fixture_collision 与字段 base_static_external_check（含 6 形状净空、"
                "最近对、检查范围声明、轮子 OBB 保守性注记），与已有 static_fixture_collision（臂/指）及 self_collision 严格分离，"
                "绝不通过 UsdCollisionValidator.check_path(...).valid 混入自碰结论。"
            ),
        },
        {
            "step": 3,
            "target_file": "mobile_manipulator/planning/pregrasp_safety_verifier.py",
            "location": "outside_grid_evidence / limitations (L1857-L1874)",
            "minimal_change": (
                "当 static_fixture_shapes 为空时显式标记 base_static_check_scope='no_static_fixtures_provided'，"
                "并保留明示限制：仅覆盖固定底盘相对已知静态结构，不覆盖仅 ESDF 球欠覆盖（S5）与图外未建模障碍（S6b）。"
            ),
        },
        {
            "step": 4,
            "target_file": "tests/perception/test_exp16_robot_filter_and_safety_verifier.py (或新增公共测试)",
            "location": "定向回归测试",
            "minimal_change": (
                "合入公共核验器时必须同步纳入 2×2 四格对照（外部穿透 有/无 × 自碰 有/无）、臂姿不变性检查、"
                "原生 Cube 穿透 -5.834 mm 拦截及 INPUT_INVALID 优先单调守卫，并在 python3 -O -B 下通过。"
            ),
        },
    ]


def run_exp19d_audit(out_dir: Path) -> dict[str, Any]:
    """执行 exp19D 全部离线复算、2×2 四格对照、13 组原场景回归与清单归档（纯 CPU，零 exp18 依赖）。"""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 核验冻结输入清单（exp17 + exp19A/B + exp19C，严禁接触 exp18）
    exp17_check = exp19a_mod.verify_sha256_manifest(exp19a_mod.EXP17_ROOT / "manifest.sha256")
    exp19ab_check = exp19a_mod.verify_sha256_manifest(exp19c_mod.EXP19_FROZEN_PRECHECK_DIR / "manifest.sha256")
    exp19c_check = exp19a_mod.verify_sha256_manifest(EXP19C_FROZEN_DIR / "manifest.sha256")

    ctx = exp19a_mod.load_and_verify_frozen_inputs()
    frozen_ce = json.loads(exp19c_mod.EXP19_FROZEN_CE_PATH.read_text(encoding="utf-8"))
    base_cube_case = next(
        c for c in frozen_ce["counterexamples_and_controls"] if c["case_id"] == "base_exact_cube_corner_miss"
    )
    lo_cube = np.asarray(base_cube_case["obstacle_world_aabb"]["local_min_m"], dtype=np.float64)
    hi_cube = np.asarray(base_cube_case["obstacle_world_aabb"]["local_max_m"], dtype=np.float64)

    q_traj = ctx["q_traj_rad"]
    q0 = q_traj[0].copy()
    q_self_ce = CODEX_SELF_COLLISION_COUNTEREXAMPLE_Q_RAD.copy()
    q0_2wp = np.vstack([q0, q0])
    q_ce_2wp = np.vstack([q_self_ce, q_self_ce])

    bp = ctx["base_pose_w"]
    gap_m = ctx["pregrasp_opening_m"]
    esdf_b2 = ctx["esdf_grid"]
    pred_input = ctx["pred_input"]
    static_37 = list(pred_input["static_fixture_shapes"])
    target_proxy = pred_input["predicted_target_proxy"]
    bound_rec = pred_input["per_frame_report"]["bound_record"]

    # 核验原 q0 与反例 q_self_ce 的舒适限位余量（确认反例确在舒适限位内）
    lim_comfort = get_joint_limits_rad("comfort")
    lim_hw = get_joint_limits_rad("raw_hw_offline_diag_only")

    def _joint_margin_summary(q_vec: np.ndarray) -> dict[str, Any]:
        c_m = np.minimum(q_vec - lim_comfort[:, 0], lim_comfort[:, 1] - q_vec)
        h_m = np.minimum(q_vec - lim_hw[:, 0], lim_hw[:, 1] - q_vec)
        return {
            "q_rad": [round(float(v), 9) for v in q_vec],
            "q_deg": [round(float(np.rad2deg(v)), 4) for v in q_vec],
            "within_comfort_limits": bool(np.all(c_m >= -1e-4)),
            "min_comfort_margin_deg": round(float(np.rad2deg(np.min(c_m))), 4),
            "min_comfort_margin_joint": ARM_CONTROL_CFG.joint_names[int(np.argmin(c_m))],
            "min_hw_margin_deg": round(float(np.rad2deg(np.min(h_m))), 4),
        }

    q0_limits = _joint_margin_summary(q0)
    q_ce_limits = _joint_margin_summary(q_self_ce)
    if not q_ce_limits["within_comfort_limits"]:
        raise RuntimeError(f"Counterexample q_self_ce unexpectedly outside comfort limits: {q_ce_limits}")

    # 构造复用场景对象（完全沿用 exp19C 几何）
    obs_cube_shape = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19D/BaseCubeCorner/geometry/mesh", lo_cube, hi_cube
    )
    grid_full_20mm_cube = exp19a_mod.build_synthetic_esdf_grid(
        center_w=(0.55, 0.0, 0.45),
        shape_xyz=(80, 60, 60),
        voxel_size_m=0.02,
        obstacle_aabbs_w=[(lo_cube, hi_cube)],
        name="exp19d_full_20mm_base_cube_esdf",
    )
    clean_c06_grid = exp19a_mod.build_synthetic_esdf_grid(
        center_w=esdf_b2.center_pose_wxyz[:3],
        shape_xyz=tuple(int(v) for v in esdf_b2.shape_xyz),
        voxel_size_m=float(esdf_b2.voxel_size_m),
        obstacle_aabbs_w=[],
        name="exp19d_clean_known_free_c06_local_grid",
    )

    validator_tmp = UsdCollisionValidator.from_observed_scene(static_37, [])
    poses0 = validator_tmp._robot_body_poses(bp, q0, finger_gap_m=gap_m)
    colliders_raw = ctx["colliders_raw"]
    enabled_robot_shapes = [s for s in colliders_raw["robot_shapes"] if s.get("enabled") and "local_min" in s]
    link2_sh = next(s for s in enabled_robot_shapes if str(s["body"]) == "xarm_link2")
    l2_c = world_box(link2_sh, poses0)[0]

    obs_oob_base = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19D/OOBStaticHitBase/geometry/mesh",
        np.array([0.08, -0.10, 0.04]),
        np.array([0.24, 0.10, 0.14]),
    )
    obs_oob_arm = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19D/OOBStaticHitRearArm/geometry/mesh",
        np.array([l2_c[0] - 0.05, l2_c[1] - 0.05, l2_c[2] - 0.05]),
        np.array([l2_c[0] + 0.05, l2_c[1] + 0.05, l2_c[2] + 0.05]),
    )
    obs_oob_far = exp19a_mod.make_world_aabb_shape(
        "/World/Scene/Exp19D/OOBStaticFarAway/geometry/mesh",
        np.array([-1.60, 1.40, 0.20]),
        np.array([-1.40, 1.60, 0.40]),
    )

    def _run_pair_comparison(
        case_id: str,
        category: str,
        *,
        q_in: np.ndarray,
        esdf_in,
        static_in: list[dict[str, Any]],
        policy: str,
        expected_hash: str | None = None,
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
        # 保留 exp19C 旧函数结果以便逐项前后对比
        old_bchk = exp19c_mod.check_fixed_base_static_obstacles(
            base_pose_w=bp,
            q_ref_rad=q_in[0],
            finger_gap_m=gap_m,
            static_fixture_shapes=static_in,
            static_clearance_m=cfg.static_clearance_m,
        )
        old_merged = exp19c_mod.merge_verifier_with_base_static_check(orig, old_bchk)

        # exp19D 新分离检查 + 单调合并
        new_sep = check_fixed_base_external_and_arm_self(
            base_pose_w=bp,
            q_traj_or_single_rad=q_in,
            finger_gap_m=gap_m,
            static_fixture_shapes=static_in,
            static_clearance_m=cfg.static_clearance_m,
            self_clearance_m=cfg.self_clearance_m,
        )
        new_merged = merge_verifier_with_separated_check(orig, new_sep)

        online_sha = exp19a_mod.sha256_json_canonical(
            {
                "map_hash": esdf_in.map_version_hash(),
                "static_fixture_shapes": static_in,
                "policy": policy,
                "q_first": [round(float(v), 9) for v in q_in[0]],
                "n_wp": int(len(q_in)),
            }
        )
        return {
            "case_id": case_id,
            "category": category,
            "outside_grid_policy": policy,
            "online_input_sha256": online_sha,
            "original_verifier": {
                "overall_status": orig["overall_status"],
                "allow_offline_pregrasp_pass": orig["allow_offline_pregrasp_pass"],
                "issue_categories": orig.get("issue_categories", []),
                "evidence_subcategories": orig.get("evidence_subcategories", []),
                "conflict_categories": orig.get("conflict_categories", []),
                "input_invalid_reasons": orig.get("input_invalid_reasons", []),
                "min_static_fixture_clearance_mm": (orig.get("clearances_and_margins") or {}).get("min_static_fixture_clearance_mm"),
                "min_self_clearance_mm": (orig.get("clearances_and_margins") or {}).get("min_self_clearance_mm"),
                "closest_self_pair": (orig.get("clearances_and_margins") or {}).get("closest_self_pair"),
            },
            "old_exp19c": {
                "base_static_ok": old_bchk["base_static_ok"],
                "validator_check_path_valid": old_bchk["validator_check_path_valid"],
                "min_base_static_clearance_mm": old_bchk["min_base_static_clearance_mm"],
                "closest_base_static_pair": old_bchk["closest_base_static_pair"],
                "per_shape_any_violated": any(r["violated_threshold"] for r in old_bchk["per_shape_participation"]),
                "merged_status": old_merged["merged_status"],
                "merged_conflict_categories": old_merged["merged_conflict_categories"],
                "merged_evidence_subcategories": old_merged["merged_evidence_subcategories"],
            },
            "new_exp19d": {
                "separated_check": new_sep,
                "merged_verdict": new_merged,
            },
            "unresolved_gap_tag": unresolved_tag,
            "note": note,
        }

    # --- 2) 四格对照：外部穿透 有/无 × 自碰 有/无（同一站位、开度、局部图；另附真实 B2 对照） ---
    quadrant_matrix = [
        _run_pair_comparison(
            "Q00_no_ext_hit__no_self_hit__q0_clean_static_declared",
            "quadrant_0_0_no_ext_no_self",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="格(0,0) 无底盘外部穿透 × 无机械臂自碰（原 q0，37 静态结构）：底盘外碰通过(+312.977mm)，自碰通过，无否决。",
        ),
        _run_pair_comparison(
            "Q01_no_ext_hit__yes_self_hit__codex_ce_clean_static_declared",
            "quadrant_0_1_no_ext_yes_self",
            q_in=q_ce_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="格(0,1) 无底盘外部穿透 × 有机械臂自碰（Codex 反例 q，37 静态结构）：旧 exp19C 误报 base_static_ok=False 与 base_static_fixture_collision；新 exp19D 保持 CONFIRMED_CONFLICT 拒绝，但底盘外碰零违规(+312.977mm)、仅归因 self_collision(-23.9mm)。",
        ),
        _run_pair_comparison(
            "Q10_yes_ext_hit__no_self_hit__q0_oob_base_clean_static_declared",
            "quadrant_1_0_yes_ext_no_self",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="格(1,0) 有底盘外部穿透(-112.136mm) × 无机械臂自碰（原 q0）：仅触发 base_external_static_collision 否决，arm_self_ok=True。",
        ),
        _run_pair_comparison(
            "Q11_yes_ext_hit__yes_self_hit__codex_ce_oob_base_clean_static_declared",
            "quadrant_1_1_yes_ext_yes_self",
            q_in=q_ce_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="格(1,1) 有底盘外部穿透(-112.136mm) × 有机械臂自碰(-23.9mm)：双来源同时独立检出，veto_sources 同时保留 base_external_static_collision 与 arm_self_collision。",
        ),
        # 补充：在真实 B2 图 + 默认 require_sensor_evidence 下的 Codex 反例复算（保留全部图内未知，拒绝仅归因 self_collision）
        _run_pair_comparison(
            "Q01_real_b2_require_sensor__codex_ce_37_static",
            "quadrant_0_1_real_b2_default_policy",
            q_in=q_ce_2wp,
            esdf_in=esdf_b2,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            note="真实 B2 图 + 公共默认 require_sensor 下的 Codex 反例：底盘外碰通过(+312.977mm)，保留全部未知项，总拒绝 CONFIRMED_CONFLICT 仅归因于 self_collision。",
        ),
        # 补充：原生 Cube 穿透 (-5.834 mm) × 有自碰 (-23.9 mm) 联合双源校验
        _run_pair_comparison(
            "Q11_native_cube_ext_hit__yes_self_hit__codex_ce_require_sensor",
            "quadrant_1_1_native_cube_and_self",
            q_in=q_ce_2wp,
            esdf_in=grid_full_20mm_cube,
            static_in=[obs_cube_shape],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            include_bound_rec=False,
            note="原生 Cube 车体穿透(-5.834mm) × Codex 反例自碰(-23.9mm)：双来源同时独立检出，不互相遮盖。",
        ),
    ]

    # --- 3) 原始 13 组 exp19C 场景全量回归对照 ---
    original_13_regression = [
        _run_pair_comparison(
            "S1_base_exact_cube_known_static__require_sensor",
            "native_cube_known_static",
            q_in=q0_2wp,
            esdf_in=grid_full_20mm_cube,
            static_in=[obs_cube_shape],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            include_bound_rec=False,
            note="S1 原生 Cube 已知静态穿透(-5.834mm)：仍由 base_external_static_collision 稳定拦截为 CONFIRMED_CONFLICT。",
        ),
        _run_pair_comparison(
            "S2a_oob_known_static_hit_base__clean_static_declared",
            "oob_known_static_base_hit",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="S2a 图外已知静障穿底盘（static_declared）：仍拦截为 CONFIRMED_CONFLICT。",
        ),
        _run_pair_comparison(
            "S2b_oob_known_static_hit_base__clean_require_sensor",
            "oob_known_static_base_hit",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            note="S2b 图外已知静障穿底盘（require_sensor）：仍拦截为 CONFIRMED_CONFLICT 并保留图外项。",
        ),
        _run_pair_comparison(
            "S2c_oob_known_static_hit_base__real_b2_require_sensor",
            "oob_known_static_base_hit",
            q_in=q0_2wp,
            esdf_in=esdf_b2,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            note="S2c 真实 B2 图外已知静障穿底盘：仍拦截为 CONFIRMED_CONFLICT 并保留全部未知项。",
        ),
        _run_pair_comparison(
            "S3_oob_known_static_hit_rear_arm__require_sensor",
            "rear_arm_positive_control",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_arm],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            note="S3 后臂阳性对照：底盘外部通过(+198.943mm)、自碰通过，单调保留原 CONFIRMED_CONFLICT。",
        ),
        _run_pair_comparison(
            "S4a_oob_known_static_far_away__clean_require_sensor",
            "far_away_negative_control",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            note="S4a 远离阴性（require_sensor）：严格保留原 INSUFFICIENT_EVIDENCE。",
        ),
        _run_pair_comparison(
            "S4b_oob_known_static_far_away__clean_static_declared",
            "far_away_negative_control",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="S4b 远离阴性（static_declared）：保留 LIMITED_OFFLINE_PASS（不可物理提交）。",
        ),
        _run_pair_comparison(
            "S5_esdf_only_base_cube_not_in_static__require_sensor",
            "esdf_only_unresolved_gap",
            q_in=q0_2wp,
            esdf_in=grid_full_20mm_cube,
            static_in=[],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            include_bound_rec=False,
            unresolved_tag="UNRESOLVED_ESDF_ONLY_SPHERE_UNDERCOVERAGE",
            note="S5 仅 ESDF 底盘 Cube（未入 static_fixture）：显式标注 no_static_fixtures_provided，仍标未解决缺口。",
        ),
        _run_pair_comparison(
            "S6a_eval_only_unmodeled_hit_base__clean_require_sensor",
            "eval_only_unmodeled_oob",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            unresolved_tag="PROTECTED_BY_REQUIRE_SENSOR_REFUSAL_NOT_DETECTED",
            note="S6a 仅评估端图外底盘障碍（require_sensor）：在线输入同 S4a，靠拒放保底未检出。",
        ),
        _run_pair_comparison(
            "S6b_eval_only_unmodeled_hit_base__clean_static_declared",
            "eval_only_unmodeled_oob",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_far],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            unresolved_tag="UNRESOLVED_UNMODELED_OOB_NO_OMNIDIRECTIONAL_SENSOR",
            note="S6b 仅评估端图外底盘障碍（static_declared）：在线输入同 S4b，仍标未解决缺口（无全向传感）。",
        ),
        _run_pair_comparison(
            "S7a_real_0038_b2_61wp__require_sensor",
            "real_0038_trajectory",
            q_in=q_traj,
            esdf_in=esdf_b2,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            note="S7a 原始 61 航点 0038（B2 require_sensor）：底盘外部与全轨迹自碰均通过，严格保留 INSUFFICIENT_EVIDENCE。",
        ),
        _run_pair_comparison(
            "S7b_real_0038_b2_61wp__static_declared",
            "real_0038_trajectory",
            q_in=q_traj,
            esdf_in=esdf_b2,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            note="S7b 原始 61 航点 0038（B2 static_declared）：底盘外部与全轨迹自碰均通过，严格保留 INSUFFICIENT_EVIDENCE。",
        ),
        _run_pair_comparison(
            "S8_input_invalid_monotonicity_guard",
            "monotonicity_input_invalid",
            q_in=q0_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37,
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            expected_hash="0000000000000000",
            note="S8 INPUT_INVALID 优先守卫（原 q0）：即使外部与自碰通过仍严格保持 INPUT_INVALID。",
        ),
        _run_pair_comparison(
            "S8b_input_invalid_priority_even_under_self_and_base_conflict",
            "monotonicity_input_invalid",
            q_in=q_ce_2wp,
            esdf_in=clean_c06_grid,
            static_in=static_37 + [obs_oob_base],
            policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED,
            expected_hash="0000000000000000",
            note="S8b INPUT_INVALID 绝对优先守卫：即使同时存在底盘外碰与自碰，输入无效依然优先返回 INPUT_INVALID。",
        ),
    ]

    # --- 4) 运行时硬不变量验证（-O 安全） ---
    q_by_id = {c["case_id"]: c for c in quadrant_matrix}
    r_by_id = {c["case_id"]: c for c in original_13_regression}

    # (a) 静态环境不变时，底盘外部结果严格不随臂姿变化！
    inv_no_ext = (
        q_by_id["Q00_no_ext_hit__no_self_hit__q0_clean_static_declared"]["new_exp19d"]["separated_check"]["base_external"]
        == q_by_id["Q01_no_ext_hit__yes_self_hit__codex_ce_clean_static_declared"]["new_exp19d"]["separated_check"]["base_external"]
    )
    inv_yes_ext = (
        q_by_id["Q10_yes_ext_hit__no_self_hit__q0_oob_base_clean_static_declared"]["new_exp19d"]["separated_check"]["base_external"]
        == q_by_id["Q11_yes_ext_hit__yes_self_hit__codex_ce_oob_base_clean_static_declared"]["new_exp19d"]["separated_check"]["base_external"]
    )
    if not (inv_no_ext and inv_yes_ext):
        raise RuntimeError(f"Arm-pose invariance failed: inv_no_ext={inv_no_ext}, inv_yes_ext={inv_yes_ext}")

    # (b) 复现 Codex 误归因反例并核验新分离函数精确修复
    q01 = q_by_id["Q01_no_ext_hit__yes_self_hit__codex_ce_clean_static_declared"]
    if not (
        q01["old_exp19c"]["base_static_ok"] is False
        and q01["old_exp19c"]["per_shape_any_violated"] is False
        and ("base_static_fixture_collision" in q01["old_exp19c"]["merged_conflict_categories"])
        and q01["new_exp19d"]["separated_check"]["base_external"]["base_external_ok"] is True
        and q01["new_exp19d"]["separated_check"]["base_external"]["base_external_violation_count"] == 0
        and abs(q01["new_exp19d"]["separated_check"]["base_external"]["min_base_external_clearance_mm"] - 312.977) < 0.01
        and q01["new_exp19d"]["separated_check"]["arm_self"]["arm_self_ok"] is False
        and abs(q01["new_exp19d"]["separated_check"]["arm_self"]["min_self_clearance_mm"] - (-23.9)) < 0.5
        and q01["new_exp19d"]["merged_verdict"]["merged_status"] == STATUS_CONFIRMED_CONFLICT
        and ("self_collision" in q01["new_exp19d"]["merged_verdict"]["merged_conflict_categories"])
        and ("base_static_fixture_collision" not in q01["new_exp19d"]["merged_verdict"]["merged_conflict_categories"])
    ):
        raise RuntimeError(f"Q01 counterexample attribution invariant failed: {q01}")

    # (c) 格 (1, 1) 同时保留双来源
    q11 = q_by_id["Q11_yes_ext_hit__yes_self_hit__codex_ce_oob_base_clean_static_declared"]
    if q11["new_exp19d"]["separated_check"]["combined_veto"]["veto_sources"] != [
        "base_external_static_collision",
        "arm_self_collision",
    ]:
        raise RuntimeError(f"Q11 dual veto sources mismatch: {q11['new_exp19d']['separated_check']['combined_veto']}")

    # (d) 原 13 组全部回归核验 + 严禁原先拒绝变为允许
    for row in quadrant_matrix + original_13_regression:
        orig_allow = bool(row["original_verifier"]["allow_offline_pregrasp_pass"])
        new_allow = bool(row["new_exp19d"]["merged_verdict"]["merged_allow_offline_pregrasp_pass"])
        if (not orig_allow) and new_allow:
            raise RuntimeError(f"Refused case flipped to allowed in {row['case_id']}!")

    if r_by_id["S1_base_exact_cube_known_static__require_sensor"]["new_exp19d"]["merged_verdict"]["merged_status"] != STATUS_CONFIRMED_CONFLICT:
        raise RuntimeError("S1 must remain CONFIRMED_CONFLICT")
    if r_by_id["S2a_oob_known_static_hit_base__clean_static_declared"]["new_exp19d"]["merged_verdict"]["merged_status"] != STATUS_CONFIRMED_CONFLICT:
        raise RuntimeError("S2a must remain CONFIRMED_CONFLICT")
    if r_by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["new_exp19d"]["separated_check"]["base_external"]["static_check_scope"] != "no_static_fixtures_provided":
        raise RuntimeError("S5 must explicitly report no_static_fixtures_provided")
    if r_by_id["S5_esdf_only_base_cube_not_in_static__require_sensor"]["new_exp19d"]["merged_verdict"]["merged_status"] != STATUS_LIMITED_OFFLINE_PASS:
        raise RuntimeError("S5 must remain explicitly flagged unresolved gap")
    if r_by_id["S6b_eval_only_unmodeled_hit_base__clean_static_declared"]["new_exp19d"]["merged_verdict"]["merged_status"] != STATUS_LIMITED_OFFLINE_PASS:
        raise RuntimeError("S6b must remain explicitly flagged unresolved gap")
    if r_by_id["S8_input_invalid_monotonicity_guard"]["new_exp19d"]["merged_verdict"]["merged_status"] != STATUS_INPUT_INVALID:
        raise RuntimeError("S8 must remain INPUT_INVALID")
    if r_by_id["S8b_input_invalid_priority_even_under_self_and_base_conflict"]["new_exp19d"]["merged_verdict"]["merged_status"] != STATUS_INPUT_INVALID:
        raise RuntimeError("S8b must prioritize INPUT_INVALID")

    # --- 5) 写出输入清单、主报告、输出清单与 manifest.sha256 ---
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    in_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        exp19a_mod.TRAJ_0038_B2_PATH,
        exp19a_mod.MAP_C06_B2_PATH,
        exp19a_mod.PRED_INPUT_C06_PATH,
        exp19c_mod.EXP19_FROZEN_CE_PATH,
        EXP19C_FROZEN_DIR / "19c_base_static_check_report.json",
        ROOT / "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        ROOT / "mobile_manipulator/scene/usd_collision_validator.py",
        ROOT / "launch/experiments/exp19_geometry_precheck/run_exp19c_base_static_check.py",
    ]
    input_manifest = {
        "schema": "exp19d_base_attribution_fix_input_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "exp17_manifest_check": exp17_check,
        "exp19ab_frozen_manifest_check": exp19ab_check,
        "exp19c_frozen_manifest_check": exp19c_check,
        "exp18_isolation_declared": {"reads_exp18_data": False, "imports_exp18_code": False},
        "predicted_target_proxy_sha256": compute_target_proxy_sha256(target_proxy),
        "input_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": exp19a_mod.sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in in_files
        ],
    }

    report_19d = {
        "schema": "exp19d_base_attribution_fix_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "public_verifier_unchanged": True,
        "exp19c_legacy_functions_preserved": True,
        "fixed_scene_parameters": {
            "base_pose_w": [round(float(v), 6) for v in bp],
            "pregrasp_opening_m": round(float(gap_m), 6),
            "n_static_fixtures_nominal": len(static_37),
            "static_clearance_threshold_mm": 2.0,
            "self_clearance_threshold_mm": 3.0,
        },
        "arm_pose_comparisons": {
            "original_q0": q0_limits,
            "codex_self_collision_counterexample_q": q_ce_limits,
        },
        "arm_pose_invariance_verified": {
            "base_external_identical_for_no_ext_hit_q0_vs_q_ce": bool(inv_no_ext),
            "base_external_identical_for_yes_ext_hit_q0_vs_q_ce": bool(inv_yes_ext),
        },
        "quadrant_matrix_2x2_and_controls": quadrant_matrix,
        "original_13_scenarios_regression": original_13_regression,
        "minimal_public_verifier_integration_plan": build_minimal_public_integration_plan(),
    }

    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "19d_base_attribution_fix_report.json").write_text(
        json.dumps(report_19d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    exp19a_mod.write_output_manifest_and_sha256(out_dir, input_manifest)
    return {
        "out_dir": str(out_dir),
        "report_19d": report_19d,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="exp19D 固定底盘外部碰撞与机械臂自碰归因分离验证（纯 CPU）。")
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
        out_dir = ROOT / "generated/experiments/exp19_geometry_precheck" / f"{ts}_exp19d_base_attribution_fix"

    res = run_exp19d_audit(out_dir)
    rep = res["report_19d"]
    q01 = next(c for c in rep["quadrant_matrix_2x2_and_controls"] if c["case_id"].startswith("Q01_no_ext"))
    print(f"[exp19D] out_dir={res['out_dir']}")
    print(
        f"[exp19D] Q01 old_base_ok={q01['old_exp19c']['base_static_ok']} "
        f"old_confs={q01['old_exp19c']['merged_conflict_categories']} -> "
        f"new_base_ext_ok={q01['new_exp19d']['separated_check']['base_external']['base_external_ok']} "
        f"new_arm_self_ok={q01['new_exp19d']['separated_check']['arm_self']['arm_self_ok']} "
        f"new_confs={q01['new_exp19d']['merged_verdict']['merged_conflict_categories']}"
    )
    print(f"[exp19D] arm_pose_invariance={rep['arm_pose_invariance_verified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
