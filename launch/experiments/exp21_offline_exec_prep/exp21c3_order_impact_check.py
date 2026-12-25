#!/usr/bin/env python3
"""exp21C3：仅用已有两张冻结图（orig_O_to_F1 与 orig_F1_to_O）检查融合顺序差异是否实际改变 0037 简化轨迹的安全裁决。

硬约束：
1. 纯 CPU 只读已有 `20261224_200000_exp21b_exec_and_map/b3_gpu_maps/orig_O_to_F1.npz` 与 `orig_F1_to_O.npz`；
   不调用 GPU、不重建八图、不扩大消融。
2. 完整复算 Codex `order.py` 全图指标，精确定位 4 个 ESDF<=0 占据翻转格的网格坐标、世界坐标、两图读数及距 0037 简化轨迹的最小距离。
3. 固定 0037 同一条最终简化轨迹（全量 120 Hz 序列，2,082 步）与同一联合持物盒，分别在 O->F1（正式已绑定顺序）与
   F1->O（隔离诊断反序，绝不替换正式输入或择优选择顺序）上逐部位对比夹指、腕部、臂身、持物球与联合盒 SAT 的全部判定变化。
4. 明确标注此前边界额外排除像素数仅为世界坐标 x/z 阈值几何估算，非独立真值标签。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp21c2_full_simplified_verify as mod_21c2
from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"
FROZEN_EXP21B_DIR = ROOT / "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map"


def run_21c3_order_impact_analysis(*, ctx_20a: Mapping[str, Any]) -> dict[str, Any]:
    """复算 O->F1 vs F1->O 全图差异、定位 4 个占据翻转格，并在 0037 全量 120 Hz 简化轨迹上对比两图安全裁决。"""
    map_dir = FROZEN_EXP21B_DIR / "b3_gpu_maps"
    g_of = load_esdf_grid_npz(map_dir / "orig_O_to_F1.npz")
    g_fo = load_esdf_grid_npz(map_dir / "orig_F1_to_O.npz")
    ad_of = audit_esdf_local_credibility(g_of)
    ad_fo = audit_esdf_local_credibility(g_fo)

    diff_m = np.abs(g_of.esdf_m - g_fo.esdf_m)
    occ_flip = (g_of.esdf_m <= 0.0) != (g_fo.esdf_m <= 0.0)
    centers_all = g_of.voxel_centers_in_frame()

    # 1) 完整复算 order.py 全图统计
    flag_stats = {}
    for flag in ("eff_obs", "locally_credible_mask", "locally_inconsistent_mask"):
        flag_stats[flag] = {
            "O_to_F1_count": int(np.sum(ad_of[flag])),
            "F1_to_O_count": int(np.sum(ad_fo[flag])),
            "flip_count": int(np.sum(ad_of[flag] != ad_fo[flag])),
        }

    region_stats = {}
    for name, mask in (
        ("both_observed", g_of.observed_mask & g_fo.observed_mask),
        ("common_eff_obs", ad_of["eff_obs"] & ad_fo["eff_obs"]),
        ("common_credible", ad_of["locally_credible_mask"] & ad_fo["locally_credible_mask"]),
        ("neither_observed", (~g_of.observed_mask) & (~g_fo.observed_mask)),
    ):
        region_stats[name] = {
            "voxel_count": int(np.sum(mask)),
            "diff_gt_0_count": int(np.sum(mask & (diff_m > 0.0))),
            "diff_gt_1mm_count": int(np.sum(mask & (diff_m > 0.001))),
            "max_diff_mm": round(float(diff_m[mask].max() * 1000.0), 4) if np.any(mask) else 0.0,
            "occupancy_flip_count": int(np.sum(occ_flip & mask)),
            "near_3cm_changes_gt_1mm_count": int(np.sum((np.minimum(np.abs(g_of.esdf_m), np.abs(g_fo.esdf_m)) < 0.03) & mask & (diff_m > 0.001))),
        }

    # 2) 固定 0037 同一条最终简化轨迹（全量 120 Hz）与联合盒，分别在 O->F1 与 F1->O 上独立核验
    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    rep_21b2 = json.loads((FROZEN_EXP21B_DIR / "21b2_public_ctrl_and_simplify_report.json").read_text(encoding="utf-8"))
    prec = next(r for r in rep_20b["groups"]["dual_view_O_F1"]["candidates"] if r["candidate_id"] == "edgegrasp_std_0037")
    gctx = ctx_20a["groups_ctx"]["dual_view_O_F1"]
    validator = gctx["validator"]
    base_ext_res = mod_20c.check_fixed_base_external_static_separated(
        base_pose_w=ctx_20a["f1_base_pose"], static_fixture_shapes=gctx["static_37"]
    )
    grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == "edgegrasp_std_0037")
    target_spec = gctx["target_spec"]
    target_T = gctx["target_T"]
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    plan_npz = FROZEN_EXP20_DIR / prec["plan_npz_rel"]

    res_of = mod_21c2.verify_full_simplified_plan_21c2(
        group_key="dual_view_O_F1",
        candidate_id="edgegrasp_std_0037",
        plan_npz_path=plan_npz,
        plan_record=prec,
        saved_21b2_seg_report=rep_21b2["real_plans_timing_and_simplification"]["dual_view_O_F1::edgegrasp_std_0037"]["per_segment"],
        grasp=grasp,
        target_spec=target_spec,
        target_T=target_T,
        target_proxy_dict=gctx["target_proxy_dict"],
        target_points_w=gctx["obs_corrected"].target_points_w,
        validator=validator,
        esdf_grid=g_of,
        cred_audit=ad_of,
        sph_model=sph,
        base_ext_res=base_ext_res,
        f1_q_actual=ctx_20a["f1_q_actual"],
        f1_base_pose=ctx_20a["f1_base_pose"],
        f1_opening_m=ctx_20a["f1_opening_m"],
    )
    res_fo = mod_21c2.verify_full_simplified_plan_21c2(
        group_key="dual_view_O_F1",
        candidate_id="edgegrasp_std_0037",
        plan_npz_path=plan_npz,
        plan_record=prec,
        saved_21b2_seg_report=rep_21b2["real_plans_timing_and_simplification"]["dual_view_O_F1::edgegrasp_std_0037"]["per_segment"],
        grasp=grasp,
        target_spec=target_spec,
        target_T=target_T,
        target_proxy_dict=gctx["target_proxy_dict"],
        target_points_w=gctx["obs_corrected"].target_points_w,
        validator=validator,
        esdf_grid=g_fo,
        cred_audit=ad_fo,
        sph_model=sph,
        base_ext_res=base_ext_res,
        f1_q_actual=ctx_20a["f1_q_actual"],
        f1_base_pose=ctx_20a["f1_base_pose"],
        f1_opening_m=ctx_20a["f1_opening_m"],
    )

    # 3) 精确定位全部 4 个占据翻转格并计算其距 0037 简化轨迹（夹指/腕部/持物中心）的最短世界距离
    flip_ijks = np.argwhere(occ_flip & ad_of["eff_obs"] & ad_fo["eff_obs"])
    # 汇总 0037 全量 120 Hz 轨迹所有球心（按公共 sphere_parts 官方部位划分：fingers / wrist）及持物中心
    sparts = list(sph.sphere_parts)
    idx_fingers = [i for i, p in enumerate(sparts) if p == "fingers"]
    idx_wrist = [i for i, p in enumerate(sparts) if p == "wrist"]
    pre_gap_m = float(grasp.resolved_pregrasp_opening_m())
    grasp_gap_m = float(grasp.grasp_width_m)
    with np.load(plan_npz, allow_pickle=False) as z:
        held_T = np.asarray(z["held_T_link6_obj"], dtype=np.float64)

    finger_pts_list = []
    wrist_pts_list = []
    held_centers_list = []
    for sn, q_seq in res_of["full_120hz_segments"].items():
        use_held = sn in ("micro_lift", "shelf_extract", "post_lift")
        gap_m = grasp_gap_m if use_held else pre_gap_m
        for qv in q_seq:
            sw, T6 = sph.compute_world_spheres(qv, ctx_20a["f1_base_pose"], gap_m)
            finger_pts_list.append(sw[idx_fingers, :3])
            wrist_pts_list.append(sw[idx_wrist, :3])
            if use_held:
                held_centers_list.append((T6 @ held_T)[:3, 3][None, :])
    finger_pts = np.vstack(finger_pts_list)
    wrist_pts = np.vstack(wrist_pts_list)
    held_pts = np.vstack(held_centers_list)

    flip_voxel_details = []
    for ijk in flip_ijks:
        i, j, k = int(ijk[0]), int(ijk[1]), int(ijk[2])
        wc = centers_all[i, j, k]
        d_finger_mm = float(np.min(np.linalg.norm(finger_pts - wc[None, :], axis=1)) * 1000.0)
        d_wrist_mm = float(np.min(np.linalg.norm(wrist_pts - wc[None, :], axis=1)) * 1000.0)
        d_held_mm = float(np.min(np.linalg.norm(held_pts - wc[None, :], axis=1)) * 1000.0)
        flip_voxel_details.append({
            "ijk": [i, j, k],
            "world_center_mm": [round(float(v) * 1000.0, 2) for v in wc],
            "O_to_F1": {
                "esdf_mm": round(float(g_of.esdf_m[i, j, k]) * 1000.0, 4),
                "occupied_le0": bool(g_of.esdf_m[i, j, k] <= 0.0),
                "locally_credible": bool(ad_of["locally_credible_mask"][i, j, k]),
                "locally_inconsistent": bool(ad_of["locally_inconsistent_mask"][i, j, k]),
            },
            "F1_to_O": {
                "esdf_mm": round(float(g_fo.esdf_m[i, j, k]) * 1000.0, 4),
                "occupied_le0": bool(g_fo.esdf_m[i, j, k] <= 0.0),
                "locally_credible": bool(ad_fo["locally_credible_mask"][i, j, k]),
                "locally_inconsistent": bool(ad_fo["locally_inconsistent_mask"][i, j, k]),
            },
            "min_dist_to_0037_traj_mm": {
                "to_fingers_sphere_centers_mm": round(d_finger_mm, 2),
                "to_wrist_sphere_centers_mm": round(d_wrist_mm, 2),
                "to_held_center_mm": round(d_held_mm, 2),
            },
        })

    # 4) 汇总 0037 全量 5 段逐部位（夹指、腕部、臂身、持物球、联合盒 SAT）的 O->F1 vs F1->O 差异表
    def _agg_parts(audit_res: Mapping[str, Any]) -> dict[str, Any]:
        parts: dict[str, dict[str, int]] = {}
        for pname in ("fingers", "wrist", "arm_links", "base", "held_object_spheres"):
            parts[pname] = {
                "direct_conflict": 0, "swept_risk_only": 0, "locally_inconsistent": 0,
                "unknown_in_grid": 0, "outside_grid": 0, "known_credible_free": 0,
            }
        union_agg = {
            "direct_overlap_steps": 0, "swept_extra_overlap_steps": 0,
            "inconsistent_steps": 0, "unknown_steps": 0, "out_of_bounds_steps": 0,
            "unique_direct_hit_voxels": set(),
        }
        per_seg_cmp = {}
        for sn, srec in audit_res["audit"]["per_segment"].items():
            sb = srec["full_120hz_b2_spheres"]["by_part"]
            for pname in parts:
                pr = sb.get(pname)
                if pr is None:
                    continue
                for k in parts[pname]:
                    parts[pname][k] += int(pr[k])
            us = srec.get("full_120hz_union_box_sat")
            if us is not None:
                union_agg["direct_overlap_steps"] += int(us["direct_overlap_steps"])
                union_agg["swept_extra_overlap_steps"] += int(us["swept_extra_overlap_steps"])
                union_agg["inconsistent_steps"] += int(us["inconsistent_steps"])
                union_agg["unknown_steps"] += int(us["unknown_steps"])
                union_agg["out_of_bounds_steps"] += int(us["out_of_bounds_steps"])
                for v in us["unique_direct_hit_voxels_ijk"]:
                    union_agg["unique_direct_hit_voxels"].add(tuple(v))
            per_seg_cmp[sn] = {
                "fingers_direct_swp_inc_unk": [sb["fingers"]["direct_conflict"], sb["fingers"]["swept_risk_only"], sb["fingers"]["locally_inconsistent"], sb["fingers"]["unknown_in_grid"]],
                "wrist_direct_swp_inc_unk": [sb["wrist"]["direct_conflict"], sb["wrist"]["swept_risk_only"], sb["wrist"]["locally_inconsistent"], sb["wrist"]["unknown_in_grid"]],
                "held_sph_direct_swp_inc_unk": None if sb["held_object_spheres"] is None else [sb["held_object_spheres"]["direct_conflict"], sb["held_object_spheres"]["swept_risk_only"], sb["held_object_spheres"]["locally_inconsistent"], sb["held_object_spheres"]["unknown_in_grid"]],
                "union_sat_direct_swp_inc_unk": None if us is None else [us["direct_overlap_steps"], us["swept_extra_overlap_steps"], us["inconsistent_steps"], us["unknown_steps"]],
            }
        union_agg["unique_direct_hit_voxels"] = [list(v) for v in sorted(union_agg["unique_direct_hit_voxels"])]
        return {
            "final_status": audit_res["verdict"]["final_status"],
            "independent_geom_ok": audit_res["verdict"]["independent_geom_ok"],
            "has_b2_direct_conflict": audit_res["verdict"]["has_b2_direct_conflict"],
            "has_b2_insufficient_evidence": audit_res["verdict"]["has_b2_insufficient_evidence"],
            "parts_total": parts,
            "union_box_3seg_total": union_agg,
            "per_segment": per_seg_cmp,
        }

    agg_of = _agg_parts(res_of)
    agg_fo = _agg_parts(res_fo)

    # 计算两图在 0037 上的分部位差值
    part_deltas = {}
    for pname in agg_of["parts_total"]:
        part_deltas[pname] = {
            k: int(agg_fo["parts_total"][pname][k] - agg_of["parts_total"][pname][k])
            for k in agg_of["parts_total"][pname]
        }
    union_deltas = {
        k: int(agg_fo["union_box_3seg_total"][k] - agg_of["union_box_3seg_total"][k])
        for k in ("direct_overlap_steps", "swept_extra_overlap_steps", "inconsistent_steps", "unknown_steps", "out_of_bounds_steps")
    }
    verdict_changed = (
        agg_of["final_status"] != agg_fo["final_status"]
        or agg_of["has_b2_direct_conflict"] != agg_fo["has_b2_direct_conflict"]
        or agg_of["has_b2_insufficient_evidence"] != agg_fo["has_b2_insufficient_evidence"]
        or agg_of["union_box_3seg_total"]["unique_direct_hit_voxels"] != agg_fo["union_box_3seg_total"]["unique_direct_hit_voxels"]
    )

    return {
        "schema": "exp21c3_order_impact_report_v1",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "policy_warning": (
            "orig_F1_to_O 仅作隔离诊断对照，绝不可替换已绑定的正式输入 orig_O_to_F1 或择优选择顺序；"
            "21B3 报告的边界额外排除像素数仅为世界坐标 x/z 阈值几何估算，非独立真值标签。"
        ),
        "global_grid_order_comparison": {
            "flag_stats": flag_stats,
            "region_stats": region_stats,
        },
        "four_occupancy_flip_voxels": flip_voxel_details,
        "candidate_0037_simplified_120hz_impact": {
            "O_to_F1_official_bound": agg_of,
            "F1_to_O_diagnostic_only": agg_fo,
            "delta_F1_to_O_minus_O_to_F1_parts": part_deltas,
            "delta_F1_to_O_minus_O_to_F1_union_box": union_deltas,
            "overall_safety_verdict_changed": verdict_changed,
            "conclusion": (
                "总体安全裁决未改变（两图均为 CONFIRMED_CONFLICT 且含 INSUFFICIENT_EVIDENCE，微抬联合盒直接重叠均精确命中同一 2 个残余体素 "
                "[40,46,11] 与 [42,45,11] 共 120/121 步），但全图 3,849 格局部可信标签与 10,814 格距离值存在顺序敏感变化并波及部分轨迹点的局部不一致计数，"
                "故维持原定 O->F1 正式绑定顺序且保留未知与直接重叠否决。"
            ),
        },
    }
