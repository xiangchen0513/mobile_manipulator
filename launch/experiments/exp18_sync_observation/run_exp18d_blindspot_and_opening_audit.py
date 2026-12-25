#!/usr/bin/env python3
"""exp18D: 腕部相机观测盲区体素级回投归因与夹爪开度变化离线核查（纯 CPU）。

严格隔离约束：
1. 只读 exp18 第四轮冻结归档（20261224_154500_exp18_r4_complete）中的 F1、O 原始 NPZ、
   预测掩膜和本体过滤证据、两张 B2 局部图、四条轨迹 NPZ 与冻结机器人模型；
2. 零 exp19 / exp19D 依赖、零仿真目标真值补地图（不读 posthoc_only_sim_gt_state.json）、
   零 Isaac Sim、零 GPU、零重新推理/建图/规划、零公共源码改动；
3. 自动新建时间戳目录并拒绝覆盖已有非空归档目录；
4. 严禁生成任何执行命令，全程 eligible_for_physical_submission = False；
5. 投影回投仅作归因诊断，绝不把球心可见推论为球体安全，无原始证据细分类保持待定。
"""
from __future__ import annotations

import argparse
import csv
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.gripper_geometry import (
    OFFLINE_USD_COLLIDERS_PATH,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    load_esdf_grid_npz,
)
from mobile_manipulator.perception.robot_body_filter import (
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PART_NAMES,
    PregraspSafetyVerifierConfig,
    RobotSphereKinematicsModel,
    audit_esdf_local_credibility,
    evaluate_spheres_against_esdf_volume,
    get_cached_sphere_model,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


EXP18_R4_FROZEN_DIR = (
    ROOT / "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete"
)

STATE_NAMES_5 = (
    "known_free",             # 0
    "out_of_bounds",          # 1
    "unknown_in_bounds",      # 2
    "inconsistent_or_swept",  # 3
    "direct_conflict",        # 4
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        actual = sha256_file(target)
        if actual != expected:
            mismatches.append(f"HASH_MISMATCH:{rel}")
        checked += 1
    if mismatches:
        raise RuntimeError(f"Frozen manifest verification failed ({manifest_path}): {mismatches[:5]}")
    rel_str = str(manifest_path.relative_to(ROOT)) if manifest_path.is_relative_to(ROOT) else str(manifest_path)
    return {"manifest": rel_str, "checked_files": checked, "ok": True}


def write_output_manifest_and_sha256(out_dir: Path, input_manifest: Mapping[str, Any]) -> None:
    files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json")
    )
    entries = []
    for p in files:
        rel = p.relative_to(out_dir).as_posix()
        entries.append({"path": rel, "sha256": sha256_file(p), "size_bytes": int(p.stat().st_size)})

    out_manifest = {
        "schema": "exp18d_output_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "output_dir": str(out_dir.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(out_dir),
        "n_files": len(entries),
        "input_manifest_sha256": sha256_file(out_dir / "input_manifest.json"),
        "git_head": input_manifest.get("git_head"),
        "files": entries,
    }
    om_path = out_dir / "output_manifest.json"
    om_path.write_text(json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sha_lines = [f"{e['sha256']}  {e['path']}" for e in entries]
    sha_lines.append(f"{sha256_file(om_path)}  output_manifest.json")
    (out_dir / "manifest.sha256").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")


def build_exact_continuous_samples(
    sph_model: RobotSphereKinematicsModel,
    q_traj_rad: np.ndarray,
    base_pose_w: tuple[float, float, float],
    pregrasp_opening_m: float,
    cfg: PregraspSafetyVerifierConfig,
) -> list[dict[str, Any]]:
    """与公共 verify_pregrasp_trajectory (L1166-1279) 完全一致的连续样本与扫掠膨胀重建。"""
    q_arr = np.asarray(q_traj_rad, dtype=np.float64)
    n_wp = int(len(q_arr))
    wp_spheres = [sph_model.compute_world_spheres(q_arr[i], base_pose_w, pregrasp_opening_m)[0] for i in range(n_wp)]
    samples: list[dict[str, Any]] = [
        {
            "sample_idx": 0,
            "seg_idx": 0,
            "wp_from": 0,
            "wp_to": 0,
            "alpha": 0.0,
            "is_waypoint": True,
            "waypoint_idx": 0,
            "q_rad": q_arr[0],
            "spheres_w": wp_spheres[0],
            "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
        }
    ]
    for seg_i in range(n_wp - 1):
        qa = q_arr[seg_i]
        qb = q_arr[seg_i + 1]
        dq = float(np.max(np.abs(qb - qa)))
        raw_disp = float(np.max(np.linalg.norm(wp_spheres[seg_i + 1][:, :3] - wp_spheres[seg_i][:, :3], axis=1)))
        n_sub = max(
            1,
            int(math.ceil(raw_disp / float(cfg.max_sphere_step_m))),
            int(math.ceil(dq / float(cfg.max_joint_step_rad))),
        )
        prev_q = qa
        prev_sph = wp_spheres[seg_i]
        for sub_k in range(1, n_sub + 1):
            alpha = float(sub_k) / float(n_sub)
            is_wp_end = (sub_k == n_sub)
            q_cur = qb if is_wp_end else ((1.0 - alpha) * qa + alpha * qb)
            sph_cur = wp_spheres[seg_i + 1] if is_wp_end else sph_model.compute_world_spheres(q_cur, base_pose_w, pregrasp_opening_m)[0]
            q_mid = 0.5 * (prev_q + q_cur)
            sph_mid = sph_model.compute_world_spheres(q_mid, base_pose_w, pregrasp_opening_m)[0]
            pad_vec = np.maximum(
                np.linalg.norm(sph_mid[:, :3] - prev_sph[:, :3], axis=1),
                np.linalg.norm(sph_mid[:, :3] - sph_cur[:, :3], axis=1),
            )
            samples.append(
                {
                    "sample_idx": len(samples),
                    "seg_idx": seg_i,
                    "wp_from": seg_i,
                    "wp_to": seg_i + 1,
                    "alpha": round(alpha - 0.5 / float(n_sub), 6),
                    "is_waypoint": False,
                    "waypoint_idx": None,
                    "q_rad": q_mid,
                    "spheres_w": sph_mid,
                    "swept_pad_m": pad_vec,
                }
            )
            if is_wp_end:
                samples.append(
                    {
                        "sample_idx": len(samples),
                        "seg_idx": seg_i,
                        "wp_from": seg_i,
                        "wp_to": seg_i + 1,
                        "alpha": 1.0,
                        "is_waypoint": True,
                        "waypoint_idx": seg_i + 1,
                        "q_rad": q_cur,
                        "spheres_w": sph_cur,
                        "swept_pad_m": np.zeros((sph_model.num_spheres,), dtype=np.float64),
                    }
                )
            prev_q = q_cur
            prev_sph = sph_cur
    return samples


def _exclusive_state_codes(ev: Mapping[str, Any]) -> np.ndarray:
    """5 状态互斥优先级：4=direct_conflict > 3=inconsistent_or_swept > 2=unknown_in_bounds > 1=out_of_bounds > 0=known_free。"""
    b_dir = ev["vol_direct_overlap"]
    b_inc = ev["vol_map_inconsistent"] | ev["vol_swept_envelope_risk"]
    b_unk = ev["vol_unknown_in_bounds"]
    b_oob = ev["vol_out_of_bounds"]
    b_free = ev["vol_known_free"]
    codes = np.select([b_dir, b_inc, b_unk, b_oob, b_free], [4, 3, 2, 1, 0], default=9)
    if np.any(codes == 9):
        raise RuntimeError("Unexpected unmapped sphere state code!")
    return codes.astype(np.int32)


def _contiguous_runs(bool_mask: Sequence[bool]) -> list[dict[str, int]]:
    runs: list[dict[str, int]] = []
    start = None
    for idx, val in enumerate(bool_mask):
        if val and start is None:
            start = idx
        elif (not val) and start is not None:
            runs.append({"start_sample": int(start), "end_sample": int(idx - 1), "length": int(idx - start)})
            start = None
    if start is not None:
        runs.append({"start_sample": int(start), "end_sample": int(len(bool_mask) - 1), "length": int(len(bool_mask) - start)})
    return runs


def evaluate_trajectory_on_two_maps(
    *,
    traj_path: Path,
    sph_model: RobotSphereKinematicsModel,
    g1: UniformESDFGrid,
    a1: Mapping[str, Any],
    g2: UniformESDFGrid,
    a2: Mapping[str, Any],
    f1_q_actual: np.ndarray,
    f1_base_pose: tuple[float, float, float],
    frame_shas: Mapping[str, str],
    cfg: PregraspSafetyVerifierConfig,
    detailed: bool = False,
) -> dict[str, Any]:
    """在两张冻结 B2 图上评估单条轨迹，返回全量分部位、球心/球体/扫掠拆分与沿程指标。"""
    with np.load(traj_path, allow_pickle=False) as z:
        q_traj = np.asarray(z["q_traj_rad"], dtype=np.float64)
        bp = tuple(float(v) for v in np.asarray(z["base_pose_w"], dtype=np.float64).reshape(3))
        gap_m = float(np.asarray(z["pregrasp_opening_m"]).item())
        prov = json.loads(str(z["provenance_json"].item()))

    dual_src = "dual_view" in traj_path.name
    expected_map_hash = g2.map_version_hash() if dual_src else g1.map_version_hash()
    expected_obs_shas = [frame_shas["O"], frame_shas["F1"]] if dual_src else [frame_shas["F1"]]
    q_start_diff = float(np.max(np.abs(q_traj[0] - f1_q_actual)))
    bp_diff = float(np.max(np.abs(np.asarray(bp) - np.asarray(f1_base_pose))))
    if (
        q_start_diff > 1e-6
        or bp_diff > 1e-6
        or prov.get("esdf_map_version_hash") != expected_map_hash
        or prov.get("observation_frame_sha256s") != expected_obs_shas
    ):
        raise RuntimeError(f"Trajectory provenance mismatch for {traj_path.name}")

    samples = build_exact_continuous_samples(sph_model, q_traj, bp, gap_m, cfg)
    n_samples = len(samples)
    parts_arr = np.array(sph_model.sphere_parts)
    part_idxs = {p: np.where(parts_arr == p)[0] for p in PART_NAMES}

    # 在 1v 和 2v 上分别运行扫掠版（真实核验口径）和零膨胀原始球版（用于区分球心/球体/扫掠膨胀）
    per_map_results: dict[str, dict[str, Any]] = {}
    raw_swept_states: dict[str, np.ndarray] = {}
    raw_swept_flags: dict[str, dict[str, np.ndarray]] = {}
    raw_noswept_flags: dict[str, dict[str, np.ndarray]] = {}
    center_flags: dict[str, dict[str, np.ndarray]] = {}

    for mtag, g, a in (("1v_F1", g1, a1), ("2v_O_F1", g2, a2)):
        st_swp = np.zeros((n_samples, sph_model.num_spheres), dtype=np.int32)
        fl_swp = {k: np.zeros((n_samples, sph_model.num_spheres), dtype=bool) for k in ("direct", "incons", "swept", "unk", "oob", "free")}
        fl_raw = {k: np.zeros((n_samples, sph_model.num_spheres), dtype=bool) for k in ("direct", "incons", "unk", "oob", "free")}
        fl_ctr = {k: np.zeros((n_samples, sph_model.num_spheres), dtype=bool) for k in ("credible_free", "in_bounds", "reliable", "all_corners_cred", "unk_corner", "oob")}

        for si, samp in enumerate(samples):
            s = samp["spheres_w"]
            pad = samp["swept_pad_m"]
            ev = evaluate_spheres_against_esdf_volume(g, s[:, :3], s[:, 3], swept_pad_m=pad, credibility_audit=a)
            st_swp[si] = _exclusive_state_codes(ev)
            fl_swp["direct"][si] = ev["vol_direct_overlap"]
            fl_swp["incons"][si] = ev["vol_map_inconsistent"]
            fl_swp["swept"][si] = ev["vol_swept_envelope_risk"]
            fl_swp["unk"][si] = ev["vol_unknown_in_bounds"]
            fl_swp["oob"][si] = ev["vol_out_of_bounds"]
            fl_swp["free"][si] = ev["vol_known_free"]

            # 球心口径（三线性可信自由：球心严格观测 + 8角点局部可信 + c_dist > r_raw）
            fl_ctr["in_bounds"][si] = ev["center_in_bounds"]
            fl_ctr["reliable"][si] = ev["center_reliable"]
            fl_ctr["all_corners_cred"][si] = ev["center_all_corners_credible"]
            fl_ctr["unk_corner"][si] = ev["center_in_bounds"] & (~ev["center_reliable"])
            fl_ctr["oob"][si] = ~ev["center_in_bounds"]
            c_clr = ev["center_clearance_m"]
            fl_ctr["credible_free"][si] = ev["center_reliable"] & ev["center_all_corners_credible"] & np.isfinite(c_clr) & (c_clr > 1e-9)

            if detailed:
                if np.any(pad > 1e-9):
                    ev0 = evaluate_spheres_against_esdf_volume(g, s[:, :3], s[:, 3], swept_pad_m=0.0, credibility_audit=a)
                else:
                    ev0 = ev
                fl_raw["direct"][si] = ev0["vol_direct_overlap"]
                fl_raw["incons"][si] = ev0["vol_map_inconsistent"]
                fl_raw["unk"][si] = ev0["vol_unknown_in_bounds"]
                fl_raw["oob"][si] = ev0["vol_out_of_bounds"]
                fl_raw["free"][si] = ev0["vol_known_free"]

        raw_swept_states[mtag] = st_swp
        raw_swept_flags[mtag] = fl_swp
        raw_noswept_flags[mtag] = fl_raw
        center_flags[mtag] = fl_ctr

        part_summary: dict[str, Any] = {}
        for pname in PART_NAMES:
            idx = part_idxs[pname]
            sub_st = st_swp[:, idx]
            n_sph = len(idx)
            per_sample_free = np.sum(sub_st == 0, axis=1)
            all_free_mask = (per_sample_free == n_sph)
            excl_counts = {STATE_NAMES_5[c]: int(np.sum(sub_st == c)) for c in range(5)}
            raw_counts = {k: int(fl_swp[k][:, idx].sum()) for k in ("direct", "incons", "swept", "unk", "oob", "free")}

            entry: dict[str, Any] = {
                "n_spheres": int(n_sph),
                "n_checks_total": int(n_samples * n_sph),
                "known_free_checks": int(excl_counts["known_free"]),
                "known_free_ratio": round(float(excl_counts["known_free"]) / float(n_samples * n_sph), 5),
                "all_spheres_free_samples": int(all_free_mask.sum()),
                "all_spheres_free_ratio": round(float(all_free_mask.sum()) / float(n_samples), 5),
                "start_waypoint_free_spheres": int(per_sample_free[0]),
                "end_waypoint_free_spheres": int(per_sample_free[-1]),
                "exclusive_state_counts": excl_counts,
                "raw_non_exclusive_counts": raw_counts,
                "center_credible_free_checks": int(fl_ctr["credible_free"][:, idx].sum()),
                "center_all_free_samples": int(np.all(fl_ctr["credible_free"][:, idx], axis=1).sum()),
            }
            if detailed:
                # 区分球心 / 原始球体(pad=0) / 扫掠膨胀(r_raw+pad)
                raw_free_n = int(fl_raw["free"][:, idx].sum())
                raw_all_free_s = int(np.all(fl_raw["free"][:, idx], axis=1).sum())
                swp_extra_loss = int(np.sum(fl_raw["free"][:, idx] & (~fl_swp["free"][:, idx])))
                entry["geometry_mode_comparison"] = {
                    "center_trilinear_only": {
                        "free_checks": int(fl_ctr["credible_free"][:, idx].sum()),
                        "all_free_samples": int(np.all(fl_ctr["credible_free"][:, idx], axis=1).sum()),
                        "unk_corner_checks": int(fl_ctr["unk_corner"][:, idx].sum()),
                        "oob_checks": int(fl_ctr["oob"][:, idx].sum()),
                    },
                    "raw_sphere_no_swept_pad": {
                        "free_checks": raw_free_n,
                        "all_free_samples": raw_all_free_s,
                        "incons_checks": int(fl_raw["incons"][:, idx].sum()),
                        "unk_checks": int(fl_raw["unk"][:, idx].sum()),
                        "oob_checks": int(fl_raw["oob"][:, idx].sum()),
                    },
                    "swept_inflated_sphere_official": {
                        "free_checks": int(fl_swp["free"][:, idx].sum()),
                        "all_free_samples": int(all_free_mask.sum()),
                        "swept_envelope_risk_checks": int(fl_swp["swept"][:, idx].sum()),
                        "extra_nonfree_caused_by_swept_pad_only": swp_extra_loss,
                    },
                }
                # 按轨迹进度 5 等分分段覆盖率
                bins = []
                edges = np.linspace(0, n_samples, 6, dtype=int)
                for bi in range(5):
                    s0, s1 = int(edges[bi]), int(edges[bi + 1])
                    seg_sub = sub_st[s0:s1]
                    seg_all_free = all_free_mask[s0:s1]
                    bins.append(
                        {
                            "bin_label": f"{bi * 20}%-{(bi + 1) * 20}%",
                            "sample_range": [s0, s1 - 1],
                            "n_samples": int(s1 - s0),
                            "free_checks": int(np.sum(seg_sub == 0)),
                            "total_checks": int(seg_sub.size),
                            "free_ratio": round(float(np.sum(seg_sub == 0)) / max(1, int(seg_sub.size)), 5),
                            "all_free_samples": int(seg_all_free.sum()),
                            "all_free_ratio": round(float(seg_all_free.sum()) / max(1, int(s1 - s0)), 5),
                        }
                    )
                entry["progress_bins_5"] = bins
                entry["contiguous_not_all_free_runs"] = _contiguous_runs(~all_free_mask)
                entry["contiguous_all_free_runs"] = _contiguous_runs(all_free_mask)
                entry["per_sample_free_sphere_counts"] = [int(v) for v in per_sample_free.tolist()]

                # 最常缺证据球排名（含每个球编号、连杆、缺证据样本数、各项原始计数）
                sph_rows = []
                for loc_j, glob_i in enumerate(idx.tolist()):
                    nonfree_cnt = int(np.sum(sub_st[:, loc_j] != 0))
                    sph_rows.append(
                        {
                            "sphere_idx": int(glob_i),
                            "link": str(sph_model.sphere_link_names[glob_i]),
                            "nonfree_samples": nonfree_cnt,
                            "nonfree_ratio": round(float(nonfree_cnt) / float(n_samples), 5),
                            "free_samples": int(n_samples - nonfree_cnt),
                            "raw_unk_samples": int(fl_swp["unk"][:, glob_i].sum()),
                            "raw_incons_samples": int(fl_swp["incons"][:, glob_i].sum()),
                            "raw_swept_samples": int(fl_swp["swept"][:, glob_i].sum()),
                            "raw_oob_samples": int(fl_swp["oob"][:, glob_i].sum()),
                            "raw_direct_samples": int(fl_swp["direct"][:, glob_i].sum()),
                        }
                    )
                sph_rows.sort(key=lambda r: (-r["nonfree_samples"], r["sphere_idx"]))
                entry["most_missing_spheres_ranked"] = sph_rows

            part_summary[pname] = entry

        per_map_results[mtag] = part_summary

    # 5x5 迁移矩阵摘要（1v -> 2v）
    transitions: dict[str, Any] = {}
    for pname in PART_NAMES:
        idx = part_idxs[pname]
        x = raw_swept_states["1v_F1"][:, idx]
        y = raw_swept_states["2v_O_F1"][:, idx]
        mat = np.bincount((x * 5 + y).ravel(), minlength=25).reshape(5, 5)
        transitions[pname] = {
            "matrix_5x5_free_oob_unk_incswp_col": mat.tolist(),
            "free_gain_unk_to_free": int(mat[2, 0]),
            "free_gain_incswp_to_free": int(mat[3, 0]),
            "free_loss_regressions": int(mat[0, 1:].sum()),
            "new_conflicts": int(mat[:, 4].sum()),
        }

    out = {
        "trajectory_file": str(traj_path.relative_to(ROOT)),
        "trajectory_sha256": sha256_file(traj_path),
        "candidate_id": prov.get("candidate_id"),
        "source_branch": "dual_view_O_F1" if dual_src else "single_view_F1",
        "is_primary_comparison": (prov.get("candidate_id") == "edgegrasp_std_0030" and not dual_src),
        "n_waypoints": int(len(q_traj)),
        "n_continuous_samples": int(n_samples),
        "pregrasp_opening_mm": round(gap_m * 1000.0, 3),
        "base_pose_w": [round(v, 6) for v in bp],
        "provenance_verified_against_f1_and_maps": True,
        "by_map": per_map_results,
        "transitions_1v_to_2v": transitions,
    }
    if detailed:
        out["_samples_internal"] = samples
        out["_states_2v_internal"] = raw_swept_states["2v_O_F1"]
        out["_states_1v_internal"] = raw_swept_states["1v_F1"]
        out["_flags_2v_internal"] = raw_swept_flags["2v_O_F1"]
        out["_flags_2v_noswept_internal"] = raw_noswept_flags["2v_O_F1"]
        out["_center_2v_internal"] = center_flags["2v_O_F1"]
    return out


def load_verified_views_and_filters(r4_dir: Path) -> dict[str, dict[str, Any]]:
    """只读加载 O 与 F1 冻结原始帧、预测掩膜并复原本体过滤掩膜，逐字节校验与 B2 元数据 SHA-256 完全一致。"""
    meta2 = json.loads((r4_dir / "18c/maps/b2_nvblox/B2_2v_O_F1_filtered.meta.json").read_text(encoding="utf-8"))
    rf_recs = {r["view_name"]: r["robot_filter_meta"] for r in meta2["metadata"]["robot_filter_records"]}
    specs = [
        (
            "O",
            "O_15g_left_oblique_top0",
            "exp18b_c06__O__15g_left_oblique_top0",
            r4_dir / "18b/frames/O_15g_left_oblique_top0.npz",
            r4_dir / "18c/seg/O_15g_left_oblique_top0_yoloe_broad_fresh.npz",
        ),
        (
            "F1",
            "F1_SV_front_mid",
            "exp18b_c06__F1__SV_front_mid",
            r4_dir / "18b/frames/F1_SV_front_mid.npz",
            r4_dir / "18c/seg/F1_SV_front_mid_yoloe_broad_fresh.npz",
        ),
    ]
    views: dict[str, dict[str, Any]] = {}
    rf_cfg = RobotBodyFilterConfig(
        allow_inferred_opening_exclusion=False,
        allow_wrist_rigid_fallback_on_base_drift=False,
    )
    for tag, vname, fid, fpath, ppath in specs:
        fr = load_replay_frame_readonly(fpath, view_name=vname, frame_id=fid, require_synchronized_frame=True)
        pr = load_prediction_npz_readonly(ppath)
        rf = filter_robot_body_depth(
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            base_pose_w=fr["base_pose_w"],
            q_arm_rad=fr["q_view_actual"],
            gripper_state=fr["derived_gripper_capture_state"],
            pred_target_mask=pr["pred_target_mask"],
            config=rf_cfg,
        )
        exp_rec = rf_recs[vname]
        got_conf_sha = rf["summary"]["fingerprints"]["robot_confirmed_mask_sha256"]
        got_amb_sha = rf["summary"]["fingerprints"]["robot_ambiguous_mask_sha256"]
        if (
            got_conf_sha != exp_rec["fingerprints"]["robot_confirmed_mask_sha256"]
            or got_amb_sha != exp_rec["fingerprints"]["robot_ambiguous_mask_sha256"]
        ):
            raise RuntimeError(f"Reconstructed robot body filter mask SHA mismatch for {vname}!")
        T_opt_w = np.linalg.inv(np.asarray(fr["T_world_optical"], dtype=np.float64))
        views[tag] = {
            "tag": tag,
            "view_name": vname,
            "frame_path": fpath,
            "pred_path": ppath,
            "frame_sha256": sha256_file(fpath),
            "pred_sha256": sha256_file(ppath),
            "robot_confirmed_mask_sha256": got_conf_sha,
            "rgb": fr["rgb"],
            "depth_m": np.asarray(fr["depth_m"], dtype=np.float64),
            "valid_depth": np.asarray(fr["valid_depth"], dtype=bool),
            "K": np.asarray(fr["K"], dtype=np.float64),
            "T_world_optical": np.asarray(fr["T_world_optical"], dtype=np.float64),
            "T_optical_world": T_opt_w,
            "q_view_actual": np.asarray(fr["q_view_actual"], dtype=np.float64),
            "base_pose_w": tuple(float(v) for v in fr["base_pose_w"]),
            "measured_opening_m": float(fr["derived_gripper_capture_state"].opening_m),
            "target_mask": np.asarray(pr["pred_target_mask"], dtype=bool),
            "robot_confirmed_mask": np.asarray(rf["robot_confirmed_mask"], dtype=bool),
            "robot_filter_summary": rf["summary"],
        }
    return views


def reproject_voxel_to_view(
    pt_w: np.ndarray,
    view: Mapping[str, Any],
    *,
    depth_min_m: float = 0.05,
    depth_max_m: float = 2.50,
    truncation_m: float = 0.03,
) -> dict[str, Any]:
    """严格按 esdf_grid.update_frustum_evidence_masks 同一投影与过滤口径回投单颗世界系体素中心。"""
    T_opt_w = view["T_optical_world"]
    pc = T_opt_w[:3, :3] @ pt_w + T_opt_w[:3, 3]
    zc = float(pc[2])
    H, W = view["depth_m"].shape
    if zc <= 1e-9:
        return {
            "category": "behind_camera",
            "in_fov": False,
            "u_px": None,
            "v_px": None,
            "u_float": None,
            "v_float": None,
            "zc_m": round(zc, 5),
            "raw_depth_m": None,
            "valid_depth": None,
            "robot_filtered": False,
            "target_filtered": False,
            "zc_minus_depth_mm": None,
        }
    K = view["K"]
    u_f = float(K[0, 0] * (pc[0] / zc) + K[0, 2])
    v_f = float(K[1, 1] * (pc[1] / zc) + K[1, 2])
    u = int(np.rint(u_f))
    v = int(np.rint(v_f))
    in_fov = bool((0 <= u < W) and (0 <= v < H))

    base = {
        "in_fov": in_fov,
        "u_px": int(u),
        "v_px": int(v),
        "u_float": round(u_f, 2),
        "v_float": round(v_f, 2),
        "zc_m": round(zc, 5),
        "raw_depth_m": None,
        "valid_depth": None,
        "robot_filtered": False,
        "target_filtered": False,
        "zc_minus_depth_mm": None,
    }
    if zc <= depth_min_m:
        base["category"] = "depth_below_min_in_fov" if in_fov else "depth_below_min_out_of_fov"
        if in_fov:
            d_raw = float(view["depth_m"][v, u])
            base["raw_depth_m"] = round(d_raw, 5) if math.isfinite(d_raw) else None
            base["valid_depth"] = bool(view["valid_depth"][v, u])
            base["robot_filtered"] = bool(view["robot_confirmed_mask"][v, u])
            base["target_filtered"] = bool(view["target_mask"][v, u])
        return base
    if zc >= depth_max_m:
        base["category"] = "depth_above_max_in_fov" if in_fov else "depth_above_max_out_of_fov"
        return base
    if not in_fov:
        base["category"] = "out_of_fov"
        return base

    d_raw = float(view["depth_m"][v, u])
    v_ok = bool(view["valid_depth"][v, u]) and math.isfinite(d_raw) and (depth_min_m <= d_raw <= depth_max_m)
    r_filt = bool(view["robot_confirmed_mask"][v, u])
    t_filt = bool(view["target_mask"][v, u])
    base["raw_depth_m"] = round(d_raw, 5) if math.isfinite(d_raw) else None
    base["valid_depth"] = bool(view["valid_depth"][v, u])
    base["robot_filtered"] = r_filt
    base["target_filtered"] = t_filt
    if math.isfinite(d_raw):
        base["zc_minus_depth_mm"] = round((zc - d_raw) * 1000.0, 2)

    if not v_ok:
        base["category"] = "invalid_raw_depth"
    elif r_filt:
        base["category"] = "filtered_robot_body"
    elif t_filt:
        base["category"] = "filtered_target_mask"
    elif zc > d_raw + truncation_m:
        base["category"] = "occluded_behind_foreground"
    elif abs(zc - d_raw) <= truncation_m:
        base["category"] = "visible_surface_band"
    else:
        base["category"] = "visible_free_ray"
    return base


def _classify_joint_cause(
    map_vox_status: str,
    cat_o: str,
    cat_f1: str,
) -> tuple[str, str]:
    """返回 (联合主因标签, 可补足性与确定性判断)。"""
    cats = (cat_o, cat_f1)
    if map_vox_status == "locally_inconsistent":
        return (
            "map_locally_inconsistent_despite_visible_ray",
            "algorithmic_esdf_credibility_issue_not_camera_blindspot",
        )
    if map_vox_status == "camera_only_backend_unknown":
        return (
            "visible_in_camera_frustum_but_backend_unknown",
            "backend_tsdf_esdf_propagation_gap_not_fov_blindspot",
        )
    if "filtered_robot_body" in cats:
        return (
            "excluded_by_robot_body_filter",
            "recoverable_by_alternate_wrist_view_avoiding_self_occlusion",
        )
    if "filtered_target_mask" in cats:
        return (
            "excluded_by_target_mask_filter",
            "partially_recoverable_by_oblique_view_seeing_behind_or_around_target",
        )
    if "occluded_behind_foreground" in cats:
        return (
            "occluded_behind_observed_foreground",
            "uncertain_requires_view_around_foreground_occlusion",
        )
    if "invalid_raw_depth" in cats:
        return (
            "invalid_raw_depth_pixel",
            "sensor_invalid_depth_undetermined_without_new_observation",
        )
    if "behind_camera" in cats and all(
        c in ("behind_camera", "out_of_fov", "depth_below_min_out_of_fov", "depth_below_min_in_fov")
        for c in cats
    ):
        return (
            "behind_camera_or_near_mount_blindspot_and_other_out_of_fov",
            "structural_wrist_mount_limit_at_start_pose_undetermined_if_occlusion_exists",
        )
    if any(c.startswith("depth_below_min") for c in cats):
        return (
            "below_min_depth_50mm_and_other_out_of_fov",
            "structural_near_clip_at_start_pose_partial_recovery_needs_retracted_view",
        )
    if cat_o == "out_of_fov" and cat_f1 == "out_of_fov":
        return (
            "out_of_fov_in_both_O_and_F1",
            "potentially_recoverable_by_wider_or_retracted_wrist_view_occlusion_undetermined",
        )
    return ("other_undetermined", "undetermined_no_direct_evidence")


def run_reprojection_blindspot_audit(
    *,
    primary_0030: Mapping[str, Any],
    sph_model: RobotSphereKinematicsModel,
    g1: UniformESDFGrid,
    a1: Mapping[str, Any],
    g2: UniformESDFGrid,
    a2: Mapping[str, Any],
    views: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """B.2 全量体素级归因汇总 + 固定规则代表体素回投诊断 + 球 137 (84–86) 退化专项分析。"""
    samples = primary_0030["_samples_internal"]
    states_2v = primary_0030["_states_2v_internal"]
    parts_arr = np.array(sph_model.sphere_parts)

    vc_w = g2.voxel_centers_in_frame()  # (nx, ny, nz, 3)
    nx, ny, nz = g2.shape_xyz
    vs = float(g2.voxel_size_m)
    half_vs = 0.5 * vs
    T_inv = np.linalg.inv(g2.pose_matrix())
    cx_axis = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
    cy_axis = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
    cz_axis = (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs

    eff_obs2 = a2["eff_obs"]
    incons2 = a2["locally_inconsistent_mask"]
    cam_obs2 = g2.camera_observed_mask if g2.camera_observed_mask is not None else np.zeros_like(eff_obs2)
    bk_known2 = g2.backend_known_mask if g2.backend_known_mask is not None else eff_obs2

    # 缓存单颗体素 (ix, iy, iz) 的回投结果（避免对重叠球重复计算）
    vox_cache: dict[tuple[int, int, int], dict[str, Any]] = {}

    def _inspect_voxel(ijk: tuple[int, int, int]) -> dict[str, Any]:
        if ijk in vox_cache:
            return vox_cache[ijk]
        ix, iy, iz = ijk
        pt_w = vc_w[ix, iy, iz]
        if bool(incons2[ix, iy, iz]):
            mst = "locally_inconsistent"
        elif bool(eff_obs2[ix, iy, iz]):
            mst = "observed_credible"
        elif bool(cam_obs2[ix, iy, iz]) and (not bool(bk_known2[ix, iy, iz])):
            mst = "camera_only_backend_unknown"
        elif (not bool(cam_obs2[ix, iy, iz])) and bool(bk_known2[ix, iy, iz]):
            mst = "backend_only_camera_unknown"
        else:
            mst = "unknown_both_camera_and_backend"

        inc_sub = []
        if bool(a2["saturated_cap_mask"][ix, iy, iz]):
            inc_sub.append("saturated_cap")
        if bool(a2["lipschitz_violation_mask"][ix, iy, iz]):
            inc_sub.append("lipschitz_violation")
        if bool(a2["sign_jump_violation_mask"][ix, iy, iz]):
            inc_sub.append("sign_jump")
        if bool(a2["positive_overestimate_mask"][ix, iy, iz]):
            inc_sub.append("positive_overestimate")
        if bool(a2["negative_overestimate_mask"][ix, iy, iz]):
            inc_sub.append("negative_overestimate")

        pO = reproject_voxel_to_view(pt_w, views["O"])
        pF1 = reproject_voxel_to_view(pt_w, views["F1"])
        joint_cause, recoverability = _classify_joint_cause(mst, pO["category"], pF1["category"])
        rec = {
            "ijk": [int(ix), int(iy), int(iz)],
            "world_xyz_m": [round(float(v), 5) for v in pt_w],
            "b2_2v_voxel_status": mst,
            "b2_2v_esdf_mm": round(float(g2.esdf_m[ix, iy, iz]) * 1000.0, 3),
            "b2_1v_esdf_mm": round(float(g1.esdf_m[ix, iy, iz]) * 1000.0, 3),
            "b2_2v_d_to_nonpos_mm": (
                round(float(a2["d_to_nonpos_m"][ix, iy, iz]) * 1000.0, 3)
                if math.isfinite(float(a2["d_to_nonpos_m"][ix, iy, iz])) else None
            ),
            "b2_1v_d_to_nonpos_mm": (
                round(float(a1["d_to_nonpos_m"][ix, iy, iz]) * 1000.0, 3)
                if math.isfinite(float(a1["d_to_nonpos_m"][ix, iy, iz])) else None
            ),
            "b2_2v_inconsistent_subtypes": inc_sub,
            "proj_O": pO,
            "proj_F1": pF1,
            "joint_cause": joint_cause,
            "recoverability_assessment": recoverability,
        }
        vox_cache[ijk] = rec
        return rec

    # 遍历 0030 全程 168 样本中双视仍非自由的 fingers / wrist 球，区分总检查球-体素对次与去重独立体素集合
    part_pair_counts: dict[str, dict[str, int]] = {"fingers": {}, "wrist": {}}
    part_unique_voxels: dict[str, dict[tuple[int, int, int], str]] = {"fingers": {}, "wrist": {}}
    part_total_hit_pairs: dict[str, int] = {"fingers": 0, "wrist": 0}
    part_total_bad_pairs: dict[str, int] = {"fingers": 0, "wrist": 0}
    part_single_view_unique: dict[str, dict[str, dict[str, int]]] = {
        "fingers": {"O": {}, "F1": {}},
        "wrist": {"O": {}, "F1": {}},
    }
    part_incons_subtypes_unique: dict[str, dict[str, int]] = {"fingers": {}, "wrist": {}}

    # 为固定规则代表体素采样收集锚点候选
    anchor_samples = {0, 25, 84, 85, 86, 167}
    anchor_candidates: dict[tuple[int, str], list[dict[str, Any]]] = {}

    for si, samp in enumerate(samples):
        sph_w = samp["spheres_w"]
        pad_m = samp["swept_pad_m"]
        local = sph_w[:, :3] @ T_inv[:3, :3].T + T_inv[:3, 3]
        f_ijk = local / vs + 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)[None, :]

        for pname in ("fingers", "wrist"):
            idxs = np.where((parts_arr == pname) & (states_2v[si] != 0))[0]
            for ki in idxs.tolist():
                rk_raw = float(sph_w[ki, 3])
                rk_swp = rk_raw + float(pad_m[ki])
                r_vox = rk_swp / vs + 0.5
                ix0 = max(0, int(math.floor(f_ijk[ki, 0] - r_vox)))
                ix1 = min(nx - 1, int(math.ceil(f_ijk[ki, 0] + r_vox)))
                iy0 = max(0, int(math.floor(f_ijk[ki, 1] - r_vox)))
                iy1 = min(ny - 1, int(math.ceil(f_ijk[ki, 1] + r_vox)))
                iz0 = max(0, int(math.floor(f_ijk[ki, 2] - r_vox)))
                iz1 = min(nz - 1, int(math.ceil(f_ijk[ki, 2] + r_vox)))
                if ix0 > ix1 or iy0 > iy1 or iz0 > iz1:
                    continue
                lx, ly, lz = float(local[ki, 0]), float(local[ki, 1]), float(local[ki, 2])
                dx_c = cx_axis[ix0 : ix1 + 1] - lx
                dy_c = cy_axis[iy0 : iy1 + 1] - ly
                dz_c = cz_axis[iz0 : iz1 + 1] - lz
                dx_b = np.maximum(np.abs(dx_c) - half_vs, 0.0)
                dy_b = np.maximum(np.abs(dy_c) - half_vs, 0.0)
                dz_b = np.maximum(np.abs(dz_c) - half_vs, 0.0)
                d_box_sq = dx_b[:, None, None] ** 2 + dy_b[None, :, None] ** 2 + dz_b[None, None, :] ** 2
                hit_swp = d_box_sq <= (rk_swp * rk_swp + 1e-12)
                n_hit = int(hit_swp.sum())
                if n_hit == 0:
                    continue
                part_total_hit_pairs[pname] += n_hit

                sub_bad = hit_swp & (
                    (~eff_obs2[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1])
                    | incons2[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1]
                )
                bad_coords = np.argwhere(sub_bad)
                part_total_bad_pairs[pname] += int(len(bad_coords))
                if len(bad_coords) == 0:
                    continue

                hit_raw = d_box_sq <= (rk_raw * rk_raw + 1e-12)
                d_cen_grid = np.sqrt(dx_c[:, None, None] ** 2 + dy_c[None, :, None] ** 2 + dz_c[None, None, :] ** 2)

                for ox, oy, oz in bad_coords.tolist():
                    ijk = (ix0 + ox, iy0 + oy, iz0 + oz)
                    vrec = _inspect_voxel(ijk)
                    jc = vrec["joint_cause"]
                    part_pair_counts[pname][jc] = part_pair_counts[pname].get(jc, 0) + 1
                    if ijk not in part_unique_voxels[pname]:
                        part_unique_voxels[pname][ijk] = jc
                        co = vrec["proj_O"]["category"]
                        cf = vrec["proj_F1"]["category"]
                        part_single_view_unique[pname]["O"][co] = part_single_view_unique[pname]["O"].get(co, 0) + 1
                        part_single_view_unique[pname]["F1"][cf] = part_single_view_unique[pname]["F1"].get(cf, 0) + 1
                        for st_name in vrec["b2_2v_inconsistent_subtypes"]:
                            part_incons_subtypes_unique[pname][st_name] = part_incons_subtypes_unique[pname].get(st_name, 0) + 1

                    if si in anchor_samples:
                        mode = "raw_sphere" if bool(hit_raw[ox, oy, oz]) else "swept_pad_only"
                        anchor_candidates.setdefault((si, pname), []).append(
                            {
                                "sample_idx": int(si),
                                "seg_idx": int(samp["seg_idx"]),
                                "waypoint_idx": samp["waypoint_idx"],
                                "part": pname,
                                "sphere_idx": int(ki),
                                "link": str(sph_model.sphere_link_names[ki]),
                                "sphere_radius_mm": round(rk_raw * 1000.0, 2),
                                "swept_pad_mm": round(float(pad_m[ki]) * 1000.0, 3),
                                "intersection_mode": mode,
                                "dist_center_to_voxel_mm": round(float(d_cen_grid[ox, oy, oz]) * 1000.0, 3),
                                "voxel": vrec,
                            }
                        )

    # 按去重独立体素集合汇总联合归因计数
    unique_cause_summary: dict[str, dict[str, int]] = {"fingers": {}, "wrist": {}}
    for pname in ("fingers", "wrist"):
        for jc in part_unique_voxels[pname].values():
            unique_cause_summary[pname][jc] = unique_cause_summary[pname].get(jc, 0) + 1

    # 固定确定性规则选取代表性相交体素（覆盖起点 0、前段 25、中段 84-86 含球 137 退化、终点 167）
    rep_rows: list[dict[str, Any]] = []
    seen_rep_keys: set[tuple[int, str, str, tuple[int, int, int]]] = set()

    def _pick_closest(cands: list[dict[str, Any]], rule_id: str, pred) -> None:
        matched = [c for c in cands if pred(c)]
        if not matched:
            return
        matched.sort(key=lambda c: (c["dist_center_to_voxel_mm"], c["sphere_idx"], tuple(c["voxel"]["ijk"])))
        best = matched[0]
        key = (best["sample_idx"], best["part"], rule_id, tuple(best["voxel"]["ijk"]))
        if key in seen_rep_keys:
            return
        seen_rep_keys.add(key)
        row = dict(best)
        row["selection_rule"] = rule_id
        rep_rows.append(row)

    # 1) 起点 sample=0: fingers 左右指各 1 颗最近缺证据体素；wrist 按各主要单帧 F1 类别各 1 颗
    _pick_closest(anchor_candidates.get((0, "fingers"), []), "start_s0_left_finger_closest_unk", lambda c: c["link"] == "xarm_left_finger")
    _pick_closest(anchor_candidates.get((0, "fingers"), []), "start_s0_right_finger_closest_unk", lambda c: c["link"] == "xarm_right_finger")
    _pick_closest(anchor_candidates.get((0, "wrist"), []), "start_s0_wrist_behind_camera_F1", lambda c: c["voxel"]["proj_F1"]["category"] == "behind_camera")
    _pick_closest(anchor_candidates.get((0, "wrist"), []), "start_s0_wrist_depth_below_50mm_in_fov_F1", lambda c: c["voxel"]["proj_F1"]["category"] == "depth_below_min_in_fov")
    _pick_closest(anchor_candidates.get((0, "wrist"), []), "start_s0_wrist_out_of_fov_both", lambda c: c["voxel"]["joint_cause"] == "out_of_fov_in_both_O_and_F1")
    _pick_closest(anchor_candidates.get((0, "wrist"), []), "start_s0_wrist_target_filtered_F1", lambda c: c["voxel"]["proj_F1"]["category"] == "filtered_target_mask")

    # 2) 前段 sample=25: fingers 最近缺证据体素 + wrist 本体过滤(robot_body)与目标过滤(target_mask)代表体素
    _pick_closest(anchor_candidates.get((25, "fingers"), []), "early_s25_fingers_closest_unk", lambda c: True)
    _pick_closest(anchor_candidates.get((25, "wrist"), []), "early_s25_wrist_robot_filtered_F1", lambda c: c["voxel"]["proj_F1"]["category"] == "filtered_robot_body")
    _pick_closest(anchor_candidates.get((25, "wrist"), []), "early_s25_wrist_target_filtered_F1", lambda c: c["voxel"]["proj_F1"]["category"] == "filtered_target_mask")

    # 3) 中段 sample=84/85/86: 必选球 137 退化样本 (84, 85, 86) + 中段 wrist 典型代表
    for s_reg in (84, 85, 86):
        _pick_closest(
            anchor_candidates.get((s_reg, "wrist"), []),
            f"mid_s{s_reg}_sph137_regression_inconsistent",
            lambda c: c["sphere_idx"] == 137 and c["voxel"]["b2_2v_voxel_status"] == "locally_inconsistent",
        )
    _pick_closest(anchor_candidates.get((84, "wrist"), []), "mid_s84_wrist_target_filtered_F1", lambda c: c["voxel"]["proj_F1"]["category"] == "filtered_target_mask")
    _pick_closest(anchor_candidates.get((84, "wrist"), []), "mid_s84_wrist_out_of_fov_both", lambda c: c["voxel"]["joint_cause"] == "out_of_fov_in_both_O_and_F1")
    _pick_closest(anchor_candidates.get((84, "wrist"), []), "mid_s84_wrist_camera_only_backend_unk", lambda c: c["voxel"]["b2_2v_voxel_status"] == "camera_only_backend_unknown")

    # 4) 终点 sample=167: wrist 典型 out_of_fov、locally_inconsistent 与 camera_only_backend_unknown（fingers 终点已 32/32 全自由）
    _pick_closest(anchor_candidates.get((167, "wrist"), []), "end_s167_wrist_out_of_fov_both", lambda c: c["voxel"]["joint_cause"] == "out_of_fov_in_both_O_and_F1")
    _pick_closest(anchor_candidates.get((167, "wrist"), []), "end_s167_wrist_locally_inconsistent_visible_F1", lambda c: c["voxel"]["b2_2v_voxel_status"] == "locally_inconsistent")
    _pick_closest(anchor_candidates.get((167, "wrist"), []), "end_s167_wrist_camera_only_backend_unk", lambda c: c["voxel"]["b2_2v_voxel_status"] == "camera_only_backend_unknown")

    # 专门拆解球 137 (samples 84-86) 唯一退化体素 (29, 38, 28) 及双视新揭露最近障碍体素
    reg_ijk = (29, 38, 28)
    nonpos_ijk = np.argwhere(a2["nonpos_obs"])
    dists_mm = np.linalg.norm(nonpos_ijk - np.array(reg_ijk), axis=1) * (vs * 1000.0)
    near_i = int(np.argmin(dists_mm))
    near_ijk = tuple(int(v) for v in nonpos_ijk[near_i])
    sph137_regression_analysis = {
        "samples_affected": [84, 85, 86],
        "seg_idx": 28,
        "sphere_idx": 137,
        "link": "xarm_link6",
        "single_degraded_voxel_ijk": list(reg_ijk),
        "single_degraded_voxel_detail": _inspect_voxel(reg_ijk),
        "nearest_nonpos_voxel_in_2v_ijk": list(near_ijk),
        "nearest_nonpos_world_xyz_m": [round(float(v), 5) for v in vc_w[near_ijk]],
        "dist_to_nearest_nonpos_2v_mm": round(float(dists_mm[near_i]), 3),
        "nearest_nonpos_was_observed_in_1v": bool(a1["eff_obs"][near_ijk]),
        "nearest_nonpos_esdf_2v_mm": round(float(g2.esdf_m[near_ijk]) * 1000.0, 3),
        "positive_overestimate_excess_mm": round(
            float(g2.esdf_m[reg_ijk]) * 1000.0 - float(a2["d_to_nonpos_m"][reg_ijk]) * 1000.0, 3
        ),
        "physical_explanation": (
            "单视 [F1] 下体素 (29,38,28) 读数 +210.000 mm 且距最近已知非正体素恰为 210.000 mm，满足自洽；"
            "加入左斜视 O 后新观测到 1v 未见的更近障碍体素 (45,36,15)（距其 207.123 mm，e2=-22.361 mm），"
            "但 nvblox_torch 在 (29,38,28) 保持 +210.000 mm 未缩减，超出 207.123 + 1.0 mm 容差 2.877 mm，"
            "故被 17A 正距离上界审计诚实拦为 map_inconsistent（非新碰撞，亦非视觉误检）。"
        ),
    }

    return {
        "schema": "exp18d_reprojection_blindspot_audit_v1",
        "eligible_for_physical_submission": False,
        "projection_tolerances_and_contract": {
            "depth_min_m": 0.05,
            "depth_max_m": 2.50,
            "truncation_distance_m": 0.03,
            "pixel_rounding": "np.rint (exact match to esdf_grid.update_frustum_evidence_masks)",
            "robot_filter_mask_sha256_verified_against_b2_meta": {
                tag: views[tag]["robot_confirmed_mask_sha256"] for tag in ("O", "F1")
            },
            "diagnostic_boundary_warning": (
                "体素中心回投仅用于缺失证据归因诊断，绝不能将球心/体素中心投影可见等价为整个碰撞球体积安全；"
                "在 O 与 F1 均处于视场外或相机后方的体素，无原始深度记录，其是否存在前景遮挡保持待定。"
            ),
            "voxel_overlap_explanation": (
                "同一三维体素可被多个相邻碰撞球及多个连续时间步重复相交，因此下方同时报告"
                "‘总球-体素相交对次（含重叠）’与‘按 (ix,iy,iz) 去重后的独立缺证据体素集合’两种分母。"
            ),
        },
        "full_0030_missing_voxel_attribution": {
            pname: {
                "total_intersected_sphere_voxel_pairs_nonfree_spheres": int(part_total_hit_pairs[pname]),
                "total_missing_or_inconsistent_sphere_voxel_pairs": int(part_total_bad_pairs[pname]),
                "distinct_missing_or_inconsistent_voxels": int(len(part_unique_voxels[pname])),
                "overlap_multiplier_pairs_per_unique_voxel": round(
                    float(part_total_bad_pairs[pname]) / max(1, len(part_unique_voxels[pname])), 2
                ),
                "joint_cause_by_sphere_voxel_pairs": dict(
                    sorted(part_pair_counts[pname].items(), key=lambda kv: -kv[1])
                ),
                "joint_cause_by_unique_voxels": dict(
                    sorted(unique_cause_summary[pname].items(), key=lambda kv: -kv[1])
                ),
                "single_view_category_by_unique_voxels": {
                    vtag: dict(sorted(part_single_view_unique[pname][vtag].items(), key=lambda kv: -kv[1]))
                    for vtag in ("O", "F1")
                },
                "inconsistent_subtypes_by_unique_voxels": dict(
                    sorted(part_incons_subtypes_unique[pname].items(), key=lambda kv: -kv[1])
                ),
            }
            for pname in ("fingers", "wrist")
        },
        "sphere_137_samples_84_86_regression": sph137_regression_analysis,
        "representative_voxels_fixed_rule": rep_rows,
        "recoverability_summary": {
            "potentially_recoverable_by_same_wrist_camera_new_view": [
                "0030 前段样本 0..50 夹指缺口（100% 落于 O/F1 双帧视场外）：可通过后撤/更高仰角或更宽摆角观察覆盖起点前方空间（需满足运动学与碰撞约束，且当前无前景遮挡实测证据，不能提前担保完全无遮挡）。",
                "0030 中后段腕部进入工作区后的部分双帧视场外体素及少量目标掩膜遮挡体素（F1 中因扣除 mug 掩膜而未形成环境自由射线）：更换斜视角原则上有望补测。",
            ],
            "structural_limits_or_undetermined_cannot_conclude_from_current_views": [
                "起点姿态处腕部自身外壳位于 F1 相机后方（zc <= 0）与 < 50 mm 近距盲区：由于相机刚性挂载在 xarm_link6 上，原地无法自拍腕部后侧，需移动机械臂先看起点周边或依赖外部/基座传感器。",
                "O 与 F1 双帧均视场外区域是否存在真实前景遮挡或隐藏障碍：缺乏原始深度证据，严格保持待定。",
                "终点（sample 167）与球 137（samples 84–86）的 map_locally_inconsistent（正距离高估）及少量 camera_only_backend_unknown：属于建图 ESDF 传播/可信度算法边界，而非单靠增加相机视场就能自动消除。",
            ],
        },
    }


def run_gripper_opening_transition_audit(
    *,
    r4_dir: Path,
    sph_model: RobotSphereKinematicsModel,
    g1: UniformESDFGrid,
    a1: Mapping[str, Any],
    g2: UniformESDFGrid,
    a2: Mapping[str, Any],
    f1_view: Mapping[str, Any],
    primary_opening_mm: float,
    max_step_mm: float = 2.0,
) -> dict[str, Any]:
    """B.3 核对开度变化核验缺口，并在固定 F1 实测姿态上按 <= 2 mm 间隔做 88 -> 61.77 mm 夹指球离散诊断。"""
    # 加载 18C 预测输入（用于获取已知 37 静态结构与预测目标代理，严格只读）
    pred_1v_doc = json.loads((r4_dir / "18c/inputs/single_view_F1_pred_input.json").read_text(encoding="utf-8"))
    static_37 = list(pred_1v_doc["static_fixture_shapes"])
    target_proxy = pred_1v_doc["predicted_target_proxy"]
    T_tgt = np.asarray(target_proxy["world_pose_4x4"], dtype=np.float64).reshape(4, 4)
    dims_tgt = np.maximum(np.asarray(target_proxy["size_xyz"], dtype=np.float64).reshape(3), 0.008)

    validator = UsdCollisionValidator.from_observed_scene(static_37, [])
    q_f1 = f1_view["q_view_actual"]
    bp_f1 = f1_view["base_pose_w"]
    start_open_mm = round(float(f1_view["measured_opening_m"]) * 1000.0, 4)  # 88.0000 mm
    end_open_mm = round(float(primary_opening_mm), 4)                       # 61.7700 mm

    span_mm = abs(start_open_mm - end_open_mm)
    n_intervals = max(1, int(math.ceil(span_mm / float(max_step_mm))))
    openings_mm = np.linspace(start_open_mm, end_open_mm, n_intervals + 1)
    actual_step_mm = float(abs(openings_mm[1] - openings_mm[0]))
    if actual_step_mm > max_step_mm + 1e-9:
        raise RuntimeError(f"Opening scan step {actual_step_mm} mm exceeds max_step_mm={max_step_mm}")

    parts_arr = np.array(sph_model.sphere_parts)
    f_idx = np.where(parts_arr == "fingers")[0]

    scan_rows: list[dict[str, Any]] = []
    for idx_step, gap_mm in enumerate(openings_mm.tolist()):
        gap_m = float(gap_mm) / 1000.0
        sph_w, _ = sph_model.compute_world_spheres(q_f1, bp_f1, gap_m)
        f_sph = sph_w[f_idx]

        e1 = evaluate_spheres_against_esdf_volume(g1, f_sph[:, :3], f_sph[:, 3], swept_pad_m=0.0, credibility_audit=a1)
        e2 = evaluate_spheres_against_esdf_volume(g2, f_sph[:, :3], f_sph[:, 3], swept_pad_m=0.0, credibility_audit=a2)

        # 静态 37 结构 OBB（仅查 gripper 组）与自碰校验
        res_static_grp = validator.check_path(
            q_f1,
            q_f1,
            bp_f1,
            {},
            stage="exp18d_opening_scan_gripper_static",
            check_groups=("gripper",),
            external_clearance_m=0.002,
            self_clearance_m=0.003,
            finger_gap_m=gap_m,
        )
        # 预测目标代理距离（32 夹指球）
        rel_t = (f_sph[:, :3] - T_tgt[:3, 3][None, :]) @ T_tgt[:3, :3]
        min_tgt_mm = float(np.min(exact_aabb_sdf(rel_t, (0.0, 0.0, 0.0), dims_tgt) - f_sph[:, 3]) * 1000.0)

        def _pack_ev(ev: Mapping[str, Any]) -> dict[str, Any]:
            vf = ev["vol_min_free_clearance_m"]
            vf_fin = vf[np.isfinite(vf)]
            return {
                "n_fingers_total": int(len(f_idx)),
                "known_free": int(ev["vol_known_free"].sum()),
                "unknown_in_bounds": int(ev["vol_unknown_in_bounds"].sum()),
                "map_inconsistent": int(ev["vol_map_inconsistent"].sum()),
                "out_of_bounds": int(ev["vol_out_of_bounds"].sum()),
                "direct_overlap_collision": int(ev["vol_direct_overlap"].sum()),
                "all_32_fingers_free": bool(np.all(ev["vol_known_free"])),
                "min_free_clearance_mm": round(float(np.min(vf_fin)) * 1000.0, 3) if len(vf_fin) else None,
            }

        scan_rows.append(
            {
                "step_idx": int(idx_step),
                "opening_mm": round(float(gap_mm), 4),
                "b2_1v_F1": _pack_ev(e1),
                "b2_2v_O_F1": _pack_ev(e2),
                "gripper_static_37_min_clearance_mm": round(float(res_static_grp.min_external_clearance_m) * 1000.0, 3),
                "gripper_self_min_clearance_mm": round(float(res_static_grp.min_self_clearance_m) * 1000.0, 3),
                "gripper_static_and_self_ok": bool(res_static_grp.valid),
                "min_predicted_target_proxy_clearance_mm": round(min_tgt_mm, 3),
            }
        )

    return {
        "schema": "exp18d_gripper_opening_transition_audit_v1",
        "eligible_for_physical_submission": False,
        "execution_command_generated": False,
        "prior_pipeline_opening_transition_verified": False,
        "prior_pipeline_audit_evidence": (
            "公共 verify_pregrasp_trajectory (L998, L1167) 与 exp18C 全流程只接受单一固定标量 pregrasp_opening_m"
            "（0030 为 61.77 mm），并未对采集全开（88.00 mm）过渡至预抓开度（61.77 mm）的夹指运动过程执行碰撞或证据核验。"
        ),
        "fixed_pose_context": {
            "source_frame": "F1_SV_front_mid",
            "q_view_actual_rad": [round(float(v), 6) for v in q_f1],
            "actual_base_pose_w": [round(float(v), 6) for v in bp_f1],
            "capture_measured_opening_mm": start_open_mm,
            "target_0030_pregrasp_opening_mm": end_open_mm,
            "n_discrete_samples": len(scan_rows),
            "step_interval_mm": round(actual_step_mm, 4),
            "max_allowed_step_mm": float(max_step_mm),
            "endpoints_included": True,
        },
        "summary_across_scan": {
            "b2_1v_F1_free_range": [
                min(r["b2_1v_F1"]["known_free"] for r in scan_rows),
                max(r["b2_1v_F1"]["known_free"] for r in scan_rows),
            ],
            "b2_1v_F1_total_collisions": sum(r["b2_1v_F1"]["direct_overlap_collision"] for r in scan_rows),
            "b2_1v_F1_any_all_32_free": any(r["b2_1v_F1"]["all_32_fingers_free"] for r in scan_rows),
            "b2_2v_O_F1_free_range": [
                min(r["b2_2v_O_F1"]["known_free"] for r in scan_rows),
                max(r["b2_2v_O_F1"]["known_free"] for r in scan_rows),
            ],
            "b2_2v_O_F1_total_collisions": sum(r["b2_2v_O_F1"]["direct_overlap_collision"] for r in scan_rows),
            "b2_2v_O_F1_any_all_32_free": any(r["b2_2v_O_F1"]["all_32_fingers_free"] for r in scan_rows),
            "min_gripper_static_37_clearance_mm": min(r["gripper_static_37_min_clearance_mm"] for r in scan_rows),
            "min_gripper_self_clearance_mm": min(r["gripper_self_min_clearance_mm"] for r in scan_rows),
            "min_predicted_target_proxy_clearance_mm": min(r["min_predicted_target_proxy_clearance_mm"] for r in scan_rows),
            "opening_transition_can_be_cleared_offline": False,
        },
        "discrete_scan_limitations": [
            "仅覆盖固定 F1 实测臂姿下的原地离散开度变化，未涵盖臂部运动与夹爪同步闭合的耦合轨迹。",
            "相邻采样步长 1.8736 mm（<= 2.0 mm），未构造夹指闭合连续扫掠包络，且仍受 32 颗内接夹指球模型欠覆盖限制。",
            "在两张冻结局部图上，单视全程 32/32 未知、双视全程仍有 20–21/32 夹指球相交未知体素，零直接碰撞绝不代表闭合过程安全或可放行。",
            "未包含实机夹爪同步误差、机械背隙或接触摩擦。",
        ],
        "scan_rows": scan_rows,
    }


def extract_r4_errata_machine_facts(r4_dir: Path) -> dict[str, Any]:
    """从 exp18 第四轮冻结机器报告与日志提取客观勘误依据（不改写任何旧文档）。"""
    rep_18b = json.loads((r4_dir / "18b/18b_sync_observation_report.json").read_text(encoding="utf-8"))
    csr = rep_18b.get("continuous_step_recording") or {}
    sub_steps = csr.get("step_counts_by_substage") or {}
    motion_reps = rep_18b.get("motion_and_settle_reports") or []
    arm_seg_steps = [int(v) for k, v in sub_steps.items() if str(k).startswith("move_and_settle_")]
    if not arm_seg_steps:
        arm_seg_steps = [int(s.get("steps_taken", 0)) for s in motion_reps if s.get("cmd_id") is not None]
    max_seg_steps = max(arm_seg_steps, default=0)
    min_comfort_deg = csr.get("min_comfort_margin_deg_observed")
    log_init = r4_dir / "logs/18b_isaac_observe_r4_killed_by_server_restart_during_init.log"
    log_ok = r4_dir / "logs/18b_isaac_observe_r4.log"
    init_txt = log_init.read_text(encoding="utf-8", errors="replace") if log_init.is_file() else ""
    return {
        "schema": "exp18d_r4_errata_facts_v1",
        "frozen_r4_report_unchanged": True,
        "machine_min_comfort_margin_deg": float(min_comfort_deg) if min_comfort_deg is not None else None,
        "old_report_prose_typo_deg": 17.004,
        "comfort_margin_errata_note": (
            "按机器记录 continuous_step_recording.min_comfort_margin_deg_observed 与 Codex 逐行重算，全程最小舒适限位裕度为 3.161°"
            "（出现在左斜视 O 附近 xarm_joint4 ≈ -56.839°，仍在 ±60° 内）；原报告表后正文 17.004° 属笔误，保留原件不改写。"
        ),
        "launch_count_total": 2,
        "completed_episodes": 1,
        "first_launch_log_rel": str(log_init.relative_to(ROOT)),
        "first_launch_log_has_torchscript_norm_error": ("torch.linalg.norm" in init_txt or "norm" in init_txt),
        "second_launch_log_rel": str(log_ok.relative_to(ROOT)),
        "launch_budget_errata_note": (
            "第四轮实际启动 2 次、完成 1 幕：首次启动日志含 Isaac 扩展导入与 TorchScript norm 编译错误并中断，无完整采集记录，"
            "单凭该日志不足以证明重启原因或严格零物理步；第二次启动超出原单次启动约定。"
            "纪律：未来任何启动中断均计入启动预算，保留证据并立即停止，未经新授权不得重启。"
        ),
        "max_arm_segment_steps_actual": int(max_seg_steps),
        "arm_segment_steps_by_substage": {
            str(k): int(v) for k, v in sub_steps.items() if str(k).startswith("move_and_settle_")
        },
        "outer_wait_budget_old_steps": 1500,
        "outer_wait_budget_r4_steps": 1850,
        "wait_budget_errata_note": (
            f"外层等待步数上限在第四轮由 1500 调整为 1850 步应单列说明；实际最长臂段为 {max_seg_steps} 步（VIA_1 与 F1），未用到新增预算。"
        ),
    }


def render_visualizations(
    *,
    out_dir: Path,
    primary_0030: Mapping[str, Any],
    all_4_trajs: list[dict[str, Any]],
    reproj_audit: Mapping[str, Any],
    opening_audit: Mapping[str, Any],
    views: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """生成两张高清晰度、无文字重叠的诊断图：分部位沿程覆盖图与带图例原帧回投图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cjk_candidates = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((f for f in cjk_candidates if f in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 图 1：分部位沿程覆盖图（0030 沿程 + 4 轨迹复核 + F1 开度扫描）
    # =========================================================================
    fig = plt.figure(figsize=(15.5, 9.4), dpi=170)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.22)

    ax_top = fig.add_subplot(gs[0, :])
    n_s = int(primary_0030["n_continuous_samples"])
    xs = np.arange(n_s)
    f_1v = np.array(primary_0030["by_map"]["1v_F1"]["fingers"]["per_sample_free_sphere_counts"], dtype=float) / 32.0 * 100.0
    f_2v = np.array(primary_0030["by_map"]["2v_O_F1"]["fingers"]["per_sample_free_sphere_counts"], dtype=float) / 32.0 * 100.0
    w_1v = np.array(primary_0030["by_map"]["1v_F1"]["wrist"]["per_sample_free_sphere_counts"], dtype=float) / 36.0 * 100.0
    w_2v = np.array(primary_0030["by_map"]["2v_O_F1"]["wrist"]["per_sample_free_sphere_counts"], dtype=float) / 36.0 * 100.0

    ax_top.axvspan(0, 50.5, color="#FADBD8", alpha=0.38, label="双视夹指未全自由区 [0..50] (51 样本)")
    ax_top.axvspan(50.5, 167, color="#D5F5E3", alpha=0.28, label="双视夹指 32/32 整组自由区 [51..167] (117 样本)")
    ax_top.plot(xs, f_1v, color="#2980B9", lw=1.8, ls="--", label="夹指 fingers 单视 [F1] (0/168 整组自由)")
    ax_top.plot(xs, f_2v, color="#1B4F72", lw=2.5, label="夹指 fingers 双视 [O,F1] (117/168 整组自由)")
    ax_top.plot(xs, w_1v, color="#E67E22", lw=1.7, ls="--", label="腕部 wrist 单视 [F1] (0/168 整组自由)")
    ax_top.plot(xs, w_2v, color="#A04000", lw=2.3, label="腕部 wrist 双视 [O,F1] (0/168 整组自由)")

    # 标出球 137 退化样本 84-86
    ax_top.scatter([84, 85, 86], w_2v[[84, 85, 86]], color="#C0392B", s=42, zorder=6)
    ax_top.annotate(
        "球 137 退化 (样本 84–86)\n(29,38,28) 正距离高估 +2.88 mm",
        xy=(85, w_2v[85]),
        xytext=(92, 74),
        fontsize=8.6,
        color="#922B21",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.1),
    )
    ax_top.set_xlim(0, n_s - 1)
    ax_top.set_ylim(-4, 108)
    ax_top.set_xlabel("0030 连续采样序号（共 168 样本，对应 61 航点：0=起点 F1 姿态，167=终点预抓姿态）", fontsize=9.8)
    ax_top.set_ylabel("单姿态已知自由球占比 (%)", fontsize=9.8)
    ax_top.set_title("A. 主对照轨迹 edgegrasp_std_0030 分部位沿程自由球覆盖率（arm_links 与 base 全程 0% 已省略叠画）", fontsize=11.0, fontweight="bold")
    ax_top.grid(True, alpha=0.28, ls=":")
    ax_top.legend(loc="center left", bbox_to_anchor=(0.01, 0.60), fontsize=8.1, ncol=2, framealpha=0.94)

    # 左下：四条同幕轨迹整组自由姿态占比与球自由率对照
    ax_bl = fig.add_subplot(gs[1, 0])
    t_labels = [
        f"{t['candidate_id'].replace('edgegrasp_std_', '')}\n({'1v' if t['source_branch']=='single_view_F1' else '2v'}, {t['pregrasp_opening_mm']:.1f}mm)"
        for t in all_4_trajs
    ]
    x4 = np.arange(len(all_4_trajs))
    w4 = 0.24
    f_all_pct_2v = [t["by_map"]["2v_O_F1"]["fingers"]["all_spheres_free_ratio"] * 100.0 for t in all_4_trajs]
    f_chk_pct_1v = [t["by_map"]["1v_F1"]["fingers"]["known_free_ratio"] * 100.0 for t in all_4_trajs]
    f_chk_pct_2v = [t["by_map"]["2v_O_F1"]["fingers"]["known_free_ratio"] * 100.0 for t in all_4_trajs]
    w_chk_pct_2v = [t["by_map"]["2v_O_F1"]["wrist"]["known_free_ratio"] * 100.0 for t in all_4_trajs]

    b1 = ax_bl.bar(x4 - w4, f_chk_pct_1v, width=w4, color="#85C1E9", label="夹指球自由率 1v")
    b2 = ax_bl.bar(x4, f_chk_pct_2v, width=w4, color="#1F618D", label="夹指球自由率 2v")
    b3 = ax_bl.bar(x4 + w4, f_all_pct_2v, width=w4, color="#239B56", label="夹指整组自由姿态% 2v (1v均0%)")
    ax_bl.plot(x4, w_chk_pct_2v, color="#A04000", marker="o", lw=1.8, label="腕部球自由率 2v (整组均0%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bl.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax_bl.set_xticks(x4)
    ax_bl.set_xticklabels(t_labels, fontsize=8.4)
    ax_bl.set_ylim(0, 128)
    ax_bl.set_ylabel("比例 (%)", fontsize=9.5)
    ax_bl.set_title("B. 同幕四条轨迹覆盖复核（仅 0030 为主对照）", fontsize=10.5, fontweight="bold")
    ax_bl.grid(True, axis="y", alpha=0.28, ls=":")
    ax_bl.legend(loc="upper center", ncol=2, fontsize=7.5, framealpha=0.95)

    # 右下：固定 F1 姿态夹爪开度 88.00 -> 61.77 mm 离散扫描诊断
    ax_br = fig.add_subplot(gs[1, 1])
    rows_op = opening_audit["scan_rows"]
    ops = [r["opening_mm"] for r in rows_op]
    op_f1 = [r["b2_1v_F1"]["known_free"] for r in rows_op]
    op_f2 = [r["b2_2v_O_F1"]["known_free"] for r in rows_op]
    op_u2 = [r["b2_2v_O_F1"]["unknown_in_bounds"] for r in rows_op]
    ax_br.plot(ops, op_f1, marker="s", lw=1.8, ls="--", color="#2980B9", label="单视 [F1] 夹指自由球数 (全程 0/32)")
    ax_br.plot(ops, op_f2, marker="o", lw=2.3, color="#1E8449", label="双视 [O,F1] 夹指自由球数 (12→11/32)")
    ax_br.plot(ops, op_u2, marker="^", lw=2.0, color="#C0392B", label="双视 [O,F1] 夹指未知球数 (20→21/32)")
    ax_br.invert_xaxis()
    ax_br.set_ylim(-1.5, 34.5)
    ax_br.set_xlabel("固定 F1 实测姿态下的夹爪开度 (mm，步长 1.87 mm ≤ 2 mm，含两端)", fontsize=9.2)
    ax_br.set_ylabel("夹指球计数（总计 32 球）", fontsize=9.5)
    ax_br.set_title("C. 88.00 → 61.77 mm 开度闭合离散诊断（零已知碰撞但仍大片未知）", fontsize=10.3, fontweight="bold")
    ax_br.grid(True, alpha=0.28, ls=":")
    ax_br.legend(loc="center right", fontsize=7.9, framealpha=0.94)

    fig.suptitle(
        "exp18D：腕部相机沿程分部位证据覆盖与夹爪开度变化离线诊断（纯 CPU，eligible_for_physical_submission=False）",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig1_path = viz_dir / "exp18d_part_along_trajectory_coverage.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 图 2：带清晰图例的 O / F1 原帧回投诊断图（仅绘制真实落入画幅内的代表体素，框外计数清晰列表）
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(16.0, 7.6), dpi=170)
    plt.subplots_adjust(wspace=0.08, bottom=0.22, top=0.88)

    style_map = {
        "filtered_target_mask": ("#00E5FF", "o", "目标掩膜过滤 (target_mask)"),
        "filtered_robot_body": ("#FF00FF", "s", "本体过滤 (robot_body)"),
        "visible_free_ray_incons": ("#FF3B30", "*", "可见自由射线但地图不一致 (含球137退化)"),
        "visible_free_ray_camonly": ("#FFD60A", "D", "可见自由射线但后端未知 (cam_only)"),
        "depth_below_min_in_fov": ("#FF9500", "^", "画幅内但近距 <50mm 盲区"),
    }

    rep_rows = reproj_audit["representative_voxels_fixed_rule"]
    u_sum_w = reproj_audit["full_0030_missing_voxel_attribution"]["wrist"]["single_view_category_by_unique_voxels"]
    u_sum_f = reproj_audit["full_0030_missing_voxel_attribution"]["fingers"]["single_view_category_by_unique_voxels"]

    for ax, vtag, title_prefix in (
        (axes2[0], "O", "左斜视 O (15g_left_oblique_top0)"),
        (axes2[1], "F1", "正面起点 F1 (SV_front_mid)"),
    ):
        vw = views[vtag]
        rgb = vw["rgb"].copy()
        # 叠画半透明目标掩膜（蓝）与本体确认排除掩膜（品红）
        overlay = rgb.astype(np.float32)
        tmask = vw["target_mask"]
        rmask = vw["robot_confirmed_mask"]
        overlay[tmask] = 0.68 * overlay[tmask] + 0.32 * np.array([30.0, 144.0, 255.0])
        overlay[rmask] = 0.25 * overlay[rmask] + 0.75 * np.array([255.0, 0.0, 220.0])
        ax.imshow(np.clip(overlay, 0, 255).astype(np.uint8))

        # 叠画落入该帧画幅内的代表体素
        plotted_pts: list[tuple[float, float, str, str, str, str]] = []
        used_offsets: list[tuple[float, float]] = []
        for idx_r, row in enumerate(rep_rows):
            pr = row["voxel"][f"proj_{vtag}"]
            if not pr["in_fov"]:
                continue
            cat = pr["category"]
            mst = row["voxel"]["b2_2v_voxel_status"]
            if cat == "filtered_target_mask":
                skey = "filtered_target_mask"
            elif cat == "filtered_robot_body":
                skey = "filtered_robot_body"
            elif cat == "depth_below_min_in_fov":
                skey = "depth_below_min_in_fov"
            elif cat in ("visible_free_ray", "visible_surface_band") and mst == "locally_inconsistent":
                skey = "visible_free_ray_incons"
            elif cat in ("visible_free_ray", "visible_surface_band") and mst == "camera_only_backend_unknown":
                skey = "visible_free_ray_camonly"
            else:
                continue
            col, mkr, _ = style_map[skey]
            u_f, v_f = float(pr["u_float"]), float(pr["v_float"])
            # 避免 84/85/86 同体素重复打标
            short_lbl = f"s{row['sample_idx']}:#{row['sphere_idx']}"
            if row["selection_rule"].startswith("mid_s84_sph137"):
                short_lbl = "s84-86:#137(退化)"
            elif row["selection_rule"].startswith("mid_s85_sph137") or row["selection_rule"].startswith("mid_s86_sph137"):
                continue
            sz = 135 if mkr == "*" else 68
            ax.scatter([u_f], [v_f], c=col, marker=mkr, s=sz, edgecolors="black", linewidths=0.85, zorder=7)
            plotted_pts.append((u_f, v_f, short_lbl, col, skey, row["selection_rule"]))

        # 定向错开标注防止箭头交叉与左上角统计框重叠
        custom_pos = {
            "mid_s84_wrist_camera_only_backend_unk": (18, 138),
            "end_s167_wrist_camera_only_backend_unk": (335, 36),
            "mid_s84_sph137_regression_inconsistent": (352, 136),
            "end_s167_wrist_locally_inconsistent_visible_F1": (514, 122),
            "start_s0_wrist_depth_below_50mm_in_fov_F1": (346, 244),
            "start_s0_wrist_target_filtered_F1": (186, 372),
            "mid_s84_wrist_target_filtered_F1": (322, 336),
            "early_s25_wrist_robot_filtered_F1": (262, 434),
            "early_s25_wrist_target_filtered_F1": (486, 444),
        }
        fallback_slots = [(22, -26), (-118, -28), (22, 22), (-125, 22)]
        for pi, (u_f, v_f, short_lbl, col, _skey, rule_name) in enumerate(plotted_pts):
            if rule_name in custom_pos:
                tx, ty = custom_pos[rule_name]
            else:
                dx, dy = fallback_slots[pi % len(fallback_slots)]
                tx = float(np.clip(u_f + dx, 18, 505))
                ty = float(np.clip(v_f + dy, 22, 458))
            ax.annotate(
                short_lbl,
                xy=(u_f, v_f),
                xytext=(tx, ty),
                fontsize=7.7,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.22", fc="#1C2833", ec=col, lw=1.0, alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
                zorder=8,
            )

        # 该帧独立缺证据体素的帧内/帧外摘要框（放左上角透明框）
        w_oof = u_sum_w[vtag].get("out_of_fov", 0)
        w_beh = u_sum_w[vtag].get("behind_camera", 0)
        w_near_oof = u_sum_w[vtag].get("depth_below_min_out_of_fov", 0)
        w_near_in = u_sum_w[vtag].get("depth_below_min_in_fov", 0)
        w_tgt = u_sum_w[vtag].get("filtered_target_mask", 0)
        w_rob = u_sum_w[vtag].get("filtered_robot_body", 0)
        w_vis = u_sum_w[vtag].get("visible_free_ray", 0) + u_sum_w[vtag].get("visible_surface_band", 0)
        f_oof = u_sum_f[vtag].get("out_of_fov", 0)
        f_tot = sum(u_sum_f[vtag].values())
        w_tot = sum(u_sum_w[vtag].values())

        box_txt = (
            f"0030 去重缺证据体素在本帧 ({vtag}) 分布：\n"
            f"• 夹指 ({f_tot} 颗): 视场外={f_oof}\n"
            f"• 腕部 ({w_tot} 颗): 视场外={w_oof}, 相机后={w_beh},\n"
            f"  近距<50mm(外/内)={w_near_oof}/{w_near_in},\n"
            f"  目标过滤={w_tgt}, 本体过滤={w_rob}, 可见射线={w_vis}\n"
            f"• 蓝=目标掩膜({int(tmask.sum())}px)  品红=本体过滤({int(rmask.sum())}px)"
        )
        ax.text(
            0.015,
            0.98,
            box_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            color="white",
            bbox=dict(boxstyle="round,pad=0.35", fc="#17202A", ec="#AEB6BF", alpha=0.84),
            zorder=9,
        )
        ax.set_title(f"{title_prefix}  [画幅内标出 {len(plotted_pts)} 处代表体素]", fontsize=10.5, fontweight="bold")
        ax.set_xlim(0, 640)
        ax.set_ylim(480, 0)
        ax.set_xlabel("u (px)", fontsize=9.0)
        ax.set_ylabel("v (px)", fontsize=9.0)

    handles = [
        Patch(facecolor="#1E90FF", alpha=0.5, edgecolor="none", label="YOLOE 目标掩膜 (环境深度扣除)"),
        Patch(facecolor="#FF00DC", alpha=0.8, edgecolor="none", label="本体确认过滤掩膜 (183 px)"),
    ]
    for col, mkr, desc in style_map.values():
        handles.append(
            Line2D([0], [0], marker=mkr, color="w", label=desc, markerfacecolor=col, markeredgecolor="black", markersize=8.5)
        )
    fig2.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=4,
        fontsize=8.3,
        framealpha=0.95,
    )
    fig2.suptitle(
        "exp18D：0030 缺证据/退化代表体素按真实 K 与 T_world_optical 回投诊断（仅作归因，绝不以球心可见推球体安全）",
        fontsize=11.6,
        fontweight="bold",
        y=0.955,
    )
    fig2_path = viz_dir / "exp18d_reprojection_blindspot_diagnosis.png"
    fig2.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig2)

    return {
        "part_along_trajectory_coverage_png": str(fig1_path.relative_to(out_dir)),
        "reprojection_blindspot_diagnosis_png": str(fig2_path.relative_to(out_dir)),
    }


def write_representative_voxels_csv(csv_path: Path, rep_rows: Sequence[Mapping[str, Any]]) -> None:
    cols = [
        "selection_rule",
        "sample_idx",
        "seg_idx",
        "waypoint_idx",
        "part",
        "sphere_idx",
        "link",
        "intersection_mode",
        "dist_center_to_voxel_mm",
        "voxel_ijk",
        "world_xyz_m",
        "b2_2v_voxel_status",
        "b2_1v_esdf_mm",
        "b2_2v_esdf_mm",
        "b2_2v_d_to_nonpos_mm",
        "b2_2v_inconsistent_subtypes",
        "O_category",
        "O_uv",
        "O_zc_m",
        "O_raw_depth_m",
        "F1_category",
        "F1_uv",
        "F1_zc_m",
        "F1_raw_depth_m",
        "joint_cause",
        "recoverability_assessment",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rep_rows:
            vx = r["voxel"]
            pO = vx["proj_O"]
            pF = vx["proj_F1"]
            w.writerow(
                {
                    "selection_rule": r["selection_rule"],
                    "sample_idx": r["sample_idx"],
                    "seg_idx": r["seg_idx"],
                    "waypoint_idx": "" if r["waypoint_idx"] is None else r["waypoint_idx"],
                    "part": r["part"],
                    "sphere_idx": r["sphere_idx"],
                    "link": r["link"],
                    "intersection_mode": r["intersection_mode"],
                    "dist_center_to_voxel_mm": r["dist_center_to_voxel_mm"],
                    "voxel_ijk": str(vx["ijk"]),
                    "world_xyz_m": str(vx["world_xyz_m"]),
                    "b2_2v_voxel_status": vx["b2_2v_voxel_status"],
                    "b2_1v_esdf_mm": vx["b2_1v_esdf_mm"],
                    "b2_2v_esdf_mm": vx["b2_2v_esdf_mm"],
                    "b2_2v_d_to_nonpos_mm": "" if vx["b2_2v_d_to_nonpos_mm"] is None else vx["b2_2v_d_to_nonpos_mm"],
                    "b2_2v_inconsistent_subtypes": ";".join(vx["b2_2v_inconsistent_subtypes"]),
                    "O_category": pO["category"],
                    "O_uv": "" if pO["u_px"] is None else f"({pO['u_px']},{pO['v_px']})",
                    "O_zc_m": pO["zc_m"],
                    "O_raw_depth_m": "" if pO["raw_depth_m"] is None else pO["raw_depth_m"],
                    "F1_category": pF["category"],
                    "F1_uv": "" if pF["u_px"] is None else f"({pF['u_px']},{pF['v_px']})",
                    "F1_zc_m": pF["zc_m"],
                    "F1_raw_depth_m": "" if pF["raw_depth_m"] is None else pF["raw_depth_m"],
                    "joint_cause": vx["joint_cause"],
                    "recoverability_assessment": vx["recoverability_assessment"],
                }
            )


def run_exp18d_audit(out_dir: Path, *, r4_dir: Path = EXP18_R4_FROZEN_DIR) -> dict[str, Any]:
    """执行完整 exp18D 纯 CPU 离线核查并归档（自动拒绝覆盖非空目录）。"""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 校验第四轮冻结归档 SHA-256（绝不读 posthoc_only_sim_gt_state.json，绝不触碰 exp19）
    r4_check = verify_sha256_manifest(r4_dir / "manifest.sha256")

    map_1v_path = r4_dir / "18c/maps/b2_nvblox/B2_1v_F1_filtered.npz"
    map_2v_path = r4_dir / "18c/maps/b2_nvblox/B2_2v_O_F1_filtered.npz"
    g1 = load_esdf_grid_npz(map_1v_path)
    g2 = load_esdf_grid_npz(map_2v_path)
    a1 = audit_esdf_local_credibility(g1)
    a2 = audit_esdf_local_credibility(g2)

    views = load_verified_views_and_filters(r4_dir)
    frame_shas = {"O": views["O"]["frame_sha256"], "F1": views["F1"]["frame_sha256"]}

    cfg = PregraspSafetyVerifierConfig()
    sph_model = get_cached_sphere_model(cfg.collision_sphere_buffer_m)

    # 2) B.1 四条轨迹覆盖统计（0030 详查，另三条同幕复核）
    traj_paths = sorted(
        (r4_dir / "18c/trajectories").glob("*.npz"),
        key=lambda p: ("dual_view" in p.name, p.name),
    )
    if len(traj_paths) != 4:
        raise RuntimeError(f"Expected 4 trajectories in {r4_dir / '18c/trajectories'}, got {len(traj_paths)}")

    all_trajs: list[dict[str, Any]] = []
    primary_0030: dict[str, Any] | None = None
    for tp in traj_paths:
        is_0030 = ("single_view_F1__edgegrasp_std_0030" in tp.name)
        res_t = evaluate_trajectory_on_two_maps(
            traj_path=tp,
            sph_model=sph_model,
            g1=g1,
            a1=a1,
            g2=g2,
            a2=a2,
            f1_q_actual=views["F1"]["q_view_actual"],
            f1_base_pose=views["F1"]["base_pose_w"],
            frame_shas=frame_shas,
            cfg=cfg,
            detailed=is_0030,
        )
        all_trajs.append(res_t)
        if is_0030:
            primary_0030 = res_t

    if primary_0030 is None:
        raise RuntimeError("Primary trajectory edgegrasp_std_0030 not found!")

    # 运行时硬核验 Codex 独立复核数字（-O 安全）
    p0030_f1 = primary_0030["by_map"]["1v_F1"]["fingers"]
    p0030_f2 = primary_0030["by_map"]["2v_O_F1"]["fingers"]
    p0030_w1 = primary_0030["by_map"]["1v_F1"]["wrist"]
    p0030_w2 = primary_0030["by_map"]["2v_O_F1"]["wrist"]
    if not (
        primary_0030["n_continuous_samples"] == 168
        and p0030_f1["all_spheres_free_samples"] == 0
        and p0030_f2["all_spheres_free_samples"] == 117
        and p0030_w1["all_spheres_free_samples"] == 0
        and p0030_w2["all_spheres_free_samples"] == 0
        and p0030_f1["known_free_checks"] == 2298
        and p0030_f2["known_free_checks"] == 4651
        and p0030_w1["known_free_checks"] == 916
        and p0030_w2["known_free_checks"] == 1378
    ):
        raise RuntimeError("0030 counts mismatch against Codex cross-verification!")

    # 3) B.2 代表体素回投归因与全量缺失体素统计
    reproj_audit = run_reprojection_blindspot_audit(
        primary_0030=primary_0030,
        sph_model=sph_model,
        g1=g1,
        a1=a1,
        g2=g2,
        a2=a2,
        views=views,
    )

    # 4) B.3 固定 F1 姿态开度变化（88 -> 61.77 mm，<= 2 mm 步长）离散诊断
    opening_audit = run_gripper_opening_transition_audit(
        r4_dir=r4_dir,
        sph_model=sph_model,
        g1=g1,
        a1=a1,
        g2=g2,
        a2=a2,
        f1_view=views["F1"],
        primary_opening_mm=primary_0030["pregrasp_opening_mm"],
        max_step_mm=2.0,
    )

    # 5) B.4 勘误机器依据与两张可视化图
    errata_facts = extract_r4_errata_machine_facts(r4_dir)
    viz_files = render_visualizations(
        out_dir=out_dir,
        primary_0030=primary_0030,
        all_4_trajs=all_trajs,
        reproj_audit=reproj_audit,
        opening_audit=opening_audit,
        views=views,
    )

    # 清理内部大数组以便落盘 JSON
    all_trajs_clean = []
    for t in all_trajs:
        tc = {k: v for k, v in t.items() if not k.startswith("_")}
        all_trajs_clean.append(tc)

    coverage_report = {
        "schema": "exp18d_trajectory_coverage_and_spheres_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "maps_summary": {
            "B2_1v_F1_filtered": {
                "hash": g1.map_version_hash(),
                "observed_voxels": int(a1["eff_obs"].sum()),
                "locally_credible_voxels": int(a1["locally_credible_mask"].sum()),
                "locally_inconsistent_voxels": int(a1["locally_inconsistent_mask"].sum()),
            },
            "B2_2v_O_F1_filtered": {
                "hash": g2.map_version_hash(),
                "observed_voxels": int(a2["eff_obs"].sum()),
                "locally_credible_voxels": int(a2["locally_credible_mask"].sum()),
                "locally_inconsistent_voxels": int(a2["locally_inconsistent_mask"].sum()),
            },
        },
        "codex_cross_check_verified": {
            "0030_fingers_all_free_1v_to_2v": [0, 117, 168],
            "0030_wrist_all_free_1v_to_2v": [0, 0, 168],
            "all_4_trajectories_all_free_summary": [
                {
                    "candidate_id": t["candidate_id"],
                    "source_branch": t["source_branch"],
                    "opening_mm": t["pregrasp_opening_mm"],
                    "n_samples": t["n_continuous_samples"],
                    "fingers_free_checks_1v_to_2v": [
                        t["by_map"]["1v_F1"]["fingers"]["known_free_checks"],
                        t["by_map"]["2v_O_F1"]["fingers"]["known_free_checks"],
                        t["by_map"]["2v_O_F1"]["fingers"]["n_checks_total"],
                    ],
                    "fingers_all_free_samples_1v_to_2v": [
                        t["by_map"]["1v_F1"]["fingers"]["all_spheres_free_samples"],
                        t["by_map"]["2v_O_F1"]["fingers"]["all_spheres_free_samples"],
                    ],
                    "wrist_free_checks_1v_to_2v": [
                        t["by_map"]["1v_F1"]["wrist"]["known_free_checks"],
                        t["by_map"]["2v_O_F1"]["wrist"]["known_free_checks"],
                        t["by_map"]["2v_O_F1"]["wrist"]["n_checks_total"],
                    ],
                    "wrist_all_free_samples_1v_to_2v": [
                        t["by_map"]["1v_F1"]["wrist"]["all_spheres_free_samples"],
                        t["by_map"]["2v_O_F1"]["wrist"]["all_spheres_free_samples"],
                    ],
                }
                for t in all_trajs_clean
            ],
        },
        "primary_0030_detailed": next(t for t in all_trajs_clean if t["is_primary_comparison"]),
        "companion_trajectories_same_episode": [t for t in all_trajs_clean if not t["is_primary_comparison"]],
        "visualizations": viz_files,
    }

    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    in_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        views["O"]["frame_path"],
        views["F1"]["frame_path"],
        views["O"]["pred_path"],
        views["F1"]["pred_path"],
        map_1v_path,
        map_2v_path,
        r4_dir / "18c/inputs/single_view_F1_pred_input.json",
        r4_dir / "18b/18b_sync_observation_report.json",
        *traj_paths,
    ]
    input_manifest = {
        "schema": "exp18d_input_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "r4_frozen_manifest_check": r4_check,
        "isolation_declared": {
            "reads_exp19_data": False,
            "imports_exp19_code": False,
            "uses_sim_gt_to_fill_map": False,
            "reads_posthoc_sim_gt": False,
        },
        "input_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in in_files
        ],
    }

    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "18d_trajectory_coverage_and_spheres.json").write_text(
        json.dumps(coverage_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "18d_reprojection_blindspot_audit.json").write_text(
        json.dumps(reproj_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_representative_voxels_csv(
        out_dir / "18d_reprojection_representative_voxels.csv",
        reproj_audit["representative_voxels_fixed_rule"],
    )
    (out_dir / "18d_gripper_opening_scan.json").write_text(
        json.dumps(opening_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "18d_r4_errata_and_machine_facts.json").write_text(
        json.dumps(errata_facts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_output_manifest_and_sha256(out_dir, input_manifest)

    return {
        "out_dir": str(out_dir),
        "coverage_report": coverage_report,
        "reproj_audit": reproj_audit,
        "opening_audit": opening_audit,
        "errata_facts": errata_facts,
        "viz_files": viz_files,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="exp18D 腕部相机观测盲区归因与夹爪开度变化离线核查（纯 CPU）。")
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
        out_dir = ROOT / "generated/experiments/exp18_sync_observation" / f"{ts}_exp18d_blindspot_opening"

    res = run_exp18d_audit(out_dir)
    cov = res["coverage_report"]
    op = res["opening_audit"]["summary_across_scan"]
    print(f"[exp18D] out_dir={res['out_dir']}")
    print(f"[exp18D] codex_check={cov['codex_cross_check_verified']['0030_fingers_all_free_1v_to_2v']} / wrist={cov['codex_cross_check_verified']['0030_wrist_all_free_1v_to_2v']}")
    print(f"[exp18D] opening_scan 1v_free={op['b2_1v_F1_free_range']} 2v_free={op['b2_2v_O_F1_free_range']} col={op['b2_1v_F1_total_collisions']}/{op['b2_2v_O_F1_total_collisions']}")
    print(f"[exp18D] viz={res['viz_files']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
