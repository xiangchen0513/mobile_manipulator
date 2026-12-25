#!/usr/bin/env python3
"""exp20D 补验主入口：纯 CPU 重核冻结 8 份计划、持物联合包络与保守 B2 体素盒相交、夹指接触与失抓诊断、反例验证及可视化。"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXP20_LAUNCH) not in sys.path:
    sys.path.insert(0, str(EXP20_LAUNCH))

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp20d_extended_diagnostics as mod_20d
from mobile_manipulator.contracts.gripper_geometry import OFFLINE_USD_COLLIDERS_PATH
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF

FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"


def render_exp20d_diagnostic_figure(
    *,
    out_dir: Path,
    held_union_audits: Mapping[str, Any],
    contact_audits: Mapping[str, Any],
    refinement_0037: Mapping[str, Any],
    counterexamples: list[dict[str, Any]],
) -> str:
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

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=170)

    # Panel A: 抽出末四口径出界净空对比（0030/0035/0037）
    ax_a = axes[0]
    keys_a = [k for k in ("single_view_F1::edgegrasp_std_0030", "single_view_F1::edgegrasp_std_0035", "dual_view_O_F1::edgegrasp_std_0037") if k in held_union_audits]
    labels_a = [k.replace("single_view_F1::edgegrasp_std_", "1v:").replace("dual_view_O_F1::edgegrasp_std_", "2v:") for k in keys_a]
    x = np.arange(len(keys_a))
    w = 0.20
    metrics_a = [
        ("cylinder_proxy_clearance_mm", "圆柱代理", "#2E86C1"),
        ("untrimmed_ref_box_clearance_mm", "原参考盒", "#16A085"),
        ("all_predicted_points_clearance_mm", "全部预测点", "#F39C12"),
        ("union_box_clearance_mm", "联合外接盒", "#8E44AD"),
    ]
    for mi, (mk, ml, mc) in enumerate(metrics_a):
        vals = [held_union_audits[k]["exit_clearances_4_metrics"]["5_shelf_extract_end"][mk] for k in keys_a]
        bars = ax_a.bar(x + (mi - 1.5) * w, vals, width=w, label=ml, color=mc, alpha=0.88)
        for b, v in zip(bars, vals):
            ax_a.text(b.get_x() + b.get_width() * 0.5, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax_a.axhline(0.0, color="#C0392B", lw=1.2, ls="--")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels_a, fontsize=9.0)
    ax_a.set_ylim(0, 54)
    ax_a.set_ylabel("距货架前沿 x=0.90 m 净空 (mm)", fontsize=9.0)
    ax_a.set_title("A. 水平抽出末四口径出界净空（未裁剪）", fontsize=10.2, fontweight="bold")
    ax_a.legend(loc="lower right", fontsize=7.6, ncol=2)
    ax_a.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: 4 条到达抓取位候选的指垫内腔点云 Y 分布 vs 名义接触平面
    ax_b = axes[1]
    keys_b = [
        k for k in (
            "single_view_F1::edgegrasp_std_0030",
            "single_view_F1::edgegrasp_std_0035",
            "dual_view_O_F1::edgegrasp_std_0025",
            "dual_view_O_F1::edgegrasp_std_0037",
        )
        if k in contact_audits
    ]
    y_pos = np.arange(len(keys_b))
    for yi, kb in enumerate(keys_b):
        d0 = contact_audits[kb]["grasp_cavity_point_distribution"]["pad_0mm"]
        nom_lo, nom_hi = d0["nominal_contact_planes_mm"]
        ymin, ymax = d0["local_y_min_mm"], d0["local_y_max_mm"]
        ax_b.plot([nom_lo, nom_hi], [yi, yi], color="#ABB2B9", lw=9.0, solid_capstyle="butt", label="名义闭合宽度 [−w/2, +w/2]" if yi == 0 else None)
        ax_b.plot([ymin, ymax], [yi, yi], color="#E67E22", lw=4.5, solid_capstyle="round", label="内腔观测点云 Y 范围 (pad=0)" if yi == 0 else None)
        ax_b.scatter([nom_lo, nom_hi], [yi, yi], color="#C0392B", marker="|", s=140, lw=2.0, zorder=5, label="名义指垫接触面 ±w/2" if yi == 0 else None)
        ax_b.text(nom_hi + 1.2, yi, f"n={d0['n_observed_cavity_points']} | 右隙={d0['gap_to_pos_plane_mm']:.1f}mm", va="center", fontsize=7.4)
    ax_b.axvline(0.0, color="#566573", lw=0.8, ls=":")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([k.replace("single_view_F1::edgegrasp_std_", "1v:").replace("dual_view_O_F1::edgegrasp_std_", "2v:") for k in keys_b], fontsize=8.8)
    ax_b.set_xlim(-26, 48)
    ax_b.set_xlabel("夹爪局部 Y 坐标 (mm)", fontsize=9.0)
    ax_b.set_title("B. 指垫内腔观测点分布与名义接触面（非空抓判据）", fontsize=10.0, fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=7.4)
    ax_b.grid(axis="x", alpha=0.25, ls=":")

    # Panel C: 0037 区间 11 球 24 局部加密对照 + 反例全拦截摘要
    ax_c = axes[2]
    swp_rows = refinement_0037["refinement_sweep"]
    mults = [r["refinement_multiplier"] for r in swp_rows]
    max_pads = [max(s["sphere24_pad_mm"] for s in r["interval11_sphere24_subsamples"]) for r in swp_rows]
    risk_cnts = [r["full_extract_swept_risk_count"] for r in swp_rows]
    ax_c.plot(mults, max_pads, marker="o", color="#2980B9", lw=2.0, label="区间11 球24 扫掠膨胀 (mm)")
    for m, p, rc in zip(mults, max_pads, risk_cnts):
        ax_c.annotate(f"pad={p:.2f}mm\nrisk={rc}", (m, p), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.6, color="#C0392B" if rc > 0 else "#1E8449")
    ax_c.set_xticks(mults)
    ax_c.set_xticklabels([f"×{m}" for m in mults], fontsize=8.8)
    ax_c.set_ylim(0, max(max_pads) * 1.45)
    ax_c.set_xlabel("局部细分倍率（保留 ×1 原判风险不放行）", fontsize=9.0)
    ax_c.set_ylabel("半步扫掠膨胀半径 (mm)", fontsize=9.0)
    n_ce_ok = sum(1 for c in counterexamples if c["passed"])
    ax_c.set_title(f"C. 0037 区间11 局部加密对照（反例拦截 {n_ce_ok}/{len(counterexamples)}）", fontsize=9.8, fontweight="bold")
    ax_c.legend(loc="upper right", fontsize=7.6)
    ax_c.grid(True, alpha=0.25, ls=":")

    fig.suptitle(
        "exp20D：绑定修复、持物联合外接盒与 B2 体素盒保守核验、指垫接触与失抓开度诊断（纯 CPU，eligible_for_physical_submission=False）",
        fontsize=11.4,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = viz_dir / "exp20d_held_envelope_and_contact_diag.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png.relative_to(out_dir))


def run_exp20d_recheck(*, out_dir: Path, allow_existing_snapshot_only: bool = False) -> dict[str, Any]:
    if out_dir.exists():
        if (out_dir / "manifest.sha256").is_file():
            raise FileExistsError(f"Refusing to overwrite finalized archive: {out_dir}")
        existing_items = [p.name for p in out_dir.iterdir()]
        if existing_items and not (allow_existing_snapshot_only and set(existing_items) <= {"pre_edit_snapshot"}):
            raise FileExistsError(f"Refusing to overwrite non-empty directory: {out_dir} ({existing_items})")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 校验原 exp20 冻结清单与 exp18 第四轮冻结清单完整无损
    exp20_manifest_chk = mod_20a.verify_sha256_manifest(FROZEN_EXP20_DIR / "manifest.sha256")
    if not exp20_manifest_chk["ok"]:
        raise RuntimeError(f"Frozen exp20 manifest check failed: {exp20_manifest_chk}")
    ctx_20a = mod_20a.load_and_verify_exp20a_context()
    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    orig_20c = json.loads((FROZEN_EXP20_DIR / "20c/20c_independent_audit_report.json").read_text(encoding="utf-8"))

    # 2) 用修复后的入口重新核验全部 8 份冻结计划
    sph_model = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    f1_q = ctx_20a["f1_q_actual"]
    f1_bp = ctx_20a["f1_base_pose"]
    f1_open_m = ctx_20a["f1_opening_m"]

    rechecked_groups: dict[str, Any] = {}
    held_union_audits: dict[str, Any] = {}
    contact_and_miss_audits: dict[str, Any] = {}
    refinement_0037: dict[str, Any] | None = None
    orig_vs_revised_diffs: list[dict[str, Any]] = []

    for gkey in ("single_view_F1", "dual_view_O_F1"):
        gctx = ctx_20a["groups_ctx"][gkey]
        esdf_g = gctx["esdf_grid"]
        cred_a = audit_esdf_local_credibility(esdf_g)
        validator = gctx["validator"]
        base_ext_res = mod_20c.check_fixed_base_external_static_separated(
            base_pose_w=f1_bp,
            static_fixture_shapes=gctx["static_37"],
            static_clearance_m=0.002,
        )
        pts_w = np.asarray(gctx["obs_corrected"].target_points_w, dtype=np.float64)

        cand_results = []
        orig_cands = {c["candidate_id"]: c for c in orig_20c["groups"][gkey]["candidates"]}
        for prec in rep_20b["groups"][gkey]["candidates"]:
            cid = prec["candidate_id"]
            grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
            cand_raw = next(cd for c_id, _, cd in gctx["grasps"] if c_id == cid)
            npz_p = FROZEN_EXP20_DIR / prec["plan_npz_rel"]

            ev = mod_20c.evaluate_full_plan_candidate_20c(
                plan_npz_path=npz_p,
                plan_record=prec,
                grasp=grasp,
                obs_corrected=gctx["obs_corrected"],
                target_spec=gctx["target_spec"],
                target_T=gctx["target_T"],
                target_proxy_dict=gctx["target_proxy_dict"],
                validator=validator,
                esdf_grid=esdf_g,
                cred_audit=cred_a,
                sph_model=sph_model,
                base_ext_res=base_ext_res,
                f1_q_actual=f1_q,
                f1_base_pose=f1_bp,
                f1_opening_m=f1_open_m,
                allowed_flips=cand_raw["allowed_flips"],
                verify_file_sha256=True,
            )
            cand_results.append(ev)

            # 原结论 vs 修订结论差异记录
            oc = orig_cands[cid]
            orig_vs_revised_diffs.append({
                "group_key": gkey,
                "candidate_id": cid,
                "orig_20c_verdicts": oc["parallel_verdicts"],
                "revised_20d_verdicts": ev["parallel_verdicts"],
                "revised_20d_classification": ev["candidate_classification"],
                "verdicts_identical_on_valid_frozen_plan": bool(oc["parallel_verdicts"] == ev["parallel_verdicts"]),
                "input_binding_verified": bool(ev["input_binding_audit"]["valid"]),
                "held_binding_state": ev["input_binding_audit"]["held_binding_state"],
            })

            key_full = f"{gkey}::{cid}"
            if "approach_linear" in prec["present_segments"]:
                contact_and_miss_audits[key_full] = mod_20d.audit_approach_contact_and_miss_grasp(
                    plan_npz_path=npz_p,
                    plan_record=prec,
                    grasp=grasp,
                    target_points_w=pts_w,
                    validator=validator,
                    esdf_grid=esdf_g,
                    cred_audit=cred_a,
                    sph_model=sph_model,
                    f1_base_pose=f1_bp,
                )
            if prec["has_all_key_segments"]:
                held_union_audits[key_full] = mod_20d.audit_held_union_and_b2_voxel_box(
                    plan_npz_path=npz_p,
                    plan_record=prec,
                    grasp=grasp,
                    target_spec=gctx["target_spec"],
                    target_T=gctx["target_T"],
                    target_points_w=pts_w,
                    validator=validator,
                    esdf_grid=esdf_g,
                    cred_audit=cred_a,
                    sph_model=sph_model,
                    f1_base_pose=f1_bp,
                )
            if gkey == "dual_view_O_F1" and cid == "edgegrasp_std_0037":
                refinement_0037 = mod_20d.audit_0037_interval11_refinement(
                    plan_npz_path=npz_p,
                    grasp=grasp,
                    esdf_grid=esdf_g,
                    cred_audit=cred_a,
                    sph_model=sph_model,
                    f1_base_pose=f1_bp,
                )

        rechecked_groups[gkey] = {
            "group_key": gkey,
            "map_key": gctx["map_key"],
            "map_version_hash": esdf_g.map_version_hash(),
            "classification_counts": {
                "PLANNER_GENERATION_FAILED": sum(1 for c in cand_results if c["candidate_classification"] == "PLANNER_GENERATION_FAILED"),
                "GEOMETRIC_CONFLICT": sum(1 for c in cand_results if c["candidate_classification"] == "GEOMETRIC_CONFLICT"),
                "PERCEPTION_INSUFFICIENT_EVIDENCE": sum(1 for c in cand_results if c["candidate_classification"] == "PERCEPTION_INSUFFICIENT_EVIDENCE"),
                "PERCEPTION_CONFIRMED_CONFLICT": sum(1 for c in cand_results if c["candidate_classification"] == "PERCEPTION_CONFIRMED_CONFLICT"),
                "INPUT_INVALID": sum(1 for c in cand_results if c["candidate_classification"] == "INPUT_INVALID"),
                "LIMITED_OFFLINE_PASS": sum(1 for c in cand_results if c["candidate_classification"] == "LIMITED_OFFLINE_PASS"),
            },
            "candidates": cand_results,
        }

    # 3) 运行全部 20D 反例（含 Codex 两项误判的双哈希变体与上层回放入口）
    counterexamples = mod_20d.run_20d_counterexample_suite(frozen_exp20_dir=FROZEN_EXP20_DIR, ctx_20a=ctx_20a)
    if not all(c["passed"] for c in counterexamples):
        failed_ids = [c["case_id"] for c in counterexamples if not c["passed"]]
        raise RuntimeError(f"20D counterexample suite failed: {failed_ids}")

    # 4) 绘图
    assert refinement_0037 is not None
    viz_rel = render_exp20d_diagnostic_figure(
        out_dir=out_dir,
        held_union_audits=held_union_audits,
        contact_audits=contact_and_miss_audits,
        refinement_0037=refinement_0037,
        counterexamples=counterexamples,
    )

    rep_20d = {
        "schema": "exp20d_binding_fix_and_extended_audit_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "frozen_exp20_manifest_check": exp20_manifest_chk,
        "r4_manifest_check": ctx_20a["r4_manifest_check"],
        "orig_vs_revised_frozen_8_plans": orig_vs_revised_diffs,
        "groups": rechecked_groups,
        "held_union_and_b2_voxel_box_audits": held_union_audits,
        "approach_contact_and_miss_grasp_audits": contact_and_miss_audits,
        "refinement_0037_interval11_sphere24": refinement_0037,
        "counterexamples_summary": {
            "total": len(counterexamples),
            "passed": sum(1 for c in counterexamples if c["passed"]),
            "all_passed": all(c["passed"] for c in counterexamples),
        },
        "visualization_rel": viz_rel,
    }
    (out_dir / "20d_recheck_report.json").write_text(json.dumps(rep_20d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "20d_counterexamples_report.json").write_text(json.dumps(counterexamples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5) 写入输入/源码哈希、改动清单与 manifest.sha256
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    src_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        ROOT / "mobile_manipulator/planning/curobo/grasp_planner.py",
        ROOT / "mobile_manipulator/planning/curobo/xarm6_model.py",
        ROOT / "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        ROOT / "mobile_manipulator/tasks/grasp_executor_6dof.py",
        EXP20_LAUNCH / "exp20a_inputs_and_errata.py",
        EXP20_LAUNCH / "exp20c_verify_and_exec_compare.py",
        EXP20_LAUNCH / "run_exp20_full_chain.py",
        EXP20_LAUNCH / "exp20d_extended_diagnostics.py",
        EXP20_LAUNCH / "run_exp20d_recheck.py",
    ]
    input_files = sorted(
        list(ctx_20a["input_files"])
        + [FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json"]
        + sorted((FROZEN_EXP20_DIR / "20b/plans").glob("*.npz"))
    )
    input_manifest = {
        "schema": "exp20d_input_and_source_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "isolation_declared": {
            "cpu_only": True,
            "isaac_launches": 0,
            "gpu_calls": 0,
            "uses_sim_gt_or_posthoc_state": False,
            "f0_excluded": True,
            "public_source_modified": False,
        },
        "input_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in input_files
        ],
        "source_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in src_files
        ],
    }
    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 改动清单（对照 pre_edit_snapshot 若存在）
    changed_manifest = {
        "schema": "exp20d_changed_files_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "public_source_modified": False,
        "modified_experiment_files": [
            {"path": "launch/experiments/exp20_full_grasp_chain/exp20c_verify_and_exec_compare.py", "sha256": mod_20a.sha256_file(EXP20_LAUNCH / "exp20c_verify_and_exec_compare.py")},
            {"path": "launch/experiments/exp20_full_grasp_chain/run_exp20_full_chain.py", "sha256": mod_20a.sha256_file(EXP20_LAUNCH / "run_exp20_full_chain.py")},
        ],
        "added_experiment_files": [
            {"path": "launch/experiments/exp20_full_grasp_chain/exp20d_extended_diagnostics.py", "sha256": mod_20a.sha256_file(EXP20_LAUNCH / "exp20d_extended_diagnostics.py")},
            {"path": "launch/experiments/exp20_full_grasp_chain/run_exp20d_recheck.py", "sha256": mod_20a.sha256_file(EXP20_LAUNCH / "run_exp20d_recheck.py")},
        ],
        "pre_edit_snapshot_present": bool((out_dir / "pre_edit_snapshot/pre_edit_manifest.json").is_file()),
    }
    (out_dir / "changed_files_manifest.json").write_text(json.dumps(changed_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # output_manifest + manifest.sha256
    files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json")
    )
    entries = [
        {"path": p.relative_to(out_dir).as_posix(), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)}
        for p in files
    ]
    out_manifest = {
        "schema": "exp20d_output_manifest_v1",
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
    om_p.write_text(json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha_lines = [f"{e['sha256']}  {e['path']}" for e in entries]
    sha_lines.append(f"{mod_20a.sha256_file(om_p)}  output_manifest.json")
    (out_dir / "manifest.sha256").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")
    return rep_20d


def main() -> int:
    ap = argparse.ArgumentParser(description="exp20D 纯 CPU 补验入口")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--allow-existing-snapshot-only", action="store_true")
    args = ap.parse_args()
    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (ROOT / out_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "generated/experiments/exp20_full_grasp_chain" / f"{ts}_exp20d_recheck"

    rep = run_exp20d_recheck(out_dir=out_dir, allow_existing_snapshot_only=bool(args.allow_existing_snapshot_only))
    print(f"[exp20D] out_dir={out_dir}")
    for gk, g in rep["groups"].items():
        print(f"[exp20D] {gk:16s} | counts={g['classification_counts']}")
    print(f"[exp20D] counterexamples={rep['counterexamples_summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
