#!/usr/bin/env python3
"""exp21D 纯 CPU 同幕接入与离线验收总管线：串联 21D1（真实 SimulationRuntime 接口适配）、
21D2（统一编译+公共球体积+20C/20D/19D 全量 120 Hz 核验）与 21D3（统一单幕入口 7 条 CPU dry-run）。

全程严格纯 CPU 离线：零 Isaac Sim、零 GPU、零真实下发、零公共源码与历史归档改动、零 Git 写操作。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp21d2_unified_compile_and_verify as mod_21d2
import exp21d3_single_episode_entry as mod_21d3


_cjk_candidates = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "SimHei"]
_avail_fonts = {f.name for f in font_manager.fontManager.ttflist}
_chosen_font = next((f for f in _cjk_candidates if f in _avail_fonts), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [_chosen_font, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_exp21d_visualizations(
    *,
    rep_d2: Mapping[str, Any],
    rep_d3: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.5), dpi=170)

    # Panel A: 21D2 真实 0035/0037 简化路径逐连杆 120 Hz 球体积越界比例（纠正 0.80x0.80x0.60m 地图覆盖口径！）
    ax = axes[0]
    r35 = next(r for r in rep_d2["real_4_plans_zero_format_errors_and_zero_dispatch"] if r["candidate_id"] == "edgegrasp_std_0035" and r["mode"] == "final_simplified")
    r37 = next(r for r in rep_d2["real_4_plans_zero_format_errors_and_zero_dispatch"] if r["candidate_id"] == "edgegrasp_std_0037" and r["mode"] == "final_simplified")
    links = ["base_footprint", "xarm_link1", "xarm_link2", "xarm_link3", "xarm_link4", "xarm_link5", "xarm_link6", "xarm_left_finger", "xarm_right_finger"]
    short_lbls = ["base", "link1", "link2", "link3", "link4", "link5", "link6", "L_fing", "R_fing"]
    cov35_c = [100.0 * r35["link_volume_coverage_totals"][l]["center_oob"] / max(1, r35["link_volume_coverage_totals"][l]["total"]) for l in links]
    cov35_v = [100.0 * r35["link_volume_coverage_totals"][l]["volume_oob"] / max(1, r35["link_volume_coverage_totals"][l]["total"]) for l in links]
    cov37_v = [100.0 * r37["link_volume_coverage_totals"][l]["volume_oob"] / max(1, r37["link_volume_coverage_totals"][l]["total"]) for l in links]
    x = np.arange(len(links))
    w = 0.26
    ax.bar(x - w, cov35_c, width=w, color="#95A5A6", label="0035 球心图外比例 (%)")
    ax.bar(x, cov35_v, width=w, color="#2E86C1", label="0035 球体图外比例 (%)")
    ax.bar(x + w, cov37_v, width=w, color="#8E44AD", label="0037 球体图外比例 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=8.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("位于 0.80×0.80×0.60 m B2 地图外比例 (%)", fontsize=8.6)
    ax.set_title("A. 21D2 真实公共球体积逐连杆覆盖（纠正 link4/link6 越界口径）", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: 21D3 统一单幕入口 7 条 CPU dry-run 流水线推进深度与停止点
    ax2 = axes[1]
    scens = rep_d3["scenarios"]
    y = np.arange(len(scens))[::-1]
    n_exec = [s["n_stages_executed"] for s in scens]
    colors = ["#27AE60" if s["outcome"] == "DRY_RUN_SYNTH_CHAIN_COMPLETED" else "#E67E22" for s in scens]
    bars = ax2.barh(y, n_exec, height=0.58, color=colors, alpha=0.9)
    for b, s in zip(bars, scens):
        ax2.text(b.get_width() + 0.18, b.get_y() + b.get_height() * 0.5, f"{s['n_stages_executed']}/10 · 止于 {s['stopped_at_stage']}", va="center", fontsize=7.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels([s["scenario_id"].replace("_early_exit", "") for s in scens], fontsize=8.0)
    ax2.set_xlim(0, 17.5)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel("已执行阶段数（共 10 级同幕流水线，真实物理步=0）", fontsize=8.6)
    ax2.set_title("B. 21D3 统一单幕入口 7 条 CPU dry-run 场景推进与提前退出", fontsize=9.6, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, ls=":")

    fig.tight_layout()
    p = viz_dir / "exp21d_volume_coverage_and_single_episode_dryrun.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved["d2_d3_coverage_and_dryrun"] = str(p.relative_to(out_dir))
    return saved


def write_manifests(out_dir: Path) -> None:
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    in_paths = [
        "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/manifest.sha256",
        "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/manifest.sha256",
        "generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify/manifest.sha256",
        "mobile_manipulator/sim/runtime.py",
        "mobile_manipulator/sim/commands.py",
        "mobile_manipulator/control/arm_target.py",
        "mobile_manipulator/control/gripper_target.py",
        "mobile_manipulator/control/contact_safety.py",
        "mobile_manipulator/scene/contact_observation.py",
        "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        "launch/experiments/exp21_offline_exec_prep/exp21d1_runtime_adapter_executor.py",
        "launch/experiments/exp21_offline_exec_prep/exp21d2_unified_compile_and_verify.py",
        "launch/experiments/exp21_offline_exec_prep/exp21d3_single_episode_entry.py",
        "launch/experiments/exp21_offline_exec_prep/run_exp21d_pipeline.py",
    ]
    input_manifest = {
        "schema": "exp21d_input_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "git_head": git_head,
        "python_version": sys.version.split()[0],
        "isolation_declared": "pure_cpu_offline_zero_isaac_zero_gpu_zero_public_code_edits",
        "source_files": [
            {"path": p, "sha256": mod_20a.sha256_file(ROOT / p)}
            for p in in_paths
            if (ROOT / p).is_file()
        ],
    }
    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json"))
    entries = [{"path": p.relative_to(out_dir).as_posix(), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)} for p in files]
    om = {
        "schema": "exp21d_output_manifest_v1",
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
    sha_lines.append(f"{mod_20a.sha256_file(om_p)}  output_manifest.json")
    (out_dir / "manifest.sha256").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="exp21D 纯 CPU 同幕接入与离线验收总管线")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    if (out_dir / "manifest.sha256").is_file():
        raise FileExistsError(f"Refusing to overwrite finalized archive: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx_20a = mod_20a.load_and_verify_exp20a_context()

    # 1) 21D2（内含同入口 21D1 全部 13 项真实 SimulationRuntime 形状场景 + 4 份真实旧计划全量公共球体积重核 + 单变量反例）
    rep_d2_raw = mod_21d2.run_21d2_unified_verification_suite(ctx_20a=ctx_20a)
    synth_bundle = rep_d2_raw.pop("_synth_bundle_runtime_ref")
    rep_d2_raw.pop("_synth_ok_result_ref")
    rep_d1 = rep_d2_raw["d1_runtime_adapter_on_same_unified_synth_plan"]

    (out_dir / "21d1_runtime_adapter_report.json").write_text(json.dumps(rep_d1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "21d2_unified_compile_verify_report.json").write_text(json.dumps(rep_d2_raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21D1] cases={rep_d1['n_cases_passed']}/{rep_d1['n_cases']} all_passed={rep_d1['all_cases_passed']}", flush=True)
    print(f"[21D2] all_checks_passed={rep_d2_raw['all_checks_passed']}", flush=True)

    # 2) 21D3 统一单幕入口 7 条 CPU dry-run
    rep_d3 = mod_21d3.run_21d3_dry_run_suite(synth_bundle=synth_bundle, out_root=out_dir)
    (out_dir / "21d3_single_episode_dry_run_report.json").write_text(json.dumps(rep_d3, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21D3] scenarios={rep_d3['n_scenarios_passed']}/{rep_d3['n_scenarios']} all_passed={rep_d3['all_scenarios_passed']}", flush=True)

    # 3) 可视化与总汇报
    viz_rel = render_exp21d_visualizations(rep_d2=rep_d2_raw, rep_d3=rep_d3, out_dir=out_dir)
    master = {
        "schema": "exp21d_complete_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "d1_summary": {
            "n_cases": rep_d1["n_cases"],
            "n_cases_passed": rep_d1["n_cases_passed"],
            "all_cases_passed": rep_d1["all_cases_passed"],
        },
        "d2_summary": {
            "all_checks_passed": rep_d2_raw["all_checks_passed"],
            "real_4_plans_zero_format_errors": all(r["zero_format_errors"] for r in rep_d2_raw["real_4_plans_zero_format_errors_and_zero_dispatch"]),
            "real_4_plans_zero_dispatch": all(r["dispatched_commands_count"] == 0 for r in rep_d2_raw["real_4_plans_zero_format_errors_and_zero_dispatch"]),
            "synth_clean_status": rep_d2_raw["synth_clean_unified_pass_verdict"]["final_status"],
        },
        "d3_summary": {
            "n_scenarios": rep_d3["n_scenarios"],
            "n_scenarios_passed": rep_d3["n_scenarios_passed"],
            "all_scenarios_passed": rep_d3["all_scenarios_passed"],
            "backend_mode": rep_d3["backend_mode"],
        },
        "visualizations": viz_rel,
    }
    (out_dir / "21d_complete_report.json").write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    write_manifests(out_dir)
    print(f"[21D-FINAL] Frozen manifest written to {out_dir / 'manifest.sha256'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
