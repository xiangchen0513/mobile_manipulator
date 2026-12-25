#!/usr/bin/env python3
"""exp20_full_grasp_chain 统一离线调度入口（20A 绑定勘误 -> 可选 20B 单次 GPU 规划批次 -> 20C 独立核验与执行路径对照）。

硬约束：
1. 默认自动创建全新时间戳目录，拒绝覆盖已有非空归档目录；
2. 禁止启动 Isaac Sim、禁止物理执行、禁止读取仿真真值或 posthoc_only_sim_gt_state.json；
3. GPU 20B 仅在显式传入 --run-gpu-20b 且经本地 env_curobo 环境检查后串行调用一次（<= 8 候选）；
4. 全程 eligible_for_physical_submission = False，physical_executed = None，physical_success = None。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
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

from exp20a_inputs_and_errata import (
    EXP18_R4_FROZEN_DIR,
    load_and_verify_exp20a_context,
    sha256_file,
)
from exp20c_verify_and_exec_compare import (
    build_exp21_executor_interface_recommendations,
    check_fixed_base_external_static_separated,
    compare_dense_vs_executor_dispatched_segment,
    evaluate_full_plan_candidate_20c,
    render_exp20_side_view_and_summary,
)
from mobile_manipulator.contracts.gripper_geometry import OFFLINE_USD_COLLIDERS_PATH
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF


CUROBO_CONDA_PY = Path("/home/xiangchen/miniconda3/envs/env_curobo/bin/python")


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
        "schema": "exp20_output_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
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


def run_exp20_pipeline(
    *,
    out_dir: Path,
    run_gpu_20b: bool = False,
    existing_20b_report_dir: Path | None = None,
    stage: str = "all",
    seed: int = 42,
    max_free_attempts: int = 2,
) -> dict[str, Any]:
    if stage not in ("all", "20a_prepare", "20c_finalize"):
        raise ValueError(f"Unsupported stage={stage!r}")
    if stage in ("all", "20a_prepare"):
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "20a").mkdir(parents=True, exist_ok=True)
        (out_dir / "20b").mkdir(parents=True, exist_ok=True)
        (out_dir / "20c").mkdir(parents=True, exist_ok=True)
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    else:
        if not (out_dir / "20a/20a_binding_and_reconciliation.json").is_file():
            raise FileNotFoundError(f"20c_finalize requires prepared 20a artifacts in {out_dir}")
        if (out_dir / "manifest.sha256").is_file():
            raise FileExistsError(f"Refusing to overwrite already finalized archive: {out_dir}")

    # --- 20A: 纯 CPU 冻结输入绑定与货架退出参数勘误 ---
    ctx_20a = load_and_verify_exp20a_context(r4_dir=EXP18_R4_FROZEN_DIR)
    if stage in ("all", "20a_prepare"):
        (out_dir / "20a/input_diff_manifest.json").write_text(
            json.dumps(ctx_20a["input_diff_manifest"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "20a/20a_binding_and_reconciliation.json").write_text(
            json.dumps(
                {
                    "schema": "exp20a_binding_and_reconciliation_v1",
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "eligible_for_physical_submission": False,
                    "physical_executed": None,
                    "physical_success": None,
                    "r4_manifest_check": ctx_20a["r4_manifest_check"],
                    "f1_start_state": {
                        "q_view_actual_rad": [round(float(v), 7) for v in ctx_20a["f1_q_actual"]],
                        "actual_base_pose_w": [round(float(v), 6) for v in ctx_20a["f1_base_pose"]],
                        "measured_opening_mm": round(float(ctx_20a["f1_opening_m"]) * 1000.0, 4),
                    },
                    "frame_shas": ctx_20a["frame_shas"],
                    "groups": ctx_20a["groups_summary"],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        if stage == "20a_prepare":
            return {"out_dir": str(out_dir), "b20_status": "prepared_awaiting_20b", "rep_20c": None}

    # --- 20B: 可选单次 env_curobo GPU 完整规划批次（<= 8 候选） ---
    rep_20b: dict[str, Any] | None = None
    b20_status = "skipped_cpu_only"
    if stage == "20c_finalize":
        local_20b_p = out_dir / "20b/20b_full_plan_report.json"
        if local_20b_p.is_file():
            rep_20b = json.loads(local_20b_p.read_text(encoding="utf-8"))
            b20_status = "completed_gpu_batch_external_step"
    elif run_gpu_20b:
        if not CUROBO_CONDA_PY.is_file():
            b20_status = f"blocked_missing_env_curobo({CUROBO_CONDA_PY})"
        else:
            env = dict(os.environ)
            env.pop("PYTHONNOUSERSITE", None)
            env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'third_party/curobo'}"
            env["OPENBLAS_NUM_THREADS"] = "1"
            cmd = [
                str(CUROBO_CONDA_PY),
                "-B",
                str(EXP20_LAUNCH / "worker_20b_curobo_full_plan.py"),
                "--out-dir",
                str(out_dir),
                "--seed",
                str(seed),
                "--max-free-attempts",
                str(max_free_attempts),
            ]
            log_p = out_dir / "logs/20b_curobo_full_plan.log"
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
            log_p.write_text(
                f"CMD: {' '.join(cmd)}\nRETURNCODE: {proc.returncode}\n\n=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n",
                encoding="utf-8",
            )
            if proc.returncode != 0:
                raise RuntimeError(f"20B env_curobo worker failed (rc={proc.returncode}); see {log_p}")
            rep_20b = json.loads((out_dir / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
            b20_status = "completed_gpu_batch"
    elif existing_20b_report_dir is not None:
        rep_p = existing_20b_report_dir / "20b/20b_full_plan_report.json"
        rep_20b = json.loads(rep_p.read_text(encoding="utf-8"))
        b20_status = f"loaded_readonly_from:{existing_20b_report_dir}"

    # --- 20C: 纯 CPU 独立安全核验 + 执行路径一致性对照（含 4 条旧 18C 预抓轨迹） ---
    sph_model = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    f1_q = ctx_20a["f1_q_actual"]
    f1_bp = ctx_20a["f1_base_pose"]

    old_18c_exec_comparisons: list[dict[str, Any]] = []
    groups_20c: dict[str, Any] = {}

    for gkey in ("single_view_F1", "dual_view_O_F1"):
        gctx = ctx_20a["groups_ctx"][gkey]
        esdf_g = gctx["esdf_grid"]
        cred_a = audit_esdf_local_credibility(esdf_g)
        validator = gctx["validator"]
        base_ext_res = check_fixed_base_external_static_separated(
            base_pose_w=f1_bp,
            static_fixture_shapes=gctx["static_37"],
            static_clearance_m=0.002,
        )

        # 1) 对该组已有冻结 18C 成功预抓轨迹执行 dense vs executor(2-seg) 路径对照与重新独立核验
        for old_t in gctx["old_traj_checks"]:
            tp = ROOT / old_t["trajectory_file"]
            cid = old_t["candidate_id"]
            grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
            with np.load(tp, allow_pickle=False) as tz:
                q_old = np.asarray(tz["q_traj_rad"], dtype=np.float64)
                gap_old = float(np.asarray(tz["pregrasp_opening_m"]).item())
            cmp_old = compare_dense_vs_executor_dispatched_segment(
                label=f"old18c__{gkey}__{cid}__pregrasp",
                dense_q=q_old,
                dispatch_mode="pregrasp_transit_2seg",
                base_pose_w=f1_bp,
                finger_gap_m=gap_old,
                tcp_offset_z_m=grasp.tcp_offset_z_m,
                validator=validator,
                esdf_grid=esdf_g,
                cred_audit=cred_a,
                sph_model=sph_model,
                static_clearance_m=0.005,
                target_proxy_dict=gctx["target_proxy_dict"],
                check_target_proxy_as_obstacle=True,
                base_external_static_result=base_ext_res,
            )
            old_18c_exec_comparisons.append(cmp_old)

        # 2) 对 20B 生成的全部候选计划做 7 段独立核验 + 执行路径对照
        cands_20c = []
        if rep_20b is not None:
            plan_base_dir = out_dir if existing_20b_report_dir is None else existing_20b_report_dir
            for prec in rep_20b["groups"][gkey]["candidates"]:
                cid = prec["candidate_id"]
                grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
                c_eval = evaluate_full_plan_candidate_20c(
                    plan_npz_path=plan_base_dir / prec["plan_npz_rel"],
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
                    f1_opening_m=ctx_20a["f1_opening_m"],
                    verify_file_sha256=True,
                )
                cands_20c.append(c_eval)

        groups_20c[gkey] = {
            "group_key": gkey,
            "map_key": gctx["map_key"],
            "map_version_hash": esdf_g.map_version_hash(),
            "fixed_base_external_static_check": base_ext_res,
            "n_candidates": len(cands_20c),
            "n_curobo_plan_complete": sum(1 for c in cands_20c if c["parallel_verdicts"]["1_curobo_plan_complete"]),
            "n_independent_untrimmed_geom_ok": sum(1 for c in cands_20c if c["parallel_verdicts"]["3_independent_untrimmed_geom_audit_ok"]),
            "n_perception_b2_limited_pass": sum(1 for c in cands_20c if c["parallel_verdicts"]["4_perception_b2_safety_status"] == "LIMITED_OFFLINE_PASS"),
            "n_input_invalid": sum(1 for c in cands_20c if c.get("candidate_classification") == "INPUT_INVALID"),
            "n_planner_generation_failed": sum(1 for c in cands_20c if c.get("candidate_classification") == "PLANNER_GENERATION_FAILED"),
            "n_geometric_conflict": sum(1 for c in cands_20c if c.get("candidate_classification") == "GEOMETRIC_CONFLICT"),
            "n_perception_insufficient_evidence": sum(1 for c in cands_20c if c.get("candidate_classification") == "PERCEPTION_INSUFFICIENT_EVIDENCE"),
            "candidates": cands_20c,
        }

    rep_20c = {
        "schema": "exp20c_independent_audit_and_exec_compare_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "b20_execution_status": b20_status,
        "old_18c_pregrasp_executor_comparisons": old_18c_exec_comparisons,
        "groups": groups_20c,
        "exp21_executor_interface_recommendations": build_exp21_executor_interface_recommendations(),
    }

    viz_rel = render_exp20_side_view_and_summary(
        out_dir=out_dir,
        ctx_20a=ctx_20a,
        rep_20b=rep_20b,
        rep_20c=rep_20c,
        plan_base_dir=(out_dir if existing_20b_report_dir is None else existing_20b_report_dir),
    )
    rep_20c["visualization_side_view_and_matrix_rel"] = viz_rel

    (out_dir / "20c/20c_independent_audit_report.json").write_text(
        json.dumps(rep_20c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # --- 输入与源码哈希清单 + manifest.sha256 ---
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    src_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        ROOT / "mobile_manipulator/planning/curobo/grasp_planner.py",
        ROOT / "mobile_manipulator/planning/grasp_planners.py",
        ROOT / "mobile_manipulator/planning/pregrasp_safety_verifier.py",
        ROOT / "mobile_manipulator/grasping/interface.py",
        ROOT / "mobile_manipulator/tasks/grasp_executor_6dof.py",
        ROOT / "mobile_manipulator/scene/usd_collision_validator.py",
        EXP20_LAUNCH / "exp20a_inputs_and_errata.py",
        EXP20_LAUNCH / "worker_20b_curobo_full_plan.py",
        EXP20_LAUNCH / "exp20c_verify_and_exec_compare.py",
        EXP20_LAUNCH / "run_exp20_full_chain.py",
    ]
    input_manifest = {
        "schema": "exp20_input_and_source_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "r4_frozen_manifest_check": ctx_20a["r4_manifest_check"],
        "isolation_declared": {
            "isaac_launches": 0,
            "physical_executed": None,
            "uses_sim_gt_or_posthoc_state": False,
            "f0_excluded": True,
        },
        "input_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in ctx_20a["input_files"]
        ],
        "source_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in src_files
        ],
    }
    (out_dir / "input_manifest.json").write_text(
        json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_output_manifest_and_sha256(out_dir, input_manifest)
    return {
        "out_dir": str(out_dir),
        "b20_status": b20_status,
        "rep_20c": rep_20c,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="exp20_full_grasp_chain 离线完整规划与独立安全核验入口。")
    ap.add_argument("--out-dir", type=str, default="", help="全新时间戳目录（默认自动新建，拒绝覆盖非空目录）")
    ap.add_argument("--stage", type=str, default="all", choices=("all", "20a_prepare", "20c_finalize"))
    ap.add_argument("--run-gpu-20b", action="store_true", help="显式启用单次 env_curobo GPU 完整规划批次（<=8候选）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-free-attempts", type=int, default=2)
    args = ap.parse_args()
    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (ROOT / out_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = "exp20_full_chain" if args.run_gpu_20b else "exp20_cpu_precheck"
        out_dir = ROOT / "generated/experiments/exp20_full_grasp_chain" / f"{ts}_{tag}"

    res = run_exp20_pipeline(
        out_dir=out_dir,
        run_gpu_20b=bool(args.run_gpu_20b),
        stage=str(args.stage),
        seed=int(args.seed),
        max_free_attempts=int(args.max_free_attempts),
    )
    print(f"[exp20] out_dir={res['out_dir']} status={res['b20_status']}")
    if res["rep_20c"] is not None:
        for gkey, g in res["rep_20c"]["groups"].items():
            print(
                f"[exp20] {gkey:16s} | cands={g['n_candidates']} "
                f"| plan_complete={g['n_curobo_plan_complete']} "
                f"| indep_geom_ok={g['n_independent_untrimmed_geom_ok']} "
                f"| b2_pass={g['n_perception_b2_limited_pass']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
