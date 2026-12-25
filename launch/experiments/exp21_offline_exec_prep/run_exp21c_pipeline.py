#!/usr/bin/env python3
"""exp21C 纯 CPU 离线收尾编排入口：串联 21C1（真实公共接口平行夹爪执行与监测）、21C2（0035/0037 全量 120 Hz 简化重核）
与 21C3（O->F1 vs F1->O 顺序差异对 0037 路径影响），生成可视化、单幕物理验收预案与 SHA-256 冻结归档。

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
import exp21a_exec_plan as mod_21a_plan
import exp21b1_verified_executor as mod_21b1
import exp21c1_public_parallel_executor as mod_21c1
import exp21c2_full_simplified_verify as mod_21c2
import exp21c3_order_impact_check as mod_21c3
import run_exp21a_offline_prep as mod_21a_prep
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    get_cached_sphere_model,
)
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


_cjk_candidates = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "SimHei"]
_avail_fonts = {f.name for f in font_manager.fontManager.ttflist}
_chosen_font = next((f for f in _cjk_candidates if f in _avail_fonts), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [_chosen_font, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_verified_synth_plan_for_21c1(ctx_20a: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """构造与 21A/21B 同源的合成合法计划与独立凭证（执行正例仅用合成计划，绝不下发真实 0035/0037）。"""
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    bp_syn = ctx_20a["f1_base_pose"]
    dense_segs, q_start_syn, open_pre_syn, open_close_syn = mod_21a_prep.build_synthetic_shelf_fixture_segments(ctx_20a["f1_q_actual"])
    free_grid = mod_21a_prep.build_clean_synthetic_free_grid()
    val_empty = UsdCollisionValidator.from_observed_scene([], [])
    q_chord_mid = 0.5 * (dense_segs["free_to_pregrasp"][0] + dense_segs["free_to_pregrasp"][10])
    T6_chord = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_obs = T6_chord[:3, 3] + T6_chord[:3, 2] * 0.142
    val_pillar = UsdCollisionValidator.from_observed_scene(
        [{"path": "/World/Scene/SynthAvoidancePillar/geometry/mesh", "body": None, "bounds_frame": "world", "local_min": (p_obs - 0.015).tolist(), "local_max": (p_obs + 0.015).tolist(), "enabled": True}],
        [],
    )
    synth_plan = mod_21a_plan.compile_synthetic_fixture_plan(
        plan_id="exp21c1_synth_dense_valid",
        base_pose_w=bp_syn,
        q_start_rad=q_start_syn,
        dense_segs=dense_segs,
        open_pre_mm=open_pre_syn,
        open_close_mm=open_close_syn,
        validator=val_pillar,
        esdf_grid=free_grid,
        sph_model=sph,
        compile_mode="full_dense_segments",
    )
    synth_att = mod_21b1.attach_synthetic_attestation(synth_plan)
    return synth_plan, synth_att


def build_next_single_episode_proposal() -> dict[str, Any]:
    """给出下一次受控 C06 单幕物理验收的具体预案（明确区分受控单目标已知静态场景与全传感安全口径；不得自行启用假设或启动仿真）。"""
    return {
        "policy_warning": "本预案仅供 Codex 独立技术评审与下一阶段授权决策，严禁未经批准自行启用受控假设或启动 Isaac 仿真。",
        "two_safety_scopes_explicitly_separated": {
            "scope_A_controlled_single_target_known_static_c06": {
                "applicable_condition": "仅适用于 C06 已知 exp04_rack35_mixed 货架结构（37 静障盒 + 19D 固定底盘 6 形状外部静态校验）、无额外未建模动态障碍、单目标单幕物理闭环验证。",
                "explicit_blindspot_disclaimers": [
                    "机械臂后段（link1–link4）与底盘 100% 位于 0.80×1.20×0.70 m 局部 B2 地图外，无视觉传感覆盖；",
                    "腕部近距（< 0.05 m）与腕部相机后方无传感覆盖，绝不标注为全向无盲区；",
                    "残余边界体素 [40,46,11]（F1 掩膜外缘 +1 px）与 [42,45,11]（O 掩膜外缘 1–2 px）如实记录，不采用默认外扩掩膜消除。",
                ],
                "allowed_verification_goal": "验证真实 PhysX 下固定规则简化轨迹跟踪、平行夹爪方式 B（持续目标 0.0 无超时 + 独立接触对/开度/失抓逐拍监测）、ContactSafety 全程开启下的真实抓取接触建立、摩擦滑移、抽出出界与 2 s 稳定保持。",
            },
            "scope_B_full_sensor_evidence_autonomy": {
                "still_missing_conditions": [
                    "腕部/夹指盲区补观策略（主动视角补充未知体素，不可将未知当作自由）；",
                    "后臂与底盘动态障碍感知接入（底盘广角深度或 3D LiDAR，与实车 MID360 对齐）；",
                    "真实在线目标跟踪器（取代单幕离线评测或仿真物体位姿读取，在保持期实时估计目标抬升高度与出界 X，无力/触觉传感器时区分接触对身份与真实夹持力）；",
                    "消除微抬联合盒与 B2 边界体素直接重叠（例如精细分割或基于三维几何一致性剔除边界误投影而非盲目二维膨胀）。",
                ],
            },
        },
        "online_signals_and_protections_required": {
            "already_available_on_public_runtime": [
                "robot_state(): arm_q / arm_qd / arm_target / arm_command_state / base_pose_w / gripper_actual / gripper_target / contact_safety；",
                "InProcessCommands: submit_arm_target / submit_gripper_target(0.0, timeout_s=None) / submit_base_velocity(120 Hz) / command_result(当步立即锁存) / cancel_commands / stop_base；",
                "collision_observer.snapshot(): active_pairs（仿真特有实体路径接触对，不等同于受力）与 ContactSafety 共享碰撞保护。",
            ],
            "still_missing_online_signals_and_interface_gaps": [
                "在线独立目标出界/抬升估计器（实机/无真值场景尚缺；受控单幕仿真中若无在线视觉跟踪器，须将物理出界/抬升记录严格归入事后评测而非在线决策，在线阶段仅依赖双侧接触对+开度防失抓+运动学末端位姿）；",
                "公共 InProcessCommands 无按 command_id 细粒度取消接口（混合所有权发生 external superseded 时只能停本任务并退让，不可调全局 cancel_commands）；",
                "公共 ArmTargetState.move() 单段强制 0.5 s 停顿导致稠密轨迹需 104.5 s（实验侧采用固定 DP 简化 + 全量 120 Hz 独立重核可先行把命令生成降至 17–20 s，不改公共源码即可执行单幕；长期若需平滑连续轨迹再立项改公共控制层）。",
            ],
            "mandatory_single_episode_guards": [
                "1. 同幕新鲜采集 O -> F1（禁止复放旧 F1 文件或旧轨迹），完成预测分割 -> 本体过滤 -> B2 建图（保持 O->F1 正式顺序）-> 候选 -> 完整规划 -> 固定规则简化 -> 全量 120 Hz 无跳步独立重核（含 19D 底盘、两段开度、联合盒步间位移 SAT）-> 凭证绑定；",
                "2. 若单幕计划仍存在联合盒与 B2 占据直接重叠或未知体素：默认门控必须拒绝下发；仅当 Codex 书面批准启用“受控单幕物理验收特许模式”（仅放行已知 37 静障+自碰+19D 底盘+全量 120 Hz 几何零冲突且显式记录 B2 边界状态）时方可进入物理执行，且严禁将结果写成全传感自主通过；",
                "3. 执行中全程开启 ContactSafety、120 Hz 电子驻车（20 mm / 3° 硬中止）、方式 B 持续闭合（target=0.0, timeout_s=None）+ 任务级 1.5 s 闭合期限 + 连续 15 步双侧同物体接触确认 + 微抬至保持每步监测双侧接触与防闭空（g > 0.05），任一异常立即 cancel_commands（独占所有权时）并保持爪态不擅自松爪。",
            ],
        },
    }


def render_exp21c_visualizations(
    *,
    rep_c1: Mapping[str, Any],
    rep_c2: Mapping[str, Any],
    rep_c3: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # === 图 1：21C1 平行夹爪方式 A vs 方式 B 对比 + 取消后指令冻结 vs 反馈收敛对照 ===
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=170)

    # Panel A: 方式 A vs 方式 B（驱动压紧误差 mm & 等待步数）
    ax = axes[0]
    cm = rep_c1["closure_mode_comparison"]
    mA = cm["method_A_retarget_to_actual_g"]
    mB = cm["method_B_keep_zero_target_no_timeout_with_task_monitor"]
    cats = ["方式 A：改目标至实测开度\n(0.38, 等 50 步才 succeeded)", "方式 B：维持目标 0.0 (无超时)\n+ 任务侧持续双侧接触监测"]
    err_before = [mA["drive_pos_err_before_mm"], mB["drive_pos_err_preserved_mm"]]
    err_after = [mA["drive_pos_err_after_mm"], mB["drive_pos_err_preserved_mm"]]
    x = np.arange(2)
    b1 = ax.bar(x - 0.17, err_before, width=0.30, color="#7F8C8D", label="接触阻挡时驱动位置误差 (mm)")
    b2 = ax.bar(x + 0.17, err_after, width=0.30, color=["#E74C3C", "#27AE60"], label="接管/保持阶段驱动位置误差 (mm)")
    for b, v in zip(b1, err_before):
        ax.text(b.get_x() + b.get_width() * 0.5, v + 0.45, f"{v:.2f} mm", ha="center", va="bottom", fontsize=8.5)
    for b, v, note in zip(b2, err_after, ["0.00 mm\n(失持力余量!)", f"{mB['drive_pos_err_preserved_mm']:.2f} mm\n(保留压紧误差)"]):
        ax.text(b.get_x() + b.get_width() * 0.5, v + 0.45, note, ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0, 22.5)
    ax.set_ylabel("平行夹爪驱动位置误差 |q_actual - q_applied| (mm)", fontsize=8.8)
    ax.set_title("A. 21C1 C06 平行夹爪（0–43 mm, 0.04 m/s）两种闭合方式对照", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper center", fontsize=8.0)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: 取消后 1 步 / 5 步：指令冻结 vs 实际反馈收敛 (alpha=1.0 vs alpha=0.2)
    ax2 = axes[1]
    lc = rep_c1["cancel_cmd_freeze_vs_feedback_convergence"]
    labels = ["alpha=1.0\n指令变化(5步)", "alpha=1.0\n反馈变化(5步)", "alpha=0.2\n指令变化(5步)", "alpha=0.2\n反馈收敛(5步)"]
    vals_mrad = [
        lc["alpha_1.0"]["cmd_frozen_dq_5ticks_rad"] * 1000.0,
        lc["alpha_1.0"]["measured_feedback_dq_5ticks_rad"] * 1000.0,
        lc["alpha_0.2"]["cmd_frozen_dq_5ticks_rad"] * 1000.0,
        lc["alpha_0.2"]["measured_feedback_dq_5ticks_rad"] * 1000.0,
    ]
    cols = ["#2E86C1", "#27AE60", "#2E86C1", "#E67E22"]
    xb = np.arange(len(labels))
    bars = ax2.bar(xb, vals_mrad, width=0.52, color=cols)
    for b, v in zip(bars, vals_mrad):
        ax2.text(b.get_x() + b.get_width() * 0.5, v + 0.45, f"{v:.3f} mrad", ha="center", va="bottom", fontsize=8.4)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max(vals_mrad) * 1.32 + 2.0)
    ax2.set_ylabel("cancel_commands() 后 5 步最大关节角变化 (mrad)", fontsize=8.8)
    ax2.set_title("B. 21C1 公开取消：指令严格冻结 (0) vs 滞后反馈继续收敛", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    p1 = viz_dir / "exp21c1_parallel_closure_and_cancel_lag.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved["c1_closure_and_cancel_lag"] = str(p1.relative_to(out_dir))

    # === 图 2：21C2 全量 120 Hz 时长拆解 & 步间盒角位移 + 21C3 O->F1 vs F1->O 分部位对照 ===
    fig2, axes2 = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=170)

    # Panel A: 0035 & 0037 命令生成时间 vs 合成离线执行时间（明确标注非物理实测）
    ax_a = axes2[0]
    ckeys = ["single_view_F1::edgegrasp_std_0035", "dual_view_O_F1::edgegrasp_std_0037"]
    t_cmd = [rep_c2["candidates"][k]["timing_breakdown"]["arm_target_state_120hz_cmd_gen_s"] for k in ckeys]
    t_a1 = [rep_c2["candidates"][k]["timing_breakdown"]["synthetic_offline_exec_alpha1_s"] for k in ckeys]
    t_a02 = [rep_c2["candidates"][k]["timing_breakdown"]["synthetic_offline_exec_alpha02_est_s"] for k in ckeys]
    xa = np.arange(2)
    w = 0.24
    r1 = ax_a.bar(xa - w, t_cmd, width=w, color="#2E86C1", label="ArmTargetState 120 Hz 命令生成")
    r2 = ax_a.bar(xa, t_a1, width=w, color="#16A085", label="含预开/方式B闭合/2s保持 (合成 alpha=1.0)")
    r3 = ax_a.bar(xa + w, t_a02, width=w, color="#F39C12", label="含滞后反馈估算 (合成 alpha=0.2)")
    for bars_g in (r1, r2, r3):
        for b in bars_g:
            v = b.get_height()
            ax_a.text(b.get_x() + b.get_width() * 0.5, v + 0.5, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.9)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(["单视 0035 (38段/2343步)\n微抬叠=126/127 · 零下发", "双视 0037 (34段/2082步)\n微抬叠=120/121 · 零下发"], fontsize=8.8)
    ax_a.set_ylim(0, 36.0)
    ax_a.set_ylabel("时间 (s) — 严禁当作物理实测时长", fontsize=8.8)
    ax_a.set_title("A. 21C2 全量 120 Hz 简化路径时长拆解（零跳过转折点）", fontsize=9.8, fontweight="bold")
    ax_a.legend(loc="upper right", fontsize=7.6)
    ax_a.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: 21C3 O->F1 vs F1->O 对 0037 简化路径分部位不一致/直接重叠步数对照
    ax_b = axes2[1]
    of_d = rep_c3["candidate_0037_simplified_120hz_impact"]["O_to_F1_official_bound"]
    fo_d = rep_c3["candidate_0037_simplified_120hz_impact"]["F1_to_O_diagnostic_only"]
    items = [
        ("联合盒\n直接重叠步", of_d["union_box_3seg_total"]["direct_overlap_steps"], fo_d["union_box_3seg_total"]["direct_overlap_steps"]),
        ("联合盒\n步间扫掠步", of_d["union_box_3seg_total"]["swept_extra_overlap_steps"], fo_d["union_box_3seg_total"]["swept_extra_overlap_steps"]),
        ("联合盒\n局部不一致步", of_d["union_box_3seg_total"]["inconsistent_steps"], fo_d["union_box_3seg_total"]["inconsistent_steps"]),
        ("夹指球\n不一致计数/10", of_d["parts_total"]["fingers"]["locally_inconsistent"] / 10.0, fo_d["parts_total"]["fingers"]["locally_inconsistent"] / 10.0),
        ("腕部球\n不一致计数/10", of_d["parts_total"]["wrist"]["locally_inconsistent"] / 10.0, fo_d["parts_total"]["wrist"]["locally_inconsistent"] / 10.0),
    ]
    xb2 = np.arange(len(items))
    v_of = [it[1] for it in items]
    v_fo = [it[2] for it in items]
    g1 = ax_b.bar(xb2 - 0.18, v_of, width=0.34, color="#2980B9", label="O→F1（正式已绑定顺序）")
    g2 = ax_b.bar(xb2 + 0.18, v_fo, width=0.34, color="#8E44AD", label="F1→O（仅隔离诊断对照）")
    for b, v in zip(g1, v_of):
        ax_b.text(b.get_x() + b.get_width() * 0.5, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)
    for b, v in zip(g2, v_fo):
        ax_b.text(b.get_x() + b.get_width() * 0.5, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax_b.set_xticks(xb2)
    ax_b.set_xticklabels([it[0] for it in items], fontsize=8.0)
    ax_b.set_ylim(0, max(v_of + v_fo + [100]) * 1.24)
    ax_b.set_ylabel("计数（球模型不一致按 /10 缩放）", fontsize=8.6)
    ax_b.set_title("B. 21C3 顺序差异对 0037 全量 120 Hz 裁决影响（总裁决均不变）", fontsize=9.6, fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=7.8)
    ax_b.grid(axis="y", alpha=0.25, ls=":")

    fig2.tight_layout()
    p2 = viz_dir / "exp21c2_c3_full_120hz_and_order_impact.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)
    saved["c2_c3_120hz_and_order_impact"] = str(p2.relative_to(out_dir))
    return saved


def write_manifests(out_dir: Path) -> None:
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    in_paths = [
        "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/manifest.sha256",
        "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain/manifest.sha256",
        "generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map/manifest.sha256",
        "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map/b3_gpu_maps/orig_O_to_F1.npz",
        "generated/experiments/exp21_offline_exec_prep/20261224_200000_exp21b_exec_and_map/b3_gpu_maps/orig_F1_to_O.npz",
        "generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/continuous_c02_steps.jsonl",
        "mobile_manipulator/sim/commands.py",
        "mobile_manipulator/control/arm_target.py",
        "mobile_manipulator/control/gripper_target.py",
        "mobile_manipulator/control/contact_safety.py",
        "mobile_manipulator/config/values/gripper.yaml",
        "mobile_manipulator/config/gripper_parallel_control_cfg.py",
        "launch/experiments/exp21_offline_exec_prep/exp21c1_public_parallel_executor.py",
        "launch/experiments/exp21_offline_exec_prep/exp21c2_full_simplified_verify.py",
        "launch/experiments/exp21_offline_exec_prep/exp21c3_order_impact_check.py",
        "launch/experiments/exp21_offline_exec_prep/run_exp21c_pipeline.py",
    ]
    input_manifest = {
        "schema": "exp21c_input_manifest_v1",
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
        "schema": "exp21c_output_manifest_v1",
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
    ap = argparse.ArgumentParser(description="exp21C 纯 CPU 基础设施收尾主入口")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    if (out_dir / "manifest.sha256").is_file():
        raise FileExistsError(f"Refusing to overwrite finalized archive: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx_20a = mod_20a.load_and_verify_exp20a_context()
    synth_plan, synth_att = build_verified_synth_plan_for_21c1(ctx_20a)

    # 1) 21C1
    rep_c1 = mod_21c1.run_21c1_full_suite(synth_plan=synth_plan, synth_attestation=synth_att)
    (out_dir / "21c1_public_parallel_exec_report.json").write_text(json.dumps(rep_c1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21C1] cases={rep_c1['n_cases_passed']}/{rep_c1['n_cases']} all_passed={rep_c1['all_cases_passed']}", flush=True)

    # 2) 21C2
    rep_c2 = mod_21c2.run_21c2_full_suite(ctx_20a=ctx_20a)
    (out_dir / "21c2_full_simplified_verify_report.json").write_text(json.dumps(rep_c2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21C2] all_checks_passed={rep_c2['all_checks_passed']}", flush=True)

    # 3) 21C3
    rep_c3 = mod_21c3.run_21c3_order_impact_analysis(ctx_20a=ctx_20a)
    (out_dir / "21c3_order_impact_report.json").write_text(json.dumps(rep_c3, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21C3] order_verdict_changed={rep_c3['candidate_0037_simplified_120hz_impact']['overall_safety_verdict_changed']}", flush=True)

    # 4) 可视化、单幕预案与总报告
    viz_rel = render_exp21c_visualizations(rep_c1=rep_c1, rep_c2=rep_c2, rep_c3=rep_c3, out_dir=out_dir)
    proposal = build_next_single_episode_proposal()

    master = {
        "schema": "exp21c_complete_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "c1_summary": {
            "n_cases": rep_c1["n_cases"],
            "n_cases_passed": rep_c1["n_cases_passed"],
            "all_cases_passed": rep_c1["all_cases_passed"],
            "gripper_math_equivalent": rep_c1["gripper_target_math_equivalence"]["math_equivalent"],
            "methodA_ticks_to_succeed": rep_c1["closure_mode_comparison"]["method_A_retarget_to_actual_g"]["ticks_until_succeeded"],
            "methodB_timed_out": rep_c1["closure_mode_comparison"]["method_B_keep_zero_target_no_timeout_with_task_monitor"]["timed_out_occurred"],
        },
        "c2_summary": {
            "all_checks_passed": rep_c2["all_checks_passed"],
            "0035_verdict": rep_c2["candidates"]["single_view_F1::edgegrasp_std_0035"]["verdict"]["final_status"],
            "0035_ml_overlap": rep_c2["candidates"]["single_view_F1::edgegrasp_std_0035"]["orig_vs_simplified_veto_comparison"]["simp_120hz_micro_lift_direct_overlap"],
            "0035_cmd_gen_s": rep_c2["candidates"]["single_view_F1::edgegrasp_std_0035"]["timing_breakdown"]["arm_target_state_120hz_cmd_gen_s"],
            "0037_verdict": rep_c2["candidates"]["dual_view_O_F1::edgegrasp_std_0037"]["verdict"]["final_status"],
            "0037_ml_overlap": rep_c2["candidates"]["dual_view_O_F1::edgegrasp_std_0037"]["orig_vs_simplified_veto_comparison"]["simp_120hz_micro_lift_direct_overlap"],
            "0037_cmd_gen_s": rep_c2["candidates"]["dual_view_O_F1::edgegrasp_std_0037"]["timing_breakdown"]["arm_target_state_120hz_cmd_gen_s"],
            "unified_entry_zero_dispatch_all_4": all(u["zero_dispatch_verified"] for u in rep_c2["unified_entry_zero_dispatch_checks"]),
        },
        "c3_summary": {
            "four_occupancy_flips": len(rep_c3["four_occupancy_flip_voxels"]),
            "overall_safety_verdict_changed": rep_c3["candidate_0037_simplified_120hz_impact"]["overall_safety_verdict_changed"],
        },
        "next_single_episode_proposal": proposal,
        "visualizations": viz_rel,
    }
    (out_dir / "21c_complete_report.json").write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    write_manifests(out_dir)
    print(f"[21C-FINAL] All done & frozen manifest written to {out_dir / 'manifest.sha256'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
