#!/usr/bin/env python3
"""exp21A 离线执行前准备主入口（纯 CPU，零 Isaac，零 GPU，零真实控制指令下发）。

流程与硬约束：
1. 先校验 exp20D 归档已冻结（manifest.sha256 全通过），再加载经 20D 核验的真实 0035/0037 计划；
2. 真实 0035/0037 编译为 exp21A 执行计划格式，必须在许可门禁处被拒绝并记录 0 次命令下发，
   同时输出稠密全段 vs 旧摘要的离线诊断差异；
3. 构造独立合成夹具（显式标为 synthetic_fixture_offline_only，永不可提交物理执行），
   验证全部 8 阶段顺序、命令实际到位（target_generated 绝不视作 succeeded）、先压缩再重核的绕障反例、
   单航点/开度/地图/模式篡改防线以及失目标、超时、取消、漂移、接触保护、回执淘汰、覆盖、未到位等全部故障中止与中止后零追加动作；
4. 输出下一轮单幕在线仿真（exp21B）仍缺条件、旧 F1 禁复放边界、在线感知证据 vs 受控仿真假设及腕部/后臂盲区补证手段与局限；
5. 生成可视化图、完整报告 JSON、输入/源码哈希与 manifest.sha256。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp20a_inputs_and_errata as mod_20a
import exp21a_exec_plan as plan_mod
import exp21a_mock_runtime as rt_mod
from mobile_manipulator.contracts.gripper_geometry import (
    OFFLINE_USD_COLLIDERS_PATH,
    gripper_gap_to_command,
)
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    get_cached_sphere_model,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


FROZEN_EXP20_DIR = ROOT / "generated/experiments/exp20_full_grasp_chain/20261224_174500_exp20_full_chain"


def build_clean_synthetic_free_grid() -> UniformESDFGrid:
    """仅用于合成离线夹具的已知自由栅格（严禁用于真实 C06 候选！）。"""
    shape = (24, 24, 24)
    return UniformESDFGrid(
        name="exp21a_synthetic_clean_free_grid",
        esdf_m=np.full(shape, 0.5, dtype=np.float32),
        observed_mask=np.ones(shape, dtype=bool),
        voxel_size_m=0.12,
        center_pose_wxyz=(0.55, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0),
        frame_id="world",
        backend_name="synthetic_offline_fixture",
    )


def build_synthetic_shelf_fixture_segments(q_base: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """构造位于舒适限位内、满足 8 阶段顺序的合成夹具稠密轨迹（含门形绕障弧线用于压缩反例）。"""
    q0 = np.asarray(q_base, dtype=np.float64).reshape(6).copy()
    q_start = q0.copy(); q_start[0] = -0.45
    q_up1 = q_start.copy(); q_up1[2] -= 0.80
    q_up2 = q_up1.copy(); q_up2[0] = 0.45
    q_mid = q0.copy(); q_mid[0] = 0.45
    q_pre = q0.copy(); q_pre[0] = 0.70

    seg_pre = np.vstack([
        np.linspace(q_start, q_up1, 4),
        np.linspace(q_up1, q_up2, 5)[1:],
        np.linspace(q_up2, q_mid, 4)[1:],
        np.linspace(q_mid, q_pre, 11)[1:],
    ])  # 21 pts; mid index 10 == q_mid
    q_grasp = q_pre.copy(); q_grasp[1] += 0.05
    q_ml = q_grasp.copy(); q_ml[2] -= 0.06
    q_ext = q_ml.copy(); q_ext[0] -= 0.25
    q_pl = q_ext.copy(); q_pl[2] -= 0.08

    dense_segs = {
        "free_to_pregrasp": seg_pre,
        "approach_linear": np.linspace(q_pre, q_grasp, 5),
        "micro_lift": np.linspace(q_grasp, q_ml, 4),
        "shelf_extract": np.linspace(q_ml, q_ext, 6),
        "post_lift": np.linspace(q_ext, q_pl, 4),
    }
    open_pre_mm = np.linspace(88.0, 62.0, 14)
    open_close_mm = np.linspace(62.0, 38.0, 13)
    return dense_segs, q_start, open_pre_mm, open_close_mm


def build_exp21b_online_prerequisites_analysis() -> dict[str, Any]:
    """给出进入下一轮单幕受控在线仿真（exp21B）仍缺条件、旧 F1 禁复放边界与盲区补证手段对比。"""
    return {
        "old_f1_replay_prohibition": (
            "严禁直接将 exp18 第四轮冻结的 F1 文件或 exp20 离线计划作为新幕物理下发依据。"
            "新幕必须从当前幕实时同步采图（robot_state + camera_frame 严格同幕同代同帧号）出发，"
            "在线重新运行分割、本体过滤、建图、抓姿生成、完整规划与 20D/21A 同口径核验，并绑定当幕 canonical_payload_sha256。"
        ),
        "same_episode_online_evidence_vs_controlled_sim_assumptions": {
            "same_episode_online_evidence_required": [
                "当幕新鲜同步 RGB-D 观测与机器人状态（q_actual、base_pose_w、actual_gripper_opening、reset_generation、command_epoch）",
                "基于当幕预测掩膜与本体过滤构建的局部三维 ESDF（B2）与目标点云",
                "当幕实时规划得到的完整 5 运动段（free_to_pregrasp / approach_linear / micro_lift / shelf_extract / post_lift）及预开/闭合曲线",
                "对最终实际待下发航点表独立执行的 20D 绑定+未裁剪 OBB（含联合外接盒）+ 固定底盘 6 形状 + B2 核验记录与摘要绑定",
            ],
            "controlled_simulation_assumptions_must_be_explicitly_declared": [
                "已知静态货架几何（exp04_rack35_mixed 37 静障盒，前沿 x=0.90 m、净高 0.35 m）先验可用",
                "固定单站位作业且全程开启电子驻车速度闭环（漂移限值 20 mm / 3°）",
                "单目标（无额外隐藏动态障碍）作为首批受控物理闭环验证范围，严禁将其推广为“场景已清空”通用假设",
                "物理执行期全程保持共享 ContactSafety 保护开启，禁止关闭重力、绑定刚体约束或修改公共执行器物理语义",
            ],
        },
        "wrist_and_rear_arm_blindspot_mitigation_options": [
            {
                "option": "1. 增加腕部相机多视角主动补观（如高低斜视 + 侧视组合）",
                "coverage": "可显著提升夹指通道、目标周边、微抬及水平抽出通道的已知自由覆盖（如 exp18/exp20 双视已将预抓夹指自由率由 47.1% 提至 84.7%）",
                "limitations": "受腕部相机视场与安装位姿几何限制，仍无法覆盖机械臂后段（link1–link4）、相机自身后侧/近距盲区及机器人底盘周界。",
            },
            {
                "option": "2. 增配机载底盘广角深度/3D LiDAR 外部传感（与实车 MID360 对齐）",
                "coverage": "可补齐底盘 360° 与机械臂后段工作空间（当前 B2 局部盒外 100% OOB 区域）的动态障碍观测证据",
                "limitations": "引入跨传感器外参标定误差、时间同步开销、稀疏点云分辨率限制及机械臂自身遮挡，需独立外参核验与本体过滤。",
            },
            {
                "option": "3. 已知静态结构精确 OBB + 扫掠走廊保守声明（分层证据策略）",
                "coverage": "对已知静态货架（37 盒）与固定底盘（6 形状）可给出精确几何净空证明，无需依赖单帧视场覆盖",
                "limitations": "仅对先验已知静态结构有效，绝不能替代对图外未知/动态障碍的感知探测；使用该分层放行时必须在实验协议中显式标注“仅限于已知静障受控环境”，绝不宣称全向感知无盲区。",
            },
        ],
        "missing_prerequisites_before_exp21b_single_episode_sim": [
            "1. 公共侧薄执行适配器：在获明确授权后，提供消费 exp21A 已核验完整航点表的受控仿真执行入口（或升级 execute_grasp_6dof），消除 95% 航点丢失与 target_generated 误判 succeeded 问题，并封死 retract_mode 静默回退 vertical。",
            "2. 公共安全核验统一：将 exp19D 固定底盘 6 形状分离检查与 exp20D 绑定/持物/开度严格核验合入公共核验模块。",
            "3. 受控仿真准入策略决议：由 Codex 与课题组明确首批单幕仿真对腕部/后臂 B2 未知区的处理口径（增加补观视角、接入机载外部传感，或在严格声明已知静障受控假设下开展物理接触/滑移/2 s 保持验证）。",
            "4. 物理接触与失抓策略：明确闭合阶段从名义夹宽到真实阻挡/2 mm 空载极限之间的力/开度终止判据与失抓安全退回规则。",
        ],
    }


def render_exp21a_matrix_figure(*, out_dir: Path, scenario_results: list[dict[str, Any]]) -> str:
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

    n = len(scenario_results)
    fig, ax = plt.subplots(figsize=(13.5, max(5.8, 0.42 * n + 1.8)), dpi=170)
    y = np.arange(n)[::-1]
    labels = [r["scenario_id"] for r in scenario_results]
    cmds = [int(r["dispatched_commands_count"]) for r in scenario_results]
    colors = []
    notes = []
    for r in scenario_results:
        if r["expected_outcome"] == "COMPLETE_ALL_8_STAGES":
            colors.append("#27AE60" if r["passed"] else "#C0392B")
            notes.append(f"通过: 8/8 阶段 | 下发={r['dispatched_commands_count']} | 物理资格=False(合成夹具)")
        elif r["expected_outcome"] == "BLOCK_AT_GATE_ZERO_DISPATCH":
            colors.append("#2980B9" if r["passed"] else "#C0392B")
            notes.append(f"门禁拦截(零下发): {str(r['abort_reason'])[:56]}")
        else:
            colors.append("#D35400" if r["passed"] else "#C0392B")
            notes.append(f"运行中止@{r['aborted_at_stage']}: {str(r['abort_reason'])[:44]} | 止后追加={r['post_abort_commands_count']}")

    ax.barh(y, [max(c, 0.4) for c in cmds], color=colors, alpha=0.86, height=0.68)
    max_x = max(cmds + [10]) * 2.15
    for yi, c, nt in zip(y, cmds, notes):
        ax.text(max(c, 0.4) + 0.6, yi, nt, va="center", ha="left", fontsize=7.6, color="#1C2833")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(0, max_x)
    ax.set_xlabel("模拟运行时下发命令计数（门禁拦截场景严格为 0；绿=合法夹具全过 蓝=门禁零下发 橙=故障中止零追加）", fontsize=8.8)
    ax.set_title(
        f"exp21A 离线执行准备验收矩阵：{sum(1 for r in scenario_results if r['passed'])}/{n} 全通过（纯 CPU 内存反馈，零真实下发）",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25, ls=":")
    fig.tight_layout()
    out_png = viz_dir / "exp21a_offline_exec_gate_and_fault_matrix.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png.relative_to(out_dir))


def run_exp21a_offline_prep(*, out_dir: Path, exp20d_dir: Path) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    # 硬前提：先核验 exp20D 归档已冻结通过，再读取 0035/0037 做拒绝与离线诊断！
    exp20d_manifest_chk = mod_20a.verify_sha256_manifest(exp20d_dir / "manifest.sha256")
    if not exp20d_manifest_chk["ok"]:
        raise RuntimeError(f"exp20D archive must be frozen and valid before running exp21A on real plans: {exp20d_manifest_chk}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plans").mkdir(parents=True, exist_ok=True)
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)

    ctx_20a = mod_20a.load_and_verify_exp20a_context()
    rep_20b = json.loads((FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    rep_20d = json.loads((exp20d_dir / "20d_recheck_report.json").read_text(encoding="utf-8"))
    sph_model = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)

    executor = rt_mod.OfflineVerifiedPlanExecutor()
    scenarios: list[dict[str, Any]] = []
    compiled_real_plans: dict[str, Any] = {}

    # === 1. 真实冻结 0035 与 0037（在 20D 核验之后编译，必须停在许可门禁处，记录零下发！） ===
    for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
        gctx = ctx_20a["groups_ctx"][gkey]
        grasp = next(g for c_id, g, _ in gctx["grasps"] if c_id == cid)
        prec = next(c for c in rep_20b["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
        ev20d = next(c for c in rep_20d["groups"][gkey]["candidates"] if c["candidate_id"] == cid)
        t_sha = ctx_20a["groups_summary"][gkey]["predicted_target_proxy_sha256"]

        p_real = plan_mod.compile_real_20d_plan_to_exp21a(
            plan_npz_path=FROZEN_EXP20_DIR / prec["plan_npz_rel"],
            plan_record=prec,
            eval_20d=ev20d,
            grasp=grasp,
            target_proxy_sha256=t_sha,
            f1_q_actual=ctx_20a["f1_q_actual"],
            f1_base_pose=ctx_20a["f1_base_pose"],
            f1_opening_m=ctx_20a["f1_opening_m"],
        )
        (out_dir / f"plans/{p_real['plan_id']}.json").write_text(json.dumps(p_real, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        compiled_real_plans[p_real["plan_id"]] = p_real

        rt = rt_mod.MockFeedbackRuntime(
            initial_arm_q=ctx_20a["f1_q_actual"],
            initial_base_pose_w=ctx_20a["f1_base_pose"],
            initial_opening_norm=gripper_gap_to_command(ctx_20a["f1_opening_m"]),
        )
        tr = executor.execute_plan_offline(
            p_real,
            rt,
            expected_map_version_hash=prec["map_version_hash"],
            expected_target_proxy_sha256=t_sha,
        )
        (out_dir / f"traces/{p_real['plan_id']}_trace.json").write_text(json.dumps(tr, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        scenarios.append({
            "scenario_id": f"S01_real_{gkey[:2]}_{cid[-4:]}_blocked_at_permission_gate",
            "expected_outcome": "BLOCK_AT_GATE_ZERO_DISPATCH",
            "passed": bool(
                (not tr["dispatched"])
                and tr["dispatched_commands_count"] == 0
                and tr["aborted_at_stage"] == "PRE_DISPATCH_GATE"
                and tr["eligible_for_physical_submission"] is False
            ),
            "dispatched": tr["dispatched"],
            "dispatched_commands_count": tr["dispatched_commands_count"],
            "post_abort_commands_count": tr["post_abort_commands_count"],
            "aborted_at_stage": tr["aborted_at_stage"],
            "abort_reason": tr["abort_reason"],
            "completed_all_stages": tr["completed_all_stages"],
        })

    # === 2. 合法合成夹具（完整 8 阶段 + 门形避障障碍环境） ===
    bp_syn = ctx_20a["f1_base_pose"]
    dense_segs, q_start_syn, open_pre_syn, open_close_syn = build_synthetic_shelf_fixture_segments(ctx_20a["f1_q_actual"])
    free_grid = build_clean_synthetic_free_grid()
    val_empty = UsdCollisionValidator.from_observed_scene([], [])
    q_chord_mid = 0.5 * (dense_segs["free_to_pregrasp"][0] + dense_segs["free_to_pregrasp"][10])
    T6_chord = val_empty.link6_world_pose(bp_syn, q_chord_mid)
    p_obs = T6_chord[:3, 3] + T6_chord[:3, 2] * 0.142
    synth_pillar = {
        "path": "/World/Scene/SynthAvoidancePillar/geometry/mesh",
        "body": None,
        "bounds_frame": "world",
        "local_min": (p_obs - 0.015).tolist(),
        "local_max": (p_obs + 0.015).tolist(),
        "enabled": True,
    }
    val_pillar = UsdCollisionValidator.from_observed_scene([synth_pillar], [])

    # 2a) 稠密全段编译并核验 -> 绕过障碍 -> 在内存模拟反馈下走完 8/8 阶段
    p_syn_dense = plan_mod.compile_synthetic_fixture_plan(
        plan_id="synth_dense_avoidance_valid",
        base_pose_w=bp_syn,
        q_start_rad=q_start_syn,
        dense_segs=dense_segs,
        open_pre_mm=open_pre_syn,
        open_close_mm=open_close_syn,
        validator=val_pillar,
        esdf_grid=free_grid,
        sph_model=sph_model,
        compile_mode="full_dense_segments",
    )
    (out_dir / "plans/synth_dense_avoidance_valid.json").write_text(json.dumps(p_syn_dense, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rt_ok = rt_mod.MockFeedbackRuntime(initial_arm_q=q_start_syn, initial_base_pose_w=bp_syn, initial_opening_norm=1.0)
    tr_ok = executor.execute_plan_offline(p_syn_dense, rt_ok, expected_map_version_hash=p_syn_dense["map_version_hash"])
    (out_dir / "traces/synth_dense_valid_trace.json").write_text(json.dumps(tr_ok, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    scenarios.append({
        "scenario_id": "S02_synth_dense_valid_all_8_stages",
        "expected_outcome": "COMPLETE_ALL_8_STAGES",
        "passed": bool(
            tr_ok["completed_all_stages"]
            and len(tr_ok["stage_trace"]) == 8
            and [s["stage_id"] for s in tr_ok["stage_trace"]] == list(plan_mod.EXPECTED_STAGE_ORDER)
            and tr_ok["post_abort_commands_count"] == 0
            and tr_ok["eligible_for_physical_submission"] is False
        ),
        "dispatched": tr_ok["dispatched"],
        "dispatched_commands_count": tr_ok["dispatched_commands_count"],
        "post_abort_commands_count": tr_ok["post_abort_commands_count"],
        "aborted_at_stage": tr_ok["aborted_at_stage"],
        "abort_reason": tr_ok["abort_reason"],
        "completed_all_stages": tr_ok["completed_all_stages"],
    })

    # 2b) 先压缩再重核的绕障反例 -> 压缩丢弃中间点穿透障碍 -> 门禁零下发拦截！
    p_syn_cmp = plan_mod.compile_synthetic_fixture_plan(
        plan_id="synth_compressed_avoidance_counterexample",
        base_pose_w=bp_syn,
        q_start_rad=q_start_syn,
        dense_segs=dense_segs,
        open_pre_mm=open_pre_syn,
        open_close_mm=open_close_syn,
        validator=val_pillar,
        esdf_grid=free_grid,
        sph_model=sph_model,
        compile_mode="compressed_then_reverified",
    )
    rt_cmp = rt_mod.MockFeedbackRuntime(initial_arm_q=q_start_syn, initial_base_pose_w=bp_syn, initial_opening_norm=1.0)
    tr_cmp = executor.execute_plan_offline(p_syn_cmp, rt_cmp, expected_map_version_hash=p_syn_cmp["map_version_hash"])
    scenarios.append({
        "scenario_id": "S03_compressed_avoidance_reverify_blocks_dispatch",
        "expected_outcome": "BLOCK_AT_GATE_ZERO_DISPATCH",
        "passed": bool(
            (not p_syn_cmp["verification_gate"]["final_geom_ok"])
            and (not tr_cmp["dispatched"])
            and tr_cmp["dispatched_commands_count"] == 0
        ),
        "dispatched": tr_cmp["dispatched"],
        "dispatched_commands_count": tr_cmp["dispatched_commands_count"],
        "post_abort_commands_count": tr_cmp["post_abort_commands_count"],
        "aborted_at_stage": tr_cmp["aborted_at_stage"],
        "abort_reason": tr_cmp["abort_reason"],
        "completed_all_stages": tr_cmp["completed_all_stages"],
    })

    # === 3. 篡改防线测试（改一个航点 / 替换开度 / 替换地图 / 未知货架模式，全部必须零下发！） ===
    tamper_defs = [
        ("S04_tamper_single_waypoint_0002rad", lambda d: d["stages"][1]["waypoints_rad"][5].__setitem__(0, d["stages"][1]["waypoints_rad"][5][0] + 0.002)),
        ("S05_tamper_opening_value", lambda d: d["stages"][0]["opening_mm_curve"].__setitem__(-1, 50.0)),
        ("S06_tamper_map_version_hash", lambda d: d.__setitem__("map_version_hash", "deadbeef00000000")),
        ("S07_invalid_retract_mode_no_vertical_fallback", lambda d: d.__setitem__("retract_mode", "shelf_horizontal")),
    ]
    for sid, mut_fn in tamper_defs:
        p_t = deepcopy(p_syn_dense)
        mut_fn(p_t)
        if sid == "S07_invalid_retract_mode_no_vertical_fallback":
            # 即使重算摘要，非法 retract_mode 也必须被拒绝且绝不回退 vertical
            p_t["canonical_payload_sha256"] = plan_mod.compute_canonical_plan_sha256(p_t)
        rt_t = rt_mod.MockFeedbackRuntime(initial_arm_q=q_start_syn, initial_base_pose_w=bp_syn, initial_opening_norm=1.0)
        tr_t = executor.execute_plan_offline(p_t, rt_t, expected_map_version_hash=p_syn_dense["map_version_hash"])
        scenarios.append({
            "scenario_id": sid,
            "expected_outcome": "BLOCK_AT_GATE_ZERO_DISPATCH",
            "passed": bool((not tr_t["dispatched"]) and tr_t["dispatched_commands_count"] == 0),
            "dispatched": tr_t["dispatched"],
            "dispatched_commands_count": tr_t["dispatched_commands_count"],
            "post_abort_commands_count": tr_t["post_abort_commands_count"],
            "aborted_at_stage": tr_t["aborted_at_stage"],
            "abort_reason": tr_t["abort_reason"],
            "completed_all_stages": tr_t["completed_all_stages"],
        })

    # === 4. 运行期故障与异常中止测试（每项均校验中止原因且 post_abort_commands_count == 0） ===
    fault_defs = [
        ("S08_fault_target_generated_not_reached", {"type": "target_generated_not_reached", "stage": "1_free_to_pregrasp"}, "target_generated_not_actually_reached"),
        ("S09_fault_timeout", {"type": "timeout", "stage": "2_approach_linear"}, "timed_out"),
        ("S10_fault_cancel", {"type": "cancel", "stage": "1_free_to_pregrasp"}, "cancelled"),
        ("S11_fault_base_drift_28mm", {"type": "base_drift", "stage": "5_shelf_extract", "drift_x_m": 0.028}, "base_drift_exceeded"),
        ("S12_fault_contact_safety_stop", {"type": "contact_safety_stop", "stage": "4_micro_lift"}, "contact_safety_stop"),
        ("S13_fault_receipt_evicted", {"type": "receipt_evicted", "stage": "2_approach_linear"}, "receipt_evicted"),
        ("S14_fault_superseded", {"type": "superseded", "stage": "5_shelf_extract"}, "superseded"),
        ("S15_fault_target_lost_empty_close", {"type": "target_lost_empty_close", "stage": "3_closing"}, "target_lost_gripper_closed_empty"),
        ("S16_fault_target_lost_hold_slip", {"type": "target_lost_hold_slip", "stage": "7_hold_2s"}, "target_lost_slipped_during_2s_hold"),
    ]
    for sid, fspec, expected_substr in fault_defs:
        rt_f = rt_mod.MockFeedbackRuntime(
            initial_arm_q=q_start_syn,
            initial_base_pose_w=bp_syn,
            initial_opening_norm=1.0,
            fault_spec=fspec,
        )
        tr_f = executor.execute_plan_offline(p_syn_dense, rt_f, expected_map_version_hash=p_syn_dense["map_version_hash"])
        (out_dir / f"traces/{sid}_trace.json").write_text(json.dumps(tr_f, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        scenarios.append({
            "scenario_id": sid,
            "expected_outcome": "ABORT_CLEANLY_ZERO_POST_ACTIONS",
            "passed": bool(
                tr_f["dispatched"]
                and (not tr_f["completed_all_stages"])
                and expected_substr in str(tr_f["abort_reason"])
                and tr_f["post_abort_commands_count"] == 0
                and tr_f["eligible_for_physical_submission"] is False
            ),
            "dispatched": tr_f["dispatched"],
            "dispatched_commands_count": tr_f["dispatched_commands_count"],
            "post_abort_commands_count": tr_f["post_abort_commands_count"],
            "aborted_at_stage": tr_f["aborted_at_stage"],
            "abort_reason": tr_f["abort_reason"],
            "completed_all_stages": tr_f["completed_all_stages"],
        })

    if not all(s["passed"] for s in scenarios):
        failed = [s["scenario_id"] for s in scenarios if not s["passed"]]
        raise RuntimeError(f"exp21A offline prep scenarios failed: {failed}")

    viz_rel = render_exp21a_matrix_figure(out_dir=out_dir, scenario_results=scenarios)

    rep_21a = {
        "schema": "exp21a_offline_exec_prep_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "offline_mock_replay_only": True,
        "verifies_real_physics_tracking": False,
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "exp20d_frozen_manifest_check": exp20d_manifest_chk,
        "summary": {
            "total_scenarios": len(scenarios),
            "passed": sum(1 for s in scenarios if s["passed"]),
            "all_passed": all(s["passed"] for s in scenarios),
            "real_plans_blocked_zero_dispatch": sum(1 for s in scenarios if s["scenario_id"].startswith("S01_real_") and s["dispatched_commands_count"] == 0),
        },
        "scenarios": scenarios,
        "exp21b_online_prerequisites_and_blindspot_analysis": build_exp21b_online_prerequisites_analysis(),
        "visualization_rel": viz_rel,
    }
    (out_dir / "21a_offline_exec_prep_report.json").write_text(json.dumps(rep_21a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 写入输入/源码哈希与 manifest.sha256
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    src_files = [
        KINEMATICS_URDF,
        OFFLINE_USD_COLLIDERS_PATH,
        ROOT / "mobile_manipulator/control/contact_safety.py",
        ROOT / "mobile_manipulator/sim/commands.py",
        ROOT / "mobile_manipulator/tasks/grasp_executor_6dof.py",
        EXP20_LAUNCH / "exp20c_verify_and_exec_compare.py",
        EXP21_LAUNCH / "exp21a_exec_plan.py",
        EXP21_LAUNCH / "exp21a_mock_runtime.py",
        EXP21_LAUNCH / "run_exp21a_offline_prep.py",
    ]
    input_manifest = {
        "schema": "exp21a_input_and_source_manifest_v1",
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
            "real_commands_sent": 0,
            "public_source_modified": False,
        },
        "input_files": [
            {"path": str((exp20d_dir / "20d_recheck_report.json").relative_to(ROOT)), "sha256": mod_20a.sha256_file(exp20d_dir / "20d_recheck_report.json")},
            {"path": str((exp20d_dir / "manifest.sha256").relative_to(ROOT)), "sha256": mod_20a.sha256_file(exp20d_dir / "manifest.sha256")},
        ],
        "source_files": [
            {"path": str(p.relative_to(ROOT)), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in src_files
        ],
    }
    (out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name not in ("manifest.sha256", "output_manifest.json"))
    entries = [{"path": p.relative_to(out_dir).as_posix(), "sha256": mod_20a.sha256_file(p), "size_bytes": int(p.stat().st_size)} for p in files]
    om = {
        "schema": "exp21a_output_manifest_v1",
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
    return rep_21a


def main() -> int:
    ap = argparse.ArgumentParser(description="exp21A 纯 CPU 离线执行准备主入口")
    ap.add_argument("--exp20d-dir", type=str, required=True, help="已冻结的 exp20D 归档目录")
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()
    exp20d_dir = Path(args.exp20d_dir)
    if not exp20d_dir.is_absolute():
        exp20d_dir = (ROOT / exp20d_dir).resolve()
    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (ROOT / out_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "generated/experiments/exp21_offline_exec_prep" / f"{ts}_exp21a_offline_prep"
    rep = run_exp21a_offline_prep(out_dir=out_dir, exp20d_dir=exp20d_dir)
    print(f"[exp21A] out_dir={out_dir} summary={rep['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
