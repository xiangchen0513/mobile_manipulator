"""M2A.5 Stage 1（纯 CPU 离线货架可达性与抽出轨迹全扫描，无需启动 Isaac Sim）。

使用真实 USD 机器人碰撞包围盒（parallel_gripper_usd_colliders.json）、Comfort RM4D (4cm/5°)、
精确受限 DLS IK 与完整“微抬 4 cm -> 水平抽出货架 -> 货架外抬升 >=10 cm”轨迹校验（含闭合夹爪与被抓物体自身扫掠碰撞）：
  - 货架底板高度：50 cm（前沿 x = 0.90 m）
  - 货架净空扫描：25, 30, 35, 40, 45 cm
  - 目标深度扫描：距前沿 6, 12, 18, 24, 30, 36 cm（x = 0.96 .. 1.26 m）
  - 抓取倾角扫描：0°, 30°, 45°, 60°, 75°, 90°
  - 水平接近方位：0°, ±15°, ±30°, ±45°
  - 物体类别：box / can / bottle
  - 对照模式：固定底盘 (0.50, 0.00) vs RM4D 引导移动底盘 (x ∈ [0.20, 0.62], y ∈ [-0.45, 0.45])
  - 额外诊断：在候选货架（30 / 35 cm）下测试前置挡板遮挡场景（固定正前 vs 侧移绕障）
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D, TableEnvelope50
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS, MultiObjectTableSceneCfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    GraspPose6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)

TABLE_H = 0.50
SHELF_FRONT_X = 0.90
OBJ_SPECS = {s.name: s for s in EXP03A_DEFAULT_OBJECTS}


def build_shelf_grasp_pose(
    obj_name: str,
    target_xy: tuple[float, float],
    pitch_deg: float,
    azimuth_deg: float,
    *,
    micro_lift_m: float = 0.04,
    post_extract_lift_m: float = 0.12,
    extract_step_m: float = 0.04,
) -> GraspPose6D:
    """根据物体尺寸、倾角（0°=竖直顶抓, 90°=水平侧抓）与水平方位角构造货架抽出 6-DoF 抓取位姿。"""
    obj = OBJ_SPECS[obj_name]
    tx, ty = float(target_xy[0]), float(target_xy[1])
    top_z = TABLE_H + obj.size[2]

    pr = math.radians(pitch_deg)
    az = math.radians(azimuth_deg)
    sp, cp = math.sin(pr), math.cos(pr)
    ca, sa = math.cos(az), math.sin(az)

    # 接近方向：pitch=0° -> (0,0,-1)；pitch=90° -> (cos(az), sin(az), 0)
    app = (sp * ca, sp * sa, -cp)
    closing = (-sa, ca, 0.0)

    # 纸盒窄边沿 Y (5.6 cm)，圆柱任意水平直径均相等；若大方位角偏转，对纸盒需近似沿投影宽度校验
    if obj.shape == 'cuboid':
        # 纸盒朝向世界轴对齐，双指沿 closing=(-sin(az), cos(az)) 夹持时的投影宽
        pinch_width = abs(sa) * obj.size[0] + abs(ca) * obj.size[1]
    else:
        pinch_width = obj.size[0]

    # 按倾角连续插值抓取高度：顶抓靠上避免戳桌，侧抓靠中上留足腕部与桌板净空
    gz_top = max(TABLE_H + 0.045, top_z - 0.036)
    gz_mid = max(TABLE_H + 0.056, TABLE_H + 0.56 * obj.size[2])
    alpha = min(1.0, max(0.0, pitch_deg / 90.0))
    gz = (1.0 - alpha) * gz_top + alpha * gz_mid

    # 抽出目标 X：保证物体后缘完全离开 0.90m 货架前沿至少 3.5 cm
    obj_half_x = 0.5 * obj.size[0]
    extract_clear_x = SHELF_FRONT_X - obj_half_x - 0.035

    return GraspPose6D(
        grasp_center_w=(tx, ty, gz),
        approach_dir_w=app,
        closing_axis_w=closing,
        grasp_width_m=float(pinch_width),
        label=f'{obj_name}_p{int(pitch_deg)}_a{int(azimuth_deg)}',
        pregrasp_backoff_m=0.075,
        lift_height_m=post_extract_lift_m,
        retract_mode='shelf_extract',
        micro_lift_m=micro_lift_m,
        shelf_front_edge_x=SHELF_FRONT_X,
        extract_clear_x_m=extract_clear_x,
        extract_step_m=extract_step_m,
        post_extract_lift_m=post_extract_lift_m,
    )


def classify_failure(reason: str) -> str:
    if not reason or reason == 'ok':
        return 'ok'
    if 'grasp_width' in reason or 'fingertip_z' in reason:
        return 'L1_geom'
    if 'ik_no_comfort' in reason:
        return 'L2_ik'
    if 'self_collision' in reason:
        return 'L34_self_collision'
    if 'ShelfTop' in reason:
        return 'L4_held_obj_vs_ShelfTop' if '/HeldObject/' in reason else 'L34_robot_vs_ShelfTop'
    if 'Table/Top' in reason or 'Table/Leg' in reason:
        return 'L4_held_obj_vs_Table' if '/HeldObject/' in reason else 'L34_robot_vs_Table'
    if 'Obs_barrier' in reason:
        return 'L4_held_obj_vs_Barrier' if '/HeldObject/' in reason else 'L34_robot_vs_Barrier'
    return 'other'


def evaluate_grasp_at_base(
    planner: GraspPlanner6D,
    validator: UsdCollisionValidator,
    q_home: np.ndarray,
    grasp: GraspPose6D,
    base_pose: tuple[float, float, float],
    scene_poses: dict[str, np.ndarray],
    obj_name: str,
) -> tuple[bool, str, float, float]:
    """返回 (valid, reason, min_joint_margin_deg, min_external_clearance_mm)。"""
    ok_l1, r_l1 = planner.check_geometry_applicable(grasp)
    if not ok_l1:
        return False, r_l1, 0.0, -999.0
    spec = OBJ_SPECS[obj_name]
    prim_name = spec.prim_path.rsplit('/', 1)[-1]
    plan = planner.plan(
        q_home, grasp, base_pose,
        validator=validator,
        scene_body_poses=scene_poses,
        target_prim_prefix=spec.prim_path,
        target_object_spec=spec,
        target_world_pose=scene_poses[prim_name],
        early_exit=True,
    )
    if plan.q_grasp is None:
        return False, plan.reason, 0.0, -999.0
    min_clr = 10.0
    if plan.pregrasp_validation is not None:
        min_clr = min(min_clr, plan.pregrasp_validation.min_external_clearance_m)
    if plan.approach_validation is not None:
        min_clr = min(min_clr, plan.approach_validation.min_external_clearance_m)
    return bool(plan.valid), plan.reason, float(plan.min_joint_margin_deg), float(min_clr * 1000.0)


def find_mobile_solution(
    planner: GraspPlanner6D,
    validator: UsdCollisionValidator,
    rm4d: ComfortRM4D,
    table_env: TableEnvelope50,
    q_home: np.ndarray,
    grasp: GraspPose6D,
    scene_poses: dict[str, np.ndarray],
    obj_name: str,
    XX: np.ndarray,
    YY: np.ndarray,
    *,
    max_candidates: int = 8,
    fixed_result: tuple[bool, str, float, float] | None = None,
) -> tuple[bool, str, tuple[float, float] | None, float, float]:
    """用 RM4D 排序 + 空间去重挑 Top-K 移动底盘站位，并经完整 IK + 真实 USD + 被抓物扫掠校验。"""
    ok_l1, r_l1 = planner.check_geometry_applicable(grasp)
    if not ok_l1:
        return False, r_l1, None, 0.0, -999.0

    sc = rm4d.query_base_scores(
        np.asarray(grasp.grasp_center_w),
        np.asarray(grasp.approach_dir_w),
        XX, YY,
        base_yaw=0.0,
        mode='comfort',
        table_env=table_env,
    )
    order = np.argsort(-sc.ravel())
    picked: list[tuple[float, float]] = []
    best_fail_reason = 'L2_rm4d_zero'

    # 若固定底盘 (0.50, 0.00) 本身已通过，作为候选基线记入，但仍检查 RM4D 高分移动站位是否能进一步提升裕度
    best_valid = None
    if fixed_result is not None and fixed_result[0]:
        best_valid = ((0.50, 0.00), fixed_result[2], fixed_result[3])

    for idx in order:
        if sc.ravel()[idx] <= 0.15:
            break
        bx, by = float(XX.ravel()[idx]), float(YY.ravel()[idx])
        if any((bx - px) ** 2 + (by - py) ** 2 < 0.06 ** 2 for px, py in picked):
            continue
        picked.append((bx, by))
        ok, reason, margin, clr_mm = evaluate_grasp_at_base(
            planner, validator, q_home, grasp, (bx, by, 0.0), scene_poses, obj_name,
        )
        if ok:
            # 移动扫描以找到可行解并兼顾裕度为主，找到高质量解（margin >= 25° 且净空 >= 10 mm）即可早停加速
            if best_valid is None or (margin + 0.5 * min(clr_mm, 40.0) > best_valid[1] + 0.5 * min(best_valid[2], 40.0)):
                best_valid = ((bx, by), margin, clr_mm)
            if margin >= 25.0 and clr_mm >= 10.0:
                break
        elif best_fail_reason == 'L2_rm4d_zero' or 'ShelfTop' in reason or 'Table' in reason:
            best_fail_reason = reason
        if len(picked) >= max_candidates:
            break

    if best_valid is not None:
        return True, 'ok', best_valid[0], best_valid[1], best_valid[2]
    return False, best_fail_reason, None, 0.0, -999.0


def save_plots(summary: dict, out_dir: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    clearances = summary['config']['clearances_cm']
    depths = summary['config']['depths_cm']
    objects = summary['config']['objects']
    pitches = summary['config']['pitches_deg']
    cells = summary['cells']

    # 图 1：3 种物体在 (货架净空 × 目标深度) 下的 固定底盘 vs 移动底盘 可行抓取候选数量热图
    fig, axes = plt.subplots(2, len(objects), figsize=(5.2 * len(objects), 7.8), constrained_layout=True)
    for col, obj in enumerate(objects):
        mat_fix = np.zeros((len(clearances), len(depths)), dtype=float)
        mat_mob = np.zeros((len(clearances), len(depths)), dtype=float)
        for i, clr in enumerate(clearances):
            for j, dep in enumerate(depths):
                c = cells[f'c{clr}_d{dep}_{obj}']
                mat_fix[i, j] = c['fixed_valid_count']
                mat_mob[i, j] = c['mobile_valid_count']
        vmax = max(1.0, float(np.max(mat_mob)))
        for row, (mat, title_tag) in enumerate([(mat_fix, 'Fixed Base x=0.50m'), (mat_mob, 'RM4D Mobile Base')]):
            ax = axes[row, col]
            im = ax.imshow(mat, cmap='YlGn', vmin=0, vmax=vmax, aspect='auto', origin='lower')
            for i in range(len(clearances)):
                for j in range(len(depths)):
                    v = int(mat[i, j])
                    ax.text(j, i, str(v), ha='center', va='center',
                            fontsize=9, fontweight='bold',
                            color='white' if v > 0.65 * vmax else '#0f172a')
            ax.set_xticks(range(len(depths)))
            ax.set_xticklabels([f'{d}' for d in depths], fontsize=8.5)
            ax.set_yticks(range(len(clearances)))
            ax.set_yticklabels([f'{c}' for c in clearances], fontsize=8.5)
            ax.set_xlabel('Depth from Shelf Front (cm)', fontsize=9)
            if col == 0:
                ax.set_ylabel('Shelf Clearance (cm)', fontsize=9)
            ax.set_title(f'{obj.capitalize()} | {title_tag}', fontsize=10.5, fontweight='bold')
            fig.colorbar(im, ax=ax, shrink=0.85, label='# Valid (of 42)')
    fig.suptitle('M2A.5 Offline Shelf Reachability & Full Extract Scan (USD + Held-Object Swept Collision)', fontsize=13, fontweight='bold')
    fig.savefig(out_dir / 'fig1_shelf_reachability_heatmaps.png', dpi=170)
    plt.close(fig)

    # 图 2：各货架净空下按抓取倾角 (0°..90°) 的可行率 + 最大可达深度对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    pitch_pass = np.zeros((len(clearances), len(pitches)), dtype=float)
    total_per_cp = len(depths) * len(objects) * len(summary['config']['azimuths_deg'])
    for i, clr in enumerate(clearances):
        for k, pdeg in enumerate(pitches):
            cnt = 0
            for dep in depths:
                for obj in objects:
                    cnt += cells[f'c{clr}_d{dep}_{obj}']['mobile_by_pitch'].get(str(pdeg), 0)
            pitch_pass[i, k] = 100.0 * cnt / max(1, total_per_cp)

    colors = ['#dc2626', '#ea580c', '#d97706', '#16a34a', '#0284c7', '#4f46e5']
    x = np.arange(len(clearances))
    w = 0.13
    for k, pdeg in enumerate(pitches):
        ax1.bar(x + (k - 2.5) * w, pitch_pass[:, k], w, label=f'{pdeg}°', color=colors[k % len(colors)])
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{c} cm' for c in clearances], fontsize=9.5)
    ax1.set_ylabel('Mobile Full-Extract Feasible Rate (%)', fontsize=10)
    ax1.set_xlabel('Shelf Clearance (above 50 cm floor)', fontsize=10)
    ax1.set_title('A. Feasible Grasp Pitch Shift vs Shelf Height', fontsize=11, fontweight='bold')
    ax1.legend(title='Pitch (0°=Top, 90°=Side)', ncol=3, fontsize=8.5)
    ax1.grid(axis='y', alpha=0.25)

    # Panel B: 固定底盘 vs 移动底盘 最大可达货架深度（按物体平均 & 水瓶）
    for obj, mk, ls in [('box', 'o', '-'), ('can', 's', '--'), ('bottle', '^', '-')]:
        d_fix = []
        d_mob = []
        for clr in clearances:
            df = max([d for d in depths if cells[f'c{clr}_d{d}_{obj}']['fixed_valid_count'] > 0] or [0])
            dm = max([d for d in depths if cells[f'c{clr}_d{d}_{obj}']['mobile_valid_count'] > 0] or [0])
            d_fix.append(df)
            d_mob.append(dm)
        ax2.plot(clearances, d_mob, marker=mk, lw=2.2, ls=ls, label=f'{obj} (Mobile)')
        ax2.plot(clearances, d_fix, marker=mk, lw=1.4, ls=':', alpha=0.7, label=f'{obj} (Fixed 0.50)')
    ax2.set_xlabel('Shelf Clearance (cm)', fontsize=10)
    ax2.set_ylabel('Max Reachable Shelf Depth (cm)', fontsize=10)
    ax2.set_ylim(-1, max(depths) + 4)
    ax2.set_title('B. Max Reachable & Extractable Depth: Fixed vs Mobile', fontsize=11, fontweight='bold')
    ax2.legend(ncol=2, fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle('M2A.5: Shelf Constraint Analysis — Pitch Feasibility & Base Mobility Gain', fontsize=13, fontweight='bold')
    fig.savefig(out_dir / 'fig2_pitch_and_depth_analysis.png', dpi=170)
    plt.close(fig)


def run_occluded_shelf_diagnostic(
    planner: GraspPlanner6D,
    rm4d: ComfortRM4D,
    table_env: TableEnvelope50,
    q_home: np.ndarray,
    XX: np.ndarray,
    YY: np.ndarray,
) -> list[dict]:
    """在 30 / 35 cm 货架内放置前侧遮挡物，检验固定正前 vs 移动底盘侧移+多角度候选的真实绕障能力。"""
    results = []
    for clr_cm in (30, 35):
        cfg = MultiObjectTableSceneCfg(shelf_clearance_m=clr_cm / 100.0)
        val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg))
        for obj_name, target_xy, barrier_xy in [
            ('bottle', (1.06, 0.00), (0.95, +0.06)),
            ('can',    (1.08, 0.00), (0.95, +0.05)),
            ('box',    (1.08, 0.00), (0.95, -0.05)),
        ]:
            sp = {s.prim_path.rsplit('/', 1)[-1]: pose_matrix(s.park_pos, [1, 0, 0, 0]) for s in cfg.objects}
            sp[OBJ_SPECS[obj_name].prim_path.rsplit('/', 1)[-1]] = pose_matrix(
                [target_xy[0], target_xy[1], TABLE_H + OBJ_SPECS[obj_name].half_height], [1, 0, 0, 0],
            )
            sp['Obs_barrier'] = pose_matrix(
                [barrier_xy[0], barrier_xy[1], TABLE_H + OBJ_SPECS['barrier'].half_height], [1, 0, 0, 0],
            )
            fixed_hits = []
            mobile_hits = []
            for pdeg in (45, 60, 75, 90):
                for az in (0, -15, 15, -30, 30, -45, 45):
                    g = build_shelf_grasp_pose(obj_name, target_xy, pdeg, az)
                    f_ok, f_r, f_m, f_c = evaluate_grasp_at_base(planner, val, q_home, g, (0.50, 0.0, 0.0), sp, obj_name)
                    if f_ok:
                        fixed_hits.append(dict(pitch=pdeg, az=az, margin_deg=round(f_m, 1), clr_mm=round(f_c, 1)))
                    m_ok, m_r, m_bp, m_m, m_c = find_mobile_solution(
                        planner, val, rm4d, table_env, q_home, g, sp, obj_name, XX, YY,
                        max_candidates=6, fixed_result=(f_ok, f_r, f_m, f_c),
                    )
                    if m_ok and m_bp is not None:
                        mobile_hits.append(dict(
                            pitch=pdeg, az=az, base_xy=[round(m_bp[0], 2), round(m_bp[1], 2)],
                            margin_deg=round(m_m, 1), clr_mm=round(m_c, 1),
                        ))
            mobile_hits.sort(key=lambda r: (r['clr_mm'] + 0.8 * r['margin_deg']), reverse=True)
            results.append(dict(
                shelf_clearance_cm=clr_cm,
                object=obj_name,
                target_xy=list(target_xy),
                barrier_xy=list(barrier_xy),
                fixed_valid_count=len(fixed_hits),
                mobile_valid_count=len(mobile_hits),
                best_fixed=fixed_hits[0] if fixed_hits else None,
                best_mobile=mobile_hits[0] if mobile_hits else None,
            ))
    return results


# 多进程 worker 全局缓存（避免重复加载 8 MB RM4D 与 URDF）
_WORKER_CTX: dict = {}


def _init_worker(rm4d_path_str: str):
    rm4d = ComfortRM4D.load(Path(rm4d_path_str))
    table_env = TableEnvelope50()
    planner = GraspPlanner6D(table_height_m=TABLE_H)
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)
    xs = np.arange(0.20, 0.625 + 1e-9, 0.03)
    ys = np.arange(-0.45, 0.45 + 1e-9, 0.03)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    validators = {}
    for clr_cm in (25, 30, 35, 40, 45):
        cfg = MultiObjectTableSceneCfg(shelf_clearance_m=clr_cm / 100.0)
        validators[clr_cm] = (cfg, UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg)))
    _WORKER_CTX.update(rm4d=rm4d, table_env=table_env, planner=planner, q_home=q_home, XX=XX, YY=YY, validators=validators)


def _scan_one_cell(job: tuple) -> tuple[str, dict, dict]:
    clr_cm, dep_cm, obj_name, pitches_deg, azimuths_deg, max_mobile_candidates = job
    rm4d = _WORKER_CTX['rm4d']
    table_env = _WORKER_CTX['table_env']
    planner = _WORKER_CTX['planner']
    q_home = _WORKER_CTX['q_home']
    XX, YY = _WORKER_CTX['XX'], _WORKER_CTX['YY']
    cfg, val = _WORKER_CTX['validators'][clr_cm]

    tx = SHELF_FRONT_X + dep_cm / 100.0
    spec = OBJ_SPECS[obj_name]
    sp = {s.prim_path.rsplit('/', 1)[-1]: pose_matrix(s.park_pos, [1, 0, 0, 0]) for s in cfg.objects}
    sp[spec.prim_path.rsplit('/', 1)[-1]] = pose_matrix([tx, 0.0, TABLE_H + spec.half_height], [1, 0, 0, 0])

    fixed_by_pitch = Counter()
    mobile_by_pitch = Counter()
    cell_fails = Counter()
    best_fixed = None
    best_mobile = None
    mobile_retreat_hits = 0
    mobile_advance_hits = 0
    mobile_sidestep_hits = 0

    for pdeg in pitches_deg:
        for az in azimuths_deg:
            g = build_shelf_grasp_pose(obj_name, (tx, 0.0), pdeg, az)
            f_ok, f_r, f_m, f_c = evaluate_grasp_at_base(planner, val, q_home, g, (0.50, 0.0, 0.0), sp, obj_name)
            if f_ok:
                fixed_by_pitch[str(pdeg)] += 1
                cand_f = dict(pitch=pdeg, az=az, margin_deg=round(f_m, 1), clr_mm=round(f_c, 1))
                if best_fixed is None or (f_m + 0.4 * min(f_c, 40.0) > best_fixed['margin_deg'] + 0.4 * min(best_fixed['clr_mm'], 40.0)):
                    best_fixed = cand_f

            m_ok, m_r, m_bp, m_m, m_c = find_mobile_solution(
                planner, val, rm4d, table_env, q_home, g, sp, obj_name, XX, YY,
                max_candidates=max_mobile_candidates,
                fixed_result=(f_ok, f_r, f_m, f_c),
            )
            if m_ok and m_bp is not None:
                mobile_by_pitch[str(pdeg)] += 1
                if not f_ok:
                    if m_bp[0] < 0.45:
                        mobile_retreat_hits += 1
                    elif m_bp[0] > 0.55:
                        mobile_advance_hits += 1
                    if abs(m_bp[1]) > 0.12:
                        mobile_sidestep_hits += 1
                cand_m = dict(
                    pitch=pdeg, az=az,
                    base_xy=[round(m_bp[0], 2), round(m_bp[1], 2)],
                    margin_deg=round(m_m, 1), clr_mm=round(m_c, 1),
                )
                if best_mobile is None or (m_m + 0.4 * min(m_c, 40.0) > best_mobile['margin_deg'] + 0.4 * min(best_mobile['clr_mm'], 40.0)):
                    best_mobile = cand_m
            else:
                cat = classify_failure(m_r)
                cell_fails[cat] += 1

    key = f'c{clr_cm}_d{dep_cm}_{obj_name}'
    cell_data = dict(
        shelf_clearance_cm=clr_cm,
        depth_cm=dep_cm,
        target_x_m=round(tx, 3),
        object=obj_name,
        total_candidates=len(pitches_deg) * len(azimuths_deg),
        fixed_valid_count=sum(fixed_by_pitch.values()),
        mobile_valid_count=sum(mobile_by_pitch.values()),
        fixed_by_pitch=dict(fixed_by_pitch),
        mobile_by_pitch=dict(mobile_by_pitch),
        best_fixed=best_fixed,
        best_mobile=best_mobile,
        mobile_only_retreat=mobile_retreat_hits,
        mobile_only_advance=mobile_advance_hits,
        mobile_only_sidestep=mobile_sidestep_hits,
        failure_breakdown=dict(cell_fails),
    )
    return key, cell_data, dict(cell_fails)


def main():
    parser = argparse.ArgumentParser(description='M2A.5 Stage 1: Pure-CPU offline shelf reachability & extract scan.')
    parser.add_argument('--rm4d', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--max-mobile-candidates', type=int, default=6)
    parser.add_argument('--workers', type=int, default=min(10, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    t0 = time.perf_counter()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03a5_shelf_reachability' / f'{ts}_offline_scan')
    out_dir.mkdir(parents=True, exist_ok=True)

    clearances_cm = [25, 30, 35, 40, 45]
    depths_cm = [6, 12, 18, 24, 30, 36]
    objects = ['box', 'can', 'bottle']
    pitches_deg = [0, 30, 45, 60, 75, 90]
    azimuths_deg = [0, -15, 15, -30, 30, -45, 45]

    jobs = [
        (clr_cm, dep_cm, obj_name, pitches_deg, azimuths_deg, args.max_mobile_candidates)
        for clr_cm in clearances_cm
        for dep_cm in depths_cm
        for obj_name in objects
    ]
    print(f'[M2A.5] Parallel CPU scan ({args.workers} workers): {len(jobs)} cells × {len(pitches_deg)*len(azimuths_deg)} grasp dirs '
          f'(real USD + closed fingers + held-object swept collision)...', flush=True)

    cells = {}
    failure_hist = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(args.rm4d),)) as ex:
        for done_i, (key, cell_data, cfails) in enumerate(ex.map(_scan_one_cell, jobs), 1):
            cells[key] = cell_data
            failure_hist.update(cfails)
            if done_i % (len(depths_cm) * len(objects)) == 0:
                clr_cm = cell_data['shelf_clearance_cm']
                row_str = []
                for obj in objects:
                    df = max([d for d in depths_cm if cells[f'c{clr_cm}_d{d}_{obj}']['fixed_valid_count'] > 0] or [0])
                    dm = max([d for d in depths_cm if cells[f'c{clr_cm}_d{d}_{obj}']['mobile_valid_count'] > 0] or [0])
                    sf = sum(cells[f'c{clr_cm}_d{d}_{obj}']['fixed_valid_count'] for d in depths_cm)
                    sm = sum(cells[f'c{clr_cm}_d{d}_{obj}']['mobile_valid_count'] for d in depths_cm)
                    row_str.append(f'{obj}:depth={df}->{dm}cm,cands={sf}->{sm}')
                print(f'  clearance={clr_cm:2d}cm ({time.perf_counter()-t0:4.1f}s) | ' + ' | '.join(row_str), flush=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    table_env = TableEnvelope50()
    planner = GraspPlanner6D(table_height_m=TABLE_H)
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)
    xs = np.arange(0.20, 0.625 + 1e-9, 0.03)
    ys = np.arange(-0.45, 0.45 + 1e-9, 0.03)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')

    print('[M2A.5] Running occluded shelf bypass diagnostic (30/35cm)...', flush=True)
    occ_diag = run_occluded_shelf_diagnostic(planner, rm4d, table_env, q_home, XX, YY)
    for r in occ_diag:
        print(f"  occ clr={r['shelf_clearance_cm']}cm {r['object']:6s} t={r['target_xy']} bar={r['barrier_xy']} "
              f"| fixed={r['fixed_valid_count']:2d} | mobile={r['mobile_valid_count']:2d} | best_mob={r['best_mobile']}", flush=True)

    # 汇总每个净空下各倾角（0..90）总可行次数与移动增益类别
    by_clearance = {}
    for clr_cm in clearances_cm:
        p_fix = Counter()
        p_mob = Counter()
        cells_fixed_ok = 0
        cells_mobile_ok = 0
        cells_mobile_only = 0
        for dep_cm in depths_cm:
            for obj in objects:
                c = cells[f'c{clr_cm}_d{dep_cm}_{obj}']
                p_fix.update(c['fixed_by_pitch'])
                p_mob.update(c['mobile_by_pitch'])
                if c['fixed_valid_count'] > 0:
                    cells_fixed_ok += 1
                if c['mobile_valid_count'] > 0:
                    cells_mobile_ok += 1
                if c['mobile_valid_count'] > 0 and c['fixed_valid_count'] == 0:
                    cells_mobile_only += 1
        by_clearance[str(clr_cm)] = dict(
            cells_total=len(depths_cm) * len(objects),
            cells_fixed_solvable=cells_fixed_ok,
            cells_mobile_solvable=cells_mobile_ok,
            cells_mobile_only=cells_mobile_only,
            fixed_valid_by_pitch=dict(p_fix),
            mobile_valid_by_pitch=dict(p_mob),
        )

    summary = dict(
        timestamp=ts,
        wall_time_s=round(time.perf_counter() - t0, 2),
        config=dict(
            table_height_m=TABLE_H,
            shelf_front_edge_x_m=SHELF_FRONT_X,
            clearances_cm=clearances_cm,
            depths_cm=depths_cm,
            objects=objects,
            pitches_deg=pitches_deg,
            azimuths_deg=azimuths_deg,
            micro_lift_m=0.04,
            post_extract_lift_m=0.12,
            extract_step_m=0.04,
            max_mobile_candidates=args.max_mobile_candidates,
        ),
        by_clearance=by_clearance,
        failure_histogram=dict(failure_hist),
        occluded_shelf_diagnostic=occ_diag,
        cells=cells,
    )
    (out_dir / 'shelf_scan_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    save_plots(summary, out_dir)
    print(f'\n[M2A.5 OFFLINE SCAN DONE] wall={summary["wall_time_s"]:.1f}s | out={out_dir}', flush=True)
    print('[FAILURE HIST]', dict(failure_hist), flush=True)


if __name__ == '__main__':
    main()
