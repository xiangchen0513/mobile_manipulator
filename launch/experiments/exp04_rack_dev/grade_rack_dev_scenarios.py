"""Exp04 三层货架（exp04_rack35）20 任务客观难度分级、俯视图与腕部首帧验收脚本。

支持两种模式：
1. `--offline-only`（纯 CPU，无需 Isaac Sim）：校验物体防重叠/层板边界/初始视点净空/底盘路径安全，
   计算固定站位与非初始移动站位参考可行性（含失败阶段与轨迹示例），并绘制 20 任务俯视图拼图；
2. 默认完整模式（在 env_isaaclab 中启动单 Isaac Sim 实例）：除上述全部离线几何与运动学分级外，
   在 exp04_rack35 真实场景下静置 35 步测漂移，并在同一首视点分别采集“仅目标（保留货架）”与
   “完整杂物”两帧真实腕部 RGB-D，严格计算原始目标像素、100 px 检出分界、真实可见比例、视野裁切、
   有效目标深度点数、夹持/抽出走廊未知比例，对 17/18 配对做三项专项核验，并输出腕部首帧拼图与 CSV/JSON。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.mobile_base_nav import BaseMotionConfig, validate_base_pose_and_path
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import offline_gt_verify_candidate
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.observed_grasp_candidates import (
    EvaluatedCandidate,
    SingleViewGeometryEstimate,
    _make_grasp_from_angles,
)
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    _fast_box_separation,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.mobile_active_actions import (
    _NOMINAL_H,
    _NOMINAL_K,
    _NOMINAL_W,
    execute_viewpoint_capture,
    get_link6_to_optical_transform,
    resolve_safe_viewpoints,
)
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.rack_dev_scenarios import (
    RackDevTaskMeta,
    build_exp04_rack_dev_v01_scenarios,
)
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec

# 12 个移动参考站位（覆盖前后进退、两侧横移与偏航转向；分级时严格将初始站位与非初始站位分开统计）
MOBILE_EVAL_GRID: tuple[tuple[float, float, float], ...] = (
    (0.24,  0.00, 0.0),
    (0.32,  0.00, 0.0),
    (0.38,  0.00, 0.0),
    (0.44,  0.00, 0.0),
    (0.32,  0.22, 0.0),
    (0.32, -0.22, 0.0),
    (0.38,  0.26, 0.0),
    (0.38, -0.22, 0.0),
    (0.40,  0.32, 0.0),
    (0.40, -0.32, 0.0),
    (0.40,  0.16, math.radians(-15.0)),
    (0.40, -0.16, math.radians(15.0)),
)


def _yaw_quat_wxyz(yaw_deg: float) -> np.ndarray:
    h = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _build_gt_scene_poses(cfg, active: dict[str, tuple[float, float, float]]) -> dict[str, np.ndarray]:
    poses = {}
    for o in cfg.objects:
        pn = o.prim_path.rsplit('/', 1)[-1]
        if o.name in active:
            ox, oy, oyaw = active[o.name]
            oz = cfg.shelf_floor_height + o.half_height + cfg.spawn_clearance_m
            poses[pn] = pose_matrix(np.array([ox, oy, oz]), _yaw_quat_wxyz(oyaw))
        else:
            poses[pn] = pose_matrix(np.asarray(o.park_pos), np.array([1.0, 0.0, 0.0, 0.0]))
    return poses


def check_layout_geometry(cfg, spec: ShelfScenarioSpec) -> dict:
    """核查全部激活物体是否存在相互穿透、伸出货架前沿或碰撞侧壁/背板/顶板。"""
    boxes = {}
    issues: list[str] = []
    for nm, (ox, oy, oyaw) in spec.active_objects.items():
        sp = cfg.spec(nm)
        oz = cfg.shelf_floor_height + sp.half_height + cfg.spawn_clearance_m
        T = pose_matrix(np.array([ox, oy, oz]), _yaw_quat_wxyz(oyaw))
        half = np.array([0.5 * sp.size[0], 0.5 * sp.size[1], 0.5 * sp.size[2]], dtype=np.float64)
        boxes[nm] = (T[:3, 3], T[:3, :3], half)
        ext = np.abs(T[:3, :3]) @ half
        x_lo, x_hi = ox - ext[0], ox + ext[0]
        y_lo, y_hi = oy - ext[1], oy + ext[1]
        z_hi = oz + ext[2]
        if x_lo < cfg.shelf_front_edge_x + 0.004:
            issues.append(f'{nm}_protrudes_front(x_lo={x_lo:.3f})')
        if x_hi > cfg.shelf_back_x - 0.004:
            issues.append(f'{nm}_hits_back(x_hi={x_hi:.3f})')
        if abs(y_lo) > 0.5 * cfg.shelf_inner_width - 0.004 or abs(y_hi) > 0.5 * cfg.shelf_inner_width - 0.004:
            issues.append(f'{nm}_hits_sidewall(y=[{y_lo:.3f},{y_hi:.3f}])')
        if z_hi > cfg.ceiling_bottom_z - 0.010:
            issues.append(f'{nm}_hits_ceiling(z_hi={z_hi:.3f})')
    names = list(boxes.keys())
    min_sep_m = 10.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sep = _fast_box_separation(boxes[names[i]], boxes[names[j]])
            min_sep_m = min(min_sep_m, sep)
            if sep < 0.004:
                issues.append(f'overlap({names[i]},{names[j]}={sep*1000:.1f}mm)')
    return dict(
        layout_ok=len(issues) == 0,
        layout_issues=issues,
        min_object_separation_mm=round(min_sep_m * 1000.0, 1) if min_sep_m < 9.0 else None,
    )


def scan_reference_grasps_at_base(
    cfg,
    gt_val: UsdCollisionValidator,
    planner: GraspPlanner6D,
    rm4d: ComfortRM4D,
    q_home: np.ndarray,
    spec: ShelfScenarioSpec,
    base_pose: tuple[float, float, float],
    *,
    max_check: int = 40,
) -> dict:
    """扫描指定站位的参考可行抓法，详记可行数、可行轨迹示例与分阶段失败原因（单独区分持物抽出失败）。"""
    poses = _build_gt_scene_poses(cfg, spec.active_objects)
    t_spec = cfg.spec(spec.target_object)
    tx, ty, tyaw = spec.active_objects[spec.target_object]
    t_pos = np.array([tx, ty, cfg.shelf_floor_height + t_spec.half_height + cfg.spawn_clearance_m], dtype=np.float64)
    t_quat = _yaw_quat_wxyz(tyaw)
    gt_est = SingleViewGeometryEstimate(
        valid=True,
        failure_reason='offline_gt_reference',
        est_shape=t_spec.shape,
        est_center_w=(float(t_pos[0]), float(t_pos[1]), float(t_pos[2])),
        est_size_xyz=tuple(float(v) for v in t_spec.size),
        est_yaw_rad=math.radians(float(tyaw)),
        center_uncertainty_m=0.0,
        width_uncertainty_m=0.0,
    )
    h = float(t_spec.size[2])
    top_z = cfg.shelf_floor_height + h
    z_upper = float(np.clip(top_z - 0.028, cfg.shelf_floor_height + 0.048, top_z - 0.014))
    z_mid = float(np.clip(cfg.shelf_floor_height + 0.58 * h, cfg.shelf_floor_height + 0.048, top_z - 0.016))
    z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
    pitches = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
    azimuths = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
    bx = np.array([[float(base_pose[0])]], dtype=np.float64)
    by = np.array([[float(base_pose[1])]], dtype=np.float64)
    byaw = float(base_pose[2])

    scored = []
    for p_deg in pitches:
        for a_deg in ((0.0,) if p_deg == 0.0 else azimuths):
            for gz in z_levels:
                built = _make_grasp_from_angles(
                    gt_est, p_deg, a_deg, gz,
                    retract_mode='shelf_extract',
                    shelf_front_edge_x=cfg.shelf_front_edge_x,
                    table_height_m=cfg.shelf_floor_height,
                )
                if built is None:
                    continue
                grasp, roll_deg, _ = built
                l1_ok, _ = planner.check_geometry_applicable(grasp)
                if not l1_ok:
                    continue
                rm_s = float(rm4d.query_base_scores(
                    np.asarray(grasp.grasp_center_w),
                    np.asarray(grasp.approach_dir_w),
                    bx, by, base_yaw=byaw, mode='comfort',
                )[0, 0])
                if rm_s <= 0.02:
                    continue
                scored.append((rm_s, grasp, p_deg, a_deg, roll_deg))
    scored.sort(key=lambda x: -x[0])

    feasible_examples: list[dict] = []
    stage_counts: dict[str, int] = {}
    extract_fail_examples: list[str] = []
    for rm_s, grasp, p_deg, a_deg, roll_deg in scored[:max_check]:
        cand = EvaluatedCandidate(
            candidate_id='gt_ref', grasp=grasp, pitch_deg=p_deg, azimuth_deg=a_deg,
            roll_deg=roll_deg, features={}, l1_ok=True, l1_reason='ok',
        )
        ok, rsn = offline_gt_verify_candidate(
            cand, gt_validator=gt_val, planner=planner, q_home=q_home,
            base_pose=base_pose, gt_scene_poses=poses,
            gt_target_spec=t_spec, gt_target_pos=t_pos, gt_target_quat=t_quat,
        )
        if ok:
            feasible_examples.append(dict(
                pitch_deg=float(p_deg),
                azimuth_deg=float(a_deg),
                grasp_z_m=round(float(grasp.grasp_center_w[2]), 3),
                rm4d=round(float(rm_s), 3),
            ))
        else:
            key = rsn.split('(')[0]
            stage_counts[key] = stage_counts.get(key, 0) + 1
            if 'shelf_extract' in key and len(extract_fail_examples) < 3:
                extract_fail_examples.append(f'p{p_deg:.0f}/a{a_deg:+.0f}:{rsn}')

    return dict(
        n_checked=len(scored[:max_check]),
        n_feasible=len(feasible_examples),
        feasible_examples=feasible_examples[:4],
        failure_stage_counts=stage_counts,
        held_extract_fail_count=sum(v for k, v in stage_counts.items() if 'shelf_extract' in k),
        held_extract_fail_examples=extract_fail_examples,
    )


def grade_kinematics_for_spec(
    cfg,
    gt_val: UsdCollisionValidator,
    planner: GraspPlanner6D,
    rm4d: ComfortRM4D,
    q_home: np.ndarray,
    spec: ShelfScenarioSpec,
    *,
    max_check: int = 40,
) -> dict:
    """全面核查初始站位与非初始移动站位的参考可行性、底盘路径合法性、初始视点安全及主要受限原因。"""
    static_shapes = build_static_fixture_shapes(cfg)
    online_empty_val = UsdCollisionValidator.from_observed_scene(static_shapes, ())
    pp = IdealSimBasePoseProvider(static_base_pose_world=spec.base_pose, task_frame=TaskFrame.identity())
    fus = MultiViewSceneFusion(
        pose_provider=pp, static_fixture_shapes=static_shapes,
        floor_z_m=cfg.shelf_floor_height, shelf_clearance_m=cfg.shelf_clearance_m,
        shelf_front_edge_x=cfg.shelf_front_edge_x,
    )
    init_view_name = spec.view_sequence[0]
    vps = resolve_safe_viewpoints(
        fus, q_cur=q_home, planner=planner, online_validator=online_empty_val, view_names=(init_view_name,),
    )
    if vps:
        vp0 = vps[0]
        gt_poses = _build_gt_scene_poses(cfg, spec.active_objects)
        v_gt = gt_val.check_path(q_home, vp0.q_target, spec.base_pose, gt_poses, stage='init_view_gt', external_clearance_m=0.010)
        init_view_ok = bool(v_gt.valid)
        init_view_clr_mm = round(float(v_gt.min_external_clearance_m) * 1000.0, 1)
        init_view_source = vp0.source
        init_cam_pos = [round(float(x), 3) for x in vp0.T_task_optical[:3, 3]]
        init_cam_dir = [round(float(x), 3) for x in vp0.T_task_optical[:3, 2]]
    else:
        init_view_ok = False
        init_view_clr_mm = -1.0
        init_view_source = 'unresolved'
        init_cam_pos = None
        init_cam_dir = None

    fix_res = scan_reference_grasps_at_base(cfg, gt_val, planner, rm4d, q_home, spec, spec.base_pose, max_check=max_check)

    # 非初始移动站位扫描（严格排除与初始站位重合的点，单独统计合法路径站位数与可行站位数）
    gt_poses = _build_gt_scene_poses(cfg, spec.active_objects)
    base_cfg = BaseMotionConfig()
    other_legal_paths = 0
    other_feasible_bases = 0
    best_other_n = 0
    best_other_bp = None
    best_other_examples: list[dict] = []
    for bp in MOBILE_EVAL_GRID:
        if math.hypot(bp[0] - spec.base_pose[0], bp[1] - spec.base_pose[1]) < 0.04 and abs(bp[2] - spec.base_pose[2]) < 0.05:
            continue
        ok_p, _, _, _ = validate_base_pose_and_path(spec.base_pose, bp, q_home, gt_val, gt_poses, cfg=base_cfg)
        if not ok_p:
            continue
        other_legal_paths += 1
        res_b = scan_reference_grasps_at_base(cfg, gt_val, planner, rm4d, q_home, spec, bp, max_check=max_check)
        if res_b['n_feasible'] > 0:
            other_feasible_bases += 1
            if res_b['n_feasible'] > best_other_n:
                best_other_n = res_b['n_feasible']
                best_other_bp = [round(float(x), 3) for x in bp]
                best_other_examples = res_b['feasible_examples']

    n_fix = int(fix_res['n_feasible'])
    n_mob_best_incl = max(n_fix, best_other_n)
    if n_fix == 0 and best_other_n == 0:
        op_grade = 'search_miss'
    elif n_fix == 0 and best_other_n > 0:
        op_grade = 'mobile_required'
    elif n_fix <= 2:
        op_grade = 'fixed_tight'
    else:
        op_grade = 'fixed_easy'

    # 归纳初始站位主要受限原因
    fc = fix_res['failure_stage_counts']
    if n_fix >= 3:
        primary_constraint = 'none_or_mild'
    elif fix_res['held_extract_fail_count'] > 0:
        primary_constraint = 'held_object_extraction_blocked'
    elif fc.get('approach_external_collision_risk', 0) > 0:
        primary_constraint = 'finger_approach_corridor_tight'
    elif fc.get('pregrasp_external_collision_risk', 0) >= fc.get('ik_no_comfort_solution', 0) and fc.get('pregrasp_external_collision_risk', 0) > 0:
        primary_constraint = 'pregrasp_obstacle_or_wall_blocked'
    elif fc.get('ik_no_comfort_solution', 0) > 0:
        primary_constraint = 'reach_or_lateral_kinematic_limit'
    else:
        primary_constraint = 'other_or_search_miss'

    return dict(
        init_view_name=init_view_name,
        init_view_source=init_view_source,
        init_view_ok=init_view_ok,
        init_view_clr_mm=init_view_clr_mm,
        init_cam_pos=init_cam_pos,
        init_cam_dir=init_cam_dir,
        N_fixed=n_fix,
        fixed_examples=fix_res['feasible_examples'][:2],
        fixed_failure_counts=fc,
        fixed_held_extract_fails=int(fix_res['held_extract_fail_count']),
        fixed_held_extract_examples=fix_res['held_extract_fail_examples'],
        N_mobile_other_best=int(best_other_n),
        N_mobile_best_incl_init=int(n_mob_best_incl),
        mobile_other_legal_paths=int(other_legal_paths),
        mobile_other_feasible_bases=int(other_feasible_bases),
        best_other_base=best_other_bp,
        best_other_examples=best_other_examples[:2],
        op_grade=op_grade,
        primary_constraint=primary_constraint,
    )


def save_topdown_montage(
    cfg,
    specs: list[ShelfScenarioSpec],
    metas: dict[str, RackDevTaskMeta],
    rows_by_id: dict[str, dict],
    out_path: Path,
):
    """绘制全部任务货架二层俯视图拼图（标注货架围墙、目标/邻物、初始底盘与相机视线锥）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    n = len(specs)
    cols = min(4, n)
    rows_n = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.5 * cols, 4.0 * rows_n), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis('off')

    fx0 = cfg.shelf_front_edge_x
    fx1 = cfg.shelf_back_x
    yw = 0.5 * cfg.shelf_inner_width

    for ax, spec in zip(axes_flat, specs):
        ax.axis('on')
        ax.set_aspect('equal')
        meta = metas[spec.scenario_id]
        row = rows_by_id[spec.scenario_id]
        # 俯视图坐标：横轴 = -Y（右为机器人右侧），纵轴 = +X（上为货架纵深）
        # 画货架操作腔体
        ax.add_patch(Rectangle((-yw, fx0), 2 * yw, fx1 - fx0, facecolor='#EEF1F5', edgecolor='#444C56', linewidth=1.5))
        ax.axhline(fx0, color='#1F6FEB', linestyle='--', linewidth=0.9, alpha=0.7)

        # 画初始底盘外框 (0.468 x 0.416 m)
        bx, by, byaw = spec.base_pose
        ax.add_patch(Rectangle((-by - 0.208, bx - 0.234), 0.416, 0.468, facecolor='#DDF4FF', edgecolor='#0969DA', linewidth=1.2, alpha=0.7))
        ax.plot(-by, bx, 'o', color='#0969DA', markersize=4)

        # 画初始相机位置与中心视线箭头
        cpos = row.get('init_cam_pos')
        cdir = row.get('init_cam_dir')
        if cpos and cdir:
            ax.plot(-cpos[1], cpos[0], '^', color='#D1242F', markersize=6, zorder=6)
            ax.annotate(
                '', xy=(-(cpos[1] + 0.30 * cdir[1]), cpos[0] + 0.30 * cdir[0]),
                xytext=(-cpos[1], cpos[0]),
                arrowprops=dict(arrowstyle='->', color='#D1242F', lw=1.2, alpha=0.8),
                zorder=6,
            )

        # 画所有激活物体
        for nm, (ox, oy, oyaw) in spec.active_objects.items():
            osp = cfg.spec(nm)
            is_tgt = (nm == spec.target_object)
            fc = '#2DA44E' if is_tgt else ('#57606A' if osp.is_obstacle else '#E38B29')
            ec = '#116329' if is_tgt else '#24292F'
            lw = 2.0 if is_tgt else 1.2
            if osp.shape == 'cylinder':
                ax.add_patch(Circle((-oy, ox), osp.radius, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=0.9, zorder=4))
            else:
                hx, hy = 0.5 * osp.size[0], 0.5 * osp.size[1]
                r_rad = math.radians(oyaw)
                c, s = math.cos(r_rad), math.sin(r_rad)
                corners_xy = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
                pts_plot = [(-(oy + s * lx + c * ly), ox + c * lx - s * ly) for lx, ly in corners_xy]
                ax.add_patch(Polygon(pts_plot, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=0.9, zorder=4))
            ax.text(-oy, ox, nm.replace('barrier_', 'bar_'), fontsize=6.5, ha='center', va='center', color='white', fontweight='bold', zorder=5)

        ax.set_xlim(-0.56, 0.56)
        ax.set_ylim(0.00, 1.40)
        ax.set_xlabel('-Y (m, left<- ->right)', fontsize=7)
        ax.set_ylabel('+X depth (m)', fontsize=7)
        ax.tick_params(labelsize=6.5)
        vis_str = f"V={row['vis_ratio']:.2f}" if row.get('vis_ratio') is not None else 'offline'
        ax.set_title(
            f"{meta.task_code} [{meta.variant}] {spec.target_object}\n"
            f"fix={row['N_fixed']} oth={row['N_mobile_other_best']} ({row['op_grade']}) | {vis_str}",
            fontsize=8,
        )

    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)


def save_first_frame_montage(
    items: list[tuple[str, np.ndarray, np.ndarray | None]],
    out_path: Path,
):
    """保存真实腕部首帧拼图（叠加目标真值掩膜轮廓与像素/可见度标注）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(items)
    if n == 0:
        return
    cols = min(4, n)
    rows_n = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.4 * cols, 3.5 * rows_n), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis('off')
    for ax, (title, rgb, mask) in zip(axes_flat, items):
        img = np.asarray(rgb, dtype=np.uint8)[:, :, :3].copy()
        if mask is not None and mask.any():
            # 绘制亮绿色掩膜边界，直观展示可见区域
            m = mask.astype(bool)
            edge = m & (~(
                np.roll(m, 1, axis=0) & np.roll(m, -1, axis=0)
                & np.roll(m, 1, axis=1) & np.roll(m, -1, axis=1)
            ))
            img[edge] = np.array([40, 255, 80], dtype=np.uint8)
        ax.imshow(img)
        ax.set_title(title, fontsize=7.8)
    fig.savefig(str(out_path), dpi=135)
    plt.close(fig)


def save_grading_outputs(
    cfg,
    args,
    specs: list[ShelfScenarioSpec],
    metas: dict[str, RackDevTaskMeta],
    rows: list[dict],
    rows_by_id: dict[str, dict],
    pair_report: dict,
    out_dir: Path,
    t0: float,
):
    """保存俯视图拼图、grading_table.csv 与 grading_summary.json（必须在 app.close() 之前调用）。"""
    save_topdown_montage(cfg, specs, metas, rows_by_id, out_dir / 'topdown_layouts.png')

    csv_fields = [
        'task_num', 'task_code', 'scenario_id', 'group_id', 'family_id', 'variant',
        'intended_quadrant', 'target_object', 'target_class', 'uses_barrier_asset',
        'changed_init_view_vs_group_a', 'init_view_name', 'init_view_source',
        'layout_ok', 'min_object_separation_mm', 'max_settle_drift_mm',
        'init_view_ok', 'init_view_clr_mm',
        'init_raw_target_px', 'init_uncluttered_target_px', 'uncluttered_denom_zero',
        'vis_ratio', 'init_detected_100px', 'init_px_bucket', 'init_valid_target_depth_pts',
        'init_fov_cropped', 'init_local_unknown_ratio', 'init_corridor_unknown_ratio',
        'N_fixed', 'N_mobile_other_best', 'N_mobile_best_incl_init',
        'mobile_other_legal_paths', 'mobile_other_feasible_bases', 'best_other_base',
        'fixed_held_extract_fails', 'op_grade', 'primary_constraint',
    ]
    with (out_dir / 'grading_table.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_fields})

    summary = dict(
        scene=args.scene,
        offline_only=bool(args.offline_only),
        n_tasks=len(rows),
        wall_s=round(time.perf_counter() - t0, 1),
        pair_17_18_audit=pair_report,
        tasks=rows,
    )
    (out_dir / 'grading_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[GRADE] Saved grading_table.csv, grading_summary.json, topdown_layouts.png to {out_dir}', flush=True)


def run_sim_visual_grading(
    args,
    cfg,
    specs: list[ShelfScenarioSpec],
    metas: dict[str, RackDevTaskMeta],
    rows: list[dict],
    rows_by_id: dict[str, dict],
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    out_dir: Path,
    t0: float,
) -> dict:
    """在单 Isaac Sim 实例中校验静置漂移并采集全部任务首帧视觉指标与 17/18 配对专项核验。"""
    from isaaclab.app import AppLauncher
    from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
    from mobile_manipulator.config.launch_device import prepare_launch

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=args.scene,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )
    assert getattr(runtime.scene.cfg, 'rack_style', None) == 'three_tier_warehouse', (
        f'Expected exp04 three_tier_warehouse scene, got {runtime.scene.cfg}'
    )

    oracle_raw = OracleSegmenter(min_target_pixels=1)
    oracle_det = OracleSegmenter(min_target_pixels=100)
    static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
    montage_items: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    overview_items: list[tuple[str, np.ndarray]] = []
    overview_dir = out_dir / 'overview_3p'
    ov_rgb_annot = None
    if getattr(args, 'capture_3p', True):
        overview_dir.mkdir(parents=True, exist_ok=True)
        try:
            import omni.replicator.core as rep
            ov_cam = rep.create.camera(position=(-0.34, -0.52, 1.04), look_at=(1.05, 0.0, 0.62))
            ov_rp = rep.create.render_product(ov_cam, (640, 480))
            ov_rgb_annot = rep.AnnotatorRegistry.get_annotator('rgb')
            ov_rgb_annot.attach([ov_rp])
        except Exception as exc:
            print(f'  [WARN] Replicator 3rd-person overview camera init failed: {exc}', flush=True)
            ov_rgb_annot = None
    pair_cache: dict[str, dict] = {}
    pair_report: dict = {}

    try:
        for idx, spec in enumerate(specs, 1):
            meta = metas[spec.scenario_id]
            row = rows_by_id[spec.scenario_id]
            print(f'[SIM-GRADE {idx:02d}/{len(specs)}] {spec.scenario_id} (init_view={spec.view_sequence[0]})...', flush=True)

            # 1) 完整杂物场景复位 + 35 步静置漂移核查
            expected_init = {
                nm: np.array([ox, oy, runtime.scene.resting_z(nm)], dtype=np.float64)
                for nm, (ox, oy, _) in spec.active_objects.items()
            }
            reset_shelf_scenario(runtime, spec, render=not args.headless, settle_steps=35)
            if not args.headless:
                runtime.sim.set_camera_view([-0.34, -0.52, 1.04], [1.05, 0.0, 0.62])
            warmup_n = max(1, int(getattr(args, 'render_warmup_frames', 8)))

            # 在初始收臂位姿 (q_home) 拍摄第三人称总览图：保证机械臂不遮挡二层货架物体，同时清晰呈现三层货架与初始底盘站位
            if ov_rgb_annot is not None:
                try:
                    for _ in range(max(6, warmup_n)):
                        runtime.sim.render()
                    ov_raw = ov_rgb_annot.get_data()
                    if ov_raw is not None and hasattr(ov_raw, 'ndim') and ov_raw.ndim == 3 and ov_raw.shape[0] > 0:
                        ov_rgb = np.asarray(ov_raw, dtype=np.uint8)[:, :, :3].copy()
                        import matplotlib.image as mpimg
                        mpimg.imsave(str(overview_dir / f'{meta.task_code}_{spec.scenario_id}.png'), ov_rgb)
                        overview_items.append((f"{meta.task_code} [{meta.variant}] {spec.target_object}", ov_rgb))
                except Exception as exc:
                    if idx == 1:
                        print(f'  [WARN] 3rd-person overview capture failed: {exc}', flush=True)

            max_settle_drift_mm = 0.0
            for nm, p_exp in expected_init.items():
                p_act, _ = runtime.scene.object_pose(nm)
                # 忽略 spawn_clearance_m 2mm 自然落板高度，重点测水平漂移与异常倾倒
                drift_xy = float(np.linalg.norm(p_act[:2] - p_exp[:2])) * 1000.0
                drift_z = max(0.0, abs(float(p_act[2] - p_exp[2])) - runtime.scene.cfg.spawn_clearance_m) * 1000.0
                max_settle_drift_mm = max(max_settle_drift_mm, math.hypot(drift_xy, drift_z))

            task_frame = TaskFrame.identity()
            pose_provider = IdealSimBasePoseProvider(runtime=runtime, task_frame=task_frame)
            fusion = MultiViewSceneFusion(
                pose_provider=pose_provider,
                static_fixture_shapes=static_shapes,
                rm4d=rm4d,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
            )
            online_val, _, _ = fusion.build_online_validator()
            q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
            init_vp_name = spec.view_sequence[0]
            vps = resolve_safe_viewpoints(
                fusion, q_cur=q_cur, planner=planner, online_validator=online_val, view_names=(init_vp_name,),
            )
            assert vps, f'Cannot resolve initial view {init_vp_name} for {spec.scenario_id}'
            vp0 = vps[0]
            ok_v, frame_clut, _, v_rsn = execute_viewpoint_capture(
                runtime, vp0, speed=0.85, render=not args.headless, base_hold_pose_w=pose_provider.get_base_pose_world(),
            )
            assert ok_v and frame_clut is not None, f'Capture failed for {spec.scenario_id}: {v_rsn}'

            if warmup_n > 1:
                for _ in range(warmup_n):
                    runtime.sim.render()
                # 预热降噪帧后重抓一帧新鲜腕部 RGB-D，显著降低 RTX 时序降噪颗粒与上一场景残影
                frame_fresh = runtime.capture_rgbd(max_render_steps=6)
                if frame_fresh is not None and frame_fresh.rgb is not None:
                    frame_clut = frame_fresh

            rgb_c = np.asarray(frame_clut.rgb, dtype=np.uint8)[:, :, :3]
            t_spec = runtime.scene.specs[spec.target_object]
            seg_raw = oracle_raw.predict(
                rgb=rgb_c, target_class=spec.target_class,
                context=dict(frame=frame_clut, target_prim_prefix=t_spec.prim_path),
            )
            seg_det = oracle_det.predict(
                rgb=rgb_c, target_class=spec.target_class,
                context=dict(frame=frame_clut, target_prim_prefix=t_spec.prim_path),
            )
            raw_px = int(seg_raw.segmentation_metadata['raw_target_pixels'])
            det_found = bool(seg_det.target_found)
            if raw_px == 0:
                px_bucket = '0_zero'
            elif raw_px < 100:
                px_bucket = '1_99_subthresh'
            else:
                px_bucket = 'ge_100_detected'
            t_mask_raw = np.asarray(seg_raw.target_mask, dtype=bool)
            valid_depth = np.asarray(frame_clut.valid_depth, dtype=bool)
            valid_target_depth_pts = int((t_mask_raw & valid_depth).sum())
            fov_cropped = bool(
                t_mask_raw[0, :].any() or t_mask_raw[-1, :].any()
                or t_mask_raw[:, 0].any() or t_mask_raw[:, -1].any()
            ) if raw_px > 0 else False

            # 用融合器跑一次首帧以统计夹持/抽出走廊未知比例（使用实际检出掩膜）
            upd = fusion.update(frame_clut, seg_det)
            local_unk = float(upd.mv_features['mv_local_unknown_ratio'])
            corr_unk_ratio: float | None = None
            if fusion.local_grid is not None:
                from mobile_manipulator.perception.multiview_fusion import VOXEL_UNKNOWN
                grid = fusion.local_grid
                st = grid.state_grid()
                pts = grid.voxel_centers_task()
                anc = grid.anchor_xyz
                in_c = (
                    (pts[:, 0] >= anc[0] - 0.16) & (pts[:, 0] <= anc[0] + 0.04)
                    & (np.abs(pts[:, 1] - anc[1]) <= 0.11)
                    & (pts[:, 2] >= runtime.scene.cfg.shelf_floor_height + 0.015)
                    & (pts[:, 2] <= runtime.scene.cfg.ceiling_bottom_z - 0.015)
                )
                if in_c.any():
                    corr_unk_ratio = round(float((st.ravel()[in_c] == VOXEL_UNKNOWN).mean()), 4)

            # 对 17/18 缓存首帧与补观帧
            if meta.task_code in ('17', '18'):
                pair_cache[meta.task_code] = dict(
                    rgb=rgb_c.copy(),
                    depth_m=np.asarray(frame_clut.depth_m, dtype=np.float32).copy(),
                    valid_depth=valid_depth.copy(),
                    target_mask=t_mask_raw.copy(),
                    raw_px=raw_px,
                )
                if meta.task_code == '18':
                    # 测补观帧 SV_front_mid 是否清晰看到隐藏罐头
                    can_spec = runtime.scene.specs['can']
                    vp_sup_list = resolve_safe_viewpoints(
                        fusion, q_cur=np.asarray(runtime.actual_arm_q(), dtype=np.float64),
                        planner=planner, online_validator=online_val, view_names=('SV_front_mid', 'SV_right_oblique'),
                    )
                    sup_vis = {}
                    for vps_i in vp_sup_list:
                        ok_s, fr_s, _, _ = execute_viewpoint_capture(
                            runtime, vps_i, speed=0.85, render=False,
                            base_hold_pose_w=pose_provider.get_base_pose_world(),
                        )
                        if ok_s and fr_s is not None:
                            if warmup_n > 1:
                                for _ in range(warmup_n):
                                    runtime.sim.render()
                                fr_s_fresh = runtime.capture_rgbd(max_render_steps=6)
                                if fr_s_fresh is not None and fr_s_fresh.rgb is not None:
                                    fr_s = fr_s_fresh
                            rgb_s = np.asarray(fr_s.rgb, dtype=np.uint8)[:, :, :3]
                            seg_can = oracle_raw.predict(
                                rgb=rgb_s, target_class='can',
                                context=dict(frame=fr_s, target_prim_prefix=can_spec.prim_path),
                            )
                            sup_vis[vps_i.view_name] = int(seg_can.segmentation_metadata['raw_target_pixels'])
                            if vps_i.view_name == 'SV_front_mid':
                                pair_cache['18_sup_front'] = dict(rgb=rgb_s.copy(), can_mask=seg_can.target_mask.copy(), can_px=sup_vis[vps_i.view_name])
                    # 也测 18 首帧中隐藏 can 自身原始像素（核验真零像素）
                    seg_can_init = oracle_raw.predict(
                        rgb=rgb_c, target_class='can',
                        context=dict(frame=frame_clut, target_prim_prefix=can_spec.prim_path),
                    )
                    pair_cache['18']['init_can_raw_px'] = int(seg_can_init.segmentation_metadata['raw_target_pixels'])
                    pair_cache['18']['sup_can_raw_px'] = sup_vis

            # 2) 同一相机位姿与同一目标姿态下，移除其余活动物体（保留货架），测无遮挡目标像素分母
            if len(spec.active_objects) == 1:
                unclut_px = raw_px
            else:
                solo_spec = replace(spec, active_objects={spec.target_object: spec.active_objects[spec.target_object]})
                reset_shelf_scenario(runtime, solo_spec, render=False, settle_steps=35)
                ok_u, frame_u, _, r_u = execute_viewpoint_capture(
                    runtime, vp0, speed=0.85, render=False, base_hold_pose_w=pose_provider.get_base_pose_world(),
                )
                assert ok_u and frame_u is not None, f'Uncluttered capture failed for {spec.scenario_id}: {r_u}'
                rgb_u = np.asarray(frame_u.rgb, dtype=np.uint8)[:, :, :3]
                seg_u = oracle_raw.predict(
                    rgb=rgb_u, target_class=spec.target_class,
                    context=dict(frame=frame_u, target_prim_prefix=t_spec.prim_path),
                )
                unclut_px = int(seg_u.segmentation_metadata['raw_target_pixels'])

            denom_zero = (unclut_px == 0)
            vis_ratio = round(raw_px / unclut_px, 4) if unclut_px > 0 else None

            row.update(
                max_settle_drift_mm=round(max_settle_drift_mm, 2),
                init_raw_target_px=raw_px,
                init_uncluttered_target_px=unclut_px,
                uncluttered_denom_zero=denom_zero,
                vis_ratio=vis_ratio,
                init_detected_100px=det_found,
                init_px_bucket=px_bucket,
                init_valid_target_depth_pts=valid_target_depth_pts,
                init_fov_cropped=fov_cropped,
                init_local_unknown_ratio=round(local_unk, 4),
                init_corridor_unknown_ratio=corr_unk_ratio,
            )
            montage_items.append((
                f"{meta.task_code} ({spec.view_sequence[0].replace('SV_', '')})\n"
                f"px={raw_px}/{unclut_px} V={vis_ratio if vis_ratio is not None else 'N/A'} pts={valid_target_depth_pts}",
                rgb_c,
                t_mask_raw,
            ))
            print(
                f"    drift={max_settle_drift_mm:.2f}mm | px={raw_px}/{unclut_px} (V={vis_ratio}, {px_bucket}) "
                f"| depthPts={valid_target_depth_pts} | crop={fov_cropped} | corrUnk={corr_unk_ratio}",
                flush=True,
            )

        save_first_frame_montage(montage_items, out_dir / 'first_frame_wrist_montage.png')
        if overview_items:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            cols = min(4, len(overview_items))
            rows_n = int(math.ceil(len(overview_items) / cols))
            fig, axes = plt.subplots(rows_n, cols, figsize=(4.5 * cols, 3.4 * rows_n), constrained_layout=True)
            axes_flat = np.atleast_1d(axes).ravel()
            for ax in axes_flat:
                ax.axis('off')
            for ax, (title, ov_rgb) in zip(axes_flat, overview_items):
                ax.imshow(ov_rgb)
                ax.set_title(title, fontsize=8.0)
            fig.savefig(str(out_dir / 'overview_3p_montage.png'), dpi=135)
            plt.close(fig)

        # 17 / 18 配对专项核验与对比图
        if '17' in pair_cache and '18' in pair_cache:
            c17, c18 = pair_cache['17'], pair_cache['18']
            rgb_mae = float(np.abs(c17['rgb'].astype(np.float32) - c18['rgb'].astype(np.float32)).mean())
            rgb_max_diff = int(np.abs(c17['rgb'].astype(np.int32) - c18['rgb'].astype(np.int32)).max())
            both_vd = c17['valid_depth'] & c18['valid_depth']
            depth_mae_mm = float(np.abs(c17['depth_m'][both_vd] - c18['depth_m'][both_vd]).mean() * 1000.0) if both_vd.any() else None
            inter = int((c17['target_mask'] & c18['target_mask']).sum())
            union = max(1, int((c17['target_mask'] | c18['target_mask']).sum()))
            mask_iou = round(inter / union, 5)
            pair_report = dict(
                init_rgb_mae_u8=round(rgb_mae, 4),
                init_rgb_max_diff_u8=rgb_max_diff,
                init_depth_mae_mm=round(depth_mae_mm, 4) if depth_mae_mm is not None else None,
                init_target_mask_iou=mask_iou,
                init_17_target_px=c17['raw_px'],
                init_18_target_px=c18['raw_px'],
                init_18_hidden_can_px=c18.get('init_can_raw_px'),
                sup_18_hidden_can_px=c18.get('sup_can_raw_px', {}),
            )
            if '18_sup_front' in pair_cache:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
                axes[0].imshow(c17['rgb'])
                axes[0].set_title(f"17 Init (px={c17['raw_px']})")
                axes[1].imshow(c18['rgb'])
                axes[1].set_title(f"18 Init (px={c18['raw_px']}, can={c18.get('init_can_raw_px')}px)")
                diff_img = np.abs(c17['rgb'].astype(np.float32) - c18['rgb'].astype(np.float32)).mean(axis=2)
                axes[2].imshow(diff_img, cmap='hot', vmin=0, vmax=20)
                axes[2].set_title(f"Init |17-18| MAE={rgb_mae:.3f}, IoU={mask_iou:.4f}")
                sup = pair_cache['18_sup_front']
                sup_rgb = sup['rgb'].copy()
                if sup['can_mask'].any():
                    m = sup['can_mask'].astype(bool)
                    edge = m & (~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)))
                    sup_rgb[edge] = np.array([255, 60, 60], dtype=np.uint8)
                axes[3].imshow(sup_rgb)
                axes[3].set_title(f"18 Sup View SV_front_mid (can={sup['can_px']}px)")
                for ax in axes:
                    ax.axis('off')
                fig.savefig(str(out_dir / 'pair_17_18_verification.png'), dpi=140)
                plt.close(fig)
            print(f'[PAIR 17/18 AUDIT] {json.dumps(pair_report, ensure_ascii=False)}', flush=True)
        # 必须在 app.close() 前落盘全部 CSV/JSON/俯视图，因为 Isaac Sim 4.5 app.close() 可能直接退出进程
        save_grading_outputs(cfg, args, specs, metas, rows, rows_by_id, pair_report, out_dir, t0)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        runtime.close()
        app.close()

    return pair_report


_KIN_WORKER_CTX: dict = {}


def _init_kin_worker(scene_name: str, rm4d_path: str):
    cfg = get_scene_cfg(scene_name)
    _KIN_WORKER_CTX['cfg'] = cfg
    _KIN_WORKER_CTX['gt_val'] = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg))
    _KIN_WORKER_CTX['rm4d'] = ComfortRM4D.load(Path(rm4d_path))
    _KIN_WORKER_CTX['planner'] = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
    _KIN_WORKER_CTX['q_home'] = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)


def _eval_kin_worker(job: tuple[ShelfScenarioSpec, RackDevTaskMeta, int]) -> dict:
    spec, meta, max_check = job
    cfg = _KIN_WORKER_CTX['cfg']
    lay = check_layout_geometry(cfg, spec)
    kin = grade_kinematics_for_spec(
        cfg,
        _KIN_WORKER_CTX['gt_val'],
        _KIN_WORKER_CTX['planner'],
        _KIN_WORKER_CTX['rm4d'],
        _KIN_WORKER_CTX['q_home'],
        spec,
        max_check=max_check,
    )
    return dict(
        **asdict(meta),
        scene_name=spec.scene_name,
        target_object=spec.target_object,
        target_class=spec.target_class,
        base_pose=list(spec.base_pose),
        active_objects={k: [round(x, 4) for x in v] for k, v in spec.active_objects.items()},
        **lay,
        **kin,
    )


def main():
    parser = argparse.ArgumentParser(description='Exp04 Rack Dev v0.1 Objective Scenario Grading & Visualization')
    parser.add_argument('--scene', choices=('exp04_rack35', 'exp04_rack30'), default='exp04_rack35')
    parser.add_argument('--group', type=str, default=None, help='只测指定分组前缀（如 G1 / G2 / G1_depth）')
    parser.add_argument('--tasks', nargs='*', default=None, help='只测指定任务码（如 01A 01B 01C 01D 17 18）')
    parser.add_argument('--offline-only', action='store_true', help='仅做纯 CPU 几何与运动学分级（不启动 Isaac Sim）')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 4), help='纯 CPU 运动学扫描并行进程数')
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--max-check', type=int, default=40)
    parser.add_argument('--no-capture-3p', dest='capture_3p', action='store_false', default=True)
    parser.add_argument('--gui', action='store_true', help='打开 Isaac Sim 图形界面（覆盖默认 headless=True）')
    parser.add_argument('--render-warmup-frames', type=int, default=8, help='每场景截屏前额外渲染帧数，用于 RTX 降噪收敛')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)

    if not any(a == '--offline-only' for a in sys.argv[1:]):
        from isaaclab.app import AppLauncher
        from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
        AppLauncher.add_app_launcher_args(parser)
        parser.set_defaults(
            device=SIMULATION_CFG.device,
            rendering_mode=SIMULATION_CFG.rendering_mode,
            headless=True,
            enable_cameras=True,
        )
    args = parser.parse_args()
    if getattr(args, 'gui', False):
        args.headless = False

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = 'offline_grade' if args.offline_only else 'full_grade'
    out_dir = args.out or (ROOT / 'generated/experiments/exp04_rack_dev' / f'{ts}_{tag}_{args.scene}')
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_scene_cfg(args.scene)
    specs, metas = build_exp04_rack_dev_v01_scenarios(
        scene_name=args.scene, group_filter=args.group, task_codes=args.tasks,
    )
    n_workers = max(1, min(int(args.workers), len(specs)))
    print(f'[GRADE] {len(specs)} tasks on {args.scene} (offline_only={args.offline_only}, workers={n_workers}) -> {out_dir}', flush=True)

    t0 = time.perf_counter()
    jobs = [(sp, metas[sp.scenario_id], int(args.max_check)) for sp in specs]
    if n_workers > 1:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_kin_worker,
            initargs=(args.scene, str(args.rm4d)),
        ) as ex:
            rows = list(ex.map(_eval_kin_worker, jobs))
    else:
        _init_kin_worker(args.scene, str(args.rm4d))
        rows = [_eval_kin_worker(j) for j in jobs]

    rows_by_id: dict[str, dict] = {}
    for i, row in enumerate(rows, 1):
        rows_by_id[row['scenario_id']] = row
        print(
            f"  [{i:02d}/{len(specs)}] {row['task_code']:4s} {row['scenario_id']:34s} | lay={row['layout_ok']} "
            f"| vOK={row['init_view_ok']}({row['init_view_clr_mm']}mm) "
            f"| N_fix={row['N_fixed']:2d} N_oth={row['N_mobile_other_best']:2d}({row['mobile_other_feasible_bases']}b) "
            f"| extF={row['fixed_held_extract_fails']} | grade={row['op_grade']:15s} | {row['primary_constraint']}",
            flush=True,
        )

    pair_report: dict = {}
    if not args.offline_only:
        rm4d = ComfortRM4D.load(args.rm4d)
        planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
        pair_report = run_sim_visual_grading(args, cfg, specs, metas, rows, rows_by_id, rm4d, planner, out_dir, t0)
    else:
        save_grading_outputs(cfg, args, specs, metas, rows, rows_by_id, pair_report, out_dir, t0)


if __name__ == '__main__':
    main()
