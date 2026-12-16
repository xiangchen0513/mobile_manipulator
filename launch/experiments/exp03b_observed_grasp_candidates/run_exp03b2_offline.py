"""M2B-2 Stage 1（Exp03B-2 离线阶段）：参数化传感器深度噪声与 2D 掩膜退化纯 CPU 多进程配对矩阵实验。

严格遵守以下设计原则：
1. 复用 M2B-1 缓存的 17 组单帧原始观测（m2b1_obs_cache_17，7 个基础任务 × 多视角，含桌面 13 + 35 cm 货架 4），
   无需反复重启 Isaac Sim，零真值泄漏隔离与 M2B-1 完全一致。
2. 明确拆分为四组严格配对实验（相同 severity/seed/trial 下 N1 与 N3 共享同深度噪声，N2 与 N3 共享同掩膜退化）：
   - N0_clean      : 理想掩膜 + 理想深度（1 种子参考基线）
   - N1_depth_only : 理想掩膜 + 参数化深度噪声（mild / moderate / hard × 3 种子）
   - N2_mask_only  : 退化掩膜 + 理想深度（mild / moderate / hard × 3 种子）
   - N3_joint      : 退化掩膜 + 参数化深度噪声（mild / moderate / hard × 3 种子）
3. 重点暴露：
   - 误差与可行率随噪声等级的退化曲线（区分纯深度、纯掩膜与联合退化的主因贡献）；
   - “在线认为可行但真值不可行”的 Top-1 假阳性风险率（预测真实物理失败与 Ch.3 学习型评价价值）；
   - 退化条件下“优视角 vs 劣视角”的性能鸿沟变化（为 M2C 多视角融合与主动感知提供定量依据）；
   - 自动筛选覆盖成功/失败边界的代表性 (condition, seed, trial) 用例清单，供 Stage 2 真实 PhysX 验证。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import (
    aggregate_m2b_metrics,
    check_task_offline_gt_feasible,
    compute_estimation_errors,
    load_obs_cache,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.observed_grasp_candidates import generate_and_plan_observed_candidates
from mobile_manipulator.perception.sensor_degradation import ALL_M2B2_CONDITIONS, apply_sensor_degradation
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS, MultiObjectTableSceneCfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
)

TABLE_H = 0.50
SHELF_FRONT_X = 0.90

# 多进程 worker 全局只读缓存（避免反复加载 RM4D 与 USD 碰撞表）
_W_CTX: dict = {}


def _init_worker(cache_dir_str: str, rm4d_path_str: str, k_plan: int, task_gt_feas_map: dict):
    items = load_obs_cache(Path(cache_dir_str))
    items_by_name = {it['meta']['trial_name']: it for it in items}
    rm4d = ComfortRM4D.load(Path(rm4d_path_str))
    planner = GraspPlanner6D(table_height_m=TABLE_H)
    q_home_nom = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)
    specs = {s.name: s for s in EXP03A_DEFAULT_OBJECTS}

    scene_objs = {}
    for sm in ('tabletop', 'shelf35'):
        cfg = MultiObjectTableSceneCfg(shelf_clearance_m=0.35 if sm == 'shelf35' else None)
        scene_objs[sm] = (
            build_static_fixture_shapes(cfg),
            UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg)),
        )

    _W_CTX.clear()
    _W_CTX.update(
        items_by_name=items_by_name,
        rm4d=rm4d,
        planner=planner,
        q_home_nom=q_home_nom,
        specs=specs,
        scene_objs=scene_objs,
        k_plan=int(k_plan),
        task_gt_feas_map=task_gt_feas_map,
    )


def _run_one_job(job: tuple[str, int, str]) -> dict:
    condition_id, seed, trial_name = job
    it = _W_CTX['items_by_name'][trial_name]
    m = it['meta']
    static_shapes, gt_val = _W_CTX['scene_objs'][m['scene_mode']]
    gt_spec = _W_CTX['specs'][m['object_name']]
    planner = _W_CTX['planner']
    rm4d = _W_CTX['rm4d']
    q_home_nom = _W_CTX['q_home_nom']

    deg_frame, deg_tmask, deg_omask, deg_meta = apply_sensor_degradation(
        it['frame'], it['target_mask'], it['obstacle_mask'],
        condition_id=condition_id, seed=seed, trial_name=trial_name,
    )

    pipe_res = generate_and_plan_observed_candidates(
        deg_frame, deg_tmask, deg_omask,
        base_pose=it['base_pose'],
        q_plan_start=it['q_start_canon'],
        rm4d=rm4d,
        planner=planner,
        static_fixture_shapes=static_shapes,
        table_height_m=TABLE_H,
        retract_mode=m['retract_mode'],
        shelf_front_edge_x=SHELF_FRONT_X,
        shape_family_hint=m['shape_family'],
        k_plan_budget=_W_CTX['k_plan'],
    )
    est = pipe_res.estimate
    errs = compute_estimation_errors(est, gt_spec, it['gt_target_pos'], it['gt_target_quat'])

    gt_post: list[bool] = []
    gt_post_reasons: list[str] = []
    gt_pre_pairs: list[tuple[int, bool]] = []
    for cand in pipe_res.candidates:
        ok, reason = offline_gt_verify_candidate(
            cand,
            gt_validator=gt_val,
            planner=planner,
            q_home=q_home_nom,
            base_pose=it['base_pose'],
            gt_scene_poses=it['gt_scene_poses'],
            gt_target_spec=gt_spec,
            gt_target_pos=it['gt_target_pos'],
            gt_target_quat=it['gt_target_quat'],
        )
        gt_post.append(ok)
        gt_post_reasons.append(reason)
        gt_pre_pairs.append((cand.pre_plan_rank, ok))
    gt_pre_pairs.sort(key=lambda x: x[0])
    gt_pre = [fl for _, fl in gt_pre_pairs]

    gt_task_feas = bool(_W_CTX['task_gt_feas_map'].get(m['task_id'], True)) or any(gt_post)
    top1_planned = pipe_res.selected is not None
    top1_gt_ok = bool(gt_post[0]) if (top1_planned and len(gt_post) > 0) else False
    top1_gt_reason = gt_post_reasons[0] if (top1_planned and len(gt_post_reasons) > 0) else (
        f'est_fail:{est.failure_reason}' if not est.valid else 'online_no_plan'
    )
    # 在线规划给出 Top-1 解、但离线真值复核判定不可行 -> 典型“假阳性高风险抓取”（Ch.3 重点预测目标）
    top1_false_positive = bool(top1_planned and not top1_gt_ok)

    if not est.valid:
        offline_status = 'EST_FAIL'
    elif not top1_planned:
        offline_status = 'ONLINE_NO_PLAN'
    elif top1_gt_ok:
        offline_status = 'TOP1_GT_PASS'
    else:
        offline_status = 'TOP1_GT_FAIL_FP'

    sel_palm_gap_mm = None
    sel_open_mm = None
    sel_pre_rank = None
    if pipe_res.selected is not None:
        sel_palm_gap_mm = round(float(pipe_res.selected.features['palm_vs_est_target_gap_m']) * 1000.0, 2)
        sel_open_mm = round(float(pipe_res.selected.grasp.resolved_pregrasp_opening_m()) * 1000.0, 1)
        sel_pre_rank = int(pipe_res.selected.pre_plan_rank)

    return dict(
        condition_id=condition_id,
        noise_group=deg_meta['group'],
        severity=deg_meta['severity'],
        seed=int(seed),
        trial_name=trial_name,
        task_id=m['task_id'],
        group=m['group'],
        scene_mode=m['scene_mode'],
        object_name=m['object_name'],
        viewpoint_name=m['viewpoint_name'],
        retract_mode=m['retract_mode'],
        degradation=deg_meta,
        estimate=dict(
            valid=bool(est.valid),
            failure_reason=est.failure_reason,
            valid_points=int(est.valid_points),
            visible_face_count=int(est.visible_face_count),
            arc_span_deg=est.arc_span_deg,
            fit_residual_mm=est.fit_residual_mm,
            inlier_ratio=est.inlier_ratio,
            geometry_uncertain=bool(est.geometry_uncertain),
            center_uncertainty_m=est.center_uncertainty_m,
            width_uncertainty_m=est.width_uncertainty_m,
        ),
        estimation_errors=errs,
        num_observed_obstacles=len(pipe_res.observed_obstacle_shapes),
        num_coarse_generated=pipe_res.num_coarse_generated,
        num_palm_rejected=pipe_res.num_palm_rejected,
        num_planned=pipe_res.num_planned,
        num_planning_feasible=pipe_res.num_planning_feasible,
        num_l2_ik_rejected=pipe_res.num_l2_ik_rejected,
        num_l3_collision_rejected=pipe_res.num_l3_collision_rejected,
        num_l4_collision_rejected=pipe_res.num_l4_collision_rejected,
        candidate_generated=bool(est.valid and pipe_res.num_coarse_generated > 0),
        online_planning_has_solution=top1_planned,
        selected_label=pipe_res.selected.grasp.label if pipe_res.selected else None,
        selected_pre_plan_rank=sel_pre_rank,
        selected_pregrasp_opening_mm=sel_open_mm,
        selected_palm_gap_mm=sel_palm_gap_mm,
        executed=False,
        physical_grasp_success=None,
        planning_collision_rejected=bool((not top1_planned) and (pipe_res.num_l3_collision_rejected + pipe_res.num_l4_collision_rejected > 0)),
        physical_collision=None,
        offline_task_gt_feasible=gt_task_feas,
        offline_gt_pre_plan_recall_at_1=any(gt_pre[:1]),
        offline_gt_pre_plan_recall_at_3=any(gt_pre[:3]),
        offline_gt_pre_plan_recall_at_5=any(gt_pre[:5]),
        offline_gt_recall_at_1=any(gt_post[:1]),
        offline_gt_recall_at_3=any(gt_post[:3]),
        offline_gt_recall_at_5=any(gt_post[:5]),
        offline_gt_recall_at_budget=any(gt_post),
        top1_gt_ok=top1_gt_ok,
        top1_false_positive=top1_false_positive,
        top1_gt_reason=top1_gt_reason,
        offline_status=offline_status,
        timings_ms=pipe_res.timings_ms,
    )


def _summarize_condition(rows: list[dict]) -> dict:
    base = aggregate_m2b_metrics(rows)
    n = max(1, len(rows))
    n_plan = sum(1 for r in rows if r['online_planning_has_solution'])
    n_fp = sum(1 for r in rows if r['top1_false_positive'])
    n_est_fail = sum(1 for r in rows if r['offline_status'] == 'EST_FAIL')
    n_no_plan = sum(1 for r in rows if r['offline_status'] == 'ONLINE_NO_PLAN')
    n_gt_pass = sum(1 for r in rows if r['offline_status'] == 'TOP1_GT_PASS')

    ious = [r['degradation']['target_iou'] for r in rows if r['degradation'].get('target_iou') is not None]
    drops = [r['degradation']['valid_drop_ratio'] for r in rows if r['degradation'].get('valid_drop_ratio') is not None]
    c_errs = [r['estimation_errors']['center_err_mm'] for r in rows if r['estimation_errors']['center_err_mm'] is not None]
    base['status_counts'] = dict(
        TOP1_GT_PASS=n_gt_pass,
        TOP1_GT_FAIL_FP=n_fp,
        ONLINE_NO_PLAN=n_no_plan,
        EST_FAIL=n_est_fail,
    )
    base['top1_gt_pass_rate'] = round(n_gt_pass / n, 4)
    base['top1_false_positive_rate_given_planned'] = round(n_fp / max(1, n_plan), 4) if n_plan > 0 else None
    base['top1_false_positive_rate_overall'] = round(n_fp / n, 4)
    base['center_err_p90_mm'] = round(float(np.percentile(c_errs, 90)), 2) if c_errs else None
    base['mean_target_mask_iou'] = round(float(np.mean(ious)), 4) if ious else None
    base['mean_depth_drop_ratio'] = round(float(np.mean(drops)), 4) if drops else None
    return base


def _save_degradation_figure(by_cond: dict[str, dict], rows: list[dict], out_path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sevs = ['clean', 'mild', 'moderate', 'hard']
    x = np.arange(len(sevs))
    groups = [
        ('N1_depth_only', 'N1', 'N1: Depth Noise Only', '#2563eb', 'o-'),
        ('N2_mask_only',  'N2', 'N2: Mask Degrad Only', '#d97706', 's--'),
        ('N3_joint',      'N3', 'N3: Joint Depth+Mask', '#dc2626', '^-'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), constrained_layout=True)

    # Panel A: Median & Mean Center Error (mm)
    ax = axes[0, 0]
    for _gkey, pref, lbl, col, sty in groups:
        ys_med = [by_cond['N0_clean' if s == 'clean' else f'{pref}_{s}']['center_err_median_mm'] or 0.0 for s in sevs]
        ys_mean = [by_cond['N0_clean' if s == 'clean' else f'{pref}_{s}']['center_err_mean_mm'] or 0.0 for s in sevs]
        ax.plot(x, ys_mean, sty, color=col, linewidth=2.2, markersize=7, label=f'{lbl} (mean)')
        ax.plot(x, ys_med, ':', color=col, linewidth=1.4, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(['N0 Clean', 'Mild', 'Moderate', 'Hard'])
    ax.set_ylabel('Target Center Error (mm)')
    ax.set_title('A. Single-View Center Error vs Degradation (solid=mean, dot=median)', fontweight='bold')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: Post-Plan Top-1 Offline GT Pass Rate (%) & Recall@3 (%)
    ax = axes[0, 1]
    for _gkey, pref, lbl, col, sty in groups:
        ys_r1 = [100.0 * (by_cond['N0_clean' if s == 'clean' else f'{pref}_{s}']['top1_gt_pass_rate'] or 0.0) for s in sevs]
        ys_r3 = [100.0 * (by_cond['N0_clean' if s == 'clean' else f'{pref}_{s}']['post_plan_recall_at_3'] or 0.0) for s in sevs]
        ax.plot(x, ys_r1, sty, color=col, linewidth=2.2, markersize=7, label=f'{lbl} (Top-1 GT Pass)')
        ax.plot(x, ys_r3, ':', color=col, linewidth=1.4, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(['N0 Clean', 'Mild', 'Moderate', 'Hard'])
    ax.set_ylim(0, 108)
    ax.set_ylabel('Rate (%)')
    ax.set_title('B. Top-1 Offline GT Pass Rate (solid) & Post-Plan R@3 (dot)', fontweight='bold')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel C: Paired Good-View vs Bad-View Robustness Gap under N0 / N3
    ax = axes[1, 0]
    good_views = {'V_high_front', 'V_side_oblique', 'S_front_high'}
    bad_views = {'V_low_front', 'V_occ_front', 'S_front_low'}
    c_list = ['N0_clean', 'N3_mild', 'N3_moderate', 'N3_hard']
    xc = np.arange(len(c_list))
    w = 0.34
    g_rates, b_rates = [], []
    for cid in c_list:
        sub_g = [r for r in rows if r['condition_id'] == cid and r['viewpoint_name'] in good_views]
        sub_b = [r for r in rows if r['condition_id'] == cid and r['viewpoint_name'] in bad_views]
        g_rates.append(100.0 * sum(r['top1_gt_ok'] for r in sub_g) / max(1, len(sub_g)))
        b_rates.append(100.0 * sum(r['top1_gt_ok'] for r in sub_b) / max(1, len(sub_b)))
    ax.bar(xc - w / 2, g_rates, w, color='#10b981', label='Favorable Views (high/side)')
    ax.bar(xc + w / 2, b_rates, w, color='#f59e0b', label='Challenging Views (low/occ)')
    for i, (gr, br) in enumerate(zip(g_rates, b_rates)):
        ax.text(i - w / 2, gr + 1.8, f'{gr:.1f}%', ha='center', fontsize=8.5, fontweight='bold')
        ax.text(i + w / 2, br + 1.8, f'{br:.1f}%', ha='center', fontsize=8.5, fontweight='bold')
    ax.set_xticks(xc)
    ax.set_xticklabels(c_list)
    ax.set_ylim(0, 115)
    ax.set_ylabel('Top-1 Offline GT Pass Rate (%)')
    ax.set_title('C. Viewpoint Gap under Joint Degradation (Active Perception Motivation)', fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel D: Failure Mode Breakdown Across All 10 Conditions (Stacked Bar)
    ax = axes[1, 1]
    conds = list(ALL_M2B2_CONDITIONS)
    y = np.arange(len(conds))
    st_keys = [
        ('TOP1_GT_PASS',    'Top-1 Planned & GT Pass',    '#16a34a'),
        ('TOP1_GT_FAIL_FP', 'Planned but GT Fail (FP!)',  '#ef4444'),
        ('ONLINE_NO_PLAN',  'Online Safe Reject (NoPlan)','#f59e0b'),
        ('EST_FAIL',        'Explicit Geometry Est Fail', '#6366f1'),
    ]
    left = np.zeros(len(conds), dtype=float)
    for sk, slbl, scol in st_keys:
        vals = np.array([100.0 * by_cond[c]['status_counts'][sk] / max(1, by_cond[c]['n']) for c in conds])
        ax.barh(y, vals, left=left, color=scol, height=0.65, label=slbl)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(conds, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel('Share of Trials (%)')
    ax.set_title('D. Outcome Breakdown & Online False-Positive Risk (Ch.3 Target)', fontweight='bold')
    ax.legend(fontsize=7.8, loc='lower right')
    ax.grid(axis='x', alpha=0.25)

    fig.suptitle('M2B-2 Stage 1 (Exp03B-2): Parameterized Depth & Mask Degradation Matrix (17 Cached Views x Multi-Seed)', fontsize=13, fontweight='bold')
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='M2B-2 Stage 1: Pure-CPU paired sensor degradation offline matrix.')
    parser.add_argument('--cache-dir', type=Path,
                        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17')
    parser.add_argument('--rm4d', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 202, 303])
    parser.add_argument('--conditions', nargs='+', default=list(ALL_M2B2_CONDITIONS))
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03b_observed_grasp_candidates' / f'{ts}_m2b2_stage1_offline')
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_obs_cache(args.cache_dir)
    trial_names = [it['meta']['trial_name'] for it in items]

    # 预先一次性计算 7 个基础任务的独立离线真值参考可行性（所有退化条件共享同一真值参考）
    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=TABLE_H)
    q_home_nom = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)
    specs = {s.name: s for s in EXP03A_DEFAULT_OBJECTS}
    gt_vals = {
        sm: UsdCollisionValidator.from_offline_cache(
            build_scene_collision_shapes(MultiObjectTableSceneCfg(shelf_clearance_m=0.35 if sm == 'shelf35' else None))
        )
        for sm in ('tabletop', 'shelf35')
    }
    task_gt_feas_map: dict[str, bool] = {}
    for it in items:
        tid = it['meta']['task_id']
        if tid in task_gt_feas_map:
            continue
        f_ok, n_ref = check_task_offline_gt_feasible(
            gt_target_spec=specs[it['meta']['object_name']],
            gt_target_pos=it['gt_target_pos'],
            gt_target_quat=it['gt_target_quat'],
            gt_validator=gt_vals[it['meta']['scene_mode']],
            gt_scene_poses=it['gt_scene_poses'],
            planner=planner,
            rm4d=rm4d,
            q_home=q_home_nom,
            base_pose=it['base_pose'],
            retract_mode=it['meta']['retract_mode'],
            table_height_m=TABLE_H,
            shelf_front_edge_x=SHELF_FRONT_X,
        )
        task_gt_feas_map[tid] = bool(f_ok)
        print(f'  [GT REF] task={tid:12s} ({it["meta"]["scene_mode"]:8s}) -> gt_feasible={f_ok} (ref_grasps={n_ref})', flush=True)

    # 构造严格配对任务列表（N0_clean 仅跑 1 种子，其余退化条件均跑全部 seeds）
    jobs: list[tuple[str, int, str]] = []
    for cid in args.conditions:
        seed_list = [args.seeds[0]] if cid == 'N0_clean' else list(args.seeds)
        for sd in seed_list:
            for tn in trial_names:
                jobs.append((cid, int(sd), tn))

    print(
        f'[M2B-2 STAGE 1] Running {len(jobs)} pure-CPU offline jobs '
        f'({len(args.conditions)} conditions x {len(trial_names)} cached views, seeds={args.seeds}, workers={args.workers})...',
        flush=True,
    )

    if args.workers <= 1:
        _init_worker(str(args.cache_dir), str(args.rm4d), args.k_plan, task_gt_feas_map)
        rows = [_run_one_job(j) for j in jobs]
    else:
        with Pool(
            processes=args.workers,
            initializer=_init_worker,
            initargs=(str(args.cache_dir), str(args.rm4d), args.k_plan, task_gt_feas_map),
        ) as pool:
            rows = []
            for idx, r in enumerate(pool.imap_unordered(_run_one_job, jobs, chunksize=2), 1):
                rows.append(r)
                if idx % 51 == 0 or idx == len(jobs):
                    print(f'  [PROGRESS] {idx:3d}/{len(jobs)} done ({time.perf_counter()-t0:.1f}s)', flush=True)

    # 保持稳定确定性排序
    cond_order = {c: i for i, c in enumerate(args.conditions)}
    trial_order = {t: i for i, t in enumerate(trial_names)}
    rows.sort(key=lambda r: (cond_order.get(r['condition_id'], 99), r['seed'], trial_order.get(r['trial_name'], 99)))

    by_condition = {c: _summarize_condition([r for r in rows if r['condition_id'] == c]) for c in args.conditions}
    by_condition_scene = {}
    for c in args.conditions:
        by_condition_scene[c] = {
            sm: _summarize_condition([r for r in rows if r['condition_id'] == c and r['scene_mode'] == sm])
            for sm in ('tabletop', 'shelf35')
        }

    # 按视角大类汇总（验证噪声是否拉大优/劣视角差距）
    good_views = {'V_high_front', 'V_side_oblique', 'S_front_high'}
    by_condition_viewtier = {}
    for c in args.conditions:
        by_condition_viewtier[c] = dict(
            favorable_views=_summarize_condition([r for r in rows if r['condition_id'] == c and r['viewpoint_name'] in good_views]),
            challenging_views=_summarize_condition([r for r in rows if r['condition_id'] == c and r['viewpoint_name'] not in good_views]),
        )

    # 输出 CSV 逐条明细分表，便于独立统计复核
    csv_path = out_dir / 'm2b2_stage1_trials.csv'
    fieldnames = [
        'condition_id', 'noise_group', 'severity', 'seed', 'trial_name', 'task_id', 'scene_mode',
        'object_name', 'viewpoint_name', 'target_iou', 'depth_drop_ratio', 'frame_bias_mm',
        'est_valid', 'est_failure_reason', 'center_err_mm', 'width_err_mm', 'center_unc_mm', 'geometry_uncertain',
        'num_planned', 'num_planning_feasible', 'l2_rej', 'l3_rej', 'l4_rej',
        'pre_r1', 'post_r1', 'post_r3', 'post_r5', 'top1_planned', 'top1_gt_ok', 'top1_fp',
        'offline_status', 'top1_gt_reason', 'selected_label', 'selected_open_mm', 'selected_palm_gap_mm',
    ]
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(dict(
                condition_id=r['condition_id'],
                noise_group=r['noise_group'],
                severity=r['severity'],
                seed=r['seed'],
                trial_name=r['trial_name'],
                task_id=r['task_id'],
                scene_mode=r['scene_mode'],
                object_name=r['object_name'],
                viewpoint_name=r['viewpoint_name'],
                target_iou=r['degradation']['target_iou'],
                depth_drop_ratio=r['degradation']['valid_drop_ratio'],
                frame_bias_mm=r['degradation']['frame_bias_mm'],
                est_valid=r['estimate']['valid'],
                est_failure_reason=r['estimate']['failure_reason'],
                center_err_mm=r['estimation_errors']['center_err_mm'],
                width_err_mm=r['estimation_errors']['width_err_mm'],
                center_unc_mm=round(r['estimate']['center_uncertainty_m'] * 1000.0, 2),
                geometry_uncertain=r['estimate']['geometry_uncertain'],
                num_planned=r['num_planned'],
                num_planning_feasible=r['num_planning_feasible'],
                l2_rej=r['num_l2_ik_rejected'],
                l3_rej=r['num_l3_collision_rejected'],
                l4_rej=r['num_l4_collision_rejected'],
                pre_r1=int(r['offline_gt_pre_plan_recall_at_1']),
                post_r1=int(r['offline_gt_recall_at_1']),
                post_r3=int(r['offline_gt_recall_at_3']),
                post_r5=int(r['offline_gt_recall_at_5']),
                top1_planned=int(r['online_planning_has_solution']),
                top1_gt_ok=int(r['top1_gt_ok']),
                top1_fp=int(r['top1_false_positive']),
                offline_status=r['offline_status'],
                top1_gt_reason=r['top1_gt_reason'],
                selected_label=r['selected_label'],
                selected_open_mm=r['selected_pregrasp_opening_mm'],
                selected_palm_gap_mm=r['selected_palm_gap_mm'],
            ))

    summary = dict(
        timestamp=ts,
        experiment='M2B-2 Stage 1 (Parameterized Sensor Depth Noise & 2D Mask Degradation Offline Matrix)',
        cache_dir=str(args.cache_dir),
        seeds=list(args.seeds),
        conditions=list(args.conditions),
        k_plan_budget=args.k_plan,
        total_jobs=len(rows),
        wall_time_s=round(time.perf_counter() - t0, 1),
        by_condition=by_condition,
        by_condition_scene=by_condition_scene,
        by_condition_viewtier=by_condition_viewtier,
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    _save_degradation_figure(by_condition, rows, out_dir / 'fig1_exp03b2_offline_degradation.png')

    print('\n=== M2B-2 STAGE 1 OFFLINE DEGRADATION SUMMARY ===', flush=True)
    print(f'{"Condition":13s} | {"n":>3s} | {"mIoU":>5s} | {"EstOK":>5s} | {"PlanCov":>7s} | {"CandPass":>8s} | {"c_err(m/med)":>12s} | {"w_err":>5s} | {"PreR1":>5s} | {"Top1GT":>6s} | {"FP|Plan":>7s} | {"Status(Pass/FP/NoP/EstF)"}', flush=True)
    for cid in args.conditions:
        m = by_condition[cid]
        sc = m['status_counts']
        fp_s = f'{m["top1_false_positive_rate_given_planned"]*100:5.1f}%' if m['top1_false_positive_rate_given_planned'] is not None else '  None'
        ce_s = f'{m["center_err_mean_mm"]:4.1f}/{m["center_err_median_mm"]:4.1f}mm' if m['center_err_mean_mm'] is not None else '      None'
        we_s = f'{m["width_err_mean_mm"]:4.1f}' if m['width_err_mean_mm'] is not None else 'None'
        print(
            f'{cid:13s} | {m["n"]:3d} | {m["mean_target_mask_iou"]:5.3f} | {m["estimate_valid_rate"]*100:4.0f}% | '
            f'{m["trial_planning_coverage"]:>7s} | {m["candidate_planning_pass_rate"]*100:7.1f}% | {ce_s:>12s} | {we_s:>5s} | '
            f'{(m["pre_plan_recall_at_1"] or 0)*100:4.0f}% | {m["top1_gt_pass_rate"]*100:5.1f}% | {fp_s:>7s} | '
            f'{sc["TOP1_GT_PASS"]:2d}/{sc["TOP1_GT_FAIL_FP"]:2d}/{sc["ONLINE_NO_PLAN"]:2d}/{sc["EST_FAIL"]:2d}',
            flush=True,
        )
    print(f'\n[M2B-2 STAGE 1 DONE] wall={summary["wall_time_s"]}s | outputs={out_dir}', flush=True)


if __name__ == '__main__':
    main()
