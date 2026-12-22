"""任务 2B：在第一批 10 组 obs_replay_v1（1v & 2v）上同帧、同规划后端对照 A / C / VGN 官方预训练模型。

严格隔离：
- VGN 在线流程严禁读取三维真值、资产 ID 或几何拟合（显式设 `obs_vgn.est_geometry = None`），
  全程走纯观测深度 TSDF + 纯在线目标点云关联 + 统一 `GripperFrameAdapter` + 统一 Stage 2 碰撞审计
  + 纯在线目标点云 AABB `held_spec` 代理 + 同预算 `K=16` `GraspPlanner6D`；
- 分别报告：
  1) `VGN_official`（原仓默认 `threshold=0.90, max_width=70 mm`，原生质量分排序、无 RM4D 过滤）
  2) `VGN_cal50`（校准 `threshold=0.50, max_width=80 mm`，原生质量分排序、无 RM4D 过滤；另单列叠加 RM4D 排序）
- 重点分析 `C05–C08`（025_mug 朝侧/朝背）是否生成局部杯沿/把手抓姿、`C03–C04` 长盒、`C09/C10` 遮挡与邻物误抓。

运行方式：
    PYTHONPATH="$PWD" "$HOME/miniconda3/envs/env_curobo/bin/python" -Bu \
    launch/experiments/exp05_vgn/run_task2b_vgn_vs_ac_replay.py
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.observation_replay import (
    build_fusion_and_obs_from_replay,
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
from mobile_manipulator.perception.vgn_grasp_generator import (
    DEFAULT_VGN_WEIGHTS_PATH,
    VGNPretrainedGraspGenerator,
    build_tsdf_from_saved_views,
)
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D


DATASET_DIR = ROOT / 'generated' / 'experiments' / 'exp04_batch1_diag' / 'obs_replay_v1'
OUT_DIR = ROOT / 'generated' / 'experiments' / 'exp05_vgn'


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('ComfortRM4D .npz not found')
    return cands[0]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _classify_mug_grasp_region(gc_w: np.ndarray, width_m: float, gt_pos_w: np.ndarray) -> str:
    """事后离线归类 025_mug 抓姿类型（仅用于报告分析，严禁流入在线）。"""
    rel = np.asarray(gc_w, dtype=np.float64) - np.asarray(gt_pos_w, dtype=np.float64)
    r_xy = float(math.hypot(rel[0], rel[1]))
    if width_m < 0.035 and rel[2] > 0.010 and 0.020 <= r_xy <= 0.055:
        return 'local_rim_wall'
    if width_m < 0.035 and r_xy > 0.048:
        return 'local_handle_region'
    if width_m >= 0.065:
        return 'whole_body_span'
    return f'local_other(r={r_xy*1000:.0f}mm,z={rel[2]*1000:+.0f}mm,w={width_m*1000:.0f}mm)'


def _eval_v2_posthoc(grasp, flipped_180: bool, offline_gt, sc_cfg) -> dict[str, Any]:
    gt_target_spec = sc_cfg.spec(offline_gt.target_object)
    static_boxes = sc_cfg.static_box_specs()
    gt_neighbors = []
    for nm, ninfo in offline_gt.neighbor_objects.items():
        gt_neighbors.append((
            sc_cfg.spec(nm),
            np.asarray(ninfo['pos_w'], dtype=np.float64),
            np.asarray(ninfo['quat_wxyz'], dtype=np.float64),
        ))
    v2r = evaluate_candidate_compound_geom(
        grasp,
        target_spec=gt_target_spec,
        target_pos_w=offline_gt.gt_target_pos,
        target_quat_wxyz=offline_gt.gt_target_quat,
        neighbor_specs_and_poses=gt_neighbors,
        static_box_specs=static_boxes,
        flipped_180=bool(flipped_180),
    )
    out = dict(
        offline_v2_ok=bool(v2r.geom_eval_v2_ok),
        offline_v2_reasons=list(v2r.geom_eval_v2_reasons),
        offline_v2_f_target_mm=v2r.finger_vs_target_approach_clearance_mm,
        offline_v2_p_target_mm=v2r.palm_vs_target_clearance_mm,
        offline_v2_f_neigh_mm=v2r.finger_vs_neighbor_approach_clearance_mm,
        offline_v2_ext_neigh_mm=v2r.held_extract_neighbor_clearance_mm,
        offline_v2_ext_shelf_mm=v2r.held_extract_shelf_clearance_mm,
    )
    if offline_gt.target_object == 'ycb_025_mug':
        out['mug_region'] = _classify_mug_grasp_region(
            np.asarray(grasp.grasp_center_w), grasp.grasp_width_m, offline_gt.gt_target_pos
        )
    return out


def _summarize_planned_item(item, offline_gt, sc_cfg) -> dict[str, Any]:
    g = item.adapted.grasp
    md = item.adapted.proposal.metadata
    rec = dict(
        candidate_id=item.adapted.proposal.candidate_id,
        source_method=item.adapted.proposal.source_method,
        pre_rank=item.pre_rank,
        raw_quality_score=round(float(item.adapted.proposal.raw_quality_score or 0.0), 5),
        vgn_raw_rank=md.get('vgn_raw_rank'),
        grasp_mode=md.get('grasp_mode'),
        pitch_deg=md.get('pitch_deg'),
        azimuth_deg=md.get('azimuth_deg'),
        palm_gap_mm=item.palm_gap_mm,
        grasp_width_mm=round(float(g.grasp_width_m) * 1000.0, 2),
        preopen_mm=round(float(g.resolved_pregrasp_opening_m()) * 1000.0, 2),
        tcp_offset_z_m=round(float(g.tcp_offset_z_m), 5),
        extract_clear_x_m=round(float(g.extract_clear_x_m), 4),
        min_joint_margin_deg=round(float(item.plan.min_joint_margin_deg), 2),
        flipped_180=bool(item.plan.flipped_180),
        held_object_checked=bool(item.plan.held_object_checked),
        held_object_proxy_source=str(item.plan.held_object_proxy_source),
        grasp_center_w=[round(float(v), 5) for v in g.grasp_center_w],
        approach_dir_w=[round(float(v), 5) for v in g.approach_dir_w],
        closing_axis_w=[round(float(v), 5) for v in g.closing_axis_w],
    )
    if offline_gt is not None and sc_cfg is not None:
        rec.update(_eval_v2_posthoc(g, bool(item.plan.flipped_180), offline_gt, sc_cfg))
    return rec


def _make_diagnostic_figure(fig_data: list[dict[str, Any]], out_png: Path) -> None:
    """绘制代表用例的 VGN TSDF 切片与原始/目标关联/适配抓姿叠图。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(fig_data)
    if n == 0:
        return
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), dpi=140)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, fd in zip(axes_arr, fig_data):
        t_pts = fd['target_pts']
        o_pts = fd['obs_pts']
        if len(o_pts) > 0:
            ax.scatter(o_pts[::4, 0], o_pts[::4, 2], s=2, c='#888888', alpha=0.45, label='Obs pts')
        if len(t_pts) > 0:
            ax.scatter(t_pts[::2, 0], t_pts[::2, 2], s=3, c='#1f77b4', alpha=0.65, label='Target pts')

        # TSDF 30cm 立方体边界
        ox, oy, oz = fd['tsdf_origin_w']
        rect = plt.Rectangle((ox, oz), 0.30, 0.30, fill=False, edgecolor='#ff7f0e', linestyle='--', linewidth=1.2, label='TSDF 30cm')
        ax.add_patch(rect)
        ax.axhline(fd['floor_z_m'], color='#333333', linewidth=1.0, linestyle=':')
        if fd['is_shelf']:
            ax.axhline(fd['floor_z_m'] + 0.35, color='#aa2222', linewidth=1.0, linestyle=':')
            ax.axvline(0.90, color='#aa2222', linewidth=0.9, linestyle='-.')

        # 原始未关联 VGN 抓姿（灰色）
        for p in fd['non_target_raw'][:12]:
            gc = p['gc']
            app = p['app']
            ax.plot([gc[0] - 0.04 * app[0], gc[0]], [gc[2] - 0.04 * app[2], gc[2]], color='#bbbbbb', linewidth=0.9)
        # 目标关联 VGN 抓姿（橙色）
        for p in fd['target_assoc'][:12]:
            gc = p['gc']
            app = p['app']
            ax.plot([gc[0] - 0.04 * app[0], gc[0]], [gc[2] - 0.04 * app[2], gc[2]], color='#ff8c00', linewidth=1.3, alpha=0.8)
            ax.scatter([gc[0]], [gc[2]], s=18, c='#ff8c00', marker='o')
        # 规划可行 VGN 抓姿（绿色粗箭头）
        for p in fd['planned_feas'][:5]:
            gc = p['gc']
            app = p['app']
            ax.annotate(
                '', xy=(gc[0], gc[2]), xytext=(gc[0] - 0.055 * app[0], gc[2] - 0.055 * app[2]),
                arrowprops=dict(arrowstyle='->', color='#00aa44', lw=2.2),
            )
            ax.scatter([gc[0]], [gc[2]], s=36, c='#00aa44', marker='*', zorder=6)

        ax.set_title(
            f"{fd['short_id']} ({fd['n_views']}v)\n"
            f"qMax={fd['qmax']:.2f} raw={fd['n_raw']} tgt={fd['n_tgt']} feas={fd['n_feas']}",
            fontsize=9,
        )
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Z (m)', fontsize=8)
        ax.set_xlim(ox - 0.05, ox + 0.35)
        ax.set_ylim(oz - 0.02, oz + 0.42)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.25)

    for ax in axes_arr[n:]:
        ax.axis('off')
    axes_arr[0].legend(fontsize=7, loc='upper left')
    fig.suptitle('VGN Pretrained (cal th=0.50, 80mm) on obs_replay_v1 (X-Z Side Projection)', fontsize=11, fontweight='bold')
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    t_all0 = time.perf_counter()
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))
    adapter = GripperFrameAdapter()
    gen_a = make_grasp_generator('centered_analytical')
    gen_c = make_grasp_generator('offcenter_analytical')
    vgn_gen = VGNPretrainedGraspGenerator(
        weights_path=DEFAULT_VGN_WEIGHTS_PATH,
        device='cuda',
        qual_threshold=0.90,
        max_width_m=0.070,
    )
    # 一次 GPU 预热避免首帧 CUDA 上下文初始化污染计时
    dummy_grid = torch.zeros((1, 1, 40, 40, 40), device=vgn_gen.device, dtype=torch.float32)
    with torch.no_grad():
        vgn_gen.net(dummy_grid)
    if vgn_gen.device.type == 'cuda':
        torch.cuda.synchronize()

    case_dirs = sorted(p for p in DATASET_DIR.iterdir() if p.is_dir() and (p / 'online_meta.json').exists())
    scene_cfg_cache: dict[str, Any] = {}
    all_runs: dict[str, dict[str, Any]] = {}
    selected_for_2c: dict[str, Any] = {}
    fig_data_2v: list[dict[str, Any]] = []
    fig_cases = {
        'C01_table_simple_box',
        'C02_shelf_simple_box',
        'C04_shelf_pudding_long_x',
        'C05_table_mug_handle_side',
        'C06_shelf_mug_handle_side',
        'C08_shelf_mug_handle_back',
        'C09_shelf_pudding_sight_neighbor',
        'C10_shelf_pudding_corridor_neighbor',
    }

    print('=' * 92)
    print(f'Task 2B: A vs C vs VGN Pretrained on 10 obs_replay_v1 cases (1v & 2v, K=16, Self Planner)')
    print(f'VGN src={vgn_gen.vgn_src_file} | weights={vgn_gen.weights_path} | device={vgn_gen.device}')
    print('=' * 92)

    for n_views in (1, 2):
        v_key = f'{n_views}v'
        all_runs[v_key] = {}
        print(f'\n--- Mode: {v_key} ---', flush=True)
        for cdir in case_dirs:
            online_case = load_online_observation_case(cdir, max_views=n_views)
            offline_gt = load_offline_gt_case(cdir)
            if online_case.scene_name not in scene_cfg_cache:
                scene_cfg_cache[online_case.scene_name] = get_scene_cfg(online_case.scene_name)
            sc_cfg = scene_cfg_cache[online_case.scene_name]

            built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
            obs_ac = built['obs']
            # VGN 走纯点云/TSDF 路径，显式禁用图元几何拟合 (est_geometry=None)！
            obs_vgn = replace(obs_ac, est_geometry=None)
            online_val = built['online_validator']
            planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)

            # 1) A & C 基线（同 Batch 1 严格对齐：RM4D > 0.05, K=16）
            ac_res = {}
            for m_name, gen_obj in (('A_centered', gen_a), ('C_offcenter', gen_c)):
                tg0 = time.perf_counter()
                props = gen_obj.generate(obs_ac)
                gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
                ev = evaluate_proposals_four_stages(
                    props, obs_ac, adapter=adapter, planner=planner, validator=online_val,
                    q_plan_start=online_case.q_start_canon, k_plan_budget=16,
                    rm4d=rm4d, rm4d_min_threshold=0.05, use_method_raw_score_order=True,
                    enable_online_gripper_target_check=True, require_held_object_check=True, check_closing_sweep=True,
                )
                top = _summarize_planned_item(ev.planned_feasible[0], offline_gt, sc_cfg) if ev.planned_feasible else None
                ac_res[m_name] = dict(
                    n_raw=ev.n_stage1_raw_proposals,
                    n_l1=ev.n_stage2_l1_pass,
                    n_prefilter=ev.n_stage2_prefilter_pass,
                    n_entered=ev.n_stage3_entered_plan,
                    n_feasible=ev.n_stage3_plan_feasible,
                    n_v2_ok_among_feas=sum(1 for it in ev.planned_feasible if _eval_v2_posthoc(it.adapted.grasp, it.plan.flipped_180, offline_gt, sc_cfg)['offline_v2_ok']),
                    timings_ms=dict(gen_ms=gen_ms, **ev.timings_ms),
                    top_feasible=top,
                )

            # 2) VGN 官方默认 (th=0.90, max_w=70mm) 与 校准门槛 (th=0.50, max_w=80mm) —— 保持模型原生排序，不强制 RM4D！
            vgn_variants = {}
            for v_label, q_th, w_max, use_rm4d_filter in (
                ('VGN_official_th90_w70', 0.90, 0.070, False),
                ('VGN_cal_th50_w80', 0.50, 0.080, False),
                ('VGN_cal_th50_w80_rm4d', 0.50, 0.080, True),
            ):
                rep = vgn_gen.infer_from_saved_views(
                    online_case.views, obs_vgn,
                    qual_threshold=q_th, max_width_m=w_max,
                )
                # 同步记录：纯原生（不做目标关联）vs 目标关联后 两个层级
                ev = evaluate_proposals_four_stages(
                    rep.target_proposals_world,
                    obs_vgn,
                    adapter=adapter,
                    planner=planner,
                    validator=online_val,
                    q_plan_start=online_case.q_start_canon,
                    k_plan_budget=16,
                    rm4d=(rm4d if use_rm4d_filter else None),
                    rm4d_min_threshold=(0.05 if use_rm4d_filter else None),
                    use_method_raw_score_order=True,
                    enable_online_gripper_target_check=True,
                    require_held_object_check=True,
                    check_closing_sweep=True,
                )
                # 统计全部规划可行解的离线 v2 情况，并额外检查前 5 个目标关联候选的离线 mug 区域与 v2（即使规划失败也能看出 VGN 抓哪）
                feas_summaries = [_summarize_planned_item(it, offline_gt, sc_cfg) for it in ev.planned_feasible]
                n_v2_ok = sum(1 for x in feas_summaries if x.get('offline_v2_ok'))

                # 额外事后分析：前 5 个目标关联原始提案在适配后的分布（便于诊断失败原因）
                adapted_top5_diag = []
                for pr in rep.target_proposals_world[:5]:
                    ad = adapter.adapt(pr, obs_vgn, planner=planner)
                    row_d = dict(
                        cid=pr.candidate_id,
                        score=pr.metadata['vgn_score'],
                        width_mm=round(pr.predicted_width_m * 1000.0, 1),
                        pitch_deg=pr.metadata['pitch_deg'],
                        az_deg=pr.metadata['azimuth_deg'],
                        l1_ok=ad.l1_ok,
                        l1_reason=ad.l1_reason,
                    )
                    if ad.grasp is not None and offline_gt.target_object == 'ycb_025_mug':
                        row_d['mug_region'] = _classify_mug_grasp_region(
                            np.asarray(ad.grasp.grasp_center_w), ad.grasp.grasp_width_m, offline_gt.gt_target_pos
                        )
                    adapted_top5_diag.append(row_d)

                vgn_variants[v_label] = dict(
                    qual_threshold=q_th,
                    max_width_mm=round(w_max * 1000.0, 1),
                    rm4d_filter_used=use_rm4d_filter,
                    qual_vol_max=rep.qual_vol_max,
                    qual_vol_p99=rep.qual_vol_p99,
                    tsdf_meta=rep.tsdf_meta,
                    n_stage1a_raw_scene=rep.n_raw_grasps,
                    n_stage1b_target_associated=rep.n_target_associated,
                    n_rejected_non_target=rep.n_rejected_non_target,
                    n_stage2_adapted_ok=ev.n_stage2_adapted_ok,
                    n_stage2_l1_pass=ev.n_stage2_l1_pass,
                    n_stage2_col_and_prefilter_pass=ev.n_stage2_prefilter_pass,
                    n_stage3_entered_plan=ev.n_stage3_entered_plan,
                    n_stage3_plan_feasible=ev.n_stage3_plan_feasible,
                    n_stage3_offline_v2_ok=n_v2_ok,
                    stage2_reject_reasons=ev.stage2_reject_reasons,
                    stage3_failure_stages=ev.stage3_failure_stages,
                    held_object_checked=ev.held_object_checked,
                    held_object_proxy_source=ev.held_object_proxy_source,
                    timings_ms=dict(**rep.timings_ms, **ev.timings_ms),
                    raw_preview_top5=rep.raw_preview_top5,
                    target_adapted_top5_diag=adapted_top5_diag,
                    top_feasible=(feas_summaries[0] if feas_summaries else None),
                    all_feasible_top3=feas_summaries[:3],
                )

                # 为 2C 与可视化保存 2v 的 VGN_cal_th50_w80 详细结果
                if n_views == 2 and v_label == 'VGN_cal_th50_w80':
                    if ev.planned_feasible:
                        # 保存 top-1 可行 + 首个 offline_v2_ok（若不同，仅供离线诊断记录，在线选择永远按 top-1！）
                        top_it = ev.planned_feasible[0]
                        selected_for_2c[online_case.case_id] = dict(
                            case_id=online_case.case_id,
                            n_views=2,
                            vgn_variant=v_label,
                            top1_proposal=dict(
                                candidate_id=top_it.adapted.proposal.candidate_id,
                                raw_quality_score=top_it.adapted.proposal.raw_quality_score,
                                grasp_center_w=list(top_it.adapted.grasp.grasp_center_w),
                                approach_dir_w=list(top_it.adapted.grasp.approach_dir_w),
                                closing_axis_w=list(top_it.adapted.grasp.closing_axis_w),
                                grasp_width_m=top_it.adapted.grasp.grasp_width_m,
                                pregrasp_opening_m=top_it.adapted.grasp.resolved_pregrasp_opening_m(),
                                tcp_offset_z_m=top_it.adapted.grasp.tcp_offset_z_m,
                                extract_clear_x_m=top_it.adapted.grasp.extract_clear_x_m,
                                allowed_flips=list(top_it.online_collision_audit.get('allowed_flips', (False, True))),
                                self_plan_flipped_180=bool(top_it.plan.flipped_180),
                                offline_v2=feas_summaries[0].get('offline_v2_ok'),
                                mug_region=feas_summaries[0].get('mug_region'),
                            ),
                        )
                    if online_case.case_id in fig_cases:
                        fig_data_2v.append(dict(
                            short_id=online_case.case_id[:16],
                            n_views=n_views,
                            is_shelf=('shelf' in online_case.case_id),
                            floor_z_m=online_case.floor_z_m,
                            tsdf_origin_w=rep.tsdf_meta['tsdf_origin_w'],
                            target_pts=obs_vgn.target_points_w,
                            obs_pts=obs_vgn.obstacle_points_w,
                            qmax=rep.qual_vol_max,
                            n_raw=rep.n_raw_grasps,
                            n_tgt=rep.n_target_associated,
                            n_feas=ev.n_stage3_plan_feasible,
                            non_target_raw=[
                                {'gc': p.metadata['vgn_est_grasp_center_w'], 'app': list(p.approach_dir)}
                                for p in rep.raw_proposals_world if not p.metadata['target_associated']
                            ],
                            target_assoc=[
                                {'gc': p.metadata['vgn_est_grasp_center_w'], 'app': list(p.approach_dir)}
                                for p in rep.target_proposals_world
                            ],
                            planned_feas=[
                                {'gc': list(it.adapted.grasp.grasp_center_w), 'app': list(it.adapted.grasp.approach_dir_w)}
                                for it in ev.planned_feasible
                            ],
                        ))

            all_runs[v_key][online_case.case_id] = dict(
                case_id=online_case.case_id,
                target_object_offline_gt=offline_gt.target_object,
                n_views=n_views,
                A_centered=ac_res['A_centered'],
                C_offcenter=ac_res['C_offcenter'],
                **vgn_variants,
            )

            vo = vgn_variants['VGN_official_th90_w70']
            vc = vgn_variants['VGN_cal_th50_w80']
            print(
                f"  {online_case.case_id:38s} | A={ac_res['A_centered']['n_feasible']:2d} C={ac_res['C_offcenter']['n_feasible']:2d} | "
                f"VGN90: qM={vo['qual_vol_max']:.2f} raw={vo['n_stage1a_raw_scene']:2d} tgt={vo['n_stage1b_target_associated']:2d} "
                f"s2={vo['n_stage2_col_and_prefilter_pass']:2d} feas={vo['n_stage3_plan_feasible']:2d}(v2={vo['n_stage3_offline_v2_ok']}) | "
                f"VGN50: raw={vc['n_stage1a_raw_scene']:2d} tgt={vc['n_stage1b_target_associated']:2d} "
                f"s2={vc['n_stage2_col_and_prefilter_pass']:2d} feas={vc['n_stage3_plan_feasible']:2d}(v2={vc['n_stage3_offline_v2_ok']}) "
                f"[{vc['timings_ms']['total_gen_ms']:5.1f}+{vc['timings_ms']['plan_ms']:6.1f}ms]",
                flush=True,
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / 'figures' / 'fig1_vgn_tsdf_and_grasps_overview.png'
    _make_diagnostic_figure(fig_data_2v, fig_path)

    summary = dict(
        vgn_source_path=str(vgn_gen.vgn_src_file),
        vgn_commit='d7af0622433f52ae88ebe81533f12b46b33e951a',
        vgn_code_license='BSD-3-Clause',
        vgn_weights_path=str(vgn_gen.weights_path),
        vgn_weights_sha256=_sha256(vgn_gen.weights_path),
        device=str(vgn_gen.device),
        wall_total_s=round(time.perf_counter() - t_all0, 2),
        runs=all_runs,
    )
    out_summary = OUT_DIR / 'task2b_vgn_vs_ac_summary.json'
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    out_sel = OUT_DIR / 'task2b_vgn_selected_candidates.json'
    out_sel.write_text(json.dumps(selected_for_2c, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f'\n[DONE] Task 2B completed in {summary["wall_total_s"]} s')
    print(f'       Summary    -> {out_summary}')
    print(f'       Candidates -> {out_sel}')
    print(f'       Figure     -> {fig_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
