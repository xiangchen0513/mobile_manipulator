"""M2C 纯 CPU 离线多视角融合消融脚本（复用 m2c_obs_cache 原始多视角缓存）。

定量对比（严格控制同场景、同底盘、同 q_home、同 K=16 规划预算）：
1. 视角数递进对比：1-View vs 2-View vs 3-View 静止底盘 FK 融合；
2. 感知条件对比：N0_clean（理想深度+掩膜）与 N3_moderate（3 种子联合深度噪声+掩膜退化）；
3. 输出核心科学指标：
   - 目标检出与 target_found=False 续观找回率；
   - 目标中心误差 / 宽度误差（mm）；
   - 目标局部 3D 栅格未知空间比例（mv_local_unknown_ratio）下降幅度；
   - 隐藏障碍发现率（S5）与单视角假阳性规划抑制；
   - Top-1 离线真值复核通过率（1-View vs 2-View vs 3-View）。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import (
    compute_estimation_errors,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.multiview_fusion import (
    MultiViewSceneFusion,
    generate_and_plan_multiview_candidates,
)
from mobile_manipulator.perception.segmenter import SegmentationResult
from mobile_manipulator.perception.sensor_degradation import apply_sensor_degradation
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
)


def _load_scenario_cache(sc_dir: Path) -> dict:
    meta = json.loads((sc_dir / 'meta.json').read_text(encoding='utf-8'))
    gt_npz = np.load(sc_dir / 'scenario_gt.npz', allow_pickle=False)
    names = [str(x) for x in gt_npz['gt_scene_body_names'].tolist()]
    mats = gt_npz['gt_scene_body_poses'].astype(np.float64)
    gt_scene_poses = {k: mats[i] for i, k in enumerate(names)}
    views = []
    for vf in meta['views']:
        d = np.load(sc_dir / vf['file'], allow_pickle=False)
        frame = SimpleNamespace(
            rgb=d['rgb'],
            depth_m=d['depth_m'].astype(np.float32),
            valid_depth=d['valid_depth'].astype(bool),
            K=d['K'].astype(np.float64),
            T_world_optical=d['T_world_optical'].astype(np.float64),
        )
        views.append(dict(
            view_name=vf['view_name'],
            frame=frame,
            oracle_target_mask=d['oracle_target_mask'].astype(bool),
            oracle_obstacle_mask=d['oracle_obstacle_mask'].astype(bool),
        ))
    return dict(
        meta=meta,
        views=views,
        base_pose=tuple(float(v) for v in gt_npz['base_pose'].tolist()),
        q_start_canon=gt_npz['q_start_canon'].astype(np.float64),
        gt_target_pos=gt_npz['gt_target_pos'].astype(np.float64),
        gt_target_quat=gt_npz['gt_target_quat'].astype(np.float64),
        gt_scene_poses=gt_scene_poses,
    )


def main():
    parser = argparse.ArgumentParser(description='M2C offline paired 1-View vs 2-View vs 3-View ablation under clean & noisy RGB-D')
    parser.add_argument(
        '--cache-dir', type=Path,
        default=ROOT / 'generated/experiments/exp03c_occlusion_fusion_maps/m2c_obs_cache',
    )
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--conditions', nargs='+', default=['N0_clean', 'N3_moderate'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 202, 303])
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--min-target-pixels', type=int, default=100)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03c_occlusion_fusion_maps' / f'{ts}_m2c_offline_multiview_ablation')
    out_dir.mkdir(parents=True, exist_ok=True)

    sc_dirs = sorted(p for p in args.cache_dir.iterdir() if p.is_dir() and (p / 'meta.json').exists())
    if not sc_dirs:
        raise RuntimeError(f'No cached M2C scenarios found in {args.cache_dir}')
    scenarios = [_load_scenario_cache(d) for d in sc_dirs]

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=0.50)

    scene_assets = {}
    for sc in scenarios:
        sn = sc['meta']['scene_name']
        if sn not in scene_assets:
            cfg = get_scene_cfg(sn)
            scene_assets[sn] = (
                cfg,
                build_static_fixture_shapes(cfg),
                UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(cfg)),
            )

    all_rows: list[dict] = []
    for cond in args.conditions:
        cond_seeds = [101] if cond == 'N0_clean' else list(args.seeds)
        for seed in cond_seeds:
            for sc in scenarios:
                meta = sc['meta']
                sn = meta['scene_name']
                cfg, static_shapes, gt_validator = scene_assets[sn]
                gt_spec = cfg.spec(meta['target_object'])
                tf = TaskFrame.identity()
                prov = IdealSimBasePoseProvider(static_base_pose_world=sc['base_pose'], task_frame=tf)
                fusion = MultiViewSceneFusion(
                    pose_provider=prov,
                    static_fixture_shapes=static_shapes,
                    rm4d=rm4d,
                    floor_z_m=cfg.shelf_floor_height,
                    shelf_clearance_m=cfg.shelf_clearance_m,
                    shelf_front_edge_x=cfg.shelf_front_edge_x,
                )

                for vi, vd in enumerate(sc['views']):
                    deg_frame, d_t, d_o, _ = apply_sensor_degradation(
                        vd['frame'],
                        vd['oracle_target_mask'],
                        vd['oracle_obstacle_mask'],
                        condition_id=cond,
                        seed=int(seed),
                        trial_name=f'{meta["scenario_id"]}_v{vi}',
                    )
                    t_px = int(d_t.sum())
                    found = bool(t_px >= int(args.min_target_pixels))
                    if not found:
                        d_t = np.zeros_like(d_t, dtype=bool)
                    seg_res = SegmentationResult(
                        target_mask=d_t,
                        obstacle_mask=d_o,
                        target_confidence=1.0 if found else 0.0,
                        target_found=found,
                    )
                    upd = fusion.update(deg_frame, seg_res)
                    pipe = generate_and_plan_multiview_candidates(
                        fusion,
                        q_plan_start=sc['q_start_canon'],
                        rm4d=rm4d,
                        planner=planner,
                        target_class=meta['target_class'],
                        retract_mode='shelf_extract',
                        k_plan_budget=int(args.k_plan),
                    )
                    err = compute_estimation_errors(pipe.estimate, gt_spec, sc['gt_target_pos'], sc['gt_target_quat'])
                    t1_ok, t1_reason = (False, 'no_feasible_plan')
                    if pipe.selected is not None:
                        t1_ok, t1_reason = offline_gt_verify_candidate(
                            pipe.selected,
                            gt_validator=gt_validator,
                            planner=planner,
                            q_home=sc['q_start_canon'],
                            base_pose=sc['base_pose'],
                            gt_scene_poses=sc['gt_scene_poses'],
                            gt_target_spec=gt_spec,
                            gt_target_pos=sc['gt_target_pos'],
                            gt_target_quat=sc['gt_target_quat'],
                        )
                    all_rows.append(dict(
                        condition=cond,
                        seed=int(seed),
                        scenario_id=meta['scenario_id'],
                        category=meta['category'],
                        scene_name=sn,
                        num_views=vi + 1,
                        latest_target_found=upd.latest_target_found,
                        target_ever_found=upd.target_ever_found,
                        can_grasp_now=upd.can_grasp_now,
                        mv_local_unknown_ratio=upd.mv_features['mv_local_unknown_ratio'],
                        mv_local_known_free_ratio=upd.mv_features['mv_local_known_free_ratio'],
                        mv_dispersion_mm=upd.mv_features['mv_target_center_dispersion_mm'],
                        est_valid=bool(pipe.estimate.valid),
                        center_err_mm=err['center_err_mm'],
                        width_err_mm=err['width_err_mm'],
                        num_obs_clusters=len(pipe.observed_obstacle_shapes),
                        num_feasible=int(pipe.num_planning_feasible),
                        top1_gt_ok=bool(t1_ok),
                        top1_gt_reason=t1_reason,
                        fp_plan=bool(pipe.selected is not None and not t1_ok),
                    ))

    # 汇总表：按 condition × num_views 聚合（同时区分全场景与静止底盘可行子集 S1/S2/S3/S4/S5）
    agg = {}
    for cond in args.conditions:
        agg[cond] = {}
        for nv in (1, 2, 3):
            sub = [r for r in all_rows if r['condition'] == cond and r['num_views'] == nv]
            feas_sub = [r for r in sub if r['category'] in ('S1', 'S2', 'S3', 'S4', 'S5')]
            c_errs = [r['center_err_mm'] for r in sub if r['center_err_mm'] is not None]
            w_errs = [r['width_err_mm'] for r in sub if r['width_err_mm'] is not None]
            planned = [r for r in sub if r['num_feasible'] > 0]
            agg[cond][f'{nv}v'] = dict(
                n_runs=len(sub),
                target_found_rate=round(sum(r['target_ever_found'] for r in sub) / max(1, len(sub)), 4),
                mean_unknown_ratio=round(float(np.mean([r['mv_local_unknown_ratio'] for r in sub])), 4),
                mean_known_free_ratio=round(float(np.mean([r['mv_local_known_free_ratio'] for r in sub])), 4),
                center_err_mean_mm=round(float(np.mean(c_errs)), 2) if c_errs else None,
                center_err_median_mm=round(float(np.median(c_errs)), 2) if c_errs else None,
                width_err_mean_mm=round(float(np.mean(w_errs)), 2) if w_errs else None,
                top1_gt_all_rate=round(sum(r['top1_gt_ok'] for r in sub) / max(1, len(sub)), 4),
                top1_gt_stationary_feas_rate=round(sum(r['top1_gt_ok'] for r in feas_sub) / max(1, len(feas_sub)), 4) if feas_sub else None,
                fp_given_plan_rate=round(sum(r['fp_plan'] for r in planned) / max(1, len(planned)), 4) if planned else 0.0,
            )

    out_json = dict(summary=agg, rows=all_rows)
    (out_dir / 'summary.json').write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[M2C OFFLINE ABLATION SUMMARY]')
    print(json.dumps(agg, indent=2, ensure_ascii=False), flush=True)
    print(f'[M2C OFFLINE ABLATION DONE] Saved to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
