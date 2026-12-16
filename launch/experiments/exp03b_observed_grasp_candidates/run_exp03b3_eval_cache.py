"""M2B-3 离线接口测试：在严格未参与训练的 17 帧 M2B-1 历史缓存上评测轻量 PyTorch 语义分割器。

评测维度：
1. 2D 语义分割质量（17 帧正样本）：Target IoU（mean/median）、Precision/Recall、遮挡帧 Obstacle IoU、目标检出率；
2. 缺席类别误检抑制（负样本）：对每帧查询场景内不存在的目标类别，检验 target_found == False 拒绝率；
3. 纯 CPU 推理实时性（mean / p95 ms/帧）；
4. 端到端下游几何与抓取候选质量对比（SemanticSegmenter vs OracleSegmenter，均严格零真值在线规划 +
   target_class_to_shape_family 类别先验映射）。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import (
    compute_estimation_errors,
    load_obs_cache,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    generate_and_plan_observed_candidates,
)
from mobile_manipulator.perception.segmenter import (
    OracleSegmenter,
    SemanticSegmenter,
    target_class_to_shape_family,
)
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
)

OBJ_SPECS = {s.name: s for s in EXP03A_DEFAULT_OBJECTS}


def _mask_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    inter = int((p & g).sum())
    union = int((p | g).sum())
    iou = float(inter) / max(1, union) if union > 0 else 1.0
    prec = float(inter) / max(1, int(p.sum())) if p.any() else (1.0 if not g.any() else 0.0)
    rec = float(inter) / max(1, int(g.sum())) if g.any() else (1.0 if not p.any() else 0.0)
    return iou, prec, rec


def main():
    parser = argparse.ArgumentParser(description='Evaluate M2B-3 SemanticSegmenter on held-out 17-frame M2B-1 cache')
    parser.add_argument(
        '--cache-dir', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17',
    )
    parser.add_argument(
        '--checkpoint', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt',
    )
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03b_observed_grasp_candidates' / f'{ts}_m2b3_cache17_eval')
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_obs_cache(args.cache_dir)
    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=0.50)

    seg_model = SemanticSegmenter(args.checkpoint, device=args.device)
    seg_oracle = OracleSegmenter()

    # 预构建 tabletop / shelf35 两套碰撞几何（在线仅用 static_fixture，离线 GT 评测用完整场景）
    scene_cache = {}
    for sc_name in ('exp03a_table50', 'exp03a5_shelf35'):
        sc_cfg = get_scene_cfg(sc_name)
        scene_cache[sc_name] = (
            build_static_fixture_shapes(sc_cfg),
            UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(sc_cfg)),
        )

    # 预热一次以获得稳定推理计时
    _ = seg_model.predict(rgb=items[0]['frame'].rgb, target_class=items[0]['meta']['object_name'])

    print(
        f'[M2B-3 CACHE EVAL] n={len(items)} held-out M2B-1 frames | '
        f'arch={seg_model.arch} ({seg_model.num_parameters:,} params) | device={args.device}',
        flush=True,
    )

    rows: list[dict] = []
    neg_tests: list[dict] = []

    for idx, item in enumerate(items, 1):
        meta = item['meta']
        frame = item['frame']
        rgb = frame.rgb
        target_cls = str(meta['object_name'])
        occluder_cls = meta.get('occluder_name')
        sc_name = str(meta['scene'])
        static_shapes, gt_validator = scene_cache[sc_name]
        gt_spec = OBJ_SPECS[target_cls]
        gt_pos = np.asarray(item['gt_target_pos'], dtype=np.float64)
        gt_quat = np.asarray(item['gt_target_quat'], dtype=np.float64)
        gt_scene_poses = {k: np.asarray(v, dtype=np.float64) for k, v in item['gt_scene_poses'].items()}
        base_pose = tuple(float(v) for v in item['base_pose'])
        q_start = np.asarray(item['q_start_canon'], dtype=np.float64)

        # 1) SemanticSegmenter 纯在线 RGB 推理（仅传 rgb 与 target_class）
        s_res = seg_model.predict(rgb=rgb, target_class=target_cls)
        o_res = seg_oracle.predict(
            rgb=rgb,
            target_class=target_cls,
            context=dict(
                oracle_target_mask=item['target_mask'],
                oracle_obstacle_mask=item['obstacle_mask'],
            ),
        )

        t_iou, t_prec, t_rec = _mask_iou(s_res.target_mask, o_res.target_mask)
        has_gt_obs = bool(o_res.obstacle_mask.any())
        o_iou = _mask_iou(s_res.obstacle_mask, o_res.obstacle_mask)[0] if has_gt_obs else None

        # 2) 严格零真值下游候选生成与规划（shape_family_hint 完全由 target_class 映射，不读场景配置！）
        res_sem = generate_and_plan_observed_candidates(
            frame,
            s_res.target_mask,
            s_res.obstacle_mask,
            base_pose=base_pose,
            q_plan_start=q_start,
            rm4d=rm4d,
            planner=planner,
            static_fixture_shapes=static_shapes,
            table_height_m=0.50,
            retract_mode=str(meta['retract_mode']),
            shelf_front_edge_x=0.90,
            target_class=target_cls,
            target_found=s_res.target_found,
            seg_target_confidence=s_res.target_confidence,
            k_plan_budget=int(args.k_plan),
        )
        res_orc = generate_and_plan_observed_candidates(
            frame,
            o_res.target_mask,
            o_res.obstacle_mask,
            base_pose=base_pose,
            q_plan_start=q_start,
            rm4d=rm4d,
            planner=planner,
            static_fixture_shapes=static_shapes,
            table_height_m=0.50,
            retract_mode=str(meta['retract_mode']),
            shelf_front_edge_x=0.90,
            target_class=target_cls,
            target_found=o_res.target_found,
            seg_target_confidence=o_res.target_confidence,
            k_plan_budget=int(args.k_plan),
        )

        err_sem = compute_estimation_errors(res_sem.estimate, gt_spec, gt_pos, gt_quat)
        err_orc = compute_estimation_errors(res_orc.estimate, gt_spec, gt_pos, gt_quat)

        sem_top1_gt_ok, sem_top1_gt_reason = (False, 'no_feasible_plan')
        if res_sem.selected is not None:
            sem_top1_gt_ok, sem_top1_gt_reason = offline_gt_verify_candidate(
                res_sem.selected,
                gt_validator=gt_validator,
                planner=planner,
                q_home=q_start,
                base_pose=base_pose,
                gt_scene_poses=gt_scene_poses,
                gt_target_spec=gt_spec,
                gt_target_pos=gt_pos,
                gt_target_quat=gt_quat,
            )

        orc_top1_gt_ok, orc_top1_gt_reason = (False, 'no_feasible_plan')
        if res_orc.selected is not None:
            orc_top1_gt_ok, orc_top1_gt_reason = offline_gt_verify_candidate(
                res_orc.selected,
                gt_validator=gt_validator,
                planner=planner,
                q_home=q_start,
                base_pose=base_pose,
                gt_scene_poses=gt_scene_poses,
                gt_target_spec=gt_spec,
                gt_target_pos=gt_pos,
                gt_target_quat=gt_quat,
            )

        # 3) 负类查询测试：询问该帧中肯定不作为激活物体存在的类别（排除 target 与 occluder，同时检查边缘停放物体是否恰好进入视野）
        present_active = {target_cls}
        if occluder_cls:
            present_active.add(str(occluder_cls))
        # 注意：M2B-1 缓存中个别侧视角可能扫到停放在远端 park_pos 的其他物体，故用 oracle 像素是否=0 严格判定“确实不在画面中”
        for q_cls in ('box', 'can', 'bottle'):
            if q_cls in present_active:
                continue
            n_res = seg_model.predict(rgb=rgb, target_class=q_cls)
            strictly_absent_in_frame = (not has_gt_obs)
            neg_tests.append(dict(
                trial_name=meta['trial_name'],
                query_class=q_cls,
                strictly_absent_in_frame=strictly_absent_in_frame,
                target_found=bool(n_res.target_found),
                raw_pixels=int(n_res.segmentation_metadata.get('raw_target_pixels', 0)),
                target_confidence=float(n_res.target_confidence),
            ))

        row = dict(
            trial_name=meta['trial_name'],
            task_id=meta['task_id'],
            group=meta['group'],
            scene_name=sc_name,
            target_class=target_cls,
            shape_family_from_class=target_class_to_shape_family(target_cls),
            occluder_name=occluder_cls,
            seg_target_found=bool(s_res.target_found),
            seg_target_confidence=float(s_res.target_confidence),
            seg_inference_ms=float(s_res.segmentation_metadata['inference_ms']),
            target_iou=round(t_iou, 4),
            target_precision=round(t_prec, 4),
            target_recall=round(t_rec, 4),
            obstacle_iou=round(o_iou, 4) if o_iou is not None else None,
            sem_est_valid=bool(res_sem.estimate.valid),
            sem_center_err_mm=err_sem['center_err_mm'],
            sem_width_err_mm=err_sem['width_err_mm'],
            sem_num_feasible=int(res_sem.num_planning_feasible),
            sem_top1_gt_ok=bool(sem_top1_gt_ok),
            sem_top1_gt_reason=sem_top1_gt_reason,
            orc_center_err_mm=err_orc['center_err_mm'],
            orc_width_err_mm=err_orc['width_err_mm'],
            orc_num_feasible=int(res_orc.num_planning_feasible),
            orc_top1_gt_ok=bool(orc_top1_gt_ok),
            orc_top1_gt_reason=orc_top1_gt_reason,
        )
        rows.append(row)
        print(
            f'  [{idx:2d}/{len(items)}] {meta["trial_name"]:28s} | found={int(s_res.target_found)} '
            f'conf={s_res.target_confidence:.3f} | tIoU={t_iou:.3f} oIoU={f"{o_iou:.3f}" if o_iou is not None else "  N/A"} | '
            f'cErr={row["sem_center_err_mm"]}mm (orc {row["orc_center_err_mm"]}mm) | '
            f'Top1GT: sem={int(sem_top1_gt_ok)} vs orc={int(orc_top1_gt_ok)} | {row["seg_inference_ms"]:.1f}ms',
            flush=True,
        )

    strict_negs = [x for x in neg_tests if x['strictly_absent_in_frame']]
    c_errs_sem = [r['sem_center_err_mm'] for r in rows if r['sem_center_err_mm'] is not None]
    w_errs_sem = [r['sem_width_err_mm'] for r in rows if r['sem_width_err_mm'] is not None]
    c_errs_orc = [r['orc_center_err_mm'] for r in rows if r['orc_center_err_mm'] is not None]
    obs_ious = [r['obstacle_iou'] for r in rows if r['obstacle_iou'] is not None]
    inf_ms = [r['seg_inference_ms'] for r in rows]

    summary = dict(
        checkpoint=str(args.checkpoint),
        arch=seg_model.arch,
        num_parameters=seg_model.num_parameters,
        device=args.device,
        n_frames=len(rows),
        target_detection_rate=round(sum(r['seg_target_found'] for r in rows) / max(1, len(rows)), 4),
        target_iou_mean=round(float(np.mean([r['target_iou'] for r in rows])), 4),
        target_iou_median=round(float(np.median([r['target_iou'] for r in rows])), 4),
        target_iou_min=round(float(np.min([r['target_iou'] for r in rows])), 4),
        target_precision_mean=round(float(np.mean([r['target_precision'] for r in rows])), 4),
        target_recall_mean=round(float(np.mean([r['target_recall'] for r in rows])), 4),
        obstacle_iou_mean_on_occ_frames=round(float(np.mean(obs_ious)), 4) if obs_ious else None,
        obstacle_occ_frame_count=len(obs_ious),
        strict_absent_class_queries=len(strict_negs),
        strict_absent_class_rejection_rate=(
            round(sum(not x['target_found'] for x in strict_negs) / max(1, len(strict_negs)), 4)
            if strict_negs else None
        ),
        all_nonactive_class_queries=len(neg_tests),
        all_nonactive_class_rejection_rate=(
            round(sum(not x['target_found'] for x in neg_tests) / max(1, len(neg_tests)), 4)
            if neg_tests else None
        ),
        cpu_inference_mean_ms=round(float(np.mean(inf_ms)), 2),
        cpu_inference_p95_ms=round(float(np.percentile(inf_ms, 95)), 2),
        sem_est_valid_rate=round(sum(r['sem_est_valid'] for r in rows) / max(1, len(rows)), 4),
        sem_center_err_mean_mm=round(float(np.mean(c_errs_sem)), 2) if c_errs_sem else None,
        sem_center_err_median_mm=round(float(np.median(c_errs_sem)), 2) if c_errs_sem else None,
        sem_width_err_mean_mm=round(float(np.mean(w_errs_sem)), 2) if w_errs_sem else None,
        sem_top1_gt_pass_count=int(sum(r['sem_top1_gt_ok'] for r in rows)),
        sem_top1_gt_pass_rate=round(sum(r['sem_top1_gt_ok'] for r in rows) / max(1, len(rows)), 4),
        orc_center_err_mean_mm=round(float(np.mean(c_errs_orc)), 2) if c_errs_orc else None,
        orc_top1_gt_pass_count=int(sum(r['orc_top1_gt_ok'] for r in rows)),
        orc_top1_gt_pass_rate=round(sum(r['orc_top1_gt_ok'] for r in rows) / max(1, len(rows)), 4),
    )

    (out_dir / 'summary.json').write_text(
        json.dumps(dict(summary=summary, trials=rows, absent_class_tests=neg_tests), indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    print('\n[M2B-3 CACHE EVAL SUMMARY]', json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f'[M2B-3 CACHE EVAL DONE] Saved to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
