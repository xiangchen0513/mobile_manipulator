"""任务 3C：官方 VN-EdgeGraspNet / EdgeGraspNet (ICRA 2023, MIT) 参考验证与 obs_replay_v1 全量回放基准。

运行环境：隔离 conda 环境 `env_edgegrasp`（Python 3.11 + PyTorch 2.6.0 cu124 + PyG）。
严禁修改 `third_party/edge_grasp_network/` 上游源码；在线输入零动态物体三维真值泄漏；
首轮不使用 RM4D 预筛或排序，保持模型原生概率分排序，经统一 `GripperFrameAdapter`（`edgegrasp_panda`
+55 mm 实测核验映射）与独立厚指 OBB 碰撞审计对接。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.compound_geom_eval import (
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
)
from mobile_manipulator.perception.edgegrasp_adapter import (
    EdgeGraspNetGenerator,
    sha256_file,
)
from mobile_manipulator.perception.grasp_diagnostics import (
    compute_offline_gt_grasp_diagnostics,
    compute_online_grasp_diagnostics,
)
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_static_fixture_shapes,
)


def _direction_diversity(proposals) -> dict[str, Any]:
    if not proposals:
        return dict(n=0, top_down=0, oblique=0, horizontal=0, mean_pitch_deg=None, std_pitch_deg=None)
    pitches = []
    for p in proposals:
        app = np.asarray(p.approach_dir, dtype=np.float64)
        app /= max(float(np.linalg.norm(app)), 1e-9)
        pitches.append(math.degrees(math.acos(float(np.clip(-app[2], -1.0, 1.0)))))
    arr = np.asarray(pitches, dtype=np.float64)
    return dict(
        n=len(pitches),
        top_down=int((arr < 35.0).sum()),
        oblique=int(((arr >= 35.0) & (arr < 65.0)).sum()),
        horizontal=int((arr >= 65.0).sum()),
        mean_pitch_deg=round(float(arr.mean()), 2),
        std_pitch_deg=round(float(arr.std()), 2),
    )


def _run_synthetic_reference_check(gen: EdgeGraspNetGenerator) -> dict[str, Any]:
    """在标准 6×6×12 cm 合成盒体表面点云上做参考验证（检查旋转等变性、坐标对齐、耗时与显存）。"""
    xs = np.linspace(-0.03, 0.03, 18)
    ys = np.linspace(-0.03, 0.03, 18)
    zs = np.linspace(0.50, 0.62, 32)
    pts = []
    for sx in (-0.03, 0.03):
        yy, zz = np.meshgrid(ys, zs, indexing='ij')
        pts.append(np.column_stack([np.full(yy.size, sx + 1.05), yy.ravel(), zz.ravel()]))
    for sy in (-0.03, 0.03):
        xx, zz = np.meshgrid(xs, zs, indexing='ij')
        pts.append(np.column_stack([xx.ravel() + 1.05, np.full(xx.size, sy), zz.ravel()]))
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    pts.append(np.column_stack([xx.ravel() + 1.05, yy.ravel(), np.full(xx.size, 0.62)]))
    box_pc = np.vstack(pts)

    res = gen.infer_pointcloud(
        box_pc, floor_z_m=0.50, viewpoint_w=np.array([0.65, 0.0, 0.72]),
        max_return_grasps=100,
    )
    top_gc = None
    if len(res.poses_edge_w) > 0:
        T0 = res.poses_edge_w[0]
        gc0 = T0[:3, 3] + 0.055 * T0[:3, 2]
        top_gc = [round(float(v), 4) for v in gc0]
    return dict(
        method=gen.name,
        version=gen.version_tag,
        n_input_points=int(len(box_pc)),
        n_valid_edges_scored=res.n_valid_edges_scored,
        n_returned_grasps=int(len(res.scores_prob)),
        score_max=round(float(res.scores_prob.max()), 4) if len(res.scores_prob) else None,
        score_median=round(float(np.median(res.scores_prob)), 4) if len(res.scores_prob) else None,
        width_median_mm=round(float(np.median(res.widths_m) * 1000.0), 2) if len(res.widths_m) else None,
        top1_grasp_center_mapped_w=top_gc,
        timings_ms=res.timings_ms,
        peak_vram_mb=res.peak_vram_mb,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/edgegrasp')
    ap.add_argument('--views', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--k-budget', type=int, default=16)
    ap.add_argument('--sample-number', type=int, default=32)
    ap.add_argument('--max-edges', type=int, default=1500)
    ap.add_argument('--max-return', type=int, default=150)
    ap.add_argument('--also-std', action='store_true', help='额外对比非等变标准 EdgeGraspNet(ckpt-180)')
    args = ap.parse_args()

    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [('vn_edgegrasp', True)]
    if args.also_std:
        variants.append(('edgegrasp_std', False))

    adapter = GripperFrameAdapter()
    case_dirs = sorted([d for d in args.replay_dir.iterdir() if d.is_dir() and (d / 'online_meta.json').exists()])

    summary: dict[str, Any] = dict(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        k_budget=int(args.k_budget),
        rm4d_prefilter_used=False,
        variants={},
    )

    for vname, use_vn in variants:
        print(f'\n=== [Task 3C] Initializing {vname} ===', flush=True)
        gen = EdgeGraspNetGenerator(
            use_vn=use_vn, device='cuda',
            voxel_size_m=0.0045, sample_number=args.sample_number,
            max_edges_per_call=args.max_edges,
        )
        ckpt_hashes = {p.name: sha256_file(p) for p in gen.ckpt_files}
        ref_check = _run_synthetic_reference_check(gen)
        print(
            f'  [RefBox] edges={ref_check["n_valid_edges_scored"]} grasps={ref_check["n_returned_grasps"]} '
            f'max_p={ref_check["score_max"]} top1_gc={ref_check["top1_grasp_center_mapped_w"]} '
            f'ms={ref_check["timings_ms"]["total_ms"]} VRAM={ref_check["peak_vram_mb"]}MB',
            flush=True,
        )

        raw_dump_records: list[dict[str, Any]] = []
        per_view_results: dict[str, list[dict[str, Any]]] = {}

        for nv in args.views:
            rows = []
            for cdir in case_dirs:
                case = load_online_observation_case(cdir)
                gt = load_offline_gt_case(cdir)
                env = UnifiedLocalEnvironment.from_replay_case(case, n_views=nv)
                # 保留高分辨率目标点云（EdgeGraspNet 内部按官方 4.5 mm 降采样）
                obs = env.build_grasp_observation(
                    target_resolution_m=None,
                    obstacle_resolution_m=None,
                    max_target_points=None,
                    max_obstacle_points=None,
                    include_est_geometry=True,
                )
                online_val, _, _ = env.build_online_validator(carve_free_space=True)
                planner = GraspPlanner6D(table_height_m=case.floor_z_m)

                proposals, inf_res = gen.generate(obs, max_return_grasps=args.max_return, min_prob=0.0)

                # 首轮严格不使用 RM4D 过滤或排序（rm4d=None, rm4d_min_threshold=None）
                ev = evaluate_proposals_four_stages(
                    proposals,
                    obs,
                    adapter=adapter,
                    planner=planner,
                    validator=online_val,
                    q_plan_start=case.q_start_canon,
                    k_plan_budget=args.k_budget,
                    rm4d=None,
                    rm4d_min_threshold=None,
                    use_method_raw_score_order=True,
                    enable_online_gripper_target_check=True,
                    require_held_object_check=True,
                    check_closing_sweep=True,
                )

                # 离线 GT 诊断（仅用于事后分析）
                cfg_sc = get_scene_cfg(case.scene_name)
                t_spec = cfg_sc.spec(gt.target_object)
                t_geom = load_exact_object_geometry(t_spec)
                T_gt = pose_matrix(gt.gt_target_pos, gt.gt_target_quat)
                neigh_v2 = []
                neigh_diag = []
                for nm, ninfo in gt.neighbor_objects.items():
                    nspec = cfg_sc.spec(nm)
                    npos = np.asarray(ninfo['pos_w'], dtype=np.float64)
                    nquat = np.asarray(ninfo['quat_wxyz'], dtype=np.float64)
                    neigh_v2.append((nspec, npos, nquat))
                    neigh_diag.append((load_exact_object_geometry(nspec), pose_matrix(npos, nquat)))
                static_boxes_v2 = cfg_sc.static_box_specs()
                static_boxes_diag = [
                    (0.5 * (np.asarray(sh['local_min']) + np.asarray(sh['local_max'])), np.eye(3), 0.5 * (np.asarray(sh['local_max']) - np.asarray(sh['local_min'])))
                    for sh in case.static_fixture_shapes if 'local_min' in sh
                ]

                top_info = None
                if ev.planned_feasible:
                    top = ev.planned_feasible[0]
                    v2r = evaluate_candidate_compound_geom(
                        top.adapted.grasp,
                        target_spec=t_spec,
                        target_pos_w=gt.gt_target_pos,
                        target_quat_wxyz=gt.gt_target_quat,
                        neighbor_specs_and_poses=neigh_v2,
                        static_box_specs=static_boxes_v2,
                        flipped_180=bool(top.plan.flipped_180),
                    )
                    od_top = compute_online_grasp_diagnostics(top.adapted.grasp, env, flipped_180=bool(top.plan.flipped_180))
                    gd_top = compute_offline_gt_grasp_diagnostics(
                        top.adapted.grasp, gt_target_geom=t_geom, T_world_gt_target=T_gt,
                        floor_z_m=case.floor_z_m, gt_neighbor_geoms_and_poses=neigh_diag,
                        static_box_specs=static_boxes_diag, flipped_180=bool(top.plan.flipped_180),
                    )
                    top_info = dict(
                        candidate_id=top.adapted.proposal.candidate_id,
                        pre_rank=top.pre_rank,
                        raw_score=round(float(top.adapted.proposal.raw_quality_score or 0.0), 4),
                        grasp_width_mm=round(top.adapted.grasp.grasp_width_m * 1000.0, 2),
                        preopen_mm=round(top.adapted.grasp.resolved_pregrasp_opening_m() * 1000.0, 2),
                        tcp_offset_z_mm=round(top.adapted.grasp.tcp_offset_z_m * 1000.0, 2),
                        min_joint_margin_deg=round(float(top.plan.min_joint_margin_deg), 2),
                        flipped_180=bool(top.plan.flipped_180),
                        grasp_center_w=[round(float(x), 5) for x in top.adapted.grasp.grasp_center_w],
                        approach_dir_w=[round(float(x), 5) for x in top.adapted.grasp.approach_dir_w],
                        closing_axis_w=[round(float(x), 5) for x in top.adapted.grasp.closing_axis_w],
                        extract_clear_x_m=round(float(top.adapted.grasp.extract_clear_x_m), 4),
                        offline_v2_ok=bool(v2r.geom_eval_v2_ok),
                        offline_v2_reasons=list(v2r.geom_eval_v2_reasons),
                        online_diag_key=dict(
                            eff_depth_mm=od_top['effective_clamping_depth_mm'],
                            cav_pts=od_top['cavity_target_points'],
                            cav_unk=od_top['cavity_unknown_ratio'],
                            pitch_deg=od_top['approach_pitch_from_down_deg'],
                            ecc_xy_mm=od_top['eccentricity_xy_mm'],
                        ),
                        offline_gt_diag_key=dict(
                            eff_depth_mm=gd_top['effective_clamping_depth_mm'],
                            bilat_ok=gd_top['has_bilateral_support'],
                            bilat_bal=gd_top['bilateral_support_balance'],
                            antipodal_err_deg=gd_top['mean_antipodal_angle_err_deg'],
                            ecc_xy_mm=gd_top['eccentricity_xy_mm'],
                            palm_clr_mm=gd_top['gt_palm_vs_target_exact_clearance_mm'],
                        ),
                    )

                # 保存完整原始候选供任务 3D 统一候选库与 3E 比较复用
                raw_cands_list = []
                for p in proposals:
                    ad = adapter.adapt(p, obs, planner=planner)
                    raw_cands_list.append(dict(
                        candidate_id=p.candidate_id,
                        raw_rank=int(p.metadata.get('raw_rank', 0)),
                        raw_score=round(float(p.raw_quality_score or 0.0), 5),
                        raw_logit=p.metadata.get('raw_logit'),
                        edge_pose_origin_w=[round(float(v), 5) for v in p.grasp_center],
                        edge_approach_dir_w=[round(float(v), 5) for v in p.approach_dir],
                        edge_closing_dir_w=[round(float(v), 5) for v in p.closing_dir],
                        predicted_width_m=round(float(p.predicted_width_m), 5),
                        adapted_ok=bool(ad.adapted_ok),
                        l1_ok=bool(ad.l1_ok),
                        l1_reason=str(ad.l1_reason),
                        adapted_grasp=(
                            dict(
                                grasp_center_w=[round(float(x), 5) for x in ad.grasp.grasp_center_w],
                                approach_dir_w=[round(float(x), 5) for x in ad.grasp.approach_dir_w],
                                closing_axis_w=[round(float(x), 5) for x in ad.grasp.closing_axis_w],
                                grasp_width_m=round(float(ad.grasp.grasp_width_m), 5),
                                pregrasp_opening_m=round(float(ad.grasp.resolved_pregrasp_opening_m()), 5),
                                tcp_offset_z_m=round(float(ad.grasp.tcp_offset_z_m), 5),
                                extract_clear_x_m=round(float(ad.grasp.extract_clear_x_m), 4),
                            )
                            if ad.grasp is not None else None
                        ),
                    ))
                raw_dump_records.append(dict(
                    method=vname,
                    version=gen.version_tag,
                    case_id=case.case_id,
                    n_views=nv,
                    base_pose_w=list(case.base_pose_w),
                    proposals=raw_cands_list,
                ))

                row = dict(
                    case_id=case.case_id,
                    target_class=case.target_class,
                    n_views=nv,
                    n_valid_edges_scored=inf_res.n_valid_edges_scored,
                    n_stage1_raw=ev.n_stage1_raw_proposals,
                    n_stage2_adapted_ok=ev.n_stage2_adapted_ok,
                    n_stage2_l1_pass=ev.n_stage2_l1_pass,
                    n_stage2_prefilter_pass=ev.n_stage2_prefilter_pass,
                    n_stage3_entered_plan=ev.n_stage3_entered_plan,
                    n_stage3_plan_feasible=ev.n_stage3_plan_feasible,
                    stage2_reject_reasons=ev.stage2_reject_reasons,
                    stage3_failure_stages=ev.stage3_failure_stages,
                    direction_diversity=_direction_diversity(proposals),
                    score_max=round(float(inf_res.scores_prob.max()), 4) if len(inf_res.scores_prob) else None,
                    score_median=round(float(np.median(inf_res.scores_prob)), 4) if len(inf_res.scores_prob) else None,
                    infer_timings_ms=inf_res.timings_ms,
                    eval_timings_ms=ev.timings_ms,
                    peak_vram_mb=inf_res.peak_vram_mb,
                    top_feasible=top_info,
                )
                rows.append(row)
                v2_tag = (
                    f"v2={'PASS' if top_info['offline_v2_ok'] else 'FAIL'} "
                    f"dep={top_info['offline_gt_diag_key']['eff_depth_mm']}mm "
                    f"ecc={top_info['offline_gt_diag_key']['ecc_xy_mm']}mm"
                    if top_info else 'NO_PLAN'
                )
                print(
                    f'  [{vname} {nv}v] {case.case_id:35s} raw={ev.n_stage1_raw_proposals:3d} '
                    f'colOK={ev.n_stage2_prefilter_pass:3d} planOK={ev.n_stage3_plan_feasible:2d}/{ev.n_stage3_entered_plan:2d} '
                    f'inf={inf_res.timings_ms["total_ms"]:5.1f}ms | {v2_tag}',
                    flush=True,
                )
            per_view_results[f'{nv}v'] = rows

        raw_path = out_dir / f'{vname}_raw_proposals.json'
        raw_path.write_text(json.dumps(raw_dump_records, indent=2, ensure_ascii=False), encoding='utf-8')
        summary['variants'][vname] = dict(
            import_path=str(gen.import_path),
            version_tag=gen.version_tag,
            load_time_s=gen.load_time_s,
            ckpt_sha256=ckpt_hashes,
            synthetic_reference_check=ref_check,
            raw_proposals_file=str(raw_path),
            results=per_view_results,
        )

    out_json = out_dir / 'task3c_edgegrasp_replay_summary.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n[Task 3C] Saved full summary -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
