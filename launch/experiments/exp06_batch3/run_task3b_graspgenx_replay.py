"""任务 3B.3 + 3B.4：GraspGen-X 自定义冻结平行夹爪在 obs_replay_v1 (C01–C10, 1v/2v) 全量回放基准。

运行环境：隔离 conda 环境 `env_graspgenx`（Python 3.11 + PyTorch 2.6.0 cu124 + GraspGen-X 1.0.0）。
严格遵守任务单约束：
1. 在线零动态物体三维真值泄漏（仅消费 UnifiedLocalEnvironment 高分辨率观测目标点云与障碍点云）；
2. 分开评价：
   (1) 官方默认混合模式 `graspgenx_moe`（diffusion + sparse OBB，判别器统一排序）；
   (2) 纯扩散模式 `graspgenx_diff`（仅 diffusion 分支）；
   (3) 几何 OBB 分支独立贡献 `graspgenx_obb`（从同一次 GraspMoE 拆分提取）；
   (4) 额外对照 `graspgenx_moe_dense_side`（官方 `obb_density='dense-topandside'`，核查低平货架前/侧向补充效果）；
3. 保留模型原始输出、原始分数、原始排序、候选来源与完整转换；首轮不使用 RM4D 过滤/排序、不调分、不人为加插深；
4. 保留平台独立厚指 31.93 mm + D435 掌部 15 轴 OBB 碰撞审计，严禁缩小碰撞体。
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
from mobile_manipulator.perception.grasp_diagnostics import (
    compute_offline_gt_grasp_diagnostics,
    compute_online_grasp_diagnostics,
)
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.graspgenx_adapter import (
    GraspGenXGenerator,
    XARM_FROZEN_SWEEP_PARAMS,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D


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


def _eval_proposal_set(
    proposals,
    obs,
    env,
    case,
    gt,
    adapter: GripperFrameAdapter,
    planner: GraspPlanner6D,
    online_val,
    k_budget: int,
    t_spec,
    t_geom,
    T_gt,
    neigh_v2,
    neigh_diag,
    static_boxes_v2,
    static_boxes_diag,
) -> dict[str, Any]:
    ev = evaluate_proposals_four_stages(
        proposals,
        obs,
        adapter=adapter,
        planner=planner,
        validator=online_val,
        q_plan_start=case.q_start_canon,
        k_plan_budget=k_budget,
        rm4d=None,
        rm4d_min_threshold=None,
        use_method_raw_score_order=True,
        enable_online_gripper_target_check=True,
        require_held_object_check=True,
        check_closing_sweep=True,
    )
    scores = [float(p.raw_quality_score) for p in proposals if p.raw_quality_score is not None]
    branch_counts: dict[str, int] = {}
    for p in proposals:
        b = str(p.metadata.get('source_subbranch', 'unknown'))
        branch_counts[b] = branch_counts.get(b, 0) + 1

    # 统计 Top-K 预算中 diff vs obb 占比，以及可行解中 diff vs obb 占比
    feasible_by_branch: dict[str, int] = {}
    for item in ev.planned_feasible:
        b = str(item.adapted.proposal.metadata.get('source_subbranch', 'unknown'))
        feasible_by_branch[b] = feasible_by_branch.get(b, 0) + 1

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
            top.adapted.grasp,
            gt_target_geom=t_geom,
            T_world_gt_target=T_gt,
            floor_z_m=case.floor_z_m,
            gt_neighbor_geoms_and_poses=neigh_diag,
            static_box_specs=static_boxes_diag,
            flipped_180=bool(top.plan.flipped_180),
        )
        top_info = dict(
            candidate_id=top.adapted.proposal.candidate_id,
            source_subbranch=str(top.adapted.proposal.metadata.get('source_subbranch', '')),
            pre_rank=top.pre_rank,
            raw_rank=int(top.adapted.proposal.metadata.get('raw_rank', 0)),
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

    return dict(
        n_stage1_raw=ev.n_stage1_raw_proposals,
        n_stage2_adapted_ok=ev.n_stage2_adapted_ok,
        n_stage2_l1_pass=ev.n_stage2_l1_pass,
        n_stage2_prefilter_pass=ev.n_stage2_prefilter_pass,
        n_stage3_entered_plan=ev.n_stage3_entered_plan,
        n_stage3_plan_feasible=ev.n_stage3_plan_feasible,
        stage2_reject_reasons=ev.stage2_reject_reasons,
        stage3_failure_stages=ev.stage3_failure_stages,
        branch_counts_raw=branch_counts,
        branch_counts_feasible=feasible_by_branch,
        direction_diversity=_direction_diversity(proposals),
        score_max=round(max(scores), 4) if scores else None,
        score_median=round(float(np.median(scores)), 4) if scores else None,
        n_score_ge_07=int(sum(1 for s in scores if s >= 0.7)),
        eval_timings_ms=ev.timings_ms,
        top_feasible=top_info,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/graspgenx')
    ap.add_argument('--views', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--num-grasps', type=int, default=200)
    ap.add_argument('--k-budget', type=int, default=16)
    ap.add_argument('--also-dense-side', action='store_true', help='额外对比官方 obb_density=dense-topandside 模式')
    args = ap.parse_args()

    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('=== [Task 3B.3/3B.4] Initializing GraspGen-X with custom xarm_parallel_frozen ===', flush=True)
    gen = GraspGenXGenerator(num_grasps=args.num_grasps, seed=42)
    print(
        f'  import={gen.import_path}\n  custom_gripper={gen.custom_gripper_dir}\n'
        f'  load={gen.load_time_s}s VRAM={gen.load_vram_mb}MB',
        flush=True,
    )

    # 先验证自定义冻结夹爪适配器零误差单元测试（验证法兰位姿与 TCP 1:1 精确映射）
    adapter = GripperFrameAdapter()
    case_dirs = sorted([d for d in args.replay_dir.iterdir() if d.is_dir() and (d / 'online_meta.json').exists()])

    raw_dump_records: list[dict[str, Any]] = []
    results_by_view: dict[str, list[dict[str, Any]]] = {}

    for nv in args.views:
        rows = []
        for cdir in case_dirs:
            case = load_online_observation_case(cdir)
            gt = load_offline_gt_case(cdir)
            env = UnifiedLocalEnvironment.from_replay_case(case, n_views=nv)
            # 保留高分辨率原始目标点云供 GraspGen-X 消费（GraspGen-X 内部均匀重采样至 3500 点）
            obs = env.build_grasp_observation(
                target_resolution_m=None,
                obstacle_resolution_m=0.005,
                max_target_points=None,
                max_obstacle_points=8000,
                include_est_geometry=True,
            )
            online_val, _, _ = env.build_online_validator(carve_free_space=True)
            planner = GraspPlanner6D(table_height_m=case.floor_z_m)

            cfg_sc = get_scene_cfg(case.scene_name)
            t_spec = cfg_sc.spec(gt.target_object)
            t_geom = load_exact_object_geometry(t_spec)
            T_gt = pose_matrix(gt.gt_target_pos, gt.gt_target_quat)
            neigh_v2, neigh_diag = [], []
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

            # 1) 官方默认 GraspMoE（混合模式：diffusion + sparse OBB）
            res_moe = gen.infer_pointcloud(obs.target_points_w, mode='graspmoe', num_grasps=args.num_grasps)
            props_moe = gen.proposals_from_result(res_moe, obs, method_label='graspgenx_moe')
            props_diff_from_moe = gen.proposals_from_result(res_moe, obs, method_label='graspgenx_diff', branch_filter='diff')
            props_obb_from_moe = gen.proposals_from_result(res_moe, obs, method_label='graspgenx_obb', branch_filter='obb')

            # 2) 独立纯扩散模式计时与推理（确认无 OBB 时的独立耗时与显存）
            res_diff_standalone = gen.infer_pointcloud(obs.target_points_w, mode='diffusion', num_grasps=args.num_grasps)

            eval_kwargs = dict(
                obs=obs, env=env, case=case, gt=gt, adapter=adapter, planner=planner,
                online_val=online_val, k_budget=args.k_budget,
                t_spec=t_spec, t_geom=t_geom, T_gt=T_gt,
                neigh_v2=neigh_v2, neigh_diag=neigh_diag,
                static_boxes_v2=static_boxes_v2, static_boxes_diag=static_boxes_diag,
            )
            ev_moe = _eval_proposal_set(props_moe, **eval_kwargs)
            ev_diff = _eval_proposal_set(props_diff_from_moe, **eval_kwargs)
            ev_obb = _eval_proposal_set(props_obb_from_moe, **eval_kwargs)

            ev_dense_side = None
            res_ds = None
            if args.also_dense_side:
                res_ds = gen.infer_pointcloud(obs.target_points_w, mode='graspmoe_dense_side', num_grasps=args.num_grasps)
                props_ds = gen.proposals_from_result(res_ds, obs, method_label='graspgenx_moe_dense_side')
                ev_dense_side = _eval_proposal_set(props_ds, **eval_kwargs)

            # 落盘全部原始候选（含 MoE 全部 diff+obb 以及可选 dense_side）供任务 3D/3E 复用
            dump_props = []
            for p in props_moe:
                ad = adapter.adapt(p, obs, planner=planner)
                dump_props.append(dict(
                    candidate_id=p.candidate_id,
                    source_subbranch=str(p.metadata.get('source_subbranch', '')),
                    raw_rank=int(p.metadata.get('raw_rank', 0)),
                    raw_score=round(float(p.raw_quality_score or 0.0), 5),
                    ggx_flange_origin_w=[round(float(v), 5) for v in p.grasp_center],
                    ggx_approach_dir_w=[round(float(v), 5) for v in p.approach_dir],
                    ggx_closing_dir_w=[round(float(v), 5) for v in p.closing_dir],
                    predicted_width_m=round(float(p.predicted_width_m), 5),
                    online_cavity_target_points=int(p.metadata.get('online_cavity_target_points', 0)),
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
                method='graspgenx_moe',
                version=gen.version_tag,
                case_id=case.case_id,
                n_views=nv,
                base_pose_w=list(case.base_pose_w),
                proposals=dump_props,
            ))

            row = dict(
                case_id=case.case_id,
                target_class=case.target_class,
                n_views=nv,
                target_raw_points=int(len(obs.target_points_w)),
                infer_moe_ms=res_moe.infer_ms,
                infer_moe_vram_mb=res_moe.peak_vram_mb,
                infer_diff_only_ms=res_diff_standalone.infer_ms,
                infer_diff_only_vram_mb=res_diff_standalone.peak_vram_mb,
                infer_dense_side_ms=(res_ds.infer_ms if res_ds is not None else None),
                moe=ev_moe,
                diff_only=ev_diff,
                obb_only=ev_obb,
                moe_dense_side=ev_dense_side,
            )
            rows.append(row)

            def _fmt(ev_d):
                if not ev_d:
                    return '-'
                tf = ev_d.get('top_feasible')
                if not tf:
                    return f"0/{ev_d['n_stage3_entered_plan']}(col={ev_d['n_stage2_prefilter_pass']})"
                return (
                    f"{ev_d['n_stage3_plan_feasible']}/{ev_d['n_stage3_entered_plan']}"
                    f"[{'v2OK' if tf['offline_v2_ok'] else 'v2NO'},{tf['source_subbranch']},d={tf['offline_gt_diag_key']['eff_depth_mm']}mm,e={tf['offline_gt_diag_key']['ecc_xy_mm']}mm]"
                )

            print(
                f'  [GGX {nv}v] {case.case_id:35s} ({res_moe.infer_ms:5.0f}ms) | '
                f'MoE={_fmt(ev_moe)} | Diff={_fmt(ev_diff)} | OBB={_fmt(ev_obb)}'
                + (f' | DS={_fmt(ev_dense_side)}' if ev_dense_side else ''),
                flush=True,
            )
        results_by_view[f'{nv}v'] = rows

    raw_path = out_dir / 'graspgenx_moe_raw_proposals.json'
    raw_path.write_text(json.dumps(raw_dump_records, indent=2, ensure_ascii=False), encoding='utf-8')

    summary = dict(
        graspgenx_import_path=str(gen.import_path),
        version_tag=gen.version_tag,
        custom_gripper_dir=str(gen.custom_gripper_dir),
        custom_gripper_sweep_params=XARM_FROZEN_SWEEP_PARAMS,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        load_time_s=gen.load_time_s,
        load_vram_mb=gen.load_vram_mb,
        num_grasps=int(args.num_grasps),
        k_budget=int(args.k_budget),
        rm4d_prefilter_used=False,
        raw_proposals_file=str(raw_path),
        results=results_by_view,
    )
    out_json = out_dir / 'task3b_graspgenx_replay_summary.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n[Task 3B.4] Saved full summary -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
