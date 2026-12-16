"""M2B-2 Stage 2（Exp03B-2 真物理阶段）：代表性退化条件全物理验证 + 分层非首选候选采样。

严格遵守以下科研纪律：
1. 在线零真值泄漏隔离：复用 M2B-1 严格零真值隔离管线（UsdCollisionValidator.from_observed_scene +
   execute_grasp_6dof(..., online_planning_mode=True)），退化仅作用于单帧深度图与 2D 实例掩膜。
2. 同场景配对解耦：每个试验先采集视角帧、退回统一 q_home，再按预先确定的 (condition_id, seed)
   注入确定性参数化退化并规划执行，完整保留真实 PhysX 7 层失败漏斗与货架严格 3D 包络抽出判据。
3. 减少 Ch.3 数据选择偏差：支持 `selection_policy` 参数：
   - 'top1'           : 执行在线最终排名第 1 的可行候选（标准端到端评测）
   - 'stratified_mid' : 从在线规划通过的候选中分层抽取中位排名候选执行
   - 'stratified_low' : 从在线规划通过的候选中分层抽取末位排名候选执行（更紧净空/更高未知比等边缘态）
   所有候选统一经 build_candidate_evaluation_record() 落盘至 candidate_dataset.jsonl（未执行物理标签严格为 None）。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import (
    aggregate_m2b_metrics,
    check_task_offline_gt_feasible,
    compute_estimation_errors,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    EvaluatedCandidate,
    extract_m2b1_instance_masks,
    generate_and_plan_observed_candidates,
)
from mobile_manipulator.perception.sensor_degradation import apply_sensor_degradation
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspExecutionReport,
    GraspPlanner6D,
    UsdCollisionValidator,
    _move_arm_tracked,
    build_candidate_evaluation_record,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
    execute_grasp_6dof,
)
from launch.experiments.exp03b_observed_grasp_candidates.run_exp03b1 import (
    SHELF_FRONT_X,
    TABLE_H,
    VIEWPOINT_Q_RAD,
    _yaw_quat_wxyz,
    build_m2b1_trials,
)


@dataclass(frozen=True)
class PhysXJobSpec:
    trial_name: str
    condition_id: str
    seed: int
    selection_policy: str = 'top1'   # 'top1' | 'stratified_mid' | 'stratified_low'
    part: str = 'part_a_top1_noise'  # 'part_a_top1_noise' | 'part_b_stratified_non_top1'


def _pick_candidate_by_policy(feasible: list[EvaluatedCandidate], policy: str) -> EvaluatedCandidate | None:
    if not feasible:
        return None
    if policy == 'top1' or len(feasible) == 1:
        return feasible[0]
    if policy == 'stratified_mid':
        return feasible[len(feasible) // 2]
    if policy == 'stratified_low':
        return feasible[-1]
    raise ValueError(f'Unknown selection_policy {policy!r}')


def default_representative_jobs(scene_mode: str) -> list[PhysXJobSpec]:
    """预先确定的代表性全物理验证清单（跨难度条件 + 优/劣配对视角 + 分层非 Top-1 候选采样）。"""
    if scene_mode == 'shelf35':
        jobs = [
            # Part A: 35 cm 货架 15° 纸盒与水瓶在 N1/N2/N3 退化下的配对视角真实 PhysX 验证
            PhysXJobSpec('shf_box15_S_front_high',  'N1_moderate', 101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_box15_S_front_low',   'N1_moderate', 101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_box15_S_front_high',  'N2_moderate', 101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_box15_S_front_low',   'N2_moderate', 101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_box15_S_front_high',  'N3_moderate', 101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_box15_S_front_low',   'N3_moderate', 101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_bottle_S_front_high', 'N3_hard',     101, 'top1', 'part_a_top1_noise'),
            PhysXJobSpec('shf_bottle_S_front_low',  'N3_hard',     101, 'top1', 'part_a_top1_noise'),
            # Part B: 分层非 Top-1 可行候选采样（覆盖中/末位可行候选的真实抽出与碰撞风险）
            PhysXJobSpec('shf_box15_S_front_high',  'N0_clean',    101, 'stratified_low', 'part_b_stratified_non_top1'),
            PhysXJobSpec('shf_bottle_S_front_low',  'N3_moderate', 202, 'stratified_low', 'part_b_stratified_non_top1'),
        ]
        return jobs

    # 开放桌面（涵盖旋转纸盒好/差视角 + 遮挡水瓶好/差视角 + 分层非 Top-1 采样）
    jobs = [
        # Part A: N1 / N2 / N3_moderate / N3_hard 代表性配对对比
        PhysXJobSpec('tbl_box20_V_high_front',    'N1_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_low_front',     'N1_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_high_front',    'N2_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_low_front',     'N2_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_high_front',    'N3_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_low_front',     'N3_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_high_front',    'N3_hard',     202, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('tbl_box20_V_low_front',     'N3_hard',     202, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('occ_bottle_V_side_oblique', 'N3_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('occ_bottle_V_occ_front',    'N3_moderate', 101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('occ_bottle_V_side_oblique', 'N3_hard',     101, 'top1', 'part_a_top1_noise'),
        PhysXJobSpec('occ_box_V_side_oblique',    'N3_moderate', 202, 'top1', 'part_a_top1_noise'),
        # Part B: 分层非 Top-1 可行候选采样（降低仅执行 Top-1 的监督样本选择偏差）
        PhysXJobSpec('tbl_box20_V_low_front',     'N0_clean',    101, 'stratified_low', 'part_b_stratified_non_top1'),
        PhysXJobSpec('tbl_box20_V_high_front',    'N3_moderate', 202, 'stratified_mid', 'part_b_stratified_non_top1'),
        PhysXJobSpec('tbl_box20_V_high_front',    'N3_moderate', 202, 'stratified_low', 'part_b_stratified_non_top1'),
        PhysXJobSpec('occ_bottle_V_side_oblique', 'N3_moderate', 202, 'stratified_low', 'part_b_stratified_non_top1'),
    ]
    return jobs


def main():
    parser = argparse.ArgumentParser(description='M2B-2 Stage 2: Representative full-physics noise & stratified sampling validation.')
    parser.add_argument('--scene', choices=('tabletop', 'shelf35'), default='tabletop')
    parser.add_argument('--manifest', type=Path, default=None, help='Optional JSON list of PhysXJobSpec dicts')
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--rm4d', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--render-every', type=int, default=4)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=True,
        enable_cameras=True,
    )
    args = parser.parse_args()

    if args.manifest is not None:
        raw_jobs = json.loads(args.manifest.read_text(encoding='utf-8'))
        jobs = [PhysXJobSpec(**j) for j in raw_jobs]
    else:
        jobs = default_representative_jobs(args.scene)

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03b_observed_grasp_candidates' / f'{ts}_m2b2_stage2_{args.scene}')
    out_dir.mkdir(parents=True, exist_ok=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=TABLE_H)
    scene_name = 'exp03a5_shelf35' if args.scene == 'shelf35' else 'exp03a_table50'
    trial_map = {t.trial_name: t for t in build_m2b1_trials(args.scene)}

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=scene_name,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    try:
        render_flag = not args.headless
        render_every = max(1, int(args.render_every))
        runtime.reset(base_pose=(0.35, 0.0, 0.0))
        for _ in range(25):
            runtime.step(render=render_flag)

        static_fixture_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        gt_validator = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
        q_home_nom = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)

        print(f'[M2B-2 STAGE 2] Running {len(jobs)} full-physics trials (scene={scene_name}, device={args.device})...', flush=True)

        trial_rows: list[dict] = []
        candidate_records: list[dict] = []
        task_gt_feas_cache: dict[str, tuple[bool, int]] = {}

        for idx, job in enumerate(jobs, 1):
            spec = trial_map[job.trial_name]
            episode_id = f'{job.trial_name}__{job.condition_id}__s{job.seed}__{job.selection_policy}'

            tz_init = runtime.scene.resting_z(spec.object_name)
            qw, qx, qy, qz = _yaw_quat_wxyz(spec.target_yaw_deg)
            obj_poses = {spec.object_name: (spec.target_xy[0], spec.target_xy[1], tz_init, qw, qx, qy, qz)}
            if spec.occluder_name is not None and spec.occluder_xy is not None:
                obj_poses[spec.occluder_name] = (
                    spec.occluder_xy[0], spec.occluder_xy[1], runtime.scene.resting_z(spec.occluder_name),
                )

            runtime.reset(base_pose=spec.base_pose, active_target=spec.object_name, object_poses=obj_poses)
            for s_i in range(35):
                if runtime.step(render=bool(render_flag and (s_i % render_every == 0 or s_i == 34))) is None:
                    raise RuntimeError('Simulation stopped during settle')

            gt_target_pos, gt_target_quat = runtime.scene.object_pose(spec.object_name)
            gt_scene_poses = runtime.scene.collision_body_poses()
            gt_target_spec = runtime.scene.specs[spec.object_name]

            # 1) 采帧 + 退回 q_home 解耦起始构型
            q_view = np.asarray(VIEWPOINT_Q_RAD[spec.viewpoint_name], dtype=float)
            ok_v, v_reason, _ = _move_arm_tracked(
                runtime, q_view, speed=0.80, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=10,
            )
            if not ok_v:
                raise RuntimeError(f'Failed to reach viewpoint {spec.viewpoint_name}: {v_reason}')
            raw_frame = runtime.capture_rgbd(max_render_steps=10)
            if raw_frame is None:
                raise RuntimeError(f'Failed to capture RGB-D frame at {spec.viewpoint_name}')

            ok_h, h_reason, _ = _move_arm_tracked(
                runtime, q_home_nom, speed=0.85, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=12,
            )
            if not ok_h:
                raise RuntimeError(f'Failed to return to q_home: {h_reason}')
            q_start_canon = np.asarray(runtime.actual_arm_q(), dtype=float)

            # 2) 注入确定性参数化深度噪声与掩膜退化，仅将退化观测送入零真值在线管线
            raw_tmask, raw_omask = extract_m2b1_instance_masks(raw_frame, gt_target_spec.prim_path)
            deg_frame, deg_tmask, deg_omask, deg_meta = apply_sensor_degradation(
                raw_frame, raw_tmask, raw_omask,
                condition_id=job.condition_id, seed=job.seed, trial_name=spec.trial_name,
            )
            pipe_res = generate_and_plan_observed_candidates(
                deg_frame, deg_tmask, deg_omask,
                base_pose=spec.base_pose,
                q_plan_start=q_start_canon,
                rm4d=rm4d,
                planner=planner,
                static_fixture_shapes=static_fixture_shapes,
                table_height_m=TABLE_H,
                retract_mode=spec.retract_mode,
                shelf_front_edge_x=SHELF_FRONT_X,
                shape_family_hint=spec.shape_family,
                k_plan_budget=args.k_plan,
            )
            est = pipe_res.estimate
            est_errs = compute_estimation_errors(est, gt_target_spec, gt_target_pos, gt_target_quat)

            # 按策略挑选要进入真实 PhysX 执行的规划可行候选
            feasible_cands = [c for c in pipe_res.candidates if c.plan is not None and c.plan.valid]
            chosen = _pick_candidate_by_policy(feasible_cands, job.selection_policy)

            exec_report: GraspExecutionReport | None = None
            if chosen is not None:
                online_val = UsdCollisionValidator.from_observed_scene(
                    static_fixture_shapes, pipe_res.observed_obstacle_shapes,
                )
                exec_report = execute_grasp_6dof(
                    runtime, planner, online_val, chosen.grasp,
                    trial_name=episode_id,
                    object_name=spec.object_name,
                    angle_label=chosen.grasp.label,
                    base_pose=spec.base_pose,
                    render=render_flag,
                    render_every=render_every,
                    online_planning_mode=True,
                    planning_scene_poses={},
                    planning_target_spec=est.to_estimated_spec('estimated_target'),
                    planning_target_world_pose=est.world_pose_matrix(),
                    precomputed_plan=chosen.plan,
                )

            # 3) 独立离线 GT 复核与规范候选数据集落盘
            if spec.task_id not in task_gt_feas_cache:
                task_gt_feas_cache[spec.task_id] = check_task_offline_gt_feasible(
                    gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos, gt_target_quat=gt_target_quat,
                    gt_validator=gt_validator, gt_scene_poses=gt_scene_poses, planner=planner, rm4d=rm4d,
                    q_home=q_home_nom, base_pose=spec.base_pose, retract_mode=spec.retract_mode,
                    table_height_m=TABLE_H, shelf_front_edge_x=SHELF_FRONT_X,
                )
            gt_task_feas, _ = task_gt_feas_cache[spec.task_id]

            gt_post: list[bool] = []
            gt_pre_pairs: list[tuple[int, bool]] = []
            chosen_gt_ok = None
            chosen_gt_reason = None
            for cand in pipe_res.candidates:
                gt_ok, gt_reason = offline_gt_verify_candidate(
                    cand, gt_validator=gt_validator, planner=planner, q_home=q_home_nom,
                    base_pose=spec.base_pose, gt_scene_poses=gt_scene_poses,
                    gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos, gt_target_quat=gt_target_quat,
                )
                gt_post.append(gt_ok)
                gt_pre_pairs.append((cand.pre_plan_rank, gt_ok))
                is_exec = (chosen is not None and cand.candidate_id == chosen.candidate_id and exec_report is not None)
                if is_exec:
                    chosen_gt_ok = bool(gt_ok)
                    chosen_gt_reason = gt_reason

                feat_rec = dict(cand.features)
                feat_rec.update(
                    pre_plan_rank=cand.pre_plan_rank,
                    post_plan_rank=cand.rank,
                    rank=cand.rank,
                    fast_score=cand.fast_score,
                    online_score=cand.online_score,
                )
                meta_rec = dict(
                    episode_id=episode_id,
                    trial_name=spec.trial_name,
                    task_id=spec.task_id,
                    viewpoint_name=spec.viewpoint_name,
                    object_name=spec.object_name,
                    scene_mode=args.scene,
                    noise_condition=job.condition_id,
                    noise_group=deg_meta['group'],
                    noise_severity=deg_meta['severity'],
                    noise_seed=int(job.seed),
                    selection_policy=job.selection_policy,
                    part=job.part,
                    target_mask_iou=deg_meta['target_iou'],
                    depth_drop_ratio=deg_meta['valid_drop_ratio'],
                    frame_bias_mm=deg_meta['frame_bias_mm'],
                )
                rec = build_candidate_evaluation_record(
                    candidate_id=f'{episode_id}__{cand.candidate_id}',
                    features=feat_rec,
                    metadata=meta_rec,
                    grasp=cand.grasp,
                    report=exec_report if is_exec else None,
                    plan=cand.plan,
                    l1_ok=cand.l1_ok,
                    l1_reason=cand.l1_reason,
                )
                rec['offline_gt_feasible'] = bool(gt_ok)
                rec['offline_gt_reason'] = gt_reason
                candidate_records.append(rec)

            gt_pre_pairs.sort(key=lambda x: x[0])
            gt_pre = [fl for _, fl in gt_pre_pairs]

            executed = bool(exec_report is not None and exec_report.executed)
            phys_ok = exec_report.physical_grasp_success if exec_report is not None else None
            phys_col = exec_report.physical_collision if exec_report is not None else None
            plan_col_rej = bool(
                (exec_report is not None and exec_report.planning_collision_rejected)
                or (not executed and (pipe_res.num_l3_collision_rejected + pipe_res.num_l4_collision_rejected) > 0)
            )
            if phys_ok is True:
                outcome_tag = 'PASS'
            elif not est.valid:
                outcome_tag = f'EST_FAIL:{est.failure_reason[:18]}'
            elif not executed:
                outcome_tag = 'ONLINE_NO_PLAN'
            else:
                outcome_tag = f'PHYS_FAIL@{exec_report.failure_stage[:2]}'

            row = dict(
                episode_id=episode_id,
                part=job.part,
                condition_id=job.condition_id,
                noise_group=deg_meta['group'],
                noise_severity=deg_meta['severity'],
                seed=int(job.seed),
                selection_policy=job.selection_policy,
                trial_name=spec.trial_name,
                task_id=spec.task_id,
                group=spec.group,
                object_name=spec.object_name,
                viewpoint_name=spec.viewpoint_name,
                base_pose=list(spec.base_pose),
                retract_mode=spec.retract_mode,
                degradation=deg_meta,
                estimate=est.to_dict(),
                estimation_errors=est_errs,
                num_planned=pipe_res.num_planned,
                num_planning_feasible=pipe_res.num_planning_feasible,
                num_l2_ik_rejected=pipe_res.num_l2_ik_rejected,
                num_l3_collision_rejected=pipe_res.num_l3_collision_rejected,
                num_l4_collision_rejected=pipe_res.num_l4_collision_rejected,
                candidate_generated=bool(est.valid and pipe_res.num_coarse_generated > 0),
                online_planning_has_solution=bool(chosen is not None),
                chosen_post_plan_rank=chosen.rank if chosen else None,
                chosen_pre_plan_rank=chosen.pre_plan_rank if chosen else None,
                chosen_label=chosen.grasp.label if chosen else None,
                chosen_palm_gap_mm=round(float(chosen.features['palm_vs_est_target_gap_m']) * 1000.0, 2) if chosen else None,
                chosen_gt_ok=chosen_gt_ok,
                chosen_gt_reason=chosen_gt_reason,
                executed=executed,
                physical_grasp_success=phys_ok,
                planning_collision_rejected=plan_col_rej,
                physical_collision=phys_col,
                outcome_tag=outcome_tag,
                failure_reason=exec_report.reason if exec_report else (est.failure_reason if not est.valid else 'online_no_plan'),
                execution_report=exec_report.to_dict() if exec_report else None,
                offline_task_gt_feasible=bool(gt_task_feas or any(gt_post)),
                offline_gt_pre_plan_recall_at_1=any(gt_pre[:1]),
                offline_gt_pre_plan_recall_at_3=any(gt_pre[:3]),
                offline_gt_pre_plan_recall_at_5=any(gt_pre[:5]),
                offline_gt_recall_at_1=any(gt_post[:1]),
                offline_gt_recall_at_3=any(gt_post[:3]),
                offline_gt_recall_at_5=any(gt_post[:5]),
                offline_gt_recall_at_budget=any(gt_post),
                timings_ms=pipe_res.timings_ms,
            )
            trial_rows.append(row)

            ce_s = f'{est_errs["center_err_mm"]:5.1f}mm' if est_errs['center_err_mm'] is not None else '  None'
            rk_s = f'r={chosen.rank:2d}/{len(feasible_cands):2d}' if chosen else 'r=None '
            print(
                f'  [{idx:2d}/{len(jobs)}] {job.condition_id:11s} s{job.seed} {job.selection_policy:14s} | {spec.trial_name:25s} | '
                f'IoU={deg_meta["target_iou"]:.2f} c_err={ce_s} | {rk_s} gtOK={str(chosen_gt_ok):>5s} | '
                f'{outcome_tag:18s} | {row["failure_reason"][:42]}',
                flush=True,
            )

        by_part = {p: aggregate_m2b_metrics([r for r in trial_rows if r['part'] == p]) for p in sorted({r['part'] for r in trial_rows})}
        by_cond_top1 = {}
        top1_rows = [r for r in trial_rows if r['part'] == 'part_a_top1_noise']
        for cid in sorted({r['condition_id'] for r in top1_rows}):
            by_cond_top1[cid] = aggregate_m2b_metrics([r for r in top1_rows if r['condition_id'] == cid])

        summary = dict(
            timestamp=ts,
            scene=scene_name,
            scene_mode=args.scene,
            k_plan_budget=args.k_plan,
            out_dir=str(out_dir),
            overall=aggregate_m2b_metrics(trial_rows),
            by_part=by_part,
            by_condition_part_a=by_cond_top1,
            candidate_records_count=len(candidate_records),
            executed_positive_count=sum(1 for r in trial_rows if r['physical_grasp_success'] is True),
            executed_negative_count=sum(1 for r in trial_rows if r['physical_grasp_success'] is False),
            trials=trial_rows,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        with (out_dir / 'candidate_dataset.jsonl').open('w', encoding='utf-8') as f:
            for rec in candidate_records:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')

        print(f'\n[M2B-2 STAGE 2 ({args.scene}) DONE] exec_pos={summary["executed_positive_count"]} exec_neg={summary["executed_negative_count"]} | out={out_dir}', flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        runtime.close()
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
