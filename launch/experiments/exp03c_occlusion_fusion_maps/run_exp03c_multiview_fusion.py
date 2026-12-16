"""M2C（Exp03C）一体化同色受限货架静止底盘多视角 FK 融合、S1–S7 配对评测与 Ch.3 正式数据集采集。

严格遵守研究边界与科研红线（2026-12-16 收敛版）：
1. 独立一体化同色货架（exp03c_shelf35 / exp03c_shelf30）与丰富物体库（含带瓶肩复合水瓶 shouldered_bottle.usda
   及同类别新实例），所有非激活物体停放于 x=-2.50 m 机器人后方，100% 移出视野；
2. 固定局部 task_frame + 首版 IdealSimBasePoseProvider（仿真理想底盘位姿 + 机械臂 FK + 相机外参统一多视角坐标，
   不引入 ICP / 定位网络）；所有 Ch.3 特征严格采用机器人相对坐标（rel_* / grasp_rel_base_*），不暴露世界绝对坐标；
3. target_found=False 仅禁止当前抓取（can_grasp_now=False），绝不终止多步观察任务，允许后续视角继续寻找并融合；
4. 在线执行门控严格仅依赖 `selected is not None`（严禁任何场景真值或预期可行标签参与执行决策）；
5. 全部候选通过 build_candidate_evaluation_record(..., strict_feature_whitelist=True) 写入 formal_ch3_dataset.jsonl，
   未执行候选物理标签严格为 None。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import traceback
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
    compute_estimation_errors,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.multiview_fusion import (
    MultiViewSceneFusion,
    generate_and_plan_multiview_candidates,
)
from mobile_manipulator.perception.segmenter import (
    DegradedSegmenter,
    OracleSegmenter,
    SemanticSegmenter,
    target_class_to_shape_family,
)
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    _move_arm_tracked,
    build_candidate_evaluation_record,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
    execute_grasp_6dof,
)
from mobile_manipulator.tasks.shelf_scenarios import (
    SHELF_VIEWPOINTS_Q_RAD,
    ShelfScenarioSpec,
    build_m2c_s1_s7_scenarios,
)


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _save_preview_montage(rgb_list: list[tuple[str, np.ndarray]], out_path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(rgb_list)
    if n == 0:
        return
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.6 * rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis('off')
    for ax, (title, img) in zip(axes_flat, rgb_list):
        ax.imshow(img[:, :, :3])
        ax.set_title(title, fontsize=9)
    fig.savefig(str(out_path), dpi=130)
    plt.close(fig)


def _reset_scenario(runtime, spec: ShelfScenarioSpec, *, render_flag: bool, render_every: int):
    obj_poses = {}
    for nm, (ox, oy, oyaw) in spec.active_objects.items():
        qw, qx, qy, qz = _yaw_quat_wxyz(oyaw)
        obj_poses[nm] = (ox, oy, runtime.scene.resting_z(nm), qw, qx, qy, qz)
    runtime.reset(
        base_pose=spec.base_pose,
        active_target=spec.target_object,
        object_poses=obj_poses,
    )
    for s_i in range(35):
        if runtime.step(render=bool(render_flag and (s_i % render_every == 0 or s_i == 34))) is None:
            raise RuntimeError('Simulation stopped during settle')


def _save_multiview_cache(
    cache_dir: Path,
    spec: ShelfScenarioSpec,
    views_data: list[dict],
    gt_target_pos: np.ndarray,
    gt_target_quat: np.ndarray,
    gt_scene_poses: dict[str, np.ndarray],
    q_start_canon: np.ndarray,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    sc_dir = cache_dir / spec.scenario_id
    sc_dir.mkdir(parents=True, exist_ok=True)
    body_names = sorted(gt_scene_poses.keys())
    body_mats = np.stack([np.asarray(gt_scene_poses[k], dtype=np.float64) for k in body_names], axis=0)

    view_files = []
    for vi, vd in enumerate(views_data):
        fn = f'view_{vi}_{vd["view_name"]}.npz'
        np.savez_compressed(
            sc_dir / fn,
            rgb=np.asarray(vd['rgb'], dtype=np.uint8),
            depth_m=np.asarray(vd['depth_m'], dtype=np.float32),
            valid_depth=np.asarray(vd['valid_depth'], dtype=bool),
            K=np.asarray(vd['K'], dtype=np.float64),
            T_world_optical=np.asarray(vd['T_world_optical'], dtype=np.float64),
            oracle_target_mask=np.asarray(vd['oracle_target_mask'], dtype=bool),
            oracle_obstacle_mask=np.asarray(vd['oracle_obstacle_mask'], dtype=bool),
            q_view_actual=np.asarray(vd['q_view_actual'], dtype=np.float64),
        )
        view_files.append(dict(view_index=vi, view_name=vd['view_name'], file=fn))

    np.savez_compressed(
        sc_dir / 'scenario_gt.npz',
        base_pose=np.asarray(spec.base_pose, dtype=np.float64),
        q_start_canon=np.asarray(q_start_canon, dtype=np.float64),
        gt_target_pos=np.asarray(gt_target_pos, dtype=np.float64),
        gt_target_quat=np.asarray(gt_target_quat, dtype=np.float64),
        gt_scene_body_names=np.asarray(body_names, dtype=str),
        gt_scene_body_poses=body_mats,
    )
    meta = dict(
        scenario_id=spec.scenario_id,
        category=spec.category,
        scene_name=spec.scene_name,
        target_object=spec.target_object,
        target_class=spec.target_class,
        active_objects={k: list(v) for k, v in spec.active_objects.items()},
        base_pose=list(spec.base_pose),
        view_sequence=list(spec.view_sequence),
        views=view_files,
        description=spec.description,
    )
    (sc_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='M2C Unified Shelf Multi-View Fusion + S1-S7 PhysX Verification')
    parser.add_argument('--scene', choices=('exp03c_shelf35', 'exp03c_shelf30'), default='exp03c_shelf35')
    parser.add_argument('--segmenter', choices=('oracle', 'degraded', 'semantic'), default='oracle')
    parser.add_argument('--deg-condition', type=str, default='N2_moderate')
    parser.add_argument('--deg-seed', type=int, default=101)
    parser.add_argument(
        '--checkpoint', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt',
    )
    parser.add_argument(
        '--rm4d', type=Path,
        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
    )
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--render-every', type=int, default=4)
    parser.add_argument('--paired-1view-physx', action='store_true', default=True)
    parser.add_argument('--collect-stratified', action='store_true', default=True)
    parser.add_argument(
        '--save-obs-cache', type=Path,
        default=ROOT / 'generated/experiments/exp03c_occlusion_fusion_maps/m2c_obs_cache',
    )
    parser.add_argument('--scenarios', nargs='*', default=None)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=True,
        enable_cameras=True,
    )
    args = parser.parse_args()

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03c_occlusion_fusion_maps' / f'{ts}_m2c_{args.scene}_{args.segmenter}')
    out_dir.mkdir(parents=True, exist_ok=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=0.50)

    if args.segmenter == 'oracle':
        segmenter = OracleSegmenter(min_target_pixels=100)
    elif args.segmenter == 'degraded':
        segmenter = DegradedSegmenter(condition_id=args.deg_condition, seed=args.deg_seed, min_target_pixels=100)
    else:
        segmenter = SemanticSegmenter(args.checkpoint, device='cpu')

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

    try:
        render_flag = not args.headless
        render_every = max(1, int(args.render_every))
        runtime.reset(base_pose=(0.32, 0.0, 0.0))
        for _ in range(20):
            runtime.step(render=render_flag)

        scene_cfg = runtime.scene.cfg
        static_fixture_shapes = build_static_fixture_shapes(scene_cfg)
        gt_validator = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(scene_cfg))
        q_home_nom = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)
        oracle_helper = OracleSegmenter(min_target_pixels=1)

        scenarios = build_m2c_s1_s7_scenarios(scene_filter=args.scene)
        if args.scenarios:
            scenarios = [s for s in scenarios if any(tok in s.scenario_id for tok in args.scenarios)]
        if not scenarios:
            raise ValueError(f'No scenarios matched scene={args.scene}, filter={args.scenarios}')

        print(
            f'[M2C] Running {len(scenarios)} S1-S7 unified shelf multi-view fusion scenarios '
            f'(scene={args.scene}, seg={args.segmenter}, k_plan={args.k_plan})...',
            flush=True,
        )

        scenario_rows: list[dict] = []
        candidate_records: list[dict] = []
        preview_frames: list[tuple[str, np.ndarray]] = []

        for idx, spec in enumerate(scenarios, 1):
            _reset_scenario(runtime, spec, render_flag=render_flag, render_every=render_every)

            # 离线真值快照（严禁传入在线模块）
            gt_scene_poses = runtime.scene.collision_body_poses()
            gt_target_spec = runtime.scene.specs[spec.target_object]
            gt_target_pos, gt_target_quat = runtime.scene.object_pose(spec.target_object)

            # 1) 静止底盘顺序采集多视角腕部 RGB-D 观测
            views_captured: list[dict] = []
            for v_i, v_name in enumerate(spec.view_sequence):
                q_v = np.asarray(SHELF_VIEWPOINTS_Q_RAD[v_name], dtype=float)
                ok_v, v_reason, _ = _move_arm_tracked(
                    runtime, q_v, speed=0.80, tol=0.025, timeout_s=10.0,
                    render=render_flag, render_every=render_every, settle_steps=10,
                )
                if not ok_v:
                    raise RuntimeError(f'Failed to reach {v_name} on {spec.scenario_id}: {v_reason}')
                q_actual = np.asarray(runtime.actual_arm_q(), dtype=float)
                frame = runtime.capture_rgbd(max_render_steps=10)
                if frame is None or frame.rgb is None:
                    raise RuntimeError(f'Failed to capture RGB-D at {v_name} on {spec.scenario_id}')
                rgb_u8 = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                # 仅用于离线可见性统计/缓存保存及 Oracle 对照
                orc_v = oracle_helper.predict(
                    rgb=rgb_u8,
                    target_class=spec.target_class,
                    context=dict(frame=frame, target_prim_prefix=gt_target_spec.prim_path),
                )
                # 若存在隐藏障碍物（如 S5 中 can），离线记录该物体在当前视角的像素可见数
                hidden_obs_px = {}
                for obj_nm in spec.active_objects:
                    if obj_nm == spec.target_object:
                        continue
                    sp_o = runtime.scene.specs[obj_nm]
                    oo = oracle_helper.predict(
                        rgb=rgb_u8,
                        target_class=sp_o.resolved_semantic_class,
                        context=dict(frame=frame, target_prim_prefix=sp_o.prim_path),
                    )
                    hidden_obs_px[obj_nm] = int(oo.segmentation_metadata['raw_target_pixels'])

                views_captured.append(dict(
                    view_name=v_name,
                    frame=frame,
                    rgb=rgb_u8,
                    depth_m=frame.depth_m,
                    valid_depth=frame.valid_depth,
                    K=frame.K,
                    T_world_optical=frame.T_world_optical,
                    q_view_actual=q_actual,
                    oracle_target_mask=orc_v.target_mask,
                    oracle_obstacle_mask=orc_v.obstacle_mask,
                    oracle_target_px=int(orc_v.segmentation_metadata['raw_target_pixels']),
                    active_obs_px=hidden_obs_px,
                ))
                if v_i == 0 and len(preview_frames) < 6:
                    preview_frames.append((f'{spec.scenario_id}\n({v_name})', rgb_u8.copy()))
                elif spec.scenario_id in ('S2a_front_occ_shouldered_bottle', 'S2b_heavy_occ_can_wide_recovery', 'S5_compound_hidden_obstacle') and v_i == 1 and len(preview_frames) < 9:
                    preview_frames.append((f'{spec.scenario_id}\n({v_name})', rgb_u8.copy()))

            # 统一退回 q_home 解耦观察终态构型与抓取起始构型
            ok_h, h_reason, _ = _move_arm_tracked(
                runtime, q_home_nom, speed=0.85, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=12,
            )
            if not ok_h:
                raise RuntimeError(f'Failed to return q_home on {spec.scenario_id}: {h_reason}')
            q_start_canon = np.asarray(runtime.actual_arm_q(), dtype=float)

            # 缓存原始多视角帧（供后续纯 CPU N3_moderate 噪声对比与统一货架分割训练复用）
            if args.save_obs_cache is not None:
                _save_multiview_cache(
                    args.save_obs_cache, spec, views_captured,
                    gt_target_pos, gt_target_quat, gt_scene_poses, q_start_canon,
                )

            # 2) 固定局部 task_frame + IdealSimBasePoseProvider 多视角融合对比（1-View vs 2-View vs 3-View）
            task_frame = TaskFrame.identity()
            pose_provider = IdealSimBasePoseProvider(runtime=runtime, task_frame=task_frame)
            fusion = MultiViewSceneFusion(
                pose_provider=pose_provider,
                static_fixture_shapes=static_fixture_shapes,
                rm4d=rm4d,
                floor_z_m=scene_cfg.shelf_floor_height,
                shelf_clearance_m=scene_cfg.shelf_clearance_m,
                shelf_front_edge_x=scene_cfg.shelf_front_edge_x,
            )

            stage_results: list[dict] = []
            stage_pipes: list = []
            for v_i, vd in enumerate(views_captured):
                seg_res = segmenter.predict(
                    rgb=vd['rgb'],
                    target_class=spec.target_class,
                    depth_m=vd['depth_m'],
                    context=dict(
                        oracle_target_mask=vd['oracle_target_mask'],
                        oracle_obstacle_mask=vd['oracle_obstacle_mask'],
                        trial_key=f'{spec.scenario_id}_v{v_i}',
                    ),
                )
                upd = fusion.update(vd['frame'], seg_res)
                pipe = generate_and_plan_multiview_candidates(
                    fusion,
                    q_plan_start=q_start_canon,
                    rm4d=rm4d,
                    planner=planner,
                    target_class=spec.target_class,
                    retract_mode='shelf_extract',
                    k_plan_budget=int(args.k_plan),
                )
                err = compute_estimation_errors(pipe.estimate, gt_target_spec, gt_target_pos, gt_target_quat)
                t1_gt_ok, t1_gt_reason = (False, 'no_feasible_plan')
                if pipe.selected is not None:
                    t1_gt_ok, t1_gt_reason = offline_gt_verify_candidate(
                        pipe.selected,
                        gt_validator=gt_validator,
                        planner=planner,
                        q_home=q_start_canon,
                        base_pose=spec.base_pose,
                        gt_scene_poses=gt_scene_poses,
                        gt_target_spec=gt_target_spec,
                        gt_target_pos=gt_target_pos,
                        gt_target_quat=gt_target_quat,
                    )
                stage_results.append(dict(
                    num_views=v_i + 1,
                    view_name=vd['view_name'],
                    latest_target_found=upd.latest_target_found,
                    target_ever_found=upd.target_ever_found,
                    can_grasp_now=upd.can_grasp_now,
                    oracle_target_px=vd['oracle_target_px'],
                    active_obs_px=vd['active_obs_px'],
                    mv_features=upd.mv_features,
                    update_ms=upd.update_ms,
                    est_valid=bool(pipe.estimate.valid),
                    est_failure_reason=pipe.estimate.failure_reason,
                    center_err_mm=err['center_err_mm'],
                    width_err_mm=err['width_err_mm'],
                    num_obs_clusters=len(pipe.observed_obstacle_shapes),
                    num_planned=int(pipe.num_planned),
                    num_feasible=int(pipe.num_planning_feasible),
                    top1_gt_ok=bool(t1_gt_ok),
                    top1_gt_reason=t1_gt_reason,
                ))
                stage_pipes.append((pipe, list(fusion.observed_obstacle_shapes) if hasattr(fusion, 'observed_obstacle_shapes') else pipe.observed_obstacle_shapes))

            pipe_1v = stage_pipes[0][0]
            pipe_mv = stage_pipes[-1][0]

            # 3) 真实 PhysX 执行（纯在线门控：仅由 selected is not None 决定！）
            def _exec_and_record(pipe_obj, mode_tag: str, cand_to_exec, *, need_reset: bool):
                exec_rep = None
                if cand_to_exec is not None:
                    if need_reset:
                        _reset_scenario(runtime, spec, render_flag=render_flag, render_every=render_every)
                    online_val = UsdCollisionValidator.from_observed_scene(
                        static_fixture_shapes, pipe_obj.observed_obstacle_shapes,
                    )
                    exec_rep = execute_grasp_6dof(
                        runtime,
                        planner,
                        online_val,
                        cand_to_exec.grasp,
                        trial_name=f'{spec.scenario_id}__{mode_tag}',
                        object_name=spec.target_object,
                        angle_label=cand_to_exec.grasp.label,
                        base_pose=spec.base_pose,
                        render=render_flag,
                        render_every=render_every,
                        online_planning_mode=True,
                        precomputed_plan=cand_to_exec.plan,
                    )
                # 将该次评估的全部候选写入 Ch.3 正式数据集（严格白名单 + 未执行为 None）
                for c_item in pipe_obj.candidates:
                    is_sel = (cand_to_exec is not None and c_item.candidate_id == cand_to_exec.candidate_id and exec_rep is not None)
                    f_obs = dict(c_item.features)
                    f_obs['post_plan_rank'] = int(c_item.rank)
                    f_obs['online_score'] = float(c_item.online_score)
                    rec = build_candidate_evaluation_record(
                        candidate_id=f'{spec.scenario_id}__{mode_tag}__{c_item.candidate_id}',
                        features=f_obs,
                        grasp=c_item.grasp,
                        metadata=dict(
                            scenario_id=spec.scenario_id,
                            category=spec.category,
                            scene_name=spec.scene_name,
                            target_object=spec.target_object,
                            target_class=spec.target_class,
                            shape_family_prior=target_class_to_shape_family(spec.target_class),
                            eval_mode=mode_tag,
                            segmenter=args.segmenter,
                            selected_rank=int(cand_to_exec.rank) if cand_to_exec is not None else None,
                        ),
                        strict_feature_whitelist=True,
                        report=exec_rep if is_sel else None,
                        plan=c_item.plan,
                        l1_ok=c_item.l1_ok,
                        l1_reason=c_item.l1_reason,
                    )
                    candidate_records.append(rec)
                return exec_rep

            # 3a) 执行 Multi-View (3-View) Top-1
            rep_mv = _exec_and_record(pipe_mv, 'mv3_top1', pipe_mv.selected, need_reset=False)

            # 3b) 在核心遮挡/恢复/隐藏障碍场景配对执行 1-View Top-1（定量对比单视角 vs 多视角真物理收益）
            rep_1v = None
            if args.paired_1view_physx and spec.category in ('S2', 'S4', 'S5'):
                rep_1v = _exec_and_record(pipe_1v, 'v1_top1', pipe_1v.selected, need_reset=True)

            # 3c) 分层非 Top-1 候选采样（为 Ch.3 正式数据集补充边界与非首选真物理标签）
            strat_summary = None
            if args.collect_stratified and spec.category in ('S1', 'S2', 'S4', 'S5'):
                feas_cands = [c for c in pipe_mv.candidates if c.plan is not None and c.plan.valid]
                if len(feas_cands) >= 2:
                    pick_c = feas_cands[-1]  # 最低可行分边界候选，高信息量 Ch.3 样本
                    rep_st = _exec_and_record(pipe_mv, f'mv3_strat_r{pick_c.rank}', pick_c, need_reset=True)
                    strat_summary = dict(
                        rank=int(pick_c.rank),
                        num_feasible=len(feas_cands),
                        phys_success=rep_st.physical_grasp_success if rep_st else None,
                        phys_collision=rep_st.physical_collision if rep_st else None,
                        failure_stage=rep_st.failure_stage if rep_st else '',
                        reason=rep_st.reason if rep_st else '',
                    )

            s1 = stage_results[0]
            s3 = stage_results[-1]
            row = dict(
                scenario_id=spec.scenario_id,
                category=spec.category,
                scene_name=spec.scene_name,
                target_object=spec.target_object,
                target_class=spec.target_class,
                stages=stage_results,
                v1_target_found=s1['latest_target_found'],
                v1_center_err_mm=s1['center_err_mm'],
                v1_unknown_ratio=s1['mv_features']['mv_local_unknown_ratio'],
                v1_top1_gt_ok=s1['top1_gt_ok'],
                v1_phys_executed=bool(rep_1v.executed) if rep_1v is not None else False,
                v1_phys_success=rep_1v.physical_grasp_success if rep_1v is not None else None,
                v1_phys_collision=rep_1v.physical_collision if rep_1v is not None else None,
                v1_phys_reason=rep_1v.reason if rep_1v is not None else ('not_found_or_no_plan' if spec.category in ('S2', 'S4', 'S5') else 'not_run'),
                mv_target_ever_found=s3['target_ever_found'],
                mv_center_err_mm=s3['center_err_mm'],
                mv_unknown_ratio=s3['mv_features']['mv_local_unknown_ratio'],
                mv_dispersion_mm=s3['mv_features']['mv_target_center_dispersion_mm'],
                mv_top1_gt_ok=s3['top1_gt_ok'],
                mv_phys_executed=bool(rep_mv.executed) if rep_mv is not None else False,
                mv_phys_success=rep_mv.physical_grasp_success if rep_mv is not None else None,
                mv_phys_collision=rep_mv.physical_collision if rep_mv is not None else None,
                mv_phys_failure_stage=rep_mv.failure_stage if rep_mv is not None else ('L0_target_not_found' if not s3['target_ever_found'] else 'L2_L3_no_feasible_plan'),
                mv_phys_reason=rep_mv.reason if rep_mv is not None else ('target_not_found' if not s3['target_ever_found'] else 'no_feasible_plan'),
                mv_extract_end_clr_mm=round(rep_mv.extracted_end_clearance_m * 1000.0, 2) if (rep_mv and rep_mv.extracted_end_clearance_m is not None) else None,
                mv_hold_end_clr_mm=round(rep_mv.hold_end_clearance_m * 1000.0, 2) if (rep_mv and rep_mv.hold_end_clearance_m is not None) else None,
                mv_hold_min_dz_cm=round(rep_mv.hold_min_dz_m * 100.0, 2) if rep_mv is not None else 0.0,
                stratified_sample=strat_summary,
            )
            scenario_rows.append(row)
            print(
                f'  [{idx:2d}/{len(scenarios)}] {spec.scenario_id:32s} | '
                f'1V: fnd={int(s1["latest_target_found"])} cErr={s1["center_err_mm"]}mm unk={s1["mv_features"]["mv_local_unknown_ratio"]:.2f} gtOK={int(s1["top1_gt_ok"])} -> '
                f'3V: fnd={int(s3["target_ever_found"])} cErr={s3["center_err_mm"]}mm unk={s3["mv_features"]["mv_local_unknown_ratio"]:.2f} gtOK={int(s3["top1_gt_ok"])} | '
                f'MV_Phys={row["mv_phys_success"]} (clr={row["mv_hold_end_clr_mm"]}mm, col={row["mv_phys_collision"]}) | '
                f'1V_Phys={row["v1_phys_success"]}',
                flush=True,
            )

        if preview_frames:
            _save_preview_montage(preview_frames, out_dir / 'shelf_preview.png')

        with (out_dir / 'formal_ch3_dataset.jsonl').open('w', encoding='utf-8') as f:
            for r in candidate_records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

        exec_recs = [r for r in candidate_records if r['executed']]
        unexec_recs = [r for r in candidate_records if not r['executed']]
        summary = dict(
            scene=args.scene,
            segmenter=args.segmenter,
            n_scenarios=len(scenario_rows),
            v1_target_found_count=int(sum(r['v1_target_found'] for r in scenario_rows)),
            mv_target_found_count=int(sum(r['mv_target_ever_found'] for r in scenario_rows)),
            v1_top1_gt_pass=int(sum(r['v1_top1_gt_ok'] for r in scenario_rows)),
            mv_top1_gt_pass=int(sum(r['mv_top1_gt_ok'] for r in scenario_rows)),
            v1_mean_unknown_ratio=round(float(np.mean([r['v1_unknown_ratio'] for r in scenario_rows])), 4),
            mv_mean_unknown_ratio=round(float(np.mean([r['mv_unknown_ratio'] for r in scenario_rows])), 4),
            mv_phys_executed=int(sum(r['mv_phys_executed'] for r in scenario_rows)),
            mv_phys_pass=int(sum(r['mv_phys_success'] is True for r in scenario_rows)),
            mv_phys_collisions=int(sum(r['mv_phys_collision'] is True for r in scenario_rows)),
            ch3_dataset_total_records=len(candidate_records),
            ch3_dataset_executed_records=len(exec_recs),
            ch3_dataset_exec_pos=int(sum(r['physical_grasp_success'] is True for r in exec_recs)),
            ch3_dataset_exec_neg=int(sum(r['physical_grasp_success'] is False for r in exec_recs)),
            ch3_unexecuted_null_verified=all(
                (r['physical_grasp_success'] is None and r['physical_collision'] is None) for r in unexec_recs
            ),
        )
        (out_dir / 'summary.json').write_text(
            json.dumps(dict(summary=summary, scenarios=scenario_rows), indent=2, ensure_ascii=False),
            encoding='utf-8',
        )
        print('\n[M2C SUMMARY]', json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        print(f'[M2C DONE] Outputs saved to {out_dir}', flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()
