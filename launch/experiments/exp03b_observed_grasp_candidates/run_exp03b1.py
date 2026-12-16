"""M2B-1（Exp03B-1）：单帧理想实例掩膜 + 真实渲染深度 -> 连续自适应 6-DoF 抓取候选生成与真实 PhysX 验证。

严格遵守以下科研红线：
1. 明确理想掩膜假设：M2B-1 使用 Isaac Lab 原生 instance_id_segmentation_fast 提供 2D 目标/非目标像素掩膜，
   搭配真实渲染光学 Z 深度，彻底脱离 HSV 颜色约束，同时严禁向在线感知/规划泄露任何动态物体真值位姿或尺寸。
2. 完整零真值隔离：在线规划校验器仅使用机器人离线碰撞缓存 + 已知静态固定结构（Table/ShelfTop）+ 观测聚类障碍 AABB，
   并在 execute_grasp_6dof(..., online_planning_mode=True) 中执行运行时防泄漏断言。
3. 同场景配对多视角设计（解耦感知收益 vs 机械臂起始构型）：
   同一任务固定完全相同的底盘、物体、障碍物与规划计算预算（k_plan_budget=16）；每个视角完成腕部相机采帧后，
   机械臂统一退回标准初始构型 q_home 再执行规划与物理抓取，确保视角间差异 100% 源于单帧感知质量。
4. 严格分离五项核心指标（真值仅用于离线事后评测）：
   - 候选生成覆盖率（Candidate Generation Coverage）
   - 候选规划通过率（Candidate Planning Pass Rate）
   - 可行任务 Recall@K（K=1,3,5，离线真值复核）
   - Top-1 端到端物理成功率（分母为全部试验）
   - 条件执行成功率（分母仅为进入物理执行的试验）
5. 所有生成候选统一经 build_candidate_evaluation_record() 落盘至 candidate_dataset.jsonl（未执行候选物理标签严格为 None）。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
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
    save_obs_cache_item,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    EvaluatedCandidate,
    extract_m2b1_instance_masks,
    generate_and_plan_observed_candidates,
)
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS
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

TABLE_H = 0.50
SHELF_FRONT_X = 0.90
OBJ_SPECS = {s.name: s for s in EXP03A_DEFAULT_OBJECTS}

# 离线 USD 校验确认的无碰腕部观察视角（光轴指向目标区域，严格避开桌板与 35 cm 货架顶板）
VIEWPOINT_Q_RAD: dict[str, tuple[float, ...]] = {
    # 开放桌面配对视角（base = (0.35, 0.00)）
    'V_high_front':   (-0.129, -0.792, -0.970,  0.122,  0.913, -0.159),  # 高位前俯视（看顶面+前面）
    'V_side_oblique': (-0.878, -0.142, -1.495,  0.982,  1.577, -1.492),  # 侧前方斜视（y=-0.22m，看两竖直面+顶面/绕开+Y挡板）
    'V_low_front':    (-0.175, -0.255, -0.282, -0.204, -1.050,  0.106),  # 低平正视（z≈0.56m，贴近水平面看正面）
    'V_occ_front':    ( 0.016, -0.855, -0.325,  0.411, -0.086, -0.400),  # 中低位正视（受前障明显遮挡）
    # 35 cm 货架安全配对视角（base = (0.32, 0.00)，严格在 x<0.90 货架口外并避开 z=0.85 顶板）
    'S_front_high':   (-0.109, -0.597, -0.756,  0.548,  0.167, -1.607),  # 货架口偏高前视（z=0.68m，能见顶面+正面）
    'S_front_low':    (-0.430, -0.363, -0.556, -0.693, -0.703, -0.488),  # 货架口低平前视（z=0.59m，几乎平视货架内）
}


@dataclass(frozen=True)
class M2B1TrialSpec:
    trial_name: str
    task_id: str                        # 同场景配对任务编号（多视角共享完全相同的 task_id）
    group: str                          # tabletop_multiview | tabletop_occluded | shelf35_spotcheck
    object_name: str                    # 'box' | 'can' | 'bottle'
    shape_family: str                   # 'cuboid' | 'cylinder'（类别几何家族先验，不含真值尺寸）
    target_xy: tuple[float, float]
    target_yaw_deg: float
    base_pose: tuple[float, float, float]
    viewpoint_name: str
    occluder_name: str | None = None    # 可选前置遮挡物名称（如 'barrier' 或 'can'）
    occluder_xy: tuple[float, float] | None = None
    retract_mode: str = 'vertical'


def build_m2b1_trials(scene_mode: str = 'tabletop') -> list[M2B1TrialSpec]:
    if scene_mode == 'shelf35':
        trials: list[M2B1TrialSpec] = []
        shelf_tasks = [
            ('shf_bottle', 'bottle', 'cylinder', (1.04, 0.00), 0.0),
            ('shf_box15',  'box',    'cuboid',   (1.04, 0.00), 15.0),
        ]
        for tid, obj, fam, txy, tyaw in shelf_tasks:
            for vp in ('S_front_high', 'S_front_low'):
                trials.append(M2B1TrialSpec(
                    trial_name=f'{tid}_{vp}',
                    task_id=tid,
                    group='shelf35_spotcheck',
                    object_name=obj,
                    shape_family=fam,
                    target_xy=txy,
                    target_yaw_deg=tyaw,
                    base_pose=(0.32, 0.00, 0.0),
                    viewpoint_name=vp,
                    retract_mode='shelf_extract',
                ))
        return trials

    # 默认开放桌面主测集（9 组无遮挡三视角配对 + 4 组局部前遮挡双视角配对 = 13 组）
    trials = []
    unocc_tasks = [
        ('tbl_box20',  'box',    'cuboid',   (1.02, 0.00), 20.0),
        ('tbl_can',    'can',    'cylinder', (1.02, 0.00), 0.0),
        ('tbl_bottle', 'bottle', 'cylinder', (1.02, 0.00), 0.0),
    ]
    for tid, obj, fam, txy, tyaw in unocc_tasks:
        for vp in ('V_high_front', 'V_side_oblique', 'V_low_front'):
            trials.append(M2B1TrialSpec(
                trial_name=f'{tid}_{vp}',
                task_id=tid,
                group='tabletop_multiview',
                object_name=obj,
                shape_family=fam,
                target_xy=txy,
                target_yaw_deg=tyaw,
                base_pose=(0.35, 0.00, 0.0),
                viewpoint_name=vp,
                retract_mode='vertical',
            ))

    occ_tasks = [
        # 真实日用品前置局部遮挡：10.5cm 罐头挡在 16.5cm 水瓶正右前方；16cm 挡板在纸盒前侧限窄通道
        ('occ_bottle', 'bottle', 'cylinder', (1.08, 0.00), 0.0, 'can',     (0.95, 0.045)),
        ('occ_box',    'box',    'cuboid',   (1.06, 0.00), 0.0, 'barrier', (0.94, 0.125)),
    ]
    for tid, obj, fam, txy, tyaw, occ_name, occ_xy in occ_tasks:
        for vp in ('V_occ_front', 'V_side_oblique'):
            trials.append(M2B1TrialSpec(
                trial_name=f'{tid}_{vp}',
                task_id=tid,
                group='tabletop_occluded',
                object_name=obj,
                shape_family=fam,
                target_xy=txy,
                target_yaw_deg=tyaw,
                base_pose=(0.35, 0.00, 0.0),
                viewpoint_name=vp,
                occluder_name=occ_name,
                occluder_xy=occ_xy,
                retract_mode='vertical',
            ))
    return trials


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def save_summary_figure(rows: list[dict], scene_mode: str, out_path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)

    # Panel A: 按观察视角对比 中心误差 + 端到端物理成功率
    views = []
    for r in rows:
        if r['viewpoint_name'] not in views:
            views.append(r['viewpoint_name'])
    x = np.arange(len(views))
    w = 0.34
    e2e_rates = []
    cond_rates = []
    c_means = []
    for vp in views:
        sub = [r for r in rows if r['viewpoint_name'] == vp]
        ag = aggregate_m2b_metrics(sub)
        e2e_rates.append(100.0 * ag['top1_end_to_end_physical_success_rate'])
        cond_rates.append(100.0 * (ag['conditional_execution_success_rate'] or 0.0))
        c_means.append(ag['center_err_mean_mm'] if ag['center_err_mean_mm'] is not None else 0.0)

    ax1.bar(x - w / 2, e2e_rates, w, label='End-to-End Physical PASS (%)', color='#10b981')
    ax1.bar(x + w / 2, cond_rates, w, label='Conditional Exec PASS (%)', color='#2563eb')
    for i, (e, c, cm) in enumerate(zip(e2e_rates, cond_rates, c_means)):
        ax1.text(i - w / 2, e + 2.0, f'{e:.0f}%', ha='center', fontsize=8, fontweight='bold')
        ax1.text(i + w / 2, c + 2.0, f'{c:.0f}%\n(err {cm:.1f}mm)', ha='center', fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(views, fontsize=9)
    ax1.set_ylim(0, 125)
    ax1.set_ylabel('Success Rate (%)', fontsize=10)
    ax1.set_title(f'A. Paired Multi-View Performance ({scene_mode})', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8.5)
    ax1.grid(axis='y', alpha=0.25)

    # Panel B: 逐条试验结果与中心误差
    y = np.arange(len(rows))
    colors = [
        '#16a34a' if r['physical_grasp_success'] is True else
        '#f59e0b' if (r['executed'] and r['physical_grasp_success'] is False) else
        '#2563eb' if (not r['estimate']['valid']) else
        '#dc2626'
        for r in rows
    ]
    vals = [
        7 if r['physical_grasp_success'] is True else
        (5 if r['executed'] else (1 if r['estimate']['valid'] else 0.4))
        for r in rows
    ]
    ax2.barh(y, vals, color=colors, height=0.68)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r['trial_name'] for r in rows], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 10.2)
    ax2.set_xlabel('Pipeline Stage (0=Est Fail, 1=Plan Fail, 5=Phys Fail, 7=Phys PASS)', fontsize=9)
    ax2.set_title('B. Per-Trial Observed 6-DoF Grasp Outcome', fontsize=10.5, fontweight='bold')
    for i, (r, v) in enumerate(zip(rows, vals)):
        ce = r['estimation_errors']['center_err_mm']
        ce_s = f'{ce:.1f}mm' if ce is not None else 'EstFail'
        lbl = f'PASS ({ce_s}, {r["selected_label"]})' if r['physical_grasp_success'] is True else f'{r["outcome_tag"]} ({ce_s})'
        ax2.text(v + 0.15, i, lbl, va='center', fontsize=7.5)
    ax2.grid(axis='x', alpha=0.25)

    fig.suptitle(f'M2B-1 (Exp03B-1): Ideal Mask + Real Depth Single-View 6-DoF Grasp ({scene_mode})', fontsize=12.5, fontweight='bold')
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='M2B-1: Single-view ideal-mask + real-depth observed 6-DoF grasp verification.')
    parser.add_argument('--scene', choices=('tabletop', 'shelf35'), default='tabletop')
    parser.add_argument('--trials', nargs='+', default=None, help='Optional trial name substring filter')
    parser.add_argument('--k-plan', type=int, default=16, help='Fixed online planning candidate budget per viewpoint')
    parser.add_argument('--rm4d', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--save-obs-cache', type=Path, default=None,
                        help='Save single-frame raw RGB-D/masks/camera/joint/GT cache for M2B-2 offline reuse')
    parser.add_argument('--capture-only', action='store_true',
                        help='Only capture and save raw single-frame observations to --save-obs-cache (skip planning/execution)')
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

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    if args.capture_only and args.save_obs_cache is None:
        raise ValueError('--capture-only requires --save-obs-cache')

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03b_observed_grasp_candidates' / f'{ts}_m2b1_{args.scene}')
    if not args.capture_only:
        out_dir.mkdir(parents=True, exist_ok=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    planner = GraspPlanner6D(table_height_m=TABLE_H)

    scene_name = 'exp03a5_shelf35' if args.scene == 'shelf35' else 'exp03a_table50'
    # 显式标注 M2B-1 理想实例掩膜配置（仅像素掩膜，无真值位姿/尺寸）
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

        # 严格分离的两套碰撞几何：
        # 1) static_fixture_shapes：仅桌板/桌腿/可选顶板，供在线规划零真值泄漏使用
        # 2) gt_validator：完整 USD 真值场景，严格仅用于事后离线 Recall@K 评测
        static_fixture_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        gt_validator = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
        q_home_nom = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=float)

        trials = build_m2b1_trials(args.scene)
        if args.trials:
            trials = [t for t in trials if any(tok in t.trial_name for tok in args.trials)]
        if not trials:
            raise ValueError('No matching trials selected.')

        print(
            f'[M2B-1] Running {len(trials)} paired RGB-D full-physics trials '
            f'(scene={scene_name}, k_plan={args.k_plan}, device={args.device}, headless={args.headless})...',
            flush=True,
        )
        print('[M2B-1] Perception assumption: IDEAL 2D instance mask + REAL rendered D435i depth; ZERO GT pose/size in online planning.', flush=True)

        trial_rows: list[dict] = []
        candidate_records: list[dict] = []
        task_gt_feas_cache: dict[str, tuple[bool, int]] = {}

        for idx, spec in enumerate(trials, 1):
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

            # 记录沉降后的真实场景状态（严格仅用于事后离线误差与 Recall@K 评测，绝不传入在线模块）
            gt_target_pos, gt_target_quat = runtime.scene.object_pose(spec.object_name)
            gt_scene_poses = runtime.scene.collision_body_poses()
            gt_target_spec = runtime.scene.specs[spec.object_name]

            # === 步骤 A：移动腕部相机至配对观察视角并采集单帧 RGB-D + 理想实例掩膜 ===
            q_view = np.asarray(VIEWPOINT_Q_RAD[spec.viewpoint_name], dtype=float)
            ok_v, v_reason, _ = _move_arm_tracked(
                runtime, q_view, speed=0.80, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=10,
            )
            if not ok_v:
                raise RuntimeError(f'Failed to reach viewpoint {spec.viewpoint_name} on {spec.trial_name}: {v_reason}')
            q_view_actual = np.asarray(runtime.actual_arm_q(), dtype=float)

            frame = runtime.capture_rgbd(max_render_steps=10)
            if frame is None:
                raise RuntimeError(f'Failed to capture RGB-D frame at {spec.viewpoint_name}')

            # === 步骤 B：退回统一标准起始构型 q_home，彻底解耦感知收益与机械臂起始构型 ===
            ok_h, h_reason, _ = _move_arm_tracked(
                runtime, q_home_nom, speed=0.85, tol=0.025, timeout_s=10.0,
                render=render_flag, render_every=render_every, settle_steps=12,
            )
            if not ok_h:
                raise RuntimeError(f'Failed to return to q_home from {spec.viewpoint_name}: {h_reason}')
            q_start_canon = np.asarray(runtime.actual_arm_q(), dtype=float)

            # 提取单帧理想实例掩膜（仅 2D 像素掩膜）并按需保存原始观测缓存供 M2B-2 离线复用
            target_mask, obstacle_mask = extract_m2b1_instance_masks(frame, gt_target_spec.prim_path)
            if args.save_obs_cache is not None:
                save_obs_cache_item(
                    args.save_obs_cache,
                    trial_meta=dict(
                        trial_name=spec.trial_name,
                        task_id=spec.task_id,
                        group=spec.group,
                        scene=scene_name,
                        scene_mode=args.scene,
                        object_name=spec.object_name,
                        shape_family=spec.shape_family,
                        target_prim_path=gt_target_spec.prim_path,
                        target_xy=list(spec.target_xy),
                        target_yaw_deg=float(spec.target_yaw_deg),
                        base_pose=list(spec.base_pose),
                        viewpoint_name=spec.viewpoint_name,
                        occluder_name=spec.occluder_name,
                        occluder_xy=list(spec.occluder_xy) if spec.occluder_xy is not None else None,
                        retract_mode=spec.retract_mode,
                    ),
                    frame=frame,
                    target_mask=target_mask,
                    obstacle_mask=obstacle_mask,
                    q_view_actual=q_view_actual,
                    q_start_canon=q_start_canon,
                    base_pose=spec.base_pose,
                    gt_target_pos=gt_target_pos,
                    gt_target_quat=gt_target_quat,
                    gt_scene_poses=gt_scene_poses,
                )
            if args.capture_only:
                print(
                    f'  [CACHE {idx:2d}/{len(trials)}] {spec.trial_name:26s} | '
                    f'target_px={int(target_mask.sum()):5d} obs_px={int(obstacle_mask.sum()):5d} saved',
                    flush=True,
                )
                continue

            # === 步骤 C：纯在线单帧拟合 + 连续自适应 6-DoF 候选生成 + 零真值在线规划 ===
            pipe_res = generate_and_plan_observed_candidates(
                frame, target_mask, obstacle_mask,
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

            # === 步骤 D：若在线规划选出 Top-1 候选，在严格零真值模式下执行完整 PhysX 抓取 ===
            exec_report: GraspExecutionReport | None = None
            if pipe_res.selected is not None:
                online_val = UsdCollisionValidator.from_observed_scene(
                    static_fixture_shapes, pipe_res.observed_obstacle_shapes,
                )
                exec_report = execute_grasp_6dof(
                    runtime, planner, online_val, pipe_res.selected.grasp,
                    trial_name=spec.trial_name,
                    object_name=spec.object_name,
                    angle_label=pipe_res.selected.grasp.label,
                    base_pose=spec.base_pose,
                    render=render_flag,
                    render_every=render_every,
                    online_planning_mode=True,
                    planning_scene_poses={},
                    planning_target_spec=est.to_estimated_spec('estimated_target'),
                    planning_target_world_pose=est.world_pose_matrix(),
                    precomputed_plan=pipe_res.selected.plan,
                )

            # === 步骤 E：严格离线事后真值复核（独立任务可行性 + 规划前后 Recall@K + 统一候选数据集落盘） ===
            if spec.task_id not in task_gt_feas_cache:
                task_gt_feas_cache[spec.task_id] = check_task_offline_gt_feasible(
                    gt_target_spec=gt_target_spec,
                    gt_target_pos=gt_target_pos,
                    gt_target_quat=gt_target_quat,
                    gt_validator=gt_validator,
                    gt_scene_poses=gt_scene_poses,
                    planner=planner,
                    rm4d=rm4d,
                    q_home=q_home_nom,
                    base_pose=spec.base_pose,
                    retract_mode=spec.retract_mode,
                    table_height_m=TABLE_H,
                    shelf_front_edge_x=SHELF_FRONT_X,
                )
            gt_task_feas, gt_task_ref_count = task_gt_feas_cache[spec.task_id]

            gt_valid_post: list[bool] = []
            gt_by_pre_rank: list[tuple[int, bool]] = []
            for cand in pipe_res.candidates:
                gt_ok, gt_reason = offline_gt_verify_candidate(
                    cand,
                    gt_validator=gt_validator,
                    planner=planner,
                    q_home=q_home_nom,
                    base_pose=spec.base_pose,
                    gt_scene_poses=gt_scene_poses,
                    gt_target_spec=gt_target_spec,
                    gt_target_pos=gt_target_pos,
                    gt_target_quat=gt_target_quat,
                )
                gt_valid_post.append(gt_ok)
                gt_by_pre_rank.append((cand.pre_plan_rank, gt_ok))

                is_exec_cand = (pipe_res.selected is not None and cand.candidate_id == pipe_res.selected.candidate_id and exec_report is not None)
                feat_rec = dict(cand.features)
                feat_rec.update(
                    pre_plan_rank=cand.pre_plan_rank,
                    post_plan_rank=cand.rank,
                    rank=cand.rank,
                    fast_score=cand.fast_score,
                    online_score=cand.online_score,
                )
                meta_rec = dict(
                    trial_name=spec.trial_name,
                    task_id=spec.task_id,
                    viewpoint_name=spec.viewpoint_name,
                    object_name=spec.object_name,
                    scene_mode=args.scene,
                )
                rec = build_candidate_evaluation_record(
                    candidate_id=f'{spec.trial_name}__{cand.candidate_id}',
                    features=feat_rec,
                    metadata=meta_rec,
                    grasp=cand.grasp,
                    report=exec_report if is_exec_cand else None,
                    plan=cand.plan,
                    l1_ok=cand.l1_ok,
                    l1_reason=cand.l1_reason,
                )
                rec['offline_gt_feasible'] = bool(gt_ok)
                rec['offline_gt_reason'] = gt_reason
                candidate_records.append(rec)

            gt_by_pre_rank.sort(key=lambda x: x[0])
            gt_valid_pre = [flag for _, flag in gt_by_pre_rank]

            pre_r1 = any(gt_valid_pre[:1])
            pre_r3 = any(gt_valid_pre[:3])
            pre_r5 = any(gt_valid_pre[:5])
            recall_1 = any(gt_valid_post[:1])
            recall_3 = any(gt_valid_post[:3])
            recall_5 = any(gt_valid_post[:5])
            recall_budget = any(gt_valid_post)
            # 若实际观测候选存在真值可行解，则任务必然离线真值可行
            if recall_budget and not gt_task_feas:
                gt_task_feas = True

            executed = bool(exec_report is not None and exec_report.executed)
            phys_ok = exec_report.physical_grasp_success if exec_report is not None else None
            phys_col = exec_report.physical_collision if exec_report is not None else None
            plan_col_rej = bool(
                (exec_report is not None and exec_report.planning_collision_rejected)
                or (
                    not executed
                    and len(pipe_res.candidates) > 0
                    and (pipe_res.num_l3_collision_rejected + pipe_res.num_l4_collision_rejected) > 0
                )
            )
            if phys_ok is True:
                outcome_tag = 'PASS'
            elif not est.valid:
                outcome_tag = f'EST_FAIL:{est.failure_reason[:22]}'
            elif not executed:
                outcome_tag = 'ONLINE_NO_PLAN'
            else:
                outcome_tag = f'PHYS_FAIL@{exec_report.failure_stage[:2]}'

            row = dict(
                trial_name=spec.trial_name,
                task_id=spec.task_id,
                group=spec.group,
                object_name=spec.object_name,
                viewpoint_name=spec.viewpoint_name,
                base_pose=list(spec.base_pose),
                retract_mode=spec.retract_mode,
                estimate=est.to_dict(),
                estimation_errors=est_errs,
                num_observed_obstacles=len(pipe_res.observed_obstacle_shapes),
                num_coarse_generated=pipe_res.num_coarse_generated,
                num_palm_rejected=pipe_res.num_palm_rejected,
                num_planned=pipe_res.num_planned,
                num_planning_feasible=pipe_res.num_planning_feasible,
                num_l2_ik_rejected=pipe_res.num_l2_ik_rejected,
                num_l3_collision_rejected=pipe_res.num_l3_collision_rejected,
                num_l4_collision_rejected=pipe_res.num_l4_collision_rejected,
                candidate_generated=bool(est.valid and pipe_res.num_coarse_generated > 0),
                online_planning_has_solution=bool(pipe_res.selected is not None),
                selected_label=pipe_res.selected.grasp.label if pipe_res.selected is not None else None,
                selected_pre_plan_rank=pipe_res.selected.pre_plan_rank if pipe_res.selected is not None else None,
                selected_tcp_offset_z_mm=round(pipe_res.selected.grasp.tcp_offset_z_m * 1000.0, 2) if pipe_res.selected is not None else None,
                selected_pregrasp_opening_mm=round(pipe_res.selected.grasp.resolved_pregrasp_opening_m() * 1000.0, 1) if pipe_res.selected is not None else None,
                executed=executed,
                physical_grasp_success=phys_ok,
                planning_collision_rejected=plan_col_rej,
                physical_collision=phys_col,
                outcome_tag=outcome_tag,
                execution_report=exec_report.to_dict() if exec_report is not None else None,
                offline_task_gt_feasible=bool(gt_task_feas),
                offline_task_gt_ref_feasible_count=int(gt_task_ref_count),
                offline_gt_pre_plan_recall_at_1=pre_r1,
                offline_gt_pre_plan_recall_at_3=pre_r3,
                offline_gt_pre_plan_recall_at_5=pre_r5,
                offline_gt_recall_at_1=recall_1,
                offline_gt_recall_at_3=recall_3,
                offline_gt_recall_at_5=recall_5,
                offline_gt_recall_at_budget=recall_budget,
                timings_ms=pipe_res.timings_ms,
            )
            trial_rows.append(row)

            ce_s = f'{est_errs["center_err_mm"]:5.1f}mm' if est_errs['center_err_mm'] is not None else '  None'
            we_s = f'{est_errs["width_err_mm"]:4.1f}mm' if est_errs['width_err_mm'] is not None else ' None'
            open_s = f'{row["selected_pregrasp_opening_mm"]:4.1f}mm' if row['selected_pregrasp_opening_mm'] is not None else ' None'
            print(
                f'  [{idx:2d}/{len(trials)}] {spec.trial_name:26s} | pts={est.valid_points:4d} faces={est.visible_face_count} '
                f'arc={str(est.arc_span_deg):>5s} | c_err={ce_s} w_err={we_s} | plan={pipe_res.num_planning_feasible:2d}/{pipe_res.num_planned:2d} '
                f'(L2={pipe_res.num_l2_ik_rejected:2d},L3={pipe_res.num_l3_collision_rejected:2d},L4={pipe_res.num_l4_collision_rejected}) '
                f'open={open_s} | preR@1={int(pre_r1)} postR@1/3/5={int(recall_1)}/{int(recall_3)}/{int(recall_5)} | {outcome_tag:22s} '
                f'| cpu={pipe_res.timings_ms["total_ms"]:5.1f}ms',
                flush=True,
            )

        if args.capture_only:
            print(f'[M2B-1 CACHE DONE] Saved {len(trials)} raw frames to {args.save_obs_cache}', flush=True)
            return

        # 按总体、分组、观察视角、物体类别汇总五项核心指标
        by_group = {}
        for g in sorted({r['group'] for r in trial_rows}):
            by_group[g] = aggregate_m2b_metrics([r for r in trial_rows if r['group'] == g])
        by_view = {}
        for vp in sorted({r['viewpoint_name'] for r in trial_rows}):
            by_view[vp] = aggregate_m2b_metrics([r for r in trial_rows if r['viewpoint_name'] == vp])
        by_obj = {}
        for o in sorted({r['object_name'] for r in trial_rows}):
            by_obj[o] = aggregate_m2b_metrics([r for r in trial_rows if r['object_name'] == o])

        summary = dict(
            timestamp=ts,
            scene=scene_name,
            scene_mode=args.scene,
            k_plan_budget=args.k_plan,
            perception_assumption='M2B-1: ideal 2D instance mask (instance_id_segmentation_fast) + real rendered D435i optical Z depth; zero GT pose/size in online planning',
            out_dir=str(out_dir),
            overall=aggregate_m2b_metrics(trial_rows),
            by_group=by_group,
            by_viewpoint=by_view,
            by_object=by_obj,
            candidate_records_count=len(candidate_records),
            trials=trial_rows,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        with (out_dir / 'candidate_dataset.jsonl').open('w', encoding='utf-8') as f:
            for rec in candidate_records:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        save_summary_figure(trial_rows, args.scene, out_dir / 'fig1_exp03b1_summary.png')

        print(f'\n[M2B-1 OVERALL ({args.scene})] {json.dumps(summary["overall"], ensure_ascii=False)}', flush=True)
        print('[M2B-1 BY VIEWPOINT]', flush=True)
        for vp, m in by_view.items():
            print(
                f'  {vp:16s}: gen={m["candidate_gen_coverage"]} | plan={m["candidates_feasible_over_planned"]} '
                f'| R@1/3/5={m["feasible_task_recall_at_1"]:.2f}/{m["feasible_task_recall_at_3"]:.2f}/{m["feasible_task_recall_at_5"]:.2f} '
                f'| E2E={m["top1_end_to_end_physical_success_rate"]*100:5.1f}% | Cond={m["conditional_execution_success_rate"]} '
                f'| c_err={m["center_err_mean_mm"]}mm | w_err={m["width_err_mean_mm"]}mm',
                flush=True,
            )
        print(f'[M2B-1 DONE] Outputs saved to: {out_dir}', flush=True)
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
