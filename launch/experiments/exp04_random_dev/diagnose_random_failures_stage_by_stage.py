"""任务四专项诊断：随机场景（mixed36 #05/#12/#14/#18）候选生成与规划失败逐级归因及 A–F 单因子消融。

严格遵循研究规范：
1. 在同一初态、同一腕部 RGB-D 观测（在线零真值）与同一多视角融合状态上，逐层记录：
   - 初始几何拟合有效性、尺寸/中心/偏航估计误差（离线对照）
   - 粗网格组合数、局部有效宽/接触构造通过数、角度与高度覆盖
   - L1 夹爪宽度与几何适用性拒绝、掌部/夹指/D435 支架几何拒绝、RM4D 预筛拒绝
   - 局部细化、去重、Top-K 截断数量及进入精确规划的候选数
   - 精确规划各阶段（L2 IK、L3 预抓取/转移、L4 接近、L4 微抬、L4 水平抽出、L4 外抬）拒绝数
2. 逐项单因子消融（每次尽量只改变一个因素，定位首次恢复可行解的环节）：
   - A. 默认规则（k=16, rm4d>0.05, 默认角/高覆盖, 默认底盘）
   - B. 仅增加规划检查预算（k=999）
   - C. 仅取消 RM4D 预筛（rm4d>-1, k=16 与 k=999）
   - D. 仅扩大角度与抓取高度覆盖（p∈[35..90], a∈[-65..+65], z=4 层；并分列 k=16 与 k=200）
   - E. 仅扩大安全合法底盘候选范围（x∈[0.18,0.60], y∈[-0.40,+0.40], yaw∈{-15,0,+15}° 合法无碰站位）
   - F. 离线真值几何诊断（仅离线评估，严禁回流在线策略）
3. 对在线单因子消融（B/C/D/E）中首次恢复的代表性解执行默认速度完整 PhysX 物理验证，不修改正式 B5 策略。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from mobile_manipulator.control.mobile_base_nav import BaseMotionConfig, validate_base_pose_and_path
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.multiview_fusion import (
    MultiViewSceneFusion,
    _palm_and_corridor_from_3d_grid,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    SingleViewGeometryEstimate,
    _make_grasp_from_angles,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.segmenter import OracleSegmenter, target_class_to_shape_family
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_static_fixture_shapes,
    execute_grasp_6dof,
)
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.randomized_shelf_scenarios import load_randomized_scenarios_json


def _calc_fit_errs(est: SingleViewGeometryEstimate, t_spec, gt_pos: np.ndarray) -> dict:
    if not est.valid or est.est_center_w is None or est.est_size_xyz is None:
        return dict(center_err_mm=None, width_err_mm=None)
    ce = float(np.linalg.norm(np.asarray(est.est_center_w, dtype=np.float64) - np.asarray(gt_pos, dtype=np.float64)) * 1000.0)
    est_w = min(float(est.est_size_xyz[0]), float(est.est_size_xyz[1])) * 1000.0
    gt_w = min(float(t_spec.size[0]), float(t_spec.size[1])) * 1000.0
    return dict(center_err_mm=round(ce, 2), width_err_mm=round(abs(est_w - gt_w), 2))


def _classify_plan_failure(plan) -> str:
    if plan.valid:
        return 'FEASIBLE'
    if plan.q_grasp is None:
        return 'L2_ik'
    if plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
        return 'L3_transit_pregrasp'
    rsn = ''
    if plan.approach_validation is not None and not plan.approach_validation.valid:
        rsn = str(plan.approach_validation.reason or '')
    else:
        rsn = str(plan.reason or '')
    if 'micro_lift' in rsn:
        return 'L4_micro_lift'
    if 'shelf_extract' in rsn or 'extract' in rsn:
        return 'L4_shelf_extract'
    if 'post_lift' in rsn or 'lift' in rsn:
        return 'L4_post_lift'
    if 'approach' in rsn:
        return 'L4_approach'
    return f'L4_other:{rsn[:24]}'


def _run_funnel_ablation(
    fusion: MultiViewSceneFusion,
    est: SingleViewGeometryEstimate,
    online_validator: UsdCollisionValidator,
    *,
    base_pose_w: tuple[float, float, float],
    q_home: np.ndarray,
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    k_plan_budget: int = 16,
    rm4d_min: float = 0.05,
    palm_min_gap_m: float = 0.001,
    enforce_palm_filter: bool = True,
    widen_angles_and_z: bool = False,
    validator_scene_poses: dict[str, np.ndarray] | None = None,
    validator_target_prefix: str = '',
    target_spec_override=None,
    target_world_T_override: np.ndarray | None = None,
) -> tuple[dict, list[dict]]:
    """在固定估计与融合状态下，逐级统计候选筛选与规划拒绝，返回漏斗统计与所有可行解列表。"""
    cached_states = fusion.local_grid.state_grid() if fusion.local_grid is not None else None
    est_h = float(est.est_size_xyz[2])
    top_z = fusion.floor_z_m + est_h

    if widen_angles_and_z:
        z_levels = sorted({
            round(float(np.clip(fusion.floor_z_m + f * est_h, fusion.floor_z_m + 0.036, top_z - 0.010)), 4)
            for f in (0.35, 0.50, 0.65, 0.80)
        })
        coarse_pitches = (35.0, 45.0, 52.5, 60.0, 67.5, 75.0, 82.5, 90.0)
        coarse_azimuths = tuple(float(a) for a in range(-65, 70, 10))
    else:
        z_upper = float(np.clip(top_z - 0.028, fusion.floor_z_m + 0.048, top_z - 0.014))
        z_mid = float(np.clip(fusion.floor_z_m + 0.58 * est_h, fusion.floor_z_m + 0.048, top_z - 0.016))
        z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]
        if est_h >= 0.130:
            z_body = float(np.clip(fusion.floor_z_m + 0.40 * est_h, fusion.floor_z_m + 0.048, z_mid - 0.012))
            if all(abs(z_body - zl) >= 0.012 for zl in z_levels):
                z_levels.append(z_body)
        coarse_pitches = (45.0, 55.0, 65.0, 75.0, 82.5, 90.0)
        if est.est_shape == 'cylinder':
            coarse_azimuths = (-40.0, -25.0, -12.0, 0.0, 12.0, 25.0, 40.0)
        else:
            yaw_deg = math.degrees(est.est_yaw_rad)
            base_az = []
            for k in range(-2, 3):
                a = yaw_deg + 90.0 * k
                while a <= -180.0:
                    a += 360.0
                while a > 180.0:
                    a -= 360.0
                if -55.0 <= a <= 55.0:
                    base_az.append(a)
            if not base_az:
                base_az = [0.0]
            az_set = set()
            for a in base_az:
                for da in (-15.0, 0.0, 15.0):
                    az_set.add(round(float(np.clip(a + da, -55.0, 55.0)), 1))
            coarse_azimuths = tuple(sorted(az_set))

    bx_arr = np.array([[float(base_pose_w[0])]], dtype=np.float64)
    by_arr = np.array([[float(base_pose_w[1])]], dtype=np.float64)
    byaw = float(base_pose_w[2])

    counts = dict(
        n_grid_combos=0,
        n_built_none=0,
        n_l1_reject=0,
        n_l1_pass=0,
        n_palm_reject=0,
        n_rm4d_reject=0,
        n_palm_and_rm4d_both_reject=0,
        n_viable_coarse=0,
        n_after_refine=0,
        n_after_dedup=0,
        n_truncated_by_k=0,
        n_entered_plan=0,
    )
    l1_reasons: dict[str, int] = {}
    palm_gaps_mm: list[float] = []
    rm4d_scores: list[float] = []

    def _eval_raw(p_deg: float, a_deg: float, gz_m: float, *, count_coarse: bool = False):
        if count_coarse:
            counts['n_grid_combos'] += 1
        built = _make_grasp_from_angles(
            est, p_deg, a_deg, gz_m,
            retract_mode='shelf_extract',
            shelf_front_edge_x=fusion.shelf_front_edge_x,
            table_height_m=fusion.floor_z_m,
        )
        if built is None:
            if count_coarse:
                counts['n_built_none'] += 1
            return None
        grasp, roll_deg, width_meta = built
        l1_ok, l1_reason = planner.check_geometry_applicable(grasp)
        if not l1_ok:
            if count_coarse:
                counts['n_l1_reject'] += 1
                rk = l1_reason.split('(')[0]
                l1_reasons[rk] = l1_reasons.get(rk, 0) + 1
            return None
        if count_coarse:
            counts['n_l1_pass'] += 1
        rm_s = float(rm4d.query_base_scores(
            np.asarray(grasp.grasp_center_w),
            np.asarray(grasp.approach_dir_w),
            bx_arr, by_arr, base_yaw=byaw, mode='comfort',
        )[0, 0])
        if count_coarse:
            rm4d_scores.append(rm_s)

        if fusion.local_grid is not None and cached_states is not None:
            pv_by_flip = {}
            palm_ok_by_flip = {}
            for fl in (False, True):
                ok_fl, pv_fl = _palm_and_corridor_from_3d_grid(
                    grasp, est, fusion.fused_target_points_task, fusion.local_grid, cached_states,
                    flip_180=fl, palm_min_gap_m=palm_min_gap_m,
                )
                palm_ok_by_flip[fl] = ok_fl
                pv_by_flip[fl] = pv_fl
            allowed_flips = tuple(fl for fl in (False, True) if palm_ok_by_flip[fl])
            palm_ok = bool(len(allowed_flips) > 0)
            best_fl = max(allowed_flips if palm_ok else (False, True), key=lambda fl: pv_by_flip[fl]['palm_vs_est_target_gap_m'])
            pv = pv_by_flip[best_fl]
        else:
            allowed_flips = (False, True)
            palm_ok = True
            pv = dict(
                corridor_known_free_ratio=0.5, palm_known_free_ratio=0.5, contact_bilateral_vis=0.5,
                corridor_known_occupied_obs_ratio=0.0, palm_known_occupied_obs_ratio=0.0,
                corridor_unknown_ratio=0.5, palm_unknown_ratio=0.5, palm_vs_est_target_gap_m=0.01,
            )

        if count_coarse:
            palm_gaps_mm.append(float(pv['palm_vs_est_target_gap_m']) * 1000.0)
            p_fail = (not palm_ok) and enforce_palm_filter
            r_fail = (rm_s <= rm4d_min)
            if p_fail:
                counts['n_palm_reject'] += 1
            if r_fail:
                counts['n_rm4d_reject'] += 1
            if p_fail and r_fail:
                counts['n_palm_and_rm4d_both_reject'] += 1

        ceil_z = fusion.floor_z_m + fusion.shelf_clearance_m
        pre_eef_z = float(grasp.eef_position_w()[2] - grasp.approach_dir_w[2] * grasp.pregrasp_backoff_m)
        ceil_headroom = ceil_z - (pre_eef_z + 0.065)
        ceiling_pen = (2.5 + 25.0 * abs(ceil_headroom)) if ceil_headroom < 0.0 else (15.0 * (0.04 - ceil_headroom) if ceil_headroom < 0.04 else 0.0)
        fast_score = (
            2.2 * rm_s
            + 1.0 * pv['corridor_known_free_ratio']
            + 0.6 * pv['palm_known_free_ratio']
            + 0.7 * pv['contact_bilateral_vis']
            - 1.5 * pv['corridor_known_occupied_obs_ratio']
            - 1.0 * pv['palm_known_occupied_obs_ratio']
            - 0.40 * pv['corridor_unknown_ratio']
            - 0.25 * pv['palm_unknown_ratio']
            + 12.0 * min(pv['palm_vs_est_target_gap_m'], 0.025)
            - ceiling_pen
            - (0.0 if palm_ok else 3.0)
        )
        return dict(
            grasp=grasp, pitch_deg=p_deg, azimuth_deg=a_deg, roll_deg=roll_deg,
            rm4d=rm_s, palm_ok=palm_ok, allowed_flips=(allowed_flips if enforce_palm_filter else (False, True)),
            palm_gap_mm=round(float(pv['palm_vs_est_target_gap_m']) * 1000.0, 2),
            fast_score=fast_score,
        )

    coarse_items = []
    for p_deg in coarse_pitches:
        az_list = (0.0,) if p_deg == 0.0 else coarse_azimuths
        for a_deg in az_list:
            for gz in z_levels:
                it = _eval_raw(p_deg, a_deg, gz, count_coarse=True)
                if it is not None:
                    coarse_items.append(it)

    viable_coarse = [
        x for x in coarse_items
        if (x['palm_ok'] or not enforce_palm_filter) and (x['rm4d'] > rm4d_min)
    ]
    counts['n_viable_coarse'] = len(viable_coarse)
    viable_coarse.sort(key=lambda x: -x['fast_score'])

    seeds = []
    for it in viable_coarse:
        if all(abs(it['pitch_deg'] - s['pitch_deg']) > 12.0 or abs(it['azimuth_deg'] - s['azimuth_deg']) > 14.0 for s in seeds):
            seeds.append(it)
        if len(seeds) >= 6:
            break

    refined = list(viable_coarse)
    az_clip = 70.0 if widen_angles_and_z else 55.0
    for sd in seeds:
        for dp in (-7.5, 7.5):
            np_deg = float(np.clip(sd['pitch_deg'] + dp, 0.0, 90.0))
            for da in (-8.0, 0.0, 8.0):
                if np_deg == 0.0 and da != 0.0:
                    continue
                na_deg = float(np.clip(sd['azimuth_deg'] + da, -az_clip, az_clip))
                it = _eval_raw(np_deg, na_deg, sd['grasp'].grasp_center_w[2], count_coarse=False)
                if it is not None and (it['palm_ok'] or not enforce_palm_filter) and (it['rm4d'] > rm4d_min):
                    refined.append(it)
    counts['n_after_refine'] = len(refined)

    refined.sort(key=lambda x: -x['fast_score'])
    dedup = []
    for it in refined:
        if all(
            abs(it['pitch_deg'] - p['pitch_deg']) > 6.0
            or abs(it['azimuth_deg'] - p['azimuth_deg']) > 7.5
            or abs(it['grasp'].grasp_center_w[2] - p['grasp'].grasp_center_w[2]) > 0.012
            for p in dedup
        ):
            dedup.append(it)
    counts['n_after_dedup'] = len(dedup)
    to_plan = dedup[:k_plan_budget]
    counts['n_entered_plan'] = len(to_plan)
    counts['n_truncated_by_k'] = max(0, len(dedup) - len(to_plan))

    est_spec = target_spec_override if target_spec_override is not None else est.to_estimated_spec('estimated_target')
    est_T = target_world_T_override if target_world_T_override is not None else est.world_pose_matrix()

    plan_stages: dict[str, int] = {}
    feasible_sols: list[dict] = []
    for rk, it in enumerate(to_plan, 1):
        plan = planner.plan(
            q_home, it['grasp'], base_pose_w,
            validator=online_validator,
            scene_body_poses=(validator_scene_poses or {}),
            target_prim_prefix=validator_target_prefix,
            target_object_spec=est_spec,
            target_world_pose=est_T,
            early_exit=True,
            allowed_flips=it['allowed_flips'],
        )
        st = _classify_plan_failure(plan)
        plan_stages[st] = plan_stages.get(st, 0) + 1
        if plan.valid:
            feasible_sols.append(dict(
                rank_in_pool=rk,
                pitch_deg=it['pitch_deg'],
                azimuth_deg=it['azimuth_deg'],
                grasp_z_m=round(float(it['grasp'].grasp_center_w[2]), 4),
                rm4d=round(it['rm4d'], 3),
                palm_gap_mm=it['palm_gap_mm'],
                min_joint_margin_deg=round(float(plan.min_joint_margin_deg or 0.0), 2),
                flipped_180=bool(plan.flipped_180),
                grasp=it['grasp'],
                plan=plan,
                base_pose_w=list(base_pose_w),
            ))

    summary = dict(
        pitches=list(coarse_pitches),
        azimuths=list(coarse_azimuths),
        z_levels=[round(z, 4) for z in z_levels],
        counts=counts,
        l1_reject_reasons=l1_reasons,
        palm_gap_range_mm=([round(min(palm_gaps_mm), 2), round(max(palm_gaps_mm), 2)] if palm_gaps_mm else None),
        rm4d_range=([round(min(rm4d_scores), 3), round(max(rm4d_scores), 3)] if rm4d_scores else None),
        plan_stage_breakdown=plan_stages,
        n_feasible=len(feasible_sols),
        top_feasible=[{k: v for k, v in s.items() if k not in ('grasp', 'plan')} for s in feasible_sols[:3]],
    )
    return summary, feasible_sols


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Task 4: Stage-by-stage attribution & A-F single-factor ablations on mixed36 #05/#12/#14/#18.')
    parser.add_argument('--random-json', type=str, default=str(ROOT / 'mobile_manipulator' / 'tasks' / 'random_shelf_dev_v01_mixed36.json'))
    parser.add_argument('--indices', type=int, nargs='+', default=[5, 12, 14, 18])
    parser.add_argument('--out-json', type=str, required=True)
    parser.add_argument('--render-gpu', type=int, default=1)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    all_sc, all_mt, _ = load_randomized_scenarios_json(Path(args.random_json))
    idx_set = set(int(i) for i in args.indices)
    pairs = [(s, m) for s, m in zip(all_sc, all_mt) if int(m.index) in idx_set]
    scene_name = pairs[0][0].scene_name

    cands_rm4d = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    rm4d = ComfortRM4D.load(str(cands_rm4d[0]))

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
            scene=scene_name,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=False,
            base_safety_mode='task',
            settle_steps=35,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        planner = GraspPlanner6D(table_height_m=runtime.scene.cfg.shelf_floor_height)
        static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        static_val = UsdCollisionValidator.from_offline_cache(static_shapes)
        gt_val = UsdCollisionValidator(runtime)
        seg = OracleSegmenter(min_target_pixels=80)
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
        base_cfg = BaseMotionConfig()

        report = {}
        for sc, meta in pairs:
            print(f"\n=== [T4] #{meta.index:02d} {sc.scenario_id} (fam={meta.layout_family}, d={meta.target_depth_m*100:.1f}cm, y={meta.target_y_m*100:+.1f}cm, yaw={meta.target_yaw_deg:+.0f}°) ===", flush=True)
            reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)
            t_spec = runtime.scene.specs[sc.target_object]
            gt_pos, gt_quat = runtime.scene.object_pose(sc.target_object)
            gt_poses = runtime.scene.collision_body_poses()

            pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
            fus = MultiViewSceneFusion(
                pose_provider=pp, static_fixture_shapes=static_shapes, rm4d=rm4d,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
            )
            # 拍摄前两个合法视角（首视角 + 互补视角），并分别记录第 1 视角与融合后第 2 视角的漏斗状态
            views_taken = []
            view1_snapshot = None
            base_init = tuple(float(v) for v in pp.get_base_pose_world())
            for v_idx, vn in enumerate(sc.view_sequence[:2]):
                q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
                oval_v, _, _ = fus.build_online_validator()
                vps = resolve_safe_viewpoints(fus, q_cur=q_cur, planner=planner, online_validator=oval_v, view_names=(vn,))
                if not vps:
                    continue
                ok_v, frame, _, _ = execute_viewpoint_capture(runtime, vps[0], speed=1.8, render=False, base_hold_pose_w=sc.base_pose)
                if not ok_v or frame is None:
                    continue
                rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                sres = seg.predict(
                    rgb=rgb, target_class=sc.target_class,
                    depth_m=np.asarray(frame.depth_m, dtype=np.float32),
                    context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
                )
                fus.update(frame, sres)
                views_taken.append(vn)
                if v_idx == 0 and fus.target_ever_found:
                    oval1, obs1, _ = fus.build_online_validator()
                    cam1 = np.mean(np.stack(fus.view_target_camera_positions_task or fus.view_camera_positions_task, axis=0), axis=0)
                    t_pts1 = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
                    est1 = fit_single_view_geometry(
                        t_pts1, cam1, table_height_m=fus.floor_z_m,
                        shape_family_hint=target_class_to_shape_family(sc.target_class),
                    )
                    if est1.valid:
                        errs1 = _calc_fit_errs(est1, t_spec, gt_pos)
                        sA1, _ = _run_funnel_ablation(fus, est1, oval1, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=16, rm4d_min=0.05)
                        view1_snapshot = dict(
                            view=vn,
                            est_shape=est1.est_shape,
                            est_size_mm=[round(v * 1000.0, 1) for v in est1.est_size_xyz],
                            est_yaw_deg=round(math.degrees(est1.est_yaw_rad), 1),
                            center_err_mm=errs1.get('center_err_mm'),
                            width_err_mm=errs1.get('width_err_mm'),
                            n_obs_clusters=len(obs1),
                            A_default=sA1,
                        )
                        print(f"  [VIEW1 {vn}] size={view1_snapshot['est_size_mm']}mm cE={view1_snapshot['center_err_mm']}mm | coarse={sA1['counts']['n_l1_pass']} palmRej={sA1['counts']['n_palm_reject']} rmRej={sA1['counts']['n_rm4d_reject']} plan={sA1['counts']['n_entered_plan']} feas={sA1['n_feasible']} stages={sA1['plan_stage_breakdown']}", flush=True)

            # 统一拟合一次，供 A–E 严格共享同一观测与拟合输入
            oval, obs_shapes, _ = fus.build_online_validator()
            cam_list = fus.view_target_camera_positions_task or fus.view_camera_positions_task
            mean_cam = np.mean(np.stack(cam_list, axis=0), axis=0)
            t_pts_w = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
            est = fit_single_view_geometry(
                t_pts_w, mean_cam, table_height_m=fus.floor_z_m,
                shape_family_hint=target_class_to_shape_family(sc.target_class),
            )
            errs = _calc_fit_errs(est, t_spec, gt_pos) if est.valid else {}
            fit_info = dict(
                views_taken=views_taken,
                est_valid=bool(est.valid),
                est_shape=est.est_shape,
                est_size_mm=([round(v * 1000.0, 1) for v in est.est_size_xyz] if est.est_size_xyz else None),
                est_yaw_deg=round(math.degrees(est.est_yaw_rad), 1),
                center_err_mm=errs.get('center_err_mm'),
                width_err_mm=errs.get('width_err_mm'),
                n_obs_clusters=len(obs_shapes),
            )
            print(f"  [FIT] {fit_info}", flush=True)

            base_init = tuple(float(v) for v in pp.get_base_pose_world())
            ablations = {}
            recovered_online_sol = None
            first_recovery_factor = None

            # A) 默认规则
            sA, solA = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=16, rm4d_min=0.05)
            ablations['A_default'] = sA
            print(f"  [A default ] coarse={sA['counts']['n_l1_pass']} palmRej={sA['counts']['n_palm_reject']} rmRej={sA['counts']['n_rm4d_reject']} dedup={sA['counts']['n_after_dedup']} plan={sA['counts']['n_entered_plan']} feas={sA['n_feasible']} stages={sA['plan_stage_breakdown']}", flush=True)

            # B) 仅增规划预算 (k=999)
            sB, solB = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=999, rm4d_min=0.05)
            ablations['B_budget_unlimited'] = sB
            print(f"  [B budget  ] plan={sB['counts']['n_entered_plan']} feas={sB['n_feasible']} stages={sB['plan_stage_breakdown']}", flush=True)
            if first_recovery_factor is None and solB:
                first_recovery_factor, recovered_online_sol = 'B_budget_unlimited', solB[0]

            # C) 仅取消 RM4D 预筛（k=16 与 k=999）
            sC16, solC16 = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=16, rm4d_min=-1.0)
            sCall, solCall = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=999, rm4d_min=-1.0)
            ablations['C_no_rm4d_k16'] = sC16
            ablations['C_no_rm4d_unlimited'] = sCall
            print(f"  [C no_rm4d ] k16: plan={sC16['counts']['n_entered_plan']} feas={sC16['n_feasible']} | unl: plan={sCall['counts']['n_entered_plan']} feas={sCall['n_feasible']} stages={sCall['plan_stage_breakdown']}", flush=True)
            if first_recovery_factor is None and (solC16 or solCall):
                first_recovery_factor = 'C_no_rm4d_k16' if solC16 else 'C_no_rm4d_unlimited'
                recovered_online_sol = (solC16 or solCall)[0]

            # D) 仅扩大角度与抓取高度覆盖（同时测试放开与保留 palm_filter 以隔离掌部 155mm TCP 截断！）
            sD16, solD16 = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=16, rm4d_min=0.05, widen_angles_and_z=True)
            sD200, solD200 = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=200, rm4d_min=0.05, widen_angles_and_z=True)
            sD_nopalm, solD_np = _run_funnel_ablation(fus, est, oval, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=100, rm4d_min=0.05, widen_angles_and_z=True, enforce_palm_filter=False)
            ablations['D_widen_angles_z_k16'] = sD16
            ablations['D_widen_angles_z_k200'] = sD200
            ablations['D_widen_angles_z_no_palm_filter'] = sD_nopalm
            print(f"  [D widenAZ ] k16: feas={sD16['n_feasible']} | k200: feas={sD200['n_feasible']} | no_palm_filt: palmRej0 -> feas={sD_nopalm['n_feasible']} stages={sD_nopalm['plan_stage_breakdown']}", flush=True)
            if first_recovery_factor is None and (solD16 or solD200):
                first_recovery_factor = 'D_widen_angles_z_k16' if solD16 else 'D_widen_angles_z_k200'
                recovered_online_sol = (solD16 or solD200)[0]

            # E) 仅扩大安全合法底盘候选范围（保持 A 的默认候选规则 k=16, rm4d>0.05 不变！）
            legal_bases = []
            tx_e, ty_e = float(est.est_center_w[0]), float(est.est_center_w[1])
            for bx in (0.20, 0.28, 0.36, 0.44, 0.52, 0.58):
                for by in (ty_e, ty_e - 0.12, ty_e + 0.12, 0.0, -0.24, +0.24):
                    by_c = round(float(np.clip(by, -0.38, 0.38)), 3)
                    for byaw_deg in (0.0, -15.0, 15.0):
                        bp = (bx, by_c, math.radians(byaw_deg))
                        ok_b, _clr_b, _, _ = validate_base_pose_and_path(base_init, bp, q_home, oval, {}, cfg=base_cfg)
                        if ok_b:
                            legal_bases.append(bp)
            # 去重并按靠近 (tx_e - 0.62, ty_e) 排序取前 18 个合法站位逐一测默认 A 规则
            uniq_bases = []
            for bp in legal_bases:
                if all(math.hypot(bp[0]-u[0], bp[1]-u[1]) > 0.04 or abs(bp[2]-u[2]) > 0.15 for u in uniq_bases):
                    uniq_bases.append(bp)
            uniq_bases.sort(key=lambda bp: (math.hypot(bp[0] - (tx_e - 0.62), bp[1] - ty_e) + 0.1 * abs(bp[2])))
            e_checked = 0
            e_hits = []
            e_best_sol = None
            for bp in uniq_bases[:18]:
                e_checked += 1
                sE_i, solE_i = _run_funnel_ablation(fus, est, oval, base_pose_w=bp, q_home=q_home, rm4d=rm4d, planner=planner, k_plan_budget=16, rm4d_min=0.05)
                if solE_i:
                    e_hits.append(dict(base_pose=[round(v, 3) for v in bp], n_feasible=len(solE_i), best_margin_deg=solE_i[0]['min_joint_margin_deg']))
                    if e_best_sol is None:
                        e_best_sol = solE_i[0]
            ablations['E_widen_legal_base_default_A'] = dict(
                n_legal_bases_checked=e_checked,
                n_bases_with_feasible_grasp=len(e_hits),
                hits=e_hits[:5],
            )
            print(f"  [E base    ] checked={e_checked} legal bases -> {len(e_hits)} bases have default-A feasible grasps! {e_hits[:2]}", flush=True)
            if first_recovery_factor is None and e_best_sol is not None:
                first_recovery_factor, recovered_online_sol = 'E_widen_legal_base_default_A', e_best_sol

            # F) 离线真值几何诊断（仅离线参考：原位 + 扩展合法底盘，用真实物体几何 + GT 校验器）
            _, _, tyaw_gt = sc.active_objects[sc.target_object]
            gt_shape_fam = 'cylinder' if (t_spec.shape == 'cylinder' or t_spec.semantic_class in ('can', 'bottle', 'mug')) else 'cuboid'
            gt_est = SingleViewGeometryEstimate(
                valid=True, failure_reason='offline_gt_diag',
                est_shape=gt_shape_fam,
                est_center_w=(float(gt_pos[0]), float(gt_pos[1]), float(gt_pos[2])),
                est_size_xyz=tuple(float(v) for v in t_spec.size),
                est_yaw_rad=math.radians(float(tyaw_gt)),
                center_uncertainty_m=0.0, width_uncertainty_m=0.0,
            )
            T_gt = pose_matrix(gt_pos, gt_quat)
            sF_inplace, _ = _run_funnel_ablation(
                fus, gt_est, gt_val, base_pose_w=base_init, q_home=q_home, rm4d=rm4d, planner=planner,
                k_plan_budget=200, rm4d_min=-1.0, widen_angles_and_z=True, enforce_palm_filter=False,
                validator_scene_poses=gt_poses, validator_target_prefix=t_spec.prim_path,
                target_spec_override=t_spec, target_world_T_override=T_gt,
            )
            f_moved_hits = 0
            f_moved_best = None
            for bp in uniq_bases[:10]:
                sFm, solFm = _run_funnel_ablation(
                    fus, gt_est, gt_val, base_pose_w=bp, q_home=q_home, rm4d=rm4d, planner=planner,
                    k_plan_budget=120, rm4d_min=0.0, widen_angles_and_z=True, enforce_palm_filter=False,
                    validator_scene_poses=gt_poses, validator_target_prefix=t_spec.prim_path,
                    target_spec_override=t_spec, target_world_T_override=T_gt,
                )
                if solFm:
                    f_moved_hits += 1
                    if f_moved_best is None:
                        f_moved_best = dict(base_pose=[round(v, 3) for v in bp], n_feasible=len(solFm), top=sFm['top_feasible'][0])
            ablations['F_offline_gt_only'] = dict(
                offline_gt_reference_only=True,
                inplace_gt_widen_no_palm=sF_inplace,
                moved_legal_bases_checked=min(10, len(uniq_bases)),
                moved_bases_with_gt_feasible=f_moved_hits,
                moved_best_example=f_moved_best,
            )
            print(f"  [F GT-only ] inplace_widen_nopalm feas={sF_inplace['n_feasible']} stages={sF_inplace['plan_stage_breakdown']} | moved_bases_feas={f_moved_hits}/{min(10, len(uniq_bases))}", flush=True)

            # 若在线单因子（B/C/D/E）恢复了代表解，执行一次默认速度完整 PhysX 验证！
            physx_verify = None
            if recovered_online_sol is not None:
                bp_exec = tuple(float(v) for v in recovered_online_sol['base_pose_w'])
                sc_exec = replace(sc, base_pose=bp_exec)
                reset_shelf_scenario(runtime, sc_exec, render=False, settle_steps=35)
                rep = execute_grasp_6dof(
                    runtime, planner, oval, recovered_online_sol['grasp'],
                    trial_name=f'T4_verify_{meta.index:02d}_{first_recovery_factor}',
                    object_name=sc.target_object,
                    angle_label=f"p{recovered_online_sol['pitch_deg']:.0f}_a{recovered_online_sol['azimuth_deg']:+.0f}",
                    base_pose=bp_exec,
                    render=False,
                    transit_speed=0.85,
                    approach_speed=0.35,
                    lift_speed=0.35,
                    online_planning_mode=True,
                    precomputed_plan=recovered_online_sol['plan'],
                    hold_base_during_grasp=True,
                )
                physx_verify = dict(
                    recovered_by=first_recovery_factor,
                    base_pose_w=list(bp_exec),
                    pitch_deg=recovered_online_sol['pitch_deg'],
                    azimuth_deg=recovered_online_sol['azimuth_deg'],
                    success=bool(rep.success),
                    failure_stage=rep.failure_stage,
                    reason=rep.reason,
                    physical_collision=rep.physical_collision,
                    obstacle_max_drift_mm=round(float(rep.obstacle_max_drift_m) * 1000.0, 2),
                    ext_end_clearance_mm=(round(float(rep.extracted_end_clearance_m) * 1000.0, 2) if rep.extracted_end_clearance_m is not None else None),
                    hold_min_dz_cm=round(float(rep.hold_min_dz_m) * 100.0, 2),
                )
                print(f"  [PHYSX-VERIFY via {first_recovery_factor}] {'PASS' if rep.success else 'FAIL'} ({rep.failure_stage}:{rep.reason}) drift={physx_verify['obstacle_max_drift_mm']}mm extClr={physx_verify['ext_end_clearance_mm']}mm", flush=True)

            report[sc.scenario_id] = dict(
                index=meta.index,
                target_object=sc.target_object,
                layout_family=meta.layout_family,
                target_depth_m=meta.target_depth_m,
                target_y_m=meta.target_y_m,
                target_yaw_deg=meta.target_yaw_deg,
                init_base_pose=list(base_init),
                view1_snapshot=view1_snapshot,
                fit_info=fit_info,
                first_recovery_factor=first_recovery_factor,
                ablations=ablations,
                physx_verify=physx_verify,
            )

        out_path.write_text(json.dumps(dict(timestamp=datetime.now().isoformat(timespec='seconds'), device=args.device, scenarios=report), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'\n[T4] Saved -> {out_path}', flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        return 1
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
