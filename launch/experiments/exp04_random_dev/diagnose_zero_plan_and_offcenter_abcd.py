"""2026-12-18 专项诊断：
Part 1 — 新版 v02_single_class_mixed36 全部 13 个零规划任务的精确首败位置逐项审计；
Part 2 — 非居中解析几何抓取原型控制变量对照（A 居中 / B 仅改抓点 / C 偏心抓点+退出几何 / D 离线真值上限）
         在同预算 K=16 与扩预算 K=64 下的多阶段指标与轻量盒体默认速度完整 PhysX 物理验证。

严格遵循 AGENTS.md 与本轮边界：
- 零动态三维真值泄漏（D 严格仅离线对照）；
- 严禁关闭掌部净空筛选（palm_gap >= 1.0 mm 始终启用）；
- 不修改冻结夹爪参数、不修改正式 B5 策略、不针对任何资产 ID 写特判；
- 物理验证严格使用默认接触速度（approach = lift = 0.35 rad/s），轻量盒体物理执行、重物（411g cracker_box）
  单列几何/规划结果与夹爪载荷限制，避免将载荷上限混为几何失败。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.grasp_interface import (
    GraspObservationInput,
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.multiview_fusion import (
    MultiViewSceneFusion,
    _palm_and_corridor_from_3d_grid,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    LINK6_COLLIDER_LOCAL_MAX,
    SingleViewGeometryEstimate,
    _make_grasp_from_angles,
    compute_local_effective_grasp_width,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.offcenter_grasp_generator import (
    _cuboid_z_levels,
    _default_azimuths_for_est,
    make_grasp_generator,
)
from mobile_manipulator.perception.segmenter import OracleSegmenter, target_class_to_shape_family
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    DEFAULT_TCP_OFFSET_Z_M,
    GraspPlanner6D,
    GraspPose6D,
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    UsdCollisionValidator,
    _apply_optional_base_hold,
    _move_arm_tracked,
    build_grasp_rotation,
    build_static_fixture_shapes,
    object_world_max_x,
)
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.randomized_shelf_scenarios import load_randomized_scenarios_json
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


ZERO_PLAN_V02_INDICES = (6, 8, 9, 10, 11, 12, 13, 19, 20, 24, 26, 32, 33)


def _trace_centered_exact_first_failure(
    fus: MultiViewSceneFusion,
    est: SingleViewGeometryEstimate,
    base_pose_w: tuple[float, float, float],
    planner: GraspPlanner6D,
    rm4d: ComfortRM4D,
    *,
    palm_min_gap_m: float = 0.001,
) -> dict:
    """对原始居中管线逐级追踪第一个把候选清零的确切阶段。"""
    if not est.valid or est.est_center_w is None or est.est_size_xyz is None:
        return dict(
            first_failure_stage='1_geometry_estimate_invalid',
            detail=est.failure_reason,
            counts=dict(n_grid=0),
        )

    z_levels = _cuboid_z_levels(est, fus.floor_z_m)
    pitches = (45.0, 55.0, 65.0, 75.0, 82.5, 90.0)
    azimuths = _default_azimuths_for_est(est)
    cached_states = fus.local_grid.state_grid() if fus.local_grid is not None else None
    bx = np.array([[float(base_pose_w[0])]], dtype=np.float64)
    by = np.array([[float(base_pose_w[1])]], dtype=np.float64)
    byaw = float(base_pose_w[2])

    T_est = est.world_pose_matrix()
    R_est = T_est[:3, :3]
    est_half = 0.5 * np.asarray(est.est_size_xyz, dtype=np.float64)

    counts = dict(
        n_grid=0,
        n_built_none_collinear_axis=0,
        n_built_none_no_contact_slice=0,
        n_l1_width_exceeded=0,
        n_l1_other_reject=0,
        n_l1_pass_num_coarse=0,
        n_palm_reject=0,
        n_rm4d_reject=0,
        n_palm_and_rm4d_pass=0,
    )
    widths_mm: list[float] = []
    palm_gaps_mm: list[float] = []
    rm4d_vals: list[float] = []
    l1_reasons: dict[str, int] = {}

    for p_deg in pitches:
        for a_deg in azimuths:
            for gz in z_levels:
                counts['n_grid'] += 1
                built = _make_grasp_from_angles(
                    est, p_deg, a_deg, gz,
                    retract_mode='shelf_extract',
                    shelf_front_edge_x=fus.shelf_front_edge_x,
                    table_height_m=fus.floor_z_m,
                )
                if built is None:
                    # 精细区分“接近方向与主轴共线(n_pc<0.80)” vs “无有效指面接触截面(has_contact=False)”
                    pr, az = math.radians(p_deg), math.radians(a_deg)
                    app = np.array([math.sin(pr) * math.cos(az), math.sin(pr) * math.sin(az), -math.cos(pr)], dtype=np.float64)
                    if est.est_shape == 'cylinder':
                        counts['n_built_none_no_contact_slice'] += 1
                    else:
                        any_axis_ok = False
                        for ax_v in (R_est[:, 1], R_est[:, 0]):
                            if float(np.linalg.norm(ax_v - float(np.dot(ax_v, app)) * app)) >= 0.80:
                                any_axis_ok = True
                        if any_axis_ok:
                            counts['n_built_none_no_contact_slice'] += 1
                        else:
                            counts['n_built_none_collinear_axis'] += 1
                    continue

                g, _, _ = built
                widths_mm.append(round(g.grasp_width_m * 1000.0, 2))
                l1_ok, l1_rsn = planner.check_geometry_applicable(g)
                if not l1_ok:
                    rk = l1_rsn.split('(')[0]
                    l1_reasons[rk] = l1_reasons.get(rk, 0) + 1
                    if 'exceeds' in l1_rsn or 'grasp_width' in l1_rsn:
                        counts['n_l1_width_exceeded'] += 1
                    else:
                        counts['n_l1_other_reject'] += 1
                    continue

                counts['n_l1_pass_num_coarse'] += 1
                rm_s = float(rm4d.query_base_scores(
                    np.asarray(g.grasp_center_w), np.asarray(g.approach_dir_w),
                    bx, by, base_yaw=byaw, mode='comfort',
                )[0, 0])
                rm4d_vals.append(round(rm_s, 3))
                palm_ok = False
                best_gap = -1e9
                if fus.local_grid is not None and cached_states is not None:
                    for fl in (False, True):
                        ok_fl, pv_fl = _palm_and_corridor_from_3d_grid(
                            g, est, fus.fused_target_points_task, fus.local_grid, cached_states,
                            flip_180=fl, palm_min_gap_m=palm_min_gap_m,
                        )
                        palm_ok = palm_ok or ok_fl
                        best_gap = max(best_gap, float(pv_fl['palm_vs_est_target_gap_m']))
                palm_gaps_mm.append(round(best_gap * 1000.0, 2))
                if not palm_ok:
                    counts['n_palm_reject'] += 1
                if rm_s <= 0.05:
                    counts['n_rm4d_reject'] += 1
                if palm_ok and rm_s > 0.05:
                    counts['n_palm_and_rm4d_pass'] += 1

    # 判定严格的首个清零阶段
    if counts['n_grid'] == 0:
        stage = '2_raw_grasp_construct_empty_grid'
    elif counts['n_l1_width_exceeded'] + counts['n_l1_other_reject'] + counts['n_l1_pass_num_coarse'] == 0:
        stage = (
            '3_no_valid_contact_slice'
            if counts['n_built_none_no_contact_slice'] >= counts['n_built_none_collinear_axis']
            else '2_raw_grasp_construct_failed_axis_collinear'
        )
    elif counts['n_l1_pass_num_coarse'] == 0:
        stage = (
            '4_gripper_width_exceeded_L1'
            if counts['n_l1_width_exceeded'] >= counts['n_l1_other_reject']
            else '5_L1_other_geometry_reject'
        )
    elif counts['n_palm_and_rm4d_pass'] == 0:
        if counts['n_palm_reject'] == counts['n_l1_pass_num_coarse']:
            stage = '6_palm_clearance_reject_100pct'
        elif counts['n_rm4d_reject'] == counts['n_l1_pass_num_coarse']:
            stage = '7_rm4d_threshold_reject_100pct'
        else:
            stage = '6_7_palm_and_rm4d_joint_reject'
    else:
        stage = '8_passed_to_planning'

    return dict(
        first_failure_stage=stage,
        est_shape=est.est_shape,
        est_size_mm=[round(v * 1000.0, 1) for v in est.est_size_xyz],
        est_yaw_deg=round(math.degrees(est.est_yaw_rad), 1),
        azimuths_sampled=list(azimuths),
        counts=counts,
        l1_reasons=l1_reasons,
        grasp_width_range_mm=([min(widths_mm), max(widths_mm)] if widths_mm else None),
        palm_gap_range_mm=([min(palm_gaps_mm), max(palm_gaps_mm)] if palm_gaps_mm else None),
        rm4d_range=([min(rm4d_vals), max(rm4d_vals)] if rm4d_vals else None),
    )


def _execute_physx_with_slip_telemetry(
    runtime,
    planner: GraspPlanner6D,
    sc: ShelfScenarioSpec,
    grasp: GraspPose6D,
    plan,
    gt_pos_init: np.ndarray,
    gt_quat_init: np.ndarray,
    label: str,
) -> dict:
    """以严格默认接触速度（0.35 rad/s）完整物理执行并记录偏心滑移、倾转角、邻物漂移与出架净空。"""
    target_obj = runtime.scene.objects[sc.target_object]
    eval_spec = runtime.scene.specs[sc.target_object]
    l6_ids, _ = runtime.robot.find_bodies(['xarm_link6'], preserve_order=True)
    l6_bid = int(l6_ids[0])
    hold_pose = tuple(float(v) for v in sc.base_pose)
    hold_stats: dict = {}

    # 记录邻物初位以计算物理邻物漂移
    neigh_init = {}
    for nm in sc.active_objects:
        if nm != sc.target_object:
            np0, _ = runtime.scene.object_pose(nm)
            neigh_init[nm] = np0.copy()

    def _get_l6_and_obj():
        b_st = runtime.robot.data.body_state_w[0, l6_bid].detach().cpu().numpy()
        T_l6 = pose_matrix(b_st[:3], b_st[3:7])
        t_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
        p_o = t_st[:3].astype(np.float64)
        q_o = t_st[3:7].astype(np.float64)
        T_o = pose_matrix(p_o, q_o)
        p_rel = T_l6[:3, :3].T @ (p_o - T_l6[:3, 3])
        return b_st[:3].astype(np.float64), p_o, q_o, T_o[:3, :3], p_rel

    R_init = pose_matrix(gt_pos_init, gt_quat_init)[:3, :3]

    # 预开口 -> transit -> pregrasp -> approach (0.35 rad/s)
    pre_cmd = float(grasp.pregrasp_gripper_command())
    runtime.submit_gripper_target(pre_cmd)
    for _ in range(150):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        if abs(runtime.actual_gripper_opening() - pre_cmd) < 0.03:
            break

    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    _move_arm_tracked(runtime, q_home, speed=2.0, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    _move_arm_tracked(runtime, plan.q_transit, speed=2.0, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    _move_arm_tracked(runtime, plan.q_pregrasp, speed=2.0, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    ok_app, rsn_app, _ = _move_arm_tracked(runtime, plan.q_grasp, speed=0.35, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    if not ok_app:
        return dict(label=label, success=False, failure_stage='approach', reason=rsn_app)

    # 闭合 1.5 s
    runtime.submit_gripper_target(0.0)
    for _ in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)

    l6_close, obj_close, q_close, R_close, rel_close = _get_l6_and_obj()
    opening_close = round(float(runtime.actual_gripper_opening()), 4)
    # 闭合后物体相对初态竖直轴倾斜角（量化偏心扭矩引起的俯仰/翻滚偏转）
    z_dot_close = float(np.clip(np.dot(R_close[:, 2], R_init[:, 2]), -1.0, 1.0))
    tilt_close_deg = round(math.degrees(math.acos(z_dot_close)), 2)

    # 微抬 (0.35)
    _move_arm_tracked(runtime, plan.q_micro_lift, speed=0.35, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    l6_ml, obj_ml, _, R_ml, rel_ml = _get_l6_and_obj()
    slip_ml_3d = round(float(np.linalg.norm(rel_ml - rel_close) * 1000.0), 2)
    tilt_ml_deg = round(math.degrees(math.acos(float(np.clip(np.dot(R_ml[:, 2], R_init[:, 2]), -1.0, 1.0)))), 2)

    # 水平抽出 (0.35)
    n_wp = len(plan.q_extract_waypoints)
    for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
        _move_arm_tracked(
            runtime, q_wp, speed=0.35, tol=0.03, timeout_s=8.0, render=False,
            settle_steps=18 if wp_i == n_wp - 1 else 4,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
    l6_ext, obj_ext, q_ext, R_ext, rel_ext = _get_l6_and_obj()
    slip_ext_3d = round(float(np.linalg.norm(rel_ext - rel_close) * 1000.0), 2)
    tilt_ext_deg = round(math.degrees(math.acos(float(np.clip(np.dot(R_ext[:, 2], R_init[:, 2]), -1.0, 1.0)))), 2)
    ext_max_x = float(object_world_max_x(eval_spec, obj_ext, q_ext))
    ext_clr_mm = round((float(grasp.shelf_front_edge_x) - ext_max_x) * 1000.0, 2)

    planned_dx_mm = round((float(grasp.grasp_center_w[0]) - float(grasp.extract_clear_x_m)) * 1000.0, 2)
    actual_eef_dx_mm = round((float(l6_close[0]) - float(l6_ext[0])) * 1000.0, 2)
    actual_obj_dx_mm = round((float(obj_close[0]) - float(obj_ext[0])) * 1000.0, 2)
    extract_slip_x_mm = round(actual_eef_dx_mm - actual_obj_dx_mm, 2)

    # 外抬 (0.35)
    if plan.q_lift is not None:
        _move_arm_tracked(runtime, plan.q_lift, speed=0.35, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    _, obj_lift, _, _, _ = _get_l6_and_obj()
    lift_dz_cm = round((float(obj_lift[2]) - float(gt_pos_init[2])) * 100.0, 2)

    # 2 s 悬停
    hold_steps = int(round(HOLD_SUCCESS_DURATION_S / runtime.dt))
    min_dz = float(obj_lift[2] - gt_pos_init[2])
    max_hold_slip = 0.0
    max_hold_tilt = max(tilt_close_deg, tilt_ml_deg, tilt_ext_deg)
    for _ in range(hold_steps):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        _, po, _, Ro, pr = _get_l6_and_obj()
        min_dz = min(min_dz, float(po[2] - gt_pos_init[2]))
        max_hold_slip = max(max_hold_slip, float(np.linalg.norm(pr - rel_close) * 1000.0))
        td = math.degrees(math.acos(float(np.clip(np.dot(Ro[:, 2], R_init[:, 2]), -1.0, 1.0))))
        max_hold_tilt = max(max_hold_tilt, td)

    _, obj_end, q_end, _, _ = _get_l6_and_obj()
    hold_max_x = float(object_world_max_x(eval_spec, obj_end, q_end))
    hold_clr_mm = round((float(grasp.shelf_front_edge_x) - hold_max_x) * 1000.0, 2)
    hold_min_dz_cm = round(min_dz * 100.0, 2)

    # 邻物漂移
    max_drift_mm = 0.0
    for nm, p0 in neigh_init.items():
        p1, _ = runtime.scene.object_pose(nm)
        max_drift_mm = max(max_drift_mm, float(np.linalg.norm(p1 - p0) * 1000.0))

    ecc_gt_xy_mm = round(float(math.hypot(float(grasp.grasp_center_w[0]) - float(gt_pos_init[0]), float(grasp.grasp_center_w[1]) - float(gt_pos_init[1])) * 1000.0), 2)

    if ext_clr_mm <= 0.0:
        succ, stage, rsn = False, 'L6_lift_achieved', f'not_fully_extracted(clr={ext_clr_mm:+.1f}mm)'
    elif lift_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
        succ, stage, rsn = False, 'L6_lift_achieved', f'insufficient_lift(dz={lift_dz_cm:.1f}cm)'
    elif hold_min_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
        succ, stage, rsn = False, 'L7_hold_stable_2s', f'slipped_during_hold(min_dz={hold_min_dz_cm:.1f}cm)'
    elif hold_clr_mm <= 0.0:
        succ, stage, rsn = False, 'L7_hold_stable_2s', f'reentered_shelf(clr={hold_clr_mm:+.1f}mm)'
    else:
        succ, stage, rsn = True, 'PASS', 'full_physics_shelf_extract_2s_hold_success'

    return dict(
        label=label,
        success=succ,
        failure_stage=stage,
        reason=rsn,
        eccentric_vs_gt_xy_mm=ecc_gt_xy_mm,
        extract_clear_x_m=round(float(grasp.extract_clear_x_m), 4),
        opening_after_close=opening_close,
        planned_extract_dx_mm=planned_dx_mm,
        actual_eef_extract_dx_mm=actual_eef_dx_mm,
        actual_obj_extract_dx_mm=actual_obj_dx_mm,
        extract_slip_x_mm=extract_slip_x_mm,
        micro_lift_slip_3d_mm=slip_ml_3d,
        extract_end_slip_3d_mm=slip_ext_3d,
        hold_max_slip_3d_mm=round(max_hold_slip, 2),
        tilt_close_deg=tilt_close_deg,
        tilt_micro_lift_deg=tilt_ml_deg,
        tilt_extract_deg=tilt_ext_deg,
        max_hold_tilt_deg=round(max_hold_tilt, 2),
        obstacle_max_drift_mm=round(max_drift_mm, 2),
        ext_end_clearance_mm=ext_clr_mm,
        hold_end_clearance_mm=hold_clr_mm,
        lift_dz_cm=lift_dz_cm,
        hold_min_dz_cm=hold_min_dz_cm,
    )


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='2026-12-18: 13 zero-plan first-failure audit + A/B/C/D off-center benchmark.')
    parser.add_argument('--out-json', type=str, required=True)
    parser.add_argument('--render-gpu', type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    cands_rm4d = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    rm4d = ComfortRM4D.load(str(cands_rm4d[0]))

    v01_sc, v01_mt, _ = load_randomized_scenarios_json(ROOT / 'mobile_manipulator' / 'tasks' / 'random_shelf_dev_v01_mixed36.json')
    v02_sc, v02_mt, _ = load_randomized_scenarios_json(ROOT / 'mobile_manipulator' / 'tasks' / 'random_shelf_dev_v02_single_class_mixed36.json')
    v01_by_idx = {m.index: (s, m) for s, m in zip(v01_sc, v01_mt)}
    v02_by_idx = {m.index: (s, m) for s, m in zip(v02_sc, v02_mt)}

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
            scene='exp04_rack35_mixed',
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
        static_boxes = runtime.scene.cfg.static_box_specs()
        gt_val = UsdCollisionValidator(runtime)
        seg = OracleSegmenter(min_target_pixels=80)
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
        adapter = GripperFrameAdapter()

        def _capture_views(sc: ShelfScenarioSpec, view_names: tuple[str, ...]):
            reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)
            t_spec = runtime.scene.specs[sc.target_object]
            gt_pos, gt_quat = runtime.scene.object_pose(sc.target_object)
            gt_poses = runtime.scene.collision_body_poses()
            neighbors = []
            for nm in sc.active_objects:
                if nm != sc.target_object:
                    np_n, nq_n = runtime.scene.object_pose(nm)
                    neighbors.append((runtime.scene.specs[nm], np_n, nq_n))

            pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
            fus = MultiViewSceneFusion(
                pose_provider=pp, static_fixture_shapes=static_shapes, rm4d=rm4d,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
            )
            taken = []
            for vn in view_names:
                q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
                ov, _, _ = fus.build_online_validator()
                vps = resolve_safe_viewpoints(fus, q_cur=q_cur, planner=planner, online_validator=ov, view_names=(vn,))
                if not vps:
                    continue
                ok_v, frame, _, _ = execute_viewpoint_capture(runtime, vps[0], speed=2.0, render=False, base_hold_pose_w=sc.base_pose)
                if not ok_v or frame is None:
                    continue
                rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                sres = seg.predict(
                    rgb=rgb, target_class=sc.target_class,
                    depth_m=np.asarray(frame.depth_m, dtype=np.float32),
                    context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
                )
                fus.update(frame, sres)
                taken.append(vn)
            oval, obs_shapes, obs_pts_w = fus.build_online_validator()
            cam_list = fus.view_target_camera_positions_task or fus.view_camera_positions_task
            mean_cam = np.mean(np.stack(cam_list, axis=0), axis=0) if cam_list else np.array([0.6, 0.0, 0.7])
            t_pts_w = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
            est = fit_single_view_geometry(
                t_pts_w, mean_cam, table_height_m=fus.floor_z_m,
                shape_family_hint=target_class_to_shape_family(sc.target_class),
            )
            return dict(
                t_spec=t_spec, gt_pos=gt_pos, gt_quat=gt_quat, gt_poses=gt_poses,
                neighbors=neighbors, pp=pp, fus=fus, oval=oval, obs_shapes=obs_shapes,
                obs_pts_w=obs_pts_w, t_pts_w=t_pts_w, est=est, views_taken=taken,
                base_pose_w=tuple(float(v) for v in pp.get_base_pose_world()),
            )

        # ===================================================================
        # PART 1: 13 个零规划任务的精确首败位置逐项审计
        # ===================================================================
        print('\n=== [PART 1] 13 Zero-Plan Tasks Exact First-Failure Audit ===', flush=True)
        part1_results = {}
        for idx in ZERO_PLAN_V02_INDICES:
            sc, meta = v02_by_idx[idx]
            views = sc.view_sequence[:2] if sc.target_class == 'box' else sc.view_sequence[:1]
            cap = _capture_views(sc, views)
            tr = _trace_centered_exact_first_failure(cap['fus'], cap['est'], cap['base_pose_w'], planner, rm4d)
            part1_results[sc.scenario_id] = dict(
                index=idx,
                target_object=sc.target_object,
                target_class=sc.target_class,
                shape_family_hint=target_class_to_shape_family(sc.target_class),
                gt_size_mm=[round(v * 1000.0, 1) for v in cap['t_spec'].size],
                gt_yaw_deg=round(float(meta.target_yaw_deg), 1),
                views_taken=cap['views_taken'],
                **tr,
            )
            c = tr['counts']
            print(
                f"  #{idx:02d} {sc.target_object:24s} yaw={meta.target_yaw_deg:+5.1f} | {tr['first_failure_stage']:36s} "
                f"| est={tr.get('est_shape')}{tr.get('est_size_mm')} | grid={c.get('n_grid')} collin={c.get('n_built_none_collinear_axis')} nocont={c.get('n_built_none_no_contact_slice')} l1W={c.get('n_l1_width_exceeded')} coarse={c.get('n_l1_pass_num_coarse')} palmRej={c.get('n_palm_reject')} rmRej={c.get('n_rm4d_reject')} | w={tr.get('grasp_width_range_mm')} palm={tr.get('palm_gap_range_mm')}",
                flush=True,
            )

        # ===================================================================
        # PART 2: 非居中几何抓取原型 A / B / C / D 控制变量对照 + 轻量盒体 PhysX 验证
        # ===================================================================
        print('\n=== [PART 2] Off-Center Geometric Grasp Baseline A / B / C / D Benchmark ===', flush=True)
        pudding_single_sc = ShelfScenarioSpec(
            scenario_id='T6_SINGLE_008_pudding_box',
            category='single_box',
            scene_name='exp04_rack35_mixed',
            target_object='ycb_008_pudding_box',
            target_class='box',
            active_objects={'ycb_008_pudding_box': (1.05, 0.00, 0.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='Single 008_pudding_box in exp04_rack35_mixed',
        )

        # (case_id, scenario_spec, view_names, physx_variants_to_run)
        abcd_cases = [
            ('01_pudding_single_1v', pudding_single_sc, ('SV_front_mid',), ('A_centered', 'C_offcenter_full')),
            ('02_pudding_single_2v', pudding_single_sc, ('SV_front_mid', 'SV_left_oblique'), ('B_offcenter_pos_only', 'C_offcenter_full')),
            ('03_v01_#12_pudding_2v', v01_by_idx[12][0], v01_by_idx[12][0].view_sequence[:2], ('C_offcenter_full',)),
            ('04_v02_#11_pudding_2v', v02_by_idx[11][0], v02_by_idx[11][0].view_sequence[:2], ('B_offcenter_pos_only', 'C_offcenter_full')),
            ('05_v02_#32_cracker_411g_2v', v02_by_idx[32][0], v02_by_idx[32][0].view_sequence[:2], ()),  # 重物 411g 单列几何规划与载荷分析
            ('06_v02_#33_pudding_2v', v02_by_idx[33][0], v02_by_idx[33][0].view_sequence[:2], ('C_offcenter_full',)),
            ('07_v02_#19_gelatin_2v', v02_by_idx[19][0], v02_by_idx[19][0].view_sequence[:2], ('C_offcenter_full',)),
            ('08_v02_#28_box_reg_1v', v02_by_idx[28][0], v02_by_idx[28][0].view_sequence[:1], ('A_centered', 'C_offcenter_full')),
            ('09_v02_#23_gelatin_reg_1v', v02_by_idx[23][0], v02_by_idx[23][0].view_sequence[:1], ('A_centered', 'C_offcenter_full')),
        ]

        gen_a = make_grasp_generator('centered_analytical')
        gen_b = make_grasp_generator('offcenter_pos_only')
        gen_c = make_grasp_generator('offcenter_analytical')

        part2_results = {}
        for case_id, sc, view_names, physx_list in abcd_cases:
            cap = _capture_views(sc, view_names)
            t_spec = cap['t_spec']
            mass_g = round(float(t_spec.mass) * 1000.0, 1)
            est = cap['est']
            ce_mm = round(float(np.linalg.norm(np.asarray(est.est_center_w) - cap['gt_pos']) * 1000.0), 2) if (est.valid and est.est_center_w) else None
            obs = GraspObservationInput(
                target_points_w=cap['t_pts_w'],
                obstacle_points_w=cap['obs_pts_w'],
                base_pose_w=cap['base_pose_w'],
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                retract_mode='shelf_extract',
                target_class=sc.target_class,
                est_geometry=est,
                local_grid=cap['fus'].local_grid,
            )

            def _eval_variant(gen, v_name: str, obs_in: GraspObservationInput, val_in, *, scene_poses=None, t_pref='', t_spec_ov=None, t_T_ov=None):
                tg0 = time.perf_counter()
                props = gen.generate(obs_in)
                gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
                out_budgets = {}
                best_item_k16 = None
                best_item_k64 = None
                for k_bud in (16, 64):
                    ev = evaluate_proposals_four_stages(
                        props, obs_in, adapter=adapter, planner=planner,
                        validator=val_in, q_plan_start=q_home,
                        k_plan_budget=k_bud, rm4d=rm4d, rm4d_min_threshold=0.05,
                        use_method_raw_score_order=True,
                        target_object_spec=t_spec_ov,
                        target_world_pose=t_T_ov,
                        validator_scene_poses=scene_poses,
                        validator_target_prefix=t_pref,
                    )
                    top_info = None
                    if ev.planned_feasible:
                        # 选取规划可行且质量最高的代表解（并做离线 v2 复核，仅记录不回流！）
                        top = ev.planned_feasible[0]
                        if k_bud == 16:
                            best_item_k16 = top
                        else:
                            best_item_k64 = top
                        v2r = evaluate_candidate_compound_geom(
                            top.adapted.grasp,
                            target_spec=t_spec, target_pos_w=cap['gt_pos'], target_quat_wxyz=cap['gt_quat'],
                            neighbor_specs_and_poses=cap['neighbors'], static_box_specs=static_boxes,
                            flipped_180=bool(top.plan.flipped_180),
                        )
                        md = top.adapted.proposal.metadata
                        top_info = dict(
                            pre_rank=top.pre_rank,
                            grasp_mode=md.get('grasp_mode'),
                            pitch_deg=md.get('pitch_deg'),
                            azimuth_deg=md.get('azimuth_deg'),
                            front_shift_mm=md.get('front_shift_mm', 0.0),
                            eccentric_est_mm=md.get('eccentric_offset_xy_mm', 0.0),
                            palm_gap_mm=md.get('palm_gap_mm'),
                            extract_clear_x_m=round(float(top.adapted.grasp.extract_clear_x_m), 4),
                            min_joint_margin_deg=round(float(top.plan.min_joint_margin_deg or 0.0), 2),
                            v2_ok=bool(v2r.geom_eval_v2_ok),
                            v2_ext_neigh_mm=v2r.held_extract_neighbor_clearance_mm,
                            v2_preopen_margin_mm=v2r.preopen_margin_mm,
                            v2_reasons=v2r.geom_eval_v2_reasons,
                        )
                    out_budgets[f'K{k_bud}'] = dict(
                        n_raw=ev.n_stage1_raw_proposals,
                        n_l1_pass=ev.n_stage2_l1_pass,
                        n_rm4d_pass=ev.n_stage2_prefilter_pass,
                        n_entered_plan=ev.n_stage3_entered_plan,
                        n_plan_feasible=ev.n_stage3_plan_feasible,
                        hit_rate=(round(ev.n_stage3_plan_feasible / ev.n_stage3_entered_plan, 4) if ev.n_stage3_entered_plan > 0 else 0.0),
                        stage3_failures=ev.stage3_failure_stages,
                        gen_ms=gen_ms,
                        adapt_ms=ev.timings_ms['adapt_ms'],
                        plan_ms=ev.timings_ms['plan_ms'],
                        top=top_info,
                    )
                return out_budgets, (best_item_k16 or best_item_k64)

            res_a, pick_a = _eval_variant(gen_a, 'A_centered', obs, cap['oval'])
            res_b, pick_b = _eval_variant(gen_b, 'B_offcenter_pos_only', obs, cap['oval'])
            res_c, pick_c = _eval_variant(gen_c, 'C_offcenter_full', obs, cap['oval'])

            # D: 离线真值几何上限（严格仅离线对照）
            _, _, tyaw_gt = sc.active_objects[sc.target_object]
            gt_est = SingleViewGeometryEstimate(
                valid=True, failure_reason='offline_gt_diag', est_shape='cuboid',
                est_center_w=(float(cap['gt_pos'][0]), float(cap['gt_pos'][1]), float(cap['gt_pos'][2])),
                est_size_xyz=tuple(float(v) for v in t_spec.size),
                est_yaw_rad=math.radians(float(tyaw_gt)),
            )
            obs_d = GraspObservationInput(
                target_points_w=np.empty((0, 3), dtype=np.float64),
                obstacle_points_w=np.empty((0, 3), dtype=np.float64),
                base_pose_w=cap['base_pose_w'],
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                retract_mode='shelf_extract',
                target_class=sc.target_class,
                est_geometry=gt_est,
            )
            T_gt = pose_matrix(cap['gt_pos'], cap['gt_quat'])
            res_d, _ = _eval_variant(
                gen_c, 'D_offline_gt_upper', obs_d, gt_val,
                scene_poses=cap['gt_poses'], t_pref=t_spec.prim_path,
                t_spec_ov=t_spec, t_T_ov=T_gt,
            )

            print(
                f"  [{case_id:26s}] {sc.target_object:20s} ({mass_g:5.0f}g) cE={ce_mm}mm "
                f"| A(K16/64)={res_a['K16']['n_plan_feasible']}/{res_a['K64']['n_plan_feasible']} "
                f"| B={res_b['K16']['n_plan_feasible']}/{res_b['K64']['n_plan_feasible']} "
                f"| C={res_c['K16']['n_plan_feasible']}/{res_c['K64']['n_plan_feasible']} "
                f"| D_GT={res_d['K16']['n_plan_feasible']}/{res_d['K64']['n_plan_feasible']}",
                flush=True,
            )

            # 对指定的轻量盒体代表变体执行默认速度（0.35 rad/s）完整 PhysX 物理验证
            picks = {'A_centered': pick_a, 'B_offcenter_pos_only': pick_b, 'C_offcenter_full': pick_c}
            physx_runs = {}
            for v_key in physx_list:
                pk = picks.get(v_key)
                if pk is None:
                    physx_runs[v_key] = dict(executed=False, reason='no_feasible_plan')
                    continue
                reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)
                gt_p_run, gt_q_run = runtime.scene.object_pose(sc.target_object)
                ex = _execute_physx_with_slip_telemetry(
                    runtime, planner, sc, pk.adapted.grasp, pk.plan,
                    gt_p_run, gt_q_run, f'{case_id}:{v_key}',
                )
                ex['executed'] = True
                ex['plan_budget_source'] = 'K16' if pk.pre_rank <= 16 else f'K64(rank={pk.pre_rank})'
                ex['grasp_mode'] = pk.adapted.proposal.metadata.get('grasp_mode')
                ex['front_shift_mm'] = pk.adapted.proposal.metadata.get('front_shift_mm', 0.0)
                ex['palm_gap_mm'] = pk.adapted.proposal.metadata.get('palm_gap_mm')
                physx_runs[v_key] = ex
                print(
                    f"    [PHYSX {v_key:20s}] {'PASS' if ex['success'] else 'FAIL'} ({ex['failure_stage']}:{ex['reason']}) "
                    f"| mode={ex['grasp_mode']} eccGT={ex['eccentric_vs_gt_xy_mm']}mm slipX={ex['extract_slip_x_mm']}mm slip3D={ex['hold_max_slip_3d_mm']}mm tilt={ex['max_hold_tilt_deg']}° drift={ex['obstacle_max_drift_mm']}mm extClr={ex['ext_end_clearance_mm']}mm",
                    flush=True,
                )

            part2_results[case_id] = dict(
                scenario_id=sc.scenario_id,
                target_object=sc.target_object,
                mass_g=mass_g,
                gt_size_mm=[round(v * 1000.0, 1) for v in t_spec.size],
                gt_yaw_deg=round(float(sc.active_objects[sc.target_object][2]), 1),
                views_taken=cap['views_taken'],
                base_pose_w=list(cap['base_pose_w']),
                est_size_mm=([round(v * 1000.0, 1) for v in est.est_size_xyz] if (est.valid and est.est_size_xyz) else None),
                est_center_err_mm=ce_mm,
                A_centered=res_a,
                B_offcenter_pos_only=res_b,
                C_offcenter_full=res_c,
                D_offline_gt_upper=res_d,
                physx_verification=physx_runs,
                heavy_mass_note=('mass_411g_exceeds_frozen_200_300g_gripper_ceiling_geom_plan_only' if mass_g > 300.0 else None),
            )

        out_path.write_text(
            json.dumps(
                dict(
                    timestamp=datetime.now().isoformat(timespec='seconds'),
                    device=args.device,
                    part1_zero_plan_13_first_failure=part1_results,
                    part2_offcenter_abcd=part2_results,
                ),
                indent=2,
                ensure_ascii=False,
            ) + '\n',
            encoding='utf-8',
        )
        print(f'\n[DONE] Saved -> {out_path}', flush=True)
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
