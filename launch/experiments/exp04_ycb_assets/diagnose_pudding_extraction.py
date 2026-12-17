"""任务六专项诊断：008_pudding_box 完整出架失败四路对照（A 原单视 / B 增一合法侧视 / C 仅增保守抽出余量 / D 离线真值参考抽出距）。

保持同一物体（ycb_008_pudding_box, 187g, 114x38x90mm）、同一货架场景（exp04_rack35_ycb）、
同一初态与首视点（SV_front_mid），使用默认速度执行器（approach/lift=0.35 rad/s）逐项精确测量：
- 目标中心各轴有符号估计误差 (dx, dy, dz) mm
- 目标前后边界 (min_x / max_x) 与纵深估计误差
- 实际抓取点相对真实质心偏移与闭合后物体相对夹爪位姿
- 规划抽出位移 vs EEF 实际抽出位移 vs 物体实际抽出位移
- 微抬/抽出/外抬/2s 悬停阶段的物体相对滑移量
- 最终完整出架净空与成败。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.multiview_fusion import (
    MultiViewSceneFusion,
    generate_and_plan_multiview_candidates,
)
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    GraspPose6D,
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    UsdCollisionValidator,
    _apply_optional_base_hold,
    _move_arm_tracked,
    build_static_fixture_shapes,
    object_world_max_x,
)
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


def _signed_geom_errors(est, t_spec, gt_pos: np.ndarray, gt_quat: np.ndarray) -> dict:
    # 真值 AABB（yaw=0 时局部 X 对应世界 X）
    gt_min_x = float(gt_pos[0]) - 0.5 * float(t_spec.size[0])
    gt_max_x = float(gt_pos[0]) + 0.5 * float(t_spec.size[0])
    ec = np.asarray(est.est_center_w, dtype=np.float64)
    es = np.asarray(est.est_size_xyz, dtype=np.float64)
    # 估计物体在世界 X 方向的半长投影
    cy = abs(float(np.cos(est.est_yaw_rad)))
    sy = abs(float(np.sin(est.est_yaw_rad)))
    est_hx = 0.5 * (cy * float(es[0]) + sy * float(es[1]))
    est_min_x = float(ec[0]) - est_hx
    est_max_x = float(ec[0]) + est_hx
    diff = (ec - gt_pos) * 1000.0
    return dict(
        gt_center_w=[round(float(v), 4) for v in gt_pos],
        est_center_w=[round(float(v), 4) for v in ec],
        signed_center_err_xyz_mm=[round(float(v), 2) for v in diff],
        norm_center_err_mm=round(float(np.linalg.norm(diff)), 2),
        gt_size_xyz_mm=[round(float(v) * 1000.0, 2) for v in t_spec.size],
        est_size_xyz_mm=[round(float(v) * 1000.0, 2) for v in es],
        est_yaw_deg=round(float(np.degrees(est.est_yaw_rad)), 2),
        gt_front_x_m=round(gt_min_x, 4),
        est_front_x_m=round(est_min_x, 4),
        front_boundary_err_mm=round((est_min_x - gt_min_x) * 1000.0, 2),
        gt_back_x_m=round(gt_max_x, 4),
        est_back_x_m=round(est_max_x, 4),
        back_boundary_err_mm=round((est_max_x - gt_max_x) * 1000.0, 2),
        gt_depth_x_mm=round(float(t_spec.size[0]) * 1000.0, 2),
        est_depth_x_mm=round(2.0 * est_hx * 1000.0, 2),
        depth_x_err_mm=round((2.0 * est_hx - float(t_spec.size[0])) * 1000.0, 2),
    )


def _execute_and_measure(runtime, planner, sc: ShelfScenarioSpec, grasp: GraspPose6D, plan, gt_pos_init: np.ndarray, gt_quat_init: np.ndarray, label: str) -> dict:
    """以默认接触速度执行抓取并记录完整抽出位移、相对滑移与净空。"""
    target_obj = runtime.scene.objects[sc.target_object]
    eval_spec = runtime.scene.specs[sc.target_object]
    l6_ids, _ = runtime.robot.find_bodies(['xarm_link6'], preserve_order=True)
    l6_bid = int(l6_ids[0])
    hold_pose = tuple(float(v) for v in sc.base_pose)
    hold_stats: dict = {}

    def _get_l6_and_obj():
        b_st = runtime.robot.data.body_state_w[0, l6_bid].detach().cpu().numpy()
        T_l6 = pose_matrix(b_st[:3], b_st[3:7])
        t_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
        p_o = t_st[:3].astype(np.float64)
        q_o = t_st[3:7].astype(np.float64)
        p_rel = T_l6[:3, :3].T @ (p_o - T_l6[:3, 3])
        return b_st[:3].astype(np.float64), p_o, q_o, p_rel

    # 预开口 -> transit -> pregrasp -> approach (默认 0.35 rad/s)
    pre_cmd = float(grasp.pregrasp_gripper_command())
    runtime.submit_gripper_target(pre_cmd)
    for _ in range(150):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        if abs(runtime.actual_gripper_opening() - pre_cmd) < 0.03:
            break

    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    _move_arm_tracked(runtime, q_home, speed=1.5, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    _move_arm_tracked(runtime, plan.q_transit, speed=1.5, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    _move_arm_tracked(runtime, plan.q_pregrasp, speed=1.5, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    ok_app, rsn_app, _ = _move_arm_tracked(runtime, plan.q_grasp, speed=0.35, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    if not ok_app:
        return dict(label=label, success=False, failure_stage='approach', reason=rsn_app)

    # 闭合 1.5 s
    runtime.submit_gripper_target(0.0)
    for _ in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)

    l6_close, obj_close, q_close, rel_close = _get_l6_and_obj()
    opening_close = round(float(runtime.actual_gripper_opening()), 4)

    # 微抬 (0.35 rad/s)
    _move_arm_tracked(runtime, plan.q_micro_lift, speed=0.35, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    l6_ml, obj_ml, _, rel_ml = _get_l6_and_obj()
    slip_ml_3d = round(float(np.linalg.norm(rel_ml - rel_close) * 1000.0), 2)

    # 水平抽出 (0.35 rad/s)
    n_wp = len(plan.q_extract_waypoints)
    for wp_i, q_wp in enumerate(plan.q_extract_waypoints):
        _move_arm_tracked(
            runtime, q_wp, speed=0.35, tol=0.03, timeout_s=8.0, render=False,
            settle_steps=18 if wp_i == n_wp - 1 else 4,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
    l6_ext, obj_ext, q_ext, rel_ext = _get_l6_and_obj()
    slip_ext_3d = round(float(np.linalg.norm(rel_ext - rel_close) * 1000.0), 2)
    ext_max_x = float(object_world_max_x(eval_spec, obj_ext, q_ext))
    ext_clr_mm = round((float(grasp.shelf_front_edge_x) - ext_max_x) * 1000.0, 2)

    # 规划抽出位移 vs 实际 EEF/物体抽出位移
    planned_dx_mm = round((float(grasp.grasp_center_w[0]) - float(grasp.extract_clear_x_m)) * 1000.0, 2)
    actual_eef_dx_mm = round((float(l6_close[0]) - float(l6_ext[0])) * 1000.0, 2)
    actual_obj_dx_mm = round((float(obj_close[0]) - float(obj_ext[0])) * 1000.0, 2)
    extract_slip_x_mm = round(actual_eef_dx_mm - actual_obj_dx_mm, 2)

    # 外抬 (0.35 rad/s)
    if plan.q_lift is not None:
        _move_arm_tracked(runtime, plan.q_lift, speed=0.35, tol=0.03, timeout_s=8.0, render=False, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    l6_lift, obj_lift, _, rel_lift = _get_l6_and_obj()
    lift_dz_cm = round((float(obj_lift[2]) - float(gt_pos_init[2])) * 100.0, 2)

    # 2 s 悬停
    hold_steps = int(round(HOLD_SUCCESS_DURATION_S / runtime.dt))
    min_dz = float(obj_lift[2] - gt_pos_init[2])
    max_hold_slip = 0.0
    for _ in range(hold_steps):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        _, po, _, pr = _get_l6_and_obj()
        min_dz = min(min_dz, float(po[2] - gt_pos_init[2]))
        max_hold_slip = max(max_hold_slip, float(np.linalg.norm(pr - rel_close) * 1000.0))

    l6_end, obj_end, q_end, rel_end = _get_l6_and_obj()
    hold_max_x = float(object_world_max_x(eval_spec, obj_end, q_end))
    hold_clr_mm = round((float(grasp.shelf_front_edge_x) - hold_max_x) * 1000.0, 2)
    hold_min_dz_cm = round(min_dz * 100.0, 2)

    if ext_clr_mm <= 0.0:
        success, fail_stage, reason = False, 'L6_lift_achieved', f'not_fully_extracted(max_x={ext_max_x:.4f}m,clr={ext_clr_mm:+.1f}mm)'
    elif lift_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
        success, fail_stage, reason = False, 'L6_lift_achieved', f'insufficient_lift(dz={lift_dz_cm:.1f}cm)'
    elif hold_min_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
        success, fail_stage, reason = False, 'L7_hold_stable_2s', f'slipped_during_hold(min_dz={hold_min_dz_cm:.1f}cm)'
    elif hold_clr_mm <= 0.0:
        success, fail_stage, reason = False, 'L7_hold_stable_2s', f'reentered_shelf(clr={hold_clr_mm:+.1f}mm)'
    else:
        success, fail_stage, reason = True, 'PASS', 'full_physics_shelf_extract_2s_hold_success'

    return dict(
        label=label,
        success=success,
        failure_stage=fail_stage,
        reason=reason,
        grasp_center_w=[round(float(v), 4) for v in grasp.grasp_center_w],
        grasp_vs_gt_center_offset_mm=[round((float(grasp.grasp_center_w[i]) - float(gt_pos_init[i])) * 1000.0, 2) for i in range(3)],
        extract_clear_x_m=round(float(grasp.extract_clear_x_m), 4),
        opening_after_close=opening_close,
        post_close_rel_pos_l6_mm=[round(float(v) * 1000.0, 2) for v in rel_close],
        planned_extract_dx_mm=planned_dx_mm,
        actual_eef_extract_dx_mm=actual_eef_dx_mm,
        actual_obj_extract_dx_mm=actual_obj_dx_mm,
        extract_slip_x_mm=extract_slip_x_mm,
        micro_lift_slip_3d_mm=slip_ml_3d,
        extract_end_slip_3d_mm=slip_ext_3d,
        hold_max_slip_3d_mm=round(max_hold_slip, 2),
        ext_end_max_x_m=round(ext_max_x, 4),
        ext_end_clearance_mm=ext_clr_mm,
        lift_dz_cm=lift_dz_cm,
        hold_min_dz_cm=hold_min_dz_cm,
        hold_end_clearance_mm=hold_clr_mm,
    )


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Task 6: 008_pudding_box shelf extraction failure diagnosis.')
    parser.add_argument('--out-json', type=str, required=True)
    parser.add_argument('--render-gpu', type=int, default=1)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    rm4d = ComfortRM4D.load(str(cands[0]))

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
            scene='exp04_rack35_ycb',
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
        sc = ShelfScenarioSpec(
            scenario_id='T6_DIAG_008_pudding_box',
            category='B_box',
            scene_name='exp04_rack35_ycb',
            target_object='ycb_008_pudding_box',
            target_class='box',
            active_objects={'ycb_008_pudding_box': (1.05, 0.00, 0.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='008_pudding_box shelf extraction A/B/C/D diagnosis',
        )
        t_spec = runtime.scene.specs[sc.target_object]
        planner = GraspPlanner6D(table_height_m=runtime.scene.cfg.shelf_floor_height)
        static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        seg = OracleSegmenter(min_target_pixels=80)
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

        def _observe_and_plan(view_names: tuple[str, ...]):
            reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)
            gt_pos, gt_quat = runtime.scene.object_pose(sc.target_object)
            pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
            fus = MultiViewSceneFusion(
                pose_provider=pp,
                static_fixture_shapes=static_shapes,
                rm4d=rm4d,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
            )
            for vn in view_names:
                q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
                oval, _, _ = fus.build_online_validator()
                vps = resolve_safe_viewpoints(fus, q_cur=q_cur, planner=planner, online_validator=oval, view_names=(vn,))
                assert vps, f'Viewpoint {vn} failed IK'
                ok_v, frame, _, _ = execute_viewpoint_capture(runtime, vps[0], speed=1.5, render=False, base_hold_pose_w=sc.base_pose)
                assert ok_v and frame is not None
                rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                sres = seg.predict(
                    rgb=rgb, target_class=sc.target_class,
                    depth_m=np.asarray(frame.depth_m, dtype=np.float32),
                    context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
                )
                fus.update(frame, sres)
            pipe = generate_and_plan_multiview_candidates(
                fus, q_plan_start=q_home, rm4d=rm4d, planner=planner,
                target_class=sc.target_class, retract_mode='shelf_extract', k_plan_budget=16,
            )
            return gt_pos, gt_quat, fus, pipe

        results = {}

        # Condition A: 原始单视角（SV_front_mid）
        gt_pos_a, gt_quat_a, fus_a, pipe_a = _observe_and_plan(('SV_front_mid',))
        err_a = _signed_geom_errors(pipe_a.estimate, t_spec, gt_pos_a, gt_quat_a)
        cand_a = pipe_a.selected
        assert cand_a is not None
        exec_a = _execute_and_measure(runtime, planner, sc, cand_a.grasp, cand_a.plan, gt_pos_a, gt_quat_a, 'A_single_view_default')
        results['A_single_view_default'] = dict(views=['SV_front_mid'], geom_errors=err_a, exec=exec_a)
        print(f"[T6-A] {exec_a['failure_stage']}: {exec_a['reason']} | signed_cE={err_a['signed_center_err_xyz_mm']}mm backErr={err_a['back_boundary_err_mm']}mm extClr={exec_a['ext_end_clearance_mm']}mm slipX={exec_a['extract_slip_x_mm']}mm", flush=True)

        # Condition B: 增加一个合法侧视角（SV_front_mid + SV_left_oblique）
        gt_pos_b, gt_quat_b, fus_b, pipe_b = _observe_and_plan(('SV_front_mid', 'SV_left_oblique'))
        err_b = _signed_geom_errors(pipe_b.estimate, t_spec, gt_pos_b, gt_quat_b)
        cand_b = pipe_b.selected
        if cand_b is not None:
            exec_b = _execute_and_measure(runtime, planner, sc, cand_b.grasp, cand_b.plan, gt_pos_b, gt_quat_b, 'B_two_view_front_plus_left')
        else:
            exec_b = dict(label='B_two_view_front_plus_left', success=False, failure_stage='no_feasible_grasp', reason='no_online_candidate')
        results['B_two_view_front_plus_left'] = dict(views=['SV_front_mid', 'SV_left_oblique'], geom_errors=err_b, exec=exec_b)
        print(f"[T6-B] {exec_b['failure_stage']}: {exec_b['reason']} | signed_cE={err_b['signed_center_err_xyz_mm']}mm backErr={err_b['back_boundary_err_mm']}mm extClr={exec_b.get('ext_end_clearance_mm')}mm slipX={exec_b.get('extract_slip_x_mm')}mm", flush=True)

        # Condition C: 同一单视观测与抓姿，仅在线增加保守抽出余量（+25 mm 与 +45 mm）
        for extra_mm in (25, 45):
            gt_pos_c, gt_quat_c, fus_c, pipe_c = _observe_and_plan(('SV_front_mid',))
            err_c = _signed_geom_errors(pipe_c.estimate, t_spec, gt_pos_c, gt_quat_c)
            cand_c = pipe_c.selected
            assert cand_c is not None
            g_mod = replace(cand_c.grasp, extract_clear_x_m=float(cand_c.grasp.extract_clear_x_m) - extra_mm / 1000.0)
            oval_c, _, _ = fus_c.build_online_validator()
            est_spec = pipe_c.estimate.to_estimated_spec('estimated_target')
            plan_c = planner.plan(
                q_home, g_mod, sc.base_pose,
                validator=oval_c, scene_body_poses={}, target_prim_prefix='',
                target_object_spec=est_spec, target_world_pose=pipe_c.estimate.world_pose_matrix(),
                early_exit=True,
            )
            key = f'C_single_view_extra_margin_{extra_mm}mm'
            if plan_c.valid:
                exec_c = _execute_and_measure(runtime, planner, sc, g_mod, plan_c, gt_pos_c, gt_quat_c, key)
            else:
                exec_c = dict(label=key, success=False, failure_stage='replan_failed', reason=plan_c.reason, extract_clear_x_m=round(g_mod.extract_clear_x_m, 4))
            results[key] = dict(views=['SV_front_mid'], extra_margin_mm=extra_mm, geom_errors=err_c, plan_valid=bool(plan_c.valid), exec=exec_c)
            print(f"[T6-C+{extra_mm}mm] plan={plan_c.valid} | {exec_c['failure_stage']}: {exec_c['reason']} | extClr={exec_c.get('ext_end_clearance_mm')}mm slipX={exec_c.get('extract_slip_x_mm')}mm", flush=True)

        # Condition D: 离线真值参考抽出距离（严禁用于在线，仅对照诊断：使真实盒尾离开货架前沿 +45 mm）
        gt_pos_d, gt_quat_d, fus_d, pipe_d = _observe_and_plan(('SV_front_mid',))
        err_d = _signed_geom_errors(pipe_d.estimate, t_spec, gt_pos_d, gt_quat_d)
        cand_d = pipe_d.selected
        assert cand_d is not None
        # 真实盒尾在 grasp_center 后方的真实伸出量 = (gt_max_x - grasp_center_x)
        gt_max_x_init = float(gt_pos_d[0]) + 0.5 * float(t_spec.size[0])
        rear_tail_behind_grasp = gt_max_x_init - float(cand_d.grasp.grasp_center_w[0])
        ref_extract_clear_x = float(runtime.scene.cfg.shelf_front_edge_x - rear_tail_behind_grasp - 0.045)
        g_ref = replace(cand_d.grasp, extract_clear_x_m=ref_extract_clear_x)
        oval_d, _, _ = fus_d.build_online_validator()
        plan_d = planner.plan(
            q_home, g_ref, sc.base_pose,
            validator=oval_d, scene_body_poses={}, target_prim_prefix='',
            target_object_spec=pipe_d.estimate.to_estimated_spec('estimated_target'),
            target_world_pose=pipe_d.estimate.world_pose_matrix(),
            early_exit=True,
        )
        if plan_d.valid:
            exec_d = _execute_and_measure(runtime, planner, sc, g_ref, plan_d, gt_pos_d, gt_quat_d, 'D_offline_gt_ref_extract_dist')
        else:
            exec_d = dict(label='D_offline_gt_ref_extract_dist', success=False, failure_stage='replan_failed', reason=plan_d.reason, extract_clear_x_m=round(ref_extract_clear_x, 4))
        results['D_offline_gt_ref_extract_dist'] = dict(
            offline_gt_reference_only=True,
            rear_tail_behind_grasp_mm=round(rear_tail_behind_grasp * 1000.0, 2),
            ref_extract_clear_x_m=round(ref_extract_clear_x, 4),
            geom_errors=err_d,
            plan_valid=bool(plan_d.valid),
            exec=exec_d,
        )
        print(f"[T6-D] plan={plan_d.valid} tail_behind_grasp={rear_tail_behind_grasp*1000:.1f}mm ref_x={ref_extract_clear_x:.4f} | {exec_d['failure_stage']}: {exec_d['reason']} | extClr={exec_d.get('ext_end_clearance_mm')}mm slipX={exec_d.get('extract_slip_x_mm')}mm", flush=True)

        out_path.write_text(
            json.dumps(dict(timestamp=datetime.now().isoformat(timespec='seconds'), device=args.device, results=results), indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        print(f'[T6] Saved -> {out_path}', flush=True)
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
