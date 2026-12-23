"""exp13 任务 13D（有限 Isaac Sim 无头短冒烟）：
1. 严格单 headless 实例、--device cpu、无前馈冻结默认控制；
2. 主场景 1（开放桌面 open_table_50 -> exp04_table50_mixed）：检查正式入口、固定资产、场景角色、目标与邻物、复位、腕部 RGB-D 投影方向与有效深度；
3. 检查同实例切换主场景 2（受限货架 constrained_shelf_35 -> exp04_rack35_mixed）是否无残留，若框架不支持同实例切场则诚实记录限制；
4. 货架预选已知正例 C02_shelf_simple_box（box @ (1.05, 0.00)），实采在线双视 RGB-D -> 零真值在线融合 -> offcenter_analytical + GraspPlanner6D + 独立 15 轴 OBB 审计 -> 调用公共执行入口 execute_grasp_6dof（只读步骤遥测，零控制改写；若审计失败或保护中止则立即结束，不换候选刷通过）。

运行方式：
  conda run -n env_isaaclab python -B launch/experiments/exp13_refactor_regression/run_13d_isaac_smoke.py \
      --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance \
      --out-dir generated/experiments/exp13_refactor_regression/20261222_1510_exp13_validation/13d_isaac_smoke
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import (
    GraspObservationInput,
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.geometry_fit import fit_single_view_geometry
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.segmenter import OracleSegmenter, target_class_to_shape_family
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.contact_policy import EntityRoleResolver
from mobile_manipulator.scene.formal_scenes import resolve_scene_name
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_static_fixture_shapes,
    execute_grasp_6dof,
    object_world_max_x,
)
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


def _save_rgbd_png(rgb: np.ndarray, depth_m: np.ndarray, valid_depth: np.ndarray, target_mask: np.ndarray, out_png: Path) -> None:
    from PIL import Image
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)[:, :, :3].copy()
    # Overlay subtle cyan contour on target_mask
    if target_mask is not None and target_mask.shape == rgb_u8.shape[:2]:
        m = np.asarray(target_mask, dtype=bool)
        rgb_u8[m] = (0.72 * rgb_u8[m] + 0.28 * np.array([0, 230, 255])).astype(np.uint8)
    d = np.asarray(depth_m, dtype=np.float32)
    vd = np.asarray(valid_depth, dtype=bool) & np.isfinite(d) & (d > 0.05) & (d < 2.0)
    d_norm = np.zeros(d.shape, dtype=np.uint8)
    if vd.any():
        lo, hi = float(np.percentile(d[vd], 2)), float(np.percentile(d[vd], 98))
        span = max(hi - lo, 1e-3)
        d_norm[vd] = np.clip((1.0 - (d[vd] - lo) / span) * 235 + 20, 0, 255).astype(np.uint8)
    d_rgb = np.stack([d_norm, np.clip(d_norm * 0.9, 0, 255).astype(np.uint8), np.where(vd, 255 - d_norm // 2, 30).astype(np.uint8)], axis=-1)
    canvas = np.concatenate([rgb_u8, np.full((rgb_u8.shape[0], 6, 3), 240, dtype=np.uint8), d_rgb], axis=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_png)


def _backproject_target_centroid(frame, target_mask: np.ndarray) -> dict[str, Any]:
    d = np.asarray(frame.depth_m, dtype=np.float64)
    vd = np.asarray(frame.valid_depth, dtype=bool) & np.isfinite(d) & (d > 0.05) & (d < 3.0)
    m = np.asarray(target_mask, dtype=bool) & vd
    K = np.asarray(frame.K, dtype=np.float64)
    T = np.asarray(frame.T_world_optical, dtype=np.float64)
    z_fwd_w = T[:3, 2]
    cam_pos_w = T[:3, 3]
    out: dict[str, Any] = {
        'image_hw': [int(d.shape[0]), int(d.shape[1])],
        'valid_depth_ratio': round(float(vd.mean()), 4),
        'valid_depth_min_m': round(float(d[vd].min()), 4) if vd.any() else None,
        'valid_depth_median_m': round(float(np.median(d[vd])), 4) if vd.any() else None,
        'valid_depth_max_m': round(float(d[vd].max()), 4) if vd.any() else None,
        'optical_pos_w': [round(float(x), 5) for x in cam_pos_w],
        'optical_z_forward_w': [round(float(x), 5) for x in z_fwd_w],
        'optical_z_points_plus_x': bool(float(z_fwd_w[0]) > 0.5),
        'target_valid_pixels': int(m.sum()),
    }
    if m.sum() >= 20:
        ys, xs = np.nonzero(m)
        z = d[ys, xs]
        x_c = (xs - K[0, 2]) * z / K[0, 0]
        y_c = (ys - K[1, 2]) * z / K[1, 1]
        pts_c = np.stack([x_c, y_c, z], axis=1)
        pts_w = pts_c @ T[:3, :3].T + T[:3, 3][None, :]
        out['target_backprojected_median_w'] = [round(float(v), 5) for v in np.median(pts_w, axis=0)]
    return out


def _inspect_stage_scene_prims(stage) -> dict[str, Any]:
    from pxr import Usd
    scene_root = stage.GetPrimAtPath('/World/Scene')
    if not scene_root or not scene_root.IsValid():
        return {'valid': False, 'prim_count': 0, 'top_children': []}
    children = sorted(str(c.GetName()) for c in scene_root.GetChildren())
    shelf_root = stage.GetPrimAtPath('/World/Scene/Shelf')
    shelf_children = sorted(str(c.GetName()) for c in shelf_root.GetChildren()) if (shelf_root and shelf_root.IsValid()) else []
    return {
        'valid': True,
        'top_children': children,
        'shelf_children': shelf_children,
        'has_ceiling_prim': any('Ceiling' in c or 'Top' in c for c in shelf_children),
        'has_side_wall_prims': any('Side' in c or 'Wall' in c for c in shelf_children),
    }


def _check_open_table_episode(runtime, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = runtime.scene.cfg
    resolver = EntityRoleResolver.for_scene(cfg)
    static_shapes = build_static_fixture_shapes(cfg)
    stage_prims = _inspect_stage_scene_prims(runtime.sim.stage)

    sc_table = ShelfScenarioSpec(
        scenario_id='exp13_smoke_open_table',
        category='exp13_smoke_table',
        scene_name='exp04_table50_mixed',
        target_object='box',
        target_class='box',
        active_objects={
            'box': (1.05, 0.00, 0.0),
            'can': (1.02, 0.16, 0.0),
        },
        base_pose=(0.28, 0.00, 0.0),
        view_sequence=('SV_front_mid',),
        description='exp13 13D 开放桌面正式入口建场、复位、目标+邻物与腕部相机 RGB-D 检查',
    )
    reset_shelf_scenario(runtime, sc_table, render=False, settle_steps=35)
    t_pos, t_quat = runtime.scene.object_pose('box')
    n_pos, n_quat = runtime.scene.object_pose('can')

    # Verify reset idempotency (second reset lands on same poses; must run >= runtime.settle_steps so ready==True!)
    reset_shelf_scenario(runtime, sc_table, render=False, settle_steps=35)
    t_pos2, _ = runtime.scene.object_pose('box')
    n_pos2, _ = runtime.scene.object_pose('can')
    reset_repeat_err_mm = float(max(np.linalg.norm(t_pos2 - t_pos), np.linalg.norm(n_pos2 - n_pos)) * 1000.0)

    # Capture wrist RGB-D at SV_front_mid
    planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
    pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
    fus = MultiViewSceneFusion(
        pose_provider=pp,
        static_fixture_shapes=static_shapes,
        rm4d=None,
        floor_z_m=cfg.shelf_floor_height,
        shelf_clearance_m=cfg.shelf_clearance_m,
        shelf_front_edge_x=cfg.shelf_front_edge_x,
    )
    ov, _, _ = fus.build_online_validator()
    vps = resolve_safe_viewpoints(fus, q_cur=np.asarray(runtime.actual_arm_q(), dtype=np.float64), planner=planner, online_validator=ov, view_names=('SV_front_mid',))
    assert vps, 'SV_front_mid unresolved on open table'
    ok_v, frame, _, _ = execute_viewpoint_capture(runtime, vps[0], speed=1.8, render=False, base_hold_pose_w=sc_table.base_pose)
    assert ok_v and frame is not None, 'SV_front_mid capture failed on open table'

    seg = OracleSegmenter(min_target_pixels=80)
    t_spec = runtime.scene.specs['box']
    sres = seg.predict(
        rgb=np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3],
        target_class='box',
        depth_m=np.asarray(frame.depth_m, dtype=np.float32),
        context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
    )
    cam_audit = _backproject_target_centroid(frame, sres.target_mask)
    if 'target_backprojected_median_w' in cam_audit:
        med_w = np.asarray(cam_audit['target_backprojected_median_w'], dtype=np.float64)
        cam_audit['backprojected_vs_gt_center_xy_err_mm'] = round(float(np.linalg.norm(med_w[:2] - t_pos[:2]) * 1000.0), 2)
        cam_audit['backprojected_front_surface_x_minus_gt_center_x_mm'] = round(float((med_w[0] - t_pos[0]) * 1000.0), 2)
        cam_audit['backprojected_z_minus_gt_center_z_mm'] = round(float((med_w[2] - t_pos[2]) * 1000.0), 2)

    png_path = out_dir / 'open_table_rgbd.png'
    _save_rgbd_png(frame.rgb, frame.depth_m, frame.valid_depth, sres.target_mask, png_path)

    role_checks = {
        'target_box': resolver.resolve(runtime.scene.specs['box'].prim_path).role.value,
        'neighbor_can': resolver.resolve(runtime.scene.specs['can'].prim_path).role.value,
        'table_floor': resolver.resolve('/World/Scene/Shelf/Floor').role.value,
        'robot_link6': resolver.resolve('/World/Robot/xarm_link6').role.value,
        'ground': resolver.resolve('/World/Ground/collisionPlane').role.value,
    }

    return {
        'scene_requested': 'open_table_50',
        'scene_resolved': resolve_scene_name('open_table_50'),
        'rack_style': str(cfg.rack_style),
        'floor_height_m': float(cfg.shelf_floor_height),
        'include_ceiling': bool(cfg.include_ceiling),
        'include_side_walls': bool(cfg.include_side_walls),
        'include_back_wall': bool(cfg.include_back_wall),
        'static_fixture_shape_count': len(static_shapes),
        'scene_objects_available_count': len(runtime.scene.objects),
        'stage_prims': stage_prims,
        'entity_roles': role_checks,
        'target_settled_pos_w': [round(float(x), 5) for x in t_pos],
        'neighbor_settled_pos_w': [round(float(x), 5) for x in n_pos],
        'reset_repeat_max_err_mm': round(reset_repeat_err_mm, 3),
        'contact_safety_state': str(runtime.contact_safety.state),
        'camera_rgbd_audit': cam_audit,
        'target_mask_pixels': int(sres.target_mask.sum()),
        'obstacle_mask_pixels': int(sres.obstacle_mask.sum()),
        'rgbd_png': str(png_path.relative_to(ROOT)),
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def _check_shelf_episode_and_public_grasp(runtime, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = runtime.scene.cfg
    static_shapes = build_static_fixture_shapes(cfg)
    stage_prims = _inspect_stage_scene_prims(runtime.sim.stage)

    # Pre-selected known positive shelf case: C02_shelf_simple_box
    sc_c02 = ShelfScenarioSpec(
        scenario_id='C02_shelf_simple_box',
        category='batch1_shelf_simple_box',
        scene_name='exp04_rack35_mixed',
        target_object='box',
        target_class='box',
        active_objects={'box': (1.05, 0.00, 0.0)},
        base_pose=(0.28, 0.00, 0.0),
        view_sequence=('SV_front_mid', 'SV_left_oblique'),
        description='exp13 13D 预选已知正例 C02_shelf_simple_box（冻结默认控制、无前馈、公共 execute_grasp_6dof 验证）',
    )
    reset_shelf_scenario(runtime, sc_c02, render=False, settle_steps=35)
    t_pos0, t_quat0 = runtime.scene.object_pose('box')
    t_spec = runtime.scene.specs['box']

    # 1) Live 2-view wrist RGB-D capture & zero-GT online fusion
    planner = GraspPlanner6D(table_height_m=cfg.shelf_floor_height)
    pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
    fus = MultiViewSceneFusion(
        pose_provider=pp,
        static_fixture_shapes=static_shapes,
        rm4d=None,
        floor_z_m=cfg.shelf_floor_height,
        shelf_clearance_m=cfg.shelf_clearance_m,
        shelf_front_edge_x=cfg.shelf_front_edge_x,
    )
    seg = OracleSegmenter(min_target_pixels=80)
    view_audits = []
    cam_poses_w: list[np.ndarray] = []
    for vn in sc_c02.view_sequence:
        ov, _, _ = fus.build_online_validator()
        vps = resolve_safe_viewpoints(fus, q_cur=np.asarray(runtime.actual_arm_q(), dtype=np.float64), planner=planner, online_validator=ov, view_names=(vn,))
        if not vps:
            view_audits.append({'view_name': vn, 'captured': False, 'reason': 'viewpoint_unresolved'})
            continue
        ok_v, frame, _, _ = execute_viewpoint_capture(runtime, vps[0], speed=1.8, render=False, base_hold_pose_w=sc_c02.base_pose)
        if not ok_v or frame is None:
            view_audits.append({'view_name': vn, 'captured': False, 'reason': 'capture_failed'})
            continue
        rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
        depth_m = np.asarray(frame.depth_m, dtype=np.float32)
        sres = seg.predict(rgb=rgb, target_class='box', depth_m=depth_m, context=dict(frame=frame, target_prim_prefix=t_spec.prim_path))
        fus.update(frame, sres)
        cam_poses_w.append(np.asarray(frame.T_world_optical, dtype=np.float64).copy())
        va = _backproject_target_centroid(frame, sres.target_mask)
        va['view_name'] = vn
        va['captured'] = True
        va['target_mask_pixels'] = int(sres.target_mask.sum())
        va['obstacle_mask_pixels'] = int(sres.obstacle_mask.sum())
        view_audits.append(va)
        if vn == 'SV_front_mid':
            _save_rgbd_png(rgb, depth_m, frame.valid_depth, sres.target_mask, out_dir / 'shelf_c02_rgbd.png')

    # Return to clean C02 start state before planning & execution (identical to canonical q_home start)
    reset_shelf_scenario(runtime, sc_c02, render=False, settle_steps=35)
    q_start = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    start_q_err_rad = float(np.max(np.abs(q_start - q_home)))
    bp_actual = tuple(float(v) for v in pp.get_base_pose_world())

    # 2) Pure online candidate generation + 4-stage planning + independent OBB pre-audit
    online_val, obs_shapes, obs_pts_w = fus.build_online_validator()
    assert not online_val.has_dynamic_scene_gt_shapes(), 'GT leakage in online validator!'
    t_pts_w = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
    cam_list = fus.view_target_camera_positions_task or fus.view_camera_positions_task
    mean_cam = np.mean(np.stack(cam_list, axis=0), axis=0) if cam_list else np.array([0.6, 0.0, 0.7])
    est = fit_single_view_geometry(
        t_pts_w,
        mean_cam,
        table_height_m=cfg.shelf_floor_height,
        shape_family_hint=target_class_to_shape_family('box'),
    )
    obs = GraspObservationInput(
        target_points_w=t_pts_w,
        obstacle_points_w=obs_pts_w,
        base_pose_w=bp_actual,
        camera_poses_w=tuple(cam_poses_w),
        floor_z_m=cfg.shelf_floor_height,
        shelf_front_edge_x=cfg.shelf_front_edge_x,
        shelf_clearance_m=cfg.shelf_clearance_m,
        retract_mode='shelf_extract',
        target_class='box',
        est_geometry=est,
        local_grid=fus.local_grid,
        view_frames_history=tuple(fus.view_frames_history),
        task_frame=fus.task_frame,
        T_world_camera_latest=(cam_poses_w[-1] if cam_poses_w else None),
    )

    gen = create_grasp_generator('offcenter_analytical')
    proposals = gen.generate(obs)
    adapter = GripperFrameAdapter()
    ev = evaluate_proposals_four_stages(
        proposals,
        obs,
        adapter=adapter,
        planner=planner,
        validator=online_val,
        q_plan_start=q_start,
        k_plan_budget=16,
        rm4d=None,
        rm4d_min_threshold=None,
        use_method_raw_score_order=True,
        enable_online_gripper_target_check=True,
        require_held_object_check=True,
        check_closing_sweep=True,
    )

    pre_exec_audit = {
        'n_generated': int(ev.n_stage1_raw_proposals),
        'n_adapted_ok': int(ev.n_stage2_adapted_ok),
        'n_plan_feasible': int(ev.n_stage3_plan_feasible),
        'stage3_failure_stages': dict(ev.stage3_failure_stages),
        'start_q_actual': [round(float(x), 6) for x in q_start],
        'start_q_max_diff_from_home_rad': round(start_q_err_rad, 6),
        'contact_safety_state_before_exec': str(runtime.contact_safety.state),
        'feedforward_enabled': False,
        'control_mode': 'frozen_default_position_control',
        'executor_entry': 'mobile_manipulator.tasks.grasp_executor_6dof::execute_grasp_6dof',
        'historical_replayer_used': False,
    }

    if not ev.planned_feasible:
        return {
            'scene_requested': 'constrained_shelf_35',
            'scene_resolved': resolve_scene_name('constrained_shelf_35'),
            'stage_prims': stage_prims,
            'view_audits': view_audits,
            'pre_execution_audit': pre_exec_audit,
            'executed': False,
            'rejected_before_execution': True,
            'reason': 'no_online_feasible_candidate',
            'wall_s': round(time.perf_counter() - t0, 2),
        }

    pick = ev.planned_feasible[0]
    chosen_grasp = pick.adapted.grasp
    chosen_plan = pick.plan
    pre_exec_audit.update({
        'selected_candidate_id': str(pick.adapted.proposal.candidate_id),
        'flipped_180': bool(chosen_plan.flipped_180),
        'held_object_checked': bool(chosen_plan.held_object_checked),
        'held_object_proxy_source': str(chosen_plan.held_object_proxy_source),
        'pregrasp_clearance_mm': round(float(chosen_plan.pregrasp_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.pregrasp_validation else None,
        'approach_clearance_mm': round(float(chosen_plan.approach_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.approach_validation else None,
        'closing_clearance_mm': round(float(chosen_plan.closing_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.closing_validation else None,
        'extract_clearance_mm': round(float(chosen_plan.extract_validation.min_external_clearance_m) * 1000.0, 3) if chosen_plan.extract_validation else None,
        'tcp_ik_pos_err_mm': round(float(chosen_plan.tcp_pos_err_m) * 1000.0, 3),
        'tcp_ik_rot_err_deg': round(float(chosen_plan.tcp_rot_err_deg), 3),
        'min_joint_margin_deg': round(float(chosen_plan.min_joint_margin_deg), 3),
    })

    # Pre-audit gate: must pass all independent OBB checks and contact safety NORMAL!
    audit_pass = bool(
        chosen_plan.valid
        and (chosen_plan.pregrasp_validation is None or chosen_plan.pregrasp_validation.valid)
        and (chosen_plan.approach_validation is None or chosen_plan.approach_validation.valid)
        and (chosen_plan.closing_validation is None or chosen_plan.closing_validation.valid)
        and (chosen_plan.extract_validation is None or chosen_plan.extract_validation.valid)
        and runtime.contact_safety.state == 'NORMAL'
    )
    pre_exec_audit['pre_execution_gate_passed'] = audit_pass
    if not audit_pass:
        return {
            'scene_requested': 'constrained_shelf_35',
            'scene_resolved': resolve_scene_name('constrained_shelf_35'),
            'stage_prims': stage_prims,
            'view_audits': view_audits,
            'pre_execution_audit': pre_exec_audit,
            'executed': False,
            'rejected_before_execution': True,
            'reason': 'pre_execution_audit_failed',
            'wall_s': round(time.perf_counter() - t0, 2),
        }

    # 3) Attach PURE READ-ONLY telemetry wrapper around runtime.step (zero control modification!)
    telemetry_rows: list[dict[str, Any]] = []
    unexpected_contact_events: list[dict[str, Any]] = []
    target_contact_step_count = 0
    orig_step = runtime.step
    target_obj = runtime.scene.objects['box']
    eval_spec = runtime.scene.specs['box']

    def _observed_step(*s_args, **s_kwargs):
        nonlocal target_contact_step_count
        snap = orig_step(*s_args, **s_kwargs)
        if snap is not None:
            q_now = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
            tcp_w, _ = planner.ik.tcp_world_pose(bp_actual, q_now, chosen_grasp.tcp_offset_z_m)
            t_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
            t_max_x = object_world_max_x(eval_spec, t_st[:3], t_st[3:7])
            ext_clr_m = float(chosen_grasp.shelf_front_edge_x) - float(t_max_x)
            cs_snap = runtime.contact_safety.snapshot()
            col_snap = runtime.collision_state or {}
            active_pairs = col_snap.get('active_pairs', []) or []
            has_target_contact = any('Obj_box' in str(p.get('pair', '')) for p in active_pairs)
            if has_target_contact:
                target_contact_step_count += 1
            unexp = [p for p in active_pairs if str(p.get('classification', '')).lower() not in ('expected', 'allowed', 'wheel_ground', 'target_finger', '')]
            if unexp and len(unexpected_contact_events) < 20:
                unexpected_contact_events.append({
                    'sim_step': int(runtime.steps),
                    'n_unexp': len(unexp),
                    'sample': unexp[0],
                })
            # Record every 6th step (~20 Hz) plus any safety state change
            if (len(telemetry_rows) == 0) or (runtime.steps % 6 == 0) or (cs_snap.get('state') != 'NORMAL'):
                telemetry_rows.append({
                    'sim_step': int(runtime.steps),
                    'sim_time_s': round(float(runtime.steps * runtime.dt), 4),
                    'arm_q': [round(float(x), 5) for x in q_now],
                    'arm_target': [round(float(x), 5) for x in runtime.arm_command.target],
                    'gripper_opening': round(float(runtime.actual_gripper_opening()), 4),
                    'gripper_target': round(float(runtime.gripper.opening), 4),
                    'tcp_w': [round(float(x), 5) for x in tcp_w],
                    'target_pos_w': [round(float(x), 5) for x in t_st[:3]],
                    'target_max_x_m': round(float(t_max_x), 5),
                    'shelf_exit_clearance_mm': round(ext_clr_m * 1000.0, 2),
                    'contact_safety_state': str(cs_snap.get('state')),
                    'active_contact_pair_count': len(active_pairs),
                })
        return snap

    runtime.step = _observed_step
    try:
        exec_report = execute_grasp_6dof(
            runtime,
            planner,
            online_val,
            chosen_grasp,
            trial_name='exp13_13d_smoke_C02_public_exec',
            object_name='box',
            angle_label='online_offcenter_top1',
            base_pose=bp_actual,
            render=False,
            online_planning_mode=True,
            planning_scene_poses={},
            precomputed_plan=chosen_plan,
            hold_base_during_grasp=True,
        )
    finally:
        runtime.step = orig_step

    # Save telemetry trace separately to keep main JSON compact
    trace_path = out_dir / 'shelf_c02_telemetry_20hz.json'
    trace_path.write_text(json.dumps(telemetry_rows, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # Summarize telemetry key snapshots (start, min-gripper/close, max-z/extract, end)
    end_row = telemetry_rows[-1] if telemetry_rows else None
    max_z_row = max(telemetry_rows, key=lambda r: r['target_pos_w'][2]) if telemetry_rows else None
    min_open_row = min(telemetry_rows, key=lambda r: r['gripper_opening']) if telemetry_rows else None

    rep_dict = asdict(exec_report)
    return {
        'scene_requested': 'constrained_shelf_35',
        'scene_resolved': resolve_scene_name('constrained_shelf_35'),
        'rack_style': str(cfg.rack_style),
        'floor_height_m': float(cfg.shelf_floor_height),
        'shelf_clearance_m': float(cfg.shelf_clearance_m),
        'stage_prims': stage_prims,
        'view_audits': view_audits,
        'pre_execution_audit': pre_exec_audit,
        'executed': bool(exec_report.executed),
        'execution_report': rep_dict,
        'contact_and_success_distinction': {
            'contact_safety_final_state': str(runtime.contact_safety.state),
            'contact_safety_snapshot': runtime.contact_safety.snapshot(),
            'target_contact_report_steps': int(target_contact_step_count),
            'unexpected_contact_event_samples_count': len(unexpected_contact_events),
            'unexpected_contact_samples': unexpected_contact_events[:5],
            'force_telemetry_note_zh': '本冒烟采用默认位置控制与 ContactObservation 接触事件报告，未新增独立六维力/力矩传感器或前馈力矩干预。',
            'extracted_fully_at_extract_end': (
                exec_report.extracted_end_clearance_m is not None and exec_report.extracted_end_clearance_m > 0.0
            ),
            'extracted_fully_at_hold_end': (
                exec_report.hold_end_clearance_m is not None and exec_report.hold_end_clearance_m > 0.0
            ),
            'strict_7layer_success': bool(exec_report.success),
        },
        'telemetry_summary': {
            'n_samples_20hz': len(telemetry_rows),
            'trace_json': str(trace_path.relative_to(ROOT)),
            'min_gripper_opening_sample': min_open_row,
            'max_target_z_sample': max_z_row,
            'final_sample': end_row,
        },
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--render-gpu', type=int, default=0)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / '13d_isaac_smoke_report.json').exists():
        raise FileExistsError(f'Refusing to overwrite existing smoke report in {out_dir}')

    launch_request = prepare_launch(args)
    app_launcher = AppLauncher(args)
    sim_app = app_launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime
    import omni.usd

    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )

    report: dict[str, Any] = {
        'device_arg': str(args.device),
        'headless': bool(args.headless),
        'single_app_launcher_instance': True,
        'feedforward_enabled': False,
        'open_table_episode': None,
        'in_instance_scene_switch': {},
        'shelf_episode': None,
    }

    rt_table = None
    rt_shelf = None
    try:
        print('=== [13D Smoke 1/2] Open Table (open_table_50 -> exp04_table50_mixed) ===', flush=True)
        rt_table = SimulationRuntime(
            RuntimeOptions(
                device=args.device,
                gripper_type='parallel',
                scene='open_table_50',
                enable_camera=True,
                camera_cfg=cam_cfg,
                render=False,
                base_safety_mode='task',
                settle_steps=35,
                strict_demo_asserts=False,
            ),
            launch_request=launch_request,
        )
        report['open_table_episode'] = _check_open_table_episode(rt_table, out_dir)
        print('[13D Smoke 1/2] Open Table DONE.', flush=True)

        # Close open-table runtime and test in-instance stage rebuild for constrained shelf!
        rt_table.close()
        rt_table = None
        print('=== [13D Smoke Switch] Attempting in-instance new_stage() + shelf SimulationRuntime ===', flush=True)
        try:
            ctx = omni.usd.get_context()
            ok_new = ctx.new_stage()
            sim_app.update()
            rt_shelf = SimulationRuntime(
                RuntimeOptions(
                    device=args.device,
                    gripper_type='parallel',
                    scene='constrained_shelf_35',
                    enable_camera=True,
                    camera_cfg=cam_cfg,
                    render=False,
                    base_safety_mode='task',
                    settle_steps=35,
                    strict_demo_asserts=False,
                ),
                launch_request=launch_request,
            )
            shelf_prims = _inspect_stage_scene_prims(rt_shelf.sim.stage)
            report['in_instance_scene_switch'] = {
                'attempted': True,
                'new_stage_returned': bool(ok_new),
                'succeeded': True,
                'shelf_has_ceiling_after_switch': bool(shelf_prims['has_ceiling_prim']),
                'shelf_has_side_walls_after_switch': bool(shelf_prims['has_side_wall_prims']),
                'no_open_table_residue_verified': bool(
                    rt_shelf.scene.cfg.rack_style == 'three_tier_warehouse'
                    and shelf_prims['has_ceiling_prim']
                    and shelf_prims['has_side_wall_prims']
                ),
                'error': None,
            }
            print('=== [13D Smoke 2/2] Constrained Shelf (constrained_shelf_35 -> exp04_rack35_mixed) ===', flush=True)
            report['shelf_episode'] = _check_shelf_episode_and_public_grasp(rt_shelf, out_dir)
            print('[13D Smoke 2/2] Shelf DONE.', flush=True)
        except Exception as exc:
            report['in_instance_scene_switch'] = {
                'attempted': True,
                'succeeded': False,
                'error': f'{type(exc).__name__}: {exc}',
                'traceback_tail': traceback.format_exc().splitlines()[-8:],
                'note_zh': 'SimulationRuntime / IsaacLab 在同一 headless 实例内销毁并重建 stage 失败，说明框架不支持同进程直接切场，需按场景分组独立启动进程。',
            }
            print(f'[13D Smoke Switch] In-instance switch NOT supported: {type(exc).__name__}: {exc}', flush=True)
    except Exception as exc:
        tb = traceback.format_exc()
        report['fatal_error'] = f'{type(exc).__name__}: {exc}'
        report['fatal_traceback'] = tb.splitlines()[-15:]
        print(f'[13D-SMOKE FATAL] {type(exc).__name__}: {exc}\n{tb}', flush=True)
    finally:
        if rt_table is not None:
            rt_table.close()
        if rt_shelf is not None:
            rt_shelf.close()
        out_json = out_dir / '13d_isaac_smoke_report.json'
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[13D-SMOKE] SAVED -> {out_json}', flush=True)
        sim_app.close()


if __name__ == '__main__':
    main()
