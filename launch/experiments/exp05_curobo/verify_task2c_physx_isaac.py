"""任务 2C：代表性已通过安全审计轨迹的真实 Isaac Sim PhysX 120 Hz 物理验证脚本。

运行规范（个人笔记本 RTX 2060 6 GB，严格单 Isaac Sim 实例、分进程串行读取离线轨迹包）：
  # 1) 开放桌面组（如 C01 VGN + Self/cuRobo）
  conda run -n env_isaaclab python launch/experiments/exp05_curobo/verify_task2c_physx_isaac.py \
      --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance \
      --scene-group table \
      --bundle-json generated/experiments/exp05_joint/task2c_physx_bundle.json \
      --out-json generated/experiments/exp05_joint/task2c_physx_table_results.json

  # 2) 受限货架组（如 C02 Self/cuRobo, C04 cuRobo 安全偏心解 off_0035, D01 绕障, 局部杯沿等）
  conda run -n env_isaaclab python launch/experiments/exp05_curobo/verify_task2c_physx_isaac.py \
      --headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance \
      --scene-group shelf \
      --bundle-json generated/experiments/exp05_joint/task2c_physx_bundle.json \
      --out-json generated/experiments/exp05_joint/task2c_physx_shelf_results.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    Batch1Condition,
    build_batch1_conditions,
)
from launch.experiments.exp04_batch1_diag.capture_and_verify_batch1_isaac import (
    PhaseContactAuditor,
    _exact_mesh_max_x,
    _move_arm_audited,
)
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPose6D,
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
    UsdCollisionValidator,
    _apply_optional_base_hold,
    build_observed_box_shape,
    build_static_fixture_shapes,
    object_world_max_x,
)
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario


def _downsample_segment(seg_list: list[list[float]], max_step_rad: float = 0.14) -> list[np.ndarray]:
    arr = [np.asarray(q, dtype=np.float64) for q in seg_list]
    if len(arr) <= 1:
        return arr
    out = [arr[0]]
    for q in arr[1:-1]:
        if float(np.max(np.abs(q - out[-1]))) >= max_step_rad:
            out.append(q)
    if float(np.max(np.abs(arr[-1] - out[-1]))) > 1e-4:
        out.append(arr[-1])
    elif len(out) == 1:
        out.append(arr[-1])
    return out


def _execute_segment_waypoints(
    runtime,
    waypoints: list[np.ndarray],
    *,
    auditor: PhaseContactAuditor,
    speed: float,
    end_settle_steps: int = 18,
    mid_settle_steps: int = 2,
    base_hold_pose_w: tuple[float, float, float],
    hold_stats: dict[str, float],
    q_trace: list[np.ndarray] | None = None,
) -> tuple[bool, str]:
    n = len(waypoints)
    for wi, q_wp in enumerate(waypoints):
        is_last = (wi == n - 1)
        ok, rsn = _move_arm_audited(
            runtime,
            q_wp,
            auditor=auditor,
            speed=speed,
            tol=0.028 if is_last else 0.045,
            timeout_s=10.0,
            settle_steps=end_settle_steps if is_last else mid_settle_steps,
            base_hold_pose_w=base_hold_pose_w,
            hold_stats=hold_stats,
        )
        if q_trace is not None:
            q_trace.append(np.asarray(runtime.actual_arm_q(), dtype=np.float64))
        if not ok:
            return False, f'wp{wi}/{n}:{rsn}'
    return True, 'ok'


def _grasp_from_dict(gd: dict[str, Any]) -> GraspPose6D:
    return GraspPose6D(
        grasp_center_w=tuple(float(x) for x in gd['grasp_center_w']),
        approach_dir_w=tuple(float(x) for x in gd['approach_dir_w']),
        closing_axis_w=tuple(float(x) for x in gd['closing_axis_w']),
        grasp_width_m=float(gd['grasp_width_m']),
        label=str(gd.get('label', 'task2c_grasp')),
        pregrasp_opening_m=float(gd['pregrasp_opening_m']),
        pregrasp_backoff_m=float(gd.get('pregrasp_backoff_m', 0.075)),
        lift_height_m=float(gd.get('lift_height_m', 0.13)),
        tcp_offset_z_m=float(gd.get('tcp_offset_z_m', 0.142)),
        retract_mode=str(gd.get('retract_mode', 'shelf_extract')),
        micro_lift_m=float(gd.get('micro_lift_m', 0.04)),
        shelf_front_edge_x=float(gd.get('shelf_front_edge_x', 0.90)),
        extract_clear_x_m=float(gd['extract_clear_x_m']),
        extract_step_m=float(gd.get('extract_step_m', 0.03)),
        post_extract_lift_m=float(gd.get('post_extract_lift_m', 0.12)),
    )


def _execute_bundle_trial(
    runtime,
    cond: Batch1Condition,
    trial: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    trial_id = str(trial['trial_id'])
    grasp = _grasp_from_dict(trial['grasp'])
    segs: dict[str, list[list[float]]] = trial['segments']
    q_init_override = trial.get('q_start_override')
    extra_obs_defs = trial.get('extra_obstacles') or []

    reset_shelf_scenario(runtime, cond.scenario, render=False, settle_steps=35)
    target_name = cond.scenario.target_object
    target_obj = runtime.scene.objects[target_name]
    eval_spec = runtime.scene.specs[target_name]
    gt_pos_init, gt_quat_init = runtime.scene.object_pose(target_name)
    R_init = pose_matrix(gt_pos_init, gt_quat_init)[:3, :3]

    neigh_init = {}
    for nm in cond.scenario.active_objects:
        if nm != target_name:
            np0, _ = runtime.scene.object_pose(nm)
            neigh_init[nm] = np0.copy()

    l6_ids, _ = runtime.robot.find_bodies(['xarm_link6'], preserve_order=True)
    l6_bid = int(l6_ids[0])
    hold_pose = tuple(float(v) for v in cond.scenario.base_pose)
    hold_stats: dict[str, float] = {}
    auditor = PhaseContactAuditor(runtime, eval_spec.prim_path)

    # 若起手构型为观察态（如 D01 的 SV_left），先无审计移至该起始构型，再重置审计计数开始正式执行
    if q_init_override is not None:
        q_ovr = np.asarray(q_init_override, dtype=np.float64)
        ok_init, rsn_init = _move_arm_audited(
            runtime, q_ovr, auditor=auditor, speed=1.4, settle_steps=20,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
        if not ok_init:
            return dict(
                trial_id=trial_id, executed=True, success=False,
                failure_stage='L0_move_to_start', reason=rsn_init,
                wall_s=round(time.perf_counter() - t0, 2),
            )
        # 重置接触审计以便严格统计正式抓取轨迹
        auditor = PhaseContactAuditor(runtime, eval_spec.prim_path)

    def _read_state():
        b_st = runtime.robot.data.body_state_w[0, l6_bid].detach().cpu().numpy()
        T_l6 = pose_matrix(b_st[:3], b_st[3:7])
        t_st = target_obj.data.root_state_w[0].detach().cpu().numpy()
        p_o = t_st[:3].astype(np.float64)
        q_o = t_st[3:7].astype(np.float64)
        T_o = pose_matrix(p_o, q_o)
        p_rel = T_l6[:3, :3].T @ (p_o - T_l6[:3, 3])
        return b_st[:3].astype(np.float64), p_o, q_o, T_o[:3, :3], p_rel

    def _max_neigh_drift_mm() -> float:
        md = 0.0
        for nm, p0 in neigh_init.items():
            p1, _ = runtime.scene.object_pose(nm)
            md = max(md, float(np.linalg.norm(p1 - p0) * 1000.0))
        return round(md, 2)

    # 1) preopen
    auditor.set_phase('preopen')
    pre_cmd = float(grasp.pregrasp_gripper_command())
    runtime.submit_gripper_target(pre_cmd)
    for _ in range(150):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        auditor.poll()
        if abs(runtime.actual_gripper_opening() - pre_cmd) < 0.03:
            break

    # 2) free-space transit / unfold -> pregrasp
    q_trace_free: list[np.ndarray] = [np.asarray(runtime.actual_arm_q(), dtype=np.float64)]
    for seg_key, phase_nm in (
        ('unfold_from_home', 'transit'),
        ('transit', 'transit'),
        ('free_to_pregrasp', 'pregrasp'),
        ('pregrasp', 'pregrasp'),
    ):
        if seg_key not in segs or not segs[seg_key]:
            continue
        auditor.set_phase(phase_nm)
        step_cap = 0.08 if (extra_obs_defs and phase_nm == 'pregrasp') else 0.14
        wps = _downsample_segment(segs[seg_key], max_step_rad=step_cap)
        ok_s, rsn_s = _execute_segment_waypoints(
            runtime, wps, auditor=auditor, speed=1.35,
            end_settle_steps=16 if phase_nm == 'pregrasp' else 6,
            mid_settle_steps=2,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
            q_trace=q_trace_free,
        )
        if not ok_s:
            return dict(
                trial_id=trial_id, executed=True, success=False,
                failure_stage=f'L3_{seg_key}', reason=rsn_s,
                obstacle_max_drift_mm=_max_neigh_drift_mm(),
                contact_audit=auditor.summary(),
                wall_s=round(time.perf_counter() - t0, 2),
            )

    # 若有虚拟绕障障碍（如 D01），用实际 PhysX 跟踪后的关节轨迹实测与虚拟障碍的精确 OBB 最小净空
    detour_physx_min_clr_mm = None
    if extra_obs_defs and len(q_trace_free) >= 2:
        obs_shapes = [
            build_observed_box_shape(
                str(eo['path']).split('Obstacle_')[-1],
                tuple(float(v) for v in eo['min']),
                tuple(float(v) for v in eo['max']),
            )
            for eo in extra_obs_defs
        ]
        det_val = UsdCollisionValidator.from_observed_scene([], obs_shapes)
        vr = det_val.check_waypoint_path(
            q_trace_free,
            hold_pose,
            {},
            stage='detour_physx_audit',
            max_step_rad=0.04,
            external_clearance_m=0.0,
            finger_gap_m=float(grasp.resolved_pregrasp_opening_m()),
            early_exit=False,
        )
        detour_physx_min_clr_mm = round(float(vr.min_external_clearance_m) * 1000.0, 2)

    # 3) approach (严格 0.35 rad/s 默认接触速度)
    _, obj_pre_app, _, _, _ = _read_state()
    auditor.set_phase('approach')
    app_key = 'approach_linear' if 'approach_linear' in segs else 'approach'
    app_wps = _downsample_segment(segs[app_key], max_step_rad=0.12)
    ok_app, rsn_app = _execute_segment_waypoints(
        runtime, app_wps, auditor=auditor, speed=0.35,
        end_settle_steps=18, mid_settle_steps=2,
        base_hold_pose_w=hold_pose, hold_stats=hold_stats,
    )
    _, obj_after_app, _, _, _ = _read_state()
    approach_target_drift_mm = round(float(np.linalg.norm(obj_after_app[:2] - obj_pre_app[:2]) * 1000.0), 2)
    if not ok_app:
        return dict(
            trial_id=trial_id, executed=True, success=False,
            failure_stage='L4_approach', reason=rsn_app,
            approach_target_drift_mm=approach_target_drift_mm,
            detour_physx_min_clr_mm=detour_physx_min_clr_mm,
            obstacle_max_drift_mm=_max_neigh_drift_mm(),
            contact_audit=auditor.summary(),
            wall_s=round(time.perf_counter() - t0, 2),
        )

    # 4) close 1.5 s
    auditor.set_phase('close')
    runtime.submit_gripper_target(0.0)
    for _ in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        auditor.poll()

    _, obj_close, _, R_close, rel_close = _read_state()
    opening_close = round(float(runtime.actual_gripper_opening()), 4)
    opening_gap_mm = round((PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M * opening_close) * 1000.0, 2)
    close_target_drift_mm = round(float(np.linalg.norm(obj_close[:2] - gt_pos_init[:2]) * 1000.0), 2)
    tilt_close_deg = round(math.degrees(math.acos(float(np.clip(np.dot(R_close[:, 2], R_init[:, 2]), -1.0, 1.0)))), 2)

    # 5) micro_lift -> shelf_extract -> post_lift (全程 0.35 rad/s)
    auditor.set_phase('micro_lift')
    ml_wps = _downsample_segment(segs['micro_lift'], max_step_rad=0.12)
    ok_ml, rsn_ml = _execute_segment_waypoints(
        runtime, ml_wps, auditor=auditor, speed=0.35,
        end_settle_steps=14, mid_settle_steps=2,
        base_hold_pose_w=hold_pose, hold_stats=hold_stats,
    )
    if not ok_ml:
        return dict(
            trial_id=trial_id, executed=True, success=False,
            failure_stage='L6_micro_lift', reason=rsn_ml,
            opening_after_close=opening_close, opening_gap_mm=opening_gap_mm,
            approach_target_drift_mm=approach_target_drift_mm,
            close_target_drift_mm=close_target_drift_mm,
            detour_physx_min_clr_mm=detour_physx_min_clr_mm,
            obstacle_max_drift_mm=_max_neigh_drift_mm(),
            contact_audit=auditor.summary(),
            wall_s=round(time.perf_counter() - t0, 2),
        )

    auditor.set_phase('extract')
    ext_key = 'shelf_extract' if 'shelf_extract' in segs else 'extract'
    ext_wps = _downsample_segment(segs[ext_key], max_step_rad=0.12)
    ok_ex, rsn_ex = _execute_segment_waypoints(
        runtime, ext_wps, auditor=auditor, speed=0.35,
        end_settle_steps=18, mid_settle_steps=2,
        base_hold_pose_w=hold_pose, hold_stats=hold_stats,
    )
    if not ok_ex:
        return dict(
            trial_id=trial_id, executed=True, success=False,
            failure_stage='L6_extract', reason=rsn_ex,
            opening_after_close=opening_close, opening_gap_mm=opening_gap_mm,
            approach_target_drift_mm=approach_target_drift_mm,
            close_target_drift_mm=close_target_drift_mm,
            detour_physx_min_clr_mm=detour_physx_min_clr_mm,
            obstacle_max_drift_mm=_max_neigh_drift_mm(),
            contact_audit=auditor.summary(),
            wall_s=round(time.perf_counter() - t0, 2),
        )

    _, obj_ext, q_ext, _, rel_ext = _read_state()
    ext_clr_spec_mm = round((float(grasp.shelf_front_edge_x) - float(object_world_max_x(eval_spec, obj_ext, q_ext))) * 1000.0, 2)
    ext_clr_mesh_mm = round((float(grasp.shelf_front_edge_x) - _exact_mesh_max_x(eval_spec, obj_ext, q_ext)) * 1000.0, 2)
    slip_ext_3d_mm = round(float(np.linalg.norm(rel_ext - rel_close) * 1000.0), 2)

    auditor.set_phase('post_lift')
    pl_key = 'post_lift' if 'post_lift' in segs else 'lift'
    if pl_key in segs and segs[pl_key]:
        pl_wps = _downsample_segment(segs[pl_key], max_step_rad=0.14)
        ok_pl, rsn_pl = _execute_segment_waypoints(
            runtime, pl_wps, auditor=auditor, speed=0.35,
            end_settle_steps=18, mid_settle_steps=2,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
        if not ok_pl:
            return dict(
                trial_id=trial_id, executed=True, success=False,
                failure_stage='L6_post_lift', reason=rsn_pl,
                opening_after_close=opening_close, opening_gap_mm=opening_gap_mm,
                ext_end_clearance_mesh_mm=ext_clr_mesh_mm,
                detour_physx_min_clr_mm=detour_physx_min_clr_mm,
                obstacle_max_drift_mm=_max_neigh_drift_mm(),
                contact_audit=auditor.summary(),
                wall_s=round(time.perf_counter() - t0, 2),
            )

    _, obj_lift, _, _, _ = _read_state()
    lift_dz_cm = round((float(obj_lift[2]) - float(gt_pos_init[2])) * 100.0, 2)

    # 6) 2.0 s hold
    auditor.set_phase('hold')
    hold_steps = int(round(HOLD_SUCCESS_DURATION_S / runtime.dt))
    min_dz = float(obj_lift[2] - gt_pos_init[2])
    max_hold_tilt = tilt_close_deg
    max_hold_slip = slip_ext_3d_mm
    for _ in range(hold_steps):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        auditor.poll()
        _, po, _, Ro, pr = _read_state()
        min_dz = min(min_dz, float(po[2] - gt_pos_init[2]))
        max_hold_slip = max(max_hold_slip, float(np.linalg.norm(pr - rel_close) * 1000.0))
        td = math.degrees(math.acos(float(np.clip(np.dot(Ro[:, 2], R_init[:, 2]), -1.0, 1.0))))
        max_hold_tilt = max(max_hold_tilt, td)
    runtime.stop_base()

    _, obj_end, q_end, _, _ = _read_state()
    hold_clr_spec_mm = round((float(grasp.shelf_front_edge_x) - float(object_world_max_x(eval_spec, obj_end, q_end))) * 1000.0, 2)
    hold_clr_mesh_mm = round((float(grasp.shelf_front_edge_x) - _exact_mesh_max_x(eval_spec, obj_end, q_end)) * 1000.0, 2)
    hold_min_dz_cm = round(min_dz * 100.0, 2)
    obs_drift_mm = _max_neigh_drift_mm()
    ca = auditor.summary()

    if close_target_drift_mm > 80.0:
        succ, stage, rsn = False, 'L5_contact', f'target_knocked({close_target_drift_mm:.1f}mm)'
    elif lift_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
        succ, stage, rsn = False, 'L6_lift', f'insufficient_lift({lift_dz_cm:.1f}cm)'
    elif ext_clr_mesh_mm <= 0.0:
        succ, stage, rsn = False, 'L6_extract', f'not_extracted_at_end(mesh_clr={ext_clr_mesh_mm:+.1f}mm)'
    elif hold_min_dz_cm < LIFT_SUCCESS_MIN_DZ_M * 100.0:
        succ, stage, rsn = False, 'L7_hold', f'slipped_during_hold(min_dz={hold_min_dz_cm:.1f}cm)'
    elif hold_clr_mesh_mm <= 0.0:
        succ, stage, rsn = False, 'L7_hold', f'reentered_virtual_edge(mesh_clr={hold_clr_mesh_mm:+.1f}mm)'
    elif obs_drift_mm > 30.0:
        succ, stage, rsn = False, 'L7_collision', f'neighbor_disturbed({obs_drift_mm:.1f}mm)'
    else:
        succ, stage, rsn = True, 'PASS', 'full_physics_extract_and_2s_hold_success'

    return dict(
        trial_id=trial_id,
        case_id=cond.case_id,
        grasp_source=trial.get('grasp_source'),
        planner_name=trial.get('planner_name'),
        candidate_id=trial.get('candidate_id'),
        executed=True,
        success=succ,
        failure_stage=stage,
        reason=rsn,
        opening_after_close=opening_close,
        opening_gap_mm=opening_gap_mm,
        approach_target_drift_mm=approach_target_drift_mm,
        close_target_drift_mm=close_target_drift_mm,
        ext_end_clearance_spec_mm=ext_clr_spec_mm,
        ext_end_clearance_mesh_mm=ext_clr_mesh_mm,
        hold_end_clearance_spec_mm=hold_clr_spec_mm,
        hold_end_clearance_mesh_mm=hold_clr_mesh_mm,
        lift_dz_cm=lift_dz_cm,
        hold_min_dz_cm=hold_min_dz_cm,
        hold_max_slip_3d_mm=round(max_hold_slip, 2),
        max_hold_tilt_deg=round(max_hold_tilt, 2),
        obstacle_max_drift_mm=obs_drift_mm,
        detour_physx_min_clr_mm=detour_physx_min_clr_mm,
        base_hold_peak_trans_mm=round(float(hold_stats.get('peak_trans_mm', 0.0)), 2),
        contact_audit=ca,
        wall_s=round(time.perf_counter() - t0, 2),
    )


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Task 2C targeted PhysX verification of safety-audited trajectories.')
    parser.add_argument('--scene-group', choices=('table', 'shelf'), required=True)
    parser.add_argument('--bundle-json', type=Path, required=True)
    parser.add_argument('--out-json', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Skip trial_ids already saved in out-json')
    parser.add_argument('--render-gpu', type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    bundle = json.loads(Path(args.bundle_json).read_text())
    trials = [t for t in bundle['trials'] if t['scene_group'] == args.scene_group]
    if not trials:
        print(f'[INFO] No trials for scene_group={args.scene_group}', flush=True)
        return 0

    results = []
    done_ids: set[str] = set()
    if args.resume and args.out_json.exists():
        prev = json.loads(args.out_json.read_text())
        results = list(prev.get('trials', []))
        done_ids = {str(r['trial_id']) for r in results}
        print(f'[RESUME] Loaded {len(done_ids)} completed trials from {args.out_json}: {sorted(done_ids)}', flush=True)

    pending_trials = [t for t in trials if str(t['trial_id']) not in done_ids]
    if not pending_trials:
        print('[DONE] All trials already completed.', flush=True)
        return 0

    cond_map = {c.case_id: c for c in build_batch1_conditions()}
    scene_name = cond_map[trials[0]['case_id']].scenario.scene_name

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=scene_name,
            enable_camera=False,
            render=False,
            base_safety_mode='task',
            settle_steps=35,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    t_all0 = time.perf_counter()
    try:
        print(f'\n=== [Task 2C PhysX] scene_group={args.scene_group} scene={scene_name} ({len(pending_trials)} pending / {len(trials)} total) ===', flush=True)
        for tr in pending_trials:
            cond = cond_map[tr['case_id']]
            try:
                res = _execute_bundle_trial(runtime, cond, tr)
            except Exception as exc:
                traceback.print_exc()
                res = dict(
                    trial_id=tr['trial_id'],
                    case_id=cond.case_id,
                    executed=False,
                    success=False,
                    failure_stage='EXCEPTION',
                    reason=f'{type(exc).__name__}:{exc}',
                )
            results.append(res)
            ca = res.get('contact_audit', {})
            print(
                f"  [{tr['trial_id']:42s}] {'PASS' if res['success'] else 'FAIL'} ({res['failure_stage']}:{res['reason']}) "
                f"| gap={res.get('opening_gap_mm')}mm dz={res.get('lift_dz_cm')}cm "
                f"extM={res.get('ext_end_clearance_mesh_mm')}mm holdM={res.get('hold_end_clearance_mesh_mm')}mm "
                f"tilt={res.get('max_hold_tilt_deg')}deg detClr={res.get('detour_physx_min_clr_mm')}mm "
                f"unexp={ca.get('any_unexpected_contact')}({ca.get('unexpected_counts')}) [{res.get('wall_s')}s]",
                flush=True,
            )
            # 每完成一幕立即增量落盘，防止 Kit 关闭提前退出丢失记录
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(
                    dict(
                        scene_group=args.scene_group,
                        scene_name=scene_name,
                        wall_total_s=round(time.perf_counter() - t_all0, 2),
                        trials=results,
                    ),
                    indent=2,
                    ensure_ascii=False,
                )
            )
        print(f'[DONE] Saved Task 2C PhysX results -> {args.out_json}', flush=True)
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
