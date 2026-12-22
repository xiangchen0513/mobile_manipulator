"""组会后第一批 Isaac Sim 观测采集、025_mug 实际 PhysX 碰撞体剖面核查与受控 PhysX 物理验证入口。

运行规范（个人笔记本 RTX 2060 6 GB，严格单 Isaac Sim 实例）：
  # 1) 开放桌面组（C01, C03, C05, C07 + 025_mug PhysX 碰撞体剖面 + 碰撞反例 + 复验）
  conda run -n env_isaaclab python launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py \
      --headless --device cpu --render-gpu 0 --rendering_mode performance \
      --scene-group table --out-dir generated/experiments/exp04_batch1_diag

  # 2) 受限货架组（C02, C04, C06, C08, C09, C10 + 025_mug 货架存在性探针 + 邻物干预物理验证 + 复验）
  conda run -n env_isaaclab python launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py \
      --headless --device cpu --render-gpu 0 --rendering_mode performance \
      --scene-group shelf --out-dir generated/experiments/exp04_batch1_diag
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
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    BATCH1_SCENE_VERSION,
    BATCH1_SEED,
    MUG_CANONICAL_BODY_CENTER_XY,
    MUG_CANONICAL_HANDLE_ANGLE_DEG,
    Batch1Condition,
    build_batch1_conditions,
    build_mug_manual_existence_probes,
)
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import (
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
)
from mobile_manipulator.perception.grasp_interface import (
    GraspCandidateProposal,
    GraspObservationInput,
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
    replay_case_methods,
    save_observation_case,
)
from mobile_manipulator.perception.segmenter import OracleSegmenter
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    GraspPose6D,
    HOLD_SUCCESS_DURATION_S,
    LIFT_SUCCESS_MIN_DZ_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
    UsdCollisionValidator,
    _apply_optional_base_hold,
    _move_arm_tracked,
    build_static_fixture_shapes,
    object_world_max_x,
)
from mobile_manipulator.tasks.mobile_active_actions import execute_viewpoint_capture, resolve_safe_viewpoints
from mobile_manipulator.tasks.mobile_baselines import reset_shelf_scenario


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('ComfortRM4D .npz not found')
    return cands[0]


def _exact_mesh_max_x(spec, pos_w: np.ndarray, quat_wxyz: np.ndarray) -> float:
    geom = load_exact_object_geometry(spec)
    T = pose_matrix(pos_w, quat_wxyz)
    pts_w = geom.surface_points @ T[:3, :3].T + T[:3, 3][None, :]
    return float(pts_w[:, 0].max())


# ---------------------------------------------------------------------------
# 1. 025_mug 实际 PhysX convexDecomposition 碰撞体剖面探测
# ---------------------------------------------------------------------------

def _probe_mug_cooked_physx_collider(
    runtime,
    mug_pos_w: np.ndarray,
    yaw_deg: float,
    out_npz_path: Path,
) -> dict[str, Any]:
    """用 Isaac Sim 实时 PhysX 场景查询直接扫描 025_mug 已烘焙碰撞体，核查把手孔与中空杯腔是否被封死。"""
    import carb
    import omni.physx

    sq = omni.physx.get_physx_scene_query_interface()
    mug_prefix = runtime.scene.specs['ycb_025_mug'].prim_path

    rad = math.radians(float(yaw_deg))
    R_obj = np.array([
        [math.cos(rad), -math.sin(rad), 0.0],
        [math.sin(rad),  math.cos(rad), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    body_c_w = np.asarray(mug_pos_w, dtype=np.float64) + R_obj @ np.array(
        [MUG_CANONICAL_BODY_CENTER_XY[0], MUG_CANONICAL_BODY_CENTER_XY[1], 0.0], dtype=np.float64
    )
    h_rad = math.radians(MUG_CANONICAL_HANDLE_ANGLE_DEG)
    h_dir_w = R_obj @ np.array([math.cos(h_rad), math.sin(h_rad), 0.0], dtype=np.float64)
    h_tan_w = np.array([-h_dir_w[1], h_dir_w[0], 0.0], dtype=np.float64)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    sample_hit_repr = [None]

    def _extract_hit_path(hit) -> str:
        if isinstance(hit, dict):
            return str(hit.get('collision', '') or hit.get('rigidBody', '') or hit.get('rigid_body', ''))
        for attr in ('collision', 'rigid_body', 'rigidBody', 'collision_path', 'actor'):
            val = getattr(hit, attr, None)
            if val:
                return str(val)
        return str(hit)

    def _sphere_hits_mug(pt_w: np.ndarray, radius_m: float = 0.0012) -> bool:
        hit_flag = [False]

        def _cb(hit):
            col_path = _extract_hit_path(hit)
            if sample_hit_repr[0] is None:
                sample_hit_repr[0] = f'{type(hit).__name__}:{col_path}'
            if mug_prefix in col_path or '025_mug' in col_path:
                hit_flag[0] = True
                return False
            return True

        p3 = carb.Float3(float(pt_w[0]), float(pt_w[1]), float(pt_w[2]))
        sq.overlap_sphere(float(radius_m), p3, _cb, False)
        return bool(hit_flag[0])

    # 自检：用 6 cm 探测球确认回调对象结构，再测实心杯壁与上方空气；若 overlap_sphere 未命中则自动验证 raycast_closest
    n_big = _sphere_hits_mug(body_c_w, 0.060)
    test_wall = body_c_w + 0.040 * (-h_dir_w) + 0.015 * z_axis
    test_air = body_c_w + 0.12 * z_axis
    wall_hit = _sphere_hits_mug(test_wall, 0.003)
    air_hit = _sphere_hits_mug(test_air, 0.002)
    # 同时做一次 raycast_closest 交叉核验（朝杯体中心发射水平射线）
    rc = sq.raycast_closest(
        carb.Float3(float(body_c_w[0] - 0.15), float(body_c_w[1]), float(body_c_w[2] + 0.015)),
        carb.Float3(1.0, 0.0, 0.0),
        0.30,
        False,
    )
    print(
        f'  [MUG COLLIDER PROBE] big={n_big} sample_hit={sample_hit_repr[0]} '
        f'wall={wall_hit} air={air_hit} raycast_hit={rc.get("hit") if isinstance(rc, dict) else rc} '
        f'rc_col={rc.get("collision") if isinstance(rc, dict) else ""}',
        flush=True,
    )
    # 若 overlap_sphere 仍不可用而 raycast_closest 可用，则用 6 向微距射线 (2mm) 作为等价点内判定兜底
    use_ray_fallback = (not wall_hit) and isinstance(rc, dict) and bool(rc.get('hit'))
    if use_ray_fallback:
        _dirs = (
            carb.Float3(1.0, 0.0, 0.0), carb.Float3(-1.0, 0.0, 0.0),
            carb.Float3(0.0, 1.0, 0.0), carb.Float3(0.0, -1.0, 0.0),
            carb.Float3(0.0, 0.0, 1.0), carb.Float3(0.0, 0.0, -1.0),
        )

        def _point_hits_mug(pt_w: np.ndarray) -> bool:
            p3 = carb.Float3(float(pt_w[0]), float(pt_w[1]), float(pt_w[2]))
            for d3 in _dirs:
                r = sq.raycast_closest(p3, d3, 0.0018, True)
                if isinstance(r, dict) and r.get('hit') and ('025_mug' in str(r.get('collision', '')) or '025_mug' in str(r.get('rigidBody', ''))):
                    return True
            return False

        wall_hit = _point_hits_mug(test_wall)
        air_hit = _point_hits_mug(test_air)
    else:
        def _point_hits_mug(pt_w: np.ndarray) -> bool:
            return _sphere_hits_mug(pt_w, 0.0012)

    api_ok = bool(wall_hit and not air_hit)

    # 剖面 1：把手 U-Z 平面 (w = 0, u ∈ [25, 78] mm, z_rel ∈ [-42, +42] mm)
    u_grid = np.linspace(0.025, 0.078, 54)
    z_grid = np.linspace(-0.042, 0.042, 43)
    handle_uz = np.zeros((len(z_grid), len(u_grid)), dtype=np.uint8)
    for iz, zv in enumerate(z_grid):
        for iu, uv in enumerate(u_grid):
            p = body_c_w + uv * h_dir_w + zv * z_axis
            if _point_hits_mug(p):
                handle_uz[iz, iu] = 1

    # 剖面 2：杯体中空腔体轴向 U-Z 剖面（沿垂直把手方向 h_tan_w，r ∈ [-48, +48] mm, z_rel ∈ [-42, +42] mm）
    r_grid = np.linspace(-0.048, 0.048, 49)
    cavity_rz = np.zeros((len(z_grid), len(r_grid)), dtype=np.uint8)
    for iz, zv in enumerate(z_grid):
        for ir, rv in enumerate(r_grid):
            p = body_c_w + rv * h_tan_w + zv * z_axis
            if _point_hits_mug(p):
                cavity_rz[iz, ir] = 1

    # 剖面 3：z_rel = +15 mm 水平横截面（含杯腔、杯壁与把手外杆，u ∈ [-50, +76] mm, w ∈ [-50, +50] mm）
    u_xy = np.linspace(-0.050, 0.076, 64)
    w_xy = np.linspace(-0.050, 0.050, 51)
    slice_xy = np.zeros((len(w_xy), len(u_xy)), dtype=np.uint8)
    for iw, wv in enumerate(w_xy):
        for iu, uv in enumerate(u_xy):
            p = body_c_w + uv * h_dir_w + wv * h_tan_w + 0.015 * z_axis
            if _point_hits_mug(p):
                slice_xy[iw, iu] = 1

    # 统计实际 PhysX 碰撞体中把手孔隙与杯腔净空
    # 把手孔：u ∈ [42, 62] mm, z ∈ [-15, +15] mm
    hole_z_mask = (z_grid >= -0.015) & (z_grid <= 0.015)
    hole_u_mask = (u_grid >= 0.042) & (u_grid <= 0.062)
    hole_sub = handle_uz[np.ix_(hole_z_mask, hole_u_mask)]
    hole_free_ratio = float((hole_sub == 0).mean())
    # 沿每行统计最大连续空隙长度（mm）
    du_mm = float((u_grid[1] - u_grid[0]) * 1000.0)
    max_hole_gap_mm = 0.0
    for iz in np.nonzero((z_grid >= -0.022) & (z_grid <= 0.022))[0]:
        row = handle_uz[iz]
        # 找壁外侧 (u > 38mm) 与把手杆之间连续 0 的长度
        u_idx = np.nonzero(u_grid >= 0.038)[0]
        hit_u = u_idx[row[u_idx] == 1]
        if len(hit_u) >= 2:
            gaps = np.diff(hit_u) - 1
            if gaps.max() > 0:
                max_hole_gap_mm = max(max_hole_gap_mm, float(gaps.max()) * du_mm)

    # 杯腔内部：r ∈ [-30, +30] mm, z ∈ [0, +35] mm
    cav_z_mask = (z_grid >= 0.000) & (z_grid <= 0.035)
    cav_r_mask = (r_grid >= -0.030) & (r_grid <= 0.030)
    cav_sub = cavity_rz[np.ix_(cav_z_mask, cav_r_mask)]
    cavity_free_ratio = float((cav_sub == 0).mean())
    # 估计杯腔 z=+15mm 处的连续内部自由直径
    iz15 = int(np.argmin(np.abs(z_grid - 0.015)))
    row_c = cavity_rz[iz15]
    mid_r = np.nonzero(np.abs(r_grid) <= 0.038)[0]
    free_in_cav_mm = float((row_c[mid_r] == 0).sum()) * float((r_grid[1] - r_grid[0]) * 1000.0)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        u_grid=u_grid,
        z_grid=z_grid,
        handle_uz=handle_uz,
        r_grid=r_grid,
        cavity_rz=cavity_rz,
        u_xy=u_xy,
        w_xy=w_xy,
        slice_xy=slice_xy,
        body_c_w=body_c_w,
        h_dir_w=h_dir_w,
        h_tan_w=h_tan_w,
    )
    summary = dict(
        api_self_check_ok=api_ok,
        handle_hole_free_ratio_in_core=round(hole_free_ratio, 4),
        handle_hole_physx_max_radial_gap_mm=round(max_hole_gap_mm, 2),
        handle_hole_sealed_by_physx=bool(max_hole_gap_mm < 5.0),
        finger_cross_section_mm=[32.0, 31.93],
        finger_can_enter_handle_hole=bool(max_hole_gap_mm > 32.0),
        cup_cavity_free_ratio_upper=round(cavity_free_ratio, 4),
        cup_cavity_physx_open_diam_at_z15_mm=round(free_in_cav_mm, 2),
        cup_cavity_sealed_by_physx=bool(cavity_free_ratio < 0.5),
        finger_can_enter_cup_cavity=bool(free_in_cav_mm > 34.0),
        slices_npz=str(out_npz_path),
    )
    return summary


# ---------------------------------------------------------------------------
# 2. 分阶段 PhysX 接触审计（严格区分预期夹持接触 vs 非预期碰撞）
# ---------------------------------------------------------------------------

class PhaseContactAuditor:
    """订阅/采集每步 PhysX contact_obs，按执行阶段区分预期夹持接触与非预期碰撞。"""

    def __init__(self, runtime, target_prim_prefix: str):
        self.runtime = runtime
        self.target_prefix = str(target_prim_prefix)
        self.support_colliders = set(runtime.collision_observer.support_colliders)
        self.phase = 'init'
        self.last_seq = int(runtime.collision_observer.event_sequence)
        self.counts: dict[str, int] = {}
        self.unexpected_examples: list[dict[str, Any]] = []
        self._seen_phase_pairs: set[tuple[str, str, str]] = set()

    def set_phase(self, phase: str):
        self.phase = str(phase)

    def _classify_pair(self, p0: str, p1: str) -> str:
        # 跳过机器人自碰与正常车轮支承
        if p0.startswith('/World/Robot/') and p1.startswith('/World/Robot/'):
            return 'robot_self_deferred'
        if (p0 in self.support_colliders and p1.startswith('/World/Ground/')) or (
            p1 in self.support_colliders and p0.startswith('/World/Ground/')
        ):
            return 'expected_wheel_ground'

        is_r0 = p0.startswith('/World/Robot/')
        is_r1 = p1.startswith('/World/Robot/')
        if is_r0 or is_r1:
            rob, oth = (p0, p1) if is_r0 else (p1, p0)
            body = rob.split('/')[3] if len(rob.split('/')) > 3 else rob
            is_finger = body in ('xarm_left_finger', 'xarm_right_finger')
            if oth.startswith(self.target_prefix + '/') or oth == self.target_prefix:
                if is_finger:
                    if self.phase in ('close', 'micro_lift', 'extract', 'post_lift', 'hold'):
                        return 'expected_finger_target_clamp'
                    if self.phase == 'approach':
                        return 'finger_target_during_approach'
                    return 'unexpected_finger_target_pre'
                return 'unexpected_palm_or_arm_target'
            if oth.startswith('/World/Scene/Obj_') or oth.startswith('/World/Scene/Obs_'):
                return 'unexpected_robot_neighbor'
            return 'unexpected_robot_fixture'

        # 物体-物体 / 物体-静态结构
        is_t0 = p0.startswith(self.target_prefix + '/') or p0 == self.target_prefix
        is_t1 = p1.startswith(self.target_prefix + '/') or p1 == self.target_prefix
        if is_t0 or is_t1:
            oth = p1 if is_t0 else p0
            if oth.startswith('/World/Scene/Obj_') or oth.startswith('/World/Scene/Obs_'):
                return 'unexpected_held_target_neighbor'
            if '/Floor' in oth or '/Top' in oth:
                if self.phase in ('extract', 'post_lift', 'hold'):
                    return 'unexpected_held_target_floor_drag'
                return 'expected_target_support_floor'
            return 'unexpected_held_target_fixture'
        return 'other_scene_static'

    def poll(self):
        obs = self.runtime.collision_observer
        # 1) 检查新事件（防漏 1 步瞬态接触）
        for ev in list(obs.recent_events):
            seq = int(ev.get('sequence', 0))
            if seq <= self.last_seq:
                continue
            self.last_seq = seq
            pair = ev.get('pair', [])
            if len(pair) == 2:
                self._record(pair[0], pair[1])
        # 2) 检查当前持续活跃接触
        for pair in list(obs.active.keys()):
            if len(pair) == 2:
                self._record(pair[0], pair[1])

    def _record(self, a: str, b: str):
        p0, p1 = (a, b) if a <= b else (b, a)
        cat = self._classify_pair(p0, p1)
        self.counts[cat] = self.counts.get(cat, 0) + 1
        key = (self.phase, cat, f'{p0} <-> {p1}')
        if cat.startswith('unexpected_') or cat == 'finger_target_during_approach':
            if key not in self._seen_phase_pairs and len(self.unexpected_examples) < 40:
                self._seen_phase_pairs.add(key)
                self.unexpected_examples.append(dict(phase=self.phase, category=cat, pair=[p0, p1]))

    def summary(self) -> dict[str, Any]:
        unexp_keys = [k for k in self.counts if k.startswith('unexpected_')]
        return dict(
            expected_finger_target_clamp_steps=int(self.counts.get('expected_finger_target_clamp', 0)),
            finger_target_during_approach_steps=int(self.counts.get('finger_target_during_approach', 0)),
            unexpected_counts={k: int(self.counts[k]) for k in sorted(unexp_keys)},
            any_unexpected_contact=bool(len(unexp_keys) > 0),
            unexpected_examples=list(self.unexpected_examples),
        )


def _move_arm_audited(
    runtime,
    q_target,
    *,
    auditor: PhaseContactAuditor,
    speed: float = 0.85,
    tol: float = 0.03,
    timeout_s: float = 8.0,
    settle_steps: int = 18,
    base_hold_pose_w: tuple[float, float, float] | None = None,
    hold_stats: dict[str, float] | None = None,
) -> tuple[bool, str]:
    ticket = runtime.safety_ticket()
    cmd_id = runtime.submit_arm_target(list(q_target), speed=speed, tolerance_rad=tol, timeout_s=timeout_s, ticket=ticket)
    max_steps = int(math.ceil(timeout_s / runtime.dt)) + 30
    for _ in range(max_steps):
        _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
        snap = runtime.step(render=False)
        auditor.poll()
        if snap is None:
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, 'runtime_stopped'
        if runtime.contact_safety.state != 'NORMAL':
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, 'contact_safety_stop'
        res = runtime.command_result(cmd_id)
        if res['status'] in ('succeeded', 'target_generated'):
            for _ in range(max(0, int(settle_steps))):
                _apply_optional_base_hold(runtime, base_hold_pose_w, hold_stats)
                if runtime.step(render=False) is None:
                    if base_hold_pose_w is not None:
                        runtime.stop_base()
                    return False, 'runtime_stopped'
                auditor.poll()
                if runtime.contact_safety.state != 'NORMAL':
                    if base_hold_pose_w is not None:
                        runtime.stop_base()
                    return False, 'contact_safety_stop'
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return True, 'ok'
        if res['status'] in ('cancelled', 'timed_out', 'safety_stopped', 'superseded'):
            if base_hold_pose_w is not None:
                runtime.stop_base()
            return False, str(res['status'])
    if base_hold_pose_w is not None:
        runtime.stop_base()
    return False, 'timeout'


def _execute_physx_audited(
    runtime,
    cond: Batch1Condition,
    grasp: GraspPose6D,
    plan,
    *,
    run_label: str,
    source_tag: str,
) -> dict[str, Any]:
    """严格默认接触速度（0.35 rad/s）+ 分阶段接触审计的完整 PhysX 执行。"""
    t0 = time.perf_counter()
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

    # 2) transit -> pregrasp -> approach (0.35 rad/s)
    auditor.set_phase('transit')
    ok_tr, rsn_tr = _move_arm_audited(runtime, plan.q_transit, auditor=auditor, speed=1.6, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    if not ok_tr:
        return dict(
            run_label=run_label, source_tag=source_tag, executed=True, success=False,
            failure_stage='L3_transit', reason=rsn_tr, obstacle_max_drift_mm=_max_neigh_drift_mm(),
            contact_audit=auditor.summary(), wall_s=round(time.perf_counter() - t0, 2),
        )

    auditor.set_phase('pregrasp')
    ok_pre, rsn_pre = _move_arm_audited(runtime, plan.q_pregrasp, auditor=auditor, speed=1.6, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    if not ok_pre:
        return dict(
            run_label=run_label, source_tag=source_tag, executed=True, success=False,
            failure_stage='L3_pregrasp', reason=rsn_pre, obstacle_max_drift_mm=_max_neigh_drift_mm(),
            contact_audit=auditor.summary(), wall_s=round(time.perf_counter() - t0, 2),
        )

    _, obj_pre_app, _, _, _ = _read_state()
    auditor.set_phase('approach')
    ok_app, rsn_app = _move_arm_audited(runtime, plan.q_grasp, auditor=auditor, speed=0.35, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    _, obj_after_app, _, _, _ = _read_state()
    approach_target_drift_mm = round(float(np.linalg.norm(obj_after_app[:2] - obj_pre_app[:2]) * 1000.0), 2)
    if not ok_app:
        return dict(
            run_label=run_label, source_tag=source_tag, executed=True, success=False,
            failure_stage='L4_approach', reason=rsn_app, approach_target_drift_mm=approach_target_drift_mm,
            obstacle_max_drift_mm=_max_neigh_drift_mm(), contact_audit=auditor.summary(),
            wall_s=round(time.perf_counter() - t0, 2),
        )

    # 3) close 1.5 s
    auditor.set_phase('close')
    runtime.submit_gripper_target(0.0)
    for _ in range(180):
        _apply_optional_base_hold(runtime, hold_pose, hold_stats)
        runtime.step(render=False)
        auditor.poll()

    l6_close, obj_close, _, R_close, rel_close = _read_state()
    opening_close = round(float(runtime.actual_gripper_opening()), 4)
    opening_gap_mm = round((PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M * opening_close) * 1000.0, 2)
    close_target_drift_mm = round(float(np.linalg.norm(obj_close[:2] - gt_pos_init[:2]) * 1000.0), 2)
    tilt_close_deg = round(math.degrees(math.acos(float(np.clip(np.dot(R_close[:, 2], R_init[:, 2]), -1.0, 1.0)))), 2)

    # 4) micro_lift -> extract -> post_lift (均采用默认速度 0.35 rad/s，不因薄壁 opening<0.06 提前中断以实测物理可抬性)
    auditor.set_phase('micro_lift')
    ok_ml, rsn_ml = _move_arm_audited(runtime, plan.q_micro_lift, auditor=auditor, speed=0.35, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
    if not ok_ml:
        return dict(
            run_label=run_label, source_tag=source_tag, executed=True, success=False,
            failure_stage='L6_micro_lift', reason=rsn_ml, opening_after_close=opening_close,
            opening_gap_mm=opening_gap_mm, approach_target_drift_mm=approach_target_drift_mm,
            close_target_drift_mm=close_target_drift_mm, obstacle_max_drift_mm=_max_neigh_drift_mm(),
            contact_audit=auditor.summary(), wall_s=round(time.perf_counter() - t0, 2),
        )

    auditor.set_phase('extract')
    n_wp = len(plan.q_extract_waypoints)
    for wi, q_wp in enumerate(plan.q_extract_waypoints):
        ok_ex, rsn_ex = _move_arm_audited(
            runtime, q_wp, auditor=auditor, speed=0.35,
            settle_steps=18 if wi == n_wp - 1 else 4,
            base_hold_pose_w=hold_pose, hold_stats=hold_stats,
        )
        if not ok_ex:
            return dict(
                run_label=run_label, source_tag=source_tag, executed=True, success=False,
                failure_stage=f'L6_extract_wp{wi}', reason=rsn_ex, opening_after_close=opening_close,
                opening_gap_mm=opening_gap_mm, approach_target_drift_mm=approach_target_drift_mm,
                close_target_drift_mm=close_target_drift_mm, obstacle_max_drift_mm=_max_neigh_drift_mm(),
                contact_audit=auditor.summary(), wall_s=round(time.perf_counter() - t0, 2),
            )

    l6_ext, obj_ext, q_ext, R_ext, rel_ext = _read_state()
    ext_clr_spec_mm = round((float(grasp.shelf_front_edge_x) - float(object_world_max_x(eval_spec, obj_ext, q_ext))) * 1000.0, 2)
    ext_clr_mesh_mm = round((float(grasp.shelf_front_edge_x) - _exact_mesh_max_x(eval_spec, obj_ext, q_ext)) * 1000.0, 2)
    slip_ext_3d_mm = round(float(np.linalg.norm(rel_ext - rel_close) * 1000.0), 2)

    auditor.set_phase('post_lift')
    if plan.q_lift is not None:
        ok_pl, rsn_pl = _move_arm_audited(runtime, plan.q_lift, auditor=auditor, speed=0.35, base_hold_pose_w=hold_pose, hold_stats=hold_stats)
        if not ok_pl:
            return dict(
                run_label=run_label, source_tag=source_tag, executed=True, success=False,
                failure_stage='L6_post_lift', reason=rsn_pl, opening_after_close=opening_close,
                opening_gap_mm=opening_gap_mm, ext_end_clearance_mesh_mm=ext_clr_mesh_mm,
                obstacle_max_drift_mm=_max_neigh_drift_mm(), contact_audit=auditor.summary(),
                wall_s=round(time.perf_counter() - t0, 2),
            )

    _, obj_lift, _, _, _ = _read_state()
    lift_dz_cm = round((float(obj_lift[2]) - float(gt_pos_init[2])) * 100.0, 2)

    # 5) 2.0 s hold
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

    # 严格物理成败判定（完整出界 + 抬升>=10cm + 稳定保持 2s + 无邻物显著扰动 + 无安全急停）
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
        run_label=run_label,
        source_tag=source_tag,
        executed=True,
        success=succ,
        failure_stage=stage,
        reason=rsn,
        legacy_l5_opening_ge_006=bool(opening_close >= 0.06),
        opening_after_close=opening_close,
        opening_gap_mm=opening_gap_mm,
        approach_target_drift_mm=approach_target_drift_mm,
        close_target_drift_mm=close_target_drift_mm,
        extract_clear_x_m=round(float(grasp.extract_clear_x_m), 4),
        ext_end_clearance_spec_mm=ext_clr_spec_mm,
        ext_end_clearance_mesh_mm=ext_clr_mesh_mm,
        hold_end_clearance_spec_mm=hold_clr_spec_mm,
        hold_end_clearance_mesh_mm=hold_clr_mesh_mm,
        lift_dz_cm=lift_dz_cm,
        hold_min_dz_cm=hold_min_dz_cm,
        hold_max_slip_3d_mm=round(max_hold_slip, 2),
        max_hold_tilt_deg=round(max_hold_tilt, 2),
        obstacle_max_drift_mm=obs_drift_mm,
        base_hold_peak_trans_mm=round(float(hold_stats.get('peak_trans_mm', 0.0)), 2),
        contact_audit=ca,
        wall_s=round(time.perf_counter() - t0, 2),
    )


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Batch 1: graded observation capture, mug collider audit, and PhysX checks.')
    parser.add_argument('--scene-group', choices=('table', 'shelf'), required=True)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag')
    parser.add_argument('--render-gpu', type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    all_conds = build_batch1_conditions()
    conds = [c for c in all_conds if c.scene_group == args.scene_group]
    scene_name = conds[0].scenario.scene_name
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))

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

    out_dir = Path(args.out_dir)
    dataset_dir = out_dir / 'obs_replay_v1'
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    try:
        planner = GraspPlanner6D(table_height_m=runtime.scene.cfg.shelf_floor_height)
        static_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        static_val = UsdCollisionValidator.from_observed_scene(static_shapes, [])
        seg = OracleSegmenter(min_target_pixels=80)
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

        mug_collider_summary: dict[str, Any] | None = None
        physx_results: dict[str, dict[str, Any]] = {}
        c04_empty_pick_cache: tuple[GraspPose6D, Any] | None = None

        print(f'\n=== [Batch 1 Isaac Run] scene_group={args.scene_group} scene={scene_name} ({len(conds)} cases) ===', flush=True)

        for cond in conds:
            sc = cond.scenario
            print(f'\n--- Capturing {cond.case_id} ({sc.target_object}, intervention={cond.intervention}) ---', flush=True)
            reset_shelf_scenario(runtime, sc, render=False, settle_steps=35)

            t_spec = runtime.scene.specs[sc.target_object]
            gt_pos, gt_quat = runtime.scene.object_pose(sc.target_object)
            gt_poses = runtime.scene.collision_body_poses()
            neigh_meta = {}
            for nm in sc.active_objects:
                if nm != sc.target_object:
                    np_n, nq_n = runtime.scene.object_pose(nm)
                    neigh_meta[nm] = dict(
                        asset_source=getattr(runtime.scene.specs[nm], 'asset_source', 'builtin'),
                        pos_w=[round(float(x), 6) for x in np_n.tolist()],
                        quat_wxyz=[round(float(x), 6) for x in nq_n.tolist()],
                    )

            # 在 C05 或 C06（025_mug 把手朝侧面）探测实时 PhysX 已烘焙碰撞体剖面
            if cond.case_id in ('C05_table_mug_handle_side', 'C06_shelf_mug_handle_side'):
                _, _, yaw_mug = sc.active_objects[sc.target_object]
                mug_collider_summary = _probe_mug_cooked_physx_collider(
                    runtime, gt_pos, yaw_mug, out_dir / 'mug_physx_collider_slices.npz',
                )
                print(
                    f"  [MUG PHYSX COLLIDER] api_ok={mug_collider_summary['api_self_check_ok']} "
                    f"hole_max_gap={mug_collider_summary['handle_hole_physx_max_radial_gap_mm']}mm "
                    f"(sealed={mug_collider_summary['handle_hole_sealed_by_physx']}, finger_enter={mug_collider_summary['finger_can_enter_handle_hole']}) | "
                    f"cavity_diam_z15={mug_collider_summary['cup_cavity_physx_open_diam_at_z15_mm']}mm "
                    f"(sealed={mug_collider_summary['cup_cavity_sealed_by_physx']}, finger_enter={mug_collider_summary['finger_can_enter_cup_cavity']})",
                    flush=True,
                )

            # 采集首帧 + 固定补观（严格零动态真值在线融合，仅 Oracle 分割器提供受控掩膜并显式标注来源）
            pp = IdealSimBasePoseProvider(runtime=runtime, task_frame=TaskFrame.identity())
            fus = MultiViewSceneFusion(
                pose_provider=pp, static_fixture_shapes=static_shapes, rm4d=rm4d,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
            )
            views_data = []
            for vn in sc.view_sequence:
                q_cur = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
                ov, _, _ = fus.build_online_validator()
                vps = resolve_safe_viewpoints(fus, q_cur=q_cur, planner=planner, online_validator=ov, view_names=(vn,))
                if not vps:
                    print(f'  [WARN] Viewpoint {vn} unresolved for {cond.case_id}', flush=True)
                    continue
                ok_v, frame, _, _ = execute_viewpoint_capture(runtime, vps[0], speed=1.8, render=False, base_hold_pose_w=sc.base_pose)
                if not ok_v or frame is None:
                    print(f'  [WARN] Viewpoint capture failed for {vn} in {cond.case_id}', flush=True)
                    continue
                rgb = np.asarray(frame.rgb, dtype=np.uint8)[:, :, :3]
                depth_m = np.asarray(frame.depth_m, dtype=np.float32)
                valid_depth = np.asarray(frame.valid_depth, dtype=bool)
                sres = seg.predict(
                    rgb=rgb, target_class=sc.target_class, depth_m=depth_m,
                    context=dict(frame=frame, target_prim_prefix=t_spec.prim_path),
                )
                fus.update(frame, sres)
                q_act = np.asarray(runtime.actual_arm_q(), dtype=np.float64)
                bp_now = tuple(float(v) for v in pp.get_base_pose_world())
                views_data.append(dict(
                    view_name=vn,
                    rgb=rgb,
                    depth_m=depth_m,
                    valid_depth=valid_depth,
                    K=np.asarray(frame.K, dtype=np.float64),
                    T_world_optical=np.asarray(frame.T_world_optical, dtype=np.float64),
                    target_mask=np.asarray(sres.target_mask, dtype=bool),
                    obstacle_mask=np.asarray(sres.obstacle_mask, dtype=bool),
                    q_view_actual=q_act,
                    base_pose_w=bp_now,
                    mask_source='oracle_instance_seg_controlled',
                ))
                print(
                    f"  captured {vn:16s}: target_px={int(sres.target_mask.sum()):5d}, obs_px={int(sres.obstacle_mask.sum()):5d}",
                    flush=True,
                )

            case_dir = dataset_dir / cond.case_id
            save_observation_case(
                case_dir,
                case_id=cond.case_id,
                scene_name=sc.scene_name,
                scene_version=BATCH1_SCENE_VERSION,
                seed=BATCH1_SEED,
                target_class=sc.target_class,
                floor_z_m=runtime.scene.cfg.shelf_floor_height,
                shelf_front_edge_x=runtime.scene.cfg.shelf_front_edge_x,
                shelf_clearance_m=runtime.scene.cfg.shelf_clearance_m,
                retract_mode='shelf_extract',
                base_pose_w=tuple(float(v) for v in pp.get_base_pose_world()),
                q_home=q_home,
                q_start_canon=q_home,
                static_fixture_shapes=static_shapes,
                views_data=views_data,
                mask_source='oracle_instance_seg_controlled',
                extra_online_meta=dict(
                    scene_group=cond.scene_group,
                    pose_group=cond.pose_group,
                    intervention=cond.intervention,
                    notes=cond.notes,
                ),
                offline_gt_meta=dict(
                    target_object=sc.target_object,
                    asset_source=getattr(t_spec, 'asset_source', 'builtin'),
                    active_objects={k: list(v) for k, v in sc.active_objects.items()},
                    neighbor_objects=neigh_meta,
                    description=sc.description,
                    intervention=cond.intervention,
                ),
                offline_gt_arrays=dict(
                    gt_target_pos=gt_pos,
                    gt_target_quat=gt_quat,
                    gt_scene_body_poses=gt_poses,
                ),
            )

            # 立刻用刚保存的纯在线观测回放 A vs C（确保后续 PhysX 复验与离线回放 100% 同一帧、同一计划！）
            on_1v = load_online_observation_case(case_dir, max_views=1)
            on_2v = load_online_observation_case(case_dir, max_views=2)
            gt_case = load_offline_gt_case(case_dir)
            rep_1v = replay_case_methods(on_1v, rm4d=rm4d, k_plan_budget=16, offline_gt=gt_case, scene_cfg=runtime.scene.cfg)
            rep_2v = replay_case_methods(on_2v, rm4d=rm4d, k_plan_budget=16, offline_gt=gt_case, scene_cfg=runtime.scene.cfg)
            picks_1v = rep_1v.pop('_picks')
            picks_2v = rep_2v.pop('_picks')

            case_physx: dict[str, Any] = {}

            def _run_pick(tag: str, pick_obj, source_tag: str):
                if pick_obj is None:
                    case_physx[tag] = dict(executed=False, source_tag=source_tag, reason='no_feasible_plan')
                    print(f'    [PHYSX {tag:34s}] SKIP (no_feasible_plan)', flush=True)
                    return
                ex = _execute_physx_audited(runtime, cond, pick_obj.adapted.grasp, pick_obj.plan, run_label=f'{cond.case_id}:{tag}', source_tag=source_tag)
                case_physx[tag] = ex
                ca = ex.get('contact_audit', {})
                print(
                    f"    [PHYSX {tag:34s}] {'PASS' if ex['success'] else 'FAIL'} ({ex['failure_stage']}:{ex['reason']}) "
                    f"| gap={ex.get('opening_gap_mm')}mm dz={ex.get('lift_dz_cm')}cm extM={ex.get('ext_end_clearance_mesh_mm')}mm "
                    f"drift={ex.get('obstacle_max_drift_mm')}mm unexp={ca.get('any_unexpected_contact')}({ca.get('unexpected_counts')})",
                    flush=True,
                )

            # 按工况覆盖正对照、代表性差异、复验、碰撞反例与 025_mug 存在性探针
            if cond.case_id == 'C01_table_simple_box':
                _run_pick('A_1v', picks_1v.get('centered_analytical'), 'online_A_1v')
                _run_pick('C_1v', picks_1v.get('offcenter_analytical'), 'online_C_1v')
                _run_pick('C_1v_repeat', picks_1v.get('offcenter_analytical'), 'online_C_1v_repeat')
                # 实机 PhysX 碰撞反例（任务一）：绕过在线碰撞预检故意执行掌部撞击与手指过窄早碰，验证分阶段接触审计能精确捕获！
                if picks_1v.get('offcenter_analytical') is not None:
                    base_g = picks_1v['offcenter_analytical'].adapted.grasp
                    for ce_tag, g_bad in (
                        (
                            'counterexample_palm_hit_target',
                            replace(base_g, tcp_offset_z_m=0.115, label='counterexample:palm_hit'),
                        ),
                        (
                            'counterexample_finger_early_hit_target',
                            replace(base_g, grasp_width_m=0.024, pregrasp_opening_m=0.044, label='counterexample:finger_narrow'),
                        ),
                    ):
                        p_bad = planner.plan(q_home, g_bad, sc.base_pose, validator=static_val, scene_body_poses={}, check_closing_sweep=False)
                        if p_bad.valid:
                            ex_b = _execute_physx_audited(runtime, cond, g_bad, p_bad, run_label=f'{cond.case_id}:{ce_tag}', source_tag='deliberate_collision_counterexample')
                            case_physx[ce_tag] = ex_b
                            ca = ex_b.get('contact_audit', {})
                            print(
                                f"    [PHYSX {ce_tag:34s}] {'PASS' if ex_b['success'] else 'FAIL'} ({ex_b['failure_stage']}:{ex_b['reason']}) "
                                f"| appDrift={ex_b.get('approach_target_drift_mm')}mm unexp={ca.get('any_unexpected_contact')}({ca.get('unexpected_counts')}) fApp={ca.get('finger_target_during_approach_steps')}",
                                flush=True,
                            )

            elif cond.case_id == 'C02_shelf_simple_box':
                _run_pick('A_1v', picks_1v.get('centered_analytical'), 'online_A_1v')
                _run_pick('C_1v', picks_1v.get('offcenter_analytical'), 'online_C_1v')

            elif cond.case_id == 'C03_table_pudding_long_x':
                _run_pick('A_1v', picks_1v.get('centered_analytical'), 'online_A_1v')
                _run_pick('C_1v', picks_1v.get('offcenter_analytical'), 'online_C_1v')
                _run_pick('A_2v', picks_2v.get('centered_analytical'), 'online_A_2v')
                _run_pick('C_2v', picks_2v.get('offcenter_analytical'), 'online_C_2v')

            elif cond.case_id == 'C04_shelf_pudding_long_x':
                _run_pick('A_1v', picks_1v.get('centered_analytical'), 'online_A_1v')
                _run_pick('C_1v', picks_1v.get('offcenter_analytical'), 'online_C_1v')
                _run_pick('A_2v', picks_2v.get('centered_analytical'), 'online_A_2v')
                _run_pick('C_2v', picks_2v.get('offcenter_analytical'), 'online_C_2v')
                _run_pick('C_2v_repeat', picks_2v.get('offcenter_analytical'), 'online_C_2v_repeat')
                if picks_2v.get('offcenter_analytical') is not None:
                    pk4 = picks_2v['offcenter_analytical']
                    c04_empty_pick_cache = (pk4.adapted.grasp, pk4.plan)

            elif cond.pose_group in ('mug_handle_side', 'mug_handle_back'):
                # 在线算法 A / C 均记录结果（预期 0 候选）；离线手选存在性探针严格单独分栏执行！
                _run_pick('A_2v', picks_2v.get('centered_analytical'), 'online_A_2v')
                _run_pick('C_2v', picks_2v.get('offcenter_analytical'), 'online_C_2v')
                _, _, yaw_mug = sc.active_objects[sc.target_object]
                probes = build_mug_manual_existence_probes(
                    gt_pos, yaw_mug,
                    include_hole_counterexample=(cond.case_id == 'C05_table_mug_handle_side'),
                )
                T_mug = pose_matrix(gt_pos, gt_quat)
                for prb in probes:
                    pid = prb['probe_id']
                    g_prb = prb['grasp']
                    v2_p = evaluate_candidate_compound_geom(
                        g_prb, target_spec=t_spec, target_pos_w=gt_pos, target_quat_wxyz=gt_quat,
                        neighbor_specs_and_poses=[], static_box_specs=runtime.scene.cfg.static_box_specs(),
                    )
                    p_prb = planner.plan(
                        q_home, g_prb, sc.base_pose,
                        validator=static_val, scene_body_poses={},
                        target_object_spec=t_spec, target_world_pose=T_mug,
                        check_closing_sweep=(not prb['bypass_planner_collision']),
                    )
                    if not p_prb.valid:
                        case_physx[f'manual_{pid}'] = dict(
                            executed=False, source_tag='offline_manual_existence_probe',
                            family=prb['family'], note=prb['note'],
                            plan_valid=False, plan_reason=p_prb.reason,
                            v2_ok=bool(v2_p.geom_eval_v2_ok), v2_reasons=list(v2_p.geom_eval_v2_reasons),
                        )
                        print(f'    [MANUAL {pid:33s}] PLAN_FAIL ({p_prb.reason})', flush=True)
                        continue
                    ex_m = _execute_physx_audited(
                        runtime, cond, g_prb, p_prb,
                        run_label=f'{cond.case_id}:manual_{pid}',
                        source_tag='offline_manual_existence_probe',
                    )
                    ex_m['family'] = prb['family']
                    ex_m['note'] = prb['note']
                    ex_m['v2_ok'] = bool(v2_p.geom_eval_v2_ok)
                    ex_m['v2_reasons'] = list(v2_p.geom_eval_v2_reasons)
                    case_physx[f'manual_{pid}'] = ex_m
                    ca = ex_m.get('contact_audit', {})
                    print(
                        f"    [MANUAL {pid:33s}] {'PASS' if ex_m['success'] else 'FAIL'} ({ex_m['failure_stage']}:{ex_m['reason']}) "
                        f"| gap={ex_m.get('opening_gap_mm')}mm (L5>=0.06:{ex_m.get('legacy_l5_opening_ge_006')}) "
                        f"dz={ex_m.get('lift_dz_cm')}cm extM={ex_m.get('ext_end_clearance_mesh_mm')}mm unexp={ca.get('any_unexpected_contact')}({ca.get('unexpected_counts')})",
                        flush=True,
                    )

            elif cond.case_id == 'C09_shelf_pudding_sight_neighbor':
                _run_pick('A_2v', picks_2v.get('centered_analytical'), 'online_A_2v')
                _run_pick('C_2v', picks_2v.get('offcenter_analytical'), 'online_C_2v')
                if c04_empty_pick_cache is not None:
                    g4, p4 = c04_empty_pick_cache
                    ex_o = _execute_physx_audited(
                        runtime, cond, g4, p4,
                        run_label=f'{cond.case_id}:C04_orig_traj_check',
                        source_tag='intervention_orig_traj_verification',
                    )
                    case_physx['C04_orig_traj_check'] = ex_o
                    ca = ex_o.get('contact_audit', {})
                    print(
                        f"    [INTERV C04_orig_traj_on_C09        ] {'PASS' if ex_o['success'] else 'FAIL'} "
                        f"| drift={ex_o.get('obstacle_max_drift_mm')}mm unexp={ca.get('any_unexpected_contact')}({ca.get('unexpected_counts')})",
                        flush=True,
                    )

            elif cond.case_id == 'C10_shelf_pudding_corridor_neighbor':
                _run_pick('A_2v', picks_2v.get('centered_analytical'), 'online_A_2v')
                _run_pick('C_2v', picks_2v.get('offcenter_analytical'), 'online_C_2v')
                if c04_empty_pick_cache is not None:
                    g4, p4 = c04_empty_pick_cache
                    ex_o = _execute_physx_audited(
                        runtime, cond, g4, p4,
                        run_label=f'{cond.case_id}:C04_orig_traj_counterexample',
                        source_tag='intervention_orig_traj_collision_counterexample',
                    )
                    case_physx['C04_orig_traj_counterexample'] = ex_o
                    ca = ex_o.get('contact_audit', {})
                    print(
                        f"    [INTERV C04_orig_traj_on_C10        ] {'PASS' if ex_o['success'] else 'FAIL'} "
                        f"| drift={ex_o.get('obstacle_max_drift_mm')}mm unexp={ca.get('any_unexpected_contact')}({ca.get('unexpected_counts')})",
                        flush=True,
                    )

            physx_results[cond.case_id] = case_physx

        out_json = out_dir / f'physx_batch1_{args.scene_group}.json'
        out_json.write_text(
            json.dumps(
                dict(
                    timestamp=datetime.now().isoformat(timespec='seconds'),
                    scene_group=args.scene_group,
                    scene_name=scene_name,
                    device=args.device,
                    contact_speed_rad_s=0.35,
                    mug_physx_collider_summary=mug_collider_summary,
                    physx_results=physx_results,
                ),
                indent=2,
                ensure_ascii=False,
            ) + '\n',
            encoding='utf-8',
        )
        print(f'\n[DONE] Saved -> {out_json}', flush=True)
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
