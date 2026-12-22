"""任务 2A 完整基准验证：cuRobo vs 自研规划器（同候选同初态、绕障对照、RM4D/TCP/多分支IK/硬限位离线审计、耗时与显存）。

运行方式（使用项目内部 third_party/curobo 源码，单 GPU RTX 2060）：
    PYTHONPATH="$PWD/third_party/curobo:$PWD" \
    "$HOME/miniconda3/envs/env_curobo/bin/python" -B \
    launch/experiments/exp05_curobo/run_task2a_curobo_benchmark.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_YAW_HANDLE_BACK_POS_X_DEG,
    MUG_YAW_HANDLE_SIDE_POS_Y_DEG,
    build_mug_manual_existence_probes,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.perception.observation_replay import (
    build_fusion_and_obs_from_replay,
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
from mobile_manipulator.planning.curobo_grasp_planner import (
    CuRoboGraspPlanner,
    compute_trajectory_comfort_metrics,
)
from mobile_manipulator.planning.curobo_xarm6_model import (
    assert_project_local_curobo,
    get_joint_limits_rad,
)
from mobile_manipulator.tasks.grasp_executor_6dof import (
    FastConstrainedIK,
    GraspPlanner6D,
    GraspPose6D,
    UsdCollisionValidator,
    build_observed_box_shape,
)


DATASET_DIR = ROOT / 'generated' / 'experiments' / 'exp04_batch1_diag' / 'obs_replay_v1'
OUT_DIR = ROOT / 'generated' / 'experiments' / 'exp05_curobo'


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('ComfortRM4D .npz not found')
    return cands[0]


def _query_nvidia_smi_mb() -> dict[str, int]:
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total', '--format=csv,noheader,nounits'],
            text=True,
        ).strip().splitlines()[0]
        used, free, total = [int(x.strip()) for x in out.split(',')]
        return {'used_mib': used, 'free_mib': free, 'total_mib': total}
    except Exception:
        return {'used_mib': -1, 'free_mib': -1, 'total_mib': -1}


def _self_plan_segments(q_start: np.ndarray, plan) -> dict[str, np.ndarray]:
    """将自研 GraspPlanner6D 的航点轨迹展开为与 cuRobo 同口径的稠密分段字典，便于公平计算总行程与腕部绕转。"""
    segs: dict[str, np.ndarray] = {}
    if plan.q_grasp is None:
        return segs
    q0 = np.asarray(q_start, dtype=np.float64)
    q_tr = np.asarray(plan.q_transit, dtype=np.float64)
    q_pre = np.asarray(plan.q_pregrasp, dtype=np.float64)
    q_g = np.asarray(plan.q_grasp, dtype=np.float64)
    segs['unfold_from_home'] = np.linspace(q0, q_tr, 15)
    segs['free_to_pregrasp'] = np.linspace(q_tr, q_pre, 20)
    segs['approach_linear'] = np.linspace(q_pre, q_g, 12)
    if plan.q_micro_lift is not None:
        q_ml = np.asarray(plan.q_micro_lift, dtype=np.float64)
        segs['micro_lift'] = np.linspace(q_g, q_ml, 8)
        prev = q_ml
        if plan.q_extract_waypoints:
            ext_pts = [prev] + [np.asarray(w, dtype=np.float64) for w in plan.q_extract_waypoints]
            segs['shelf_extract'] = np.vstack([
                np.linspace(ext_pts[i], ext_pts[i + 1], 6) for i in range(len(ext_pts) - 1)
            ])
            prev = ext_pts[-1]
        if plan.q_lift is not None:
            segs['post_lift'] = np.linspace(prev, np.asarray(plan.q_lift, dtype=np.float64), 10)
    elif plan.q_lift is not None:
        segs['post_lift'] = np.linspace(q_g, np.asarray(plan.q_lift, dtype=np.float64), 12)
    return segs


def _resolve_online_held_proxy(obs):
    if obs.est_geometry is not None and obs.est_geometry.valid:
        return (
            obs.est_geometry.to_estimated_spec('estimated_target'),
            obs.est_geometry.world_pose_matrix(),
            'est_geometry',
        )
    spec, T, meta = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=obs.floor_z_m)
    return spec, T, str(meta.get('source', 'none_unchecked'))


def _summarize_self_plan(q_start: np.ndarray, plan, plan_ms: float, comfort_lims: np.ndarray) -> dict[str, Any]:
    segs = _self_plan_segments(q_start, plan)
    cm = compute_trajectory_comfort_metrics(segs, comfort_lims, exclude_unfold_from_comfort_check=True) if segs else {}
    if plan.valid:
        stage = 'PASS'
    elif plan.q_grasp is None:
        stage = 'L2_ik'
    elif plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
        stage = 'L3_transit_pregrasp'
    else:
        stage = 'L4_approach_or_extract'
    return dict(
        valid=bool(plan.valid),
        failure_stage=stage,
        reason=str(plan.reason),
        flipped_180=bool(plan.flipped_180),
        tcp_pos_err_mm=round(float(plan.tcp_pos_err_m) * 1000.0, 2),
        tcp_rot_err_deg=round(float(plan.tcp_rot_err_deg), 2),
        pregrasp_min_clr_mm=(
            round(float(plan.pregrasp_validation.min_external_clearance_m) * 1000.0, 2)
            if plan.pregrasp_validation is not None else None
        ),
        approach_min_clr_mm=(
            round(float(plan.approach_validation.min_external_clearance_m) * 1000.0, 2)
            if plan.approach_validation is not None else None
        ),
        extract_min_clr_mm=(
            round(float(plan.extract_validation.min_external_clearance_m) * 1000.0, 2)
            if plan.extract_validation is not None else None
        ),
        held_object_checked=bool(plan.held_object_checked),
        held_object_proxy_source=str(plan.held_object_proxy_source),
        plan_ms=round(float(plan_ms), 2),
        comfort_metrics=cm,
    )


def _summarize_curobo_plan(res) -> dict[str, Any]:
    return dict(
        curobo_success=bool(res.curobo_success),
        independent_audit_valid=bool(res.independent_audit_valid),
        valid=bool(res.valid),
        failure_stage=str(res.failure_stage),
        reason=str(res.reason),
        flipped_180=bool(res.flipped_180),
        used_home_unfold=bool(res.used_home_unfold),
        tcp_pos_err_mm=round(float(res.tcp_pos_err_m) * 1000.0, 2),
        tcp_rot_err_deg=round(float(res.tcp_rot_err_deg), 2),
        pregrasp_min_clr_mm=(
            round(float(res.pregrasp_validation.min_external_clearance_m) * 1000.0, 2)
            if res.pregrasp_validation is not None else None
        ),
        approach_min_clr_mm=(
            round(float(res.approach_validation.min_external_clearance_m) * 1000.0, 2)
            if res.approach_validation is not None else None
        ),
        extract_min_clr_mm=(
            round(float(res.extract_validation.min_external_clearance_m) * 1000.0, 2)
            if res.extract_validation is not None else None
        ),
        held_object_checked=bool(res.held_object_checked),
        held_object_proxy_source=str(res.held_object_proxy_source),
        curobo_stage_status=dict(res.curobo_stage_status),
        timings_ms=dict(res.timings_ms),
        comfort_metrics=dict(res.comfort_metrics),
    )


def run_part_a_same_candidate_comparison(
    cu_planner: CuRoboGraspPlanner,
    rm4d: ComfortRM4D,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """2A.4 & 2A.6: 同候选、同初态、同碰撞代理对照（覆盖 C01/C02, C03/C04, C09/C10 及离线 C05-08 杯沿探针）。"""
    print('\n' + '=' * 78)
    print('PART A: Same-Candidate / Same-Initial-State Comparison (Self vs cuRobo)')
    print('=' * 78)
    comfort_lims = get_joint_limits_rad('comfort')
    adapter = GripperFrameAdapter()
    gen_c = make_grasp_generator('offcenter_analytical')
    saved_trajs: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    # 1) 在线回放案例对照：选出具有代表性的候选（含正对照、窄掌隙居中解、安全偏心解、视线遮挡与通道阻塞）
    case_specs = [
        ('C01_table_simple_box', 1, 'online_C', 3),
        ('C02_shelf_simple_box', 1, 'online_C', 3),
        ('C03_table_pudding_long_x', 2, 'online_C_narrow_and_offcenter', 3),
        ('C04_shelf_pudding_long_x', 2, 'online_C_narrow_and_offcenter', 3),
        ('C09_shelf_pudding_sight_neighbor', 2, 'online_C', 2),
        ('C10_shelf_pudding_corridor_neighbor', 2, 'online_C_corridor_check', 2),
    ]

    c04_safe_grasp_cache: GraspPose6D | None = None
    c04_safe_flips: tuple[bool, ...] = (False, True)

    for case_id, n_views, tag, max_cands in case_specs:
        online_case = load_online_observation_case(DATASET_DIR / case_id, max_views=n_views)
        built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
        obs = built['obs']
        val = built['online_validator']
        self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
        t_spec, t_T, t_src = _resolve_online_held_proxy(obs)

        props = gen_c.generate(obs)
        selected_items: list[tuple[str, GraspPose6D, tuple[bool, ...], dict[str, Any]]] = []

        if tag == 'online_C_corridor_check':
            # C10 在线 Stage 2 已拦截全部 18 个 C 候选；额外测试将 C04 安全候选放入 C10 通道作为强制碰撞拦截负对照
            if c04_safe_grasp_cache is not None:
                selected_items.append((
                    'C04_safe_in_C10_corridor_neg',
                    c04_safe_grasp_cache,
                    c04_safe_flips,
                    {'note': 'C04_safe_grasp_placed_into_C10_corridor_must_be_rejected'},
                ))
            # 再取 1 个 Stage 2 被 closing_hits_obstacle 拦下的原始候选直接喂给规划器检验双规划器碰撞拦截
            for prop in props[:1]:
                ad = adapter.adapt(prop, obs, planner=self_planner)
                if ad.adapted_ok and ad.l1_ok and ad.grasp is not None:
                    selected_items.append((
                        f'{prop.candidate_id}_bypass_stage2_neg',
                        ad.grasp,
                        (False, True),
                        {'note': 'C10_raw_cand_bypassing_stage2_must_be_rejected_by_planner'},
                    ))
        else:
            # 筛选 L1 + Stage 2 通过的候选，对 C03/C04 刻意同时纳入 rank-1（窄掌隙居中）与偏心安全解
            stage2_ok = []
            for prop in props:
                ad = adapter.adapt(prop, obs, planner=self_planner)
                if not (ad.adapted_ok and ad.l1_ok and ad.grasp is not None):
                    continue
                fls = tuple(prop.metadata.get('allowed_flips', (False, True)))
                ca = check_adapted_grasp_online_collisions(ad.grasp, obs, allowed_flips=fls)
                if not ca['ok']:
                    continue
                stage2_ok.append((float(prop.raw_quality_score or 0.0), prop, ad.grasp, tuple(ca['allowed_flips']), ca))
            stage2_ok.sort(key=lambda x: -x[0])

            if tag == 'online_C_narrow_and_offcenter':
                # 取第 1 个（居中窄掌隙）+ 前 2 个 front_offset 偏心安全解
                picked = []
                if stage2_ok:
                    picked.append(stage2_ok[0])
                for item in stage2_ok[1:]:
                    if item[1].metadata.get('grasp_mode') == 'front_offset' and len(picked) < max_cands:
                        picked.append(item)
                for _, prop, g, fls, ca in picked:
                    selected_items.append((prop.candidate_id, g, fls, {
                        'grasp_mode': prop.metadata.get('grasp_mode'),
                        'palm_gap_mm': ca.get('palm_gap_mm'),
                    }))
                    if case_id == 'C04_shelf_pudding_long_x' and prop.metadata.get('grasp_mode') == 'front_offset' and c04_safe_grasp_cache is None:
                        c04_safe_grasp_cache = g
                        c04_safe_flips = fls
            else:
                for _, prop, g, fls, ca in stage2_ok[:max_cands]:
                    selected_items.append((prop.candidate_id, g, fls, {
                        'grasp_mode': prop.metadata.get('grasp_mode'),
                        'palm_gap_mm': ca.get('palm_gap_mm'),
                    }))

        # 对每个入选候选同时测试 q_start_canon (q_home) 与 SV_front_mid（已在舒适限位内）
        q_starts = [('q_home', online_case.q_start_canon)]
        if case_id in ('C02_shelf_simple_box', 'C04_shelf_pudding_long_x'):
            q_starts.append(('SV_front_mid', online_case.views[0].q_view_actual))

        for start_label, q_start in q_starts:
            for ci, (cid, grasp, fls, extra_md) in enumerate(selected_items):
                if start_label == 'SV_front_mid' and ci > 0:
                    continue  # SV_front_mid 只测每组首候选避免冗余
                t0 = time.perf_counter()
                s_plan = self_planner.plan(
                    q_start, grasp, online_case.base_pose_w,
                    validator=val, scene_body_poses={},
                    target_object_spec=t_spec, target_world_pose=t_T,
                    allowed_flips=fls,
                    held_object_proxy_source=t_src,
                    require_held_object_check=True,
                    check_closing_sweep=True,
                )
                s_ms = (time.perf_counter() - t0) * 1000.0

                c_res = cu_planner.plan_grasp(
                    q_start, grasp, online_case.base_pose_w,
                    validator=val, scene_body_poses={},
                    target_object_spec=t_spec, target_world_pose=t_T,
                    allowed_flips=fls,
                    held_object_proxy_source=t_src,
                    require_held_object_check=True,
                    check_closing_sweep=True,
                    include_target_in_pregrasp_scene=(case_id != 'C10_shelf_pudding_corridor_neighbor'),
                )

                s_sum = _summarize_self_plan(q_start, s_plan, s_ms, comfort_lims)
                c_sum = _summarize_curobo_plan(c_res)
                row = dict(
                    category='online_replay',
                    case_id=case_id,
                    n_views=n_views,
                    start_label=start_label,
                    candidate_id=cid,
                    meta=extra_md,
                    self_planner=s_sum,
                    curobo_planner=c_sum,
                )
                rows.append(row)
                print(
                    f"  {case_id:36s} [{start_label:12s}] {cid:28s} | "
                    f"Self={str(s_sum['valid']):5s} ({s_sum['failure_stage']:20s} {s_sum['plan_ms']:6.1f}ms) | "
                    f"cuRobo={str(c_sum['valid']):5s} [raw={c_sum['curobo_success']} aud={c_sum['independent_audit_valid']}] "
                    f"({c_sum['failure_stage']:20s} {c_sum['timings_ms'].get('curobo_ms', 0):6.1f}+{c_sum['timings_ms'].get('audit_ms', 0):5.1f}ms)"
                )

                if c_res.valid and start_label == 'q_home' and ci <= 1:
                    saved_trajs[f'{case_id}__{cid}'] = {
                        'case_id': case_id,
                        'candidate_id': cid,
                        'base_pose_w': list(online_case.base_pose_w),
                        'grasp': {
                            'grasp_center_w': list(grasp.grasp_center_w),
                            'approach_dir_w': list(grasp.approach_dir_w),
                            'closing_axis_w': list(grasp.closing_axis_w),
                            'grasp_width_m': grasp.grasp_width_m,
                            'pregrasp_opening_m': grasp.resolved_pregrasp_opening_m(),
                            'tcp_offset_z_m': grasp.tcp_offset_z_m,
                            'extract_clear_x_m': grasp.extract_clear_x_m,
                        },
                        'segments': {k: v.tolist() for k, v in c_res.segments.items()},
                    }

    # 2) 离线存在性探针：025_mug 斜向杯沿夹持（C05–C08，严格标为 OFFLINE_EXISTENCE_PROBE，检验持物抽出适配）
    print('\n--- Offline Existence Probes (025_mug rim pinch, C05-C08, NOT online algorithm score) ---')
    for case_id, yaw_deg in (
        ('C05_table_mug_handle_side', MUG_YAW_HANDLE_SIDE_POS_Y_DEG),
        ('C06_shelf_mug_handle_side', MUG_YAW_HANDLE_SIDE_POS_Y_DEG),
        ('C07_table_mug_handle_back', MUG_YAW_HANDLE_BACK_POS_X_DEG),
        ('C08_shelf_mug_handle_back', MUG_YAW_HANDLE_BACK_POS_X_DEG),
    ):
        online_case = load_online_observation_case(DATASET_DIR / case_id, max_views=2)
        offline_gt = load_offline_gt_case(DATASET_DIR / case_id)
        built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
        obs = built['obs']
        val = built['online_validator']
        self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
        # 持物代理采用纯在线观测点云 AABB（与外部点云/VGN 路径同口径！）
        t_spec, t_T, t_src = build_online_held_proxy_from_points(obs.target_points_w, floor_z_m=online_case.floor_z_m)
        probes = build_mug_manual_existence_probes(offline_gt.gt_target_pos, yaw_deg)
        rim_probe = next(p for p in probes if p['probe_id'] == 'mug_front_rim_pinch')
        grasp = rim_probe['grasp']

        t0 = time.perf_counter()
        s_plan = self_planner.plan(
            online_case.q_start_canon, grasp, online_case.base_pose_w,
            validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            held_object_proxy_source=str(t_src.get('source', 'observed_target_pointcloud_aabb')),
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        s_ms = (time.perf_counter() - t0) * 1000.0

        c_res = cu_planner.plan_grasp(
            online_case.q_start_canon, grasp, online_case.base_pose_w,
            validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            held_object_proxy_source=str(t_src.get('source', 'observed_target_pointcloud_aabb')),
            require_held_object_check=True,
            check_closing_sweep=True,
            include_target_in_pregrasp_scene=False,
        )
        s_sum = _summarize_self_plan(online_case.q_start_canon, s_plan, s_ms, comfort_lims)
        c_sum = _summarize_curobo_plan(c_res)
        rows.append(dict(
            category='offline_mug_rim_existence_probe',
            case_id=case_id,
            n_views=2,
            start_label='q_home',
            candidate_id='mug_front_rim_pinch',
            meta={'note': 'OFFLINE_EXISTENCE_PROBE_ONLY'},
            self_planner=s_sum,
            curobo_planner=c_sum,
        ))
        print(
            f"  [PROBE] {case_id:28s} mug_front_rim_pinch          | "
            f"Self={str(s_sum['valid']):5s} ({s_sum['failure_stage']:16s} {s_sum['plan_ms']:6.1f}ms) | "
            f"cuRobo={str(c_sum['valid']):5s} [raw={c_sum['curobo_success']} aud={c_sum['independent_audit_valid']}] "
            f"({c_sum['failure_stage']:18s} {c_sum['timings_ms'].get('curobo_ms', 0):6.1f}ms)"
        )

    return rows, saved_trajs


def run_part_b_detour_control(
    cu_planner: CuRoboGraspPlanner,
    rm4d: ComfortRM4D,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """2A.3: 最小绕障对照（直连受阻但存在安全绕行路径，验证 cuRobo PRM + TrajOpt 绕障能力）。"""
    print('\n' + '=' * 78)
    print('PART B: Minimal Detour Control (Direct Path Blocked, Detour Feasible)')
    print('=' * 78)
    comfort_lims = get_joint_limits_rad('comfort')
    online_case = load_online_observation_case(DATASET_DIR / 'C02_shelf_simple_box', max_views=1)
    built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
    obs = built['obs']
    t_spec, t_T, t_src = _resolve_online_held_proxy(obs)
    self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
    adapter = GripperFrameAdapter()
    gen_c = make_grasp_generator('offcenter_analytical')
    props = gen_c.generate(obs)
    # 选取 C02 上已验证可行的正前/微斜抓姿
    base_grasp = None
    base_flips = (False, True)
    for prop in props:
        ad = adapter.adapt(prop, obs, planner=self_planner)
        if ad.adapted_ok and ad.l1_ok and ad.grasp is not None:
            ca = check_adapted_grasp_online_collisions(ad.grasp, obs)
            if ca['ok']:
                p_chk = self_planner.plan(
                    online_case.q_start_canon, ad.grasp, online_case.base_pose_w,
                    validator=built['online_validator'], scene_body_poses={},
                    target_object_spec=t_spec, target_world_pose=t_T,
                    allowed_flips=tuple(ca['allowed_flips']),
                )
                if p_chk.valid:
                    base_grasp = ad.grasp
                    base_flips = tuple(ca['allowed_flips'])
                    break
    assert base_grasp is not None

    # 构造 2 个精确控制的绕障用例：
    # Detour 1: 在货架入口正前方低中空加一块悬挂立柱/挡块 (x in [0.73, 0.80], y in [-0.05, +0.05], z in [0.58, 0.72])
    #   位于 q_transit -> q_pregrasp 的正中直连走廊，但从左侧或右侧/上方可绕过进入 pregrasp！
    #   目标物位于 x=1.05, y=0.00，选一个略偏右侧 (y=-0.02, az=-25°) 或正前微抬进入的抓姿，确保 pregrasp 与 extract 均远离该挡块！
    # Detour 2: 从左侧高观测位 SV_left_oblique (q1=+54.4°) 出发去抓右侧略偏的简单盒，中间横置一块高隔板
    #   (x in [0.68, 0.78], y in [+0.05, +0.18], z in [0.55, 0.82]) 挡住直线关节插值，而绕低/绕前/绕右完全无碰！
    detour_cases = [
        dict(
            detour_id='D01_mid_air_post_from_SV_left',
            description='从左侧观察姿态出发前往 C02 预抓取位，中前方 (x=0.72..0.78, y=+0.08..+0.18, z=0.56..0.80) 存在悬空障碍阻断直连过渡',
            q_start=np.deg2rad([48.0, -25.0, -55.0, -15.0, 50.0, 20.0]),
            extra_obs=[
                build_observed_box_shape('detour_mid_post', (0.72, 0.08, 0.56), (0.78, 0.18, 0.80)),
            ],
            grasp=base_grasp,
            flips=base_flips,
        ),
        dict(
            detour_id='D02_center_transit_pillar_from_home',
            description='从 q_home 出发前往 C02 侧斜预抓取位（左侧入架），中前方 (x=0.66..0.73, y=-0.04..+0.08, z=0.62..0.82) 挡柱阻断自研固定 q_transit 路径',
            q_start=online_case.q_start_canon.copy(),
            extra_obs=[
                build_observed_box_shape('detour_transit_pillar', (0.66, -0.04, 0.62), (0.73, 0.08, 0.82)),
            ],
            # 选一个从右侧绕入 (-Y -> +X) 的抓姿，使 pregrasp 在 y < -0.08 远离挡柱，但 q_transit->q_pregrasp 直线撞柱
            grasp=GraspPose6D(
                grasp_center_w=base_grasp.grasp_center_w,
                approach_dir_w=(0.7660, 0.4423, -0.4695),  # pitch=62°, az=+30° (从 -Y 侧斜入架)
                closing_axis_w=(-0.5000, 0.8660, 0.0),
                grasp_width_m=base_grasp.grasp_width_m,
                label='detour_D02_oblique',
                pregrasp_opening_m=base_grasp.resolved_pregrasp_opening_m(),
                pregrasp_backoff_m=0.075,
                tcp_offset_z_m=base_grasp.tcp_offset_z_m,
                retract_mode='shelf_extract',
                micro_lift_m=0.04,
                shelf_front_edge_x=0.90,
                extract_clear_x_m=base_grasp.extract_clear_x_m,
                extract_step_m=0.03,
                post_extract_lift_m=0.12,
            ),
            flips=(False, True),
        ),
        dict(
            detour_id='D03_upper_bar_blocking_q_transit',
            description='从 q_home 出发前往 C02 正前抓姿，正上方横梁 (x=0.52..0.66, y=-0.20..+0.20, z=0.72..0.84) 挡住自研固定高肘 q_transit，需压低肘部绕过',
            q_start=online_case.q_start_canon.copy(),
            extra_obs=[
                build_observed_box_shape('detour_upper_bar', (0.52, -0.20, 0.72), (0.66, 0.20, 0.84)),
            ],
            grasp=base_grasp,
            flips=base_flips,
        ),
    ]

    out_rows: list[dict[str, Any]] = []
    saved_detour_trajs: dict[str, Any] = {}
    for dc in detour_cases:
        val_d = UsdCollisionValidator.from_observed_scene(
            online_case.static_fixture_shapes,
            [*built['obs_shapes'], *dc['extra_obs']],
        )
        t0 = time.perf_counter()
        s_plan = self_planner.plan(
            dc['q_start'], dc['grasp'], online_case.base_pose_w,
            validator=val_d, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=dc['flips'],
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        s_ms = (time.perf_counter() - t0) * 1000.0

        c_res = cu_planner.plan_grasp(
            dc['q_start'], dc['grasp'], online_case.base_pose_w,
            validator=val_d, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=dc['flips'],
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
            max_free_attempts=6,
            enable_graph_attempt=1,
            include_target_in_pregrasp_scene=True,
        )
        s_sum = _summarize_self_plan(dc['q_start'], s_plan, s_ms, comfort_lims)
        c_sum = _summarize_curobo_plan(c_res)
        out_rows.append(dict(
            detour_id=dc['detour_id'],
            description=dc['description'],
            extra_obstacles=[{'path': x['path'], 'min': x['local_min'], 'max': x['local_max']} for x in dc['extra_obs']],
            self_planner=s_sum,
            curobo_planner=c_sum,
        ))
        print(
            f"  {dc['detour_id']:36s} | Self={str(s_sum['valid']):5s} ({s_sum['failure_stage']}: {s_sum['reason'][:36]}) | "
            f"cuRobo={str(c_sum['valid']):5s} [raw={c_sum['curobo_success']} aud={c_sum['independent_audit_valid']}] "
            f"({c_sum['failure_stage']}, {c_sum['timings_ms'].get('curobo_ms',0):.1f}ms, travel={c_sum['comfort_metrics'].get('total_travel_rad',0):.2f}rad)"
        )
        if c_res.valid:
            saved_detour_trajs[dc['detour_id']] = {
                'detour_id': dc['detour_id'],
                'base_pose_w': list(online_case.base_pose_w),
                'segments': {k: v.tolist() for k, v in c_res.segments.items()},
            }
    return out_rows, saved_detour_trajs


def run_part_c_rm4d_ik_limits_audit(
    cu_planner: CuRoboGraspPlanner,
    rm4d: ComfortRM4D,
) -> dict[str, Any]:
    """2A.5 & 2A.7: 拆开 RM4D 过滤/排序、TCP 142-155 mm 等效偏移、方位扇区、Top-K 截断、单/多 IK 分支与原始硬件限位（仅离线诊断）。"""
    print('\n' + '=' * 78)
    print('PART C: RM4D / TCP Offset / Top-K / Multi-IK Branch / Raw-HW Limits Audit')
    print('=' * 78)

    # 1) 在 obs_replay_v1 真实回放候选池上，严格隔离 RM4D 过滤、TCP 补偿、方位扇区与 Top-K 截断
    gen_c = make_grasp_generator('offcenter_analytical')
    adapter = GripperFrameAdapter()
    replay_audit_cases = [
        ('C01_table_simple_box', 1),
        ('C02_shelf_simple_box', 1),
        ('C03_table_pudding_long_x', 1),
        ('C03_table_pudding_long_x', 2),
        ('C04_shelf_pudding_long_x', 1),
        ('C04_shelf_pudding_long_x', 2),
        ('C09_shelf_pudding_sight_neighbor', 2),
    ]

    rm4d_ablation_modes = (
        'M1_orig_rm4d_filter_K16',
        'M2_tcp_comp_rm4d_filter_K16',
        'M3_no_sector_rm4d_filter_K16',
        'M4_rm4d_rank_only_K16',
        'M5_no_rm4d_raw_K16',
        'M6_full_pool_all',
    )
    mode_totals = {m: {'cases_with_feas': 0, 'total_feas': 0, 'total_calls': 0, 'lost_last_solution_cases': []} for m in rm4d_ablation_modes}
    per_case_rm4d = []

    for case_id, n_views in replay_audit_cases:
        online_case = load_online_observation_case(DATASET_DIR / case_id, max_views=n_views)
        built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
        obs = built['obs']
        val = built['online_validator']
        self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
        t_spec, t_T, t_src = _resolve_online_held_proxy(obs)

        bx = np.array([[float(obs.base_pose_w[0])]], dtype=np.float64)
        by = np.array([[float(obs.base_pose_w[1])]], dtype=np.float64)
        byaw = float(obs.base_pose_w[2])

        props = gen_c.generate(obs)
        # 收集所有通过 L1 + Stage 2 的完整候选池，并对每个候选一次性跑全量精确规划建立“池内真实可行全集”
        pool = []
        for prop in props:
            ad = adapter.adapt(prop, obs, planner=self_planner)
            if not (ad.adapted_ok and ad.l1_ok and ad.grasp is not None):
                continue
            fls = tuple(prop.metadata.get('allowed_flips', (False, True)))
            ca = check_adapted_grasp_online_collisions(ad.grasp, obs, allowed_flips=fls)
            if not ca['ok']:
                continue
            g = ad.grasp
            gc = np.asarray(g.grasp_center_w, dtype=np.float64)
            app = np.asarray(g.approach_dir_w, dtype=np.float64)
            app /= max(float(np.linalg.norm(app)), 1e-9)
            # 三种 RM4D 查询口径
            rm_direct = float(rm4d.query_base_scores(gc, app, bx, by, base_yaw=byaw, mode='comfort', apply_q1_limit=True)[0, 0])
            gc_eq = gc + (0.155 - float(g.tcp_offset_z_m)) * app
            rm_tcp_comp = float(rm4d.query_base_scores(gc_eq, app, bx, by, base_yaw=byaw, mode='comfort', apply_q1_limit=True)[0, 0])
            rm_no_sector = float(rm4d.query_base_scores(gc, app, bx, by, base_yaw=byaw, mode='comfort', apply_q1_limit=False)[0, 0])

            plan = self_planner.plan(
                online_case.q_start_canon, g, online_case.base_pose_w,
                validator=val, scene_body_poses={},
                target_object_spec=t_spec, target_world_pose=t_T,
                allowed_flips=tuple(ca['allowed_flips']),
                held_object_proxy_source=t_src,
                require_held_object_check=True,
                check_closing_sweep=True,
            )
            pool.append(dict(
                cid=prop.candidate_id,
                raw_score=float(prop.raw_quality_score or 0.0),
                tcp_z_mm=round(float(g.tcp_offset_z_m) * 1000.0, 2),
                rm_direct=rm_direct,
                rm_tcp_comp=rm_tcp_comp,
                rm_no_sector=rm_no_sector,
                feasible=bool(plan.valid),
            ))

        oracle_feas = sum(1 for x in pool if x['feasible'])
        case_rec = {'case': f'{case_id}_{n_views}v', 'pool_size': len(pool), 'oracle_feasible': oracle_feas, 'modes': {}}
        for m in rm4d_ablation_modes:
            if m == 'M1_orig_rm4d_filter_K16':
                sub = sorted([x for x in pool if x['rm_direct'] > 0.05], key=lambda x: -x['raw_score'])[:16]
            elif m == 'M2_tcp_comp_rm4d_filter_K16':
                sub = sorted([x for x in pool if x['rm_tcp_comp'] > 0.05], key=lambda x: -x['raw_score'])[:16]
            elif m == 'M3_no_sector_rm4d_filter_K16':
                sub = sorted([x for x in pool if x['rm_no_sector'] > 0.05], key=lambda x: -x['raw_score'])[:16]
            elif m == 'M4_rm4d_rank_only_K16':
                sub = sorted(pool, key=lambda x: (-x['rm_direct'], -x['raw_score']))[:16]
            elif m == 'M5_no_rm4d_raw_K16':
                sub = sorted(pool, key=lambda x: -x['raw_score'])[:16]
            else:
                sub = list(pool)
            n_f = sum(1 for x in sub if x['feasible'])
            recall = round(n_f / oracle_feas, 4) if oracle_feas > 0 else 1.0
            lost_last = bool(oracle_feas > 0 and n_f == 0)
            case_rec['modes'][m] = {'calls': len(sub), 'feasible': n_f, 'recall': recall, 'lost_last': lost_last}
            mode_totals[m]['total_calls'] += len(sub)
            mode_totals[m]['total_feas'] += n_f
            if n_f > 0:
                mode_totals[m]['cases_with_feas'] += 1
            if lost_last:
                mode_totals[m]['lost_last_solution_cases'].append(f'{case_id}_{n_views}v')
        per_case_rm4d.append(case_rec)
        print(
            f"  [RM4D Replay] {case_rec['case']:40s} pool={len(pool):2d} oracle={oracle_feas:2d} | "
            f"M1={case_rec['modes']['M1_orig_rm4d_filter_K16']['feasible']:2d} "
            f"M2_tcp={case_rec['modes']['M2_tcp_comp_rm4d_filter_K16']['feasible']:2d} "
            f"M4_rk={case_rec['modes']['M4_rm4d_rank_only_K16']['feasible']:2d} "
            f"M5_raw={case_rec['modes']['M5_no_rm4d_raw_K16']['feasible']:2d}"
        )

    # 2) 边界可达性网格专项审计（深货架 x ∈ [1.05, 1.24] m × 大偏置 y ∈ [-0.28, +0.28] m × 多倾角/方位 × TCP 142 vs 155 mm）：
    #    专门暴露：RM4D 零分漏检、TCP 偏移漏检、方位扇区排除、单 IK 分支 vs 多 IK 分支、以及原始硬件限位（仅离线诊断！）差异
    print('\n--- Boundary Reachability Grid: RM4D / TCP / Sector / Single-vs-Multi IK / Raw-HW Limits (OFFLINE DIAG) ---')
    c02_case = load_online_observation_case(DATASET_DIR / 'C02_shelf_simple_box', max_views=1)
    val_shelf = UsdCollisionValidator.from_observed_scene(c02_case.static_fixture_shapes, ())
    # 载入空货架到 cuRobo（先 comfort，再建一个独立 raw_hw 仅离线诊断）
    cu_planner.load_scene_from_validator(val_shelf, c02_case.base_pose_w, {}, force=True)
    cu_planner._set_finger_gap(0.080)
    cu_planner._set_attached_object(None)

    ik_comfort = FastConstrainedIK()
    raw_hw_deg = np.rad2deg(get_joint_limits_rad('raw_hw_offline_diag_only'))
    ik_raw_hw = FastConstrainedIK(comfort_limits_deg=raw_hw_deg)
    bx = np.array([[float(c02_case.base_pose_w[0])]], dtype=np.float64)
    by = np.array([[float(c02_case.base_pose_w[1])]], dtype=np.float64)
    byaw = float(c02_case.base_pose_w[2])

    # 生成 180 个边界测试抓姿（深层 + 侧偏 + 多种倾角方位 + tcp=142mm）
    grid_grasps = []
    for gx in (1.05, 1.14, 1.22):
        for gy in (-0.28, -0.14, 0.0, 0.14, 0.28):
            for pitch_deg in (45.0, 60.0, 75.0, 90.0):
                for az_deg in (-35.0, 0.0, 35.0):
                    pr = math.radians(pitch_deg)
                    az = math.radians(az_deg)
                    app = np.array([math.sin(pr) * math.cos(az), math.sin(pr) * math.sin(az), -math.cos(pr)], dtype=np.float64)
                    cls = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
                    g = GraspPose6D(
                        grasp_center_w=(gx, gy, 0.56),
                        approach_dir_w=tuple(float(v) for v in app),
                        closing_axis_w=tuple(float(v) for v in cls),
                        grasp_width_m=0.056,
                        pregrasp_opening_m=0.080,
                        tcp_offset_z_m=0.142,
                        retract_mode='shelf_extract',
                        shelf_front_edge_x=0.90,
                        extract_clear_x_m=0.82,
                    )
                    grid_grasps.append((gx, gy, pitch_deg, az_deg, g))

    rng = np.random.default_rng(20261218)
    comf_lims = ik_comfort.limits
    raw_lims = ik_raw_hw.limits
    extra_comf_seeds = rng.uniform(comf_lims[:, 0] + 0.05, comf_lims[:, 1] - 0.05, size=(18, 6))
    extra_raw_seeds = rng.uniform(raw_lims[:, 0] + 0.05, raw_lims[:, 1] - 0.05, size=(18, 6))

    def _world_to_arm(ik_obj: FastConstrainedIK, base_pose, p_w, R_w):
        from scipy.spatial.transform import Rotation as _Rot
        R_root = _Rot.from_euler('z', float(base_pose[2])).as_matrix()
        arm_p = np.array([float(base_pose[0]), float(base_pose[1]), 0.0]) + R_root @ ik_obj.p_off
        arm_R = R_root @ ik_obj.r_off_mat
        return arm_R.T @ (p_w - arm_p), arm_R.T @ R_w

    stats = dict(
        total_grid_poses=len(grid_grasps),
        # 舒适限位下：
        comfort_exact_ik_feasible=0,
        comfort_single_branch_colfree=0,
        comfort_multi_branch_colfree=0,
        comfort_curobo_ik_colfree=0,
        # RM4D 漏检统计（相对 comfort_exact_ik_feasible 与 comfort_multi_branch_colfree）：
        rm4d_direct_zero_but_comfort_ik_ok=0,
        rm4d_tcp_comp_zero_but_comfort_ik_ok=0,
        rm4d_no_sector_zero_but_comfort_ik_ok=0,
        rm4d_direct_zero_but_comfort_colfree_ok=0,
        rm4d_tcp_comp_zero_but_comfort_colfree_ok=0,
        rm4d_no_sector_zero_but_comfort_colfree_ok=0,
        rm4d_005_drop_comfort_colfree=0,
        # 多分支 IK 增益：
        multi_branch_recovered_over_single_branch=0,
        curobo_ik_recovered_over_self_single_branch=0,
        # 离线诊断：原始硬件限位（严禁执行）
        raw_hw_ik_feasible_offline_diag=0,
        raw_hw_colfree_offline_diag=0,
        raw_hw_only_extra_colfree_offline_diag=0,
        raw_hw_only_wrist_twist_over_comfort_count=0,
        raw_hw_only_elbow_or_shoulder_over_comfort_count=0,
    )
    sample_examples: dict[str, list[dict[str, Any]]] = {
        'rm4d_zero_but_colfree': [],
        'multi_branch_recovered': [],
        'raw_hw_only_offline_diag': [],
    }

    for gx, gy, pitch_deg, az_deg, g in grid_grasps:
        gc = np.asarray(g.grasp_center_w)
        app = np.asarray(g.approach_dir_w)
        app /= np.linalg.norm(app)
        eef_w = g.eef_position_w()

        rm_dir = float(rm4d.query_base_scores(gc, app, bx, by, base_yaw=byaw, mode='comfort', apply_q1_limit=True)[0, 0])
        rm_tcp = float(rm4d.query_base_scores(gc + (0.155 - 0.142) * app, app, bx, by, base_yaw=byaw, mode='comfort', apply_q1_limit=True)[0, 0])
        rm_nosec = float(rm4d.query_base_scores(gc, app, bx, by, base_yaw=byaw, mode='comfort', apply_q1_limit=False)[0, 0])

        # 舒适限位下：对比 (1) 自研单分支 IK (仅取最高分 1 个解再验碰撞) vs (2) 自研多分支 IK (保留全部去重解逐一验碰撞) vs (3) cuRobo GPU 32-seed 碰撞感知 IK
        comf_any_ik = False
        comf_single_colfree = False
        comf_multi_colfree = False
        comf_curobo_colfree = False

        rel = gc - (np.array([c02_case.base_pose_w[0], c02_case.base_pose_w[1], 0.0]) + ik_comfort.p_off)
        yaw_sd = float(np.clip(math.atan2(rel[1], max(rel[0], 0.05)), comf_lims[0, 0] + 0.08, comf_lims[0, 1] - 0.08))
        std_seeds = [
            np.array([yaw_sd, -0.30, -1.00, 0.0, 1.15, 0.0]),
            np.array([yaw_sd,  0.20, -1.30, 0.0, 1.05, 0.0]),
            np.array([yaw_sd, -0.15, -0.70, 0.0, -0.45, 0.0]),
            np.array([yaw_sd,  0.15, -1.05, 0.0, -0.55, 0.0]),
            np.array([yaw_sd, -0.45, -0.55, 0.0, 0.35, 0.0]),
            np.array([yaw_sd, -0.05, -0.45, 0.0, -0.40, 0.0]),
        ]

        for flip in (False, True):
            R_w = g.rotation_matrix(flip_180=flip)
            p_arm, R_arm = _world_to_arm(ik_comfort, c02_case.base_pose_w, eef_w, R_w)

            # (a) 模拟原 GraspPlanner6D 单分支选解逻辑（6 个固定种子挑 1 个最高分）
            best_sc = -1e9
            q_single = None
            for sd in std_seeds:
                q, ok, _, _ = ik_comfort.solve(p_arm, R_arm, sd)
                if not ok:
                    continue
                comf_any_ik = True
                m_deg, s6 = ik_comfort.metrics_at_tcp(q, g.tcp_offset_z_m)
                sc = m_deg + 80.0 * s6 - 0.25 * (abs(math.degrees(q[3])) + abs(math.degrees(q[5])))
                if sc > best_sc:
                    best_sc = sc
                    q_single = q
            if q_single is not None:
                v_s = val_shelf.check_path(q_single, q_single, c02_case.base_pose_w, {}, stage='ik_single', external_clearance_m=0.003, finger_gap_m=0.080)
                if v_s.valid:
                    comf_single_colfree = True

            # (b) 多分支 IK（6 固定 + 18 随机种子，全部去重分支逐一验碰撞）
            branches = []
            for sd in (*std_seeds, *extra_comf_seeds):
                q, ok, _, _ = ik_comfort.solve(p_arm, R_arm, sd)
                if not ok:
                    continue
                comf_any_ik = True
                if all(float(np.max(np.abs(q - u))) > 0.15 for u in branches):
                    branches.append(q)
            for q_b in branches:
                v_b = val_shelf.check_path(q_b, q_b, c02_case.base_pose_w, {}, stage='ik_multi', external_clearance_m=0.003, finger_gap_m=0.080)
                if v_b.valid:
                    comf_multi_colfree = True
                    break

            # (c) cuRobo GPU 碰撞感知多分支 IK（再经项目 OBB 复核）
            cu_branches = cu_planner.solve_ik_branches(eef_w, R_w, c02_case.base_pose_w, return_seeds=32)
            for q_c in cu_branches:
                v_c = val_shelf.check_path(q_c, q_c, c02_case.base_pose_w, {}, stage='ik_curobo', external_clearance_m=0.003, finger_gap_m=0.080)
                if v_c.valid:
                    comf_curobo_colfree = True
                    break

        if comf_any_ik:
            stats['comfort_exact_ik_feasible'] += 1
            if rm_dir <= 0.0:
                stats['rm4d_direct_zero_but_comfort_ik_ok'] += 1
            if rm_tcp <= 0.0:
                stats['rm4d_tcp_comp_zero_but_comfort_ik_ok'] += 1
            if rm_nosec <= 0.0:
                stats['rm4d_no_sector_zero_but_comfort_ik_ok'] += 1
        if comf_single_colfree:
            stats['comfort_single_branch_colfree'] += 1
        if comf_multi_colfree:
            stats['comfort_multi_branch_colfree'] += 1
            if not comf_single_colfree:
                stats['multi_branch_recovered_over_single_branch'] += 1
                if len(sample_examples['multi_branch_recovered']) < 5:
                    sample_examples['multi_branch_recovered'].append(dict(x=gx, y=gy, pitch=pitch_deg, az=az_deg))
        if comf_curobo_colfree:
            stats['comfort_curobo_ik_colfree'] += 1
            if not comf_single_colfree:
                stats['curobo_ik_recovered_over_self_single_branch'] += 1

        any_comf_colfree = bool(comf_single_colfree or comf_multi_colfree or comf_curobo_colfree)
        if any_comf_colfree:
            if rm_dir <= 0.0:
                stats['rm4d_direct_zero_but_comfort_colfree_ok'] += 1
                if len(sample_examples['rm4d_zero_but_colfree']) < 5:
                    sample_examples['rm4d_zero_but_colfree'].append(dict(
                        x=gx, y=gy, pitch=pitch_deg, az=az_deg,
                        rm_direct=round(rm_dir, 4), rm_tcp_comp=round(rm_tcp, 4), rm_no_sector=round(rm_nosec, 4),
                    ))
            if rm_tcp <= 0.0:
                stats['rm4d_tcp_comp_zero_but_comfort_colfree_ok'] += 1
            if rm_nosec <= 0.0:
                stats['rm4d_no_sector_zero_but_comfort_colfree_ok'] += 1
            if rm_dir <= 0.05:
                stats['rm4d_005_drop_comfort_colfree'] += 1

        # (d) 独立离线诊断：原始硬件限位（严格禁止执行，仅统计纯运动学/避碰上限）
        raw_ik_ok = False
        raw_colfree_q = None
        for flip in (False, True):
            R_w = g.rotation_matrix(flip_180=flip)
            p_arm, R_arm = _world_to_arm(ik_raw_hw, c02_case.base_pose_w, eef_w, R_w)
            for sd in (*std_seeds, *extra_raw_seeds):
                q, ok, _, _ = ik_raw_hw.solve(p_arm, R_arm, sd)
                if not ok:
                    continue
                raw_ik_ok = True
                v_r = val_shelf.check_path(q, q, c02_case.base_pose_w, {}, stage='ik_raw_diag', external_clearance_m=0.003, finger_gap_m=0.080)
                if v_r.valid:
                    raw_colfree_q = q
                    break
            if raw_colfree_q is not None:
                break
        if raw_ik_ok:
            stats['raw_hw_ik_feasible_offline_diag'] += 1
        if raw_colfree_q is not None:
            stats['raw_hw_colfree_offline_diag'] += 1
            if not any_comf_colfree:
                stats['raw_hw_only_extra_colfree_offline_diag'] += 1
                q_deg = np.rad2deg(raw_colfree_q)
                wrist_over = bool(abs(q_deg[3]) > 60.0 or abs(q_deg[5]) > 120.0)
                arm_over = bool(abs(q_deg[0]) > 65.0 or q_deg[1] < -75.0 or q_deg[1] > 60.0 or q_deg[2] < -165.0 or q_deg[2] > -15.0 or q_deg[4] < -65.0 or q_deg[4] > 150.0)
                if wrist_over:
                    stats['raw_hw_only_wrist_twist_over_comfort_count'] += 1
                if arm_over:
                    stats['raw_hw_only_elbow_or_shoulder_over_comfort_count'] += 1
                if len(sample_examples['raw_hw_only_offline_diag']) < 5:
                    sample_examples['raw_hw_only_offline_diag'].append(dict(
                        x=gx, y=gy, pitch=pitch_deg, az=az_deg,
                        q_deg=[round(float(v), 1) for v in q_deg],
                        wrist_over_comfort=wrist_over,
                        arm_over_comfort=arm_over,
                    ))

    print('  Boundary Grid Summary (180 shelf poses at x=1.05..1.22m, y=-0.28..+0.28m, tcp=142mm):')
    for k, v in stats.items():
        print(f'    {k:52s}: {v}')

    return dict(
        replay_rm4d_ablation=dict(per_case=per_case_rm4d, mode_totals=mode_totals),
        boundary_grid_audit=dict(stats=stats, examples=sample_examples),
    )


def run_part_d_perf_and_vram(cu_planner: CuRoboGraspPlanner, rm4d: ComfortRM4D) -> dict[str, Any]:
    """2A.8: 分开计时（冷启动/热身/热身后 plan_pose 与完整多阶段 plan_grasp 中位数与范围/独立 OBB 复核）与显存占用。"""
    print('\n' + '=' * 78)
    print('PART D: Warm Timing & GPU VRAM Benchmark (RTX 2060 6 GB)')
    print('=' * 78)
    online_case = load_online_observation_case(DATASET_DIR / 'C02_shelf_simple_box', max_views=1)
    built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
    obs = built['obs']
    val = built['online_validator']
    t_spec, t_T, t_src = _resolve_online_held_proxy(obs)
    self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
    adapter = GripperFrameAdapter()
    gen_c = make_grasp_generator('offcenter_analytical')
    prop = gen_c.generate(obs)[0]
    ad = adapter.adapt(prop, obs, planner=self_planner)
    assert ad.grasp is not None
    grasp = ad.grasp

    # 1) 预热载入 C02 37 盒场景
    cu_planner.load_scene_from_validator(val, online_case.base_pose_w, {}, online_target_spec=t_spec, online_target_world_pose=t_T, force=True)
    cu_planner._set_finger_gap(grasp.resolved_pregrasp_opening_m())
    cu_planner._set_attached_object(None)
    R_w = grasp.rotation_matrix(flip_180=False)
    app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
    app /= np.linalg.norm(app)
    eef_pre = grasp.eef_position_w() - app * float(grasp.pregrasp_backoff_m)

    torch.cuda.reset_peak_memory_stats()

    # 2) 单段 plan_pose_free (1 次预热 + 8 次测量)
    pose_times = []
    pose_ok = 0
    for i in range(9):
        ok, _, dt_ms = cu_planner.plan_pose_free(
            online_case.views[0].q_view_actual, eef_pre, R_w, online_case.base_pose_w,
            max_attempts=4, enable_graph_attempt=1,
        )
        if i > 0:
            pose_times.append(dt_ms)
            pose_ok += int(ok)

    # 3) 完整多阶段 plan_grasp (free_to_pregrasp + approach + micro_lift + shelf_extract + post_lift + 独立 OBB 复核)
    full_curobo_ms = []
    full_audit_ms = []
    full_total_ms = []
    full_ok = 0
    for i in range(6):
        res = cu_planner.plan_grasp(
            online_case.q_start_canon, grasp, online_case.base_pose_w,
            validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=(False,),
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
            reload_scene=(i == 0),
        )
        if i > 0:
            full_curobo_ms.append(float(res.timings_ms.get('curobo_ms', 0.0)))
            full_audit_ms.append(float(res.timings_ms.get('audit_ms', 0.0)))
            full_total_ms.append(float(res.timings_ms.get('total_ms', 0.0)))
            full_ok += int(res.valid)

    # 4) 同候选自研规划器耗时对比 (5 次)
    self_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        self_planner.plan(
            online_case.q_start_canon, grasp, online_case.base_pose_w,
            validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=(False,),
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        self_times.append((time.perf_counter() - t0) * 1000.0)

    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_resv_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
    smi = _query_nvidia_smi_mb()

    perf = dict(
        gpu_name=torch.cuda.get_device_name(0),
        curobo_version=cu_planner.curobo_version,
        curobo_import_path=str(cu_planner.curobo_path),
        cold_build_s=cu_planner.build_time_s,
        warmup_s=cu_planner.warmup_time_s,
        warm_plan_pose_free=dict(
            ok=f'{pose_ok}/{len(pose_times)}',
            median_ms=round(statistics.median(pose_times), 2),
            min_ms=round(min(pose_times), 2),
            max_ms=round(max(pose_times), 2),
        ),
        warm_full_shelf_grasp=dict(
            ok=f'{full_ok}/{len(full_total_ms)}',
            curobo_median_ms=round(statistics.median(full_curobo_ms), 2),
            curobo_range_ms=[round(min(full_curobo_ms), 2), round(max(full_curobo_ms), 2)],
            audit_obb_median_ms=round(statistics.median(full_audit_ms), 2),
            end_to_end_median_ms=round(statistics.median(full_total_ms), 2),
            end_to_end_range_ms=[round(min(full_total_ms), 2), round(max(full_total_ms), 2)],
        ),
        self_planner_same_candidate=dict(
            median_ms=round(statistics.median(self_times), 2),
            range_ms=[round(min(self_times), 2), round(max(self_times), 2)],
        ),
        vram=dict(
            torch_peak_allocated_mib=peak_alloc_mib,
            torch_peak_reserved_mib=peak_resv_mib,
            nvidia_smi_snapshot=smi,
        ),
    )
    print(json.dumps(perf, indent=2, ensure_ascii=False))
    return perf


def main() -> int:
    t_all0 = time.perf_counter()
    curobo_path, curobo_ver = assert_project_local_curobo()
    print(f'[START] Task 2A cuRobo Benchmark | source={curobo_path} ({curobo_ver}) | GPU={torch.cuda.get_device_name(0)}')

    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))
    cu_planner = CuRoboGraspPlanner(
        limit_mode='comfort',
        max_cuboids=80,
        collision_sphere_buffer=0.002,
        optimizer_collision_activation_distance=0.008,
        position_tolerance=0.003,
        orientation_tolerance=math.radians(1.5),
        num_ik_seeds=32,
        num_trajopt_seeds=4,
        interpolation_dt=0.025,
        use_cuda_graph=True,
        warmup_iterations=3,
    )
    print(f'[READY] CuRoboGraspPlanner built in {cu_planner.build_time_s}s, warmup in {cu_planner.warmup_time_s}s')

    try:
        part_a_rows, saved_trajs_a = run_part_a_same_candidate_comparison(cu_planner, rm4d)
        part_b_rows, saved_trajs_b = run_part_b_detour_control(cu_planner, rm4d)
        part_c_audit = run_part_c_rm4d_ik_limits_audit(cu_planner, rm4d)
        part_d_perf = run_part_d_perf_and_vram(cu_planner, rm4d)
    finally:
        cu_planner.destroy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = dict(
        curobo_import_path=str(curobo_path),
        curobo_version=curobo_ver,
        wall_total_s=round(time.perf_counter() - t_all0, 2),
        part_a_same_candidate=part_a_rows,
        part_b_detour_control=part_b_rows,
        part_c_rm4d_ik_limits_audit=part_c_audit,
        part_d_perf_vram=part_d_perf,
    )
    out_summary = OUT_DIR / 'task2a_curobo_benchmark_summary.json'
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    out_trajs = OUT_DIR / 'task2a_saved_trajectories.json'
    out_trajs.write_text(json.dumps({'part_a': saved_trajs_a, 'part_b': saved_trajs_b}, indent=2) + '\n', encoding='utf-8')

    print(f'\n[DONE] Task 2A benchmark completed in {summary["wall_total_s"]} s')
    print(f'       Summary -> {out_summary}')
    print(f'       Trajs   -> {out_trajs}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
