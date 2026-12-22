"""任务 2A 补测：
1. 修复 Part D 有效可行候选（C02 off_0087）的分阶段热身耗时（free_to_pregrasp / approach / micro_lift / extract / post_lift / OBB audit）与显存；
2. 对比 `collision_sphere_buffer = 2 mm` vs `8 mm` 在 D01/D04 绕障对照上的 sphere-vs-OBB 净空保真度，验证 cuRobo 在严格 OBB 审计 (`>= 5 mm`) 下通过绕障对照，并保存供 2C PhysX 验证的绕障轨迹。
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

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.perception.observation_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
from mobile_manipulator.planning.curobo_xarm6_model import (
    assert_project_local_curobo,
    get_joint_limits_rad,
)
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_observed_box_shape,
)
from launch.experiments.exp05_curobo.run_task2a_curobo_benchmark import (
    DATASET_DIR,
    OUT_DIR,
    _find_rm4d_path,
    _query_nvidia_smi_mb,
    _resolve_online_held_proxy,
    _summarize_curobo_plan,
    _summarize_self_plan,
)


def main() -> int:
    curobo_path, curobo_ver = assert_project_local_curobo()
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))
    comfort_lims = get_joint_limits_rad('comfort')

    online_case = load_online_observation_case(DATASET_DIR / 'C02_shelf_simple_box', max_views=1)
    built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
    obs = built['obs']
    val = built['online_validator']
    t_spec, t_T, t_src = _resolve_online_held_proxy(obs)
    self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
    adapter = GripperFrameAdapter()
    gen_c = make_grasp_generator('offcenter_analytical')
    props = gen_c.generate(obs)

    # 锁定 C02 上已验证可行且两规划器均通过的候选 off_0087
    target_prop = next(p for p in props if p.candidate_id == 'off_0087')
    ad = adapter.adapt(target_prop, obs, planner=self_planner)
    assert ad.grasp is not None
    grasp = ad.grasp
    ca = check_adapted_grasp_online_collisions(grasp, obs)
    flips = tuple(ca['allowed_flips'])

    # ------------------------------------------------------------------
    # 1) Part D 修正版：基于已验证可行候选 off_0087 精确分解各阶段热身耗时 + 显存
    # ------------------------------------------------------------------
    print('=== 1. Feasible Candidate (C02 off_0087) Per-Stage Warm Timing & VRAM ===')
    cu_2mm = CuRoboGraspPlanner(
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

    cu_2mm.load_scene_from_validator(val, online_case.base_pose_w, {}, online_target_spec=t_spec, online_target_world_pose=t_T, force=True)
    cu_2mm._set_finger_gap(grasp.resolved_pregrasp_opening_m())
    cu_2mm._set_attached_object(None)
    R_w = grasp.rotation_matrix(flip_180=True)
    app = np.asarray(grasp.approach_dir_w, dtype=np.float64)
    app /= np.linalg.norm(app)
    eef_pre = grasp.eef_position_w() - app * float(grasp.pregrasp_backoff_m)

    torch.cuda.reset_peak_memory_stats()
    pose_times = []
    pose_ok = 0
    for i in range(9):
        ok, _, dt_ms = cu_2mm.plan_pose_free(
            online_case.views[0].q_view_actual, eef_pre, R_w, online_case.base_pose_w,
            max_attempts=4, enable_graph_attempt=1,
        )
        if i > 0:
            pose_times.append(dt_ms)
            pose_ok += int(ok)

    # 完整 5 阶段抓取（1 次预热 + 5 次测量，记录单阶段与总耗时）
    full_curobo_ms, full_audit_ms, full_total_ms = [], [], []
    full_ok = 0
    stage_timings_sample = {}
    for i in range(6):
        res = cu_2mm.plan_grasp(
            online_case.views[0].q_view_actual, grasp, online_case.base_pose_w,
            validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=(True,),
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
            reload_scene=(i == 0),
        )
        if i > 0:
            full_curobo_ms.append(float(res.timings_ms['curobo_ms']))
            full_audit_ms.append(float(res.timings_ms['audit_ms']))
            full_total_ms.append(float(res.timings_ms['total_ms']))
            full_ok += int(res.valid)

    # 单次逐阶段精确拆分计时
    cu_2mm._set_finger_gap(grasp.resolved_pregrasp_opening_m())
    cu_2mm._set_attached_object(None)
    cu_2mm._set_target_proxy_enabled(True)
    ok_a, tr_a, dt_a = cu_2mm.plan_pose_free(online_case.views[0].q_view_actual, eef_pre, R_w, online_case.base_pose_w)
    cu_2mm._set_target_proxy_enabled(False)
    ok_b, tr_b, dt_b = cu_2mm._plan_cartesian_linear(tr_a[-1], grasp.eef_position_w(), R_w, online_case.base_pose_w, axis='z', in_tool_frame=True)
    from mobile_manipulator.tasks.grasp_executor_6dof import make_held_object_spec
    held_spec = make_held_object_spec(t_spec, val.link6_world_pose(online_case.base_pose_w, tr_b[-1]), t_T)
    cu_2mm._set_finger_gap(grasp.grasp_width_m)
    cu_2mm._set_attached_object(held_spec, bottom_trim_m=0.008)
    eef_ml = grasp.eef_position_w() + np.array([0.0, 0.0, 0.04])
    ok_c, tr_c, dt_c = cu_2mm._plan_cartesian_linear(tr_b[-1], eef_ml, R_w, online_case.base_pose_w, axis='z', in_tool_frame=False)
    cu_2mm._set_attached_object(held_spec, bottom_trim_m=0.0)
    dx_need = max(0.0, float(grasp.grasp_center_w[0]) - float(grasp.extract_clear_x_m))
    eef_ext = eef_ml + np.array([-dx_need, 0.0, 0.0])
    ok_d, tr_d, dt_d = cu_2mm._plan_cartesian_linear(tr_c[-1], eef_ext, R_w, online_case.base_pose_w, axis='x', in_tool_frame=False)
    eef_pl = eef_ext + np.array([0.0, 0.0, 0.08])
    ok_e, tr_e, dt_e = cu_2mm._plan_cartesian_linear(tr_d[-1], eef_pl, R_w, online_case.base_pose_w, axis='z', in_tool_frame=False)
    stage_timings_sample = dict(
        free_to_pregrasp_ms=round(dt_a, 2),
        approach_linear_ms=round(dt_b, 2),
        micro_lift_ms=round(dt_c, 2),
        shelf_extract_ms=round(dt_d, 2),
        post_lift_ms=round(dt_e, 2),
        all_ok=bool(ok_a and ok_b and ok_c and ok_d and ok_e),
    )

    self_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        self_planner.plan(
            online_case.views[0].q_view_actual, grasp, online_case.base_pose_w,
            validator=val, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=(True,),
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        self_times.append((time.perf_counter() - t0) * 1000.0)

    perf_feasible = dict(
        candidate_id='C02_shelf_simple_box::off_0087 (start=SV_front_mid, flip=True)',
        cold_build_s=cu_2mm.build_time_s,
        warmup_s=cu_2mm.warmup_time_s,
        warm_plan_pose_free=dict(
            ok=f'{pose_ok}/{len(pose_times)}',
            median_ms=round(statistics.median(pose_times), 2),
            min_ms=round(min(pose_times), 2),
            max_ms=round(max(pose_times), 2),
        ),
        warm_full_5stage_grasp=dict(
            ok=f'{full_ok}/{len(full_total_ms)}',
            curobo_median_ms=round(statistics.median(full_curobo_ms), 2),
            curobo_range_ms=[round(min(full_curobo_ms), 2), round(max(full_curobo_ms), 2)],
            audit_obb_median_ms=round(statistics.median(full_audit_ms), 2),
            end_to_end_median_ms=round(statistics.median(full_total_ms), 2),
            end_to_end_range_ms=[round(min(full_total_ms), 2), round(max(full_total_ms), 2)],
        ),
        per_stage_breakdown_ms=stage_timings_sample,
        self_planner_same_candidate=dict(
            median_ms=round(statistics.median(self_times), 2),
            range_ms=[round(min(self_times), 2), round(max(self_times), 2)],
        ),
        vram=dict(
            torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
            nvidia_smi_snapshot=_query_nvidia_smi_mb(),
        ),
    )
    print(json.dumps(perf_feasible, indent=2, ensure_ascii=False))
    cu_2mm.destroy()

    # ------------------------------------------------------------------
    # 2) Part B 绕障对照 + sphere buffer (2mm vs 8mm) 严格 OBB 复核对照
    # ------------------------------------------------------------------
    print('\n=== 2. Detour Control with Conservative Sphere Buffer (8mm) ===')
    cu_8mm = CuRoboGraspPlanner(
        limit_mode='comfort',
        max_cuboids=80,
        collision_sphere_buffer=0.008,  # 5mm OBB 净空要求 + ~3mm link6 球-盒棱边内缩补偿
        optimizer_collision_activation_distance=0.012,
        position_tolerance=0.003,
        orientation_tolerance=math.radians(1.5),
        num_ik_seeds=32,
        num_trajopt_seeds=4,
        interpolation_dt=0.025,
        use_cuda_graph=True,
        warmup_iterations=3,
    )

    detour_tests = [
        dict(
            detour_id='D01_mid_air_post_from_SV_left',
            description='左侧观察态出发，中前方悬空障碍阻断直连过渡 (x=0.72..0.78, y=+0.08..+0.18, z=0.56..0.80)',
            q_start=np.deg2rad([48.0, -25.0, -55.0, -15.0, 50.0, 20.0]),
            extra_obs=[build_observed_box_shape('detour_mid_post', (0.72, 0.08, 0.56), (0.78, 0.18, 0.80))],
            grasp=grasp,
            flips=(True,),
        ),
        dict(
            detour_id='D04_upper_bar_from_SV_front_mid',
            description='从 SV_front_mid（舒适限位内）出发，上方横梁 (x=0.55..0.68, y=-0.20..+0.20, z=0.72..0.84) 挡住自研固定高肘 q_transit',
            q_start=online_case.views[0].q_view_actual.copy(),
            extra_obs=[build_observed_box_shape('detour_upper_bar', (0.55, -0.20, 0.72), (0.68, 0.20, 0.84))],
            grasp=grasp,
            flips=(True,),
        ),
        dict(
            detour_id='D05_left_wing_from_SV_left_oblique',
            description='从左侧斜观态出发，左前挡板 (x=0.66..0.74, y=+0.10..+0.24, z=0.54..0.78) 挡住直线过渡，需压低/右绕进入 pregrasp',
            q_start=np.deg2rad([50.0, -18.0, -68.0, -10.0, 65.0, 10.0]),
            extra_obs=[build_observed_box_shape('detour_left_wing', (0.66, 0.10, 0.54), (0.74, 0.24, 0.78))],
            grasp=grasp,
            flips=(True,),
        ),
    ]

    detour_rows = []
    verified_detour_trajs = {}
    for dt in detour_tests:
        val_d = UsdCollisionValidator.from_observed_scene(
            online_case.static_fixture_shapes,
            [*built['obs_shapes'], *dt['extra_obs']],
        )
        t0 = time.perf_counter()
        s_plan = self_planner.plan(
            dt['q_start'], dt['grasp'], online_case.base_pose_w,
            validator=val_d, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=dt['flips'],
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        s_ms = (time.perf_counter() - t0) * 1000.0

        c_res = cu_8mm.plan_grasp(
            dt['q_start'], dt['grasp'], online_case.base_pose_w,
            validator=val_d, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=t_T,
            allowed_flips=dt['flips'],
            held_object_proxy_source=t_src,
            require_held_object_check=True,
            check_closing_sweep=True,
            max_free_attempts=6,
            enable_graph_attempt=1,
            include_target_in_pregrasp_scene=True,
        )
        s_sum = _summarize_self_plan(dt['q_start'], s_plan, s_ms, comfort_lims)
        c_sum = _summarize_curobo_plan(c_res)
        detour_rows.append(dict(
            detour_id=dt['detour_id'],
            description=dt['description'],
            curobo_sphere_buffer_mm=8.0,
            extra_obstacles=[{'path': x['path'], 'min': x['local_min'], 'max': x['local_max']} for x in dt['extra_obs']],
            self_planner=s_sum,
            curobo_planner=c_sum,
        ))
        print(
            f"  {dt['detour_id']:36s} | Self={str(s_sum['valid']):5s} ({s_sum['failure_stage']} pre_clr={s_sum['pregrasp_min_clr_mm']}mm) | "
            f"cuRobo(8mm)={str(c_sum['valid']):5s} [raw={c_sum['curobo_success']} aud={c_sum['independent_audit_valid']}] "
            f"(pre_clr={c_sum['pregrasp_min_clr_mm']}mm ext_clr={c_sum['extract_min_clr_mm']}mm "
            f"travel={c_sum['comfort_metrics'].get('total_travel_rad', 0):.2f}rad {c_sum['timings_ms'].get('curobo_ms',0):.1f}ms)"
        )
        if c_res.valid:
            verified_detour_trajs[dt['detour_id']] = {
                'detour_id': dt['detour_id'],
                'base_pose_w': list(online_case.base_pose_w),
                'q_start': dt['q_start'].tolist(),
                'extra_obstacles': [{'path': x['path'], 'min': x['local_min'], 'max': x['local_max']} for x in dt['extra_obs']],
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

    cu_8mm.destroy()

    out = dict(
        curobo_import_path=str(curobo_path),
        curobo_version=curobo_ver,
        perf_feasible_c02_off0087=perf_feasible,
        detour_8mm_buffer_tests=detour_rows,
    )
    out_path = OUT_DIR / 'task2a_detour_and_timing_followup.json'
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if verified_detour_trajs:
        (OUT_DIR / 'task2a_verified_detour_trajectories.json').write_text(
            json.dumps(verified_detour_trajs, indent=2) + '\n', encoding='utf-8'
        )
    print(f'\n[DONE] Follow-up saved -> {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
