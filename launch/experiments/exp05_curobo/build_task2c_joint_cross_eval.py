"""任务 2C：汇总 `{解析 C, VGN(原仓/前向锥适配)} × {自研 GraspPlanner6D, cuRobo}` 离线交叉矩阵，
并打包 10 条全部通过独立 15 轴 OBB 碰撞审计的代表性轨迹，供任务 2C 单实例 Isaac Sim PhysX 验证。

严格分离：
- 在线算法轨迹（9 条：`C01 / C02 / C02+D01绕障 / C04挽救偏心解 / C04 VGN / C10 VGN自研&cuRobo`）；
- 离线存在性探针（1 条：`C06_shelf_mug_handle_side` 手选前杯沿 `mug_front_rim_pinch` 经 cuRobo 规划），
  严格单独标注 `source_category='offline_existence_probe'`，绝不混入在线算法统计。
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_YAW_HANDLE_SIDE_POS_Y_DEG,
    build_mug_manual_existence_probes,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.grasp_interface import build_online_held_proxy_from_points
from mobile_manipulator.perception.observation_replay import (
    build_fusion_and_obs_from_replay,
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
from mobile_manipulator.planning.curobo_xarm6_model import assert_project_local_curobo


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('ComfortRM4D .npz not found')
    return cands[0]


def _grasp_dict_from_obj(g) -> dict[str, Any]:
    return dict(
        grasp_center_w=[float(x) for x in g.grasp_center_w],
        approach_dir_w=[float(x) for x in g.approach_dir_w],
        closing_axis_w=[float(x) for x in g.closing_axis_w],
        grasp_width_m=float(g.grasp_width_m),
        pregrasp_opening_m=float(g.resolved_pregrasp_opening_m()),
        pregrasp_backoff_m=float(g.pregrasp_backoff_m),
        lift_height_m=float(g.lift_height_m),
        tcp_offset_z_m=float(g.tcp_offset_z_m),
        retract_mode=str(g.retract_mode),
        micro_lift_m=float(g.micro_lift_m),
        shelf_front_edge_x=float(g.shelf_front_edge_x),
        extract_clear_x_m=float(g.extract_clear_x_m),
        extract_step_m=float(g.extract_step_m),
        post_extract_lift_m=float(g.post_extract_lift_m),
        label=str(g.label),
    )


def main() -> int:
    t0 = time.perf_counter()
    curobo_file, curobo_ver = assert_project_local_curobo()
    out_dir = ROOT / 'generated/experiments/exp05_joint'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载任务 2A 与 2B 已归档的离线对照结果与轨迹
    t2a_sum = json.loads((ROOT / 'generated/experiments/exp05_curobo/task2a_curobo_benchmark_summary.json').read_text())
    t2a_trajs = json.loads((ROOT / 'generated/experiments/exp05_curobo/task2a_saved_trajectories.json').read_text())
    t2a_det_trajs = json.loads((ROOT / 'generated/experiments/exp05_curobo/task2a_verified_detour_trajectories.json').read_text())
    t2b_vgn_sum = json.loads((ROOT / 'generated/experiments/exp05_vgn/task2b_vgn_vs_ac_summary.json').read_text())
    t2b_fc_sum = json.loads((ROOT / 'generated/experiments/exp05_vgn/task2b_vgn_front_cone_adaptation.json').read_text())
    t2b_fc_trajs = json.loads((ROOT / 'generated/experiments/exp05_vgn/task2b_vgn_front_cone_trajectories.json').read_text())

    fc_traj_map = {(x['mode'], x['case_id']): x for x in t2b_fc_trajs}

    # 现算 1 条离线存在性探针（C06 货架马克杯前杯沿 cuRobo 轨迹），严格单独标注
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))
    c06_dir = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1/C06_shelf_mug_handle_side'
    c06_case = load_online_observation_case(c06_dir, max_views=2)
    c06_gt = load_offline_gt_case(c06_dir)
    c06_built = build_fusion_and_obs_from_replay(c06_case, rm4d=rm4d)
    c06_obs = replace(c06_built['obs'], est_geometry=None)
    c06_held, c06_T, c06_meta = build_online_held_proxy_from_points(c06_obs.target_points_w, floor_z_m=c06_case.floor_z_m)
    c06_probes = build_mug_manual_existence_probes(c06_gt.gt_target_pos, MUG_YAW_HANDLE_SIDE_POS_Y_DEG, include_hole_counterexample=False)
    rim_probe = [p for p in c06_probes if p['probe_id'] == 'mug_front_rim_pinch'][0]

    cu_planner = CuRoboGraspPlanner(limit_mode='comfort', collision_sphere_buffer=0.002)
    c06_cu = cu_planner.plan_grasp(
        c06_case.q_start_canon,
        rim_probe['grasp'],
        c06_case.base_pose_w,
        validator=c06_built['online_validator'],
        scene_body_poses={},
        target_object_spec=c06_held,
        target_world_pose=c06_T,
        allowed_flips=(False, True),
        held_object_proxy_source=c06_meta['source'],
        require_held_object_check=True,
        check_closing_sweep=True,
        reload_scene=True,
    )
    assert c06_cu.valid and c06_cu.independent_audit_valid, f'C06 mug cuRobo failed: {c06_cu.failure_stage}:{c06_cu.reason}'
    print(
        f'[OK] C06 offline mug_front_rim_pinch cuRobo: valid={c06_cu.valid}, flip180={c06_cu.flipped_180}, '
        f'tcp={c06_cu.tcp_pos_err_m*1000:.2f}mm, extClr={c06_cu.extract_validation.min_external_clearance_m*1000:.2f}mm',
        flush=True,
    )

    # 组装 10 条全部通过独立 15 轴 OBB 审计的代表性 PhysX 轨迹包
    trials: list[dict[str, Any]] = []

    # --- Table group (2 trials) ---
    c01_vgn = fc_traj_map[('2v', 'C01_table_simple_box')]  # 与原仓未改 VGN_official/VGN_cal50 的 C01 2v vgn_0000 同一抓姿 (score=0.948, p=35.7, az=-18.0)
    trials.append(dict(
        trial_id='T1_C01_VGN_unmod_Self',
        scene_group='table',
        case_id='C01_table_simple_box',
        source_category='online_algorithm',
        grasp_source='vgn_official_and_front_cone',
        planner_name='self_GraspPlanner6D',
        candidate_id=c01_vgn['candidate_id'],
        grasp=c01_vgn['grasp'],
        segments=c01_vgn['self_segments'],
        note='C01 桌面轻盒 2v：原仓未改 VGN 唯一通过的抓姿 (sc=0.948, p=35.7°, az=-18.0°) × 自研规划器',
    ))
    trials.append(dict(
        trial_id='T2_C01_VGN_unmod_cuRobo',
        scene_group='table',
        case_id='C01_table_simple_box',
        source_category='online_algorithm',
        grasp_source='vgn_official_and_front_cone',
        planner_name='curobo_v2_audited',
        candidate_id=c01_vgn['candidate_id'],
        grasp=c01_vgn['grasp'],
        segments=c01_vgn['curobo_segments'],
        note='C01 桌面轻盒 2v：同一 VGN 抓姿 × cuRobo 规划器',
    ))

    # --- Shelf group (8 trials) ---
    c02_c = t2a_trajs['part_a']['C02_shelf_simple_box__off_0087']
    trials.append(dict(
        trial_id='S1_C02_C_off0087_cuRobo',
        scene_group='shelf',
        case_id='C02_shelf_simple_box',
        source_category='online_algorithm',
        grasp_source='offcenter_analytical_C',
        planner_name='curobo_v2_audited',
        candidate_id='off_0087',
        grasp=c02_c['grasp'],
        segments=c02_c['segments'],
        note='C02 空货架轻盒 1v：解析 C 首选 off_0087 × cuRobo（对照第一批自研 PASS）',
    ))

    c02_vgn = fc_traj_map[('1v', 'C02_shelf_simple_box')]
    trials.append(dict(
        trial_id='S2_C02_VGNfc_cuRobo',
        scene_group='shelf',
        case_id='C02_shelf_simple_box',
        source_category='online_algorithm',
        grasp_source='vgn_front_cone_adapted',
        planner_name='curobo_v2_audited',
        candidate_id=c02_vgn['candidate_id'],
        grasp=c02_vgn['grasp'],
        segments=c02_vgn['curobo_segments'],
        note='C02 空货架轻盒 1v：前向锥适配 VGN vgnfc_0000 (p=40.0°, az=-24.8°) × cuRobo',
    ))

    d01 = t2a_det_trajs['D01_mid_air_post_from_SV_left']
    trials.append(dict(
        trial_id='S3_C02_D01_detour_cuRobo8mm',
        scene_group='shelf',
        case_id='C02_shelf_simple_box',
        source_category='online_algorithm',
        grasp_source='offcenter_analytical_C_detour_D01',
        planner_name='curobo_v2_buf8mm_audited',
        candidate_id='off_0087_D01',
        q_start_override=d01['q_start'],
        extra_obstacles=d01['extra_obstacles'],
        grasp=d01['grasp'],
        segments=d01['segments'],
        note='C02 货架 + D01 悬空绕障（自研撞穿 -36.9mm）：cuRobo (buffer=8mm) 绕障轨迹真实 PhysX 跟踪与完整出架',
    ))

    c04_off35 = t2a_trajs['part_a']['C04_shelf_pudding_long_x__off_0035']
    trials.append(dict(
        trial_id='S4_C04_C_off0035_cuRobo_rescue',
        scene_group='shelf',
        case_id='C04_shelf_pudding_long_x',
        source_category='online_algorithm',
        grasp_source='offcenter_analytical_C_front_offset',
        planner_name='curobo_v2_audited',
        candidate_id='off_0035',
        grasp=c04_off35['grasp'],
        segments=c04_off35['segments'],
        note='C04 货架长盒 2v：自研 L2_ik 误判无解的安全 +5.0mm 偏心解 off_0035 × cuRobo 挽救（对照第一批 off_0043 的 3,144 步掌触）',
    ))

    c04_vgn = fc_traj_map[('2v', 'C04_shelf_pudding_long_x')]
    trials.append(dict(
        trial_id='S5_C04_VGNfc_cuRobo',
        scene_group='shelf',
        case_id='C04_shelf_pudding_long_x',
        source_category='online_algorithm',
        grasp_source='vgn_front_cone_adapted',
        planner_name='curobo_v2_audited',
        candidate_id=c04_vgn['candidate_id'],
        grasp=c04_vgn['grasp'],
        segments=c04_vgn['curobo_segments'],
        note='C04 货架长盒 2v：前向锥适配 VGN vgnfc_0002 (p=37.7°, pT=+31.1mm 彻底无掌触) × cuRobo',
    ))

    c10_vgn = fc_traj_map[('2v', 'C10_shelf_pudding_corridor_neighbor')]
    trials.append(dict(
        trial_id='S6_C10_VGNfc_Self',
        scene_group='shelf',
        case_id='C10_shelf_pudding_corridor_neighbor',
        source_category='online_algorithm',
        grasp_source='vgn_front_cone_adapted',
        planner_name='self_GraspPlanner6D',
        candidate_id=c10_vgn['candidate_id'],
        grasp=c10_vgn['grasp'],
        segments=c10_vgn['self_segments'],
        note='C10 货架通道阻挡 2v（解析 A/C 均 0/18 无解）：前向锥适配 VGN vgnfc_0002 (p=47.4°, az=-36.2°, fN=+22.1mm) × 自研规划器',
    ))
    trials.append(dict(
        trial_id='S7_C10_VGNfc_cuRobo',
        scene_group='shelf',
        case_id='C10_shelf_pudding_corridor_neighbor',
        source_category='online_algorithm',
        grasp_source='vgn_front_cone_adapted',
        planner_name='curobo_v2_audited',
        candidate_id=c10_vgn['candidate_id'],
        grasp=c10_vgn['grasp'],
        segments=c10_vgn['curobo_segments'],
        note='C10 货架通道阻挡 2v：同一 VGN 斜角抓姿 vgnfc_0002 × cuRobo 规划器',
    ))

    trials.append(dict(
        trial_id='S8_C06_offline_mug_rim_cuRobo',
        scene_group='shelf',
        case_id='C06_shelf_mug_handle_side',
        source_category='offline_existence_probe',
        grasp_source='offline_manual_mug_front_rim_pinch',
        planner_name='curobo_v2_audited',
        candidate_id='mug_front_rim_pinch',
        grasp=_grasp_dict_from_obj(rim_probe['grasp']),
        segments={k: v.tolist() for k, v in c06_cu.segments.items()},
        note='【仅离线存在性探针，不计入在线算法】C06 货架马克杯前杯沿夹持 × cuRobo (flip180=False 分支)',
    ))

    bundle_path = out_dir / 'task2c_physx_bundle.json'
    bundle_path.write_text(
        json.dumps(
            dict(
                curobo_import_path=str(curobo_file),
                curobo_version=str(curobo_ver),
                n_trials=len(trials),
                trials=trials,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )

    # 汇总 2×2 离线交叉矩阵（覆盖全部 10 组条件 2v + 1v 核心对照）
    fc_2v = {r['case_id']: r for r in t2b_fc_sum['rows'] if r['mode'] == '2v'}
    fc_1v = {r['case_id']: r for r in t2b_fc_sum['rows'] if r['mode'] == '1v'}
    cross_matrix = []
    for cid in sorted(t2b_vgn_sum['runs']['2v'].keys()):
        r2 = t2b_vgn_sum['runs']['2v'][cid]
        r1 = t2b_vgn_sum['runs']['1v'][cid]
        cross_matrix.append(dict(
            case_id=cid,
            target=r2['target_object_offline_gt'],
            C_self_1v_feas=r1['C_offcenter']['n_feasible'],
            C_self_2v_feas=r2['C_offcenter']['n_feasible'],
            VGN_unmod50_self_2v_feas=r2['VGN_cal_th50_w80']['n_stage3_plan_feasible'],
            VGN_fc_self_1v_feas=fc_1v[cid]['self_feas'],
            VGN_fc_curobo_1v_feas=fc_1v[cid]['curobo_feas'],
            VGN_fc_self_2v_feas=fc_2v[cid]['self_feas'],
            VGN_fc_self_2v_v2=fc_2v[cid]['self_v2_ok'],
            VGN_fc_curobo_2v_feas=fc_2v[cid]['curobo_feas'],
            VGN_fc_curobo_2v_v2=fc_2v[cid]['curobo_v2_ok'],
        ))

    matrix_path = out_dir / 'task2c_offline_cross_matrix.json'
    matrix_path.write_text(
        json.dumps(
            dict(
                wall_s=round(time.perf_counter() - t0, 2),
                cross_matrix=cross_matrix,
                selected_physx_trials=[
                    dict(
                        trial_id=t['trial_id'],
                        scene_group=t['scene_group'],
                        case_id=t['case_id'],
                        source_category=t['source_category'],
                        grasp_source=t['grasp_source'],
                        planner_name=t['planner_name'],
                        note=t['note'],
                    )
                    for t in trials
                ],
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f'[DONE] Built Task 2C matrix ({matrix_path}) and 10-trial PhysX bundle ({bundle_path}) in {time.perf_counter() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
