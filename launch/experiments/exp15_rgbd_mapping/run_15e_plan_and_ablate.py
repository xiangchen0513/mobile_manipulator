"""exp15_rgbd_mapping / 15E-3 & 15E-4：同一 xArm6 cuRobo V2 规划器 B1 vs B2 预抓位规划对照 + occ_bottle 邻罐配对消融。

运行环境：`env_curobo`（项目内 third_party/curobo）。
严格约束：
1. 读取 15E 冻结的候选清单（`frozen_candidates.json`，最多前 4 个通过前筛候选 + 首个合法翻转）与统一 10 mm B1/B2 ESDF；
2. 使用完全相同的静态固定几何、预测目标代理盒（`online_target_proxy`）、实际预开口（`set_finger_gap`）、
   最后一帧 `q_view_actual`（禁止静默换收臂或裁剪）与站位、固定随机种子 42、尝试上限 `max_attempts=2`；
3. 按与 `grasp_planner.py:644-653` 完全一致的 `xarm_link6` 预抓位换算，保存每条成功轨迹的逐点关节角 `.npz`、
   末端误差、起点碰撞、IK、逐点碰撞代价、精确 Cuboid 净空、已观测 ESDF 净空与未知/越界球统计；
   物理执行字段留空（`None`）；
4. 15E.4 隔离诊断分支：对 `occ_bottle` 固定目标代理、静态桌体与探针，对比 `with_neighbor` 与
   `neighbor_removed_diag_only`（显式标明参考邻物掩膜仅用于该诊断对照），报告已知半径球探针（Tier P1）、
   xArm6 完整机械臂构型探针（Tier P2）及预抓规划配对结果；同时对 C10 负例验证邻物防碰保留。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CUROBO_ROOT = ROOT / 'third_party' / 'curobo'
if str(CUROBO_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from mobile_manipulator.contracts.math_utils import build_grasp_rotation
from mobile_manipulator.contracts.online_geometry import EstimatedObjectSpec
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, load_esdf_grid_npz
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter
from run_15e_prepare_and_candidates import M2B1_CACHE_DIR, OBS_REPLAY_DIR


def _build_proxy_spec(proxy_dict: dict[str, Any] | None) -> tuple[EstimatedObjectSpec | None, np.ndarray | None]:
    if not proxy_dict:
        return None, None
    shape = str(proxy_dict['shape'])
    size = tuple(float(v) for v in proxy_dict['size_xyz'])
    spec = EstimatedObjectSpec(
        name='online_target_proxy',
        shape=shape,
        size=size,
    )
    T = np.asarray(proxy_dict['world_pose_4x4'], dtype=np.float64)
    return spec, T


def _compare_b1_b2_grids(g1: UniformESDFGrid, g2: UniformESDFGrid) -> dict[str, Any]:
    s1, s2 = g1.summary_stats(), g2.summary_stats()
    common = g1.observed_mask & g2.observed_mask
    n_c = int(common.sum())
    if n_c == 0:
        return {'common_observed_voxels': 0, 'b1_summary': s1, 'b2_summary': s2}
    d1 = g1.esdf_m[common].astype(np.float64)
    d2 = g2.esdf_m[common].astype(np.float64)
    diff = np.abs(d1 - d2)
    return {
        'b1_hash': g1.map_version_hash(),
        'b2_hash': g2.map_version_hash(),
        'b1_observed_voxels': s1['observed_voxels'],
        'b2_observed_voxels': s2['observed_voxels'],
        'b1_backend_known_voxels': s1.get('backend_known_voxels'),
        'b2_backend_known_voxels': s2.get('backend_known_voxels'),
        'b1_camera_observed_voxels': s1.get('camera_observed_voxels'),
        'b2_camera_observed_voxels': s2.get('camera_observed_voxels'),
        'b2_backend_only_voxels': s2.get('backend_only_voxels'),
        'b2_camera_only_voxels': s2.get('camera_only_voxels'),
        'common_observed_voxels': n_c,
        'only_b1_observed_voxels': int((g1.observed_mask & (~g2.observed_mask)).sum()),
        'only_b2_observed_voxels': int(((~g1.observed_mask) & g2.observed_mask).sum()),
        'sign_agreement_common_observed': round(float(((d1 < 0.0) == (d2 < 0.0)).mean()), 5),
        'mae_mm_common_observed': round(float(diff.mean()) * 1000.0, 3),
        'p95_abs_diff_mm_common_observed': round(float(np.percentile(diff, 95)) * 1000.0, 3),
    }


def _run_candidate_on_backend(
    *,
    adapter: CuRoboHybridSceneAdapter,
    torch_mod: Any,
    seed: int,
    base_pose_w: tuple[float, float, float],
    q_start: np.ndarray,
    static_shapes: list[dict[str, Any]],
    proxy_spec: EstimatedObjectSpec | None,
    proxy_T: np.ndarray | None,
    esdf_grid: UniformESDFGrid | None,
    cand: dict[str, Any],
    traj_out_path: Path,
    max_attempts: int = 2,
) -> dict[str, Any]:
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    torch_mod.cuda.manual_seed_all(seed)

    gap_m = float(cand['pregrasp_opening_m'])
    adapter.set_finger_gap(gap_m)
    load_st = adapter.load_hybrid_scene(
        base_pose_w=base_pose_w,
        cuboid_shapes_world=static_shapes,
        online_target_spec=proxy_spec,
        online_target_world_pose=proxy_T,
        esdf_grid_world=esdf_grid,
        unknown_as_occupied=False,
        force=True,
    )

    eef_pre_w = np.asarray(cand['eef_pregrasp_pos_w'], dtype=np.float64)
    eef_R_w = np.asarray(cand['eef_R_w'], dtype=np.float64)

    # 1) 独立 IK 检查（固定种子，记录目标预抓位在当前混合场景下是否 IK 可达无碰；起点超限时不用超限起点作 seed）
    start_in_lim = adapter.check_q_within_limits(q_start)['within_limits']
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    torch_mod.cuda.manual_seed_all(seed)
    ik_res = adapter.solve_ik_world(
        eef_pos_w=eef_pre_w,
        eef_R_w=eef_R_w,
        base_pose_w=base_pose_w,
        q_seed_rad=(q_start if start_in_lim else None),
        return_seeds=16,
    )
    ik_res['used_q_start_as_seed'] = bool(start_in_lim)

    # 2) 完整预抓位规划（严格执行起点舒适限位检查，绝不悄悄换收臂或裁剪）
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    torch_mod.cuda.manual_seed_all(seed)
    plan_res = adapter.plan_pose_world(
        q_start_rad=q_start,
        eef_pos_w=eef_pre_w,
        eef_R_w=eef_R_w,
        base_pose_w=base_pose_w,
        max_attempts=int(max_attempts),
        enable_graph_attempt=1,
        enforce_start_limits=True,
        return_trajectory_array=True,
        include_waypoint_sphere_audit=True,
    )

    traj_rel_path: str | None = None
    if plan_res.get('success') and 'q_traj_rad' in plan_res:
        q_traj = plan_res.pop('q_traj_rad')
        traj_out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            traj_out_path,
            q_traj_rad=q_traj.astype(np.float64),
            q_start_rad=q_start.astype(np.float64),
            base_pose_w=np.asarray(base_pose_w, dtype=np.float64),
            eef_pregrasp_pos_w=eef_pre_w,
            eef_R_w=eef_R_w,
            pregrasp_opening_m=np.array([gap_m], dtype=np.float64),
        )
        traj_rel_path = str(traj_out_path.name)
    else:
        plan_res.pop('q_traj_rad', None)

    # 压缩每航点明细中重复的大数组，保留完整逐航点关键指标 + 独立 .npz 轨迹
    compact_wp = []
    for idx_w, (cost_w, aud_w) in enumerate(
        zip(
            plan_res.get('per_waypoint_max_collision_cost_m', []),
            plan_res.get('per_waypoint_sphere_audit', []),
        )
    ):
        compact_wp.append({
            'wp_idx': idx_w,
            'max_collision_cost_m': cost_w,
            'min_cuboid_clearance_m': aud_w['min_cuboid_clearance_m'],
            'min_observed_esdf_clearance_m': aud_w['min_observed_esdf_clearance_m'],
            'reliable_min_clearance_m': aud_w['reliable_min_clearance_m'],
            'n_obs': aud_w['n_spheres_observed'],
            'n_unk': aud_w['n_spheres_unknown_in_bounds'],
            'n_oob': aud_w['n_spheres_out_of_bounds'],
        })
    plan_res.pop('per_waypoint_sphere_audit', None)
    plan_res.pop('per_waypoint_max_collision_cost_m', None)
    plan_res['per_waypoint_summary'] = compact_wp

    return {
        'candidate_id': cand['candidate_id'],
        'source_method': cand['source_method'],
        'prefilter_rank': cand['prefilter_rank'],
        'selected_flip_180': cand['selected_flip_180'],
        'grasp_width_m': cand['grasp_width_m'],
        'pregrasp_opening_m': gap_m,
        'tcp_offset_z_m': cand['tcp_offset_z_m'],
        'pregrasp_backoff_m': cand['pregrasp_backoff_m'],
        'scene_load': {
            'update_ms': load_st['update_ms'],
            'transfer_ms': load_st['transfer_ms'],
            'n_cuboids': load_st['n_cuboids'],
            'n_voxels': load_st['n_voxels'],
            'esdf_hash': load_st['esdf'].get('map_version_hash'),
        },
        'ik': ik_res,
        'plan': plan_res,
        'trajectory_file': traj_rel_path,
        # 严格只做预抓位，物理执行字段留空
        'physical_execution': {
            'executed': None,
            'physical_grasp_success': None,
            'physical_collision': None,
        },
    }


def _run_occ_bottle_neighbor_ablation(
    *,
    adapter: CuRoboHybridSceneAdapter,
    torch_mod: Any,
    seed: int,
    out_15e: Path,
    occ_scene_entry: dict[str, Any],
    b1_with_nb: UniformESDFGrid,
    b1_no_nb: UniformESDFGrid,
    b2_with_nb: UniformESDFGrid,
    b2_no_nb: UniformESDFGrid,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """15E.4：occ_bottle 配对验证邻罐对判断的影响（Tier P1 已知半径球探针 + Tier P2 xArm6 机械臂探针 + 预抓规划配对）。"""
    meta = occ_scene_entry['input_meta']
    static_shapes = list(meta['static_fixture_shapes'])
    proxy_spec, proxy_T = _build_proxy_spec(meta['predicted_target_proxy'])
    base_pose_w = tuple(float(v) for v in meta['start_base_pose_w'])
    with np.load(out_15e / meta['npz_file'], allow_pickle=False) as z:
        q_start = np.asarray(z['q_view_actual'], dtype=np.float64)

    # 仅在此隔离诊断分支内读取参考邻物掩膜定位邻罐点云（绝不进入主规划/候选输入）
    with np.load(M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz', allow_pickle=False) as z:
        d = np.asarray(z['depth_m'], dtype=np.float32)
        vd = np.asarray(z['valid_depth'], dtype=bool) & np.isfinite(d) & (d >= 0.05) & (d <= 2.2)
        K = np.asarray(z['K'], dtype=np.float64)
        T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)
        ref_obs = np.asarray(z['obstacle_mask'], dtype=bool)
    obs_pts_w = transform_points(backproject(d, K, ref_obs & vd), T_wo)
    # 聚焦前景邻罐簇（manifest.json: occluder_xy = [0.95, 0.045]，排除远处背景障碍）
    can_pts = obs_pts_w[(obs_pts_w[:, 0] < 1.05) & (obs_pts_w[:, 1] < 0.20) & (obs_pts_w[:, 2] >= 0.505)]
    can_min = can_pts.min(axis=0)
    can_max = can_pts.max(axis=0)
    can_med = np.median(can_pts, axis=0)
    # 选邻罐表面观测中位点作为重叠加探锚点
    # 邻罐表面在约 x=0.92..0.96, y=0.016..0.06, z=0.50..0.605；瓶子在 x=1.08, y=0.0
    p_overlap_surface = np.array([float(can_med[0]), float(can_med[1]), 0.575], dtype=np.float64)
    p_overlap_interior = np.array([float(can_med[0]) + 0.015, float(can_med[1]) + 0.012, 0.565], dtype=np.float64)
    p_near_15mm = np.array([float(can_min[0]) - 0.015, float(can_med[1]), 0.575], dtype=np.float64)
    p_near_28mm = np.array([float(can_min[0]) - 0.028, float(can_med[1]), 0.575], dtype=np.float64)
    p_far_free = np.array([0.815, -0.195, 0.715], dtype=np.float64)

    probe_defs = [
        ('overlap_can_surface', p_overlap_surface, 0.020),
        ('overlap_can_interior', p_overlap_interior, 0.020),
        ('near_can_front_15mm', p_near_15mm, 0.020),
        ('near_can_front_28mm', p_near_28mm, 0.020),
        ('far_from_neighbor_free', p_far_free, 0.020),
    ]
    sph_arr = np.array([[p[0], p[1], p[2], r] for _, p, r in probe_defs], dtype=np.float64)

    # 1) 在仅有静态桌体+预测目标代理的场景下构造 Tier P2 xArm6 机械臂构型探针（确保三构型对静态桌体与目标代理均无碰！）
    adapter.set_finger_gap(0.080)
    adapter.load_hybrid_scene(
        base_pose_w=base_pose_w,
        cuboid_shapes_world=static_shapes,
        online_target_spec=proxy_spec,
        online_target_world_pose=proxy_T,
        esdf_grid_world=None,
        force=True,
    )

    # 构造 3 个机械臂探针位姿（均用水平接近 +X 且腕部相机支架朝上 +Z，即 closing=-Y，指尖中心 z=0.585 m）：
    R_horiz = build_grasp_rotation(np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]))
    arm_probe_configs: list[dict[str, Any]] = []
    for pname, target_tip_w in (
        ('arm_overlap_neighbor', np.array([0.945, 0.040, 0.585])),
        ('arm_near_neighbor', np.array([0.895, 0.035, 0.585])),
        ('arm_far_from_neighbor_eef', np.array([0.935, -0.220, 0.620])),
    ):
        eef_w = target_tip_w - np.array([0.145, 0.0, 0.0])  # fingertip ~0.162m, finger center ~0.1285m
        np.random.seed(seed)
        torch_mod.manual_seed(seed)
        ik_p = adapter.solve_ik_world(
            eef_pos_w=eef_w, eef_R_w=R_horiz, base_pose_w=base_pose_w, q_seed_rad=q_start, return_seeds=24,
        )
        if ik_p['ik_success'] and not ik_p.get('best_in_collision', True):
            arm_probe_configs.append({
                'probe_name': pname,
                'target_tip_w': [round(float(v), 4) for v in target_tip_w],
                'eef_pos_w': [round(float(v), 4) for v in eef_w],
                'q_rad': ik_p['best_q_rad'],
                'ik_pos_err_mm': ik_p['best_eef_pos_err_mm'],
                'cuboid_only_in_collision': ik_p['best_in_collision'],
            })
        else:
            arm_probe_configs.append({
                'probe_name': pname,
                'target_tip_w': [round(float(v), 4) for v in target_tip_w],
                'eef_pos_w': [round(float(v), 4) for v in eef_w],
                'q_rad': None,
                'ik_failed_on_cuboid_only': True,
            })
    # 始终包含 q_view_actual 作为远离邻物的真实观测构型对照
    arm_probe_configs.append({
        'probe_name': 'arm_far_q_view_actual',
        'target_tip_w': None,
        'eef_pos_w': None,
        'q_rad': [round(float(v), 6) for v in q_start],
        'cuboid_only_in_collision': False,
    })

    valid_arm_probes = [p for p in arm_probe_configs if p['q_rad'] is not None]
    q_arm_batch = np.array([p['q_rad'] for p in valid_arm_probes], dtype=np.float64)

    # 2) 在 5 种场景表示上运行完全相同的 Tier P1 球探针与 Tier P2 机械臂探针
    conditions = [
        ('cuboid_plus_target_proxy_only', None),
        ('b1_with_neighbor', b1_with_nb),
        ('b1_neighbor_removed_diag_only', b1_no_nb),
        ('b2_with_neighbor', b2_with_nb),
        ('b2_neighbor_removed_diag_only', b2_no_nb),
    ]
    tier_p1_spheres: dict[str, Any] = {}
    tier_p2_arm: dict[str, Any] = {}
    for cname, g_esdf in conditions:
        adapter.set_finger_gap(0.080)
        adapter.load_hybrid_scene(
            base_pose_w=base_pose_w,
            cuboid_shapes_world=static_shapes,
            online_target_spec=proxy_spec,
            online_target_world_pose=proxy_T,
            esdf_grid_world=g_esdf,
            unknown_as_occupied=False,
            force=True,
        )
        sq = adapter.query_world_spheres_collision(sph_arr, base_pose_w, activation_distance_m=0.0)
        tier_p1_spheres[cname] = [
            {
                'probe_name': probe_defs[i][0],
                'center_w': [round(float(v), 4) for v in probe_defs[i][1]],
                'radius_m': probe_defs[i][2],
                'in_collision': sq['in_collision'][i],
                'sphere_cost_m': sq['sphere_cost_m'][i],
                'audit': sq['sphere_audits'][i],
            }
            for i in range(len(probe_defs))
        ]

        aq = adapter.query_xarm6_collision(q_arm_batch, activation_distance_m=0.0, include_sphere_audit=True)
        tier_p2_arm[cname] = [
            {
                'probe_name': valid_arm_probes[i]['probe_name'],
                'in_collision': aq['in_collision'][i],
                'max_sphere_cost_m': aq['max_sphere_cost'][i],
                'n_colliding_spheres': aq['n_colliding_spheres'][i],
                'sphere_audit': aq['per_config_sphere_audit'][i],
            }
            for i in range(len(valid_arm_probes))
        ]

    # 3) 配对预抓规划消融：在去掉邻物诊断图上重跑同一批冻结 occ_bottle 候选，对照规划结果差异
    ablation_plans: dict[str, Any] = {}
    for mname in ('offcenter_analytical', 'edgegrasp_std'):
        fcands = occ_scene_entry['methods'].get(mname, {}).get('frozen_candidates', [])
        ablation_plans[mname] = {}
        for cname, g_esdf in (
            ('b1_neighbor_removed_diag_only', b1_no_nb),
            ('b2_neighbor_removed_diag_only', b2_no_nb),
        ):
            ablation_plans[mname][cname] = [
                _run_candidate_on_backend(
                    adapter=adapter,
                    torch_mod=torch_mod,
                    seed=seed,
                    base_pose_w=base_pose_w,
                    q_start=q_start,
                    static_shapes=static_shapes,
                    proxy_spec=proxy_spec,
                    proxy_T=proxy_T,
                    esdf_grid=g_esdf,
                    cand=c,
                    traj_out_path=out_15e / 'trajectories' / f'occ_bottle_diag_no_nb__{mname}__{c["candidate_id"]}__{cname}.npz',
                    max_attempts=max_attempts,
                )
                for c in fcands
            ]

    return {
        'diagnostic_isolation_notice': (
            'neighbor_removed_diag_only maps exclude m2b1_obs_cache_17/occ_bottle_V_side_oblique.npz::obstacle_mask '
            'SOLELY for paired causal ablation of the unrecognized neighbor can. Reference masks were NEVER fed into '
            'main candidate generation or main planning.'
        ),
        'can_cluster_diagnostic_bounds_w': {
            'n_can_points': int(len(can_pts)),
            'min_xyz': [round(float(v), 4) for v in can_min],
            'max_xyz': [round(float(v), 4) for v in can_max],
            'median_xyz': [round(float(v), 4) for v in can_med],
        },
        'tier_p1_known_radius_sphere_probes': tier_p1_spheres,
        'tier_p2_xarm6_arm_probes_defs': arm_probe_configs,
        'tier_p2_xarm6_arm_probes': tier_p2_arm,
        'paired_pregrasp_planning_neighbor_removed_diag_only': ablation_plans,
    }


def _run_c10_negative_neighbor_probe(
    *,
    adapter: CuRoboHybridSceneAdapter,
    b1_c10: UniformESDFGrid,
    b2_c10: UniformESDFGrid,
) -> dict[str, Any]:
    """C10 负例隔离诊断探针：保留无目标拒绝，验证未识别目标盒与邻罐在双后端均触发碰撞。"""
    c10_dir = OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor'
    om = json.loads((c10_dir / 'online_meta.json').read_text(encoding='utf-8'))
    v0 = om['views'][0]
    with np.load(c10_dir / v0['file'], allow_pickle=False) as z:
        d = np.asarray(z['depth_m'], dtype=np.float32)
        vd = np.asarray(z['valid_depth'], dtype=bool) & np.isfinite(d) & (d >= 0.05) & (d <= 2.2)
        K = np.asarray(z['K'], dtype=np.float64)
        T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)
        ref_t = np.asarray(z['target_mask'], dtype=bool)
        ref_o = np.asarray(z['obstacle_mask'], dtype=bool)
        bp = tuple(float(x) for x in z['base_pose_w'])
    t_pts = transform_points(backproject(d, K, ref_t & vd), T_wo)
    o_pts = transform_points(backproject(d, K, ref_o & vd), T_wo)
    p_tgt = np.median(t_pts, axis=0)
    p_nb = np.median(o_pts, axis=0)
    p_free = np.array([0.82, 0.0, 0.68], dtype=np.float64)  # 货架前方空旷区
    probe_defs = [
        ('c10_unrecognized_target_box', p_tgt, 0.020),
        ('c10_unrecognized_neighbor_can', p_nb, 0.020),
        ('c10_shelf_front_free_space', p_free, 0.020),
    ]
    sph_arr = np.array([[p[0], p[1], p[2], r] for _, p, r in probe_defs], dtype=np.float64)
    static_shapes = list(om.get('static_fixture_shapes', []))

    res_by_backend: dict[str, Any] = {}
    for cname, g_esdf in (
        ('static_shelf_only', None),
        ('b1_curobo_no_target_excluded', b1_c10),
        ('b2_nvblox_no_target_excluded', b2_c10),
    ):
        adapter.load_hybrid_scene(
            base_pose_w=bp,
            cuboid_shapes_world=static_shapes,
            esdf_grid_world=g_esdf,
            unknown_as_occupied=False,
            force=True,
        )
        sq = adapter.query_world_spheres_collision(sph_arr, bp, activation_distance_m=0.0)
        res_by_backend[cname] = [
            {
                'probe_name': probe_defs[i][0],
                'center_w': [round(float(v), 4) for v in probe_defs[i][1]],
                'radius_m': probe_defs[i][2],
                'in_collision': sq['in_collision'][i],
                'sphere_cost_m': sq['sphere_cost_m'][i],
                'audit': sq['sphere_audits'][i],
            }
            for i in range(len(probe_defs))
        ]
    return {
        'perception_gate_blocked': True,
        'target_excluded_from_env': False,
        'diagnostic_probe_source': 'C10 view_0 ref masks used SOLELY to locate diagnostic sphere probes',
        'results_by_backend': res_by_backend,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15E-3 B1 vs B2 pregrasp planning + 15E-4 neighbor ablation.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    import torch

    out_15e = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15e',
        sentinel_files=('15e_planning_and_ablation_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    frozen = json.loads((out_15e / 'frozen_candidates.json').read_text(encoding='utf-8'))
    maps_b1 = out_15e / 'maps' / 'b1_curobo'
    maps_b2 = out_15e / 'maps' / 'b2_nvblox'

    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=80,
        max_voxel_dims_m=(1.0, 1.0, 0.7),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=2,
    )

    scene_map_ids = {
        'C06_mug_2view_yoloe_broad': 'C06_env_pred_excluded',
        'occ_bottle_1view_yoloe_broad': 'occ_bottle_env_pred_excluded',
    }

    pregrasp_results: dict[str, Any] = {}
    map_comparisons: dict[str, Any] = {}

    for sid, mid in scene_map_ids.items():
        sc = frozen['scenes'][sid]
        meta = sc['input_meta']
        static_shapes = list(meta['static_fixture_shapes'])
        proxy_spec, proxy_T = _build_proxy_spec(meta['predicted_target_proxy'])
        base_pose_w = tuple(float(v) for v in meta['start_base_pose_w'])
        with np.load(out_15e / meta['npz_file'], allow_pickle=False) as z:
            q_start = np.asarray(z['q_view_actual'], dtype=np.float64)

        g1 = load_esdf_grid_npz(maps_b1 / f'{mid}.npz')
        g2 = load_esdf_grid_npz(maps_b2 / f'{mid}.npz')
        map_comparisons[mid] = _compare_b1_b2_grids(g1, g2)

        pregrasp_results[sid] = {
            'start_base_pose_w': list(base_pose_w),
            'start_q_view_actual_check': meta['start_q_view_actual_check'],
            'predicted_target_proxy': meta['predicted_target_proxy'],
            'methods': {},
        }

        for mname in ('offcenter_analytical', 'edgegrasp_std'):
            mobj = sc['methods'][mname]
            fcands = mobj.get('frozen_candidates', [])
            if not fcands:
                pregrasp_results[sid]['methods'][mname] = {
                    'funnel': mobj.get('funnel'),
                    'stopped_stage': mobj.get('funnel', {}).get('status', 'no_frozen_candidates'),
                    'per_backend': {},
                }
                print(f'[15E-3] {sid} | {mname:20s} | STOPPED before planning ({mobj.get("funnel", {}).get("status")})')
                continue

            per_backend: dict[str, list[dict[str, Any]]] = {}
            for bname, g_esdf in (
                ('cuboid_plus_target_proxy', None),
                ('b1_curobo_hybrid', g1),
                ('b2_nvblox_hybrid', g2),
            ):
                rows = []
                for cand in fcands:
                    r = _run_candidate_on_backend(
                        adapter=adapter,
                        torch_mod=torch,
                        seed=int(args.seed),
                        base_pose_w=base_pose_w,
                        q_start=q_start,
                        static_shapes=static_shapes,
                        proxy_spec=proxy_spec,
                        proxy_T=proxy_T,
                        esdf_grid=g_esdf,
                        cand=cand,
                        traj_out_path=out_15e / 'trajectories' / f'{sid}__{mname}__{cand["candidate_id"]}__{bname}.npz',
                        max_attempts=int(args.max_attempts),
                    )
                    rows.append(r)
                per_backend[bname] = rows
                n_ik = sum(1 for r in rows if r['ik']['ik_success'])
                n_ok = sum(1 for r in rows if r['plan']['success'])
                n_blk = sum(1 for r in rows if r['plan'].get('blocked_reason') == 'start_joint_limit_violation')
                print(
                    f'[15E-3] {sid:28s} | {mname:20s} | {bname:24s} '
                    f'| cand={len(rows)} | ik={n_ik}/{len(rows)} | plan_ok={n_ok}/{len(rows)} | start_lim_blk={n_blk}'
                )
            pregrasp_results[sid]['methods'][mname] = {
                'funnel': mobj.get('funnel'),
                'per_backend': per_backend,
            }

    # 15E.4: occ_bottle 配对邻罐消融
    g1_ob_with = load_esdf_grid_npz(maps_b1 / 'occ_bottle_env_pred_excluded.npz')
    g1_ob_no = load_esdf_grid_npz(maps_b1 / 'occ_bottle_env_neighbor_removed_diag_only.npz')
    g2_ob_with = load_esdf_grid_npz(maps_b2 / 'occ_bottle_env_pred_excluded.npz')
    g2_ob_no = load_esdf_grid_npz(maps_b2 / 'occ_bottle_env_neighbor_removed_diag_only.npz')
    occ_ablation = _run_occ_bottle_neighbor_ablation(
        adapter=adapter,
        torch_mod=torch,
        seed=int(args.seed),
        out_15e=out_15e,
        occ_scene_entry=frozen['scenes']['occ_bottle_1view_yoloe_broad'],
        b1_with_nb=g1_ob_with,
        b1_no_nb=g1_ob_no,
        b2_with_nb=g2_ob_with,
        b2_no_nb=g2_ob_no,
        max_attempts=int(args.max_attempts),
    )

    # C10 负例邻物防碰保留探针
    g1_c10 = load_esdf_grid_npz(maps_b1 / 'C10_env_no_target_excluded.npz')
    g2_c10 = load_esdf_grid_npz(maps_b2 / 'C10_env_no_target_excluded.npz')
    map_comparisons['C10_env_no_target_excluded'] = _compare_b1_b2_grids(g1_c10, g2_c10)
    c10_neg_probe = _run_c10_negative_neighbor_probe(adapter=adapter, b1_c10=g1_c10, b2_c10=g2_c10)

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    adapter.destroy()

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'protocol': {
            'seed': int(args.seed),
            'max_attempts': int(args.max_attempts),
            'limit_mode': 'comfort',
            'esdf_voxel_size_m': 0.010,
            'tsdf_voxel_size_m': 0.010,
            'truncation_distance_m': 0.030,
            'enforce_start_limits_no_swap': True,
            'physical_execution_performed': False,
            'planner_peak_vram_mb': peak_vram_mb,
        },
        'b1_vs_b2_10mm_map_comparisons': map_comparisons,
        'pregrasp_planning_results': pregrasp_results,
        'occ_bottle_neighbor_ablation_15e4': occ_ablation,
        'c10_negative_control_probe': c10_neg_probe,
    }
    out_json = out_15e / '15e_planning_and_ablation_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15E-3/4] Complete. Saved report to {out_json} (peak VRAM {peak_vram_mb} MB)')


if __name__ == '__main__':
    main()
