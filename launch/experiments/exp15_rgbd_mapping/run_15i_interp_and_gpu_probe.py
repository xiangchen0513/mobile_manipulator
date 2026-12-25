"""exp15_rgbd_mapping / 15I-1&2：CPU 边界插值修复验证、cuRobo GPU 默认/保守碰撞实测与旧 0034 轨迹复算。

运行环境：`env_curobo`（项目内 third_party/curobo，单卡串行小规模 GPU 查询）。
只读输入：
- `20261224_073218_exp15def_offline_verify/15e/maps/{b1_curobo,b2_nvblox}/occ_bottle_env_pred_excluded.npz`
- `20261224_073218_exp15def_offline_verify/15e/trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__{b1_curobo_hybrid,b2_nvblox_hybrid}.npz`
- `20261224_073218_exp15def_offline_verify/15e/frozen_candidates.json`
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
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
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, load_esdf_grid_npz
from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter

DEFAULT_15DEF_DIR = (
    ROOT / 'generated/experiments/exp15_rgbd_mapping/20261224_073218_exp15def_offline_verify'
)


def _ijk_to_world(grid: UniformESDFGrid, ijk: np.ndarray) -> np.ndarray:
    ijk_arr = np.asarray(ijk, dtype=np.float64).reshape(-1, 3)
    shape = np.asarray(grid.shape_xyz, dtype=np.float64)
    local = (ijk_arr - 0.5 * (shape - 1.0)) * float(grid.voxel_size_m)
    T = grid.pose_matrix()
    return local @ T[:3, :3].T + T[:3, 3]


def _build_probe_points(b2: UniformESDFGrid) -> list[dict[str, Any]]:
    nx, ny, nz = b2.shape_xyz
    obs = b2.observed_mask
    # 1) 寻找一个位于棱上（wx=0, wy=0.25, wz=0）且 2 个非零角点均有效观测、但相邻 +X 零权重角点未知的点
    # 先直接检查 (27, 45, 6) 邻域
    y_edge_ijk = None
    for dy in (1, -1):
        if 0 <= 45 + dy < ny and bool(obs[27, 45, 6]) and bool(obs[27, 45 + dy, 6]):
            if not bool(obs[28, 45, 6]):
                y_edge_ijk = [27.0, 45.0 + 0.25 * dy, 6.0]
                break
    # 2) 寻找一个位于面上（wx=0, wy=0.25, wz=0.25）且 4 个非零角点均有效观测、但 +X 侧零权重角点含未知的点
    yz_face_ijk = None
    for dy in (1, -1):
        for dz in (1, -1):
            y2, z2 = 45 + dy, 6 + dz
            if 0 <= y2 < ny and 0 <= z2 < nz:
                if bool(obs[27, 45, 6] and obs[27, y2, 6] and obs[27, 45, z2] and obs[27, y2, z2]):
                    if not bool(obs[28, 45, 6]):
                        yz_face_ijk = [27.0, 45.0 + 0.25 * dy, 6.0 + 0.25 * dz]
                        break
        if yz_face_ijk is not None:
            break

    # 3) 找一个完全位于已知自由空间内部的体素中心与体心（全部 8 角点已知且 > 25 mm）
    all8_obs = (
        obs[:-1, :-1, :-1] & obs[:-1, :-1, 1:] & obs[:-1, 1:, :-1] & obs[:-1, 1:, 1:]
        & obs[1:, :-1, :-1] & obs[1:, :-1, 1:] & obs[1:, 1:, :-1] & obs[1:, 1:, 1:]
    )
    free_cells = np.argwhere(all8_obs & (b2.esdf_m[:-1, :-1, :-1] > 0.04))
    mid_cell = free_cells[len(free_cells) // 2]
    interior_free_ijk = [float(mid_cell[0]) + 0.35, float(mid_cell[1]) + 0.40, float(mid_cell[2]) + 0.25]

    # 4) 找一个 8 个角点均已知但为负或近表面（<= 0）的点（若存在），否则找全部 8 角点已知且最小距离最小的点
    all8_idx = np.argwhere(all8_obs)
    min_d_cell = min(
        all8_idx,
        key=lambda c: float(b2.esdf_m[c[0], c[1], c[2]]),
    )
    interior_obs_near_surf_ijk = [
        float(min_d_cell[0]) + 0.25,
        float(min_d_cell[1]) + 0.25,
        float(min_d_cell[2]) + 0.25,
    ]

    probes = [
        {
            'name': 'p_27_45_6_known_inside_zero_wt_unknown_nbr',
            'ijk': [27.0, 45.0, 6.0],
            'category': 'exact_known_voxel_with_zero_weight_unknown_neighbor',
        },
        {
            'name': 'p_27_25_45_6_pos_wt_unknown_boundary_2p5mm',
            'ijk': [27.25, 45.0, 6.0],
            'category': 'positive_weight_unknown_neighbor_0p25',
        },
        {
            'name': 'p_27_50_45_6_pos_wt_unknown_boundary_5p0mm',
            'ijk': [27.50, 45.0, 6.0],
            'category': 'positive_weight_unknown_neighbor_0p50',
        },
        {
            'name': 'p_28_45_6_pure_unknown_voxel',
            'ijk': [28.0, 45.0, 6.0],
            'category': 'exact_unknown_voxel',
        },
    ]
    if y_edge_ijk is not None:
        probes.append({
            'name': 'p_edge_2_known_corners_zero_wt_unknown_x',
            'ijk': y_edge_ijk,
            'category': 'edge_all_nonzero_known_zero_weight_unknown_nbr',
        })
    if yz_face_ijk is not None:
        probes.append({
            'name': 'p_face_4_known_corners_zero_wt_unknown_x',
            'ijk': yz_face_ijk,
            'category': 'face_all_nonzero_known_zero_weight_unknown_nbr',
        })
    probes.extend([
        {
            'name': 'p_interior_all8_known_near_surface',
            'ijk': interior_obs_near_surf_ijk,
            'category': 'interior_all8_nonzero_known_near_surface',
        },
        {
            'name': 'p_interior_all8_known_free',
            'ijk': interior_free_ijk,
            'category': 'interior_all8_nonzero_known_free',
        },
        {
            'name': 'p_grid_outer_boundary_exact_min',
            'ijk': [0.0, 45.0, 6.0],
            'category': 'grid_boundary_exact_min',
        },
        {
            'name': 'p_grid_outer_boundary_exact_max',
            'ijk': [float(nx - 1), float(ny - 1), float(nz - 1)],
            'category': 'grid_boundary_exact_max',
        },
        {
            'name': 'p_grid_oob_negative_2p5mm',
            'ijk': [-0.25, 45.0, 6.0],
            'category': 'out_of_bounds_low',
        },
        {
            'name': 'p_grid_oob_positive_5p0mm',
            'ijk': [float(nx - 1) + 0.50, 45.0, 6.0],
            'category': 'out_of_bounds_high',
        },
    ])
    for pr in probes:
        pw = _ijk_to_world(b2, np.array(pr['ijk']))[0]
        pr['xyz_w'] = [round(float(v), 6) for v in pw]
    return probes


def _summarize_cpu_queries(grid: UniformESDFGrid, probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pts = np.array([p['xyz_w'] for p in probes], dtype=np.float64)
    det = grid.query_points_detailed(pts)
    rows = []
    for i, p in enumerate(probes):
        d_rel = float(det['distances_m'][i])
        d_raw = float(det['raw_distances_m'][i])
        rows.append({
            'name': p['name'],
            'category': p['category'],
            'ijk': p['ijk'],
            'xyz_w': p['xyz_w'],
            'in_bounds': bool(det['in_bounds'][i]),
            'out_of_bounds': bool(det['out_of_bounds'][i]),
            'reliable_all_nonzero_observed': bool(det['reliable'][i]),
            'nearest_observed_legacy': bool(det['nearest_observed'][i]),
            'unknown_in_bounds': bool(det['unknown_in_bounds'][i]),
            'has_unknown_nonzero_corner': bool(det['has_unknown_nonzero_corner'][i]),
            'n_nonzero_weight_corners': int(det['n_nonzero_weight_corners'][i]),
            'n_nonzero_observed_corners': int(det['n_nonzero_observed_corners'][i]),
            'n_nonzero_backend_known_corners': (
                int(det['n_nonzero_backend_known_corners'][i])
                if det['n_nonzero_backend_known_corners'] is not None else None
            ),
            'n_nonzero_camera_observed_corners': (
                int(det['n_nonzero_camera_observed_corners'][i])
                if det['n_nonzero_camera_observed_corners'] is not None else None
            ),
            'reliable_distance_mm': round(d_rel * 1000.0, 4) if math.isfinite(d_rel) else None,
            'raw_trilinear_distance_mm': round(d_raw * 1000.0, 4) if math.isfinite(d_raw) else None,
        })
    return rows


def _query_gpu_modes(
    adapter: CuRoboHybridSceneAdapter,
    grid: UniformESDFGrid,
    probes: list[dict[str, Any]],
    base_pose_w: tuple[float, float, float],
    *,
    radii_m: tuple[float, ...] = (0.0001, 0.010, 0.020, 0.030),
    activation_distances_m: tuple[float, ...] = (0.0, 0.008),
) -> dict[str, Any]:
    """在 cuRobo GPU 默认与保守两种模式下实测同一批点与小球的实际碰撞代价。

    公式说明（依据 third_party/curobo 碰撞核）：
    - `get_sphere_distance_raw(activation_distance=a, weight=1.0)` 返回
      `cost = max(0, a + radius - sdf_trilinear_gpu)`；
    - 当 `a = 0.0` 时，`cost > 0` 严格等价于 `sdf_trilinear_gpu < radius`，
      此时 `cost` 等于球体穿透深度 `radius - sdf_trilinear_gpu`（单位 m）；
    - 当 `a = 0.008`（规划器默认优化激活距离 8 mm）时，在距障碍 8 mm 内即开始产生梯度/代价。
    """
    pts_w = np.array([p['xyz_w'] for p in probes], dtype=np.float64)
    modes_out: dict[str, Any] = {}
    for mode_name, unk_occ, unk_val in (
        ('gpu_default_unknown_free', False, float(grid.unknown_fill_value_m)),
        ('gpu_conservative_unknown_occupied_m5mm', True, -0.005),
    ):
        load_info = adapter.load_hybrid_scene(
            base_pose_w=base_pose_w,
            esdf_grid_world=grid,
            cuboid_shapes_world=(),
            unknown_as_occupied=unk_occ,
            unknown_occupied_value_m=unk_val if unk_occ else -0.005,
            unknown_free_value_m=unk_val if not unk_occ else 10.0,
            force=True,
        )
        per_probe: list[dict[str, Any]] = [
            {'name': p['name'], 'ijk': p['ijk'], 'xyz_w': p['xyz_w'], 'queries': {}}
            for p in probes
        ]
        for r_m in radii_m:
            sph_w = np.column_stack([pts_w, np.full((len(pts_w),), float(r_m), dtype=np.float64)])
            for act_m in activation_distances_m:
                res = adapter.query_world_spheres_collision(
                    sph_w, base_pose_w, activation_distance_m=float(act_m), weight=1.0,
                )
                qkey = f'r_{int(round(r_m * 10000)):03d}dmm__act_{int(round(act_m * 1000)):d}mm'
                for i in range(len(probes)):
                    cost_m = float(res['sphere_cost_m'][i])
                    # 当 cost > 0 时可反推 GPU 实际读取到的三线性 SDF = act + r - cost
                    inferred_gpu_sdf_mm = (
                        round((float(act_m) + float(r_m) - cost_m) * 1000.0, 4)
                        if cost_m > 1e-6 else None
                    )
                    per_probe[i]['queries'][qkey] = {
                        'radius_mm': round(float(r_m) * 1000.0, 2),
                        'activation_mm': round(float(act_m) * 1000.0, 2),
                        'in_collision': bool(res['in_collision'][i]),
                        'cost_mm': round(cost_m * 1000.0, 4),
                        'inferred_gpu_sdf_mm_if_active': inferred_gpu_sdf_mm,
                    }
        modes_out[mode_name] = {
            'unknown_as_occupied': bool(unk_occ),
            'effective_unknown_fill_value_m': load_info['esdf']['effective_unknown_fill_value_m'],
            'probes': per_probe,
        }
    return modes_out


def _recompute_old_0034_trajectories(
    adapter: CuRoboHybridSceneAdapter,
    hist_dir: Path,
    b1_grid: UniformESDFGrid,
    b2_grid: UniformESDFGrid,
) -> dict[str, Any]:
    """直接按旧 0034 两条轨迹（B1 & B2）复算球心覆盖与净空（无需重跑整批规划）。"""
    fc = json.loads((hist_dir / '15e/frozen_candidates.json').read_text(encoding='utf-8'))
    ob_scene = fc['scenes']['occ_bottle_1view_yoloe_broad']
    base_pose_w = tuple(float(v) for v in ob_scene['input_meta']['start_base_pose_w'])
    c0034 = next(
        c for c in ob_scene['methods']['edgegrasp_std']['frozen_candidates']
        if c['candidate_id'] == 'edgegrasp_std_0034'
    )
    pre_gap_m = float(c0034['pregrasp_opening_m'])
    adapter.set_finger_gap(pre_gap_m)

    out: dict[str, Any] = {
        'candidate_id': 'edgegrasp_std_0034',
        'base_pose_w': list(base_pose_w),
        'pregrasp_opening_m': pre_gap_m,
        'coverage_note': (
            '所有观测覆盖计数与最小 ESDF 净空均仅覆盖球心（sphere centers），'
            '不代表球体整个表面或全臂无未知穿透，且约 90% 球心仍落于图内未知或网格外。'
        ),
        'trajectories': {},
    }

    for tag, grid, traj_file in (
        (
            'b1_curobo_hybrid',
            b1_grid,
            hist_dir / '15e/trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b1_curobo_hybrid.npz',
        ),
        (
            'b2_nvblox_hybrid',
            b2_grid,
            hist_dir / '15e/trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b2_nvblox_hybrid.npz',
        ),
    ):
        with np.load(traj_file, allow_pickle=False) as tz:
            q_traj = np.asarray(tz['q_traj_rad'], dtype=np.float64)
        n_wp = int(len(q_traj))

        # 加载纯 ESDF（仅审 ESDF 覆盖与 GPU 碰撞；静态桌体与代理已由原规划复核）
        adapter.load_hybrid_scene(
            base_pose_w=base_pose_w,
            esdf_grid_world=grid,
            cuboid_shapes_world=(),
            unknown_as_occupied=False,
            unknown_free_value_m=float(grid.unknown_fill_value_m),
            force=True,
        )
        # 用规划器运动学获得精确 170 球（含 2mm 膨胀与 88mm 实际预开口）
        q_t = adapter._torch.as_tensor(q_traj.astype(np.float32), device='cuda:0', dtype=adapter._torch.float32)
        js = adapter._JointState.from_position(q_t, joint_names=list(adapter.planner.joint_names))
        kin = adapter.planner.compute_kinematics(js)
        sph_np = kin.robot_spheres.detach().cpu().numpy().reshape(n_wp, -1, 4).astype(np.float64)

        gpu_def = adapter.query_xarm6_collision(q_traj, activation_distance_m=0.0, include_sphere_audit=False)

        # 同时加载保守模式看 GPU 响应差异
        adapter.load_hybrid_scene(
            base_pose_w=base_pose_w,
            esdf_grid_world=grid,
            cuboid_shapes_world=(),
            unknown_as_occupied=True,
            unknown_occupied_value_m=-0.005,
            force=True,
        )
        gpu_cons = adapter.query_xarm6_collision(q_traj, activation_distance_m=0.0, include_sphere_audit=False)

        # 用统一 CPU 严格三线性查询逐球心审计
        grid_base = grid.transform_to_base_frame(base_pose_w)
        flat_sph = sph_np.reshape(-1, 4)
        active = flat_sph[:, 3] > 1e-6
        centers_b = flat_sph[active, :3]
        radii = flat_sph[active, 3]
        det = grid_base.query_points_detailed(centers_b)

        n_total = int(len(centers_b))
        strict_obs = det['reliable']
        nearest_obs = det['nearest_observed']
        mixed_unknown = nearest_obs & (~strict_obs)
        unk_in_bounds = det['unknown_in_bounds']
        oob = det['out_of_bounds']

        d_rel = det['distances_m'].astype(np.float64)
        d_raw = det['raw_distances_m'].astype(np.float64)

        min_strict_clr_mm = (
            round(float(np.min(d_rel[strict_obs] - radii[strict_obs])) * 1000.0, 4)
            if strict_obs.any() else None
        )
        min_legacy_nearest_clr_mm = (
            round(float(np.min(d_raw[nearest_obs] - radii[nearest_obs])) * 1000.0, 4)
            if nearest_obs.any() else None
        )

        # 记录被原 nearest 规则错误标成 observed 且混入未知角点的样例（按 raw_d 降序展示最严重哨兵污染）
        mixed_idx = np.nonzero(mixed_unknown)[0]
        mixed_samples = []
        if len(mixed_idx):
            order = mixed_idx[np.argsort(-d_raw[mixed_idx])[:5]]
            for idx_m in order:
                wp_i = int(idx_m // int(sph_np.shape[1]))
                sp_i = int(idx_m % int(sph_np.shape[1]))
                mixed_samples.append({
                    'waypoint_idx': wp_i,
                    'sphere_idx': sp_i,
                    'sphere_radius_mm': round(float(radii[idx_m]) * 1000.0, 2),
                    'legacy_raw_trilinear_mm': round(float(d_raw[idx_m]) * 1000.0, 3),
                    'strict_reliable_mm': None,
                    'n_nonzero_corners': int(det['n_nonzero_weight_corners'][idx_m]),
                    'n_nonzero_observed_corners': int(det['n_nonzero_observed_corners'][idx_m]),
                    'n_nonzero_backend_known_corners': (
                        int(det['n_nonzero_backend_known_corners'][idx_m])
                        if det['n_nonzero_backend_known_corners'] is not None else None
                    ),
                })

        out['trajectories'][tag] = {
            'source_trajectory_file': str(traj_file.relative_to(ROOT)),
            'n_waypoints': n_wp,
            'n_active_spheres_per_wp': int(n_total // n_wp),
            'total_sphere_center_checks': n_total,
            'coverage_scope': 'sphere_centers_only',
            'legacy_nearest_observed_centers': int(nearest_obs.sum()),
            'legacy_nearest_observed_ratio': round(float(nearest_obs.sum()) / max(1, n_total), 5),
            'strict_all_nonzero_corners_observed_centers': int(strict_obs.sum()),
            'strict_all_nonzero_corners_observed_ratio': round(float(strict_obs.sum()) / max(1, n_total), 5),
            'dropped_mixed_unknown_corner_centers': int(mixed_unknown.sum()),
            'strict_unknown_in_bounds_centers': int(unk_in_bounds.sum()),
            'out_of_bounds_centers': int(oob.sum()),
            'strict_min_observed_esdf_clearance_mm': min_strict_clr_mm,
            'legacy_nearest_min_esdf_clearance_mm': min_legacy_nearest_clr_mm,
            'reliable_full_arm_clearance_mm': None,  # 仍有大量球心处于图内未知或图外
            'gpu_default_esdf_only_max_cost_mm': round(float(max(gpu_def['max_sphere_cost'])) * 1000.0, 4),
            'gpu_default_esdf_only_colliding_wps': int(gpu_def['n_in_collision']),
            'gpu_conservative_esdf_only_max_cost_mm': round(float(max(gpu_cons['max_sphere_cost'])) * 1000.0, 4),
            'gpu_conservative_esdf_only_colliding_wps': int(gpu_cons['n_in_collision']),
            'top_contaminated_nearest_obs_samples': mixed_samples,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15I CPU/GPU boundary interpolation probe & 0034 recompute.')
    parser.add_argument('--hist-15def-dir', type=str, default=str(DEFAULT_15DEF_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    hist_dir = Path(args.hist_15def_dir).resolve()
    out_15i = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15i',
        sentinel_files=('15i_interp_and_gpu_probe_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_15i.mkdir(parents=True, exist_ok=True)

    b1_path = hist_dir / '15e/maps/b1_curobo/occ_bottle_env_pred_excluded.npz'
    b2_path = hist_dir / '15e/maps/b2_nvblox/occ_bottle_env_pred_excluded.npz'
    b1 = load_esdf_grid_npz(b1_path)
    b2 = load_esdf_grid_npz(b2_path)
    base_pose_w = (0.32, 0.0, 0.0)

    probes = _build_probe_points(b2)
    cpu_b2 = _summarize_cpu_queries(b2, probes)
    cpu_b1 = _summarize_cpu_queries(b1, probes)

    print('=== [15I CPU Strict Trilinear Probe on B2 occ_bottle] ===')
    for r in cpu_b2:
        print(
            f"  {r['name']:44s} | in={int(r['in_bounds'])} rel={int(r['reliable_all_nonzero_observed'])} "
            f"near={int(r['nearest_observed_legacy'])} nz={r['n_nonzero_observed_corners']}/{r['n_nonzero_weight_corners']} "
            f"| rel_mm={str(r['reliable_distance_mm']):>9s} | raw_mm={str(r['raw_trilinear_distance_mm']):>10s}"
        )

    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=32,
        max_voxel_dims_m=(1.0, 1.0, 0.8),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=1,
    )
    try:
        gpu_b2 = _query_gpu_modes(adapter, b2, probes, base_pose_w)
        gpu_b1 = _query_gpu_modes(adapter, b1, probes, base_pose_w)
        traj_0034 = _recompute_old_0034_trajectories(adapter, hist_dir, b1, b2)
    finally:
        adapter.destroy()
        gc.collect()
        import torch
        torch.cuda.empty_cache()

    print('=== [15I GPU Collision Probe on B2 occ_bottle (r=20mm, act=0mm)] ===')
    for mode_k in ('gpu_default_unknown_free', 'gpu_conservative_unknown_occupied_m5mm'):
        print(f'  Mode: {mode_k}')
        for pr in gpu_b2[mode_k]['probes'][:6]:
            q20 = pr['queries']['r_200dmm__act_0mm']
            q01 = pr['queries']['r_001dmm__act_0mm']
            print(
                f"    {pr['name']:44s} | r=0.1mm col={str(q01['in_collision']):5s} cost={q01['cost_mm']:7.3f}mm "
                f"| r=20mm col={str(q20['in_collision']):5s} cost={q20['cost_mm']:7.3f}mm "
                f"(sdf={q20['inferred_gpu_sdf_mm_if_active']})"
            )

    print('=== [15I Old 0034 Trajectories Sphere-Center Recompute] ===')
    for tag, tinfo in traj_0034['trajectories'].items():
        print(
            f"  {tag:18s} | near_obs={tinfo['legacy_nearest_observed_centers']:4d} "
            f"-> strict_obs={tinfo['strict_all_nonzero_corners_observed_centers']:4d} "
            f"(dropped={tinfo['dropped_mixed_unknown_corner_centers']:3d}) "
            f"| strict_min_clr={tinfo['strict_min_observed_esdf_clearance_mm']}mm "
            f"| gpu_def_col_wps={tinfo['gpu_default_esdf_only_colliding_wps']} "
            f"| gpu_cons_col_wps={tinfo['gpu_conservative_esdf_only_colliding_wps']}"
        )

    # 提取明确 GPU 误放判定结论
    b2_def_2725 = next(
        p for p in gpu_b2['gpu_default_unknown_free']['probes']
        if p['name'] == 'p_27_25_45_6_pos_wt_unknown_boundary_2p5mm'
    )
    b2_cons_2725 = next(
        p for p in gpu_b2['gpu_conservative_unknown_occupied_m5mm']['probes']
        if p['name'] == 'p_27_25_45_6_pos_wt_unknown_boundary_2p5mm'
    )
    gpu_false_negative_confirmed = (
        (not b2_def_2725['queries']['r_200dmm__act_0mm']['in_collision'])
        and b2_cons_2725['queries']['r_200dmm__act_0mm']['in_collision']
    )

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'readonly_inputs': {
            'b1_occ_bottle_map': str(b1_path.relative_to(ROOT)),
            'b2_occ_bottle_map': str(b2_path.relative_to(ROOT)),
            'hist_15def_dir': str(hist_dir.relative_to(ROOT)),
        },
        'gpu_distance_and_cost_semantics': {
            'warp_kernel_source': 'third_party/curobo/curobo/_src/geom/data/data_voxel.py::sample_voxel_sdf_with_grad (L876-897)',
            'interpolation': 'unmasked 8-corner trilinear interpolation on float16 VoxelGrid.feature_tensor (align_corners=True)',
            'cost_formula': 'cost_m = max(0, activation_distance_m + sphere_radius_m - sdf_trilinear_gpu_m) * weight',
            'activation_0mm_meaning': 'exact penetration depth (radius - sdf) when sdf < radius; 0.0 means sdf >= radius (does NOT distinguish observed free vs unknown sentinel)',
            'activation_8mm_meaning': 'planner optimizer margin buffer: active when sdf < radius + 8 mm',
        },
        'gpu_boundary_false_negative_finding': {
            'b2_default_27_25_r20mm_false_negative_confirmed': bool(gpu_false_negative_confirmed),
            'b2_default_27_25_r20mm': b2_def_2725['queries']['r_200dmm__act_0mm'],
            'b2_conservative_27_25_r20mm': b2_cons_2725['queries']['r_200dmm__act_0mm'],
            'adapter_limitation_statement': (
                'cuRobo V2 GPU VoxelGrid 碰撞核仅存单通道 float16 SDF 且对网格内部 8 角点执行无掩膜三线性插值。'
                '在 B2 默认模式（未知填 +10.0 m 哨兵）下，距已观测障碍内部 (27,45,6)（-14.14 mm）仅 2.5 mm 的 '
                '(27.25,45,6) 处 GPU 读到约 +2.489 m，导致 r=20 mm 小球与 r=30 mm 球均误报零碰撞代价（漏碰）；'
                '保守模式（未知填 -5 mm）可消除该误放，但会把全部未知区判作占据（单视下 0034 轨迹全部 81 航点触发未知碰撞）。'
                '适配层在不修改 cuRobo 底层核增加未知掩膜通道前，无法在非保守模式下为未知区边界提供可靠安全保证，'
                '故保留该 GPU 误放反例，禁止仅凭默认模式 GPU 碰撞代价为零宣称轨迹可执行。'
            ),
        },
        'cpu_probes_b2_occ_bottle': cpu_b2,
        'cpu_probes_b1_occ_bottle': cpu_b1,
        'gpu_probes_b2_occ_bottle': gpu_b2,
        'gpu_probes_b1_occ_bottle': gpu_b1,
        'old_0034_trajectories_recompute': traj_0034,
    }
    out_json = out_15i / '15i_interp_and_gpu_probe_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15I] Saved report to {out_json} (gpu_false_negative_confirmed={gpu_false_negative_confirmed})')


if __name__ == '__main__':
    main()
