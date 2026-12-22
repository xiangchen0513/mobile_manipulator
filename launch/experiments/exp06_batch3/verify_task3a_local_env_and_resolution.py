"""任务 3A.3 + 3A.4 离线定量验证脚本（纯 CPU，零 Isaac Sim 依赖）。

功能：
1. 任务 3A.3 多视角融合与坐标一致性验证：
   - 覆盖 `obs_replay_v1` 全部 10 组（含固定底盘多腕部姿态、C09 视线遮挡、C10 邻物通道干扰）；
   - 覆盖 `m2c_obs_cache` 圆柱体 3 视角样本 (`S2b_heavy_occ_can_wide_recovery`)；
   - 若存在 `--multibase-dir`（由最小独立 Isaac 采集生成），覆盖底盘纯平移、纯偏航旋转、平移+偏航同时发生的 4 视角融合；
   - 量化表面重合误差、质心离散度、几何尺度、重影率（落入自由空间比例）、未知空间消解曲线与离线真值误差。
2. 任务 3A.4 地图分辨率与局部几何信息损失评估：
   - 代表物体：盒子 (`C02` box / `C04` pudding_box)、圆柱 (`S2b` can)、马克杯 (`C06`/`C08` `025_mug`)、邻物通道 (`C10`)；
   - 点云体素降采样扫描：`[raw, 1, 2, 4, 5, 7.5, 10] mm`；
   - 局部 3D 占据与 TSDF 体素扫描：`[2.5, 5, 7.5, 10] mm`；
   - 量化杯沿（厚度 ~5 mm）、杯把（17×36 mm 孔洞/把柄）、盒体棱边锐度、狭窄夹指通道净空、邻物间隙（C10）的保持率，
     并记录点数、内存 (KB) 与计算耗时 (ms)。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.compound_geom_eval import load_exact_object_geometry
from mobile_manipulator.perception.multiview_fusion import (
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
)
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.unified_local_env import (
    UnifiedLocalEnvironment,
    voxel_downsample_points,
)
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_CANONICAL_BODY_CENTER_XY,
    MUG_CANONICAL_HANDLE_ANGLE_DEG,
)


def _pts_memory_kb(arr: np.ndarray) -> float:
    return round(float(arr.nbytes) / 1024.0, 2)


def _gt_surface_points_world(case_dir: Path, scene_name: str) -> tuple[np.ndarray | None, dict[str, Any]]:
    gt = load_offline_gt_case(case_dir)
    cfg = get_scene_cfg(scene_name)
    spec = cfg.spec(gt.target_object)
    geom = load_exact_object_geometry(spec)
    T = pose_matrix(gt.gt_target_pos, gt.gt_target_quat)
    pts_w = geom.surface_points @ T[:3, :3].T + T[:3, 3][None, :]
    return pts_w, dict(
        target_object=gt.target_object,
        geom_kind=geom.geom_kind,
        gt_pos=[round(float(v), 5) for v in gt.gt_target_pos],
        gt_quat=[round(float(v), 5) for v in gt.gt_target_quat],
        T_world_obj=T,
        spec_size=[float(v) for v in spec.size],
    )


def _analyze_mug_features(pts_w: np.ndarray, T_world_obj: np.ndarray) -> dict[str, Any]:
    """量化 025_mug 局部精细结构保持度：杯沿（顶部 15 mm 环形薄壁）、杯把（侧向突耳）与杯体。"""
    if len(pts_w) == 0:
        return dict(rim_points=0, rim_radial_thickness_p10_p90_mm=0.0, rim_arc_coverage_deg=0.0, handle_points=0, handle_z_span_mm=0.0)
    R = T_world_obj[:3, :3]
    p = T_world_obj[:3, 3]
    local = (pts_w - p[None, :]) @ R  # object canonical frame
    bx, by = MUG_CANONICAL_BODY_CENTER_XY
    dx = local[:, 0] - bx
    dy = local[:, 1] - by
    rad = np.hypot(dx, dy)
    ang_deg = np.degrees(np.arctan2(dy, dx))
    z_max = float(np.percentile(local[:, 2], 99)) if len(local) >= 20 else float(local[:, 2].max())

    # 杯沿：顶部 14 mm 高度带内且位于杯身圆环（r ∈ [0.032, 0.048] m）
    rim_m = (local[:, 2] >= z_max - 0.014) & (rad >= 0.032) & (rad <= 0.048)
    rim_pts = local[rim_m]
    if len(rim_pts) >= 5:
        r_rim = rad[rim_m]
        rim_thick_mm = float((np.percentile(r_rim, 90) - np.percentile(r_rim, 10)) * 1000.0)
        # 10° 角度箱统计可见杯沿圆弧覆盖
        bins = np.unique(np.floor((ang_deg[rim_m] + 180.0) / 10.0).astype(int))
        rim_arc_deg = float(len(bins) * 10.0)
    else:
        rim_thick_mm = 0.0
        rim_arc_deg = 0.0

    # 杯把：距杯体中心径向 r > 0.048 m（杯体外径 ~44 mm，杯把突出至 ~78 mm）
    handle_m = rad > 0.048
    h_pts = local[handle_m]
    if len(h_pts) >= 3:
        h_z_span_mm = float((h_pts[:, 2].max() - h_pts[:, 2].min()) * 1000.0)
        h_r_span_mm = float((rad[handle_m].max() - rad[handle_m].min()) * 1000.0)
    else:
        h_z_span_mm = 0.0
        h_r_span_mm = 0.0

    return dict(
        rim_points=int(rim_m.sum()),
        rim_radial_thickness_p10_p90_mm=round(rim_thick_mm, 2),
        rim_arc_coverage_deg=round(rim_arc_deg, 1),
        handle_points=int(handle_m.sum()),
        handle_z_span_mm=round(h_z_span_mm, 2),
        handle_radial_span_mm=round(h_r_span_mm, 2),
    )


def _analyze_box_edge_sharpness(pts_w: np.ndarray, T_world_obj: np.ndarray, spec_size: list[float]) -> dict[str, Any]:
    """量化盒体棱边点保留率与角点收缩误差（降采样会把棱边向内圆化）。"""
    if len(pts_w) == 0:
        return dict(edge_points=0, edge_point_ratio=0.0, max_extent_shrinkage_mm=999.0)
    R = T_world_obj[:3, :3]
    p = T_world_obj[:3, 3]
    local = (pts_w - p[None, :]) @ R
    hx, hy, hz = 0.5 * spec_size[0], 0.5 * spec_size[1], 0.5 * spec_size[2]
    # 距至少两条面边界均在 6 mm 内的点视为盒体棱边点
    near_x = np.abs(np.abs(local[:, 0]) - hx) <= 0.006
    near_y = np.abs(np.abs(local[:, 1]) - hy) <= 0.006
    near_z = np.abs(np.abs(local[:, 2]) - hz) <= 0.006
    is_edge = (near_x.astype(int) + near_y.astype(int) + near_z.astype(int)) >= 2
    obs_span = local.max(axis=0) - local.min(axis=0)
    # 沿可见最宽两轴（Y 和 Z，因单/双前视 X 背面不可见）计算尺寸保持
    shrink_y = max(0.0, (spec_size[1] - float(obs_span[1])) * 1000.0)
    shrink_z = max(0.0, (spec_size[2] - float(obs_span[2])) * 1000.0)
    return dict(
        edge_points=int(is_edge.sum()),
        edge_point_ratio=round(float(is_edge.mean()), 4),
        obs_span_xyz_mm=[round(float(v) * 1000.0, 2) for v in obs_span],
        shrink_y_mm=round(shrink_y, 2),
        shrink_z_mm=round(shrink_z, 2),
    )


def _analyze_neighbor_gap(t_pts_w: np.ndarray, o_pts_w: np.ndarray) -> dict[str, Any]:
    """量化目标与相邻动态障碍物之间的最小观测间隙（窄夹指通道关键量，我方单指厚 31.93 mm）。"""
    if len(t_pts_w) == 0 or len(o_pts_w) == 0:
        return dict(min_gap_3d_mm=None, min_gap_y_mm=None, p05_gap_3d_mm=None, corridor_fits_32mm_finger=None)
    tree_o = cKDTree(o_pts_w)
    d, _ = tree_o.query(t_pts_w, k=1)
    min_3d = float(np.min(d)) * 1000.0
    p05_3d = float(np.percentile(d, 5)) * 1000.0
    # 水平 Y 方向最近间隙（侧向走廊）
    if t_pts_w[:, 1].mean() < o_pts_w[:, 1].mean():
        gap_y = (float(np.percentile(o_pts_w[:, 1], 1)) - float(np.percentile(t_pts_w[:, 1], 99))) * 1000.0
    else:
        gap_y = (float(np.percentile(t_pts_w[:, 1], 1)) - float(np.percentile(o_pts_w[:, 1], 99))) * 1000.0
    return dict(
        min_gap_3d_mm=round(min_3d, 2),
        p05_gap_3d_mm=round(p05_3d, 2),
        min_gap_y_mm=round(gap_y, 2),
        corridor_fits_32mm_finger=bool(min_3d >= 32.0),
    )


def run_task3a_verification(
    replay_dir: Path,
    m2c_cache_dir: Path,
    multibase_dir: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = dict(
        replay_dir=str(replay_dir),
        task3a3_multiview_consistency={},
        task3a4_pointcloud_resolution_sweep={},
        task3a4_voxel_and_tsdf_sweep={},
    )

    # ------------------------------------------------------------------
    # 1. Task 3A.3: 现有 obs_replay_v1 10 组（固定底盘多腕部姿态 + 遮挡/邻物）
    # ------------------------------------------------------------------
    case_dirs = sorted([d for d in replay_dir.iterdir() if d.is_dir() and (d / 'online_meta.json').exists()])
    replay_cons = []
    for cdir in case_dirs:
        case = load_online_observation_case(cdir)
        env = UnifiedLocalEnvironment.from_replay_case(case, n_views=len(case.views))
        gt_pts, gt_meta = _gt_surface_points_world(cdir, case.scene_name)
        cons = env.evaluate_multiview_consistency(gt_surface_points_w=gt_pts)
        cons['case_id'] = case.case_id
        cons['scene_name'] = case.scene_name
        cons['target_class'] = case.target_class
        cons['ingest_timings_ms'] = list(env.ingest_timings_ms)
        replay_cons.append(cons)
    report['task3a3_multiview_consistency']['obs_replay_v1_fixed_base_and_occlusion'] = replay_cons

    # m2c_obs_cache 圆柱体 3 视角样本
    cyl_dir = m2c_cache_dir / 'S2b_heavy_occ_can_wide_recovery'
    if cyl_dir.exists():
        cyl_env, cyl_meta = UnifiedLocalEnvironment.from_m2c_cache_dir(cyl_dir)
        cyl_cons = cyl_env.evaluate_multiview_consistency()
        cyl_cons['case_id'] = 'S2b_heavy_occ_can_wide_recovery'
        cyl_cons['target_class'] = cyl_meta.get('target_class', 'cylinder')
        report['task3a3_multiview_consistency']['m2c_cylinder_3view'] = cyl_cons

    # 多底盘位姿验证（底盘纯平移、纯偏航旋转、平移+偏航同时发生）
    if multibase_dir is not None and multibase_dir.exists():
        mb_results = []
        for sdir in sorted([d for d in multibase_dir.iterdir() if d.is_dir() and (d / 'online_meta.json').exists()]):
            mb_case = load_online_observation_case(sdir)
            gt_pts = None
            if (sdir / 'offline_gt_meta.json').exists():
                gt_pts, _ = _gt_surface_points_world(sdir, mb_case.scene_name)
            # 分别评估：(a) 全部4帧，(b) 基准+纯平移，(c) 基准+纯偏航，(d) 基准+平移偏航
            subsets = [('all_4views', list(range(len(mb_case.views))))]
            if len(mb_case.views) >= 4:
                subsets.extend([
                    ('base_plus_translation', [0, 1]),
                    ('base_plus_yaw', [0, 2]),
                    ('base_plus_trans_and_yaw', [0, 3]),
                ])
            sub_out = {}
            for sname, idxs in subsets:
                env_mb = UnifiedLocalEnvironment(
                    static_fixture_shapes=mb_case.static_fixture_shapes,
                    floor_z_m=mb_case.floor_z_m,
                    shelf_front_edge_x=mb_case.shelf_front_edge_x,
                    shelf_clearance_m=mb_case.shelf_clearance_m,
                    retract_mode=mb_case.retract_mode,
                    target_class=mb_case.target_class,
                    initial_base_pose_w=mb_case.views[idxs[0]].base_pose_w,
                )
                for ii in idxs:
                    vv = mb_case.views[ii]
                    env_mb.ingest_view(
                        depth_m=vv.depth_m, valid_depth=vv.valid_depth, K=vv.K,
                        T_world_optical=vv.T_world_optical, target_mask=vv.target_mask,
                        obstacle_mask=vv.obstacle_mask, base_pose_w=vv.base_pose_w,
                        rgb=vv.rgb, q_view_actual=vv.q_view_actual, view_name=vv.view_name,
                        mask_source=mb_case.mask_source,
                    )
                sub_out[sname] = env_mb.evaluate_multiview_consistency(gt_surface_points_w=gt_pts)
            mb_results.append(dict(case_id=mb_case.case_id, scene_name=mb_case.scene_name, subsets=sub_out))
        report['task3a3_multiview_consistency']['multibase_real_isaac_cases'] = mb_results

    # ------------------------------------------------------------------
    # 2. Task 3A.4: 点云分辨率扫描（raw, 1, 2, 4, 5, 7.5, 10 mm）
    # ------------------------------------------------------------------
    pc_resolutions_mm = [None, 1.0, 2.0, 4.0, 5.0, 7.5, 10.0]
    rep_cases = [
        ('C02_shelf_simple_box', 'box'),
        ('C04_shelf_pudding_long_x', 'long_box'),
        ('C06_shelf_mug_handle_side', 'mug_side'),
        ('C08_shelf_mug_handle_back', 'mug_back'),
        ('C10_shelf_pudding_corridor_neighbor', 'corridor_neighbor'),
    ]
    for cid, tag in rep_cases:
        cdir = replay_dir / cid
        if not cdir.exists():
            continue
        case = load_online_observation_case(cdir)
        env = UnifiedLocalEnvironment.from_replay_case(case, n_views=2)
        gt_pts, gt_meta = _gt_surface_points_world(cdir, case.scene_name)
        raw_t = env.get_target_points(frame='world', resolution_m=None)
        raw_o = env.get_obstacle_points(frame='world', resolution_m=None, carve_free_space=True)
        gt_tree = cKDTree(gt_pts) if gt_pts is not None else None
        rows = []
        for r_mm in pc_resolutions_mm:
            r_m = None if r_mm is None else (r_mm / 1000.0)
            t0 = time.perf_counter()
            pt_t = voxel_downsample_points(raw_t, voxel_size_m=r_m)
            pt_o = voxel_downsample_points(raw_o, voxel_size_m=r_m) if len(raw_o) > 0 else raw_o
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # 表面覆盖召回率（相对全分辨率原始点云的最大近邻空洞，反映结构丢失）
            if len(pt_t) > 0 and len(raw_t) > 0:
                d_cov, _ = cKDTree(pt_t).query(raw_t, k=1)
                cov_p95_mm = round(float(np.percentile(d_cov, 95)) * 1000.0, 2)
                cov_max_mm = round(float(np.max(d_cov)) * 1000.0, 2)
            else:
                cov_p95_mm, cov_max_mm = 999.0, 999.0

            row: dict[str, Any] = dict(
                resolution_mm=('raw' if r_mm is None else r_mm),
                target_points=int(len(pt_t)),
                retention_ratio=round(float(len(pt_t)) / max(1, len(raw_t)), 4),
                obstacle_points=int(len(pt_o)),
                target_mem_kb=_pts_memory_kb(pt_t),
                downsample_ms=round(dt_ms, 3),
                recon_hole_p95_mm=cov_p95_mm,
                recon_hole_max_mm=cov_max_mm,
            )
            if gt_tree is not None and len(pt_t) > 0:
                dg, _ = gt_tree.query(pt_t, k=1)
                row['gt_surface_err_median_mm'] = round(float(np.median(dg)) * 1000.0, 2)
            if 'mug' in tag:
                row['mug_structure'] = _analyze_mug_features(pt_t, gt_meta['T_world_obj'])
            if 'box' in tag or 'corridor' in tag:
                row['box_edge_structure'] = _analyze_box_edge_sharpness(pt_t, gt_meta['T_world_obj'], gt_meta['spec_size'])
            if len(pt_o) > 0:
                row['neighbor_gap'] = _analyze_neighbor_gap(pt_t, pt_o)
            rows.append(row)
        report['task3a4_pointcloud_resolution_sweep'][cid] = rows

    # 补充圆柱体（m2c_obs_cache S2b）点云分辨率扫描
    if cyl_dir.exists():
        cyl_env, _ = UnifiedLocalEnvironment.from_m2c_cache_dir(cyl_dir)
        raw_t = cyl_env.get_target_points(frame='world', resolution_m=None)
        raw_o = cyl_env.get_obstacle_points(frame='world', resolution_m=None, carve_free_space=True)
        rows = []
        for r_mm in pc_resolutions_mm:
            r_m = None if r_mm is None else (r_mm / 1000.0)
            t0 = time.perf_counter()
            pt_t = voxel_downsample_points(raw_t, voxel_size_m=r_m)
            pt_o = voxel_downsample_points(raw_o, voxel_size_m=r_m) if len(raw_o) > 0 else raw_o
            dt_ms = (time.perf_counter() - t0) * 1000.0
            d_cov, _ = cKDTree(pt_t).query(raw_t, k=1)
            # 圆柱径向弧长覆盖与截面直径估计
            med_xy = np.median(pt_t[:, :2], axis=0)
            rad_xy = np.linalg.norm(pt_t[:, :2] - med_xy[None, :], axis=1)
            rows.append(dict(
                resolution_mm=('raw' if r_mm is None else r_mm),
                target_points=int(len(pt_t)),
                retention_ratio=round(float(len(pt_t)) / max(1, len(raw_t)), 4),
                obstacle_points=int(len(pt_o)),
                target_mem_kb=_pts_memory_kb(pt_t),
                downsample_ms=round(dt_ms, 3),
                recon_hole_p95_mm=round(float(np.percentile(d_cov, 95)) * 1000.0, 2),
                cyl_obs_diameter_p98_mm=round(float(np.percentile(pt_t[:, 1], 99) - np.percentile(pt_t[:, 1], 1)) * 1000.0, 2),
                cyl_radial_std_mm=round(float(np.std(rad_xy)) * 1000.0, 2),
                neighbor_gap=_analyze_neighbor_gap(pt_t, pt_o) if len(pt_o) > 0 else None,
            ))
        report['task3a4_pointcloud_resolution_sweep']['S2b_cylinder_can'] = rows

    # ------------------------------------------------------------------
    # 3. Task 3A.4: 局部 3D 占据栅格 & TSDF 体素分辨率扫描（2.5, 5, 7.5, 10 mm）
    # ------------------------------------------------------------------
    for cid in ('C02_shelf_simple_box', 'C06_shelf_mug_handle_side', 'C10_shelf_pudding_corridor_neighbor'):
        cdir = replay_dir / cid
        if not cdir.exists():
            continue
        case = load_online_observation_case(cdir)
        gt_pts, gt_meta = _gt_surface_points_world(cdir, case.scene_name)
        vox_rows = []
        for vs_mm in (10.0, 7.5, 5.0, 2.5):
            vs_m = vs_mm / 1000.0
            # 3D 占据栅格（对 2.5 mm 用 0.30 m 局部盒防 200^3 过大内存，对 >=5 mm 用标准 0.50 m）
            ext_m = 0.30 if vs_mm <= 3.0 else 0.50
            t0 = time.perf_counter()
            env_v = UnifiedLocalEnvironment.from_replay_case(case, n_views=2, local_voxel_m=vs_m, local_extent_m=ext_m)
            occ_ms = (time.perf_counter() - t0) * 1000.0
            g = env_v.local_grid
            occ_mem_kb = round(
                float(g.free_hits.nbytes + g.occ_target_hits.nbytes + g.occ_obs_hits.nbytes + g.occ_dyn_obs_hits.nbytes + g.occ_static_env_hits.nbytes) / 1024.0,
                1,
            ) if g is not None else 0.0
            # 提取目标占用体素中心，检查几何膨胀/薄壁合并损失
            occ_t_pts = np.empty((0, 3))
            occ_o_pts = np.empty((0, 3))
            if g is not None:
                st = g.detailed_state_grid().ravel()
                ct_w = env_v.task_frame.task_to_world_points(g.voxel_centers_task())
                occ_t_pts = ct_w[st == VOXEL_OCC_TARGET]
                occ_o_pts = ct_w[st == VOXEL_OCC_OBSTACLE]

            # 对应分辨率的 30 cm TSDF（2.5mm->120³, 5mm->60³, 7.5mm->40³(VGN默认), 10mm->30³）
            tsdf_res = int(round(0.30 / vs_m))
            t1 = time.perf_counter()
            vol, origin_w, tsdf_st = env_v.build_tsdf(size_m=0.30, resolution=tsdf_res)
            tsdf_ms = (time.perf_counter() - t1) * 1000.0
            tsdf_mem_kb = round(float(vol._tsdf.nbytes + vol._weight.nbytes) / 1024.0, 1)

            item: dict[str, Any] = dict(
                voxel_size_mm=vs_mm,
                occ_extent_m=ext_m,
                occ_grid_n=(int(g.grid_n) if g is not None else 0),
                occ_build_ms=round(occ_ms, 2),
                occ_mem_kb=occ_mem_kb,
                occ_target_voxels=int(len(occ_t_pts)),
                occ_dyn_obs_voxels=int(len(occ_o_pts)),
                occ_summary=env_v.occupancy_summary(detailed=True),
                tsdf_resolution=tsdf_res,
                tsdf_build_ms=round(tsdf_ms, 2),
                tsdf_mem_kb=tsdf_mem_kb,
                tsdf_near_surface_voxels=int(tsdf_st.get('n_near_surface', tsdf_st.get('n_near', 0))),
            )
            if 'mug' in cid and len(occ_t_pts) > 0:
                item['occ_mug_structure'] = _analyze_mug_features(occ_t_pts, gt_meta['T_world_obj'])
            if len(occ_t_pts) > 0 and len(occ_o_pts) > 0:
                item['occ_neighbor_gap'] = _analyze_neighbor_gap(occ_t_pts, occ_o_pts)
            vox_rows.append(item)
        report['task3a4_voxel_and_tsdf_sweep'][cid] = vox_rows

    out_json = out_dir / 'task3a_local_env_and_resolution_summary.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Task3A] Saved summary to {out_json}')
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1')
    ap.add_argument('--m2c-cache-dir', type=Path, default=ROOT / 'generated/experiments/exp03c_occlusion_fusion_maps/m2c_obs_cache')
    ap.add_argument('--multibase-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp06_batch3/task3a')
    args = ap.parse_args()
    run_task3a_verification(args.replay_dir, args.m2c_cache_dir, args.multibase_dir, args.out_dir)


if __name__ == '__main__':
    main()
