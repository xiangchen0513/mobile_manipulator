"""15B 共享解析基准、多站位实景回放加载器与统一 ESDF 误差评测工具（轻量，无 torch/curobo/nvblox 依赖）。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    render_analytical_boxes_depth,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

MULTIBASE_REPLAY_ROOT = (
    MOBILE_MANIPULATOR_ROOT / 'generated' / 'experiments' / 'exp06_batch3' / 'multibase_replay_v1'
)

COMMON_GRID_CENTER_W: tuple[float, float, float] = (1.05, 0.0, 0.72)
COMMON_EXTENT_XYZ_M: tuple[float, float, float] = (0.80, 0.80, 0.60)
COMMON_VOXEL_SIZE_M: float = 0.010

PROTECTED_HISTORICAL_DIR_NAMES: tuple[str, ...] = (
    '20261223_141637_rgbd_mapping',
    '20261223_154415_codex_review_h0KRNC',
    '20261224_073218_exp15def_offline_verify',
    '20261224_092720_codex_review_def',
    '20261224_094200_exp15ghi_view_gate_interp',
)


def assert_safe_output_dir(
    out_dir: str | Path,
    *,
    subdir_name: str | None = None,
    sentinel_files: Sequence[str] = (),
    allow_overwrite: bool = False,
) -> Path:
    """防止误覆盖只读历史实验目录或已有运行结果（15D 输出保护守卫）。"""
    root = Path(out_dir).resolve()
    for part in root.parts:
        if part in PROTECTED_HISTORICAL_DIR_NAMES:
            raise ValueError(
                f'Refusing to write into protected read-only historical archive directory: {root}'
            )
    if (root / 'manifest.sha256').exists() and not allow_overwrite:
        raise ValueError(
            f'Refusing to write into frozen directory containing manifest.sha256: {root} '
            f'(pass a fresh timestamped --out-dir).'
        )
    target = (root / subdir_name) if subdir_name else root
    if not allow_overwrite:
        for sf in sentinel_files:
            if (target / sf).exists():
                raise ValueError(
                    f'Refusing to overwrite existing output artifact: {target / sf} '
                    f'(use a fresh timestamped --out-dir or pass --allow-overwrite explicitly).'
                )
    return target


def make_lookat_T_world_optical(
    eye_w: Sequence[float],
    target_w: Sequence[float],
    up_hint_w: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """构造 ROS 光学系（+X 右、+Y 下、+Z 朝前）4x4 外参 T_world_optical。"""
    eye = np.asarray(eye_w, dtype=np.float64)
    tgt = np.asarray(target_w, dtype=np.float64)
    up = np.asarray(up_hint_w, dtype=np.float64)
    z_axis = tgt - eye
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = eye
    return T


def build_analytical_benchmarks() -> list[dict[str, Any]]:
    """构造 B1/B2 共享的 2 个解析几何基准（已知盒体 + 薄板），含精确多视角无噪深度与精确解析 SDF。"""
    image_hw = (480, 640)
    K = np.array(
        [
            [600.0, 0.0, 320.0],
            [0.0, 600.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    grid_center = (1.05, 0.0, 0.65)
    extent_xyz = (0.80, 0.80, 0.60)

    # 1) 已知盒体（16 x 12 x 14 cm，置于工作区中心，4 视角围绕前/左/右/上观察，刻意保留背面/底面未观测阴影）
    box_center = (1.05, 0.0, 0.60)
    box_size = (0.16, 0.12, 0.14)
    box_views = [
        ('v0_front', make_lookat_T_world_optical((0.55, 0.00, 0.68), box_center)),
        ('v1_left', make_lookat_T_world_optical((0.72, 0.34, 0.72), box_center)),
        ('v2_right', make_lookat_T_world_optical((0.72, -0.34, 0.72), box_center)),
        ('v3_top_front', make_lookat_T_world_optical((0.78, 0.00, 0.94), box_center)),
    ]
    # 2) 已知薄板（厚度仅 2.0 cm = 2× 体素分辨率，宽 24 cm、高 20 cm；从前/左/右/后两侧可见以检验薄壁保真）
    plate_center = (1.05, 0.0, 0.65)
    plate_size = (0.020, 0.24, 0.20)
    plate_views = [
        ('v0_front', make_lookat_T_world_optical((0.58, 0.00, 0.68), plate_center)),
        ('v1_front_left', make_lookat_T_world_optical((0.68, 0.28, 0.72), plate_center)),
        ('v2_back_right', make_lookat_T_world_optical((1.42, -0.22, 0.70), plate_center)),
        ('v3_back_left', make_lookat_T_world_optical((1.42, 0.22, 0.70), plate_center)),
    ]

    benchmarks = []
    for name, boxes, views in (
        ('analytical_box', [(box_center, box_size)], box_views),
        ('analytical_thin_plate_20mm', [(plate_center, plate_size)], plate_views),
    ):
        frames = []
        for vname, T_wo in views:
            depth_m, valid = render_analytical_boxes_depth(
                boxes=boxes,
                K=K,
                T_world_optical=T_wo,
                image_hw=image_hw,
                z_min_m=0.10,
                z_max_m=2.50,
            )
            frames.append({
                'view_name': vname,
                'depth_m': depth_m,
                'valid_depth': valid,
                'K': K,
                'T_world_optical': T_wo,
            })
        benchmarks.append({
            'name': name,
            'grid_center_w': grid_center,
            'extent_meters_xyz': extent_xyz,
            'image_hw': image_hw,
            'boxes': [{'center': list(c), 'size': list(s)} for c, s in boxes],
            'frames': frames,
        })
    return benchmarks


def evaluate_analytical_esdf_against_exact(
    grid: UniformESDFGrid,
    boxes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """将建图后端输出的 UniformESDFGrid 与精确解析 SDF 做全量定量对照。"""
    centers = grid.voxel_centers_in_frame().reshape(-1, 3)
    gt_all = np.full((len(centers),), np.inf, dtype=np.float64)
    for b in boxes:
        gt_b = exact_aabb_sdf(centers, b['center'], b['size'])
        gt_all = np.minimum(gt_all, gt_b)

    pred = grid.esdf_m.reshape(-1).astype(np.float64)
    obs = grid.observed_mask.reshape(-1).astype(bool)
    finite_obs = obs & np.isfinite(pred)

    # 仅在有效观测且距表面 <= 0.20 m 的局部相关带评测（避免截断外远场稀释表面精度）
    local_obs = finite_obs & (gt_all <= 0.20)
    near_surf = finite_obs & (np.abs(gt_all) <= 0.03)
    inside_gt = finite_obs & (gt_all < -0.005)
    inside_strict = gt_all < -0.002  # 不限 observed，检查整个真实物体内部被判负的比例（薄板/背面核心指标）
    outside_gt = finite_obs & (gt_all > 0.015) & (gt_all <= 0.20)
    sign_eval = local_obs & (np.abs(gt_all) > 0.005)
    unobs = ~obs

    def _err_stats(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {'n': 0, 'mae_mm': None, 'rmse_mm': None, 'p95_mm': None, 'bias_mm': None}
        diff = pred[mask] - gt_all[mask]
        adiff = np.abs(diff)
        return {
            'n': n,
            'mae_mm': round(float(np.mean(adiff)) * 1000.0, 3),
            'rmse_mm': round(float(np.sqrt(np.mean(diff ** 2))) * 1000.0, 3),
            'p95_mm': round(float(np.percentile(adiff, 95)) * 1000.0, 3),
            'bias_mm': round(float(np.mean(diff)) * 1000.0, 3),
        }

    sign_acc = (
        round(float(((pred[sign_eval] < 0.0) == (gt_all[sign_eval] < 0.0)).mean()), 5)
        if sign_eval.any() else None
    )
    inside_recall_obs = (
        round(float((pred[inside_gt] < 0.0).mean()), 5)
        if inside_gt.any() else None
    )
    inside_recall_all = (
        round(float((pred[inside_strict] < 0.0).mean()), 5)
        if inside_strict.any() else None
    )
    false_occ_rate = (
        round(float((pred[outside_gt] < 0.0).mean()), 5)
        if outside_gt.any() else None
    )

    # 表面零等值面误差：真实表面附近 |gt| <= 0.5*vs 的体素上的 |pred|
    surf_band = finite_obs & (np.abs(gt_all) <= 0.5 * grid.voxel_size_m)
    surf_err = _err_stats(surf_band)

    unobs_vals = pred[unobs] if unobs.any() else np.empty((0,), dtype=np.float64)
    unobs_finite = unobs_vals[np.isfinite(unobs_vals)]
    return {
        'total_voxels': int(len(pred)),
        'observed_voxels': int(obs.sum()),
        'unknown_voxels': int(unobs.sum()),
        'unknown_ratio': round(float(unobs.sum()) / max(1, len(pred)), 5),
        'sign_accuracy_observed_local': sign_acc,
        'inside_recall_observed': inside_recall_obs,
        'inside_recall_all_gt_interior': inside_recall_all,
        'n_gt_interior_voxels': int(inside_strict.sum()),
        'false_occupied_rate_observed_free': false_occ_rate,
        'local_observed_within_20cm': _err_stats(local_obs),
        'near_surface_within_3cm': _err_stats(near_surf),
        'zero_surface_band': surf_err,
        'inside_observed': _err_stats(inside_gt),
        'outside_observed_15mm_to_20cm': _err_stats(outside_gt),
        'unknown_region_esdf_min_m': round(float(unobs_finite.min()), 4) if len(unobs_finite) else None,
        'unknown_region_esdf_max_m': round(float(unobs_finite.max()), 4) if len(unobs_finite) else None,
        'unknown_region_negative_ratio': round(float((unobs_finite < 0.0).mean()), 5) if len(unobs_finite) else None,
    }


def load_multibase_replay_sequence(case_dir: Path) -> dict[str, Any]:
    """只读加载 `multibase_replay_v1` 4 视角多站位实景回放帧与静态货架结构。"""
    case_dir = Path(case_dir).resolve()
    om = json.loads((case_dir / 'online_meta.json').read_text(encoding='utf-8'))
    views = []
    for vmeta in om['views']:
        with np.load(case_dir / vmeta['file'], allow_pickle=False) as z:
            views.append({
                'view_index': int(vmeta['view_index']),
                'view_name': str(vmeta['view_name']),
                'file': str(vmeta['file']),
                'rgb': np.asarray(z['rgb'], dtype=np.uint8),
                'depth_m': np.asarray(z['depth_m'], dtype=np.float32),
                'valid_depth': np.asarray(z['valid_depth'], dtype=bool),
                'K': np.asarray(z['K'], dtype=np.float64),
                'T_world_optical': np.asarray(z['T_world_optical'], dtype=np.float64),
                'target_mask': np.asarray(z['target_mask'], dtype=bool),
                'obstacle_mask': np.asarray(z['obstacle_mask'], dtype=bool),
                'q_view_actual': np.asarray(z['q_view_actual'], dtype=np.float64),
                'base_pose_w': tuple(float(x) for x in z['base_pose_w']),
                'mask_source': str(vmeta.get('mask_source', 'oracle_instance_seg_controlled')),
            })
    return {
        'case_id': str(om['case_id']),
        'case_dir': str(case_dir),
        'target_class': str(om['target_class']),
        'floor_z_m': float(om['floor_z_m']),
        'shelf_front_edge_x': float(om['shelf_front_edge_x']),
        'shelf_clearance_m': float(om['shelf_clearance_m']),
        'retract_mode': str(om['retract_mode']),
        'static_fixture_shapes': list(om.get('static_fixture_shapes', [])),
        'q_start_canon': [float(x) for x in om['q_start_canon']],
        'views': views,
    }
