"""exp15_rgbd_mapping / 15B-3：B1 (cuRobo V2) 与 B2 (nvblox_torch) 定量对照及 xArm6 cuRobo V2 混合规划端核验。

运行环境：`env_curobo`（项目内 `third_party/curobo`）。
严格分层验证（拒绝以可视化替代规划端验证）：
- 第 1 层（ESDF 生成与一致性）：对比 B1 与 B2 在解析盒体、薄板及 C06/C10 多站位实景上的 ESDF 精度、未知区与互一致性，输出 2D 切片图；
- 第 2 层（规划器活体碰撞核读取更新后地图）：在同一 xArm6 cuRobo V2 `VoxelGrid + Cuboid` 规划器上，使用同一批关节采样点核验：
  (a) 障碍物移入与移出（B1 与 B2 各自验证）；
  (b) 长方体原地 90° 旋转（显式复现旧签名漏更新漏洞 vs 修复后自动刷新 vs force=True）；
  (c) 底盘多站位变换 b0..b3（世界系 ESDF 与静态货架 Cuboid 同步变换至 base_footprint，不重锚定旧视角）；
  (d) B1 vs B2 vs Cuboid 基线的漏碰/误报对比，以及未知空间保守/乐观模式对比；
- 第 3 层（完整轨迹规划）：在更新后的 B1/B2 混合场景上执行真实 xArm6 `plan_pose`，验证轨迹生成与逐点无碰。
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
from PIL import Image, ImageDraw

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CUROBO_ROOT = ROOT / 'third_party' / 'curobo'
if str(CUROBO_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import MULTIBASE_REPLAY_ROOT, assert_safe_output_dir, load_multibase_replay_sequence
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    load_esdf_grid_npz,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.curobo.esdf_scene_adapter import CuRoboHybridSceneAdapter
from mobile_manipulator.planning.curobo.xarm6_model import Q_READY_COMFORT_RAD


def _colorize_esdf_slice(esdf_2d: np.ndarray, obs_2d: np.ndarray, vmin: float = -0.04, vmax: float = 0.16) -> np.ndarray:
    """将 2D ESDF 切片映射为高对比 RGB 伪彩（负=红，零表面=黄白，正=蓝青，未观测=暗灰叠纹）。"""
    h, w = esdf_2d.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    neg = esdf_2d < 0.0
    zero_band = np.abs(esdf_2d) <= 0.008
    pos = (~neg) & (~zero_band)

    # 负距离（障碍内部）：深红 -> 亮红
    t_neg = np.clip(-esdf_2d / max(abs(vmin), 1e-4), 0.0, 1.0)
    rgb[neg, 0] = (200 + 55 * t_neg[neg]).astype(np.uint8)
    rgb[neg, 1] = (45 * (1.0 - t_neg[neg])).astype(np.uint8)
    rgb[neg, 2] = (35 * (1.0 - t_neg[neg])).astype(np.uint8)

    # 零等值面带（|d| <= 8mm）：亮黄
    rgb[zero_band] = np.array([255, 240, 90], dtype=np.uint8)

    # 正距离（外部空间）：浅蓝 -> 深蓝
    t_pos = np.clip(esdf_2d / max(vmax, 1e-4), 0.0, 1.0)
    rgb[pos, 0] = (30 + 60 * (1.0 - t_pos[pos])).astype(np.uint8)
    rgb[pos, 1] = (180 - 110 * t_pos[pos]).astype(np.uint8)
    rgb[pos, 2] = (235 - 80 * t_pos[pos]).astype(np.uint8)

    # 未知区：降饱和并叠斜纹以明确区分未知 vs 已知自由
    unk = ~obs_2d
    if unk.any():
        yy, xx = np.indices((h, w))
        hatch = ((xx + yy) % 4 == 0) & unk
        rgb[unk] = (rgb[unk].astype(np.float32) * 0.42 + 45.0).astype(np.uint8)
        rgb[hatch] = np.array([95, 95, 105], dtype=np.uint8)
    return rgb


def _save_esdf_comparison_slice_png(
    *,
    out_path: Path,
    title: str,
    b1_grid: UniformESDFGrid,
    b2_grid: UniformESDFGrid | None,
    z_world_m: float,
) -> None:
    """绘制水平 XY 切片（指定 z_world_m）与垂直 XZ 切片（y 居中）的 B1 vs B2 对照图。"""
    centers = b1_grid.voxel_centers_in_frame()
    iz = int(np.argmin(np.abs(centers[0, 0, :, 2] - z_world_m)))
    iy = b1_grid.shape_xyz[1] // 2
    z_actual = float(centers[0, 0, iz, 2])
    y_actual = float(centers[0, iy, 0, 1])

    def _make_panel(grid: UniformESDFGrid, label: str) -> Image.Image:
        xy_img = _colorize_esdf_slice(grid.esdf_m[:, :, iz].T[::-1], grid.observed_mask[:, :, iz].T[::-1])
        xz_img = _colorize_esdf_slice(grid.esdf_m[:, iy, :].T[::-1], grid.observed_mask[:, iy, :].T[::-1])
        p_xy = Image.fromarray(xy_img, mode='RGB').resize((320, 320), resample=Image.Resampling.NEAREST)
        p_xz = Image.fromarray(xz_img, mode='RGB').resize((320, 240), resample=Image.Resampling.NEAREST)
        box = Image.new('RGB', (340, 620), color=(24, 24, 28))
        draw = ImageDraw.Draw(box)
        draw.text((10, 6), f'{label}\nXY slice z={z_actual:.3f}m (red<0, yellow~0, hatch=unknown)', fill=(240, 240, 240))
        box.paste(p_xy, (10, 42))
        draw.text((10, 366), f'XZ slice y={y_actual:.3f}m | obs={grid.summary_stats()["observed_voxels"]}/{grid.esdf_m.size}', fill=(220, 220, 220))
        box.paste(p_xz, (10, 384))
        return box

    panels = [_make_panel(b1_grid, f'B1 cuRobo V2 | {title}')]
    if b2_grid is not None:
        panels.append(_make_panel(b2_grid, f'B2 nvblox_torch | {title}'))
        # 差值图（|B1 - B2| on shared observed voxels）
        both_obs = b1_grid.observed_mask & b2_grid.observed_mask
        diff_xy = np.abs(b1_grid.esdf_m[:, :, iz] - b2_grid.esdf_m[:, :, iz]).T[::-1]
        diff_xz = np.abs(b1_grid.esdf_m[:, iy, :] - b2_grid.esdf_m[:, iy, :]).T[::-1]
        obs_xy = both_obs[:, :, iz].T[::-1]
        obs_xz = both_obs[:, iy, :].T[::-1]

        def _diff_rgb(d2d: np.ndarray, m2d: np.ndarray) -> np.ndarray:
            t = np.clip(d2d / 0.05, 0.0, 1.0)
            c = np.zeros((*d2d.shape, 3), dtype=np.uint8)
            c[..., 0] = (255 * t).astype(np.uint8)
            c[..., 1] = (220 * (1.0 - np.abs(t - 0.5) * 1.5)).clip(0, 255).astype(np.uint8)
            c[..., 2] = (180 * (1.0 - t)).astype(np.uint8)
            c[~m2d] = np.array([45, 45, 52], dtype=np.uint8)
            return c

        dbox = Image.new('RGB', (340, 620), color=(24, 24, 28))
        dd = ImageDraw.Draw(dbox)
        mad_mm = float(np.mean(np.abs(b1_grid.esdf_m[both_obs] - b2_grid.esdf_m[both_obs])) * 1000.0) if both_obs.any() else float('nan')
        dd.text((10, 6), f'|B1 - B2| Diff (0..50mm)\nshared_obs={int(both_obs.sum())} | MAD={mad_mm:.2f}mm', fill=(255, 235, 160))
        dbox.paste(Image.fromarray(_diff_rgb(diff_xy, obs_xy), mode='RGB').resize((320, 320), resample=Image.Resampling.NEAREST), (10, 42))
        dd.text((10, 366), 'XZ |B1 - B2| (dark=unshared unknown)', fill=(220, 220, 220))
        dbox.paste(Image.fromarray(_diff_rgb(diff_xz, obs_xz), mode='RGB').resize((320, 240), resample=Image.Resampling.NEAREST), (10, 384))
        panels.append(dbox)

    canvas = Image.new('RGB', (340 * len(panels), 620), color=(20, 20, 24))
    for i, p in enumerate(panels):
        canvas.paste(p, (340 * i, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _compare_two_grids(b1: UniformESDFGrid, b2: UniformESDFGrid) -> dict[str, Any]:
    if b1.shape_xyz != b2.shape_xyz:
        return {'comparable': False, 'reason': f'shape mismatch {b1.shape_xyz} vs {b2.shape_xyz}'}
    both_obs = b1.observed_mask & b2.observed_mask
    a = b1.esdf_m[both_obs].astype(np.float64)
    b = b2.esdf_m[both_obs].astype(np.float64)
    if len(a) == 0:
        return {'comparable': True, 'shared_observed_voxels': 0}
    diff = a - b
    adiff = np.abs(diff)
    near_b1 = both_obs & (np.abs(b1.esdf_m) <= 0.05)
    near_adiff = np.abs(b1.esdf_m[near_b1].astype(np.float64) - b2.esdf_m[near_b1].astype(np.float64)) if near_b1.any() else np.empty((0,))
    sign_agree = float(((a < 0.0) == (b < 0.0)).mean())
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 1e-6 and np.std(b) > 1e-6 else None
    return {
        'comparable': True,
        'shared_observed_voxels': int(both_obs.sum()),
        'b1_only_observed_voxels': int((b1.observed_mask & (~b2.observed_mask)).sum()),
        'b2_only_observed_voxels': int(((~b1.observed_mask) & b2.observed_mask).sum()),
        'shared_mad_mm': round(float(np.mean(adiff)) * 1000.0, 3),
        'shared_rmse_mm': round(float(np.sqrt(np.mean(diff ** 2))) * 1000.0, 3),
        'shared_p95_diff_mm': round(float(np.percentile(adiff, 95)) * 1000.0, 3),
        'shared_bias_b1_minus_b2_mm': round(float(np.mean(diff)) * 1000.0, 3),
        'near_5cm_mad_mm': round(float(np.mean(near_adiff)) * 1000.0, 3) if len(near_adiff) else None,
        'sign_agreement_shared_obs': round(sign_agree, 5),
        'pearson_corr_shared_obs': round(corr, 5) if corr is not None else None,
    }


def _make_probe_q_batch(adapter: CuRoboHybridSceneAdapter, base_pose_w: tuple[float, float, float]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """在舒适关节限位内构造确定性 xArm6 探测构型集合（覆盖货架前/中/左/右/深处，用真实 FK 记录末端位置）。"""
    # 在舒适限位内确定性采样一批姿态，确保机械臂末端/手指落在工作空间不同区域（中心、左侧、右侧、退避、深处）
    q_candidates = [
        np.deg2rad([-4.0, -55.0, -60.0, 0.0, 115.0, -2.3]),   # p0: Q_READY_COMFORT (safe retracted)
        np.deg2rad([0.0, -10.0, -55.0, 0.0, 65.0, 0.0]),      # p1: center mid-low reach
        np.deg2rad([0.0, 10.0, -70.0, 0.0, 60.0, 0.0]),       # p2: center forward reach
        np.deg2rad([14.0, 8.0, -68.0, 0.0, 60.0, 0.0]),       # p3: left (+Y) reach
        np.deg2rad([-14.0, 8.0, -68.0, 0.0, 60.0, 0.0]),      # p4: right (-Y) reach
        np.deg2rad([-8.0, 15.0, -78.0, 0.0, 63.0, 0.0]),      # p5: right-center deep
        np.deg2rad([24.0, 10.0, -70.0, 0.0, 60.0, 0.0]),      # p6: far left (+Y ~ +0.21m, clean yaw0->90 probe)
        np.deg2rad([-24.0, 10.0, -70.0, 0.0, 60.0, 0.0]),     # p7: far right (-Y ~ -0.21m)
        np.deg2rad([0.0, -35.0, -30.0, 0.0, 65.0, 0.0]),      # p8: shelf-height front-center free approach
        np.deg2rad([12.0, -35.0, -30.0, 0.0, 65.0, 0.0]),     # p9: shelf-height front-left free approach
        np.deg2rad([-8.0, -25.0, -32.0, 0.0, 57.0, 0.0]),     # p10: shelf-height right corridor (toward C10 neighbor)
        np.deg2rad([0.0, -20.0, -20.0, 0.0, 40.0, 0.0]),      # p11: shelf-height deep entry
    ]
    # 裁剪到严格舒适限位内
    lo = adapter.limits_rad[:, 0] + 1e-3
    hi = adapter.limits_rad[:, 1] - 1e-3
    q_batch = np.stack([np.clip(q, lo, hi) for q in q_candidates], axis=0)

    # 通过活体 FK 记录每个探测构型的实际世界系末端坐标
    fk_chk = adapter.query_xarm6_collision(q_batch, activation_distance_m=0.0)
    bx, by, byaw = base_pose_w
    c, s = math.cos(byaw), math.sin(byaw)
    R_wb = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_wb = np.array([bx, by, 0.0], dtype=np.float64)
    probe_meta = []
    for i, p_b in enumerate(fk_chk['eef_pos_base']):
        p_w = R_wb @ np.array(p_b, dtype=np.float64) + t_wb
        probe_meta.append({
            'probe_idx': i,
            'q_deg': [round(float(v), 2) for v in np.rad2deg(q_batch[i])],
            'eef_pos_base': p_b,
            'eef_pos_world': [round(float(v), 4) for v in p_w],
        })
    return q_batch, probe_meta


def _shift_esdf_center(grid: UniformESDFGrid, new_center_w: tuple[float, float, float], new_name: str) -> UniformESDFGrid:
    """将 UniformESDFGrid 平移到新世界系中心（用于障碍物移入/移出对照测试）。"""
    pose = (
        float(new_center_w[0]),
        float(new_center_w[1]),
        float(new_center_w[2]),
        grid.center_pose_wxyz[3],
        grid.center_pose_wxyz[4],
        grid.center_pose_wxyz[5],
        grid.center_pose_wxyz[6],
    )
    return UniformESDFGrid(
        name=new_name,
        esdf_m=grid.esdf_m.copy(),
        observed_mask=grid.observed_mask.copy(),
        voxel_size_m=grid.voxel_size_m,
        center_pose_wxyz=pose,
        frame_id=grid.frame_id,
        unknown_policy=grid.unknown_policy,
        unknown_fill_value_m=grid.unknown_fill_value_m,
        backend_name=grid.backend_name,
        backend_version=grid.backend_version,
        data_source=grid.data_source,
        view_names_order=grid.view_names_order,
        metadata=dict(grid.metadata),
    )


def _make_world_cuboid_shape(
    path: str,
    body_name: str,
    center_w: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    yaw_rad: float = 0.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """构造与 `world_box(sh, body_poses)` 完全兼容的世界系可旋转 Cuboid 字典及 4x4 刚体位姿。"""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = np.asarray(center_w, dtype=np.float64)
    hx, hy, hz = 0.5 * size_xyz[0], 0.5 * size_xyz[1], 0.5 * size_xyz[2]
    sh = {
        'path': path,
        'body': body_name,
        'enabled': True,
        'local_min': [-hx, -hy, -hz],
        'local_max': [hx, hy, hz],
    }
    return sh, {body_name: T}


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15B-3 B1 vs B2 comparison and xArm6 planner verification.')
    parser.add_argument('--in-15b-dir', type=str, default=None, help='Read-only 15b dir containing b1_curobo/ and b2_nvblox/.')
    parser.add_argument('--out-dir', type=str, required=True, help='Fresh timestamped root output directory for exp15.')
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    import torch

    out_root = Path(args.out_dir).resolve()
    in_15b = Path(args.in_15b_dir).resolve() if args.in_15b_dir else (out_root / '15b')
    b1_dir = in_15b / 'b1_curobo'
    b2_dir = in_15b / 'b2_nvblox'
    out_verify = assert_safe_output_dir(
        out_root,
        subdir_name='15b/planner_verify',
        sentinel_files=('15b_planner_verify_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    vis_dir = out_verify / 'visuals'
    out_verify.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    b1_report = json.loads((b1_dir / 'b1_curobo_report.json').read_text(encoding='utf-8'))
    b2_available = (b2_dir / 'b2_nvblox_report.json').is_file()
    b2_report = json.loads((b2_dir / 'b2_nvblox_report.json').read_text(encoding='utf-8')) if b2_available else None
    print(f'[15B-Verify] b1_available=True, b2_available={b2_available}')

    # =========================================================================
    # 第 1 层：B1 vs B2 地图定量对照与 2D 切片可视化
    # =========================================================================
    tier1_comparison: dict[str, Any] = {
        'b2_nvblox_available': b2_available,
        'analytical': {},
        'multibase_replay': {},
        'visual_slices': [],
    }
    for bm_name in ('analytical_box', 'analytical_thin_plate_20mm'):
        g1 = load_esdf_grid_npz(b1_dir / f'{bm_name}.npz')
        g2 = load_esdf_grid_npz(b2_dir / f'{bm_name}.npz') if b2_available and (b2_dir / f'{bm_name}.npz').is_file() else None
        tier1_comparison['analytical'][bm_name] = {
            'b1_eval': b1_report['analytical_benchmarks'][bm_name]['analytical_eval'],
            'b1_diag': b1_report['analytical_benchmarks'][bm_name]['mapper_diag'],
            'b2_eval': b2_report['analytical_benchmarks'][bm_name]['analytical_eval'] if b2_report else None,
            'b2_diag': b2_report['analytical_benchmarks'][bm_name]['mapper_diag'] if b2_report else None,
            'b1_vs_b2': _compare_two_grids(g1, g2) if g2 is not None else None,
        }
        vp = vis_dir / f'esdf_slice_{bm_name}.png'
        _save_esdf_comparison_slice_png(out_path=vp, title=bm_name, b1_grid=g1, b2_grid=g2, z_world_m=0.60 if 'box' in bm_name else 0.65)
        tier1_comparison['visual_slices'].append(str(vp.relative_to(out_root)))

    replay_cases = sorted(p for p in MULTIBASE_REPLAY_ROOT.iterdir() if p.is_dir())
    for cdir in replay_cases:
        cid = cdir.name
        tier1_comparison['multibase_replay'][cid] = {}
        for mode in ('full_scene', 'env_target_excluded'):
            g1 = load_esdf_grid_npz(b1_dir / f'{cid}__{mode}.npz')
            g2 = load_esdf_grid_npz(b2_dir / f'{cid}__{mode}.npz') if b2_available and (b2_dir / f'{cid}__{mode}.npz').is_file() else None
            tier1_comparison['multibase_replay'][cid][mode] = {
                'b1_summary': g1.summary_stats(),
                'b2_summary': g2.summary_stats() if g2 is not None else None,
                'b1_vs_b2': _compare_two_grids(g1, g2) if g2 is not None else None,
            }
            vp = vis_dir / f'esdf_slice_{cid}_{mode}.png'
            _save_esdf_comparison_slice_png(out_path=vp, title=f'{cid[:3]}_{mode}', b1_grid=g1, b2_grid=g2, z_world_m=0.56)
            tier1_comparison['visual_slices'].append(str(vp.relative_to(out_root)))

    # =========================================================================
    # 初始化唯一共享的 xArm6 cuRobo V2 混合规划场景适配器（VoxelGrid + Cuboid）
    # =========================================================================
    print('[15B-Verify] Initializing CuRoboHybridSceneAdapter (xArm6 + parallel gripper + VoxelGrid + Cuboid) ...')
    adapter = CuRoboHybridSceneAdapter(
        limit_mode='comfort',
        max_cuboids=80,
        max_voxel_dims_m=(1.0, 1.0, 0.7),
        min_voxel_size_m=0.01,
        use_cuda_graph=False,
        warmup_iterations=2,
    )
    print(f'  -> built in {adapter.build_time_s}s, warmup {adapter.warmup_time_s}s, init peak VRAM {adapter.init_peak_vram_mb}MB')

    ref_base = (0.28, 0.0, 0.0)
    q_probes, probe_meta = _make_probe_q_batch(adapter, ref_base)

    # =========================================================================
    # 第 2 层：规划器活体碰撞核读取更新后地图核验
    # =========================================================================
    tier2: dict[str, Any] = {
        'probe_configs': probe_meta,
        'test_2a_esdf_move_in_out': {},
        'test_2b_cuboid_inplace_rotation_cache': {},
        'test_2c_multibase_sync_and_backend_comparison': {},
    }

    # --- Test 2A: ESDF 障碍物移入 / 移出（B1 与 B2 分别送入同一 xArm6 规划器） ---
    # 选取探针 2（末端伸向中心前下方）的真实世界位置，把解析盒体 ESDF 中心直接移至该探针末端处（移入），再移走 +0.35m（移出）
    probe_target_idx = 2
    probe_eef_w = np.array(probe_meta[probe_target_idx]['eef_pos_world'], dtype=np.float64)
    # 盒体前表面在 grid_center.x - 0.08 处、盒心在 grid_center.z - 0.05 处；
    # 将 grid_center 移到 probe_eef_w + (+0.08, 0.0, +0.05) 使解析盒体的实测前表面精确撞击该探针末端/手腕球体！
    move_in_center = (float(probe_eef_w[0] + 0.08), float(probe_eef_w[1]), float(probe_eef_w[2] + 0.05))
    move_out_center = (float(probe_eef_w[0] + 0.08), float(probe_eef_w[1] + 0.40), float(probe_eef_w[2] + 0.05))

    backends_for_2a = [('b1_curobo', load_esdf_grid_npz(b1_dir / 'analytical_box.npz'))]
    if b2_available and (b2_dir / 'analytical_box.npz').is_file():
        backends_for_2a.append(('b2_nvblox', load_esdf_grid_npz(b2_dir / 'analytical_box.npz')))

    for btag, box_grid in backends_for_2a:
        # 1) 空场景（远离的障碍）
        g_out = _shift_esdf_center(box_grid, move_out_center, f'{btag}_box_out')
        st_out = adapter.load_hybrid_scene(base_pose_w=ref_base, esdf_grid_world=g_out, force=True)
        q_out = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
        # 2) 障碍物移入探针 2 处（不传 force=True，测试自动缓存失效！）
        g_in = _shift_esdf_center(box_grid, move_in_center, f'{btag}_box_in')
        st_in = adapter.load_hybrid_scene(base_pose_w=ref_base, esdf_grid_world=g_in, force=False)
        q_in = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
        # 3) 障碍物再次移出（不传 force=True）
        st_back = adapter.load_hybrid_scene(base_pose_w=ref_base, esdf_grid_world=g_out, force=False)
        q_back = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)

        tier2['test_2a_esdf_move_in_out'][btag] = {
            'target_probe_idx': probe_target_idx,
            'target_probe_eef_w': [round(float(v), 4) for v in probe_eef_w],
            'move_in_grid_center_w': [round(v, 4) for v in move_in_center],
            'move_out_grid_center_w': [round(v, 4) for v in move_out_center],
            'step1_moved_out': {
                'load': st_out,
                'probe_in_collision': q_out['in_collision'][probe_target_idx],
                'probe_max_cost': q_out['max_sphere_cost'][probe_target_idx],
                'total_colliding_probes': q_out['n_in_collision'],
            },
            'step2_moved_in_auto_refresh': {
                'load': st_in,
                'probe_in_collision': q_in['in_collision'][probe_target_idx],
                'probe_max_cost': q_in['max_sphere_cost'][probe_target_idx],
                'total_colliding_probes': q_in['n_in_collision'],
            },
            'step3_moved_out_auto_refresh': {
                'load': st_back,
                'probe_in_collision': q_back['in_collision'][probe_target_idx],
                'probe_max_cost': q_back['max_sphere_cost'][probe_target_idx],
                'total_colliding_probes': q_back['n_in_collision'],
            },
            'passed': bool(
                st_in['reloaded']
                and st_back['reloaded']
                and (not q_out['in_collision'][probe_target_idx])
                and q_in['in_collision'][probe_target_idx]
                and (not q_back['in_collision'][probe_target_idx])
            ),
        }
        print(f'[15B-2A] {btag}: out={q_out["in_collision"][probe_target_idx]} (cost={q_out["max_sphere_cost"][probe_target_idx]}) '
              f'-> in={q_in["in_collision"][probe_target_idx]} (cost={q_in["max_sphere_cost"][probe_target_idx]}) '
              f'-> back={q_back["in_collision"][probe_target_idx]} | passed={tier2["test_2a_esdf_move_in_out"][btag]["passed"]}')

    # --- Test 2B: Cuboid 原地 90° 旋转（显式复现旧缓存漏洞 vs 修复后自动更新 vs force=True） ---
    # 把细长板中心放在 probe 3 (左侧 +Y) 与 probe 2 (中心) 之间的 probe 2 处偏前，使 yaw=0° 时不碰 probe 3，yaw=90° 时横扫撞上 probe 3!
    p2 = np.array(probe_meta[2]['eef_pos_world'], dtype=np.float64)
    p3 = np.array(probe_meta[3]['eef_pos_world'], dtype=np.float64)
    # 放置在 p3.x 处、y=0（中心），长 0.44m（覆盖 y in [-0.22, +0.22] 当 yaw=90°）、厚 0.04m（y in [-0.02, +0.02] 当 yaw=0°）
    bar_center = (float(p3[0]), 0.0, float(p3[2]))
    bar_size = (0.44, 0.04, 0.16)
    sh_bar0, bodies_yaw0 = _make_world_cuboid_shape('/World/Test/RotBar', 'RotBar', bar_center, bar_size, yaw_rad=0.0)
    sh_bar90, bodies_yaw90 = _make_world_cuboid_shape('/World/Test/RotBar', 'RotBar', bar_center, bar_size, yaw_rad=0.5 * math.pi)
    cuboid_yaw0 = [sh_bar0]
    cuboid_yaw90 = [sh_bar90]

    # (1) 用旧无旋转签名载入 yaw=0°
    st_leg0 = adapter.load_hybrid_scene(
        base_pose_w=ref_base, cuboid_shapes_world=cuboid_yaw0, scene_body_poses=bodies_yaw0, force=True, simulate_legacy_signature_no_rotation=True,
    )
    q_leg0 = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
    # (2) 保持中心与尺寸完全不变，仅原地旋转 90°，使用旧无旋转签名（force=False）-> 预期触发缓存命中漏更新！
    st_leg90 = adapter.load_hybrid_scene(
        base_pose_w=ref_base, cuboid_shapes_world=cuboid_yaw90, scene_body_poses=bodies_yaw90, force=False, simulate_legacy_signature_no_rotation=True,
    )
    q_leg90 = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
    # (3) 同样从 yaw=0° 出发，启用修复后含旋转四元数的默认签名（force=False）-> 预期自动识别旋转并刷新！
    _ = adapter.load_hybrid_scene(
        base_pose_w=ref_base, cuboid_shapes_world=cuboid_yaw0, scene_body_poses=bodies_yaw0, force=True, simulate_legacy_signature_no_rotation=False,
    )
    st_fix90 = adapter.load_hybrid_scene(
        base_pose_w=ref_base, cuboid_shapes_world=cuboid_yaw90, scene_body_poses=bodies_yaw90, force=False, simulate_legacy_signature_no_rotation=False,
    )
    q_fix90 = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
    # (4) force=True 对照
    st_force90 = adapter.load_hybrid_scene(
        base_pose_w=ref_base, cuboid_shapes_world=cuboid_yaw90, scene_body_poses=bodies_yaw90, force=True, simulate_legacy_signature_no_rotation=False,
    )
    q_force90 = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)

    probe_side_idx = 6  # p6 在 yaw=0° 时位于 y=+0.21m 远离薄板，旋转至 yaw=90° 后被 0.44m 长板扫中！
    tier2['test_2b_cuboid_inplace_rotation_cache'] = {
        'bar_center_w': [round(v, 4) for v in bar_center],
        'bar_size_xyz_m': list(bar_size),
        'probe_side_idx': probe_side_idx,
        'yaw0_baseline': {
            'probe_side_in_collision': q_leg0['in_collision'][probe_side_idx],
            'probe_side_cost': q_leg0['max_sphere_cost'][probe_side_idx],
            'colliding_probe_indices': [i for i, c in enumerate(q_leg0['in_collision']) if c],
        },
        'legacy_signature_yaw90_no_force': {
            'reloaded': st_leg90['reloaded'],
            'cache_hit': st_leg90['cache_hit'],
            'probe_side_in_collision': q_leg90['in_collision'][probe_side_idx],
            'probe_side_cost': q_leg90['max_sphere_cost'][probe_side_idx],
            'colliding_probe_indices': [i for i, c in enumerate(q_leg90['in_collision']) if c],
            'bug_reproduced_stale_collision': bool(
                (not st_leg90['reloaded'])
                and (q_leg90['in_collision'][probe_side_idx] == q_leg0['in_collision'][probe_side_idx])
            ),
        },
        'fixed_signature_yaw90_no_force': {
            'reloaded': st_fix90['reloaded'],
            'cache_hit': st_fix90['cache_hit'],
            'probe_side_in_collision': q_fix90['in_collision'][probe_side_idx],
            'probe_side_cost': q_fix90['max_sphere_cost'][probe_side_idx],
            'colliding_probe_indices': [i for i, c in enumerate(q_fix90['in_collision']) if c],
        },
        'force_true_yaw90_reference': {
            'reloaded': st_force90['reloaded'],
            'probe_side_in_collision': q_force90['in_collision'][probe_side_idx],
            'probe_side_cost': q_force90['max_sphere_cost'][probe_side_idx],
            'matches_fixed_exact': bool(q_fix90['max_sphere_cost'] == q_force90['max_sphere_cost']),
        },
        'passed': bool(
            (not st_leg90['reloaded'])
            and st_fix90['reloaded']
            and (not q_leg0['in_collision'][probe_side_idx])
            and (not q_leg90['in_collision'][probe_side_idx])
            and q_fix90['in_collision'][probe_side_idx]
            and (q_fix90['max_sphere_cost'] == q_force90['max_sphere_cost'])
        ),
    }
    print(f'[15B-2B] Rotation bug repro (probe {probe_side_idx}): legacy_reloaded={st_leg90["reloaded"]} col={q_leg90["in_collision"][probe_side_idx]} '
          f'| fixed_reloaded={st_fix90["reloaded"]} col={q_fix90["in_collision"][probe_side_idx]} (cost={q_fix90["max_sphere_cost"][probe_side_idx]}) '
          f'| passed={tier2["test_2b_cuboid_inplace_rotation_cache"]["passed"]}')

    # --- Test 2C: C06 & C10 多站位同步变换 (b0..b3) + B1 vs B2 vs Cuboid 基线 + 未知区策略核验 ---
    tier3_planning: dict[str, Any] = {}

    for cdir in replay_cases:
        seq = load_multibase_replay_sequence(cdir)
        cid = seq['case_id']
        static_shapes = seq['static_fixture_shapes']

        # 构造既有 Cuboid 基线（UnifiedLocalEnvironment 聚类障碍 + 静态货架）
        ule = UnifiedLocalEnvironment(
            static_fixture_shapes=static_shapes,
            floor_z_m=seq['floor_z_m'],
            shelf_front_edge_x=seq['shelf_front_edge_x'],
            shelf_clearance_m=seq['shelf_clearance_m'],
            retract_mode=seq['retract_mode'],
            target_class=seq['target_class'],
            initial_base_pose_w=seq['views'][0]['base_pose_w'],
        )
        for v in seq['views']:
            ule.ingest_view(
                depth_m=v['depth_m'],
                valid_depth=v['valid_depth'],
                K=v['K'],
                T_world_optical=v['T_world_optical'],
                target_mask=v['target_mask'],
                obstacle_mask=v['obstacle_mask'],
                base_pose_w=v['base_pose_w'],
                rgb=v['rgb'],
                view_name=v['view_name'],
                mask_source=v['mask_source'],
            )
        cuboid_val, obs_shapes, _ = ule.build_online_validator(carve_free_space=True)

        g1_env = load_esdf_grid_npz(b1_dir / f'{cid}__env_target_excluded.npz')
        g2_env = load_esdf_grid_npz(b2_dir / f'{cid}__env_target_excluded.npz') if b2_available and (b2_dir / f'{cid}__env_target_excluded.npz').is_file() else None

        base_tests = []
        for v in seq['views']:
            bp = v['base_pose_w']
            # (1) Cuboid-only baseline
            st_cub = adapter.load_hybrid_scene(base_pose_w=bp, cuboid_shapes_world=cuboid_val.scene_shapes, esdf_grid_world=None, force=True)
            q_cub = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
            # (2) B1 ESDF (unknown optimistic) + static shelf cuboids
            st_b1 = adapter.load_hybrid_scene(base_pose_w=bp, cuboid_shapes_world=static_shapes, esdf_grid_world=g1_env, unknown_as_occupied=False, force=True)
            q_b1 = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
            # (3) B1 ESDF (unknown conservative occupied) + static shelf cuboids
            st_b1_unk = adapter.load_hybrid_scene(base_pose_w=bp, cuboid_shapes_world=static_shapes, esdf_grid_world=g1_env, unknown_as_occupied=True, force=True)
            q_b1_unk = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
            # (4) B2 nvblox_torch ESDF + static shelf cuboids
            b2_rec = None
            if g2_env is not None:
                st_b2 = adapter.load_hybrid_scene(base_pose_w=bp, cuboid_shapes_world=static_shapes, esdf_grid_world=g2_env, unknown_as_occupied=False, force=True)
                q_b2 = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
                st_b2_unk = adapter.load_hybrid_scene(base_pose_w=bp, cuboid_shapes_world=static_shapes, esdf_grid_world=g2_env, unknown_as_occupied=True, force=True)
                q_b2_unk = adapter.query_xarm6_collision(q_probes, activation_distance_m=0.0)
                b2_rec = {
                    'update_ms': st_b2['update_ms'],
                    'esdf_pose_base': st_b2['esdf']['center_pose_base_wxyz'],
                    'n_in_collision': q_b2['n_in_collision'],
                    'in_collision': q_b2['in_collision'],
                    'max_sphere_cost': q_b2['max_sphere_cost'],
                    'n_in_collision_unknown_occupied': q_b2_unk['n_in_collision'],
                    'in_collision_unknown_occupied': q_b2_unk['in_collision'],
                }

            base_tests.append({
                'view_name': v['view_name'],
                'base_pose_w': [round(x, 5) for x in bp],
                'cuboid_baseline': {
                    'n_obs_clusters': len(obs_shapes),
                    'update_ms': st_cub['update_ms'],
                    'n_in_collision': q_cub['n_in_collision'],
                    'in_collision': q_cub['in_collision'],
                    'max_sphere_cost': q_cub['max_sphere_cost'],
                },
                'b1_curobo_hybrid': {
                    'update_ms': st_b1['update_ms'],
                    'esdf_pose_base': st_b1['esdf']['center_pose_base_wxyz'],
                    'n_in_collision': q_b1['n_in_collision'],
                    'in_collision': q_b1['in_collision'],
                    'max_sphere_cost': q_b1['max_sphere_cost'],
                    'n_in_collision_unknown_occupied': q_b1_unk['n_in_collision'],
                    'in_collision_unknown_occupied': q_b1_unk['in_collision'],
                },
                'b2_nvblox_hybrid': b2_rec,
            })

        # 检查站位变化是否真正引起了碰撞查询与网格位姿同步变化
        b1_poses = [bt['b1_curobo_hybrid']['esdf_pose_base'] for bt in base_tests]
        b1_costs = [bt['b1_curobo_hybrid']['max_sphere_cost'] for bt in base_tests]
        tier2['test_2c_multibase_sync_and_backend_comparison'][cid] = {
            'esdf_pose_changed_across_bases': len({tuple(p) for p in b1_poses}) == len(b1_poses),
            'collision_costs_changed_across_bases': len({tuple(c) for c in b1_costs}) > 1,
            'per_base_results': base_tests,
        }

        # =====================================================================
        # 第 3 层：完整轨迹规划核验（同一 xArm6 规划器，在 C06/C10 的 B1 与 B2 混合场景上）
        # 使用严格位于 xArm6 舒适限位内的真实 FK 可达末端位姿作为目标，确保测试的是规划与避障而非不可达姿态。
        # =====================================================================
        bp0 = seq['views'][0]['base_pose_w']
        from scipy.spatial.transform import Rotation as _Rot
        q_goal_fk = np.deg2rad(np.array([12.0, -35.0, -30.0, 0.0, 65.0, 0.0], dtype=np.float32))
        js_g = adapter._JointState.from_position(
            torch.as_tensor(q_goal_fk.reshape(1, 6), device='cuda:0', dtype=torch.float32),
            joint_names=list(adapter.planner.joint_names),
        )
        tp_g = adapter.planner.compute_kinematics(js_g).tool_poses.to_dict()['xarm_link6']
        p_gb = tp_g.position.detach().cpu().numpy().reshape(3).astype(np.float64)
        q_gb_wxyz = tp_g.quaternion.detach().cpu().numpy().reshape(4).astype(np.float64)
        R_gb = _Rot.from_quat([q_gb_wxyz[1], q_gb_wxyz[2], q_gb_wxyz[3], q_gb_wxyz[0]]).as_matrix()
        c0, s0 = math.cos(bp0[2]), math.sin(bp0[2])
        R_wb0 = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        goal_pos_w = R_wb0 @ p_gb + np.array([bp0[0], bp0[1], 0.0], dtype=np.float64)
        goal_R_w = R_wb0 @ R_gb

        tier3_planning[cid] = {}
        for pname, g_esdf, c_shapes in (
            ('cuboid_baseline', None, cuboid_val.scene_shapes),
            ('b1_curobo_hybrid', g1_env, static_shapes),
            *(([('b2_nvblox_hybrid', g2_env, static_shapes)]) if g2_env is not None else []),
        ):
            _ = adapter.load_hybrid_scene(
                base_pose_w=bp0,
                cuboid_shapes_world=c_shapes,
                esdf_grid_world=g_esdf,
                unknown_as_occupied=False,
                force=True,
            )
            pres = adapter.plan_pose_world(
                q_start_rad=Q_READY_COMFORT_RAD,
                eef_pos_w=goal_pos_w,
                eef_R_w=goal_R_w,
                base_pose_w=bp0,
                max_attempts=4,
                enable_graph_attempt=1,
            )
            tier3_planning[cid][pname] = pres
            print(f'[15B-Tier3] {cid[:3]} | {pname:18s} | success={pres["success"]} plan_ms={pres["plan_ms"]} '
                  f'traj_free={pres.get("traj_collision_free")} n_wp={pres.get("n_waypoints")}')

    # 额外第 3 层阻断对照：在同一舒适可达目标末端处直接放入 B1 盒体 ESDF 阻断末端 -> 验证规划器更新地图后拒绝穿障！
    from scipy.spatial.transform import Rotation as _Rot2
    q_blk_fk = np.deg2rad(np.array([0.0, -28.0, -35.0, 0.0, 63.0, 0.0], dtype=np.float32))
    js_blk = adapter._JointState.from_position(
        torch.as_tensor(q_blk_fk.reshape(1, 6), device='cuda:0', dtype=torch.float32),
        joint_names=list(adapter.planner.joint_names),
    )
    tp_blk = adapter.planner.compute_kinematics(js_blk).tool_poses.to_dict()['xarm_link6']
    p_bb = tp_blk.position.detach().cpu().numpy().reshape(3).astype(np.float64)
    q_bb_wxyz = tp_blk.quaternion.detach().cpu().numpy().reshape(4).astype(np.float64)
    goal_block_pos = p_bb + np.array([ref_base[0], ref_base[1], 0.0], dtype=np.float64)
    goal_block_R = _Rot2.from_quat([q_bb_wxyz[1], q_bb_wxyz[2], q_bb_wxyz[3], q_bb_wxyz[0]]).as_matrix()
    g1_box = load_esdf_grid_npz(b1_dir / 'analytical_box.npz')
    g_clear = _shift_esdf_center(g1_box, (float(goal_block_pos[0] + 0.08), float(goal_block_pos[1] + 0.45), float(goal_block_pos[2] + 0.05)), 'tier3_clear')
    g_block = _shift_esdf_center(g1_box, (float(goal_block_pos[0] + 0.08), float(goal_block_pos[1]), float(goal_block_pos[2] + 0.05)), 'tier3_blocking_goal')
    _ = adapter.load_hybrid_scene(base_pose_w=ref_base, esdf_grid_world=g_clear, force=True)
    plan_clear = adapter.plan_pose_world(q_start_rad=Q_READY_COMFORT_RAD, eef_pos_w=goal_block_pos, eef_R_w=goal_block_R, base_pose_w=ref_base, max_attempts=4)
    _ = adapter.load_hybrid_scene(base_pose_w=ref_base, esdf_grid_world=g_block, force=False)
    plan_blocked = adapter.plan_pose_world(q_start_rad=Q_READY_COMFORT_RAD, eef_pos_w=goal_block_pos, eef_R_w=goal_block_R, base_pose_w=ref_base, max_attempts=2)
    tier3_planning['obstacle_blocking_goal_response'] = {
        'goal_pos_w': [round(float(v), 5) for v in goal_block_pos],
        'clear_esdf_plan': plan_clear,
        'blocked_esdf_plan': plan_blocked,
        'planner_responded_to_map_block': bool(plan_clear['success'] and (not plan_blocked['success'])),
    }
    print(f'[15B-Tier3] Blocking goal response: clear_succ={plan_clear["success"]} -> blocked_succ={plan_blocked["success"]}')

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    adapter.destroy()

    full_report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'planner_runtime_info': {
            'curobo_path': str(adapter.curobo_path),
            'curobo_version': adapter.curobo_version,
            'limit_mode': adapter.limit_mode,
            'build_time_s': adapter.build_time_s,
            'warmup_time_s': adapter.warmup_time_s,
            'init_peak_vram_mb': adapter.init_peak_vram_mb,
            'total_peak_vram_mb': peak_vram_mb,
            'voxel_buffer_capacity': adapter.voxel_buffer_capacity,
        },
        'tier1_esdf_generation_and_b1_b2_comparison': tier1_comparison,
        'tier2_planner_collision_query_verification': tier2,
        'tier3_full_trajectory_planning_verification': tier3_planning,
    }
    out_json = out_verify / '15b_planner_verify_report.json'
    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15B-Verify] Complete. Saved report to {out_json} (peak VRAM {peak_vram_mb} MB)')


if __name__ == '__main__':
    main()
