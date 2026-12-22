"""纯 CPU 绘图脚本：生成 Batch 1 报告所需碰撞体剖面叠图与分级场景正反例视觉对比图。

无需启动 Isaac Sim；直接读取：
- `assets/ycb/processed/025_mug/025_mug_geom.npz`（真实扫描网格顶点）
- `generated/experiments/exp04_batch1_diag/mug_physx_collider_slices.npz`（Isaac Sim 实时 PhysX 烘焙碰撞体剖面）
- `generated/experiments/exp04_batch1_diag/obs_replay_v1/`（保存的 RGB-D 与掩膜帧）
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launch.experiments.exp04_batch1_diag.batch1_scenarios import (
    MUG_CANONICAL_BODY_CENTER_XY,
    MUG_CANONICAL_HANDLE_ANGLE_DEG,
)
from mobile_manipulator.perception.observation_replay import load_online_observation_case


def plot_mug_collider_and_finger_overlay(
    slices_npz: Path,
    out_png: Path,
):
    """三联图：025_mug 真实扫描网格 vs PhysX convexDecomposition 实际碰撞体 vs 冻结 32×31.9mm 平行手指叠图。"""
    sl = np.load(str(slices_npz))
    u_grid = sl['u_grid'] * 1000.0
    z_grid = sl['z_grid'] * 1000.0
    handle_uz = sl['handle_uz']
    r_grid = sl['r_grid'] * 1000.0
    cavity_rz = sl['cavity_rz']
    u_xy = sl['u_xy'] * 1000.0
    w_xy = sl['w_xy'] * 1000.0
    slice_xy = sl['slice_xy']

    # 加载真实扫描网格顶点并转至以杯身中心为原点、+U 沿把手方向、+W 沿把手切向的坐标系
    g = np.load(str(ROOT / 'assets/ycb/processed/025_mug/025_mug_geom.npz'))
    v = g['vertices'].astype(np.float64)
    cx, cy = MUG_CANONICAL_BODY_CENTER_XY
    th = math.radians(MUG_CANONICAL_HANDLE_ANGLE_DEG)
    u_v = ((v[:, 0] - cx) * math.cos(th) + (v[:, 1] - cy) * math.sin(th)) * 1000.0
    w_v = (-(v[:, 0] - cx) * math.sin(th) + (v[:, 1] - cy) * math.cos(th)) * 1000.0
    z_v = v[:, 2] * 1000.0

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel A: Handle U-Z cross-section (|w| < 2.5mm)
    ax = axes[0]
    ax.imshow(
        handle_uz,
        origin='lower',
        extent=[u_grid[0], u_grid[-1], z_grid[0], z_grid[-1]],
        cmap='Blues', alpha=0.60, aspect='equal', interpolation='nearest',
    )
    m_h = (np.abs(w_v) < 3.0) & (u_v >= 25.0)
    ax.scatter(u_v[m_h], z_v[m_h], s=4, c='#111111', alpha=0.75, label='Scan mesh slice (|w|<3mm)')
    # Overlay frozen parallel finger cross-section (31.93 mm radial x 32.0 mm vertical) attempting to enter handle hole
    ax.add_patch(Rectangle(
        (41.0, -16.0), 31.93, 32.0,
        linewidth=2.0, edgecolor='#d62728', facecolor='#d62728', alpha=0.22, linestyle='--',
        label='Frozen finger (31.9 x 32.0 mm)\nCANNOT fit ~21mm hole',
    ))
    ax.set_title('A. Handle Hole U-Z Profile\n(Blue = Cooked PhysX Collider)', fontsize=10.5, fontweight='bold')
    ax.set_xlabel('Radial U from cup center (mm)')
    ax.set_ylabel('Local Z (mm)')
    ax.set_xlim(25, 78)
    ax.set_ylim(-44, 44)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper right', fontsize=7.2, framealpha=0.88)

    # Panel B: Cup Cavity R-Z axial cross-section (|u| < 3mm, along W)
    ax = axes[1]
    ax.imshow(
        cavity_rz,
        origin='lower',
        extent=[r_grid[0], r_grid[-1], z_grid[0], z_grid[-1]],
        cmap='Blues', alpha=0.60, aspect='equal', interpolation='nearest',
    )
    m_c = (np.abs(u_v) < 3.0)
    ax.scatter(w_v[m_c], z_v[m_c], s=4, c='#111111', alpha=0.75, label='Scan mesh slice (|u|<3mm)')
    # Overlay rim-pinch inner finger inside hollow cavity (width 31.93 mm) + outer finger outside wall
    ax.add_patch(Rectangle(
        (-36.0, 5.0), 31.93, 40.0,
        linewidth=1.8, edgecolor='#2ca02c', facecolor='#2ca02c', alpha=0.22,
        label='Rim pinch: inner finger in cavity\n(31.9mm < ~76mm cavity)',
    ))
    ax.add_patch(Rectangle(
        (-74.0, 5.0), 31.93, 40.0,
        linewidth=1.8, edgecolor='#2ca02c', facecolor='#2ca02c', alpha=0.22,
    ))
    ax.set_title('B. Cup Cavity R-Z Axial Profile\n(Hollow Interior Preserved?)', fontsize=10.5, fontweight='bold')
    ax.set_xlabel('Tangential W from cup center (mm)')
    ax.set_ylabel('Local Z (mm)')
    ax.set_xlim(-50, 50)
    ax.set_ylim(-44, 48)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='center', bbox_to_anchor=(0.56, 0.70), fontsize=7.2, framealpha=0.88)

    # Panel C: Horizontal X-Y cross-section at z = +15 mm
    ax = axes[2]
    ax.imshow(
        slice_xy,
        origin='lower',
        extent=[u_xy[0], u_xy[-1], w_xy[0], w_xy[-1]],
        cmap='Blues', alpha=0.60, aspect='equal', interpolation='nearest',
    )
    m_xy = np.abs(z_v - 15.0) < 2.0
    ax.scatter(u_v[m_xy], w_v[m_xy], s=4, c='#111111', alpha=0.75, label='Scan mesh (z=+15mm)')
    # Overlay external handle pinch fingers (pinching 14.2 mm handle bar along +-W, NO finger in hole!)
    ax.add_patch(Rectangle(
        (52.0, +9.0), 32.0, 31.93,
        linewidth=1.8, edgecolor='#ff7f0e', facecolor='#ff7f0e', alpha=0.25,
        label='External handle pinch\n(clear of cup body & hole)',
    ))
    ax.add_patch(Rectangle(
        (52.0, -9.0 - 31.93), 32.0, 31.93,
        linewidth=1.8, edgecolor='#ff7f0e', facecolor='#ff7f0e', alpha=0.25,
    ))
    ax.set_title('C. Horizontal Slice z=+15 mm\n(External Handle Pinch Clearance)', fontsize=10.5, fontweight='bold')
    ax.set_xlabel('Radial U toward handle (mm)')
    ax.set_ylabel('Tangential W (mm)')
    ax.set_xlim(-50, 86)
    ax.set_ylim(-50, 50)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper left', fontsize=7.2, framealpha=0.88)

    fig.suptitle('YCB 025_mug: Scan Mesh vs Cooked PhysX convexDecomposition vs Frozen Parallel Fingers (32.0 x 31.93 mm)', fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=160)
    plt.close(fig)


def _overlay_masks(rgb: np.ndarray, t_mask: np.ndarray, o_mask: np.ndarray) -> np.ndarray:
    img = rgb.astype(np.float32).copy()
    if t_mask.any():
        img[t_mask] = 0.62 * img[t_mask] + 0.38 * np.array([40.0, 235.0, 80.0])
    if o_mask.any():
        img[o_mask] = 0.65 * img[o_mask] + 0.35 * np.array([245.0, 75.0, 75.0])
    return np.clip(img, 0, 255).astype(np.uint8)


def plot_graded_views_montage(dataset_dir: Path, out_png: Path):
    """生成 10 个分级条件的首帧 (SV_front_mid) 与补观 (SV_left_oblique) RGB+掩膜叠图总览。"""
    case_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir() and (p / 'online_meta.json').exists())
    n = len(case_dirs)
    fig, axes = plt.subplots(n, 2, figsize=(11.8, 2.55 * n), dpi=130)
    if n == 1:
        axes = np.array([axes])

    for row_i, cdir in enumerate(case_dirs):
        case = load_online_observation_case(cdir)
        for col_i in range(2):
            ax = axes[row_i, col_i]
            if col_i < len(case.views):
                vf = case.views[col_i]
                ov = _overlay_masks(vf.rgb, vf.target_mask, vf.obstacle_mask)
                ax.imshow(ov)
                t_px = int(vf.target_mask.sum())
                o_px = int(vf.obstacle_mask.sum())
                ax.set_title(
                    f'{case.case_id}\n{vf.view_name}  (Target={t_px:,} px, Obs={o_px:,} px)',
                    fontsize=8.5, fontweight='bold', pad=4,
                )
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center')
            ax.axis('off')

    fig.suptitle('Batch 1 Graded Conditions (C01-C10): Saved View 0 (SV_front_mid) & View 1 (SV_left_oblique)\nGreen = Target Mask, Red = Obstacle Mask', fontsize=11.5, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.985], w_pad=1.8, h_pad=0.9)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=130)
    plt.close(fig)


def plot_batch1_summary(replay_json: Path, table_json: Path, shelf_json: Path, out_png: Path):
    """汇总对比图：C01–C10 的 A vs C 规划可行数、分项耗时（gen+adapt vs plan）与 PhysX 实测状态。"""
    rep = json.loads(replay_json.read_text(encoding='utf-8'))
    physx: dict[str, dict] = {}
    for pj in (table_json, shelf_json):
        if pj.exists():
            physx.update(json.loads(pj.read_text(encoding='utf-8')).get('physx_results', {}))

    cids = sorted(rep['runs']['2v'].keys())
    short_labels = [
        'C01 Table Box',
        'C02 Shelf Box',
        'C03 Table Pudding',
        'C04 Shelf Pudding',
        'C05 Table Mug(Side)',
        'C06 Shelf Mug(Side)',
        'C07 Table Mug(Back)',
        'C08 Shelf Mug(Back)',
        'C09 Shelf Sight-Occ',
        'C10 Shelf Corridor',
    ]

    a_feas, c_feas = [], []
    a_gen_adp, a_plan, c_gen_adp, c_plan = [], [], [], []
    status_tags = []

    for cid in cids:
        m_a = rep['runs']['2v'][cid]['methods']['centered_analytical']
        m_c = rep['runs']['2v'][cid]['methods']['offcenter_analytical']
        a_feas.append(m_a['n_stage3_plan_feasible'])
        c_feas.append(m_c['n_stage3_plan_feasible'])
        a_gen_adp.append(m_a['timings_ms']['gen_ms'] + m_a['timings_ms']['adapt_ms'])
        a_plan.append(m_a['timings_ms']['plan_ms'])
        c_gen_adp.append(m_c['timings_ms']['gen_ms'] + m_c['timings_ms']['adapt_ms'])
        c_plan.append(m_c['timings_ms']['plan_ms'])

        pr = physx.get(cid, {})
        if cid in ('C01_table_simple_box', 'C02_shelf_simple_box'):
            status_tags.append('1v PASS (0 unexp)')
        elif cid in ('C03_table_pudding_long_x', 'C04_shelf_pudding_long_x'):
            status_tags.append('1v FAIL_ext -> 2v PASS (palm touch)')
        elif cid in ('C05_table_mug_handle_side', 'C06_shelf_mug_handle_side'):
            status_tags.append('A/C:0 (L1>80mm) | Off-Rim:PASS, Hdl:FAIL')
        elif cid in ('C07_table_mug_handle_back', 'C08_shelf_mug_handle_back'):
            status_tags.append('A/C:0 (L1>80mm) | Off-Rim:PASS')
        elif cid == 'C09_shelf_pudding_sight_neighbor':
            status_tags.append('2v FAIL_ext (-11mm) | OrigTraj:PASS')
        else:
            status_tags.append('A/C:0 (18 closing rej) | OrigTraj:HIT')

    y = np.arange(len(cids))
    h = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=160, sharey=True)

    # Panel 1: Feasible plans (2v, K=16) + PhysX outcome annotation
    ax1.barh(y - h / 2, a_feas, height=h, color='#4c78a8', label='A: centered_analytical (2v)')
    ax1.barh(y + h / 2, c_feas, height=h, color='#f58518', label='C: offcenter_analytical (2v)')
    for i in range(len(cids)):
        mx = max(a_feas[i], c_feas[i])
        ax1.text(mx + 0.25, y[i], f'A={a_feas[i]}, C={c_feas[i]}  [{status_tags[i]}]', va='center', fontsize=8.0, color='#222222')
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_labels, fontsize=9.0, fontweight='bold')
    ax1.invert_yaxis()
    ax1.set_xlim(0, 21.5)
    ax1.set_xlabel('Feasible Plans within K=16 Budget (2 views)', fontsize=9.5, fontweight='bold')
    ax1.set_title('A. Feasible Candidates (2v, K=16) & PhysX Outcomes', fontsize=10.5, fontweight='bold')
    ax1.grid(axis='x', alpha=0.25)
    ax1.legend(loc='lower right', fontsize=8.2)

    # Panel 2: Separated timings (gen+adapt vs plan_ms)
    ax2.barh(y - h / 2, a_gen_adp, height=h, color='#72b7b2', label='A: gen + adapt (ms)')
    ax2.barh(y - h / 2, a_plan, left=a_gen_adp, height=h, color='#4c78a8', label='A: plan (ms)')
    ax2.barh(y + h / 2, c_gen_adp, height=h, color='#eeca3b', label='C: gen + adapt (ms)')
    ax2.barh(y + h / 2, c_plan, left=c_gen_adp, height=h, color='#f58518', label='C: plan (ms)')
    for i in range(len(cids)):
        ta = a_gen_adp[i] + a_plan[i]
        tc = c_gen_adp[i] + c_plan[i]
        ax2.text(ta + 40, y[i] - h / 2, f'{ta:.0f} ms', va='center', fontsize=7.5, color='#2c4c70')
        ax2.text(tc + 40, y[i] + h / 2, f'{tc:.0f} ms', va='center', fontsize=7.5, color='#9a4d08')
    ax2.set_xlim(0, 4100)
    ax2.set_xlabel('CPU Wall Time (ms, Pure-CPU Offline Replay)', fontsize=9.5, fontweight='bold')
    ax2.set_title('B. Separated Timing Breakdown (2v: gen+adapt vs plan)', fontsize=10.5, fontweight='bold')
    ax2.grid(axis='x', alpha=0.25)
    ax2.legend(loc='center right', bbox_to_anchor=(0.99, 0.45), fontsize=8.0, framealpha=0.92)

    fig.suptitle('Batch 1 Graded Conditions (C01-C10): Online A vs C Replay & PhysX Summary (K=16, 0.35 rad/s)', fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'generated/experiments/exp04_batch1_diag/figures')
    args = parser.parse_args()

    sl_npz = args.data_dir / 'mug_physx_collider_slices.npz'
    if sl_npz.exists():
        plot_mug_collider_and_finger_overlay(sl_npz, args.out_dir / 'fig1_mug_collider_and_finger_overlay.png')
        print(f'[OK] Saved {args.out_dir / "fig1_mug_collider_and_finger_overlay.png"}')

    ds_dir = args.data_dir / 'obs_replay_v1'
    if ds_dir.exists():
        plot_graded_views_montage(ds_dir, args.out_dir / 'fig2_graded_views_and_masks.png')
        print(f'[OK] Saved {args.out_dir / "fig2_graded_views_and_masks.png"}')

    rep_json = args.data_dir / 'replay_a_vs_c_summary.json'
    if rep_json.exists():
        plot_batch1_summary(
            rep_json,
            args.data_dir / 'physx_batch1_table.json',
            args.data_dir / 'physx_batch1_shelf.json',
            args.out_dir / 'fig3_batch1_a_vs_c_summary.png',
        )
        print(f'[OK] Saved {args.out_dir / "fig3_batch1_a_vs_c_summary.png"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
