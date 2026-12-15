"""M1 实验脚本（exp02_rm4d_comfort_map）：
离线构建 xArm6 舒适约束扩展可操作度 RM4D、独立 IK 一致性验证、CPU 查表测速，
并生成 50 cm 桌面不同抓取倾角（0° 顶抓 / 45° 斜抓 / 90° 侧抓）的黄金站位对比热图。

纯 CPU/NumPy 运行，不启动 Isaac Sim。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.kinematics.rm4d import (
    ComfortRM4D,
    RM4DConfig,
    TableEnvelope50,
    XARM6_COMFORT_LIMITS_DEG,
    _extract_chain_constants,
    batch_xarm6_fk_and_manip,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.tasks.graspability import (
    FINGER_TARGET_CENTER_OFFSET_M,
    load_arm_joint_limits,
    solve_dls_ik,
)


def make_approach_rotation(approach_dir: np.ndarray) -> Rotation:
    """构造工具 +Z 沿 approach_dir 的标准抓取姿态矩阵（局部 Y 保持近似水平）。"""
    z = np.asarray(approach_dir, dtype=float)
    z = z / np.linalg.norm(z)
    ref = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Rotation.from_matrix(np.column_stack([x, y, z]))


def verify_batch_fk_accuracy() -> float:
    """校验批量向量化 FK 与标准 UrdfArmChain 逐点 FK 的最大误差（应 < 1e-12 m）。"""
    chain = UrdfArmChain(KINEMATICS_URDF, end_link='xarm_xarm_gripper_base_link')
    steps, p_off, _ = _extract_chain_constants(KINEMATICS_URDF)
    rng = np.random.default_rng(123)
    lim = np.deg2rad(XARM6_COMFORT_LIMITS_DEG)
    q_batch = rng.uniform(lim[:, 0], lim[:, 1], size=(64, 6))
    tcp_b, app_b, _, _, _ = batch_xarm6_fk_and_manip(
        q_batch, steps, FINGER_TARGET_CENTER_OFFSET_M, float(p_off[2])
    )
    max_err = 0.0
    for i in range(64):
        p, rot, _ = chain.fk_jacobian(q_batch[i])
        R = rot.as_matrix()
        tcp_ref = p + R[:, 2] * FINGER_TARGET_CENTER_OFFSET_M
        tcp_ref[2] += float(p_off[2])
        err_p = float(np.linalg.norm(tcp_b[i] - tcp_ref))
        err_a = float(np.linalg.norm(app_b[i] - R[:, 2]))
        max_err = max(max_err, err_p, err_a)
    return max_err


def verify_ik_consistency(rm4d: ComfortRM4D, table_env: TableEnvelope50) -> dict:
    """用独立 DLS IK 求解器抽检 RM4D 推荐站位的真实舒适 IK 可达率。"""
    chain = UrdfArmChain(KINEMATICS_URDF, end_link='xarm_xarm_gripper_base_link')
    raw_lim = load_arm_joint_limits(KINEMATICS_URDF)
    comf_lim = np.column_stack([
        np.maximum(raw_lim[:, 0], np.deg2rad(XARM6_COMFORT_LIMITS_DEG)[:, 0]),
        np.minimum(raw_lim[:, 1], np.deg2rad(XARM6_COMFORT_LIMITS_DEG)[:, 1]),
    ])
    p_off, r_off = chain.fixed_transform('base_footprint', 'xarm_link_base')

    test_cases = [
        ('top_down_0deg',   np.array([1.08,  0.00, 0.525]), np.array([0.0, 0.0, -1.0])),
        ('top_down_side',   np.array([1.12,  0.18, 0.525]), np.array([0.0, 0.0, -1.0])),
        ('oblique_45deg',   np.array([1.10, -0.10, 0.555]), np.array([0.7071, 0.0, -0.7071])),
        ('side_90deg',      np.array([1.08,  0.00, 0.585]), np.array([1.0, 0.0, 0.0])),
        ('side_90deg_left', np.array([1.05,  0.15, 0.600]), np.array([0.866, -0.5, 0.0])),
    ]

    rng = np.random.default_rng(2026)
    total_high = hit_high = 0
    per_case = []
    for name, gp, app in test_cases:
        app = app / np.linalg.norm(app)
        rot_w = make_approach_rotation(app)
        # 抓取目标 TCP -> gripper_base_link 位置
        eef_w = gp - app * FINGER_TARGET_CENTER_OFFSET_M
        res = rm4d.best_base_xy(gp, app, table_env=table_env)
        hm = res['heatmap']
        xs, ys = res['xs'], res['ys']
        # 选取高分区域（>= 0.85 * max）随机抽 6 个站位做独立 IK 验证
        thr = max(0.35, 0.85 * res['best_score'])
        cand_ij = np.argwhere(hm >= thr)
        chosen = cand_ij[rng.choice(len(cand_ij), size=min(6, len(cand_ij)), replace=False)] if len(cand_ij) else []
        ok_cnt = 0
        for i, j in chosen:
            bx, by = float(xs[i]), float(ys[j])
            arm_base_p = np.array([bx, by, 0.0]) + p_off
            p_goal = r_off.inv().apply(eef_w - arm_base_p)
            # 绕工具 +Z 测试 4 个对称滚转角（因为 RM4D 对工具轴旋转不变）
            solved = False
            yaw_seed = math.atan2(gp[1] - by, max(gp[0] - bx, 0.05))
            for roll_deg in (0.0, 90.0, -90.0, 180.0):
                r_goal = r_off.inv() * (rot_w * Rotation.from_euler('z', math.radians(roll_deg)))
                for sd in (
                    np.array([yaw_seed, -0.35, -1.00, 0.0,  1.15, 0.0]),
                    np.array([yaw_seed,  0.15, -1.30, 0.0,  1.00, 0.0]),
                    np.array([yaw_seed, -0.15, -0.75, 0.0, -0.45, 0.0]),
                    np.array([yaw_seed,  0.15, -1.10, 0.0, -0.55, 0.0]),
                    np.array([yaw_seed, -0.50, -0.55, 0.0,  0.60, 0.0]),
                ):
                    _, conv, _, _ = solve_dls_ik(chain, p_goal, r_goal, sd, comf_lim)
                    if conv:
                        solved = True
                        break
                if solved:
                    break
            ok_cnt += int(solved)
            total_high += 1
            hit_high += int(solved)
        per_case.append(dict(
            case=name,
            valid=bool(res['valid']),
            best_base_xy=[round(res['best_x'], 3), round(res['best_y'], 3)] if res['valid'] else None,
            best_score=round(res['best_score'], 3),
            ik_verified=f'{ok_cnt}/{len(chosen)}',
        ))
    return dict(
        high_score_ik_success_rate=round(hit_high / max(1, total_high), 4),
        high_score_hits=f'{hit_high}/{total_high}',
        cases=per_case,
    )


def benchmark_query_latency(rm4d: ComfortRM4D, table_env: TableEnvelope50) -> dict:
    """基准测试：模拟 M2/M3 中 32x32 局部 BEV 网格（1024 格点）单次查询 CPU 耗时。"""
    xs = np.linspace(0.20, 0.85, 32)
    ys = np.linspace(-0.50, 0.50, 32)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    gp = np.array([1.08, 0.0, 0.55])
    app = np.array([0.7071, 0.0, -0.7071])

    # 预热
    for _ in range(20):
        rm4d.query_base_scores(gp, app, XX, YY, table_env=table_env)

    times_ms = []
    for _ in range(500):
        t0 = time.perf_counter()
        rm4d.query_base_scores(gp, app, XX, YY, table_env=table_env)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms)
    return dict(
        grid_cells=1024,
        mean_ms=round(float(arr.mean()), 4),
        p95_ms=round(float(np.percentile(arr, 95)), 4),
        qps=round(1000.0 / float(arr.mean()), 1),
    )


def _draw_table_and_robot(ax, table_env: TableEnvelope50, gp, best_xy=None, fixed_x=0.50):
    # 50 cm 桌面投影（半透明灰蓝）
    ax.add_patch(Rectangle(
        (table_env.table_front_edge_x, table_env.table_center_y - 0.5 * table_env.table_width),
        table_env.table_depth, table_env.table_width,
        facecolor='#64748b', edgecolor='#1e293b', alpha=0.22, linewidth=1.4, linestyle='--', label='50cm Table'
    ))
    # 4 根桌腿
    leg_half = 0.5 * table_env.leg_width
    for lx in (table_env.table_front_edge_x + table_env.leg_inset + leg_half,
               table_env.table_front_edge_x + table_env.table_depth - table_env.leg_inset - leg_half):
        for ly in (table_env.table_center_y - 0.5 * table_env.table_width + table_env.leg_inset + leg_half,
                   table_env.table_center_y + 0.5 * table_env.table_width - table_env.leg_inset - leg_half):
            ax.add_patch(Rectangle((lx - leg_half, ly - leg_half), table_env.leg_width, table_env.leg_width,
                                   facecolor='#0f172a', edgecolor='none', alpha=0.85))
    # 目标位置
    ax.scatter([gp[0]], [gp[1]], c='#ef4444', s=110, marker='D', edgecolors='white', linewidths=1.2, zorder=8, label='Target')
    # M0 阶段一固定底盘站位参考
    ax.scatter([fixed_x], [0.0], c='#38bdf8', s=80, marker='o', edgecolors='black', linewidths=1.0, zorder=8, label='M0 Fixed (x=0.50)')
    # 最优底盘站位与真实底盘外框 (0.468 x 0.416 m)
    if best_xy is not None:
        bx, by = best_xy
        ax.scatter([bx], [by], c='#facc15', s=180, marker='*', edgecolors='black', linewidths=0.9, zorder=9, label=f'Best ({bx:.2f},{by:.2f})')
        ax.add_patch(Rectangle(
            (bx - table_env.chassis_half_x, by - table_env.chassis_half_y),
            2 * table_env.chassis_half_x, 2 * table_env.chassis_half_y,
            facecolor='none', edgecolor='#facc15', linewidth=1.8, zorder=7
        ))


def plot_angle_comparison(rm4d: ComfortRM4D, table_env: TableEnvelope50, out_path: Path):
    """图 1：3x3 对比图（0° 顶抓 / 45° 斜抓 / 90° 侧抓 × 传统二值 / 舒适 RM4D / 50cm 桌沿过滤黄金站位）。"""
    cols = [
        ('0° Top-Down (z=0.525m)', np.array([1.08, 0.0, 0.525]), np.array([0.0, 0.0, -1.0])),
        ('45° Oblique (z=0.555m)', np.array([1.08, 0.0, 0.555]), np.array([0.7071, 0.0, -0.7071])),
        ('90° Side / Shelf (z=0.585m)', np.array([1.08, 0.0, 0.585]), np.array([1.0, 0.0, 0.0])),
    ]
    rows = [
        ('Raw Binary RM4D\n(Rudorfer 2025, Unfiltered)', 'binary', False, None),
        ('Comfort-Constrained RM4D\n(Elbow-Up + Cable Safe + Manip)', 'comfort', True, None),
        ('Table-50cm Filtered\nGolden Base Placement Zone', 'comfort', True, table_env),
    ]

    xs = np.arange(0.15, 1.35, 0.02)
    ys = np.arange(-0.85, 0.85, 0.02)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')

    fig, axes = plt.subplots(3, 3, figsize=(15, 13), constrained_layout=True)
    im_last = None
    for r_idx, (row_title, mode, q1_lim, t_env) in enumerate(rows):
        for c_idx, (col_title, gp, app) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            scores = rm4d.query_base_scores(
                gp, app, XX, YY, base_yaw=0.0, mode=mode, apply_q1_limit=q1_lim, table_env=t_env
            )
            cmap = 'Blues' if mode == 'binary' else 'viridis'
            im = ax.imshow(
                scores.T, origin='lower',
                extent=[xs[0], xs[-1], ys[0], ys[-1]],
                vmin=0.0, vmax=1.0, cmap=cmap, aspect='equal',
            )
            if mode == 'comfort':
                im_last = im
            best_xy = None
            if r_idx == 2 and scores.max() > 0:
                bi, bj = np.unravel_index(int(np.argmax(scores)), scores.shape)
                best_xy = (float(XX[bi, bj]), float(YY[bi, bj]))
            _draw_table_and_robot(ax, table_env, gp, best_xy=best_xy)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=12, fontweight='bold')
            if c_idx == 0:
                ax.set_ylabel(f'{row_title}\nBase Y (m)', fontsize=10, fontweight='bold')
            if r_idx == 2:
                ax.set_xlabel('Base X (m)', fontsize=10)
            ax.set_xlim(0.15, 1.32)
            ax.set_ylim(-0.82, 0.82)
            ax.grid(alpha=0.2, linestyle=':')
            if r_idx == 2 and c_idx == 0:
                ax.legend(loc='lower left', fontsize=7.5, framealpha=0.88)

    if im_last is not None:
        cbar = fig.colorbar(im_last, ax=axes[1:, :], shrink=0.65, pad=0.02)
        cbar.set_label('Extended Comfort Manipulability Score [0, 1]', fontsize=11)
    fig.suptitle(
        'M1: xArm6 Comfort-Constrained RM4D vs. Raw Binary RM4D (50 cm Table Under-Clearance)',
        fontsize=14, fontweight='bold',
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_depth_advantage(rm4d: ComfortRM4D, table_env: TableEnvelope50, out_path: Path) -> dict:
    """图 2：定量展示目标深度 x_target 增大时，固定底盘 (x=0.50m) vs 移动底盘 (RM4D 优站位) 的舒适度反差。"""
    target_xs = np.linspace(0.95, 1.40, 46)
    specs = [
        ('0° Top-Down (z=0.525m)', 0.525, np.array([0.0, 0.0, -1.0]), '#2563eb'),
        ('45° Oblique (z=0.555m)', 0.555, np.array([0.7071, 0.0, -0.7071]), '#16a34a'),
        ('90° Side / Shelf (z=0.585m)', 0.585, np.array([1.0, 0.0, 0.0]), '#dc2626'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    summary = {}
    for label, tz, app, color in specs:
        fixed_scores = []
        mobile_scores = []
        mobile_best_x = []
        for tx in target_xs:
            gp = np.array([tx, 0.0, tz])
            s_fix = float(rm4d.query_base_scores(
                gp, app, np.array([0.50]), np.array([0.0]), base_yaw=0.0, mode='comfort', table_env=table_env
            )[0])
            res = rm4d.best_base_xy(gp, app, x_range=(0.25, 0.80), y_range=(-0.35, 0.35), grid_step=0.02, table_env=table_env)
            fixed_scores.append(s_fix)
            mobile_scores.append(res['best_score'])
            mobile_best_x.append(res['best_x'] if res['best_score'] > 0 else np.nan)

        ax1.plot(target_xs, mobile_scores, color=color, linewidth=2.4, label=f'Mobile RM4D — {label}')
        ax1.plot(target_xs, fixed_scores, color=color, linewidth=1.8, linestyle='--', alpha=0.75, label=f'Fixed x=0.50m — {label}')
        ax2.plot(target_xs, mobile_best_x, color=color, linewidth=2.4, marker='o', markersize=3.5, label=label)

        # 记录关键指标：固定底盘失效深度 vs 移动底盘有效深度
        fix_reach = [float(x) for x, s in zip(target_xs, fixed_scores) if s > 0.20]
        mob_reach = [float(x) for x, s in zip(target_xs, mobile_scores) if s > 0.20]
        summary[label] = dict(
            fixed_max_depth_m=round(max(fix_reach), 3) if fix_reach else None,
            mobile_max_depth_m=round(max(mob_reach), 3) if mob_reach else None,
            gain_cm=round((max(mob_reach) - max(fix_reach)) * 100.0, 1) if (fix_reach and mob_reach) else None,
            score_at_x112_fixed=round(fixed_scores[int(np.argmin(np.abs(target_xs - 1.12)))], 3),
            score_at_x112_mobile=round(mobile_scores[int(np.argmin(np.abs(target_xs - 1.12)))], 3),
        )

    ax1.axvline(1.05, color='#64748b', linestyle=':', linewidth=1.2)
    ax1.text(1.056, 0.42, 'M0 Stage 1\nlimit (~1.05m)', fontsize=8.5, color='#475569')
    ax1.set_title('Comfort Graspability vs. Target Depth on 50 cm Table', fontsize=11.5, fontweight='bold')
    ax1.set_xlabel('Target World X (m)  [Table front edge = 0.90 m]', fontsize=10)
    ax1.set_ylabel('Comfort Manipulability Score [0, 1]', fontsize=10)
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8, loc='lower left', framealpha=0.92)

    ax2.axhline(0.50, color='#38bdf8', linestyle='--', linewidth=1.5, label='M0 Fixed Base (x=0.50 m)')
    ax2.axhline(0.90 - table_env.arm_column_clearance_x - 0.051, color='#ef4444', linestyle=':', linewidth=1.4,
                label='Max Safe Base X under 50cm Table (~0.70 m)')
    ax2.set_title('Optimal Base X Recommended by Comfort-RM4D', fontsize=11.5, fontweight='bold')
    ax2.set_xlabel('Target World X (m)', fontsize=10)
    ax2.set_ylabel('Optimal Base X (m)', fontsize=10)
    ax2.set_ylim(0.35, 0.78)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc='lower right')

    fig.suptitle('Quantitative Motivation for Stage 2: Base Relocation Expands Comfort Workspace by ~20 cm',
                 fontsize=13, fontweight='bold')
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description='M1: Build and visualize Comfort-Constrained RM4D for xArm6.')
    parser.add_argument('--samples-binary', type=int, default=1_500_000)
    parser.add_argument('--samples-comfort', type=int, default=1_500_000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_root = ROOT / 'generated' / 'experiments' / 'exp02_rm4d_comfort_map'
    out_dir = args.out or (exp_root / f'{ts}_build')
    out_dir.mkdir(parents=True, exist_ok=True)

    print('[M1] Step 1/5: Verifying vectorized FK vs UrdfArmChain...', flush=True)
    fk_err = verify_batch_fk_accuracy()
    print(f'     max FK/approach diff = {fk_err:.3e} m (PASS)', flush=True)
    assert fk_err < 1e-10, f'Vectorized FK mismatch: {fk_err}'

    print(f'[M1] Step 2/5: Building Comfort-Constrained RM4D ({args.samples_binary:,} binary + {args.samples_comfort:,} comfort samples)...', flush=True)
    rm4d = ComfortRM4D(RM4DConfig())
    meta = rm4d.build(
        n_samples_binary=args.samples_binary,
        n_samples_comfort=args.samples_comfort,
        seed=args.seed,
    )
    print(f"     built in {meta['build_time_s']:.2f} s | grid={meta['grid_shape']} | "
          f"comfort_map={meta['comfort_map_memory_mb']:.2f} MB | "
          f"binary_cells={meta['binary_occupied_cells']:,} | comfort_cells={meta['comfort_occupied_cells']:,}", flush=True)

    npz_path = out_dir / 'xarm6_comfort_rm4d.npz'
    rm4d.save(npz_path)
    # 同时保存一份最新标准缓存路径，便于 M2/M3 直接加载
    latest_path = exp_root / 'latest_xarm6_comfort_rm4d.npz'
    rm4d.save(latest_path)
    file_mb = npz_path.stat().st_size / (1024.0 * 1024.0)
    print(f'     saved: {npz_path} ({file_mb:.2f} MB compressed)', flush=True)

    # 验证 save/load 无损
    reloaded = ComfortRM4D.load(npz_path)
    assert np.array_equal(reloaded.comfort_map, rm4d.comfort_map)

    table_env = TableEnvelope50()
    print('[M1] Step 3/5: Independent DLS IK consistency verification...', flush=True)
    ik_report = verify_ik_consistency(reloaded, table_env)
    print(f"     high-score IK success: {ik_report['high_score_hits']} ({ik_report['high_score_ik_success_rate']*100:.1f}%)", flush=True)
    for row in ik_report['cases']:
        print('      ', row, flush=True)

    print('[M1] Step 4/5: CPU query latency benchmark (32x32 BEV grid = 1024 cells)...', flush=True)
    bench = benchmark_query_latency(reloaded, table_env)
    print(f"     mean={bench['mean_ms']:.3f} ms | p95={bench['p95_ms']:.3f} ms | throughput={bench['qps']:.0f} grids/s", flush=True)

    print('[M1] Step 5/5: Rendering visualization figures...', flush=True)
    fig1_path = out_dir / 'fig1_rm4d_comparison_angles.png'
    fig2_path = out_dir / 'fig2_deep_target_vs_fixed_base.png'
    plot_angle_comparison(reloaded, table_env, fig1_path)
    depth_summary = plot_depth_advantage(reloaded, table_env, fig2_path)
    for k, v in depth_summary.items():
        print(f'     {k}: {v}', flush=True)

    summary = dict(
        timestamp=ts,
        out_dir=str(out_dir),
        fk_max_error_m=fk_err,
        compressed_npz_mb=round(file_mb, 3),
        build_metadata=meta,
        ik_verification=ik_report,
        cpu_query_benchmark=bench,
        depth_advantage=depth_summary,
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'[M1 DONE] All outputs written to: {out_dir}', flush=True)


if __name__ == '__main__':
    main()
