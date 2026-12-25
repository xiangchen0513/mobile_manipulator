#!/usr/bin/env python3
"""生成 exp18 第二轮（零速度）vs 第三轮（电子驻车保持）按阶段对齐底盘漂移与控制响应四联图（纯 CPU 只读）。"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
DEFAULT_R2_DIR = ROOT / 'generated/experiments/exp18_sync_observation/20261224_130000_exp18_resume'


def _configure_cjk_font() -> None:
    cjk_candidates = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in cjk_candidates if f in avail), 'DejaVu Sans')
    plt.rcParams['font.sans-serif'] = [chosen, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def _stage_stats(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for sub, grp in itertools.groupby(rows, key=lambda r: r['substage']):
        g = list(grp)
        xy = [float(r['base_drift_xy_mm']) for r in g]
        yw = [float(r['base_drift_yaw_deg']) for r in g]
        out[sub] = {
            'start_step': int(g[0]['sim_step']),
            'end_step': int(g[-1]['sim_step']),
            'n_steps': len(g),
            'end_xy_mm': round(xy[-1], 3),
            'peak_xy_mm': round(max(xy), 3),
            'end_yaw_deg': round(yw[-1], 4),
            'peak_yaw_deg': round(max(yw), 4),
        }
    return out


def plot_r3_vs_r2(r2_dir: Path, r3_dir: Path, out_png: Path) -> dict:
    _configure_cjk_font()
    r2_rows = [json.loads(l) for l in (r2_dir / '18b/continuous_c06_observation_steps.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    r3_rows = [json.loads(l) for l in (r3_dir / '18b/continuous_c06_observation_steps.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    r3_rep = json.loads((r3_dir / '18b/18b_sync_observation_report.json').read_text(encoding='utf-8'))

    s2 = np.array([r['sim_step'] for r in r2_rows], dtype=np.int32)
    xy2 = np.array([r['base_drift_xy_mm'] for r in r2_rows], dtype=np.float64)
    yw2 = np.array([r['base_drift_yaw_deg'] for r in r2_rows], dtype=np.float64)

    s3 = np.array([r['sim_step'] for r in r3_rows], dtype=np.int32)
    xy3 = np.array([r['base_drift_xy_mm'] for r in r3_rows], dtype=np.float64)
    yw3 = np.array([r['base_drift_yaw_deg'] for r in r3_rows], dtype=np.float64)
    req3 = np.array([r['base_cmd_requested_body'] for r in r3_rows], dtype=np.float64)
    app3 = np.array([r['base_cmd_applied_body'] for r in r3_rows], dtype=np.float64)
    act3 = np.array([bool(r['base_hold_active']) for r in r3_rows], dtype=bool)
    vel_a3 = np.array([r['root_vel_w_after'] for r in r3_rows], dtype=np.float64)
    vxy_a3 = np.hypot(vel_a3[:, 0], vel_a3[:, 1]) * 1000.0  # mm/s

    st2 = _stage_stats(r2_rows)
    st3 = _stage_stats(r3_rows)

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2), dpi=160)
    fig.patch.set_facecolor('#FFFFFF')
    fig.suptitle(
        'exp18 C06 第二轮（零速度）vs 第三轮（已有电子驻车保持）按阶段对齐底盘漂移与响应对比',
        fontsize=14.0, fontweight='bold', y=0.975,
    )

    stage_lines = [
        (47, '重力沉降完\n(47)', '#7F8C8D'),
        (111, 'F0判稳\n(111)', '#2980B9'),
        (116, 'F0成帧\n(116)', '#1F618D'),
        (1185, 'R3 KeyError:72\n(1185)', '#C0392B'),
        (1207, 'R2 VIA_1完\n(1207)', '#8E44AD'),
        (1972, 'R2 O成帧\n(1972)', '#16A085'),
    ]

    # Panel A: XY error vs fixed ref (0.28, 0, 0)
    ax_a = axes[0, 0]
    ax_a.plot(s2, xy2, color='#E67E22', lw=1.9, label='第二轮 (zero_velocity, 步2367越线20.02mm中止)')
    ax_a.plot(s3, xy3, color='#27AE60', lw=2.2, label='第三轮 (electronic_hold, 步1185因KeyError:72中止)')
    ax_a.axhline(20.0, color='#C0392B', ls='--', lw=1.3, label='XY 漂移中止线 (20.0 mm)')
    ax_a.scatter([2367], [xy2[-1]], color='#C0392B', marker='X', s=65, zorder=6)
    ax_a.scatter([1185], [xy3[-1]], color='#1E8449', marker='D', s=55, zorder=6)
    for sx, lbl, col in stage_lines:
        ax_a.axvline(sx, color=col, ls=':', lw=0.9, alpha=0.7)
    ax_a.axvspan(117, 1185, color='#EAFAF1', alpha=0.45, label='共同可比段 VIA_1 (步 117–1185)')
    ax_a.annotate('R3 VIA_1 峰值 0.606 mm\n(对比 R2 15.476 mm, -96.1%)',
                  xy=(650, 0.61), xytext=(320, 7.2),
                  arrowprops=dict(arrowstyle='->', color='#1E8449', lw=1.2),
                  fontsize=8.6, color='#145A32', fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.3', fc='#EAFAF1', ec='#27AE60', alpha=0.95))
    ax_a.annotate('R2 步2367 首次越线\n20.017 mm',
                  xy=(2367, 20.017), xytext=(1780, 14.5),
                  arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.1),
                  fontsize=8.3, color='#922B21',
                  bbox=dict(boxstyle='round,pad=0.25', fc='#FDEDEC', ec='#C0392B', alpha=0.92))
    ax_a.set_title('A. 相对固定参考站位 (0.28, 0, 0) 的底盘 XY 误差曲线', fontsize=10.8, fontweight='bold')
    ax_a.set_xlabel('物理仿真步 (120 Hz)')
    ax_a.set_ylabel('XY 相对初始站位误差 (mm)')
    ax_a.set_xlim(0, 2450)
    ax_a.set_ylim(-0.6, 22.5)
    ax_a.grid(alpha=0.28, ls='--')
    ax_a.legend(loc='upper left', fontsize=7.8, framealpha=0.94)

    # Panel B: Yaw error vs fixed ref (0.28, 0, 0)
    ax_b = axes[0, 1]
    ax_b.plot(s2, yw2, color='#E67E22', lw=1.9, label='第二轮 (zero_velocity, O处峰值 2.481°)')
    ax_b.plot(s3, yw3, color='#27AE60', lw=2.2, label='第三轮 (electronic_hold, 1185步峰值 0.0223°)')
    ax_b.axhline(3.0, color='#C0392B', ls='--', lw=1.3, label='Yaw 漂移中止线 (3.0°)')
    for sx, lbl, col in stage_lines:
        ax_b.axvline(sx, color=col, ls=':', lw=0.9, alpha=0.7)
    ax_b.axvspan(117, 1185, color='#EAFAF1', alpha=0.45)
    ax_b.annotate('共同段 VIA_1:\nR2 峰值 0.2806°\nR3 峰值 0.0223° (-92.1%)',
                  xy=(700, 0.022), xytext=(360, 1.35),
                  arrowprops=dict(arrowstyle='->', color='#1E8449', lw=1.2),
                  fontsize=8.6, color='#145A32', fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.3', fc='#EAFAF1', ec='#27AE60', alpha=0.95))
    ax_b.set_title('B. 相对固定参考站位的底盘偏航误差 |yaw| 曲线', fontsize=10.8, fontweight='bold')
    ax_b.set_xlabel('物理仿真步 (120 Hz)')
    ax_b.set_ylabel('|偏航误差| (deg)')
    ax_b.set_xlim(0, 2450)
    ax_b.set_ylim(-0.1, 3.25)
    ax_b.grid(alpha=0.28, ls='--')
    ax_b.legend(loc='upper left', fontsize=8.0, framealpha=0.94)

    # Panel C: R3 electronic hold requested/applied velocity & actual planar speed
    ax_c = axes[1, 0]
    ax_c.plot(s3, req3[:, 0] * 1000.0, color='#2980B9', lw=1.6, label='请求/下发 vx (mm/s, 峰值 7.84 mm/s)')
    ax_c.plot(s3, req3[:, 1] * 1000.0, color='#8E44AD', lw=1.2, label='请求/下发 vy (mm/s, 峰值 0.25 mm/s)')
    ax_c.plot(s3, vxy_a3, color='#D35400', lw=1.1, alpha=0.80, label='步后实测平面根速度 |v_xy| (mm/s)')
    ax_c.axvspan(1, 45, color='#F2F3F4', alpha=0.85, label='ready=False 重力沉降期 (严格零命令)')
    ax_c.axvline(45, color='#7F8C8D', ls='--', lw=1.0)
    ax_c.axvline(116, color='#1F618D', ls=':', lw=1.0)
    ax_c.set_title('C. 第三轮驻车保持下发速度与步后实测根速度（零限幅、零安全触发）', fontsize=10.8, fontweight='bold')
    ax_c.set_xlabel('物理仿真步 (120 Hz)')
    ax_c.set_ylabel('速度 (mm/s)')
    ax_c.set_xlim(0, 1210)
    ax_c.grid(alpha=0.28, ls='--')
    ax_c.legend(loc='upper right', fontsize=7.8, framealpha=0.94)

    # Panel D: Stage-aligned quantitative bar chart + root cause summary box
    ax_d = axes[1, 1]
    cats = ['重力沉降\n峰值 XY', 'F0 成帧\n终值 XY', 'VIA_1 共同段\n峰值 XY', 'VIA_1 终值\nXY']
    r2_vals = [
        st2['post_reset_gravity_settle']['peak_xy_mm'],
        st2['capture_F0_SV_front_mid']['end_xy_mm'],
        max(float(r['base_drift_xy_mm']) for r in r2_rows if 117 <= r['sim_step'] <= 1185),
        float(r2_rows[1184]['base_drift_xy_mm']),
    ]
    r3_vals = [
        st3['post_reset_gravity_settle']['peak_xy_mm'],
        st3['capture_F0_SV_front_mid']['end_xy_mm'],
        st3['move_and_settle_VIA_1_comfort_via']['peak_xy_mm'],
        st3['move_and_settle_VIA_1_comfort_via']['end_xy_mm'],
    ]
    x = np.arange(len(cats))
    w = 0.35
    b2 = ax_d.bar(x - w / 2, r2_vals, width=w, color='#E67E22', label='第二轮 (zero_velocity)')
    b3 = ax_d.bar(x + w / 2, r3_vals, width=w, color='#27AE60', label='第三轮 (electronic_hold)')
    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f'{h:.2f}', ha='center', va='bottom', fontsize=8.3)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(cats, fontsize=8.8)
    ax_d.set_ylabel('相对 (0.28, 0, 0) 平移误差 (mm)')
    ax_d.set_ylim(0, 24.5)
    ax_d.set_title('D. 同阶段对齐平移误差对比与第三轮中止根因说明', fontsize=10.8, fontweight='bold')
    ax_d.legend(loc='upper right', fontsize=8.0, framealpha=0.95)
    ax_d.grid(axis='y', alpha=0.28, ls='--')

    note = (
        "第三轮中止根因（非底盘漂移、非碰撞保护）：\n"
        "• 步 1184 VIA_1 到位 (cmd_id=72 succeeded 退出 _active_commands)\n"
        "• 步 1185 submit_base_velocity 触发 InProcessCommands 128条共享淘汰，\n"
        "  逐出 cmd_id=72 -> command_result(72) 抛出 KeyError: 72\n"
        "• 有效帧 1/3 (仅 F0)；缺 O/F1 -> 正式 18C 诚实阻断（未替代/未重启）\n"
        "• 0 意外接触、0 限幅、理想仿真底盘反馈、eligible_for_physical_submission=False"
    )
    ax_d.text(
        0.02, 0.97, note, transform=ax_d.transAxes, fontsize=7.3, va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.32', fc='#FEF9E7', ec='#D4AC0D', alpha=0.96),
    )

    fig.subplots_adjust(left=0.055, right=0.975, top=0.905, bottom=0.075, wspace=0.20, hspace=0.30)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    return {
        'r2_stage_stats': st2,
        'r3_stage_stats': st3,
        'r2_via1_steps_117_to_1185_peak_xy_mm': round(r2_vals[2], 3),
        'r2_via1_step_1185_xy_mm': round(r2_vals[3], 3),
        'r3_via1_steps_117_to_1185_peak_xy_mm': round(r3_vals[2], 3),
        'r3_via1_step_1185_xy_mm': round(r3_vals[3], 3),
        'r3_abort_reason': r3_rep.get('abort_reason'),
        'out_png': str(out_png),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Plot stage-aligned exp18 Round 3 vs Round 2 base drift.')
    ap.add_argument('--r2-dir', type=Path, default=DEFAULT_R2_DIR)
    ap.add_argument('--r3-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    r3_dir = args.r3_dir.resolve()
    out_png = args.out.resolve() if args.out is not None else (r3_dir / 'viz/exp18_r3_vs_r2_stage_aligned_base_drift.png')
    res = plot_r3_vs_r2(args.r2_dir.resolve(), r3_dir, out_png)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
