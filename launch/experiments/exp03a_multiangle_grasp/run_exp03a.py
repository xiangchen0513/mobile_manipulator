"""M2A 独立实验脚本（exp03a_multiangle_physics_grasp）：
使用已知物体几何隔离感知误差，在 50 cm 桌面完整 PhysX 物理引擎中验证：
  - Part A (core): 纸盒(box) / 罐头(can) / 非透明水瓶(bottle) × 0°顶抓 / 45°斜抓 / 90°侧抓（固定底盘 x=0.50m）
  - Part B (mobile_compare): 深桌位 (x=1.16m / 1.20m) 与近侧抓 (x=0.96m) 下，固定底盘 x=0.50m vs RM4D 选位移动底盘对照
  - Part C (simple_occlusion): 16 cm 遮挡挡板旁，真实 USD 碰撞拦截正前撞障路径 vs 绕开方向侧抓成功

严格按统一物理成功判据（正确目标抬离桌面 >= 10 cm 并稳定保持 2.0 s）与 7 层失败漏斗记录全部结果。
默认开窗口方便观察，加 --headless 用于自动化快速跑批。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D, TableEnvelope50
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspExecutionReport,
    GraspPlanner6D,
    GraspPose6D,
    UsdCollisionValidator,
    execute_grasp_6dof,
)

OBJ_SPECS = {s.name: s for s in EXP03A_DEFAULT_OBJECTS}
TABLE_H = 0.50


@dataclass(frozen=True)
class TrialSpec:
    name: str
    group: str                  # 'core_3x3' | 'mobile_compare' | 'simple_occlusion'
    object_name: str
    angle_label: str            # '0deg_top' | '45deg_oblique' | '90deg_side' | '90deg_side_diag'
    target_xy: tuple[float, float]
    base_mode: str              # 'fixed_0.50' | 'rm4d_mobile'
    barrier_xy: tuple[float, float] | None = None
    approach_azimuth_deg: float = 0.0  # 0°=+X 前向接近；±30° 侧偏接近


def build_grasp_pose(spec: TrialSpec, target_pos_w: np.ndarray) -> GraspPose6D:
    """根据物体已知几何尺寸与目标角度生成标准 6-DoF 抓取位姿。"""
    obj = OBJ_SPECS[spec.object_name]
    tx, ty = float(target_pos_w[0]), float(target_pos_w[1])
    top_z = TABLE_H + obj.size[2]
    az = math.radians(spec.approach_azimuth_deg)
    ca, sa = math.cos(az), math.sin(az)

    # 纸盒窄边沿 Y (5.6 cm)；圆柱任意水平直径均为 size[0] (6.2 / 5.8 cm)
    pinch_width = obj.size[1] if obj.shape == 'cuboid' else obj.size[0]

    if spec.angle_label == '0deg_top':
        # 顶抓：抓取中心取物体顶部往下 3.5~4.0 cm，保证指尖离桌 >= 3 cm 且有足够贴合面
        gz = max(TABLE_H + 0.045, top_z - 0.036)
        app = (0.0, 0.0, -1.0)
        closing = (-sa, ca, 0.0)
    elif spec.angle_label == '45deg_oblique':
        # 45° 斜抓：抓取中心略高于物体质心，兼顾桌板净空与稳定夹持
        gz = max(TABLE_H + 0.055, min(top_z - 0.032, TABLE_H + 0.62 * obj.size[2]))
        s45 = math.sqrt(0.5)
        app = (s45 * ca, s45 * sa, -s45)
        closing = (-sa, ca, 0.0)
    elif spec.angle_label in ('90deg_side', '90deg_side_diag'):
        # 90° 水平侧抓：抓取中心贴近质心并留足掌部/相机桌板净空
        gz = max(TABLE_H + 0.056, TABLE_H + 0.56 * obj.size[2])
        app = (ca, sa, 0.0)
        closing = (-sa, ca, 0.0)
    else:
        raise ValueError(f'Unknown angle_label {spec.angle_label!r}')

    return GraspPose6D(
        grasp_center_w=(tx, ty, gz),
        approach_dir_w=app,
        closing_axis_w=closing,
        grasp_width_m=float(pinch_width),
        label=f'{spec.object_name}_{spec.angle_label}',
        pregrasp_backoff_m=0.08,
        lift_height_m=0.13,
    )


def build_trial_suite(suite: str) -> list[TrialSpec]:
    core = [
        # Part A: 3 种物体 × 3 种角度（采用 M1.5 两级 RM4D+IK 选位，全面检验通用 6-DoF 物理抓取后端）
        # 注：水瓶 0° 顶抓+13cm 抬升物理上超出 xArm6 垂向舒适极限，预期诚实失败于 L2_ik_feasible
        TrialSpec('A_box_0deg',     'core_3x3', 'box',    '0deg_top',      (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_box_45deg',    'core_3x3', 'box',    '45deg_oblique', (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_box_90deg',    'core_3x3', 'box',    '90deg_side',    (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_can_0deg',     'core_3x3', 'can',    '0deg_top',      (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_can_45deg',    'core_3x3', 'can',    '45deg_oblique', (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_can_90deg',    'core_3x3', 'can',    '90deg_side',    (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_bottle_0deg',  'core_3x3', 'bottle', '0deg_top',      (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_bottle_45deg', 'core_3x3', 'bottle', '45deg_oblique', (1.02,  0.00), 'rm4d_mobile'),
        TrialSpec('A_bottle_90deg', 'core_3x3', 'bottle', '90deg_side',    (1.02,  0.00), 'rm4d_mobile'),
    ]
    if suite == 'core':
        return core

    mobile_compare = [
        # Part B: 固定底盘 x=0.50m vs 两级 RM4D+IK 移动选位对照（含深位顶抓、近位侧抓与大偏航侧绕）
        TrialSpec('B_box_0deg_fixed050',      'mobile_compare', 'box',    '0deg_top',        (1.06, 0.00), 'fixed_0.50'),
        TrialSpec('B_box_0deg_mobile',        'mobile_compare', 'box',    '0deg_top',        (1.06, 0.00), 'rm4d_mobile'),
        TrialSpec('B_can_0deg_fixed050',      'mobile_compare', 'can',    '0deg_top',        (1.06, 0.00), 'fixed_0.50'),
        TrialSpec('B_can_0deg_mobile',        'mobile_compare', 'can',    '0deg_top',        (1.06, 0.00), 'rm4d_mobile'),
        TrialSpec('B_bottle_90deg_fixed050',  'mobile_compare', 'bottle', '90deg_side',      (0.96, 0.00), 'fixed_0.50'),
        TrialSpec('B_bottle_90deg_mobile',    'mobile_compare', 'bottle', '90deg_side',      (0.96, 0.00), 'rm4d_mobile'),
    ]
    simple_occlusion = [
        # Part C（严格配对同一挡板布局）：16cm 挡板在 (0.94, +0.075) 遮挡水瓶右前侧 ->
        # 正前 0° 侧抓因开口宽 12cm 撞障被真实 USD 碰撞拦截；底盘移至 -Y 侧 (0.32, -0.42) +35° 侧抓干净绕过
        TrialSpec('C_occ_bottle_blocked_front', 'simple_occlusion', 'bottle', '90deg_side',      (1.06, 0.00), 'rm4d_mobile', barrier_xy=(0.94, 0.075), approach_azimuth_deg=0.0),
        TrialSpec('C_occ_bottle_bypass_side',   'simple_occlusion', 'bottle', '90deg_side_diag', (1.06, 0.00), 'rm4d_mobile', barrier_xy=(0.94, 0.075), approach_azimuth_deg=35.0),
    ]
    return core + mobile_compare + simple_occlusion


def select_base_pose(
    spec: TrialSpec,
    grasp: GraspPose6D,
    rm4d: ComfortRM4D,
    table_env: TableEnvelope50,
    planner: GraspPlanner6D,
    q_init: np.ndarray,
    *,
    validator: UsdCollisionValidator | None = None,
    scene_body_poses: dict[str, np.ndarray] | None = None,
    target_prim_prefix: str = '',
) -> tuple[float, float, float]:
    """M1.5 确立的两级选位策略：RM4D (4cm/5°) 快速排序 -> Top-20 去重候选经精确 6-DoF IK + 真实 USD 碰撞精筛。"""
    if spec.base_mode == 'fixed_0.50':
        return (0.50, 0.0, 0.0)
    # 注：q_home 折叠态下腕部相机+夹爪外壳 (xarm_link6/collisions) 位于 z≈0.44m 且相对 base 前伸 0.256m，
    # 为防止 50cm 桌沿 (x=0.90m) 撞击腕部，合法站位前界取 0.635m (0.62+0.256=0.876m，净空 >16mm)。
    xs = np.arange(0.20, 0.635 + 1e-9, 0.03)
    ys = np.arange(-0.45, 0.45 + 1e-9, 0.03)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    sc = rm4d.query_base_scores(
        np.asarray(grasp.grasp_center_w),
        np.asarray(grasp.approach_dir_w),
        XX, YY,
        base_yaw=0.0,
        mode='comfort',
        table_env=table_env,
    )
    order = np.argsort(-sc.ravel())
    picked: list[tuple[float, float]] = []
    first_ik_only: tuple[float, float] | None = None
    for idx in order:
        if sc.ravel()[idx] <= 0.20:
            break
        bx, by = float(XX.ravel()[idx]), float(YY.ravel()[idx])
        if any((bx - px) ** 2 + (by - py) ** 2 < 0.04 ** 2 for px, py in picked):
            continue
        picked.append((bx, by))
        plan = planner.plan(
            q_init, grasp, (bx, by, 0.0),
            validator=validator,
            scene_body_poses=scene_body_poses,
            target_prim_prefix=target_prim_prefix,
        )
        if plan.valid:
            return (bx, by, 0.0)
        if plan.q_grasp is not None and first_ik_only is None:
            first_ik_only = (bx, by)
        if len(picked) >= 20:
            break
    # 若全无碰撞通过解（如正前被挡板完全堵死），返回首个 IK 可行站位供漏斗诚实记录 L3/L4 碰撞拦截
    if first_ik_only is not None:
        return (first_ik_only[0], first_ik_only[1], 0.0)
    if picked:
        return (picked[0][0], picked[0][1], 0.0)
    return (0.50, 0.0, 0.0)


def save_funnel_figure(reports: list[GraspExecutionReport], out_path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True)

    # Panel A: 7 层漏斗通过数（按组统计 core_3x3 与全部试验）
    layers = [
        ('L1_geometry_applicable', 'L1\nGeom'),
        ('L2_ik_feasible',         'L2\nIK'),
        ('L3_pregrasp_path_clear', 'L3\nPrePath'),
        ('L4_approach_path_clear', 'L4\nAppPath'),
        ('L5_contact_established', 'L5\nContact'),
        ('L6_lift_achieved',       'L6\nLift>=10cm'),
        ('L7_hold_stable_2s',      'L7\nHold 2s'),
    ]
    core_reps = [r for r in reports if r.trial_name.startswith('A_')]
    x = np.arange(len(layers))
    w = 0.36
    c_vals = [sum(int(getattr(r, k)) for r in core_reps) / max(1, len(core_reps)) * 100.0 for k, _ in layers]
    all_vals = [sum(int(getattr(r, k)) for r in reports) / max(1, len(reports)) * 100.0 for k, _ in layers]
    ax1.bar(x - w / 2, c_vals, w, label=f'Core 3x3 RM4D+IK (N={len(core_reps)})', color='#2563eb')
    ax1.bar(x + w / 2, all_vals, w, label=f'All Trials (N={len(reports)})', color='#10b981')
    for i, (cv, av) in enumerate(zip(c_vals, all_vals)):
        ax1.text(i - w / 2, cv + 1.8, f'{cv:.0f}%', ha='center', fontsize=8)
        ax1.text(i + w / 2, av + 1.8, f'{av:.0f}%', ha='center', fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in layers], fontsize=8.5)
    ax1.set_ylabel('Pass Rate (%)', fontsize=10)
    ax1.set_ylim(0, 114)
    ax1.set_title('A. 7-Layer Grasp Execution Failure Funnel', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8.5)
    ax1.grid(axis='y', alpha=0.25)

    # Panel B: Core 3x3 物体 × 角度结果矩阵热图（数值为通过的最高层级 0..7）
    objs = ['box', 'can', 'bottle']
    angs = ['0deg_top', '45deg_oblique', '90deg_side']
    mat = np.zeros((3, 3), dtype=float)
    txt = [['' for _ in range(3)] for _ in range(3)]
    for i, o in enumerate(objs):
        for j, a in enumerate(angs):
            hit = [r for r in core_reps if r.object_name == o and r.angle_label == a]
            if not hit:
                continue
            r = hit[0]
            passed = sum(int(getattr(r, k)) for k, _ in layers)
            mat[i, j] = passed
            if r.success:
                txt[i][j] = f'PASS (7/7)\ndz={r.hold_min_dz_m*100:.1f}cm\nerr={r.actual_tcp_tracking_err_mm:.1f}mm'
            else:
                txt[i][j] = f'FAIL@{r.failure_stage[:2]}\n({passed}/7)\n{r.reason[:18]}'
    im = ax2.imshow(mat, cmap='RdYlGn', vmin=0, vmax=7, aspect='auto')
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, txt[i][j], ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0f172a')
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(['0° Top-Down', '45° Oblique', '90° Side'], fontsize=9.5)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(['Box (7.6x5.6x9cm)', 'Can (D6.2x10.5cm)', 'Bottle (D5.8x16.5cm)'], fontsize=9.5)
    ax2.set_title('B. Core 3x3 Matrix (Two-Stage RM4D+IK, Highest Layer 0-7)', fontsize=11, fontweight='bold')
    fig.colorbar(im, ax=ax2, shrink=0.8, label='Layers Passed (0..7)')

    fig.suptitle('M2A (Exp03A): Multi-Object Multi-Angle Full-Physics 6-DoF Grasp Verification', fontsize=13, fontweight='bold')
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='M2A (Exp03A): Multi-object multi-angle 6-DoF physics grasp verification.')
    parser.add_argument('--suite', choices=('core', 'full'), default='full')
    parser.add_argument('--rm4d', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--render-every', type=int, default=3,
                        help='GUI mode: render viewport every N physics steps (120Hz physics; 3 => 40FPS smooth display)')
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=False,
        enable_cameras=False,
    )
    args = parser.parse_args()

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03a_multiangle_physics_grasp' / f'{ts}_{args.suite}')
    out_dir.mkdir(parents=True, exist_ok=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    table_env = TableEnvelope50()
    planner = GraspPlanner6D(table_height_m=TABLE_H)

    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene='exp03a_table50',
            enable_camera=False,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    try:
        # 首次复位并沉降后采集真实 USD 碰撞几何（此时夹爪处于初始张开状态 1.0）
        render_flag = not args.headless
        runtime.reset(base_pose=(0.50, 0.0, 0.0))
        if render_flag:
            # 预热 GUI viewport，确保 RTX performance preset 渲染首帧后再进入试验循环
            for _ in range(15):
                app.update()
        for _ in range(30):
            runtime.step(render=render_flag)
        validator = UsdCollisionValidator(runtime)

        trials = build_trial_suite(args.suite)
        reports: list[GraspExecutionReport] = []
        render_every = max(1, int(args.render_every))

        from mobile_manipulator.scene.collision_geometry import pose_matrix

        q_home = np.asarray(runtime.actual_arm_q(), dtype=float)
        print(
            f'[M2A] Running {len(trials)} full-physics trials '
            f'(suite={args.suite}, device={args.device}, rendering_mode={args.rendering_mode}, '
            f'headless={args.headless}, render_every={render_every})...',
            flush=True,
        )
        for idx, spec in enumerate(trials, 1):
            tz_init = runtime.scene.resting_z(spec.object_name)
            t_pose_init = (spec.target_xy[0], spec.target_xy[1], tz_init)
            nominal_grasp = build_grasp_pose(spec, np.array(t_pose_init))

            obj_poses = {spec.object_name: t_pose_init}
            if spec.barrier_xy is not None:
                obj_poses['barrier'] = (spec.barrier_xy[0], spec.barrier_xy[1], runtime.scene.resting_z('barrier'))

            # 构造本轮场景刚体世界位姿供 Stage-2 选位执行真实 USD 碰撞精筛（与最终执行使用同一校验器）
            trial_scene_poses = {}
            for obj_name, obj_spec in runtime.scene.specs.items():
                pos3 = obj_poses.get(obj_name, obj_spec.park_pos)
                prim_name = obj_spec.prim_path.rsplit('/', 1)[-1]
                trial_scene_poses[prim_name] = pose_matrix(pos3, [1.0, 0.0, 0.0, 0.0])

            base_pose = select_base_pose(
                spec, nominal_grasp, rm4d, table_env, planner, q_home,
                validator=validator,
                scene_body_poses=trial_scene_poses,
                target_prim_prefix=runtime.scene.specs[spec.object_name].prim_path,
            )

            runtime.reset(base_pose=base_pose, active_target=spec.object_name, object_poses=obj_poses)
            for s_i in range(35):
                if runtime.step(render=bool(render_flag and (s_i % render_every == 0 or s_i == 34))) is None:
                    raise RuntimeError('Simulation stopped during settle')

            # 用物理沉降后的真实物体质心位置构造抓取位姿（保持真实地面接触高度）
            settled_pos, _ = runtime.scene.object_pose(spec.object_name)
            grasp_pose = build_grasp_pose(spec, settled_pos)

            rep = execute_grasp_6dof(
                runtime, planner, validator, grasp_pose,
                trial_name=spec.name,
                object_name=spec.object_name,
                angle_label=spec.angle_label,
                base_pose=base_pose,
                render=render_flag,
                render_every=render_every,
            )
            reports.append(rep)
            status = 'PASS' if rep.success else f'FAIL@{rep.failure_stage}'
            print(
                f'  [{idx:2d}/{len(trials)}] {spec.name:28s} | base=({base_pose[0]:.2f},{base_pose[1]:.2f}) '
                f'| {status:24s} | dz_min={rep.hold_min_dz_m*100:4.1f}cm '
                f'| track_err={rep.actual_tcp_tracking_err_mm}mm | {rep.reason}',
                flush=True,
            )

        # 按组汇总统计
        def _group_stats(subset: list[GraspExecutionReport]) -> dict:
            n = len(subset)
            if not n:
                return dict(n=0)
            funnel = {
                k: sum(int(getattr(r, k)) for r in subset)
                for k in (
                    'L1_geometry_applicable', 'L2_ik_feasible', 'L3_pregrasp_path_clear',
                    'L4_approach_path_clear', 'L5_contact_established', 'L6_lift_achieved',
                    'L7_hold_stable_2s',
                )
            }
            track_errs = [r.actual_tcp_tracking_err_mm for r in subset if r.actual_tcp_tracking_err_mm is not None]
            return dict(
                n=n,
                executed_count=sum(int(r.executed) for r in subset),
                planning_rejected_count=sum(int(not r.executed) for r in subset),
                success_count=sum(int(r.success) for r in subset),
                success_rate=round(sum(int(r.success) for r in subset) / n, 4),
                planning_collision_rejected_count=sum(int(r.planning_collision_rejected) for r in subset),
                physical_collision_count=sum(int(r.physical_collision is True) for r in subset),
                funnel_counts=funnel,
                mean_tcp_tracking_err_mm=round(float(np.mean(track_errs)), 2) if track_errs else None,
            )

        summary = dict(
            timestamp=ts,
            suite=args.suite,
            out_dir=str(out_dir),
            overall=_group_stats(reports),
            by_group={
                g: _group_stats([r for r, s in zip(reports, trials) if s.group == g])
                for g in ('core_3x3', 'mobile_compare', 'simple_occlusion')
            },
            trials=[r.to_dict() for r in reports],
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        save_funnel_figure(reports, out_dir / 'fig1_exp03a_funnel_and_matrix.png')
        print(f"\n[M2A SUMMARY] overall={summary['overall']}", flush=True)
        for g, gs in summary['by_group'].items():
            if gs.get('n'):
                print(f'  {g:18s}: {gs["success_count"]}/{gs["n"]} ({gs["success_rate"]*100:.1f}%) | funnel={gs["funnel_counts"]}', flush=True)
        print(f'[M2A DONE] Outputs saved to: {out_dir}', flush=True)
    finally:
        runtime.close()
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
