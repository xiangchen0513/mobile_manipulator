"""M2A.5 Stage 2（受限货架真实 PhysX 物理验证脚本 — 14 组代表性用例）。

根据纯 CPU 离线货架全扫描（scan_shelf_offline.py）锁定的核心参数区间（默认 35 cm 货架净空，
也可通过 --shelf-clearance 30 切换至 30 cm 极限低层货架），在真实 Isaac Sim PhysX 物理引擎中
使用完整的“微抬 4 cm -> 沿无障走廊水平抽出货架 -> 货架外抬升 >=10 cm -> 稳定悬停 2.0 s”执行链
验证 5 类关键工况：
  1. shallow_easy      : 浅层易抓（固定底盘 x=0.50 即可通过）
  2. close_retreat     : 近/中距半水平/侧抓（固定 x=0.50 无法抽出，底盘后退恢复通过）
  3. deep_mobile       : 深层货架目标（固定站位不可达/撞顶板，调整底盘前进/匹配距离后通过）
  4. occluded_sidestep : 货架口前置 16 cm 挡板（正前直进撞障，底盘侧移 + 斜向走廊抽出成功绕障）
  5. negative_control  : 真实不可行负例（0° 顶抓被顶板封死、36 cm 超深超出货架物理边界）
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
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.multi_object_scene import EXP03A_DEFAULT_OBJECTS
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspExecutionReport,
    GraspPlanner6D,
    GraspPose6D,
    UsdCollisionValidator,
    execute_grasp_6dof,
)
from launch.experiments.exp03a5_shelf_reachability.scan_shelf_offline import (
    OBJ_SPECS,
    SHELF_FRONT_X,
    TABLE_H,
    build_shelf_grasp_pose,
)


@dataclass(frozen=True)
class ShelfTrialSpec:
    name: str
    group: str                          # shallow_easy | close_retreat | deep_mobile | occluded_sidestep | negative_control
    object_name: str
    target_xy: tuple[float, float]
    pitch_deg: float
    azimuth_deg: float
    base_mode: str                      # 'fixed_0.50' | 'fixed_0.20' | 'rm4d_mobile'
    barrier_xy: tuple[float, float] | None = None
    expected_pass: bool = True


def build_shelf_trials(clearance_cm: int = 35) -> list[ShelfTrialSpec]:
    if clearance_cm == 30:
        return [
            ShelfTrialSpec('S1_shallow_box_45_fix050',     'shallow_easy',      'box',    (0.96, 0.00), 45.0,  0.0, 'fixed_0.50',  expected_pass=True),
            ShelfTrialSpec('S2_shallow_can_45_fix050',     'shallow_easy',      'can',    (0.96, 0.00), 45.0,  0.0, 'fixed_0.50',  expected_pass=True),
            ShelfTrialSpec('S3a_bottle_75_fix050',         'close_retreat',     'bottle', (0.96, 0.00), 75.0,  0.0, 'fixed_0.50',  expected_pass=False),
            ShelfTrialSpec('S3b_bottle_75_retreat',        'close_retreat',     'bottle', (0.96, 0.00), 75.0,  0.0, 'rm4d_mobile', expected_pass=True),
            ShelfTrialSpec('S4a_deep18_bottle_75_fix050',  'deep_mobile',       'bottle', (1.08, 0.00), 75.0,  0.0, 'fixed_0.50',  expected_pass=False),
            ShelfTrialSpec('S4b_deep18_bottle_75_mobile',  'deep_mobile',       'bottle', (1.08, 0.00), 75.0,  0.0, 'rm4d_mobile', expected_pass=True),
            ShelfTrialSpec('S5a_deep18_box_60_fix050',     'deep_mobile',       'box',    (1.08, 0.00), 60.0,  0.0, 'fixed_0.50',  expected_pass=False),
            ShelfTrialSpec('S5b_deep18_box_60_mobile',     'deep_mobile',       'box',    (1.08, 0.00), 60.0,  0.0, 'rm4d_mobile', expected_pass=True),
            ShelfTrialSpec('S6a_occ_bottle_blocked_front', 'occluded_sidestep', 'bottle', (1.06, 0.00), 75.0,  0.0, 'rm4d_mobile', barrier_xy=(0.95, 0.095), expected_pass=False),
            ShelfTrialSpec('S6b_occ_bottle_sidestep',      'occluded_sidestep', 'bottle', (1.06, 0.00), 75.0, 25.0, 'rm4d_mobile', barrier_xy=(0.95, 0.095), expected_pass=True),
            ShelfTrialSpec('N1_topdown_0deg_ceiling',      'negative_control',  'can',    (1.02, 0.00),  0.0,  0.0, 'rm4d_mobile', expected_pass=False),
            ShelfTrialSpec('N2_deep24_bottle_infeasible',  'negative_control',  'bottle', (1.14, 0.00), 75.0,  0.0, 'rm4d_mobile', expected_pass=False),
        ]

    # 默认 35 cm 核心主研究货架（14 组全覆盖 5 类工况）
    return [
        # 1. 浅层易抓（固定底盘 x=0.50 即可通过微抬抽出）
        ShelfTrialSpec('S1_shallow_box_45_fix050',     'shallow_easy',      'box',    (1.02, 0.00), 45.0,  0.0, 'fixed_0.50',  expected_pass=True),
        ShelfTrialSpec('S2_shallow_bottle_45_fix050',  'shallow_easy',      'bottle', (1.02, 0.00), 45.0,  0.0, 'fixed_0.50',  expected_pass=True),

        # 2. 近/中距半水平或侧抓（固定 x=0.50 抽出卡肘失败 -> 底盘后退恢复满贯）
        ShelfTrialSpec('S3a_bottle_75_fix050',         'close_retreat',     'bottle', (0.96, 0.00), 75.0,  0.0, 'fixed_0.50',  expected_pass=False),
        ShelfTrialSpec('S3b_bottle_75_retreat',        'close_retreat',     'bottle', (0.96, 0.00), 75.0,  0.0, 'rm4d_mobile', expected_pass=True),
        ShelfTrialSpec('S4a_can_90_fix050',            'close_retreat',     'can',    (1.02, 0.00), 90.0,  0.0, 'fixed_0.50',  expected_pass=False),
        ShelfTrialSpec('S4b_can_90_retreat',           'close_retreat',     'can',    (1.02, 0.00), 90.0,  0.0, 'rm4d_mobile', expected_pass=True),

        # 3. 深层货架目标（24cm 纸盒固定 0.50 撞顶板/无法抽出 -> 调位通过；30cm 水瓶站远 0.20 够不到 -> 前进至 0.38 通过）
        ShelfTrialSpec('S5a_deep24_box_60_fix050',     'deep_mobile',       'box',    (1.14, 0.00), 60.0,  0.0, 'fixed_0.50',  expected_pass=False),
        ShelfTrialSpec('S5b_deep24_box_60_mobile',     'deep_mobile',       'box',    (1.14, 0.00), 60.0,  0.0, 'rm4d_mobile', expected_pass=True),
        ShelfTrialSpec('S6a_deep30_bottle_75_fix020',  'deep_mobile',       'bottle', (1.20, 0.00), 75.0,  0.0, 'fixed_0.20',  expected_pass=False),
        ShelfTrialSpec('S6b_deep30_bottle_75_advance', 'deep_mobile',       'bottle', (1.20, 0.00), 75.0,  0.0, 'rm4d_mobile', expected_pass=True),

        # 4. 货架口前置挡板遮挡（同一场景：即使移动底盘正前 0° 也会撞障拦截 -> 底盘侧移 + 斜向走廊抽出绕障成功）
        ShelfTrialSpec('S7a_occ_bottle_blocked_front', 'occluded_sidestep', 'bottle', (1.06, 0.00), 75.0,  0.0, 'rm4d_mobile', barrier_xy=(0.95, 0.095), expected_pass=False),
        ShelfTrialSpec('S7b_occ_bottle_sidestep',      'occluded_sidestep', 'bottle', (1.06, 0.00), 75.0, 25.0, 'rm4d_mobile', barrier_xy=(0.95, 0.095), expected_pass=True),

        # 5. 真实物理不可行负例（0° 顶抓被 35cm 顶板封死；36cm 超深超出货架物理可达边界）
        ShelfTrialSpec('N1_topdown_0deg_ceiling',      'negative_control',  'can',    (1.02, 0.00),  0.0,  0.0, 'rm4d_mobile', expected_pass=False),
        ShelfTrialSpec('N2_deep36_bottle_infeasible',  'negative_control',  'bottle', (1.26, 0.00), 75.0,  0.0, 'rm4d_mobile', expected_pass=False),
    ]


def select_shelf_base_pose(
    spec: ShelfTrialSpec,
    grasp: GraspPose6D,
    rm4d: ComfortRM4D,
    table_env: TableEnvelope50,
    planner: GraspPlanner6D,
    q_home: np.ndarray,
    validator: UsdCollisionValidator,
    scene_poses: dict[str, np.ndarray],
) -> tuple[float, float, float]:
    """两级货架选位：RM4D 快速排序 -> Top-20 经精确受限 IK + 真实 USD 碰撞 + 被抓物扫掠精筛。"""
    if spec.base_mode == 'fixed_0.50':
        return (0.50, 0.0, 0.0)
    if spec.base_mode == 'fixed_0.20':
        return (0.20, 0.0, 0.0)

    obj_spec = OBJ_SPECS[spec.object_name]
    prim_name = obj_spec.prim_path.rsplit('/', 1)[-1]
    xs = np.arange(0.20, 0.625 + 1e-9, 0.03)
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
    best_valid = None
    for idx in order:
        if sc.ravel()[idx] <= 0.15:
            break
        bx, by = float(XX.ravel()[idx]), float(YY.ravel()[idx])
        if any((bx - px) ** 2 + (by - py) ** 2 < 0.055 ** 2 for px, py in picked):
            continue
        picked.append((bx, by))
        plan = planner.plan(
            q_home, grasp, (bx, by, 0.0),
            validator=validator,
            scene_body_poses=scene_poses,
            target_prim_prefix=obj_spec.prim_path,
            target_object_spec=obj_spec,
            target_world_pose=scene_poses[prim_name],
            early_exit=True,
        )
        if plan.valid:
            clr_mm = min(
                plan.pregrasp_validation.min_external_clearance_m if plan.pregrasp_validation else 1.0,
                plan.approach_validation.min_external_clearance_m if plan.approach_validation else 1.0,
            ) * 1000.0
            score = plan.min_joint_margin_deg + 0.6 * min(clr_mm, 35.0)
            if best_valid is None or score > best_valid[0]:
                best_valid = (score, (bx, by, 0.0))
            if plan.min_joint_margin_deg >= 30.0 and clr_mm >= 8.0:
                return (bx, by, 0.0)
        elif plan.q_grasp is not None and first_ik_only is None:
            first_ik_only = (bx, by)
        if len(picked) >= 24:
            break
    if best_valid is not None:
        return best_valid[1]
    if first_ik_only is not None:
        return (first_ik_only[0], first_ik_only[1], 0.0)
    if picked:
        return (picked[0][0], picked[0][1], 0.0)
    return (0.50, 0.0, 0.0)


def save_summary_figure(reports: list[GraspExecutionReport], specs: list[ShelfTrialSpec], clearance_cm: int, out_path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), constrained_layout=True)

    # Panel A: 按 5 类工况分组统计 实际 PASS vs 预期 PASS
    groups = ['shallow_easy', 'close_retreat', 'deep_mobile', 'occluded_sidestep', 'negative_control']
    g_labels = ['Shallow\nEasy', 'Close\nRetreat', 'Deep\nMobile', 'Occluded\nSidestep', 'Negative\nControls']
    exp_pass_pct, act_pass_pct, match_pct = [], [], []
    for g in groups:
        sub = [(r, s) for r, s in zip(reports, specs) if s.group == g]
        n = max(1, len(sub))
        exp_pass_pct.append(100.0 * sum(int(s.expected_pass) for _, s in sub) / n)
        act_pass_pct.append(100.0 * sum(int(r.success) for r, _ in sub) / n)
        match_pct.append(100.0 * sum(int(r.success == s.expected_pass) for r, s in sub) / n)

    x = np.arange(len(groups))
    w = 0.28
    ax1.bar(x - w / 2, exp_pass_pct, w, label='Expected Feasible (%)', color='#94a3b8')
    ax1.bar(x + w / 2, act_pass_pct, w, label='PhysX Actual PASS (%)', color='#10b981')
    for i, (ep, ap, mp) in enumerate(zip(exp_pass_pct, act_pass_pct, match_pct)):
        ax1.text(i + w / 2, ap + 2.2, f'{ap:.0f}%\n(match {mp:.0f}%)', ha='center', fontsize=8, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_labels, fontsize=9)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel('Rate (%)', fontsize=10)
    ax1.set_title(f'A. {clearance_cm}cm Shelf PhysX Verification by Category', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8.5)
    ax1.grid(axis='y', alpha=0.25)

    # Panel B: 逐条试验最高通过层（0..7）水平柱状图
    layers = (
        'L1_geometry_applicable', 'L2_ik_feasible', 'L3_pregrasp_path_clear',
        'L4_approach_path_clear', 'L5_contact_established', 'L6_lift_achieved',
        'L7_hold_stable_2s',
    )
    y = np.arange(len(reports))
    scores = [sum(int(getattr(r, k)) for k in layers) for r in reports]
    colors = [
        '#16a34a' if (r.success and s.expected_pass) else
        '#2563eb' if ((not r.success) and (not s.expected_pass)) else
        '#dc2626'
        for r, s in zip(reports, specs)
    ]
    ax2.barh(y, scores, color=colors, height=0.68)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r.trial_name for r in reports], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 8.6)
    ax2.set_xlabel('Funnel Layers Passed (0..7)', fontsize=9.5)
    ax2.set_title('B. Per-Trial 7-Layer Funnel (Green=Physical PASS, Blue=Planning Reject, Red=Mismatch)', fontsize=9.6, fontweight='bold')
    for i, (r, sc) in enumerate(zip(reports, scores)):
        if r.success:
            clr_mm = (r.hold_end_clearance_m * 1000.0) if r.hold_end_clearance_m is not None else float('nan')
            lbl = f'PASS (clr={clr_mm:+.0f}mm, dz={r.hold_min_dz_m*100:.1f}cm)'
        else:
            lbl = f'{r.failure_stage[:2]}: {r.reason[:28]}'
        ax2.text(sc + 0.12, i, lbl, va='center', fontsize=7.5)
    ax2.grid(axis='x', alpha=0.25)

    fig.suptitle(f'M2A.5 Stage 2: {clearance_cm}cm Shelf Preset Verification (Physical Execution vs Planning Reject)', fontsize=12.0, fontweight='bold')
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='M2A.5 Stage 2: Representative PhysX verification inside constrained shelf.')
    parser.add_argument('--shelf-clearance', type=int, choices=(30, 35), default=35)
    parser.add_argument('--trials', nargs='+', default=None,
                        help='Optional trial name substrings for fast targeted verification (e.g., S1_shallow S2_shallow)')
    parser.add_argument('--only-feasible', action='store_true',
                        help='Run only expected_pass=True trials (targeted physical re-verification)')
    parser.add_argument('--rm4d', type=Path,
                        default=ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--render-every', type=int, default=3)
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
    out_dir = args.out or (ROOT / 'generated/experiments/exp03a5_shelf_reachability' / f'{ts}_physx_shelf{args.shelf_clearance}')
    out_dir.mkdir(parents=True, exist_ok=True)

    rm4d = ComfortRM4D.load(args.rm4d)
    table_env = TableEnvelope50()
    planner = GraspPlanner6D(table_height_m=TABLE_H)

    scene_name = f'exp03a5_shelf{args.shelf_clearance}'
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=scene_name,
            enable_camera=False,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=30,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    try:
        render_flag = not args.headless
        render_every = max(1, int(args.render_every))
        runtime.reset(base_pose=(0.50, 0.0, 0.0))
        if render_flag:
            for _ in range(15):
                app.update()
        for _ in range(30):
            runtime.step(render=render_flag)
        validator = UsdCollisionValidator(runtime)

        trials = build_shelf_trials(args.shelf_clearance)
        if args.only_feasible:
            trials = [t for t in trials if t.expected_pass]
        if args.trials:
            trials = [t for t in trials if any(tok in t.name for tok in args.trials)]
        if not trials:
            raise ValueError('No matching trials selected.')
        reports: list[GraspExecutionReport] = []
        q_home = np.asarray(runtime.actual_arm_q(), dtype=float)
        print(
            f'[M2A.5 PHYSX] Running {len(trials)} full-physics shelf trials '
            f'(scene={scene_name}, device={args.device}, headless={args.headless})...',
            flush=True,
        )

        for idx, spec in enumerate(trials, 1):
            tz_init = runtime.scene.resting_z(spec.object_name)
            t_pose_init = (spec.target_xy[0], spec.target_xy[1], tz_init)
            nominal_grasp = build_shelf_grasp_pose(spec.object_name, spec.target_xy, spec.pitch_deg, spec.azimuth_deg)

            obj_poses = {spec.object_name: t_pose_init}
            if spec.barrier_xy is not None:
                obj_poses['barrier'] = (spec.barrier_xy[0], spec.barrier_xy[1], runtime.scene.resting_z('barrier'))

            trial_scene_poses = {}
            for obj_name, obj_spec in runtime.scene.specs.items():
                pos3 = obj_poses.get(obj_name, obj_spec.park_pos)
                prim_name = obj_spec.prim_path.rsplit('/', 1)[-1]
                trial_scene_poses[prim_name] = pose_matrix(pos3, [1.0, 0.0, 0.0, 0.0])

            base_pose = select_shelf_base_pose(
                spec, nominal_grasp, rm4d, table_env, planner, q_home, validator, trial_scene_poses,
            )

            runtime.reset(base_pose=base_pose, active_target=spec.object_name, object_poses=obj_poses)
            for s_i in range(35):
                if runtime.step(render=bool(render_flag and (s_i % render_every == 0 or s_i == 34))) is None:
                    raise RuntimeError('Simulation stopped during settle')

            settled_pos, _ = runtime.scene.object_pose(spec.object_name)
            grasp_pose = build_shelf_grasp_pose(
                spec.object_name, (float(settled_pos[0]), float(settled_pos[1])), spec.pitch_deg, spec.azimuth_deg,
            )

            rep = execute_grasp_6dof(
                runtime, planner, validator, grasp_pose,
                trial_name=spec.name,
                object_name=spec.object_name,
                angle_label=f'{int(spec.pitch_deg)}deg_az{int(spec.azimuth_deg)}',
                base_pose=base_pose,
                render=render_flag,
                render_every=render_every,
            )
            reports.append(rep)
            status = 'PASS' if rep.success else f'FAIL@{rep.failure_stage}'
            match_tag = 'OK' if (rep.success == spec.expected_pass) else 'DIFF'
            ext_clr_str = f'{rep.extracted_end_clearance_m*1000:+.1f}mm' if rep.extracted_end_clearance_m is not None else 'None'
            hold_clr_str = f'{rep.hold_end_clearance_m*1000:+.1f}mm' if rep.hold_end_clearance_m is not None else 'None'
            print(
                f'  [{idx:2d}/{len(trials)}] {spec.name:30s} | base=({base_pose[0]:.2f},{base_pose[1]:+.2f}) '
                f'| {status:24s} [{match_tag}] | ext_clr={ext_clr_str:>7s} hold_clr={hold_clr_str:>7s} '
                f'dz={rep.hold_min_dz_m*100:4.1f}cm | err={rep.actual_tcp_tracking_err_mm}mm | {rep.reason}',
                flush=True,
            )

        expected_pos = [r for r, s in zip(reports, trials) if s.expected_pass]
        expected_neg = [r for r, s in zip(reports, trials) if not s.expected_pass]
        preset_matches = sum(int(r.success == s.expected_pass) for r, s in zip(reports, trials))
        summary = dict(
            timestamp=ts,
            scene=scene_name,
            shelf_clearance_cm=args.shelf_clearance,
            out_dir=str(out_dir),
            overall=dict(
                n=len(reports),
                executed_count=sum(int(r.executed) for r in reports),
                physical_success_count=sum(int(r.physical_grasp_success is True) for r in reports),
                planning_rejected_count=sum(int(not r.executed) for r in reports),
                planning_collision_rejected_count=sum(int(r.planning_collision_rejected) for r in reports),
                physical_collision_count=sum(int(r.physical_collision is True) for r in reports),
                preset_case_match=f'{preset_matches}/{len(reports)}',
                preset_case_match_rate=round(preset_matches / max(1, len(trials)), 4),
                expected_feasible_physical_pass=f'{sum(int(r.physical_grasp_success is True) for r in expected_pos)}/{len(expected_pos)}',
                expected_infeasible_planning_rejected=f'{sum(int(not r.executed) for r in expected_neg)}/{len(expected_neg)}',
            ),
            trials=[{**r.to_dict(), 'group': s.group, 'expected_pass': s.expected_pass} for r, s in zip(reports, trials)],
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        save_summary_figure(reports, trials, args.shelf_clearance, out_dir / 'fig1_exp03a5_shelf_physx.png')
        print(f'\n[M2A.5 PHYSX SUMMARY] {summary["overall"]}', flush=True)
        print(f'[M2A.5 PHYSX DONE] Outputs saved to: {out_dir}', flush=True)
    finally:
        runtime.close()
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
