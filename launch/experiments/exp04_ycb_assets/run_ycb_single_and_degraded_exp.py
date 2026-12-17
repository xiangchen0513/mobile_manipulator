"""第五部分统一物理实验入口：YCB 单物体基础抓取（货架+桌面）与参数化感知退化（N0–N3）分组对照。

研究规范：
1. 严禁为任意 YCB 实例添加专属抓取位姿、尺寸先验或人工规则，真实失败作为重要研究证据如实记录；
2. 参数化感知退化严格通过 MobileGraspEpisodeRunner 的隔离退化管线注入（N0/N1/N2/N3），
   确保深度退化与掩膜退化均作用于在线感知全链路，零未退化原始深度/掩膜旁路泄漏；
3. 明确声明本实验为“参数化传感器退化实验”，不等同实车标定后的真实 D435 噪声分布；
4. 同步计算旧版 offline_gt_ok 与新版 v2 精细复合/网格几何评测（仅离线记录，严禁回流在线策略）。

典型命令（双 RTX 3070 Ti 服务器）：
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
      launch/experiments/exp04_ycb_assets/run_ycb_single_and_degraded_exp.py \
      --mode ycb_single_shelf --headless --enable_cameras --device cuda:1 --render-gpu 1 \
      --rendering_mode balanced --kit_args="--/renderer/multiGpu/enabled=false"
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.assets.ycb_registry import YCB_GRASP_TARGET_IDS
from mobile_manipulator.config.camera_cfg import REAL_INTRINSICS, get_wrist_camera_config
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.segmenter import DegradedSegmenter, OracleSegmenter, SemanticSegmenter
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    GraspPose6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)
from mobile_manipulator.tasks.mobile_baselines import MobileGraspEpisodeRunner
from mobile_manipulator.tasks.rack_dev_scenarios import build_exp04_rack_dev_v01_scenarios
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


def _yaw_quat(yaw_deg: float) -> np.ndarray:
    h = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _build_ycb_single_scenarios(scene_name: str, *, include_mug: bool = True) -> list[ShelfScenarioSpec]:
    from mobile_manipulator.assets.ycb_registry import get_ycb_spec

    ids = list(YCB_GRASP_TARGET_IDS)
    if include_mug:
        ids.append('025_mug')
    specs: list[ShelfScenarioSpec] = []
    for yid in ids:
        ys = get_ycb_spec(yid)
        specs.append(
            ShelfScenarioSpec(
                scenario_id=f'YCB_SINGLE_{scene_name}_{yid}',
                category=ys.shape_category,
                scene_name=scene_name,
                target_object=ys.short_name,
                target_class=ys.semantic_class,
                active_objects={ys.short_name: (1.05, 0.00, 0.0)},
                base_pose=(0.28, 0.00, 0.0),
                view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
                description=f'Single YCB baseline ({yid}) on {scene_name} (yaw=0°, uncluttered)',
            )
        )
    return specs


def _build_ycb_degradation_scenarios(scene_name: str = 'exp04_rack35_ycb') -> list[ShelfScenarioSpec]:
    """代表性 YCB 任务（覆盖清晰轻量可成功任务、真实日用品遮挡及圆柱罐头，用于 N0–N3 参数化退化对照）。"""
    return [
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_01_gelatin_clear',
            category='ycb_box_clear',
            scene_name=scene_name,
            target_object='ycb_009_gelatin_box',
            target_class='box',
            active_objects={'ycb_009_gelatin_box': (1.05, 0.00, 0.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='YCB 轻量明胶盒（97g）清晰浅层单物（N0 物理成功锚点）',
        ),
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_02_gelatin_occ',
            category='ycb_box_occ',
            scene_name=scene_name,
            target_object='ycb_009_gelatin_box',
            target_class='box',
            active_objects={
                'ycb_009_gelatin_box': (1.07, -0.02, 0.0),
                'ycb_005_tomato_soup_can': (0.96, +0.055, 0.0),
            },
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
            description='YCB 明胶盒（97g）+ 前偏番茄汤罐头真实日用品局部遮挡',
        ),
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_03_pudding_shallow',
            category='ycb_box_shallow',
            scene_name=scene_name,
            target_object='ycb_008_pudding_box',
            target_class='box',
            active_objects={'ycb_008_pudding_box': (1.01, 0.00, 90.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='YCB 布丁盒（187g，90°横放浅层）单物',
        ),
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_04_soup_flanked',
            category='ycb_can_clutter',
            scene_name=scene_name,
            target_object='ycb_005_tomato_soup_can',
            target_class='can',
            active_objects={
                'ycb_005_tomato_soup_can': (1.06, 0.00, 0.0),
                'ycb_009_gelatin_box': (1.03, +0.115, 0.0),
                'ycb_010_potted_meat_can': (1.02, -0.125, 0.0),
            },
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='YCB 番茄汤罐头（349g）+ 两侧真实日用品夹道（感知与规划命中退化对照）',
        ),
    ]


def _build_ycb_degradation_scenarios_v2_single_class(scene_name: str = 'exp04_rack35_ycb') -> list[ShelfScenarioSpec]:
    """修订版代表性 YCB 退化任务（严格单目标类别唯一性，消除原 YCB_DEG_04 双 can 歧义）。"""
    from mobile_manipulator.tasks.randomized_shelf_scenarios import check_scenario_target_class_uniqueness

    specs = [
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_V2_01_gelatin_clear',
            category='ycb_box_clear',
            scene_name=scene_name,
            target_object='ycb_009_gelatin_box',
            target_class='box',
            active_objects={'ycb_009_gelatin_box': (1.05, 0.00, 0.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='YCB 明胶盒（97g，box 单实例）清晰浅层单物',
        ),
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_V2_02_gelatin_occ',
            category='ycb_box_occ',
            scene_name=scene_name,
            target_object='ycb_009_gelatin_box',
            target_class='box',
            active_objects={
                'ycb_009_gelatin_box': (1.07, -0.02, 0.0),
                'ycb_005_tomato_soup_can': (0.96, +0.055, 0.0),
            },
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
            description='YCB 明胶盒（box 单实例）+ 前偏番茄汤罐头（can 邻物）局部遮挡',
        ),
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_V2_03_pudding_clear',
            category='ycb_box_clear',
            scene_name=scene_name,
            target_object='ycb_008_pudding_box',
            target_class='box',
            active_objects={'ycb_008_pudding_box': (1.05, 0.00, 0.0)},
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='YCB 布丁盒（187g，box 单实例，0°可抓朝向）清晰单物',
        ),
        ShelfScenarioSpec(
            scenario_id='YCB_DEG_V2_04_soup_flanked_unique',
            category='ycb_can_clutter',
            scene_name=scene_name,
            target_object='ycb_005_tomato_soup_can',
            target_class='can',
            active_objects={
                'ycb_005_tomato_soup_can': (1.06, 0.00, 0.0),
                'ycb_009_gelatin_box': (1.03, +0.115, 0.0),
                'ycb_006_mustard_bottle': (1.02, -0.125, 0.0),
            },
            base_pose=(0.28, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='YCB 番茄汤罐头（can 单实例）+ 明胶盒（box）与芥末瓶（bottle）两侧无歧义夹道',
        ),
    ]
    for s in specs:
        ok_u, same_n = check_scenario_target_class_uniqueness(s)
        if not ok_u:
            raise AssertionError(f'Single-class constraint violated in {s.scenario_id}: {same_n}')
    return specs


def _make_segmenter(condition_id: str, seed: int, *, semantic_ckpt: str | None = None):
    if condition_id == 'semantic_liteseg':
        if not semantic_ckpt or not Path(semantic_ckpt).exists():
            raise FileNotFoundError(f'LiteSegUNet checkpoint not found: {semantic_ckpt}')
        return SemanticSegmenter(semantic_ckpt, device='cpu')
    if condition_id.startswith(('N2_', 'N3_')):
        return DegradedSegmenter(condition_id=condition_id, seed=seed, min_target_pixels=80)
    return OracleSegmenter(min_target_pixels=80)


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description='Run Part 5 YCB single-object and parameterized degradation experiments.')
    parser.add_argument(
        '--mode',
        choices=('ycb_single_shelf', 'ycb_single_table', 'degradation_builtin', 'degradation_ycb', 'degradation_ycb_v2', 'random_dev_sample'),
        required=True,
    )
    parser.add_argument('--random-json', type=str, default=None)
    parser.add_argument('--random-indices', type=int, nargs='*', default=None)
    parser.add_argument('--conditions', nargs='*', default=None)
    parser.add_argument('--policies', nargs='*', default=None)
    parser.add_argument('--seeds', type=int, nargs='*', default=[101])
    parser.add_argument('--semantic-ckpt', type=str, default=None)
    parser.add_argument('--out-dir', type=str, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    parser.add_argument('--k-plan', type=int, default=16)
    parser.add_argument('--rm4d', type=str, default=None)
    parser.add_argument(
        '--speed-profile',
        choices=('default', 'freespace_only', 'legacy_fast_all'),
        default=None,
        help='default=全段原速; freespace_only=仅加速自由空间(接近/抽出保持0.35); legacy_fast_all=历史兼容(0.45)',
    )
    parser.add_argument('--fast-free-space', action='store_true', default=False, help='[历史兼容别名] 对应 legacy_fast_all')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.mode == 'ycb_single_shelf':
        scene_name = 'exp04_rack35_ycb'
        scenarios = _build_ycb_single_scenarios(scene_name, include_mug=True)
        conditions = tuple(args.conditions or ('N0_clean',))
        policies = tuple(args.policies or ('B5_Joint_Greedy',))
    elif args.mode == 'ycb_single_table':
        scene_name = 'exp04_table50_ycb'
        scenarios = _build_ycb_single_scenarios(scene_name, include_mug=True)
        conditions = tuple(args.conditions or ('N0_clean',))
        policies = tuple(args.policies or ('B5_Joint_Greedy',))
    elif args.mode == 'degradation_builtin':
        scene_name = 'exp04_rack35'
        scenarios, _ = build_exp04_rack_dev_v01_scenarios(
            scene_name=scene_name,
            task_codes=('01A', '01B', '02B', '03C', '04C'),
        )
        conditions = tuple(args.conditions or ('N0_clean', 'N1_moderate', 'N2_moderate', 'N3_moderate'))
        policies = tuple(args.policies or ('B5_Joint_Greedy', 'B3_FixedBase_Adaptive'))
    elif args.mode == 'degradation_ycb':
        scene_name = 'exp04_rack35_ycb'
        scenarios = _build_ycb_degradation_scenarios(scene_name)
        conditions = tuple(args.conditions or ('N0_clean', 'N1_moderate', 'N2_moderate', 'N3_moderate'))
        policies = tuple(args.policies or ('B5_Joint_Greedy', 'B3_FixedBase_Adaptive'))
    elif args.mode == 'degradation_ycb_v2':
        scene_name = 'exp04_rack35_ycb'
        scenarios = _build_ycb_degradation_scenarios_v2_single_class(scene_name)
        conditions = tuple(args.conditions or ('N0_clean', 'semantic_liteseg'))
        policies = tuple(args.policies or ('B5_Joint_Greedy',))
    else:
        from mobile_manipulator.tasks.randomized_shelf_scenarios import load_randomized_scenarios_json
        if not args.random_json:
            raise ValueError('--random-json is required for mode=random_dev_sample')
        all_sc, all_mt, _ = load_randomized_scenarios_json(Path(args.random_json))
        idx_set = set(int(i) for i in args.random_indices) if args.random_indices else None
        scenarios = [s for s, m in zip(all_sc, all_mt) if (idx_set is None or int(m.index) in idx_set)]
        scene_name = scenarios[0].scene_name
        conditions = tuple(args.conditions or ('N0_clean',))
        policies = tuple(args.policies or ('B5_Joint_Greedy',))

    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / 'generated' / 'experiments' / 'exp04_ycb_assets' / f'{args.mode}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rm4d_path = Path(args.rm4d) if args.rm4d else None
    if rm4d_path is None or not rm4d_path.exists():
        cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
        rm4d_path = cands[0]

    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480, window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import RuntimeOptions, SimulationRuntime

    rm4d = ComfortRM4D.load(str(rm4d_path))
    planner = GraspPlanner6D(table_height_m=0.50)
    cam_cfg = replace(
        get_wrist_camera_config(REAL_INTRINSICS, enable_camera_preview=False),
        extra_data_types=('instance_id_segmentation_fast',),
    )
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type='parallel',
            scene=scene_name,
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=35,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    gt_val = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(runtime.scene.cfg))
    obj_by_name = {o.name: o for o in runtime.scene.cfg.objects}
    static_boxes = runtime.scene.cfg.static_box_specs()

    rows_out: list[dict] = []
    ep_jsonl = out_dir / 'episodes.jsonl'
    cand_jsonl = out_dir / 'candidates.jsonl'

    try:
        ep_counter = 0
        for cond in conditions:
            cond_seeds = [int(args.seeds[0])] if cond in ('N0_clean', 'semantic_liteseg') else [int(s) for s in args.seeds]
            for seed in cond_seeds:
                seg = _make_segmenter(cond, seed, semantic_ckpt=args.semantic_ckpt)
                deg_cond_for_depth = 'N0_clean' if cond == 'semantic_liteseg' else cond
                runner = MobileGraspEpisodeRunner(
                    runtime,
                    rm4d=rm4d,
                    planner=planner,
                    segmenter=seg,
                    gt_validator=gt_val,
                    k_plan_budget=int(args.k_plan),
                    run_id=out_dir.name,
                    session_tag=f'{cond}_s{seed}',
                    initial_episode_counter=ep_counter,
                    allow_direct_to_transit=True,
                    record_all_decision_steps=True,
                    degradation_condition=deg_cond_for_depth,
                    degradation_seed=seed,
                    fast_free_space=bool(args.fast_free_space),
                    speed_profile=args.speed_profile,
                    render=not args.headless,
                    verbose=True,
                )
                for sc in scenarios:
                    for pol in policies:
                        # 对退化实验中 B3/B4b 仅在有遮挡/代表任务上控量，避免笛卡尔积爆炸
                        if cond == 'semantic_liteseg' and pol != 'B5_Joint_Greedy':
                            continue
                        if args.mode == 'degradation_builtin' and pol == 'B4b_Staged_2Moves' and cond not in ('N0_clean', 'N3_moderate'):
                            continue
                        if args.mode == 'degradation_builtin' and pol in ('B3_FixedBase_Adaptive', 'B4b_Staged_2Moves') and not any(
                            k in sc.scenario_id for k in ('01B', '03C', '04C')
                        ):
                            continue
                        if args.mode == 'degradation_ycb' and pol in ('B3_FixedBase_Adaptive', 'B4b_Staged_2Moves') and not any(
                            k in sc.scenario_id for k in ('02_gelatin_occ', '04_soup_flanked')
                        ):
                            continue

                        ep_cands: list[dict] = []
                        res = runner.run_episode(
                            sc,
                            pol,
                            candidate_records_out=ep_cands,
                            extra_metadata=dict(
                                exp_mode=args.mode,
                                degradation_condition=cond,
                                degradation_seed=seed,
                            ),
                        )
                        ep_counter += 1
                        row = asdict(res)
                        row['exp_mode'] = args.mode
                        row['degradation_condition'] = cond
                        row['degradation_seed'] = seed

                        # 补充计算有效点云比例、候选规划命中率与离线 v2 复合几何复核
                        init_px = max(0, int(row.get('init_target_mask_pixels') or 0))
                        init_pts = max(0, int(row.get('init_valid_target_depth_points') or 0))
                        row['init_valid_depth_ratio'] = round(init_pts / float(init_px), 4) if init_px > 0 else 0.0
                        n_cands = len(ep_cands)
                        n_plan_feas = sum(int(bool(c.get('planning_feasible'))) for c in ep_cands)
                        row['total_candidates_logged'] = n_cands
                        row['plan_hit_rate'] = round(n_plan_feas / float(n_cands), 4) if n_cands > 0 else 0.0

                        # 对实际执行候选运行 v2 精细复合/网格几何复核（未执行候选保持 None）
                        exec_c = next((c for c in ep_cands if c.get('executed') is True), None)
                        v2_dict = None
                        if exec_c is not None:
                            t_spec = obj_by_name[sc.target_object]
                            tx, ty, tyaw = sc.active_objects[sc.target_object]
                            t_pos = np.array([tx, ty, runtime.scene.cfg.shelf_floor_height + t_spec.half_height])
                            t_quat = _yaw_quat(tyaw)
                            neighs = []
                            for nm, (nx, ny, nyaw) in sc.active_objects.items():
                                if nm == sc.target_object:
                                    continue
                                ns = obj_by_name[nm]
                                neighs.append((ns, np.array([nx, ny, runtime.scene.cfg.shelf_floor_height + ns.half_height]), _yaw_quat(nyaw)))
                            gp = exec_c['grasp_pose']
                            g_obj = GraspPose6D(
                                grasp_center_w=tuple(float(v) for v in gp['grasp_center_w']),
                                approach_dir_w=tuple(float(v) for v in gp['approach_dir_w']),
                                closing_axis_w=tuple(float(v) for v in gp['closing_axis_w']),
                                grasp_width_m=float(gp.get('grasp_width_m', 0.055)),
                                pregrasp_opening_m=float(exec_c.get('pregrasp_opening_m') or 0.088),
                                tcp_offset_z_m=float(gp.get('tcp_offset_z_m', 0.142)),
                                retract_mode=str(gp.get('retract_mode') or 'shelf_extract'),
                                extract_clear_x_m=float(gp['extract_clear_x_m']) if gp.get('extract_clear_x_m') is not None else 0.80,
                            )
                            v2 = evaluate_candidate_compound_geom(
                                g_obj,
                                target_spec=t_spec,
                                target_pos_w=t_pos,
                                target_quat_wxyz=t_quat,
                                neighbor_specs_and_poses=neighs,
                                static_box_specs=static_boxes,
                                flipped_180=bool(exec_c.get('flipped_180', False)),
                                legacy_offline_gt_ok=row.get('selected_offline_gt_ok'),
                                actual_physx_success=bool(row['success']),
                            )
                            v2_dict = dict(
                                v2_ok=v2.geom_eval_v2_ok,
                                v2_local_sym_mm=v2.local_sym_width_mm,
                                v2_preopen_margin_mm=v2.preopen_margin_mm,
                                v2_ext_neigh_mm=v2.held_extract_neighbor_clearance_mm,
                                v2_reasons=v2.geom_eval_v2_reasons,
                            )
                        row['geom_eval_v2'] = v2_dict
                        rows_out.append(row)

                        with ep_jsonl.open('a', encoding='utf-8') as f:
                            f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        with cand_jsonl.open('a', encoding='utf-8') as f:
                            for c in ep_cands:
                                f.write(json.dumps(c, ensure_ascii=False) + '\n')

                        print(
                            f"[{args.mode}|{cond}|s{seed}] {sc.scenario_id} | {pol[:10]} | "
                            f"{'PASS' if row['success'] else 'FAIL'} ({row['failure_stage']}:{row['reason'][:36]}) | "
                            f"v={row['num_views']} m={row['num_base_moves']} cE={row['final_center_err_mm']}mm "
                            f"wE={row['final_width_err_mm']}mm d_rat={row['init_valid_depth_ratio']} "
                            f"hit={row['plan_hit_rate']} drift={round((row['obstacle_max_drift_m'] or 0)*1000,1)}mm "
                            f"v2={(v2_dict['v2_ok'] if v2_dict else None)}",
                            flush=True,
                        )

        # 汇总 CSV + JSON（必须在 app.close() 前落盘）
        csv_fields = [
            'exp_mode', 'degradation_condition', 'degradation_seed', 'scenario_id', 'target_object',
            'target_class', 'policy_name', 'success', 'executed_grasp', 'physical_collision',
            'failure_stage', 'reason', 'init_target_found', 'init_valid_depth_ratio',
            'final_center_err_mm', 'final_width_err_mm', 'total_candidates_logged', 'plan_hit_rate',
            'num_views', 'num_base_moves', 'composite_motion_cost', 'obstacle_max_drift_m',
            'sim_duration_s', 'total_planning_ms', 'wall_duration_s', 'selected_offline_gt_ok',
        ]
        with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=csv_fields)
            w.writeheader()
            for r in rows_out:
                w.writerow({k: r.get(k) for k in csv_fields})

        # 按条件分组统计
        by_cond: dict[str, dict] = {}
        for cond in conditions:
            sub = [r for r in rows_out if r['degradation_condition'] == cond]
            if not sub:
                continue
            c_errs = [r['final_center_err_mm'] for r in sub if r['final_center_err_mm'] is not None]
            w_errs = [r['final_width_err_mm'] for r in sub if r['final_width_err_mm'] is not None]
            by_cond[cond] = dict(
                n=len(sub),
                success_count=sum(int(r['success']) for r in sub),
                success_rate=round(sum(int(r['success']) for r in sub) / float(len(sub)), 4),
                executed_count=sum(int(r['executed_grasp']) for r in sub),
                collision_count=sum(int(r['physical_collision']) for r in sub),
                init_detect_rate=round(sum(int(r['init_target_found']) for r in sub) / float(len(sub)), 4),
                mean_valid_depth_ratio=round(float(np.mean([r['init_valid_depth_ratio'] for r in sub])), 4),
                mean_center_err_mm=round(float(np.mean(c_errs)), 2) if c_errs else None,
                mean_width_err_mm=round(float(np.mean(w_errs)), 2) if w_errs else None,
                mean_plan_hit_rate=round(float(np.mean([r['plan_hit_rate'] for r in sub])), 4),
                mean_views=round(float(np.mean([r['num_views'] for r in sub])), 2),
                max_obs_drift_mm=round(max((float(r['obstacle_max_drift_m'] or 0.0) * 1000.0) for r in sub), 2),
                mean_sim_s=round(float(np.mean([r['sim_duration_s'] for r in sub])), 2),
                mean_plan_ms=round(float(np.mean([r['total_planning_ms'] for r in sub])), 1),
                mean_wall_s=round(float(np.mean([r['wall_duration_s'] for r in sub])), 2),
            )
        (out_dir / 'summary.json').write_text(
            json.dumps(dict(mode=args.mode, scene=scene_name, by_condition=by_cond, episodes=rows_out), indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        print(f'[PART5] Saved summary -> {out_dir / "summary.json"}', flush=True)
        print(json.dumps(by_cond, indent=2, ensure_ascii=False), flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        return 1
    finally:
        runtime.close()
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
