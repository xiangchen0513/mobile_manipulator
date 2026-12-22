"""纯 CPU 零 Isaac Sim 离线观测回放 CLI（同一保存帧公平对比 A 居中 vs C 非居中，并预留 Batch 2 VGN 接口）。

示例（无需启动 Isaac Sim，纯 CPU 秒级运行）：
    python3 launch/experiments/exp04_batch1_diag/replay_saved_observations.py \
        --dataset-dir generated/experiments/exp04_batch1_diag/obs_replay_v1 \
        --views 1 2 --k-budget 16 --eval-gt \
        --out-json generated/experiments/exp04_batch1_diag/replay_a_vs_c_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.observation_replay import (
    load_offline_gt_case,
    load_online_observation_case,
    replay_case_methods,
)
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_observed_box_shape,
    build_static_fixture_shapes,
)


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('Could not find ComfortRM4D .npz file under description/ or generated/')
    return cands[0]


def _verify_neighbor_interventions(
    dataset_dir: Path,
    results_2v: dict[str, dict[str, Any]],
    picks_2v: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """用目标可见像素面积与空架原成功轨迹复查 C09（视线）与 C10（通道）干预是否成立。"""
    base_id = 'C04_shelf_pudding_long_x'
    if base_id not in results_2v or picks_2v.get(base_id, {}).get('offcenter_analytical') is None:
        return dict(available=False, reason=f'missing base empty-shelf success pick for {base_id}')

    base_res = results_2v[base_id]
    base_pick = picks_2v[base_id]['offcenter_analytical']
    base_grasp = base_pick.adapted.grasp
    base_flip = bool(base_pick.plan.flipped_180)
    base_v0_px = int(base_res['view_summaries'][0]['target_mask_pixels'])
    base_v1_px = int(base_res['view_summaries'][1]['target_mask_pixels']) if len(base_res['view_summaries']) > 1 else 0

    cfg_shelf = get_scene_cfg('exp04_rack35_mixed')
    static_shapes = build_static_fixture_shapes(cfg_shelf)
    planner = GraspPlanner6D(table_height_m=cfg_shelf.shelf_floor_height)

    out: dict[str, Any] = dict(
        available=True,
        base_case_id=base_id,
        base_v0_target_px=base_v0_px,
        base_v1_target_px=base_v1_px,
        base_pick_id=base_pick.adapted.proposal.candidate_id,
        interventions={},
    )

    for int_id in ('C09_shelf_pudding_sight_neighbor', 'C10_shelf_pudding_corridor_neighbor'):
        if int_id not in results_2v:
            continue
        ires = results_2v[int_id]
        v0_px = int(ires['view_summaries'][0]['target_mask_pixels'])
        v1_px = int(ires['view_summaries'][1]['target_mask_pixels']) if len(ires['view_summaries']) > 1 else 0

        # 用离线真值邻物重查原空架 C04 成功轨迹在干预场景下是否仍可行
        gt_int = load_offline_gt_case(dataset_dir / int_id)
        on_int = load_online_observation_case(dataset_dir / int_id)
        t_spec = cfg_shelf.spec(gt_int.target_object)
        T_t = np.eye(4, dtype=np.float64)
        from mobile_manipulator.scene.collision_geometry import pose_matrix
        T_t = pose_matrix(gt_int.gt_target_pos, gt_int.gt_target_quat)

        neigh_shapes = []
        neigh_v2 = []
        for nm, ninfo in gt_int.neighbor_objects.items():
            nspec = cfg_shelf.spec(nm)
            npos = np.asarray(ninfo['pos_w'], dtype=np.float64)
            nquat = np.asarray(ninfo['quat_wxyz'], dtype=np.float64)
            hx, hy, hz = 0.5 * nspec.size[0], 0.5 * nspec.size[1], 0.5 * nspec.size[2]
            neigh_shapes.append(build_observed_box_shape(nm, npos - [hx, hy, hz], npos + [hx, hy, hz]))
            neigh_v2.append((nspec, npos, nquat))

        val_gt_n = UsdCollisionValidator.from_observed_scene(static_shapes, neigh_shapes)
        orig_plan_check = planner.plan(
            on_int.q_start_canon, base_grasp, on_int.base_pose_w,
            validator=val_gt_n, scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=T_t,
            allowed_flips=(base_flip,),
        )
        v2_orig = evaluate_candidate_compound_geom(
            base_grasp,
            target_spec=t_spec, target_pos_w=gt_int.gt_target_pos, target_quat_wxyz=gt_int.gt_target_quat,
            neighbor_specs_and_poses=neigh_v2, static_box_specs=cfg_shelf.static_box_specs(),
            flipped_180=base_flip,
        )
        out['interventions'][int_id] = dict(
            v0_target_px=v0_px,
            v0_vis_ratio_vs_empty=round(v0_px / max(1, base_v0_px), 4),
            v1_target_px=v1_px,
            v1_vis_ratio_vs_empty=round(v1_px / max(1, base_v1_px), 4),
            orig_empty_traj_plan_valid=bool(orig_plan_check.valid),
            orig_empty_traj_plan_reason=str(orig_plan_check.reason),
            orig_empty_traj_v2_ok=bool(v2_orig.geom_eval_v2_ok),
            orig_empty_traj_v2_f_neigh_mm=v2_orig.finger_vs_neighbor_approach_clearance_mm,
            orig_empty_traj_v2_p_neigh_mm=v2_orig.palm_vs_neighbor_clearance_mm,
            orig_empty_traj_v2_ext_neigh_mm=v2_orig.held_extract_neighbor_clearance_mm,
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description='Pure-CPU offline observation replay: A (centered) vs C (off-center).')
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--cases', nargs='*', default=None, help='Optional subset of case_ids to replay')
    parser.add_argument('--views', nargs='+', type=int, default=[1, 2], help='View counts to replay (e.g. 1 2)')
    parser.add_argument('--methods', nargs='+', default=['centered_analytical', 'offcenter_analytical'])
    parser.add_argument('--k-budget', type=int, default=16)
    parser.add_argument('--eval-gt', action='store_true', help='Run strictly post-hoc offline GT / geom_eval_v2 check')
    parser.add_argument('--out-json', type=Path, default=None)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))

    case_dirs = sorted(p for p in args.dataset_dir.iterdir() if p.is_dir() and (p / 'online_meta.json').exists())
    if args.cases:
        want = set(args.cases)
        case_dirs = [p for p in case_dirs if p.name in want]
    if not case_dirs:
        print(f'[ERROR] No saved observation cases found under {args.dataset_dir}', file=sys.stderr)
        return 1

    scene_cfg_cache: dict[str, Any] = {}
    all_runs: dict[str, dict[str, Any]] = {}
    results_2v: dict[str, dict[str, Any]] = {}
    picks_2v: dict[str, dict[str, Any]] = {}

    print(
        f'=== Pure-CPU Offline Replay (ZERO Isaac Sim) | dataset={args.dataset_dir} | K={args.k_budget} | eval_gt={args.eval_gt} ===',
        flush=True,
    )
    for n_views in args.views:
        v_key = f'{n_views}v'
        all_runs[v_key] = {}
        print(f'\n--- Replay Mode: {v_key} ({len(case_dirs)} cases) ---', flush=True)
        for cdir in case_dirs:
            online_case = load_online_observation_case(cdir, max_views=n_views)
            offline_gt = None
            sc_cfg = None
            if args.eval_gt and (cdir / 'offline_gt_meta.json').exists():
                offline_gt = load_offline_gt_case(cdir)
                if online_case.scene_name not in scene_cfg_cache:
                    scene_cfg_cache[online_case.scene_name] = get_scene_cfg(online_case.scene_name)
                sc_cfg = scene_cfg_cache[online_case.scene_name]

            rec = replay_case_methods(
                online_case,
                methods=args.methods,
                rm4d=rm4d,
                rm4d_min_threshold=0.05,
                k_plan_budget=args.k_budget,
                offline_gt=offline_gt,
                scene_cfg=sc_cfg,
            )
            picks = rec.pop('_picks')
            all_runs[v_key][online_case.case_id] = rec
            if n_views == 2:
                results_2v[online_case.case_id] = rec
                picks_2v[online_case.case_id] = picks

            ma = rec['methods'].get('centered_analytical', {})
            mc = rec['methods'].get('offcenter_analytical', {})
            a_str = (
                f"A: raw={ma.get('n_stage1_raw',0):2d} ent={ma.get('n_stage3_entered_plan',0):2d} "
                f"feas={ma.get('n_stage3_plan_feasible',0):2d} ({ma.get('timings_ms',{}).get('plan_ms',0):6.1f}ms)"
            )
            c_str = (
                f"C: raw={mc.get('n_stage1_raw',0):2d} ent={mc.get('n_stage3_entered_plan',0):2d} "
                f"feas={mc.get('n_stage3_plan_feasible',0):2d} ({mc.get('timings_ms',{}).get('plan_ms',0):6.1f}ms)"
            )
            ce = f"cE={rec['offline_center_err_mm']}mm" if rec['offline_center_err_mm'] is not None else 'cE=online_only'
            print(f"  {online_case.case_id:38s} | {ce:12s} | {a_str} | {c_str} | held={mc.get('held_object_proxy_source')}", flush=True)

    intervention_audit = (
        _verify_neighbor_interventions(args.dataset_dir, results_2v, picks_2v)
        if (args.eval_gt and results_2v)
        else None
    )
    if intervention_audit and intervention_audit.get('available'):
        print('\n--- Controlled Neighbor Intervention Verification (vs Empty Shelf C04) ---', flush=True)
        for iid, iv in intervention_audit['interventions'].items():
            print(
                f"  {iid:38s} | v0_vis={iv['v0_vis_ratio_vs_empty']:.2f} v1_vis={iv['v1_vis_ratio_vs_empty']:.2f} "
                f"| orig_traj_plan={iv['orig_empty_traj_plan_valid']} ({iv['orig_empty_traj_plan_reason'][:28]}) "
                f"| v2 fN={iv['orig_empty_traj_v2_f_neigh_mm']:+.1f} extN={iv['orig_empty_traj_v2_ext_neigh_mm']:+.1f}mm",
                flush=True,
            )

    summary = dict(
        dataset_dir=str(args.dataset_dir),
        k_plan_budget=int(args.k_budget),
        methods=list(args.methods),
        eval_gt=bool(args.eval_gt),
        wall_total_s=round(time.perf_counter() - t_all0, 2),
        runs=all_runs,
        intervention_audit=intervention_audit,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'\n[DONE] Replay summary written -> {args.out_json} ({summary["wall_total_s"]} s)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
