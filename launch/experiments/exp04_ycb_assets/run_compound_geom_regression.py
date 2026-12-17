"""v2 精细复合/网格几何评测器纯 CPU 回归对比脚本。

覆盖两项验证：
1. 回归 Exp04 v0.1 60 幕全部 53 次实际物理执行抓取（重点对比 17/18、01B、04C/04D）：
   对比 旧版单几何体/OBB 代理 (`offline_gt_ok`) vs v2 精细多段 USD/真实圆柱几何评测 (`geom_eval_v2_ok`)
   vs 真实 PhysX 物理结果（成功 / 邻物位移），明确标记离散路点估计边界；
2. 扫描全部 12 个 YCB 真实扫描物体在不同抓取高度（低/中/高）与俯仰角下的局部截面宽度、
   预开口余量与可抓方向（纯 CPU，零物理作弊），输出 JSON 与结构化对比表。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mobile_manipulator.assets.ycb_registry import (
    YCB_FIRST_BATCH_SPECS,
    build_ycb_shelf_object_specs,
)
from mobile_manipulator.perception.compound_geom_eval import (
    analyze_compound_local_grasp_slice,
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
)
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPose6D,
    compute_adaptive_pregrasp_opening,
)
from mobile_manipulator.tasks.rack_dev_scenarios import build_exp04_rack_dev_v01_scenarios


def _yaw_quat(yaw_deg: float) -> np.ndarray:
    h = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def run_exp04_60ep_regression() -> dict:
    base_dir = _REPO_ROOT / 'generated' / 'experiments' / 'exp04_rack_dev' / '20261217_all20_exp04_rack35_oracle'
    ep_rows = [json.loads(l) for l in (base_dir / 'episodes_incremental.jsonl').open('r', encoding='utf-8') if l.strip()]
    cand_rows = [json.loads(l) for l in (base_dir / 'ch3_step_candidates.jsonl').open('r', encoding='utf-8') if l.strip()]

    exec_by_ep: dict[str, dict] = {}
    for c in cand_rows:
        if c.get('executed') is True:
            uid = c.get('experiment_metadata', {}).get('episode_uid')
            if uid:
                exec_by_ep[uid] = c

    scene_cfg = get_scene_cfg('exp04_rack35')
    scenarios, _metas = build_exp04_rack_dev_v01_scenarios(scene_name='exp04_rack35')
    spec_by_sid = {s.scenario_id: s for s in scenarios}
    obj_by_name = {o.name: o for o in scene_cfg.objects}
    static_boxes = scene_cfg.static_box_specs()

    rows_out: list[dict] = []
    for ep in ep_rows:
        if not ep.get('executed_grasp'):
            continue
        uid = ep['episode_uid']
        c = exec_by_ep.get(uid)
        if c is None:
            continue
        sc = spec_by_sid[ep['scenario_id']]
        t_name = sc.target_object
        t_spec = obj_by_name[t_name]
        tx, ty, tyaw = sc.active_objects[t_name]
        t_pos = np.array([tx, ty, scene_cfg.shelf_floor_height + t_spec.half_height], dtype=np.float64)
        t_quat = _yaw_quat(tyaw)

        neighbors = []
        for nm, (nx, ny, nyaw) in sc.active_objects.items():
            if nm == t_name:
                continue
            nspec = obj_by_name[nm]
            npos = np.array([nx, ny, scene_cfg.shelf_floor_height + nspec.half_height], dtype=np.float64)
            neighbors.append((nspec, npos, _yaw_quat(nyaw)))

        gp = c['grasp_pose']
        preopen_actual = float(
            c.get('pregrasp_opening_m')
            or gp.get('pregrasp_opening_m')
            or c.get('features', {}).get('pregrasp_opening_m', 0.088)
        )
        grasp = GraspPose6D(
            grasp_center_w=tuple(float(v) for v in gp['grasp_center_w']),
            approach_dir_w=tuple(float(v) for v in gp['approach_dir_w']),
            closing_axis_w=tuple(float(v) for v in gp['closing_axis_w']),
            grasp_width_m=float(gp.get('grasp_width_m', 0.055)),
            pregrasp_opening_m=preopen_actual,
            tcp_offset_z_m=float(gp.get('tcp_offset_z_m', 0.142)),
            retract_mode=str(gp.get('retract_mode', 'shelf_extract')),
            extract_clear_x_m=float(gp.get('extract_clear_x_m', 0.80)),
        )
        flipped = bool(c.get('flipped_180', False))
        legacy_ok = bool(ep.get('selected_offline_gt_ok'))
        phys_ok = bool(ep.get('success'))
        drift_mm = round(float(ep.get('obstacle_max_drift_m', 0.0) or 0.0) * 1000.0, 2)

        res = evaluate_candidate_compound_geom(
            grasp,
            target_spec=t_spec,
            target_pos_w=t_pos,
            target_quat_wxyz=t_quat,
            neighbor_specs_and_poses=neighbors,
            static_box_specs=static_boxes,
            flipped_180=flipped,
            legacy_offline_gt_ok=legacy_ok,
            actual_physx_success=phys_ok,
        )
        rows_out.append(dict(
            task_code=ep['task_code'],
            scenario_id=ep['scenario_id'],
            policy=ep['policy_name'],
            target_object=t_name,
            legacy_gt_ok=legacy_ok,
            v2_ok=res.geom_eval_v2_ok,
            phys_ok=phys_ok,
            obs_drift_mm=drift_mm,
            local_sym_mm=res.local_sym_width_mm,
            sweep_sym_mm=res.sweep_sym_width_mm,
            preopen_mm=round(res.preopen_m * 1000.0, 1),
            preopen_margin_mm=res.preopen_margin_mm,
            f_neigh_mm=res.finger_vs_neighbor_approach_clearance_mm,
            p_neigh_mm=res.palm_vs_neighbor_clearance_mm,
            ext_neigh_mm=res.held_extract_neighbor_clearance_mm,
            ext_worst_neigh=res.held_extract_worst_neighbor,
            v2_reasons=res.geom_eval_v2_reasons,
        ))

    n_tot = len(rows_out)
    n_legacy_ok = sum(int(r['legacy_gt_ok']) for r in rows_out)
    n_v2_ok = sum(int(r['v2_ok']) for r in rows_out)
    n_phys_ok = sum(int(r['phys_ok']) for r in rows_out)
    focus_codes = {'01B', '04C', '04D', '17', '18'}
    focus_rows = [r for r in rows_out if r['task_code'] in focus_codes or (not r['legacy_gt_ok']) or (not r['v2_ok'])]
    return dict(
        total_executed=n_tot,
        phys_pass=n_phys_ok,
        legacy_gt_ok=n_legacy_ok,
        v2_ok=n_v2_ok,
        focus_cases=focus_rows,
        all_cases=rows_out,
    )


def run_ycb_cross_section_survey() -> list[dict]:
    """纯 CPU 扫描全部 12 个 YCB 物体在不同高度/方向上的精细局部截面宽度与预开口可行性。"""
    ycb_specs = build_ycb_shelf_object_specs(require_converted_usd=False)
    floor_z = 0.50
    rows = []
    for sp in ycb_specs:
        geom = load_exact_object_geometry(sp)
        h = float(sp.size[2])
        pos = np.array([1.05, 0.0, floor_z + 0.5 * h], dtype=np.float64)
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        T_obj = pose_matrix(pos, quat)

        slice_stats = []
        # 测试低/中/高 3 个相对高度 × 正向平抓(pitch=90°,az=0°) 与斜抓(pitch=65°,az=0°) 与 90°横抓(az=90°等效绕物转90°)
        for h_tag, frac in (('low_30%', 0.30), ('mid_55%', 0.55), ('high_80%', 0.80)):
            gz = floor_z + max(0.032, min(h - 0.012, frac * h))
            # 正前方平抓：approach=(+1,0,0), closing=(0,+1,0) 夹 Y 轴窄边
            grasp_y = GraspPose6D(
                grasp_center_w=(1.05, 0.0, gz),
                approach_dir_w=(1.0, 0.0, 0.0),
                closing_axis_w=(0.0, 1.0, 0.0),
                grasp_width_m=float(min(sp.size[0], sp.size[1])),
                pregrasp_opening_m=0.088,
            )
            sl_y = analyze_compound_local_grasp_slice(
                geom, T_obj, grasp_y.eef_position_w(), grasp_y.rotation_matrix(False),
                pregrasp_backoff_m=0.06,
            )
            # 顶抓夹 Y 轴：approach=(0,0,-1), closing=(0,+1,0)
            grasp_top = GraspPose6D(
                grasp_center_w=(1.05, 0.0, floor_z + h - 0.018),
                approach_dir_w=(0.0, 0.0, -1.0),
                closing_axis_w=(0.0, 1.0, 0.0),
                grasp_width_m=float(min(sp.size[0], sp.size[1])),
                pregrasp_opening_m=0.088,
            )
            sl_top = analyze_compound_local_grasp_slice(
                geom, T_obj, grasp_top.eef_position_w(), grasp_top.rotation_matrix(False),
                pregrasp_backoff_m=0.06,
            )
            slice_stats.append(dict(
                height_tag=h_tag,
                front_y_span_mm=round(sl_y['local_span_width_m'] * 1000.0, 1),
                front_y_sym_mm=round(sl_y['local_sym_width_m'] * 1000.0, 1),
                front_y_fits_80=bool(sl_y['has_contact'] and sl_y['sweep_sym_width_m'] <= 0.080),
                top_y_sym_mm=round(sl_top['local_sym_width_m'] * 1000.0, 1),
                top_y_fits_80=bool(sl_top['has_contact'] and sl_top['sweep_sym_width_m'] <= 0.080),
            ))
        rows.append(dict(
            name=sp.name,
            asset_source=sp.asset_source,
            geom_kind=geom.geom_kind,
            bbox_mm=[round(x * 1000.0, 1) for x in sp.size],
            slices=slice_stats,
        ))
    return rows


def main() -> int:
    reg = run_exp04_60ep_regression()
    ycb = run_ycb_cross_section_survey()

    out_dir = _REPO_ROOT / 'generated' / 'experiments' / 'exp04_ycb_assets' / 'v01_compound_geom_eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'compound_geom_regression.json').write_text(
        json.dumps(dict(exp04_60ep=reg, ycb_slices=ycb), indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )

    print(
        f"[GEOM-V2] Exp04 60ep regression: executed={reg['total_executed']}, "
        f"phys_pass={reg['phys_pass']}, legacy_gt_ok={reg['legacy_gt_ok']}, v2_ok={reg['v2_ok']}"
    )
    print(f'{"Task":5s} | {"Policy":18s} | {"Leg":3s} | {"V2":3s} | {"Phys":4s} | {"Drift":5s} | {"LocSym":6s} | {"PreMar":6s} | {"FNeigh":6s} | {"PNeigh":6s} | {"ExtN":6s} | Reasons')
    print('-' * 125)
    for r in reg['focus_cases']:
        print(
            f"{r['task_code']:5s} | {r['policy'][:18]:18s} | {str(r['legacy_gt_ok'])[0]:3s} | "
            f"{str(r['v2_ok'])[0]:3s} | {str(r['phys_ok'])[0]:4s} | {r['obs_drift_mm']:5.1f} | "
            f"{r['local_sym_mm']:6.1f} | {r['preopen_margin_mm']:+6.1f} | {r['f_neigh_mm']:+6.1f} | "
            f"{r['p_neigh_mm']:+6.1f} | {r['ext_neigh_mm']:+6.1f} | {', '.join(r['v2_reasons']) or 'OK'}"
        )

    print('\n[GEOM-V2] YCB 12-object multi-height local cross-section survey (front approach closing along thin Y):')
    print(f'{"Asset":26s} | {"BBox (mm)":20s} | {"Low30%":8s} | {"Mid55%":8s} | {"High80%":8s} | {"TopY":8s}')
    print('-' * 96)
    for y in ycb:
        s = {x['height_tag']: x for x in y['slices']}
        bx, by, bz = y['bbox_mm']
        print(
            f"{y['name']:26s} | {bx:5.1f}x{by:4.1f}x{bz:5.1f} | "
            f"{s['low_30%']['front_y_sym_mm']:5.1f}mm{'*' if s['low_30%']['front_y_fits_80'] else ' '} | "
            f"{s['mid_55%']['front_y_sym_mm']:5.1f}mm{'*' if s['mid_55%']['front_y_fits_80'] else ' '} | "
            f"{s['high_80%']['front_y_sym_mm']:5.1f}mm{'*' if s['high_80%']['front_y_fits_80'] else ' '} | "
            f"{s['high_80%']['top_y_sym_mm']:5.1f}mm{'*' if s['high_80%']['top_y_fits_80'] else ' '}"
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
