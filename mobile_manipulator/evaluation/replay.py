"""离线真值加载、双轨观测落盘与多方法离线重放评测（严禁在线决策模块导入）。

拆自原 `perception/observation_replay.py` 的离线真值与评测部分；纯在线加载与融合已保留在
`mobile_manipulator/perception/online_replay.py`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.grasping.generators.analytical import make_grasp_generator
from mobile_manipulator.grasping.interface import (
    GraspObservationInput,
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.online_replay import (
    OnlineReplayCase,
    build_fusion_and_obs_from_replay,
    save_online_observation_case,
)
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D


@dataclass
class OfflineGtCase:
    """严格隔离的离线真值验收数据（仅用于离线复核与报告统计，严禁流入在线规划）。"""
    case_id: str
    target_object: str
    asset_source: str
    active_objects: dict[str, list[float]]
    gt_target_pos: np.ndarray
    gt_target_quat: np.ndarray
    gt_scene_body_poses: dict[str, np.ndarray]
    neighbor_objects: dict[str, dict[str, Any]]
    extra_gt_meta: dict[str, Any] = field(default_factory=dict)


def save_observation_case(
    case_dir: Path | str,
    *,
    case_id: str,
    scene_name: str,
    scene_version: str,
    seed: int,
    target_class: str,
    floor_z_m: float,
    shelf_front_edge_x: float,
    shelf_clearance_m: float,
    retract_mode: str,
    base_pose_w: tuple[float, float, float],
    q_home: np.ndarray,
    q_start_canon: np.ndarray,
    static_fixture_shapes: list[dict[str, Any]],
    views_data: Sequence[dict[str, Any]],
    mask_source: str = 'oracle_instance_seg',
    extra_online_meta: dict[str, Any] | None = None,
    offline_gt_meta: dict[str, Any] | None = None,
    offline_gt_arrays: dict[str, Any] | None = None,
) -> Path:
    """将同一初态的首帧与补观数据落盘，在线输入与离线真值严格分文件保存。"""
    cdir = save_online_observation_case(
        case_dir,
        case_id=case_id,
        scene_name=scene_name,
        scene_version=scene_version,
        seed=seed,
        target_class=target_class,
        floor_z_m=floor_z_m,
        shelf_front_edge_x=shelf_front_edge_x,
        shelf_clearance_m=shelf_clearance_m,
        retract_mode=retract_mode,
        base_pose_w=base_pose_w,
        q_home=q_home,
        q_start_canon=q_start_canon,
        static_fixture_shapes=static_fixture_shapes,
        views_data=views_data,
        mask_source=mask_source,
        extra_online_meta=extra_online_meta,
    )

    if offline_gt_meta is not None or offline_gt_arrays is not None:
        gt_meta = dict(offline_gt_meta or {})
        gt_meta['case_id'] = str(case_id)
        gt_meta['warning'] = 'OFFLINE_GT_ONLY_FORBIDDEN_IN_ONLINE_PIPELINE'
        (cdir / 'offline_gt_meta.json').write_text(
            json.dumps(gt_meta, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        if offline_gt_arrays is not None:
            gt_poses = offline_gt_arrays.get('gt_scene_body_poses', {})
            bnames = sorted(gt_poses.keys())
            bmats = (
                np.stack([np.asarray(gt_poses[k], dtype=np.float64) for k in bnames], axis=0)
                if bnames
                else np.empty((0, 4, 4), dtype=np.float64)
            )
            np.savez_compressed(
                cdir / 'offline_gt.npz',
                gt_target_pos=np.asarray(offline_gt_arrays['gt_target_pos'], dtype=np.float64),
                gt_target_quat=np.asarray(offline_gt_arrays['gt_target_quat'], dtype=np.float64),
                gt_scene_body_names=np.asarray(bnames, dtype=str),
                gt_scene_body_poses=bmats,
            )

    return cdir


def load_offline_gt_case(case_dir: Path | str) -> OfflineGtCase:
    """加载离线验收真值（仅离线复核使用）。"""
    cdir = Path(case_dir)
    meta = json.loads((cdir / 'offline_gt_meta.json').read_text(encoding='utf-8'))
    arr = np.load(cdir / 'offline_gt.npz', allow_pickle=False)
    names = [str(x) for x in arr['gt_scene_body_names'].tolist()]
    mats = arr['gt_scene_body_poses'].astype(np.float64)
    poses = {k: mats[i] for i, k in enumerate(names)}
    return OfflineGtCase(
        case_id=str(meta['case_id']),
        target_object=str(meta['target_object']),
        asset_source=str(meta.get('asset_source', 'unknown')),
        active_objects=dict(meta.get('active_objects', {})),
        gt_target_pos=arr['gt_target_pos'].astype(np.float64),
        gt_target_quat=arr['gt_target_quat'].astype(np.float64),
        gt_scene_body_poses=poses,
        neighbor_objects=dict(meta.get('neighbor_objects', {})),
        extra_gt_meta=dict(meta),
    )


def replay_case_methods(
    case: OnlineReplayCase,
    *,
    methods: Sequence[str] = ('centered_analytical', 'offcenter_analytical'),
    rm4d: Any = None,
    rm4d_min_threshold: float | None = 0.05,
    k_plan_budget: int = 16,
    offline_gt: OfflineGtCase | None = None,
    scene_cfg: Any = None,
) -> dict[str, Any]:
    """在完全相同的离线观测、起始构型、碰撞校验器与 K 上限下重放比较多种抓取方法。"""
    built = build_fusion_and_obs_from_replay(case, rm4d=rm4d)
    obs: GraspObservationInput = built['obs']
    est = built['est']
    online_val = built['online_validator']
    planner = GraspPlanner6D(table_height_m=case.floor_z_m)
    adapter = GripperFrameAdapter()

    # 若提供了离线真值，仅用于事后 v2 几何复核，绝不流入任何在线生成器/规划器
    v2_eval_fn = None
    gt_target_spec = None
    gt_neighbors: list[tuple[Any, np.ndarray, np.ndarray]] = []
    static_boxes: tuple[Any, ...] = ()
    center_err_mm = None
    if offline_gt is not None and scene_cfg is not None:
        from mobile_manipulator.evaluation.compound_geom_eval import evaluate_candidate_compound_geom
        v2_eval_fn = evaluate_candidate_compound_geom
        gt_target_spec = scene_cfg.spec(offline_gt.target_object)
        static_boxes = scene_cfg.static_box_specs()
        for nm, ninfo in offline_gt.neighbor_objects.items():
            nspec = scene_cfg.spec(nm)
            gt_neighbors.append((
                nspec,
                np.asarray(ninfo['pos_w'], dtype=np.float64),
                np.asarray(ninfo['quat_wxyz'], dtype=np.float64),
            ))
        if est.valid and est.est_center_w is not None:
            center_err_mm = round(
                float(np.linalg.norm(np.asarray(est.est_center_w) - offline_gt.gt_target_pos) * 1000.0),
                2,
            )

    methods_out: dict[str, Any] = {}
    picks: dict[str, Any] = {}
    for m_name in methods:
        gen = make_grasp_generator(m_name)
        tg0 = time.perf_counter()
        props = gen.generate(obs)
        gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)

        ev = evaluate_proposals_four_stages(
            props,
            obs,
            adapter=adapter,
            planner=planner,
            validator=online_val,
            q_plan_start=case.q_start_canon,
            k_plan_budget=k_plan_budget,
            rm4d=rm4d,
            rm4d_min_threshold=rm4d_min_threshold,
            use_method_raw_score_order=True,
            enable_online_gripper_target_check=True,
            require_held_object_check=True,
            check_closing_sweep=True,
        )

        top_info = None
        if ev.planned_feasible:
            top = ev.planned_feasible[0]
            picks[m_name] = top
            md = top.adapted.proposal.metadata
            top_info = dict(
                candidate_id=top.adapted.proposal.candidate_id,
                pre_rank=top.pre_rank,
                grasp_mode=md.get('grasp_mode'),
                pitch_deg=md.get('pitch_deg'),
                azimuth_deg=md.get('azimuth_deg'),
                front_shift_mm=md.get('front_shift_mm', 0.0),
                palm_gap_mm=top.palm_gap_mm,
                grasp_width_mm=round(float(top.adapted.grasp.grasp_width_m) * 1000.0, 2),
                preopen_mm=round(float(top.adapted.grasp.resolved_pregrasp_opening_m()) * 1000.0, 2),
                extract_clear_x_m=round(float(top.adapted.grasp.extract_clear_x_m), 4),
                min_joint_margin_deg=round(float(top.plan.min_joint_margin_deg), 2),
                flipped_180=bool(top.plan.flipped_180),
                held_object_checked=bool(top.plan.held_object_checked),
                held_object_proxy_source=str(top.plan.held_object_proxy_source),
                grasp_center_w=[round(float(v), 5) for v in top.adapted.grasp.grasp_center_w],
                approach_dir_w=[round(float(v), 5) for v in top.adapted.grasp.approach_dir_w],
                closing_axis_w=[round(float(v), 5) for v in top.adapted.grasp.closing_axis_w],
                tcp_offset_z_m=round(float(top.adapted.grasp.tcp_offset_z_m), 5),
            )
            if v2_eval_fn is not None and gt_target_spec is not None:
                v2r = v2_eval_fn(
                    top.adapted.grasp,
                    target_spec=gt_target_spec,
                    target_pos_w=offline_gt.gt_target_pos,
                    target_quat_wxyz=offline_gt.gt_target_quat,
                    neighbor_specs_and_poses=gt_neighbors,
                    static_box_specs=static_boxes,
                    flipped_180=bool(top.plan.flipped_180),
                )
                top_info['offline_v2_ok'] = bool(v2r.geom_eval_v2_ok)
                top_info['offline_v2_reasons'] = list(v2r.geom_eval_v2_reasons)
                top_info['offline_v2_f_target_mm'] = v2r.finger_vs_target_approach_clearance_mm
                top_info['offline_v2_p_target_mm'] = v2r.palm_vs_target_clearance_mm
                top_info['offline_v2_ext_neigh_mm'] = v2r.held_extract_neighbor_clearance_mm
                top_info['offline_v2_ext_shelf_mm'] = v2r.held_extract_shelf_clearance_mm
        else:
            picks[m_name] = None

        methods_out[m_name] = dict(
            n_stage1_raw=ev.n_stage1_raw_proposals,
            n_stage2_adapted_ok=ev.n_stage2_adapted_ok,
            n_stage2_l1_pass=ev.n_stage2_l1_pass,
            n_stage2_prefilter_pass=ev.n_stage2_prefilter_pass,
            n_stage3_entered_plan=ev.n_stage3_entered_plan,
            n_stage3_plan_feasible=ev.n_stage3_plan_feasible,
            stage2_reject_reasons=ev.stage2_reject_reasons,
            stage3_failure_stages=ev.stage3_failure_stages,
            held_object_checked=ev.held_object_checked,
            held_object_proxy_source=ev.held_object_proxy_source,
            held_object_unknown_note=ev.held_object_unknown_note,
            collision_audit_summary=ev.collision_audit_summary,
            timings_ms=dict(
                gen_ms=gen_ms,
                adapt_ms=ev.timings_ms['adapt_ms'],
                plan_ms=ev.timings_ms['plan_ms'],
                total_ms=round(gen_ms + ev.timings_ms['total_ms'], 2),
            ),
            top_feasible=top_info,
        )

    return dict(
        case_id=case.case_id,
        scene_name=case.scene_name,
        n_views_used=len(case.views),
        views_used=[v.view_name for v in case.views],
        target_class=case.target_class,
        base_pose_w=list(case.base_pose_w),
        mask_source=case.mask_source,
        target_points_count=int(len(obs.target_points_w)),
        obstacle_points_count=int(len(obs.obstacle_points_w)),
        est_valid=bool(est.valid),
        est_shape=str(est.est_shape),
        est_size_mm=([round(float(x) * 1000.0, 1) for x in est.est_size_xyz] if est.est_size_xyz else None),
        est_center_w=([round(float(x), 4) for x in est.est_center_w] if est.est_center_w else None),
        offline_center_err_mm=center_err_mm,
        view_summaries=built['view_summaries'],
        fusion_timings_ms=built['timings_ms'],
        methods=methods_out,
        _picks=picks,
    )


__all__ = [
    'OfflineGtCase',
    'load_offline_gt_case',
    'replay_case_methods',
    'save_observation_case',
]
