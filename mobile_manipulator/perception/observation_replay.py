"""纯 CPU 观测保存与离线回放模块（严格分离在线输入与离线验收真值，零 Isaac Sim 依赖）。

设计目标：
1. 统一服务 Batch 1（A/C 解析几何同帧对照）与 Batch 2（VGN 等外部学习方法直接消费 RGB-D/内外参/掩膜构建 TSDF）；
2. 物理文件级隔离：
   - 在线输入：`online_meta.json` + `view_<i_name>.npz`（仅含 RGB-D、米制深度单位、相机内外参及方向约定、
     目标/障碍掩膜及来源、底盘与机械臂关节状态、已知静态固定结构、场景版本与种子）；
   - 离线验收真值：`offline_gt_meta.json` + `offline_gt.npz`（目标实例名、资产来源、真实 6D 位姿与邻物位姿，
     在线加载函数绝不触碰）。
3. 兼容并延续历史 `exp03c` 多视角 `.npz` 数组字段命名约定，支持单视（1v）与双视（2v）同一初态无缝重放。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.perception.grasp_interface import (
    GraspObservationInput,
    GripperFrameAdapter,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.observed_grasp_candidates import fit_single_view_geometry
from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
from mobile_manipulator.perception.segmenter import SegmentationResult, target_class_to_shape_family
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D


REPLAY_SCHEMA_VERSION = 'obs_replay_v1'
CAMERA_FRAME_CONVENTION = 'ros_optical_x_right_y_down_z_forward'
DEPTH_UNIT = 'm'


@dataclass
class SavedViewFrame:
    """单个保存视角的纯在线传感器与机器人状态帧。"""
    view_index: int
    view_name: str
    rgb: np.ndarray                 # (H, W, 3) uint8
    depth_m: np.ndarray             # (H, W) float32, meters
    valid_depth: np.ndarray         # (H, W) bool
    K: np.ndarray                   # (3, 3) float64
    T_world_optical: np.ndarray     # (4, 4) float64
    target_mask: np.ndarray         # (H, W) bool
    obstacle_mask: np.ndarray       # (H, W) bool
    q_view_actual: np.ndarray       # (6,) float64
    base_pose_w: tuple[float, float, float]
    mask_source: str = 'oracle_instance_seg'
    depth_unit: str = DEPTH_UNIT
    camera_frame_convention: str = CAMERA_FRAME_CONVENTION

    def as_camera_frame(self) -> SimpleNamespace:
        return SimpleNamespace(
            rgb=self.rgb,
            depth_m=self.depth_m,
            valid_depth=self.valid_depth,
            K=self.K,
            T_world_optical=self.T_world_optical,
        )


@dataclass
class OnlineReplayCase:
    """严格仅含在线可观测信息的回放用例（不含动态三维真值或资产 ID）。"""
    case_id: str
    case_dir: Path
    scene_name: str
    scene_version: str
    seed: int
    target_class: str
    floor_z_m: float
    shelf_front_edge_x: float
    shelf_clearance_m: float
    retract_mode: str
    base_pose_w: tuple[float, float, float]
    q_home: np.ndarray
    q_start_canon: np.ndarray
    mask_source: str
    depth_unit: str
    camera_frame_convention: str
    static_fixture_shapes: list[dict[str, Any]]
    views: list[SavedViewFrame]
    extra_online_meta: dict[str, Any] = field(default_factory=dict)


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
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    # 校验静态碰撞体不含动态真值
    for sh in static_fixture_shapes:
        p = str(sh.get('path', ''))
        if p.startswith('/World/Scene/Obj_') or p.startswith('/World/Scene/Obs_'):
            raise ValueError(f'Dynamic GT shape forbidden inside online static_fixture_shapes: {p}')

    view_entries: list[dict[str, Any]] = []
    for vi, vd in enumerate(views_data):
        vname = str(vd['view_name'])
        fn = f'view_{vi}_{vname}.npz'
        rgb = np.asarray(vd['rgb'], dtype=np.uint8)
        if rgb.ndim == 3 and rgb.shape[2] > 3:
            rgb = rgb[:, :, :3]
        depth_m = np.asarray(vd['depth_m'], dtype=np.float32)
        valid_depth = np.asarray(vd['valid_depth'], dtype=bool)
        t_mask = np.asarray(vd['target_mask'], dtype=bool)
        o_mask = np.asarray(vd['obstacle_mask'], dtype=bool)
        K = np.asarray(vd['K'], dtype=np.float64)
        T_w_opt = np.asarray(vd['T_world_optical'], dtype=np.float64)
        q_act = np.asarray(vd['q_view_actual'], dtype=np.float64)
        bp = np.asarray(vd.get('base_pose_w', base_pose_w), dtype=np.float64)

        np.savez_compressed(
            cdir / fn,
            rgb=rgb,
            depth_m=depth_m,
            valid_depth=valid_depth,
            K=K,
            T_world_optical=T_w_opt,
            target_mask=t_mask,
            obstacle_mask=o_mask,
            q_view_actual=q_act,
            base_pose_w=bp,
        )
        t_px = int(t_mask.sum())
        t_vd = int((t_mask & valid_depth).sum())
        view_entries.append(dict(
            view_index=vi,
            view_name=vname,
            file=fn,
            image_hw=[int(rgb.shape[0]), int(rgb.shape[1])],
            target_mask_pixels=t_px,
            target_valid_depth_pixels=t_vd,
            obstacle_mask_pixels=int(o_mask.sum()),
            q_view_actual=[round(float(x), 6) for x in q_act.tolist()],
            base_pose_w=[round(float(x), 6) for x in bp.tolist()],
            mask_source=str(vd.get('mask_source', mask_source)),
        ))

    online_meta = dict(
        schema_version=REPLAY_SCHEMA_VERSION,
        case_id=str(case_id),
        scene_name=str(scene_name),
        scene_version=str(scene_version),
        seed=int(seed),
        target_class=str(target_class),
        floor_z_m=float(floor_z_m),
        shelf_front_edge_x=float(shelf_front_edge_x),
        shelf_clearance_m=float(shelf_clearance_m),
        retract_mode=str(retract_mode),
        base_pose_w=[float(x) for x in base_pose_w],
        q_home=[float(x) for x in np.asarray(q_home, dtype=np.float64).tolist()],
        q_start_canon=[float(x) for x in np.asarray(q_start_canon, dtype=np.float64).tolist()],
        depth_unit=DEPTH_UNIT,
        camera_frame_convention=CAMERA_FRAME_CONVENTION,
        mask_source=str(mask_source),
        static_fixture_shapes=list(static_fixture_shapes),
        views=view_entries,
        extra_online_meta=dict(extra_online_meta or {}),
    )
    (cdir / 'online_meta.json').write_text(
        json.dumps(online_meta, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )

    # 离线真值严格分文件保存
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


def load_online_observation_case(
    case_dir: Path | str,
    *,
    max_views: int | None = None,
) -> OnlineReplayCase:
    """仅加载在线合法输入（绝不读取 offline_gt_meta.json 或 offline_gt.npz）。"""
    cdir = Path(case_dir)
    meta = json.loads((cdir / 'online_meta.json').read_text(encoding='utf-8'))
    views: list[SavedViewFrame] = []
    entries = meta['views'][:max_views] if max_views is not None else meta['views']
    for ve in entries:
        data = np.load(cdir / ve['file'], allow_pickle=False)
        bp = tuple(float(v) for v in data['base_pose_w'].tolist())
        views.append(SavedViewFrame(
            view_index=int(ve['view_index']),
            view_name=str(ve['view_name']),
            rgb=data['rgb'].astype(np.uint8),
            depth_m=data['depth_m'].astype(np.float32),
            valid_depth=data['valid_depth'].astype(bool),
            K=data['K'].astype(np.float64),
            T_world_optical=data['T_world_optical'].astype(np.float64),
            target_mask=data['target_mask'].astype(bool),
            obstacle_mask=data['obstacle_mask'].astype(bool),
            q_view_actual=data['q_view_actual'].astype(np.float64),
            base_pose_w=bp,
            mask_source=str(ve.get('mask_source', meta['mask_source'])),
            depth_unit=str(meta.get('depth_unit', DEPTH_UNIT)),
            camera_frame_convention=str(meta.get('camera_frame_convention', CAMERA_FRAME_CONVENTION)),
        ))

    return OnlineReplayCase(
        case_id=str(meta['case_id']),
        case_dir=cdir,
        scene_name=str(meta['scene_name']),
        scene_version=str(meta['scene_version']),
        seed=int(meta['seed']),
        target_class=str(meta['target_class']),
        floor_z_m=float(meta['floor_z_m']),
        shelf_front_edge_x=float(meta['shelf_front_edge_x']),
        shelf_clearance_m=float(meta['shelf_clearance_m']),
        retract_mode=str(meta['retract_mode']),
        base_pose_w=tuple(float(x) for x in meta['base_pose_w']),
        q_home=np.asarray(meta['q_home'], dtype=np.float64),
        q_start_canon=np.asarray(meta['q_start_canon'], dtype=np.float64),
        mask_source=str(meta['mask_source']),
        depth_unit=str(meta.get('depth_unit', DEPTH_UNIT)),
        camera_frame_convention=str(meta.get('camera_frame_convention', CAMERA_FRAME_CONVENTION)),
        static_fixture_shapes=list(meta['static_fixture_shapes']),
        views=views,
        extra_online_meta=dict(meta.get('extra_online_meta', {})),
    )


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


def build_fusion_and_obs_from_replay(
    case: OnlineReplayCase,
    *,
    rm4d: Any = None,
    min_target_pixels: int = 80,
) -> dict[str, Any]:
    """在纯 CPU 上从已保存观测重放多视角融合、障碍体聚类、几何拟合与统一 GraspObservationInput。"""
    t0 = time.perf_counter()
    pp = IdealSimBasePoseProvider(static_base_pose_world=case.base_pose_w, task_frame=TaskFrame.identity())
    fus = MultiViewSceneFusion(
        pose_provider=pp,
        static_fixture_shapes=case.static_fixture_shapes,
        rm4d=rm4d,
        floor_z_m=case.floor_z_m,
        shelf_clearance_m=case.shelf_clearance_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
    )
    view_summaries = []
    cam_poses_w: list[np.ndarray] = []
    for vf in case.views:
        t_px = int(vf.target_mask.sum())
        found = bool(t_px >= int(min_target_pixels))
        sres = SegmentationResult(
            target_mask=vf.target_mask,
            obstacle_mask=vf.obstacle_mask,
            target_confidence=1.0 if found else 0.0,
            target_found=found,
            segmentation_metadata=dict(
                mask_source=vf.mask_source,
                raw_target_pixels=t_px,
                view_name=vf.view_name,
            ),
        )
        upd = fus.update(vf.as_camera_frame(), sres)
        cam_poses_w.append(vf.T_world_optical.copy())
        view_summaries.append(dict(
            view_index=vf.view_index,
            view_name=vf.view_name,
            target_mask_pixels=t_px,
            obstacle_mask_pixels=int(vf.obstacle_mask.sum()),
            target_found=upd.latest_target_found,
            voxel_coverage_gain=upd.voxel_coverage_gain,
            update_ms=upd.update_ms,
        ))

    online_validator, obs_shapes, obs_pts_w = fus.build_online_validator()
    t_pts_w = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
    cam_list = fus.view_target_camera_positions_task or fus.view_camera_positions_task
    mean_cam = np.mean(np.stack(cam_list, axis=0), axis=0) if cam_list else np.array([0.6, 0.0, 0.7])
    t_fit0 = time.perf_counter()
    est = fit_single_view_geometry(
        t_pts_w,
        mean_cam,
        table_height_m=case.floor_z_m,
        shape_family_hint=target_class_to_shape_family(case.target_class),
    )
    fit_ms = round((time.perf_counter() - t_fit0) * 1000.0, 2)
    fusion_total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    obs = GraspObservationInput(
        target_points_w=t_pts_w,
        obstacle_points_w=obs_pts_w,
        base_pose_w=case.base_pose_w,
        camera_poses_w=tuple(cam_poses_w),
        floor_z_m=case.floor_z_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
        shelf_clearance_m=case.shelf_clearance_m,
        retract_mode=case.retract_mode,
        target_class=case.target_class,
        est_geometry=est,
        local_grid=fus.local_grid,
        view_frames_history=tuple(fus.view_frames_history),
        task_frame=fus.task_frame,
        T_world_camera_latest=(cam_poses_w[-1] if cam_poses_w else None),
    )
    return dict(
        fusion=fus,
        obs=obs,
        online_validator=online_validator,
        obs_shapes=obs_shapes,
        est=est,
        view_summaries=view_summaries,
        timings_ms=dict(fit_ms=fit_ms, fusion_total_ms=fusion_total_ms),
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
        from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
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
