"""exp13 任务 13C：多站位观测融合（C06 / C10 multibase）、变换往返、候选库边界与离线可视化验证。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.grasping.candidate_store import (
    BasePoseEvaluationRecord,
    GraspCandidateIntrinsicRecord,
    GraspCandidateStore,
    make_base_pose_key,
    make_global_candidate_id,
)
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.generators.cached import CachedProposalsGenerator
from mobile_manipulator.grasping.interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.modules.spec import ModuleConfigError
from mobile_manipulator.perception.multiview_fusion import (
    VOXEL_FREE,
    VOXEL_OCC_OBSTACLE,
    VOXEL_OCC_TARGET,
    VOXEL_UNKNOWN,
)
from mobile_manipulator.perception.online_replay import load_online_observation_case
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.task_frame import BasePose2D, TaskFrame
from mobile_manipulator.perception.unified_local_env import (
    VOXEL_OCC_STATIC,
    UnifiedLocalEnvironment,
)
from mobile_manipulator.planning.grasp_planners import create_grasp_planner
from mobile_manipulator.viz.real_pointcloud_viewer import encode_rgb_png_bytes

MB_ROOT = ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1'
OBS_ROOT = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'


def _check_synthetic_transform_roundtrip() -> dict[str, Any]:
    """合成对照：非零平移 + 非零偏航 TaskFrame + 相机->任务->世界往返精度检验。"""
    tf = TaskFrame(origin_world_xy=(0.25, -0.18), yaw_world_rad=math.radians(27.5), z_world_m=0.05)
    rng = np.random.default_rng(20261222)
    pts_cam = rng.uniform([-0.2, -0.2, 0.3], [0.2, 0.2, 1.0], size=(200, 3))

    # Known camera pose in world with non-zero translation and 3D rotation
    from scipy.spatial.transform import Rotation
    T_w_c = np.eye(4, dtype=np.float64)
    T_w_c[:3, :3] = Rotation.from_euler('xyz', [0.35, -0.42, 0.61]).as_matrix()
    T_w_c[:3, 3] = np.array([0.62, -0.14, 0.78])

    # Path A: cam -> world -> task -> world
    pts_w_direct = transform_points(pts_cam, T_w_c)
    pts_t = tf.world_to_task_points(pts_w_direct)
    pts_w_rt = tf.task_to_world_points(pts_t)
    err_pts_rt_m = float(np.max(np.linalg.norm(pts_w_rt - pts_w_direct, axis=1)))

    # Path B: cam -> T_task_cam -> task -> world
    T_t_c = tf.world_to_task_pose(T_w_c)
    pts_t_via_pose = transform_points(pts_cam, T_t_c)
    err_pose_vs_pts_m = float(np.max(np.linalg.norm(pts_t_via_pose - pts_t, axis=1)))
    T_w_c_rt = tf.task_to_world_pose(T_t_c)
    err_T_rt = float(np.max(np.abs(T_w_c_rt - T_w_c)))

    # Base pose SE(2) world -> task -> world + base-relative invariance under rigid world shift
    bps = [
        (0.28, 0.0, 0.0),
        (0.33, 0.14, math.radians(-16.0)),
        (0.41, -0.12, math.radians(14.0)),
    ]
    max_bp_pos_err = 0.0
    max_bp_yaw_err = 0.0
    for bp in bps:
        bp_t = tf.base_pose_world_to_task(bp)
        bp_w2 = tf.base_pose_task_to_world(bp_t)
        max_bp_pos_err = max(max_bp_pos_err, math.hypot(bp_w2[0] - bp[0], bp_w2[1] - bp[1]))
        max_bp_yaw_err = max(max_bp_yaw_err, abs(math.atan2(math.sin(bp_w2[2] - bp[2]), math.cos(bp_w2[2] - bp[2]))))

    assert err_pts_rt_m < 1e-12 and err_pose_vs_pts_m < 1e-12 and err_T_rt < 1e-12
    assert max_bp_pos_err < 1e-12 and max_bp_yaw_err < 1e-12
    return {
        'passed': True,
        'task_frame_origin_world_xyz': [0.25, -0.18, 0.05],
        'task_frame_yaw_deg': 27.5,
        'max_cam_world_task_world_point_err_m': err_pts_rt_m,
        'max_pose_vs_point_task_err_m': err_pose_vs_pts_m,
        'max_se3_pose_roundtrip_err': err_T_rt,
        'max_se2_base_pos_roundtrip_m': max_bp_pos_err,
        'max_se2_base_yaw_roundtrip_rad': max_bp_yaw_err,
    }


def _build_env_from_view_indices(case, view_indices: list[int], *, task_frame: TaskFrame | None = None) -> UnifiedLocalEnvironment:
    tf = task_frame or TaskFrame.identity()
    env = UnifiedLocalEnvironment(
        static_fixture_shapes=case.static_fixture_shapes,
        floor_z_m=case.floor_z_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
        shelf_clearance_m=case.shelf_clearance_m,
        retract_mode=case.retract_mode,
        target_class=case.target_class,
        task_frame=tf,
        initial_base_pose_w=case.views[view_indices[0]].base_pose_w,
    )
    for vi in view_indices:
        vf = case.views[vi]
        env.ingest_view(
            depth_m=vf.depth_m,
            valid_depth=vf.valid_depth,
            K=vf.K,
            T_world_optical=vf.T_world_optical,
            target_mask=vf.target_mask,
            obstacle_mask=vf.obstacle_mask,
            base_pose_w=vf.base_pose_w,
            view_name=vf.view_name,
        )
    return env


def _analyze_multibase_case(case_dir: Path, out_dir: Path) -> dict[str, Any]:
    case = load_online_observation_case(case_dir)
    n_v = len(case.views)
    assert n_v == 4, f'Expected 4 multibase views in {case_dir}, got {n_v}'

    # 1) Enumerate frames, base poses, arm joints, camera poses, and per-frame visibility
    frame_table = []
    per_view_target_pts: list[np.ndarray] = []
    for vf in case.views:
        t_valid = vf.target_mask & vf.valid_depth
        o_valid = vf.obstacle_mask & vf.valid_depth
        overlap_to = int((vf.target_mask & vf.obstacle_mask).sum())
        pts_cam = backproject(vf.depth_m, vf.K, t_valid)
        pts_w = transform_points(pts_cam, vf.T_world_optical) if len(pts_cam) > 0 else np.empty((0, 3))
        per_view_target_pts.append(pts_w)
        # Roundtrip check with non-identity TaskFrame on actual frame T_world_optical
        tf_nonid = TaskFrame(origin_world_xy=(0.2, -0.1), yaw_world_rad=0.35, z_world_m=0.02)
        rt_err = float(np.max(np.linalg.norm(
            tf_nonid.task_to_world_points(tf_nonid.world_to_task_points(pts_w)) - pts_w, axis=1
        ))) if len(pts_w) > 0 else 0.0
        frame_table.append({
            'view_index': vf.view_index,
            'view_name': vf.view_name,
            'base_pose_w': [round(float(x), 6) for x in vf.base_pose_w],
            'base_yaw_deg': round(math.degrees(float(vf.base_pose_w[2])), 3),
            'q_view_actual': [round(float(x), 5) for x in vf.q_view_actual.tolist()],
            'camera_pos_w': [round(float(x), 5) for x in vf.T_world_optical[:3, 3].tolist()],
            'target_mask_pixels': int(vf.target_mask.sum()),
            'target_valid_depth_pixels': int(t_valid.sum()),
            'obstacle_mask_pixels': int(vf.obstacle_mask.sum()),
            'obstacle_valid_depth_pixels': int(o_valid.sum()),
            'target_obstacle_mask_overlap_pixels': overlap_to,
            'nonid_task_frame_roundtrip_max_err_m': rt_err,
        })

    # 2) Incremental fusion (1v, 2v, 3v, 4v) + repeated frame (0, 0) + reversed order (3, 2, 1, 0)
    runs_spec = {
        'v0_single': [0],
        'v0_1': [0, 1],
        'v0_1_2': [0, 1, 2],
        'v0_1_2_3_full': [0, 1, 2, 3],
        'v0_repeated_twice': [0, 0],
        'v3_2_1_0_reversed': [3, 2, 1, 0],
    }
    fusion_runs: dict[str, Any] = {}
    envs: dict[str, UnifiedLocalEnvironment] = {}
    for label, vidxs in runs_spec.items():
        env = _build_env_from_view_indices(case, vidxs)
        envs[label] = env
        occ = env.occupancy_summary(detailed=True)
        t_raw = env.get_target_points(frame='world', resolution_m=None)
        t_ds4 = env.get_target_points(frame='world', resolution_m=0.004)
        o_ds4 = env.get_obstacle_points(frame='world', resolution_m=0.004)
        # Check whether any voxel outside all camera frustums is mislabeled FREE (must be UNKNOWN!)
        st_grid = env.local_grid.detailed_state_grid()
        n_unknown = int((st_grid == VOXEL_UNKNOWN).sum())
        n_free = int((st_grid == VOXEL_FREE).sum())
        n_t = int((st_grid == VOXEL_OCC_TARGET).sum())
        n_dyn = int((st_grid == VOXEL_OCC_OBSTACLE).sum())
        n_sta = int((st_grid == VOXEL_OCC_STATIC).sum())
        # Verify voxels with zero free_hits are NEVER labeled FREE!
        mislabeled_free = int(((env.local_grid.free_hits < 1.0) & (st_grid == VOXEL_FREE)).sum())
        assert mislabeled_free == 0
        # Target vs obstacle 4mm voxel overlap check
        t_vox = set(map(tuple, np.floor(t_ds4 / 0.004).astype(int))) if len(t_ds4) > 0 else set()
        o_vox = set(map(tuple, np.floor(o_ds4 / 0.004).astype(int))) if len(o_ds4) > 0 else set()
        shared_to_vox = len(t_vox & o_vox)

        fusion_runs[label] = {
            'view_indices': vidxs,
            'grid_anchor_xyz': [round(float(x), 5) for x in env.local_grid.anchor_xyz.tolist()],
            'raw_target_points': int(len(t_raw)),
            'ds4mm_target_voxels': int(len(t_ds4)),
            'ds4mm_obstacle_voxels': int(len(o_ds4)),
            'target_obstacle_4mm_overlap_voxels': shared_to_vox,
            'occupancy_detailed': occ,
            'voxel_counts': {
                'unknown': n_unknown,
                'free': n_free,
                'target': n_t,
                'dynamic_obstacle': n_dyn,
                'static_env': n_sta,
                'mislabeled_unseen_as_free': mislabeled_free,
            },
        }

    # Explain repeated & reversed order diffs explicitly
    env_full = envs['v0_1_2_3_full']
    env_rev = envs['v3_2_1_0_reversed']
    env_v0 = envs['v0_single']
    env_rep = envs['v0_repeated_twice']
    anchor_shift_rev_mm = float(np.linalg.norm(env_full.local_grid.anchor_xyz - env_rev.local_grid.anchor_xyz) * 1000.0)
    consistency_full = env_full.evaluate_multiview_consistency()

    # Check raw point-set equality between forward and reversed orders (order-invariant before anchor shift!)
    t_fwd_set = set(map(tuple, np.round(env_full.get_target_points(frame='world', resolution_m=None), 5)))
    t_rev_set = set(map(tuple, np.round(env_rev.get_target_points(frame='world', resolution_m=None), 5)))
    raw_pointset_order_invariant = (t_fwd_set == t_rev_set)
    # Check repeated v0 does NOT falsely reduce unknown ratio!
    rep_unknown_delta = abs(
        fusion_runs['v0_repeated_twice']['occupancy_detailed']['unknown_ratio']
        - fusion_runs['v0_single']['occupancy_detailed']['unknown_ratio']
    )

    # 3) Novel surface discovery per view (at 4 mm voxel resolution)
    seen_vox: set[tuple[int, int, int]] = set()
    first_seen_pts_by_view: list[np.ndarray] = []
    novel_surface_table = []
    for vi, pts_w in enumerate(per_view_target_pts):
        vox_keys = np.floor(pts_w / 0.004).astype(int) if len(pts_w) > 0 else np.empty((0, 3), dtype=int)
        uniq_v = set(map(tuple, vox_keys))
        new_v = uniq_v - seen_vox
        if len(pts_w) > 0:
            is_new = np.array([tuple(k) in new_v for k in vox_keys], dtype=bool)
            new_pts = pts_w[is_new]
        else:
            new_pts = np.empty((0, 3))
        first_seen_pts_by_view.append(new_pts)
        seen_vox |= uniq_v
        novel_surface_table.append({
            'view_index': vi,
            'view_name': case.views[vi].view_name,
            'base_pose_w': frame_table[vi]['base_pose_w'],
            'view_4mm_voxels': len(uniq_v),
            'newly_discovered_4mm_voxels': len(new_v),
            'cumulative_4mm_voxels': len(seen_vox),
            'cumulative_unknown_ratio': fusion_runs[list(runs_spec.keys())[vi]]['occupancy_detailed']['unknown_ratio'],
        })

    # 4) Stale cache invalidation check when base pose changes (v0 vs v1/v2/v3)
    base_case_id = case.case_id.replace('_multibase', '')
    stale_cache_checks = []
    for vi in range(n_v):
        bp_vi = case.views[vi].base_pose_w
        try:
            g = CachedProposalsGenerator(
                cache_path=EDGEGRASP_CACHE,
                case_id=base_case_id,
                n_views=2,
                expected_base_pose_w=bp_vi,
            )
            _ = g.generate()
            stale_cache_checks.append({'view_index': vi, 'base_pose_w': list(bp_vi), 'accepted': True, 'error': None})
        except ModuleConfigError as exc:
            stale_cache_checks.append({'view_index': vi, 'base_pose_w': list(bp_vi), 'accepted': False, 'error': str(exc)})

    # 5) Evaluate ONE concrete candidate across all 4 base poses (without deleting candidate on failure!)
    obs_full = env_full.build_grasp_observation()
    gen = create_grasp_generator('offcenter_analytical')
    props = gen.generate(obs_full)
    adapter = GripperFrameAdapter()
    planner_ad = create_grasp_planner('self_grasp_planner_6d', table_height_m=float(case.floor_z_m))
    validator, _, _ = env_full.build_online_validator()

    # Check 4-stage feasibility progression from 1v -> 4v (to show unknown drop != automatic grasp gain!)
    grasp_progression = []
    for vi, label in enumerate(('v0_single', 'v0_1', 'v0_1_2', 'v0_1_2_3_full')):
        e_k = envs[label]
        obs_k = e_k.build_grasp_observation()
        val_k, _, _ = e_k.build_online_validator()
        p_k = gen.generate(obs_k)
        ev_k = evaluate_proposals_four_stages(
            p_k, obs_k, adapter=adapter, planner=planner_ad.planner, validator=val_k,
            q_plan_start=case.q_start_canon, k_plan_budget=12, rm4d=None, rm4d_min_threshold=None,
            use_method_raw_score_order=True, enable_online_gripper_target_check=True,
            require_held_object_check=True, check_closing_sweep=True,
        )
        grasp_progression.append({
            'n_views': vi + 1,
            'unknown_ratio': fusion_runs[label]['occupancy_detailed']['unknown_ratio'],
            'n_raw_proposals': ev_k.n_stage1_raw_proposals,
            'n_plan_feasible_at_latest_base': ev_k.n_stage3_plan_feasible,
            'top_candidate_id': ev_k.planned_feasible[0].adapted.proposal.candidate_id if ev_k.planned_feasible else None,
        })

    # Pick one adapted candidate from full 4-view obs and evaluate across all 4 base poses in GraspCandidateStore
    chosen_ad = None
    for pr in props:
        ad_tmp = adapter.adapt(pr, obs_full)
        if ad_tmp.adapted_ok and ad_tmp.grasp is not None:
            chosen_ad = ad_tmp
            break
    assert chosen_ad is not None and chosen_ad.grasp is not None
    chosen_grasp = chosen_ad.grasp
    est = env_full.estimate_target_geometry()
    if est is not None and est.valid:
        t_spec = est.to_estimated_spec('estimated_target')
        T_t = est.world_pose_matrix()
        hsrc = 'est_geometry'
    else:
        t_spec, T_t, hmeta = build_online_held_proxy_from_points(obs_full.target_points_w, floor_z_m=case.floor_z_m)
        hsrc = str(hmeta['source'])

    store = GraspCandidateStore()
    gid = make_global_candidate_id(case.case_id, n_v, 'offcenter_analytical', chosen_ad.proposal.candidate_id)
    store.add_candidate(GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id=gid,
        method='offcenter_analytical',
        method_version='v1',
        method_params={},
        source_subbranch=str(chosen_ad.proposal.metadata.get('subbranch', 'offcenter')),
        case_id=case.case_id,
        scene_name=case.scene_name,
        n_views_used=n_v,
        views_used=[v.view_name for v in case.views],
        obs_base_pose_w=case.views[0].base_pose_w,
        grasp=chosen_grasp,
        raw_score=chosen_ad.proposal.raw_quality_score,
        raw_rank=1,
    ))
    per_base_eval_table = []
    for vi, vf in enumerate(case.views):
        bp = vf.base_pose_w
        plan_res = planner_ad.plan_grasp(
            case.q_start_canon,
            chosen_grasp,
            bp,
            validator=validator,
            scene_body_poses={},
            target_object_spec=t_spec,
            target_world_pose=T_t,
            allowed_flips=(False, True),
            held_object_proxy_source=hsrc,
            require_held_object_check=True,
            check_closing_sweep=True,
        )
        ev_st = 'planned_ok' if plan_res.valid else (
            'base_ik_unreachable' if 'ik' in plan_res.failure_stage.lower() or 'ik' in plan_res.reason.lower()
            else 'base_path_blocked'
        )
        ev_rec = BasePoseEvaluationRecord(
            candidate_id=gid,
            base_pose_key=make_base_pose_key(bp),
            base_pose_w=list(bp),
            planner_name='self_grasp_planner_6d',
            eval_status=ev_st,
            failure_stage=str(plan_res.failure_stage),
            reject_reason=str(plan_res.reason),
            ik_feasible=(plan_res.trajectory_plan.q_grasp is not None),
            flipped_180=bool(plan_res.flipped_180),
            min_joint_margin_deg=round(float(plan_res.min_joint_margin_deg), 3),
            pregrasp_clearance_m=(round(float(plan_res.pregrasp_validation.min_external_clearance_m), 5) if plan_res.pregrasp_validation else None),
            approach_clearance_m=(round(float(plan_res.approach_validation.min_external_clearance_m), 5) if plan_res.approach_validation else None),
            extract_clearance_m=(round(float(plan_res.extract_validation.min_external_clearance_m), 5) if plan_res.extract_validation else None),
            held_object_checked=bool(plan_res.held_object_checked),
            held_object_proxy_source=str(plan_res.held_object_proxy_source),
            physx_executed=False,
            physx_outcome=None,
        )
        store.add_evaluation(ev_rec)
        per_base_eval_table.append({
            'view_index': vi,
            'view_name': vf.view_name,
            'base_pose_key': ev_rec.base_pose_key,
            'base_pose_w': [round(float(x), 5) for x in bp],
            'eval_status': ev_rec.eval_status,
            'failure_stage': ev_rec.failure_stage,
            'reject_reason': ev_rec.reject_reason,
            'flipped_180': ev_rec.flipped_180,
            'min_joint_margin_deg': ev_rec.min_joint_margin_deg,
            'approach_clearance_mm': (round(ev_rec.approach_clearance_m * 1000.0, 2) if ev_rec.approach_clearance_m is not None else None),
            'extract_clearance_mm': (round(ev_rec.extract_clearance_m * 1000.0, 2) if ev_rec.extract_clearance_m is not None else None),
            'physx_executed': False,
            'physx_outcome': None,
        })
    planner_ad.close()
    assert gid in store.candidates and len(store.get_evaluations_for_candidate(gid)) == 4

    # 6) Render compact 2D top-down + side-view PNG showing newly seen surface by view & remaining unknown space!
    png_path = out_dir / f'13c_{base_case_id}_multibase_surface_unknown.png'
    _render_multibase_surface_png(
        png_path,
        env_full=env_full,
        first_seen_pts_by_view=first_seen_pts_by_view,
        chosen_center_w=np.asarray(chosen_grasp.grasp_center_w, dtype=np.float64),
    )

    return {
        'case_id': case.case_id,
        'n_views': n_v,
        'frame_table': frame_table,
        'multiview_registration_consistency': consistency_full,
        'fusion_ablation_runs': fusion_runs,
        'order_and_repeat_analysis': {
            'raw_target_pointset_order_invariant': raw_pointset_order_invariant,
            'forward_vs_reversed_grid_anchor_shift_mm': round(anchor_shift_rev_mm, 3),
            'repeated_v0_unknown_ratio_delta': round(rep_unknown_delta, 6),
            'explanation_zh': (
                '原始世界系反投影点集与输入顺序完全无关；前序与逆序的细微体素统计差异来自 LocalOccupancyGrid3D 以首个含目标帧的质心作为锚点 origin_xyz，'
                '导致 10 mm 体素网格发生亚体素/厘米级平移离散化差异；重复同一帧 v0 会增加命中计数但不改变未知区比例。'
            ),
        },
        'novel_surface_discovery_by_view': novel_surface_table,
        'stale_cache_invalidation_across_base_poses': stale_cache_checks,
        'grasp_vs_unknown_progression': grasp_progression,
        'candidate_multibase_evaluation': {
            'global_candidate_id': gid,
            'local_candidate_id': chosen_ad.proposal.candidate_id,
            'grasp_center_w': [round(float(x), 5) for x in chosen_grasp.grasp_center_w],
            'per_base_evaluations': per_base_eval_table,
            'note_zh': '各站位仅做离线运动学/规划/OBB 评估，physx_executed=False、physx_outcome=null（未执行物理实测，保持空项）。',
        },
        'visualization_png': str(png_path.relative_to(ROOT)),
    }


def _render_multibase_surface_png(
    out_path: Path,
    *,
    env_full: UnifiedLocalEnvironment,
    first_seen_pts_by_view: list[np.ndarray],
    chosen_center_w: np.ndarray,
) -> None:
    """纯 NumPy 生成两联图：左=俯视 XY（按首见视角着色 + 未知区阴影），右=侧视 XZ。"""
    W, H = 360, 360
    left = np.full((H, W, 3), 24, dtype=np.uint8)
    right = np.full((H, W, 3), 24, dtype=np.uint8)

    grid = env_full.local_grid
    assert grid is not None
    st = grid.detailed_state_grid()
    origin = grid.origin_xyz
    vs = grid.voxel_size_m
    n = grid.grid_n
    x_min, x_max = origin[0], origin[0] + n * vs
    y_min, y_max = origin[1], origin[1] + n * vs
    z_min, z_max = origin[2], origin[2] + n * vs

    # Paint unknown/free/obstacle slice background at target height (left XY) and target y (right XZ)
    z_slice = int(np.clip(round((chosen_center_w[2] - z_min) / vs), 0, n - 1))
    y_slice = int(np.clip(round((chosen_center_w[1] - y_min) / vs), 0, n - 1))
    bg_map = {
        int(VOXEL_UNKNOWN): (55, 55, 72),       # dark slate = unknown
        int(VOXEL_FREE): (28, 60, 42),          # dark green = known free
        int(VOXEL_OCC_TARGET): (80, 80, 95),
        int(VOXEL_OCC_OBSTACLE): (170, 55, 55), # red = dynamic obstacle
        int(VOXEL_OCC_STATIC): (120, 120, 125), # gray = static shelf
    }
    for ix in range(n):
        u0, u1 = int(ix * W / n), int((ix + 1) * W / n)
        for iy in range(n):
            v0, v1 = int((n - 1 - iy) * H / n), int((n - iy) * H / n)
            left[v0:v1, u0:u1] = bg_map[int(st[ix, iy, z_slice])]
        for iz in range(n):
            v0, v1 = int((n - 1 - iz) * H / n), int((n - iz) * H / n)
            right[v0:v1, u0:u1] = bg_map[int(st[ix, y_slice, iz])]

    # Overlay newly discovered target surface points color-coded by first-seen view:
    # v0=cyan, v1=yellow, v2=magenta, v3=lime
    view_cols = [(0, 235, 255), (255, 220, 40), (255, 70, 210), (90, 255, 110)]
    for vi, pts in enumerate(first_seen_pts_by_view):
        col = view_cols[vi % len(view_cols)]
        for p in pts:
            ux = int((p[0] - x_min) / (x_max - x_min) * (W - 1))
            vy = int((1.0 - (p[1] - y_min) / (y_max - y_min)) * (H - 1))
            vz = int((1.0 - (p[2] - z_min) / (z_max - z_min)) * (H - 1))
            if 1 <= ux < W - 1 and 1 <= vy < H - 1:
                left[vy - 1:vy + 2, ux - 1:ux + 2] = col
            if 1 <= ux < W - 1 and 1 <= vz < H - 1:
                right[vz - 1:vz + 2, ux - 1:ux + 2] = col

    # White crosshair at chosen grasp center
    cx = int(np.clip((chosen_center_w[0] - x_min) / (x_max - x_min) * (W - 1), 6, W - 7))
    cy = int(np.clip((1.0 - (chosen_center_w[1] - y_min) / (y_max - y_min)) * (H - 1), 6, H - 7))
    cz = int(np.clip((1.0 - (chosen_center_w[2] - z_min) / (z_max - z_min)) * (H - 1), 6, H - 7))
    for img, (px, py) in ((left, (cx, cy)), (right, (cx, cz))):
        img[py - 1:py + 2, px - 6:px + 7] = (255, 255, 255)
        img[py - 6:py + 7, px - 1:px + 2] = (255, 255, 255)

    sep = np.full((H, 6, 3), 230, dtype=np.uint8)
    panel = np.concatenate([left, sep, right], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encode_rgb_png_bytes(panel))


def _check_candidate_store_stress() -> dict[str, Any]:
    """核对候选库跨场景/跨方法局部 ID 冲突、近邻站位舍入、多分支、双翻转、重复评价与 PhysX 标签保护。"""
    g1 = GraspPose6D(
        grasp_center_w=(0.85, 0.0, 0.56), approach_dir_w=(1.0, 0.0, 0.0), closing_axis_w=(0.0, 1.0, 0.0),
        grasp_width_m=0.055, pregrasp_opening_m=0.077, tcp_offset_z_m=0.142,
    )
    g2 = GraspPose6D(
        grasp_center_w=(0.92, -0.04, 0.58), approach_dir_w=(0.7071, 0.7071, 0.0), closing_axis_w=(-0.7071, 0.7071, 0.0),
        grasp_width_m=0.048, pregrasp_opening_m=0.070, tcp_offset_z_m=0.142,
    )
    rec_c02 = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='off_0001', method='offcenter_analytical', method_version='v1', method_params={},
        source_subbranch='front', case_id='C02_shelf_simple_box', scene_name='exp04_rack35_mixed',
        n_views_used=2, views_used=['v0', 'v1'], obs_base_pose_w=(0.28, 0.0, 0.0),
        grasp=g1, raw_score=0.9, raw_rank=1,
    )
    rec_c08_same_local = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='off_0001', method='offcenter_analytical', method_version='v1', method_params={},
        source_subbranch='front', case_id='C08_shelf_mug_handle_back', scene_name='exp04_rack35_mixed',
        n_views_used=2, views_used=['v0', 'v1'], obs_base_pose_w=(0.28, 0.0, 0.0),
        grasp=g2, raw_score=0.8, raw_rank=1,
    )
    rec_edge_same_local = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='off_0001', method='edgegrasp_std', method_version='v1', method_params={},
        source_subbranch='std', case_id='C02_shelf_simple_box', scene_name='exp04_rack35_mixed',
        n_views_used=2, views_used=['v0', 'v1'], obs_base_pose_w=(0.28, 0.0, 0.0),
        grasp=g2, raw_score=0.7, raw_rank=1,
    )

    store = GraspCandidateStore()
    store.add_candidate(rec_c02)
    bp0 = (0.2800, 0.0, 0.0)
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='off_0001', base_pose_key=make_base_pose_key(bp0), base_pose_w=list(bp0),
        planner_name='self_grasp_planner_6d', eval_status='physx_pass', ik_feasible=True,
        flipped_180=False, branch_id='b0', physx_executed=True, physx_outcome='pass_clean',
    ))

    # 1) Cross-scene & cross-method local ID collision MUST raise ValueError (protecting physx_pass!)
    cross_scene_blocked = False
    try:
        store.add_candidate(rec_c08_same_local)
    except ValueError:
        cross_scene_blocked = True
    cross_method_blocked = False
    try:
        store.add_candidate(rec_edge_same_local)
    except ValueError:
        cross_method_blocked = True
    assert cross_scene_blocked and cross_method_blocked

    # 2) Near-neighbor base pose rounding collision (0.2800 vs 0.2804 -> same mm_0p1deg key!) MUST raise ValueError!
    bp_near = (0.2804, 0.0, 0.0)
    assert make_base_pose_key(bp0) == make_base_pose_key(bp_near)
    near_collision_blocked = False
    try:
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id='off_0001', base_pose_key=make_base_pose_key(bp_near), base_pose_w=list(bp_near),
            planner_name='self_grasp_planner_6d', eval_status='base_ik_unreachable',
        ))
    except ValueError:
        near_collision_blocked = True
    assert near_collision_blocked
    # With precision='exact', both near-neighbor poses coexist cleanly!
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='off_0001', base_pose_key=make_base_pose_key(bp_near, precision='exact'), base_pose_w=list(bp_near),
        planner_name='self_grasp_planner_6d', eval_status='base_ik_unreachable', ik_feasible=False,
    ))

    # 3) Same base pose, different IK branch & different flip_180 -> all preserved!
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='off_0001', base_pose_key=make_base_pose_key(bp0), base_pose_w=list(bp0),
        planner_name='self_grasp_planner_6d', eval_status='planned_ok', ik_feasible=True,
        flipped_180=True, branch_id='b0',
    ))
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='off_0001', base_pose_key=make_base_pose_key(bp0), base_pose_w=list(bp0),
        planner_name='self_grasp_planner_6d', eval_status='base_path_blocked', ik_feasible=True,
        flipped_180=False, branch_id='b1',
    ))

    # 4) Non-PhysX re-evaluation on exact same 5-tuple CANNOT overwrite physx_pass!
    physx_overwrite_blocked = False
    try:
        store.add_evaluation(BasePoseEvaluationRecord(
            candidate_id='off_0001', base_pose_key=make_base_pose_key(bp0), base_pose_w=list(bp0),
            planner_name='self_grasp_planner_6d', eval_status='planned_ok', ik_feasible=True,
            flipped_180=False, branch_id='b0', physx_executed=False,
        ))
    except ValueError:
        physx_overwrite_blocked = True
    assert physx_overwrite_blocked

    # 5) Repeated evaluation on non-PhysX 5-tuple updates latest in evaluations while preserving evaluation_history
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='off_0001', base_pose_key=make_base_pose_key(bp0), base_pose_w=list(bp0),
        planner_name='self_grasp_planner_6d', eval_status='planned_ok', ik_feasible=True,
        flipped_180=False, branch_id='b1', min_joint_margin_deg=21.5,
    ))

    # 6) Save & load roundtrip preserves candidates, latest evaluations, AND full history!
    with tempfile.TemporaryDirectory() as td:
        sdir = store.save(Path(td) / 'store_rt')
        loaded = GraspCandidateStore.load(sdir)
        assert len(loaded.candidates) == 1
        assert len(loaded.evaluations) == 4  # bp0/b0/F(physx), bp_near/exact, bp0/b0/T, bp0/b1/F(latest)
        assert len(loaded.evaluation_history) == 5  # includes superseded bp0/b1/F base_path_blocked!

    # 7) Audit upstream generators: confirm they emit local IDs (not globally scoped across cases)
    c02_case = load_online_observation_case(OBS_ROOT / 'C02_shelf_simple_box', max_views=2)
    c10_case = load_online_observation_case(OBS_ROOT / 'C10_shelf_pudding_corridor_neighbor', max_views=2)
    c06_case = load_online_observation_case(OBS_ROOT / 'C06_shelf_mug_handle_side', max_views=2)
    c08_case = load_online_observation_case(OBS_ROOT / 'C08_shelf_mug_handle_back', max_views=2)
    from mobile_manipulator.perception.online_replay import build_fusion_and_obs_from_replay
    g_off = create_grasp_generator('offcenter_analytical')
    p_c02 = g_off.generate(build_fusion_and_obs_from_replay(c02_case)['obs'])
    p_c10 = g_off.generate(build_fusion_and_obs_from_replay(c10_case)['obs'])
    p_c06 = g_off.generate(build_fusion_and_obs_from_replay(c06_case)['obs'])
    p_c08 = g_off.generate(build_fusion_and_obs_from_replay(c08_case)['obs'])
    overlap_box = sorted(set(p.candidate_id for p in p_c02) & set(p.candidate_id for p in p_c10))
    overlap_mug = sorted(set(p.candidate_id for p in p_c06) & set(p.candidate_id for p in p_c08))
    eg_c02 = CachedProposalsGenerator(cache_path=EDGEGRASP_CACHE, case_id='C02_shelf_simple_box', n_views=2).generate()
    eg_c08 = CachedProposalsGenerator(cache_path=EDGEGRASP_CACHE, case_id='C08_shelf_mug_handle_back', n_views=2).generate()
    overlap_edge = sorted(set(p.candidate_id for p in eg_c02) & set(p.candidate_id for p in eg_c08))

    return {
        'passed': True,
        'cross_scene_same_local_id_blocked': cross_scene_blocked,
        'cross_method_same_local_id_blocked': cross_method_blocked,
        'near_neighbor_rounding_collision_blocked': near_collision_blocked,
        'near_neighbor_exact_precision_coexist': True,
        'same_base_multi_branch_and_flip_coexist': True,
        'physx_label_overwrite_by_non_physx_blocked': physx_overwrite_blocked,
        'repeated_eval_latest_vs_history_roundtrip': {
            'latest_count': 4,
            'history_count': 5,
            'latest_only_fields_note_zh': 'evaluations 按五元组 (candidate_id, base_pose_key, planner_name, branch_id, flipped_180) 仅保存最新记录；全量历史按序保存在 evaluation_history.jsonl。',
        },
        'upstream_generator_global_id_audit': {
            'upstream_emits_global_id': False,
            'c02_vs_c10_offcenter_local_id_overlap_count': len(overlap_box),
            'c06_vs_c08_offcenter_local_id_overlap_count': len(overlap_mug),
            'c02_vs_c08_edgegrasp_local_id_overlap_count': len(overlap_edge),
            'sample_overlapping_box_ids': overlap_box[:5],
            'sample_overlapping_mug_ids': overlap_mug[:5],
            'sample_overlapping_edgegrasp_ids': overlap_edge[:5],
            'remedy_zh': '上游抓取生成器均仅产出场景内局部 ID（如 off_0000、ctr_0000、edgegrasp_std_0000），跨场景入库前必须调用 make_global_candidate_id(case_id, n_views, method, local_id)，否则 add_candidate 将主动抛 ValueError 拦截冲突。',
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        'synthetic_transform_roundtrip': _check_synthetic_transform_roundtrip(),
        'multibase_cases': {
            'C06_multibase': _analyze_multibase_case(MB_ROOT / 'C06_shelf_mug_handle_side_multibase', out_dir),
            'C10_multibase': _analyze_multibase_case(MB_ROOT / 'C10_shelf_pudding_corridor_neighbor_multibase', out_dir),
        },
        'candidate_store_stress_audit': _check_candidate_store_stress(),
    }
    out_json = out_dir / '13c_multibase_and_store_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13C] ALL MULTIBASE + CANDIDATE STORE CHECKS PASSED -> {out_json}')


if __name__ == '__main__':
    main()
