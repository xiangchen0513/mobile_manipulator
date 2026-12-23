"""M2B 离线事后评测工具与单帧原始观测缓存 I/O（纯 CPU，严禁在线决策模块导入）。

职责分离：
1. 本模块仅用于离线事后真值评测（独立任务可行性判定、候选离线真值复核、规划前后 Recall@K、
   估计误差与候选级 L2/L3/L4 拒绝分解统计）以及单帧原始观测缓存保存/读取（供 M2B-2/M2B-3 离线复用）。
2. 在线感知/规划模块 observed_grasp_candidates.py 绝不导入本模块，维持文件级零真值泄漏隔离。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from mobile_manipulator.contracts.gripper_geometry import (
    LINK6_COLLIDER_CENTER,
    LINK6_COLLIDER_HALF,
)
from mobile_manipulator.contracts.math_utils import pose_matrix
from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
from mobile_manipulator.grasping.observed_pipeline import (
    EvaluatedCandidate,
    _make_grasp_from_angles,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.geometry_fit import compute_local_effective_grasp_width
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)


def offline_gt_verify_candidate(
    cand: EvaluatedCandidate,
    *,
    gt_validator: UsdCollisionValidator,
    planner: GraspPlanner6D,
    q_home: np.ndarray,
    base_pose: tuple[float, float, float],
    gt_scene_poses: dict[str, np.ndarray],
    gt_target_spec,
    gt_target_pos: np.ndarray,
    gt_target_quat: np.ndarray,
) -> tuple[bool, str]:
    """严格离线事后真值复核（与在线共用同一有限指长局部有效夹持宽度定义）：
    检验候选抓取在真实物体姿态/尺寸与完整真实 USD 场景下是否对齐目标、预开口充足、掌部无推挤且 L1-L4 可行。
    """
    grasp = cand.grasp
    gc = np.asarray(grasp.grasp_center_w, dtype=np.float64)
    # 1) 抓取中心必须与真实物体对齐（水平偏差 <= 22 mm，高度落在物体真实高度范围内）
    xy_err = float(np.linalg.norm(gc[:2] - gt_target_pos[:2]))
    z_lo = float(gt_target_pos[2]) - gt_target_spec.half_height + 0.008
    z_hi = float(gt_target_pos[2]) + gt_target_spec.half_height - 0.005
    if xy_err > 0.022 or not (z_lo <= gc[2] <= z_hi):
        return False, f'gt_center_misaligned(xy={xy_err*1000:.1f}mm,z={gc[2]:.3f}m)'

    # 2) 使用与在线候选生成完全一致的有限指长局部有效夹持宽度定义，核查真实夹持截面与预开口
    T_gt = pose_matrix(gt_target_pos, gt_target_quat)
    R_w = grasp.rotation_matrix(flip_180=False)
    eef_w = grasp.eef_position_w()
    w_span, w_sym, _w_full3d, has_contact = compute_local_effective_grasp_width(
        gt_target_spec.shape,
        gt_target_pos,
        T_gt[:3, :3],
        gt_target_spec.size,
        eef_w,
        R_w,
        pregrasp_backoff_m=grasp.pregrasp_backoff_m,
    )
    if not has_contact:
        return False, 'gt_no_finger_contact_slice'
    if grasp.resolved_pregrasp_opening_m() < w_sym + 0.006:
        return False, (
            f'gt_preopen_too_tight(open={grasp.resolved_pregrasp_opening_m()*1000:.1f}mm,'
            f'true_local_sym_w={w_sym*1000:.1f}mm,span={w_span*1000:.1f}mm)'
        )

    # 3) 真实掌部 vs 真实目标 OBB 不应严重推挤（>= -4 mm），严格按规划翻转分支校验：
    #    - 若候选已有在线规划解，锁定为 cand.plan.flipped_180，确保离线复核与在线选中的腕部/D435 朝向完全一致；
    #    - 若为离线参考扫描（无预设规划解），在 (False, True) 中筛选掌部净空达标的翻转分支并传递给规划器。
    gt_t_shape = [s for s in gt_validator.scene_shapes if s['path'].startswith(gt_target_spec.prim_path)][0]
    gt_t_box = world_box(gt_t_shape, gt_scene_poses)
    if cand.plan is not None and cand.plan.q_grasp is not None:
        check_flips: tuple[bool, ...] = (bool(cand.plan.flipped_180),)
    else:
        check_flips = (False, True)

    gt_allowed_flips = []
    for fl in check_flips:
        R_fl = grasp.rotation_matrix(flip_180=fl)
        palm_box = (eef_w + R_fl @ LINK6_COLLIDER_CENTER, R_fl, LINK6_COLLIDER_HALF)
        if _fast_box_separation(palm_box, gt_t_box) >= -0.004:
            gt_allowed_flips.append(fl)
    if not gt_allowed_flips:
        return False, 'gt_palm_shove'

    # 4) 真实完整 USD 场景（含所有真值障碍物）L1-L4 碰撞与运动学复核（限定在已通过掌部校验的翻转分支内）
    plan_gt = planner.plan(
        q_home, grasp, base_pose,
        validator=gt_validator,
        scene_body_poses=gt_scene_poses,
        target_prim_prefix=gt_target_spec.prim_path,
        target_object_spec=gt_target_spec,
        target_world_pose=T_gt,
        early_exit=True,
        allowed_flips=tuple(gt_allowed_flips),
    )
    return bool(plan_gt.valid), plan_gt.reason


def check_task_offline_gt_feasible(
    *,
    gt_target_spec,
    gt_target_pos: np.ndarray,
    gt_target_quat: np.ndarray,
    gt_validator: UsdCollisionValidator,
    gt_scene_poses: dict[str, np.ndarray],
    planner: GraspPlanner6D,
    rm4d: ComfortRM4D,
    q_home: np.ndarray,
    base_pose: tuple[float, float, float],
    retract_mode: str = 'vertical',
    table_height_m: float = 0.50,
    shelf_front_edge_x: float = 0.90,
    stop_on_first: bool = False,
) -> tuple[bool, int]:
    """独立的离线真值参考任务可行性判断（彻底替代硬编码 offline_task_gt_feasible=True）。

    基于物体真实位姿与真实几何（仅在离线评测阶段调用），在当前站位与场景约束下扫描
    多倾角/多方位/多高度参考抓取集，并用真实完整 USD 碰撞体做 L1-L4 规划校验，返回
    (任务是否存在真实可行抓取, 参考可行抓取数量)。
    """
    T_gt = pose_matrix(gt_target_pos, gt_target_quat)
    yaw_gt = math.atan2(float(T_gt[1, 0]), float(T_gt[0, 0]))
    gt_est = SingleViewGeometryEstimate(
        valid=True,
        failure_reason='offline_gt_reference',
        est_shape=gt_target_spec.shape,
        est_center_w=(float(gt_target_pos[0]), float(gt_target_pos[1]), float(gt_target_pos[2])),
        est_size_xyz=tuple(float(v) for v in gt_target_spec.size),
        est_yaw_rad=float(yaw_gt),
        center_uncertainty_m=0.0,
        width_uncertainty_m=0.0,
    )

    h = float(gt_target_spec.size[2])
    top_z = table_height_m + h
    z_upper = float(np.clip(top_z - 0.028, table_height_m + 0.048, top_z - 0.014))
    z_mid = float(np.clip(table_height_m + 0.58 * h, table_height_m + 0.048, top_z - 0.016))
    z_levels = [z_upper] if abs(z_upper - z_mid) < 0.010 else [z_upper, z_mid]

    pitches = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
    azimuths = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
    bx = np.array([[float(base_pose[0])]], dtype=np.float64)
    by = np.array([[float(base_pose[1])]], dtype=np.float64)
    byaw = float(base_pose[2])

    # 先按 RM4D 快速过滤掉完全不可达方向，再逐个精确真值复核
    scored_grasps = []
    for p_deg in pitches:
        az_list = (0.0,) if p_deg == 0.0 else azimuths
        for a_deg in az_list:
            for gz in z_levels:
                built = _make_grasp_from_angles(
                    gt_est, p_deg, a_deg, gz,
                    retract_mode=retract_mode,
                    shelf_front_edge_x=shelf_front_edge_x,
                    table_height_m=table_height_m,
                )
                if built is None:
                    continue
                grasp, roll_deg, _ = built
                l1_ok, _ = planner.check_geometry_applicable(grasp)
                if not l1_ok:
                    continue
                rm_s = float(rm4d.query_base_scores(
                    np.asarray(grasp.grasp_center_w),
                    np.asarray(grasp.approach_dir_w),
                    bx, by, base_yaw=byaw, mode='comfort',
                )[0, 0])
                if rm_s <= 0.02:
                    continue
                scored_grasps.append((rm_s, grasp, p_deg, a_deg, roll_deg))

    scored_grasps.sort(key=lambda x: -x[0])
    n_feasible = 0
    for _rm_s, grasp, p_deg, a_deg, roll_deg in scored_grasps[:40]:
        dummy_cand = EvaluatedCandidate(
            candidate_id='gt_ref',
            grasp=grasp,
            pitch_deg=p_deg,
            azimuth_deg=a_deg,
            roll_deg=roll_deg,
            features={},
            l1_ok=True,
            l1_reason='ok',
        )
        ok, _ = offline_gt_verify_candidate(
            dummy_cand,
            gt_validator=gt_validator,
            planner=planner,
            q_home=q_home,
            base_pose=base_pose,
            gt_scene_poses=gt_scene_poses,
            gt_target_spec=gt_target_spec,
            gt_target_pos=gt_target_pos,
            gt_target_quat=gt_target_quat,
        )
        if ok:
            n_feasible += 1
            if stop_on_first:
                return True, n_feasible
    return (n_feasible > 0), n_feasible


def compute_estimation_errors(est, gt_spec, gt_pos: np.ndarray, gt_quat: np.ndarray) -> dict:
    if not est.valid or est.est_center_w is None or est.est_size_xyz is None:
        return dict(center_err_mm=None, xy_err_mm=None, z_err_mm=None, width_err_mm=None, height_err_mm=None)
    ec = np.asarray(est.est_center_w, dtype=np.float64)
    c_err = float(np.linalg.norm(ec - gt_pos) * 1000.0)
    xy_err = float(np.linalg.norm(ec[:2] - gt_pos[:2]) * 1000.0)
    z_err = float(abs(ec[2] - gt_pos[2]) * 1000.0)
    if gt_spec.shape == 'cuboid':
        gt_min_w = min(float(gt_spec.size[0]), float(gt_spec.size[1]))
        est_min_w = min(float(est.est_size_xyz[0]), float(est.est_size_xyz[1]))
        w_err = abs(est_min_w - gt_min_w) * 1000.0
    else:
        w_err = abs(float(est.est_size_xyz[0]) - float(gt_spec.size[0])) * 1000.0
    h_err = abs(float(est.est_size_xyz[2]) - float(gt_spec.size[2])) * 1000.0
    return dict(
        center_err_mm=round(c_err, 2),
        xy_err_mm=round(xy_err, 2),
        z_err_mm=round(z_err, 2),
        width_err_mm=round(w_err, 2),
        height_err_mm=round(h_err, 2),
    )


def aggregate_m2b_metrics(rows: list[dict]) -> dict:
    """汇总 M2B 任务级与候选级指标（严格区分任务级 vs 候选级拒绝统计、规划前后 Recall@K）。"""
    n = len(rows)
    if n == 0:
        return dict(n=0)
    unique_tasks = len({r['task_id'] for r in rows})
    est_valid = sum(int(bool(r['estimate']['valid'])) for r in rows)
    gen_cov = sum(int(r['candidate_generated']) for r in rows)
    plan_cov = sum(int(r['online_planning_has_solution']) for r in rows)
    tot_planned = sum(int(r['num_planned']) for r in rows)
    tot_plan_feas = sum(int(r['num_planning_feasible']) for r in rows)
    tot_l2_rej = sum(int(r.get('num_l2_ik_rejected', 0)) for r in rows)
    tot_l3_rej = sum(int(r.get('num_l3_collision_rejected', 0)) for r in rows)
    tot_l4_rej = sum(int(r.get('num_l4_collision_rejected', 0)) for r in rows)
    executed = sum(int(r['executed']) for r in rows)
    phys_pass = sum(int(r['physical_grasp_success'] is True) for r in rows)
    task_plan_col_rej = sum(int(r['planning_collision_rejected']) for r in rows)
    phys_col = sum(int(r['physical_collision'] is True) for r in rows)

    c_errs = [r['estimation_errors']['center_err_mm'] for r in rows if r['estimation_errors']['center_err_mm'] is not None]
    w_errs = [r['estimation_errors']['width_err_mm'] for r in rows if r['estimation_errors']['width_err_mm'] is not None]

    gt_feas_rows = [r for r in rows if r['offline_task_gt_feasible']]
    n_gtf = len(gt_feas_rows)

    def _r_rate(key: str) -> float | None:
        if n_gtf == 0:
            return None
        return round(sum(int(bool(r.get(key, False))) for r in gt_feas_rows) / n_gtf, 4)

    timing_keys = ('backproject_ms', 'geometry_fit_ms', 'obstacle_cluster_ms', 'coarse_refine_vis_ms', 'online_planning_ms', 'total_ms')
    timings_summary = {}
    for tk in timing_keys:
        vals = [r['timings_ms'][tk] for r in rows if tk in r['timings_ms']]
        if vals:
            timings_summary[tk] = dict(
                mean=round(float(np.mean(vals)), 2),
                p95=round(float(np.percentile(vals, 95)), 2),
            )

    return dict(
        n=n,
        unique_task_count=unique_tasks,
        estimate_valid_count=est_valid,
        estimate_valid_rate=round(est_valid / n, 4),
        candidate_gen_coverage=f'{gen_cov}/{n}',
        candidate_gen_coverage_rate=round(gen_cov / n, 4),
        trial_planning_coverage=f'{plan_cov}/{n}',
        trial_planning_coverage_rate=round(plan_cov / n, 4),
        candidate_planning_pass_rate=round(tot_plan_feas / max(1, tot_planned), 4),
        candidates_feasible_over_planned=f'{tot_plan_feas}/{tot_planned}',
        candidate_rejection_breakdown=dict(
            l2_ik_rejected=tot_l2_rej,
            l3_collision_rejected=tot_l3_rej,
            l4_collision_rejected=tot_l4_rej,
            total_collision_rejected=tot_l3_rej + tot_l4_rej,
        ),
        offline_gt_feasible_task_trials=n_gtf,
        pre_plan_recall_at_1=_r_rate('offline_gt_pre_plan_recall_at_1'),
        pre_plan_recall_at_3=_r_rate('offline_gt_pre_plan_recall_at_3'),
        pre_plan_recall_at_5=_r_rate('offline_gt_pre_plan_recall_at_5'),
        post_plan_recall_at_1=_r_rate('offline_gt_recall_at_1'),
        post_plan_recall_at_3=_r_rate('offline_gt_recall_at_3'),
        post_plan_recall_at_5=_r_rate('offline_gt_recall_at_5'),
        recall_at_budget=_r_rate('offline_gt_recall_at_budget'),
        # 向后兼容别名（明确指向规划后重排序离线几何复核结果）
        feasible_task_recall_at_1=_r_rate('offline_gt_recall_at_1'),
        feasible_task_recall_at_3=_r_rate('offline_gt_recall_at_3'),
        feasible_task_recall_at_5=_r_rate('offline_gt_recall_at_5'),
        executed_count=executed,
        physical_success_count=phys_pass,
        top1_end_to_end_physical_success_rate=round(phys_pass / n, 4),
        conditional_execution_success_rate=round(phys_pass / executed, 4) if executed > 0 else None,
        task_level_planning_collision_rejected_count=task_plan_col_rej,
        planning_collision_rejected_count=task_plan_col_rej,
        physical_collision_count=phys_col,
        center_err_mean_mm=round(float(np.mean(c_errs)), 2) if c_errs else None,
        center_err_median_mm=round(float(np.median(c_errs)), 2) if c_errs else None,
        width_err_mean_mm=round(float(np.mean(w_errs)), 2) if w_errs else None,
        width_err_median_mm=round(float(np.median(w_errs)), 2) if w_errs else None,
        cpu_timings_ms=timings_summary,
    )


def save_obs_cache_item(
    cache_dir: Path,
    *,
    trial_meta: dict,
    frame,
    target_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    q_view_actual: np.ndarray,
    q_start_canon: np.ndarray,
    base_pose: tuple[float, float, float],
    gt_target_pos: np.ndarray,
    gt_target_quat: np.ndarray,
    gt_scene_poses: dict[str, np.ndarray],
) -> Path:
    """保存单帧原始 RGB-D、理想实例掩膜、相机内外参、关节状态及离线真值场景位姿，供 M2B-2/M2B-3 纯 CPU 离线复用。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    trial_name = str(trial_meta['trial_name'])
    npz_path = cache_dir / f'{trial_name}.npz'

    body_names = sorted(gt_scene_poses.keys())
    body_mats = np.stack([np.asarray(gt_scene_poses[k], dtype=np.float64) for k in body_names], axis=0)
    rgb = np.asarray(frame.rgb, dtype=np.uint8) if getattr(frame, 'rgb', None) is not None else np.zeros((0, 0, 3), dtype=np.uint8)

    np.savez_compressed(
        npz_path,
        rgb=rgb,
        depth_m=np.asarray(frame.depth_m, dtype=np.float32),
        valid_depth=np.asarray(frame.valid_depth, dtype=bool),
        target_mask=np.asarray(target_mask, dtype=bool),
        obstacle_mask=np.asarray(obstacle_mask, dtype=bool),
        K=np.asarray(frame.K, dtype=np.float64),
        T_world_optical=np.asarray(frame.T_world_optical, dtype=np.float64),
        q_view_actual=np.asarray(q_view_actual, dtype=np.float64),
        q_start_canon=np.asarray(q_start_canon, dtype=np.float64),
        base_pose=np.asarray(base_pose, dtype=np.float64),
        gt_target_pos=np.asarray(gt_target_pos, dtype=np.float64),
        gt_target_quat=np.asarray(gt_target_quat, dtype=np.float64),
        gt_scene_body_names=np.asarray(body_names, dtype=str),
        gt_scene_body_poses=body_mats,
    )

    manifest_path = cache_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'items': {}}
    entry = dict(trial_meta)
    entry['npz_file'] = npz_path.name
    manifest['items'][trial_name] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return npz_path


def load_obs_cache(cache_dir: Path) -> list[dict]:
    """加载单帧原始观测缓存，返回可直接喂给在线管线与离线真值复核的记录列表。"""
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / 'manifest.json').read_text(encoding='utf-8'))
    items: list[dict] = []
    for trial_name, meta in manifest['items'].items():
        data = np.load(cache_dir / meta['npz_file'], allow_pickle=False)
        frame = SimpleNamespace(
            rgb=data['rgb'],
            depth_m=data['depth_m'].astype(np.float32),
            valid_depth=data['valid_depth'].astype(bool),
            K=data['K'].astype(np.float64),
            T_world_optical=data['T_world_optical'].astype(np.float64),
        )
        names = [str(x) for x in data['gt_scene_body_names'].tolist()]
        mats = data['gt_scene_body_poses'].astype(np.float64)
        gt_scene_poses = {k: mats[i] for i, k in enumerate(names)}
        items.append(dict(
            meta=dict(meta),
            frame=frame,
            target_mask=data['target_mask'].astype(bool),
            obstacle_mask=data['obstacle_mask'].astype(bool),
            q_view_actual=data['q_view_actual'].astype(np.float64),
            q_start_canon=data['q_start_canon'].astype(np.float64),
            base_pose=tuple(float(v) for v in data['base_pose'].tolist()),
            gt_target_pos=data['gt_target_pos'].astype(np.float64),
            gt_target_quat=data['gt_target_quat'].astype(np.float64),
            gt_scene_poses=gt_scene_poses,
        ))
    return items
