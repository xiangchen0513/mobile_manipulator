"""任务 2B 平台适配验证：验证“前向工作空间锥预掩膜（Pre-NMS）”对 VGN 预训练模型在受限货架与马克杯上的提升。

科学动机（来自 task2b_vgn_failure_attribution.json 的实测证据）：
- VGN 上游原仓 `select(max_filter_size=4)` 在 30×30×30 mm 立方体内做无方向区分的 3D NMS；
- 因原模型在桌面 360° 俯视数据上训练，导致 53.6% 的 NMS 峰值来自货架背面 (`|az|>90°`)、27.4% 来自陡俯视 (`pitch<35°`)，
  将 1–2 cm 旁原本高分 (`qual>=0.50`) 的 26%–49% 前向斜/侧抓体素全部压制。
- 本脚本严格保持上游 `third_party/vgn/` 代码与权重零修改、零 3D 真值输入：
  仅在 `predict() + process()` 之后、`select()` 之前，根据机器人已知朝向 `+X` 施加纯物理前向工作空间掩膜
  （`|az| <= 70°` 且 `pitch >= 35°`，开放桌面放宽 `pitch >= 30°`），检验原封不动的 VGN 权重经此平台适配后
  在 `Self` 与 `cuRobo` 下能否于 `C01–C10`（特别是货架正例 `C02/C04/C09` 与异形马克杯 `C05–C08`）产出安全可行解。
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as SciRot

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.compound_geom_eval import evaluate_candidate_compound_geom
from mobile_manipulator.perception.grasp_interface import (
    GraspCandidateProposal,
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
    evaluate_proposals_four_stages,
)
from mobile_manipulator.perception.observation_replay import (
    build_fusion_and_obs_from_replay,
    load_offline_gt_case,
    load_online_observation_case,
)
from mobile_manipulator.perception.vgn_grasp_generator import (
    DEFAULT_VGN_WEIGHTS_PATH,
    VGNPretrainedGraspGenerator,
    build_tsdf_from_saved_views,
)
from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
from mobile_manipulator.planning.curobo_xarm6_model import assert_project_local_curobo
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('ComfortRM4D .npz not found')
    return cands[0]


def _eval_v2(grasp, flipped_180: bool, offline_gt, sc_cfg) -> dict[str, Any]:
    gt_target_spec = sc_cfg.spec(offline_gt.target_object)
    static_boxes = sc_cfg.static_box_specs()
    gt_neighbors = [
        (
            sc_cfg.spec(nm),
            np.asarray(ninfo['pos_w'], dtype=np.float64),
            np.asarray(ninfo['quat_wxyz'], dtype=np.float64),
        )
        for nm, ninfo in offline_gt.neighbor_objects.items()
    ]
    v2r = evaluate_candidate_compound_geom(
        grasp,
        target_spec=gt_target_spec,
        target_pos_w=offline_gt.gt_target_pos,
        target_quat_wxyz=offline_gt.gt_target_quat,
        neighbor_specs_and_poses=gt_neighbors,
        static_box_specs=static_boxes,
        flipped_180=bool(flipped_180),
    )
    return dict(
        ok=bool(v2r.geom_eval_v2_ok),
        reasons=list(v2r.geom_eval_v2_reasons),
        f_target_mm=v2r.finger_vs_target_approach_clearance_mm,
        p_target_mm=v2r.palm_vs_target_clearance_mm,
        f_neigh_mm=v2r.finger_vs_neighbor_approach_clearance_mm,
        ext_neigh_mm=v2r.held_extract_neighbor_clearance_mm,
        ext_shelf_mm=v2r.held_extract_shelf_clearance_mm,
    )


def infer_vgn_front_cone_adapted(
    vgn_gen: VGNPretrainedGraspGenerator,
    views,
    obs,
    *,
    base_yaw_rad: float,
    qual_threshold: float = 0.50,
    max_width_m: float = 0.080,
    min_pitch_deg: float = 35.0,
    max_abs_az_deg: float = 70.0,
    nms_filter_size: int = 4,
    min_target_corridor_pts: int = 5,
    max_target_dist_m: float = 0.035,
) -> dict[str, Any]:
    """保持上游 VGN predict+process 完全不变，在 select(NMS) 之前施加纯在线机器人前向工作空间掩膜。"""
    tsdf_grid, origin_w, tsdf_meta = build_tsdf_from_saved_views(
        views, obs.target_points_w, obs.floor_z_m,
        tsdf_size_m=0.30, resolution=40, table_height_in_tsdf_m=0.05,
        use_open3d_if_available=False,
    )
    voxel_size = 0.30 / 40.0
    t0 = time.perf_counter()
    qv_raw, rv_raw, wv_raw = vgn_gen._vgn_detection.predict(tsdf_grid, vgn_gen.net, vgn_gen.device)
    qv_proc, rv_proc, wv_proc = vgn_gen._vgn_detection.process(
        tsdf_grid, qv_raw.copy(), rv_raw, wv_raw,
        gaussian_filter_sigma=1.0,
        min_width=0.010 / voxel_size,
        max_width=max_width_m / voxel_size,
    )

    # 向量化计算每个高分体素的接近向量（由四元数旋转矩阵第 3 列 z_axis = [2(xz+wy), 2(yz-wx), 1-2(x²+y²)]）
    # SciPy/VGN 四元数为 xyzw
    qx, qy, qz, qw = rv_proc[0], rv_proc[1], rv_proc[2], rv_proc[3]
    ax = 2.0 * (qx * qz + qw * qy)
    ay = 2.0 * (qy * qz - qw * qx)
    az = 1.0 - 2.0 * (qx * qx + qy * qy)
    # 转为机器人基座朝向系下的水平方位角与俯仰角
    cb, sb = math.cos(base_yaw_rad), math.sin(base_yaw_rad)
    ax_b = cb * ax + sb * ay
    ay_b = -sb * ax + cb * ay
    pitch_deg = np.rad2deg(np.arccos(np.clip(-az, -1.0, 1.0)))
    az_deg = np.rad2deg(np.arctan2(ay_b, ax_b))

    front_mask = (pitch_deg >= float(min_pitch_deg)) & (np.abs(az_deg) <= float(max_abs_az_deg))
    qv_masked = np.where(front_mask, qv_proc, 0.0).astype(np.float32)

    grasps_vox, scores = vgn_gen._vgn_detection.select(
        qv_masked.copy(), rv_proc, wv_proc,
        threshold=float(qual_threshold),
        max_filter_size=int(nms_filter_size),
    )
    infer_ms = (time.perf_counter() - t0) * 1000.0

    # 按模型原生质量分降序（不做随机打乱）
    order = np.argsort(-np.asarray(scores, dtype=np.float64)) if len(scores) > 0 else np.array([], dtype=np.int64)
    t_pts = np.asarray(obs.target_points_w, dtype=np.float64).reshape(-1, 3) if obs.target_points_w is not None else np.empty((0, 3))
    o_pts = np.asarray(obs.obstacle_points_w, dtype=np.float64).reshape(-1, 3) if obs.obstacle_points_w is not None else np.empty((0, 3))

    raw_props: list[GraspCandidateProposal] = []
    tgt_props: list[GraspCandidateProposal] = []
    for rank_i, idx in enumerate(order):
        g_m = vgn_gen._vgn_grasp.from_voxel_coordinates(grasps_vox[int(idx)], voxel_size)
        sc = float(scores[int(idx)])
        R_g = g_m.pose.rotation.as_matrix().astype(np.float64)
        p_origin_w = origin_w + g_m.pose.translation.astype(np.float64)
        app_w = R_g[:, 2]
        cls_w = R_g[:, 1]
        w_m = float(g_m.width)
        # 夹持中心用于目标点云关联（与 vgn_grasp_generator.py 完全一致）
        gc_w = p_origin_w + app_w * 0.038

        # 目标点云关联
        in_tgt = False
        t_cor = 0
        o_cor = 0
        t_dist = 999.0
        if len(t_pts) > 0:
            rel_t = (t_pts - gc_w[None, :]) @ R_g
            in_cor = (np.abs(rel_t[:, 0]) <= 0.025) & (np.abs(rel_t[:, 1]) <= 0.5 * w_m + 0.015) & (np.abs(rel_t[:, 2]) <= 0.035)
            t_cor = int(in_cor.sum())
            t_dist = float(np.min(np.linalg.norm(t_pts - gc_w[None, :], axis=1)))
        if len(o_pts) > 0:
            rel_o = (o_pts - gc_w[None, :]) @ R_g
            o_cor = int(((np.abs(rel_o[:, 0]) <= 0.025) & (np.abs(rel_o[:, 1]) <= 0.5 * w_m + 0.015) & (np.abs(rel_o[:, 2]) <= 0.035)).sum())
        if t_cor >= min_target_corridor_pts and t_dist <= max_target_dist_m and t_cor >= o_cor:
            in_tgt = True

        prop = GraspCandidateProposal(
            candidate_id=f'vgnfc_{rank_i:04d}',
            source_method='vgn_front_cone_adapted',
            grasp_center=tuple(float(x) for x in p_origin_w),
            approach_dir=tuple(float(x) for x in app_w),
            closing_dir=tuple(float(x) for x in cls_w),
            predicted_width_m=w_m,
            frame_id='world',
            units='m',
            rotation_matrix_3x3=tuple(tuple(float(v) for v in row) for row in R_g),
            raw_quality_score=sc,
            gripper_convention='vgn_giga_panda',
            metadata=dict(
                vgn_raw_rank=rank_i,
                target_corridor_pts=t_cor,
                obstacle_corridor_pts=o_cor,
                target_dist_mm=round(t_dist * 1000.0, 2),
                pre_nms_front_cone=dict(min_pitch_deg=min_pitch_deg, max_abs_az_deg=max_abs_az_deg),
            ),
        )
        raw_props.append(prop)
        if in_tgt:
            tgt_props.append(prop)

    return dict(
        tsdf_meta=tsdf_meta,
        infer_ms=round(infer_ms, 2),
        n_raw=len(raw_props),
        n_tgt=len(tgt_props),
        raw_proposals=raw_props,
        target_proposals=tgt_props,
    )


def main() -> int:
    t_all = time.perf_counter()
    curobo_file, curobo_ver = assert_project_local_curobo()
    dataset_dir = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
    out_dir = ROOT / 'generated/experiments/exp05_vgn'
    out_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir() and (p / 'online_meta.json').exists())
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))
    adapter = GripperFrameAdapter()
    vgn_gen = VGNPretrainedGraspGenerator(weights_path=DEFAULT_VGN_WEIGHTS_PATH, device='cuda', qual_threshold=0.50, max_width_m=0.080)
    cu_planner = CuRoboGraspPlanner(limit_mode='comfort', collision_sphere_buffer=0.002)

    print('=' * 96, flush=True)
    print('Task 2B Platform Adaptation: VGN Pretrained + Pure-Online Front-Hemisphere Pre-NMS Mask', flush=True)
    print(f'cuRobo={curobo_file} ({curobo_ver}) | K=16 | Self vs cuRobo', flush=True)
    print('=' * 96, flush=True)

    summary_rows: list[dict[str, Any]] = []
    saved_trajs: list[dict[str, Any]] = []

    for mode_label, n_views in (('1v', 1), ('2v', 2)):
        print(f'\n--- Mode: {mode_label} ---', flush=True)
        for cdir in case_dirs:
            cid = cdir.name
            online_case = load_online_observation_case(cdir, max_views=n_views)
            built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
            obs_vgn = replace(built['obs'], est_geometry=None)
            val = built['online_validator']
            gt = load_offline_gt_case(cdir)
            sc_cfg = get_scene_cfg(online_case.scene_name)
            self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
            held_spec, T_held_w, held_meta = build_online_held_proxy_from_points(
                obs_vgn.target_points_w, floor_z_m=online_case.floor_z_m,
            )

            min_p = 30.0 if 'table' in cid else 35.0
            res_fc = infer_vgn_front_cone_adapted(
                vgn_gen, online_case.views, obs_vgn,
                base_yaw_rad=float(online_case.base_pose_w[2]),
                qual_threshold=0.50, max_width_m=0.080,
                min_pitch_deg=min_p, max_abs_az_deg=70.0,
                nms_filter_size=4,
            )

            # 1) Self planner (四阶段，K=16，无 RM4D 过滤，保持 VGN 原质量分降序)
            ev_self = evaluate_proposals_four_stages(
                res_fc['target_proposals'],
                obs_vgn,
                adapter=adapter,
                planner=self_planner,
                validator=val,
                q_plan_start=online_case.q_start_canon,
                k_plan_budget=16,
                rm4d=None,
                rm4d_min_threshold=None,
                use_method_raw_score_order=True,
                enable_online_gripper_target_check=True,
                require_held_object_check=True,
                check_closing_sweep=True,
            )
            self_feas_list = list(ev_self.planned_feasible)
            self_feas_map = {it.adapted.proposal.candidate_id: it for it in self_feas_list}
            self_v2_ok = 0
            self_top_info = None
            for it in self_feas_list:
                v2d = _eval_v2(it.adapted.grasp, bool(it.plan.flipped_180), gt, sc_cfg)
                if v2d['ok']:
                    self_v2_ok += 1
                if self_top_info is None:
                    app = np.asarray(it.adapted.grasp.approach_dir_w)
                    p_d = math.degrees(math.acos(float(np.clip(-app[2], -1.0, 1.0))))
                    a_d = math.degrees(math.atan2(float(app[1]), float(app[0])))
                    self_top_info = dict(
                        cid=it.adapted.proposal.candidate_id,
                        score=round(float(it.adapted.proposal.raw_quality_score or 0.0), 4),
                        pitch_deg=round(p_d, 1), az_deg=round(a_d, 1),
                        width_mm=round(it.adapted.grasp.grasp_width_m * 1000.0, 1),
                        v2_ok=v2d['ok'], v2_reasons=v2d['reasons'],
                    )

            # 2) cuRobo planner（对通过 Stage 2 的前 6 个候选测试 cuRobo 完整 5 段 + 独立 OBB 审计）
            stage2_items = []
            for prop in res_fc['target_proposals']:
                ad = adapter.adapt(prop, obs_vgn, planner=self_planner)
                if not (ad.adapted_ok and ad.l1_ok and ad.grasp is not None):
                    continue
                ca = check_adapted_grasp_online_collisions(ad.grasp, obs_vgn)
                if ca['ok']:
                    stage2_items.append((prop, ad.grasp, ca))

            cu_tested = 0
            cu_feas = 0
            cu_v2_ok = 0
            cu_top_info = None
            scene_loaded = False
            for prop, g, ca in stage2_items[:6]:
                cu_tested += 1
                flips = tuple(ca.get('allowed_flips', (False, True)))
                p_cu = cu_planner.plan_grasp(
                    online_case.q_start_canon,
                    g,
                    online_case.base_pose_w,
                    validator=val,
                    scene_body_poses={},
                    target_object_spec=held_spec,
                    target_world_pose=T_held_w,
                    allowed_flips=flips,
                    held_object_proxy_source=held_meta['source'],
                    require_held_object_check=True,
                    check_closing_sweep=True,
                    reload_scene=(not scene_loaded),
                )
                scene_loaded = True
                if p_cu.valid:
                    cu_feas += 1
                    v2d = _eval_v2(g, bool(p_cu.flipped_180), gt, sc_cfg)
                    if v2d['ok']:
                        cu_v2_ok += 1
                    if cu_top_info is None:
                        app = np.asarray(g.approach_dir_w)
                        p_d = math.degrees(math.acos(float(np.clip(-app[2], -1.0, 1.0))))
                        a_d = math.degrees(math.atan2(float(app[1]), float(app[0])))
                        self_it = self_feas_map.get(prop.candidate_id)
                        cu_top_info = dict(
                            cid=prop.candidate_id,
                            score=round(float(prop.raw_quality_score or 0.0), 4),
                            pitch_deg=round(p_d, 1), az_deg=round(a_d, 1),
                            width_mm=round(g.grasp_width_m * 1000.0, 1),
                            v2_ok=v2d['ok'], v2_reasons=v2d['reasons'],
                            pre_clr_mm=round(float(p_cu.pregrasp_validation.min_external_clearance_m) * 1000.0, 2),
                            ext_clr_mm=round(float(p_cu.extract_validation.min_external_clearance_m) * 1000.0, 2),
                            self_same_cand_valid=bool(self_it is not None),
                        )
                        saved_trajs.append(dict(
                            mode=mode_label,
                            case_id=cid,
                            candidate_id=prop.candidate_id,
                            grasp_source='vgn_front_cone_adapted',
                            raw_quality_score=float(prop.raw_quality_score or 0.0),
                            base_pose_w=list(online_case.base_pose_w),
                            grasp=dict(
                                grasp_center_w=list(g.grasp_center_w),
                                approach_dir_w=list(g.approach_dir_w),
                                closing_axis_w=list(g.closing_axis_w),
                                grasp_width_m=float(g.grasp_width_m),
                                pregrasp_opening_m=float(g.resolved_pregrasp_opening_m()),
                                pregrasp_backoff_m=float(g.pregrasp_backoff_m),
                                tcp_offset_z_m=float(g.tcp_offset_z_m),
                                retract_mode=str(g.retract_mode),
                                micro_lift_m=float(g.micro_lift_m),
                                shelf_front_edge_x=float(g.shelf_front_edge_x),
                                extract_clear_x_m=float(g.extract_clear_x_m),
                                extract_step_m=float(g.extract_step_m),
                                post_extract_lift_m=float(g.post_extract_lift_m),
                                label=str(g.label),
                            ),
                            self_valid=bool(self_it is not None),
                            self_segments=(
                                dict(
                                    transit=[[float(x) for x in online_case.q_start_canon], [float(x) for x in self_it.plan.q_transit]],
                                    pregrasp=[[float(x) for x in self_it.plan.q_transit], [float(x) for x in self_it.plan.q_pregrasp]],
                                    approach=[[float(x) for x in self_it.plan.q_pregrasp], [float(x) for x in self_it.plan.q_grasp]],
                                    micro_lift=[[float(x) for x in self_it.plan.q_grasp], [float(x) for x in self_it.plan.q_micro_lift]],
                                    extract=[[float(x) for x in q] for q in self_it.plan.q_extract_waypoints],
                                    lift=[[float(x) for x in self_it.plan.q_extract_waypoints[-1]], [float(x) for x in self_it.plan.q_lift]] if self_it.plan.q_lift is not None else [],
                                )
                                if (self_it is not None) else None
                            ),
                            curobo_flipped_180=bool(p_cu.flipped_180),
                            curobo_segments={k: v.tolist() for k, v in p_cu.segments.items()},
                            offline_v2=v2d,
                        ))

            row = dict(
                mode=mode_label,
                case_id=cid,
                n_raw=res_fc['n_raw'],
                n_tgt=res_fc['n_tgt'],
                n_s2=len(stage2_items),
                self_feas=len(self_feas_list),
                self_v2_ok=self_v2_ok,
                self_top=self_top_info,
                curobo_tested=cu_tested,
                curobo_feas=cu_feas,
                curobo_v2_ok=cu_v2_ok,
                curobo_top=cu_top_info,
                infer_ms=res_fc['infer_ms'],
            )
            summary_rows.append(row)
            if cu_top_info:
                top_cu_str = (
                    f"{cu_top_info['cid']} p={cu_top_info['pitch_deg']} az={cu_top_info['az_deg']} "
                    f"w={cu_top_info['width_mm']} v2={cu_top_info['v2_ok']}"
                )
            else:
                top_cu_str = 'NONE'
            print(
                f"  {cid:35s} | raw={row['n_raw']:2d} tgt={row['n_tgt']:2d} s2={row['n_s2']:2d} | "
                f"Self={row['self_feas']}(v2={row['self_v2_ok']}) | "
                f"cuRobo={row['curobo_feas']}/{row['curobo_tested']}(v2={row['curobo_v2_ok']}) topCu={top_cu_str}",
                flush=True,
            )

    out_json = out_dir / 'task2b_vgn_front_cone_adaptation.json'
    out_json.write_text(
        json.dumps(
            dict(
                wall_total_s=round(time.perf_counter() - t_all, 2),
                rows=summary_rows,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    (out_dir / 'task2b_vgn_front_cone_trajectories.json').write_text(
        json.dumps(saved_trajs, indent=2, ensure_ascii=False)
    )
    print(f'\n[DONE] Saved -> {out_json} ({time.perf_counter() - t_all:.1f} s)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
