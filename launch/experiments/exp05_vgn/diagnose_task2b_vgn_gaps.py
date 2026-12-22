"""任务 2B 深度失败归因与 VGN × cuRobo 联合诊断脚本（零 Isaac、纯离线回放）。

严格遵循任务单要求：“若简单例全失败，先查输入分布、坐标、目标关联和检查链，不据此否定论文。”
逐项量化并分离以下四类因素：
1. 视角/训练分布偏差：VGN 原始目标关联输出与全量 `qual >= 0.50` 体素的 `pitch / azimuth` 分布
   （后向接近 `|az|>90°`、陡俯视 `pitch<35°`、前向斜/侧抓 `pitch>=35° & |az|<=90°`）；
2. 夹爪构型差异（Panda `18×10×50 mm` 薄指 vs 本平台冻结 `32.0×31.9×66.9 mm` 宽厚指）：
   对全部目标关联候选做精确网格 `offline_v2` 评估与纯离线诊断 Panda 薄指对照，
   并核查 `025_mug` 杯沿候选被 `col:finger_early_hit_target` 拦截的物理原因及 `pregrasp_margin` 敏感性；
3. 规划器求解瓶颈（自研 `FastConstrainedIK` `L2_ik` vs 项目内 `cuRobo`）：
   对全部通过 Stage 2 的 VGN 候选测试 cuRobo 完整五阶段规划 + 独立 OBB 审计，
   量化 `VGN + cuRobo` 能否挽救 `VGN + Self` 的 `L2_ik` 失败；
4. 在 `C05–C08` 马克杯（2v）上补充密峰值诊断（`th=0.30, nms=2, margin=10mm`）排查是否藏有可解前向杯沿抓法。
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
from mobile_manipulator.perception.compound_geom_eval import (
    evaluate_candidate_compound_geom,
    load_exact_object_geometry,
)
from mobile_manipulator.perception.grasp_interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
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
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import GraspPlanner6D, GraspPose6D


def _find_rm4d_path() -> Path:
    cands = list((ROOT / 'description').rglob('*rm4d*.npz')) + list((ROOT / 'generated').rglob('*rm4d*.npz'))
    if not cands:
        raise FileNotFoundError('ComfortRM4D .npz not found')
    return cands[0]


def _pitch_az_deg(app_w: np.ndarray) -> tuple[float, float]:
    a = np.asarray(app_w, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-9)
    pitch = math.degrees(math.acos(float(np.clip(-a[2], -1.0, 1.0))))
    az = math.degrees(math.atan2(float(a[1]), float(a[0])))
    return pitch, az


def _classify_approach(pitch_deg: float, az_deg: float) -> str:
    if abs(az_deg) > 90.0:
        return 'rear_approach(|az|>90)'
    if pitch_deg < 35.0:
        return 'steep_topdown(pitch<35)'
    return 'front_oblique_or_side(pitch>=35,|az|<=90)'


def _panda_thin_finger_mesh_check(
    grasp: GraspPose6D,
    target_pts_w: np.ndarray,
    *,
    panda_finger_width_x: float = 0.018,
    panda_finger_thick_y: float = 0.010,
    panda_open_m: float = 0.080,
) -> dict[str, Any]:
    """仅用于离线归因诊断：检查同一 VGN 抓姿在 Franka Panda 薄指（18×10×50 mm）下是否无碰且夹住目标点。"""
    R = grasp.rotation_matrix()
    gc = np.asarray(grasp.grasp_center_w, dtype=np.float64)
    pts_g = (target_pts_w - gc[None, :]) @ R
    hx = 0.5 * panda_finger_width_x
    z_lo, z_hi = -0.038, 0.012
    y_in = 0.5 * panda_open_m
    y_out = y_in + panda_finger_thick_y

    in_xz = (np.abs(pts_g[:, 0]) <= hx) & (pts_g[:, 2] >= z_lo) & (pts_g[:, 2] <= z_hi)
    finger_hits = int((in_xz & (np.abs(pts_g[:, 1]) >= y_in) & (np.abs(pts_g[:, 1]) <= y_out)).sum())
    palm_hits = int(((np.abs(pts_g[:, 0]) <= 0.025) & (np.abs(pts_g[:, 1]) <= 0.055) & (pts_g[:, 2] >= -0.080) & (pts_g[:, 2] < z_lo)).sum())
    clamp_pts = int((in_xz & (np.abs(pts_g[:, 1]) < y_in)).sum())
    return dict(
        panda_col_free=bool(finger_hits == 0 and palm_hits == 0),
        panda_has_clamp=bool(clamp_pts >= 5),
        panda_valid=bool(finger_hits == 0 and palm_hits == 0 and clamp_pts >= 5),
        panda_finger_hits=finger_hits,
        panda_palm_hits=palm_hits,
        panda_clamp_pts=clamp_pts,
    )


def _eval_gt_v2_on_grasp(grasp: GraspPose6D, offline_gt, sc_cfg, flipped_180: bool = False) -> dict[str, Any]:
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
    )


def _gt_surface_points_w(offline_gt, sc_cfg) -> np.ndarray:
    t_spec = sc_cfg.spec(offline_gt.target_object)
    geom = load_exact_object_geometry(t_spec)
    T = pose_matrix(np.asarray(offline_gt.gt_target_pos, dtype=np.float64), np.asarray(offline_gt.gt_target_quat, dtype=np.float64))
    return geom.surface_points @ T[:3, :3].T + T[:3, 3][None, :]


def main() -> int:
    t_start = time.perf_counter()
    curobo_file, curobo_ver = assert_project_local_curobo()
    dataset_dir = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
    out_dir = ROOT / 'generated/experiments/exp05_vgn'
    out_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir() and (p / 'online_meta.json').exists())
    rm4d = ComfortRM4D.load(str(_find_rm4d_path()))

    vgn_std = VGNPretrainedGraspGenerator(
        weights_path=DEFAULT_VGN_WEIGHTS_PATH, device='cuda',
        qual_threshold=0.50, min_width_m=0.010, max_width_m=0.080, nms_filter_size=4,
    )
    vgn_dense = VGNPretrainedGraspGenerator(
        weights_path=DEFAULT_VGN_WEIGHTS_PATH, device='cuda',
        qual_threshold=0.30, min_width_m=0.010, max_width_m=0.080, nms_filter_size=2,
    )

    print('=' * 92, flush=True)
    print('Task 2B Deep Failure Attribution & VGN × cuRobo Joint Rescue Diagnostic', flush=True)
    print(f'cuRobo={curobo_file} ({curobo_ver})', flush=True)
    print('=' * 92, flush=True)

    curobo_planner = CuRoboGraspPlanner(
        limit_mode='comfort',
        collision_sphere_buffer=0.002,
    )

    approach_bins_all: dict[str, int] = {}
    panda_vs_xarm_mug = dict(total_tgt=0, panda_valid=0, xarm_s2_pass_22mm=0, xarm_s2_pass_10mm=0, xarm_gt_v2_ok=0)
    dense_qual_bins: dict[str, dict[str, int]] = {}
    curobo_rescues: list[dict[str, Any]] = []
    per_case_records: list[dict[str, Any]] = []
    saved_vgn_curobo_trajs: list[dict[str, Any]] = []

    adapter_22 = GripperFrameAdapter(pregrasp_margin_m=0.022)
    adapter_10 = GripperFrameAdapter(pregrasp_margin_m=0.010)

    for mode_label, n_views in (('1v', 1), ('2v', 2)):
        print(f'\n--- Mode: {mode_label} ---', flush=True)
        for cdir in case_dirs:
            cid = cdir.name
            online_case = load_online_observation_case(cdir, max_views=n_views)
            built = build_fusion_and_obs_from_replay(online_case, rm4d=rm4d)
            obs = built['obs']
            val = built['online_validator']
            gt = load_offline_gt_case(cdir)
            sc_cfg = get_scene_cfg(online_case.scene_name)
            obs_vgn = replace(obs, est_geometry=None)
            gt_pts_w = _gt_surface_points_w(gt, sc_cfg)

            self_planner = GraspPlanner6D(table_height_m=online_case.floor_z_m)
            held_spec, T_held_w, held_meta = build_online_held_proxy_from_points(
                obs_vgn.target_points_w, floor_z_m=online_case.floor_z_m,
            )

            rep = vgn_std.infer_from_saved_views(online_case.views, obs_vgn)

            # 1) 2v 情况下同时检查全量密集 qual_vol (>=0.50) 的俯仰/方位分布
            if n_views == 2:
                tsdf_grid, _, _ = build_tsdf_from_saved_views(
                    online_case.views, obs_vgn.target_points_w, online_case.floor_z_m, use_open3d_if_available=False,
                )
                qv, rv, wv = vgn_std._vgn_detection.predict(tsdf_grid, vgn_std.net, vgn_std.device)
                qv, rv, wv = vgn_std._vgn_detection.process(
                    tsdf_grid, qv, rv, wv,
                    gaussian_filter_sigma=1.0,
                    min_width=0.010 / (0.30 / 40.0),
                    max_width=0.080 / (0.30 / 40.0),
                )
                idxs = np.argwhere(qv >= 0.50)
                db = {'total_voxels_q50': int(len(idxs)), 'rear': 0, 'steep_topdown': 0, 'front_oblique_ge35': 0, 'front_side_ge55': 0}
                for i, j, k in idxs:
                    R_v = SciRot.from_quat(rv[:, i, j, k]).as_matrix()
                    p_d, a_d = _pitch_az_deg(R_v[:, 2])
                    if abs(a_d) > 90.0:
                        db['rear'] += 1
                    elif p_d < 35.0:
                        db['steep_topdown'] += 1
                    else:
                        db['front_oblique_ge35'] += 1
                        if p_d >= 55.0:
                            db['front_side_ge55'] += 1
                dense_qual_bins[cid] = db

            # 2) 逐候选归因：Panda 薄指 vs 冻结宽指 vs preopen 22/10mm vs Self vs cuRobo
            cand_diags = []
            is_mug = ('mug' in cid)
            scene_loaded = False
            for prop in rep.target_proposals_world:
                ad22 = adapter_22.adapt(prop, obs_vgn, planner=self_planner)
                ad10 = adapter_10.adapt(prop, obs_vgn, planner=self_planner)
                if not ad22.adapted_ok or ad22.grasp is None:
                    continue
                g22 = ad22.grasp
                g10 = ad10.grasp if (ad10.adapted_ok and ad10.grasp is not None) else None
                p_deg, a_deg = _pitch_az_deg(np.asarray(g22.approach_dir_w))
                abin = _classify_approach(p_deg, a_deg)
                approach_bins_all[abin] = approach_bins_all.get(abin, 0) + 1

                col22 = check_adapted_grasp_online_collisions(g22, obs_vgn)
                col10 = check_adapted_grasp_online_collisions(g10, obs_vgn) if g10 is not None else {'ok': False, 'reason': 'adapt_fail'}
                panda_chk = _panda_thin_finger_mesh_check(g22, gt_pts_w)
                gt_v2_22 = _eval_gt_v2_on_grasp(g22, gt, sc_cfg, flipped_180=False)

                if is_mug:
                    panda_vs_xarm_mug['total_tgt'] += 1
                    if panda_chk['panda_valid']:
                        panda_vs_xarm_mug['panda_valid'] += 1
                    if col22['ok']:
                        panda_vs_xarm_mug['xarm_s2_pass_22mm'] += 1
                    if col10['ok']:
                        panda_vs_xarm_mug['xarm_s2_pass_10mm'] += 1
                    if gt_v2_22['ok']:
                        panda_vs_xarm_mug['xarm_gt_v2_ok'] += 1

                self_res = None
                curobo_res = None
                if ad22.l1_ok and col22['ok']:
                    flips = tuple(col22.get('allowed_flips', (False, True)))
                    p_self = self_planner.plan(
                        online_case.q_start_canon,
                        g22,
                        online_case.base_pose_w,
                        validator=val,
                        scene_body_poses={},
                        target_object_spec=held_spec,
                        target_world_pose=T_held_w,
                        allowed_flips=flips,
                        held_object_proxy_source=held_meta['source'],
                        require_held_object_check=True,
                        check_closing_sweep=True,
                    )
                    s_stage = 'PASS' if p_self.valid else ('L2_ik' if p_self.q_grasp is None else ('L3_transit_pregrasp' if (p_self.pregrasp_validation is not None and not p_self.pregrasp_validation.valid) else 'L4_approach_or_extract'))
                    self_res = dict(
                        valid=bool(p_self.valid),
                        stage=s_stage,
                        reason=str(p_self.reason),
                        flipped_180=bool(p_self.flipped_180),
                    )

                    p_cu = curobo_planner.plan_grasp(
                        online_case.q_start_canon,
                        g22,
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
                    gt_v2_cu = _eval_gt_v2_on_grasp(g22, gt, sc_cfg, flipped_180=bool(p_cu.flipped_180)) if p_cu.valid else None
                    curobo_res = dict(
                        valid=bool(p_cu.valid),
                        raw_ok=bool(p_cu.curobo_success),
                        aud_ok=bool(p_cu.independent_audit_valid),
                        stage=str(p_cu.failure_stage),
                        reason=str(p_cu.reason),
                        flipped_180=bool(p_cu.flipped_180),
                        tcp_pos_err_mm=round(float(p_cu.tcp_pos_err_m) * 1000.0, 2) if p_cu.valid else None,
                        pre_clr_mm=round(float(p_cu.pregrasp_validation.min_external_clearance_m) * 1000.0, 2) if p_cu.pregrasp_validation is not None else None,
                        app_clr_mm=round(float(p_cu.approach_validation.min_external_clearance_m) * 1000.0, 2) if p_cu.approach_validation is not None else None,
                        ext_clr_mm=round(float(p_cu.extract_validation.min_external_clearance_m) * 1000.0, 2) if p_cu.extract_validation is not None else None,
                        gt_v2_ok=bool(gt_v2_cu['ok']) if gt_v2_cu is not None else None,
                        gt_v2_reasons=gt_v2_cu['reasons'] if gt_v2_cu is not None else None,
                        total_ms=round(float(p_cu.timings_ms.get('total_ms', 0.0)), 1),
                    )
                    if p_cu.valid:
                        rec_r = dict(
                            mode=mode_label, case_id=cid, cid=prop.candidate_id,
                            score=round(float(prop.raw_quality_score or 0.0), 4),
                            pitch_deg=round(p_deg, 1), az_deg=round(a_deg, 1),
                            width_mm=round(g22.grasp_width_m * 1000.0, 1),
                            self_valid=bool(p_self.valid), self_stage=s_stage,
                            curobo_valid=True, gt_v2_ok=bool(gt_v2_cu['ok']),
                            gt_v2_reasons=gt_v2_cu['reasons'],
                        )
                        curobo_rescues.append(rec_r)
                        saved_vgn_curobo_trajs.append(dict(
                            mode=mode_label,
                            case_id=cid,
                            candidate_id=prop.candidate_id,
                            raw_quality_score=float(prop.raw_quality_score or 0.0),
                            grasp_center_w=list(g22.grasp_center_w),
                            approach_dir_w=list(g22.approach_dir_w),
                            closing_axis_w=list(g22.closing_axis_w),
                            grasp_width_m=float(g22.grasp_width_m),
                            pregrasp_opening_m=float(g22.resolved_pregrasp_opening_m()),
                            tcp_offset_z_m=float(g22.tcp_offset_z_m),
                            extract_clear_x_m=float(g22.extract_clear_x_m),
                            flipped_180=bool(p_cu.flipped_180),
                            gt_v2_ok=bool(gt_v2_cu['ok']),
                            gt_v2_reasons=gt_v2_cu['reasons'],
                            self_valid=bool(p_self.valid),
                            self_stage=s_stage,
                            curobo_segments={k: v.tolist() for k, v in p_cu.segments.items()},
                        ))
                        tag = 'RESCUE!' if not p_self.valid else 'BOTH_PASS'
                        print(
                            f'  [{tag:9s}] {mode_label} {cid:33s} {prop.candidate_id} sc={prop.raw_quality_score:.3f} '
                            f'p={p_deg:4.1f} az={a_deg:6.1f} w={g22.grasp_width_m*1000:4.1f}mm '
                            f'Self={s_stage} cuRobo=PASS(v2={gt_v2_cu["ok"]},{gt_v2_cu["reasons"]})',
                            flush=True,
                        )
                    else:
                        print(
                            f'  [BOTH_FAIL] {mode_label} {cid:33s} {prop.candidate_id} sc={prop.raw_quality_score:.3f} '
                            f'p={p_deg:4.1f} az={a_deg:6.1f} Self={s_stage} cuRobo={p_cu.failure_stage}({p_cu.reason[:36]})',
                            flush=True,
                        )

                cand_diags.append(dict(
                    cid=prop.candidate_id,
                    score=round(float(prop.raw_quality_score or 0.0), 4),
                    width_mm=round(g22.grasp_width_m * 1000.0, 1),
                    preopen22_mm=round(g22.resolved_pregrasp_opening_m() * 1000.0, 1),
                    pitch_deg=round(p_deg, 1),
                    az_deg=round(a_deg, 1),
                    approach_bin=abin,
                    col22_ok=bool(col22['ok']),
                    col22_reason=str(col22.get('reject_reason', col22.get('reason', 'ok'))),
                    col10_ok=bool(col10['ok']),
                    col10_reason=str(col10.get('reject_reason', col10.get('reason', 'ok'))),
                    panda_diag=panda_chk,
                    xarm_gt_v2_ok=bool(gt_v2_22['ok']),
                    xarm_gt_v2_reasons=gt_v2_22['reasons'],
                    self_res=self_res,
                    curobo_res=curobo_res,
                ))

            # 3) 对 2v 的 025_mug 额外做一次密峰值诊断（th=0.30, nms=2, margin=10mm）
            mug_dense_diag = None
            if is_mug and n_views == 2:
                rep_d = vgn_dense.infer_from_saved_views(online_case.views, obs_vgn)
                n_front = 0
                n_s2_22 = 0
                n_s2_10 = 0
                n_cu_pass = 0
                best_cu = None
                for dp in rep_d.target_proposals_world:
                    ad_d = adapter_10.adapt(dp, obs_vgn, planner=self_planner)
                    if not ad_d.adapted_ok or not ad_d.l1_ok or ad_d.grasp is None:
                        continue
                    gd = ad_d.grasp
                    pd, azd = _pitch_az_deg(np.asarray(gd.approach_dir_w))
                    if abs(azd) <= 80.0 and pd >= 35.0:
                        n_front += 1
                    ad_22d = adapter_22.adapt(dp, obs_vgn, planner=self_planner)
                    c22d = check_adapted_grasp_online_collisions(ad_22d.grasp, obs_vgn) if (ad_22d.adapted_ok and ad_22d.grasp is not None) else {'ok': False}
                    c10d = check_adapted_grasp_online_collisions(gd, obs_vgn)
                    if c22d['ok']:
                        n_s2_22 += 1
                    if c10d['ok']:
                        n_s2_10 += 1
                        if abs(azd) <= 85.0 and n_cu_pass < 2:
                            pc = curobo_planner.plan_grasp(
                                online_case.q_start_canon,
                                gd,
                                online_case.base_pose_w,
                                validator=val,
                                scene_body_poses={},
                                target_object_spec=held_spec,
                                target_world_pose=T_held_w,
                                allowed_flips=tuple(c10d.get('allowed_flips', (False, True))),
                                held_object_proxy_source=held_meta['source'],
                                require_held_object_check=True,
                                check_closing_sweep=True,
                                reload_scene=(not scene_loaded),
                            )
                            scene_loaded = True
                            if pc.valid:
                                n_cu_pass += 1
                                gv = _eval_gt_v2_on_grasp(gd, gt, sc_cfg, flipped_180=bool(pc.flipped_180))
                                best_cu = dict(
                                    cid=dp.candidate_id, score=round(float(dp.raw_quality_score or 0.0), 4),
                                    pitch_deg=round(pd, 1), az_deg=round(azd, 1),
                                    width_mm=round(gd.grasp_width_m * 1000.0, 1),
                                    preopen_mm=round(gd.resolved_pregrasp_opening_m() * 1000.0, 1),
                                    gt_v2_ok=bool(gv['ok']), gt_v2_reasons=gv['reasons'],
                                )
                                print(
                                    f'  [MUG DENSE] 2v {cid:33s} {dp.candidate_id} sc={dp.raw_quality_score:.3f} '
                                    f'p={pd:4.1f} az={azd:6.1f} w={gd.grasp_width_m*1000:4.1f}mm '
                                    f'cuRobo=PASS(v2={gv["ok"]},{gv["reasons"]})',
                                    flush=True,
                                )
                mug_dense_diag = dict(
                    n_raw=rep_d.n_raw_grasps, n_tgt=rep_d.n_target_associated,
                    n_front_oblique=n_front, n_s2_margin22=n_s2_22, n_s2_margin10=n_s2_10,
                    n_curobo_pass=n_cu_pass, best_curobo_pass=best_cu,
                )

            per_case_records.append(dict(
                mode=mode_label,
                case_id=cid,
                n_raw=rep.n_raw_grasps,
                n_tgt=rep.n_target_associated,
                candidates=cand_diags,
                mug_dense_diag=mug_dense_diag,
            ))

    print('\n' + '=' * 92, flush=True)
    print('SUMMARY OF VGN FAILURE ATTRIBUTION:', flush=True)
    print(f'  Target-associated approach distribution (all 20 runs): {approach_bins_all}', flush=True)
    print(f'  025_mug Panda thin-finger vs frozen xArm finger: {panda_vs_xarm_mug}', flush=True)
    print('  2v dense qual>=0.50 voxel distribution:', flush=True)
    for k, v in dense_qual_bins.items():
        print(f'    {k:36s}: {v}', flush=True)
    print(f'  VGN + cuRobo total feasible (std th=0.50, margin=22mm): {len(curobo_rescues)}', flush=True)
    for r in curobo_rescues:
        print(f'    {r}', flush=True)
    print(f'  Total wall time: {time.perf_counter() - t_start:.1f} s', flush=True)

    out_json = out_dir / 'task2b_vgn_failure_attribution.json'
    out_json.write_text(
        json.dumps(
            dict(
                wall_total_s=round(time.perf_counter() - t_start, 2),
                approach_bins_all=approach_bins_all,
                panda_vs_xarm_mug=panda_vs_xarm_mug,
                dense_qual_bins_2v=dense_qual_bins,
                vgn_curobo_passes=curobo_rescues,
                per_case=per_case_records,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    (out_dir / 'task2b_vgn_curobo_trajectories.json').write_text(
        json.dumps(saved_vgn_curobo_trajs, indent=2, ensure_ascii=False)
    )
    print(f'Saved -> {out_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
