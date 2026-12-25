"""exp16_replay_safety 统一离线运行入口（16A 本体过滤 + 16B 独立安全核验 + 16C 回放与可视化）。

一个命令完成固定开发集回放：
1. 16A：深度语义核实、可解析深度对照（纯本体 / 更近遮挡物 / 本体后方未知区 / 缺开度 / 未来开度禁入 /
   错误时序 / 目标本体重叠）、真实 C06 与 occ_bottle 过滤前后及隔离事后邻物误删对比；
2. 16B：B2 未知边界探针复算（保留 15I GPU 默认与保守代价）、去邻罐 6 条轨迹回放（+ 隔离邻罐点云事后评分）、
   杯 0038 / 瓶 0034 主轨迹球心 vs 球体积/扫掠对比、4 组最小可控几何基准；
3. 16C：固定开发集统一入口回放（C06、occ_bottle、C01 漏检、C10 不支持、旧站位地图、起点超舒适限位、
   预测帧号错配），支持优先 B2 (env_nvblox) + B1 (env_curobo) 过滤地图重建或显式标注跳过，
   交付结构化 JSON/CSV 汇总表与杯、瓶两张可读叠加/俯视切片图。

全程零动态物体真值在线输入，全部轨迹均标 `eligible_for_physical_submission=False`。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_cache_exp16')

from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
    load_saved_trajectory_readonly,
    run_single_scene_offline_replay,
    score_robot_filter_against_readonly_ref_masks_posthoc,
    score_trajectory_against_ref_neighbor_cloud_posthoc,
)
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    load_esdf_grid_npz,
    update_frustum_evidence_masks,
)
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
    get_cached_robot_geometry_and_camera_extrinsic,
    render_robot_and_world_boxes_synthetic_depth,
)
from mobile_manipulator.perception.segmenters.base import validate_and_bind_frame_perception
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    OUTSIDE_GRID_POLICY_STATIC_DECLARED,
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
    verify_world_sphere_probes,
)

# 固定只读历史输入目录（严禁修改）
EXP15_ROOT = ROOT / 'generated/experiments/exp15_rgbd_mapping'
HIST_15A_DIR = EXP15_ROOT / '20261223_141637_rgbd_mapping/15a'
HIST_15DEF_15E_DIR = EXP15_ROOT / '20261224_073218_exp15def_offline_verify/15e'
HIST_15GHI_DIR = EXP15_ROOT / '20261224_094200_exp15ghi_view_gate_interp'
HIST_15GHI_C06_DIR = HIST_15GHI_DIR / '15g/c06_front_mid_1view'
HIST_15GHI_15I_DIR = HIST_15GHI_DIR / '15i'
HIST_CODEX_DEF_DIR = EXP15_ROOT / '20261224_092720_codex_review_def'

OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'

DEFAULT_ENV_NVBLOX_PY = Path('/home/xiangchen/miniconda3/envs/env_nvblox/bin/python')
DEFAULT_ENV_NVBLOX_LIB = Path('/home/xiangchen/miniconda3/envs/env_nvblox/lib')
DEFAULT_ENV_CUROBO_PY = Path('/home/xiangchen/miniconda3/envs/env_curobo/bin/python')


def _load_15a_aux_lookup(in_15a: Path) -> dict[tuple[str, str], dict[str, Any]]:
    p = in_15a / '15a_full_results.json'
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text(encoding='utf-8'))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for model_key, mod_obj in doc.items():
        if not isinstance(mod_obj, dict):
            continue
        for mm in ('strict', 'broad'):
            for rec in mod_obj.get(f'per_frame_{mm}', []):
                out[(str(rec['frame_id']), f'{model_key}_{mm}')] = rec
    return out


def _ijk_to_world(grid: UniformESDFGrid, ijk: list[float]) -> np.ndarray:
    nx, ny, nz = grid.shape_xyz
    loc = (np.asarray(ijk, dtype=np.float64) - 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)) * grid.voxel_size_m
    T = grid.pose_matrix()
    return T[:3, :3] @ loc + T[:3, 3]


def _make_controlled_benchmark_grid(
    *,
    name: str,
    center_w: tuple[float, float, float] = (0.45, 0.0, 0.45),
    shape_xyz: tuple[int, int, int] = (50, 44, 44),
    voxel_size_m: float = 0.030,
    obstacle_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unknown_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unknown_fill_value_m: float = 10.0,
) -> UniformESDFGrid:
    nx, ny, nz = shape_xyz
    vs = float(voxel_size_m)
    xs = center_w[0] + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
    ys = center_w[1] + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
    zs = center_w[2] + (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    if obstacle_box is not None:
        esdf = exact_aabb_sdf(pts, obstacle_box[0], obstacle_box[1]).reshape(shape_xyz).astype(np.float32)
    else:
        esdf = np.full(shape_xyz, 0.80, dtype=np.float32)
    obs = np.ones(shape_xyz, dtype=bool)
    if unknown_box is not None:
        u_sdf = exact_aabb_sdf(pts, unknown_box[0], unknown_box[1]).reshape(shape_xyz)
        um = u_sdf <= 0.0
        obs[um] = False
        esdf[um] = float(unknown_fill_value_m)

    return UniformESDFGrid(
        name=name,
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=vs,
        center_pose_wxyz=(center_w[0], center_w[1], center_w[2], 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        unknown_policy='common_backend_and_camera_frustum_mask',
        unknown_fill_value_m=float(unknown_fill_value_m),
        backend_name='synthetic_analytical_benchmark',
        backend_version='exp16b_v1',
        data_source='exp16b_minimal_controlled_benchmark',
        backend_known_mask=obs.copy(),
        camera_observed_mask=obs.copy(),
        camera_free_mask=obs & (esdf > 0.015),
        camera_surface_band_mask=obs & (esdf <= 0.015),
    )


# ---------------------------------------------------------------------------
# 16A：解析对照 + 杯/瓶真实过滤对比
# ---------------------------------------------------------------------------

def run_16a_study(out_dir: Path, lut_15a: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    out_16a = out_dir / '16a'
    out_16a.mkdir(parents=True, exist_ok=True)

    # A) 可解析深度对照（6 项）
    bp0 = (0.28, 0.0, 0.0)
    q0 = np.deg2rad(np.array([2.0, -25.0, -35.0, 6.0, -20.0, -5.0], dtype=np.float64))
    val_geom, T_l6_opt = get_cached_robot_geometry_and_camera_extrinsic()
    T_wo0 = val_geom.link6_world_pose(bp0, q0) @ T_l6_opt
    K0 = np.array([[610.50653076, 0.0, 320.0], [0.0, 610.50653076, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    hw = (480, 640)

    # 1. 纯本体对照
    syn_pure = render_robot_and_world_boxes_synthetic_depth(
        base_pose_w=bp0, q_arm_rad=q0, T_world_optical=T_wo0, K=K0, image_hw=hw, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
    )
    rf_pure = filter_robot_body_depth(
        depth_m=syn_pure['depth_m'], valid_depth=syn_pure['valid_depth'], K=K0,
        T_world_optical=T_wo0, base_pose_w=bp0, q_arm_rad=q0,
        gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M, provenance='analytical_synthetic_gt'),
    )
    gt_r_pure = syn_pure['gt_robot_mask']
    tp_pure = int((rf_pure['robot_confirmed_mask'] & gt_r_pure).sum())
    fp_pure = int((rf_pure['robot_confirmed_mask'] & (~gt_r_pure)).sum())

    # 2. 更近遮挡物 + 本体后方背景/未知区对照
    front_pt_w = T_wo0[:3, :3] @ np.array([-0.032, 0.040, 0.095]) + T_wo0[:3, 3]
    back_pt_w = T_wo0[:3, :3] @ np.array([0.0, 0.0, 0.45]) + T_wo0[:3, 3]
    syn_occ = render_robot_and_world_boxes_synthetic_depth(
        base_pose_w=bp0, q_arm_rad=q0, T_world_optical=T_wo0, K=K0, image_hw=hw, finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        world_boxes=[
            {'name': 'front_occ', 'label': 'front_occ', 'center_w': front_pt_w, 'size_xyz': (0.025, 0.025, 0.012), 'R_w': T_wo0[:3, :3]},
            {'name': 'back_wall', 'label': 'back_wall', 'center_w': back_pt_w, 'size_xyz': (0.80, 0.80, 0.02), 'R_w': T_wo0[:3, :3]},
        ],
    )
    rf_occ = filter_robot_body_depth(
        depth_m=syn_occ['depth_m'], valid_depth=syn_occ['valid_depth'], K=K0,
        T_world_optical=T_wo0, base_pose_w=bp0, q_arm_rad=q0,
        gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M, provenance='analytical_synthetic_gt'),
    )
    gt_front = syn_occ['gt_label_masks']['front_occ']
    gt_r_occ = syn_occ['gt_robot_mask']
    ry, rx = np.nonzero(gt_r_occ)
    u_s, v_s = float(rx[len(rx) // 2]), float(ry[len(ry) // 2])
    z_sh = 0.25
    shadow_w = T_wo0[:3, :3] @ np.array([(u_s - K0[0, 2]) * z_sh / K0[0, 0], (v_s - K0[1, 2]) * z_sh / K0[1, 1], z_sh]) + T_wo0[:3, 3]
    cam_obs = np.zeros((1, 1, 1), dtype=bool)
    cam_free = np.zeros((1, 1, 1), dtype=bool)
    cam_band = np.zeros((1, 1, 1), dtype=bool)
    cam_cf = np.zeros((1, 1, 1), dtype=bool)
    cam_cb = np.zeros((1, 1, 1), dtype=bool)
    update_frustum_evidence_masks(
        camera_observed_mask=cam_obs, camera_free_mask=cam_free, camera_surface_band_mask=cam_band,
        camera_current_free_mask=cam_cf, camera_current_surface_band_mask=cam_cb,
        voxel_centers_w=shadow_w.reshape(1, 1, 1, 3),
        depth_m=rf_occ['filtered_env_depth_m'], valid_mask=rf_occ['env_valid_depth_after_robot_filter'],
        K=K0, T_world_optical=T_wo0, depth_min_m=0.05, depth_max_m=2.50, truncation_distance_m=0.030,
    )

    # 3. 缺开度（unknown）对照 + 未来预抓开度禁入
    future_rejected = False
    try:
        GripperCaptureState(source='future_pregrasp', opening_m=0.057)
    except ValueError:
        future_rejected = True
    rf_unk = filter_robot_body_depth(
        depth_m=syn_pure['depth_m'], valid_depth=syn_pure['valid_depth'], K=K0,
        T_world_optical=T_wo0, base_pose_w=bp0, q_arm_rad=q0,
        gripper_state=GripperCaptureState(source='unknown', opening_m=None, provenance='missing_gripper_field'),
    )

    # 4. 错误时序对照（J1 + 8 deg）
    q_bad = q0.copy()
    q_bad[0] += np.deg2rad(8.0)
    rf_bad_t = filter_robot_body_depth(
        depth_m=syn_pure['depth_m'], valid_depth=syn_pure['valid_depth'], K=K0,
        T_world_optical=T_wo0, base_pose_w=bp0, q_arm_rad=q_bad,
        gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M),
    )

    # 5. 目标-本体重叠冲突拒绝 + 绑定 v2
    rf_tconf = filter_robot_body_depth(
        depth_m=syn_pure['depth_m'], valid_depth=syn_pure['valid_depth'], K=K0,
        T_world_optical=T_wo0, base_pose_w=bp0, q_arm_rad=q0,
        gripper_state=GripperCaptureState(source='measured', opening_m=PARALLEL_FINGER_MAX_GAP_M),
        pred_target_mask=gt_r_pure,
    )
    bind_tconf = validate_and_bind_frame_perception(
        expected_frame_id='syn_conflict',
        expected_target_class='mug',
        expected_match_mode='broad',
        depth_m=syn_pure['depth_m'],
        valid_depth=syn_pure['valid_depth'],
        K=K0,
        T_world_optical=T_wo0,
        pred_target_mask=gt_r_pure,
        pred_meta={
            'frame_id': 'syn_conflict', 'target_class': 'mug', 'match_mode': 'broad',
            'backend': 'yoloe', 'target_found': True, 'match_status': 'detected_single', 'n_dedup_matched': 1,
        },
        robot_filter_result=rf_tconf,
    )

    analytical_controls = {
        '1_pure_robot_and_camera_housing_guard': {
            'gt_robot_pixels': int(gt_r_pure.sum()),
            'confirmed_tp': tp_pure,
            'confirmed_fp': fp_pure,
            'recall': round(tp_pure / max(1, int(gt_r_pure.sum())), 5),
            'median_residual_mm': rf_pure['summary']['confirmed_depth_residual_mm']['median_mm'],
            'skipped_camera_housing_boxes': [r['path'] for r in rf_pure['summary']['skipped_camera_housing_boxes']],
            'passed': bool(tp_pure == int(gt_r_pure.sum()) and fp_pure == 0 and '/World/Robot/xarm_link6/collisions' in [r['path'] for r in rf_pure['summary']['skipped_camera_housing_boxes']]),
        },
        '2_closer_occluder_and_behind_robot_shadow': {
            'gt_front_occluder_pixels': int(gt_front.sum()),
            'front_occluder_deleted_by_robot_filter': int((rf_occ['robot_confirmed_mask'] & gt_front).sum()),
            'front_occluder_marked_in_front': int((rf_occ['foreground_in_front_of_robot_mask'] & gt_front).sum()),
            'gt_robot_pixels_visible': int(gt_r_occ.sum()),
            'robot_confirmed_tp': int((rf_occ['robot_confirmed_mask'] & gt_r_occ).sum()),
            'behind_robot_shadow_marked_free': bool(cam_free[0, 0, 0] or cam_cf[0, 0, 0]),
            'behind_robot_shadow_marked_observed': bool(cam_obs[0, 0, 0]),
            'passed': bool(
                int((rf_occ['robot_confirmed_mask'] & gt_front).sum()) == 0
                and int((rf_occ['robot_confirmed_mask'] & gt_r_occ).sum()) == int(gt_r_occ.sum())
                and not bool(cam_free[0, 0, 0]) and not bool(cam_obs[0, 0, 0])
            ),
        },
        '3_unknown_opening_and_forbid_future_pregrasp': {
            'future_pregrasp_source_rejected_with_value_error': future_rejected,
            'unknown_opening_confirmed_deleted_pixels': rf_unk['summary']['n_confirmed_robot_pixels'],
            'unknown_opening_ambiguous_pixels': rf_unk['summary']['n_ambiguous_robot_pixels'],
            'passed': bool(future_rejected and rf_unk['summary']['n_confirmed_robot_pixels'] == 0 and rf_unk['summary']['n_ambiguous_robot_pixels'] == int(gt_r_pure.sum())),
        },
        '4_bad_timing_pose_sync_mismatch': {
            'pose_sync_ok': rf_bad_t['summary']['pose_sync']['pose_sync_ok'],
            'sync_pos_err_mm': rf_bad_t['summary']['pose_sync']['sync_pos_err_mm'],
            'sync_rot_err_deg': rf_bad_t['summary']['pose_sync']['sync_rot_err_deg'],
            'confirmed_deleted_pixels': rf_bad_t['summary']['n_confirmed_robot_pixels'],
            'ambiguous_pixels': rf_bad_t['summary']['n_ambiguous_robot_pixels'],
            'passed': bool((not rf_bad_t['summary']['pose_sync']['pose_sync_ok']) and rf_bad_t['summary']['n_confirmed_robot_pixels'] == 0 and rf_bad_t['summary']['n_ambiguous_robot_pixels'] > 0),
        },
        '5_target_robot_overlap_conflict_gate': {
            'target_conflict_pixels': rf_tconf['summary']['target_robot_conflict_pixels'],
            'target_conflict_ratio': rf_tconf['summary']['target_robot_conflict_ratio'],
            'target_conflict_reject': rf_tconf['summary']['target_conflict_reject'],
            'binding_schema': bind_tconf['bound_record']['schema'],
            'eligible_for_candidate_generation': bind_tconf['eligible_for_candidate_generation'],
            'allow_target_exclusion_from_env': bind_tconf['allow_target_exclusion_from_env'],
            'passed': bool(rf_tconf['summary']['target_conflict_reject'] and not bind_tconf['eligible_for_candidate_generation'] and not bind_tconf['allow_target_exclusion_from_env']),
        },
    }

    # B) 真实 C06 与 occ_bottle 过滤前后对照（无人工像素级本体真值，明确记录缺测）
    fid_c06 = 'obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid'
    c06_npz = OBS_REPLAY_DIR / 'C06_shelf_mug_handle_side/view_0_SV_front_mid.npz'
    c06_fr = load_replay_frame_readonly(c06_npz, view_name='SV_front_mid', frame_id=fid_c06)
    c06_pred = load_prediction_npz_readonly(
        HIST_15A_DIR / 'pred_masks/a1_yoloe_broad' / f'{fid_c06}.npz',
        aux_record=lut_15a.get((fid_c06, 'a1_yoloe_broad')),
    )

    fid_ob = 'm2b1_obs_cache_17__occ_bottle_V_side_oblique'
    ob_npz = M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz'
    ob_fr = load_replay_frame_readonly(ob_npz, view_name='occ_bottle_V_side_oblique', frame_id=fid_ob)
    ob_pred = load_prediction_npz_readonly(
        HIST_15A_DIR / 'pred_masks/a1_yoloe_broad' / f'{fid_ob}.npz',
        aux_record=lut_15a.get((fid_ob, 'a1_yoloe_broad')),
    )

    real_comparisons: dict[str, Any] = {}
    for label, fr, pred, npz_p, target_cls, gstate_strict, cfg_strict, gstate_trace, cfg_trace in [
        (
            'C06_SV_front_mid',
            c06_fr,
            c06_pred,
            c06_npz,
            'mug',
            GripperCaptureState(
                source='inferred_script_reset',
                opening_m=PARALLEL_FINGER_MAX_GAP_M,
                provenance='NPZ lacks measured gripper field; capture_and_verify_batch1_isaac.py + gripper.yaml reset open (0.088 m)',
            ),
            RobotBodyFilterConfig(allow_inferred_opening_exclusion=False),
            GripperCaptureState(
                source='inferred_script_reset',
                opening_m=PARALLEL_FINGER_MAX_GAP_M,
                provenance='capture_and_verify_batch1_isaac.py + gripper.yaml reset open (0.088 m); zero gripper commands prior to capture',
            ),
            RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        ),
        (
            'occ_bottle_V_side_oblique',
            ob_fr,
            ob_pred,
            ob_npz,
            'bottle',
            GripperCaptureState(
                source='inferred_script_reset',
                opening_m=PARALLEL_FINGER_MAX_GAP_M,
                provenance='NPZ lacks measured gripper field and saves nominal base_pose=(0.35,0,0); run_exp03b1.py + gripper.yaml reset open (0.088 m)',
            ),
            RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
            GripperCaptureState(
                source='inferred_script_reset',
                opening_m=PARALLEL_FINGER_MAX_GAP_M,
                provenance='run_exp03b1.py + gripper.yaml reset open (0.088 m); diagnostic wrist-rigid fallback enabled to isolate nominal base drift',
            ),
            RobotBodyFilterConfig(allow_inferred_opening_exclusion=True, allow_wrist_rigid_fallback_on_base_drift=True),
        ),
    ]:
        rf_strict = filter_robot_body_depth(
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'],
            T_world_optical=fr['T_world_optical'], base_pose_w=fr['base_pose_w'], q_arm_rad=fr['q_view_actual'],
            gripper_state=gstate_strict, pred_target_mask=pred['pred_target_mask'], config=cfg_strict,
        )
        rf_trace = filter_robot_body_depth(
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'],
            T_world_optical=fr['T_world_optical'], base_pose_w=fr['base_pose_w'], q_arm_rad=fr['q_view_actual'],
            gripper_state=gstate_trace, pred_target_mask=pred['pred_target_mask'], config=cfg_trace,
        )
        b_no_rf = validate_and_bind_frame_perception(
            expected_frame_id=fr['frame_id'], expected_target_class=target_cls, expected_match_mode='broad',
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'], T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred['pred_target_mask'], pred_meta=pred['pred_meta'], aux_record=pred['aux_record'],
            floor_z_m=0.50, robot_filter_result=None,
        )
        b_trace = validate_and_bind_frame_perception(
            expected_frame_id=fr['frame_id'], expected_target_class=target_cls, expected_match_mode='broad',
            depth_m=fr['depth_m'], valid_depth=fr['valid_depth'], K=fr['K'], T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred['pred_target_mask'], pred_meta=pred['pred_meta'], aux_record=pred['aux_record'],
            floor_z_m=0.50, robot_filter_result=rf_trace,
        )
        posthoc_strict = score_robot_filter_against_readonly_ref_masks_posthoc(
            frame_npz_path=npz_p, robot_filter_result=rf_strict,
        )
        posthoc_trace = score_robot_filter_against_readonly_ref_masks_posthoc(
            frame_npz_path=npz_p, robot_filter_result=rf_trace,
        )
        real_comparisons[label] = {
            'frame_id': fr['frame_id'],
            'has_measured_gripper_field_in_npz': fr['has_measured_gripper_field_in_npz'],
            'pixel_level_robot_gt_available': False,
            'pixel_level_gt_note': 'Historical NPZ contains no pixel-level robot-body ground-truth mask; accuracy on real frames is audited via depth-consistency residual and posthoc target/neighbor non-deletion checks.',
            'target_3d_points_before': int(len(b_no_rf['target_points_w'])),
            'target_3d_points_after_traceable_filter': int(len(b_trace['target_points_w'])),
            'target_3d_points_lost': int(len(b_no_rf['target_points_w']) - len(b_trace['target_points_w'])),
            'default_strict_mode': {
                'summary': rf_strict['summary'],
                'posthoc_ref_mask_audit': posthoc_strict,
            },
            'traceable_capture_open_mode': {
                'summary': rf_trace['summary'],
                'posthoc_ref_mask_audit': posthoc_trace,
            },
            '_rf_strict_obj': rf_strict,
            '_rf_trace_obj': rf_trace,
            '_frame_obj': fr,
            '_pred_obj': pred,
        }

    # 保存 16A 诊断图（展示 C06 与 occ_bottle 底部放大区域的 RGB、预测本体深度与实测深度残差）
    _plot_16a_diagnostics(out_16a / '16a_robot_filter_diagnostics.png', real_comparisons)

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'depth_convention_audit': {
            'depth_type': 'distance_to_image_plane',
            'semantic': 'ROS optical +Z depth along principal axis (meters), NOT Euclidean ray distance',
            'near_clip_m': 0.02,
            'far_clip_m': 10.0,
            'source_references': [
                'mobile_manipulator/config/camera_cfg.py:61',
                'mobile_manipulator/config/values/camera.yaml:7',
                'mobile_manipulator/sim/frames.py:9',
                'mobile_manipulator/sim/runtime.py:87,554',
            ],
        },
        'capture_gripper_state_audit': {
            'obs_replay_v1_has_measured_gripper_field': False,
            'm2b1_obs_cache_17_has_measured_gripper_field': False,
            'inferred_capture_opening_m': PARALLEL_FINGER_MAX_GAP_M,
            'source_references': [
                'mobile_manipulator/config/values/gripper.yaml:22 (parallel.initial_opening=1.0 -> 0.088 m)',
                'mobile_manipulator/sim/runtime.py:141-142,273,301 (reset -> gripper HOLD open)',
                'launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py:720-792',
                'launch/experiments/exp03b_observed_grasp_candidates/run_exp03b1.py:343-366',
            ],
            'policy_note': (
                'Future pregrasp_opening_m is strictly forbidden as capture-time opening. '
                'Default strict filter mode marks unmeasured opening or base-pose sync drift as ambiguous without deleting depth; '
                'traceable script-reset mode explicitly records source=inferred_script_reset.'
            ),
        },
        'analytical_controls': analytical_controls,
        'all_analytical_controls_passed': all(v['passed'] for v in analytical_controls.values()),
        'real_frames_comparison': {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')}
            for k, v in real_comparisons.items()
        },
        'diagnostics_figure': str((out_16a / '16a_robot_filter_diagnostics.png').relative_to(out_dir)),
    }
    (out_16a / '16a_robot_body_filter_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    report['_real_objs'] = real_comparisons
    return report


# ---------------------------------------------------------------------------
# 16B：全部 4 组必测对照
# ---------------------------------------------------------------------------

def run_16b_study(
    out_dir: Path,
    rebuilt_maps_paths: dict[str, dict[str, Path]],
) -> dict[str, Any]:
    out_16b = out_dir / '16b'
    out_16b.mkdir(parents=True, exist_ok=True)

    # --- 对照 1：B2 瓶子主图 (27,45,6)、(27.25,45,6)、(28,45,6) 探针复算 + 15I GPU 代价保留 ---
    g_b2_bottle = load_esdf_grid_npz(HIST_15DEF_15E_DIR / 'maps/b2_nvblox/occ_bottle_env_pred_excluded.npz')
    g_b1_bottle = load_esdf_grid_npz(HIST_15DEF_15E_DIR / 'maps/b1_curobo/occ_bottle_env_pred_excluded.npz')
    r15i = json.loads((HIST_15GHI_15I_DIR / '15i_interp_and_gpu_probe_report.json').read_text(encoding='utf-8'))

    # 从 15I 报告精确提取原始 GPU 默认/保守代价（按 ijk 与 radius_mm==20.0, activation_mm==0.0 匹配）
    gp_b2 = r15i.get('gpu_probes_b2_occ_bottle', {})
    def _extract_gpu_r20_by_ijk(mode_key: str) -> dict[tuple[float, float, float], dict[str, Any]]:
        out_m: dict[tuple[float, float, float], dict[str, Any]] = {}
        for item in gp_b2.get(mode_key, {}).get('probes', []):
            ijk_t = tuple(round(float(v), 4) for v in item.get('ijk', ()))
            for qv in item.get('queries', {}).values():
                if abs(float(qv.get('radius_mm', -1.0)) - 20.0) < 1e-3 and abs(float(qv.get('activation_mm', -1.0))) < 1e-3:
                    out_m[ijk_t] = qv
                    break
        return out_m

    gpu_def_r20 = _extract_gpu_r20_by_ijk('gpu_default_unknown_free')
    gpu_con_r20 = _extract_gpu_r20_by_ijk('gpu_conservative_unknown_occupied_m5mm')

    # 在 B2 瓶子主图深未知区找一个远离任何已知障碍的纯未知体素，验证不会把纯未知误报成确认碰撞
    eff_b2 = g_b2_bottle._effective_voxel_observed_mask()
    deep_unk_ijk = [70, 70, 50]
    if bool(eff_b2[deep_unk_ijk[0], deep_unk_ijk[1], deep_unk_ijk[2]]):
        raise RuntimeError(f'Expected deep_unk_ijk={deep_unk_ijk} to be unobserved in B2 bottle map.')

    probes_spec = [
        {'name': 'known_inside_(27,45,6)_r20', 'ijk_key': 'known_inside_center', 'voxel_ijk': [27, 45, 6], 'world_xyz': _ijk_to_world(g_b2_bottle, [27, 45, 6]), 'radius_m': 0.020},
        {'name': 'mixed_boundary_(27.25,45,6)_r20', 'ijk_key': 'mixed_boundary_x_plus_2.5mm', 'voxel_ijk': [27.25, 45, 6], 'world_xyz': _ijk_to_world(g_b2_bottle, [27.25, 45, 6]), 'radius_m': 0.020},
        {'name': 'mixed_boundary_(27.25,45,6)_r1', 'ijk_key': 'mixed_boundary_x_plus_2.5mm_r1', 'voxel_ijk': [27.25, 45, 6], 'world_xyz': _ijk_to_world(g_b2_bottle, [27.25, 45, 6]), 'radius_m': 0.001},
        {'name': 'unknown_voxel_(28,45,6)_r20', 'ijk_key': 'unknown_adjacent_x_plus_10mm', 'voxel_ijk': [28, 45, 6], 'world_xyz': _ijk_to_world(g_b2_bottle, [28, 45, 6]), 'radius_m': 0.020},
        {'name': 'unknown_voxel_(28,45,6)_r5', 'ijk_key': 'unknown_adjacent_x_plus_10mm_r5', 'voxel_ijk': [28, 45, 6], 'world_xyz': _ijk_to_world(g_b2_bottle, [28, 45, 6]), 'radius_m': 0.005},
        {'name': 'deep_pure_unknown_(70,70,50)_r20', 'ijk_key': 'deep_pure_unknown', 'voxel_ijk': deep_unk_ijk, 'world_xyz': _ijk_to_world(g_b2_bottle, deep_unk_ijk), 'radius_m': 0.020},
    ]
    probe_results = verify_world_sphere_probes(g_b2_bottle, probes_spec)
    for pr in probe_results:
        k_ijk = tuple(round(float(v), 4) for v in pr['voxel_ijk'])
        if k_ijk in gpu_def_r20 and abs(pr['radius_mm'] - 20.0) < 1e-6:
            drow = gpu_def_r20[k_ijk]
            crow = gpu_con_r20.get(k_ijk, {})
            pr['historical_15i_gpu_r20_act0'] = {
                'default_mode_in_collision': drow.get('in_collision'),
                'default_mode_cost_mm': drow.get('cost_mm'),
                'conservative_mode_in_collision': crow.get('in_collision'),
                'conservative_mode_cost_mm': crow.get('cost_mm'),
            }
        else:
            pr['historical_15i_gpu_r20_act0'] = None

    # --- 对照 2：去邻罐 6 条反例轨迹放回各自含邻罐主图（固定构型，不重规划） + 冻结后参考邻罐评分 ---
    im_bottle = json.loads((HIST_15DEF_15E_DIR / 'inputs/occ_bottle_1view_yoloe_broad_pred_input.json').read_text(encoding='utf-8'))
    ob_npz = M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz'
    neighbor_counterexamples: list[dict[str, Any]] = []
    for bkey, bdir, g_main in (('b1', 'b1_curobo', g_b1_bottle), ('b2', 'b2_nvblox', g_b2_bottle)):
        for cid in ('0024', '0035', '0038'):
            tpath = HIST_15DEF_15E_DIR / 'trajectories' / f'occ_bottle_diag_no_nb__edgegrasp_std__edgegrasp_std_{cid}__{bkey}_neighbor_removed_diag_only.npz'
            tr = load_saved_trajectory_readonly(tpath)
            ver = verify_pregrasp_trajectory(
                q_traj_rad=tr['q_traj_rad'],
                base_pose_w=tr['base_pose_w'],
                pregrasp_opening_m=tr['pregrasp_opening_m'],
                esdf_grid=g_main,
                static_fixture_shapes=im_bottle['static_fixture_shapes'],
                predicted_target_proxy=im_bottle['predicted_target_proxy'],
                q_start_expected_rad=tr['q_start_rad'],
            )
            # 冻结判定后，再隔离用参考邻罐可见点云评分
            posthoc = score_trajectory_against_ref_neighbor_cloud_posthoc(
                frame_npz_path=ob_npz,
                q_traj_rad=tr['q_traj_rad'],
                base_pose_w=tr['base_pose_w'],
                pregrasp_opening_m=tr['pregrasp_opening_m'],
            )
            neighbor_counterexamples.append({
                'case_id': f'occ_bottle_no_nb_{cid}_{bkey}_on_main_map',
                'backend': bdir,
                'candidate_id': f'edgegrasp_std_{cid}',
                'trajectory_file': str(tpath.relative_to(ROOT)),
                'verification': ver,
                'posthoc_ref_neighbor_score': posthoc,
            })

    # --- 对照 3：杯 0038 (B1/B2) + 瓶 0034 (B1/B2) 主轨迹核验（含未过滤原图与过滤重建图固定路径对照） ---
    im_c06 = json.loads((HIST_15GHI_C06_DIR / 'inputs/C06_mug_1view_front_mid_yoloe_broad_pred_input.json').read_text(encoding='utf-8'))
    g_c06_b1_unfilt = load_esdf_grid_npz(HIST_15GHI_C06_DIR / 'maps/b1_curobo/C06_front_mid_1view_env_pred_excluded.npz')
    g_c06_b2_unfilt = load_esdf_grid_npz(HIST_15GHI_C06_DIR / 'maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz')

    main_traj_specs: list[tuple[str, str, Path, UniformESDFGrid, dict, bool]] = [
        (
            'C06_0038_b1_unfiltered_preexisting',
            'b1_curobo',
            HIST_15GHI_C06_DIR / 'trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__b1_curobo_hybrid.npz',
            g_c06_b1_unfilt,
            im_c06,
            False,
        ),
        (
            'C06_0038_b2_unfiltered_preexisting',
            'b2_nvblox',
            HIST_15GHI_C06_DIR / 'trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__b2_nvblox_hybrid.npz',
            g_c06_b2_unfilt,
            im_c06,
            False,
        ),
        (
            'occ_bottle_0034_b1_unfiltered_preexisting',
            'b1_curobo',
            HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b1_curobo_hybrid.npz',
            g_b1_bottle,
            im_bottle,
            False,
        ),
        (
            'occ_bottle_0034_b2_unfiltered_preexisting',
            'b2_nvblox',
            HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b2_nvblox_hybrid.npz',
            g_b2_bottle,
            im_bottle,
            False,
        ),
    ]
    # 若 16C 已重建过滤版地图，增加固定路径对照（明确标注需重新生成）
    for bkey in ('b2_nvblox', 'b1_curobo'):
        p_c06_f = rebuilt_maps_paths.get(bkey, {}).get('C06_front_mid_1view_robot_filtered')
        if p_c06_f is not None and p_c06_f.is_file():
            main_traj_specs.append((
                f'C06_0038_{bkey[:2]}_robot_filtered_fixed_path_cmp',
                bkey,
                HIST_15GHI_C06_DIR / f'trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__{bkey}_hybrid.npz',
                load_esdf_grid_npz(p_c06_f),
                im_c06,
                True,
            ))
        p_ob_f = rebuilt_maps_paths.get(bkey, {}).get('occ_bottle_1view_robot_filter_wrist_rigid_diag')
        if p_ob_f is not None and p_ob_f.is_file():
            main_traj_specs.append((
                f'occ_bottle_0034_{bkey[:2]}_robot_filtered_wrist_diag_cmp',
                bkey,
                HIST_15DEF_15E_DIR / f'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__{bkey}_hybrid.npz',
                load_esdf_grid_npz(p_ob_f),
                im_bottle,
                True,
            ))

    main_trajectories_audit: list[dict[str, Any]] = []
    for case_id, bdir, tpath, g_obj, im_obj, is_filtered_cmp in main_traj_specs:
        tr = load_saved_trajectory_readonly(tpath)
        ver_strict = verify_pregrasp_trajectory(
            q_traj_rad=tr['q_traj_rad'],
            base_pose_w=tr['base_pose_w'],
            pregrasp_opening_m=tr['pregrasp_opening_m'],
            esdf_grid=g_obj,
            static_fixture_shapes=im_obj['static_fixture_shapes'],
            predicted_target_proxy=im_obj['predicted_target_proxy'],
            q_start_expected_rad=tr['q_start_rad'],
            config=PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR),
        )
        ver_static_oob = verify_pregrasp_trajectory(
            q_traj_rad=tr['q_traj_rad'],
            base_pose_w=tr['base_pose_w'],
            pregrasp_opening_m=tr['pregrasp_opening_m'],
            esdf_grid=g_obj,
            static_fixture_shapes=im_obj['static_fixture_shapes'],
            predicted_target_proxy=im_obj['predicted_target_proxy'],
            q_start_expected_rad=tr['q_start_rad'],
            config=PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED),
        )
        main_trajectories_audit.append({
            'case_id': case_id,
            'backend': bdir,
            'map_robot_filtered': bool(is_filtered_cmp),
            'trajectory_requires_regeneration': bool(is_filtered_cmp),
            'trajectory_file': str(tpath.relative_to(ROOT)),
            'verification_default_strict': ver_strict,
            'verification_oob_static_declared_cmp': {
                'overall_status': ver_static_oob['overall_status'],
                'issue_categories': ver_static_oob['issue_categories'],
                'first_insufficient_evidence': ver_static_oob['first_insufficient_evidence'],
            },
        })

    # --- 对照 4：4 组最小可控几何基准（零放宽默认配置） ---
    bp_syn = (0.28, 0.0, 0.0)
    q_a = np.deg2rad(np.array([-10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
    q_b = np.deg2rad(np.array([+10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
    q_syn = np.vstack([q_a, q_b])
    T_p_syn = np.eye(4, dtype=np.float64)
    T_p_syn[:3, 3] = np.array([1.05, 0.0, 0.55], dtype=np.float64)
    proxy_syn = {'shape': 'cuboid', 'size_xyz': [0.06, 0.06, 0.08], 'world_pose_4x4': T_p_syn.tolist()}

    model = get_cached_sphere_model()
    sph_mid, _ = model.compute_world_spheres(0.5 * (q_a + q_b), bp_syn, 0.060)
    sph_end, _ = model.compute_world_spheres(q_b, bp_syn, 0.060)
    mid_xyz = tuple(float(v) for v in sph_mid[-1, :3])
    end_xyz = tuple(float(v) for v in sph_end[-1, :3])

    g_free = _make_controlled_benchmark_grid(name='min_bench_known_free')
    g_thin_end = _make_controlled_benchmark_grid(name='min_bench_known_thin_obs', obstacle_box=(end_xyz, (0.020, 0.060, 0.060)))
    g_unk_end = _make_controlled_benchmark_grid(name='min_bench_same_pos_unknown', unknown_box=(end_xyz, (0.060, 0.060, 0.060)), unknown_fill_value_m=10.0)
    g_thin_mid = _make_controlled_benchmark_grid(name='min_bench_between_wp_thin_obs', obstacle_box=(mid_xyz, (0.040, 0.020, 0.080)))

    b_free = verify_pregrasp_trajectory(q_traj_rad=q_syn, base_pose_w=bp_syn, pregrasp_opening_m=0.060, esdf_grid=g_free, static_fixture_shapes=[], predicted_target_proxy=proxy_syn, q_start_expected_rad=q_a)
    b_obs = verify_pregrasp_trajectory(q_traj_rad=q_syn, base_pose_w=bp_syn, pregrasp_opening_m=0.060, esdf_grid=g_thin_end, static_fixture_shapes=[], predicted_target_proxy=proxy_syn, q_start_expected_rad=q_a)
    b_unk = verify_pregrasp_trajectory(q_traj_rad=q_syn, base_pose_w=bp_syn, pregrasp_opening_m=0.060, esdf_grid=g_unk_end, static_fixture_shapes=[], predicted_target_proxy=proxy_syn, q_start_expected_rad=q_a)
    b_mid = verify_pregrasp_trajectory(q_traj_rad=q_syn, base_pose_w=bp_syn, pregrasp_opening_m=0.060, esdf_grid=g_thin_mid, static_fixture_shapes=[], predicted_target_proxy=proxy_syn, q_start_expected_rad=q_a)
    b_mid_no_sub = verify_pregrasp_trajectory(
        q_traj_rad=q_syn, base_pose_w=bp_syn, pregrasp_opening_m=0.060, esdf_grid=g_thin_mid,
        static_fixture_shapes=[], predicted_target_proxy=proxy_syn, q_start_expected_rad=q_a,
        config=PregraspSafetyVerifierConfig(enable_continuous_subdivision=False, apply_swept_half_step_pad=False),
    )

    minimal_benchmarks = {
        '1_known_free_corridor': {
            'expected': STATUS_LIMITED_OFFLINE_PASS,
            'actual': b_free['overall_status'],
            'issue_categories': b_free['issue_categories'],
            'passed': bool(b_free['overall_status'] == STATUS_LIMITED_OFFLINE_PASS and b_free['allow_offline_pregrasp_pass']),
            'n_continuous_samples': b_free['trajectory_and_sampling']['n_continuous_samples_checked'],
            'min_finger_free_clearance_mm': b_free['by_part_continuous']['fingers']['vol_min_free_clearance_mm'],
        },
        '2_known_thin_obstacle_20mm': {
            'expected': STATUS_CONFIRMED_CONFLICT,
            'actual': b_obs['overall_status'],
            'issue_categories': b_obs['issue_categories'],
            'first_conflict': b_obs['first_conflict'],
            'passed': bool(b_obs['overall_status'] == STATUS_CONFIRMED_CONFLICT),
        },
        '3_same_position_unknown_plus10m_sentinel': {
            'expected': STATUS_INSUFFICIENT_EVIDENCE,
            'actual': b_unk['overall_status'],
            'issue_categories': b_unk['issue_categories'],
            'first_insufficient_evidence': b_unk['first_insufficient_evidence'],
            'passed': bool(b_unk['overall_status'] == STATUS_INSUFFICIENT_EVIDENCE and b_unk['issue_categories'] == [STATUS_INSUFFICIENT_EVIDENCE]),
        },
        '4_between_waypoints_thin_obstacle_20mm': {
            'expected': STATUS_CONFIRMED_CONFLICT,
            'actual_continuous_subdivision': b_mid['overall_status'],
            'actual_without_subdivision_ablation': b_mid_no_sub['overall_status'],
            'first_conflict': b_mid['first_conflict'],
            'passed': bool(b_mid['overall_status'] == STATUS_CONFIRMED_CONFLICT and b_mid_no_sub['overall_status'] == STATUS_LIMITED_OFFLINE_PASS),
        },
    }

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'eligible_for_physical_submission': False,
        'control_1_b2_boundary_probes': probe_results,
        'control_2_neighbor_removed_6_trajectories_on_main_map': neighbor_counterexamples,
        'control_2_all_6_rejected_as_confirmed_conflict': all(
            r['verification']['overall_status'] == STATUS_CONFIRMED_CONFLICT for r in neighbor_counterexamples
        ),
        'control_3_main_trajectories_mug_and_bottle': main_trajectories_audit,
        'control_4_minimal_controlled_benchmarks': minimal_benchmarks,
        'control_4_all_passed': all(v['passed'] for v in minimal_benchmarks.values()),
    }
    (out_16b / '16b_safety_verifier_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return report


# ---------------------------------------------------------------------------
# 16C：可选 GPU 过滤图重建 + 统一开发集回放 + 负例 + 汇总表 + 两张可视化图
# ---------------------------------------------------------------------------

def _maybe_rebuild_filtered_maps(out_dir: Path, *, mode: str) -> tuple[dict[str, dict[str, Path]], dict[str, Any]]:
    rebuilt: dict[str, dict[str, Path]] = {'b2_nvblox': {}, 'b1_curobo': {}}
    meta: dict[str, Any] = {'mode': mode, 'backends': {}}
    script = Path(__file__).resolve().parent / 'run_16c_build_filtered_maps.py'

    for backend, py_path, extra_env in (
        (
            'b2_nvblox',
            DEFAULT_ENV_NVBLOX_PY,
            {
                'LD_LIBRARY_PATH': f"{DEFAULT_ENV_NVBLOX_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(':'),
                'PYTHONNOUSERSITE': '1',
                'PYTHONPATH': str(ROOT),
            },
        ),
        (
            'b1_curobo',
            DEFAULT_ENV_CUROBO_PY,
            {
                'PYTHONPATH': f"{ROOT}:{ROOT / 'third_party' / 'curobo'}",
            },
        ),
    ):
        maps_dir = out_dir / '16c' / 'maps' / backend
        rep_json = maps_dir / f'{backend}_maps_report.json'

        if mode == 'use_existing':
            if rep_json.is_file():
                doc = json.loads(rep_json.read_text(encoding='utf-8'))
                for mid, info in doc.get('maps', {}).items():
                    rebuilt[backend][mid] = (out_dir / info['grid_file']).resolve()
                meta['backends'][backend] = {'status': 'loaded_existing_rebuilt_maps', 'n_maps': len(rebuilt[backend]), 'report': str(rep_json.relative_to(out_dir))}
            else:
                meta['backends'][backend] = {'status': 'not_found_existing_maps', 'n_maps': 0}
            continue

        if mode == 'skip':
            meta['backends'][backend] = {'status': 'skipped_by_flag', 'n_maps': 0}
            continue

        # mode == 'rebuild'
        if not py_path.is_file():
            meta['backends'][backend] = {
                'status': 'dependency_missing',
                'missing_python': str(py_path),
                'n_maps': 0,
            }
            continue

        env = os.environ.copy()
        env.update(extra_env)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(py_path), '-B', str(script), '--backend', backend, '--out-dir', str(out_dir)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        dt_s = round(time.perf_counter() - t0, 2)
        log_path = out_dir / 'logs' / f'16c_build_maps_{backend}.log'
        log_path.write_text((proc.stdout or '') + '\n' + (proc.stderr or ''), encoding='utf-8')
        if proc.returncode == 0 and rep_json.is_file():
            doc = json.loads(rep_json.read_text(encoding='utf-8'))
            for mid, info in doc.get('maps', {}).items():
                rebuilt[backend][mid] = (out_dir / info['grid_file']).resolve()
            meta['backends'][backend] = {
                'status': 'rebuilt_ok',
                'elapsed_s': dt_s,
                'n_maps': len(rebuilt[backend]),
                'report': str(rep_json.relative_to(out_dir)),
                'log': str(log_path.relative_to(out_dir)),
            }
        else:
            meta['backends'][backend] = {
                'status': 'rebuild_failed',
                'returncode': proc.returncode,
                'elapsed_s': dt_s,
                'log': str(log_path.relative_to(out_dir)),
                'stderr_tail': (proc.stderr or '')[-500:],
            }
    return rebuilt, meta


def run_16c_unified_replay(
    out_dir: Path,
    lut_15a: dict[tuple[str, str], dict[str, Any]],
    rebuilt_maps_paths: dict[str, dict[str, Path]],
    rebuild_meta: dict[str, Any],
) -> dict[str, Any]:
    out_16c = out_dir / '16c'
    out_16c.mkdir(parents=True, exist_ok=True)

    im_c06 = json.loads((HIST_15GHI_C06_DIR / 'inputs/C06_mug_1view_front_mid_yoloe_broad_pred_input.json').read_text(encoding='utf-8'))
    im_ob = json.loads((HIST_15DEF_15E_DIR / 'inputs/occ_bottle_1view_yoloe_broad_pred_input.json').read_text(encoding='utf-8'))
    om_c01 = json.loads((OBS_REPLAY_DIR / 'C01_table_simple_box/online_meta.json').read_text(encoding='utf-8'))
    om_c10 = json.loads((OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor/online_meta.json').read_text(encoding='utf-8'))

    gstate_reset = GripperCaptureState(
        source='inferred_script_reset',
        opening_m=PARALLEL_FINGER_MAX_GAP_M,
        provenance='Historical NPZ lacks measured gripper field; reset HOLD(open=0.088 m) traceable from capture script + gripper.yaml',
    )

    scenes_results: dict[str, Any] = {}

    # 1) C06 SV_front_mid 单视（未过滤预存图 + 若已重建则含 16A 过滤新版本图固定路径对照）
    fid_c06 = 'obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid'
    c06_fr = load_replay_frame_readonly(OBS_REPLAY_DIR / 'C06_shelf_mug_handle_side/view_0_SV_front_mid.npz', view_name='SV_front_mid', frame_id=fid_c06)
    c06_pred = load_prediction_npz_readonly(HIST_15A_DIR / 'pred_masks/a1_yoloe_broad' / f'{fid_c06}.npz', aux_record=lut_15a.get((fid_c06, 'a1_yoloe_broad')))
    c06_t_b2 = load_saved_trajectory_readonly(HIST_15GHI_C06_DIR / 'trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__b2_nvblox_hybrid.npz')
    c06_t_b1 = load_saved_trajectory_readonly(HIST_15GHI_C06_DIR / 'trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__b1_curobo_hybrid.npz')
    c06_maps: dict[str, Any] = {
        'b2_unfiltered': HIST_15GHI_C06_DIR / 'maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz',
        'b1_unfiltered': HIST_15GHI_C06_DIR / 'maps/b1_curobo/C06_front_mid_1view_env_pred_excluded.npz',
    }
    c06_trajs: list[dict[str, Any]] = [
        {'trajectory_id': '0038_b2_on_unfiltered', 'map_key': 'b2_unfiltered', 'trajectory': c06_t_b2, 'baseline_target_points_count': 24473},
        {'trajectory_id': '0038_b1_on_unfiltered', 'map_key': 'b1_unfiltered', 'trajectory': c06_t_b1, 'baseline_target_points_count': 24473},
    ]
    if 'C06_front_mid_1view_robot_filtered' in rebuilt_maps_paths['b2_nvblox']:
        c06_maps['b2_robot_filtered'] = rebuilt_maps_paths['b2_nvblox']['C06_front_mid_1view_robot_filtered']
        c06_trajs.append({'trajectory_id': '0038_b2_on_robot_filtered', 'map_key': 'b2_robot_filtered', 'trajectory': c06_t_b2, 'baseline_target_points_count': 24473})
    if 'C06_front_mid_1view_robot_filtered' in rebuilt_maps_paths['b1_curobo']:
        c06_maps['b1_robot_filtered'] = rebuilt_maps_paths['b1_curobo']['C06_front_mid_1view_robot_filtered']
        c06_trajs.append({'trajectory_id': '0038_b1_on_robot_filtered', 'map_key': 'b1_robot_filtered', 'trajectory': c06_t_b1, 'baseline_target_points_count': 24473})

    scenes_results['C06_mug_1view_front_mid'] = run_single_scene_offline_replay(
        scene_id='C06_mug_1view_front_mid',
        target_class='mug',
        expected_match_mode='broad',
        frame_inputs=[{'frame': c06_fr, 'prediction': c06_pred}],
        static_fixture_shapes=im_c06['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        esdf_maps=c06_maps,
        predicted_target_proxy=im_c06['predicted_target_proxy'],
        trajectories_to_verify=c06_trajs,
    )

    # 2) occ_bottle 单视（默认严格同步策略：检出 19.4mm/2.37deg 漂移不删点，核验主轨迹 0034 + 去邻罐 6 反例）
    fid_ob = 'm2b1_obs_cache_17__occ_bottle_V_side_oblique'
    ob_fr = load_replay_frame_readonly(M2B1_CACHE_DIR / 'occ_bottle_V_side_oblique.npz', view_name='occ_bottle_V_side_oblique', frame_id=fid_ob)
    ob_pred = load_prediction_npz_readonly(HIST_15A_DIR / 'pred_masks/a1_yoloe_broad' / f'{fid_ob}.npz', aux_record=lut_15a.get((fid_ob, 'a1_yoloe_broad')))
    ob_maps: dict[str, Any] = {
        'b2_main': HIST_15DEF_15E_DIR / 'maps/b2_nvblox/occ_bottle_env_pred_excluded.npz',
        'b1_main': HIST_15DEF_15E_DIR / 'maps/b1_curobo/occ_bottle_env_pred_excluded.npz',
    }
    ob_trajs: list[dict[str, Any]] = [
        {'trajectory_id': '0034_main_b2', 'map_key': 'b2_main', 'trajectory': load_saved_trajectory_readonly(HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b2_nvblox_hybrid.npz'), 'baseline_target_points_count': 21372},
        {'trajectory_id': '0034_main_b1', 'map_key': 'b1_main', 'trajectory': load_saved_trajectory_readonly(HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b1_curobo_hybrid.npz'), 'baseline_target_points_count': 21372},
    ]
    for bkey, mkey in (('b2', 'b2_main'), ('b1', 'b1_main')):
        for cid in ('0024', '0035', '0038'):
            ob_trajs.append({
                'trajectory_id': f'{cid}_no_nb_counterexample_{bkey}',
                'map_key': mkey,
                'trajectory': load_saved_trajectory_readonly(HIST_15DEF_15E_DIR / f'trajectories/occ_bottle_diag_no_nb__edgegrasp_std__edgegrasp_std_{cid}__{bkey}_neighbor_removed_diag_only.npz'),
                'baseline_target_points_count': 21372,
            })

    scenes_results['occ_bottle_1view_side_oblique'] = run_single_scene_offline_replay(
        scene_id='occ_bottle_1view_side_oblique',
        target_class='bottle',
        expected_match_mode='broad',
        frame_inputs=[{'frame': ob_fr, 'prediction': ob_pred}],
        static_fixture_shapes=im_ob['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False),
        esdf_maps=ob_maps,
        predicted_target_proxy=im_ob['predicted_target_proxy'],
        trajectories_to_verify=ob_trajs,
    )

    # 3) 负例：C01 YOLOE 漏检（停止候选与目标排除，环境障碍继续建图）
    fid_c01 = 'obs_replay_v1__C01_table_simple_box__SV_front_mid'
    c01_fr = load_replay_frame_readonly(OBS_REPLAY_DIR / 'C01_table_simple_box/view_0_SV_front_mid.npz', view_name='SV_front_mid', frame_id=fid_c01)
    c01_pred = load_prediction_npz_readonly(HIST_15A_DIR / 'pred_masks/a1_yoloe_broad' / f'{fid_c01}.npz', aux_record=lut_15a.get((fid_c01, 'a1_yoloe_broad')))
    c01_maps: dict[str, Any] = {}
    if 'C01_neg_not_detected_env_map' in rebuilt_maps_paths['b2_nvblox']:
        c01_maps['b2_env_only'] = rebuilt_maps_paths['b2_nvblox']['C01_neg_not_detected_env_map']
    if 'C01_neg_not_detected_env_map' in rebuilt_maps_paths['b1_curobo']:
        c01_maps['b1_env_only'] = rebuilt_maps_paths['b1_curobo']['C01_neg_not_detected_env_map']
    scenes_results['neg_C01_not_detected'] = run_single_scene_offline_replay(
        scene_id='neg_C01_not_detected',
        target_class='box',
        expected_match_mode='broad',
        frame_inputs=[{'frame': c01_fr, 'prediction': c01_pred}],
        static_fixture_shapes=om_c01['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        esdf_maps=c01_maps,
        predicted_target_proxy=None,
        trajectories_to_verify=[],
    )

    # 4) 负例：C10 YOLO26 不支持类别（停止候选与目标排除，环境障碍继续建图）
    fid_c10 = 'obs_replay_v1__C10_shelf_pudding_corridor_neighbor__SV_front_mid'
    c10_fr = load_replay_frame_readonly(OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor/view_0_SV_front_mid.npz', view_name='SV_front_mid', frame_id=fid_c10)
    c10_pred = load_prediction_npz_readonly(HIST_15A_DIR / 'pred_masks/a2_yolo26_strict' / f'{fid_c10}.npz', aux_record=lut_15a.get((fid_c10, 'a2_yolo26_strict')))
    c10_maps: dict[str, Any] = {
        'b2_hist_env_only': HIST_15DEF_15E_DIR / 'maps/b2_nvblox/C10_env_no_target_excluded.npz',
    }
    if 'C10_neg_unsupported_env_map' in rebuilt_maps_paths['b2_nvblox']:
        c10_maps['b2_robot_filtered_env_only'] = rebuilt_maps_paths['b2_nvblox']['C10_neg_unsupported_env_map']
    if 'C10_neg_unsupported_env_map' in rebuilt_maps_paths['b1_curobo']:
        c10_maps['b1_robot_filtered_env_only'] = rebuilt_maps_paths['b1_curobo']['C10_neg_unsupported_env_map']
    scenes_results['neg_C10_unsupported_category'] = run_single_scene_offline_replay(
        scene_id='neg_C10_unsupported_category',
        target_class='box',
        expected_match_mode='strict',
        frame_inputs=[{'frame': c10_fr, 'prediction': c10_pred}],
        static_fixture_shapes=om_c10['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        esdf_maps=c10_maps,
        predicted_target_proxy=None,
        trajectories_to_verify=[],
    )

    # 5) 负例：旧站位 base_footprint 地图（底盘移位 20 cm 仍复用旧站位 base_footprint 地图 -> INPUT_INVALID）
    g_c06_stale_base = load_esdf_grid_npz(
        HIST_15GHI_C06_DIR / 'maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz'
    ).transform_to_base_frame((0.48, 0.0, 0.0))
    scenes_results['neg_stale_base_pose_map'] = run_single_scene_offline_replay(
        scene_id='neg_stale_base_pose_map',
        target_class='mug',
        expected_match_mode='broad',
        frame_inputs=[{'frame': c06_fr, 'prediction': c06_pred}],
        static_fixture_shapes=im_c06['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        esdf_maps={'b2_stale_base_pose_0.48m': g_c06_stale_base},
        predicted_target_proxy=im_c06['predicted_target_proxy'],
        trajectories_to_verify=[{'trajectory_id': '0038_on_stale_base_map', 'map_key': 'b2_stale_base_pose_0.48m', 'trajectory': c06_t_b2}],
    )

    # 6) 负例：起点超舒适限位（复用旧 C06 SV_left_oblique J4=-65.72 deg 作为轨迹起点 -> CONFIRMED_CONFLICT）
    c06_left_fr = load_replay_frame_readonly(
        OBS_REPLAY_DIR / 'C06_shelf_mug_handle_side/view_1_SV_left_oblique.npz',
        view_name='SV_left_oblique',
        frame_id='obs_replay_v1__C06_shelf_mug_handle_side__SV_left_oblique',
    )
    traj_bad_start = dict(c06_t_b2)
    q_bad_traj = c06_t_b2['q_traj_rad'].copy()
    q_bad_traj[0] = c06_left_fr['q_view_actual']
    traj_bad_start['q_traj_rad'] = q_bad_traj
    traj_bad_start['q_start_rad'] = c06_left_fr['q_view_actual'].copy()
    scenes_results['neg_start_comfort_limit_violation'] = run_single_scene_offline_replay(
        scene_id='neg_start_comfort_limit_violation',
        target_class='mug',
        expected_match_mode='broad',
        frame_inputs=[{'frame': c06_fr, 'prediction': c06_pred}],
        static_fixture_shapes=im_c06['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
        esdf_maps={'b2_unfiltered': HIST_15GHI_C06_DIR / 'maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz'},
        predicted_target_proxy=im_c06['predicted_target_proxy'],
        trajectories_to_verify=[{'trajectory_id': 'traj_from_left_oblique_j4_viol', 'map_key': 'b2_unfiltered', 'trajectory': traj_bad_start}],
    )

    # 7) 负例：预测帧号错配（复用 Codex 只读 fixture 瓶子错帧号/oracle 预测）
    fix_ob_pred = load_prediction_npz_readonly(
        HIST_CODEX_DEF_DIR / 'fixture/pred_masks/a1_yoloe_broad/m2b1_obs_cache_17__occ_bottle_V_side_oblique.npz',
        aux_record=None,
    )
    scenes_results['neg_frame_id_mismatch_fixture'] = run_single_scene_offline_replay(
        scene_id='neg_frame_id_mismatch_fixture',
        target_class='bottle',
        expected_match_mode='broad',
        frame_inputs=[{'frame': ob_fr, 'prediction': fix_ob_pred}],
        static_fixture_shapes=im_ob['static_fixture_shapes'],
        floor_z_m=0.50,
        gripper_state=gstate_reset,
        robot_filter_config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=False),
        esdf_maps={'b2_main': HIST_15DEF_15E_DIR / 'maps/b2_nvblox/occ_bottle_env_pred_excluded.npz'},
        predicted_target_proxy=im_ob['predicted_target_proxy'],
        trajectories_to_verify=[{
            'trajectory_id': '0034_with_mismatched_fixture_pred',
            'map_key': 'b2_main',
            'trajectory': load_saved_trajectory_readonly(HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b2_nvblox_hybrid.npz'),
        }],
    )

    # 生成 16C 结构化汇总表（JSON + CSV）
    summary_rows: list[dict[str, Any]] = []
    for sid, sc in scenes_results.items():
        fr0 = sc['per_frame'][0]
        rf0 = fr0['robot_filter_summary']
        gate0 = fr0['bound_record']['gate']
        tsum = sc['trajectory_summary']

        first_block_str = '无（待观测补足）'
        unk_oob_src = '—'
        needed_obs = '—'
        statuses = [f"{t['trajectory_id']}:{t['verification']['overall_status']}" for t in sc['trajectories']]

        if not sc['perception_passed_any']:
            first_block_str = f"感知门控拦截: {sc['stopped_reason']}"
            unk_oob_src = '识别未通过，保留全部环境深度'
            needed_obs = '目标检测恢复或类别词表支持（补观/微调）'
        elif sc['trajectories']:
            # 选最具代表性的首条轨迹提取首个阻塞/缺证据信息
            t0_ver = sc['trajectories'][0]['verification']
            if t0_ver['overall_status'] == STATUS_INPUT_INVALID:
                first_block_str = f"输入无效: {'; '.join(t0_ver['input_invalid_reasons'][:2])}"
                unk_oob_src = '未进入几何核验'
                needed_obs = '修正站位/地图坐标系或输入绑定'
            elif t0_ver['first_conflict'] is not None:
                fc = t0_ver['first_conflict']
                first_block_str = f"{fc['category']} @ seg={fc['seg_idx']} {fc['link']} pos={fc['world_pos_m']}"
            elif t0_ver['first_task_zone_insufficient_evidence'] is not None:
                fi = t0_ver['first_task_zone_insufficient_evidence']
                first_block_str = f"任务区缺证据 @ seg={fi['seg_idx']} {fi['link']} pos={fi['world_pos_m']} ({fi['evidence_source']})"
            elif t0_ver['first_insufficient_evidence'] is not None:
                fi = t0_ver['first_insufficient_evidence']
                first_block_str = f"缺证据 @ seg={fi['seg_idx']} {fi['link']} pos={fi['world_pos_m']} ({fi['evidence_source']})"

            if t0_ver['overall_status'] != STATUS_INPUT_INVALID:
                oob_info = t0_ver.get('outside_grid_evidence', {})
                by_p = t0_ver.get('by_part_continuous', {})
                f_unk = by_p.get('fingers', {}).get('vol_unknown_in_bounds', 0)
                w_unk = by_p.get('wrist', {}).get('vol_unknown_in_bounds', 0)
                rear_oob = oob_info.get('rear_parts_out_of_local_grid', False)
                unk_oob_src = f"图内未知(指={f_unk},腕={w_unk}); 图外后段={rear_oob}(静态+自碰已覆,缺动态传感)"
                if sid.startswith('C06'):
                    needed_obs = '合法舒适侧斜视补观（覆盖杯侧后/腕指走廊）+ 过滤右指尖后重规划'
                elif sid.startswith('occ_bottle'):
                    needed_obs = '合法多视补观（覆盖邻罐后方及瓶侧夹指/腕部未知带）+ 修正采集底盘同步'
                else:
                    needed_obs = '修正非法起点/输入后重新规划与核验'

        summary_rows.append({
            'scene_id': sid,
            'target_class': sc['target_class'],
            'perception_status': f"{'PASS' if sc['perception_passed_any'] else 'BLOCKED'} ({gate0['gate_reason'][:60]})",
            'target_points_before_after': f"{sc['target_3d_points_before_robot_filter']} -> {sc['target_3d_points_after_robot_filter']}",
            'robot_filter_effect': (
                f"sync_ok={rf0['pose_sync']['pose_sync_ok']}({rf0['pose_sync']['sync_pos_err_mm']}mm/"
                f"{rf0['pose_sync']['sync_rot_err_deg']}deg), conf_excl={rf0['n_confirmed_robot_pixels']}px, "
                f"ambig={rf0['n_ambiguous_robot_pixels']}px, tgt_conflict={rf0['target_robot_conflict_pixels']}px"
            ),
            'maps_loaded': ', '.join(
                f"{k}(filt={v.get('robot_body_mask_applied')},hash={v.get('map_version_hash')})"
                for k, v in sc['maps_meta'].items() if v.get('loaded')
            ) or 'none',
            'trajectories_pass_over_total': f"{tsum['n_limited_offline_pass']}/{tsum['n_trajectories_checked']} (conf={tsum['n_confirmed_conflict']},insuff={tsum['n_insufficient_evidence']},inv={tsum['n_input_invalid']})",
            'trajectory_statuses': '; '.join(statuses) if statuses else 'none_stopped_at_perception',
            'first_blocking_location': first_block_str,
            'unknown_or_oob_source': unk_oob_src,
            'observation_still_needed': needed_obs,
            'eligible_for_physical_submission': False,
        })

    (out_16c / 'summary_table.json').write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    with (out_16c / 'summary_table.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 只读引用 15G 舒适斜视备选（保留为实验结果，不改公共表、不伪造新视角）
    r15g_path = HIST_15GHI_DIR / '15g/15g_limits_and_oblique_report.json'
    oblique_15g_ref = None
    if r15g_path.is_file():
        r15g = json.loads(r15g_path.read_text(encoding='utf-8'))
        oblique_15g_ref = {
            'source_report': str(r15g_path.relative_to(ROOT)),
            'public_table_modified': False,
            'historical_images_paired_with_new_viewpoints': False,
            'n_left_alternatives': len(r15g.get('oblique_comfort_alternatives', {}).get('left', [])),
            'n_right_alternatives': len(r15g.get('oblique_comfort_alternatives', {}).get('right', [])),
        }

    # 两张 16C 可读交付图（杯 C06 & 瓶 occ_bottle）
    viz_dir = out_dir / 'viz'
    viz_dir.mkdir(parents=True, exist_ok=True)
    _plot_c06_replay_safety_figure(
        viz_dir / 'c06_mug_replay_safety.png',
        scenes_results['C06_mug_1view_front_mid'],
        rebuilt_maps_paths,
        im_c06,
        c06_t_b2,
    )
    _plot_occ_bottle_replay_safety_figure(
        viz_dir / 'occ_bottle_replay_safety.png',
        scenes_results['occ_bottle_1view_side_oblique'],
        im_ob,
    )

    # 剥离不可序列化的 _runtime_artifacts
    clean_scenes = {
        sid: {k: v for k, v in sc.items() if k != '_runtime_artifacts'}
        for sid, sc in scenes_results.items()
    }
    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'eligible_for_physical_submission': False,
        'gpu_map_rebuild_meta': rebuild_meta,
        'preserved_15g_oblique_alternatives_ref': oblique_15g_ref,
        'summary_table': summary_rows,
        'scenes': clean_scenes,
        'visualizations': {
            'c06_mug': str((viz_dir / 'c06_mug_replay_safety.png').relative_to(out_dir)),
            'occ_bottle': str((viz_dir / 'occ_bottle_replay_safety.png').relative_to(out_dir)),
        },
    }
    (out_16c / '16c_unified_replay_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    return report


# ---------------------------------------------------------------------------
# 可视化工具（高 DPI、中文字体回退、RGB 叠加 + 俯视 ESDF 切片）
# ---------------------------------------------------------------------------

def _configure_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    preferred = ['Noto Sans CJK JP', 'Droid Sans Fallback', 'AR PL UMing CN', 'DejaVu Sans']
    avail = {f.name for f in fm.fontManager.ttflist}
    chosen = [f for f in preferred if f in avail]
    if chosen:
        plt.rcParams['font.sans-serif'] = chosen + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def _project_points_to_image(pts_w: np.ndarray, T_world_optical: np.ndarray, K: np.ndarray, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    T_ow = np.linalg.inv(np.asarray(T_world_optical, dtype=np.float64))
    pc = pts @ T_ow[:3, :3].T + T_ow[:3, 3]
    zc = pc[:, 2]
    ok_z = zc > 0.03
    u = np.full((len(pts),), np.nan)
    v = np.full((len(pts),), np.nan)
    if ok_z.any():
        u[ok_z] = K[0, 0] * (pc[ok_z, 0] / zc[ok_z]) + K[0, 2]
        v[ok_z] = K[1, 1] * (pc[ok_z, 1] / zc[ok_z]) + K[1, 2]
    H, W = hw
    in_img = ok_z & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, in_img


def _plot_16a_diagnostics(out_path: Path, real_comparisons: dict[str, Any]) -> None:
    plt = _configure_matplotlib()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=160)
    for row_i, (label, title_cn) in enumerate([
        ('C06_SV_front_mid', 'C06 杯子 (SV_front_mid，同步误差 0.27mm)'),
        ('occ_bottle_V_side_oblique', 'occ_bottle 瓶子 (同步偏移 19.4mm / 2.37°)'),
    ]):
        rec = real_comparisons[label]
        fr = rec['_frame_obj']
        rf_t = rec['_rf_trace_obj']
        rgb = fr['rgb']
        d = fr['depth_m']
        vd = fr['valid_depth']

        # 底部放大窗口：v=[445, 480), u=[100, 320)
        v0, v1, u0, u1 = 445, 480, 100, 320
        ax0, ax1, ax2 = axes[row_i]

        # 列 1：底部 RGB + 碰撞 OBB 轮廓 + 深度一致右指尖
        crop_rgb = rgb[v0:v1, u0:u1].copy()
        proj_c = rf_t['robot_projected_mask'][v0:v1, u0:u1]
        conf_c = rf_t['robot_confirmed_mask'][v0:v1, u0:u1]
        behind_c = rf_t['behind_robot_approx_kept_mask'][v0:v1, u0:u1]
        ax0.imshow(crop_rgb, extent=[u0, u1, v1, v0], aspect='auto')
        ax0.contour(np.arange(u0, u1), np.arange(v0, v1), proj_c.astype(float), levels=[0.5], colors=['#FFD400'], linewidths=1.4, linestyles='--')
        ov = np.zeros((*conf_c.shape, 4), dtype=float)
        ov[conf_c] = [1.0, 0.0, 0.8, 0.65]
        ax0.imshow(ov, extent=[u0, u1, v1, v0], aspect='auto')
        ax0.set_title(f'{title_cn}\n底部放大: 黄虚线=OBB投影({int(proj_c.sum())}px), 洋红=深度一致本体({int(conf_c.sum())}px)', fontsize=9.5)
        ax0.set_xlabel('u (px)')
        ax0.set_ylabel('v (px)')

        # 列 2：实测深度 vs 预测本体深度
        d_show = np.where(vd[v0:v1, u0:u1], d[v0:v1, u0:u1] * 1000.0, np.nan)
        im1 = ax1.imshow(d_show, extent=[u0, u1, v1, v0], aspect='auto', cmap='turbo', vmin=120, vmax=450)
        ax1.contour(np.arange(u0, u1), np.arange(v0, v1), conf_c.astype(float), levels=[0.5], colors=['white'], linewidths=1.2)
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cbar1.set_label('实测深度 (mm)', fontsize=8)
        bg_d = d[rf_t['behind_robot_approx_kept_mask'] & vd] * 1000.0
        bg_rng = f'{np.percentile(bg_d, 10):.0f}-{np.percentile(bg_d, 90):.0f}mm' if len(bg_d) else 'N/A'
        ax1.set_title(f'底部实测光轴深度 (白框=确认指尖 ~131-136mm;\nOBB内背景保留 {int(behind_c.sum())}px @ {bg_rng})', fontsize=9.5)
        ax1.set_xlabel('u (px)')

        # 列 3：深度残差分布直方图（确认/匹配像素 d_obs - d_pred）
        pred_d = rf_t['confirmed_pred_depth_enter_m']
        m = rf_t['robot_confirmed_mask'] & vd & np.isfinite(pred_d)
        if m.any():
            res_mm = (d[m].astype(float) - pred_d[m].astype(float)) * 1000.0
            ax2.hist(res_mm, bins=25, color='#C2185B', alpha=0.82, edgecolor='black', linewidth=0.5)
            ax2.axvline(float(np.median(res_mm)), color='navy', linestyle='--', linewidth=1.4, label=f'中位数 {np.median(res_mm):+.2f} mm')
            ax2.axvline(0.0, color='gray', linestyle=':', linewidth=1.0)
            ax2.legend(fontsize=8.5)
            ax2.set_title(f'深度残差 (d_obs - d_pred_OBB), n={int(m.sum())}px\n范围 [{res_mm.min():+.2f}, {res_mm.max():+.2f}] mm', fontsize=9.5)
        else:
            ax2.text(0.5, 0.5, '无确认排除像素', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('深度残差', fontsize=9.5)
        ax2.set_xlabel('d_obs - d_pred (mm)')
        ax2.set_ylabel('像素数')

    fig.suptitle('exp16A 机器人本体过滤诊断：碰撞 OBB 近似 vs 真实深度一致性分层', fontsize=12.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _draw_esdf_topdown_slice(
    ax,
    grid: UniformESDFGrid,
    z_slice_m: float,
    static_fixture_shapes: list[dict[str, Any]],
    target_proxy: dict[str, Any] | None,
):
    from matplotlib.patches import Rectangle
    from matplotlib.colors import ListedColormap

    centers = grid.voxel_centers_in_frame()
    zs = centers[0, 0, :, 2]
    iz = int(np.argmin(np.abs(zs - float(z_slice_m))))
    z_actual = float(zs[iz])

    esdf_sl = grid.esdf_m[:, :, iz]
    obs_sl = grid._effective_voxel_observed_mask()[:, :, iz]
    # 分类图：0=未知(浅黄灰), 1=已知自由(>20mm, 浅白蓝), 2=近表面(0..20mm, 浅橙), 3=已知障碍(<=0, 深红黑)
    cat = np.zeros(esdf_sl.shape, dtype=np.int32)
    cat[obs_sl & (esdf_sl > 0.020)] = 1
    cat[obs_sl & (esdf_sl > 0.0) & (esdf_sl <= 0.020)] = 2
    cat[obs_sl & (esdf_sl <= 0.0)] = 3

    xs = centers[:, 0, iz, 0]
    ys = centers[0, :, iz, 1]
    vs = grid.voxel_size_m
    extent = [xs[0] - 0.5 * vs, xs[-1] + 0.5 * vs, ys[0] - 0.5 * vs, ys[-1] + 0.5 * vs]
    cmap = ListedColormap(['#EFE9D8', '#E8F3FA', '#F7C97E', '#8E1B24'])
    ax.imshow(cat.T, origin='lower', extent=extent, cmap=cmap, vmin=0, vmax=3, aspect='equal')

    # 静态货架/桌体立柱与背板轮廓（在该 z 高度相交者）
    for sh in static_fixture_shapes:
        if 'local_min' not in sh:
            continue
        lo = sh['local_min']
        hi = sh['local_max']
        if lo[2] <= z_actual <= hi[2]:
            ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fill=False, edgecolor='#333333', linewidth=1.2, linestyle='-'))

    if target_proxy is not None:
        T_p = np.asarray(target_proxy['world_pose_4x4'], dtype=float)
        sz = np.asarray(target_proxy['size_xyz'], dtype=float)
        cx, cy = float(T_p[0, 3]), float(T_p[1, 3])
        ax.add_patch(Rectangle((cx - 0.5 * sz[0], cy - 0.5 * sz[1]), sz[0], sz[1], fill=False, edgecolor='#0066CC', linewidth=2.0, linestyle='-', label='预测目标代理'))

    ax.set_xlabel('World X (m)')
    ax.set_ylabel('World Y (m)')
    return z_actual


def _plot_c06_replay_safety_figure(
    out_path: Path,
    c06_scene_res: dict[str, Any],
    rebuilt_maps_paths: dict[str, dict[str, Path]],
    im_c06: dict[str, Any],
    c06_traj_b2: dict[str, Any],
) -> None:
    plt = _configure_matplotlib()
    from matplotlib.patches import Patch

    art = c06_scene_res['_runtime_artifacts'][0]
    fr = art['frame']
    rf = art['robot_filter']
    pred_mask = art['prediction']['pred_target_mask']
    rgb = fr['rgb']
    K = fr['K']
    T_wo = fr['T_world_optical']
    hw = fr['depth_m'].shape

    # 选 B2 过滤图作主切片（若未重建则用预存 B2 未过滤图），并标注未过滤幽灵指尖坐标
    p_b2_filt = rebuilt_maps_paths.get('b2_nvblox', {}).get('C06_front_mid_1view_robot_filtered')
    g_b2_unfilt = load_esdf_grid_npz(HIST_15GHI_C06_DIR / 'maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz')
    g_show = load_esdf_grid_npz(p_b2_filt) if (p_b2_filt is not None and p_b2_filt.is_file()) else g_b2_unfilt
    showing_filtered = bool(p_b2_filt is not None and p_b2_filt.is_file())

    # 取未过滤 B2 与过滤后 B2 的核验结果
    ver_unfilt = next(t['verification'] for t in c06_scene_res['trajectories'] if t['trajectory_id'] == '0038_b2_on_unfiltered')
    ver_filt = next((t['verification'] for t in c06_scene_res['trajectories'] if t['trajectory_id'] == '0038_b2_on_robot_filtered'), None)

    model = get_cached_sphere_model()
    q_traj = c06_traj_b2['q_traj_rad']
    bp = c06_traj_b2['base_pose_w']
    gap = c06_traj_b2['pregrasp_opening_m']
    eef_pts = []
    rfinger_pts = []
    for q in q_traj:
        sph, T6 = model.compute_world_spheres(q, bp, gap)
        eef_pts.append(T6[:3, 3])
        rfinger_pts.append(sph[-1, :3])
    eef_pts = np.asarray(eef_pts)
    rfinger_pts = np.asarray(rfinger_pts)

    fig, (ax_rgb, ax_map) = plt.subplots(1, 2, figsize=(15.5, 6.6), dpi=160)

    # 左图：RGB 叠加
    ax_rgb.imshow(rgb)
    if pred_mask is not None:
        ax_rgb.contour(pred_mask.astype(float), levels=[0.5], colors=['#00BFFF'], linewidths=1.8)
    ax_rgb.contour(rf['robot_projected_mask'].astype(float), levels=[0.5], colors=['#FFD400'], linewidths=1.3, linestyles='--')
    ov = np.zeros((*hw, 4), dtype=float)
    ov[rf['robot_confirmed_mask']] = [1.0, 0.0, 0.8, 0.85]
    ax_rgb.imshow(ov)

    u_e, v_e, ok_e = _project_points_to_image(eef_pts, T_wo, K, hw)
    if ok_e.any():
        ax_rgb.plot(u_e[ok_e], v_e[ok_e], '-o', color='#00C853', markersize=2.5, linewidth=1.8, label='0038 预抓腕部轨迹投影')
    u_f, v_f, ok_f = _project_points_to_image(rfinger_pts, T_wo, K, hw)
    if ok_f.any():
        ax_rgb.plot(u_f[ok_f], v_f[ok_f], '-', color='#2962FF', linewidth=1.5, alpha=0.9, label='0038 右指轨迹投影')

    # 标出首个任务区缺证据球与未过滤幽灵指尖碰撞点
    ftz = (ver_filt or ver_unfilt).get('first_task_zone_insufficient_evidence')
    if ftz and ftz.get('world_pos_m'):
        u1, v1, ok1 = _project_points_to_image(np.array([ftz['world_pos_m']]), T_wo, K, hw)
        if ok1[0]:
            ax_rgb.scatter([u1[0]], [v1[0]], marker='*', s=180, c='#FF6D00', edgecolors='black', linewidths=0.8, zorder=10, label='首个任务区缺证据球')
    fc_u = ver_unfilt.get('first_conflict')
    if fc_u and fc_u.get('world_pos_m'):
        uc, vc, okc = _project_points_to_image(np.array([fc_u['world_pos_m']]), T_wo, K, hw)
        if okc[0]:
            ax_rgb.scatter([uc[0]], [vc[0]], marker='X', s=140, c='#D50000', edgecolors='white', linewidths=0.8, zorder=11, label='未过滤图幽灵指尖冲突点')

    # 左上角空白货架顶板区放置放大插图，完整露出马克杯与底部真实右指尖
    inset = ax_rgb.inset_axes([0.04, 0.69, 0.42, 0.24])
    inset.imshow(rgb[455:480, 120:290], extent=[120, 290, 480, 455], aspect='auto')
    inset.contour(np.arange(120, 290), np.arange(455, 480), rf['robot_projected_mask'][455:480, 120:290].astype(float), levels=[0.5], colors=['#FFD400'], linewidths=1.1, linestyles='--')
    ov_in = np.zeros((25, 170, 4), dtype=float)
    ov_in[rf['robot_confirmed_mask'][455:480, 120:290]] = [1.0, 0.0, 0.8, 0.78]
    inset.imshow(ov_in, extent=[120, 290, 480, 455], aspect='auto')
    inset.set_title('底部放大: 183px 确认右指尖 (OBB=黄虚线)', fontsize=8, color='white', backgroundcolor='#222222')
    inset.tick_params(labelsize=6.5, colors='white')
    for sp_in in inset.spines.values():
        sp_in.set_edgecolor('white')
        sp_in.set_linewidth(1.1)

    ax_rgb.set_xlim(0, hw[1])
    ax_rgb.set_ylim(hw[0], 0)
    ax_rgb.legend(loc='upper right', fontsize=8, framealpha=0.88)
    ax_rgb.set_title(
        f'C06 杯子 (SV_front_mid) RGB 叠加\n'
        f'青框=YOLOE预测杯(24,473点, 过滤损失0); 洋红=16A确认右指尖(183px)',
        fontsize=10,
    )

    # 右图：XY 俯视 ESDF 切片 (z ≈ 0.605 m，正好切过右指尖虚假体素与预抓轨迹高度！)
    z_act = _draw_esdf_topdown_slice(ax_map, g_show, 0.605, im_c06['static_fixture_shapes'], im_c06['predicted_target_proxy'])
    ax_map.plot(eef_pts[:, 0], eef_pts[:, 1], '-', color='#00A844', linewidth=2.2, label='0038 腕部轨迹 (61航点)')
    ax_map.plot(rfinger_pts[:, 0], rfinger_pts[:, 1], '--', color='#1E88E5', linewidth=1.8, label='0038 右指轨迹')
    ax_map.scatter([eef_pts[0, 0]], [eef_pts[0, 1]], c='#00A844', s=55, marker='o', edgecolors='black', zorder=8, label='观察起点')
    ax_map.scatter([eef_pts[-1, 0]], [eef_pts[-1, 1]], c='#004D40', s=75, marker='s', edgecolors='white', zorder=8, label='预抓终点')

    if ftz and ftz.get('world_pos_m'):
        p_tz = ftz['world_pos_m']
        ax_map.scatter([p_tz[0]], [p_tz[1]], marker='*', s=210, c='#FF6D00', edgecolors='black', linewidths=0.8, zorder=10, label=f'首个缺证据({ftz["link"]})')
    if fc_u and fc_u.get('world_pos_m'):
        p_c = fc_u['world_pos_m']
        lbl_c = '未过滤图冲突点(过滤重建后已消除)' if (ver_filt and ver_filt['first_conflict'] is None) else '未过滤图冲突点'
        ax_map.scatter([p_c[0]], [p_c[1]], marker='X', s=150, c='#D50000', edgecolors='white', linewidths=0.9, zorder=11, label=lbl_c)

    # 添加图例说明色块
    handles, labels = ax_map.get_legend_handles_labels()
    handles.extend([
        Patch(facecolor='#E8F3FA', edgecolor='gray', label='已知自由 (>20mm)'),
        Patch(facecolor='#F7C97E', edgecolor='gray', label='近表面 (0-20mm)'),
        Patch(facecolor='#8E1B24', edgecolor='gray', label='已知障碍 (<=0)'),
        Patch(facecolor='#EFE9D8', edgecolor='gray', label='未知区域'),
    ])
    ax_map.legend(handles=handles, loc='lower left', fontsize=7.5, framealpha=0.92, ncol=2)
    map_tag = 'B2 16A过滤重建图' if showing_filtered else 'B2 预存未过滤图'
    st_filt_txt = f"过滤图判定={ver_filt['overall_status']}" if ver_filt else ''
    ax_map.set_title(
        f'俯视 ESDF 切片 ({map_tag}, z={z_act:.3f}m)\n'
        f'未过滤图判定={ver_unfilt["overall_status"]} | {st_filt_txt}',
        fontsize=10,
    )

    fig.suptitle('exp16C 杯子 (C06_shelf_mug_handle_side) 感知-本体过滤-预抓轨迹安全核验总览', fontsize=12.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_occ_bottle_replay_safety_figure(
    out_path: Path,
    ob_scene_res: dict[str, Any],
    im_ob: dict[str, Any],
) -> None:
    plt = _configure_matplotlib()
    from matplotlib.patches import Patch

    art = ob_scene_res['_runtime_artifacts'][0]
    fr = art['frame']
    rf = art['robot_filter']
    pred_mask = art['prediction']['pred_target_mask']
    rgb = fr['rgb']
    K = fr['K']
    T_wo = fr['T_world_optical']
    hw = fr['depth_m'].shape

    g_b2_main = load_esdf_grid_npz(HIST_15DEF_15E_DIR / 'maps/b2_nvblox/occ_bottle_env_pred_excluded.npz')
    t_0034 = load_saved_trajectory_readonly(HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_1view_yoloe_broad__edgegrasp_std__edgegrasp_std_0034__b2_nvblox_hybrid.npz')
    t_0024 = load_saved_trajectory_readonly(HIST_15DEF_15E_DIR / 'trajectories/occ_bottle_diag_no_nb__edgegrasp_std__edgegrasp_std_0024__b2_neighbor_removed_diag_only.npz')

    ver_0034 = next(t['verification'] for t in ob_scene_res['trajectories'] if t['trajectory_id'] == '0034_main_b2')
    ver_0024 = next(t['verification'] for t in ob_scene_res['trajectories'] if t['trajectory_id'] == '0024_no_nb_counterexample_b2')

    model = get_cached_sphere_model()
    bp = t_0034['base_pose_w']
    eef_34 = np.asarray([model.compute_world_spheres(q, bp, t_0034['pregrasp_opening_m'])[1][:3, 3] for q in t_0034['q_traj_rad']])
    eef_24 = np.asarray([model.compute_world_spheres(q, bp, t_0024['pregrasp_opening_m'])[1][:3, 3] for q in t_0024['q_traj_rad']])

    fig, (ax_rgb, ax_map) = plt.subplots(1, 2, figsize=(15.5, 6.6), dpi=160)

    # 左图：RGB 叠加
    ax_rgb.imshow(rgb)
    if pred_mask is not None:
        ax_rgb.contour(pred_mask.astype(float), levels=[0.5], colors=['#00BFFF'], linewidths=1.8)
    ax_rgb.contour(rf['robot_projected_mask'].astype(float), levels=[0.5], colors=['#FFD400'], linewidths=1.2, linestyles='--')
    ov = np.zeros((*hw, 4), dtype=float)
    ov[rf['robot_ambiguous_mask']] = [1.0, 0.6, 0.0, 0.85]
    ax_rgb.imshow(ov)

    u34, v34, ok34 = _project_points_to_image(eef_34, T_wo, K, hw)
    if ok34.any():
        ax_rgb.plot(u34[ok34], v34[ok34], '-o', color='#00C853', markersize=2.2, linewidth=1.8, label='0034 主轨迹腕部投影 (证据不足)')
    u24, v24, ok24 = _project_points_to_image(eef_24, T_wo, K, hw)
    if ok24.any():
        ax_rgb.plot(u24[ok24], v24[ok24], '--', color='#D50000', linewidth=1.6, label='0024 去邻罐反例轨迹 (确认碰撞)')

    ftz = ver_0034.get('first_task_zone_insufficient_evidence')
    if ftz and ftz.get('world_pos_m'):
        u1, v1, ok1 = _project_points_to_image(np.array([ftz['world_pos_m']]), T_wo, K, hw)
        if ok1[0]:
            ax_rgb.scatter([u1[0]], [v1[0]], marker='*', s=190, c='#FF6D00', edgecolors='black', linewidths=0.8, zorder=10, label='0034 首个任务区缺证据')
    fc24 = ver_0024.get('first_conflict')
    if fc24 and fc24.get('world_pos_m'):
        uc, vc, okc = _project_points_to_image(np.array([fc24['world_pos_m']]), T_wo, K, hw)
        if okc[0]:
            ax_rgb.scatter([uc[0]], [vc[0]], marker='X', s=150, c='#D50000', edgecolors='white', linewidths=0.9, zorder=11, label='0024 首个撞邻罐点')

    # 右下角插图放大底部 183 px 歧义右指尖（严格同步模式检出 19.4mm/2.37deg 漂移，不删点仅标歧义）
    inset = ax_rgb.inset_axes([0.55, 0.05, 0.42, 0.23])
    inset.imshow(rgb[455:480, 120:290], extent=[120, 290, 480, 455], aspect='auto')
    ov_in = np.zeros((25, 170, 4), dtype=float)
    ov_in[rf['robot_ambiguous_mask'][455:480, 120:290]] = [1.0, 0.6, 0.0, 0.80]
    inset.imshow(ov_in, extent=[120, 290, 480, 455], aspect='auto')
    inset.set_title('底部放大: 同步漂移标歧义(183px不删)', fontsize=7.5, color='white', backgroundcolor='#222222')
    inset.tick_params(labelsize=6.5, colors='black')
    for sp_in in inset.spines.values():
        sp_in.set_edgecolor('black')
        sp_in.set_linewidth(1.1)

    ax_rgb.set_xlim(0, hw[1])
    ax_rgb.set_ylim(hw[0], 0)
    ax_rgb.legend(loc='upper right', fontsize=7.8, framealpha=0.88)
    ax_rgb.set_title(
        f'occ_bottle 瓶子 RGB 叠加\n'
        f'青框=YOLOE预测瓶(21,372点); 橙=16A歧义指尖(检出19.4mm/2.37°名义底盘漂移)',
        fontsize=9.8,
    )

    # 右图：XY 俯视 ESDF 切片 (z ≈ 0.565 m，切过未识别邻罐障碍与瓶体高度！)
    z_act = _draw_esdf_topdown_slice(ax_map, g_b2_main, 0.565, im_ob['static_fixture_shapes'], im_ob['predicted_target_proxy'])
    ax_map.plot(eef_34[:, 0], eef_34[:, 1], '-', color='#00A844', linewidth=2.2, label='0034 主轨迹腕部 (81航点)')
    ax_map.plot(eef_24[:, 0], eef_24[:, 1], '--', color='#D50000', linewidth=1.8, label='0024 去邻罐反例腕部')
    ax_map.scatter([eef_34[-1, 0]], [eef_34[-1, 1]], c='#004D40', s=75, marker='s', edgecolors='white', zorder=8, label='0034 预抓终点')

    if ftz and ftz.get('world_pos_m'):
        p_tz = ftz['world_pos_m']
        ax_map.scatter([p_tz[0]], [p_tz[1]], marker='*', s=210, c='#FF6D00', edgecolors='black', linewidths=0.8, zorder=10, label=f'0034 首个缺证据({ftz["link"]})')
    if fc24 and fc24.get('world_pos_m'):
        p_c = fc24['world_pos_m']
        ax_map.scatter([p_c[0]], [p_c[1]], marker='X', s=160, c='#D50000', edgecolors='white', linewidths=0.9, zorder=11, label=f'0024 撞邻罐({fc24["penetration_mm"]}mm)')

    # 标出 15I 未知边界探针 (27.25, 45, 6) 的水平投影位置
    p_mix = _ijk_to_world(g_b2_main, [27.25, 45, 6])
    ax_map.scatter([p_mix[0]], [p_mix[1]], marker='D', s=70, c='#AA00FF', edgecolors='white', linewidths=0.8, zorder=9, label='15I 混合未知边界探针(已拦截)')

    handles, labels = ax_map.get_legend_handles_labels()
    handles.extend([
        Patch(facecolor='#E8F3FA', edgecolor='gray', label='已知自由 (>20mm)'),
        Patch(facecolor='#F7C97E', edgecolor='gray', label='近表面 (0-20mm)'),
        Patch(facecolor='#8E1B24', edgecolor='gray', label='已知障碍/未识别邻罐 (<=0)'),
        Patch(facecolor='#EFE9D8', edgecolor='gray', label='未知区域'),
    ])
    ax_map.legend(handles=handles, loc='lower right', fontsize=7.2, framealpha=0.93, ncol=1)
    ax_map.set_title(
        f'俯视 ESDF 切片 (B2 含邻罐主图, z={z_act:.3f}m)\n'
        f'0034={ver_0034["overall_status"]} | 去邻罐反例 0024/0035/0038 全部=CONFIRMED_CONFLICT',
        fontsize=9.8,
    )

    fig.suptitle('exp16C 瓶子 (occ_bottle_V_side_oblique) 感知-本体过滤-预抓轨迹安全核验总览', fontsize=12.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Unified offline replay safety verification entrypoint (exp16A/B/C).')
    parser.add_argument('--out-dir', type=str, required=True, help='Fresh timestamped output directory under generated/experiments/exp16_replay_safety/.')
    parser.add_argument(
        '--gpu-maps-mode',
        choices=('rebuild', 'use_existing', 'skip'),
        default='use_existing',
        help='rebuild: invoke env_nvblox + env_curobo serially to build filtered maps; use_existing: load maps already built under out-dir/16c/maps/; skip: CPU-only without rebuilt maps.',
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    for part in out_dir.parts:
        if part.startswith('20261223_') or part.startswith('20261224_073218') or part.startswith('20261224_092720') or part.startswith('20261224_094200'):
            raise ValueError(f'Refusing to write into protected historical archive: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'logs').mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    lut_15a = _load_15a_aux_lookup(HIST_15A_DIR)

    print(f'[exp16] Output dir: {out_dir}')
    print(f'[exp16] Step 1/3: Running 16A robot-body depth filtering study...')
    rep_16a = run_16a_study(out_dir, lut_15a)
    print(f'  -> 16A analytical controls passed: {rep_16a["all_analytical_controls_passed"]}')

    print(f'[exp16] Step 2/3: GPU filtered maps mode={args.gpu_maps_mode}...')
    rebuilt_paths, rebuild_meta = _maybe_rebuild_filtered_maps(out_dir, mode=args.gpu_maps_mode)
    print(f'  -> Rebuilt/loaded maps meta: { {k: v.get("status") for k, v in rebuild_meta["backends"].items()} }')

    print(f'[exp16] Step 2b/3: Running 16B independent pregrasp safety verification study...')
    rep_16b = run_16b_study(out_dir, rebuilt_paths)
    print(
        f'  -> 16B control_2 all 6 rejected: {rep_16b["control_2_all_6_rejected_as_confirmed_conflict"]} | '
        f'control_4 all 4 passed: {rep_16b["control_4_all_passed"]}'
    )

    print(f'[exp16] Step 3/3: Running 16C unified offline replay, negative cases, summary table & visualizations...')
    rep_16c = run_16c_unified_replay(out_dir, lut_15a, rebuilt_paths, rebuild_meta)
    total_s = round(time.perf_counter() - t0, 2)

    master = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': total_s,
        'eligible_for_physical_submission': False,
        'out_dir': str(out_dir),
        'gpu_maps_mode': args.gpu_maps_mode,
        'artifacts': {
            '16a_report': '16a/16a_robot_body_filter_report.json',
            '16a_diag_fig': '16a/16a_robot_filter_diagnostics.png',
            '16b_report': '16b/16b_safety_verifier_report.json',
            '16c_report': '16c/16c_unified_replay_report.json',
            '16c_summary_json': '16c/summary_table.json',
            '16c_summary_csv': '16c/summary_table.csv',
            'viz_c06_mug': 'viz/c06_mug_replay_safety.png',
            'viz_occ_bottle': 'viz/occ_bottle_replay_safety.png',
        },
        'highlights': {
            '16a_all_analytical_controls_passed': rep_16a['all_analytical_controls_passed'],
            '16b_all_6_neighbor_counterexamples_confirmed_conflict': rep_16b['control_2_all_6_rejected_as_confirmed_conflict'],
            '16b_all_4_minimal_benchmarks_passed': rep_16b['control_4_all_passed'],
            '16c_n_scenes_in_summary_table': len(rep_16c['summary_table']),
        },
    }
    (out_dir / 'exp16_master_summary.json').write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(f'[exp16] Completed in {total_s:.2f}s. Master summary: {out_dir / "exp16_master_summary.json"}')


if __name__ == '__main__':
    main()
