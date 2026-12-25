"""exp17_fresh_replan 统一主入口：17A 距离可信度修正 + 17B 原始 RGB-D 到重规划闭环 + 17C 同步采集前置核验 + 可视化。

设计要点：
- 单命令串行调度所有 CPU 与隔离 GPU 环境阶段（进程隔离 + 带版本哈希文件交接，零历史预测/候选/轨迹回填）：
  `17a` -> `nvblox_cap_diag` -> `seg` -> `prepare` -> `map_b2` -> `map_b1` -> `edgegrasp` -> `plan` -> `verify` -> `17c_precheck` -> `viz`
- 支持 `--stage <name>` 单阶段独立重放；
- 保留 16B/17A 全部对照与负例、新旧轨迹几何与溯源独立对比、各阶段耗时与失败表、以及 C06 直观对比图。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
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
EXP15_DIR = ROOT / 'launch' / 'experiments' / 'exp15_rgbd_mapping'
if str(EXP15_DIR) not in sys.path:
    sys.path.insert(0, str(EXP15_DIR))
EXP17_DIR = Path(__file__).resolve().parent
if str(EXP17_DIR) not in sys.path:
    sys.path.insert(0, str(EXP17_DIR))

from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    build_planning_input_provenance,
    compute_target_points_sha256,
    compute_target_proxy_sha256,
    evaluate_trajectory_provenance_match,
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
    load_saved_trajectory_readonly,
    run_single_scene_offline_replay,
    score_robot_filter_against_readonly_ref_masks_posthoc,
    score_trajectory_against_ref_neighbor_cloud_posthoc,
)
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import build_online_held_proxy_from_points
from mobile_manipulator.perception.mappers.esdf_grid import (
    UniformESDFGrid,
    exact_aabb_sdf,
    load_esdf_grid_npz,
)
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import (
    sha256_file,
    validate_and_bind_frame_perception,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
    OUTSIDE_GRID_POLICY_STATIC_DECLARED,
    PregraspSafetyVerifierConfig,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INPUT_INVALID,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
    verify_world_sphere_probes,
)
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import build_static_fixture_shapes
from run_15e_prepare_and_candidates import check_q_comfort_limits, prefilter_and_serialize_proposals
from run_17c_sync_observe_c06_isaac import run_17c_sim_precheck
from worker_17b_stages import (
    C01_RAW_FRAME,
    C06_RAW_FRAME,
    C10_RAW_FRAME,
    M2B1_CACHE_DIR,
    OBS_REPLAY_DIR,
    OCC_BOTTLE_RAW_FRAME,
)

# 隔离历史对照目录（严格只读，绝不作为新链路输入！）
HIST_15DEF_DIR = ROOT / 'generated/experiments/exp15_rgbd_mapping/20261224_073218_exp15def_offline_verify'
HIST_15GHI_DIR = ROOT / 'generated/experiments/exp15_rgbd_mapping/20261224_094200_exp15ghi_view_gate_interp'
HIST_16_DIR = ROOT / 'generated/experiments/exp16_replay_safety/20261224_102800_exp16_replay_safety'
HIST_15A_C06_MASK = (
    ROOT / 'generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping/15a/pred_masks/'
    'a1_yoloe_broad/obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid.npz'
)

CONDA_ENV_ROOT = Path('/home/xiangchen/miniconda3/envs')
WORKER_SCRIPT = EXP17_DIR / 'worker_17b_stages.py'

ALL_STAGES: tuple[str, ...] = (
    '17a',
    'nvblox_cap_diag',
    'seg',
    'prepare',
    'map_b2',
    'map_b1',
    'edgegrasp',
    'plan',
    'verify',
    '17c_precheck',
    'viz',
)


def _run_worker_in_conda_env(env_name: str, stage: str, out_dir: Path, *, extra_args: list[str] | None = None) -> dict[str, Any]:
    py_bin = CONDA_ENV_ROOT / env_name / 'bin' / 'python'
    if not py_bin.is_file():
        return {
            'stage': stage,
            'env': env_name,
            'ok': False,
            'error': f'missing_conda_env_python:{py_bin}',
            'elapsed_s': 0.0,
        }
    cmd = [str(py_bin), '-B', str(WORKER_SCRIPT), '--stage', stage, '--out-dir', str(out_dir)]
    if extra_args:
        cmd.extend(extra_args)

    env = dict(os.environ)
    env['OPENBLAS_NUM_THREADS'] = '1'
    if env_name == 'env_nvblox':
        nv_lib = str(CONDA_ENV_ROOT / 'env_nvblox' / 'lib')
        env['LD_LIBRARY_PATH'] = f'{nv_lib}:{env.get("LD_LIBRARY_PATH", "")}' if env.get('LD_LIBRARY_PATH') else nv_lib
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONPATH'] = str(ROOT)
    elif env_name == 'env_curobo':
        # env_curobo 依赖用户 site-packages 中的 tomli，禁止设 PYTHONNOUSERSITE=1
        env.pop('PYTHONNOUSERSITE', None)
        env['PYTHONPATH'] = f'{ROOT}:{ROOT / "third_party" / "curobo"}'
    else:
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONPATH'] = str(ROOT)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True, capture_output=False)
    dt = round(time.perf_counter() - t0, 3)
    return {
        'stage': stage,
        'env': env_name,
        'ok': res.returncode == 0,
        'returncode': int(res.returncode),
        'elapsed_s': dt,
    }


def _inspect_voxel_ray(grid: UniformESDFGrid, fr: dict[str, Any], ijk: tuple[int, int, int]) -> dict[str, Any]:
    ix, iy, iz = ijk
    w = grid.voxel_centers_in_frame()[ix, iy, iz]
    T_ow = np.linalg.inv(fr['T_world_optical'])
    pc = T_ow[:3, :3] @ w + T_ow[:3, 3]
    K = fr['K']
    u = int(round(float(K[0, 0] * pc[0] / pc[2] + K[0, 2])))
    v = int(round(float(K[1, 1] * pc[1] / pc[2] + K[1, 2])))
    H, W = fr['depth_m'].shape
    in_img = (0 <= u < W) and (0 <= v < H)
    d_obs = float(fr['depth_m'][v, u]) if in_img else float('nan')
    vd = bool(fr['valid_depth'][v, u]) if in_img else False
    return {
        'ijk': [ix, iy, iz],
        'world_xyz_m': [round(float(val), 5) for val in w],
        'raw_esdf_m': round(float(grid.esdf_m[ix, iy, iz]), 6),
        'observed_mask': bool(grid.observed_mask[ix, iy, iz]),
        'backend_known_mask': bool(grid.backend_known_mask[ix, iy, iz]) if grid.backend_known_mask is not None else None,
        'camera_observed_mask': bool(grid.camera_observed_mask[ix, iy, iz]) if grid.camera_observed_mask is not None else None,
        'camera_free_mask': bool(grid.camera_free_mask[ix, iy, iz]) if grid.camera_free_mask is not None else None,
        'camera_surface_band_mask': bool(grid.camera_surface_band_mask[ix, iy, iz]) if grid.camera_surface_band_mask is not None else None,
        'pixel_uv': [u, v],
        'in_image': in_img,
        'valid_depth_at_uv': vd,
        'ray_zc_m': round(float(pc[2]), 5),
        'ray_d_obs_m': round(d_obs, 5) if math.isfinite(d_obs) else None,
        'ray_d_obs_minus_zc_m': round(float(d_obs - pc[2]), 5) if math.isfinite(d_obs) else None,
    }


def _make_16b_control_grid(
    *,
    obstacle_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unknown_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    unknown_fill_value_m: float = 10.0,
) -> UniformESDFGrid:
    center_w = (0.45, 0.0, 0.45)
    shape_xyz = (50, 44, 44)
    vs = 0.030
    nx, ny, nz = shape_xyz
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
        unk = u_sdf <= 0.0
        obs[unk] = False
        esdf[unk] = float(unknown_fill_value_m)
    return UniformESDFGrid(
        name='17a_controlled_benchmark',
        esdf_m=esdf,
        observed_mask=obs,
        voxel_size_m=vs,
        center_pose_wxyz=(center_w[0], center_w[1], center_w[2], 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        unknown_fill_value_m=float(unknown_fill_value_m),
        backend_name='synthetic_analytical',
        backend_version='exp17a_control',
        data_source='exp17a_control',
        backend_known_mask=obs.copy(),
        camera_observed_mask=obs.copy(),
    )


def run_stage_17a(out_dir: Path) -> dict[str, Any]:
    """17A：只读复现 Codex 反例、对比 B2/B1、复跑 16B 全部对照并新增精确解析与自相矛盾对照。"""
    t0 = time.perf_counter()
    b2_exp16 = load_esdf_grid_npz(HIST_16_DIR / '16c/maps/b2_nvblox/C06_front_mid_1view_robot_filtered.npz')
    b1_exp16 = load_esdf_grid_npz(HIST_16_DIR / '16c/maps/b1_curobo/C06_front_mid_1view_robot_filtered.npz')
    fr_c06 = load_replay_frame_readonly(
        C06_RAW_FRAME,
        view_name='SV_front_mid',
        frame_id='obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid',
    )

    cred_b2 = audit_esdf_local_credibility(b2_exp16, use_cache=False)
    cred_b1 = audit_esdf_local_credibility(b1_exp16, use_cache=False)

    # 1) 只读复现 Codex 两组相邻体素 + 额外关键异常体素
    key_ijks = [(69, 76, 7), (70, 76, 7), (68, 76, 7), (46, 49, 8), (46, 49, 7), (46, 49, 9), (37, 44, 10), (37, 45, 10)]
    voxel_rays = {
        'b2_nvblox': [_inspect_voxel_ray(b2_exp16, fr_c06, ijk) for ijk in key_ijks],
        'b1_curobo': [_inspect_voxel_ray(b1_exp16, fr_c06, ijk) for ijk in key_ijks],
    }

    # 2) Codex 半径 8mm 探针（修正前 16B 口径 vs 修正后 17A 口径）
    codex_probes = [
        {'name': 'codex_46_49_8_r8mm', 'voxel_ijk': [46, 49, 8], 'world_xyz': [1.115, 0.095, 0.505], 'radius_m': 0.008},
        {'name': 'codex_69_76_7_r8mm', 'voxel_ijk': [69, 76, 7], 'world_xyz': [1.345, 0.365, 0.495], 'radius_m': 0.008},
        {'name': 'codex_70_76_7_r8mm', 'voxel_ijk': [70, 76, 7], 'world_xyz': [1.355, 0.365, 0.495], 'radius_m': 0.008},
    ]
    probe_b2_after = verify_world_sphere_probes(b2_exp16, codex_probes)
    probe_b1_after = verify_world_sphere_probes(b1_exp16, codex_probes)
    codex_before_vs_after = {
        'b2_codex_46_49_8_r8mm': {
            'before_16b_legacy_bug': {
                'vol_known_free': True,
                'vol_min_free_clearance_mm': 14.361,
                'independent_status': STATUS_LIMITED_OFFLINE_PASS,
                'bug_reason': '16B assumed exact 1-Lipschitz on raw nvblox ESDF (+22.36mm next to -20mm) without local consistency audit.',
            },
            'after_17a_fixed': probe_b2_after[0],
        },
        'b1_codex_46_49_8_r8mm_after_17a': probe_b1_after[0],
        'b2_codex_69_76_7_r8mm_after_17a': probe_b2_after[1],
        'b1_codex_69_76_7_r8mm_after_17a': probe_b1_after[1],
        'b2_codex_70_76_7_r8mm_after_17a': probe_b2_after[2],
        'b1_codex_70_76_7_r8mm_after_17a': probe_b1_after[2],
    }

    # 3) 16B 对照 1：B2 瓶子主图 GPU 未知边界探针（20mm、1mm、深未知）
    b2_bot = load_esdf_grid_npz(HIST_15DEF_DIR / '15e/maps/b2_nvblox/occ_bottle_env_pred_excluded.npz')
    c_bot = b2_bot.voxel_centers_in_frame()
    def _bot_pt(fi: float, fj: float, fk: float) -> list[float]:
        i0, j0, k0 = int(fi), int(fj), int(fk)
        vs = b2_bot.voxel_size_m
        return (c_bot[i0, j0, k0] + np.array([(fi - i0) * vs, (fj - j0) * vs, (fk - k0) * vs])).tolist()

    gpu_boundary_probes = verify_world_sphere_probes(
        b2_bot,
        [
            {'name': 'b2_boundary_27_r20mm', 'voxel_ijk': [27, 45, 6], 'world_xyz': _bot_pt(27, 45, 6), 'radius_m': 0.020},
            {'name': 'b2_boundary_27p25_r20mm', 'voxel_ijk': [27.25, 45, 6], 'world_xyz': _bot_pt(27.25, 45, 6), 'radius_m': 0.020},
            {'name': 'b2_boundary_27p25_r1mm', 'voxel_ijk': [27.25, 45, 6], 'world_xyz': _bot_pt(27.25, 45, 6), 'radius_m': 0.001},
            {'name': 'b2_deep_unknown_70_r20mm', 'voxel_ijk': [70, 70, 50], 'world_xyz': _bot_pt(70, 70, 50), 'radius_m': 0.020},
        ],
    )

    # 4) 16B 对照 2：去邻罐 6 条反例轨迹放回含邻罐主图（零误放！）
    b1_bot = load_esdf_grid_npz(HIST_15DEF_DIR / '15e/maps/b1_curobo/occ_bottle_env_pred_excluded.npz')
    bot_meta = json.loads((HIST_15DEF_DIR / '15e/inputs/occ_bottle_1view_yoloe_broad_pred_input.json').read_text(encoding='utf-8'))
    bot_static = list(bot_meta['static_fixture_shapes'])
    bot_proxy = bot_meta['predicted_target_proxy']
    fr_bot = load_replay_frame_readonly(
        OCC_BOTTLE_RAW_FRAME,
        view_name='occ_bottle_V_side_oblique',
        frame_id='m2b1_obs_cache_17__occ_bottle_V_side_oblique',
    )
    counterexample_rows = []
    for cid in ('0024', '0035', '0038'):
        for bk, g_main, rep_tok in (
            ('b1_curobo', b1_bot, 'b1'),
            ('b2_nvblox', b2_bot, 'b2'),
        ):
            tpath = HIST_15DEF_DIR / f'15e/trajectories/occ_bottle_diag_no_nb__edgegrasp_std__edgegrasp_std_{cid}__{rep_tok}_neighbor_removed_diag_only.npz'
            tr = load_saved_trajectory_readonly(tpath)
            ver = verify_pregrasp_trajectory(
                q_traj_rad=tr['q_traj_rad'],
                base_pose_w=fr_bot['base_pose_w'],
                pregrasp_opening_m=tr['pregrasp_opening_m'],
                esdf_grid=g_main,
                static_fixture_shapes=bot_static,
                predicted_target_proxy=bot_proxy,
                q_start_expected_rad=fr_bot['q_view_actual'],
            )
            post = score_trajectory_against_ref_neighbor_cloud_posthoc(
                frame_npz_path=OCC_BOTTLE_RAW_FRAME,
                q_traj_rad=tr['q_traj_rad'],
                base_pose_w=fr_bot['base_pose_w'],
                pregrasp_opening_m=tr['pregrasp_opening_m'],
            )
            counterexample_rows.append({
                'candidate_id': cid,
                'backend': bk,
                'overall_status': ver['overall_status'],
                'issue_categories': ver['issue_categories'],
                'evidence_subcategories': ver['evidence_subcategories'],
                'allow_offline_pregrasp_pass': ver['allow_offline_pregrasp_pass'],
                'esdf_direct_overlap_spheres': ver['conflicts_summary']['esdf_confirmed_collision_spheres'],
                'esdf_direct_trusted_metric_spheres': ver['conflicts_summary']['esdf_direct_overlap_trusted_metric_spheres'],
                'esdf_direct_untrusted_map_spheres': ver['conflicts_summary']['esdf_direct_overlap_untrusted_map_spheres'],
                'esdf_swept_envelope_only_spheres': ver['evidence_gaps_summary']['spheres_with_swept_envelope_only_risk'],
                'first_conflict': ver['first_conflict'],
                'max_linear_vs_fk_midpoint_error_mm': ver['trajectory_and_sampling']['max_linear_vs_fk_midpoint_error_mm'],
                'posthoc_ref_neighbor_min_dist_mm': post['min_signed_dist_to_ref_neighbor_mm'],
            })

    # 5) 16B 四组最小可控基准 + 17A 新增精确解析对照与自相矛盾对照
    bp_c = (0.28, 0.0, 0.0)
    q0_c = np.deg2rad(np.array([-10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
    q1_c = np.deg2rad(np.array([+10.0, -35.0, -65.0, 0.0, 85.0, 0.0], dtype=np.float64))
    T_pr = np.eye(4, dtype=np.float64)
    T_pr[:3, 3] = np.array([1.05, 0.0, 0.55], dtype=np.float64)
    pr_c = {'shape': 'cuboid', 'size_xyz': [0.06, 0.06, 0.08], 'world_pose_4x4': T_pr.tolist()}
    model = get_cached_sphere_model()
    sph_mid, _ = model.compute_world_spheres(0.5 * (q0_c + q1_c), bp_c, 0.060)
    sph_end, _ = model.compute_world_spheres(q1_c, bp_c, 0.060)
    mid_xyz = tuple(float(v) for v in sph_mid[-1, :3])
    end_xyz = tuple(float(v) for v in sph_end[-1, :3])

    ctrl_free = verify_pregrasp_trajectory(
        q_traj_rad=np.vstack([q0_c, q1_c]), base_pose_w=bp_c, pregrasp_opening_m=0.060,
        esdf_grid=_make_16b_control_grid(), static_fixture_shapes=[], predicted_target_proxy=pr_c, q_start_expected_rad=q0_c,
    )
    ctrl_thin_end = verify_pregrasp_trajectory(
        q_traj_rad=np.vstack([q0_c, q1_c]), base_pose_w=bp_c, pregrasp_opening_m=0.060,
        esdf_grid=_make_16b_control_grid(obstacle_box=(end_xyz, (0.020, 0.060, 0.060))),
        static_fixture_shapes=[], predicted_target_proxy=pr_c, q_start_expected_rad=q0_c,
    )
    ctrl_unk_end = verify_pregrasp_trajectory(
        q_traj_rad=np.vstack([q0_c, q1_c]), base_pose_w=bp_c, pregrasp_opening_m=0.060,
        esdf_grid=_make_16b_control_grid(unknown_box=(end_xyz, (0.060, 0.060, 0.060)), unknown_fill_value_m=10.0),
        static_fixture_shapes=[], predicted_target_proxy=pr_c, q_start_expected_rad=q0_c,
    )
    ctrl_mid = verify_pregrasp_trajectory(
        q_traj_rad=np.vstack([q0_c, q1_c]), base_pose_w=bp_c, pregrasp_opening_m=0.060,
        esdf_grid=_make_16b_control_grid(obstacle_box=(mid_xyz, (0.040, 0.020, 0.080))),
        static_fixture_shapes=[], predicted_target_proxy=pr_c, q_start_expected_rad=q0_c,
    )

    # 新增精确解析距离对照 & 自相矛盾距离对照
    xs = 1.05 + (np.arange(21, dtype=np.float64) - 10.0) * 0.01
    ys = 0.0 + (np.arange(21, dtype=np.float64) - 10.0) * 0.01
    zs = 0.55 + (np.arange(21, dtype=np.float64) - 10.0) * 0.01
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts_a = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    g_ana = UniformESDFGrid(
        name='17a_exact_analytical_aabb',
        esdf_m=exact_aabb_sdf(pts_a, (1.05, 0.0, 0.45), (0.40, 0.40, 0.10)).reshape(21, 21, 21).astype(np.float32),
        observed_mask=np.ones((21, 21, 21), dtype=bool),
        voxel_size_m=0.010,
        center_pose_wxyz=(1.05, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        backend_name='synthetic_analytical',
        backend_version='exp17a',
        data_source='exp17a_exact_analytical_control',
        backend_known_mask=np.ones((21, 21, 21), dtype=bool),
        camera_observed_mask=np.ones((21, 21, 21), dtype=bool),
    )
    ana_probes = verify_world_sphere_probes(
        g_ana,
        [
            {'name': 'exact_free_20mm_r8mm', 'world_xyz': [1.05, 0.0, 0.520], 'radius_m': 0.008},
            {'name': 'exact_hit_5mm_r8mm', 'world_xyz': [1.05, 0.0, 0.505], 'radius_m': 0.008},
        ],
    )
    esdf_contra = np.full((21, 21, 21), 0.15, dtype=np.float32)
    esdf_contra[10, 10, 10] = 0.022361
    esdf_contra[10, 10, 9] = -0.020000
    esdf_contra[3, 3, 3] = -2.000000
    esdf_contra[4, 3, 3] = -0.010000
    g_contra = UniformESDFGrid(
        name='17a_self_contradictory_control',
        esdf_m=esdf_contra,
        observed_mask=np.ones((21, 21, 21), dtype=bool),
        voxel_size_m=0.010,
        center_pose_wxyz=(1.05, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0),
        frame_id='world',
        backend_name='nvblox_torch_mapper',
        backend_version='exp17a_synthetic_contradiction',
        data_source='exp17a_self_contradictory_control',
        backend_known_mask=np.ones((21, 21, 21), dtype=bool),
        camera_observed_mask=np.ones((21, 21, 21), dtype=bool),
        metadata={'esdf_max_distance_m': 2.0},
    )
    c_con = g_contra.voxel_centers_in_frame()
    contra_probes = verify_world_sphere_probes(
        g_contra,
        [
            {'name': 'contradict_pos_22p36mm_adj_neg20mm_r8mm', 'world_xyz': c_con[10, 10, 10].tolist(), 'radius_m': 0.008},
            {'name': 'contradict_saturated_neg2m_r8mm', 'world_xyz': c_con[3, 3, 3].tolist(), 'radius_m': 0.008},
        ],
    )

    rep = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'b2_exp16_credibility_summary': cred_b2['summary'],
        'b1_exp16_credibility_summary': cred_b1['summary'],
        'voxel_ray_diagnostics': voxel_rays,
        'codex_probes_before_vs_after': codex_before_vs_after,
        'gpu_boundary_probes_b2_bottle': gpu_boundary_probes,
        'neighbor_removed_6_counterexamples': counterexample_rows,
        'four_minimal_16b_controls': {
            'known_free_corridor': {
                'overall_status': ctrl_free['overall_status'],
                'allow_pass': ctrl_free['allow_offline_pregrasp_pass'],
                'min_finger_free_clearance_mm': ctrl_free['by_part_continuous']['fingers']['vol_min_free_clearance_mm'],
                'max_linear_vs_fk_midpoint_error_mm': ctrl_free['trajectory_and_sampling']['max_linear_vs_fk_midpoint_error_mm'],
            },
            'known_20mm_thin_obstacle_at_end': {
                'overall_status': ctrl_thin_end['overall_status'],
                'allow_pass': ctrl_thin_end['allow_offline_pregrasp_pass'],
                'first_conflict': ctrl_thin_end['first_conflict'],
            },
            'same_pos_unknown_plus10m': {
                'overall_status': ctrl_unk_end['overall_status'],
                'issue_categories': ctrl_unk_end['issue_categories'],
                'allow_pass': ctrl_unk_end['allow_offline_pregrasp_pass'],
            },
            'between_waypoint_20mm_thin_obstacle': {
                'overall_status': ctrl_mid['overall_status'],
                'allow_pass': ctrl_mid['allow_offline_pregrasp_pass'],
                'first_conflict': ctrl_mid['first_conflict'],
            },
        },
        'exact_analytical_sdf_control': {
            'credibility_summary': audit_esdf_local_credibility(g_ana, use_cache=False)['summary'],
            'probes': ana_probes,
        },
        'self_contradictory_distance_control': {
            'credibility_summary': audit_esdf_local_credibility(g_contra, use_cache=False)['summary'],
            'probes': contra_probes,
        },
    }
    out_p = out_dir / '17a/17a_distance_credibility_report.json'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(
        f"[17A] B2 incons={cred_b2['summary']['n_locally_inconsistent_voxels']}/{cred_b2['summary']['n_effective_observed_voxels']} "
        f"| B1 incons={cred_b1['summary']['n_locally_inconsistent_voxels']}/{cred_b1['summary']['n_effective_observed_voxels']} "
        f"| codex_46_49_8_r8 -> {probe_b2_after[0]['independent_status']} (free_clr={probe_b2_after[0]['vol_free_clearance_mm']}, ub={probe_b2_after[0]['vol_conservative_nonpos_clearance_ub_mm']}mm) "
        f"| 6_counterexamples_intercepted={sum(1 for r in counterexample_rows if not r['allow_offline_pregrasp_pass'])}/6 "
        f"| 4_controls_free_pass={ctrl_free['allow_offline_pregrasp_pass']}",
        flush=True,
    )
    return rep


def run_stage_prepare(out_dir: Path) -> dict[str, Any]:
    """17B-Prepare（纯 CPU）：仅从 17B 全新推理掩膜出发完成本体过滤、v2 绑定、目标点云/代理与解析候选前筛。"""
    t0 = time.perf_counter()
    seg_dir = out_dir / '17b/seg'
    inputs_dir = out_dir / '17b/inputs'
    cands_dir = out_dir / '17b/candidates'
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cands_dir.mkdir(parents=True, exist_ok=True)

    c06_om = json.loads((OBS_REPLAY_DIR / 'C06_shelf_mug_handle_side/online_meta.json').read_text(encoding='utf-8'))
    c01_om = json.loads((OBS_REPLAY_DIR / 'C01_table_simple_box/online_meta.json').read_text(encoding='utf-8'))
    c10_om = json.loads((OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor/online_meta.json').read_text(encoding='utf-8'))

    gstate_script_reset = GripperCaptureState(
        source='inferred_script_reset',
        opening_m=PARALLEL_FINGER_MAX_GAP_M,
        provenance='exp04_batch1_capture_reset_hold_open_no_gripper_cmd_before_capture;no_measured_field_in_old_npz',
    )
    gstate_bottle_strict = GripperCaptureState(
        source='inferred_script_reset',
        opening_m=PARALLEL_FINGER_MAX_GAP_M,
        provenance='m2b1_capture_reset_hold_open;strict_mode_blocks_exclusion_without_sync_and_measurement',
    )

    jobs_spec = [
        {
            'map_key': 'C06_fresh_robot_filtered',
            'raw_frame_path': C06_RAW_FRAME,
            'fresh_pred_npz_path': seg_dir / 'C06_yoloe_broad_fresh.npz',
            'frame_id': 'obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid',
            'view_name': 'SV_front_mid',
            'target_class': 'mug',
            'match_mode': 'broad',
            'floor_z_m': float(c06_om['floor_z_m']),
            'gripper_state': gstate_script_reset,
            'allow_inferred_opening_exclusion': True,
            'om': c06_om,
        },
        {
            'map_key': 'C01_fresh_neg_not_detected_env',
            'raw_frame_path': C01_RAW_FRAME,
            'fresh_pred_npz_path': seg_dir / 'C01_yoloe_strict_fresh.npz',
            'frame_id': 'obs_replay_v1__C01_table_simple_box__SV_front_mid',
            'view_name': 'SV_front_mid',
            'target_class': 'box',
            'match_mode': 'strict',
            'floor_z_m': float(c01_om['floor_z_m']),
            'gripper_state': gstate_script_reset,
            'allow_inferred_opening_exclusion': True,
            'om': c01_om,
        },
        {
            'map_key': 'C10_fresh_neg_unsupported_env',
            'raw_frame_path': C10_RAW_FRAME,
            'fresh_pred_npz_path': seg_dir / 'C10_yolo26_strict_fresh.npz',
            'frame_id': 'obs_replay_v1__C10_shelf_pudding_corridor_neighbor__SV_front_mid',
            'view_name': 'SV_front_mid',
            'target_class': 'box',
            'match_mode': 'strict',
            'floor_z_m': float(c10_om['floor_z_m']),
            'gripper_state': gstate_script_reset,
            'allow_inferred_opening_exclusion': True,
            'om': c10_om,
        },
    ]

    map_build_jobs: dict[str, Any] = {}
    c06_artifacts: dict[str, Any] = {}

    for jspec in jobs_spec:
        fr = load_replay_frame_readonly(
            jspec['raw_frame_path'],
            view_name=jspec['view_name'],
            frame_id=jspec['frame_id'],
        )
        pred = load_prediction_npz_readonly(jspec['fresh_pred_npz_path'])
        if not pred['exists']:
            raise FileNotFoundError(f"Missing fresh segmentation output (run seg stage first): {jspec['fresh_pred_npz_path']}")
        rf_cfg = RobotBodyFilterConfig(
            allow_inferred_opening_exclusion=bool(jspec['allow_inferred_opening_exclusion']),
            allow_wrist_rigid_fallback_on_base_drift=False,
        )
        rf_res = filter_robot_body_depth(
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            base_pose_w=fr['base_pose_w'],
            q_arm_rad=fr['q_view_actual'],
            gripper_state=jspec['gripper_state'],
            pred_target_mask=pred['pred_target_mask'],
            config=rf_cfg,
        )
        val_res = validate_and_bind_frame_perception(
            expected_frame_id=jspec['frame_id'],
            expected_target_class=jspec['target_class'],
            expected_match_mode=jspec['match_mode'],
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred['pred_target_mask'],
            pred_meta=pred['pred_meta'],
            expected_source_file=str(jspec['raw_frame_path'].relative_to(ROOT)),
            pred_file_path=pred['file_path'],
            depth_min_m=0.05,
            depth_max_m=2.20,
            floor_z_m=jspec['floor_z_m'],
            min_target_3d_points=30,
            robot_filter_result=rf_res,
        )
        map_build_jobs[jspec['map_key']] = {
            'raw_frame_path': str(jspec['raw_frame_path']),
            'expected_source_file': str(jspec['raw_frame_path'].relative_to(ROOT)),
            'fresh_pred_npz_path': str(jspec['fresh_pred_npz_path']),
            'frame_id': jspec['frame_id'],
            'view_name': jspec['view_name'],
            'target_class': jspec['target_class'],
            'match_mode': jspec['match_mode'],
            'floor_z_m': jspec['floor_z_m'],
            'gripper_capture_state': jspec['gripper_state'].to_dict(),
            'allow_inferred_opening_exclusion': bool(jspec['allow_inferred_opening_exclusion']),
            'robot_filter_summary': rf_res['summary'],
            'bound_record': val_res['bound_record'],
        }
        if jspec['map_key'] == 'C06_fresh_robot_filtered':
            c06_artifacts = {'frame': fr, 'pred': pred, 'rf': rf_res, 'val': val_res, 'om': jspec['om']}

    # 同时严格诊断 occ_bottle（不进入可信主线、不改写位姿、不开启宽松回退）
    fr_bot = load_replay_frame_readonly(
        OCC_BOTTLE_RAW_FRAME,
        view_name='occ_bottle_V_side_oblique',
        frame_id='m2b1_obs_cache_17__occ_bottle_V_side_oblique',
    )
    pred_bot = load_prediction_npz_readonly(seg_dir / 'occ_bottle_yoloe_strict_fresh.npz')
    rf_bot_strict = filter_robot_body_depth(
        depth_m=fr_bot['depth_m'],
        valid_depth=fr_bot['valid_depth'],
        K=fr_bot['K'],
        T_world_optical=fr_bot['T_world_optical'],
        base_pose_w=fr_bot['base_pose_w'],
        q_arm_rad=fr_bot['q_view_actual'],
        gripper_state=gstate_bottle_strict,
        pred_target_mask=pred_bot['pred_target_mask'],
        config=RobotBodyFilterConfig(
            allow_inferred_opening_exclusion=False,
            allow_wrist_rigid_fallback_on_base_drift=False,
        ),
    )

    bound_doc = {
        'schema': 'exp17b_bound_perception_decisions_v2',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'fresh_from_raw_rgbd': True,
        'reused_15a_cache': False,
        'map_build_jobs': map_build_jobs,
        'occ_bottle_strict_diag_only': {
            'frame_id': fr_bot['frame_id'],
            'base_pose_key_in_npz': fr_bot['base_pose_key_in_npz'],
            'nominal_base_pose_w': list(fr_bot['base_pose_w']),
            'robot_filter_summary': rf_bot_strict['summary'],
            'diagnostic_only_not_promoted_to_main_replan': True,
        },
    }
    (out_dir / '17b/bound_perception_decisions.json').write_text(
        json.dumps(bound_doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )

    # 为 C06 主链构建全新过滤后的目标点云、几何代理与 offcenter_analytical 候选
    fr = c06_artifacts['frame']
    pred = c06_artifacts['pred']
    rf = c06_artifacts['rf']
    vr = c06_artifacts['val']
    om = c06_artifacts['om']
    start_base = tuple(float(v) for v in fr['base_pose_w'])
    start_lim = check_q_comfort_limits(fr['q_view_actual'])
    if not vr['eligible_for_candidate_generation']:
        raise RuntimeError(f"Fresh C06 perception failed gate: {vr['gate']}")
    if not start_lim['within_comfort_limits']:
        raise RuntimeError(f"C06 start pose outside comfort limits: {start_lim}")

    with np.load(seg_dir / 'C06_yoloe_broad_fresh.npz', allow_pickle=False) as zp:
        fresh_obs_mask = np.asarray(zp['obstacle_mask'], dtype=bool)

    ule = UnifiedLocalEnvironment(
        static_fixture_shapes=list(om['static_fixture_shapes']),
        floor_z_m=float(om['floor_z_m']),
        shelf_front_edge_x=float(om['shelf_front_edge_x']),
        shelf_clearance_m=float(om['shelf_clearance_m']),
        retract_mode=str(om['retract_mode']),
        target_class=str(om['target_class']),
        initial_base_pose_w=start_base,
    )
    # 传入经 16A 本体过滤后的有效深度与目标掩膜，确保目标点云与障碍点云均排除已确认本体像素
    ule.ingest_view(
        depth_m=rf['filtered_env_depth_m'],
        valid_depth=rf['env_valid_depth_after_robot_filter'],
        K=fr['K'],
        T_world_optical=fr['T_world_optical'],
        target_mask=vr['exclude_mask'],
        obstacle_mask=fresh_obs_mask & (~rf['robot_confirmed_mask']),
        base_pose_w=start_base,
        rgb=fr['rgb'],
        q_view_actual=fr['q_view_actual'],
        view_name='SV_front_mid',
        mask_source='exp17b_fresh::yoloe_broad_robot_filtered',
        target_confidence=float((pred['pred_meta'] or {}).get('target_confidence', 0.0)),
    )
    obs = ule.build_grasp_observation(base_pose_w=start_base, include_est_geometry=True)
    est = obs.est_geometry
    est_dict = None
    proxy_dict = None
    if est is not None and est.valid and est.est_center_w is not None and est.est_size_xyz is not None:
        est_spec = est.to_estimated_spec('pred_target_est_geom')
        est_T = est.world_pose_matrix()
        est_dict = {
            'valid': True,
            'est_shape': str(est.est_shape),
            'est_center_w': [round(float(v), 6) for v in est.est_center_w],
            'est_size_xyz': [round(float(v), 6) for v in est.est_size_xyz],
            'est_yaw_rad': round(float(est.est_yaw_rad), 6),
            'width_uncertainty_m': round(float(est.width_uncertainty_m), 5),
            'valid_points': int(est.valid_points),
            'fit_residual_mm': round(float(est.fit_residual_mm), 3),
            'world_pose_4x4': [[round(float(x), 7) for x in row] for row in est_T],
        }
        proxy_dict = {
            'source': 'pred_target_est_geometry',
            'shape': str(est_spec.shape),
            'size_xyz': [round(float(v), 6) for v in est_spec.size],
            'radius_m': round(float(est_spec.radius), 6) if est_spec.shape == 'cylinder' else None,
            'world_pose_4x4': [[round(float(x), 7) for x in row] for row in est_T],
        }
    else:
        pc_spec, pc_T, pc_meta = build_online_held_proxy_from_points(
            obs.target_points_w, floor_z_m=float(om['floor_z_m']), name='pred_target_pc_aabb',
        )
        if pc_spec is not None and pc_T is not None:
            proxy_dict = {
                'source': str(pc_meta['source']),
                'shape': str(pc_spec.shape),
                'size_xyz': [round(float(v), 6) for v in pc_spec.size],
                'radius_m': None,
                'world_pose_4x4': [[round(float(x), 7) for x in row] for row in pc_T],
            }

    # 统一使用 vr['target_points_w'] 与 obs.target_points_w 做一致性核查（均排除机器人本体与地板以下点）
    t_pts_sha = compute_target_points_sha256(obs.target_points_w)
    proxy_sha = compute_target_proxy_sha256(proxy_dict)

    npz_path = inputs_dir / 'C06_mug_1view_front_mid_fresh_pred_input.npz'
    np.savez_compressed(
        npz_path,
        target_points_w=obs.target_points_w.astype(np.float64),
        obstacle_points_w=obs.obstacle_points_w.astype(np.float64),
        T_world_camera_latest=np.asarray(obs.T_world_camera_latest, dtype=np.float64),
        base_pose_w=np.asarray(start_base, dtype=np.float64),
        q_view_actual=np.asarray(fr['q_view_actual'], dtype=np.float64),
    )

    per_frame_report = {
        'frame_id': fr['frame_id'],
        'view_name': fr['view_name'],
        'frame_file': fr['file_path'],
        'frame_file_sha256': fr['file_sha256'],
        'sample_timestamp_sim_s': fr.get('sample_timestamp_sim_s'),
        'robot_filter_summary': rf['summary'],
        'bound_record': vr['bound_record'],
    }
    input_meta = {
        'scene_id': 'C06_mug_1view_front_mid_fresh_replan',
        'dataset': 'obs_replay_v1',
        'case_id': 'C06_shelf_mug_handle_side',
        'target_class': 'mug',
        'match_mode': 'broad',
        'fresh_from_raw_rgbd': True,
        'reused_15a_cache': False,
        'oracle_mask_used': False,
        'left_oblique_mixed': False,
        'view_names_order': ['SV_front_mid'],
        'floor_z_m': float(om['floor_z_m']),
        'shelf_front_edge_x': float(om['shelf_front_edge_x']),
        'shelf_clearance_m': float(om['shelf_clearance_m']),
        'retract_mode': str(om['retract_mode']),
        'static_fixture_shapes': list(om['static_fixture_shapes']),
        'start_base_pose_w': [round(float(v), 6) for v in start_base],
        'start_q_view_actual_check': start_lim,
        'n_target_points_w': int(len(obs.target_points_w)),
        'n_obstacle_points_w': int(len(obs.obstacle_points_w)),
        'target_points_sha256': t_pts_sha,
        'predicted_target_proxy_sha256': proxy_sha,
        'est_geometry': est_dict,
        'predicted_target_proxy': proxy_dict,
        'per_frame_report': per_frame_report,
        'npz_file': str(npz_path.relative_to(out_dir)),
        'npz_file_sha256': sha256_file(npz_path),
    }
    (inputs_dir / 'C06_mug_1view_front_mid_fresh_pred_input.json').write_text(
        json.dumps(input_meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )

    offcenter_gen = create_grasp_generator('offcenter_analytical')
    raw_props = offcenter_gen.generate(obs)
    off_res = prefilter_and_serialize_proposals(raw_props, obs, method_name='offcenter_analytical', max_keep=4)
    (cands_dir / 'C06_mug_1view_front_mid_fresh__offcenter_analytical.json').write_text(
        json.dumps(off_res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )

    prep_summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'c06_n_target_points_w': int(len(obs.target_points_w)),
        'c06_target_points_sha256': t_pts_sha,
        'c06_robot_confirmed_excluded_px': rf['summary']['n_confirmed_robot_pixels'],
        'c06_offcenter_funnel': off_res['funnel'],
        'c01_gate_passed': map_build_jobs['C01_fresh_neg_not_detected_env']['bound_record']['gate']['gate_passed'],
        'c10_gate_passed': map_build_jobs['C10_fresh_neg_unsupported_env']['bound_record']['gate']['gate_passed'],
        'occ_bottle_sync_ok': rf_bot_strict['summary']['pose_sync']['pose_sync_ok'],
        'occ_bottle_sync_pos_err_mm': rf_bot_strict['summary']['pose_sync']['sync_pos_err_mm'],
        'occ_bottle_sync_rot_err_deg': rf_bot_strict['summary']['pose_sync']['sync_rot_err_deg'],
    }
    (out_dir / '17b/17b_prepare_summary.json').write_text(
        json.dumps(prep_summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(
        f"[17B-Prepare] C06 pts={len(obs.target_points_w)} | robot_excl={rf['summary']['n_confirmed_robot_pixels']}px "
        f"| offcenter={off_res['funnel']['n_raw_proposals']}->{off_res['funnel']['n_prefilter_pass']} "
        f"| C01_gate={prep_summary['c01_gate_passed']} | C10_gate={prep_summary['c10_gate_passed']} "
        f"| occ_bottle_sync={prep_summary['occ_bottle_sync_ok']} ({prep_summary['occ_bottle_sync_pos_err_mm']}mm/{prep_summary['occ_bottle_sync_rot_err_deg']}deg)",
        flush=True,
    )
    return prep_summary


def run_stage_verify(out_dir: Path) -> dict[str, Any]:
    """17B-Verify（纯 CPU）：独立核验全部新规划轨迹、历史旧轨迹隔离对照、负例与溯源错配对照，并在冻结后做事后评分。"""
    t0 = time.perf_counter()
    seg_dir = out_dir / '17b/seg'
    im = json.loads((out_dir / '17b/inputs/C06_mug_1view_front_mid_fresh_pred_input.json').read_text(encoding='utf-8'))
    plan_rep = json.loads((out_dir / '17b/17b_fresh_planning_report.json').read_text(encoding='utf-8'))
    c01_om = json.loads((OBS_REPLAY_DIR / 'C01_table_simple_box/online_meta.json').read_text(encoding='utf-8'))
    c10_om = json.loads((OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor/online_meta.json').read_text(encoding='utf-8'))
    m2b1_manifest = json.loads((M2B1_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
    bot_sc_cfg = get_scene_cfg(str(m2b1_manifest['items']['occ_bottle_V_side_oblique']['scene']))
    bot_static = build_static_fixture_shapes(bot_sc_cfg)

    gstate_script = GripperCaptureState(
        source='inferred_script_reset',
        opening_m=PARALLEL_FINGER_MAX_GAP_M,
        provenance='exp04_batch1_capture_reset_hold_open_no_gripper_cmd_before_capture;no_measured_field_in_old_npz',
    )
    rf_cfg_traceable = RobotBodyFilterConfig(allow_inferred_opening_exclusion=True, allow_wrist_rigid_fallback_on_base_drift=False)
    rf_cfg_strict = RobotBodyFilterConfig(allow_inferred_opening_exclusion=False, allow_wrist_rigid_fallback_on_base_drift=False)

    fr_c06 = load_replay_frame_readonly(
        C06_RAW_FRAME, view_name='SV_front_mid', frame_id='obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid',
    )
    pred_c06 = load_prediction_npz_readonly(seg_dir / 'C06_yoloe_broad_fresh.npz')

    b2_fresh_p = out_dir / '17b/maps/b2_nvblox/C06_fresh_robot_filtered.npz'
    b1_fresh_p = out_dir / '17b/maps/b1_curobo/C06_fresh_robot_filtered.npz'
    b2_hist_unfilt_p = HIST_15GHI_DIR / '15g/c06_front_mid_1view/maps/b2_nvblox/C06_front_mid_1view_env_pred_excluded.npz'
    b1_hist_unfilt_p = HIST_15GHI_DIR / '15g/c06_front_mid_1view/maps/b1_curobo/C06_front_mid_1view_env_pred_excluded.npz'

    esdf_maps_c06 = {
        'b2_fresh_filtered': b2_fresh_p,
        'b1_fresh_filtered': b1_fresh_p,
        'b2_hist_15g_unfiltered': b2_hist_unfilt_p,
        'b1_hist_15g_unfiltered': b1_hist_unfilt_p,
    }

    # 收集全部 17B 新规划轨迹 + 隔离的历史 15G 0038 对照轨迹
    trajs_c06: list[dict[str, Any]] = []
    fresh_traj_meta_by_id: dict[str, dict[str, Any]] = {}
    for mname, mobj in plan_rep['methods'].items():
        for rep_name, robj in (mobj.get('representations') or {}).items():
            mkey = 'b2_fresh_filtered' if rep_name == 'b2_nvblox_filtered' else 'b1_fresh_filtered'
            for crow in robj.get('candidates', []):
                tfile = crow.get('trajectory_file')
                if tfile:
                    tid = f'fresh__{mname}__{crow["candidate_id"]}__{rep_name}'
                    tr = load_saved_trajectory_readonly(out_dir / tfile)
                    trajs_c06.append({
                        'trajectory_id': tid,
                        'map_key': mkey,
                        'trajectory': tr,
                        'planner_success': True,
                        'expected_candidate_id': crow['candidate_id'],
                        'expected_candidate_source_method': mname,
                        'expected_eef_pregrasp_pos_w': crow['eef_pregrasp_pos_w'],
                        'expected_eef_R_w': crow['eef_R_w'],
                        'expected_pregrasp_opening_m': crow['pregrasp_opening_mm'] / 1000.0,
                    })
                    fresh_traj_meta_by_id[tid] = {'crow': crow, 'tr': tr, 'rep_name': rep_name}

    # 隔离历史对照：旧 15G 0038 在旧未过滤图 vs 17B 新过滤图（严禁冒充新规划！）
    hist_b2_0038_p = HIST_15GHI_DIR / '15g/c06_front_mid_1view/trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__b2_nvblox_hybrid.npz'
    hist_b1_0038_p = HIST_15GHI_DIR / '15g/c06_front_mid_1view/trajectories/C06_mug_1view_front_mid_yoloe_broad__edgegrasp_std__edgegrasp_std_0038__b1_curobo_hybrid.npz'
    tr_hist_b2 = load_saved_trajectory_readonly(hist_b2_0038_p)
    tr_hist_b1 = load_saved_trajectory_readonly(hist_b1_0038_p)
    trajs_c06.extend([
        {
            'trajectory_id': 'hist_15g_0038_on_hist_b2_unfiltered',
            'map_key': 'b2_hist_15g_unfiltered',
            'trajectory': tr_hist_b2,
            'mark_fixed_path_comparison_only': True,
            'planner_success': True,
        },
        {
            'trajectory_id': 'hist_15g_0038_on_fresh_b2_filtered',
            'map_key': 'b2_fresh_filtered',
            'trajectory': tr_hist_b2,
            'mark_fixed_path_comparison_only': True,
            'planner_success': True,
        },
        {
            'trajectory_id': 'hist_15g_0038_on_hist_b1_unfiltered',
            'map_key': 'b1_hist_15g_unfiltered',
            'trajectory': tr_hist_b1,
            'mark_fixed_path_comparison_only': True,
            'planner_success': True,
        },
        {
            'trajectory_id': 'hist_15g_0038_on_fresh_b1_filtered',
            'map_key': 'b1_fresh_filtered',
            'trajectory': tr_hist_b1,
            'mark_fixed_path_comparison_only': True,
            'planner_success': True,
        },
    ])

    c06_res = run_single_scene_offline_replay(
        scene_id='C06_mug_1view_front_mid_fresh_replan',
        target_class='mug',
        expected_match_mode='broad',
        frame_inputs=[{
            'frame': fr_c06,
            'prediction': pred_c06,
            'expected_source_file': str(C06_RAW_FRAME.relative_to(ROOT)),
        }],
        static_fixture_shapes=list(im['static_fixture_shapes']),
        floor_z_m=float(im['floor_z_m']),
        gripper_state=gstate_script,
        robot_filter_config=rf_cfg_traceable,
        esdf_maps=esdf_maps_c06,
        predicted_target_proxy=im['predicted_target_proxy'],
        trajectories_to_verify=trajs_c06,
        verifier_config=PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_REQUIRE_SENSOR),
    )

    # 额外诊断：若启用 static_fixture_only_declared（图外后段仅由静态/自碰覆盖），检验任务区本身是否仍被拦截
    c06_taskzone_only_check: dict[str, Any] = {}
    for row in c06_res['trajectories']:
        tid = row['trajectory_id']
        mkey = row['map_key']
        tr_obj = next(t['trajectory'] for t in trajs_c06 if t['trajectory_id'] == tid)
        g_obj = load_esdf_grid_npz(esdf_maps_c06[mkey])
        v_decl = verify_pregrasp_trajectory(
            q_traj_rad=tr_obj['q_traj_rad'],
            base_pose_w=fr_c06['base_pose_w'],
            pregrasp_opening_m=tr_obj['pregrasp_opening_m'],
            esdf_grid=g_obj,
            static_fixture_shapes=list(im['static_fixture_shapes']),
            predicted_target_proxy=im['predicted_target_proxy'],
            q_start_expected_rad=fr_c06['q_view_actual'],
            bound_perception_record=c06_res['per_frame'][-1]['bound_record'],
            config=PregraspSafetyVerifierConfig(outside_grid_policy=OUTSIDE_GRID_POLICY_STATIC_DECLARED),
        )
        c06_taskzone_only_check[tid] = {
            'overall_status': v_decl['overall_status'],
            'evidence_subcategories': v_decl['evidence_subcategories'],
            'allow_offline_pregrasp_pass': v_decl['allow_offline_pregrasp_pass'],
            'first_task_zone_insufficient': v_decl['first_task_zone_insufficient_evidence'],
        }

    # 几何与来源核对：将任意新增轨迹（含同名 0038）与历史 15G 0038 做逐点几何和文件哈希比对
    fresh_vs_hist_geom_diffs: dict[str, Any] = {}
    for tid, fmeta in fresh_traj_meta_by_id.items():
        tr_new = fmeta['tr']
        tr_ref = tr_hist_b2 if fmeta['rep_name'] == 'b2_nvblox_filtered' else tr_hist_b1
        q_new, q_ref = tr_new['q_traj_rad'], tr_ref['q_traj_rad']
        same_len = len(q_new) == len(q_ref)
        max_q_diff_deg = round(float(np.rad2deg(np.max(np.abs(q_new - q_ref)))), 4) if same_len else None
        end_q_diff_deg = round(float(np.rad2deg(np.max(np.abs(q_new[-1] - q_ref[-1])))), 4)
        pre_pos_diff_mm = round(float(np.linalg.norm(tr_new['eef_pregrasp_pos_w'] - tr_ref['eef_pregrasp_pos_w'])) * 1000.0, 4)
        R_rel = tr_ref['eef_R_w'].T @ tr_new['eef_R_w']
        pre_rot_diff_deg = round(float(math.degrees(math.acos(float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))))), 4)
        fresh_vs_hist_geom_diffs[tid] = {
            'candidate_id': fmeta['crow']['candidate_id'],
            'same_candidate_name_as_hist_0038': str(fmeta['crow']['candidate_id']).endswith('0038'),
            'file_sha256_differs_from_hist': tr_new['file_sha256'] != tr_ref['file_sha256'],
            'fresh_file_sha256': tr_new['file_sha256'],
            'hist_file_sha256': tr_ref['file_sha256'],
            'n_waypoints_fresh': int(len(q_new)),
            'n_waypoints_hist': int(len(q_ref)),
            'max_waypoint_q_diff_deg': max_q_diff_deg,
            'final_waypoint_q_diff_deg': end_q_diff_deg,
            'pregrasp_pos_diff_mm': pre_pos_diff_mm,
            'pregrasp_rot_diff_deg': pre_rot_diff_deg,
            'pregrasp_opening_diff_mm': round((tr_new['pregrasp_opening_m'] - tr_ref['pregrasp_opening_m']) * 1000.0, 3),
        }

    # 负例与诊断用例（全量来自 17B 新推理！）
    fr_c01 = load_replay_frame_readonly(C01_RAW_FRAME, view_name='SV_front_mid', frame_id='obs_replay_v1__C01_table_simple_box__SV_front_mid')
    pred_c01 = load_prediction_npz_readonly(seg_dir / 'C01_yoloe_strict_fresh.npz')
    c01_res = run_single_scene_offline_replay(
        scene_id='neg_C01_fresh_yoloe_not_detected',
        target_class='box',
        expected_match_mode='strict',
        frame_inputs=[{'frame': fr_c01, 'prediction': pred_c01, 'expected_source_file': str(C01_RAW_FRAME.relative_to(ROOT))}],
        static_fixture_shapes=list(c01_om['static_fixture_shapes']),
        floor_z_m=float(c01_om['floor_z_m']),
        gripper_state=gstate_script,
        robot_filter_config=rf_cfg_traceable,
        esdf_maps={
            'b2_env': out_dir / '17b/maps/b2_nvblox/C01_fresh_neg_not_detected_env.npz',
            'b1_env': out_dir / '17b/maps/b1_curobo/C01_fresh_neg_not_detected_env.npz',
        },
        predicted_target_proxy=None,
        trajectories_to_verify=[],
    )

    fr_c10 = load_replay_frame_readonly(C10_RAW_FRAME, view_name='SV_front_mid', frame_id='obs_replay_v1__C10_shelf_pudding_corridor_neighbor__SV_front_mid')
    pred_c10 = load_prediction_npz_readonly(seg_dir / 'C10_yolo26_strict_fresh.npz')
    c10_res = run_single_scene_offline_replay(
        scene_id='neg_C10_fresh_yolo26_unsupported',
        target_class='box',
        expected_match_mode='strict',
        frame_inputs=[{'frame': fr_c10, 'prediction': pred_c10, 'expected_source_file': str(C10_RAW_FRAME.relative_to(ROOT))}],
        static_fixture_shapes=list(c10_om['static_fixture_shapes']),
        floor_z_m=float(c10_om['floor_z_m']),
        gripper_state=gstate_script,
        robot_filter_config=rf_cfg_traceable,
        esdf_maps={
            'b2_env': out_dir / '17b/maps/b2_nvblox/C10_fresh_neg_unsupported_env.npz',
            'b1_env': out_dir / '17b/maps/b1_curobo/C10_fresh_neg_unsupported_env.npz',
        },
        predicted_target_proxy=None,
        trajectories_to_verify=[],
    )

    fr_bot = load_replay_frame_readonly(OCC_BOTTLE_RAW_FRAME, view_name='occ_bottle_V_side_oblique', frame_id='m2b1_obs_cache_17__occ_bottle_V_side_oblique')
    pred_bot = load_prediction_npz_readonly(seg_dir / 'occ_bottle_yoloe_strict_fresh.npz')
    bot_diag_res = run_single_scene_offline_replay(
        scene_id='diag_occ_bottle_fresh_nominal_base_drift',
        target_class='bottle',
        expected_match_mode='strict',
        frame_inputs=[{'frame': fr_bot, 'prediction': pred_bot, 'expected_source_file': str(OCC_BOTTLE_RAW_FRAME.relative_to(ROOT))}],
        static_fixture_shapes=bot_static,
        floor_z_m=0.50,
        gripper_state=GripperCaptureState(
            source='inferred_script_reset',
            opening_m=PARALLEL_FINGER_MAX_GAP_M,
            provenance='m2b1_nominal_base_drift_diag_only',
        ),
        robot_filter_config=rf_cfg_strict,
        esdf_maps={},
        predicted_target_proxy=None,
        trajectories_to_verify=[],
    )

    # 17B-3 溯源错配专项实测（同点数不同内容、错站位、错代理、错帧、错地图版本）
    provenance_mismatch_controls: dict[str, Any] = {}
    first_fresh_row = next((r for r in c06_res['trajectories'] if r['trajectory_id'].startswith('fresh__')), None)
    if first_fresh_row is not None:
        cur_p = first_fresh_row['current_input_provenance']
        f_tr = fresh_traj_meta_by_id[first_fresh_row['trajectory_id']]['tr']
        t_pts_actual = c06_res['_runtime_artifacts'][0]['validation']['target_points_w']
        t_pts_pert = t_pts_actual.copy()
        t_pts_pert[0, 0] += 0.015
        p_same_cnt = dict(cur_p, target_points_sha256=compute_target_points_sha256(t_pts_pert))
        provenance_mismatch_controls['same_point_count_diff_content'] = evaluate_trajectory_provenance_match(
            current_provenance=cur_p, trajectory_provenance=p_same_cnt, trajectory_data=f_tr, current_frame=fr_c06,
        )
        provenance_mismatch_controls['wrong_base_pose'] = evaluate_trajectory_provenance_match(
            current_provenance=cur_p, trajectory_provenance=cur_p,
            trajectory_data=dict(f_tr, base_pose_w=(0.35, 0.0, 0.0)), current_frame=fr_c06,
        )
        provenance_mismatch_controls['wrong_target_proxy'] = evaluate_trajectory_provenance_match(
            current_provenance=cur_p, trajectory_provenance=dict(cur_p, predicted_target_proxy_sha256='0' * 64),
            trajectory_data=f_tr, current_frame=fr_c06,
        )
        provenance_mismatch_controls['wrong_frame_id'] = evaluate_trajectory_provenance_match(
            current_provenance=cur_p, trajectory_provenance=dict(cur_p, observation_frame_ids=['wrong_frame']),
            trajectory_data=f_tr, current_frame=fr_c06,
        )
        provenance_mismatch_controls['wrong_map_version_hash'] = evaluate_trajectory_provenance_match(
            current_provenance=cur_p, trajectory_provenance=dict(cur_p, esdf_map_version_hash='ffffffffffffffff'),
            trajectory_data=f_tr, current_frame=fr_c06,
        )
        provenance_mismatch_controls['historical_swapped_without_provenance'] = evaluate_trajectory_provenance_match(
            current_provenance=cur_p, trajectory_provenance=None, trajectory_data=tr_hist_b2, current_frame=fr_c06,
        )

    # 严格在冻结所有在线结果后执行隔离事后评分（零在线使用）
    c06_rf_art = c06_res['_runtime_artifacts'][0]['robot_filter']
    posthoc_c06_rf = score_robot_filter_against_readonly_ref_masks_posthoc(
        frame_npz_path=C06_RAW_FRAME,
        robot_filter_result=c06_rf_art,
    )
    with np.load(C06_RAW_FRAME, allow_pickle=False) as zref:
        ref_tmask = np.asarray(zref['target_mask'], dtype=bool)
    fresh_tmask = np.asarray(pred_c06['pred_target_mask'], dtype=bool)
    hist_tmask = np.asarray(np.load(HIST_15A_C06_MASK, allow_pickle=False)['target_mask'], dtype=bool)
    posthoc_mask_audit = {
        'posthoc_only_not_used_in_decision': True,
        'fresh_vs_ref_gt_iou': round(float((fresh_tmask & ref_tmask).sum()) / max(1, int((fresh_tmask | ref_tmask).sum())), 5),
        'fresh_vs_hist15a_yoloe_iou': round(float((fresh_tmask & hist_tmask).sum()) / max(1, int((fresh_tmask | hist_tmask).sum())), 5),
        'fresh_vs_hist15a_exact_pixel_equal': bool(np.array_equal(fresh_tmask, hist_tmask)),
        'fresh_target_pixels': int(fresh_tmask.sum()),
        'hist15a_target_pixels': int(hist_tmask.sum()),
        'ref_gt_target_pixels': int(ref_tmask.sum()),
        'robot_filter_posthoc_ref_audit': posthoc_c06_rf,
    }

    # 剥离内部大数组后归档
    def _strip(res_d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in res_d.items() if k != '_runtime_artifacts'}

    # 生成简洁汇总表（JSON + CSV）
    summary_rows = []
    for row in c06_res['trajectories']:
        v = row['verification']
        bp_c = v.get('by_part_continuous', {})
        tz_f = bp_c.get('fingers', {})
        tz_w = bp_c.get('wrist', {})
        summary_rows.append({
            'case_id': row['trajectory_id'],
            'map_key': row['map_key'],
            'map_filtered': row['map_robot_body_mask_applied'],
            'planner_success': row['planner_success'],
            'independent_status': row['independent_verification_status'],
            'allow_offline_pass': row['allow_offline_pregrasp_pass'],
            'data_matched': row['data_matched'],
            'eligible_as_fresh_replan': row['eligible_as_fresh_replan'],
            'requires_regeneration': row['trajectory_requires_regeneration'],
            'task_zone_only_status': c06_taskzone_only_check[row['trajectory_id']]['overall_status'],
            'fingers_free_col_inc_unk': f"{tz_f.get('vol_known_free',0)}/{tz_f.get('vol_direct_overlap',0)}/{tz_f.get('vol_map_inconsistent',0)}/{tz_f.get('vol_unknown_in_bounds',0)}",
            'wrist_free_col_inc_unk': f"{tz_w.get('vol_known_free',0)}/{tz_w.get('vol_direct_overlap',0)}/{tz_w.get('vol_map_inconsistent',0)}/{tz_w.get('vol_unknown_in_bounds',0)}",
            'evidence_subcategories': ';'.join(v.get('evidence_subcategories', [])),
            'first_blocker': (
                f"CONFLICT:{v['first_conflict']['category']}@{v['first_conflict']['link']}"
                if v.get('first_conflict')
                else (
                    f"INSUFF:{v['first_task_zone_insufficient_evidence']['evidence_source']}@{v['first_task_zone_insufficient_evidence']['link']}"
                    if v.get('first_task_zone_insufficient_evidence')
                    else 'NONE'
                )
            ),
        })
    for neg_id, neg_r in (
        ('neg_C01_fresh_not_detected', c01_res),
        ('neg_C10_fresh_yolo26_unsupported', c10_res),
        ('diag_occ_bottle_nominal_base_drift', bot_diag_res),
    ):
        rf_s = neg_r['per_frame'][0]['robot_filter_summary']
        summary_rows.append({
            'case_id': neg_id,
            'map_key': ','.join(neg_r['maps_meta'].keys()) or 'none_diag_only',
            'map_filtered': bool(neg_r['maps_meta']),
            'planner_success': None,
            'independent_status': neg_r['stopped_stage'] or 'DIAGNOSTIC_ONLY_SYNC_MISMATCH',
            'allow_offline_pass': False,
            'data_matched': False,
            'eligible_as_fresh_replan': False,
            'requires_regeneration': True,
            'task_zone_only_status': 'NOT_PLANNED',
            'fingers_free_col_inc_unk': 'N/A',
            'wrist_free_col_inc_unk': 'N/A',
            'evidence_subcategories': (
                neg_r['stopped_reason']
                if neg_r['stopped_reason']
                else f"pose_sync_ok={rf_s['pose_sync']['pose_sync_ok']}({rf_s['pose_sync']['sync_pos_err_mm']}mm/{rf_s['pose_sync']['sync_rot_err_deg']}deg)"
            ),
            'first_blocker': neg_r['stopped_stage'] or 'sync_pose_drift_blocks_mainline',
        })

    (out_dir / '17b/summary_table.json').write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    with (out_dir / '17b/summary_table.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    verify_doc = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'eligible_for_physical_submission': False,
        'c06_fresh_and_historical_replay': _strip(c06_res),
        'c06_task_zone_only_declared_policy_diag': c06_taskzone_only_check,
        'fresh_vs_historical_geometry_and_provenance_diff': fresh_vs_hist_geom_diffs,
        'neg_c01_fresh_not_detected': _strip(c01_res),
        'neg_c10_fresh_yolo26_unsupported': _strip(c10_res),
        'diag_occ_bottle_fresh_strict': _strip(bot_diag_res),
        'provenance_mismatch_controls': provenance_mismatch_controls,
        'posthoc_only_gt_audit': posthoc_mask_audit,
        'summary_table': summary_rows,
    }
    (out_dir / '17b/17b_unified_verification_report.json').write_text(
        json.dumps(verify_doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )
    print(f'[17B-Verify] Completed {len(c06_res["trajectories"])} C06 trajectories + 3 neg/diag cases + 6 mismatch controls in {verify_doc["elapsed_s"]}s', flush=True)
    for r in summary_rows:
        print(
            f"  | {r['case_id']:44s} | plan={str(r['planner_success']):5s} "
            f"| ver={r['independent_status']:24s} | matched={str(r['data_matched']):5s} "
            f"| {r['first_blocker']}",
            flush=True,
        )
    return verify_doc


def run_stage_viz(out_dir: Path) -> Path:
    """生成 C06 直观对比图：原始 RGB + 过滤指尖 + 目标 + 腕部与双指轨迹 + 首个阻塞位置 + 17A 可信度对比。"""
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_cache_exp17')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [
        'Noto Sans CJK JP', 'Droid Sans Fallback', 'AR PL UMing CN', 'DejaVu Sans',
    ]
    plt.rcParams['axes.unicode_minus'] = False

    fr_c06 = load_replay_frame_readonly(C06_RAW_FRAME, view_name='SV_front_mid', frame_id='obs_replay_v1__C06_shelf_mug_handle_side__SV_front_mid')
    pred_c06 = load_prediction_npz_readonly(out_dir / '17b/seg/C06_yoloe_broad_fresh.npz')
    im = json.loads((out_dir / '17b/inputs/C06_mug_1view_front_mid_fresh_pred_input.json').read_text(encoding='utf-8'))
    ver_doc = json.loads((out_dir / '17b/17b_unified_verification_report.json').read_text(encoding='utf-8'))
    rep_17a = json.loads((out_dir / '17a/17a_distance_credibility_report.json').read_text(encoding='utf-8'))

    rf = filter_robot_body_depth(
        depth_m=fr_c06['depth_m'],
        valid_depth=fr_c06['valid_depth'],
        K=fr_c06['K'],
        T_world_optical=fr_c06['T_world_optical'],
        base_pose_w=fr_c06['base_pose_w'],
        q_arm_rad=fr_c06['q_view_actual'],
        gripper_state=GripperCaptureState(source='inferred_script_reset', opening_m=PARALLEL_FINGER_MAX_GAP_M),
        pred_target_mask=pred_c06['pred_target_mask'],
        config=RobotBodyFilterConfig(allow_inferred_opening_exclusion=True),
    )

    b2_fresh = load_esdf_grid_npz(out_dir / '17b/maps/b2_nvblox/C06_fresh_robot_filtered.npz')
    cred_b2_fresh = audit_esdf_local_credibility(b2_fresh, use_cache=False)

    # 选主链首条 B2 新规划轨迹与历史 15G 0038 对照轨迹
    trajs_list = ver_doc['c06_fresh_and_historical_replay']['trajectories']
    fresh_b2_row = next((r for r in trajs_list if r['trajectory_id'].startswith('fresh__') and r['map_key'] == 'b2_fresh_filtered'), None)
    hist_b2_row = next((r for r in trajs_list if r['trajectory_id'] == 'hist_15g_0038_on_hist_b2_unfiltered'), None)

    model = get_cached_sphere_model()
    bp = tuple(float(v) for v in fr_c06['base_pose_w'])

    def _traj_curves(tr_path: Path):
        tr = load_saved_trajectory_readonly(tr_path)
        wrist_pts, lf_pts, rf_pts = [], [], []
        for q in tr['q_traj_rad']:
            sph, T_l6 = model.compute_world_spheres(q, bp, tr['pregrasp_opening_m'])
            wrist_pts.append(T_l6[:3, 3])
            lf_pts.append(sph[-32:-16, :3].mean(axis=0))
            rf_pts.append(sph[-16:, :3].mean(axis=0))
        return np.array(wrist_pts), np.array(lf_pts), np.array(rf_pts)

    fresh_curves = _traj_curves(Path(fresh_b2_row['trajectory_file'])) if fresh_b2_row else None
    hist_curves = _traj_curves(Path(hist_b2_row['trajectory_file'])) if hist_b2_row else None

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=150, gridspec_kw={'width_ratios': [1.05, 1.15, 0.95]})

    # --- Panel 1: 原始 RGB + 新 YOLOE 掩膜 + 16A 过滤指尖 + 放大插图 ---
    ax0 = axes[0]
    rgb = fr_c06['rgb'].copy()
    tmask = pred_c06['pred_target_mask']
    rmask = rf['robot_confirmed_mask']
    overlay = rgb.astype(np.float32)
    overlay[tmask] = 0.62 * overlay[tmask] + 0.38 * np.array([30.0, 210.0, 120.0])
    overlay[rmask] = 0.25 * overlay[rmask] + 0.75 * np.array([255.0, 40.0, 40.0])
    ax0.imshow(np.clip(overlay, 0, 255).astype(np.uint8))
    ax0.contour(tmask.astype(np.uint8), levels=[0.5], colors=['#00e676'], linewidths=1.5)
    # 标出底部指尖区域框
    ys_r, xs_r = np.nonzero(rmask)
    if len(xs_r):
        x0r, x1r = int(xs_r.min()) - 8, int(xs_r.max()) + 8
        y0r, y1r = int(ys_r.min()) - 8, int(ys_r.max()) + 4
        ax0.add_patch(Rectangle((x0r, y0r), x1r - x0r, y1r - y0r, fill=False, edgecolor='#ff3d00', lw=1.8))
        ins = inset_axes(ax0, width='40%', height='30%', loc='upper left', borderpad=0.7)
        ins.imshow(np.clip(overlay[max(0, y0r - 12):min(rgb.shape[0], y1r + 2), max(0, x0r - 20):min(rgb.shape[1], x1r + 20)], 0, 255).astype(np.uint8))
        ins.set_title(f'放大：右指尖排除 {int(rmask.sum())} px', fontsize=8.5, color='white', backgroundcolor='#333333', pad=2)
        ins.set_xticks([]); ins.set_yticks([])
    ax0.set_title(
        f'1. 原始 RGB-D 全新 YOLOE 与 16A 本体过滤\n目标 {int(tmask.sum())} px (3D={im["n_target_points_w"]} 点) · 排右指尖 {int(rmask.sum())} px',
        fontsize=10.5, fontweight='bold',
    )
    ax0.set_xlabel('u (px)'); ax0.set_ylabel('v (px)')

    # --- Panel 2: 俯视新 B2 过滤 ESDF 切片 (z=0.605m) + 腕部/双指轨迹 + 局部不一致与首个阻塞 ---
    ax1 = axes[1]
    centers = b2_fresh.voxel_centers_in_frame()
    zs_axis = centers[0, 0, :, 2]
    iz_sl = int(np.argmin(np.abs(zs_axis - 0.605)))
    xs_axis = centers[:, 0, 0, 0]
    ys_axis = centers[0, :, 0, 1]
    esdf_sl = b2_fresh.esdf_m[:, :, iz_sl].copy()
    obs_sl = b2_fresh.observed_mask[:, :, iz_sl]
    inc_sl = cred_b2_fresh['locally_inconsistent_mask'][:, :, iz_sl]

    vis_img = np.where(obs_sl, np.clip(esdf_sl, -0.06, 0.15), np.nan)
    cmap = plt.cm.RdYlBu.copy()
    cmap.set_bad(color='#d8dde3')
    im_plot = ax1.imshow(
        vis_img.T,
        origin='lower',
        extent=[xs_axis[0], xs_axis[-1], ys_axis[0], ys_axis[-1]],
        cmap=cmap,
        vmin=-0.06,
        vmax=0.15,
        aspect='equal',
    )
    cbar = fig.colorbar(im_plot, ax=ax1, fraction=0.044, pad=0.02)
    cbar.set_label('B2 过滤 ESDF (m) · 灰=未知', fontsize=8.5)
    # 标出局部不一致体素轮廓
    if inc_sl.any():
        iy_i, ix_i = np.nonzero(inc_sl.T)
        ax1.scatter(xs_axis[ix_i], ys_axis[iy_i], s=5, c='#9c27b0', alpha=0.55, marker='s', label='局部距离不一致格')

    # 预测目标代理
    pr = im['predicted_target_proxy']
    if pr is not None:
        T_p = np.asarray(pr['world_pose_4x4'], dtype=np.float64)
        sz = pr['size_xyz']
        ax1.add_patch(Rectangle(
            (T_p[0, 3] - 0.5 * sz[0], T_p[1, 3] - 0.5 * sz[1]), sz[0], sz[1],
            facecolor='#00e676', edgecolor='#00695c', alpha=0.45, lw=1.6, label='预测目标代理',
        ))

    # 货架前缘线
    ax1.axvline(float(im['shelf_front_edge_x']), color='#37474f', ls='--', lw=1.2, label='货架前缘 x=0.90m')

    if hist_curves is not None:
        hw, hlf, hrf = hist_curves
        ax1.plot(hw[:, 0], hw[:, 1], '--', color='#757575', lw=1.5, alpha=0.85, label='历史 15G 0038 腕部')
    if fresh_curves is not None:
        fw, flf, frf = fresh_curves
        ax1.plot(fw[:, 0], fw[:, 1], '-', color='#1565c0', lw=2.3, label='新规划 B2 腕部轨迹')
        ax1.plot(flf[:, 0], flf[:, 1], '-', color='#00897b', lw=1.8, label='新规划左指轨迹')
        ax1.plot(frf[:, 0], frf[:, 1], '-', color='#d81b60', lw=1.8, label='新规划右指轨迹')
        ax1.scatter([fw[0, 0]], [fw[0, 1]], s=55, c='#1565c0', marker='o', zorder=6)
        ax1.scatter([fw[-1, 0]], [fw[-1, 1]], s=65, c='#1565c0', marker='D', zorder=6)

    # 标出首个阻塞/任务区缺证据位置 + 历史未过滤幽灵指尖位置
    ax1.scatter([0.885], [0.055], s=85, color='#ff1744', linewidths=2.0, marker='x', zorder=7, label='旧未过滤幽灵指尖(已清)')
    if fresh_b2_row is not None:
        v_f = fresh_b2_row['verification']
        blk = v_f.get('first_conflict') or v_f.get('first_task_zone_insufficient_evidence')
        if blk and blk.get('world_pos_m'):
            bx, by, _ = blk['world_pos_m']
            ax1.scatter([bx], [by], s=140, c='#ff9100', edgecolors='black', linewidths=1.0, marker='*', zorder=8,
                        label=f"新轨首阻({blk.get('link','?')})")

    ax1.set_xlim(0.65, 1.38)
    ax1.set_ylim(-0.36, 0.36)
    ax1.set_title(
        f'2. 俯视新 B2 过滤 ESDF (z={zs_axis[iz_sl]:.3f}m) 与轨迹对照\n'
        f'新规 {fresh_b2_row["trajectory_id"].split("__")[2] if fresh_b2_row else "无"}: matched={fresh_b2_row["data_matched"] if fresh_b2_row else False}, '
        f'{fresh_b2_row["independent_verification_status"] if fresh_b2_row else "N/A"}',
        fontsize=10.2, fontweight='bold',
    )
    ax1.set_xlabel('World X (m)'); ax1.set_ylabel('World Y (m)')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), fontsize=7.3, framealpha=0.95, ncol=2)

    # --- Panel 3: 17A 可信度修复前后 + 新规划分部位证据柱状对比 ---
    ax2 = axes[2]
    if fresh_b2_row is not None:
        bp_s = fresh_b2_row['verification']['by_part_continuous']
        parts = ['fingers', 'wrist', 'arm_links', 'base']
        labels_cn = ['双指\n(fingers)', '腕部\n(wrist)', '臂身\n(arm)', '底盘\n(base)']
        free_v = [bp_s[p]['vol_known_free'] for p in parts]
        inc_v = [bp_s[p]['vol_map_inconsistent'] for p in parts]
        unk_v = [bp_s[p]['vol_unknown_in_bounds'] for p in parts]
        oob_v = [bp_s[p]['vol_out_of_bounds'] for p in parts]
        col_v = [bp_s[p]['vol_direct_overlap'] for p in parts]
        totals = [max(1, bp_s[p]['n_checks_total']) for p in parts]

        f_pct = [100.0 * free_v[i] / totals[i] for i in range(4)]
        c_pct = [100.0 * col_v[i] / totals[i] for i in range(4)]
        i_pct = [100.0 * inc_v[i] / totals[i] for i in range(4)]
        u_pct = [100.0 * unk_v[i] / totals[i] for i in range(4)]
        o_pct = [100.0 * oob_v[i] / totals[i] for i in range(4)]

        x = np.arange(4)
        w_bar = 0.16
        ax2.bar(x - 2 * w_bar, f_pct, w_bar, color='#2e7d32', label='可信自由 %')
        ax2.bar(x - w_bar, c_pct, w_bar, color='#d50000', label='直接交叠 %')
        ax2.bar(x, i_pct, w_bar, color='#8e24aa', label='地图不一致 %')
        ax2.bar(x + w_bar, u_pct, w_bar, color='#ff8f00', label='图内未知 %')
        ax2.bar(x + 2 * w_bar, o_pct, w_bar, color='#546e7a', label='图外无传感 %')
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels_cn, fontsize=8.8)
        ax2.set_ylim(0, 118)
        ax2.set_ylabel('连续球检查占比 (%)')
        ax2.legend(loc='upper left', fontsize=7.5, ncol=2, framealpha=0.92)
    else:
        ax2.text(0.5, 0.5, '无新规划成功轨迹', ha='center', va='center', fontsize=11)

    c46 = rep_17a['codex_probes_before_vs_after']['b2_codex_46_49_8_r8mm']['after_17a_fixed']
    c69 = rep_17a['codex_probes_before_vs_after']['b2_codex_69_76_7_r8mm_after_17a']
    note_txt = (
        f"17A 反例修正实测 (B2):\n"
        f"• (46,49,8) r=8mm: 旧报 14.36mm 自由 -> 现判 {c46['independent_status']}\n"
        f"  (free_clr=None, 保守上界 {c46['vol_conservative_nonpos_clearance_ub_mm']}mm, map_incons=True)\n"
        f"• (69,76,7) -2.0m: 实证为 -esdf_max_distance 截断上限\n"
        f"  现判直接交叠但拒绝报 2m 穿透 (metric_trusted={c69['vol_metric_penetration_trusted']})\n"
        f"• 全部轨迹 eligible_for_physical_submission = False"
    )
    ax2.text(
        -0.02, -0.24, note_txt,
        transform=ax2.transAxes, fontsize=7.6, va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.42', facecolor='#f5f7fa', edgecolor='#cfd8dc'),
    )
    ax2.set_title('3. 新规划 B2 分部位证据占比与 17A 修正摘要', fontsize=10.2, fontweight='bold')

    fig.suptitle(
        'exp17 C06 马克杯：原始 RGB-D 全新重规划、17A 距离可信度修正与独立安全核验对比',
        fontsize=12.5, fontweight='bold', y=0.975,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.84, bottom=0.31, wspace=0.36)
    viz_p = out_dir / 'viz/c06_fresh_replan_comparison.png'
    viz_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(viz_p, dpi=150)
    plt.close(fig)
    print(f'[17-Viz] Saved {viz_p}', flush=True)
    return viz_p


def _write_master_summary(out_dir: Path, stage_records: list[dict[str, Any]]) -> None:
    master: dict[str, Any] = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'out_dir': str(out_dir),
        'eligible_for_physical_submission': False,
        'stage_timings_and_status': stage_records,
        'artifacts': {
            '17a_report': '17a/17a_distance_credibility_report.json',
            '17a_nvblox_cap_diag': '17a/17a_nvblox_cap_tsdf_diag.json',
            '17b_seg_summary': '17b/seg/17b_fresh_seg_summary.json',
            '17b_prepare_summary': '17b/17b_prepare_summary.json',
            '17b_bound_decisions': '17b/bound_perception_decisions.json',
            '17b_b2_maps_report': '17b/maps/b2_nvblox/b2_nvblox_maps_report.json',
            '17b_b1_maps_report': '17b/maps/b1_curobo/b1_curobo_maps_report.json',
            '17b_edgegrasp_candidates': '17b/candidates/C06_mug_1view_front_mid_fresh__edgegrasp_std.json',
            '17b_planning_report': '17b/17b_fresh_planning_report.json',
            '17b_verification_report': '17b/17b_unified_verification_report.json',
            '17b_summary_table_csv': '17b/summary_table.csv',
            '17c_sim_precheck': '17c/17c_sim_precheck_and_status.json',
            'viz_c06': 'viz/c06_fresh_replan_comparison.png',
        },
    }
    (out_dir / 'exp17_master_summary.json').write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='exp17_fresh_replan unified single-command & staged entrypoint.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--stage', choices=('all', *ALL_STAGES), default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-attempts', type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = list(ALL_STAGES) if args.stage == 'all' else [args.stage]

    stage_records: list[dict[str, Any]] = []
    for st in stages:
        t0 = time.perf_counter()
        print(f'\n========== [exp17 stage: {st}] ==========', flush=True)
        if st == '17a':
            run_stage_17a(out_dir)
            stage_records.append({'stage': st, 'env': 'base_cpu', 'ok': True, 'elapsed_s': round(time.perf_counter() - t0, 3)})
        elif st == 'nvblox_cap_diag':
            rec = _run_worker_in_conda_env('env_nvblox', 'nvblox_cap_diag', out_dir)
            stage_records.append(rec)
            if not rec['ok']:
                raise RuntimeError(f'Stage {st} failed: {rec}')
        elif st == 'seg':
            rec = _run_worker_in_conda_env('env_vision_seg', 'seg', out_dir)
            stage_records.append(rec)
            if not rec['ok']:
                raise RuntimeError(f'Stage {st} failed: {rec}')
        elif st == 'prepare':
            run_stage_prepare(out_dir)
            stage_records.append({'stage': st, 'env': 'base_cpu', 'ok': True, 'elapsed_s': round(time.perf_counter() - t0, 3)})
        elif st == 'map_b2':
            rec = _run_worker_in_conda_env('env_nvblox', 'map_b2', out_dir)
            stage_records.append(rec)
            if not rec['ok']:
                raise RuntimeError(f'Stage {st} failed: {rec}')
        elif st == 'map_b1':
            rec = _run_worker_in_conda_env('env_curobo', 'map_b1', out_dir)
            stage_records.append(rec)
            if not rec['ok']:
                raise RuntimeError(f'Stage {st} failed: {rec}')
        elif st == 'edgegrasp':
            rec = _run_worker_in_conda_env('env_edgegrasp', 'edgegrasp', out_dir, extra_args=['--seed', str(args.seed)])
            stage_records.append(rec)
            if not rec['ok']:
                raise RuntimeError(f'Stage {st} failed: {rec}')
        elif st == 'plan':
            rec = _run_worker_in_conda_env(
                'env_curobo', 'plan', out_dir,
                extra_args=['--seed', str(args.seed), '--max-attempts', str(args.max_attempts)],
            )
            stage_records.append(rec)
            if not rec['ok']:
                raise RuntimeError(f'Stage {st} failed: {rec}')
        elif st == 'verify':
            run_stage_verify(out_dir)
            stage_records.append({'stage': st, 'env': 'base_cpu', 'ok': True, 'elapsed_s': round(time.perf_counter() - t0, 3)})
        elif st == '17c_precheck':
            rep_17c = run_17c_sim_precheck(out_dir=out_dir)
            print(
                f"[17C-Precheck] passed={rep_17c['sim_precondition_passed']} "
                f"| legal_obs_ready={rep_17c['legal_observation_poses_and_transitions_ready']} "
                f"| blockers={len(rep_17c['blockers'])}",
                flush=True,
            )
            stage_records.append({'stage': st, 'env': 'base_cpu', 'ok': True, 'elapsed_s': round(time.perf_counter() - t0, 3)})
        elif st == 'viz':
            run_stage_viz(out_dir)
            stage_records.append({'stage': st, 'env': 'base_cpu', 'ok': True, 'elapsed_s': round(time.perf_counter() - t0, 3)})

    if args.stage == 'all':
        _write_master_summary(out_dir, stage_records)
    print(f'\n[exp17] Done stage={args.stage}. Outputs in {out_dir}', flush=True)


if __name__ == '__main__':
    main()
