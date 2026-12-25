"""exp15_rgbd_mapping / 15E-1：纯预测观测构建、感知闸门检查、关节限位核验与 offcenter_analytical 候选生成。

运行环境：基础 Python（零 GPU 依赖，严格禁止读取任何预存参考掩膜或动态物体真值作为下游输入）。
关键约束：
1. 严禁调用 `UnifiedLocalEnvironment.from_replay_case`（其默认读取回放内的参考掩膜）；
   只读取原始 RGB-D、逐帧 K、T_world_optical、base_pose_w、q_view_actual、静态固定结构与 15A 存档真实预测；
2. 对所有正例（C06 双视按原序、occ_bottle_V_side_oblique 单视）与负例（C01 漏检、C10 不支持/漏检）
   执行 15D 修复后的 `evaluate_perception_candidate_gate`；
3. 核验最后一帧 `q_view_actual` 相对 `XARM6_COMFORT_LIMITS_DEG` 限位，禁止悄悄替换或裁剪收臂姿态；
4. 导出预测点云包供 `env_edgegrasp` 新推理，并在同输入上运行 `offcenter_analytical` + 统一前筛，
   完整记录每层淘汰原因、宽度、预开口与首个合法翻转。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from mobile_manipulator.grasping.generators import create_grasp_generator
from mobile_manipulator.grasping.interface import (
    GripperFrameAdapter,
    build_online_held_proxy_from_points,
    check_adapted_grasp_online_collisions,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.segmenters.base import (
    validate_and_bind_frame_perception,
    verify_bound_frame_decision,
    verify_multiview_target_identity,
)
from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
from mobile_manipulator.planning.curobo.xarm6_model import get_joint_limits_rad
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import build_static_fixture_shapes

DEFAULT_HIST_15A_DIR = ROOT / 'generated/experiments/exp15_rgbd_mapping/20261223_141637_rgbd_mapping/15a'
DEFAULT_RM4D_PATH = ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz'
DEFAULT_RM4D_MIN_THRESHOLD: float = 0.05
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'


def check_q_comfort_limits(q_rad: np.ndarray, *, tol_rad: float = 1e-4) -> dict[str, Any]:
    lim = get_joint_limits_rad('comfort')
    q = np.asarray(q_rad, dtype=np.float64).reshape(6)
    lo, hi = lim[:, 0], lim[:, 1]
    viol = np.maximum(np.maximum(0.0, lo - q), np.maximum(0.0, q - hi))
    margins = np.minimum(q - lo, hi - q)
    violated = []
    for i in range(6):
        if viol[i] > tol_rad:
            violated.append({
                'joint_index_1based': i + 1,
                'q_deg': round(float(np.rad2deg(q[i])), 3),
                'limit_deg': [round(float(np.rad2deg(lo[i])), 2), round(float(np.rad2deg(hi[i])), 2)],
                'violation_deg': round(float(np.rad2deg(viol[i])), 3),
            })
    return {
        'within_comfort_limits': len(violated) == 0,
        'q_deg': [round(float(v), 3) for v in np.rad2deg(q)],
        'q_rad': [round(float(v), 6) for v in q],
        'min_margin_deg': round(float(np.rad2deg(np.min(margins))), 3),
        'max_violation_deg': round(float(np.rad2deg(np.max(viol))), 3),
        'violated_joints': violated,
    }


def prefilter_and_serialize_proposals(
    proposals: list[Any],
    obs: Any,
    *,
    method_name: str,
    max_keep: int = 4,
    rm4d: Any = None,
    rm4d_min_threshold: float | None = DEFAULT_RM4D_MIN_THRESHOLD,
) -> dict[str, Any]:
    """复用现有 GripperFrameAdapter + L1 + 在线夹爪碰撞 + ComfortRM4D 前筛（与 pipeline.py / evaluate_proposals_four_stages 一致）。

    按生成器原始 `raw_quality_score` 降序保留最多前 `max_keep` 个通过前筛的候选与其首个合法翻转。
    """
    adapter = GripperFrameAdapter()
    l1_planner = GraspPlanner6D(table_height_m=float(obs.floor_z_m))
    if rm4d is None and rm4d_min_threshold is not None and DEFAULT_RM4D_PATH.is_file():
        rm4d = ComfortRM4D.load(DEFAULT_RM4D_PATH)

    bx = np.array([[float(obs.base_pose_w[0])]], dtype=np.float64)
    by = np.array([[float(obs.base_pose_w[1])]], dtype=np.float64)
    byaw = float(obs.base_pose_w[2])

    rej_reasons: dict[str, int] = {}
    n_adapted_ok = 0
    n_l1_pass = 0
    n_col_pass = 0
    n_rm4d_pass = 0
    all_prefiltered: list[dict[str, Any]] = []
    sample_rejected: list[dict[str, Any]] = []

    for orig_rank, prop in enumerate(proposals, 1):
        ad = adapter.adapt(prop, obs, planner=l1_planner)
        if not ad.adapted_ok or ad.grasp is None:
            rk = f'adapt:{ad.reject_reason}'
            rej_reasons[rk] = rej_reasons.get(rk, 0) + 1
            if len(sample_rejected) < 8:
                sample_rejected.append({
                    'orig_rank': orig_rank,
                    'candidate_id': prop.candidate_id,
                    'stage': 'adapt',
                    'reason': ad.reject_reason,
                    'predicted_width_mm': round(float(prop.predicted_width_m) * 1000.0, 2),
                })
            continue
        n_adapted_ok += 1

        if not ad.l1_ok:
            rk = f'L1:{ad.l1_reason.split("(")[0]}'
            rej_reasons[rk] = rej_reasons.get(rk, 0) + 1
            if len(sample_rejected) < 8:
                sample_rejected.append({
                    'orig_rank': orig_rank,
                    'candidate_id': prop.candidate_id,
                    'stage': 'L1',
                    'reason': ad.l1_reason,
                    'grasp_width_mm': round(float(ad.grasp.grasp_width_m) * 1000.0, 2),
                    'pregrasp_opening_mm': round(float(ad.grasp.resolved_pregrasp_opening_m()) * 1000.0, 2),
                })
            continue
        n_l1_pass += 1

        allowed_flips = tuple(prop.metadata.get('allowed_flips', (False, True)))
        col_audit = check_adapted_grasp_online_collisions(ad.grasp, obs, allowed_flips=allowed_flips)
        if not col_audit['ok'] or not col_audit['allowed_flips']:
            rk = str(col_audit['reject_reason'])
            rej_reasons[rk] = rej_reasons.get(rk, 0) + 1
            if len(sample_rejected) < 8:
                sample_rejected.append({
                    'orig_rank': orig_rank,
                    'candidate_id': prop.candidate_id,
                    'stage': 'online_collision_prefilter',
                    'reason': rk,
                    'grasp_width_mm': round(float(ad.grasp.grasp_width_m) * 1000.0, 2),
                    'pregrasp_opening_mm': round(float(ad.grasp.resolved_pregrasp_opening_m()) * 1000.0, 2),
                    'online_collision_audit': col_audit,
                })
            continue
        n_col_pass += 1

        rm_s: float | None = None
        if rm4d is not None:
            rm_s = float(rm4d.query_base_scores(
                np.asarray(ad.grasp.grasp_center_w),
                np.asarray(ad.grasp.approach_dir_w),
                bx, by, base_yaw=byaw, mode='comfort',
            )[0, 0])
            if rm4d_min_threshold is not None and rm_s <= float(rm4d_min_threshold):
                rej_reasons['prefilter:rm4d'] = rej_reasons.get('prefilter:rm4d', 0) + 1
                if len(sample_rejected) < 8:
                    sample_rejected.append({
                        'orig_rank': orig_rank,
                        'candidate_id': prop.candidate_id,
                        'stage': 'rm4d_prefilter',
                        'reason': f'rm4d_score({rm_s:.4f})<={rm4d_min_threshold}',
                        'raw_quality_score': round(float(prop.raw_quality_score), 5) if prop.raw_quality_score is not None else None,
                    })
                continue
        n_rm4d_pass += 1

        # 严格取首个合法翻转（与既有 grasp_planner.py:644-653 换算完全一致）
        selected_flip = bool(col_audit['allowed_flips'][0])
        g = ad.grasp
        app = np.asarray(g.approach_dir_w, dtype=np.float64)
        app /= max(float(np.linalg.norm(app)), 1e-9)
        eef_grasp_w = g.eef_position_w()
        eef_pre_w = eef_grasp_w - app * float(g.pregrasp_backoff_m)
        R_w = g.rotation_matrix(flip_180=selected_flip)
        # 复核工具偏移：eef_grasp_w + R_w[:, 2] * tcp_offset_z_m == grasp_center_w
        tcp_check_err_mm = float(
            np.linalg.norm((eef_grasp_w + R_w[:, 2] * float(g.tcp_offset_z_m)) - np.asarray(g.grasp_center_w)) * 1000.0
        )

        all_prefiltered.append({
            'generator_orig_rank': orig_rank,
            'candidate_id': str(prop.candidate_id),
            'source_method': str(method_name),
            'raw_quality_score': round(float(prop.raw_quality_score), 5) if prop.raw_quality_score is not None else None,
            'rm4d_score': round(float(rm_s), 5) if rm_s is not None else None,
            'gripper_convention': str(prop.gripper_convention),
            'grasp_center_w': [round(float(v), 6) for v in g.grasp_center_w],
            'approach_dir_w': [round(float(v), 6) for v in app],
            'closing_axis_w': [round(float(v), 6) for v in g.closing_axis_w],
            'grasp_width_m': round(float(g.grasp_width_m), 5),
            'pregrasp_opening_m': round(float(g.resolved_pregrasp_opening_m()), 5),
            'pregrasp_backoff_m': round(float(g.pregrasp_backoff_m), 5),
            'tcp_offset_z_m': round(float(g.tcp_offset_z_m), 5),
            'allowed_flips': [bool(fl) for fl in col_audit['allowed_flips']],
            'selected_flip_180': selected_flip,
            'eef_grasp_pos_w': [round(float(v), 6) for v in eef_grasp_w],
            'eef_pregrasp_pos_w': [round(float(v), 6) for v in eef_pre_w],
            'eef_R_w': [[round(float(x), 7) for x in row] for row in R_w],
            'tcp_offset_check_err_mm': round(tcp_check_err_mm, 5),
            'online_collision_audit': col_audit,
        })

    # 与 evaluate_proposals_four_stages(use_method_raw_score_order=True) 一致：按生成器 raw_quality_score 降序
    all_prefiltered.sort(
        key=lambda x: (
            float(x['raw_quality_score']) if x['raw_quality_score'] is not None else -1e9,
            -int(x['generator_orig_rank']),
        ),
        reverse=True,
    )
    for rk, item in enumerate(all_prefiltered, 1):
        item['prefilter_rank'] = rk

    frozen_top = all_prefiltered[: max(0, int(max_keep))]
    if len(proposals) == 0:
        stop_stage = 'stopped_zero_raw_proposals'
    elif n_l1_pass == 0:
        stop_stage = 'stopped_all_rejected_at_L1'
    elif n_col_pass == 0:
        stop_stage = 'stopped_all_rejected_at_online_collision_prefilter'
    elif n_rm4d_pass == 0:
        stop_stage = 'stopped_all_rejected_at_rm4d_prefilter'
    else:
        stop_stage = 'ready_frozen_candidates'

    return {
        'method_name': str(method_name),
        'prefilter_config': {
            'rm4d_enabled': rm4d is not None and rm4d_min_threshold is not None,
            'rm4d_min_threshold': rm4d_min_threshold,
            'ranking_order': 'generator_raw_quality_score_desc',
            'flip_policy': 'first_legal_flip',
        },
        'funnel': {
            'n_raw_proposals': int(len(proposals)),
            'n_adapted_ok': int(n_adapted_ok),
            'n_l1_pass': int(n_l1_pass),
            'n_online_collision_pass': int(n_col_pass),
            'n_rm4d_pass': int(n_rm4d_pass),
            'n_prefilter_pass': int(n_rm4d_pass),
            'n_frozen_selected': int(len(frozen_top)),
            'reject_reasons': rej_reasons,
            'status': stop_stage,
        },
        'sample_rejected': sample_rejected,
        'frozen_candidates': frozen_top,
    }


def _load_15a_lookup(in_15a_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    idx_path = Path(in_15a_dir) / '15a_full_results.json'
    if not idx_path.is_file():
        return {}
    full = json.loads(idx_path.read_text(encoding='utf-8'))
    lut: dict[tuple[str, str], dict[str, Any]] = {}
    for model_key, mod_obj in full.items():
        if not isinstance(mod_obj, dict):
            continue
        for mm in ('strict', 'broad'):
            for rec in mod_obj.get(f'per_frame_{mm}', []):
                lut[(f'{model_key}_{mm}', str(rec['frame_id']))] = rec
    return lut


def load_raw_views_no_oracle(
    scene_spec: dict[str, Any],
    *,
    view_names_filter: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """严格只读取原始传感器观测、标定、位姿与静态固定结构（绝不把预存参考掩膜送入下游）。"""
    ds = scene_spec['dataset']
    if ds == 'obs_replay_v1':
        cdir = OBS_REPLAY_DIR / scene_spec['case_id']
        om = json.loads((cdir / 'online_meta.json').read_text(encoding='utf-8'))
        meta = {
            'scene_id': scene_spec['scene_id'],
            'dataset': ds,
            'case_id': str(om['case_id']),
            'target_class': str(om['target_class']),
            'floor_z_m': float(om['floor_z_m']),
            'shelf_front_edge_x': float(om['shelf_front_edge_x']),
            'shelf_clearance_m': float(om['shelf_clearance_m']),
            'retract_mode': str(om['retract_mode']),
            'static_fixture_shapes': list(om.get('static_fixture_shapes', [])),
        }
        views = []
        allowed_v = set(view_names_filter) if view_names_filter is not None else None
        for vm in om['views']:
            vname = str(vm['view_name'])
            if allowed_v is not None and vname not in allowed_v:
                continue
            fid = f"obs_replay_v1__{om['case_id']}__{vname}"
            with np.load(cdir / vm['file'], allow_pickle=False) as z:
                views.append({
                    'frame_id': fid,
                    'view_name': vname,
                    'source_file': str((cdir / vm['file']).relative_to(ROOT)),
                    'rgb': np.asarray(z['rgb'], dtype=np.uint8),
                    'depth_m': np.asarray(z['depth_m'], dtype=np.float32),
                    'valid_depth': np.asarray(z['valid_depth'], dtype=bool),
                    'K': np.asarray(z['K'], dtype=np.float64),
                    'T_world_optical': np.asarray(z['T_world_optical'], dtype=np.float64),
                    'base_pose_w': tuple(float(x) for x in z['base_pose_w']),
                    'q_view_actual': np.asarray(z['q_view_actual'], dtype=np.float64),
                })
        return meta, views

    if ds == 'm2b1_obs_cache_17':
        manifest = json.loads((M2B1_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
        vname = scene_spec['view_name']
        item = manifest['items'][vname]
        sc_cfg = get_scene_cfg(str(item['scene']))
        static_shapes = build_static_fixture_shapes(sc_cfg)
        meta = {
            'scene_id': scene_spec['scene_id'],
            'dataset': ds,
            'case_id': str(item['task_id']),
            'scene_cfg_name': str(item['scene']),
            'target_class': str(item['object_name']),
            'floor_z_m': 0.50,
            'shelf_front_edge_x': 0.90,
            'shelf_clearance_m': 0.35,
            'retract_mode': str(item['retract_mode']),
            'static_fixture_shapes': static_shapes,
        }
        fid = f'm2b1_obs_cache_17__{vname}'
        with np.load(M2B1_CACHE_DIR / f'{vname}.npz', allow_pickle=False) as z:
            views = [{
                'frame_id': fid,
                'view_name': vname,
                'source_file': str((M2B1_CACHE_DIR / f'{vname}.npz').relative_to(ROOT)),
                'rgb': np.asarray(z['rgb'], dtype=np.uint8),
                'depth_m': np.asarray(z['depth_m'], dtype=np.float32),
                'valid_depth': np.asarray(z['valid_depth'], dtype=bool),
                'K': np.asarray(z['K'], dtype=np.float64),
                'T_world_optical': np.asarray(z['T_world_optical'], dtype=np.float64),
                'base_pose_w': tuple(float(x) for x in z['base_pose']),
                'q_view_actual': np.asarray(z['q_view_actual'], dtype=np.float64),
            }]
        return meta, views
    raise ValueError(f'Unsupported dataset {ds!r}')


_load_raw_views_no_oracle = load_raw_views_no_oracle


def evaluate_scene_views_unified(
    scene_spec: dict[str, Any],
    in_15a_dir: Path,
    *,
    lut_15a: dict[tuple[str, str], dict[str, Any]] | None = None,
    bound_decisions_by_frame: dict[str, dict[str, Any]] | None = None,
    raise_on_binding_mismatch: bool = True,
    depth_min_m: float = 0.05,
    depth_max_m: float = 2.2,
    min_target_3d_points: int = 30,
    views_override: list[dict[str, Any]] | None = None,
    meta_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """候选生成与 B1/B2 建图后端严格共用的逐帧感知判定、输入绑定校验与多视身份确认入口（零 assert）。"""
    in_15a = Path(in_15a_dir).resolve()
    lut = lut_15a if lut_15a is not None else _load_15a_lookup(in_15a)
    bmode = str(scene_spec['backend_mode'])
    expected_mode = str(scene_spec['expected_match_mode'])

    if meta_override is not None and views_override is not None:
        meta = dict(meta_override)
        views = list(views_override)
    else:
        meta, views = load_raw_views_no_oracle(
            scene_spec,
            view_names_filter=scene_spec.get('view_names_filter'),
        )

    frame_entries: list[dict[str, Any]] = []
    frame_results_for_mv: list[dict[str, Any]] = []

    for vw in views:
        fid = str(vw['frame_id'])
        mp = in_15a / 'pred_masks' / bmode / f'{fid}.npz'
        pred_t: np.ndarray | None = None
        pred_o: np.ndarray | None = None
        pmeta: dict[str, Any] | None = None
        load_err: str | None = None
        if not mp.is_file():
            load_err = f'missing_pred_mask_file({mp})'
        else:
            try:
                with np.load(mp, allow_pickle=False) as mz:
                    if 'target_mask' in mz.files:
                        pred_t = np.asarray(mz['target_mask'], dtype=bool)
                    if 'obstacle_mask' in mz.files:
                        pred_o = np.asarray(mz['obstacle_mask'], dtype=bool)
                    if 'meta_json' in mz.files:
                        raw_meta_str = str(mz['meta_json'].item())
                        parsed = json.loads(raw_meta_str)
                        if isinstance(parsed, dict):
                            pmeta = parsed
            except Exception as exc:
                load_err = f'pred_mask_load_error({type(exc).__name__}:{exc})'

        rec_15a = lut.get((bmode, fid))
        if bound_decisions_by_frame is not None and fid in bound_decisions_by_frame:
            ver = verify_bound_frame_decision(
                bound_decisions_by_frame[fid],
                expected_frame_id=fid,
                expected_target_class=meta['target_class'],
                expected_match_mode=expected_mode,
                depth_m=vw.get('depth_m'),
                valid_depth=vw.get('valid_depth'),
                K=vw.get('K'),
                T_world_optical=vw.get('T_world_optical'),
                pred_target_mask=pred_t,
                pred_meta=pmeta,
                aux_record=rec_15a,
                expected_source_file=vw.get('source_file'),
                pred_file_path=mp if mp.is_file() else None,
                raise_on_mismatch=raise_on_binding_mismatch,
            )
            vres = ver['recomputed']
            binding_verified = bool(ver['verified'])
            binding_mismatches = list(ver['mismatches'])
        else:
            vres = validate_and_bind_frame_perception(
                expected_frame_id=fid,
                expected_target_class=meta['target_class'],
                expected_match_mode=expected_mode,
                depth_m=vw.get('depth_m'),
                valid_depth=vw.get('valid_depth'),
                K=vw.get('K'),
                T_world_optical=vw.get('T_world_optical'),
                pred_target_mask=pred_t,
                pred_meta=pmeta,
                aux_record=rec_15a,
                expected_source_file=vw.get('source_file'),
                pred_file_path=mp if mp.is_file() else None,
                depth_min_m=float(depth_min_m),
                depth_max_m=float(depth_max_m),
                floor_z_m=float(meta['floor_z_m']),
                min_target_3d_points=int(min_target_3d_points),
            )
            binding_verified = None
            binding_mismatches = []

        if load_err is not None and load_err not in vres['gate']['failed_checks']:
            vres['gate']['failed_checks'].insert(0, load_err)
            vres['gate']['gate_passed'] = False
            vres['gate']['eligible_for_candidate_generation'] = False
            vres['gate']['allow_target_exclusion_from_env'] = False
            vres['gate']['gate_reason'] = f'blocked:{";".join(vres["gate"]["failed_checks"])}'
            vres['allow_target_exclusion_from_env'] = False
            vres['eligible_for_candidate_generation'] = False
            vres['exclude_mask'] = None
            vres['target_points_w'] = np.empty((0, 3), dtype=np.float64)
            vres['bound_record']['allow_target_exclusion_from_env'] = False
            vres['bound_record']['eligible_for_candidate_generation'] = False
            vres['bound_record']['excluded_mask_pixels'] = 0
            vres['bound_record']['accepted_target_3d_points'] = 0

        if pred_o is None and vres['raw_frame_trusted']:
            h, w = np.asarray(vw['depth_m']).shape
            pred_o = np.zeros((h, w), dtype=bool)
        elif pred_o is not None and vres['raw_frame_trusted']:
            h, w = np.asarray(vw['depth_m']).shape
            if pred_o.shape != (h, w):
                pred_o = np.zeros((h, w), dtype=bool)

        frame_results_for_mv.append(vres)
        frame_entries.append({
            'view': vw,
            'pred_mask_file': str(mp.relative_to(ROOT)) if mp.is_relative_to(ROOT) else str(mp),
            'pred_meta': pmeta or {},
            'pred_target_mask': pred_t,
            'pred_obstacle_mask': pred_o,
            'validation': vres,
            'binding_verified': binding_verified,
            'binding_mismatches': binding_mismatches,
        })

    mv_check = verify_multiview_target_identity(frame_results_for_mv)
    multiview_conflict = (mv_check['action'] == 'stop_cross_instance_fusion')
    if multiview_conflict:
        # 多视身份无法确认：停止跨实例融合，全部视角均不授权排除与贡献目标点，但保留可信原帧环境深度
        for ent in frame_entries:
            vr = ent['validation']
            vr['allow_target_exclusion_from_env'] = False
            vr['eligible_for_candidate_generation'] = False
            vr['exclude_mask'] = None
            vr['target_points_w'] = np.empty((0, 3), dtype=np.float64)
            vr['gate']['gate_passed'] = False
            vr['gate']['eligible_for_candidate_generation'] = False
            vr['gate']['allow_target_exclusion_from_env'] = False
            if 'multiview_identity_conflict_stop_fusion' not in vr['gate']['failed_checks']:
                vr['gate']['failed_checks'].append('multiview_identity_conflict_stop_fusion')
            vr['gate']['gate_reason'] = f'blocked:{";".join(vr["gate"]["failed_checks"])}'
            vr['bound_record']['allow_target_exclusion_from_env'] = False
            vr['bound_record']['eligible_for_candidate_generation'] = False
            vr['bound_record']['excluded_mask_pixels'] = 0
            vr['bound_record']['accepted_target_3d_points'] = 0

    any_confirmed_view = any(bool(e['validation']['eligible_for_candidate_generation']) for e in frame_entries)
    return {
        'scene_id': str(scene_spec['scene_id']),
        'meta': meta,
        'views': views,
        'frame_entries': frame_entries,
        'multiview_identity_check': mv_check,
        'multiview_conflict_stopped': bool(multiview_conflict),
        'any_confirmed_view': bool(any_confirmed_view),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15E-1 pure-prediction inputs & offcenter_analytical.')
    parser.add_argument('--in-15a-dir', type=str, default=str(DEFAULT_HIST_15A_DIR))
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    in_15a = Path(args.in_15a_dir).resolve()
    out_15e = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15e',
        sentinel_files=('15e_prepare_summary.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    inputs_dir = out_15e / 'inputs'
    cands_dir = out_15e / 'candidates'
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cands_dir.mkdir(parents=True, exist_ok=True)

    lut_15a = _load_15a_lookup(in_15a)
    offcenter_gen = create_grasp_generator('offcenter_analytical')

    scene_specs = [
        {
            'scene_id': 'C06_mug_2view_yoloe_broad',
            'role': 'positive_target_2view',
            'dataset': 'obs_replay_v1',
            'case_id': 'C06_shelf_mug_handle_side',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        {
            'scene_id': 'occ_bottle_1view_yoloe_broad',
            'role': 'positive_target_with_unrecognized_neighbor',
            'dataset': 'm2b1_obs_cache_17',
            'view_name': 'occ_bottle_V_side_oblique',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        {
            'scene_id': 'C01_box_2view_yoloe_broad_neg',
            'role': 'negative_missed_yoloe',
            'dataset': 'obs_replay_v1',
            'case_id': 'C01_table_simple_box',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
        {
            'scene_id': 'C10_box_2view_yolo26_strict_neg',
            'role': 'negative_unsupported_yolo26',
            'dataset': 'obs_replay_v1',
            'case_id': 'C10_shelf_pudding_corridor_neighbor',
            'backend_mode': 'a2_yolo26_strict',
            'expected_match_mode': 'strict',
        },
        {
            'scene_id': 'C10_box_2view_yoloe_broad_neg',
            'role': 'negative_missed_yoloe',
            'dataset': 'obs_replay_v1',
            'case_id': 'C10_shelf_pudding_corridor_neighbor',
            'backend_mode': 'a1_yoloe_broad',
            'expected_match_mode': 'broad',
        },
    ]

    summary_scenes: dict[str, Any] = {}
    bound_decisions_out: dict[str, Any] = {
        'schema': 'exp15h_bound_perception_decisions_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'in_15a_dir_readonly': str(in_15a),
        'scenes': {},
    }
    for spec in scene_specs:
        sid = spec['scene_id']
        bmode = spec['backend_mode']
        ev_scene = evaluate_scene_views_unified(spec, in_15a, lut_15a=lut_15a)
        meta = ev_scene['meta']
        views = ev_scene['views']
        frame_entries = ev_scene['frame_entries']
        mv_check = ev_scene['multiview_identity_check']
        any_confirmed_view = bool(ev_scene['any_confirmed_view'])

        ule = UnifiedLocalEnvironment(
            static_fixture_shapes=meta['static_fixture_shapes'],
            floor_z_m=meta['floor_z_m'],
            shelf_front_edge_x=meta['shelf_front_edge_x'],
            shelf_clearance_m=meta['shelf_clearance_m'],
            retract_mode=meta['retract_mode'],
            target_class=meta['target_class'],
            initial_base_pose_w=views[0]['base_pose_w'],
        )

        per_view_gates: list[dict[str, Any]] = []
        bound_frames_map: dict[str, Any] = {}
        for ent in frame_entries:
            vw = ent['view']
            fid = vw['frame_id']
            pmeta = ent['pred_meta']
            pred_t = ent['pred_target_mask']
            pred_o = ent['pred_obstacle_mask']
            vr = ent['validation']
            gate = vr['gate']
            allow_t = bool(vr['eligible_for_candidate_generation'])
            bound_frames_map[fid] = vr['bound_record']

            if vr['allow_env_depth_integration']:
                h, w = vw['depth_m'].shape
                ule.ingest_view(
                    depth_m=vw['depth_m'],
                    valid_depth=vw['valid_depth'],
                    K=vw['K'],
                    T_world_optical=vw['T_world_optical'],
                    target_mask=(vr['exclude_mask'] if (allow_t and vr['exclude_mask'] is not None) else np.zeros((h, w), dtype=bool)),
                    obstacle_mask=(pred_o if pred_o is not None else np.zeros((h, w), dtype=bool)),
                    base_pose_w=vw['base_pose_w'],
                    rgb=vw['rgb'],
                    q_view_actual=vw['q_view_actual'],
                    view_name=vw['view_name'],
                    mask_source=f'real_pred::{bmode}',
                    target_confidence=float(pmeta.get('target_confidence', 0.0)),
                )
            per_view_gates.append({
                'frame_id': fid,
                'view_name': vw['view_name'],
                'source_file': vw['source_file'],
                'pred_mask_file': ent['pred_mask_file'],
                'backend': pmeta.get('backend'),
                'match_mode': pmeta.get('match_mode'),
                'match_status': pmeta.get('match_status'),
                'target_found': bool(pmeta.get('target_found', False)),
                'target_confidence': float(pmeta.get('target_confidence', 0.0)),
                'pred_target_mask_px': int(np.asarray(pred_t, dtype=bool).sum()) if pred_t is not None else 0,
                'pred_obstacle_mask_px': int(np.asarray(pred_o, dtype=bool).sum()) if pred_o is not None else 0,
                'raw_frame_trusted': bool(vr['raw_frame_trusted']),
                'allow_env_depth_integration': bool(vr['allow_env_depth_integration']),
                'base_pose_w': [round(float(v), 6) for v in vw['base_pose_w']],
                'q_view_actual_limit_check': check_q_comfort_limits(vw['q_view_actual']),
                'perception_gate': gate,
                'fingerprints': vr['fingerprints'],
            })

        bound_decisions_out['scenes'][sid] = {
            'scene_id': sid,
            'backend_mode': bmode,
            'expected_match_mode': spec['expected_match_mode'],
            'target_class': meta['target_class'],
            'multiview_identity_check': mv_check,
            'any_confirmed_view': any_confirmed_view,
            'frames': bound_frames_map,
        }

        last_view = views[-1]
        start_limit_chk = check_q_comfort_limits(last_view['q_view_actual'])
        start_base_pose = tuple(float(v) for v in last_view['base_pose_w'])

        if not any_confirmed_view:
            summary_scenes[sid] = {
                'scene_id': sid,
                'role': spec['role'],
                'dataset': meta['dataset'],
                'case_id': meta['case_id'],
                'target_class': meta['target_class'],
                'backend_mode': bmode,
                'oracle_mask_used': False,
                'per_view_gates': per_view_gates,
                'multiview_identity_check': mv_check,
                'start_base_pose_w': [round(float(v), 6) for v in start_base_pose],
                'start_q_view_actual_check': start_limit_chk,
                'overall_perception_passed': False,
                'stopped_stage': (
                    'L0_multiview_identity_conflict_blocked'
                    if ev_scene['multiview_conflict_stopped']
                    else 'L0_perception_gate_blocked'
                ),
                'target_points_count': 0,
                'offcenter_analytical': {'funnel': {'status': 'blocked_by_perception_gate', 'n_frozen_selected': 0}},
            }
            print(f'[15E-1] {sid:36s} | BLOCKED at perception gate (neg control verified)')
            continue

        obs = ule.build_grasp_observation(
            base_pose_w=start_base_pose,
            include_est_geometry=True,
        )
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
                obs.target_points_w, floor_z_m=meta['floor_z_m'], name='pred_target_pc_aabb',
            )
            if pc_spec is not None and pc_T is not None:
                proxy_dict = {
                    'source': str(pc_meta['source']),
                    'shape': str(pc_spec.shape),
                    'size_xyz': [round(float(v), 6) for v in pc_spec.size],
                    'radius_m': None,
                    'world_pose_4x4': [[round(float(x), 7) for x in row] for row in pc_T],
                }

        # 保存纯预测输入包（供 env_edgegrasp 新推理，绝不含真值）
        npz_path = inputs_dir / f'{sid}_pred_input.npz'
        np.savez_compressed(
            npz_path,
            target_points_w=obs.target_points_w.astype(np.float64),
            obstacle_points_w=obs.obstacle_points_w.astype(np.float64),
            T_world_camera_latest=np.asarray(obs.T_world_camera_latest, dtype=np.float64),
            base_pose_w=np.asarray(start_base_pose, dtype=np.float64),
            q_view_actual=np.asarray(last_view['q_view_actual'], dtype=np.float64),
        )
        input_meta = {
            'scene_id': sid,
            'role': spec['role'],
            'dataset': meta['dataset'],
            'case_id': meta['case_id'],
            'target_class': meta['target_class'],
            'backend_mode': bmode,
            'oracle_mask_used': False,
            'view_names_order': [v['view_name'] for v in views],
            'floor_z_m': meta['floor_z_m'],
            'shelf_front_edge_x': meta['shelf_front_edge_x'],
            'shelf_clearance_m': meta['shelf_clearance_m'],
            'retract_mode': meta['retract_mode'],
            'static_fixture_shapes': meta['static_fixture_shapes'],
            'start_base_pose_w': [round(float(v), 6) for v in start_base_pose],
            'start_q_view_actual_check': start_limit_chk,
            'n_target_points_w': int(len(obs.target_points_w)),
            'n_obstacle_points_w': int(len(obs.obstacle_points_w)),
            'est_geometry': est_dict,
            'predicted_target_proxy': proxy_dict,
            'npz_file': str(npz_path.relative_to(out_15e)),
        }
        (inputs_dir / f'{sid}_pred_input.json').write_text(
            json.dumps(input_meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
        )

        # 运行 offcenter_analytical + 统一前筛
        raw_props = offcenter_gen.generate(obs)
        off_res = prefilter_and_serialize_proposals(
            raw_props, obs, method_name='offcenter_analytical', max_keep=4,
        )
        (cands_dir / f'{sid}__offcenter_analytical.json').write_text(
            json.dumps(off_res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
        )

        summary_scenes[sid] = {
            'scene_id': sid,
            'role': spec['role'],
            'dataset': meta['dataset'],
            'case_id': meta['case_id'],
            'target_class': meta['target_class'],
            'backend_mode': bmode,
            'oracle_mask_used': False,
            'per_view_gates': per_view_gates,
            'start_base_pose_w': [round(float(v), 6) for v in start_base_pose],
            'start_q_view_actual_check': start_limit_chk,
            'overall_perception_passed': True,
            'target_points_count': int(len(obs.target_points_w)),
            'obstacle_points_count': int(len(obs.obstacle_points_w)),
            'est_geometry': est_dict,
            'predicted_target_proxy': proxy_dict,
            'offcenter_analytical': off_res['funnel'],
        }
        print(
            f'[15E-1] {sid:36s} | pts={len(obs.target_points_w):5d} '
            f'| start_comfort={start_limit_chk["within_comfort_limits"]} '
            f'(max_viol={start_limit_chk["max_violation_deg"]}deg) '
            f'| est_size={est_dict["est_size_xyz"] if est_dict else None} '
            f'| offcenter={off_res["funnel"]["n_raw_proposals"]}->{off_res["funnel"]["n_l1_pass"]}->{off_res["funnel"]["n_prefilter_pass"]} '
            f'({off_res["funnel"]["status"]})'
        )

    bound_path = out_15e / 'bound_perception_decisions.json'
    bound_path.write_text(json.dumps(bound_decisions_out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    out_json = out_15e / '15e_prepare_summary.json'
    out_json.write_text(
        json.dumps(
            {
                'generated_at': datetime.now().isoformat(timespec='seconds'),
                'in_15a_dir_readonly': str(in_15a),
                'bound_decisions_file': str(bound_path.relative_to(out_15e)),
                'oracle_mask_used': False,
                'scenes': summary_scenes,
            },
            indent=2,
            ensure_ascii=False,
        ) + '\n',
        encoding='utf-8',
    )
    print(f'[15E-1] Saved summary to {out_json} and bound decisions to {bound_path}')


if __name__ == '__main__':
    main()
