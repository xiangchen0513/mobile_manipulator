"""16C 统一离线回放安全核验管线（串联 15H 感知绑定 + 16A 本体过滤 + 地图载入/版本核验 + 16B 轨迹核验）。

设计原则：
1. 复用成熟模块：直接编排 `segmenters/base.py`、`robot_body_filter.py`、`esdf_grid.py` 与
   `pregrasp_safety_verifier.py`，绝不为不同场景维护多套分叉逻辑；
2. 零在线真值泄漏：主入口只读取原始 RGB-D、相机标定/外参、机器人实际状态、已知静态结构与
   实际预测掩膜，严禁读取动态物体真值位姿或参考掩膜用于过滤或轨迹决策；
3. 隔离事后评分：仅在主判定结果冻结后，通过独立事后评分函数对比参考邻物掩膜/点云（仅作诊断）；
4. 严格版本溯源：完整记录输入来源、缓存版本/哈希、本体过滤状态、地图是否已过滤、耗时与停止原因；
   绝不把预存未过滤旧图标记为已过滤；全部输出恒定标 `eligible_for_physical_submission=False`。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, load_esdf_grid_npz
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.robot_body_filter import (
    GripperCaptureState,
    RobotBodyFilterConfig,
    filter_robot_body_depth,
)
from mobile_manipulator.perception.segmenters.base import (
    compute_array_sha256,
    sha256_file,
    validate_and_bind_frame_perception,
    verify_multiview_target_identity,
)
from mobile_manipulator.perception.sync_capture import (
    verify_synchronized_frame_npz_roundtrip,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    STATUS_INPUT_INVALID,
    get_cached_sphere_model,
    verify_pregrasp_trajectory,
)


def _canonical_json_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def compute_target_points_sha256(target_points_w: np.ndarray | None) -> str:
    """计算目标三维点云内容的确定性 SHA-256（拦截同点数不同内容）。"""
    if target_points_w is None:
        return 'NONE'
    arr = np.ascontiguousarray(np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3))
    return compute_array_sha256(arr)


def compute_target_proxy_sha256(proxy: Mapping[str, Any] | None) -> str:
    """计算预测目标代理的确定性 SHA-256（拦截错目标代理）。"""
    if proxy is None:
        return 'NONE'
    norm = {
        'shape': str(proxy.get('shape', '')).strip().lower(),
        'size_xyz': [round(float(v), 6) for v in np.asarray(proxy['size_xyz'], dtype=np.float64).reshape(3)]
        if 'size_xyz' in proxy and proxy['size_xyz'] is not None else None,
        'radius_m': round(float(proxy['radius_m']), 6) if proxy.get('radius_m') is not None else None,
        'world_pose_4x4': [
            [round(float(x), 6) for x in row]
            for row in np.asarray(proxy['world_pose_4x4'], dtype=np.float64).reshape(4, 4)
        ] if 'world_pose_4x4' in proxy and proxy['world_pose_4x4'] is not None else None,
    }
    return _canonical_json_hash(norm)


def compute_pregrasp_target_sha256(
    eef_pregrasp_pos_w: Sequence[float] | np.ndarray | None,
    eef_R_w: Sequence[Sequence[float]] | np.ndarray | None,
    pregrasp_opening_m: float | None,
) -> str:
    """计算预抓目标位姿与预开口的确定性 SHA-256。"""
    if eef_pregrasp_pos_w is None or eef_R_w is None or pregrasp_opening_m is None:
        return 'NONE'
    norm = {
        'eef_pregrasp_pos_w': [round(float(v), 6) for v in np.asarray(eef_pregrasp_pos_w, dtype=np.float64).reshape(3)],
        'eef_R_w': [
            [round(float(x), 6) for x in row]
            for row in np.asarray(eef_R_w, dtype=np.float64).reshape(3, 3)
        ],
        'pregrasp_opening_m': round(float(pregrasp_opening_m), 6),
    }
    return _canonical_json_hash(norm)


def build_planning_input_provenance(
    *,
    frame_reports: Sequence[Mapping[str, Any]],
    latest_frame: Mapping[str, Any],
    gripper_state: GripperCaptureState,
    target_points_w: np.ndarray | None,
    predicted_target_proxy: Mapping[str, Any] | None,
    map_meta: Mapping[str, Any] | None,
    candidate_id: str | None = None,
    candidate_source_method: str | None = None,
    eef_pregrasp_pos_w: Sequence[float] | np.ndarray | None = None,
    eef_R_w: Sequence[Sequence[float]] | np.ndarray | None = None,
    pregrasp_opening_m: float | None = None,
    generation_role: str = 'fresh_replan',
) -> dict[str, Any]:
    """构建 17B-3 全链路规划输入与版本溯源签名（用于精确区分新旧规划与历史对照）。"""
    obs_frame_ids = [str(r['frame_id']) for r in frame_reports]
    obs_frame_sha256s = [str(r['frame_file_sha256']) for r in frame_reports]
    obs_timestamps = [r.get('sample_timestamp_sim_s') for r in frame_reports]
    binding_shas = [
        str((r.get('bound_record') or {}).get('fingerprints', {}).get('binding_sha256', ''))
        for r in frame_reports
    ]
    def _extract_rf_fp(r: Mapping[str, Any], key: str) -> str:
        rf = r.get('robot_filter_summary') or {}
        br = r.get('bound_record') or {}
        return str(
            (rf.get('fingerprints') or {}).get(key)
            or (br.get('fingerprints') or {}).get(key)
            or rf.get(key)
            or ''
        )

    robot_conf_shas = [_extract_rf_fp(r, 'robot_confirmed_mask_sha256') for r in frame_reports]
    robot_amb_shas = [_extract_rf_fp(r, 'robot_ambiguous_mask_sha256') for r in frame_reports]
    t_pts_arr = (
        np.asarray(target_points_w, dtype=np.float64).reshape(-1, 3)
        if target_points_w is not None and len(target_points_w) > 0
        else np.empty((0, 3), dtype=np.float64)
    )
    t_pts_sha = compute_target_points_sha256(t_pts_arr)
    proxy_sha = compute_target_proxy_sha256(predicted_target_proxy)
    pregrasp_sha = compute_pregrasp_target_sha256(eef_pregrasp_pos_w, eef_R_w, pregrasp_opening_m)
    m_meta = dict(map_meta) if isinstance(map_meta, Mapping) else {}
    return {
        'schema': 'exp17b_planning_provenance_v1',
        'generation_role': str(generation_role),
        'observation_frame_ids': obs_frame_ids,
        'observation_frame_sha256s': obs_frame_sha256s,
        'observation_timestamps_sim_s': obs_timestamps,
        'start_frame_id': str(latest_frame['frame_id']),
        'start_frame_sha256': str(latest_frame.get('file_sha256', '')),
        'start_q_rad': [round(float(v), 7) for v in np.asarray(latest_frame['q_view_actual'], dtype=np.float64).reshape(6)],
        'base_pose_w': [round(float(v), 6) for v in latest_frame['base_pose_w']],
        'joint_names': list(latest_frame.get('joint_names', ARM_CONTROL_CFG.joint_names)),
        'gripper_capture_state': gripper_state.to_dict(),
        'perception_binding_sha256s': binding_shas,
        'robot_confirmed_mask_sha256s': robot_conf_shas,
        'robot_ambiguous_mask_sha256s': robot_amb_shas,
        'target_points_count': int(len(t_pts_arr)),
        'target_points_sha256': t_pts_sha,
        'predicted_target_proxy_sha256': proxy_sha,
        'esdf_map_version_hash': m_meta.get('map_version_hash'),
        'esdf_backend_name': m_meta.get('backend_name'),
        'esdf_robot_body_mask_applied': bool(m_meta.get('robot_body_mask_applied', False)),
        'candidate_id': str(candidate_id) if candidate_id is not None else None,
        'candidate_source_method': str(candidate_source_method) if candidate_source_method is not None else None,
        'pregrasp_target_sha256': pregrasp_sha,
    }


def evaluate_trajectory_provenance_match(
    *,
    current_provenance: Mapping[str, Any],
    trajectory_provenance: Mapping[str, Any] | None,
    trajectory_data: Mapping[str, Any],
    current_frame: Mapping[str, Any],
    start_tol_rad: float = 1e-3,
    base_pos_tol_m: float = 2e-3,
    base_yaw_tol_rad: float = 5e-3,
    mark_historical_comparison_only: bool = False,
) -> dict[str, Any]:
    """17B-3 严格新旧轨迹与输入一致性核验（绝不因地图开启本体过滤就误判新轨迹陈旧）。

    拦截范围：
    - 缺失溯源元数据（历史旧轨迹）或显式标记为历史固定路径对照；
    - 帧 ID 或原始帧内容哈希不符；
    - 轨迹起点相对当前观测帧 `q_view_actual` 偏差超阈（禁止只让轨迹与自己存的起点比）；
    - 底盘站位相对当前帧不符、关节顺序不符；
    - 拍摄开度来源/开度值、分割绑定哈希、机器人本体掩膜哈希不符；
    - 目标点云点数或内容哈希不符（精准拦截“同点数不同内容”）；
    - 预测目标代理哈希不符；
    - 地图版本哈希不符；
    - 候选 ID 或预抓目标位姿/预开口不符。
    """
    mismatches: list[str] = []
    cur_q = np.asarray(current_frame['q_view_actual'], dtype=np.float64).reshape(6)
    cur_bp = np.asarray(current_frame['base_pose_w'], dtype=np.float64).reshape(3)
    tr_q0 = np.asarray(trajectory_data['q_traj_rad'], dtype=np.float64)[0].reshape(6)
    tr_bp = np.asarray(trajectory_data['base_pose_w'], dtype=np.float64).reshape(3)

    dq_vs_frame = float(np.max(np.abs(tr_q0 - cur_q)))
    if dq_vs_frame > float(start_tol_rad):
        mismatches.append(f'start_q_mismatch_vs_current_frame(max_diff_rad={dq_vs_frame:.6f})')

    db_xy = float(math.hypot(float(tr_bp[0] - cur_bp[0]), float(tr_bp[1] - cur_bp[1])))
    db_yaw = float(abs(math.atan2(math.sin(float(tr_bp[2] - cur_bp[2])), math.cos(float(tr_bp[2] - cur_bp[2])))))
    if db_xy > float(base_pos_tol_m) or db_yaw > float(base_yaw_tol_rad):
        mismatches.append(f'base_pose_mismatch_vs_current_frame(xy_mm={db_xy*1000:.2f},yaw_deg={math.degrees(db_yaw):.3f})')

    is_historical = bool(mark_historical_comparison_only)
    if trajectory_provenance is None or not isinstance(trajectory_provenance, Mapping):
        is_historical = True
        mismatches.append('missing_trajectory_provenance_metadata')
        role = 'historical_unversioned'
    else:
        role = str(trajectory_provenance.get('generation_role', 'unknown'))
        if role != 'fresh_replan':
            is_historical = True
            mismatches.append(f'non_fresh_generation_role({role})')

        if list(trajectory_provenance.get('observation_frame_ids', [])) != list(current_provenance['observation_frame_ids']):
            mismatches.append('observation_frame_ids_mismatch')
        if list(trajectory_provenance.get('observation_frame_sha256s', [])) != list(current_provenance['observation_frame_sha256s']):
            mismatches.append('observation_frame_content_sha256_mismatch')
        if str(trajectory_provenance.get('start_frame_id', '')) != str(current_provenance['start_frame_id']):
            mismatches.append('start_frame_id_mismatch')
        if list(trajectory_provenance.get('joint_names', [])) != list(current_provenance['joint_names']):
            mismatches.append('joint_names_mismatch')

        tr_g = trajectory_provenance.get('gripper_capture_state') or {}
        cur_g = current_provenance.get('gripper_capture_state') or {}
        if (
            str(tr_g.get('source', '')).lower() != str(cur_g.get('source', '')).lower()
            or tr_g.get('opening_m') != cur_g.get('opening_m')
        ):
            mismatches.append('gripper_capture_state_mismatch')

        if list(trajectory_provenance.get('perception_binding_sha256s', [])) != list(current_provenance['perception_binding_sha256s']):
            mismatches.append('perception_binding_sha256_mismatch')
        if list(trajectory_provenance.get('robot_confirmed_mask_sha256s', [])) != list(current_provenance['robot_confirmed_mask_sha256s']):
            mismatches.append('robot_confirmed_mask_sha256_mismatch')

        tr_npts = trajectory_provenance.get('target_points_count')
        cur_npts = current_provenance.get('target_points_count')
        tr_tsha = trajectory_provenance.get('target_points_sha256')
        cur_tsha = current_provenance.get('target_points_sha256')
        if tr_npts != cur_npts:
            mismatches.append(f'target_points_count_mismatch(traj={tr_npts},current={cur_npts})')
        elif tr_tsha != cur_tsha:
            mismatches.append('target_points_content_mismatch_same_count')

        if trajectory_provenance.get('predicted_target_proxy_sha256') != current_provenance.get('predicted_target_proxy_sha256'):
            mismatches.append('predicted_target_proxy_sha256_mismatch')

        if trajectory_provenance.get('esdf_map_version_hash') != current_provenance.get('esdf_map_version_hash'):
            mismatches.append(
                f"esdf_map_version_hash_mismatch(traj={trajectory_provenance.get('esdf_map_version_hash')},"
                f"current={current_provenance.get('esdf_map_version_hash')})"
            )

        # 核对轨迹自身携带的预抓目标位姿与溯源一致
        tr_pre_sha_actual = compute_pregrasp_target_sha256(
            trajectory_data.get('eef_pregrasp_pos_w'),
            trajectory_data.get('eef_R_w'),
            trajectory_data.get('pregrasp_opening_m'),
        )
        if trajectory_provenance.get('pregrasp_target_sha256') not in (None, 'NONE') and (
            trajectory_provenance.get('pregrasp_target_sha256') != tr_pre_sha_actual
        ):
            mismatches.append('pregrasp_target_pose_mismatch_vs_provenance')
        if current_provenance.get('pregrasp_target_sha256') not in (None, 'NONE') and (
            current_provenance.get('pregrasp_target_sha256') != tr_pre_sha_actual
        ):
            mismatches.append('pregrasp_target_pose_mismatch_vs_current_candidate')

    data_matched = (len(mismatches) == 0) and (not is_historical)
    if data_matched:
        match_status = 'FRESH_MATCHED'
    elif is_historical:
        match_status = 'HISTORICAL_COMPARISON_ONLY'
    else:
        match_status = 'STALE_OR_MISMATCHED_INPUTS'

    return {
        'data_matched': bool(data_matched),
        'match_status': match_status,
        'generation_role': role,
        'is_historical_comparison_only': bool(is_historical),
        'eligible_as_fresh_replan': bool(data_matched),
        'trajectory_requires_regeneration': bool(not data_matched),
        'start_q_max_diff_vs_current_frame_rad': round(dq_vs_frame, 7),
        'base_pose_xy_diff_vs_current_frame_mm': round(db_xy * 1000.0, 3),
        'base_pose_yaw_diff_vs_current_frame_deg': round(math.degrees(db_yaw), 4),
        'mismatch_reasons': mismatches,
    }


def load_replay_frame_readonly(
    npz_path: str | Path,
    *,
    view_name: str = '',
    frame_id: str = '',
    require_synchronized_frame: bool = False,
) -> dict[str, Any]:
    """只读加载单帧原始 RGB-D 与机器人状态（支持旧回放与 18A 同步采集帧回读防篡改核验；禁止暴露参考掩膜或动态真值）。"""
    p = Path(npz_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f'Replay frame NPZ not found: {p}')
    rt_chk = verify_synchronized_frame_npz_roundtrip(
        p,
        require_synchronized=bool(require_synchronized_frame),
    )
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        bp_key = (
            'actual_base_pose_w' if 'actual_base_pose_w' in files
            else ('base_pose_w' if 'base_pose_w' in files else ('base_pose' if 'base_pose' in files else None))
        )
        if bp_key is None:
            raise ValueError(f'Missing actual_base_pose_w/base_pose_w/base_pose in {p}')
        bp = tuple(float(v) for v in np.asarray(z[bp_key], dtype=np.float64).reshape(3))
        q_key = 'robot_q_at_capture' if 'robot_q_at_capture' in files else 'q_view_actual'
        q_arr = np.asarray(z[q_key], dtype=np.float64).reshape(6).copy()
        sync_meta = None
        if 'sync_meta_json' in files:
            try:
                sync_meta = json.loads(str(z['sync_meta_json'].item()))
            except Exception:
                sync_meta = None
        sample_ts = (
            float(np.asarray(z['sample_timestamp_sim_s']).reshape(-1)[0])
            if 'sample_timestamp_sim_s' in files
            else (sync_meta.get('sample_timestamp_sim_s') if isinstance(sync_meta, dict) else None)
        )
        if sample_ts is not None and not math.isfinite(float(sample_ts)):
            sample_ts = None
        measured_gap_m = (
            float(np.asarray(z['gripper_opening_m']).reshape(-1)[0])
            if 'gripper_opening_m' in files
            else (sync_meta.get('gripper_opening_m') if isinstance(sync_meta, dict) else None)
        )
        if measured_gap_m is not None and not math.isfinite(float(measured_gap_m)):
            measured_gap_m = None

        derived_g_dict = rt_chk.get('derived_gripper_capture_state')
        derived_g_obj = (
            GripperCaptureState(
                source=str(derived_g_dict['source']),
                opening_m=derived_g_dict.get('opening_m'),
                provenance=str(derived_g_dict.get('provenance', '')),
            )
            if isinstance(derived_g_dict, dict) else None
        )
        out = {
            'file_path': str(p),
            'file_sha256': sha256_file(p),
            'view_name': str(view_name or p.stem),
            'frame_id': str(frame_id or p.stem),
            'rgb': np.asarray(z['rgb'], dtype=np.uint8).copy() if 'rgb' in files else None,
            'depth_m': np.asarray(z['depth_m'], dtype=np.float32).copy(),
            'valid_depth': np.asarray(z['valid_depth'], dtype=bool).copy(),
            'K': np.asarray(z['K'], dtype=np.float64).copy(),
            'T_world_optical': np.asarray(z['T_world_optical'], dtype=np.float64).copy(),
            'q_view_actual': q_arr,
            'base_pose_w': bp,
            'base_pose_key_in_npz': bp_key,
            'joint_names': (
                [str(x) for x in np.asarray(z['arm_joint_names']).reshape(-1)]
                if 'arm_joint_names' in files
                else (
                    list(sync_meta.get('arm_joint_names', ARM_CONTROL_CFG.joint_names))
                    if isinstance(sync_meta, dict) else list(ARM_CONTROL_CFG.joint_names)
                )
            ),
            'sample_timestamp_sim_s': sample_ts,
            'measured_gripper_opening_m': measured_gap_m,
            'sync_meta': sync_meta,
            'frame_format': rt_chk['frame_format'],
            'is_legacy_format': bool(rt_chk['is_legacy_format']),
            'historical_evidence_tier': rt_chk['historical_evidence_tier'],
            'sync_roundtrip': rt_chk,
            'sync_roundtrip_verified': bool(rt_chk['roundtrip_verified']),
            'time_pose_sync_verified': rt_chk['time_pose_sync_verified'],
            'observation_usable': rt_chk['observation_usable'],
            'sync_verified': rt_chk['sync_verified'],
            'eligible_as_trusted_planning_start': bool(rt_chk['eligible_as_trusted_planning_start']),
            'derived_gripper_capture_state': derived_g_obj,
            'has_measured_gripper_field_in_npz': any(
                k in files for k in ('gripper_actual', 'gripper_opening_m', 'finger_gap_m', 'gripper_q', 'gripper_left_joint_m')
            ),
            'npz_keys': sorted(files),
        }
    return out


def load_prediction_npz_readonly(
    pred_npz_path: str | Path,
    *,
    aux_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读加载 15A 存档预测掩膜与元数据（零回退、保留缺失字段以触发 15H 校验）。"""
    p = Path(pred_npz_path).resolve()
    if not p.is_file():
        return {
            'exists': False,
            'file_path': str(p),
            'file_sha256': None,
            'pred_target_mask': None,
            'pred_meta': None,
            'aux_record': dict(aux_record) if isinstance(aux_record, Mapping) else None,
        }
    with np.load(p, allow_pickle=False) as z:
        mask = np.asarray(z['target_mask'], dtype=bool).copy() if 'target_mask' in z.files else None
        meta_raw = json.loads(str(z['meta_json'].item())) if 'meta_json' in z.files else None
    return {
        'exists': True,
        'file_path': str(p),
        'file_sha256': sha256_file(p),
        'pred_target_mask': mask,
        'pred_meta': meta_raw,
        'aux_record': dict(aux_record) if isinstance(aux_record, Mapping) else None,
    }


def load_saved_trajectory_readonly(traj_npz_path: str | Path) -> dict[str, Any]:
    """只读加载已存预抓轨迹 NPZ（兼容历史旧轨迹与 17B 带完整溯源的新轨迹）。"""
    p = Path(traj_npz_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f'Trajectory NPZ not found: {p}')
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        opening_raw = np.asarray(z['pregrasp_opening_m'], dtype=np.float64).reshape(-1)
        prov = json.loads(str(z['provenance_json'].item())) if 'provenance_json' in files else None
        planner_ok = (
            bool(np.asarray(z['planner_success']).reshape(-1)[0])
            if 'planner_success' in files else True
        )
        out = {
            'file_path': str(p),
            'file_sha256': sha256_file(p),
            'q_traj_rad': np.asarray(z['q_traj_rad'], dtype=np.float64).copy(),
            'q_start_rad': np.asarray(z['q_start_rad'], dtype=np.float64).reshape(6).copy(),
            'base_pose_w': tuple(float(v) for v in np.asarray(z['base_pose_w'], dtype=np.float64).reshape(3)),
            'eef_pregrasp_pos_w': np.asarray(z['eef_pregrasp_pos_w'], dtype=np.float64).reshape(3).copy(),
            'eef_R_w': np.asarray(z['eef_R_w'], dtype=np.float64).reshape(3, 3).copy(),
            'pregrasp_opening_m': float(opening_raw[0]),
            'planner_success': planner_ok,
            'provenance': prov,
        }
    return out


def run_single_scene_offline_replay(
    *,
    scene_id: str,
    target_class: str,
    expected_match_mode: str,
    frame_inputs: Sequence[Mapping[str, Any]],
    static_fixture_shapes: Sequence[Mapping[str, Any]],
    floor_z_m: float,
    gripper_state: GripperCaptureState,
    robot_filter_config: RobotBodyFilterConfig | None = None,
    esdf_maps: Mapping[str, UniformESDFGrid | str | Path] | None = None,
    predicted_target_proxy: Mapping[str, Any] | None = None,
    trajectories_to_verify: Sequence[Mapping[str, Any]] = (),
    verifier_config: PregraspSafetyVerifierConfig | None = None,
    depth_min_m: float = 0.05,
    depth_max_m: float = 2.20,
    min_target_3d_points: int = 30,
) -> dict[str, Any]:
    """执行单场景完整离线安全回放：16A 本体过滤 -> 15H/16A 逐帧绑定 -> 地图核验 -> 17A/17B 轨迹与溯源核验。"""
    t_total0 = time.perf_counter()
    rf_cfg = robot_filter_config if robot_filter_config is not None else RobotBodyFilterConfig()
    v_cfg = verifier_config if verifier_config is not None else PregraspSafetyVerifierConfig()

    per_frame_reports: list[dict[str, Any]] = []
    frame_validations: list[dict[str, Any]] = []
    raw_frame_artifacts: list[dict[str, Any]] = []

    t_perc0 = time.perf_counter()
    for fi in frame_inputs:
        fr = fi['frame']
        pred = fi['prediction']
        fid = str(fr['frame_id'])
        is_sync_frame = (fr.get('is_legacy_format') is False) or (
            isinstance(fr.get('sync_roundtrip'), Mapping) and not bool(fr['sync_roundtrip'].get('is_legacy_format', True))
        )
        gstate_frame = fi.get('gripper_state')
        if gstate_frame is None:
            if is_sync_frame and isinstance(fr.get('derived_gripper_capture_state'), GripperCaptureState):
                gstate_frame = fr['derived_gripper_capture_state']
            else:
                gstate_frame = gripper_state

        # 1) 16A 机器人本体过滤（逐帧使用本帧实测开度与实测站位）
        t_rf0 = time.perf_counter()
        rf_res = filter_robot_body_depth(
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            base_pose_w=fr['base_pose_w'],
            q_arm_rad=fr['q_view_actual'],
            gripper_state=gstate_frame,
            pred_target_mask=pred.get('pred_target_mask'),
            config=rf_cfg,
        )
        rf_ms = round((time.perf_counter() - t_rf0) * 1000.0, 2)

        # 2) 15H + 16A 联合逐帧感知校验与输入绑定
        t_bind0 = time.perf_counter()
        val_res = validate_and_bind_frame_perception(
            expected_frame_id=fid,
            expected_target_class=target_class,
            expected_match_mode=expected_match_mode,
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred.get('pred_target_mask'),
            pred_meta=pred.get('pred_meta'),
            aux_record=pred.get('aux_record'),
            expected_source_file=fi.get('expected_source_file'),
            pred_file_path=pred.get('file_path') if pred.get('exists') else None,
            depth_min_m=depth_min_m,
            depth_max_m=depth_max_m,
            floor_z_m=floor_z_m,
            min_target_3d_points=min_target_3d_points,
            robot_filter_result=rf_res,
        )
        bind_ms = round((time.perf_counter() - t_bind0) * 1000.0, 2)

        # 18A-2 强门控：若同步新帧回读完整性或同步/可用性校验失败，严禁进入建图、目标排除与候选生成！
        sync_block_reasons: list[str] = []
        if is_sync_frame:
            rt_info = fr.get('sync_roundtrip') or {}
            if not bool(fr.get('sync_roundtrip_verified', False)):
                sync_block_reasons.extend(rt_info.get('roundtrip_errors') or ['sync_roundtrip_unverified'])
            if not bool(fr.get('sync_verified', False)):
                sync_block_reasons.extend(rt_info.get('recomputed_errors') or ['sync_frame_unverified'])
            if not bool(fr.get('eligible_as_trusted_planning_start', False)) and not sync_block_reasons:
                # 例如 valid=False / ready=False / contact_safety!=NORMAL / 缺右指 / 超舒适限位
                sync_block_reasons.extend(rt_info.get('recomputed_errors') or ['sync_frame_not_trusted_start'])
            if sync_block_reasons:
                dedup_sb = list(dict.fromkeys(sync_block_reasons))
                val_res['raw_frame_trusted'] = False
                val_res['allow_env_depth_integration'] = False
                val_res['allow_target_exclusion_from_env'] = False
                val_res['eligible_for_candidate_generation'] = False
                if isinstance(val_res.get('exclude_mask'), np.ndarray):
                    val_res['exclude_mask'] = np.zeros_like(val_res['exclude_mask'], dtype=bool)
                val_res['target_points_w'] = np.empty((0, 3), dtype=np.float64)
                br = val_res['bound_record']
                br['raw_frame_trusted'] = False
                br['allow_env_depth_integration'] = False
                br['allow_target_exclusion_from_env'] = False
                br['eligible_for_candidate_generation'] = False
                br['excluded_mask_pixels'] = 0
                br['accepted_target_3d_points'] = 0
                br['sync_roundtrip_blocked'] = True
                br['sync_roundtrip_errors'] = dedup_sb
                br['gate']['gate_passed'] = False
                br['gate']['eligible_for_candidate_generation'] = False
                br['gate']['allow_target_exclusion_from_env'] = False
                br['gate']['gate_reason'] = f"blocked:sync_roundtrip_invalid:{';'.join(dedup_sb[:4])}"
                br['gate']['failed_checks'] = list(br['gate'].get('failed_checks') or []) + dedup_sb

        # 对照：计算无本体过滤时的 15H 目标点数（用于精确衡量 16A 过滤是否造成目标点损失）
        val_no_rf = validate_and_bind_frame_perception(
            expected_frame_id=fid,
            expected_target_class=target_class,
            expected_match_mode=expected_match_mode,
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_world_optical=fr['T_world_optical'],
            pred_target_mask=pred.get('pred_target_mask'),
            pred_meta=pred.get('pred_meta'),
            aux_record=pred.get('aux_record'),
            expected_source_file=fi.get('expected_source_file'),
            pred_file_path=pred.get('file_path') if pred.get('exists') else None,
            depth_min_m=depth_min_m,
            depth_max_m=depth_max_m,
            floor_z_m=floor_z_m,
            min_target_3d_points=min_target_3d_points,
            robot_filter_result=None,
        )

        pts_before = int(len(val_no_rf['target_points_w'])) if not sync_block_reasons else 0
        pts_after = int(len(val_res['target_points_w']))
        frame_validations.append(val_res)
        raw_frame_artifacts.append({
            'frame': fr,
            'prediction': pred,
            'gripper_state': gstate_frame,
            'robot_filter': rf_res,
            'validation': val_res,
        })
        per_frame_reports.append({
            'frame_id': fid,
            'view_name': str(fr['view_name']),
            'frame_file': str(fr['file_path']),
            'frame_file_sha256': fr['file_sha256'],
            'frame_format': fr.get('frame_format', 'legacy_historical_replay'),
            'historical_evidence_tier': fr.get('historical_evidence_tier', 'legacy_unverified_sync'),
            'sync_roundtrip_verified': bool(fr.get('sync_roundtrip_verified', False)),
            'sync_verified': fr.get('sync_verified'),
            'eligible_as_trusted_planning_start': bool(fr.get('eligible_as_trusted_planning_start', False)),
            'sync_roundtrip_blocked': bool(sync_block_reasons),
            'sync_roundtrip_errors': list(dict.fromkeys(sync_block_reasons)),
            'sample_timestamp_sim_s': fr.get('sample_timestamp_sim_s'),
            'pred_file': str(pred.get('file_path')),
            'pred_file_sha256': pred.get('file_sha256'),
            'base_pose_w': list(fr['base_pose_w']),
            'base_pose_key_in_npz': fr['base_pose_key_in_npz'],
            'has_measured_gripper_field_in_npz': bool(fr['has_measured_gripper_field_in_npz']),
            'gripper_capture_state_used': gstate_frame.to_dict(),
            'robot_filter_ms': rf_ms,
            'binding_ms': bind_ms,
            'robot_filter_summary': rf_res['summary'],
            'target_3d_points_before_robot_filter': pts_before,
            'target_3d_points_after_robot_filter': pts_after,
            'target_3d_points_delta': pts_after - pts_before,
            'bound_record': val_res['bound_record'],
        })

    # 多视身份核验
    mv_identity = verify_multiview_target_identity(frame_validations)
    mv_conflict = mv_identity['action'] == 'stop_cross_instance_fusion'
    if mv_conflict:
        for fr_rep in per_frame_reports:
            fr_rep['bound_record']['allow_target_exclusion_from_env'] = False
            fr_rep['bound_record']['eligible_for_candidate_generation'] = False
            fr_rep['bound_record']['excluded_mask_pixels'] = 0
            fr_rep['bound_record']['accepted_target_3d_points'] = 0

    perception_passed_any = bool(
        (not mv_conflict)
        and any(bool(v['eligible_for_candidate_generation']) for v in frame_validations)
    )
    env_integration_allowed_any = any(bool(v['allow_env_depth_integration']) for v in frame_validations)
    total_target_pts_before = sum(r['target_3d_points_before_robot_filter'] for r in per_frame_reports)
    accepted_pt_chunks = [
        v['target_points_w']
        for v in frame_validations
        if perception_passed_any and bool(v['eligible_for_candidate_generation']) and len(v['target_points_w']) > 0
    ]
    fused_target_points_w = (
        np.vstack(accepted_pt_chunks).astype(np.float64)
        if accepted_pt_chunks else np.empty((0, 3), dtype=np.float64)
    )
    total_target_pts_after = int(len(fused_target_points_w))
    target_points_sha256 = compute_target_points_sha256(fused_target_points_w)
    target_points_changed_by_robot_filter = bool(total_target_pts_after != total_target_pts_before)
    perc_total_ms = round((time.perf_counter() - t_perc0) * 1000.0, 2)

    # 3) 加载地图并记录完整缓存版本/过滤状态
    t_map0 = time.perf_counter()
    loaded_maps: dict[str, UniformESDFGrid] = {}
    maps_meta: dict[str, dict[str, Any]] = {}
    if esdf_maps:
        for mkey, mval in esdf_maps.items():
            if isinstance(mval, UniformESDFGrid):
                g = mval
                mpath_str = None
            else:
                mp = Path(mval).resolve()
                mpath_str = str(mp)
                if not mp.is_file():
                    maps_meta[str(mkey)] = {
                        'loaded': False,
                        'missing_file': mpath_str,
                        'reason': 'missing_esdf_map_file',
                    }
                    continue
                g = load_esdf_grid_npz(mp)
            loaded_maps[str(mkey)] = g
            maps_meta[str(mkey)] = {
                'loaded': True,
                'file_path': mpath_str,
                'name': g.name,
                'backend_name': g.backend_name,
                'backend_version': g.backend_version,
                'frame_id': g.frame_id,
                'voxel_size_m': g.voxel_size_m,
                'shape_xyz': list(g.shape_xyz),
                'map_version_hash': g.map_version_hash(),
                'robot_body_mask_applied': bool(g.metadata.get('robot_body_mask_applied', False)),
                'robot_excluded_pixels_total': int(g.metadata.get('robot_excluded_pixels_total', 0)),
                'observed_voxels': int(g.observed_mask.sum()),
                'data_source': g.data_source,
            }
    map_load_ms = round((time.perf_counter() - t_map0) * 1000.0, 2)

    # 4) 识别门控拦截检查 + 17A/17B 轨迹独立安全核验与严格溯源匹配（三栏分列）
    stopped_stage: str | None = None
    stopped_reason: str | None = None
    trajectory_reports: list[dict[str, Any]] = []
    latest_frame = raw_frame_artifacts[-1]['frame'] if raw_frame_artifacts else None

    t_ver0 = time.perf_counter()
    if not perception_passed_any:
        stopped_stage = 'perception_gate_blocked'
        reasons = [r['bound_record']['gate']['gate_reason'] for r in per_frame_reports]
        if mv_conflict:
            reasons.append('multiview_target_identity_conflict')
        stopped_reason = '; '.join(dict.fromkeys(reasons))

    for tspec in trajectories_to_verify:
        tid = str(tspec['trajectory_id'])
        mkey = str(tspec['map_key'])
        tr = tspec['trajectory']
        g_use = loaded_maps.get(mkey)
        map_meta_i = maps_meta.get(mkey, {})
        map_filtered_flag = bool(map_meta_i.get('robot_body_mask_applied', False))

        # 17B-3 核心修复：直接从当前最新观测帧读取预期起点与站位，绝不默认让轨迹和自己存的起点比较！
        default_q_start = latest_frame['q_view_actual'] if latest_frame is not None else None
        default_bp = latest_frame['base_pose_w'] if latest_frame is not None else tr['base_pose_w']
        q_start_expected = tspec.get('q_start_expected_rad', default_q_start)
        bp_use = tspec.get('base_pose_override_w', default_bp)
        jnames_use = tspec.get(
            'joint_names',
            latest_frame.get('joint_names', ARM_CONTROL_CFG.joint_names) if latest_frame is not None else ARM_CONTROL_CFG.joint_names,
        )

        # 构建当前实际输入版本的溯源签名并对比轨迹溯源
        if latest_frame is not None:
            latest_gstate = raw_frame_artifacts[-1].get('gripper_state', gripper_state)
            cur_prov = build_planning_input_provenance(
                frame_reports=per_frame_reports,
                latest_frame=latest_frame,
                gripper_state=latest_gstate,
                target_points_w=fused_target_points_w,
                predicted_target_proxy=predicted_target_proxy,
                map_meta=map_meta_i,
                candidate_id=tspec.get('expected_candidate_id'),
                candidate_source_method=tspec.get('expected_candidate_source_method'),
                eef_pregrasp_pos_w=tspec.get('expected_eef_pregrasp_pos_w'),
                eef_R_w=tspec.get('expected_eef_R_w'),
                pregrasp_opening_m=tspec.get('expected_pregrasp_opening_m'),
                generation_role='fresh_replan',
            )
            tr_prov = tspec.get('trajectory_provenance', tr.get('provenance'))
            prov_match = evaluate_trajectory_provenance_match(
                current_provenance=cur_prov,
                trajectory_provenance=tr_prov,
                trajectory_data=tr,
                current_frame=latest_frame,
                start_tol_rad=v_cfg.start_tol_rad,
                mark_historical_comparison_only=bool(tspec.get('mark_fixed_path_comparison_only', False)),
            )
            # 若调用方显式覆写了站位或传入不匹配的预期地图哈希，也必须记入不匹配原因
            if 'base_pose_override_w' in tspec:
                prov_match['data_matched'] = False
                prov_match['eligible_as_fresh_replan'] = False
                prov_match['trajectory_requires_regeneration'] = True
                prov_match['match_status'] = 'STALE_OR_MISMATCHED_INPUTS'
                if 'base_pose_override_injected' not in prov_match['mismatch_reasons']:
                    prov_match['mismatch_reasons'].append('base_pose_override_injected')
            if not perception_passed_any:
                prov_match['data_matched'] = False
                prov_match['eligible_as_fresh_replan'] = False
                prov_match['trajectory_requires_regeneration'] = True
                prov_match['match_status'] = 'PERCEPTION_GATE_BLOCKED'
                if 'perception_gate_blocked' not in prov_match['mismatch_reasons']:
                    prov_match['mismatch_reasons'].append('perception_gate_blocked')
        else:
            cur_prov = None
            prov_match = {
                'data_matched': False,
                'match_status': 'MISSING_CURRENT_FRAME',
                'generation_role': 'unknown',
                'is_historical_comparison_only': True,
                'eligible_as_fresh_replan': False,
                'trajectory_requires_regeneration': True,
                'mismatch_reasons': ['no_current_observation_frame'],
            }

        ver = verify_pregrasp_trajectory(
            q_traj_rad=tr['q_traj_rad'],
            base_pose_w=bp_use,
            pregrasp_opening_m=tr['pregrasp_opening_m'],
            esdf_grid=g_use,
            static_fixture_shapes=static_fixture_shapes,
            predicted_target_proxy=predicted_target_proxy,
            q_start_expected_rad=q_start_expected,
            joint_names=jnames_use,
            bound_perception_record=per_frame_reports[-1]['bound_record'] if per_frame_reports else None,
            expected_map_version_hash=tspec.get('expected_map_version_hash'),
            config=v_cfg,
        )

        planner_ok = bool(tspec.get('planner_success', tr.get('planner_success', True)))
        needs_regen = bool(prov_match['trajectory_requires_regeneration'])
        if prov_match['data_matched']:
            regen_note = 'fresh_replan_inputs_and_map_version_matched'
        elif prov_match['is_historical_comparison_only']:
            regen_note = 'historical_fixed_path_comparison_only_cannot_masquerade_as_fresh_replan'
        else:
            regen_note = f"input_or_map_version_mismatch:{';'.join(prov_match['mismatch_reasons'])}"

        trajectory_reports.append({
            'trajectory_id': tid,
            'map_key': mkey,
            'trajectory_file': tr.get('file_path'),
            'trajectory_file_sha256': tr.get('file_sha256'),
            'map_robot_body_mask_applied': map_filtered_flag,
            'map_version_hash': map_meta_i.get('map_version_hash'),
            # 17B-3 明确分列三项独立状态：规划器成功 / 独立核验 / 数据是否匹配
            'planner_success': planner_ok,
            'independent_verification_status': ver['overall_status'],
            'allow_offline_pregrasp_pass': bool(ver['allow_offline_pregrasp_pass']),
            'data_matched': bool(prov_match['data_matched']),
            'eligible_as_fresh_replan': bool(prov_match['eligible_as_fresh_replan']),
            'is_historical_comparison_only': bool(prov_match['is_historical_comparison_only']),
            'trajectory_requires_regeneration': needs_regen,
            'regeneration_note': regen_note,
            'provenance_match': prov_match,
            'current_input_provenance': cur_prov,
            'verification': ver,
        })
    verify_ms = round((time.perf_counter() - t_ver0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)

    n_traj = len(trajectory_reports)
    n_pass = sum(1 for r in trajectory_reports if r['verification']['allow_offline_pregrasp_pass'])
    n_conflict = sum(1 for r in trajectory_reports if r['verification']['overall_status'] == 'CONFIRMED_CONFLICT')
    n_insuff = sum(1 for r in trajectory_reports if r['verification']['overall_status'] == 'INSUFFICIENT_EVIDENCE')
    n_invalid = sum(1 for r in trajectory_reports if r['verification']['overall_status'] == STATUS_INPUT_INVALID)
    n_matched = sum(1 for r in trajectory_reports if r['data_matched'])

    return {
        'schema': 'exp17b_offline_replay_scene_result_v2',
        'scene_id': str(scene_id),
        'target_class': str(target_class),
        'expected_match_mode': str(expected_match_mode),
        'eligible_for_physical_submission': False,
        'perception_passed_any': perception_passed_any,
        'env_depth_integration_allowed_any': env_integration_allowed_any,
        'multiview_identity_check': mv_identity,
        'stopped_stage': stopped_stage,
        'stopped_reason': stopped_reason,
        'target_3d_points_before_robot_filter': int(total_target_pts_before),
        'target_3d_points_after_robot_filter': int(total_target_pts_after),
        'target_3d_points_sha256': target_points_sha256,
        'target_points_changed_by_robot_filter': target_points_changed_by_robot_filter,
        'per_frame': per_frame_reports,
        'maps_meta': maps_meta,
        'trajectory_summary': {
            'n_trajectories_checked': n_traj,
            'n_data_matched_fresh': n_matched,
            'n_limited_offline_pass': n_pass,
            'n_confirmed_conflict': n_conflict,
            'n_insufficient_evidence': n_insuff,
            'n_input_invalid': n_invalid,
        },
        'trajectories': trajectory_reports,
        'timings_ms': {
            'perception_and_robot_filter_ms': perc_total_ms,
            'map_load_ms': map_load_ms,
            'trajectory_verify_ms': verify_ms,
            'total_ms': total_ms,
        },
        '_runtime_artifacts': raw_frame_artifacts,
    }


def score_robot_filter_against_readonly_ref_masks_posthoc(
    *,
    frame_npz_path: str | Path,
    robot_filter_result: Mapping[str, Any],
    depth_min_m: float = 0.05,
    depth_max_m: float = 2.50,
) -> dict[str, Any]:
    """隔离事后评分：仅在 16A 结果冻结后对比回放内参考 target/obstacle 掩膜，核查目标与邻物误删。"""
    p = Path(frame_npz_path).resolve()
    with np.load(p, allow_pickle=False) as z:
        d = np.asarray(z['depth_m'], dtype=np.float32)
        vd = np.asarray(z['valid_depth'], dtype=bool) & np.isfinite(d) & (d >= depth_min_m) & (d <= depth_max_m)
        ref_t = np.asarray(z['target_mask'], dtype=bool) if 'target_mask' in z.files else None
        ref_o = np.asarray(z['obstacle_mask'], dtype=bool) if 'obstacle_mask' in z.files else None

    rc = np.asarray(robot_filter_result['robot_confirmed_mask'], dtype=bool)
    ra = np.asarray(robot_filter_result['robot_ambiguous_mask'], dtype=bool)
    rp = np.asarray(robot_filter_result['robot_projected_mask'], dtype=bool)

    return {
        'posthoc_only_not_used_in_decision': True,
        'ref_target_valid_pixels': int((ref_t & vd).sum()) if ref_t is not None else None,
        'ref_target_deleted_by_confirmed_robot': int((ref_t & vd & rc).sum()) if ref_t is not None else None,
        'ref_target_overlap_with_ambiguous_robot': int((ref_t & vd & ra).sum()) if ref_t is not None else None,
        'ref_target_overlap_with_raw_obb_proj': int((ref_t & vd & rp).sum()) if ref_t is not None else None,
        'ref_neighbor_valid_pixels': int((ref_o & vd).sum()) if ref_o is not None else None,
        'ref_neighbor_deleted_by_confirmed_robot': int((ref_o & vd & rc).sum()) if ref_o is not None else None,
        'ref_neighbor_overlap_with_ambiguous_robot': int((ref_o & vd & ra).sum()) if ref_o is not None else None,
        'ref_neighbor_overlap_with_raw_obb_proj': int((ref_o & vd & rp).sum()) if ref_o is not None else None,
    }


def score_trajectory_against_ref_neighbor_cloud_posthoc(
    *,
    frame_npz_path: str | Path,
    q_traj_rad: np.ndarray,
    base_pose_w: Sequence[float],
    pregrasp_opening_m: float,
    depth_min_m: float = 0.05,
    depth_max_m: float = 2.20,
    collision_sphere_buffer_m: float = 0.002,
) -> dict[str, Any]:
    """隔离事后评分：仅在 16B 结果冻结后计算轨迹球体相对参考邻物可见点云的最小有符号距离。"""
    p = Path(frame_npz_path).resolve()
    with np.load(p, allow_pickle=False) as z:
        d = np.asarray(z['depth_m'], dtype=np.float32)
        vd = np.asarray(z['valid_depth'], dtype=bool) & np.isfinite(d) & (d >= depth_min_m) & (d <= depth_max_m)
        ref_o = np.asarray(z['obstacle_mask'], dtype=bool)
        K = np.asarray(z['K'], dtype=np.float64)
        T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)

    pts_opt = backproject(d, K, ref_o & vd)
    pts_w = transform_points(pts_opt, T_wo) if len(pts_opt) else np.empty((0, 3), dtype=np.float64)
    if len(pts_w) == 0:
        return {
            'posthoc_only_not_used_in_decision': True,
            'n_ref_neighbor_points': 0,
            'min_signed_dist_to_ref_neighbor_mm': None,
            'n_penetrating_waypoints': 0,
        }

    tree = cKDTree(pts_w)
    model = get_cached_sphere_model(collision_sphere_buffer_m)
    q_arr = np.asarray(q_traj_rad, dtype=np.float64).reshape(-1, 6)
    min_d_m = float('inf')
    worst_wp = None
    worst_link = None
    worst_pos = None
    n_pen_wp = 0
    for wi, q in enumerate(q_arr):
        sph, _ = model.compute_world_spheres(q, base_pose_w, pregrasp_opening_m)
        dists, _ = tree.query(sph[:, :3], distance_upper_bound=0.25)
        signed = dists - sph[:, 3]
        idx_min = int(np.argmin(signed))
        val = float(signed[idx_min])
        if val < 0.0:
            n_pen_wp += 1
        if val < min_d_m:
            min_d_m = val
            worst_wp = wi
            worst_link = model.sphere_link_names[idx_min]
            worst_pos = [round(float(v), 5) for v in sph[idx_min, :3]]

    return {
        'posthoc_only_not_used_in_decision': True,
        'n_ref_neighbor_points': int(len(pts_w)),
        'min_signed_dist_to_ref_neighbor_mm': round(min_d_m * 1000.0, 3) if np.isfinite(min_d_m) else None,
        'penetrating_ref_neighbor': bool(min_d_m < 0.0),
        'n_penetrating_waypoints': int(n_pen_wp),
        'worst_waypoint_idx': worst_wp,
        'worst_link': worst_link,
        'worst_world_pos_m': worst_pos,
    }


__all__ = [
    'build_planning_input_provenance',
    'compute_pregrasp_target_sha256',
    'compute_target_points_sha256',
    'compute_target_proxy_sha256',
    'evaluate_trajectory_provenance_match',
    'load_prediction_npz_readonly',
    'load_replay_frame_readonly',
    'load_saved_trajectory_readonly',
    'run_single_scene_offline_replay',
    'score_robot_filter_against_readonly_ref_masks_posthoc',
    'score_trajectory_against_ref_neighbor_cloud_posthoc',
]
