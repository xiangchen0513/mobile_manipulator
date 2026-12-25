#!/usr/bin/env python3
"""exp21E1：修复 Codex 21D 独立复核发现的三项可改变结论的问题（纯 CPU，零公共源码改动）。

核心模块：
1. 分离 `source_capture_run_id` 与 `processing_run_id`，通过真实 exp18 同步帧回读与多帧校验加载 O->F1，
   并通过逐级重算内容摘要打通 S1–S7 全链绑定（拦截缺字段、跨幕、换图、错候选、同名文件替换、F0 冒充 F1、
   改内容后仅重算外层摘要），在首个可发现阶段即停止且下游调用计数严格为 0；
2. 严苛逐拍 120 Hz 连续保持与四维解耦事后评测 `evaluate_episode_posthoc_21e`（独立输出
   `workflow_completed` / `mechanical_hold_ok` / `target_identity_linked` / `category_grasp_success`），
   彻底封堵首尾 2 条、重复拍、缺拍、时间跳变、居中 NaN、换物、未关联目标与 S10 失败误报；
3. 方式 B 持续闭合（g=0 -> 2.0 mm，闭空中止 g<=0.05 -> 6.3 mm）与名义开度差异审计：
   在冻结 0035/0037 进指末态补算名义开度至 2.0 mm 失抓范围的 20D 离散公共球体积 + 几何检查，
   并实现微抬前实际受阻开度偏差拦截/重核策略（严禁推定持物各段已覆盖全部开度）。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP20_LAUNCH = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_LAUNCH = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP20_LAUNCH), str(EXP21_LAUNCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp20a_inputs_and_errata as mod_20a
import exp20c_verify_and_exec_compare as mod_20c
import exp21d1_runtime_adapter_executor as mod_21d1
import exp21d2_unified_compile_and_verify as mod_21d2
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MIN_GAP_M,
    gripper_command_to_gap,
)
from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
    compute_target_points_sha256,
    compute_target_proxy_sha256,
    load_prediction_npz_readonly,
    load_replay_frame_readonly,
)
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid, load_esdf_grid_npz
from mobile_manipulator.perception.sync_capture import (
    verify_multiframe_capture_sequence,
    verify_synchronized_frame_npz_roundtrip,
)
from mobile_manipulator.planning.pregrasp_safety_verifier import (
    PregraspSafetyVerifierConfig,
    audit_esdf_local_credibility,
    get_cached_sphere_model,
)


EXP18_R4_FRAMES_DIR = (
    ROOT / "generated/experiments/exp18_sync_observation/20261224_154500_exp18_r4_complete/18b/frames"
)
DEFAULT_O_FRAME_REL = "O_15g_left_oblique_top0.npz"
DEFAULT_F1_FRAME_REL = "F1_SV_front_mid.npz"


def sha256_canonical_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v))


def _resolve_strictly_inside(base_dir: Path, rel_path: str) -> tuple[Path | None, str | None]:
    """严格要求相对路径、不得越出声明源目录且真实存在文件。"""
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None, "empty_or_non_string_rel_path"
    p_rel = Path(rel_path)
    if p_rel.is_absolute():
        return None, f"absolute_path_forbidden({rel_path!r})"
    if ".." in p_rel.parts:
        return None, f"parent_traversal_forbidden({rel_path!r})"
    base_res = base_dir.resolve()
    cand = (base_res / p_rel).resolve()
    if not cand.is_relative_to(base_res):
        return None, f"path_escapes_declared_source_dir({rel_path!r})"
    if not cand.is_file():
        return None, f"declared_file_missing({rel_path!r})"
    return cand, None


# ---------------------------------------------------------------------------
# 1. E1-a: 真实 O->F1 同步帧加载与多帧严格核验（分离 source_capture_run_id / processing_run_id）
# ---------------------------------------------------------------------------

def load_and_verify_real_o_f1_frames_21e(
    *,
    source_frames_dir: Path,
    o_rel_path: str = DEFAULT_O_FRAME_REL,
    f1_rel_path: str = DEFAULT_F1_FRAME_REL,
    expected_scene_id: str = "C06",
    expected_target_class: str = "mug",
    processing_run_id: str,
    expected_source_capture_run_id: str | None = None,
    max_base_drift_xy_mm: float = 20.0,
    max_base_drift_yaw_deg: float = 3.0,
) -> dict[str, Any]:
    """直接从真实原始帧目录回读并验证 O->F1 同步序列，绝不信任外层声明、绝不接受 F0 冒充 F1。"""
    errors: list[str] = []
    if not str(processing_run_id or "").strip():
        return {"ok": False, "errors": ["missing_processing_run_id"]}
    if not source_frames_dir.is_dir():
        return {"ok": False, "errors": [f"source_frames_dir_missing({source_frames_dir})"]}

    o_abs, o_err = _resolve_strictly_inside(source_frames_dir, o_rel_path)
    f1_abs, f1_err = _resolve_strictly_inside(source_frames_dir, f1_rel_path)
    if o_err:
        errors.append(f"O:{o_err}")
    if f1_err:
        errors.append(f"F1:{f1_err}")
    if errors or o_abs is None or f1_abs is None:
        return {"ok": False, "errors": errors}

    if o_abs == f1_abs:
        return {"ok": False, "errors": ["O_and_F1_point_to_same_file"]}

    # 防止在源目录外/同名替换 F0：独立做单帧落盘回读 + 全数组指纹重算 + 多帧时序校验
    rt_o = verify_synchronized_frame_npz_roundtrip(o_abs, require_synchronized=True)
    rt_f1 = verify_synchronized_frame_npz_roundtrip(
        f1_abs,
        require_synchronized=True,
        prev_frame_meta=rt_o.get("verified_sync_meta"),
        allow_reset_transition=False,
    )
    for tag, rt in (("O", rt_o), ("F1", rt_f1)):
        if not rt.get("roundtrip_verified"):
            errors.append(f"{tag}:roundtrip_failed({rt.get('roundtrip_errors')})")
        if not rt.get("sync_verified"):
            errors.append(f"{tag}:sync_not_verified({rt.get('recomputed_errors')})")
        if not rt.get("eligible_as_trusted_planning_start"):
            errors.append(f"{tag}:not_eligible_as_trusted_planning_start")
        meta = rt.get("verified_sync_meta") or {}
        if str(meta.get("capture_tag")) != tag:
            # 精确拦截 F0 改名冒充 F1 或 O/F1 互换！
            errors.append(f"{tag}:capture_tag_mismatch(expected={tag!r},got={meta.get('capture_tag')!r})")
        gstate = rt.get("derived_gripper_capture_state") or {}
        if gstate.get("source") != "measured" or not _is_finite_num(gstate.get("opening_m")):
            errors.append(f"{tag}:gripper_not_measured({gstate})")
        if not meta.get("robot_state_valid") or not meta.get("robot_state_ready"):
            errors.append(f"{tag}:robot_state_not_valid_or_ready")
        if str(meta.get("contact_safety_state")) != "NORMAL":
            errors.append(f"{tag}:contact_safety_not_normal({meta.get('contact_safety_state')!r})")
        if not (meta.get("comfort_limit_check") or {}).get("within_comfort_limits", False):
            errors.append(f"{tag}:joint_q_outside_comfort_limits")
        if not _is_finite_num(meta.get("n_valid_depth_pixels")) or int(meta.get("n_valid_depth_pixels", 0)) < 100:
            errors.append(f"{tag}:insufficient_valid_depth_pixels")

    # 校验 O / F1 磁盘文件内容与 sync_record / arrays 指纹互不重复，并调用公共多帧校验器
    o_sha = sha256_file_bytes(o_abs)
    f1_sha = sha256_file_bytes(f1_abs)
    if o_sha == f1_sha:
        errors.append("O_and_F1_identical_file_sha256")

    meta_o = rt_o.get("verified_sync_meta") or {}
    meta_f1 = rt_f1.get("verified_sync_meta") or {}
    cap_run_o = meta_o.get("capture_run_id")
    cap_run_f1 = meta_f1.get("capture_run_id")
    if not cap_run_o or not cap_run_f1:
        errors.append(f"missing_source_capture_run_id(O={cap_run_o!r},F1={cap_run_f1!r})")
    elif str(cap_run_o) != str(cap_run_f1):
        errors.append(f"cross_capture_episode_O_vs_F1(O={cap_run_o!r},F1={cap_run_f1!r})")
    if expected_source_capture_run_id is not None and str(cap_run_o) != str(expected_source_capture_run_id):
        errors.append(f"source_capture_run_id_mismatch(expected={expected_source_capture_run_id!r},got={cap_run_o!r})")

    seq_check = verify_multiframe_capture_sequence(
        {
            "O": {
                "tag": "O",
                "pose_name": meta_o.get("capture_pose_name"),
                "npz_file": o_rel_path,
                "npz_file_sha256": o_sha,
                "sync_meta": meta_o,
            },
            "F1": {
                "tag": "F1",
                "pose_name": meta_f1.get("capture_pose_name"),
                "npz_file": f1_rel_path,
                "npz_file_sha256": f1_sha,
                "sync_meta": meta_f1,
            },
        },
        expected_tags=("O", "F1"),
        out_dir=source_frames_dir,
        expected_capture_run_id=str(cap_run_o) if cap_run_o else None,
        allow_reset_transition=False,
    )
    if not seq_check.get("sequence_verified"):
        errors.extend([f"seq:{e}" for e in seq_check.get("errors") or []])

    # 检查 O->F1 底盘实际漂移（确认同一固定作业站位）
    bp_o = meta_o.get("actual_base_pose_w")
    bp_f1 = meta_f1.get("actual_base_pose_w")
    drift_xy_mm = float("nan")
    drift_yaw_deg = float("nan")
    if isinstance(bp_o, (list, tuple)) and len(bp_o) == 3 and isinstance(bp_f1, (list, tuple)) and len(bp_f1) == 3:
        if all(_is_finite_num(v) for v in (*bp_o, *bp_f1)):
            drift_xy_mm = math.hypot(float(bp_f1[0]) - float(bp_o[0]), float(bp_f1[1]) - float(bp_o[1])) * 1000.0
            dyaw = math.atan2(math.sin(float(bp_f1[2]) - float(bp_o[2])), math.cos(float(bp_f1[2]) - float(bp_o[2])))
            drift_yaw_deg = abs(math.degrees(dyaw))
            if drift_xy_mm > max_base_drift_xy_mm + 1e-6:
                errors.append(f"O_to_F1_base_drift_xy_exceeded({drift_xy_mm:.3f}mm>{max_base_drift_xy_mm}mm)")
            if drift_yaw_deg > max_base_drift_yaw_deg + 1e-6:
                errors.append(f"O_to_F1_base_drift_yaw_exceeded({drift_yaw_deg:.3f}deg>{max_base_drift_yaw_deg}deg)")
        else:
            errors.append("nonfinite_base_pose_in_O_or_F1")
    else:
        errors.append("missing_actual_base_pose_w_in_O_or_F1")

    # 校验场景/姿态语义一致性（禁止把非 C06 或 F0 帧当作 O->F1）
    pose_o = str(meta_o.get("capture_pose_name") or "")
    pose_f1 = str(meta_f1.get("capture_pose_name") or "")
    if not pose_o or not pose_f1:
        errors.append(f"missing_capture_pose_name(O={pose_o!r},F1={pose_f1!r})")
    if pose_o == pose_f1:
        errors.append(f"O_and_F1_same_pose_name({pose_o!r})")

    if errors:
        return {
            "ok": False,
            "processing_run_id": str(processing_run_id),
            "source_capture_run_id": str(cap_run_o) if cap_run_o else None,
            "errors": errors,
        }

    # 用只读回放接口载入真实 RGB-D 数组并核验内容与磁盘哈希一致
    fid_o = f"exp21e_{expected_scene_id}__O__{pose_o}"
    fid_f1 = f"exp21e_{expected_scene_id}__F1__{pose_f1}"
    fr_o = load_replay_frame_readonly(o_abs, view_name=pose_o, frame_id=fid_o, require_synchronized_frame=True)
    fr_f1 = load_replay_frame_readonly(f1_abs, view_name=pose_f1, frame_id=fid_f1, require_synchronized_frame=True)
    if fr_o["file_sha256"] != o_sha or fr_f1["file_sha256"] != f1_sha:
        return {"ok": False, "errors": ["frame_file_sha256_changed_during_load"]}

    s1_digest_payload = {
        "source_capture_run_id": str(cap_run_o),
        "processing_run_id": str(processing_run_id),
        "scene_id": str(expected_scene_id),
        "target_class": str(expected_target_class),
        "view_order": ["O", "F1"],
        "O_file_sha256": o_sha,
        "O_sync_arrays_sha256": str(meta_o["sync_arrays_binding_sha256"]),
        "O_sync_record_sha256": str(meta_o["sync_record_sha256"]),
        "O_frame_key": list(meta_o["frame_key"]),
        "F1_file_sha256": f1_sha,
        "F1_sync_arrays_sha256": str(meta_f1["sync_arrays_binding_sha256"]),
        "F1_sync_record_sha256": str(meta_f1["sync_record_sha256"]),
        "F1_frame_key": list(meta_f1["frame_key"]),
    }
    s1_binding_sha256 = sha256_canonical_json(s1_digest_payload)

    return {
        "ok": True,
        "replay_mode": "historical_real_capture_replay",
        "source_frames_dir": str(source_frames_dir.resolve()),
        "source_capture_run_id": str(cap_run_o),
        "processing_run_id": str(processing_run_id),
        "scene_id": str(expected_scene_id),
        "target_class": str(expected_target_class),
        "view_order": ["O", "F1"],
        "o_to_f1_base_drift_xy_mm": round(drift_xy_mm, 3),
        "o_to_f1_base_drift_yaw_deg": round(drift_yaw_deg, 4),
        "s1_binding_payload": s1_digest_payload,
        "s1_binding_sha256": s1_binding_sha256,
        "frames": {
            "O": {
                "tag": "O",
                "pose_name": pose_o,
                "frame_id": fid_o,
                "rel_path": o_rel_path,
                "abs_path": str(o_abs),
                "file_sha256": o_sha,
                "sync_arrays_sha256": str(meta_o["sync_arrays_binding_sha256"]),
                "sync_record_sha256": str(meta_o["sync_record_sha256"]),
                "frame_key": list(meta_o["frame_key"]),
                "reset_generation": int(meta_o["reset_generation"]),
                "camera_epoch": int(meta_o["camera_epoch"]),
                "camera_frame_id": int(meta_o["camera_frame_id"]),
                "sample_step": int(meta_o["sample_step"]),
                "read_step": int(meta_o["read_step"]),
                "sample_timestamp_sim_s": float(meta_o["sample_timestamp_sim_s"]),
                "base_pose_w": [float(v) for v in fr_o["base_pose_w"]],
                "q_arm_rad": [float(v) for v in fr_o["q_view_actual"].tolist()],
                "opening_m": float(fr_o["derived_gripper_capture_state"].opening_m),
                "loaded_frame": fr_o,
            },
            "F1": {
                "tag": "F1",
                "pose_name": pose_f1,
                "frame_id": fid_f1,
                "rel_path": f1_rel_path,
                "abs_path": str(f1_abs),
                "file_sha256": f1_sha,
                "sync_arrays_sha256": str(meta_f1["sync_arrays_binding_sha256"]),
                "sync_record_sha256": str(meta_f1["sync_record_sha256"]),
                "frame_key": list(meta_f1["frame_key"]),
                "reset_generation": int(meta_f1["reset_generation"]),
                "camera_epoch": int(meta_f1["camera_epoch"]),
                "camera_frame_id": int(meta_f1["camera_frame_id"]),
                "sample_step": int(meta_f1["sample_step"]),
                "read_step": int(meta_f1["read_step"]),
                "sample_timestamp_sim_s": float(meta_f1["sample_timestamp_sim_s"]),
                "base_pose_w": [float(v) for v in fr_f1["base_pose_w"]],
                "q_arm_rad": [float(v) for v in fr_f1["q_view_actual"].tolist()],
                "opening_m": float(fr_f1["derived_gripper_capture_state"].opening_m),
                "loaded_frame": fr_f1,
            },
        },
        "errors": [],
    }


def verify_s2_provenance_and_recompute(
    *,
    s1: Mapping[str, Any],
    s2: Mapping[str, Any],
    run_dir: Path,
) -> tuple[bool, list[str], dict[str, Any]]:
    """重算 S2 产物内容摘要：核对双 ID、类别、原始帧绑定、预测掩膜 NPZ、目标点云与代理。"""
    errs: list[str] = []
    if not s2.get("ok"):
        return False, [f"s2_not_ok({s2.get('reason')})"], {}
    if s2.get("used_sim_gt_mask") or s2.get("used_oracle"):
        errs.append("s2_forbidden_gt_or_oracle_mask")
    for k, exp in (
        ("source_capture_run_id", s1["source_capture_run_id"]),
        ("processing_run_id", s1["processing_run_id"]),
        ("target_class", s1["target_class"]),
        ("s1_binding_sha256", s1["s1_binding_sha256"]),
    ):
        if str(s2.get(k) or "") != str(exp):
            errs.append(f"s2_{k}_mismatch(expected={exp!r},got={s2.get(k)!r})")

    # 重算 O / F1 预测掩膜文件 SHA-256 与其内部 source_file_sha256（防止改文件只重算外层或换图！）
    per_frame_preds = s2.get("per_frame_pred_files")
    recomputed_pred_shas: dict[str, str] = {}
    if not isinstance(per_frame_preds, Mapping):
        errs.append("s2_missing_per_frame_pred_files")
    else:
        for tag in ("O", "F1"):
            rec = per_frame_preds.get(tag)
            if not isinstance(rec, Mapping):
                errs.append(f"s2_missing_pred_entry({tag})")
                continue
            pred_abs, perr = _resolve_strictly_inside(run_dir, str(rec.get("pred_npz_rel") or ""))
            if perr or pred_abs is None:
                errs.append(f"s2_pred_file_{tag}:{perr}")
                continue
            disk_sha = sha256_file_bytes(pred_abs)
            if str(rec.get("pred_npz_sha256") or "") != disk_sha:
                errs.append(f"s2_pred_sha_mismatch({tag})")
            pred_obj = load_prediction_npz_readonly(pred_abs)
            pmeta = pred_obj.get("pred_meta") or {}
            if str(pmeta.get("source_file_sha256") or "") != str(s1["frames"][tag]["file_sha256"]):
                errs.append(f"s2_pred_source_frame_sha_mismatch({tag})")
            if str(pmeta.get("target_class") or "") != str(s1["target_class"]):
                errs.append(f"s2_pred_target_class_mismatch({tag})")
            # 重算掩膜布尔数组指纹，防止仅改外层 JSON 摘要！
            mask_sha = hashlib.sha256(np.ascontiguousarray(pred_obj["pred_target_mask"], dtype=np.uint8).tobytes()).hexdigest()
            if rec.get("target_mask_sha256") and str(rec["target_mask_sha256"]) != mask_sha:
                errs.append(f"s2_target_mask_array_sha_mismatch({tag})")
            recomputed_pred_shas[tag] = f"{disk_sha}:{mask_sha}"

    # 重算目标点云与代理哈希（直接从数组与代理字典重算，不信任外层申报！）
    t_pts = s2.get("target_points_w")
    t_proxy = s2.get("target_proxy_dict")
    if t_pts is None or not isinstance(t_pts, np.ndarray) or t_pts.ndim != 2 or t_pts.shape[1] != 3 or len(t_pts) == 0:
        errs.append("s2_missing_or_empty_target_points_w")
        recomp_pts_sha = ""
    else:
        recomp_pts_sha = compute_target_points_sha256(t_pts)
        if str(s2.get("target_points_sha256") or "") != recomp_pts_sha:
            errs.append("s2_target_points_sha256_mismatch_recomputed")
    if not isinstance(t_proxy, Mapping):
        errs.append("s2_missing_target_proxy_dict")
        recomp_proxy_sha = ""
    else:
        recomp_proxy_sha = compute_target_proxy_sha256(dict(t_proxy))
        if str(s2.get("target_proxy_sha256") or "") != recomp_proxy_sha:
            errs.append("s2_target_proxy_sha256_mismatch_recomputed")

    # 校验本体过滤摘要存在
    rf_shas = s2.get("robot_filter_mask_sha256s")
    if not isinstance(rf_shas, Mapping) or set(rf_shas.keys()) != {"O", "F1"}:
        errs.append("s2_missing_robot_filter_mask_sha256s")

    chain_payload = {
        "s1_binding_sha256": s1["s1_binding_sha256"],
        "pred_shas": recomputed_pred_shas,
        "robot_filter_mask_sha256s": dict(rf_shas) if isinstance(rf_shas, Mapping) else {},
        "target_points_sha256": recomp_pts_sha,
        "target_proxy_sha256": recomp_proxy_sha,
    }
    s2_chain_sha = sha256_canonical_json(chain_payload)
    if s2.get("s2_binding_sha256") and str(s2["s2_binding_sha256"]) != s2_chain_sha:
        errs.append("s2_outer_binding_sha256_mismatch_recomputed_inner")
    return len(errs) == 0, errs, {
        "s2_binding_sha256": s2_chain_sha,
        "target_points_sha256": recomp_pts_sha,
        "target_proxy_sha256": recomp_proxy_sha,
    }


def verify_s3_provenance_and_recompute(
    *,
    s1: Mapping[str, Any],
    s2_verified: Mapping[str, Any],
    s3: Mapping[str, Any],
    run_dir: Path,
) -> tuple[bool, list[str], dict[str, Any]]:
    """重算 S3 B2 地图内容摘要：核对双 ID、视图顺序 O->F1、磁盘 NPZ 回读 map_version_hash 与源帧绑定。"""
    errs: list[str] = []
    if not s3.get("ok"):
        return False, [f"s3_not_ok({s3.get('reason')})"], {}
    for k, exp in (
        ("source_capture_run_id", s1["source_capture_run_id"]),
        ("processing_run_id", s1["processing_run_id"]),
        ("s1_binding_sha256", s1["s1_binding_sha256"]),
        ("s2_binding_sha256", s2_verified["s2_binding_sha256"]),
    ):
        if str(s3.get(k) or "") != str(exp):
            errs.append(f"s3_{k}_mismatch(expected={exp!r},got={s3.get(k)!r})")
    if list(s3.get("view_order") or []) != ["O", "F1"]:
        errs.append(f"s3_invalid_view_order({s3.get('view_order')!r})")

    map_abs, merr = _resolve_strictly_inside(run_dir, str(s3.get("map_npz_rel") or ""))
    recomp_map_hash = ""
    recomp_map_file_sha = ""
    grid_obj: UniformESDFGrid | None = None
    if merr or map_abs is None:
        errs.append(f"s3_map_file:{merr}")
    else:
        recomp_map_file_sha = sha256_file_bytes(map_abs)
        if str(s3.get("map_npz_sha256") or "") != recomp_map_file_sha:
            errs.append("s3_map_file_sha256_mismatch")
        grid_obj = load_esdf_grid_npz(map_abs)
        recomp_map_hash = str(grid_obj.map_version_hash())
        if str(s3.get("map_version_hash") or "") != recomp_map_hash:
            errs.append(f"s3_map_version_hash_mismatch(declared={s3.get('map_version_hash')!r},recomp={recomp_map_hash!r})")
        md = grid_obj.metadata or {}
        if list(md.get("view_sequence") or []) != ["O", "F1"]:
            errs.append(f"s3_grid_metadata_view_sequence_mismatch({md.get('view_sequence')!r})")
        if list(md.get("source_frame_sha256s") or []) != [s1["frames"]["O"]["file_sha256"], s1["frames"]["F1"]["file_sha256"]]:
            errs.append("s3_grid_metadata_source_frame_sha256s_mismatch")
        if not bool(md.get("robot_body_mask_applied")):
            errs.append("s3_grid_missing_robot_body_mask_applied")

    chain_payload = {
        "s2_binding_sha256": s2_verified["s2_binding_sha256"],
        "view_order": ["O", "F1"],
        "map_npz_sha256": recomp_map_file_sha,
        "map_version_hash": recomp_map_hash,
    }
    s3_chain_sha = sha256_canonical_json(chain_payload)
    if s3.get("s3_binding_sha256") and str(s3["s3_binding_sha256"]) != s3_chain_sha:
        errs.append("s3_outer_binding_sha256_mismatch_recomputed_inner")
    return len(errs) == 0, errs, {
        "s3_binding_sha256": s3_chain_sha,
        "map_version_hash": recomp_map_hash,
        "map_npz_sha256": recomp_map_file_sha,
        "esdf_grid": grid_obj,
    }


def verify_s4_provenance_and_recompute(
    *,
    s1: Mapping[str, Any],
    s2_verified: Mapping[str, Any],
    s4: Mapping[str, Any],
    run_dir: Path,
) -> tuple[bool, list[str], dict[str, Any]]:
    """重算 S4 候选摘要：核对双 ID、目标点云摘要、候选文件磁盘哈希及每个候选的 ID/翻转指纹。"""
    errs: list[str] = []
    if not s4.get("ok"):
        return False, [f"s4_not_ok({s4.get('reason')})"], {}
    for k, exp in (
        ("source_capture_run_id", s1["source_capture_run_id"]),
        ("processing_run_id", s1["processing_run_id"]),
        ("target_class", s1["target_class"]),
        ("s2_binding_sha256", s2_verified["s2_binding_sha256"]),
        ("input_target_points_sha256", s2_verified["target_points_sha256"]),
    ):
        if str(s4.get(k) or "") != str(exp):
            errs.append(f"s4_{k}_mismatch(expected={exp!r},got={s4.get(k)!r})")

    c_abs, cerr = _resolve_strictly_inside(run_dir, str(s4.get("candidates_json_rel") or ""))
    recomp_cfile_sha = ""
    cands_list: list[dict[str, Any]] = []
    if cerr or c_abs is None:
        errs.append(f"s4_candidates_file:{cerr}")
    else:
        recomp_cfile_sha = sha256_file_bytes(c_abs)
        if str(s4.get("candidates_json_sha256") or "") != recomp_cfile_sha:
            errs.append("s4_candidates_file_sha256_mismatch")
        cdoc = json.loads(c_abs.read_text(encoding="utf-8"))
        imeta = cdoc.get("inference_meta") or {}
        if str(imeta.get("input_target_points_sha256") or "") != str(s2_verified["target_points_sha256"]):
            errs.append("s4_disk_candidates_target_points_sha256_mismatch")
        cands_list = list(cdoc.get("frozen_candidates") or [])
        if len(cands_list) == 0:
            errs.append("s4_zero_candidates_generated")
        if len(cands_list) > 4:
            errs.append(f"s4_exceeds_max_4_candidates_budget({len(cands_list)})")

    cand_fps = [
        {
            "candidate_id": str(c.get("candidate_id")),
            "selected_flip_180": bool(c.get("selected_flip_180")),
            "grasp_width_m": round(float(c.get("grasp_width_m", 0.0)), 6),
            "pregrasp_opening_m": round(float(c.get("pregrasp_opening_m", 0.0)), 6),
        }
        for c in cands_list
    ]
    s4_chain_sha = sha256_canonical_json({
        "s2_binding_sha256": s2_verified["s2_binding_sha256"],
        "candidates_json_sha256": recomp_cfile_sha,
        "candidate_fingerprints": cand_fps,
    })
    if s4.get("s4_binding_sha256") and str(s4["s4_binding_sha256"]) != s4_chain_sha:
        errs.append("s4_outer_binding_sha256_mismatch_recomputed_inner")
    return len(errs) == 0, errs, {
        "s4_binding_sha256": s4_chain_sha,
        "candidates_json_sha256": recomp_cfile_sha,
        "candidates": cands_list,
    }


def verify_s5_candidate_plan_provenance(
    *,
    s1: Mapping[str, Any],
    s2_verified: Mapping[str, Any],
    s3_verified: Mapping[str, Any],
    s4_verified: Mapping[str, Any],
    s5_cand: Mapping[str, Any],
    run_dir: Path,
) -> tuple[bool, list[str], dict[str, Any]]:
    """逐候选重算 S5 规划产物内容摘要：拦截加载冻结旧计划、错幕、错图、错候选、错翻转、错起点与篡改 NPZ。"""
    errs: list[str] = []
    if s5_cand.get("loaded_from_frozen_archive"):
        return False, ["s5_forbidden_loaded_from_frozen_archive"], {}
    for k, exp in (
        ("source_capture_run_id", s1["source_capture_run_id"]),
        ("processing_run_id", s1["processing_run_id"]),
        ("s3_binding_sha256", s3_verified["s3_binding_sha256"]),
        ("s4_binding_sha256", s4_verified["s4_binding_sha256"]),
        ("map_version_hash", s3_verified["map_version_hash"]),
        ("target_proxy_sha256", s2_verified["target_proxy_sha256"]),
    ):
        if str(s5_cand.get(k) or "") != str(exp):
            errs.append(f"s5_{k}_mismatch(expected={exp!r},got={s5_cand.get(k)!r})")

    cid = str(s5_cand.get("candidate_id") or "")
    c_match = next((c for c in s4_verified["candidates"] if str(c["candidate_id"]) == cid), None)
    if c_match is None:
        errs.append(f"s5_candidate_not_in_s4_list({cid!r})")
    else:
        if bool(s5_cand.get("selected_flip_180")) != bool(c_match.get("selected_flip_180")):
            errs.append(f"s5_selected_flip_180_mismatch({cid})")

    plan_npz_rel = str(s5_cand.get("plan_npz_rel") or "")
    p_abs, perr = _resolve_strictly_inside(run_dir, plan_npz_rel)
    recomp_npz_sha = ""
    if perr or p_abs is None:
        errs.append(f"s5_plan_npz:{perr}")
    else:
        recomp_npz_sha = sha256_file_bytes(p_abs)
        if str(s5_cand.get("plan_npz_sha256") or "") != recomp_npz_sha:
            errs.append("s5_plan_npz_file_sha256_mismatch")
        with np.load(p_abs, allow_pickle=False) as z:
            # 核对磁盘 NPZ 内嵌起点关节、底盘位姿及记录内候选/地图摘要与 S1/S3 一致！
            q_disk = np.asarray(z["q_start_rad"], dtype=np.float64).reshape(6)
            bp_disk = np.asarray(z["base_pose_w"], dtype=np.float64).reshape(3)
            q_f1 = np.asarray(s1["frames"]["F1"]["q_arm_rad"], dtype=np.float64).reshape(6)
            bp_f1 = np.asarray(s1["frames"]["F1"]["base_pose_w"], dtype=np.float64).reshape(3)
            if float(np.max(np.abs(q_disk - q_f1))) > 1e-5:
                errs.append("s5_npz_q_start_mismatch_F1")
            if float(np.max(np.abs(bp_disk - bp_f1))) > 1e-5:
                errs.append("s5_npz_base_pose_mismatch_F1")
            if "plan_record_json" in z.files:
                rec_inner = json.loads(str(z["plan_record_json"].item()))
                if str(rec_inner.get("candidate_id") or "") != cid:
                    errs.append("s5_npz_inner_candidate_id_mismatch")
                if str(rec_inner.get("map_version_hash") or "") != str(s3_verified["map_version_hash"]):
                    errs.append("s5_npz_inner_map_version_hash_mismatch")
                if str(rec_inner.get("source_capture_run_id") or "") != str(s1["source_capture_run_id"]):
                    errs.append("s5_npz_inner_source_capture_run_id_mismatch")
                if str(rec_inner.get("processing_run_id") or "") != str(s1["processing_run_id"]):
                    errs.append("s5_npz_inner_processing_run_id_mismatch")
            else:
                errs.append("s5_npz_missing_plan_record_json")

    s5_chain_sha = sha256_canonical_json({
        "s3_binding_sha256": s3_verified["s3_binding_sha256"],
        "s4_binding_sha256": s4_verified["s4_binding_sha256"],
        "candidate_id": cid,
        "selected_flip_180": bool(s5_cand.get("selected_flip_180")),
        "plan_npz_sha256": recomp_npz_sha,
    })
    if s5_cand.get("s5_binding_sha256") and str(s5_cand["s5_binding_sha256"]) != s5_chain_sha:
        errs.append("s5_outer_binding_sha256_mismatch_recomputed_inner")
    return len(errs) == 0, errs, {
        "s5_binding_sha256": s5_chain_sha,
        "plan_npz_abs": str(p_abs) if p_abs is not None else None,
        "plan_npz_sha256": recomp_npz_sha,
    }


# ---------------------------------------------------------------------------
# 2. E1-b: 严苛逐拍 120 Hz 连续保持 & 四维解耦事后评测 + 在线步长/开度核查
# ---------------------------------------------------------------------------

def evaluate_episode_posthoc_21e(
    *,
    exec_result: Mapping[str, Any],
    posthoc_target_trajectory: Sequence[Mapping[str, Any]],
    expected_processing_run_id: str | None = None,
    expected_source_capture_run_id: str | None = None,
    expected_dt_s: float = 1.0 / 120.0,
    dt_tol_s: float = 2e-4,
    min_hold_ticks: int = 240,
    min_hold_duration_s: float = 2.0,
    shelf_front_edge_x_m: float = 0.90,
    min_lift_dz_m: float = 0.10,
    category_evidence_verified: bool = False,
) -> dict[str, Any]:
    """严苛逐行核验事后评测：彻底封堵首尾 2 条、重复拍、缺拍、时间跳变、居中 NaN、换物、未关联目标与 S10 失败误报。

    显式分离 4 个独立判定：
      1. workflow_completed
      2. mechanical_hold_ok
      3. target_identity_linked
      4. category_grasp_success（仅当上述三者及类别证据全为 True 时为 True，缺证绝不报总体成功！）
    """
    workflow_completed = bool(exec_result.get("completed_all_stages"))
    locked_ent = exec_result.get("locked_contact_entity")
    ent_switched = bool(exec_result.get("contact_entity_switched", False))
    link_status = str(
        exec_result.get("predicted_target_contact_link_status")
        or "INSUFFICIENT_EVIDENCE_UNLINKED_TO_PREDICTED_TARGET"
    )
    target_identity_linked = bool(
        locked_ent is not None
        and (not ent_switched)
        and link_status not in ("", "INSUFFICIENT_EVIDENCE_UNLINKED_TO_PREDICTED_TARGET", "UNLINKED")
        and (not link_status.startswith("INSUFFICIENT_EVIDENCE"))
    )

    mech_errors: list[str] = []
    if not workflow_completed:
        mech_errors.append(
            f"workflow_not_completed(aborted_at={exec_result.get('aborted_at_stage')},reason={exec_result.get('abort_reason')})"
        )
    if locked_ent is None:
        mech_errors.append("missing_locked_contact_entity")
    if ent_switched:
        mech_errors.append("contact_entity_switched_during_execution")

    rows = list(posthoc_target_trajectory or [])
    if not rows:
        mech_errors.append("missing_posthoc_target_pose_records")

    # 逐行有限性、同幕 ID、接触实体一致性校验
    ext_rows: list[Mapping[str, Any]] = []
    hold_rows: list[Mapping[str, Any]] = []
    for idx, r in enumerate(rows):
        if not isinstance(r, Mapping):
            mech_errors.append(f"row_{idx}_not_mapping")
            continue
        for fk in ("sim_time_s", "target_max_x_m", "target_lift_dz_m"):
            if not _is_finite_num(r.get(fk)):
                mech_errors.append(f"row_{idx}_nonfinite_or_missing_{fk}({r.get(fk)!r})")
        if "sim_step" in r:
            st_i = r.get("sim_step")
            if not isinstance(st_i, (int, np.integer)) or isinstance(st_i, bool) or int(st_i) < 0:
                mech_errors.append(f"row_{idx}_invalid_sim_step({st_i!r})")
        if expected_processing_run_id is not None and r.get("processing_run_id") is not None:
            if str(r.get("processing_run_id")) != str(expected_processing_run_id):
                mech_errors.append(f"row_{idx}_processing_run_id_mismatch")
        if expected_source_capture_run_id is not None and r.get("source_capture_run_id") is not None:
            if str(r.get("source_capture_run_id")) != str(expected_source_capture_run_id):
                mech_errors.append(f"row_{idx}_source_capture_run_id_mismatch")
        if r.get("contact_entity") is not None and locked_ent is not None:
            if str(r.get("contact_entity")) != str(locked_ent):
                mech_errors.append(f"row_{idx}_contact_entity_mismatch({r.get('contact_entity')!r}!={locked_ent!r})")

        st_name = str(r.get("stage") or "")
        if st_name == "5_shelf_extract":
            ext_rows.append(r)
        elif st_name == "7_hold_2s":
            hold_rows.append(r)

    if not ext_rows:
        mech_errors.append("missing_5_shelf_extract_rows")
    if len(hold_rows) < int(min_hold_ticks):
        mech_errors.append(f"insufficient_hold_tick_count({len(hold_rows)}<{min_hold_ticks})")

    # 核对阶段起止步号与 exec_result["stage_records"] 一致（若提供）
    srecs = {str(sr.get("stage_id")): sr for sr in (exec_result.get("stage_records") or []) if isinstance(sr, Mapping)}
    if "7_hold_2s" in srecs and hold_rows and all("sim_step" in r for r in hold_rows):
        sr_h = srecs["7_hold_2s"]
        if sr_h.get("n_steps") is not None and len(hold_rows) != int(sr_h["n_steps"]):
            mech_errors.append(f"hold_rows_count_vs_stage_record_mismatch({len(hold_rows)}!={sr_h['n_steps']})")
        if sr_h.get("start_step") is not None and int(hold_rows[0]["sim_step"]) != int(sr_h["start_step"]) + 1:
            mech_errors.append(f"hold_start_step_mismatch({hold_rows[0]['sim_step']}!={int(sr_h['start_step'])+1})")
        if sr_h.get("end_step") is not None and int(hold_rows[-1]["sim_step"]) != int(sr_h["end_step"]):
            mech_errors.append(f"hold_end_step_mismatch({hold_rows[-1]['sim_step']}!={sr_h['end_step']})")

    # 逐拍核对 7_hold_2s 的 dt 连续性、步号连续性、无重复、无缺拍、无时间跳变
    prev_t: float | None = None
    prev_step: int | None = None
    max_dt_err = 0.0
    hold_worst_max_x = -float("inf")
    hold_min_dz = float("inf")
    hold_valid_finite_ticks = 0

    for idx_h, r in enumerate(hold_rows):
        ts_ok = _is_finite_num(r.get("sim_time_s"))
        mx_ok = _is_finite_num(r.get("target_max_x_m"))
        dz_ok = _is_finite_num(r.get("target_lift_dz_m"))
        if not (ts_ok and mx_ok and dz_ok):
            continue
        ts = float(r["sim_time_s"])
        mx = float(r["target_max_x_m"])
        dz = float(r["target_lift_dz_m"])
        if prev_t is not None:
            dt_cur = ts - prev_t
            if dt_cur <= 0.0:
                mech_errors.append(f"hold_duplicate_or_nonincreasing_time_at_{idx_h}(dt={dt_cur:.6f}s)")
            elif abs(dt_cur - expected_dt_s) > dt_tol_s:
                mech_errors.append(f"hold_time_gap_or_jump_at_{idx_h}(dt={dt_cur:.6f}s,expected={expected_dt_s:.6f}s)")
            max_dt_err = max(max_dt_err, abs(dt_cur - expected_dt_s))
        prev_t = ts

        if "sim_step" in r and isinstance(r["sim_step"], (int, np.integer)) and not isinstance(r["sim_step"], bool):
            st_cur = int(r["sim_step"])
            if prev_step is not None and st_cur != prev_step + 1:
                mech_errors.append(f"hold_non_consecutive_sim_step_at_{idx_h}({prev_step}->{st_cur})")
            prev_step = st_cur

        hold_worst_max_x = max(hold_worst_max_x, mx)
        hold_min_dz = min(hold_min_dz, dz)
        hold_valid_finite_ticks += 1
        if mx >= shelf_front_edge_x_m:
            mech_errors.append(f"hold_tick_{idx_h}_inside_shelf(max_x={mx:.4f}m>={shelf_front_edge_x_m}m)")
        if dz < min_lift_dz_m - 1e-6:
            mech_errors.append(f"hold_tick_{idx_h}_lift_below_100mm(dz={dz*1000.0:.2f}mm)")

    # 抽出末态校验
    ext_end_ok = False
    ext_end_clr_mm: float | None = None
    if ext_rows and _is_finite_num(ext_rows[-1].get("target_max_x_m")):
        ex_x = float(ext_rows[-1]["target_max_x_m"])
        ext_end_clr_mm = round((shelf_front_edge_x_m - ex_x) * 1000.0, 2)
        ext_end_ok = bool(ex_x < shelf_front_edge_x_m)
        if not ext_end_ok:
            mech_errors.append(f"extract_end_inside_shelf(max_x={ex_x:.4f}m)")

    # 严格按实际连续有效拍数计算持续时长（绝不靠首尾差冒充连续 2 s！）
    continuous_hold_duration_s = round(hold_valid_finite_ticks * expected_dt_s, 4) if not any(
        ("hold_duplicate" in e or "hold_time_gap" in e or "hold_non_consecutive" in e or "nonfinite" in e) for e in mech_errors
    ) else 0.0
    if continuous_hold_duration_s < min_hold_duration_s - 1e-3:
        mech_errors.append(f"continuous_hold_duration_insufficient({continuous_hold_duration_s:.4f}s<{min_hold_duration_s}s)")

    mechanical_hold_ok = bool(len(mech_errors) == 0)
    identity_errors: list[str] = []
    if not target_identity_linked:
        identity_errors.append(f"target_identity_unlinked({link_status})")
    category_errors: list[str] = []
    if not category_evidence_verified:
        category_errors.append("category_grasp_evidence_not_verified_by_online_or_audit")

    category_grasp_success = bool(
        workflow_completed and mechanical_hold_ok and target_identity_linked and category_evidence_verified
    )

    return {
        "schema": "exp21e_strict_posthoc_eval_v1",
        "posthoc_evaluated": True,
        "workflow_completed": workflow_completed,
        "mechanical_hold_ok": mechanical_hold_ok,
        "target_identity_linked": target_identity_linked,
        "category_grasp_success": category_grasp_success,
        # 兼容旧字段名：仅当四项全部成立才为 True，绝不缺证报总体成功！
        "posthoc_overall_pass": category_grasp_success,
        "contact_identity_role_boundary": "sim_protection_and_posthoc_eval_only_never_category_recognition",
        "predicted_target_contact_link_status": link_status,
        "hold_row_count": len(hold_rows),
        "hold_valid_finite_ticks": hold_valid_finite_ticks,
        "continuous_hold_duration_s": continuous_hold_duration_s,
        "max_dt_error_s": round(max_dt_err, 6),
        "extract_end_outside_shelf": ext_end_ok,
        "extract_end_clearance_mm": ext_end_clr_mm,
        "hold_worst_clearance_mm": round((shelf_front_edge_x_m - hold_worst_max_x) * 1000.0, 2) if math.isfinite(hold_worst_max_x) else None,
        "hold_min_lift_dz_mm": round(hold_min_dz * 1000.0, 2) if math.isfinite(hold_min_dz) else None,
        "mechanical_errors": mech_errors[:12],
        "identity_errors": identity_errors,
        "category_errors": category_errors,
        "reason": "ok" if category_grasp_success else "; ".join((mech_errors + identity_errors + category_errors)[:6]),
    }


def check_actual_closing_opening_vs_nominal_before_micro_lift(
    *,
    actual_blocked_gap_m: float,
    nominal_verified_gap_m: float,
    opening_mismatch_tol_m: float = 0.003,
    live_reverify_held_at_actual_gap_fn: Callable[[float], tuple[bool, list[str]]] | None = None,
) -> dict[str, Any]:
    """方式 B 闭合受阻后、微抬前开度一致性门控：实测受阻开度偏离名义核验开度超容差时，必须中止或现场重核持物三段。"""
    if not (_is_finite_num(actual_blocked_gap_m) and _is_finite_num(nominal_verified_gap_m)):
        return {
            "allow_micro_lift": False,
            "action": "abort_nonfinite_opening",
            "delta_mm": None,
            "reasons": ["nonfinite_actual_or_nominal_opening"],
        }
    delta_m = float(actual_blocked_gap_m) - float(nominal_verified_gap_m)
    if abs(delta_m) <= float(opening_mismatch_tol_m) + 1e-9:
        return {
            "allow_micro_lift": True,
            "action": "within_nominal_verified_band",
            "delta_mm": round(delta_m * 1000.0, 3),
            "reasons": [],
        }
    if live_reverify_held_at_actual_gap_fn is None:
        return {
            "allow_micro_lift": False,
            "action": "abort_before_micro_lift_unverified_actual_opening",
            "delta_mm": round(delta_m * 1000.0, 3),
            "reasons": [
                f"actual_blocked_gap_deviates_from_nominal({actual_blocked_gap_m*1000:.2f}mm_vs_{nominal_verified_gap_m*1000:.2f}mm,tol={opening_mismatch_tol_m*1000:.1f}mm)_no_live_reverify"
            ],
        }
    ok, reasons = live_reverify_held_at_actual_gap_fn(float(actual_blocked_gap_m))
    return {
        "allow_micro_lift": bool(ok is True),
        "action": "reverified_held_segments_at_actual_opening" if ok is True else "abort_live_reverify_at_actual_opening_failed",
        "delta_mm": round(delta_m * 1000.0, 3),
        "reasons": [] if ok is True else (list(reasons or []) or ["live_reverify_returned_false"]),
    }


# ---------------------------------------------------------------------------
# 3. E1-c: 旧 0035/0037 进指末态名义开度 -> 2 mm 失抓范围全量公共球体积 + 几何补算
# ---------------------------------------------------------------------------

def audit_opening_gap_and_2mm_sweep_21e(*, ctx_20a: Mapping[str, Any]) -> dict[str, Any]:
    """在旧 0035/0037 进指末姿态复用 20D 离散规则（步长 <= 2 mm），补算名义开度至 2.0 mm 的公共球体积与几何结果。"""
    rep_20b = json.loads((mod_21d2.FROZEN_EXP20_DIR / "20b/20b_full_plan_report.json").read_text(encoding="utf-8"))
    sph = get_cached_sphere_model(PregraspSafetyVerifierConfig().collision_sphere_buffer_m)
    min_gap_mm = float(PARALLEL_FINGER_MIN_GAP_M) * 1000.0  # 2.0 mm (g_cmd=0.0)
    abort_g005_mm = float(gripper_command_to_gap(0.05)) * 1000.0  # 6.3 mm

    per_cand: dict[str, Any] = {}
    for gkey, cid in (("single_view_F1", "edgegrasp_std_0035"), ("dual_view_O_F1", "edgegrasp_std_0037")):
        prec = next(r for r in rep_20b["groups"][gkey]["candidates"] if r["candidate_id"] == cid)
        gctx = ctx_20a["groups_ctx"][gkey]
        plan_npz = mod_21d2.FROZEN_EXP20_DIR / prec["plan_npz_rel"]
        with np.load(plan_npz, allow_pickle=False) as z:
            q_app_end = np.asarray(z["seg__approach_linear"], dtype=np.float64)[-1]
            open_close_mm = np.asarray(z["opening_curve_close_mm"], dtype=np.float64)
        nom_start_mm = float(open_close_mm[0])
        nom_end_mm = float(open_close_mm[-1])

        # 严格复用 20D 离散规则：np.linspace(nom_end_mm, 2.0, n_miss)，步长 <= 2.0 mm
        n_miss = max(2, int(math.ceil((nom_end_mm - min_gap_mm) / 2.0)) + 1)
        sweep_curve_mm = np.linspace(nom_end_mm, min_gap_mm, n_miss, dtype=np.float64)
        step_mm = float(abs(sweep_curve_mm[1] - sweep_curve_mm[0]))

        # 同时执行 20C/20D 静障/自碰几何核验 与 真实公共 evaluate_spheres_against_esdf_volume（含步间扫掠）
        cred = audit_esdf_local_credibility(gctx["esdf_grid"])
        full_audit = mod_21d2.evaluate_opening_stage_full_volume_and_geom(
            stage_name=f"e1_methodB_closing_gap_sweep_to_2mm::{cid}",
            q_fixed_rad=q_app_end,
            base_pose_w=ctx_20a["f1_base_pose"],
            opening_curve_mm=sweep_curve_mm,
            validator=gctx["validator"],
            esdf_grid=gctx["esdf_grid"],
            cred_audit=cred,
            sph_model=sph,
            static_clearance_m=0.003,
            target_proxy_dict=None,
            check_target_proxy_as_obstacle=False,
            check_closing_sweep_envelope=False,
            expected_start_mm=nom_end_mm,
            expected_end_mm=min_gap_mm,
            expected_direction="closing",
        )
        # 另记录名义段（pre -> nominal）与延伸段（nominal -> 2 mm）的 fingers 球体积明细
        f_vol = full_audit["b2_volume_by_part"]["fingers"]
        per_cand[f"{gkey}::{cid}"] = {
            "candidate_id": cid,
            "group_key": gkey,
            "nominal_close_start_mm": round(nom_start_mm, 3),
            "nominal_close_end_mm": round(nom_end_mm, 3),
            "method_b_cmd_zero_unloaded_gap_mm": round(min_gap_mm, 3),
            "method_b_empty_abort_g005_gap_mm": round(abort_g005_mm, 3),
            "unverified_gap_span_below_nominal_mm": round(nom_end_mm - min_gap_mm, 3),
            "sweep_n_samples": int(len(sweep_curve_mm)),
            "sweep_step_interval_mm": round(step_mm, 4),
            "fixed_pose_only_limitation": (
                "本扫描仅覆盖进指末固定姿态 q_app[-1] 上以 <=2 mm 步长离散采样的名义开度至 2.0 mm 失抓区间，"
                "严禁推定 4_micro_lift / 5_shelf_extract / 6_post_lift 持物运动段在任意中间受阻开度均已获几何或 B2 覆盖。"
            ),
            "independent_geom_ok": bool(full_audit["independent_geom_ok"]),
            "geom_failure_reasons": list(full_audit.get("geom_failure_reasons") or []),
            "b2_volume_by_part": full_audit["b2_volume_by_part"],
            "fingers_vol_summary": {
                "total_sphere_evals": int(f_vol["total_sphere_evals"]),
                "vol_direct_overlap": int(f_vol["vol_direct_overlap"]),
                "vol_swept_envelope_risk": int(f_vol["vol_swept_envelope_risk"]),
                "vol_map_inconsistent": int(f_vol["vol_map_inconsistent"]),
                "vol_unknown_in_bounds": int(f_vol["vol_unknown_in_bounds"]),
                "vol_out_of_bounds": int(f_vol["vol_out_of_bounds"]),
                "vol_known_free": int(f_vol["vol_known_free"]),
            },
        }

    # 验证微抬前实际开度偏离拦截规则（3 项确定性用例）
    mismatch_policy_checks = {
        "within_3mm_tol_allowed": check_actual_closing_opening_vs_nominal_before_micro_lift(
            actual_blocked_gap_m=0.0375, nominal_verified_gap_m=0.03934, opening_mismatch_tol_m=0.003
        ),
        "deviates_10mm_no_reverify_aborted": check_actual_closing_opening_vs_nominal_before_micro_lift(
            actual_blocked_gap_m=0.0290, nominal_verified_gap_m=0.03934, opening_mismatch_tol_m=0.003
        ),
        "deviates_10mm_with_live_reverify_pass": check_actual_closing_opening_vs_nominal_before_micro_lift(
            actual_blocked_gap_m=0.0290,
            nominal_verified_gap_m=0.03934,
            opening_mismatch_tol_m=0.003,
            live_reverify_held_at_actual_gap_fn=lambda g: (True, []),
        ),
        "deviates_10mm_with_live_reverify_reject": check_actual_closing_opening_vs_nominal_before_micro_lift(
            actual_blocked_gap_m=0.0290,
            nominal_verified_gap_m=0.03934,
            opening_mismatch_tol_m=0.003,
            live_reverify_held_at_actual_gap_fn=lambda g: (False, ["b2_conflict_at_actual_gap"]),
        ),
    }

    return {
        "schema": "exp21e1_opening_gap_and_2mm_volume_audit_v1",
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
        "method_b_gap_definition": {
            "command_zero_gap_mm": round(min_gap_mm, 3),
            "empty_abort_g005_gap_mm": round(abort_g005_mm, 3),
            "policy_on_blocked_opening_mismatch": (
                "方式 B 持续下发 g=0.0（指令空载目标 2.0 mm）并监测实测受阻开度；不得将指令值 0.0 当作实测开度。"
                "若闭合锁定时的实测开度偏离已核验名义开度超过 ±3.0 mm，必须在下发 4_micro_lift 前立即中止或以实测开度现场重核持物三段。"
            ),
        },
        "candidates": per_cand,
        "before_micro_lift_mismatch_policy_checks": mismatch_policy_checks,
        "all_policy_checks_passed": bool(
            mismatch_policy_checks["within_3mm_tol_allowed"]["allow_micro_lift"] is True
            and mismatch_policy_checks["deviates_10mm_no_reverify_aborted"]["allow_micro_lift"] is False
            and mismatch_policy_checks["deviates_10mm_with_live_reverify_pass"]["allow_micro_lift"] is True
            and mismatch_policy_checks["deviates_10mm_with_live_reverify_reject"]["allow_micro_lift"] is False
        ),
    }


def run_21e1_posthoc_counterexample_suite() -> dict[str, Any]:
    """复现并封堵 Codex probe.py 及任务书 E1 规定的全部 8 项保持证据反例 + 1 项完整正例。"""
    ext = {
        "stage": "5_shelf_extract",
        "sim_step": 2100,
        "sim_time_s": 2100 / 120.0,
        "target_max_x_m": 0.855,
        "target_lift_dz_m": 0.04,
        "processing_run_id": "run_proc_01",
        "source_capture_run_id": "cap_src_01",
        "contact_entity": "/World/Scene/Target",
    }
    h_full = [
        {
            "stage": "7_hold_2s",
            "sim_step": 2101 + i,
            "sim_time_s": (2101 + i) / 120.0,
            "target_max_x_m": 0.855,
            "target_lift_dz_m": 0.125,
            "processing_run_id": "run_proc_01",
            "source_capture_run_id": "cap_src_01",
            "contact_entity": "/World/Scene/Target",
        }
        for i in range(240)
    ]
    base_exec_linked = {
        "completed_all_stages": True,
        "locked_contact_entity": "/World/Scene/Target",
        "contact_entity_switched": False,
        "predicted_target_contact_link_status": "SYNTHETIC_TEST_OBSERVER_SPATIALLY_LINKED",
        "stage_records": [{"stage_id": "7_hold_2s", "start_step": 2100, "end_step": 2340, "n_steps": 240}],
    }
    base_exec_unlinked = {
        **base_exec_linked,
        "predicted_target_contact_link_status": "INSUFFICIENT_EVIDENCE_UNLINKED_TO_PREDICTED_TARGET",
    }

    cases_spec = [
        ("P01_valid_240_ticks_linked_positive", base_exec_linked, [ext] + h_full, True, True, True, True, True),
        ("P02_codex_only_endpoints_2_rows", base_exec_linked, [ext, h_full[0], h_full[-1]], True, True, False, True, False),
        ("P03_codex_duplicate_row", base_exec_linked, [ext] + h_full[:120] + [h_full[119]] + h_full[121:], True, True, False, True, False),
        ("P04_missing_middle_tick_gap", base_exec_linked, [ext] + h_full[:120] + h_full[121:], True, True, False, True, False),
        ("P05_time_jump_mid_hold", base_exec_linked, [ext] + h_full[:120] + [{**r, "sim_time_s": r["sim_time_s"] + 0.05} for r in h_full[120:]], True, True, False, True, False),
        ("P06_codex_nan_middle_lift", base_exec_linked, [ext] + h_full[:120] + [{**h_full[120], "target_lift_dz_m": float("nan")}] + h_full[121:], True, True, False, True, False),
        ("P07_entity_switched_in_hold_row", base_exec_linked, [ext] + h_full[:120] + [{**h_full[120], "contact_entity": "/World/Scene/Obs_can"}] + h_full[121:], True, True, False, True, False),
        ("P08_unlinked_target_identity_insufficient", base_exec_unlinked, [ext] + h_full, True, True, True, False, False),
        ("P09_s10_real_slip_60mm_fail", base_exec_linked, [ext] + h_full[:120] + [{**h_full[120], "target_lift_dz_m": 0.06}] + h_full[121:], True, True, False, True, False),
        ("P10_category_unverified_cannot_claim_cat_success", base_exec_linked, [ext] + h_full, False, True, True, True, False),
    ]

    results = []
    for cid, ex_r, traj, cat_ver, exp_wf, exp_mech, exp_link, exp_cat in cases_spec:
        ev = evaluate_episode_posthoc_21e(
            exec_result=ex_r,
            posthoc_target_trajectory=traj,
            expected_processing_run_id="run_proc_01",
            expected_source_capture_run_id="cap_src_01",
            category_evidence_verified=cat_ver,
        )
        ok = (
            ev["workflow_completed"] == exp_wf
            and ev["mechanical_hold_ok"] == exp_mech
            and ev["target_identity_linked"] == exp_link
            and ev["category_grasp_success"] == exp_cat
        )
        results.append({
            "case_id": cid,
            "passed": bool(ok),
            "workflow_completed": ev["workflow_completed"],
            "mechanical_hold_ok": ev["mechanical_hold_ok"],
            "target_identity_linked": ev["target_identity_linked"],
            "category_grasp_success": ev["category_grasp_success"],
            "continuous_hold_duration_s": ev["continuous_hold_duration_s"],
            "reason": ev["reason"],
        })

    return {
        "schema": "exp21e1_posthoc_counterexample_suite_v1",
        "n_cases": len(results),
        "n_cases_passed": sum(1 for r in results if r["passed"]),
        "all_cases_passed": bool(all(r["passed"] for r in results)),
        "cases": results,
    }


def verify_online_execution_dt_continuity_21e(
    step_records: Sequence[Mapping[str, Any]],
    *,
    expected_dt_s: float = 1.0 / 120.0,
    dt_tol_s: float = 2e-4,
) -> dict[str, Any]:
    """核验在线执行逐步日志的 sim_step 严格 +1 递进与实际 sim_time_s 逐拍 dt 连续性（拦截跳拍、重复拍与时间跳变）。"""
    errs: list[str] = []
    if not step_records:
        return {"ok": False, "n_steps": 0, "max_dt_err_s": None, "errors": ["empty_step_records"]}
    prev_t: float | None = None
    prev_step: int | None = None
    max_dt_err = 0.0
    for idx, r in enumerate(step_records):
        ts = r.get("sim_time_s")
        st = r.get("sim_step")
        if not _is_finite_num(ts):
            errs.append(f"step_{idx}_nonfinite_sim_time({ts!r})")
            continue
        if not isinstance(st, (int, np.integer)) or isinstance(st, bool) or int(st) < 0:
            errs.append(f"step_{idx}_invalid_sim_step({st!r})")
            continue
        ts_f = float(ts)
        st_i = int(st)
        if prev_t is not None:
            dt_cur = ts_f - prev_t
            if dt_cur <= 0.0 or abs(dt_cur - expected_dt_s) > dt_tol_s:
                errs.append(f"online_dt_violation_at_{idx}(dt={dt_cur:.6f}s,expected={expected_dt_s:.6f}s)")
            max_dt_err = max(max_dt_err, abs(dt_cur - expected_dt_s))
        if prev_step is not None and st_i != prev_step + 1:
            errs.append(f"online_step_non_consecutive_at_{idx}({prev_step}->{st_i})")
        prev_t = ts_f
        prev_step = st_i
    return {
        "ok": len(errs) == 0,
        "n_steps": len(step_records),
        "max_dt_err_s": round(max_dt_err, 6),
        "errors": errs[:10],
    }


def evaluate_s8_real_replay_gate_21e(
    *,
    plan_dict: Mapping[str, Any],
    attestation: Mapping[str, Any],
    runtime: Any,
    expected_map_version_hash: str,
    expected_target_proxy_sha256: str,
) -> dict[str, Any]:
    """21E 真实离线回放 S8 门控：复用 21D1 适配器与 21B1 核验凭证/起态校验，合法识别 real_offline_rgbd_replay_only 并强制零下发。"""
    import exp21b1_verified_executor as mod_21b1

    adapter = mod_21d1.SimulationRuntimeContractAdapter(runtime)
    st0, st0_err = adapter.read_robot_state_strict()
    _cs0, cs0_err = adapter.read_collision_snapshot_strict()
    gate_errors: list[str] = []
    if st0_err:
        gate_errors.append(str(st0_err))
    elif str((st0.get("contact_safety") or {}).get("state")) != "NORMAL":
        gate_errors.append(f"initial_contact_safety_not_normal({st0['contact_safety'].get('state')!r})")
    if cs0_err:
        gate_errors.append(str(cs0_err))

    if not gate_errors and st0 is not None:
        raw_gate = mod_21b1.verify_plan_and_runtime_preconditions_21b1(
            plan_dict=plan_dict,
            attestation=attestation,
            runtime_actual_q=st0["arm_q"],
            runtime_last_arm_command=st0["arm_target"],
            runtime_actual_opening_norm=float(st0["gripper_actual"]),
            runtime_base_pose_w=st0["_derived_base_pose_2d"],
            expected_map_version_hash=expected_map_version_hash,
            expected_target_proxy_sha256=expected_target_proxy_sha256,
        )
        src_mode = str(plan_dict.get("source_mode") or "")
        for e in raw_gate["errors"]:
            # 21B1 冻结基线仅列出旧 source_mode；21E 显式识别 real_offline_rgbd_replay_only，仍严禁在真实路径开启模拟许可
            if src_mode == "real_offline_rgbd_replay_only" and e == "unknown_plan_source_mode('real_offline_rgbd_replay_only')":
                continue
            gate_errors.append(e)
        if src_mode == "real_offline_rgbd_replay_only":
            if bool((plan_dict.get("verification_gate") or {}).get("allowed_to_dispatch_in_mock_harness")):
                gate_errors.append("forbidden_mock_dispatch_enabled_on_real_replay")
            if bool(attestation.get("allowed_to_dispatch_in_mock_harness")):
                gate_errors.append("forbidden_attestation_mock_dispatch_on_real_replay")

    return {
        "gate_passed": False,
        "dispatched": False,
        "dispatched_commands_count": int(adapter.total_dispatched_commands),
        "post_abort_commands_count": int(adapter.post_abort_dispatched_commands),
        "gate_errors": gate_errors,
        "stopped_at_stage": "S8_permission_gate",
        "eligible_for_physical_submission": False,
    }


