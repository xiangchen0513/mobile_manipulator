#!/usr/bin/env python3
"""exp21E2 隔离环境 GPU 分阶段工作器（严格串联复用 exp18 / exp20 既有接口，零旧产物/零 F0/零真值输入）。

四阶段独立进程（每阶段退出即释放显存，写入精确输入输出 SHA-256、耗时与 PyTorch 峰值显存）：
  1. `seg`       (env_vision_seg): YOLOE broad (mug) 离线推理真实 O 与 F1 原始 RGB-D；
  2. `map_b2`    (env_nvblox):     经 15H/16A 本体过滤回验后按固定 O->F1 顺序构建单张 B2 ESDF；
  3. `edgegrasp` (env_edgegrasp):  对全新 O+F1 目标点云运行 EdgeGraspNet ckpt-180 (seed=42) + 15G 前筛 (<=4)；
  4. `plan_full` (env_curobo):     从 F1 实测状态对 <=4 个新候选调用 CuRoboGraspPlanner.plan_grasp (seed=42, max_free_attempts=2)。

明确区分：cuRobo GPU 规划仅载入 37 件 C06 已知静态货架盒 + 聚类观测障碍盒 + 预抓阶段预测目标代理盒，
不包含 B2 三维 ESDF；B2 后验核验与 120 Hz 全量检查在 S6–S7 由纯 CPU 独立完成。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP15_DIR = ROOT / "launch/experiments/exp15_rgbd_mapping"
EXP18_DIR = ROOT / "launch/experiments/exp18_sync_observation"
EXP20_DIR = ROOT / "launch/experiments/exp20_full_grasp_chain"
EXP21_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(EXP15_DIR), str(EXP18_DIR), str(EXP20_DIR), str(EXP21_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _save_pred_npz(path: Path, *, target_mask: np.ndarray, obstacle_mask: np.ndarray, meta: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(dict(meta), indent=2, ensure_ascii=False)
    np.savez_compressed(
        path,
        target_mask=np.asarray(target_mask, dtype=bool),
        obstacle_mask=np.asarray(obstacle_mask, dtype=bool),
        meta_json=np.array(meta_json),
    )
    path.with_suffix(".meta.json").write_text(meta_json + "\n", encoding="utf-8")
    return path


def _build_opening_curve_mm(start_mm: float, end_mm: float, max_step_mm: float = 2.0) -> np.ndarray:
    span = abs(float(end_mm) - float(start_mm))
    n_int = max(1, int(math.ceil(span / float(max_step_mm))))
    return np.linspace(float(start_mm), float(end_mm), n_int + 1, dtype=np.float64)


# ---------------------------------------------------------------------------
# Stage S2-GPU: env_vision_seg -> YOLOE broad (mug) on real O & F1
# ---------------------------------------------------------------------------

def stage_seg(run_dir: Path) -> dict[str, Any]:
    import torch
    import ultralytics
    from mobile_manipulator.evaluation.offline_replay_safety_pipeline import load_replay_frame_readonly
    from mobile_manipulator.perception.segmenters.yoloe_segmenter import (
        DEFAULT_YOLOE_WEIGHTS_PATH,
        YOLOESegmenter,
    )

    t_all0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in env_vision_seg; silent CPU fallback is forbidden.")

    s1_doc = json.loads((run_dir / "s1/s1_verified_frames.json").read_text(encoding="utf-8"))
    src_dir = Path(s1_doc["source_frames_dir"]).resolve()
    target_class = str(s1_doc["target_class"])
    weights_dir = DEFAULT_YOLOE_WEIGHTS_PATH.parent
    clip_ts = weights_dir / "mobileclip2_b.ts"
    if not DEFAULT_YOLOE_WEIGHTS_PATH.is_file() or not clip_ts.is_file():
        raise FileNotFoundError(f"Offline YOLOE weights missing in {weights_dir} (download forbidden).")
    yoloe_sha = sha256_file(DEFAULT_YOLOE_WEIGHTS_PATH)
    clip_sha = sha256_file(clip_ts)

    seg_dir = run_dir / "s2/seg"
    seg_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = str(torch.cuda.get_device_name(0))
    peak_alloc_max = 0.0
    peak_resv_max = 0.0
    records: dict[str, Any] = {}

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(weights_dir))
        t_ld0 = time.perf_counter()
        yoloe = YOLOESegmenter(weights_path=DEFAULT_YOLOE_WEIGHTS_PATH, match_mode="broad", device="cuda:0")
        load_ms = round((time.perf_counter() - t_ld0) * 1000.0, 2)

        for tag in ("O", "F1"):
            finfo = s1_doc["frames"][tag]
            npz_p = (src_dir / finfo["rel_path"]).resolve()
            if not npz_p.is_relative_to(src_dir) or not npz_p.is_file():
                raise FileNotFoundError(f"Invalid source frame path for {tag}: {npz_p}")
            disk_sha = sha256_file(npz_p)
            if disk_sha != str(finfo["file_sha256"]):
                raise RuntimeError(f"Raw source frame SHA mismatch for {tag}!")
            fr = load_replay_frame_readonly(npz_p, view_name=finfo["pose_name"], frame_id=finfo["frame_id"], require_synchronized_frame=True)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sres = yoloe.predict(
                rgb=fr["rgb"],
                target_class=target_class,
                depth_m=fr["depth_m"],
                context={"match_mode": "broad", "valid_depth": fr["valid_depth"]},
            )
            torch.cuda.synchronize()
            inf_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            p_alloc = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            p_resv = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
            peak_alloc_max = max(peak_alloc_max, p_alloc)
            peak_resv_max = max(peak_resv_max, p_resv)

            tmask = np.asarray(sres.target_mask, dtype=bool)
            omask = np.asarray(sres.obstacle_mask, dtype=bool)
            tmask_sha = hashlib.sha256(np.ascontiguousarray(tmask, dtype=np.uint8).tobytes()).hexdigest()

            meta = dict(sres.segmentation_metadata or {})
            meta.update({
                "source_capture_run_id": s1_doc["source_capture_run_id"],
                "processing_run_id": s1_doc["processing_run_id"],
                "s1_binding_sha256": s1_doc["s1_binding_sha256"],
                "frame_id": finfo["frame_id"],
                "source_file": str(npz_p.relative_to(ROOT)) if npz_p.is_relative_to(ROOT) else str(npz_p),
                "source_file_sha256": disk_sha,
                "backend": "yoloe_text_seg",
                "model_file": DEFAULT_YOLOE_WEIGHTS_PATH.name,
                "weights_sha256": yoloe_sha,
                "target_class": target_class,
                "match_mode": "broad",
                "target_found": bool(sres.target_found),
                "target_confidence": round(float(sres.target_confidence), 5),
                "target_mask_sha256": tmask_sha,
                "fresh_inference_from_raw_rgbd": True,
                "reused_historical_cache": False,
                "ultralytics_version": str(getattr(ultralytics, "__version__", "unknown")),
                "torch_version": str(torch.__version__),
                "inference_ms": inf_ms,
                "peak_vram_allocated_mb": p_alloc,
                "peak_vram_reserved_mb": p_resv,
            })
            pred_p = _save_pred_npz(
                seg_dir / f"{tag}_{finfo['pose_name']}_yoloe_broad_fresh.npz",
                target_mask=tmask,
                obstacle_mask=omask,
                meta=meta,
            )
            records[tag] = {
                "tag": tag,
                "pose_name": finfo["pose_name"],
                "frame_id": finfo["frame_id"],
                "source_frame_rel": finfo["rel_path"],
                "source_file_sha256": disk_sha,
                "pred_npz_rel": str(pred_p.relative_to(run_dir)),
                "pred_npz_sha256": sha256_file(pred_p),
                "target_mask_sha256": tmask_sha,
                "target_class": target_class,
                "match_mode": "broad",
                "target_found": bool(sres.target_found),
                "match_status": str(meta.get("match_status", "")),
                "target_confidence": round(float(sres.target_confidence), 5),
                "target_pixels": int(tmask.sum()),
                "inference_ms": inf_ms,
                "peak_vram_allocated_mb": p_alloc,
                "peak_vram_reserved_mb": p_resv,
            }
            print(
                f"[21E-S2-Seg] {tag} | status={records[tag]['match_status']} | conf={records[tag]['target_confidence']:.4f} "
                f"| px={records[tag]['target_pixels']} | ms={inf_ms:.1f} | alloc={p_alloc}MB | resv={p_resv}MB",
                flush=True,
            )
    finally:
        os.chdir(prev_cwd)

    del yoloe
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "schema": "exp21e_s2_seg_worker_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "env": "env_vision_seg",
        "gpu_name": gpu_name,
        "source_capture_run_id": s1_doc["source_capture_run_id"],
        "processing_run_id": s1_doc["processing_run_id"],
        "s1_binding_sha256": s1_doc["s1_binding_sha256"],
        "target_class": target_class,
        "fresh_inference_from_raw_rgbd": True,
        "reused_historical_cache": False,
        "weights": {
            "yoloe-26s-seg.pt": {"path": str(DEFAULT_YOLOE_WEIGHTS_PATH), "sha256": yoloe_sha, "load_ms": load_ms},
            "mobileclip2_b.ts": {"path": str(clip_ts), "sha256": clip_sha},
        },
        "peak_vram_allocated_mb": peak_alloc_max,
        "peak_vram_reserved_mb": peak_resv_max,
        "wall_s": round(time.perf_counter() - t_all0, 3),
        "records": records,
    }
    out_p = seg_dir / "s2_fresh_seg_summary.json"
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage S3-GPU: env_nvblox -> B2 ESDF map in fixed O -> F1 order
# ---------------------------------------------------------------------------

def stage_map_b2(run_dir: Path) -> dict[str, Any]:
    import torch
    from common_15b import COMMON_EXTENT_XYZ_M, COMMON_GRID_CENTER_W, COMMON_VOXEL_SIZE_M
    from mobile_manipulator.evaluation.offline_replay_safety_pipeline import (
        load_prediction_npz_readonly,
        load_replay_frame_readonly,
    )
    from mobile_manipulator.perception.mappers.esdf_grid import save_esdf_grid_npz
    from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper
    from mobile_manipulator.perception.robot_body_filter import (
        RobotBodyFilterConfig,
        filter_robot_body_depth,
    )
    from mobile_manipulator.perception.segmenters.base import verify_bound_frame_decision

    t_all0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in env_nvblox; silent CPU fallback is forbidden.")

    s1_doc = json.loads((run_dir / "s1/s1_verified_frames.json").read_text(encoding="utf-8"))
    s2_doc = json.loads((run_dir / "s2/s2_bound_perception.json").read_text(encoding="utf-8"))
    src_dir = Path(s1_doc["source_frames_dir"]).resolve()

    if str(s2_doc["source_capture_run_id"]) != str(s1_doc["source_capture_run_id"]) or str(s2_doc["processing_run_id"]) != str(s1_doc["processing_run_id"]):
        raise RuntimeError("S3 map_b2 refusing cross-episode S2 bound perception!")

    gpu_name = str(torch.cuda.get_device_name(0))
    torch.cuda.reset_peak_memory_stats()

    maps_dir = run_dir / "s3/maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    mapper = NvbloxTorchVolumetricMapper(
        grid_center_w=COMMON_GRID_CENTER_W,
        extent_meters_xyz=COMMON_EXTENT_XYZ_M,
        voxel_size_m=COMMON_VOXEL_SIZE_M,
        esdf_voxel_size_m=COMMON_VOXEL_SIZE_M,
        truncation_distance_vox=3.0,
        depth_min_m=0.05,
        depth_max_m=2.50,
        data_source=f"exp21e_fresh::O_to_F1::{s1_doc['processing_run_id']}",
    )

    integ_rows = []
    binding_shas = []
    frame_shas = []
    pred_shas = []
    for tag in ("O", "F1"):
        finfo = s1_doc["frames"][tag]
        fspec = s2_doc["per_frame_bound"][tag]
        raw_p = (src_dir / finfo["rel_path"]).resolve()
        pred_p = (run_dir / fspec["pred_npz_rel"]).resolve()
        fr = load_replay_frame_readonly(raw_p, view_name=finfo["pose_name"], frame_id=finfo["frame_id"], require_synchronized_frame=True)
        pred = load_prediction_npz_readonly(pred_p)
        gstate = fr["derived_gripper_capture_state"]
        if gstate is None or gstate.source != "measured" or gstate.opening_m is None:
            raise ValueError(f"Non-measured gripper state in S3 for {tag}")
        rf_res = filter_robot_body_depth(
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            base_pose_w=fr["base_pose_w"],
            q_arm_rad=fr["q_view_actual"],
            gripper_state=gstate,
            pred_target_mask=pred.get("pred_target_mask"),
            config=RobotBodyFilterConfig(
                allow_inferred_opening_exclusion=False,
                allow_wrist_rigid_fallback_on_base_drift=False,
            ),
        )
        ver = verify_bound_frame_decision(
            fspec["bound_record"],
            expected_frame_id=str(finfo["frame_id"]),
            expected_target_class=str(s1_doc["target_class"]),
            expected_match_mode="broad",
            depth_m=fr["depth_m"],
            valid_depth=fr["valid_depth"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            pred_target_mask=pred.get("pred_target_mask"),
            pred_meta=pred.get("pred_meta"),
            expected_source_file=str(fspec["expected_source_file"]),
            pred_file_path=pred.get("file_path"),
            robot_filter_result=rf_res,
            raise_on_mismatch=True,
        )
        val_rec = ver["recomputed"]
        allow_excl = bool(val_rec["allow_target_exclusion_from_env"]) and bool(fspec.get("allow_target_exclusion_after_mv", True))
        excl_target = val_rec["exclude_mask"] if allow_excl else None

        integ = mapper.integrate_frame(
            depth_m=fr["depth_m"],
            K=fr["K"],
            T_world_optical=fr["T_world_optical"],
            valid_depth=fr["valid_depth"],
            exclude_mask=excl_target,
            robot_exclude_mask=rf_res["robot_confirmed_mask"],
            robot_filter_meta=rf_res["summary"],
            rgb=fr["rgb"],
            view_name=f"{tag}_{finfo['pose_name']}",
            robot_mask_applied=True,
        )
        integ_rows.append({
            "tag": tag,
            "frame_id": finfo["frame_id"],
            "target_excluded_from_env": bool(excl_target is not None),
            "measured_gripper_opening_m": float(gstate.opening_m),
            "integrate": integ,
        })
        binding_shas.append(val_rec["fingerprints"]["binding_sha256"])
        frame_shas.append(fr["file_sha256"])
        pred_shas.append(pred["file_sha256"])

    grid, diag = mapper.compute_esdf_grid(name=f"b2_nvblox_21e_O_F1_{s1_doc['processing_run_id']}")
    grid.metadata["source_capture_run_id"] = s1_doc["source_capture_run_id"]
    grid.metadata["processing_run_id"] = s1_doc["processing_run_id"]
    grid.metadata["s1_binding_sha256"] = s1_doc["s1_binding_sha256"]
    grid.metadata["s2_binding_sha256"] = s2_doc["s2_binding_sha256"]
    grid.metadata["robot_body_mask_applied"] = True
    grid.metadata["binding_verified"] = True
    grid.metadata["binding_sha256s"] = binding_shas
    grid.metadata["source_frame_sha256s"] = frame_shas
    grid.metadata["fresh_pred_npz_sha256s"] = pred_shas
    grid.metadata["fresh_from_raw_rgbd"] = True
    grid.metadata["view_sequence"] = ["O", "F1"]

    map_path = save_esdf_grid_npz(grid, maps_dir / "B2_2v_O_F1_filtered.npz")
    map_sha = sha256_file(map_path)
    mhash = str(grid.map_version_hash())
    obs_voxels = int(grid.summary_stats()["observed_voxels"])
    peak_alloc = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    peak_resv = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)

    del mapper
    gc.collect()
    torch.cuda.empty_cache()

    s3_binding_sha = sha256_canonical_json({
        "s2_binding_sha256": s2_doc["s2_binding_sha256"],
        "view_order": ["O", "F1"],
        "map_npz_sha256": map_sha,
        "map_version_hash": mhash,
    })
    rep = {
        "schema": "exp21e_s3_map_b2_worker_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ok": True,
        "env": "env_nvblox",
        "gpu_name": gpu_name,
        "source_capture_run_id": s1_doc["source_capture_run_id"],
        "processing_run_id": s1_doc["processing_run_id"],
        "s1_binding_sha256": s1_doc["s1_binding_sha256"],
        "s2_binding_sha256": s2_doc["s2_binding_sha256"],
        "s3_binding_sha256": s3_binding_sha,
        "map_key": "B2_2v_O_F1_filtered",
        "view_order": ["O", "F1"],
        "map_npz_rel": str(map_path.relative_to(run_dir)),
        "map_npz_sha256": map_sha,
        "map_version_hash": mhash,
        "observed_voxels": obs_voxels,
        "grid_shape_xyz": list(grid.shape_xyz),
        "voxel_size_m": float(grid.voxel_size_m),
        "per_frame_integrate": integ_rows,
        "diag": diag,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_resv,
        "wall_s": round(time.perf_counter() - t_all0, 3),
    }
    (maps_dir / "s3_map_b2_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21E-S3-MapB2] O->F1 | obs={obs_voxels} | hash={mhash} | alloc={peak_alloc}MB | wall={rep['wall_s']}s", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Stage S4-GPU: env_edgegrasp -> EdgeGraspNet ckpt-180 + 15G prefilter (<=4)
# ---------------------------------------------------------------------------

def stage_edgegrasp(run_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    import torch
    from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
    from mobile_manipulator.grasping.generators import create_grasp_generator
    from mobile_manipulator.grasping.generators.edgegrasp import sha256_file as eg_sha256
    from mobile_manipulator.grasping.interface import GraspObservationInput
    from run_15e_prepare_and_candidates import prefilter_and_serialize_proposals

    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in env_edgegrasp; silent CPU fallback is forbidden.")

    s1_doc = json.loads((run_dir / "s1/s1_verified_frames.json").read_text(encoding="utf-8"))
    s2_doc = json.loads((run_dir / "s2/s2_bound_perception.json").read_text(encoding="utf-8"))
    npz_in_p = (run_dir / s2_doc["dual_input_npz_rel"]).resolve()
    if sha256_file(npz_in_p) != str(s2_doc["dual_input_npz_sha256"]):
        raise RuntimeError("S4 dual_input_npz SHA mismatch!")

    with np.load(npz_in_p, allow_pickle=False) as z:
        t_pts = np.asarray(z["target_points_w"], dtype=np.float64)
        o_pts = np.asarray(z["obstacle_points_w"], dtype=np.float64)
        T_cam_latest = np.asarray(z["T_world_camera_latest"], dtype=np.float64)
        cam_poses_all = np.asarray(z["camera_poses_w"], dtype=np.float64)
        bp = tuple(float(v) for v in z["base_pose_w"])

    ed = s2_doc.get("est_geometry")
    est_obj = None
    if ed and ed.get("valid"):
        est_obj = SingleViewGeometryEstimate(
            valid=True,
            failure_reason="",
            est_shape=str(ed["est_shape"]),
            est_center_w=tuple(float(v) for v in ed["est_center_w"]),
            est_size_xyz=tuple(float(v) for v in ed["est_size_xyz"]),
            est_yaw_rad=float(ed["est_yaw_rad"]),
            valid_points=int(ed["valid_points"]),
            fit_residual_mm=float(ed["fit_residual_mm"]),
            width_uncertainty_m=float(ed["width_uncertainty_m"]),
        )

    # 沿用 exp20 勘误后的货架几何参数（0.90 m, shelf_extract），且按固定规则与顺序筛选最多 4 个候选
    obs = GraspObservationInput(
        target_points_w=t_pts,
        obstacle_points_w=o_pts,
        base_pose_w=bp,
        camera_poses_w=tuple(cam_poses_all[i] for i in range(len(cam_poses_all))),
        floor_z_m=float(s2_doc["shelf_params"]["floor_z_m"]),
        shelf_front_edge_x=float(s2_doc["shelf_params"]["shelf_front_edge_x_m"]),
        shelf_clearance_m=float(s2_doc["shelf_params"]["shelf_clearance_m"]),
        retract_mode=str(s2_doc["shelf_params"]["retract_mode"]),
        target_class=str(s1_doc["target_class"]),
        est_geometry=est_obj,
        T_world_camera_latest=T_cam_latest,
    )

    gpu_name = str(torch.cuda.get_device_name(0))
    torch.cuda.reset_peak_memory_stats()
    gen = create_grasp_generator("edgegrasp_std", device="cuda", seed=int(seed))
    ckpt_hashes = {p.name: eg_sha256(p) for p in gen.generator.ckpt_files}
    gen.generator.seed = int(seed)
    raw_props = gen.generate(obs)
    res_inf = gen.last_result
    pf = prefilter_and_serialize_proposals(raw_props, obs, method_name="edgegrasp_std", max_keep=4)

    peak_alloc = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    peak_resv = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
    pf["source_capture_run_id"] = s1_doc["source_capture_run_id"]
    pf["processing_run_id"] = s1_doc["processing_run_id"]
    pf["s2_binding_sha256"] = s2_doc["s2_binding_sha256"]
    pf["group_key"] = "dual_view_O_F1"
    pf["inference_meta"] = {
        "version_tag": gen.generator.version_tag,
        "seed": int(seed),
        "fresh_inference_from_raw_rgbd": True,
        "reused_historical_candidates": False,
        "input_target_points_count": int(len(t_pts)),
        "input_target_points_sha256": s2_doc["target_points_sha256"],
        "n_total_edges_before_mask": int(res_inf.n_total_edges_before_mask) if res_inf else 0,
        "n_valid_edges_scored": int(res_inf.n_valid_edges_scored) if res_inf else 0,
        "timings_ms": dict(res_inf.timings_ms) if res_inf else {},
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_resv,
        "ckpt_sha256": ckpt_hashes,
        "wall_s": round(time.perf_counter() - t0, 3),
    }

    cands_dir = run_dir / "s4/candidates"
    cands_dir.mkdir(parents=True, exist_ok=True)
    cand_p = cands_dir / "dual_view_O_F1__edgegrasp_std.json"
    cand_p.write_text(json.dumps(pf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cfile_sha = sha256_file(cand_p)

    cands_list = list(pf.get("frozen_candidates") or [])
    cand_fps = [
        {
            "candidate_id": str(c.get("candidate_id")),
            "selected_flip_180": bool(c.get("selected_flip_180")),
            "grasp_width_m": round(float(c.get("grasp_width_m", 0.0)), 6),
            "pregrasp_opening_m": round(float(c.get("pregrasp_opening_m", 0.0)), 6),
        }
        for c in cands_list
    ]
    s4_binding_sha = sha256_canonical_json({
        "s2_binding_sha256": s2_doc["s2_binding_sha256"],
        "candidates_json_sha256": cfile_sha,
        "candidate_fingerprints": cand_fps,
    })

    del gen
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "schema": "exp21e_s4_edgegrasp_worker_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ok": True,
        "env": "env_edgegrasp",
        "gpu_name": gpu_name,
        "source_capture_run_id": s1_doc["source_capture_run_id"],
        "processing_run_id": s1_doc["processing_run_id"],
        "target_class": s1_doc["target_class"],
        "s2_binding_sha256": s2_doc["s2_binding_sha256"],
        "input_target_points_sha256": s2_doc["target_points_sha256"],
        "s4_binding_sha256": s4_binding_sha,
        "candidates_json_rel": str(cand_p.relative_to(run_dir)),
        "candidates_json_sha256": cfile_sha,
        "funnel": pf["funnel"],
        "selected_candidate_ids": [str(c["candidate_id"]) for c in cands_list],
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_resv,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    (cands_dir / "s4_edgegrasp_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[21E-S4-EdgeGrasp] pts={len(t_pts)} | raw={pf['funnel']['n_raw_proposals']} -> L1={pf['funnel']['n_l1_pass']} "
        f"-> col={pf['funnel']['n_online_collision_pass']} -> rm4d={pf['funnel']['n_rm4d_pass']} "
        f"-> sel={len(cands_list)} | ids={rep['selected_candidate_ids']} | alloc={peak_alloc}MB | wall={rep['wall_s']}s",
        flush=True,
    )
    return rep


# ---------------------------------------------------------------------------
# Stage S5-GPU: env_curobo -> CuRoboGraspPlanner.plan_grasp (<=4 calls)
# ---------------------------------------------------------------------------

def stage_plan_full(run_dir: Path, *, seed: int = 42, max_free_attempts: int = 2) -> dict[str, Any]:
    import torch
    import exp20a_inputs_and_errata as mod_20a
    import worker_20b_curobo_full_plan as mod_20b
    from mobile_manipulator.contracts.grasp_types import object_world_max_x
    from mobile_manipulator.contracts.math_utils import _rotmat_to_wxyz
    from mobile_manipulator.contracts.online_geometry import SingleViewGeometryEstimate
    from mobile_manipulator.grasping.interface import GraspObservationInput, GripperFrameAdapter
    from mobile_manipulator.perception.geometry_fit import cluster_observed_obstacles
    from mobile_manipulator.perception.mappers.esdf_grid import load_esdf_grid_npz
    from mobile_manipulator.planning.grasp_planners import create_grasp_planner
    from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
    from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator, make_held_object_spec

    t_all0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in env_curobo; silent CPU fallback is forbidden.")

    s1_doc = json.loads((run_dir / "s1/s1_verified_frames.json").read_text(encoding="utf-8"))
    s2_doc = json.loads((run_dir / "s2/s2_bound_perception.json").read_text(encoding="utf-8"))
    s3_doc = json.loads((run_dir / "s3/maps/s3_map_b2_report.json").read_text(encoding="utf-8"))
    s4_doc = json.loads((run_dir / "s4/candidates/s4_edgegrasp_report.json").read_text(encoding="utf-8"))

    # 校验上游双 ID 与内容摘要（绝不盲目信任）
    for tag_s, d in (("S2", s2_doc), ("S3", s3_doc), ("S4", s4_doc)):
        if str(d["source_capture_run_id"]) != str(s1_doc["source_capture_run_id"]) or str(d["processing_run_id"]) != str(s1_doc["processing_run_id"]):
            raise RuntimeError(f"S5 refusing mismatched episode IDs from {tag_s}!")

    map_p = (run_dir / s3_doc["map_npz_rel"]).resolve()
    esdf_g = load_esdf_grid_npz(map_p)
    if str(esdf_g.map_version_hash()) != str(s3_doc["map_version_hash"]):
        raise RuntimeError("S5 B2 map_version_hash mismatch!")

    cand_doc = json.loads((run_dir / s4_doc["candidates_json_rel"]).read_text(encoding="utf-8"))
    cands = list(cand_doc.get("frozen_candidates") or [])
    if len(cands) > 4:
        raise RuntimeError(f"Budget violation: S5 received {len(cands)} > 4 candidates!")

    with np.load((run_dir / s2_doc["dual_input_npz_rel"]).resolve(), allow_pickle=False) as z:
        t_pts = np.asarray(z["target_points_w"], dtype=np.float64)
        o_pts = np.asarray(z["obstacle_points_w"], dtype=np.float64)
        T_cam_latest = np.asarray(z["T_world_camera_latest"], dtype=np.float64)
        cam_poses_all = np.asarray(z["camera_poses_w"], dtype=np.float64)

    f1_q = np.asarray(s1_doc["frames"]["F1"]["q_arm_rad"], dtype=np.float64).reshape(6)
    f1_bp = tuple(float(v) for v in s1_doc["frames"]["F1"]["base_pose_w"])
    f1_open_m = float(s1_doc["frames"]["F1"]["opening_m"])
    f1_open_mm = f1_open_m * 1000.0

    static_37 = list(s2_doc["static_fixture_shapes"])
    obs_shapes = cluster_observed_obstacles(o_pts, static_37) if len(o_pts) > 0 else []
    validator = UsdCollisionValidator.from_observed_scene(static_37, obs_shapes)

    target_proxy_dict = s2_doc["predicted_target_proxy"]
    target_spec, target_T = mod_20a._reconstruct_target_spec_and_pose(target_proxy_dict)
    est_obj = mod_20a._reconstruct_est_geometry(s2_doc["est_geometry"]) if s2_doc.get("est_geometry") else None

    obs_corr = GraspObservationInput(
        target_points_w=t_pts,
        obstacle_points_w=o_pts,
        base_pose_w=f1_bp,
        camera_poses_w=tuple(cam_poses_all[i] for i in range(len(cam_poses_all))),
        floor_z_m=float(s2_doc["shelf_params"]["floor_z_m"]),
        shelf_front_edge_x=float(s2_doc["shelf_params"]["shelf_front_edge_x_m"]),
        shelf_clearance_m=float(s2_doc["shelf_params"]["shelf_clearance_m"]),
        retract_mode=str(s2_doc["shelf_params"]["retract_mode"]),
        target_class=str(s1_doc["target_class"]),
        est_geometry=est_obj,
        T_world_camera_latest=T_cam_latest,
    )

    # 复建精确 GraspPose6D（严格遵循 exp20a 规范与货架前沿 0.90 m / shelf_extract）
    adapter_gf = GripperFrameAdapter()
    l1_planner = GraspPlanner6D()
    rebuilt_grasps = []
    for cdict in cands:
        g, _meta = mod_20a.reconstruct_and_verify_grasp_pose(
            cand_dict=cdict,
            obs_corrected=obs_corr,
            obs_old_erroneous=obs_corr,
            target_proxy_dict=target_proxy_dict,
            actual_start_opening_m=f1_open_m,
            adapter=adapter_gf,
            l1_planner=l1_planner,
        )
        rebuilt_grasps.append((str(cdict["candidate_id"]), g, cdict))

    gpu_name = str(torch.cuda.get_device_name(0))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.cuda.reset_peak_memory_stats()

    t_init0 = time.perf_counter()
    unified_adapter = create_grasp_planner(
        "curobo_grasp_planner",
        table_height_m=0.50,
        limit_mode="comfort",
        collision_sphere_buffer=0.002,
        warmup_iterations=2,
        include_target_in_pregrasp_scene=True,
        use_cuda_graph=False,
    )
    planner_init_s = round(time.perf_counter() - t_init0, 3)
    curobo_planner = unified_adapter.planner

    n_cuboids_loaded = curobo_planner.load_scene_from_validator(
        validator,
        f1_bp,
        {},
        exclude_scene_prefixes=(),
        online_target_spec=target_spec,
        online_target_world_pose=target_T,
        force=True,
    )

    plans_dir = run_dir / "s5/plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    cand_reports: list[dict[str, Any]] = []

    for idx_c, (cid, grasp, cdict) in enumerate(rebuilt_grasps):
        selected_flip = bool(cdict["selected_flip_180"])
        if selected_flip not in tuple(bool(v) for v in cdict["allowed_flips"]):
            raise ValueError(f"Illegal selected_flip_180={selected_flip} for {cid}")

        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

        t_c0 = time.perf_counter()
        res = curobo_planner.plan_grasp(
            f1_q,
            grasp,
            f1_bp,
            validator=validator,
            scene_body_poses={},
            target_prim_prefix="",
            target_object_spec=target_spec,
            target_world_pose=target_T,
            pregrasp_clearance_m=0.005,
            approach_clearance_m=0.003,
            extract_clearance_m=0.003,
            allowed_flips=(selected_flip,),
            held_object_proxy_source="pred_target_est_geometry",
            require_held_object_check=True,
            check_closing_sweep=True,
            max_free_attempts=int(max_free_attempts),
            enable_graph_attempt=1,
            include_target_in_pregrasp_scene=True,
            reload_scene=(idx_c == 0),
        )
        wall_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
        tp_compat = res.to_trajectory_plan_compatible()

        pre_open_mm = float(grasp.resolved_pregrasp_opening_m()) * 1000.0
        grasp_w_mm = float(grasp.grasp_width_m) * 1000.0
        open_curve_pre_mm = _build_opening_curve_mm(f1_open_mm, pre_open_mm, max_step_mm=2.0)
        open_curve_close_mm = _build_opening_curve_mm(pre_open_mm, grasp_w_mm, max_step_mm=2.0)

        stage_targets = mod_20b._compute_stage_fk_targets(grasp, selected_flip)
        stage_fk_actual: dict[str, Any] = {}
        seg_shapes: dict[str, list[int]] = {}
        for sname in ("unfold_from_home", "free_to_pregrasp", "approach_linear", "micro_lift", "shelf_extract", "post_lift"):
            arr = res.segments.get(sname)
            if arr is not None and len(arr) > 0:
                seg_shapes[sname] = [int(arr.shape[0]), int(arr.shape[1])]
                if sname in stage_targets:
                    stage_fk_actual[sname] = mod_20b._evaluate_actual_stage_fk(
                        validator, f1_bp, arr[-1], stage_targets[sname]["eef_pos_w"], stage_targets[sname]["eef_R_w"]
                    )

        held_T_l6_obj = np.full((4, 4), np.nan, dtype=np.float64)
        held_lmin = np.full((3,), np.nan, dtype=np.float64)
        held_lmax = np.full((3,), np.nan, dtype=np.float64)
        held_info: dict[str, Any] = {"available": False, "proxy_source": "pred_target_est_geometry"}
        if "approach_linear" in res.segments and len(res.segments["approach_linear"]) > 0:
            q_g_end = res.segments["approach_linear"][-1]
            T6_g = validator.link6_world_pose(f1_bp, q_g_end)
            hspec = make_held_object_spec(target_spec, T6_g, target_T)
            held_T_l6_obj = np.asarray(hspec.T_link6_obj, dtype=np.float64)
            held_lmin = np.asarray(hspec.local_min, dtype=np.float64)
            held_lmax = np.asarray(hspec.local_max, dtype=np.float64)
            held_info.update({
                "available": True,
                "name": str(hspec.name),
                "local_min_m": [round(float(v), 6) for v in held_lmin],
                "local_max_m": [round(float(v), 6) for v in held_lmax],
                "T_link6_obj": [[round(float(x), 7) for x in row] for row in held_T_l6_obj],
            })
            for sk in ("micro_lift", "shelf_extract", "post_lift"):
                if sk in res.segments and len(res.segments[sk]) > 0:
                    T6_k = validator.link6_world_pose(f1_bp, res.segments[sk][-1])
                    T_obj_k = T6_k @ held_T_l6_obj
                    max_x_k = float(object_world_max_x(target_spec, T_obj_k[:3, 3], _rotmat_to_wxyz(T_obj_k[:3, :3])))
                    held_info[f"{sk}_end_predicted_object"] = {
                        "max_x_m": round(max_x_k, 5),
                        "clearance_outside_shelf_front_mm": round((float(grasp.shelf_front_edge_x) - max_x_k) * 1000.0, 3),
                        "lift_dz_mm": round(float((T_obj_k[2, 3] - target_T[2, 3]) * 1000.0), 3),
                    }

        req_segs = ("free_to_pregrasp", "approach_linear", "micro_lift", "shelf_extract", "post_lift")
        present_segs = [s for s in req_segs if s in res.segments and len(res.segments[s]) > 0]
        missing_segs = [s for s in req_segs if s not in present_segs]

        plan_record: dict[str, Any] = {
            "source_capture_run_id": s1_doc["source_capture_run_id"],
            "processing_run_id": s1_doc["processing_run_id"],
            "s3_binding_sha256": s3_doc["s3_binding_sha256"],
            "s4_binding_sha256": s4_doc["s4_binding_sha256"],
            "target_proxy_sha256": s2_doc["target_proxy_sha256"],
            "loaded_from_frozen_archive": False,
            "group_key": "dual_view_O_F1",
            "map_key": s3_doc["map_key"],
            "map_version_hash": s3_doc["map_version_hash"],
            "candidate_id": cid,
            "prefilter_rank": int(cdict.get("prefilter_rank", idx_c + 1)),
            "selected_flip_180": selected_flip,
            "gpu_planning_scene_mode": "cuboid_static_plus_target_proxy_only_no_esdf_in_gpu",
            "curobo_success": bool(res.curobo_success),
            "curobo_internal_obb_audit_valid": bool(res.independent_audit_valid),
            "planner_valid_flag": bool(res.valid),
            "has_all_key_segments": len(missing_segs) == 0,
            "present_segments": present_segs,
            "missing_segments": missing_segs,
            "failure_stage": str(res.failure_stage),
            "reason": str(res.reason),
            "curobo_raw_stage_status": dict(res.curobo_stage_status),
            "segment_shapes": seg_shapes,
            "opening_curves_meta": {
                "f1_start_opening_mm": round(f1_open_mm, 4),
                "pregrasp_opening_mm": round(pre_open_mm, 4),
                "grasp_width_mm": round(grasp_w_mm, 4),
            },
            "stage_fk_targets": {k: v for k, v in stage_targets.items() if k != "_meta"},
            "stage_fk_actual": stage_fk_actual,
            "held_object_info": held_info,
            "trajectory_plan_compatible_summary": {
                "valid": bool(tp_compat.valid),
                "reason": str(tp_compat.reason),
                "retract_mode": str(tp_compat.retract_mode),
                "flipped_180": bool(tp_compat.flipped_180),
            },
            "timings_ms": {**dict(res.timings_ms), "wrapper_wall_ms": wall_ms},
            "eligible_for_physical_submission": False,
            "physical_executed": None,
            "physical_success": None,
        }

        npz_path = plans_dir / f"exp21e_s5__dual_view_O_F1__{cid}__full_plan.npz"
        save_arrays: dict[str, Any] = {
            "q_start_rad": f1_q.astype(np.float64),
            "base_pose_w": np.asarray(f1_bp, dtype=np.float64),
            "opening_curve_pre_mm": open_curve_pre_mm,
            "opening_curve_close_mm": open_curve_close_mm,
            "held_T_link6_obj": held_T_l6_obj,
            "held_local_min_m": held_lmin,
            "held_local_max_m": held_lmax,
            "plan_record_json": np.array(json.dumps(plan_record, indent=2, ensure_ascii=False)),
        }
        for sname, sarr in res.segments.items():
            if sarr is not None and len(sarr) > 0:
                save_arrays[f"seg__{sname}"] = np.asarray(sarr, dtype=np.float64)
        np.savez_compressed(npz_path, **save_arrays)
        npz_sha = sha256_file(npz_path)
        plan_record["plan_npz_rel"] = str(npz_path.relative_to(run_dir))
        plan_record["plan_npz_sha256"] = npz_sha
        plan_record["s5_binding_sha256"] = sha256_canonical_json({
            "s3_binding_sha256": s3_doc["s3_binding_sha256"],
            "s4_binding_sha256": s4_doc["s4_binding_sha256"],
            "candidate_id": cid,
            "selected_flip_180": selected_flip,
            "plan_npz_sha256": npz_sha,
        })
        cand_reports.append(plan_record)
        print(
            f"[21E-S5-Plan] {cid:18s} | curobo_ok={str(res.curobo_success):5s} | obb_ok={str(res.independent_audit_valid):5s} "
            f"| segs={len(present_segs)}/5 | fail={res.failure_stage:20s} | wall={wall_ms:.0f}ms",
            flush=True,
        )

    peak_alloc = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    peak_resv = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
    curobo_ver = str(unified_adapter.curobo_version)
    unified_adapter.close()
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "schema": "exp21e_s5_curobo_full_plan_worker_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ok": True,
        "env": "env_curobo",
        "gpu_name": gpu_name,
        "curobo_version": curobo_ver,
        "source_capture_run_id": s1_doc["source_capture_run_id"],
        "processing_run_id": s1_doc["processing_run_id"],
        "s3_binding_sha256": s3_doc["s3_binding_sha256"],
        "s4_binding_sha256": s4_doc["s4_binding_sha256"],
        "gpu_planning_scene_mode": "cuboid_static_plus_target_proxy_only_no_esdf_in_gpu",
        "n_cuboids_loaded": int(n_cuboids_loaded),
        "n_static_fixture_shapes": int(len(static_37)),
        "n_clustered_observed_obstacles": int(len(obs_shapes)),
        "n_candidates_called": len(cand_reports),
        "max_budget_candidates": 4,
        "planner_init_s": planner_init_s,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_resv,
        "wall_s": round(time.perf_counter() - t_all0, 3),
        "candidates": cand_reports,
        "eligible_for_physical_submission": False,
        "physical_executed": None,
        "physical_success": None,
    }
    (run_dir / "s5/s5_full_plan_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[21E-S5-Plan] Done calls={len(cand_reports)}/4 | alloc={peak_alloc}MB | resv={peak_resv}MB | wall={rep['wall_s']}s", flush=True)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="exp21E2 隔离环境 GPU 分阶段工作器")
    ap.add_argument("--stage", choices=("seg", "map_b2", "edgegrasp", "plan_full"), required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-free-attempts", type=int, default=2)
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    if args.stage == "seg":
        stage_seg(run_dir)
    elif args.stage == "map_b2":
        stage_map_b2(run_dir)
    elif args.stage == "edgegrasp":
        stage_edgegrasp(run_dir, seed=int(args.seed))
    elif args.stage == "plan_full":
        stage_plan_full(run_dir, seed=int(args.seed), max_free_attempts=int(args.max_free_attempts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
