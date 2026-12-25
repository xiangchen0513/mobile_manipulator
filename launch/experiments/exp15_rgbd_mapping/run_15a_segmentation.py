"""exp15_rgbd_mapping / 15A：类别驱动开放词汇（YOLOE）与固定词表（YOLO26-seg）官方预训练实例分割评测。

运行环境：独立隔离环境 `env_vision_seg`（不修改既有 conda 环境）。
严格约束：
1. 仅输入 RGB 与 target_class，严禁传入仿真真值掩膜、物体坐标、场景编号或尺寸；
2. 词表、别名、阈值、同义去重与多实例歧义规则运行前冻结；
3. 两个开发诊断集（obs_replay_v1 20 帧、m2b1_obs_cache_17 17 帧）分开汇总，绝不冒充独立测试集；
4. 顺序加载 A1 (YOLOE) 与 A2 (YOLO26-seg)，单卡 RTX 2060 6GB 严格避免并发显存争用；
5. 保存全部原始 JSON、真实预测掩膜（供 15C 联通直接使用，零真值回退）、失败/代表帧叠加图与 m2b3 合成集审计。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir

from mobile_manipulator.perception.geometry_fit import fit_single_view_geometry
from mobile_manipulator.perception.rgbd import backproject, transform_points
from mobile_manipulator.perception.segmenter import target_class_to_shape_family
from mobile_manipulator.perception.segmenters import (
    DEFAULT_CONF_THRESH,
    DEFAULT_INFERENCE_IMGSZ,
    DEFAULT_IOU_THRESH,
    DEFAULT_MIN_TARGET_PIXELS,
    DEFAULT_SYNONYM_DEDUP_IOU,
    DEFAULT_YOLO26_WEIGHTS_PATH,
    DEFAULT_YOLOE_WEIGHTS_PATH,
    TASK_TARGET_CLASSES,
    YOLO26SegSegmenter,
    YOLO26_COCO_BROAD_MAP,
    YOLO26_COCO_STRICT_MAP,
    YOLOESegmenter,
    YOLOE_BROAD_PROMPT_MAP,
    YOLOE_FROZEN_TEXT_PROMPTS,
    YOLOE_STRICT_PROMPT_MAP,
)

OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
M2B1_CACHE_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b1_obs_cache_17'
M2B3_SYNTH_DIR = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_synth_dataset'


def _load_all_frames() -> list[dict[str, Any]]:
    """加载 obs_replay_v1 (20 帧) 与 m2b1_obs_cache_17 (17 帧)，附加严格独立核实的负对照依据。"""
    records: list[dict[str, Any]] = []

    # 1) obs_replay_v1: 10 cases x 2 views = 20 frames
    for cdir in sorted(p for p in OBS_REPLAY_DIR.iterdir() if p.is_dir()):
        om = json.loads((cdir / 'online_meta.json').read_text(encoding='utf-8'))
        gm = json.loads((cdir / 'offline_gt_meta.json').read_text(encoding='utf-8'))
        active_objs = dict(gm.get('active_objects', {}))
        target_obj_name = str(gm.get('target_object', om['target_class']))
        asset_app = 'ycb_textured' if target_obj_name.startswith('ycb_') else 'primitive_solid_color'

        # 根据 offline_gt_meta.active_objects 精确核实当前场景中完全不存在的目标类
        present_task_classes: set[str] = set()
        for oname in active_objs.keys():
            ol = oname.lower()
            if 'box' in ol:
                present_task_classes.add('box')
            if 'bottle' in ol:
                present_task_classes.add('bottle')
            if 'can' in ol:
                present_task_classes.add('can')
            if 'mug' in ol:
                present_task_classes.add('mug')
        absent_classes = tuple(c for c in TASK_TARGET_CLASSES if c not in present_task_classes)

        for vm in om['views']:
            with np.load(cdir / vm['file'], allow_pickle=False) as z:
                rgb = np.asarray(z['rgb'], dtype=np.uint8)
                depth_m = np.asarray(z['depth_m'], dtype=np.float32)
                valid_depth = np.asarray(z['valid_depth'], dtype=bool)
                K = np.asarray(z['K'], dtype=np.float64)
                T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)
                ref_t = np.asarray(z['target_mask'], dtype=bool)
                ref_o = np.asarray(z['obstacle_mask'], dtype=bool)
            records.append({
                'frame_id': f"obs_replay_v1__{om['case_id']}__{vm['view_name']}",
                'dataset': 'obs_replay_v1',
                'case_id': str(om['case_id']),
                'view_name': str(vm['view_name']),
                'source_file': str((cdir / vm['file']).relative_to(ROOT)),
                'target_class': str(om['target_class']).strip().lower(),
                'target_asset_name': target_obj_name,
                'asset_appearance': asset_app,
                'floor_z_m': float(om['floor_z_m']),
                'rgb': rgb,
                'depth_m': depth_m,
                'valid_depth': valid_depth,
                'K': K,
                'T_world_optical': T_wo,
                'ref_target_mask': ref_t,
                'ref_obstacle_mask': ref_o,
                'confirmed_absent_classes': absent_classes,
                'absence_verification_basis': (
                    f'offline_gt_meta.active_objects={sorted(active_objs.keys())}; '
                    f'ref_obstacle_px={int(ref_o.sum())}'
                ),
            })

    # 2) m2b1_obs_cache_17: 17 frames (全部为纯色几何体)
    manifest = json.loads((M2B1_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
    for key, item in sorted(manifest['items'].items()):
        fpath = M2B1_CACHE_DIR / f'{key}.npz'
        with np.load(fpath, allow_pickle=False) as z:
            rgb = np.asarray(z['rgb'], dtype=np.uint8)
            depth_m = np.asarray(z['depth_m'], dtype=np.float32)
            valid_depth = np.asarray(z['valid_depth'], dtype=bool)
            K = np.asarray(z['K'], dtype=np.float64)
            T_wo = np.asarray(z['T_world_optical'], dtype=np.float64)
            ref_t = np.asarray(z['target_mask'], dtype=bool)
            ref_o = np.asarray(z['obstacle_mask'], dtype=bool)
            body_names = [str(n) for n in z['gt_scene_body_names']]

        tcls = str(item['object_name']).strip().lower()
        occ = item.get('occluder_name')
        o_px = int(ref_o.sum())
        # 严格独立核实负对照：
        # - mug 在 m2b1 场景中完全不存在（gt_scene_body_names 仅含 Obj_bottle/Obj_box/Obj_can/Obs_barrier）
        # - 仅当 ref_obstacle_px == 0（画面内独立确认无其他任何前景或停靠边角物体）时，其余任务类确认缺席
        if o_px == 0:
            absent = tuple(c for c in TASK_TARGET_CLASSES if c != tcls)
            basis = f'ref_obstacle_px=0 (single visible object {tcls!r}); scene_bodies={body_names}'
        else:
            absent = ('mug',)
            basis = f'mug absent from scene_bodies={body_names}; other classes excluded due to ref_obstacle_px={o_px} (occ={occ})'

        case_group = str(item.get('task_id') or key.rsplit('_V_', 1)[0].rsplit('_S_', 1)[0])
        records.append({
            'frame_id': f'm2b1_obs_cache_17__{key}',
            'dataset': 'm2b1_obs_cache_17',
            'case_id': case_group,
            'view_name': str(key),
            'source_file': str(fpath.relative_to(ROOT)),
            'target_class': tcls,
            'target_asset_name': f'primitive_{tcls}',
            'asset_appearance': 'primitive_solid_color',
            'floor_z_m': 0.50,
            'rgb': rgb,
            'depth_m': depth_m,
            'valid_depth': valid_depth,
            'K': K,
            'T_world_optical': T_wo,
            'ref_target_mask': ref_t,
            'ref_obstacle_mask': ref_o,
            'confirmed_absent_classes': absent,
            'absence_verification_basis': basis,
        })

    return records


def _extract_target_3d_metrics(
    *,
    mask: np.ndarray,
    depth_m: np.ndarray,
    valid_depth: np.ndarray,
    K: np.ndarray,
    T_wo: np.ndarray,
    floor_z_m: float,
    target_class: str,
) -> dict[str, Any]:
    vd = np.asarray(valid_depth, dtype=bool) & np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 2.2)
    pts_opt = backproject(depth_m, K, np.asarray(mask, dtype=bool) & vd)
    if len(pts_opt) == 0:
        return {'valid_3d_points': 0, 'center_w': None, 'fitted_width_m': None, 'fit_valid': False}
    pts_w = transform_points(pts_opt, T_wo)
    ok = (
        np.isfinite(pts_w).all(axis=1)
        & (pts_w[:, 2] >= floor_z_m + 0.002)
        & (pts_w[:, 2] <= floor_z_m + 0.55)
    )
    pts_w = pts_w[ok]
    if len(pts_w) < 10:
        return {'valid_3d_points': int(len(pts_w)), 'center_w': None, 'fitted_width_m': None, 'fit_valid': False}
    center = np.median(pts_w, axis=0)
    cam_pos = T_wo[:3, 3]
    est = fit_single_view_geometry(
        pts_w,
        cam_pos,
        table_height_m=floor_z_m,
        shape_family_hint=target_class_to_shape_family(target_class),
    )
    if est is not None and getattr(est, 'valid', False) and est.est_size_xyz is not None and est.est_center_w is not None:
        if est.est_shape == 'cylinder':
            width_m = float(est.est_size_xyz[0])
        else:
            width_m = float(min(est.est_size_xyz[0], est.est_size_xyz[1]))
        fit_center = [round(float(v), 5) for v in est.est_center_w]
        fit_ok = True
    else:
        ext = np.percentile(pts_w, 98, axis=0) - np.percentile(pts_w, 2, axis=0)
        width_m = float(min(ext[0], ext[1]))
        fit_center = [round(float(v), 5) for v in center]
        fit_ok = False
    return {
        'valid_3d_points': int(len(pts_w)),
        'center_w': [round(float(v), 5) for v in center],
        'fit_center_w': fit_center,
        'fitted_width_m': round(width_m, 5),
        'fit_valid': fit_ok,
    }


def _mask_metrics(pred_t: np.ndarray, ref_t: np.ndarray, ref_o: np.ndarray) -> dict[str, Any]:
    pt = np.asarray(pred_t, dtype=bool)
    rt = np.asarray(ref_t, dtype=bool)
    ro = np.asarray(ref_o, dtype=bool)
    tp = int((pt & rt).sum())
    fp = int((pt & (~rt)).sum())
    fn = int(((~pt) & rt).sum())
    union = tp + fp + fn
    iou = float(tp) / float(union) if union > 0 else 0.0
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    nb_ov = int((pt & ro).sum())
    nb_ratio = float(nb_ov) / float(max(1, int(pt.sum()))) if int(pt.sum()) > 0 else 0.0
    return {
        'pred_target_px': int(pt.sum()),
        'ref_target_px': int(rt.sum()),
        'ref_obstacle_px': int(ro.sum()),
        'mask_iou': round(iou, 5),
        'mask_precision': round(prec, 5),
        'mask_recall': round(rec, 5),
        'neighbor_overlap_px': nb_ov,
        'neighbor_overlap_ratio': round(nb_ratio, 5),
    }


def _overlay_mask(rgb: np.ndarray, target_mask: np.ndarray, obstacle_mask: np.ndarray | None = None) -> Image.Image:
    out = rgb.astype(np.float32).copy()
    if obstacle_mask is not None and np.any(obstacle_mask):
        m = np.asarray(obstacle_mask, dtype=bool)
        out[m] = 0.55 * out[m] + 0.45 * np.array([255.0, 90.0, 40.0], dtype=np.float32)
    if target_mask is not None and np.any(target_mask):
        m = np.asarray(target_mask, dtype=bool)
        out[m] = 0.50 * out[m] + 0.50 * np.array([40.0, 235.0, 90.0], dtype=np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode='RGB')


def _save_four_panel_overlay(
    *,
    out_path: Path,
    frame: dict[str, Any],
    a1_strict: dict[str, Any],
    a1_broad: dict[str, Any],
    a2_strict: dict[str, Any],
    a2_broad: dict[str, Any],
    a1_tmask: np.ndarray,
    a1_omask: np.ndarray,
    a2_tmask: np.ndarray,
    a2_omask: np.ndarray,
) -> None:
    rgb = frame['rgb']
    h, w = rgb.shape[:2]
    tw, th = 480, 360
    p0 = Image.fromarray(rgb, mode='RGB').resize((tw, th))
    p1 = _overlay_mask(rgb, frame['ref_target_mask'], frame['ref_obstacle_mask']).resize((tw, th))
    p2 = _overlay_mask(rgb, a1_tmask, a1_omask).resize((tw, th))
    p3 = _overlay_mask(rgb, a2_tmask, a2_omask).resize((tw, th))

    hdr = 52
    canvas = Image.new('RGB', (tw * 2, (th + hdr) * 2), color=(24, 24, 28))
    canvas.paste(p0, (0, hdr))
    canvas.paste(p1, (tw, hdr))
    canvas.paste(p2, (0, th + 2 * hdr))
    canvas.paste(p3, (tw, th + 2 * hdr))

    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        f"RGB | {frame['dataset']} | {frame['case_id']}\nview={frame['view_name']} | target={frame['target_class']} ({frame['asset_appearance']})",
        fill=(245, 245, 245),
    )
    draw.text(
        (tw + 8, 6),
        f"Controlled Reference Mask (green=target, orange=obstacle)\nref_t_px={int(frame['ref_target_mask'].sum())} | ref_o_px={int(frame['ref_obstacle_mask'].sum())}",
        fill=(210, 255, 210),
    )
    draw.text(
        (8, th + hdr + 6),
        f"A1 YOLOE (strict={a1_strict['match_status']} IoU={a1_strict['mask_iou']:.3f} | broad={a1_broad['match_status']} IoU={a1_broad['mask_iou']:.3f})\n"
        f"conf={a1_broad['target_confidence']:.3f} | dets={a1_broad['n_total_detections']} | nb_ov={a1_broad['neighbor_overlap_ratio']:.3f}",
        fill=(255, 240, 170),
    )
    draw.text(
        (tw + 8, th + hdr + 6),
        f"A2 YOLO26-seg (strict={a2_strict['match_status']} IoU={a2_strict['mask_iou']:.3f} | broad={a2_broad['match_status']} IoU={a2_broad['mask_iou']:.3f})\n"
        f"conf={a2_broad['target_confidence']:.3f} | dets={a2_broad['n_total_detections']} | nb_ov={a2_broad['neighbor_overlap_ratio']:.3f}",
        fill=(185, 230, 255),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _audit_m2b3_synth_dataset() -> dict[str, Any]:
    """只读审计现有 m2b3_synth_dataset (180 帧)，分析复用条件与微调缺口（不做训练）。"""
    from scipy.ndimage import label as cc_label

    meta = json.loads((M2B3_SYNTH_DIR / 'manifest.json').read_text(encoding='utf-8'))
    class_names = list(meta['class_names'])
    frames = list(meta['samples'])
    class_frame_counts = {c: 0 for c in class_names if c != 'background'}
    class_pixel_totals = {c: 0 for c in class_names if c != 'background'}
    multi_cc_frames = {c: 0 for c in class_names if c != 'background'}
    split_counts: dict[str, int] = {}
    scene_counts: dict[str, int] = {}
    missing_files = 0

    for f in frames:
        fp = M2B3_SYNTH_DIR / f['file']
        split_counts[str(f.get('split', 'unsplit'))] = split_counts.get(str(f.get('split', 'unsplit')), 0) + 1
        sc = str(f.get('scene') or f.get('scene_mode') or 'unknown')
        scene_counts[sc] = scene_counts.get(sc, 0) + 1
        if not fp.is_file():
            missing_files += 1
            continue
        with np.load(fp, allow_pickle=False) as z:
            sem = np.asarray(z['semantic_mask'], dtype=np.uint8)
        for cid, cname in enumerate(class_names):
            if cid == 0:
                continue
            m = sem == cid
            px = int(m.sum())
            if px > 0:
                class_frame_counts[cname] += 1
                class_pixel_totals[cname] += px
                _, n_cc = cc_label(m)
                if n_cc > 1:
                    multi_cc_frames[cname] += 1

    missing_task_classes = [c for c in TASK_TARGET_CLASSES if c not in class_names]
    return {
        'dataset_path': str(M2B3_SYNTH_DIR.relative_to(ROOT)),
        'total_frames': len(frames),
        'missing_files': missing_files,
        'stored_keys': ['rgb (480,640,3) uint8', 'semantic_mask (480,640) uint8'],
        'has_instance_id_mask': False,
        'class_names': class_names,
        'missing_task_classes': missing_task_classes,
        'split_counts': split_counts,
        'scene_counts': scene_counts,
        'class_frame_counts': class_frame_counts,
        'class_mean_pixels_when_present': {
            c: round(float(class_pixel_totals[c]) / max(1, class_frame_counts[c]), 1)
            for c in class_frame_counts
        },
        'fragmented_multi_cc_frames': multi_cc_frames,
        'asset_style_note': '全部为纯色内置几何体，缺乏 YCB 纹理物体（如 ycb_008_pudding_box、ycb_025_mug、ycb_002_master_chef_can）及多样光照/相机噪声。',
        'reuse_assessment': {
            'can_directly_train_instance_seg_for_all_4_classes': False,
            'blockers': [
                '完全缺失 mug 类别（0 帧）',
                '仅存单通道 semantic_mask，无独立 instance_id（虽单帧无同类多实例，但被遮挡切分后连通域会碎裂为多块）',
                '无 YCB 真实纹理样本，若仅用此 180 帧微调容易过拟合纯色几何体并损害对 YCB 纹理或真实 D435 图像的泛化',
            ],
            'reusable_parts': [
                '可作为 box / bottle / can 纯色仿真域补充种子或格式参考（需先补齐 mug 与 YCB 纹理资产，并保存真 instance_id 掩膜）',
            ],
        },
    }


def _aggregate_metrics(rows: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    """按数据集、类别、全任务集/共同支持集、多视角场景级恢复率汇总指标。"""
    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {'n_frames': 0}
        status_counts: dict[str, int] = {}
        for r in subset:
            st = r['match_status']
            status_counts[st] = status_counts.get(st, 0) + 1
        det = [r for r in subset if r['target_found']]
        supported = [r for r in subset if r['match_status'] != 'unsupported_category']
        ious_all = [r['mask_iou'] for r in subset]
        ious_det = [r['mask_iou'] for r in det]
        precs_det = [r['mask_precision'] for r in det]
        recs_det = [r['mask_recall'] for r in det]
        nb_det = [r['neighbor_overlap_ratio'] for r in det if r['ref_obstacle_px'] > 0]
        ms_list = [r['inference_ms'] for r in subset]
        return {
            'n_frames': n,
            'n_supported_frames': len(supported),
            'n_unsupported_frames': n - len(supported),
            'n_detected': len(det),
            'detection_rate_all_frames': round(len(det) / n, 4),
            'detection_rate_supported_frames': round(len(det) / len(supported), 4) if supported else None,
            'status_counts': status_counts,
            'mean_iou_all_frames': round(float(np.mean(ious_all)), 4),
            'mean_iou_detected_only': round(float(np.mean(ious_det)), 4) if ious_det else None,
            'mean_precision_detected_only': round(float(np.mean(precs_det)), 4) if precs_det else None,
            'mean_recall_detected_only': round(float(np.mean(recs_det)), 4) if recs_det else None,
            'mean_neighbor_overlap_ratio_when_neighbor_present': round(float(np.mean(nb_det)), 4) if nb_det else None,
            'mean_inference_ms': round(float(np.mean(ms_list)), 2),
            'max_peak_vram_mb': round(max(r['peak_vram_mb'] for r in subset), 2),
        }

    # 按场景多视角汇总（明确区分两视角全失败 vs 切视角恢复）
    by_scene: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_scene.setdefault((r['dataset'], r['case_id']), []).append(r)
    scene_rows = []
    n_all_det = 0
    n_view_rec = 0
    n_all_fail = 0
    n_unsup_scene = 0
    for (ds, cid), srows in sorted(by_scene.items()):
        n_v = len(srows)
        n_d = sum(1 for r in srows if r['target_found'])
        all_unsup = all(r['match_status'] == 'unsupported_category' for r in srows)
        if all_unsup:
            outcome = 'unsupported_category'
            n_unsup_scene += 1
        elif n_d == n_v:
            outcome = 'all_views_detected'
            n_all_det += 1
        elif n_d > 0:
            outcome = 'view_switch_recovered'
            n_view_rec += 1
        else:
            outcome = 'all_views_failed'
            n_all_fail += 1
        scene_rows.append({
            'dataset': ds,
            'case_id': cid,
            'target_class': srows[0]['target_class'],
            'asset_appearance': srows[0]['asset_appearance'],
            'n_views': n_v,
            'n_views_detected': n_d,
            'scene_outcome': outcome,
            'per_view_statuses': {r['view_name']: r['match_status'] for r in srows},
            'per_view_ious': {r['view_name']: r['mask_iou'] for r in srows},
        })

    # 共同支持集定义：strict 模式下为 bottle；broad 模式下为 bottle + mug
    common_classes = ('bottle',) if mode == 'strict' else ('bottle', 'mug')

    return {
        'overall_all_37_dev_frames': _summarize(rows),
        'by_dataset': {
            ds: _summarize([r for r in rows if r['dataset'] == ds])
            for ds in ('obs_replay_v1', 'm2b1_obs_cache_17')
        },
        'by_target_class': {
            cls: _summarize([r for r in rows if r['target_class'] == cls])
            for cls in TASK_TARGET_CLASSES
        },
        'by_appearance': {
            app: _summarize([r for r in rows if r['asset_appearance'] == app])
            for app in ('ycb_textured', 'primitive_solid_color')
        },
        'common_supported_set': {
            'classes': list(common_classes),
            'metrics': _summarize([r for r in rows if r['target_class'] in common_classes]),
        },
        'scene_level_multiview_summary': {
            'total_scenes': len(scene_rows),
            'all_views_detected': n_all_det,
            'view_switch_recovered': n_view_rec,
            'all_views_failed': n_all_fail,
            'unsupported_category_scenes': n_unsup_scene,
            'scenes': scene_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15_rgbd_mapping 15A segmentation benchmark.')
    parser.add_argument('--out-dir', type=str, required=True, help='Timestamped root output directory for exp15.')
    parser.add_argument('--yoloe-weights', type=str, default=str(DEFAULT_YOLOE_WEIGHTS_PATH))
    parser.add_argument('--yolo26-weights', type=str, default=str(DEFAULT_YOLO26_WEIGHTS_PATH))
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--conf', type=float, default=DEFAULT_CONF_THRESH)
    parser.add_argument('--iou', type=float, default=DEFAULT_IOU_THRESH)
    parser.add_argument('--imgsz', type=int, default=DEFAULT_INFERENCE_IMGSZ)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    import torch

    out_15a = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15a',
        sentinel_files=('15a_full_results.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_15a.mkdir(parents=True, exist_ok=True)
    pred_mask_dir = out_15a / 'pred_masks'
    vis_dir = out_15a / 'visuals'

    # 1) 冻结并写入评测协议
    protocol = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'task_target_classes': list(TASK_TARGET_CLASSES),
        'input_contract': 'RGB + target_class only (zero GT mask, pose, size, or scene ID leakage)',
        'datasets_diagnostic_notice': (
            'obs_replay_v1 (20 frames) and m2b1_obs_cache_17 (17 frames) are offline development-diagnostic '
            'replay datasets reported separately; neither is an independent test set.'
        ),
        'inference_params': {
            'device': args.device,
            'imgsz': args.imgsz,
            'conf_thresh': args.conf,
            'iou_thresh': args.iou,
            'min_target_pixels': DEFAULT_MIN_TARGET_PIXELS,
            'synonym_dedup_iou': DEFAULT_SYNONYM_DEDUP_IOU,
        },
        'a1_yoloe_protocol': {
            'weights_path': str(Path(args.yoloe_weights).resolve()),
            'frozen_text_prompts': list(YOLOE_FROZEN_TEXT_PROMPTS),
            'strict_prompt_map': {k: list(v) for k, v in YOLOE_STRICT_PROMPT_MAP.items()},
            'broad_prompt_map': {k: list(v) for k, v in YOLOE_BROAD_PROMPT_MAP.items()},
        },
        'a2_yolo26_protocol': {
            'weights_path': str(Path(args.yolo26_weights).resolve()),
            'strict_coco_map': {k: list(v) for k, v in YOLO26_COCO_STRICT_MAP.items()},
            'broad_coco_map': {k: list(v) for k, v in YOLO26_COCO_BROAD_MAP.items()},
        },
    }
    (out_15a / '15a_protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    frames = _load_all_frames()
    print(f'[15A] Loaded {len(frames)} frames (obs_replay_v1={sum(f["dataset"]=="obs_replay_v1" for f in frames)}, '
          f'm2b1_obs_cache_17={sum(f["dataset"]=="m2b1_obs_cache_17" for f in frames)})')

    # 预先计算受控参考掩膜 3D 点云统计（离线评估对照基准，绝不送入分割网络）
    ref_3d_by_frame: dict[str, dict[str, Any]] = {}
    for fr in frames:
        ref_3d_by_frame[fr['frame_id']] = _extract_target_3d_metrics(
            mask=fr['ref_target_mask'],
            depth_m=fr['depth_m'],
            valid_depth=fr['valid_depth'],
            K=fr['K'],
            T_wo=fr['T_world_optical'],
            floor_z_m=fr['floor_z_m'],
            target_class=fr['target_class'],
        )

    all_results: dict[str, dict[str, Any]] = {}
    saved_vis_masks: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    # 2) 顺序评测 A1 (YOLOE) -> 清理显存 -> A2 (YOLO26-seg)
    for tag, ctor, wpath in (
        ('a1_yoloe', YOLOESegmenter, args.yoloe_weights),
        ('a2_yolo26', YOLO26SegSegmenter, args.yolo26_weights),
    ):
        print(f'[15A] Initializing {tag} from {wpath} on {args.device} ...')
        seg = ctor(
            weights_path=wpath,
            device=args.device,
            imgsz=args.imgsz,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
        )
        # 1 次预热避免首帧 CUDA JIT 抖动污染耗时
        _ = seg.predict_instances(frames[0]['rgb'])

        rows_by_mode: dict[str, list[dict[str, Any]]] = {'strict': [], 'broad': []}
        neg_controls: dict[str, list[dict[str, Any]]] = {'strict': [], 'broad': []}
        model_info: dict[str, Any] = {}

        for fr in frames:
            fid = fr['frame_id']
            h, w = fr['rgb'].shape[:2]
            instances, infer_meta = seg.predict_instances(fr['rgb'])
            if not model_info:
                model_info = {
                    k: infer_meta.get(k)
                    for k in (
                        'backend', 'model_file', 'weights_path', 'weights_sha256',
                        'ultralytics_version', 'torch_version', 'device', 'imgsz',
                        'conf_thresh', 'iou_thresh', 'text_prompts', 'prompt_encoding_api',
                        'vocabulary_size', 'strict_supported_classes', 'broad_supported_classes',
                    )
                    if k in infer_meta
                }

            for mode in ('strict', 'broad'):
                res = seg.match_target_from_instances(
                    image_hw=(h, w),
                    target_class=fr['target_class'],
                    instances=instances,
                    infer_meta=infer_meta,
                    match_mode=mode,
                    depth_m=fr['depth_m'],
                    valid_depth=fr['valid_depth'],
                )
                mm = _mask_metrics(res.target_mask, fr['ref_target_mask'], fr['ref_obstacle_mask'])
                pred_3d = _extract_target_3d_metrics(
                    mask=res.target_mask,
                    depth_m=fr['depth_m'],
                    valid_depth=fr['valid_depth'],
                    K=fr['K'],
                    T_wo=fr['T_world_optical'],
                    floor_z_m=fr['floor_z_m'],
                    target_class=fr['target_class'],
                ) if res.target_found else {'valid_3d_points': 0, 'center_w': None, 'fitted_width_m': None, 'fit_valid': False}
                ref_3d = ref_3d_by_frame[fid]
                center_diff_mm = None
                width_diff_mm = None
                if pred_3d['center_w'] is not None and ref_3d['center_w'] is not None:
                    center_diff_mm = round(
                        float(np.linalg.norm(np.array(pred_3d['center_w']) - np.array(ref_3d['center_w']))) * 1000.0,
                        2,
                    )
                if pred_3d['fitted_width_m'] is not None and ref_3d['fitted_width_m'] is not None:
                    width_diff_mm = round((pred_3d['fitted_width_m'] - ref_3d['fitted_width_m']) * 1000.0, 2)

                row = {
                    'frame_id': fid,
                    'dataset': fr['dataset'],
                    'case_id': fr['case_id'],
                    'view_name': fr['view_name'],
                    'source_file': fr['source_file'],
                    'target_class': fr['target_class'],
                    'target_asset_name': fr['target_asset_name'],
                    'asset_appearance': fr['asset_appearance'],
                    'match_mode': mode,
                    'match_status': res.segmentation_metadata['match_status'],
                    'not_found_reason': res.segmentation_metadata['not_found_reason'],
                    'target_found': bool(res.target_found),
                    'target_confidence': float(res.target_confidence),
                    'n_total_detections': int(res.segmentation_metadata['n_total_detections']),
                    'n_raw_matched': int(res.segmentation_metadata['n_raw_matched']),
                    'n_dedup_matched': int(res.segmentation_metadata['n_dedup_matched']),
                    'obstacle_preserved_px': int(res.obstacle_mask.sum()),
                    'inference_ms': float(res.segmentation_metadata['inference_ms']),
                    'peak_vram_mb': float(res.segmentation_metadata['peak_vram_mb']),
                    'selected_instance': res.segmentation_metadata['selected_instance'],
                    'all_instances': res.segmentation_metadata['all_instances'],
                    **mm,
                    'pointcloud_3d': {
                        'pred_valid_points': pred_3d['valid_3d_points'],
                        'ref_valid_points': ref_3d['valid_3d_points'],
                        'pred_center_w': pred_3d['center_w'],
                        'ref_center_w': ref_3d['center_w'],
                        'center_diff_mm': center_diff_mm,
                        'pred_fitted_width_mm': round(pred_3d['fitted_width_m'] * 1000.0, 2) if pred_3d['fitted_width_m'] is not None else None,
                        'ref_fitted_width_mm': round(ref_3d['fitted_width_m'] * 1000.0, 2) if ref_3d['fitted_width_m'] is not None else None,
                        'width_diff_mm': width_diff_mm,
                    },
                }
                rows_by_mode[mode].append(row)

                # 保存预测掩膜供 15C 直接使用（严禁任何真值回退）
                m_out = pred_mask_dir / f'{tag}_{mode}' / f'{fid}.npz'
                m_out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    m_out,
                    target_mask=res.target_mask.astype(bool),
                    obstacle_mask=res.obstacle_mask.astype(bool),
                    meta_json=np.array(json.dumps({
                        'frame_id': fid,
                        'backend': tag,
                        'match_mode': mode,
                        'match_status': row['match_status'],
                        'target_found': row['target_found'],
                        'target_confidence': row['target_confidence'],
                        'not_found_reason': row['not_found_reason'],
                        'model_file': model_info.get('model_file'),
                        'weights_sha256': model_info.get('weights_sha256'),
                        'ultralytics_version': model_info.get('ultralytics_version'),
                        'source_file': fr['source_file'],
                    }, ensure_ascii=False)),
                )
                if mode == 'broad':
                    saved_vis_masks.setdefault(fid, {})[tag] = (res.target_mask.copy(), res.obstacle_mask.copy())

                # 负对照缺席查询（仅在独立核实确实不含查询类别的帧上统计）
                for abs_cls in fr['confirmed_absent_classes']:
                    neg_res = seg.match_target_from_instances(
                        image_hw=(h, w),
                        target_class=abs_cls,
                        instances=instances,
                        infer_meta=infer_meta,
                        match_mode=mode,
                        depth_m=fr['depth_m'],
                        valid_depth=fr['valid_depth'],
                    )
                    neg_controls[mode].append({
                        'frame_id': fid,
                        'dataset': fr['dataset'],
                        'case_id': fr['case_id'],
                        'view_name': fr['view_name'],
                        'actual_target_class': fr['target_class'],
                        'queried_absent_class': abs_cls,
                        'absence_verification_basis': fr['absence_verification_basis'],
                        'match_status': neg_res.segmentation_metadata['match_status'],
                        'false_positive_triggered': bool(
                            neg_res.target_found or neg_res.segmentation_metadata['match_status'] == 'multi_instance_ambiguous'
                        ),
                        'fp_confidence': float(neg_res.target_confidence),
                        'n_dedup_matched': int(neg_res.segmentation_metadata['n_dedup_matched']),
                    })

        # 汇总负对照误检统计（区分受支持查询 vs 不支持查询）
        neg_summary: dict[str, Any] = {}
        for mode in ('strict', 'broad'):
            nlist = neg_controls[mode]
            sup_q = [x for x in nlist if x['match_status'] != 'unsupported_category']
            fp_q = [x for x in sup_q if x['false_positive_triggered']]
            neg_summary[mode] = {
                'total_negative_queries': len(nlist),
                'supported_negative_queries': len(sup_q),
                'unsupported_negative_queries': len(nlist) - len(sup_q),
                'false_positives_on_supported_queries': len(fp_q),
                'false_positive_rate_supported': round(len(fp_q) / len(sup_q), 5) if sup_q else None,
                'fp_examples': fp_q[:20],
            }

        all_results[tag] = {
            'model_info': model_info,
            'summary_strict': _aggregate_metrics(rows_by_mode['strict'], mode='strict'),
            'summary_broad': _aggregate_metrics(rows_by_mode['broad'], mode='broad'),
            'negative_control_summary': neg_summary,
            'per_frame_strict': rows_by_mode['strict'],
            'per_frame_broad': rows_by_mode['broad'],
            'negative_control_records_strict': neg_controls['strict'],
            'negative_control_records_broad': neg_controls['broad'],
        }

        print(f'[15A] {tag} DONE | strict det={all_results[tag]["summary_strict"]["overall_all_37_dev_frames"]["n_detected"]}/37 '
              f'| broad det={all_results[tag]["summary_broad"]["overall_all_37_dev_frames"]["n_detected"]}/37')
        del seg
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3) 生成关键与失败帧四联可视化叠加图
    a1_s_map = {r['frame_id']: r for r in all_results['a1_yoloe']['per_frame_strict']}
    a1_b_map = {r['frame_id']: r for r in all_results['a1_yoloe']['per_frame_broad']}
    a2_s_map = {r['frame_id']: r for r in all_results['a2_yolo26']['per_frame_strict']}
    a2_b_map = {r['frame_id']: r for r in all_results['a2_yolo26']['per_frame_broad']}

    vis_saved: list[str] = []
    key_cases = {
        'C02_shelf_simple_box',
        'C04_shelf_pudding_long_x',
        'C06_shelf_mug_handle_side',
        'C09_shelf_pudding_sight_neighbor',
        'C10_shelf_pudding_corridor_neighbor',
    }
    for fr in frames:
        fid = fr['frame_id']
        a1s, a1b = a1_s_map[fid], a1_b_map[fid]
        a2s, a2b = a2_s_map[fid], a2_b_map[fid]
        is_failure = (not a1b['target_found']) or (a1b['mask_iou'] < 0.5) or (a2b['match_status'] == 'not_detected')
        is_key = (
            fr['case_id'] in key_cases
            or any(k in fr['view_name'] for k in ('occ_bottle', 'occ_box', 'shf_bottle_S_front_high', 'tbl_can_V_high_front', 'tbl_box20_V_high_front'))
        )
        if is_failure or is_key:
            a1_t, a1_o = saved_vis_masks[fid]['a1_yoloe']
            a2_t, a2_o = saved_vis_masks[fid]['a2_yolo26']
            vpath = vis_dir / f'{fid}.png'
            _save_four_panel_overlay(
                out_path=vpath,
                frame=fr,
                a1_strict=a1s,
                a1_broad=a1b,
                a2_strict=a2s,
                a2_broad=a2b,
                a1_tmask=a1_t,
                a1_omask=a1_o,
                a2_tmask=a2_t,
                a2_omask=a2_o,
            )
            vis_saved.append(str(vpath.relative_to(Path(args.out_dir).resolve())))

    # 4) 重点目标 3D 点云对比摘要（明确含 C02、C06、C10 及 bottle、can 示例）
    highlight_ids = [
        fr['frame_id'] for fr in frames
        if fr['case_id'] in ('C02_shelf_simple_box', 'C06_shelf_mug_handle_side', 'C10_shelf_pudding_corridor_neighbor')
        or fr['view_name'] in ('shf_bottle_S_front_high', 'occ_bottle_V_occ_front', 'tbl_can_V_high_front', 'tbl_can_V_low_front')
    ]
    pc_highlights = []
    for fid in highlight_ids:
        pc_highlights.append({
            'frame_id': fid,
            'a1_yoloe_strict': {
                'status': a1_s_map[fid]['match_status'],
                'iou': a1_s_map[fid]['mask_iou'],
                **a1_s_map[fid]['pointcloud_3d'],
            },
            'a1_yoloe_broad': {
                'status': a1_b_map[fid]['match_status'],
                'iou': a1_b_map[fid]['mask_iou'],
                **a1_b_map[fid]['pointcloud_3d'],
            },
            'a2_yolo26_broad': {
                'status': a2_b_map[fid]['match_status'],
                'iou': a2_b_map[fid]['mask_iou'],
                **a2_b_map[fid]['pointcloud_3d'],
            },
        })

    # 5) 审计 m2b3_synth_dataset (180 帧)
    m2b3_audit = _audit_m2b3_synth_dataset()
    (out_15a / '15a_m2b3_synth_audit.json').write_text(
        json.dumps(m2b3_audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )

    # 6) 保存完整原始评测与轻量汇总
    (out_15a / '15a_full_results.json').write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    compact_summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'a1_yoloe': {
            'model_info': all_results['a1_yoloe']['model_info'],
            'summary_strict': all_results['a1_yoloe']['summary_strict'],
            'summary_broad': all_results['a1_yoloe']['summary_broad'],
            'negative_control_summary': all_results['a1_yoloe']['negative_control_summary'],
        },
        'a2_yolo26': {
            'model_info': all_results['a2_yolo26']['model_info'],
            'summary_strict': all_results['a2_yolo26']['summary_strict'],
            'summary_broad': all_results['a2_yolo26']['summary_broad'],
            'negative_control_summary': all_results['a2_yolo26']['negative_control_summary'],
        },
        'pointcloud_3d_highlights': pc_highlights,
        'visual_overlays_saved': vis_saved,
        'm2b3_synth_audit_summary': m2b3_audit['reuse_assessment'],
    }
    (out_15a / '15a_summary.json').write_text(
        json.dumps(compact_summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(f'[15A] All outputs saved to {out_15a} ({len(vis_saved)} visual overlays).')


if __name__ == '__main__':
    main()
