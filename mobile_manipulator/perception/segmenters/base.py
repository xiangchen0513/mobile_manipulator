"""15A 统一实例分割基础数据结构、冻结类别词表/别名协议与多实例歧义处理。

设计原则：
1. 轻量可导入：仅依赖 Python 标准库与 NumPy，零 torch / ultralytics 导入开销；
2. 冻结协议：在推理前显式固定任务类别、YOLOE 英文文本提示、YOLO26-seg COCO 词表映射、
   严格/宽类匹配规则与同物体同义提示去重阈值，严禁事后按场景调参或按真值挑实例；
3. 清晰状态分流：明确区分 unsupported_category / not_detected / multi_instance_ambiguous /
   no_valid_depth / detected_single，绝不把类别不支持或同类多实例歧义混作普通成功或失败。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mobile_manipulator.perception.rgbd import backproject, transform_points

# ---------------------------------------------------------------------------
# 1. 冻结的 15A 类别词表与映射协议（运行前固定，禁止事后按单幕改写）
# ---------------------------------------------------------------------------

TASK_TARGET_CLASSES: tuple[str, ...] = ('box', 'bottle', 'can', 'mug')

# A1: YOLOE 文本提示固定词表（全场景统一输入，不泄露场景编号或目标存在性）
YOLOE_FROZEN_TEXT_PROMPTS: tuple[str, ...] = (
    'box',
    'cardboard box',
    'bottle',
    'can',
    'soda can',
    'mug',
    'cup',
    'barrier',
)

# YOLOE 严格类别匹配表（每个任务类仅匹配对应英文同义词）
YOLOE_STRICT_PROMPT_MAP: dict[str, tuple[str, ...]] = {
    'box': ('box', 'cardboard box'),
    'bottle': ('bottle',),
    'can': ('can', 'soda can'),
    'mug': ('mug',),
    'barrier': ('barrier',),
}

# YOLOE 预声明宽类匹配表（额外声明 cup -> mug）
YOLOE_BROAD_PROMPT_MAP: dict[str, tuple[str, ...]] = {
    'box': ('box', 'cardboard box'),
    'bottle': ('bottle',),
    'can': ('can', 'soda can'),
    'mug': ('mug', 'cup'),
    'barrier': ('barrier',),
}

# A2: YOLO26-seg 固定 COCO 80 类映射表
# COCO 80 类包含 bottle(39)、cup(41)，缺通用 box、can 与带把 mug。
YOLO26_COCO_STRICT_MAP: dict[str, tuple[str, ...]] = {
    'bottle': ('bottle',),
}

YOLO26_COCO_BROAD_MAP: dict[str, tuple[str, ...]] = {
    'bottle': ('bottle',),
    'mug': ('cup',),  # 预声明宽类映射：COCO cup -> mug（不能等同严格 mug）
}

DEFAULT_INFERENCE_IMGSZ: int = 640
DEFAULT_CONF_THRESH: float = 0.25
DEFAULT_IOU_THRESH: float = 0.45
DEFAULT_MIN_TARGET_PIXELS: int = 80
DEFAULT_SYNONYM_DEDUP_IOU: float = 0.65

MATCH_STATUS_VALUES: tuple[str, ...] = (
    'detected_single',
    'not_detected',
    'unsupported_category',
    'multi_instance_ambiguous',
    'no_valid_depth',
)


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class InstanceDetection:
    """单个 2D 实例分割预测记录（保留原始类名、置信度、框与布尔掩膜）。"""
    instance_idx: int
    raw_class_id: int
    raw_class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: np.ndarray  # (H, W) bool
    pixel_count: int
    matched_strict: bool = False
    matched_broad: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            'instance_idx': int(self.instance_idx),
            'raw_class_id': int(self.raw_class_id),
            'raw_class_name': str(self.raw_class_name),
            'confidence': round(float(self.confidence), 5),
            'bbox_xyxy': [round(float(v), 2) for v in self.bbox_xyxy],
            'pixel_count': int(self.pixel_count),
            'matched_strict': bool(self.matched_strict),
            'matched_broad': bool(self.matched_broad),
        }


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    inter = int((a & b).sum())
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def deduplicate_overlapping_instances(
    detections: Sequence[InstanceDetection],
    *,
    iou_thresh: float = DEFAULT_SYNONYM_DEDUP_IOU,
) -> list[InstanceDetection]:
    """合并同一物理物体被多个同义提示重复检出的高重叠掩膜（按置信度降序保留最高分）。

    空间分离的同类多实例（掩膜 IoU < iou_thresh）必须完整保留，由上游标为 multi_instance_ambiguous。
    """
    ordered = sorted(detections, key=lambda d: (-float(d.confidence), -int(d.pixel_count)))
    kept: list[InstanceDetection] = []
    for det in ordered:
        if any(compute_mask_iou(det.mask, prev.mask) >= float(iou_thresh) for prev in kept):
            continue
        kept.append(det)
    return kept


def resolve_target_and_obstacle_masks(
    *,
    image_hw: tuple[int, int],
    target_class: str,
    detections: Sequence[InstanceDetection],
    strict_allowed_names: Sequence[str],
    broad_allowed_names: Sequence[str],
    match_mode: str = 'strict',
    min_target_pixels: int = DEFAULT_MIN_TARGET_PIXELS,
    synonym_dedup_iou: float = DEFAULT_SYNONYM_DEDUP_IOU,
    depth_m: np.ndarray | None = None,
    valid_depth: np.ndarray | None = None,
    depth_min_m: float = 0.05,
    depth_max_m: float = 3.0,
    min_valid_depth_pixels: int = 1,
) -> dict[str, Any]:
    """根据冻结映射表将实例列表解析为 target_mask / obstacle_mask 及明确状态码。

    关键安全约束：
    - 若目标类别在当前 match_mode 下不在支持词表内：标 `unsupported_category`，但仍保留所有
      已检出前景物体作为 obstacle_mask；
    - 若同义去重后仍存在 >= 2 个空间分离的匹配实例：标 `multi_instance_ambiguous`，设
      `target_found = False` 且 `target_mask` 置空（待确认），绝不按真值或任意猜测选一个；
      未确认实例与其余前景物体均保留为 obstacle_mask；
    - 若提供 depth_m（及可选 valid_depth），必须对 valid_depth、有限值与有效深度量程求交；
      单匹配实例在目标掩膜内有效深度像素不足时标 `no_valid_depth`，且将存疑实例保留至 obstacle_mask，
      不得放行或移除障碍。
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    mode = str(match_mode).strip().lower()
    if mode not in ('strict', 'broad'):
        raise ValueError(f"match_mode must be 'strict' or 'broad', got {match_mode!r}")

    if depth_m is not None:
        d_chk = np.asarray(depth_m)
        if d_chk.shape != (h, w):
            raise ValueError(f'depth_m shape {d_chk.shape} != expected image_hw {(h, w)}')
    if valid_depth is not None:
        vd_chk = np.asarray(valid_depth)
        if vd_chk.shape != (h, w):
            raise ValueError(f'valid_depth shape {vd_chk.shape} != expected image_hw {(h, w)}')

    strict_set = {str(s).strip().lower() for s in strict_allowed_names}
    broad_set = {str(s).strip().lower() for s in broad_allowed_names}
    active_set = strict_set if mode == 'strict' else broad_set

    # 先校验掩膜形状并标注每条原始检测是否命中 strict / broad
    annotated: list[InstanceDetection] = []
    for det in detections:
        if np.asarray(det.mask).shape != (h, w):
            raise ValueError(
                f'InstanceDetection mask shape {np.asarray(det.mask).shape} != expected image_hw {(h, w)}'
            )
        rname = det.raw_class_name.strip().lower()
        det.matched_strict = rname in strict_set
        det.matched_broad = rname in broad_set
        annotated.append(det)

    # 非目标前景实例（无论目标是否检出/支持，均保留为障碍提示）
    raw_matched = [d for d in annotated if (d.matched_strict if mode == 'strict' else d.matched_broad)]
    non_matched = [d for d in annotated if d not in raw_matched]

    obstacle_mask = np.zeros((h, w), dtype=bool)
    for d in non_matched:
        if d.pixel_count >= 20:
            obstacle_mask |= d.mask

    target_mask = np.zeros((h, w), dtype=bool)
    target_conf = 0.0
    target_found = False
    selected_instance: InstanceDetection | None = None

    depth_valid_count: int | None = None
    if len(active_set) == 0:
        status = 'unsupported_category'
        not_found_reason = f'unsupported_category({target_class!r},mode={mode})'
        dedup_matched: list[InstanceDetection] = []
    else:
        valid_size_matched = [d for d in raw_matched if int(d.pixel_count) >= int(min_target_pixels)]
        dedup_matched = deduplicate_overlapping_instances(valid_size_matched, iou_thresh=synonym_dedup_iou)

        if len(dedup_matched) == 0:
            status = 'not_detected'
            if len(raw_matched) > 0:
                max_px = max(int(d.pixel_count) for d in raw_matched)
                not_found_reason = f'below_min_pixels({max_px}<{min_target_pixels})'
            else:
                not_found_reason = f'no_matching_instance({target_class!r},mode={mode})'
        elif len(dedup_matched) > 1:
            # 同类多实例歧义：保留全部候选掩膜信息，但不静默拍板，target_found 保持 False
            status = 'multi_instance_ambiguous'
            not_found_reason = f'multi_instance_ambiguous(n={len(dedup_matched)})'
            # 将未确认的多个同类实例也并入障碍保守保护，避免规划误穿
            for d in dedup_matched:
                obstacle_mask |= d.mask
        else:
            cand = dedup_matched[0]
            # 若调用方提供深度或有效位，必须对有限值、有效量程与 valid_depth 严格求交
            if depth_m is not None:
                d_arr = np.asarray(depth_m, dtype=np.float32)
                vd = np.isfinite(d_arr) & (d_arr >= float(depth_min_m)) & (d_arr <= float(depth_max_m))
                if valid_depth is not None:
                    vd &= np.asarray(valid_depth, dtype=bool)
                depth_valid_count = int((cand.mask & vd).sum())
            elif valid_depth is not None:
                vd = np.asarray(valid_depth, dtype=bool)
                depth_valid_count = int((cand.mask & vd).sum())

            min_vd_req = max(1, int(min_valid_depth_pixels))
            if depth_valid_count is not None and depth_valid_count < min_vd_req:
                status = 'no_valid_depth'
                not_found_reason = f'insufficient_valid_depth_in_mask({depth_valid_count}<{min_vd_req})'
                selected_instance = cand
                # 深度无效的存疑实例不得从障碍保护中移除
                obstacle_mask |= cand.mask
            else:
                status = 'detected_single'
                not_found_reason = ''
                target_found = True
                target_mask = cand.mask.copy()
                target_conf = float(cand.confidence)
                selected_instance = cand
                # 目标掩膜与障碍掩膜互斥
                obstacle_mask &= (~target_mask)

    return {
        'target_mask': target_mask,
        'obstacle_mask': obstacle_mask,
        'target_class': str(target_class),
        'target_confidence': round(float(target_conf), 5),
        'target_found': bool(target_found),
        'match_status': status,
        'not_found_reason': not_found_reason,
        'match_mode': mode,
        'active_allowed_names': sorted(active_set),
        'strict_supported': len(strict_set) > 0,
        'broad_supported': len(broad_set) > 0,
        'n_total_detections': len(annotated),
        'n_raw_matched': len(raw_matched),
        'n_dedup_matched': len(dedup_matched),
        'valid_depth_pixels_in_target': depth_valid_count,
        'selected_instance': selected_instance.to_summary_dict() if selected_instance is not None else None,
        'matched_instances': [d.to_summary_dict() for d in dedup_matched],
        'all_instances': [d.to_summary_dict() for d in annotated],
    }


_FORBIDDEN_BACKEND_TOKENS: tuple[str, ...] = (
    'oracle',
    'ground_truth',
    'gt_mask',
    'sim_gt',
)


def compute_array_sha256(arr: np.ndarray) -> str:
    """计算任意 NumPy 数组的形状+数据类型+内容确定性 SHA-256 摘要。"""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f'{a.shape}|{a.dtype.str}|'.encode('utf-8'))
    h.update(a.tobytes())
    return h.hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _is_forbidden_backend(backend: str | None) -> bool:
    if backend is None:
        return False
    b = str(backend).strip().lower()
    if not b:
        return False
    return any(tok in b for tok in _FORBIDDEN_BACKEND_TOKENS)


def evaluate_perception_candidate_gate(
    *,
    target_found: bool,
    match_status: str,
    target_3d_points: int,
    min_target_3d_points: int = 30,
    n_dedup_matched: int | None = None,
    pred_target_mask: np.ndarray | None = None,
    depth_m: np.ndarray | None = None,
    valid_depth: np.ndarray | None = None,
    depth_min_m: float = 0.05,
    depth_max_m: float = 3.0,
    expected_image_hw: tuple[int, int] | None = None,
    pred_frame_id: str | None = None,
    expected_frame_id: str | None = None,
    pred_target_class: str | None = None,
    expected_target_class: str | None = None,
    pred_match_mode: str | None = None,
    expected_match_mode: str | None = None,
    backend: str | None = None,
    require_complete_evidence: bool = True,
) -> dict[str, Any]:
    """感知输出进入候选生成与环境建图排除前的严格一致性闸门（绝不直接授权物理提交）。

    必须同时满足（默认 `require_complete_evidence=True`，缺失关键证据或来源一律拒绝）：
    1. 提供合法且非 oracle/真值回退的预测 `backend`；
    2. `match_status == 'detected_single'` 且 `target_found == True`（拒绝一切矛盾或非唯一状态）；
    3. `n_dedup_matched == 1`；
    4. 帧 ID、目标类别、匹配模式、图像/掩膜/深度/有效位形状均已提供且与当前请求严格一致；
    5. 掩膜非空且有效有限量程深度像素数 `>= min_target_3d_points`；
    6. 反投影有效目标 3D 点数 `>= min_target_3d_points`，且不大于掩膜内有效深度像素数。

    任何一项失败均禁止放行候选生成，并禁止从环境建图中移除存疑目标障碍；
    即使全部通过，也仅标记 `eligible_for_candidate_generation=True`，
    `eligible_for_physical_submission` 恒为 `False`（物理提交须经下游抓姿与规划审计）。
    """
    failed: list[str] = []
    status_str = str(match_status).strip()
    tf = bool(target_found)
    min_pts = max(1, int(min_target_3d_points))
    n_pts = int(target_3d_points)

    b_str = str(backend).strip() if backend is not None else ''
    if not b_str:
        if require_complete_evidence:
            failed.append('missing_backend')
    elif _is_forbidden_backend(b_str):
        failed.append(f'forbidden_oracle_backend({backend!r})')

    if status_str not in MATCH_STATUS_VALUES:
        failed.append(f'unknown_match_status({status_str!r})')
    elif status_str != 'detected_single':
        failed.append(f'non_single_status({status_str})')

    if not tf:
        failed.append('target_found_false')
    if tf and status_str != 'detected_single':
        failed.append(f'contradictory_target_found_true_with_status({status_str})')
    if (not tf) and status_str == 'detected_single':
        failed.append('contradictory_target_found_false_with_detected_single')

    if n_dedup_matched is None:
        if require_complete_evidence:
            failed.append('missing_n_dedup_matched')
    elif isinstance(n_dedup_matched, bool) or int(n_dedup_matched) != 1:
        failed.append(f'n_dedup_matched_not_one({n_dedup_matched!r})')

    pf_str = str(pred_frame_id).strip() if pred_frame_id is not None else ''
    ef_str = str(expected_frame_id).strip() if expected_frame_id is not None else ''
    if not ef_str:
        if require_complete_evidence:
            failed.append('missing_expected_frame_id')
    if not pf_str:
        if require_complete_evidence or ef_str:
            failed.append(f'missing_pred_frame_id(expected={expected_frame_id!r})')
    elif ef_str and pf_str != ef_str:
        failed.append(f'frame_id_mismatch(pred={pred_frame_id!r},expected={expected_frame_id!r})')

    p_cls = str(pred_target_class).strip().lower() if pred_target_class is not None else ''
    e_cls = str(expected_target_class).strip().lower() if expected_target_class is not None else ''
    if not e_cls:
        if require_complete_evidence:
            failed.append('missing_expected_target_class')
    if not p_cls:
        if require_complete_evidence or e_cls:
            failed.append(f'missing_pred_target_class(expected={expected_target_class!r})')
    elif e_cls and p_cls != e_cls:
        failed.append(f'target_class_mismatch(pred={pred_target_class!r},expected={expected_target_class!r})')

    pm = str(pred_match_mode).strip().lower() if pred_match_mode is not None else ''
    em = str(expected_match_mode).strip().lower() if expected_match_mode is not None else ''
    if not em:
        if require_complete_evidence:
            failed.append('missing_expected_match_mode')
    elif em not in ('strict', 'broad'):
        failed.append(f'invalid_expected_match_mode({expected_match_mode!r})')
    if not pm:
        if require_complete_evidence or em:
            failed.append(f'missing_pred_match_mode(expected={expected_match_mode!r})')
    elif pm not in ('strict', 'broad'):
        failed.append(f'invalid_pred_match_mode({pred_match_mode!r})')
    elif em and pm != em:
        failed.append(f'match_mode_mismatch(pred={pm!r},expected={expected_match_mode!r})')

    ref_hw: tuple[int, int] | None = None
    if expected_image_hw is not None:
        if len(expected_image_hw) != 2 or int(expected_image_hw[0]) <= 0 or int(expected_image_hw[1]) <= 0:
            failed.append(f'invalid_expected_image_hw({expected_image_hw!r})')
        else:
            ref_hw = (int(expected_image_hw[0]), int(expected_image_hw[1]))
    elif require_complete_evidence:
        failed.append('missing_expected_image_hw')

    mask_shape_ok = True
    mask_bool: np.ndarray | None = None
    if pred_target_mask is None:
        if require_complete_evidence:
            failed.append('missing_pred_target_mask')
            mask_shape_ok = False
    else:
        m_arr = np.asarray(pred_target_mask)
        if m_arr.ndim != 2:
            failed.append(f'pred_target_mask_not_2d(shape={m_arr.shape})')
            mask_shape_ok = False
        else:
            if ref_hw is None:
                ref_hw = (int(m_arr.shape[0]), int(m_arr.shape[1]))
            elif tuple(m_arr.shape) != ref_hw:
                failed.append(f'pred_target_mask_shape_mismatch({m_arr.shape}!={ref_hw})')
                mask_shape_ok = False
            mask_bool = m_arr.astype(bool)
            if int(mask_bool.sum()) <= 0:
                failed.append('pred_target_mask_empty')

    depth_shape_ok = True
    d_arr: np.ndarray | None = None
    if depth_m is None:
        if require_complete_evidence:
            failed.append('missing_depth_m')
            depth_shape_ok = False
    else:
        d_raw = np.asarray(depth_m)
        if d_raw.ndim != 2:
            failed.append(f'depth_m_not_2d(shape={d_raw.shape})')
            depth_shape_ok = False
        else:
            if ref_hw is None:
                ref_hw = (int(d_raw.shape[0]), int(d_raw.shape[1]))
            elif tuple(d_raw.shape) != ref_hw:
                failed.append(f'depth_m_shape_mismatch({d_raw.shape}!={ref_hw})')
                depth_shape_ok = False
            d_arr = d_raw.astype(np.float32)

    vd_shape_ok = True
    vd_arr: np.ndarray | None = None
    if valid_depth is None:
        if require_complete_evidence:
            failed.append('missing_valid_depth')
            vd_shape_ok = False
    else:
        v_raw = np.asarray(valid_depth)
        if v_raw.ndim != 2:
            failed.append(f'valid_depth_not_2d(shape={v_raw.shape})')
            vd_shape_ok = False
        else:
            if ref_hw is None:
                ref_hw = (int(v_raw.shape[0]), int(v_raw.shape[1]))
            elif tuple(v_raw.shape) != ref_hw:
                failed.append(f'valid_depth_shape_mismatch({v_raw.shape}!={ref_hw})')
                vd_shape_ok = False
            vd_arr = v_raw.astype(bool)

    valid_depth_in_mask: int | None = None
    if mask_bool is not None and mask_shape_ok:
        if d_arr is not None and depth_shape_ok:
            eff_vd = np.isfinite(d_arr) & (d_arr >= float(depth_min_m)) & (d_arr <= float(depth_max_m))
            if vd_arr is not None and vd_shape_ok:
                eff_vd &= vd_arr
            valid_depth_in_mask = int((mask_bool & eff_vd).sum())
            if valid_depth_in_mask < min_pts:
                failed.append(f'insufficient_valid_depth_in_mask({valid_depth_in_mask}<{min_pts})')
        elif vd_arr is not None and vd_shape_ok:
            valid_depth_in_mask = int((mask_bool & vd_arr).sum())
            if valid_depth_in_mask < min_pts:
                failed.append(f'insufficient_valid_depth_in_mask({valid_depth_in_mask}<{min_pts})')

    if n_pts < min_pts:
        failed.append(f'insufficient_target_3d_points({n_pts}<{min_pts})')
    if valid_depth_in_mask is not None and n_pts > valid_depth_in_mask:
        failed.append(f'target_3d_points_exceeds_valid_depth_in_mask({n_pts}>{valid_depth_in_mask})')

    ok = len(failed) == 0
    return {
        'eligible_for_candidate_generation': bool(ok),
        'allow_target_exclusion_from_env': bool(ok),
        'eligible_for_physical_submission': False,
        'gate_passed': bool(ok),
        'require_complete_evidence': bool(require_complete_evidence),
        'gate_reason': (
            'ok_perception_ready_for_candidate_generation_only'
            if ok else f'blocked:{";".join(failed)}'
        ),
        'failed_checks': failed,
        'valid_depth_pixels_in_mask': valid_depth_in_mask,
        'target_3d_points': n_pts,
        'min_target_3d_points': min_pts,
    }


def _check_raw_frame_trust(
    *,
    depth_m: np.ndarray | None,
    valid_depth: np.ndarray | None,
    K: np.ndarray | None,
    T_world_optical: np.ndarray | None,
) -> tuple[bool, list[str], tuple[int, int] | None]:
    """校验原始 RGB-D 帧几何/标定/形状自身是否可信（无 assert，失败即标不可信）。"""
    errs: list[str] = []
    hw: tuple[int, int] | None = None
    if depth_m is None:
        errs.append('raw_depth_missing')
    else:
        d = np.asarray(depth_m)
        if d.ndim != 2 or d.shape[0] <= 0 or d.shape[1] <= 0:
            errs.append(f'raw_depth_bad_shape({d.shape})')
        else:
            hw = (int(d.shape[0]), int(d.shape[1]))

    if valid_depth is None:
        errs.append('raw_valid_depth_missing')
    else:
        vd = np.asarray(valid_depth)
        if vd.ndim != 2:
            errs.append(f'raw_valid_depth_bad_shape({vd.shape})')
        elif hw is not None and tuple(vd.shape) != hw:
            errs.append(f'raw_valid_depth_shape_mismatch({vd.shape}!={hw})')

    if K is None:
        errs.append('raw_K_missing')
    else:
        k_arr = np.asarray(K, dtype=np.float64)
        if k_arr.shape != (3, 3) or not np.isfinite(k_arr).all():
            errs.append(f'raw_K_invalid(shape={k_arr.shape})')
        elif float(k_arr[0, 0]) <= 0.0 or float(k_arr[1, 1]) <= 0.0:
            errs.append(f'raw_K_nonpositive_focal(fx={k_arr[0,0]},fy={k_arr[1,1]})')

    if T_world_optical is None:
        errs.append('raw_T_world_optical_missing')
    else:
        t_arr = np.asarray(T_world_optical, dtype=np.float64)
        if t_arr.shape != (4, 4) or not np.isfinite(t_arr).all():
            errs.append(f'raw_T_world_optical_invalid(shape={t_arr.shape})')
        else:
            R = t_arr[:3, :3]
            orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
            det_r = float(np.linalg.det(R))
            bottom_err = float(np.max(np.abs(t_arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
            if orth_err > 1e-2 or abs(det_r - 1.0) > 1e-2 or bottom_err > 1e-4:
                errs.append(f'raw_T_world_optical_non_se3(orth={orth_err:.4f},det={det_r:.4f})')

    return len(errs) == 0, errs, hw


def compute_frame_perception_fingerprints(
    *,
    expected_frame_id: str,
    expected_target_class: str,
    expected_match_mode: str,
    depth_m: np.ndarray | None,
    valid_depth: np.ndarray | None,
    K: np.ndarray | None,
    T_world_optical: np.ndarray | None,
    pred_target_mask: np.ndarray | None,
    pred_meta: Mapping[str, Any] | None,
    aux_record: Mapping[str, Any] | None,
    depth_min_m: float,
    depth_max_m: float,
    z_min_w: float | None,
    z_max_w: float | None,
    min_target_3d_points: int,
    allow_target_exclusion_from_env: bool,
    allow_env_depth_integration: bool,
    target_3d_points: int,
    exclude_mask: np.ndarray | None,
    robot_confirmed_mask: np.ndarray | None = None,
    robot_ambiguous_mask: np.ndarray | None = None,
    robot_filter_summary: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """为单帧原始输入、预测产物与最终逐帧判定生成不可伪造的 SHA-256 绑定指纹。"""
    raw_obj = {
        'expected_frame_id': str(expected_frame_id),
        'depth_sha256': compute_array_sha256(np.asarray(depth_m, dtype=np.float32)) if depth_m is not None else None,
        'valid_depth_sha256': compute_array_sha256(np.asarray(valid_depth, dtype=bool)) if valid_depth is not None else None,
        'K_sha256': compute_array_sha256(np.asarray(K, dtype=np.float64)) if K is not None else None,
        'T_wo_sha256': compute_array_sha256(np.asarray(T_world_optical, dtype=np.float64)) if T_world_optical is not None else None,
    }
    raw_sha = _canonical_json_sha256(raw_obj)

    pred_meta_clean = dict(pred_meta) if isinstance(pred_meta, Mapping) else None
    aux_clean = None
    if isinstance(aux_record, Mapping):
        aux_clean = {
            k: aux_record.get(k)
            for k in ('frame_id', 'target_class', 'match_mode', 'match_status', 'target_found', 'n_dedup_matched', 'backend')
            if k in aux_record
        }
    pred_obj = {
        'pred_target_mask_sha256': (
            compute_array_sha256(np.asarray(pred_target_mask, dtype=bool))
            if pred_target_mask is not None else None
        ),
        'pred_meta': pred_meta_clean,
        'aux_record': aux_clean,
    }
    pred_sha = _canonical_json_sha256(pred_obj)

    excl_sha = (
        compute_array_sha256(np.asarray(exclude_mask, dtype=bool))
        if exclude_mask is not None else 'NONE'
    )
    has_robot_filter = (
        robot_confirmed_mask is not None
        or robot_ambiguous_mask is not None
        or robot_filter_summary is not None
    )
    bind_obj = {
        'schema': 'exp16_frame_perception_binding_v2' if has_robot_filter else 'exp15h_frame_perception_binding_v1',
        'expected_frame_id': str(expected_frame_id),
        'expected_target_class': str(expected_target_class).strip().lower(),
        'expected_match_mode': str(expected_match_mode).strip().lower(),
        'raw_frame_sha256': raw_sha,
        'pred_artifact_sha256': pred_sha,
        'depth_min_m': round(float(depth_min_m), 6),
        'depth_max_m': round(float(depth_max_m), 6),
        'z_min_w': round(float(z_min_w), 6) if z_min_w is not None else None,
        'z_max_w': round(float(z_max_w), 6) if z_max_w is not None else None,
        'min_target_3d_points': int(min_target_3d_points),
        'allow_target_exclusion_from_env': bool(allow_target_exclusion_from_env),
        'allow_env_depth_integration': bool(allow_env_depth_integration),
        'target_3d_points': int(target_3d_points),
        'exclude_mask_sha256': excl_sha,
    }
    out_fp = {
        'raw_frame_sha256': raw_sha,
        'pred_artifact_sha256': pred_sha,
        'exclude_mask_sha256': excl_sha,
    }
    if has_robot_filter:
        rc_sha = (
            compute_array_sha256(np.asarray(robot_confirmed_mask, dtype=bool))
            if robot_confirmed_mask is not None else 'NONE'
        )
        ra_sha = (
            compute_array_sha256(np.asarray(robot_ambiguous_mask, dtype=bool))
            if robot_ambiguous_mask is not None else 'NONE'
        )
        rf_meta = None
        if isinstance(robot_filter_summary, Mapping):
            rf_meta = {
                'schema': robot_filter_summary.get('schema'),
                'depth_convention': robot_filter_summary.get('depth_convention'),
                'gripper_capture_state': robot_filter_summary.get('gripper_capture_state'),
                'pose_sync_ok': (robot_filter_summary.get('pose_sync') or {}).get('pose_sync_ok'),
                'sync_fallback_mode': robot_filter_summary.get('sync_fallback_mode'),
                'n_confirmed_robot_pixels': robot_filter_summary.get('n_confirmed_robot_pixels'),
                'n_ambiguous_robot_pixels': robot_filter_summary.get('n_ambiguous_robot_pixels'),
                'target_robot_conflict_pixels': robot_filter_summary.get('target_robot_conflict_pixels'),
                'target_conflict_reject': robot_filter_summary.get('target_conflict_reject'),
            }
        bind_obj['robot_confirmed_mask_sha256'] = rc_sha
        bind_obj['robot_ambiguous_mask_sha256'] = ra_sha
        bind_obj['robot_filter_meta'] = rf_meta
        out_fp['robot_confirmed_mask_sha256'] = rc_sha
        out_fp['robot_ambiguous_mask_sha256'] = ra_sha
    out_fp['binding_sha256'] = _canonical_json_sha256(bind_obj)
    return out_fp


def validate_and_bind_frame_perception(
    *,
    expected_frame_id: str,
    expected_target_class: str,
    expected_match_mode: str,
    depth_m: np.ndarray | None,
    valid_depth: np.ndarray | None,
    K: np.ndarray | None,
    T_world_optical: np.ndarray | None,
    pred_target_mask: np.ndarray | None,
    pred_meta: Mapping[str, Any] | None,
    aux_record: Mapping[str, Any] | None = None,
    expected_source_file: str | None = None,
    pred_file_path: str | Path | None = None,
    depth_min_m: float = 0.05,
    depth_max_m: float = 2.2,
    floor_z_m: float | None = None,
    z_min_w: float | None = None,
    z_max_w: float | None = None,
    min_target_3d_points: int = 30,
    robot_filter_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """候选生成与 B1/B2 建图后端严格共用的逐帧感知校验与输入绑定单一真源（零 assert）。

    行为规范（15H）：
    1. 先检查原始 RGB-D 与相机标定/外参可信度；原帧不可信时标 `raw_frame_trusted=False`、
       `allow_env_depth_integration=False`、`allow_target_exclusion_from_env=False`；
    2. 对预测元数据与可选外部索引（如 15a_full_results.json）做冲突交叉核验；缺失关键元数据
       （frame_id/target_class/match_mode/backend/target_found/match_status/n_dedup_matched）或出现
       字段冲突/source_file 错配时一律拒绝排除与目标点贡献；
    3. 函数内部基于原始深度、有效位、内参、外参和预测掩膜亲自反投影计算实际目标 3D 点云
       （不采信口头点数），并送入 `evaluate_perception_candidate_gate(..., require_complete_evidence=True)`；
    4. 判定失败时：严禁删目标深度（`exclude_mask=None`）、严禁贡献目标点（`target_points_w` 为空），
       但若原帧可信（`raw_frame_trusted=True`），仍保留该帧有效环境深度用于环境建图；
    5. 输出 `bound_record` 与 `fingerprints` 供跨进程建图回验输入对应关系。
    """
    raw_ok, raw_errs, raw_hw = _check_raw_frame_trust(
        depth_m=depth_m,
        valid_depth=valid_depth,
        K=K,
        T_world_optical=T_world_optical,
    )

    if z_min_w is None and floor_z_m is not None:
        z_min_w = float(floor_z_m) + 0.002
    if z_max_w is None and floor_z_m is not None:
        z_max_w = float(floor_z_m) + 0.55

    extra_failures: list[str] = []
    if not raw_ok:
        extra_failures.extend(raw_errs)

    meta_dict = dict(pred_meta) if isinstance(pred_meta, Mapping) else {}
    if not isinstance(pred_meta, Mapping) or len(meta_dict) == 0:
        extra_failures.append('missing_pred_meta')

    aux_dict = dict(aux_record) if isinstance(aux_record, Mapping) else {}

    # 校验 pred_meta 与 aux_record 的同名核心字段不存在矛盾
    for fld in ('frame_id', 'match_mode', 'match_status', 'target_found', 'target_class', 'n_dedup_matched'):
        if fld in meta_dict and fld in aux_dict and meta_dict[fld] is not None and aux_dict[fld] is not None:
            v_m = meta_dict[fld]
            v_a = aux_dict[fld]
            if fld == 'target_found':
                same = bool(v_m) == bool(v_a)
            elif fld == 'n_dedup_matched':
                same = (not isinstance(v_m, bool)) and (not isinstance(v_a, bool)) and int(v_m) == int(v_a)
            else:
                same = str(v_m).strip().lower() == str(v_a).strip().lower()
            if not same:
                extra_failures.append(f'aux_metadata_conflict({fld}:pred={v_m!r},aux={v_a!r})')

    # 若双方均有 source_file，核验来源文件一致
    if expected_source_file is not None:
        pred_src = meta_dict.get('source_file')
        if pred_src is not None and str(pred_src).strip():
            if Path(str(pred_src)).as_posix().lstrip('./') != Path(str(expected_source_file)).as_posix().lstrip('./'):
                extra_failures.append(
                    f'source_file_mismatch(pred={pred_src!r},expected={expected_source_file!r})'
                )

    # 提取关键元数据（缺失时保持 None，严禁静默填默认值放行！）
    if 'target_found' not in meta_dict or meta_dict.get('target_found') is None:
        extra_failures.append('missing_target_found_in_pred_meta')
        pred_tf = False
    else:
        pred_tf = bool(meta_dict.get('target_found'))

    if 'match_status' not in meta_dict or not str(meta_dict.get('match_status') or '').strip():
        extra_failures.append('missing_match_status_in_pred_meta')
        pred_status = ''
    else:
        pred_status = str(meta_dict.get('match_status')).strip()

    pred_fid = meta_dict.get('frame_id')
    pred_mode = meta_dict.get('match_mode')
    pred_backend = meta_dict.get('backend')
    pred_cls = meta_dict.get('target_class')
    if (pred_cls is None or not str(pred_cls).strip()) and aux_dict.get('target_class') is not None:
        pred_cls = aux_dict.get('target_class')
    n_dedup = meta_dict.get('n_dedup_matched')
    if n_dedup is None and 'n_dedup_matched' in aux_dict:
        n_dedup = aux_dict.get('n_dedup_matched')

    # 16A 可选机器人本体过滤同步联动：同步更新目标掩膜、目标点云、环境排除掩膜与绑定指纹
    robot_confirmed_mask: np.ndarray | None = None
    robot_ambiguous_mask: np.ndarray | None = None
    robot_filter_summary: dict[str, Any] | None = None
    effective_pred_target_mask = pred_target_mask
    if robot_filter_result is not None:
        if not isinstance(robot_filter_result, Mapping):
            extra_failures.append('invalid_robot_filter_result_type')
        else:
            rcm = robot_filter_result.get('robot_confirmed_mask')
            ram = robot_filter_result.get('robot_ambiguous_mask')
            rsum = robot_filter_result.get('summary')
            if rcm is None or ram is None or not isinstance(rsum, Mapping):
                extra_failures.append('incomplete_robot_filter_result')
            else:
                rcm_arr = np.asarray(rcm, dtype=bool)
                ram_arr = np.asarray(ram, dtype=bool)
                if raw_hw is not None and (rcm_arr.shape != raw_hw or ram_arr.shape != raw_hw):
                    extra_failures.append(
                        f'robot_filter_mask_shape_mismatch({rcm_arr.shape},{ram_arr.shape}!={raw_hw})'
                    )
                else:
                    robot_confirmed_mask = rcm_arr.copy()
                    robot_ambiguous_mask = ram_arr.copy()
                    robot_filter_summary = dict(rsum)
                    if pred_target_mask is not None and np.asarray(pred_target_mask).shape == rcm_arr.shape:
                        tm_b = np.asarray(pred_target_mask, dtype=bool)
                        conflict_m = tm_b & (robot_confirmed_mask | robot_ambiguous_mask)
                        effective_pred_target_mask = tm_b & (~conflict_m)
                        if bool(rsum.get('target_conflict_reject', False)):
                            extra_failures.append(
                                f"target_robot_overlap_conflict(px={rsum.get('target_robot_conflict_pixels')},"
                                f"ratio={rsum.get('target_robot_conflict_ratio')})"
                            )

    # 实际反投影目标 3D 点云（仅当原帧可信且掩膜与深度同形状时计算，绝不虚报点数）
    pts_w_computed = np.empty((0, 3), dtype=np.float64)
    raw_valid_env_pixels = 0
    if raw_ok and raw_hw is not None:
        d_f32 = np.asarray(depth_m, dtype=np.float32)
        vd_b = np.asarray(valid_depth, dtype=bool)
        eff_vd = vd_b & np.isfinite(d_f32) & (d_f32 >= float(depth_min_m)) & (d_f32 <= float(depth_max_m))
        raw_valid_env_pixels = int(eff_vd.sum())
        if effective_pred_target_mask is not None:
            m_arr = np.asarray(effective_pred_target_mask)
            if m_arr.ndim == 2 and tuple(m_arr.shape) == raw_hw:
                m_bool = m_arr.astype(bool)
                sel_mask = m_bool & eff_vd
                if sel_mask.any():
                    pts_opt = backproject(d_f32, np.asarray(K, dtype=np.float64), sel_mask)
                    pts_w = transform_points(pts_opt, np.asarray(T_world_optical, dtype=np.float64))
                    keep = np.isfinite(pts_w).all(axis=1)
                    if z_min_w is not None:
                        keep &= pts_w[:, 2] >= float(z_min_w)
                    if z_max_w is not None:
                        keep &= pts_w[:, 2] <= float(z_max_w)
                    pts_w_computed = np.ascontiguousarray(pts_w[keep], dtype=np.float64)

    gate = evaluate_perception_candidate_gate(
        target_found=pred_tf,
        match_status=pred_status,
        target_3d_points=int(len(pts_w_computed)),
        min_target_3d_points=int(min_target_3d_points),
        n_dedup_matched=n_dedup,
        pred_target_mask=effective_pred_target_mask,
        depth_m=depth_m,
        valid_depth=valid_depth,
        depth_min_m=float(depth_min_m),
        depth_max_m=float(depth_max_m),
        expected_image_hw=raw_hw,
        pred_frame_id=str(pred_fid) if pred_fid is not None else None,
        expected_frame_id=str(expected_frame_id),
        pred_target_class=str(pred_cls) if pred_cls is not None else None,
        expected_target_class=str(expected_target_class),
        pred_match_mode=str(pred_mode) if pred_mode is not None else None,
        expected_match_mode=str(expected_match_mode),
        backend=str(pred_backend) if pred_backend is not None else None,
        require_complete_evidence=True,
    )

    all_failed = list(dict.fromkeys([*extra_failures, *gate['failed_checks']]))
    passed = raw_ok and len(all_failed) == 0 and bool(gate['gate_passed'])
    gate['failed_checks'] = all_failed
    gate['gate_passed'] = bool(passed)
    gate['eligible_for_candidate_generation'] = bool(passed)
    gate['allow_target_exclusion_from_env'] = bool(passed)
    gate['eligible_for_physical_submission'] = False
    gate['gate_reason'] = (
        'ok_perception_ready_for_candidate_generation_only'
        if passed else f'blocked:{";".join(all_failed)}'
    )

    exclude_mask = np.asarray(effective_pred_target_mask, dtype=bool).copy() if passed else None
    env_combined_exclude_mask: np.ndarray | None = exclude_mask.copy() if exclude_mask is not None else None
    if raw_ok and robot_confirmed_mask is not None and robot_confirmed_mask.any():
        env_combined_exclude_mask = (
            (env_combined_exclude_mask | robot_confirmed_mask)
            if env_combined_exclude_mask is not None
            else robot_confirmed_mask.copy()
        )
    target_points_out = pts_w_computed if passed else np.empty((0, 3), dtype=np.float64)
    allow_env_depth = bool(raw_ok)

    if len(target_points_out) > 0:
        pts_summary: dict[str, Any] = {
            'count': int(len(target_points_out)),
            'centroid_w': [round(float(v), 6) for v in np.mean(target_points_out, axis=0)],
            'median_w': [round(float(v), 6) for v in np.median(target_points_out, axis=0)],
            'aabb_min_w': [round(float(v), 6) for v in np.min(target_points_out, axis=0)],
            'aabb_max_w': [round(float(v), 6) for v in np.max(target_points_out, axis=0)],
        }
    else:
        pts_summary = {'count': 0, 'centroid_w': None, 'median_w': None, 'aabb_min_w': None, 'aabb_max_w': None}

    fingerprints = compute_frame_perception_fingerprints(
        expected_frame_id=str(expected_frame_id),
        expected_target_class=str(expected_target_class),
        expected_match_mode=str(expected_match_mode),
        depth_m=depth_m,
        valid_depth=valid_depth,
        K=K,
        T_world_optical=T_world_optical,
        pred_target_mask=pred_target_mask,
        pred_meta=meta_dict if meta_dict else None,
        aux_record=aux_dict if aux_dict else None,
        depth_min_m=float(depth_min_m),
        depth_max_m=float(depth_max_m),
        z_min_w=z_min_w,
        z_max_w=z_max_w,
        min_target_3d_points=int(min_target_3d_points),
        allow_target_exclusion_from_env=bool(passed),
        allow_env_depth_integration=allow_env_depth,
        target_3d_points=int(len(target_points_out)),
        exclude_mask=exclude_mask,
        robot_confirmed_mask=robot_confirmed_mask,
        robot_ambiguous_mask=robot_ambiguous_mask,
        robot_filter_summary=robot_filter_summary,
    )
    if pred_file_path is not None and Path(pred_file_path).is_file():
        fingerprints['pred_file_sha256'] = sha256_file(pred_file_path)

    has_rf = robot_filter_result is not None
    bound_record: dict[str, Any] = {
        'schema': 'exp16_frame_perception_binding_v2' if has_rf else 'exp15h_frame_perception_binding_v1',
        'expected_frame_id': str(expected_frame_id),
        'expected_target_class': str(expected_target_class).strip().lower(),
        'expected_match_mode': str(expected_match_mode).strip().lower(),
        'expected_source_file': str(expected_source_file) if expected_source_file is not None else None,
        'raw_frame_trusted': bool(raw_ok),
        'raw_frame_errors': list(raw_errs),
        'raw_valid_env_depth_pixels': int(raw_valid_env_pixels),
        'allow_env_depth_integration': allow_env_depth,
        'allow_target_exclusion_from_env': bool(passed),
        'eligible_for_candidate_generation': bool(passed),
        'eligible_for_physical_submission': False,
        'excluded_mask_pixels': int(exclude_mask.sum()) if exclude_mask is not None else 0,
        'computed_target_3d_points_pre_gate': int(len(pts_w_computed)),
        'accepted_target_3d_points': int(len(target_points_out)),
        'depth_min_m': float(depth_min_m),
        'depth_max_m': float(depth_max_m),
        'z_min_w': z_min_w,
        'z_max_w': z_max_w,
        'min_target_3d_points': int(min_target_3d_points),
        'gate': gate,
        'target_points_summary': pts_summary,
        'fingerprints': fingerprints,
    }
    if has_rf:
        bound_record['robot_body_filter_applied'] = bool(robot_filter_summary is not None)
        bound_record['robot_confirmed_excluded_pixels'] = (
            int(robot_confirmed_mask.sum()) if robot_confirmed_mask is not None else 0
        )
        bound_record['robot_ambiguous_pixels'] = (
            int(robot_ambiguous_mask.sum()) if robot_ambiguous_mask is not None else 0
        )
        bound_record['env_combined_excluded_pixels'] = (
            int(env_combined_exclude_mask.sum()) if env_combined_exclude_mask is not None else 0
        )
        bound_record['robot_filter_summary'] = robot_filter_summary

    return {
        'bound_record': bound_record,
        'gate': gate,
        'raw_frame_trusted': bool(raw_ok),
        'allow_env_depth_integration': allow_env_depth,
        'allow_target_exclusion_from_env': bool(passed),
        'eligible_for_candidate_generation': bool(passed),
        'exclude_mask': exclude_mask,
        'robot_exclude_mask': robot_confirmed_mask,
        'robot_ambiguous_mask': robot_ambiguous_mask,
        'env_combined_exclude_mask': env_combined_exclude_mask,
        'target_points_w': target_points_out,
        'fingerprints': fingerprints,
    }


def verify_bound_frame_decision(
    bound_record: Mapping[str, Any],
    *,
    expected_frame_id: str,
    expected_target_class: str,
    expected_match_mode: str,
    depth_m: np.ndarray | None,
    valid_depth: np.ndarray | None,
    K: np.ndarray | None,
    T_world_optical: np.ndarray | None,
    pred_target_mask: np.ndarray | None,
    pred_meta: Mapping[str, Any] | None,
    aux_record: Mapping[str, Any] | None = None,
    expected_source_file: str | None = None,
    pred_file_path: str | Path | None = None,
    robot_filter_result: Mapping[str, Any] | None = None,
    raise_on_mismatch: bool = True,
) -> dict[str, Any]:
    """跨进程读回时严格核验绑定判定记录与实际加载输入的一一对应关系（零 assert）。

    任何文件错配、数组被篡改、元数据变更或企图伪造 `allow_target_exclusion_from_env=True`
    均会被捕获；默认抛出 `ValueError`（或在 `raise_on_mismatch=False` 时返回 `verified=False` 且拒排）。
    """
    mismatches: list[str] = []
    if not isinstance(bound_record, Mapping):
        mismatches.append('bound_record_not_mapping')
        if raise_on_mismatch:
            raise ValueError(f'Invalid bound perception record: {mismatches}')
        return {'verified': False, 'mismatches': mismatches, 'recomputed': None}

    if bound_record.get('schema') not in ('exp15h_frame_perception_binding_v1', 'exp16_frame_perception_binding_v2'):
        mismatches.append(f"unexpected_binding_schema({bound_record.get('schema')!r})")

    recomputed = validate_and_bind_frame_perception(
        expected_frame_id=expected_frame_id,
        expected_target_class=expected_target_class,
        expected_match_mode=expected_match_mode,
        depth_m=depth_m,
        valid_depth=valid_depth,
        K=K,
        T_world_optical=T_world_optical,
        pred_target_mask=pred_target_mask,
        pred_meta=pred_meta,
        aux_record=aux_record,
        expected_source_file=expected_source_file,
        pred_file_path=pred_file_path,
        depth_min_m=float(bound_record.get('depth_min_m', 0.05)),
        depth_max_m=float(bound_record.get('depth_max_m', 2.2)),
        z_min_w=bound_record.get('z_min_w'),
        z_max_w=bound_record.get('z_max_w'),
        min_target_3d_points=int(bound_record.get('min_target_3d_points', 30)),
        robot_filter_result=robot_filter_result,
    )

    rec_fp = bound_record.get('fingerprints') if isinstance(bound_record.get('fingerprints'), Mapping) else {}
    cur_fp = recomputed['fingerprints']
    fp_keys = ['raw_frame_sha256', 'pred_artifact_sha256', 'exclude_mask_sha256', 'binding_sha256']
    if bound_record.get('schema') == 'exp16_frame_perception_binding_v2' or robot_filter_result is not None:
        fp_keys.extend(['robot_confirmed_mask_sha256', 'robot_ambiguous_mask_sha256'])
    for k in fp_keys:
        if rec_fp.get(k) != cur_fp.get(k):
            mismatches.append(f'fingerprint_mismatch({k}:saved={rec_fp.get(k)!r},actual={cur_fp.get(k)!r})')
    if 'pred_file_sha256' in rec_fp and 'pred_file_sha256' in cur_fp:
        if rec_fp['pred_file_sha256'] != cur_fp['pred_file_sha256']:
            mismatches.append('fingerprint_mismatch(pred_file_sha256)')

    for k in (
        'expected_frame_id',
        'expected_target_class',
        'expected_match_mode',
        'raw_frame_trusted',
        'allow_env_depth_integration',
        'allow_target_exclusion_from_env',
        'eligible_for_candidate_generation',
        'accepted_target_3d_points',
    ):
        if bound_record.get(k) != recomputed['bound_record'].get(k):
            mismatches.append(f'decision_field_mismatch({k}:saved={bound_record.get(k)!r},actual={recomputed["bound_record"].get(k)!r})')

    verified = len(mismatches) == 0
    if not verified and raise_on_mismatch:
        raise ValueError(
            f'Bound perception verification failed for frame {expected_frame_id!r}: {"; ".join(mismatches)}'
        )
    return {
        'verified': bool(verified),
        'mismatches': mismatches,
        'recomputed': recomputed,
    }


def _aabb_gap_m(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> float:
    gap = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(gap))


def _sampled_surface_nn_median_m(pts_a: np.ndarray, pts_b: np.ndarray, *, max_samples: int = 256) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float('inf')
    idx_a = np.linspace(0, len(pts_a) - 1, min(len(pts_a), max_samples), dtype=np.int64)
    idx_b = np.linspace(0, len(pts_b) - 1, min(len(pts_b), max_samples), dtype=np.int64)
    sa = pts_a[idx_a]
    sb = pts_b[idx_b]
    diff = sa[:, None, :] - sb[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    med_ab = float(np.median(np.min(dmat, axis=1)))
    med_ba = float(np.median(np.min(dmat, axis=0)))
    return float(min(med_ab, med_ba))


def verify_multiview_target_identity(
    frame_results: Sequence[Mapping[str, Any]],
    *,
    max_centroid_dist_m: float = 0.18,
    max_aabb_gap_m: float = 0.05,
    max_surface_nn_median_m: float = 0.06,
) -> dict[str, Any]:
    """多视角跨帧目标身份一致性核验：无法确认同一物理实例时立即停止跨实例融合。

    规则：
    - 统计通过单帧闸门的视角集合 `accepted_views`；
    - 0 帧通过：`identity_confirmed=False`，`action='no_accepted_views'`；
    - 仅 1 帧通过（含单视或双视一帧失败）：不存在跨视错融风险，`identity_confirmed=True`，
      `action='single_accepted_view_only'`（失败视角严禁贡献目标点与删目标深度）；
    - >= 2 帧通过：两两检查世界系 3D 目标点云质心距、AABB 间隙与抽样表面最近邻中位数；
      若任一对空间分离超阈值（`centroid_dist > max_centroid_dist_m` 且
      (`aabb_gap > max_aabb_gap_m` 或 `surface_nn_median > max_surface_nn_median_m`)），
      或直接 `aabb_gap > max_aabb_gap_m`，则判定身份无法确认（`identity_confirmed=False`，
      `action='stop_cross_instance_fusion'`），阻止跨实例融合与目标排除。
    """
    accepted = []
    for idx, fr in enumerate(frame_results):
        if bool(fr.get('allow_target_exclusion_from_env')) and len(fr.get('target_points_w', ())) > 0:
            br = fr.get('bound_record', {})
            accepted.append({
                'view_index': idx,
                'frame_id': str(br.get('expected_frame_id', f'view_{idx}')),
                'points_w': np.asarray(fr['target_points_w'], dtype=np.float64),
            })

    n_acc = len(accepted)
    if n_acc == 0:
        return {
            'identity_confirmed': False,
            'action': 'no_accepted_views',
            'n_total_views': len(frame_results),
            'n_accepted_views': 0,
            'accepted_frame_ids': [],
            'pairwise_checks': [],
            'conflict_pairs': [],
        }
    if n_acc == 1:
        return {
            'identity_confirmed': True,
            'action': 'single_accepted_view_only',
            'n_total_views': len(frame_results),
            'n_accepted_views': 1,
            'accepted_frame_ids': [accepted[0]['frame_id']],
            'pairwise_checks': [],
            'conflict_pairs': [],
        }

    pairwise: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for i in range(n_acc):
        pa = accepted[i]['points_w']
        ca = np.mean(pa, axis=0)
        mina, maxa = np.min(pa, axis=0), np.max(pa, axis=0)
        for j in range(i + 1, n_acc):
            pb = accepted[j]['points_w']
            cb = np.mean(pb, axis=0)
            minb, maxb = np.min(pb, axis=0), np.max(pb, axis=0)
            c_dist = float(np.linalg.norm(ca - cb))
            gap = _aabb_gap_m(mina, maxa, minb, maxb)
            nn_med = _sampled_surface_nn_median_m(pa, pb)
            same_inst = (
                gap <= float(max_aabb_gap_m)
                and (c_dist <= float(max_centroid_dist_m) or nn_med <= float(max_surface_nn_median_m))
            )
            rec = {
                'frame_a': accepted[i]['frame_id'],
                'frame_b': accepted[j]['frame_id'],
                'centroid_dist_m': round(c_dist, 5),
                'aabb_gap_m': round(gap, 5),
                'surface_nn_median_m': round(nn_med, 5),
                'consistent': bool(same_inst),
            }
            pairwise.append(rec)
            if not same_inst:
                conflicts.append(rec)

    confirmed = len(conflicts) == 0
    return {
        'identity_confirmed': bool(confirmed),
        'action': 'allow_multiview_fusion' if confirmed else 'stop_cross_instance_fusion',
        'n_total_views': len(frame_results),
        'n_accepted_views': n_acc,
        'accepted_frame_ids': [a['frame_id'] for a in accepted],
        'thresholds': {
            'max_centroid_dist_m': float(max_centroid_dist_m),
            'max_aabb_gap_m': float(max_aabb_gap_m),
            'max_surface_nn_median_m': float(max_surface_nn_median_m),
        },
        'pairwise_checks': pairwise,
        'conflict_pairs': conflicts,
    }


__all__ = [
    'DEFAULT_CONF_THRESH',
    'DEFAULT_INFERENCE_IMGSZ',
    'DEFAULT_IOU_THRESH',
    'DEFAULT_MIN_TARGET_PIXELS',
    'DEFAULT_SYNONYM_DEDUP_IOU',
    'InstanceDetection',
    'MATCH_STATUS_VALUES',
    'TASK_TARGET_CLASSES',
    'YOLO26_COCO_BROAD_MAP',
    'YOLO26_COCO_STRICT_MAP',
    'YOLOE_BROAD_PROMPT_MAP',
    'YOLOE_FROZEN_TEXT_PROMPTS',
    'YOLOE_STRICT_PROMPT_MAP',
    'compute_array_sha256',
    'compute_frame_perception_fingerprints',
    'compute_mask_iou',
    'deduplicate_overlapping_instances',
    'evaluate_perception_candidate_gate',
    'resolve_target_and_obstacle_masks',
    'sha256_file',
    'validate_and_bind_frame_perception',
    'verify_bound_frame_decision',
    'verify_multiview_target_identity',
]
