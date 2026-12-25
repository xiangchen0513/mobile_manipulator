"""15A 方案 A1：YOLOE 开放词汇文本提示实例分割适配器（官方预训练权重，零在线真值泄漏）。

设计要点：
1. 懒加载重依赖：模块导入期零 torch / ultralytics 导入，仅实例化时检查并导入；
2. 固定文本词表：默认采用 15A 冻结词表 `YOLOE_FROZEN_TEXT_PROMPTS`，运行前一次性
   通过 `set_classes` 编码文本提示，严禁按场景名或真值动态改词；
3. RGB/BGR 安全：统一转换为 `PIL.Image(..., mode='RGB')` 送入 Ultralytics，杜绝 NumPy BGR 通道错位；
4. 同义提示去重与同类多实例歧义保留：通过 `resolve_target_and_obstacle_masks` 输出明确状态码。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.modules.spec import ModuleDependencyError
from mobile_manipulator.perception.segmenter import (
    BaseSegmenter,
    SegmentationResult,
    target_class_to_shape_family,
)
from mobile_manipulator.perception.segmenters.base import (
    DEFAULT_CONF_THRESH,
    DEFAULT_INFERENCE_IMGSZ,
    DEFAULT_IOU_THRESH,
    DEFAULT_MIN_TARGET_PIXELS,
    DEFAULT_SYNONYM_DEDUP_IOU,
    InstanceDetection,
    YOLOE_BROAD_PROMPT_MAP,
    YOLOE_FROZEN_TEXT_PROMPTS,
    YOLOE_STRICT_PROMPT_MAP,
    resolve_target_and_obstacle_masks,
    sha256_file,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_YOLOE_WEIGHTS_PATH = (
    MOBILE_MANIPULATOR_ROOT
    / 'generated'
    / 'experiments'
    / 'exp15_rgbd_mapping'
    / 'weights'
    / 'yoloe-26s-seg.pt'
)


def _extract_ultralytics_instances(
    result_obj: Any,
    *,
    orig_hw: tuple[int, int],
    class_names_lookup: dict[int, str],
) -> list[InstanceDetection]:
    """将 Ultralytics 单帧 Results 统一解析为与原图 (H, W) 对齐的 InstanceDetection 列表。"""
    h, w = int(orig_hw[0]), int(orig_hw[1])
    boxes = getattr(result_obj, 'boxes', None)
    masks = getattr(result_obj, 'masks', None)
    if boxes is None or len(boxes) == 0 or masks is None or masks.data is None:
        return []

    cls_ids = boxes.cls.detach().cpu().numpy().astype(int).reshape(-1)
    confs = boxes.conf.detach().cpu().numpy().astype(float).reshape(-1)
    xyxys = boxes.xyxy.detach().cpu().numpy().astype(float).reshape(-1, 4)
    mask_data = masks.data.detach().cpu().numpy()  # (N, mh, mw)

    n = min(len(cls_ids), len(confs), len(xyxys), len(mask_data))
    out: list[InstanceDetection] = []
    for i in range(n):
        raw_m = mask_data[i]
        if raw_m.shape != (h, w):
            from PIL import Image
            pil_m = Image.fromarray((raw_m > 0.5).astype(np.uint8) * 255, mode='L')
            pil_m = pil_m.resize((w, h), resample=Image.Resampling.NEAREST)
            bool_m = np.asarray(pil_m, dtype=np.uint8) > 127
        else:
            bool_m = raw_m > 0.5
        cid = int(cls_ids[i])
        cname = str(class_names_lookup.get(cid, f'cls_{cid}'))
        out.append(
            InstanceDetection(
                instance_idx=i,
                raw_class_id=cid,
                raw_class_name=cname,
                confidence=float(confs[i]),
                bbox_xyxy=(float(xyxys[i, 0]), float(xyxys[i, 1]), float(xyxys[i, 2]), float(xyxys[i, 3])),
                mask=bool_m,
                pixel_count=int(bool_m.sum()),
            )
        )
    return out


class YOLOESegmenter(BaseSegmenter):
    """YOLOE 文本提示开放词汇实例分割器（实现 BaseSegmenter 统一接口）。"""

    backend_name: str = 'yoloe_text_seg'

    def __init__(
        self,
        *,
        weights_path: str | Path = DEFAULT_YOLOE_WEIGHTS_PATH,
        text_prompts: Sequence[str] = YOLOE_FROZEN_TEXT_PROMPTS,
        strict_prompt_map: dict[str, tuple[str, ...]] | None = None,
        broad_prompt_map: dict[str, tuple[str, ...]] | None = None,
        match_mode: str = 'strict',
        device: str = 'cuda:0',
        imgsz: int = DEFAULT_INFERENCE_IMGSZ,
        conf_thresh: float = DEFAULT_CONF_THRESH,
        iou_thresh: float = DEFAULT_IOU_THRESH,
        min_target_pixels: int = DEFAULT_MIN_TARGET_PIXELS,
        synonym_dedup_iou: float = DEFAULT_SYNONYM_DEDUP_IOU,
    ):
        if importlib.util.find_spec('ultralytics') is None or importlib.util.find_spec('torch') is None:
            raise ModuleDependencyError(
                'Segmenter "yoloe_text_seg" requires ultralytics and PyTorch '
                '(recommended isolated environment: env_vision_seg). Silent fallback is forbidden.'
            )
        wpath = Path(weights_path).expanduser().resolve()
        if not wpath.is_file():
            raise ModuleDependencyError(
                f'YOLOE weights file not found: {wpath}. Download official weights before running.'
            )

        import torch
        import ultralytics
        from ultralytics import YOLOE

        if 'cuda' in str(device) and not torch.cuda.is_available():
            raise ModuleDependencyError(
                f'YOLOESegmenter requested device={device!r}, but CUDA is unavailable in this environment.'
            )

        self._torch = torch
        self.weights_path = wpath
        self.weights_sha256 = sha256_file(wpath)
        self.ultralytics_version = str(getattr(ultralytics, '__version__', 'unknown'))
        self.torch_version = str(getattr(torch, '__version__', 'unknown'))
        self.device = str(device)
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.min_target_pixels = int(min_target_pixels)
        self.synonym_dedup_iou = float(synonym_dedup_iou)
        self.match_mode = str(match_mode).strip().lower()
        if self.match_mode not in ('strict', 'broad'):
            raise ValueError(f"match_mode must be 'strict' or 'broad', got {match_mode!r}")

        self.text_prompts: tuple[str, ...] = tuple(str(p).strip() for p in text_prompts)
        self.strict_prompt_map: dict[str, tuple[str, ...]] = (
            dict(strict_prompt_map) if strict_prompt_map is not None else dict(YOLOE_STRICT_PROMPT_MAP)
        )
        self.broad_prompt_map: dict[str, tuple[str, ...]] = (
            dict(broad_prompt_map) if broad_prompt_map is not None else dict(YOLOE_BROAD_PROMPT_MAP)
        )

        self.model = YOLOE(str(wpath))
        self.model.to(self.device)
        prompt_list = list(self.text_prompts)
        if hasattr(self.model, 'get_text_pe'):
            text_pe = self.model.get_text_pe(prompt_list)
            self.model.set_classes(prompt_list, text_pe)
            self.prompt_encoding_api = 'set_classes(names, get_text_pe(names))'
        else:
            self.model.set_classes(prompt_list)
            self.prompt_encoding_api = 'set_classes(names)'

        self.class_names_lookup: dict[int, str] = {i: name for i, name in enumerate(prompt_list)}

    def predict_instances(self, rgb: np.ndarray) -> tuple[list[InstanceDetection], dict[str, Any]]:
        """对单帧 RGB 执行一次冻结文本词表推理，返回全部实例掩膜与耗时/显存统计。"""
        from PIL import Image

        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f'Expected RGB image (H, W, 3), got shape {arr.shape}')
        rgb_u8 = arr[:, :, :3].astype(np.uint8, copy=False)
        h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        pil_img = Image.fromarray(rgb_u8, mode='RGB')

        use_cuda = 'cuda' in self.device and self._torch.cuda.is_available()
        if use_cuda:
            self._torch.cuda.reset_peak_memory_stats()
            self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = self.model.predict(
            source=pil_img,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )
        if use_cuda:
            self._torch.cuda.synchronize()
            peak_vram_mb = round(float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        else:
            peak_vram_mb = 0.0
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        res0 = results[0] if results else None
        names_map = dict(self.class_names_lookup)
        if res0 is not None and isinstance(getattr(res0, 'names', None), dict):
            names_map = {int(k): str(v) for k, v in res0.names.items()}
        instances = _extract_ultralytics_instances(res0, orig_hw=(h, w), class_names_lookup=names_map)
        meta = {
            'backend': self.backend_name,
            'model_file': self.weights_path.name,
            'weights_path': str(self.weights_path),
            'weights_sha256': self.weights_sha256,
            'ultralytics_version': self.ultralytics_version,
            'torch_version': self.torch_version,
            'device': self.device,
            'imgsz': self.imgsz,
            'conf_thresh': self.conf_thresh,
            'iou_thresh': self.iou_thresh,
            'text_prompts': list(self.text_prompts),
            'prompt_encoding_api': self.prompt_encoding_api,
            'inference_ms': dt_ms,
            'peak_vram_mb': peak_vram_mb,
            'image_hw': [h, w],
        }
        return instances, meta

    def match_target_from_instances(
        self,
        *,
        image_hw: tuple[int, int],
        target_class: str,
        instances: Sequence[InstanceDetection],
        infer_meta: dict[str, Any],
        match_mode: str | None = None,
        depth_m: np.ndarray | None = None,
        valid_depth: np.ndarray | None = None,
    ) -> SegmentationResult:
        """基于单帧实例推理结果与冻结映射表解析指定目标类别，供 strict/broad 与负对照复用。"""
        cls_key = str(target_class).strip().lower()
        mode = str(match_mode if match_mode is not None else self.match_mode).strip().lower()
        strict_allowed = self.strict_prompt_map.get(cls_key, ())
        broad_allowed = self.broad_prompt_map.get(cls_key, ())
        resolved = resolve_target_and_obstacle_masks(
            image_hw=image_hw,
            target_class=cls_key,
            detections=instances,
            strict_allowed_names=strict_allowed,
            broad_allowed_names=broad_allowed,
            match_mode=mode,
            min_target_pixels=self.min_target_pixels,
            synonym_dedup_iou=self.synonym_dedup_iou,
            depth_m=depth_m,
            valid_depth=valid_depth,
        )
        t_mask = resolved.pop('target_mask')
        o_mask = resolved.pop('obstacle_mask')
        t_conf = resolved.pop('target_confidence')
        t_found = resolved.pop('target_found')
        meta = dict(infer_meta)
        meta.update(resolved)
        meta['source_kind'] = 'online_rgb_instance_segmentation'
        meta['target_class'] = cls_key
        meta['shape_family_prior'] = target_class_to_shape_family(cls_key)
        meta['target_pixels'] = int(t_mask.sum())
        meta['obstacle_pixels'] = int(o_mask.sum())
        return SegmentationResult(
            target_mask=t_mask,
            obstacle_mask=o_mask,
            target_confidence=t_conf,
            target_found=t_found,
            segmentation_metadata=meta,
        )

    def predict(
        self,
        *,
        rgb: np.ndarray,
        target_class: str,
        depth_m: np.ndarray | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        from mobile_manipulator.perception.segmentation import validate_online_segmenter_context

        ctx = validate_online_segmenter_context(context)
        mode = ctx.get('match_mode', self.match_mode)
        valid_depth = ctx.get('valid_depth')
        instances, infer_meta = self.predict_instances(rgb)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        return self.match_target_from_instances(
            image_hw=(h, w),
            target_class=target_class,
            instances=instances,
            infer_meta=infer_meta,
            match_mode=mode,
            depth_m=depth_m,
            valid_depth=valid_depth,
        )


__all__ = [
    'DEFAULT_YOLOE_WEIGHTS_PATH',
    'YOLOESegmenter',
]
