"""15A 方案 A2：YOLO26-seg 固定 COCO 80 类实例分割适配器（官方预训练权重）。

设计要点：
1. 懒加载重依赖：模块导入期零 torch / ultralytics 导入；
2. 词表边界显式声明：COCO 80 类仅严格支持 `bottle`，在预声明宽类模式下支持 `cup -> mug`，
   而 `box`、`can`（及严格模式 `mug`）返回 `match_status='unsupported_category'`，绝不静默伪造标签；
3. 即使目标类别不受支持或未检出，依然保留全部检出的其他 COCO 前景物体掩膜作为 `obstacle_mask`。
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
    YOLO26_COCO_BROAD_MAP,
    YOLO26_COCO_STRICT_MAP,
    resolve_target_and_obstacle_masks,
    sha256_file,
)
from mobile_manipulator.perception.segmenters.yoloe_segmenter import _extract_ultralytics_instances
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_YOLO26_WEIGHTS_PATH = (
    MOBILE_MANIPULATOR_ROOT
    / 'generated'
    / 'experiments'
    / 'exp15_rgbd_mapping'
    / 'weights'
    / 'yolo26s-seg.pt'
)


class YOLO26SegSegmenter(BaseSegmenter):
    """YOLO26-seg 固定 COCO 词表实例分割器（实现 BaseSegmenter 统一接口）。"""

    backend_name: str = 'yolo26_coco_seg'

    def __init__(
        self,
        *,
        weights_path: str | Path = DEFAULT_YOLO26_WEIGHTS_PATH,
        strict_coco_map: dict[str, tuple[str, ...]] | None = None,
        broad_coco_map: dict[str, tuple[str, ...]] | None = None,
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
                'Segmenter "yolo26_coco_seg" requires ultralytics and PyTorch '
                '(recommended isolated environment: env_vision_seg). Silent fallback is forbidden.'
            )
        wpath = Path(weights_path).expanduser().resolve()
        if not wpath.is_file():
            raise ModuleDependencyError(
                f'YOLO26-seg weights file not found: {wpath}. Download official weights before running.'
            )

        import torch
        import ultralytics
        from ultralytics import YOLO

        if 'cuda' in str(device) and not torch.cuda.is_available():
            raise ModuleDependencyError(
                f'YOLO26SegSegmenter requested device={device!r}, but CUDA is unavailable in this environment.'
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

        self.strict_coco_map: dict[str, tuple[str, ...]] = (
            dict(strict_coco_map) if strict_coco_map is not None else dict(YOLO26_COCO_STRICT_MAP)
        )
        self.broad_coco_map: dict[str, tuple[str, ...]] = (
            dict(broad_coco_map) if broad_coco_map is not None else dict(YOLO26_COCO_BROAD_MAP)
        )

        self.model = YOLO(str(wpath))
        self.model.to(self.device)
        raw_names = getattr(self.model, 'names', {})
        if isinstance(raw_names, dict):
            self.class_names_lookup: dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}
        else:
            self.class_names_lookup = {i: str(n) for i, n in enumerate(raw_names)}

    def predict_instances(self, rgb: np.ndarray) -> tuple[list[InstanceDetection], dict[str, Any]]:
        """对单帧 RGB 执行一次固定 COCO 80 类实例分割，返回全部实例与耗时/显存统计。"""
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
            'vocabulary_size': len(names_map),
            'strict_supported_classes': sorted(k for k, v in self.strict_coco_map.items() if v),
            'broad_supported_classes': sorted(k for k, v in self.broad_coco_map.items() if v),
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
        cls_key = str(target_class).strip().lower()
        mode = str(match_mode if match_mode is not None else self.match_mode).strip().lower()
        strict_allowed = self.strict_coco_map.get(cls_key, ())
        broad_allowed = self.broad_coco_map.get(cls_key, ())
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
    'DEFAULT_YOLO26_WEIGHTS_PATH',
    'YOLO26SegSegmenter',
]
