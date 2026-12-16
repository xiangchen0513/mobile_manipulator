"""M2B-3 统一可插拔 2D 分割接口与轻量语义分割模块（纯 PyTorch，零 ultralytics 依赖）。

设计契约：
1. 统一接口：所有分割后端继承 BaseSegmenter，统一暴露
       result = segmenter.predict(rgb=image, target_class="bottle")
   并返回 SegmentationResult（包含 target_mask / obstacle_mask / target_confidence /
   target_found / segmentation_metadata）。
2. 零真值泄漏：
   - 几何家族先验仅由任务指定的 target_class 经 target_class_to_shape_family() 映射，
     严禁在线读取仿真场景物体规格（runtime.scene.specs）。
   - SemanticSegmenter 仅依赖 RGB 图像与 target_class，不接收任何仿真位姿、尺寸或实例 ID。
3. 阶段适用性：
   - 当前硕士课题任务定义为“给定目标类别，且场景内该目标类别单实例”，因此轻量语义分割即可将
     target_class 像素映射为 target_mask、其余前景物体类别像素映射为 obstacle_mask、已知静态结构与
     机器人本体映射为背景。
   - 同步提供 OracleSegmenter / DegradedSegmenter / SemanticSegmenter，并预留 InstanceSegmenter
     扩展位（后续若扩展至同类多实例场景可直接无痛替换）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable
import numpy as np
from scipy.ndimage import label as cc_label


# ---------------------------------------------------------------------------
# 1. 语义类别词表与纯类别几何家族先验映射（严禁在线查场景真值）
# ---------------------------------------------------------------------------

SEMANTIC_CLASS_NAMES: tuple[str, ...] = (
    'background',
    'box',
    'can',
    'bottle',
    'barrier',
)
SEMANTIC_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(SEMANTIC_CLASS_NAMES)}

# 仅基于任务目标类别名称的几何家族先验（不含任何真实物体尺寸或位姿）
TARGET_CLASS_TO_SHAPE_FAMILY: dict[str, str] = {
    'box': 'cuboid',
    'can': 'cylinder',
    'bottle': 'cylinder',
    'barrier': 'cuboid',
}


def target_class_to_shape_family(target_class: str | None) -> str | None:
    """将任务指定目标类别映射为几何家族先验（'cuboid' | 'cylinder' | None）。"""
    if not target_class:
        return None
    return TARGET_CLASS_TO_SHAPE_FAMILY.get(str(target_class).strip().lower())


def instance_id_to_semantic_label_map(
    instance_id_mask: np.ndarray,
    instance_id_to_labels: dict[int, str],
    *,
    class_to_id: dict[str, int] = SEMANTIC_CLASS_TO_ID,
    robot_prefix: str = '/World/Robot',
    fixture_prefixes: tuple[str, ...] = (
        '/World/Scene/Table',
        '/World/Scene/ShelfTop',
        '/World/Scene/Shelf',
        '/World/Ground',
    ),
) -> np.ndarray:
    """[仅限合成数据采集与离线评测] 将仿真 instance_id_mask 映射为单通道 uint8 语义类别真值图。"""
    seg = np.asarray(instance_id_mask)
    label_map = np.zeros(seg.shape, dtype=np.uint8)
    for seg_id, label_path in instance_id_to_labels.items():
        if not label_path or label_path in ('BACKGROUND', 'UNLABELLED', 'INVALID'):
            continue
        if label_path.startswith(robot_prefix) or any(label_path.startswith(fp) for fp in fixture_prefixes):
            continue
        if not label_path.startswith('/World/Scene/'):
            continue
        # 解析 /World/Scene/Obj_<cls>/... 或 /World/Scene/Obs_<cls>/...
        rel = label_path[len('/World/Scene/'):].split('/', 1)[0]
        cls_name = rel
        for prefix in ('Obj_', 'Obs_'):
            if cls_name.startswith(prefix):
                cls_name = cls_name[len(prefix):]
                break
        cls_name = cls_name.lower()
        # 兼容带序号后缀的同类命名（如 bottle_1 -> bottle）
        if cls_name not in class_to_id:
            base_token = cls_name.split('_', 1)[0]
            if base_token in class_to_id:
                cls_name = base_token
        cls_id = class_to_id.get(cls_name)
        if cls_id is not None and cls_id > 0:
            label_map[seg == int(seg_id)] = np.uint8(cls_id)
    return label_map


def _filter_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """滤除孤立小噪点连通域，同时保留被局部遮挡物分割成多块的真实物体区域。"""
    mask_b = np.asarray(mask, dtype=bool)
    if min_pixels <= 1 or not mask_b.any():
        return mask_b
    labeled, n_comp = cc_label(mask_b)
    if n_comp == 0:
        return np.zeros_like(mask_b, dtype=bool)
    counts = np.bincount(labeled.ravel())
    keep_ids = np.where(counts >= int(min_pixels))[0]
    keep_ids = keep_ids[keep_ids > 0]
    if len(keep_ids) == 0:
        return np.zeros_like(mask_b, dtype=bool)
    return np.isin(labeled, keep_ids)


# ---------------------------------------------------------------------------
# 2. 统一分割结果与基类接口
# ---------------------------------------------------------------------------

@dataclass
class SegmentationResult:
    """统一 2D 分割输出结构（全后端共享）。"""
    target_mask: np.ndarray
    obstacle_mask: np.ndarray
    target_confidence: float
    target_found: bool
    segmentation_metadata: dict[str, Any] = field(default_factory=dict)


class BaseSegmenter(ABC):
    """统一可插拔 2D 分割器抽象基类。"""

    backend_name: str = 'base'

    @abstractmethod
    def predict(
        self,
        *,
        rgb: np.ndarray,
        target_class: str,
        depth_m: np.ndarray | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        """根据输入 RGB 图像与任务指定 target_class，返回目标与障碍物 2D 像素掩膜及置信度。"""


# ---------------------------------------------------------------------------
# 3. 理想对照与参数化退化适配器（OracleSegmenter / DegradedSegmenter）
# ---------------------------------------------------------------------------

class OracleSegmenter(BaseSegmenter):
    """仿真实例真值分割适配器（用于理想感知上界对照，需在 context 中提供仿真帧或掩膜）。"""

    backend_name: str = 'oracle'

    def __init__(self, *, min_target_pixels: int = 80):
        self.min_target_pixels = int(min_target_pixels)

    def predict(
        self,
        *,
        rgb: np.ndarray,
        target_class: str,
        depth_m: np.ndarray | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        ctx = context or {}
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        cls_key = str(target_class).strip().lower()

        if 'oracle_target_mask' in ctx and 'oracle_obstacle_mask' in ctx:
            t_mask = np.asarray(ctx['oracle_target_mask'], dtype=bool).copy()
            o_mask = np.asarray(ctx['oracle_obstacle_mask'], dtype=bool).copy()
        elif 'frame' in ctx:
            from mobile_manipulator.perception.observed_grasp_candidates import extract_m2b1_instance_masks
            frame = ctx['frame']
            prim_prefix = ctx.get('target_prim_prefix')
            if not prim_prefix:
                prefix_tag = 'Obs' if cls_key == 'barrier' else 'Obj'
                prim_prefix = f'/World/Scene/{prefix_tag}_{cls_key}'
            t_mask, o_mask = extract_m2b1_instance_masks(frame, prim_prefix)
        elif 'instance_id_mask' in ctx and 'instance_id_to_labels' in ctx:
            sem = instance_id_to_semantic_label_map(ctx['instance_id_mask'], ctx['instance_id_to_labels'])
            cid = SEMANTIC_CLASS_TO_ID.get(cls_key, -1)
            t_mask = (sem == cid) if cid > 0 else np.zeros((h, w), dtype=bool)
            o_mask = (sem > 0) & (~t_mask)
        else:
            raise ValueError(
                'OracleSegmenter requires context with ("oracle_target_mask", "oracle_obstacle_mask"), '
                '"frame", or ("instance_id_mask", "instance_id_to_labels").'
            )

        t_px = int(t_mask.sum())
        o_px = int(o_mask.sum())
        found = bool(t_px >= self.min_target_pixels)
        if not found:
            t_mask[:] = False
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            target_mask=t_mask,
            obstacle_mask=o_mask,
            target_confidence=1.0 if found else 0.0,
            target_found=found,
            segmentation_metadata=dict(
                backend=self.backend_name,
                target_class=cls_key,
                shape_family_prior=target_class_to_shape_family(cls_key),
                target_pixels=int(t_mask.sum()),
                raw_target_pixels=t_px,
                obstacle_pixels=o_px,
                inference_ms=round(dt_ms, 3),
                not_found_reason='' if found else f'below_min_pixels({t_px}<{self.min_target_pixels})',
            ),
        )


class DegradedSegmenter(BaseSegmenter):
    """参数化掩膜退化适配器（复用 M2B-2 sensor_degradation，用于可控噪声基准测试）。"""

    backend_name: str = 'degraded'

    def __init__(
        self,
        *,
        condition_id: str = 'N2_moderate',
        seed: int = 101,
        min_target_pixels: int = 80,
    ):
        from mobile_manipulator.perception.sensor_degradation import get_degradation_spec
        self.condition_id = str(condition_id)
        self.spec = get_degradation_spec(self.condition_id)
        self.seed = int(seed)
        self.min_target_pixels = int(min_target_pixels)
        self._oracle = OracleSegmenter(min_target_pixels=1)

    def predict(
        self,
        *,
        rgb: np.ndarray,
        target_class: str,
        depth_m: np.ndarray | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        from mobile_manipulator.perception.sensor_degradation import _derive_seed, degrade_instance_masks

        t0 = time.perf_counter()
        ctx = context or {}
        oracle_res = self._oracle.predict(rgb=rgb, target_class=target_class, depth_m=depth_m, context=ctx)
        trial_key = str(ctx.get('trial_key', target_class))
        seed = int(ctx.get('seed', self.seed))
        rng = np.random.default_rng(_derive_seed(seed, f'mask::{self.spec.severity}::{trial_key}'))
        d_t, d_o, deg_meta = degrade_instance_masks(
            oracle_res.target_mask,
            oracle_res.obstacle_mask,
            self.spec.mask_cfg,
            rng=rng,
        )
        t_px = int(d_t.sum())
        o_px = int(d_o.sum())
        found = bool(t_px >= self.min_target_pixels)
        if not found:
            d_t[:] = False
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cls_key = str(target_class).strip().lower()
        return SegmentationResult(
            target_mask=d_t,
            obstacle_mask=d_o,
            target_confidence=1.0 if found else 0.0,
            target_found=found,
            segmentation_metadata=dict(
                backend=self.backend_name,
                condition_id=self.condition_id,
                target_class=cls_key,
                shape_family_prior=target_class_to_shape_family(cls_key),
                target_pixels=int(d_t.sum()),
                raw_target_pixels=t_px,
                obstacle_pixels=o_px,
                inference_ms=round(dt_ms, 3),
                not_found_reason='' if found else f'below_min_pixels({t_px}<{self.min_target_pixels})',
                degradation_diag=deg_meta,
            ),
        )


# ---------------------------------------------------------------------------
# 4. 轻量 PyTorch 语义分割网络与 SemanticSegmenter（纯 RGB 输入）
# ---------------------------------------------------------------------------

def _build_lite_unet_module(num_classes: int, base_channels: int = 24):
    """构建超轻量深度可分离 U-Net（~280K 参数，1/1..1/8 全分辨率跳连，CPU 单帧 <30 ms）。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DepthwiseSeparableConv(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU6(inplace=True),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU6(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class EncoderStage(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, downsample: bool = True):
            super().__init__()
            self.c1 = DepthwiseSeparableConv(in_ch, out_ch, stride=2 if downsample else 1)
            self.c2 = DepthwiseSeparableConv(out_ch, out_ch, stride=1)

        def forward(self, x):
            return self.c2(self.c1(x))

    class DecoderStage(nn.Module):
        def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
            super().__init__()
            self.fuse = nn.Sequential(
                DepthwiseSeparableConv(in_ch + skip_ch, out_ch, stride=1),
                DepthwiseSeparableConv(out_ch, out_ch, stride=1),
            )

        def forward(self, x, skip):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            return self.fuse(torch.cat([x, skip], dim=1))

    class LiteASPP(nn.Module):
        """超轻量多尺度空洞上下文模块（覆盖 1/16 特征图大感受野，利于区分同色桌面与局部三维纸盒）。"""

        def __init__(self, ch: int):
            super().__init__()
            mid = max(24, ch // 2)
            self.b0 = nn.Sequential(
                nn.Conv2d(ch, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            )
            self.b1 = nn.Sequential(
                nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU6(inplace=True),
                nn.Conv2d(ch, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            )
            self.b2 = nn.Sequential(
                nn.Conv2d(ch, ch, kernel_size=3, padding=4, dilation=4, groups=ch, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU6(inplace=True),
                nn.Conv2d(ch, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            )
            self.pool = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(ch, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            )
            self.proj = nn.Sequential(
                nn.Conv2d(mid * 4, ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU6(inplace=True),
                nn.Dropout2d(p=0.10),
            )

        def forward(self, x):
            gp = F.interpolate(self.pool(x), size=x.shape[-2:], mode='bilinear', align_corners=False)
            return self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x), gp], dim=1))

    class LiteSegUNet(nn.Module):
        def __init__(self, n_cls: int, c0: int = 32):
            super().__init__()
            c1, c2, c3, c4 = c0, c0 * 2, c0 * 4, c0 * 6
            # Stem 采用 stride=2 (1/2 分辨率) 兼顾精细边缘与纯 CPU 实时性（<35 ms）
            self.stem = nn.Sequential(
                nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU6(inplace=True),
                DepthwiseSeparableConv(c1, c1, stride=1),
            )
            self.enc2 = EncoderStage(c1, c2, downsample=True)   # 1/4
            self.enc3 = EncoderStage(c2, c3, downsample=True)   # 1/8
            self.enc4 = EncoderStage(c3, c4, downsample=True)   # 1/16
            self.bottleneck = LiteASPP(c4)
            self.dec3 = DecoderStage(c4, c3, c3)
            self.dec2 = DecoderStage(c3, c2, c2)
            self.dec1 = DecoderStage(c2, c1, c1)
            self.head = nn.Conv2d(c1, n_cls, kernel_size=1)

        def forward(self, x):
            in_hw = x.shape[-2:]
            s1 = self.stem(x)
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            s4 = self.bottleneck(self.enc4(s3))
            d3 = self.dec3(s4, s3)
            d2 = self.dec2(d3, s2)
            d1 = self.dec1(d2, s1)
            out = self.head(d1)
            return F.interpolate(out, size=in_hw, mode='bilinear', align_corners=False)

    return LiteSegUNet(n_cls=num_classes, c0=base_channels)


def build_segmentation_model(
    arch: str = 'lite_unet',
    *,
    num_classes: int = len(SEMANTIC_CLASS_NAMES),
    base_channels: int = 24,
):
    """构造指定架构的 PyTorch 语义分割网络（支持 lite_unet 与 torchvision lraspp_mobilenet_v3_large）。"""
    if arch == 'lite_unet':
        return _build_lite_unet_module(num_classes=num_classes, base_channels=base_channels)
    if arch == 'lraspp_mobilenet_v3_large':
        import torch.nn as nn
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large

        class _LRASPPWrapper(nn.Module):
            def __init__(self, n_cls: int):
                super().__init__()
                self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=n_cls)

            def forward(self, x):
                return self.net(x)['out']

        return _LRASPPWrapper(num_classes)
    raise ValueError(f'Unsupported segmentation arch {arch!r}; choose from ("lite_unet", "lraspp_mobilenet_v3_large")')


class SemanticSegmenter(BaseSegmenter):
    """基于轻量 PyTorch 语义分割模型的纯在线 RGB 分割器（不依赖任何仿真真值或 ultralytics）。"""

    backend_name: str = 'semantic_pytorch'

    _IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = 'cpu',
        pixel_prob_thresh: float = 0.45,
        min_component_pixels: int = 36,
        min_target_pixels: int = 120,
        min_target_confidence: float = 0.45,
        min_obstacle_pixels: int = 40,
        num_cpu_threads: int | None = None,
    ):
        import torch

        if device == 'cpu' and num_cpu_threads is not None:
            torch.set_num_threads(int(num_cpu_threads))
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        self.arch: str = str(ckpt.get('arch', 'lite_unet'))
        self.class_names: tuple[str, ...] = tuple(ckpt.get('class_names', SEMANTIC_CLASS_NAMES))
        self.class_to_id: dict[str, int] = {n: i for i, n in enumerate(self.class_names)}
        self.input_hw: tuple[int, int] = tuple(int(v) for v in ckpt.get('input_hw', (240, 320)))
        self.base_channels: int = int(ckpt.get('base_channels', 24))
        self.pixel_prob_thresh = float(pixel_prob_thresh)
        self.min_component_pixels = int(min_component_pixels)
        self.min_target_pixels = int(min_target_pixels)
        self.min_target_confidence = float(min_target_confidence)
        self.min_obstacle_pixels = int(min_obstacle_pixels)

        self.model = build_segmentation_model(
            self.arch,
            num_classes=len(self.class_names),
            base_channels=self.base_channels,
        )
        self.model.load_state_dict(ckpt['state_dict'])
        self.model.to(self.device)
        self.model.eval()
        self.num_parameters: int = int(sum(p.numel() for p in self.model.parameters()))

    def _preprocess_rgb(self, rgb: np.ndarray):
        import torch
        import torch.nn.functional as F

        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f'Expected RGB image (H, W, 3), got shape {arr.shape}')
        rgb3 = arr[:, :, :3]
        if rgb3.dtype == np.uint8:
            x = rgb3.astype(np.float32) / 255.0
        else:
            x = rgb3.astype(np.float32)
            if x.max() > 1.5:
                x = x / 255.0
        x = (x - self._IMAGENET_MEAN[None, None, :]) / self._IMAGENET_STD[None, None, :]
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        if tuple(t.shape[-2:]) != self.input_hw:
            t = F.interpolate(t, size=self.input_hw, mode='bilinear', align_corners=False)
        return t

    def predict(
        self,
        *,
        rgb: np.ndarray,
        target_class: str,
        depth_m: np.ndarray | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        import torch
        import torch.nn.functional as F

        t0 = time.perf_counter()
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        cls_key = str(target_class).strip().lower()
        target_cid = self.class_to_id.get(cls_key)

        if target_cid is None or target_cid <= 0:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                target_mask=np.zeros((orig_h, orig_w), dtype=bool),
                obstacle_mask=np.zeros((orig_h, orig_w), dtype=bool),
                target_confidence=0.0,
                target_found=False,
                segmentation_metadata=dict(
                    backend=self.backend_name,
                    arch=self.arch,
                    device=str(self.device),
                    target_class=cls_key,
                    shape_family_prior=target_class_to_shape_family(cls_key),
                    target_pixels=0,
                    obstacle_pixels=0,
                    inference_ms=round(dt_ms, 3),
                    not_found_reason=f'unknown_target_class({cls_key})',
                ),
            )

        with torch.inference_mode():
            inp = self._preprocess_rgb(rgb)
            logits = self.model(inp)
            if tuple(logits.shape[-2:]) != (orig_h, orig_w):
                logits = F.interpolate(logits, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()  # (C, H, W)

        pred_cls = np.argmax(probs, axis=0)
        max_prob = np.max(probs, axis=0)

        # 按类别提取掩膜并清除极小离散噪点，保留被遮挡物切分的多个有效连通块
        raw_t = (pred_cls == target_cid) & (probs[target_cid] >= self.pixel_prob_thresh)
        t_mask = _filter_small_components(raw_t, self.min_component_pixels)

        o_mask = np.zeros((orig_h, orig_w), dtype=bool)
        per_class_px: dict[str, int] = {}
        for cid, cname in enumerate(self.class_names):
            if cid == 0:
                continue
            if cid == target_cid:
                per_class_px[cname] = int(t_mask.sum())
                continue
            cmask = _filter_small_components(
                (pred_cls == cid) & (max_prob >= self.pixel_prob_thresh),
                self.min_obstacle_pixels,
            )
            per_class_px[cname] = int(cmask.sum())
            o_mask |= cmask

        t_px = int(t_mask.sum())
        o_px = int(o_mask.sum())
        t_conf = float(probs[target_cid][t_mask].mean()) if t_px > 0 else 0.0

        not_found_reason = ''
        if t_px < self.min_target_pixels:
            found = False
            not_found_reason = f'target_area_too_small({t_px}<{self.min_target_pixels})'
        elif t_conf < self.min_target_confidence:
            found = False
            not_found_reason = f'low_confidence({t_conf:.3f}<{self.min_target_confidence:.3f})'
        else:
            found = True

        if not found:
            t_mask[:] = False

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            target_mask=t_mask,
            obstacle_mask=o_mask,
            target_confidence=round(t_conf if found else 0.0, 4),
            target_found=found,
            segmentation_metadata=dict(
                backend=self.backend_name,
                arch=self.arch,
                device=str(self.device),
                num_parameters=self.num_parameters,
                input_hw=list(self.input_hw),
                target_class=cls_key,
                shape_family_prior=target_class_to_shape_family(cls_key),
                target_pixels=int(t_mask.sum()),
                raw_target_pixels=t_px,
                raw_target_confidence=round(t_conf, 4),
                obstacle_pixels=o_px,
                per_class_pixels=per_class_px,
                inference_ms=round(dt_ms, 3),
                not_found_reason=not_found_reason,
            ),
        )


class InstanceSegmenter(BaseSegmenter):
    """面向后续同类多实例场景的实例分割扩展适配位（如 YOLO-seg / Mask2Former）。"""

    backend_name: str = 'instance_adapter'

    def __init__(self, predict_fn: Callable[..., SegmentationResult] | None = None):
        self._predict_fn = predict_fn

    def predict(
        self,
        *,
        rgb: np.ndarray,
        target_class: str,
        depth_m: np.ndarray | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        if self._predict_fn is None:
            raise NotImplementedError(
                'InstanceSegmenter is a plug-in slot for future multi-instance same-class backends '
                '(e.g. YOLO-seg). Pass predict_fn or use SemanticSegmenter for single-target-per-class tasks.'
            )
        return self._predict_fn(rgb=rgb, target_class=target_class, depth_m=depth_m, context=context)
