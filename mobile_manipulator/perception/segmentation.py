"""目标分割统一工厂与类别元数据（第 2 类能力：目标分割与语义掩膜）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Any

import numpy as np

from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleDependencyError,
    ModuleOption,
)
from mobile_manipulator.perception.segmenter import (
    BaseSegmenter,
    DegradedSegmenter,
    InstanceSegmenter,
    OracleSegmenter,
    SegmentationResult,
    SemanticSegmenter,
    target_class_to_shape_family,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_LITE_UNET_CHECKPOINT = (
    MOBILE_MANIPULATOR_ROOT
    / 'generated'
    / 'experiments'
    / 'exp03b_observed_grasp_candidates'
    / 'm2b3_checkpoints'
    / 'best_lite_unet.pt'
)


class ReplayPrecomputedMaskSegmenter(BaseSegmenter):
    """只读回放已保存观测帧中的预存掩膜（明确标注数据来源，绝不冒充在线分割网络推理）。"""

    backend_name: str = 'replay_precomputed_masks'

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
        if 'target_mask' in ctx and 'obstacle_mask' in ctx:
            t_mask = np.asarray(ctx['target_mask'], dtype=bool).copy()
            o_mask = np.asarray(ctx['obstacle_mask'], dtype=bool).copy()
            src = str(ctx.get('mask_source', 'replay_precomputed_masks'))
        elif 'oracle_target_mask' in ctx and 'oracle_obstacle_mask' in ctx:
            t_mask = np.asarray(ctx['oracle_target_mask'], dtype=bool).copy()
            o_mask = np.asarray(ctx['oracle_obstacle_mask'], dtype=bool).copy()
            src = str(ctx.get('mask_source', 'replay_precomputed_masks'))
        else:
            raise ModuleConfigError(
                'ReplayPrecomputedMaskSegmenter requires precomputed target_mask/obstacle_mask in context.'
            )
        t_px = int(t_mask.sum())
        o_px = int(o_mask.sum())
        found = bool(t_px >= self.min_target_pixels)
        if not found:
            t_mask[:] = False
        cls_key = str(target_class).strip().lower()
        return SegmentationResult(
            target_mask=t_mask,
            obstacle_mask=o_mask,
            target_confidence=1.0 if found else 0.0,
            target_found=found,
            segmentation_metadata=dict(
                backend=self.backend_name,
                source_kind='replay_precomputed_masks',
                mask_source=src,
                target_class=cls_key,
                shape_family_prior=target_class_to_shape_family(cls_key),
                target_pixels=int(t_mask.sum()),
                raw_target_pixels=t_px,
                obstacle_pixels=o_px,
                inference_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                not_found_reason='' if found else f'below_min_pixels({t_px}<{self.min_target_pixels})',
            ),
        )


FORBIDDEN_ONLINE_SEGMENTER_CONTEXT_KEYS: frozenset[str] = frozenset({
    'frame',
    'target_prim_prefix',
    'oracle_target_mask',
    'oracle_obstacle_mask',
    'instance_id_mask',
    'instance_id_to_labels',
    'gt_target_spec',
    'sim_state',
})

CONTROLLED_ORACLE_SEGMENTER_BACKENDS: frozenset[str] = frozenset({
    'oracle_controlled',
    'degraded_controlled',
    'replay_precomputed_masks',
})


def is_controlled_oracle_segmenter(segmenter: Any) -> bool:
    """判定分割器是否属于受控真值/离线预存掩膜对照后端（非真实在线神经网络）。"""
    if isinstance(segmenter, (OracleSegmenter, DegradedSegmenter, ReplayPrecomputedMaskSegmenter)):
        return True
    bname = str(getattr(segmenter, 'backend_name', '') or '').strip().lower()
    if bname in CONTROLLED_ORACLE_SEGMENTER_BACKENDS:
        return True
    return bool(getattr(segmenter, 'requires_oracle_context', False))


def validate_online_segmenter_context(context: dict[str, Any] | None) -> dict[str, Any]:
    """校验真实在线分割网络的上下文：严禁传入仿真帧对象、真值掩膜或目标 Prim 路径。"""
    if context is None:
        return {}
    if not isinstance(context, dict):
        raise ValueError(f'segmenter context must be a dict or None, got {type(context).__name__}')
    forbidden_present = sorted(k for k in context.keys() if k in FORBIDDEN_ONLINE_SEGMENTER_CONTEXT_KEYS)
    if forbidden_present:
        raise ValueError(
            f'Online neural segmenter received forbidden simulation/oracle context keys: {forbidden_present}. '
            'Use build_segmenter_context() to keep real-network inputs strictly isolated from sim ground truth.'
        )
    out = dict(context)
    if 'valid_depth' in out and out['valid_depth'] is not None:
        out['valid_depth'] = np.asarray(out['valid_depth'], dtype=bool)
    return out


def build_segmenter_context(
    segmenter: Any,
    *,
    valid_depth: np.ndarray | None = None,
    match_mode: str | None = None,
    oracle_frame: Any = None,
    target_prim_prefix: str | None = None,
    trial_key: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """按分割器类型严格构造上下文：真实在线网络绝不接收仿真帧/真值/Prim路径，显式透传 valid_depth。"""
    vd = np.asarray(valid_depth, dtype=bool) if valid_depth is not None else None
    if is_controlled_oracle_segmenter(segmenter):
        ctx: dict[str, Any] = {'context_mode': 'controlled_oracle_only'}
        if oracle_frame is not None:
            ctx['frame'] = oracle_frame
        if target_prim_prefix is not None:
            ctx['target_prim_prefix'] = str(target_prim_prefix)
        if vd is not None:
            ctx['valid_depth'] = vd
        if trial_key is not None:
            ctx['trial_key'] = str(trial_key)
        if seed is not None:
            ctx['seed'] = int(seed)
        return ctx

    # 真实在线网络仅允许接收在线传感有效深度掩膜与显式匹配模式，彻底隔离仿真真值
    ctx_online: dict[str, Any] = {}
    if vd is not None:
        ctx_online['valid_depth'] = vd
    if match_mode is not None:
        ctx_online['match_mode'] = str(match_mode)
    return ctx_online


def create_segmenter(method_id: str, **kwargs: Any) -> BaseSegmenter:
    """按唯一方法 ID 构建 2D 分割器（支持配置切换，缺依赖/权重直接报错，禁止静默回退）。"""
    mid = str(method_id).strip()
    if mid == 'oracle_controlled':
        return OracleSegmenter(**kwargs)
    if mid == 'degraded_controlled':
        return DegradedSegmenter(**kwargs)
    if mid == 'replay_precomputed_masks':
        return ReplayPrecomputedMaskSegmenter(**kwargs)
    if mid == 'instance_slot':
        return InstanceSegmenter(**kwargs)
    if mid == 'semantic_lite_unet':
        if importlib.util.find_spec('torch') is None:
            raise ModuleDependencyError(
                'Segmenter "semantic_lite_unet" requires PyTorch (recommended environment: env_curobo). '
                'Silent fallback is forbidden.'
            )
        kw = dict(kwargs)
        ckpt = Path(kw.pop('checkpoint_path', DEFAULT_LITE_UNET_CHECKPOINT)).expanduser().resolve()
        if not ckpt.exists():
            raise ModuleDependencyError(f'LiteSegUNet checkpoint not found: {ckpt}')
        return SemanticSegmenter(checkpoint_path=ckpt, **kw)
    if mid == 'yoloe_text_seg':
        from mobile_manipulator.perception.segmenters.yoloe_segmenter import YOLOESegmenter
        return YOLOESegmenter(**kwargs)
    if mid == 'yolo26_coco_seg':
        from mobile_manipulator.perception.segmenters.yolo26_segmenter import YOLO26SegSegmenter
        return YOLO26SegSegmenter(**kwargs)
    raise ModuleConfigError(
        f'Unknown segmenter method_id={method_id!r}. Valid options: '
        "['oracle_controlled', 'degraded_controlled', 'semantic_lite_unet', "
        "'yoloe_text_seg', 'yolo26_coco_seg', 'replay_precomputed_masks', 'instance_slot']"
    )


SEGMENTATION_CATEGORY = CategorySpec(
    category_id='segmentation',
    order=2,
    title_zh='目标分割与掩膜退化（Segmentation）',
    package_path='mobile_manipulator/perception/',
    summary_zh='将 RGB-D 观测与任务指定 target_class 映射为目标掩膜与动态障碍掩膜，支持理想上界、可控退化、轻量 PyTorch 语义分割与回放掩膜。',
    switchable_via_config=True,
    notes_zh='严格区分在线推理（semantic_lite_unet）、受控对照（oracle_controlled / degraded_controlled）与只读回放（replay_precomputed_masks）。',
    options=(
        ModuleOption(
            option_id='oracle_controlled',
            category_id='segmentation',
            title_zh='仿真实例真值分割上界（受控对照）',
            summary_zh='读取仿真实例掩膜或上下文 oracle 掩膜作为理想感知上界对照，不作为实车在线感知模型。',
            impl_path='mobile_manipulator/perception/segmenter.py::OracleSegmenter',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=False,
            inputs_zh='rgb + target_class + context(oracle_target_mask/oracle_obstacle_mask 或仿真帧)',
            outputs_zh='SegmentationResult',
            env_deps_zh='基础 Python（NumPy / SciPy）',
            limitations_zh='依赖仿真实例标注，仅用于受控对照实验上界。',
            example_zh='python3 -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml',
        ),
        ModuleOption(
            option_id='degraded_controlled',
            category_id='segmentation',
            title_zh='参数化掩膜退化分割（M2B-2 N2 对照）',
            summary_zh='在受控基准上按固定随机种子对理想掩膜施加边界形态学扰动、渗漏与局部缺失，用于鲁棒性消融。',
            impl_path='mobile_manipulator/perception/segmenter.py::DegradedSegmenter',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=False,
            inputs_zh='rgb + target_class + condition_id(N0/N1/N2/N3) + seed + context',
            outputs_zh='SegmentationResult（含 degradation_diag 诊断）',
            env_deps_zh='基础 Python（NumPy / SciPy）',
            limitations_zh='属于参数化退化仿真实验对照，依赖底层的 oracle 掩膜输入。',
            example_zh='python3 -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml --set segmentation.method=degraded_controlled --set segmentation.params.condition_id=N2_moderate --set segmentation.params.seed=101',
        ),
        ModuleOption(
            option_id='semantic_lite_unet',
            category_id='segmentation',
            title_zh='轻量深度可分离 U-Net 语义分割（纯 RGB 在线推理）',
            summary_zh='~280K 参数纯 PyTorch 轻量 U-Net，仅输入 RGB 与 target_class，零真值泄漏，CPU 单帧 <30 ms。',
            impl_path='mobile_manipulator/perception/segmenter.py::SemanticSegmenter',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='rgb (H,W,3) + target_class + checkpoint_path',
            outputs_zh='SegmentationResult（在线预测 target_mask / obstacle_mask / confidence）',
            env_deps_zh='PyTorch（如 env_curobo，支持 CPU/CUDA）',
            weights_zh='generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt',
            limitations_zh='针对单类别单实例任务训练；基础无 Torch 环境调用将显式抛出 ModuleDependencyError。',
            example_zh='env_curobo/bin/python -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/seg_oracle.yaml --set segmentation.method=semantic_lite_unet',
        ),
        ModuleOption(
            option_id='yoloe_text_seg',
            category_id='segmentation',
            title_zh='YOLOE 开放词汇文本提示实例分割（15A 方案 A1）',
            summary_zh='基于 Ultralytics 官方预训练 YOLOE-seg 权重，输入纯 RGB 与冻结英文文本提示，支持严格/宽类匹配与同类多实例歧义显式标注。',
            impl_path='mobile_manipulator/perception/segmenters/yoloe_segmenter.py::YOLOESegmenter',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='rgb (H,W,3) + target_class + weights_path（默认 yoloe-26s-seg.pt）',
            outputs_zh='SegmentationResult（含 match_status、原始实例列表、耗时与显存）',
            env_deps_zh='独立隔离环境 env_vision_seg（ultralytics / PyTorch CUDA）',
            weights_zh='generated/experiments/exp15_rgbd_mapping/weights/yoloe-26s-seg.pt',
            limitations_zh='未安装 ultralytics/torch 或缺少权重时显式抛出 ModuleDependencyError；绝不使用仿真真值回退。',
        ),
        ModuleOption(
            option_id='yolo26_coco_seg',
            category_id='segmentation',
            title_zh='YOLO26-seg 固定 COCO 类别实例分割（15A 方案 A2）',
            summary_zh='基于 Ultralytics 官方预训练 YOLO26-seg COCO 80 类权重，显式区分词表支持与不支持类别（box/can 标 unsupported_category），并保留非目标障碍掩膜。',
            impl_path='mobile_manipulator/perception/segmenters/yolo26_segmenter.py::YOLO26SegSegmenter',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='rgb (H,W,3) + target_class + weights_path（默认 yolo26s-seg.pt）',
            outputs_zh='SegmentationResult（含 strict/broad 匹配状态、全部 COCO 实例与障碍掩膜）',
            env_deps_zh='独立隔离环境 env_vision_seg（ultralytics / PyTorch CUDA）',
            weights_zh='generated/experiments/exp15_rgbd_mapping/weights/yolo26s-seg.pt',
            limitations_zh='COCO 80 类原生不含通用 box、can 与带把 mug（仅宽类映射 cup->mug）；缺依赖直接报错。',
        ),
        ModuleOption(
            option_id='replay_precomputed_masks',
            category_id='segmentation',
            title_zh='离线回放预存掩膜加载（只读）',
            summary_zh='直接透传 obs_replay_v1 中保存的掩膜并显式标注来源字段，避免混淆为实时网络推理。',
            impl_path='mobile_manipulator/perception/segmentation.py::ReplayPrecomputedMaskSegmenter',
            availability='readonly_replay',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='SavedViewFrame 预存 target_mask / obstacle_mask',
            outputs_zh='SegmentationResult（source_kind="replay_precomputed_masks"）',
            env_deps_zh='基础 Python（NumPy）',
            limitations_zh='仅用于离线观测回放。',
        ),
        ModuleOption(
            option_id='instance_slot',
            category_id='segmentation',
            title_zh='多实例分割扩展插槽（InstanceSegmenter）',
            summary_zh='面向后续同类多实例场景（如 YOLO-seg / Mask2Former）的统一扩展位，调用方需传入 predict_fn。',
            impl_path='mobile_manipulator/perception/segmenter.py::InstanceSegmenter',
            availability='reserved_slot',
            verification_status='unverified',
            online_safe=True,
            inputs_zh='自定义 predict_fn(rgb, target_class, depth_m, context) -> SegmentationResult',
            outputs_zh='SegmentationResult',
            env_deps_zh='取决于外部接入模型',
            limitations_zh='未传入 predict_fn 时调用 predict() 将显式抛出 NotImplementedError。',
        ),
    ),
)

__all__ = [
    'CONTROLLED_ORACLE_SEGMENTER_BACKENDS',
    'DEFAULT_LITE_UNET_CHECKPOINT',
    'FORBIDDEN_ONLINE_SEGMENTER_CONTEXT_KEYS',
    'ReplayPrecomputedMaskSegmenter',
    'SEGMENTATION_CATEGORY',
    'build_segmenter_context',
    'create_segmenter',
    'is_controlled_oracle_segmenter',
    'validate_online_segmenter_context',
]
