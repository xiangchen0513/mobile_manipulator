"""抓取位姿生成器统一工厂与类别元数据（第 4 类能力：抓取位姿生成）。

所有重依赖学习网络后端（VGN / EdgeGraspNet / GraspGen-X）均采用延迟导入与显式环境/权重检查：
- 缺少 PyTorch / PyG / CUDA / 第三方源码 / 权重时立即抛出 `ModuleDependencyError`，严禁静默回退；
- 历史缓存候选必须显式选择 `cached_proposals_readonly`，绝不冒充实时推理。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from mobile_manipulator.grasping.generators.analytical import (
    CenteredAnalyticalGraspGenerator,
    OffCenterAnalyticalGraspGenerator,
    make_grasp_generator,
)
from mobile_manipulator.grasping.generators.cached import CachedProposalsGenerator
from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleDependencyError,
    ModuleOption,
)


def _require_module(mod_name: str, *, method_id: str, env_hint: str) -> None:
    if importlib.util.find_spec(mod_name) is None:
        raise ModuleDependencyError(
            f'Grasp generator {method_id!r} requires Python package {mod_name!r} '
            f'(recommended environment: {env_hint}). Silent fallback is forbidden.'
        )


def create_grasp_generator(method_id: str, **kwargs: Any):
    """按唯一方法 ID 构建统一抓取位姿生成器（遵循 GraspGeneratorProtocol.generate(obs)）。"""
    mid = str(method_id).strip()

    if mid in ('centered_analytical', 'offcenter_analytical', 'offcenter_pos_only'):
        return make_grasp_generator(mid, **kwargs)
    if mid == 'cached_proposals_readonly':
        if 'cache_path' not in kwargs or 'case_id' not in kwargs:
            raise ModuleConfigError(
                'cached_proposals_readonly requires explicit cache_path and case_id arguments.'
            )
        return CachedProposalsGenerator(**kwargs)

    if mid == 'vgn_pretrained':
        _require_module('torch', method_id=mid, env_hint='env_curobo')
        from mobile_manipulator.grasping.generators.vgn import (
            DEFAULT_VGN_WEIGHTS_PATH,
            THIRD_PARTY_VGN_SRC,
            VGNProtocolGenerator,
        )
        if not THIRD_PARTY_VGN_SRC.exists():
            raise ModuleDependencyError(f'VGN third-party source directory missing: {THIRD_PARTY_VGN_SRC}')
        wpath = Path(kwargs.get('weights_path', DEFAULT_VGN_WEIGHTS_PATH)).expanduser().resolve()
        if not wpath.exists():
            raise ModuleDependencyError(f'VGN pretrained weights missing: {wpath}')
        return VGNProtocolGenerator(**kwargs)

    if mid in ('edgegrasp_std', 'vn_edgegrasp'):
        _require_module('torch', method_id=mid, env_hint='env_edgegrasp')
        _require_module('torch_geometric', method_id=mid, env_hint='env_edgegrasp')
        _require_module('torch_cluster', method_id=mid, env_hint='env_edgegrasp')
        from mobile_manipulator.grasping.generators.edgegrasp import (
            EdgeGraspProtocolGenerator,
            STD_CKPT_DIR,
            THIRD_PARTY_EDGEGRASP_ROOT,
            VN_CKPT_DIR,
        )
        if not THIRD_PARTY_EDGEGRASP_ROOT.exists():
            raise ModuleDependencyError(f'EdgeGraspNet source directory missing: {THIRD_PARTY_EDGEGRASP_ROOT}')
        use_vn = (mid == 'vn_edgegrasp')
        default_ckpt_dir = VN_CKPT_DIR if use_vn else STD_CKPT_DIR
        ckpt_dir = Path(kwargs.get('ckpt_dir') or default_ckpt_dir).expanduser().resolve()
        if not ckpt_dir.exists():
            raise ModuleDependencyError(f'EdgeGraspNet checkpoint directory missing: {ckpt_dir}')
        kw = dict(kwargs)
        kw['use_vn'] = use_vn
        kw['ckpt_dir'] = ckpt_dir
        return EdgeGraspProtocolGenerator(**kw)

    if mid in ('graspgenx_moe', 'graspgenx_diff', 'graspgenx_moe_dense_side'):
        _require_module('torch', method_id=mid, env_hint='env_graspgenx')
        _require_module('trimesh', method_id=mid, env_hint='env_graspgenx')
        import torch
        if not torch.cuda.is_available():
            raise ModuleDependencyError(
                f'Grasp generator {mid!r} requires CUDA GPU (torch.cuda.is_available() is False; '
                'recommended environment: env_graspgenx).'
            )
        from mobile_manipulator.grasping.generators.graspgenx import (
            DEFAULT_CKPT_DIR,
            GraspGenXProtocolGenerator,
            THIRD_PARTY_GRASPGENX_ROOT,
        )
        if not THIRD_PARTY_GRASPGENX_ROOT.exists():
            raise ModuleDependencyError(f'GraspGenX source directory missing: {THIRD_PARTY_GRASPGENX_ROOT}')
        import sys
        if str(THIRD_PARTY_GRASPGENX_ROOT) not in sys.path:
            sys.path.insert(0, str(THIRD_PARTY_GRASPGENX_ROOT))
        _require_module('graspgenx', method_id=mid, env_hint='env_graspgenx')
        cdir = Path(kwargs.get('ckpt_dir') or DEFAULT_CKPT_DIR).expanduser().resolve()
        if not cdir.exists():
            raise ModuleDependencyError(f'GraspGenX checkpoint directory missing: {cdir}')
        mode_map = {
            'graspgenx_moe': 'graspmoe',
            'graspgenx_diff': 'diffusion',
            'graspgenx_moe_dense_side': 'graspmoe_dense_side',
        }
        kw = dict(kwargs)
        kw['mode'] = mode_map[mid]
        kw.setdefault('method_label', mid)
        return GraspGenXProtocolGenerator(**kw)

    raise ModuleConfigError(
        f'Unknown grasp generator method_id={method_id!r}. Valid options: '
        "['centered_analytical', 'offcenter_analytical', 'offcenter_pos_only', "
        "'vgn_pretrained', 'edgegrasp_std', 'vn_edgegrasp', "
        "'graspgenx_moe', 'graspgenx_diff', 'graspgenx_moe_dense_side', 'cached_proposals_readonly']"
    )


GRASP_GENERATION_CATEGORY = CategorySpec(
    category_id='grasp_generation',
    order=4,
    title_zh='抓取位姿生成（Grasp Generation）',
    package_path='mobile_manipulator/grasping/generators/',
    summary_zh='从在线观测生成统一 GraspCandidateProposal 候选集合，涵盖解析方法、预训练学习网络与只读历史缓存回放。',
    switchable_via_config=True,
    notes_zh='不同方法原生输入与夹爪坐标约定存在差异（解析点云拟合 vs 40³ TSDF vs 4.5 mm 局部球邻域点云 vs 冻结扫描体点云），统一经 GripperFrameAdapter 显式转换，不掩盖原生能力差异。',
    options=(
        ModuleOption(
            option_id='centered_analytical',
            category_id='grasp_generation',
            title_zh='中心对称解析抓取（方法 A 基线）',
            summary_zh='基于在线单/多视角几何拟合中心生成固定俯仰/方位扫描抓取候选（基线对照）。',
            impl_path='mobile_manipulator/grasping/generators/analytical.py::CenteredAnalyticalGraspGenerator',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w / est_geometry / local_grid）',
            outputs_zh='list[GraspCandidateProposal]（platform_xarm_parallel 约定）',
            env_deps_zh='基础 Python（NumPy / SciPy），无 GPU/Torch 依赖',
            limitations_zh='仅绕物体中心采样，面对贴近货架隔板/强遮挡或宽尺寸物体时易受掌部/厚指干涉。',
            example_zh='python3 -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml --set grasp_generation.method=centered_analytical',
        ),
        ModuleOption(
            option_id='offcenter_analytical',
            category_id='grasp_generation',
            title_zh='非中心+局部倾角解析抓取（方法 C 主方案）',
            summary_zh='面向厚指（31.93 mm）与受限货架通道的非中心位置偏移 + 局部倾角自适应解析生成器。',
            impl_path='mobile_manipulator/grasping/generators/analytical.py::OffCenterAnalyticalGraspGenerator',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w / obstacle_points_w / est_geometry / local_grid）',
            outputs_zh='list[GraspCandidateProposal]（platform_xarm_parallel 约定，含显式 pregrasp_opening_m 与 tcp_offset_z_m）',
            env_deps_zh='基础 Python（NumPy / SciPy），无 GPU/Torch 依赖',
            limitations_zh='依赖点云几何拟合质量；对非凸异形物体（如把手杯）不如局部点云学习网络灵活。',
            example_zh='python3 -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml',
        ),
        ModuleOption(
            option_id='offcenter_pos_only',
            category_id='grasp_generation',
            title_zh='仅非中心抓姿位置解析（方法 C 消融版）',
            summary_zh='关闭非中心抽出几何联动（use_offcenter_extract_geom=False），用于消融非中心抓姿与抽出联动各自的贡献。',
            impl_path='mobile_manipulator/grasping/generators/analytical.py::OffCenterAnalyticalGraspGenerator',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='GraspObservationInput',
            outputs_zh='list[GraspCandidateProposal]',
            env_deps_zh='基础 Python（NumPy / SciPy）',
            limitations_zh='仅用于消融对照。',
            example_zh='python3 -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml --set grasp_generation.method=offcenter_pos_only',
        ),
        ModuleOption(
            option_id='vgn_pretrained',
            category_id='grasp_generation',
            title_zh='VGN 预训练 3D 体素抓取网络（CoRL 2020）',
            summary_zh='在线多视角构建 30 cm / 40³ TSDF 体素，调用官方预训练 vgn_conv.pth 推理并按在线点云做目标关联。',
            impl_path='mobile_manipulator/grasping/generators/vgn.py::VGNProtocolGenerator',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='GraspObservationInput（必须含多视角 RGB-D view_frames_history + target_points_w）',
            outputs_zh='list[GraspCandidateProposal]（vgn_giga_panda 约定，+38 mm 映射）',
            env_deps_zh='PyTorch（如 env_curobo）+ third_party/vgn/src',
            weights_zh='generated/weights/vgn/data/models/vgn_conv.pth',
            limitations_zh='40³ 体素分辨率 7.5 mm，且预训练于开放桌面 Panda 夹爪，货架侧抓召回偏弱。',
            example_zh='env_curobo/bin/python -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml --set grasp_generation.method=vgn_pretrained',
        ),
        ModuleOption(
            option_id='edgegrasp_std',
            category_id='grasp_generation',
            title_zh='EdgeGraspNet 标准版（ICRA 2023，ckpt-180）',
            summary_zh='基于在线目标+邻物点云 4.5 mm 降采样与局部 5 cm 球邻域接触边评分，擅长异形细结构（如杯口/杯壁）。',
            impl_path='mobile_manipulator/grasping/generators/edgegrasp.py::EdgeGraspProtocolGenerator',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w + obstacle_points_w + floor_z_m）',
            outputs_zh='list[GraspCandidateProposal]（edgegrasp_panda 约定，+55 mm 映射）',
            env_deps_zh='env_edgegrasp（PyTorch + torch_geometric + torch_cluster）+ third_party/edge_grasp_network',
            weights_zh='third_party/edge_grasp_network/edge_grasp_net_pretrained_para/checkpoints/*-ckpt-180.pt',
            limitations_zh='需独立 PyG 环境；原生输出以 Panda 夹爪为参照，进入平台厚指 OBB 审计后需过滤厚指冲突候选。',
            example_zh='env_edgegrasp/bin/python -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml --set grasp_generation.method=edgegrasp_std --set grasp_generation.params.seed=42',
        ),
        ModuleOption(
            option_id='vn_edgegrasp',
            category_id='grasp_generation',
            title_zh='VN-EdgeGraspNet 旋转等变版（ICRA 2023，ckpt-105）',
            summary_zh='带 Vector Neurons SO(3) 等变特征的 EdgeGraspNet 版本，可与标准版按配置直接切换。',
            impl_path='mobile_manipulator/grasping/generators/edgegrasp.py::EdgeGraspProtocolGenerator',
            availability='configurable',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w + obstacle_points_w）',
            outputs_zh='list[GraspCandidateProposal]（edgegrasp_panda 约定）',
            env_deps_zh='env_edgegrasp（PyTorch + torch_geometric + torch_cluster）+ third_party/edge_grasp_network',
            weights_zh='third_party/edge_grasp_network/vn_edge_pretrained_para/checkpoints/*-ckpt-105.pt',
            limitations_zh='第三批评测中通过率低于 edgegrasp_std；本轮保持接口一致，未重复跑全量推理。',
        ),
        ModuleOption(
            option_id='graspgenx_moe',
            category_id='grasp_generation',
            title_zh='GraspGen-X GraspMoE（扩散 + 稀疏 OBB 融合）',
            summary_zh='绑定冻结 xarm_parallel_frozen 夹爪扫描体，融合扩散与稀疏 OBB 分支并由判别器统一打分。',
            impl_path='mobile_manipulator/grasping/generators/graspgenx.py::GraspGenXProtocolGenerator',
            availability='configurable',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w）',
            outputs_zh='list[GraspCandidateProposal]（graspgenx_xarm_parallel 约定，零平移法兰对齐）',
            env_deps_zh='env_graspgenx（PyTorch + CUDA + trimesh + diffusers）+ third_party/GraspGenX',
            weights_zh='generated/weights/graspgenx/graspgenx_checkpoints/',
            limitations_zh='必须 CUDA；对纯单侧遮挡点云存在内腔厚度估计偏差，仍须经独立碰撞审计。',
        ),
        ModuleOption(
            option_id='graspgenx_diff',
            category_id='grasp_generation',
            title_zh='GraspGen-X 纯扩散分支（Diffusion）',
            summary_zh='仅启用 GraspGen-X 扩散生成 + 判别器打分分支（关闭 OBB 分支）。',
            impl_path='mobile_manipulator/grasping/generators/graspgenx.py::GraspGenXProtocolGenerator',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w）',
            outputs_zh='list[GraspCandidateProposal]（graspgenx_xarm_parallel 约定）',
            env_deps_zh='env_graspgenx（PyTorch + CUDA + trimesh + diffusers）+ third_party/GraspGenX',
            weights_zh='generated/weights/graspgenx/graspgenx_checkpoints/',
            limitations_zh='必须 CUDA；与 graspgenx_moe 共享同一底层权重与夹爪定义。',
            example_zh='env_graspgenx/bin/python -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml --set grasp_generation.method=graspgenx_diff --set grasp_generation.params.num_grasps=64',
        ),
        ModuleOption(
            option_id='graspgenx_moe_dense_side',
            category_id='grasp_generation',
            title_zh='GraspGen-X GraspMoE 稠密侧抓对照版',
            summary_zh='启用官方 obb_density="dense-topandside" 检查货架侧抓候选补充效果。',
            impl_path='mobile_manipulator/grasping/generators/graspgenx.py::GraspGenXProtocolGenerator',
            availability='configurable',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='GraspObservationInput（在线 target_points_w）',
            outputs_zh='list[GraspCandidateProposal]',
            env_deps_zh='env_graspgenx（PyTorch + CUDA + trimesh）+ third_party/GraspGenX',
            weights_zh='generated/weights/graspgenx/graspgenx_checkpoints/',
            limitations_zh='推理开销高于稀疏版；历史第三批已验证。',
        ),
        ModuleOption(
            option_id='cached_proposals_readonly',
            category_id='grasp_generation',
            title_zh='历史候选缓存只读回放（非实时推理）',
            summary_zh='从历史原始候选 JSON（如 exp06_batch3）只读加载候选，显式标注 cached_readonly_replay，便于在基础环境复测下游筛选与规划。',
            impl_path='mobile_manipulator/grasping/generators/cached.py::CachedProposalsGenerator',
            availability='readonly_replay',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='cache_path（JSON 路径）+ case_id + n_views',
            outputs_zh='list[GraspCandidateProposal]（metadata.source_kind="cached_readonly_replay"）',
            env_deps_zh='基础 Python，零 GPU/Torch 依赖',
            limitations_zh='严格为历史静态缓存回放，严禁当作实时推理耗时或新观测预测结果。',
            example_zh='python3 -m mobile_manipulator.modules run --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml --set case_id=C08_shelf_mug_handle_back --set grasp_generation.method=cached_proposals_readonly --set grasp_generation.params.cache_path=generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json',
        ),
    ),
)

__all__ = [
    'CenteredAnalyticalGraspGenerator',
    'OffCenterAnalyticalGraspGenerator',
    'CachedProposalsGenerator',
    'make_grasp_generator',
    'create_grasp_generator',
    'GRASP_GENERATION_CATEGORY',
]
