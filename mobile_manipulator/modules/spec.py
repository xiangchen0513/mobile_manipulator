"""模块目录元数据契约与严格配置/依赖异常定义（纯 Python 标准库，零重依赖）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ModuleConfigError(ValueError):
    """非法模块 ID、未知配置字段或参数类型错误（禁止静默回退）。"""


class ModuleDependencyError(RuntimeError):
    """缺少可选运行环境、第三方源码、CUDA 或预训练权重（禁止静默替换）。"""


class UnsupportedCombinationError(ValueError):
    """请求了模块不支持的能力组合或非法内部绑定覆盖（禁止静默忽略）。"""


# 合法可用性分类（严格区分可配置运行、仅独立调用、只读回放、历史实验、预留接口）
VALID_AVAILABILITIES: tuple[str, ...] = (
    'configurable',          # 可通过统一工厂/YAML 配置实际切换运行
    'standalone_only',       # 可独立导入/调用，暂不作为统一配置替换项（如单实现/仿真执行器）
    'readonly_replay',       # 只读观测回放或历史候选缓存加载（绝不冒充实时推理）
    'historical_experiment', # 仅在历史实验脚本内索引路径（公共包不反向导入 launch）
    'reserved_slot',         # 预留插槽/待研究方向（需外部 predict_fn 或尚未实现）
)

# 合法验证状态（严格区分当前环境已实测 vs 独立环境已实测 vs 仅历史验证 vs 未验证）
VALID_VERIFICATION_STATUSES: tuple[str, ...] = (
    'verified_base_env',      # 已在当前基础 Python 环境（无 Isaac/CUDA/Torch）离线验证
    'verified_dedicated_env', # 已在独立 conda 环境（env_curobo / env_edgegrasp / env_graspgenx）离线验证
    'verified_historical',    # 历史批次已验证，本轮仅做接口/路径核对（如物理执行未启动 Isaac）
    'unverified',             # 尚未验证或预留能力
)


@dataclass(frozen=True)
class ModuleOption:
    """单个具体算法/实现的轻量元数据描述（按类就近维护，按需加载实现）。"""
    option_id: str
    category_id: str
    title_zh: str
    summary_zh: str
    impl_path: str
    availability: str
    verification_status: str
    online_safe: bool
    inputs_zh: str
    outputs_zh: str
    env_deps_zh: str
    weights_zh: str = '无'
    limitations_zh: str = '无'
    example_zh: str = ''
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.availability not in VALID_AVAILABILITIES:
            raise ValueError(f'Invalid availability={self.availability!r} for {self.option_id}')
        if self.verification_status not in VALID_VERIFICATION_STATUSES:
            raise ValueError(f'Invalid verification_status={self.verification_status!r} for {self.option_id}')


@dataclass(frozen=True)
class CategorySpec:
    """课题 12 大功能能力之一的轻量定义。"""
    category_id: str
    order: int
    title_zh: str
    package_path: str
    summary_zh: str
    switchable_via_config: bool
    options: tuple[ModuleOption, ...]
    notes_zh: str = ''
