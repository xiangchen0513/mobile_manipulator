"""课题 12 大功能模块统一目录、查询与配置驱动切换入口（零循环导入设计）。

注意：各能力包会导入 `mobile_manipulator.modules.spec`，因此本 `__init__.py` 绝不在顶层急切导入
`pipeline.py`（避免触发 `package -> modules.spec -> modules.__init__ -> pipeline -> package` 循环依赖），
而通过 PEP 562 `__getattr__` 按需暴露 `load_pipeline_config` 与 `run_configured_pipeline`。
"""
from __future__ import annotations

from typing import Any

from mobile_manipulator.modules.catalog import (
    get_category,
    get_option,
    list_categories,
    list_options,
    render_catalog_markdown,
)
from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleDependencyError,
    ModuleOption,
    UnsupportedCombinationError,
    VALID_AVAILABILITIES,
    VALID_VERIFICATION_STATUSES,
)


def __getattr__(name: str) -> Any:
    if name in (
        'CONFIG_PRECEDENCE_ORDER',
        'Infrastructure',
        'METHOD_ALLOWED_PARAMS',
        'list_profiles',
        'load_infrastructure',
        'validate_method_params',
    ):
        from mobile_manipulator.modules import infrastructure
        return getattr(infrastructure, name)
    if name in ('load_pipeline_config', 'run_configured_pipeline'):
        from mobile_manipulator.modules import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = [
    'CONFIG_PRECEDENCE_ORDER',
    'CategorySpec',
    'Infrastructure',
    'METHOD_ALLOWED_PARAMS',
    'ModuleConfigError',
    'ModuleDependencyError',
    'ModuleOption',
    'UnsupportedCombinationError',
    'VALID_AVAILABILITIES',
    'VALID_VERIFICATION_STATUSES',
    'get_category',
    'get_option',
    'list_categories',
    'list_options',
    'list_profiles',
    'load_infrastructure',
    'load_pipeline_config',
    'render_catalog_markdown',
    'run_configured_pipeline',
    'validate_method_params',
]
