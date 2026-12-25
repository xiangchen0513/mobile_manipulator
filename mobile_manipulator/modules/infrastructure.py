"""统一选择算法，在各自的 Python 环境中按需调用现有工厂。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping

import yaml

from mobile_manipulator.config.yaml_loader import ConfigurationError, _UniqueKeyLoader
from mobile_manipulator.modules.catalog import list_options
from mobile_manipulator.modules.spec import ModuleConfigError
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_CONFIG = MOBILE_MANIPULATOR_ROOT / 'mobile_manipulator/config/infrastructure.yaml'

# 配置中只接受目录中的方法 ID，工厂路径由项目代码固定。
_FACTORIES = {
    'segmentation': ('perception.segmentation', 'create_segmenter'),
    'mapping': ('perception.mappers.factory', 'create_volumetric_mapper'),
    'grasp_generation': ('grasping.generators', 'create_grasp_generator'),
    'reachability': ('kinematics.reachability', 'create_reachability_prior'),
    'ik': ('kinematics.ik', 'create_ik_solver'),
    'grasp_planning': ('planning.grasp_planners', 'create_grasp_planner'),
}


@dataclass(frozen=True)
class Infrastructure:
    """保存一次加载的选择；各 worker 只构造所需模块，实例生命周期由调用方管理。"""

    _sections: dict[str, dict[str, Any]]

    def section(self, category: str) -> dict[str, Any]:
        """返回可直接传入现有 run_configured_pipeline 的独立配置段。"""
        if category not in self._sections:
            raise ModuleConfigError(f'Unknown infrastructure category: {category!r}')
        return deepcopy(self._sections[category])

    def resolved_config(self) -> dict[str, dict[str, Any]]:
        return deepcopy(self._sections)

    def create(self, category: str) -> Any:
        spec = self.section(category)
        module, factory = _FACTORIES[category]
        create = getattr(import_module('mobile_manipulator.' + module), factory)
        key = 'prior' if category == 'reachability' else 'method'
        return create(spec[key], **spec['params'])


def load_infrastructure(
    config: str | Path = DEFAULT_CONFIG, *, overrides: Mapping[str, str] | None = None,
) -> Infrastructure:
    """解析选择及每个方法独有的参数。加载配置不初始化网络、仿真或 GPU。"""
    path = Path(config).expanduser()
    try:
        data = yaml.load(path.read_text(encoding='utf-8'), Loader=_UniqueKeyLoader)
    except (yaml.YAMLError, ConfigurationError) as exc:
        raise ModuleConfigError(f'{path}: {exc}') from exc
    if not isinstance(data, dict) or set(data) - {'selection', 'params'}:
        raise ModuleConfigError(f'{path}: expected selection and optional params')
    choices, params = data.get('selection'), data.get('params', {})
    if not isinstance(choices, dict) or set(choices) != set(_FACTORIES):
        raise ModuleConfigError(f'{path}: selection requires exactly {list(_FACTORIES)}')
    if not isinstance(params, dict):
        raise ModuleConfigError(f'{path}: params must be a mapping by method ID')

    valid = {o.option_id: o.category_id for o in list_options(availability='configurable')}
    valid['none'] = 'reachability'
    for method, options in params.items():
        if method not in valid or not isinstance(options, dict) or (method == 'none' and options):
            raise ModuleConfigError(f'{path}: invalid params section for {method!r}')

    sections = {}
    for category, method in {**choices, **(overrides or {})}.items():
        if category not in _FACTORIES or not isinstance(method, str) or valid.get(method) != category:
            available = [k for k, v in valid.items() if v == category]
            raise ModuleConfigError(f'{path}: invalid {category}={method!r}, choices: {available}')
        options = deepcopy(params.get(method, {}))
        for key in ('weights_path', 'checkpoint_path', 'map_path'):
            if key in options:
                if not isinstance(options[key], str) or not options[key].strip():
                    raise ModuleConfigError(f'{method}.{key} requires a nonempty path')
                options[key] = str(MOBILE_MANIPULATOR_ROOT / Path(options[key]).expanduser())
        key = 'prior' if category == 'reachability' else 'method'
        sections[category] = {key: method, 'params': options}
    return Infrastructure(sections)
