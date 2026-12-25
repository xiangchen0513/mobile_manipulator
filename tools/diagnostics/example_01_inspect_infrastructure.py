#!/usr/bin/env python3
"""示例一（纯 CPU，无 Isaac Sim / 无 GPU）：查看默认基础设施配置、全部可选择模块与环境体检。

运行方式（仓库根目录或任意目录均可）：
  PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_01_inspect_infrastructure.py
"""
from __future__ import annotations

import json

from mobile_manipulator.modules import (
    Infrastructure,
    list_categories,
    list_profiles,
    load_infrastructure,
)


def main() -> int:
    infra = load_infrastructure()
    health = infra.inspect_health()
    avail = Infrastructure.list_available_methods()
    profiles = [p['profile_id'] for p in list_profiles()]
    categories = [f'{c.order:02d}:{c.category_id}({len(c.options)})' for c in list_categories()]

    report = {
        'example': 'example_01_inspect_infrastructure',
        'actual_algorithms_called': ['load_infrastructure', 'inspect_health', 'list_categories', 'list_profiles'],
        'data_kind': 'static_yaml_config_and_registry_metadata_only',
        'external_weights_or_env_required': 'none_for_inspection (GPU backends require isolated Conda envs as listed in doctor)',
        'collision_checked': False,
        'eligible_for_physical_submission': False,
        'physical_executed': None,
        'physical_success': None,
        'default_selection': {cat: infra.selected_method(cat) for cat in avail},
        'available_profiles': profiles,
        'available_configurable_methods': avail,
        'twelve_categories_summary': categories,
        'health_summary': {
            'config_valid': health['config_valid'],
            'controlled_oracle': health['controlled_oracle'],
            'all_enabled_backends_available_in_current_env': health['all_enabled_backends_available_in_current_env'],
            'cross_env_isolation_warnings': health['cross_env_isolation_warnings'],
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
