"""CPU 示例 5：展示仅替换分割器、仅替换建图器，以及将两类正式场景世界工作区显式绑定到建图后端。

说明：
- 实际调用：统一配置解析引擎 `load_infrastructure`、两类正式场景工厂 `get_formal_scene_cfg` /
  `build_constrained_shelf_scene_cfg` 与建图工作区推导 `derive_mapping_workspace_from_scene`；
- 纯 CPU 离线解析与校验：不导入 torch/GPU/Isaac、不加载权重、无碰撞验证、无物理执行；
- 运行：`PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_05_config_swap_and_scene_workspace.py`
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.modules import load_infrastructure
from mobile_manipulator.scene.constrained_shelf import build_constrained_shelf_scene_cfg


def main() -> int:
    # 1) 仅替换分割器：yoloe_text_seg -> yolo26_coco_seg（其他五类保持默认）
    seg_only = load_infrastructure(overrides={'segmentation': 'yolo26_coco_seg'})
    # 2) 仅替换建图器：nvblox_torch_mapper -> curobo_v2_mapper（不继承 nvblox 的 truncation_distance_vox）
    map_only = load_infrastructure(overrides={'mapping': 'curobo_v2_mapper'})
    # 3) 显式绑定两类正式场景与平移场景的世界坐标建图工作区（不再静默沿用旧 C06 世界中心）
    open_table = load_infrastructure(scene='open_table_50')
    shelf_35 = load_infrastructure(scene='constrained_shelf_35')
    shifted_shelf_cfg = build_constrained_shelf_scene_cfg(
        asset_pack='builtin', front_edge_x_m=1.40, center_y_m=0.30, support_height_m=0.55,
    )
    shifted_nv = load_infrastructure(scene=shifted_shelf_cfg)
    shifted_cu = shifted_nv.with_overrides(overrides={'mapping': 'curobo_v2_mapper'})

    report = {
        'example': 'example_05_config_swap_and_scene_workspace',
        'physical_executed': None,
        'physical_success': None,
        'eligible_for_physical_submission': False,
        'swap_only_segmentation': {
            'segmentation': seg_only.section('segmentation'),
            'resolved_weights_path': seg_only.provenance()['categories']['segmentation']['resolved_paths'].get('weights_path'),
            'overridden_from_main': seg_only.provenance()['overridden_from_main'],
        },
        'swap_only_mapping': {
            'mapping': map_only.section('mapping'),
            'overridden_from_main': map_only.provenance()['overridden_from_main'],
        },
        'scene_mapping_workspaces': {
            'open_table_50': open_table.provenance()['mapping_workspace'],
            'constrained_shelf_35': shelf_35.provenance()['mapping_workspace'],
            'shifted_shelf_nvblox': shifted_nv.provenance()['mapping_workspace'],
            'shifted_shelf_curobo': shifted_cu.provenance()['mapping_workspace'],
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
