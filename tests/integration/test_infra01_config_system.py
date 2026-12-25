"""R1 统一配置系统专项回归与反例测试（纯 CPU，无仿真、无 GPU）。

覆盖任务书 R1.1–R1.6 全部要求及 R1.5 全部 17 类配置反例：
1. 重复 YAML 键（主配置、algorithms、profiles、pipeline）
2. 重复 JSON 键与 JSON NaN / Infinity
3. 未知模块 ID
4. 跨类别模块 ID
5. 不存在的 profile
6. 错误参数类型（如 int 传 float/str/bool、bool 传 int/str）
7. bool("false") 等隐式类型转换
8. YAML/Python NaN 和 Infinity
9. 非法地图分辨率（<=0、>1.0、大于 extent 导致 0 体素）
10. 非法地图尺寸（负值、0、维度非 3）
11. 非法深度范围（depth_min_m >= depth_max_m、非正值）
12. 不合理的预算（max_iter/num_grasps/sample_number/max_return_grasps <= 0）
13. 字段拼写错误
14. 禁止的方法组合（静态拒绝，绝不通过实例化 GPU 后端触发）
15. 参数覆盖后重新校验（with_overrides / param_overrides）
16. 禁用模块后禁止静默调用（segmentation/mapping="none" 拒绝 create()，reachability="none" 返回 None）
17. 资源路径在仓库外工作目录可正确解析
18. config_valid vs backend_available 严格区分
19. 五层优先级与完整 provenance 溯源
20. 旧单文件 infrastructure.yaml (selection + params) 兼容读取
21. 注册表 12 类 / 6 类可配置方法一致性与零重型依赖导入
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mobile_manipulator.config.yaml_loader import (
    ConfigurationError,
    load_strict_json_text,
    load_strict_mapping_file,
    load_strict_yaml_text,
)
from mobile_manipulator.modules import (
    CONFIG_PRECEDENCE_ORDER,
    METHOD_ALLOWED_PARAMS,
    ModuleConfigError,
    UnsupportedCombinationError,
    get_category,
    get_option,
    list_categories,
    list_options,
    list_profiles,
    load_infrastructure,
    run_configured_pipeline,
    validate_method_params,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT


class TestR1ConfigSystemAndCounterexamples(unittest.TestCase):
    def test_17_counterexamples_strict_rejection(self) -> None:
        # 1. 重复 YAML 键
        with self.assertRaises(ConfigurationError):
            load_strict_yaml_text('a: 1\na: 2\n', location='<dup_yaml>')

        # 2. 重复 JSON 键 & JSON NaN / Infinity
        with self.assertRaises(ConfigurationError):
            load_strict_json_text('{"x": 1, "x": 2}', location='<dup_json>')
        with self.assertRaises(ConfigurationError):
            load_strict_json_text('{"x": NaN}', location='<nan_json>')
        with self.assertRaises(ConfigurationError):
            load_strict_json_text('{"x": Infinity}', location='<inf_json>')

        # 3. 未知模块 ID
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(overrides={'segmentation': 'nonexistent_seg_v99'})

        # 4. 跨类别模块 ID（把规划器填进 segmentation）
        with self.assertRaises(ModuleConfigError) as ctx_cross:
            load_infrastructure(overrides={'segmentation': 'curobo_grasp_planner'})
        self.assertIn('cross-category', str(ctx_cross.exception))

        # 5. 不存在的 profile
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(profile='does_not_exist_profile')

        # 6. 错误参数类型
        with self.assertRaises(ModuleConfigError):
            validate_method_params('ik', 'dls_constrained_ik', {'max_iter': '200'})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('ik', 'dls_constrained_ik', {'max_iter': 12.5})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('ik', 'dls_constrained_ik', {'max_iter': True})

        # 7. bool("false") 等隐式类型转换被严格拒绝
        with self.assertRaises(ModuleConfigError):
            validate_method_params('grasp_generation', 'offcenter_analytical', {'enable_front_offset': 'false'})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('grasp_generation', 'offcenter_analytical', {'enable_front_offset': 0})

        # 8. NaN 和 Infinity
        with self.assertRaises(ModuleConfigError):
            validate_method_params('ik', 'dls_constrained_ik', {'damping': float('nan')})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('ik', 'dls_constrained_ik', {'pos_tol': float('inf')})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'grid_center_w': [0.0, float('nan'), 0.5]})

        # 9. 非法地图分辨率
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'voxel_size_m': 0.0})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'voxel_size_m': -0.02})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'curobo_v2_mapper', {'esdf_voxel_size_m': 2.0})
        with self.assertRaises(ModuleConfigError):
            validate_method_params(
                'mapping',
                'nvblox_torch_mapper',
                {'extent_meters_xyz': [0.02, 1.0, 1.0], 'esdf_voxel_size_m': 0.1},
            )

        # 10. 非法地图尺寸
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'extent_meters_xyz': [1.0, -0.5, 1.0]})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'extent_meters_xyz': [1.0, 1.0]})

        # 11. 非法深度范围
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'depth_min_m': 2.5, 'depth_max_m': 2.5})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'curobo_v2_mapper', {'depth_min_m': 3.0, 'depth_max_m': 1.5})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('mapping', 'nvblox_torch_mapper', {'depth_min_m': -0.1})

        # 12. 不合理预算
        with self.assertRaises(ModuleConfigError):
            validate_method_params('ik', 'dls_constrained_ik', {'max_iter': 0})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('grasp_generation', 'edgegrasp_std', {'sample_number': 0})
        with self.assertRaises(ModuleConfigError):
            validate_method_params('grasp_planning', 'curobo_grasp_planner', {'num_trajopt_seeds': -1})

        # 13. 字段拼写错误
        with self.assertRaises(ModuleConfigError) as ctx_typo:
            validate_method_params('segmentation', 'yoloe_text_seg', {'match_mod': 'broad'})
        self.assertIn('unknown parameter', str(ctx_typo.exception))

        # 14. 禁止的方法组合（静态拒绝，绝不触碰 GPU/torch 实例化）
        with self.assertRaises(UnsupportedCombinationError):
            load_infrastructure(
                profile='cpu_baseline',
                param_overrides={'dls_constrained_ik': {'require_scene_collision': True}},
            )
        with self.assertRaises(UnsupportedCombinationError):
            load_infrastructure(
                profile='cpu_baseline',
                param_overrides={'self_grasp_planner_6d': {'ik_backend': 'curobo_batch_ik'}},
            )
        with self.assertRaises(UnsupportedCombinationError):
            load_infrastructure(
                profile='gpu_research',
                param_overrides={'curobo_grasp_planner': {'ik_backend': 'dls_constrained_ik'}},
            )
        with self.assertRaises(UnsupportedCombinationError):
            load_infrastructure(
                profile='gpu_research',
                param_overrides={'nvblox_torch_mapper': {'device': 'cpu'}},
            )
        # 通过旧 pipeline 入口也必须静态拒绝，不可尝试实例化 GPU planner
        with self.assertRaises(UnsupportedCombinationError):
            run_configured_pipeline({
                'mode': 'grasp_generation',
                'case_id': 'C06_shelf_mug_handle_side',
                'grasp_generation': {'method': 'centered_analytical', 'params': {}},
                'grasp_planning': {'method': 'curobo_grasp_planner', 'params': {'ik_backend': 'dls_constrained_ik'}},
            })

        # 15. 参数覆盖后强制重新校验
        base = load_infrastructure(profile='cpu_baseline')
        with self.assertRaises(ModuleConfigError):
            base.with_overrides(param_overrides={'ik.max_iter': -5})
        with self.assertRaises(ModuleConfigError):
            base.with_overrides(param_overrides={'offcenter_analytical': {'unknown_typo_flag': True}})

        # 16. 禁用模块禁止静默调用
        self.assertTrue(base.is_disabled('segmentation'))
        self.assertTrue(base.is_disabled('mapping'))
        self.assertIsNone(base.create('reachability'))
        with self.assertRaises(ModuleConfigError):
            base.create('segmentation')
        with self.assertRaises(ModuleConfigError):
            base.create('mapping')
        self.assertIsNone(base.create('segmentation', allow_disabled=True))
        self.assertIsNone(base.create('mapping', allow_disabled=True))
        # 对禁用类别设置参数同样被拒绝
        with self.assertRaises(ModuleConfigError):
            base.with_overrides(param_overrides={'mapping.voxel_size_m': 0.02})

    def test_pipeline_strict_file_rejects_duplicate_json_and_yaml_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dup_json = Path(td) / 'dup.json'
            dup_json.write_text('{"mode": "ik", "mode": "full_plan"}', encoding='utf-8')
            with self.assertRaises(ModuleConfigError):
                run_configured_pipeline(dup_json)

            dup_yaml = Path(td) / 'dup.yaml'
            dup_yaml.write_text('mode: ik\nmode: full_plan\n', encoding='utf-8')
            with self.assertRaises(ModuleConfigError):
                run_configured_pipeline(dup_yaml)

    def test_six_layer_precedence_and_provenance(self) -> None:
        self.assertEqual(
            CONFIG_PRECEDENCE_ORDER,
            ('algorithm_defaults', 'scene_workspace', 'main_config', 'profile', 'experiment_overrides', 'caller_overrides'),
        )
        infra = load_infrastructure(
            profile='gpu_research',
            experiment_overrides={
                'selection': {'grasp_generation': 'offcenter_analytical'},
                'params': {'yoloe_text_seg': {'match_mode': 'strict'}, 'offcenter_analytical': {'palm_min_gap_m': 0.008}},
            },
            overrides={'grasp_planning': 'self_grasp_planner_6d'},
            param_overrides={'yoloe_text_seg.conf_thresh': 0.35},
        )
        prov = infra.provenance()
        self.assertEqual(prov['categories']['segmentation']['method'], 'yoloe_text_seg')
        self.assertEqual(prov['categories']['segmentation']['method_source'], 'profile:gpu_research')
        self.assertEqual(prov['categories']['segmentation']['param_sources']['match_mode'], 'experiment_overrides')
        self.assertEqual(prov['categories']['segmentation']['param_sources']['conf_thresh'], 'caller_overrides')
        self.assertEqual(prov['categories']['grasp_generation']['method'], 'offcenter_analytical')
        self.assertEqual(prov['categories']['grasp_generation']['method_source'], 'experiment_overrides')
        self.assertEqual(prov['categories']['grasp_planning']['method'], 'self_grasp_planner_6d')
        self.assertEqual(prov['categories']['grasp_planning']['method_source'], 'caller_overrides')
        # 切换后端后不继承上一后端参数（edgegrasp_std 参数不得串入 offcenter_analytical）
        self.assertNotIn('sample_number', infra.section('grasp_generation')['params'])
        self.assertAlmostEqual(infra.section('grasp_generation')['params']['palm_min_gap_m'], 0.008)

    def test_three_profiles_and_config_valid_vs_backend_available(self) -> None:
        profs = {p['profile_id']: p for p in list_profiles()}
        self.assertTrue({'cpu_baseline', 'gpu_research', 'controlled_oracle'}.issubset(profs.keys()))
        self.assertFalse(profs['cpu_baseline']['requires_gpu'])
        self.assertFalse(profs['cpu_baseline']['controlled_oracle'])
        self.assertTrue(profs['gpu_research']['requires_gpu'])
        self.assertTrue(profs['controlled_oracle']['controlled_oracle'])
        self.assertFalse(profs['controlled_oracle']['online_autonomous_eligible'])

        cpu_h = load_infrastructure(profile='cpu_baseline').inspect_health()
        self.assertTrue(cpu_h['config_valid'])
        self.assertTrue(cpu_h['all_enabled_backends_available_in_current_env'])
        self.assertFalse(cpu_h['controlled_oracle'])
        self.assertFalse(cpu_h['eligible_for_physical_submission'])

        oracle_h = load_infrastructure(profile='controlled_oracle').inspect_health()
        self.assertTrue(oracle_h['config_valid'])
        self.assertTrue(oracle_h['controlled_oracle'])
        self.assertFalse(oracle_h['categories']['segmentation']['online_safe'])

        gpu_h = load_infrastructure(profile='gpu_research').inspect_health()
        self.assertTrue(gpu_h['config_valid'])
        self.assertGreaterEqual(len(gpu_h['cross_env_isolation_warnings']), 1)
        # 在纯 CPU 无 torch 环境中，gpu_research 配置合法但隔离后端不可用（严格区分 config_valid 与 backend_available）
        self.assertTrue(gpu_h['categories']['mapping']['config_valid'])
        self.assertFalse(gpu_h['categories']['mapping']['backend_available'])

    def test_legacy_single_file_yaml_compatibility(self) -> None:
        legacy_yaml = (
            'selection:\n'
            '  segmentation: yolo26_coco_seg\n'
            '  mapping: curobo_v2_mapper\n'
            '  grasp_generation: centered_analytical\n'
            '  reachability: none\n'
            '  ik: dls_constrained_ik\n'
            '  grasp_planning: self_grasp_planner_6d\n'
            'params:\n'
            '  yolo26_coco_seg:\n'
            '    match_mode: strict\n'
            '  centered_analytical:\n'
            '    palm_min_gap_m: 0.006\n'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'legacy_infra.yaml'
            p.write_text(legacy_yaml, encoding='utf-8')
            infra = load_infrastructure(p)
            self.assertEqual(infra.selected_method('segmentation'), 'yolo26_coco_seg')
            self.assertEqual(infra.section('segmentation')['params']['match_mode'], 'strict')
            self.assertAlmostEqual(infra.section('grasp_generation')['params']['palm_min_gap_m'], 0.006)
            self.assertEqual(infra.section('reachability'), {'prior': 'none', 'params': {}})

    def test_out_of_repo_cwd_and_lightweight_import(self) -> None:
        code = (
            'import sys, json\n'
            'from mobile_manipulator.modules import load_infrastructure\n'
            'infra = load_infrastructure(profile="gpu_research", param_overrides={"comfort_rm4d": {"map_path": "generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz"}})\n'
            'health = infra.inspect_health()\n'
            'heavy = [m for m in ("torch", "curobo", "nvblox_torch", "ultralytics", "isaacsim", "omni") if m in sys.modules]\n'
            'print(json.dumps({"heavy": heavy, "config_valid": health["config_valid"], "map_path": infra.section("reachability")["params"]["map_path"], "rm4d_avail": health["categories"]["reachability"]["backend_available"]}))\n'
        )
        env = dict(os.environ)
        env['PYTHONPATH'] = str(MOBILE_MANIPULATOR_ROOT)
        env['CUDA_VISIBLE_DEVICES'] = ''
        proc = subprocess.run(
            [sys.executable, '-B', '-c', code],
            cwd='/tmp',
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        self.assertEqual(payload['heavy'], [])
        self.assertTrue(payload['config_valid'])
        self.assertTrue(Path(payload['map_path']).is_absolute())
        self.assertTrue(payload['map_path'].startswith(str(MOBILE_MANIPULATOR_ROOT)))

    def test_registry_consistency_and_non_configurable_rejection(self) -> None:
        cats = list_categories()
        self.assertEqual(len(cats), 12)
        configurable_cats = [c for c in cats if c.switchable_via_config]
        self.assertEqual(len(configurable_cats), 6)

        # 所有 configurable 方法都在 METHOD_ALLOWED_PARAMS 中登记了精确参数 schema
        for opt in list_options(availability='configurable'):
            self.assertIn(opt.option_id, METHOD_ALLOWED_PARAMS)

        # standalone_only 和 historical_experiment 绝不可冒充可配置模块被 load_infrastructure 接受
        for opt in list_options():
            if opt.availability in ('standalone_only', 'historical_experiment', 'readonly_replay', 'reserved_slot'):
                if opt.category_id in {'segmentation', 'mapping', 'grasp_generation', 'reachability', 'ik', 'grasp_planning'}:
                    with self.assertRaises(ModuleConfigError):
                        load_infrastructure(overrides={opt.category_id: opt.option_id})


if __name__ == '__main__':
    unittest.main()
