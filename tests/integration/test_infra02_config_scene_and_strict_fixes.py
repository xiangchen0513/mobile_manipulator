"""infra02 配置纠错、两类场景收敛、退役清理与两处严格入口专项回归测试（纯 CPU）。"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from mobile_manipulator.evaluation.strict_episode_eval import (
    evaluate_neighbor_disturbance_sequence,
    evaluate_strict_episode_posthoc,
)
from mobile_manipulator.modules import (
    ModuleConfigError,
    ModuleDependencyError,
    UnsupportedCombinationError,
    list_profiles,
    load_infrastructure,
)
from mobile_manipulator.modules.infrastructure import DEFAULT_CONFIG
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.perception.mappers.factory import resolve_mapper_workspace_kwargs
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT
from mobile_manipulator.scene.catalog import (
    FORMAL_SCENE_NAMES,
    PUBLIC_SCENE_NAMES,
    get_formal_scene_cfg,
    resolve_legacy_scene_cfg,
)
from mobile_manipulator.scene.constrained_shelf import (
    ConstrainedShelfSceneCfg,
    build_constrained_shelf_scene_cfg,
)
from mobile_manipulator.scene.open_table import (
    OpenTableSceneCfg,
    build_open_table_scene_cfg,
)
from mobile_manipulator.scene.scene_cfg import SCENE_NAMES, get_scene_cfg
from mobile_manipulator.scene.shared.assets import BUILTIN_OBJECT_SPECS
from mobile_manipulator.scene.shared.workspace import (
    C06_LEGACY_MAPPING_WORKSPACE,
    derive_mapping_workspace_from_scene,
)
from mobile_manipulator.scene.unified_shelf_scene import UnifiedShelfSceneCfg
from mobile_manipulator.scene.usd_collision_validator import build_static_fixture_shapes
from mobile_manipulator.sim.gui_cli import RETIRED_GUI_FLAGS, build_gui_parser, parse_gui_args
from mobile_manipulator.tasks.strict_grasp_executor import (
    execute_grasp_6dof_strict,
    move_arm_tracked_strict,
    wait_gripper_command_strict,
)


def _boxes_sha16(shapes: list[dict]) -> str:
    return hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()[:16]


class TestInfra02ConfigCorrectness(unittest.TestCase):
    def test_missing_algorithms_dir_and_missing_algorithm_file_fail(self) -> None:
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(algorithms_dir='not_a_directory')
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 复制除 mapping.yaml 外的 5 份算法文件 -> 必须报缺文件错
            src_alg = MOBILE_MANIPULATOR_ROOT / 'mobile_manipulator/config/algorithms'
            for fp in src_alg.glob('*.yaml'):
                if fp.name != 'mapping.yaml':
                    shutil.copy2(fp, td_path / fp.name)
            with self.assertRaisesRegex(ModuleConfigError, 'mapping.yaml'):
                load_infrastructure(algorithms_dir=td_path)

    def test_with_overrides_a_to_b_to_a_restores_params_and_preserves_original(self) -> None:
        p = load_infrastructure(param_overrides={'segmentation.match_mode': 'strict'})
        self.assertEqual(p.section('segmentation'), {'method': 'yoloe_text_seg', 'params': {'match_mode': 'strict'}})

        p_b = p.with_overrides(overrides={'segmentation': 'yolo26_coco_seg'})
        # B 不继承 A 的参数
        self.assertEqual(p_b.section('segmentation'), {'method': 'yolo26_coco_seg', 'params': {'match_mode': 'broad'}})
        # A 仍保存在 inactive_method_params 中并标明未生效
        inactive = p_b.provenance()['inactive_method_params']
        self.assertIn('yoloe_text_seg', inactive)
        self.assertFalse(inactive['yoloe_text_seg']['active'])
        self.assertEqual(inactive['yoloe_text_seg']['params']['match_mode'], 'strict')

        # A -> B -> A 严格回到 strict，且原对象 p 未变
        q = p_b.with_overrides(overrides={'segmentation': 'yoloe_text_seg'})
        self.assertEqual(q.section('segmentation'), {'method': 'yoloe_text_seg', 'params': {'match_mode': 'strict'}})
        self.assertEqual(p.section('segmentation'), {'method': 'yoloe_text_seg', 'params': {'match_mode': 'strict'}})

        # 4) 严格检查六层优先级冲突、显式 mapping_workspace、直接/派生一致性、空场清除及场景结构摘要
        from mobile_manipulator.modules import CONFIG_PRECEDENCE_ORDER
        self.assertEqual(
            CONFIG_PRECEDENCE_ORDER,
            ('algorithm_defaults', 'scene_workspace', 'main_config', 'profile', 'experiment_overrides', 'caller_overrides'),
        )
        # 显式不存在 profiles_dir 与非法 scene={} / 退役名 tabletop40 均拒绝
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(profiles_dir='not_a_directory')
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(scene={})
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(scene='tabletop40')
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(scene='open_table_50').with_overrides(scene={})
        # 场景与 mapping_workspace.scene_id 冲突必拒
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(
                scene='constrained_shelf_35',
                mapping_workspace={'frame_id': 'world', 'scene_id': 'open_table_50', 'grid_center_w': [9.0, 0.0, 0.0], 'extent_meters_xyz': [0.8, 0.8, 0.6]},
            )
        # 切到 empty 清除前一场景工作区绑定，与直接 load(scene='empty') 完全一致
        direct_empty = load_infrastructure(scene='empty')
        derived_empty = load_infrastructure(scene='open_table_50').with_overrides(scene='empty')
        self.assertEqual(direct_empty.resolved_config(), derived_empty.resolved_config())
        self.assertEqual(direct_empty.provenance()['mapping_workspace'], derived_empty.provenance()['mapping_workspace'])
        self.assertEqual(derived_empty.provenance()['mapping_workspace']['grid_center_w'], [1.05, 0.0, 0.72])
        self.assertEqual(derived_empty.provenance()['mapping_workspace']['grid_center_source'], 'algorithms/mapping.yaml')
        # 调用方参数覆盖与场景绑定顺序无关（直接与派生一致）
        ov_ctr = {'mapping.grid_center_w': [1.16, 0.0, 0.74]}
        a_dir = load_infrastructure(scene='open_table_50', param_overrides=ov_ctr)
        a_der = load_infrastructure(param_overrides=ov_ctr).with_overrides(scene='open_table_50')
        self.assertEqual(a_dir.resolved_factory_kwargs('mapping')['grid_center_w'], [1.16, 0.0, 0.74])
        self.assertEqual(a_der.resolved_factory_kwargs('mapping')['grid_center_w'], [1.16, 0.0, 0.74])
        self.assertEqual(a_dir.resolved_config(), a_der.resolved_config())
        # 六层同时冲突：algorithm_defaults < scene_workspace < explicit mapping_workspace < main_config < profile < experiment < caller
        for map_backend in ('nvblox_torch_mapper', 'curobo_v2_mapper'):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                main_p = td_p / 'main.yaml'
                main_p.write_text(
                    'selection:\n'
                    '  segmentation: yoloe_text_seg\n'
                    f'  mapping: {map_backend}\n'
                    '  grasp_generation: edgegrasp_std\n'
                    '  reachability: comfort_rm4d\n'
                    '  ik: dls_constrained_ik\n'
                    '  grasp_planning: curobo_grasp_planner\n'
                    f'params:\n  {map_backend}:\n    grid_center_w: [1.14, 0.0, 0.71]\n',
                    encoding='utf-8',
                )
                prof_p = td_p / 'prof.yaml'
                prof_p.write_text(
                    'profile_id: prof_test\n'
                    f'selection:\n  mapping: {map_backend}\n'
                    f'params:\n  {map_backend}:\n    grid_center_w: [1.16, 0.0, 0.74]\n',
                    encoding='utf-8',
                )
                # 显式 mapping_workspace 高于自动推导并记录来源
                exp_ws = load_infrastructure(
                    scene='constrained_shelf_35',
                    overrides={'mapping': map_backend},
                    mapping_workspace={
                        'frame_id': 'world',
                        'scene_id': 'constrained_shelf_35',
                        'grid_center_w': [1.12, 0.05, 0.70],
                        'extent_meters_xyz': [0.9, 1.1, 0.65],
                        'source': 'custom_roi',
                    },
                )
                self.assertEqual(exp_ws.resolved_factory_kwargs('mapping')['grid_center_w'], [1.12, 0.05, 0.70])
                self.assertIn('explicit_mapping_workspace', exp_ws.provenance()['mapping_workspace']['grid_center_source'])
                # main_config > scene_workspace
                r_main = load_infrastructure(main_p, scene='constrained_shelf_35')
                self.assertEqual(r_main.resolved_factory_kwargs('mapping')['grid_center_w'], [1.14, 0.0, 0.71])
                # profile > main_config > scene_workspace
                r_prof = load_infrastructure(main_p, profile=prof_p, scene='constrained_shelf_35')
                self.assertEqual(r_prof.resolved_factory_kwargs('mapping')['grid_center_w'], [1.16, 0.0, 0.74])
                # experiment_overrides > profile
                r_exp = load_infrastructure(
                    main_p, profile=prof_p, scene='constrained_shelf_35',
                    experiment_overrides={'params': {f'{map_backend}.grid_center_w': [1.18, 0.0, 0.76]}},
                )
                self.assertEqual(r_exp.resolved_factory_kwargs('mapping')['grid_center_w'], [1.18, 0.0, 0.76])
                # caller_overrides > experiment_overrides
                r_call = load_infrastructure(
                    main_p, profile=prof_p, scene='constrained_shelf_35',
                    experiment_overrides={'params': {f'{map_backend}.grid_center_w': [1.18, 0.0, 0.76]}},
                    param_overrides={f'{map_backend}.grid_center_w': [1.20, 0.0, 0.78]},
                )
                self.assertEqual(r_call.resolved_factory_kwargs('mapping')['grid_center_w'], [1.20, 0.0, 0.78])
        # 修改场景结构开关或灯光开关时，provenance()['scene'] 必须反映真实变化
        sh_std = load_infrastructure(scene=build_constrained_shelf_scene_cfg(asset_pack='builtin'))
        sh_nowall = load_infrastructure(scene=build_constrained_shelf_scene_cfg(asset_pack='builtin', include_side_walls=False))
        self.assertNotEqual(sh_std.provenance()['scene'], sh_nowall.provenance()['scene'])
        self.assertNotEqual(sh_std.provenance()['scene']['static_geometry_sha256'], sh_nowall.provenance()['scene']['static_geometry_sha256'])
        self.assertEqual(sh_std.provenance()['scene']['n_static_parts'], 37)
        self.assertEqual(sh_nowall.provenance()['scene']['n_static_parts'], 31)
        tb_std = load_infrastructure(scene=build_open_table_scene_cfg(asset_pack='builtin'))
        tb_nolight = load_infrastructure(scene=build_open_table_scene_cfg(asset_pack='builtin', enable_indoor_lighting=False))
        self.assertNotEqual(tb_std.provenance()['scene'], tb_nolight.provenance()['scene'])
        self.assertFalse(tb_nolight.provenance()['scene']['enable_indoor_lighting'])

    def test_all_six_categories_traversal_disable_restore_and_heavy_deps(self) -> None:
        base = load_infrastructure()
        avail = base.list_available_methods()
        self.assertEqual(len(avail), 6)
        for cat, methods in avail.items():
            for mid in methods:
                with self.subTest(category=cat, method=mid):
                    derived = base.with_overrides(overrides={cat: mid})
                    self.assertEqual(derived.selected_method(cat), mid)
                    restored = derived.with_overrides(overrides={cat: base.selected_method(cat)})
                    self.assertEqual(restored.selected_method(cat), base.selected_method(cat))
                    if mid == 'none':
                        self.assertTrue(derived.is_disabled(cat))
                        if cat == 'reachability':
                            self.assertIsNone(derived.create(cat))
                        else:
                            with self.assertRaises(ModuleConfigError):
                                derived.create(cat)
                    else:
                        h = derived.inspect_health()['categories'][cat]
                        self.assertTrue(h['config_valid'])
                        self.assertIn('dependencies_available', h)
                        self.assertIn('resources_available', h)
                        self.assertIn('runtime_verified', h)
                        if not h['dependencies_available']:
                            with self.assertRaises(ModuleDependencyError):
                                derived.create(cat)

    def test_non_selected_param_typos_and_cross_layer_bounds_both_orders(self) -> None:
        with self.assertRaisesRegex(ModuleConfigError, 'imgsz_typo'):
            load_infrastructure(param_overrides={'yolo26_coco_seg.imgsz_typo': 123})
        with self.assertRaises(ModuleConfigError):
            load_infrastructure(param_overrides={'yolo26_coco_seg.imgsz': 'not_int'})

        with tempfile.TemporaryDirectory() as td:
            c = Path(td) / 'custom.yaml'
            d = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding='utf-8'))
            # 顺序 1：主配置 depth_max=4.0 + 实验覆盖 depth_min=3.0 -> 合法
            d['params'] = {'nvblox_torch_mapper': {'depth_max_m': 4.0}}
            c.write_text(yaml.safe_dump(d), encoding='utf-8')
            r1 = load_infrastructure(c, experiment_overrides={'params': {'mapping.depth_min_m': 3.0}})
            self.assertEqual(r1.section('mapping')['params']['depth_min_m'], 3.0)
            self.assertEqual(r1.section('mapping')['params']['depth_max_m'], 4.0)

            # 顺序 2：主配置 depth_min=3.0 + 调用方覆盖 depth_max=4.0 -> 同样合法
            d['params'] = {'nvblox_torch_mapper': {'depth_min_m': 3.0}}
            c.write_text(yaml.safe_dump(d), encoding='utf-8')
            r2 = load_infrastructure(c, param_overrides={'mapping.depth_max_m': 4.0})
            self.assertEqual(r2.section('mapping')['params']['depth_min_m'], 3.0)
            self.assertEqual(r2.section('mapping')['params']['depth_max_m'], 4.0)

            # 无 depth_max 覆盖（默认 2.50 < 3.0）-> 最终合并阶段必拒
            with self.assertRaisesRegex(ModuleConfigError, 'depth_min_m'):
                load_infrastructure(c)

    def test_profile_string_booleans_rejected_and_effective_flags_recomputed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bad_prof = td_path / 'bad.yaml'
            bad_prof.write_text(
                'selection:\n  segmentation: yoloe_text_seg\n'
                'requires_gpu: "false"\ncontrolled_oracle: "false"\nonline_autonomous_eligible: "false"\n',
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ModuleConfigError, 'strict bool'):
                load_infrastructure(profile=bad_prof)
            with self.assertRaisesRegex(ModuleConfigError, 'strict bool'):
                list_profiles(profiles_dir=td_path)

        # 有效标签按实际组合重算，且任何配置不可授予物理资格
        non_oracle = load_infrastructure(profile='controlled_oracle', overrides={'segmentation': 'yoloe_text_seg'})
        self.assertFalse(non_oracle.controlled_oracle)
        self.assertTrue(non_oracle.requires_gpu)
        self.assertFalse(non_oracle.inspect_health()['eligible_for_physical_submission'])

        gpu_from_cpu = load_infrastructure(profile='cpu_baseline', overrides={'grasp_planning': 'curobo_grasp_planner'})
        self.assertTrue(gpu_from_cpu.requires_gpu)
        self.assertFalse(gpu_from_cpu.inspect_health()['eligible_for_physical_submission'])

    def test_project_root_single_resolved_resource_path_missing_and_present(self) -> None:
        real_rm4d = MOBILE_MANIPULATOR_ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz'
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td).resolve()
            # 1) 临时空项目根：doctor 与 create('reachability') 使用完全相同路径且同时报缺失
            infra_miss = load_infrastructure(project_root=td_path)
            expected_path = str(td_path / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz')
            h_miss = infra_miss.inspect_health()['categories']['reachability']
            self.assertFalse(h_miss['resources_available'])
            self.assertEqual(h_miss['missing_resources'], [expected_path])
            self.assertEqual(infra_miss.resolved_factory_kwargs('reachability')['map_path'], expected_path)
            with self.assertRaises(ModuleDependencyError) as ctx:
                infra_miss.create('reachability')
            self.assertIn(expected_path, str(ctx.exception))

            # 同样检查分割权重路径在临时根下由 doctor 与工厂共用
            expected_seg_w = str(td_path / 'generated/experiments/exp15_rgbd_mapping/weights/yoloe-26s-seg.pt')
            self.assertEqual(infra_miss.resolved_factory_kwargs('segmentation')['weights_path'], expected_seg_w)
            self.assertIn(expected_seg_w, infra_miss.inspect_health()['categories']['segmentation']['missing_resources'])

            # 2) 临时项目根放入 RM4D 文件：doctor 报资源存在，create 加载该临时根下的实际文件
            if real_rm4d.is_file():
                dst = Path(expected_path)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(real_rm4d, dst)
                infra_ok = load_infrastructure(project_root=td_path)
                h_ok = infra_ok.inspect_health()['categories']['reachability']
                self.assertTrue(h_ok['resources_available'])
                self.assertEqual(h_ok['missing_resources'], [])
                rm4d = infra_ok.create('reachability')
                self.assertEqual(rm4d.loaded_map_path, expected_path)
                self.assertEqual(len(rm4d.loaded_map_sha256), 64)

    def test_main_vs_profile_diff_and_single_swap_cpu_examples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = Path(td) / 'main_yolo26.yaml'
            d = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding='utf-8'))
            d['selection']['segmentation'] = 'yolo26_coco_seg'
            c.write_text(yaml.safe_dump(d), encoding='utf-8')
            infra = load_infrastructure(c, profile='gpu_research')
            self.assertEqual(infra.selected_method('segmentation'), 'yoloe_text_seg')
            diff = infra.provenance()['overridden_from_main']
            self.assertEqual(diff['segmentation']['main_method'], 'yolo26_coco_seg')
            self.assertEqual(diff['segmentation']['final_method'], 'yoloe_text_seg')
            self.assertEqual(diff['segmentation']['overridden_by'], 'profile:gpu_research')
            txt = infra.render_summary()
            self.assertIn('Overridden from main_config', txt)
            self.assertIn('yolo26_coco_seg -> final=yoloe_text_seg', txt)

        # 示例 1：仅替换分割器
        seg_swap = load_infrastructure(overrides={'segmentation': 'yolo26_coco_seg'})
        self.assertEqual(seg_swap.selected_method('segmentation'), 'yolo26_coco_seg')
        self.assertEqual(seg_swap.selected_method('mapping'), 'nvblox_torch_mapper')
        # 示例 2：仅替换建图器
        map_swap = load_infrastructure(overrides={'mapping': 'curobo_v2_mapper'})
        self.assertEqual(map_swap.selected_method('mapping'), 'curobo_v2_mapper')
        self.assertEqual(map_swap.selected_method('segmentation'), 'yoloe_text_seg')
        self.assertIn('tsdf_voxel_size_m', map_swap.section('mapping')['params'])
        self.assertNotIn('truncation_distance_vox', map_swap.section('mapping')['params'])


class TestInfra02FormalScenesAndWorkspace(unittest.TestCase):
    def test_scene_validation_rejects_invalid_dimensions_booleans_ceiling_and_rack_style(self) -> None:
        # 三层货架拒绝 include_ceiling=False
        with self.assertRaisesRegex(ValueError, 'include_ceiling=False'):
            build_constrained_shelf_scene_cfg(asset_pack='builtin', include_ceiling=False)
        with self.assertRaisesRegex(ValueError, 'include_ceiling=False'):
            UnifiedShelfSceneCfg(rack_style='three_tier_warehouse', include_ceiling=False)

        # 非正/非有限尺寸、字符串布尔、无效默认目标、未知 rack_style 全部拒绝
        bad_kwargs_list = [
            {'clearance_m': -0.05},
            {'clearance_m': 0.0},
            {'clearance_m': float('nan')},
            {'depth_m': -1.0},
            {'shelf_depth_m': -1.0},
            {'width_m': float('inf')},
            {'include_side_walls': 'false'},
            {'include_back_wall': 'false'},
            {'default_target_name': 'missing_object'},
            {'support_height_m': 0.50, 'shelf_floor_height_m': 0.40},
        ]
        for kw in bad_kwargs_list:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                build_constrained_shelf_scene_cfg(asset_pack='builtin', **kw)

        with self.assertRaises(ValueError):
            UnifiedShelfSceneCfg(rack_style='typo')
        with self.assertRaises(ValueError):
            ConstrainedShelfSceneCfg(rack_style='single_tier_legacy')
        with self.assertRaises(ValueError):
            build_open_table_scene_cfg(asset_pack='builtin', depth_m=-0.2)
        with self.assertRaises(ValueError):
            build_open_table_scene_cfg(asset_pack='builtin', enable_indoor_lighting='false')  # type: ignore[arg-type]

    def test_exact_box_pose_size_role_target_and_wall_toggles(self) -> None:
        t_cfg = get_formal_scene_cfg('open_table_50')
        s_cfg = get_formal_scene_cfg('constrained_shelf_35')
        self.assertIsInstance(t_cfg, OpenTableSceneCfg)
        self.assertIsInstance(s_cfg, ConstrainedShelfSceneCfg)
        self.assertEqual(t_cfg.support_height_m, 0.50)
        self.assertEqual(s_cfg.support_height_m, 0.50)
        self.assertEqual(s_cfg.front_edge_x_m, 0.90)
        self.assertEqual(len(t_cfg.objects), 20)
        self.assertEqual(len(s_cfg.objects), 20)
        self.assertEqual(t_cfg.default_target_name, 'ycb_005_tomato_soup_can')
        self.assertEqual(s_cfg.default_target_name, 'ycb_005_tomato_soup_can')
        self.assertEqual(len(BUILTIN_OBJECT_SPECS), 8)

        t_boxes = build_static_fixture_shapes(t_cfg)
        s_boxes = build_static_fixture_shapes(s_cfg)
        self.assertEqual(len(t_boxes), 5)
        self.assertEqual(len(s_boxes), 37)
        self.assertEqual(_boxes_sha16(t_boxes), 'bb0f43827e66c332')
        self.assertEqual(_boxes_sha16(s_boxes), '39b03638bf8015a1')

        # 逐项验证合法侧壁、背板开关后的结构、路径、盒数与角色
        s_no_side = build_constrained_shelf_scene_cfg(asset_pack='builtin', include_side_walls=False)
        s_no_back = build_constrained_shelf_scene_cfg(asset_pack='builtin', include_back_wall=False)
        s_open_sides_back = build_constrained_shelf_scene_cfg(
            asset_pack='builtin', include_side_walls=False, include_back_wall=False,
        )
        paths_full = {b['path'] for b in s_boxes}
        paths_no_side = {b['path'] for b in build_static_fixture_shapes(s_no_side)}
        paths_no_back = {b['path'] for b in build_static_fixture_shapes(s_no_back)}
        paths_both = {b['path'] for b in build_static_fixture_shapes(s_open_sides_back)}

        removed_sides = paths_full - paths_no_side
        self.assertEqual(len(paths_no_side), 31)
        self.assertEqual(
            removed_sides,
            {
                '/World/Scene/Shelf/Tier1_LeftWall/geometry/mesh',
                '/World/Scene/Shelf/Tier1_RightWall/geometry/mesh',
                '/World/Scene/Shelf/LeftWall/geometry/mesh',
                '/World/Scene/Shelf/RightWall/geometry/mesh',
                '/World/Scene/Shelf/Tier3_LeftWall/geometry/mesh',
                '/World/Scene/Shelf/Tier3_RightWall/geometry/mesh',
            },
        )
        self.assertEqual(len(paths_no_back), 36)
        self.assertEqual(paths_full - paths_no_back, {'/World/Scene/Shelf/BackWall/geometry/mesh'})
        self.assertEqual(len(paths_both), 30)
        self.assertIn('/World/Scene/Shelf/Ceiling/geometry/mesh', paths_both)

        # C3：直接构造类的默认资产包与物体严格一致，拒绝非法 asset_pack / 跨族 scene_id / 带空白目标名
        for cls in (OpenTableSceneCfg, ConstrainedShelfSceneCfg):
            raw = cls()
            self.assertEqual(raw.asset_pack, 'builtin')
            self.assertEqual(len(raw.objects), 8)
            self.assertEqual(raw.default_target_name, 'bottle')
            self.assertTrue(raw.target_path.endswith('/Obj_bottle'))
        with self.assertRaises(ValueError):
            ConstrainedShelfSceneCfg(asset_pack='typo')
        with self.assertRaises(ValueError):
            ConstrainedShelfSceneCfg(asset_pack='mixed')  # 默认 8 个 builtin 物体不可标为 mixed
        with self.assertRaises(ValueError):
            ConstrainedShelfSceneCfg(scene_id='open_table_50')
        with self.assertRaises(ValueError):
            OpenTableSceneCfg(scene_id='constrained_shelf_35')
        for sc_name in ('open_table_50', 'constrained_shelf_35'):
            with self.assertRaises(ValueError):
                get_formal_scene_cfg(sc_name, asset_pack='builtin', default_target_name=' bottle ')

        # S1：WorkcellScene.reset 全量事务式校验（两类正式场景，任何错误均在首次写入与目标切换前拒绝）
        from mobile_manipulator.scene.shared.builder import WorkcellScene, reset_scene_for_runtime

        class _TensorArr(np.ndarray):
            def clone(self):
                return self.copy()
            def new_tensor(self, v):
                return np.array(v, dtype=np.float64)

        class _FakeRigidObj:
            def __init__(self):
                self.data = SimpleNamespace(default_root_state=np.zeros((1, 13), dtype=np.float64).view(_TensorArr))
                self.writes: list[list[float]] = []
            def write_root_state_to_sim(self, v):
                self.writes.append(np.asarray(v, dtype=np.float64)[0, :7].tolist())
            def reset(self):
                pass
            def update(self, dt):
                pass

        for sc_name in ('open_table_50', 'constrained_shelf_35'):
            cfg_b = get_formal_scene_cfg(sc_name, asset_pack='builtin')
            rt_sc = WorkcellScene.__new__(WorkcellScene)
            rt_sc.cfg = cfg_b
            rt_sc.active_target_name = cfg_b.default_target_name
            rt_sc.specs = {s.name: s for s in cfg_b.objects}
            rt_sc.objects = {k: _FakeRigidObj() for k in rt_sc.specs}

            # 1) 错名字 / NaN / 零四元数 / 最后一项非法：零写入且 active_target_name 不变
            bad_cases = [
                dict(active_target='can', object_poses={'can_typo': (1.0, 0.0, 0.55)}),
                dict(active_target='can', object_poses={'can': (float('nan'), 0.0, 0.55)}),
                dict(active_target='can', object_poses={'can': (1.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.0)}),
                dict(active_target='can', object_poses={'bottle': (1.0, -0.1, 0.55), 'box': (1.0, 0.0, 0.55), 'can': (1.0, 0.1, float('inf'))}),
                dict(active_target='can', object_poses={'bottle': (1.0, -0.1, 0.55), 'barrier_wide': (1.0, 0.2, 0.55, 0.0, 0.0, 0.0, 0.0)}),
            ]
            for kw in bad_cases:
                with self.assertRaises(ValueError):
                    reset_scene_for_runtime(rt_sc, **kw)
                self.assertEqual(rt_sc.active_target_name, cfg_b.default_target_name)
                self.assertTrue(all(len(o.writes) == 0 for o in rt_sc.objects.values()))

            # 2) 合法布局：仅指定部分物体，其余自动停放至 park_pos，非单位合法四元数归一化，active_target 正确更新
            reset_scene_for_runtime(
                rt_sc,
                active_target='can',
                object_poses={'can': (1.05, 0.0, 0.56, 2.0, 0.0, 0.0, 0.0)},
            )
            self.assertEqual(rt_sc.active_target_name, 'can')
            self.assertEqual(len(rt_sc.objects['can'].writes), 1)
            np.testing.assert_allclose(rt_sc.objects['can'].writes[-1], [1.05, 0.0, 0.56, 1.0, 0.0, 0.0, 0.0], atol=1e-6)
            # 未显式指定的对象仍保留合法停放位置
            np.testing.assert_allclose(
                rt_sc.objects['bottle'].writes[-1][:3],
                list(rt_sc.specs['bottle'].park_pos),
                atol=1e-6,
            )

    def test_scene_workspace_propagates_to_both_mappers_and_follows_translation(self) -> None:
        # 1) 旧 C06 两种建图器中心和范围严格一致
        c06_nv = resolve_mapper_workspace_kwargs('nvblox_torch_mapper', workspace=C06_LEGACY_MAPPING_WORKSPACE)
        c06_cu = resolve_mapper_workspace_kwargs('curobo_v2_mapper', workspace=C06_LEGACY_MAPPING_WORKSPACE)
        self.assertEqual(c06_nv['grid_center_w'], [1.05, 0.0, 0.72])
        self.assertEqual(c06_cu['grid_center_w'], [1.05, 0.0, 0.72])
        self.assertEqual(c06_nv['extent_meters_xyz'], [0.80, 0.80, 0.60])
        self.assertEqual(c06_cu['extent_meters_xyz'], [0.80, 0.80, 0.60])

        # 2) 开放桌面显式推导工作区（不沿用 C06 默认值），并一致传递至两类建图器
        tbl_infra = load_infrastructure(scene='open_table_50')
        tbl_nv = tbl_infra.section('mapping')['params']
        tbl_cu = tbl_infra.with_overrides(overrides={'mapping': 'curobo_v2_mapper'}).section('mapping')['params']
        self.assertEqual(tbl_nv['grid_center_w'], tbl_cu['grid_center_w'])
        self.assertEqual(tbl_nv['extent_meters_xyz'], tbl_cu['extent_meters_xyz'])
        self.assertNotEqual(tbl_nv['grid_center_w'], [1.05, 0.0, 0.72])
        self.assertGreaterEqual(tbl_nv['extent_meters_xyz'][1], 1.00)

        # 3) 平移后的受限货架显式平移世界中心，绝不静默沿用 C06 世界中心
        base_shelf = build_constrained_shelf_scene_cfg(asset_pack='builtin')
        shifted_shelf = build_constrained_shelf_scene_cfg(
            asset_pack='builtin',
            front_edge_x_m=1.40,
            center_y_m=0.30,
            support_height_m=0.55,
        )
        ws_base = derive_mapping_workspace_from_scene(base_shelf)
        ws_shift = derive_mapping_workspace_from_scene(shifted_shelf)
        np.testing.assert_allclose(
            np.asarray(ws_shift.grid_center_w) - np.asarray(ws_base.grid_center_w),
            [0.50, 0.30, 0.05],
            atol=1e-6,
        )
        sh_nv = load_infrastructure(scene=shifted_shelf).section('mapping')['params']
        sh_cu = load_infrastructure(scene=shifted_shelf, overrides={'mapping': 'curobo_v2_mapper'}).section('mapping')['params']
        self.assertEqual(sh_nv['grid_center_w'], list(ws_shift.grid_center_w))
        self.assertEqual(sh_cu['grid_center_w'], list(ws_shift.grid_center_w))

        # 4) 图外和未知区域不得改成自由空间
        grid = UniformESDFGrid(
            name='test_unknown_oob',
            esdf_m=np.full((4, 4, 4), 0.5, dtype=np.float32),
            observed_mask=np.zeros((4, 4, 4), dtype=bool),
            voxel_size_m=0.05,
            center_pose_wxyz=(*ws_shift.grid_center_w, 1.0, 0.0, 0.0, 0.0),
            unknown_fill_value_m=100.0,
        )
        pts = np.array([
            ws_shift.grid_center_w,                                 # 图内但未知
            [ws_shift.grid_center_w[0] + 5.0, 0.0, 0.5],            # 图外
        ], dtype=np.float64)
        q = grid.query_points_detailed(pts)
        self.assertEqual(q['in_bounds'].tolist(), [True, False])
        self.assertEqual(q['out_of_bounds'].tolist(), [False, True])
        self.assertEqual(q['observed'].tolist(), [False, False])
        self.assertEqual(q['reliable'].tolist(), [False, False])
        self.assertEqual(q['unknown_in_bounds'].tolist(), [True, False])
        self.assertTrue(np.all(np.isnan(q['distances_m'])))


class TestInfra02RetirementAndImportHygiene(unittest.TestCase):
    def test_no_retired_imports_no_reverse_launch_imports_and_runtime_decoupled(self) -> None:
        retired_prefixes = (
            'mobile_manipulator.tasks.ground_truth_grasp.',
            'mobile_manipulator.tasks.ground_truth_grasp_rgbd.',
            'mobile_manipulator.tasks.occlusion_scene.',
            'mobile_manipulator.tasks.visual_grasp.',
            'mobile_manipulator.scene.tabletop_scene.',
        )
        for root_name in ('mobile_manipulator', 'launch', 'tools', 'tests'):
            for pyf in (MOBILE_MANIPULATOR_ROOT / root_name).rglob('*.py'):
                if '__pycache__' in pyf.parts:
                    continue
                tree = ast.parse(pyf.read_text(encoding='utf-8'), filename=str(pyf))
                for node in ast.walk(tree):
                    mods: list[str] = []
                    if isinstance(node, ast.ImportFrom) and node.module:
                        mods = [node.module + '.' + n.name for n in node.names]
                    elif isinstance(node, ast.Import):
                        mods = [n.name for n in node.names]
                    for nm in mods:
                        nm_dot = nm + '.'
                        for pref in retired_prefixes:
                            self.assertFalse(
                                nm_dot.startswith(pref),
                                msg=f'Retired import {nm!r} still found in {pyf}',
                            )
                        if root_name == 'mobile_manipulator':
                            self.assertFalse(
                                nm_dot.startswith('launch.'),
                                msg=f'Public module {pyf} reverse-imports launch ({nm!r})',
                            )

        # sim/runtime.py 不再包含对 TabletopScene / MultiObjectTableScene 的无条件导入
        rt_src = (MOBILE_MANIPULATOR_ROOT / 'mobile_manipulator/sim/runtime.py').read_text(encoding='utf-8')
        self.assertNotIn('TabletopScene', rt_src)
        self.assertNotIn('MultiObjectTableScene', rt_src)

        # active_view_commit 显式分离训练代理与物理提交
        from mobile_manipulator.envs.active_view_commit import (
            evaluate_geometry_proxy_commit,
            execute_physics_grasp_commit,
        )
        r_proxy = evaluate_geometry_proxy_commit(
            None, true_target_pos=np.zeros(3), true_obstacle_pos=None, true_obstacle_size=None, evaluator=None,  # type: ignore[arg-type]
        )
        self.assertEqual(r_proxy['evaluation_mode'], 'geometry_proxy_posthoc')
        self.assertEqual(r_proxy['source_label'], 'posthoc_ground_truth')
        self.assertFalse(r_proxy['eligible_for_physical_submission'])
        r_phys = execute_physics_grasp_commit(None, None)
        self.assertEqual(r_phys['evaluation_mode'], 'full_physics_commit')
        self.assertEqual(r_phys['source_label'], 'sim_physics_feedback')

        # 退役的 launch/missions/01-03 已移除
        for fname in ('01_ground_truth_grasp.py', '02_ground_truth_grasp_rgbd.py', '03_occlusion_scene.py'):
            self.assertFalse((MOBILE_MANIPULATOR_ROOT / 'launch/missions' / fname).exists())

        # 模块 CLI 与 GUI 场景选项完全对齐（拒绝退役名 tabletop40，接受 3 个公开名）
        import subprocess, sys
        from mobile_manipulator.scene.catalog import PUBLIC_SCENE_NAMES
        proc_bad = subprocess.run(
            [sys.executable, '-B', '-m', 'mobile_manipulator.modules', 'profile', '--scene', 'tabletop40', '--summary'],
            cwd=str(MOBILE_MANIPULATOR_ROOT), capture_output=True, text=True,
        )
        self.assertEqual(proc_bad.returncode, 2)
        for pub in PUBLIC_SCENE_NAMES:
            proc_ok = subprocess.run(
                [sys.executable, '-B', '-m', 'mobile_manipulator.modules', 'profile', '--scene', pub, '--summary'],
                cwd=str(MOBILE_MANIPULATOR_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)

    def test_diagnostic_scene_arguments_including_conditional_branches(self):
        # 旧入口曾通过三元表达式切换两个都已退役的场景，不能只检查直接字面量。
        def alternatives(expr):
            if isinstance(expr, ast.IfExp):
                yield from alternatives(expr.body)
                yield from alternatives(expr.orelse)
            elif isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                yield expr.value

        for p in sorted((MOBILE_MANIPULATOR_ROOT / 'tools/diagnostics').glob('*.py')):
            tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.List, ast.Tuple)):
                    continue
                for i, item in enumerate(node.elts):
                    for flag in alternatives(item):
                        self.assertNotIn(flag.split('=', 1)[0], RETIRED_GUI_FLAGS, msg=str(p))
                        if flag == '--scene':
                            self.assertLess(i + 1, len(node.elts), msg=str(p))
                            for scene in alternatives(node.elts[i + 1]):
                                self.assertIn(scene, PUBLIC_SCENE_NAMES, msg=str(p))
                        elif flag.startswith('--scene='):
                            self.assertIn(flag.split('=', 1)[1], PUBLIC_SCENE_NAMES, msg=str(p))

    def test_retired_diagnostics_exit_before_loading_gui(self):
        import subprocess
        import sys

        for name in ('collision_workspace', 'runtime_collision_safety', 'training_scene'):
            path = MOBILE_MANIPULATOR_ROOT / 'tools/diagnostics' / f'check_{name}.py'
            proc = subprocess.run([sys.executable, '-B', '-S', str(path)],
                                  text=True, capture_output=True, timeout=5)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn('[RETIRED]', proc.stderr)

    def test_wrist_reference_projects_onto_both_formal_surfaces(self):
        from mobile_manipulator.config import ARM_CONTROL_CFG
        from mobile_manipulator.config.camera_cfg import CAMERA_PROFILE_NAMES, get_wrist_camera_config
        from mobile_manipulator.kinematics.chain import UrdfArmChain
        from mobile_manipulator.project_paths import KINEMATICS_URDF
        from tools.diagnostics.check_wrist_camera import _check_support_depth, _observation_joint5_deg

        for profile in CAMERA_PROFILE_NAMES:
            cfg = get_wrist_camera_config(profile)
            K = np.asarray(cfg.requested_intrinsics)
            frame = cfg.calibration_gripper_frame if cfg.T_gripper_camera else 'xarm_camera_color_optical_frame'
            chain = UrdfArmChain(KINEMATICS_URDF, 'base_footprint', frame)
            q = np.array(ARM_CONTROL_CFG.initial_joint_pos)
            q[4] = np.deg2rad(_observation_joint5_deg(profile))
            for yaw_deg, base_x in ((0, 0), (5, 0), (5, 0.05)):
                pos, rot, _ = chain.fk_jacobian(q + np.deg2rad([yaw_deg, 0, 0, 0, 0, 0]))
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = rot.as_matrix(), pos + [base_x, 0, 0]
                if cfg.T_gripper_camera:
                    T = T @ np.asarray(cfg.T_gripper_camera).reshape(4, 4)
                # 解析平面合成图，仅核对投影和光轴深度，不推断物理可见性。
                v, u = np.ogrid[:cfg.height, :cfg.width]
                dz = (T[2, 0] * (u - K[0, 2]) / K[0, 0]
                      + T[2, 1] * (v - K[1, 2]) / K[1, 1] + T[2, 2])
                for scene in (OpenTableSceneCfg(), ConstrainedShelfSceneCfg()):
                    with self.subTest(profile=profile, scene=scene.scene_id, dx=base_x, yaw=yaw_deg):
                        depth = (scene.support_height_m - T[2, 3]) / dz
                        row = _check_support_depth(scene, K, T, depth)
                        self.assertAlmostEqual(row['expected_surface_z_m'], row['measured_surface_z_m'])
                        with self.assertRaises(ValueError):
                            _check_support_depth(scene, K, T, depth + 0.10)
                        with self.assertRaises(ValueError):
                            _check_support_depth(scene, K, T, np.full_like(depth, np.nan))
        self.assertEqual(_observation_joint5_deg('sim_default', 'real-intrinsics'), 34.0)
        with self.assertRaises(ValueError):
            _check_support_depth(OpenTableSceneCfg(), K, np.eye(4), depth)


class TestInfra02StrictExecutorAndEpisodeEval(unittest.TestCase):
    def test_move_arm_tracked_strict_rejects_bad_feedback_at_every_phase_and_respects_ownership(self) -> None:
        class FakeRuntime:
            dt = 1.0 / 120.0

            def __init__(self, *, q_seq, receipt_seq=None):
                self.contact_safety = SimpleNamespace(state='NORMAL')
                self.steps = 0
                self._q_seq = list(q_seq)
                self._receipt_seq = list(receipt_seq) if receipt_seq is not None else None
                self.submitted = []
                self.cancelled = []
                self._active_commands = {}

            def safety_ticket(self):
                return (1, 0)

            def actual_arm_q(self):
                idx = min(self.steps, len(self._q_seq) - 1)
                return self._q_seq[idx]

            def submit_arm_target(self, q, **kwargs):
                cid = len(self.submitted) + 1
                self.submitted.append(list(q))
                self._active_commands['arm'] = cid
                return cid

            def cancel_arm_command(self, cmd_id, reason=''):
                self.cancelled.append((cmd_id, reason))

            def command_result(self, cid):
                if self._receipt_seq is not None:
                    idx = min(max(self.steps - 1, 0), len(self._receipt_seq) - 1)
                    return dict(self._receipt_seq[idx], id=cid)
                return dict(id=cid, status='succeeded', actual_at_target=True)

            def step(self, render=False):
                self.steps += 1
                return {}

        # 1) 目标相：NaN / Inf / 维数错误 -> 下发前即拒绝
        for bad_tgt, expected_tok in (
            ([0.0, float('nan'), 0.0, 0.0, 0.0, 0.0], 'target_nonfinite_q'),
            ([0.0, float('inf'), 0.0, 0.0, 0.0, 0.0], 'target_nonfinite_q'),
            ([0.0] * 5, 'target_invalid_shape'),
            ([0.0] * 7, 'target_invalid_shape'),
        ):
            rt = FakeRuntime(q_seq=[[0.0] * 6])
            ok, reason, tr = move_arm_tracked_strict(rt, bad_tgt, settle_steps=2)
            self.assertFalse(ok)
            self.assertIn(expected_tok, reason)
            self.assertEqual(tr, 0.0)
            self.assertEqual(len(rt.submitted), 0)

        # 2) 初读相：NaN / Inf / 维数错误 -> 下发前即拒绝
        for bad_init, expected_tok in (
            ([float('nan')] * 6, 'initial_feedback_nonfinite_q'),
            ([float('-inf')] * 6, 'initial_feedback_nonfinite_q'),
            ([0.0] * 4, 'initial_feedback_invalid_shape'),
        ):
            rt = FakeRuntime(q_seq=[bad_init])
            ok, reason, tr = move_arm_tracked_strict(rt, [0.0] * 6, settle_steps=2)
            self.assertFalse(ok)
            self.assertIn(expected_tok, reason)
            self.assertEqual(len(rt.submitted), 0)

        # 3) 运行跟踪相：succeeded + actual_at_target=True 但反馈 NaN / Inf / 维数错误 / 偏离容差
        for bad_track, expected_tok in (
            ([float('nan')] * 6, 'tracking_feedback_nonfinite_q'),
            ([float('inf')] * 6, 'tracking_feedback_nonfinite_q'),
            ([0.0] * 5, 'tracking_feedback_invalid_shape'),
            ([0.5] * 6, 'tracking_feedback_tolerance_mismatch'),
        ):
            rt = FakeRuntime(q_seq=[[0.0] * 6, bad_track])
            ok, reason, tr = move_arm_tracked_strict(rt, [0.0] * 6, settle_steps=2)
            self.assertFalse(ok)
            self.assertIn(expected_tok, reason)
            self.assertTrue(math.isfinite(tr))
            # 本调用仍持有控制权时应取消自身命令
            self.assertEqual(len(rt.cancelled), 1)

        # 4) 判稳相：到达步正常，判稳第 2 拍注入 NaN / Inf / 维数错误 / 飘移
        for bad_settle, expected_tok in (
            ([float('nan')] * 6, 'settle_feedback_nonfinite_q'),
            ([float('inf')] * 6, 'settle_feedback_nonfinite_q'),
            ([0.0] * 3, 'settle_feedback_invalid_shape'),
            ([0.2] * 6, 'settle_feedback_tolerance_mismatch'),
        ):
            rt = FakeRuntime(q_seq=[[0.0] * 6, [0.0] * 6, [0.0] * 6, bad_settle])
            ok, reason, tr = move_arm_tracked_strict(rt, [0.0] * 6, settle_steps=2)
            self.assertFalse(ok)
            self.assertIn(expected_tok, reason)
            self.assertTrue(math.isfinite(tr))

        # 5) 外部接管（superseded）时必须中止且绝不取消外部接管者的命令
        rt_sup = FakeRuntime(
            q_seq=[[0.0] * 6, [0.0] * 6],
            receipt_seq=[dict(status='superseded', reason='external_owner', actual_at_target=False)],
        )
        ok_s, rsn_s, _ = move_arm_tracked_strict(rt_sup, [0.0] * 6, settle_steps=2)
        self.assertFalse(ok_s)
        self.assertEqual(rsn_s, 'superseded')
        self.assertEqual(rt_sup.cancelled, [])

        # 6) 夹爪严格等待同样拒绝 NaN 反馈
        rt_g = SimpleNamespace(
            contact_safety=SimpleNamespace(state='NORMAL'),
            safety_ticket=lambda: (1, 0),
            submit_gripper_target=lambda *a, **kw: 1,
            step=lambda render=False: {},
            command_result=lambda cid: dict(id=cid, status='succeeded', actual_at_target=True),
            actual_gripper_opening=lambda: float('nan'),
        )
        ok_g, rsn_g = wait_gripper_command_strict(rt_g, 0.8, max_steps=5)
        self.assertFalse(ok_g)
        self.assertIn('nonfinite_gripper_feedback', rsn_g)

    def test_strict_episode_eval_strict_types_extract_continuity_and_neighbor_evidence(self) -> None:
        dt = 1.0 / 120.0
        ex = dict(
            completed_all_stages=True,
            locked_contact_entity='mug',
            contact_entity_switched=False,
            predicted_target_contact_link_status='LINKED_CONFIRMED',
            processing_run_id='p',
            source_capture_run_id='s',
            stage_records=[
                {'stage_id': '5_shelf_extract', 'start_step': 0, 'end_step': 10, 'n_steps': 10},
                {'stage_id': '7_hold_2s', 'start_step': 10, 'end_step': 250, 'n_steps': 240},
            ],
        )

        def _rows(with_nb: bool = True, drop_mid_nb: bool = False):
            out = []
            for i in range(1, 251):
                row = dict(
                    stage='5_shelf_extract' if i <= 10 else '7_hold_2s',
                    sim_step=i,
                    sim_time_s=i * dt,
                    target_max_x_m=0.84,
                    target_lift_dz_m=0.12,
                    contact_entity='mug',
                    processing_run_id='p',
                    source_capture_run_id='s',
                )
                if with_nb and not (drop_mid_nb and i == 50):
                    row['neighbors'] = {'can': {'pos_w': [1.0, 0.2, 0.55], 'quat_wxyz': [1.0, 0.0, 0.0, 0.0]}}
                out.append(row)
            return out

        nb_init = {'can': {'pos_w': [1.0, 0.2, 0.55], 'quat_wxyz': [1.0, 0.0, 0.0, 0.0]}}

        # 完整正例（含邻物 & 显式空邻物 & 未声明邻物）
        r_full = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=_rows(True),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertTrue(r_full['category_grasp_success'])
        self.assertTrue(r_full['evidence_complete'])
        self.assertTrue(r_full['extract_continuity_ok'])
        self.assertTrue(r_full['hold_continuity_ok'])
        self.assertEqual(r_full['neighbor_evidence_status'], 'complete')

        r_empty_nb = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=_rows(False),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses={}, category_evidence_verified=True,
        )
        self.assertTrue(r_empty_nb['category_grasp_success'])
        self.assertEqual(r_empty_nb['neighbor_evidence_status'], 'explicitly_empty')

        # 字符串 "false"（类别证据 & 完成标志 & 切换标志）均必须拒绝
        r_str_cat = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=_rows(False),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            category_evidence_verified='false',  # type: ignore[arg-type]
        )
        self.assertFalse(r_str_cat['category_grasp_success'])
        self.assertFalse(r_str_cat['category_evidence_verified_strict'])

        r_str_done = evaluate_strict_episode_posthoc(
            exec_result={**ex, 'completed_all_stages': 'false'},
            posthoc_target_trajectory=_rows(False),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            category_evidence_verified=True,
        )
        self.assertFalse(r_str_done['workflow_completed'])
        self.assertFalse(r_str_done['category_grasp_success'])

        # 声明邻物后缺全程状态 -> 归类为 missing_evidence，而非 confirmed_violation
        r_miss_all = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=_rows(False),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_miss_all['category_grasp_success'])
        self.assertFalse(r_miss_all['evidence_complete'])
        self.assertEqual(r_miss_all['neighbor_evidence_status'], 'missing_evidence')
        self.assertGreater(len(r_miss_all['missing_evidence_errors']), 0)
        self.assertEqual(r_miss_all['confirmed_violation_errors'], [])

        # 声明邻物后缺中间一拍 -> 同样必须拒绝且归类为缺证
        r_miss_mid = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=_rows(True, drop_mid_nb=True),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_miss_mid['category_grasp_success'])
        self.assertEqual(r_miss_mid['neighbor_evidence_status'], 'missing_evidence')
        self.assertEqual(r_miss_mid['confirmed_violation_errors'], [])

        # 确证邻物超阈值位移 -> 归类为 confirmed_violation，与缺证严格分列
        rows_hit = _rows(True)
        rows_hit[40]['neighbors']['can']['pos_w'] = [1.08, 0.2, 0.55]
        r_hit = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=rows_hit,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_hit['category_grasp_success'])
        self.assertTrue(r_hit['evidence_complete'])
        self.assertGreater(len(r_hit['confirmed_violation_errors']), 0)
        self.assertEqual(r_hit['missing_evidence_errors'], [])

        # 抽出段缺中间一拍 -> 必须拒绝且 extract_continuity_ok=False
        rows_gap = _rows(False)
        rows_gap = rows_gap[:2] + rows_gap[3:]
        r_gap = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=rows_gap,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            category_evidence_verified=True,
        )
        self.assertFalse(r_gap['extract_continuity_ok'])
        self.assertFalse(r_gap['mechanical_hold_ok'])
        self.assertFalse(r_gap['category_grasp_success'])

        # 身份 UNKNOWN -> 绝不报告按类成功
        r_unk = evaluate_strict_episode_posthoc(
            exec_result={**ex, 'predicted_target_contact_link_status': 'UNKNOWN'},
            posthoc_target_trajectory=_rows(False),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            category_evidence_verified=True,
        )
        self.assertFalse(r_unk['target_identity_linked'])
        self.assertFalse(r_unk['category_grasp_success'])

        # --- E1 收尾反例：两种矛盾中止、缺执行字段、缺首尾、重复阶段、合法 6_post_lift 外抬间隔与片段诊断隔离 ---
        # 1) 矛盾中止 1: aborted=True 但 completed_all_stages=True
        r_ab1 = evaluate_strict_episode_posthoc(
            exec_result={**ex, 'aborted': True},
            posthoc_target_trajectory=_rows(True),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_ab1['workflow_completed'])
        self.assertFalse(r_ab1['mechanical_hold_ok'])
        self.assertFalse(r_ab1['category_grasp_success'])

        # 2) 矛盾中止 2: abort_reason='STOP' + aborted_at_stage='5_shelf_extract' 但 completed_all_stages=True
        r_ab2 = evaluate_strict_episode_posthoc(
            exec_result={**ex, 'abort_reason': 'STOP', 'aborted_at_stage': '5_shelf_extract'},
            posthoc_target_trajectory=_rows(True),
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_ab2['workflow_completed'])
        self.assertFalse(r_ab2['mechanical_hold_ok'])
        self.assertFalse(r_ab2['category_grasp_success'])

        # 3) exec_result 缺失 processing_run_id / source_capture_run_id / contact_entity_switched
        for drop_k in ('processing_run_id', 'source_capture_run_id', 'contact_entity_switched'):
            r_miss_k = evaluate_strict_episode_posthoc(
                exec_result={k: v for k, v in ex.items() if k != drop_k},
                posthoc_target_trajectory=_rows(True),
                expected_processing_run_id='p', expected_source_capture_run_id='s',
                neighbor_init_poses=nb_init, category_evidence_verified=True,
            )
            self.assertFalse(r_miss_k['category_grasp_success'], msg=f'Should reject missing exec.{drop_k}')

        # 4) 缺首（删第 1 拍抽出）与缺尾（删最末拍保持）
        rows_full = _rows(True)
        r_no_head = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=rows_full[1:],
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_no_head['category_grasp_success'])
        r_no_tail = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=rows_full[:-1],
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_no_tail['category_grasp_success'])

        # 5) 重复阶段（stage_records 重复 或 轨迹阶段回跳重复）
        r_dup_sr = evaluate_strict_episode_posthoc(
            exec_result={**ex, 'stage_records': [*ex['stage_records'], ex['stage_records'][0]]},
            posthoc_target_trajectory=rows_full,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_dup_sr['stage_order_valid'])
        self.assertFalse(r_dup_sr['category_grasp_success'])

        rows_repeat = [*rows_full[:5], dict(rows_full[10], sim_step=6, sim_time_s=6 * dt), *rows_full[6:]]
        r_rep_seg = evaluate_strict_episode_posthoc(
            exec_result=ex, posthoc_target_trajectory=rows_repeat,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_rep_seg['stage_order_valid'])
        self.assertFalse(r_rep_seg['category_grasp_success'])

        # 6) 合法外抬间隔（5_shelf_extract[0..10] -> 6_post_lift[10..70] -> 7_hold_2s[70..310]）必须通过！
        ex_lift = {
            **ex,
            'stage_records': [
                {'stage_id': '5_shelf_extract', 'start_step': 0, 'end_step': 10, 'n_steps': 10},
                {'stage_id': '6_post_lift', 'start_step': 10, 'end_step': 70, 'n_steps': 60},
                {'stage_id': '7_hold_2s', 'start_step': 70, 'end_step': 310, 'n_steps': 240},
            ],
        }
        rows_lift = [
            *rows_full[:10],
            *[dict(r, sim_step=r['sim_step'] + 60, sim_time_s=(r['sim_step'] + 60) * dt) for r in rows_full[10:]],
        ]
        r_lift_ok = evaluate_strict_episode_posthoc(
            exec_result=ex_lift, posthoc_target_trajectory=rows_lift,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertTrue(r_lift_ok['workflow_completed'], r_lift_ok)
        self.assertTrue(r_lift_ok['mechanical_hold_ok'], r_lift_ok)
        self.assertTrue(r_lift_ok['target_identity_linked'], r_lift_ok)
        self.assertTrue(r_lift_ok['category_grasp_success'], r_lift_ok)
        self.assertTrue(r_lift_ok['stage_boundaries_verified'])
        self.assertTrue(r_lift_ok['full_episode_evidence_verified'])

        # 无 6_post_lift 边界说明的跨段大间隔 -> 必须拒绝
        ex_unexplained = {
            **ex,
            'stage_records': [
                {'stage_id': '5_shelf_extract', 'start_step': 0, 'end_step': 10, 'n_steps': 10},
                {'stage_id': '7_hold_2s', 'start_step': 70, 'end_step': 310, 'n_steps': 240},
            ],
        }
        r_gap_unexp = evaluate_strict_episode_posthoc(
            exec_result=ex_unexplained, posthoc_target_trajectory=rows_lift,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
        )
        self.assertFalse(r_gap_unexp['category_grasp_success'])

        # 7) 单纯片段诊断模式（无 stage_records）：保留局部量测且明确标出全程缺证、不报按类成功
        ex_no_sr = {k: v for k, v in ex.items() if k != 'stage_records'}
        r_seg = evaluate_strict_episode_posthoc(
            exec_result=ex_no_sr, posthoc_target_trajectory=rows_full,
            expected_processing_run_id='p', expected_source_capture_run_id='s',
            neighbor_init_poses=nb_init, category_evidence_verified=True,
            evaluation_scope='segment_diagnostic',
        )
        self.assertEqual(r_seg['evaluation_scope'], 'segment_diagnostic')
        self.assertTrue(r_seg['segment_local_metrics_ok'])
        self.assertTrue(r_seg['extract_continuity_ok'])
        self.assertTrue(r_seg['hold_continuity_ok'])
        self.assertAlmostEqual(r_seg['hold_min_clearance_mm'], 60.0, places=1)
        self.assertFalse(r_seg['full_episode_evidence_verified'])
        self.assertFalse(r_seg['evidence_complete'])
        self.assertFalse(r_seg['category_grasp_success'])


if __name__ == '__main__':
    unittest.main()
