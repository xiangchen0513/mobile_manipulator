"""基础设施选型回归，可直接从不含 generated、权重和仿真资产的源码包运行。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mobile_manipulator.modules import ModuleConfigError, get_category, load_infrastructure
from mobile_manipulator.modules.infrastructure import DEFAULT_CONFIG


class InfrastructureTests(unittest.TestCase):
    def test_profile_without_gpu_or_runtime(self):
        result = subprocess.run(
            [sys.executable, '-B', '-c',
             'import sys, json; from mobile_manipulator.modules import load_infrastructure; '
             'print(json.dumps(load_infrastructure().resolved_config())); '
             'sys.exit(int(any(m in sys.modules for m in ("torch","curobo","isaacsim","omni","nvblox_torch"))))'],
            check=True, text=True, capture_output=True,
        )
        sections = json.loads(result.stdout)
        self.assertEqual(len(sections), 6)
        self.assertEqual(sections['segmentation']['method'], 'yoloe_text_seg')
        self.assertEqual(sections['mapping']['method'], 'nvblox_torch_mapper')
        self.assertTrue(get_category('mapping').switchable_via_config)

    def test_selected_factories_receive_only_their_own_parameters(self):
        config = load_infrastructure(overrides={
            'mapping': 'curobo_v2_mapper', 'segmentation': 'yolo26_coco_seg',
        })
        with patch('mobile_manipulator.perception.mappers.factory.create_volumetric_mapper') as mapper:
            self.assertIs(config.create('mapping'), mapper.return_value)
            self.assertEqual(mapper.call_args.args, ('curobo_v2_mapper',))
            self.assertEqual(mapper.call_args.kwargs['tsdf_voxel_size_m'], 0.005)
            self.assertNotIn('truncation_distance_vox', mapper.call_args.kwargs)
        with patch('mobile_manipulator.perception.segmentation.create_segmenter') as seg:
            config.create('segmentation')
            self.assertEqual(seg.call_args.args, ('yolo26_coco_seg',))
            self.assertEqual(seg.call_args.kwargs['match_mode'], 'broad')
            self.assertNotIn('text_prompts', seg.call_args.kwargs)
            expected_w = config.provenance()['categories']['segmentation']['resolved_paths']['weights_path']
            self.assertEqual(seg.call_args.kwargs['weights_path'], expected_w)
        config.section('mapping')['params']['grid_center_w'][0] = 100
        self.assertEqual(config.section('mapping')['params']['grid_center_w'][0], 1.05)

    def test_cpu_factories_and_explicit_opt_out(self):
        config = load_infrastructure(overrides={
            'segmentation': 'oracle_controlled', 'grasp_generation': 'offcenter_analytical',
            'grasp_planning': 'self_grasp_planner_6d', 'reachability': 'none',
        })
        self.assertEqual(config.create('segmentation').backend_name, 'oracle')
        self.assertEqual(config.create('grasp_generation').name, 'offcenter_analytical')
        self.assertEqual(config.create('ik').backend_id, 'dls_constrained_ik')
        self.assertEqual(config.create('grasp_planning').backend_id, 'self_grasp_planner_6d')
        self.assertIsNone(config.create('reachability'))
        self.assertEqual(config.section('reachability'), {'prior': 'none', 'params': {}})

    def test_invalid_selection_and_duplicate_keys(self):
        for override in ({'mapping': 'edgegrasp_std'}, {'mapping': 'unified_local_env'},
                         {'segmentation': 'instance_slot'}, {'wrong': 'none'}):
            with self.subTest(override=override), self.assertRaises(ModuleConfigError):
                load_infrastructure(overrides=override)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            path.write_text(DEFAULT_CONFIG.read_text() + '\nselection: {}\n')
            with self.assertRaises(ModuleConfigError):
                load_infrastructure(path)

    def test_demo_from_source_only(self):
        result = subprocess.run([sys.executable, '-B', '-m', 'tools.diagnostics.demo_infrastructure'],
                                capture_output=True, text=True, check=True)
        out = json.loads(result.stdout)
        self.assertGreater(out['reachable_endpoints'], 0)
        self.assertLessEqual(out['reachable_endpoints'], out['pregrasp_queries'])
        self.assertFalse(out['physical_execution'])
