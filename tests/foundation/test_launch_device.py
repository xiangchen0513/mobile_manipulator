"""无需启动 Isaac 的设备参数契约检查。"""
import argparse
import ast
import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from mobile_manipulator.config.launch_device import prepare_launch


class LaunchDeviceTests(unittest.TestCase):
    def prepare(self, device='cpu', render_gpu=None, kit_args=''):
        args = argparse.Namespace(device=device, render_gpu=render_gpu, kit_args=kit_args)
        with contextlib.redirect_stdout(io.StringIO()):
            result = prepare_launch(args)
        return args, result

    def test_physics_renderer_independent(self):
        for device in ('cpu', 'cuda:0', 'cuda:1', 'cuda'):
            args, result = self.prepare(device, 1)
            self.assertEqual(args.device, device)
            self.assertEqual(result['render_gpu'], 1)
            self.assertIn('--/renderer/activeGpu=1', args.kit_args)

    def test_no_hardware_default(self):
        args, result = self.prepare()
        self.assertNotIn('activeGpu', args.kit_args)
        self.assertIsNone(result['render_gpu'])

    def test_existing_kit_preserved_exactly(self):
        raw = '  --/renderer/activeGpu=1 --/renderer/multiGpu/enabled=false --/foo=bar  '
        args, result = self.prepare('cuda:1', 1, raw)
        self.assertEqual(args.kit_args, raw)
        self.assertEqual(result['render_gpu'], 1)

    def test_explicit_multi_gpu_preserved(self):
        args, result = self.prepare(kit_args='--/renderer/multiGpu/enabled=true')
        self.assertTrue(result['multi_gpu'])
        self.assertEqual(args.kit_args, '--/renderer/multiGpu/enabled=true')

    def test_conflicts_and_ambiguous_settings_rejected(self):
        for raw in ('--/renderer/activeGpu=0', '--/renderer/activeGpu=1 --/renderer/activeGpu=1',
                    '--/renderer/activeGpu 1', '--/renderer/activeGpu=-1',
                    '--/renderer/multiGpu/enabled=maybe'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.prepare(render_gpu=1, kit_args=raw)

    def test_invalid_device_or_render_index(self):
        for device, render in [('cuda:-1', 0), ('cpu', -1), ('cpu', True)]:
            with self.assertRaises(ValueError):
                self.prepare(device, render)

    def test_idempotent_merge(self):
        args, _ = self.prepare('cpu', 1, '--/foo=bar')
        repeated, _ = self.prepare(args.device, args.render_gpu, args.kit_args)
        self.assertEqual(args.kit_args, repeated.kit_args)

    def test_gui_passes_physics_to_simulation_cfg(self):
        root = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
        gui_tree = ast.parse((root/'launch/mobile_manipulator_gui.py').read_text())
        opts = [n for n in ast.walk(gui_tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'RuntimeOptions']
        self.assertEqual(len(opts), 1)
        self.assertEqual(ast.unparse(next(k.value for k in opts[0].keywords if k.arg == 'device')), 'args.device')
        rt_tree = ast.parse((root/'mobile_manipulator/sim/runtime.py').read_text())
        cfgs = [n for n in ast.walk(rt_tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == 'SimulationCfg']
        self.assertEqual(len(cfgs), 1)
        self.assertEqual(ast.unparse(next(k.value for k in cfgs[0].keywords if k.arg == 'device')), 'options.device')

    def test_missions_forward_physics_render_and_kit_arguments(self):
        root = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
        tail = ['--device', 'cpu', '--render-gpu', '1',
                '--kit_args=--/renderer/multiGpu/enabled=false']
        for name in ('01_ground_truth_grasp.py', '02_ground_truth_grasp_rgbd.py'):
            script = root/'launch/missions'/name
            with self.subTest(name=name), patch('sys.argv', [str(script), *tail]), \
                    patch('runpy.run_path') as run:
                exec(compile(script.read_text(), str(script), 'exec'),
                     {'__file__': str(script), '__name__': 'mission_forward_test'})
                import sys
                self.assertEqual(sys.argv[-len(tail):], tail)
                self.assertEqual(run.call_args.args[0], str(root/'launch/mobile_manipulator_gui.py'))


if __name__ == '__main__':
    unittest.main()
