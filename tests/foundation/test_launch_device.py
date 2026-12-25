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

    def test_gui_cli_formal_scenes_and_device_forwarding_offline(self):
        from mobile_manipulator.sim.gui_cli import RETIRED_GUI_FLAGS, build_gui_parser, parse_gui_args
        # 默认保留安全空场，仅接受 empty / open_table_50 / constrained_shelf_35
        args_default, res_default = parse_gui_args([], environ={'HEADLESS': '0', 'LIVESTREAM': '0'})
        self.assertEqual(args_default.scene, 'empty')
        self.assertEqual(res_default['launch_request']['render_gpu'], None)
        for formal in ('open_table_50', 'constrained_shelf_35'):
            args_f, res_f = parse_gui_args(
                ['--scene', formal, '--device', 'cpu', '--render-gpu', '1',
                 '--kit_args=--/renderer/multiGpu/enabled=false'],
                environ={'HEADLESS': '0', 'LIVESTREAM': '0'},
            )
            self.assertEqual(args_f.scene, formal)
            self.assertEqual(args_f.device, 'cpu')
            self.assertEqual(res_f['launch_request']['render_gpu'], 1)
        # 历史 40 cm 桌面与退役 M0 开关均必须被离线解析层拒绝
        parser = build_gui_parser()
        for bad_argv in (
            ['--scene', 'tabletop40'],
            ['--scene', 'occlusion40'],
            ['--ground-truth-grasp-mission'],
            ['--ground-truth-grasp-rgbd-mission'],
            ['--occlusion-mission'],
        ):
            with self.subTest(bad_argv=bad_argv), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(bad_argv)
        registered = set(parser._option_string_actions.keys())
        for retired in RETIRED_GUI_FLAGS:
            self.assertNotIn(retired, registered)


if __name__ == '__main__':
    unittest.main()
