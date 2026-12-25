"""配置迁移离线检查；不导入 AppLauncher，不启动仿真或重建资产。"""
import dataclasses
import importlib
import inspect

MODULES = ('arm_control_cfg', 'base_control_cfg', 'camera_cfg', 'camera_demo_cfg',
           'gripper_cfg', 'gripper_control_cfg', 'gripper_parallel_control_cfg',
           'runtime_cfg', 'simulation_cfg')

def snapshot():
    result = {}
    for name in MODULES:
        module = importlib.import_module('mobile_manipulator.config.' + name)
        for key, value in vars(module).items():
            if key.startswith('_') or key in ('CONFIGURATION_SOURCE', 'ARM_CONFIGURATION_SOURCE'):
                continue
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                result[name+'.'+key] = {f.name: type(getattr(value,f.name)).__name__+':'+repr(getattr(value,f.name)) for f in dataclasses.fields(value)}
            elif key.isupper() and isinstance(value,(str,tuple,float,int)):
                result[name+'.'+key] = type(value).__name__+':'+repr(value)
            elif isinstance(value,type) and value.__module__==module.__name__ and dataclasses.is_dataclass(value):
                result[name+'.'+key+'.signature'] = str(inspect.signature(value))
    from mobile_manipulator.config.camera_cfg import CAMERA_PROFILE_NAMES, get_wrist_camera_config
    for profile in CAMERA_PROFILE_NAMES:
        for preview in (None,False,True):
            cfg=get_wrist_camera_config(profile,preview)
            result[f'camera_factory.{profile}.{preview}']={f.name:type(getattr(cfg,f.name)).__name__+':'+repr(getattr(cfg,f.name)) for f in dataclasses.fields(cfg)}
            result[f'camera_properties.{profile}.{preview}']=repr((cfg.resolution,cfg.requested_intrinsics,cfg.prim_path))
    from mobile_manipulator.config import ARM_CONTROL_CFG, BASE_COMMAND_LIMITS
    from mobile_manipulator.config.gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG
    from mobile_manipulator.config.camera_demo_cfg import resolve_camera_observation_pose
    result['derived']=repr((ARM_CONTROL_CFG.initial_joint_pos_dict,BASE_COMMAND_LIMITS.axis_maxima,BASE_COMMAND_LIMITS.linear_speed_setting_max,BASE_COMMAND_LIMITS.yaw_speed_setting_max,PARALLEL_GRIPPER_CFG.reset_joint_names,[(p,r,resolve_camera_observation_pose(p,r)) for p in CAMERA_PROFILE_NAMES for r in (None,'sim-default','real-intrinsics')]))
    return result


import argparse
import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mobile_manipulator.config import ARM_CONTROL_CFG, BASE_COMMAND_LIMITS
from mobile_manipulator.config import yaml_loader
from mobile_manipulator.config.camera_cfg import WRIST_CAMERA_CFG, get_wrist_camera_config
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
from mobile_manipulator.config.gripper_parallel_control_cfg import PARALLEL_GRIPPER_CFG
from mobile_manipulator.config.runtime_cfg import RUNTIME_CFG
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())


class ConfigurationTests(unittest.TestCase):
    def test_exact_pre_migration_values_types_signatures_and_profiles(self):
        # 此 fixture 由迁移前工作区实值生成；它不是运行默认值来源。
        expected = json.loads((ROOT/'tests/data/configuration_before_yaml.json').read_text())
        # M2B-1 在迁移后追加了可选输出。保留迁移前快照，精确检查新增字段的类型与空默认值。
        key = 'camera_cfg.WristCameraConfig.signature'
        expected[key] = expected[key].removesuffix(') -> None') + ', extra_data_types: tuple[str, ...] = ()) -> None'
        for name, row in expected.items():
            if name == 'camera_cfg.WRIST_CAMERA_CFG' or name.startswith('camera_factory.'):
                row['extra_data_types'] = 'tuple:()'
        self.assertEqual(snapshot(), expected)

    def test_frozen_defaults_and_explicit_overrides(self):
        for cfg in (ARM_CONTROL_CFG, BASE_COMMAND_LIMITS, WRIST_CAMERA_CFG,
                    GRIPPER_CONTROL_CFG, PARALLEL_GRIPPER_CFG, RUNTIME_CFG, SIMULATION_CFG):
            self.assertEqual(type(cfg)(), cfg)
            field = dataclasses.fields(cfg)[0].name
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(cfg, field, getattr(cfg, field))
        copied = dataclasses.replace(BASE_COMMAND_LIMITS, vx_max=.3)
        self.assertEqual(copied.vx_max, .3)
        self.assertEqual(BASE_COMMAND_LIMITS.vx_max, 1.5)
        copied = dataclasses.replace(WRIST_CAMERA_CFG, clipping_range=[1, 4])
        self.assertEqual(copied.clipping_range, (1., 4.))
        self.assertTrue(all(type(v) is float for v in copied.clipping_range))
        self.assertIsNone(ARM_CONTROL_CFG.stiffness)
        self.assertEqual(dataclasses.replace(WRIST_CAMERA_CFG, update_period=0).update_period,0.)

    def test_missing_malformed_duplicate_unknown_and_unsafe_yaml(self):
        cases = ('', 'x: [', 'x: 1\nx: 2\n', 'y: 1\n', 'x: 1\ny: 2\n',
                 'x: !!python/object/apply:os.system [echo forbidden]\n',
                 '1: 2\n', '<<: {x: 1}\n')
        with tempfile.TemporaryDirectory() as tmp, patch.object(yaml_loader, 'CONFIG_DIR', Path(tmp)):
            with self.assertRaisesRegex(yaml_loader.ConfigurationError, 'missing.yaml'):
                yaml_loader.load_values('missing.yaml', {'x': float})
            for contents in cases:
                with self.subTest(contents=contents):
                    (Path(tmp)/'bad.yaml').write_text(contents)
                    with self.assertRaisesRegex(yaml_loader.ConfigurationError, 'bad.yaml'):
                        yaml_loader.load_values('bad.yaml', {'x': float})

    def test_strict_yaml_types_and_tuple_lengths(self):
        cases = [(float, 'true'), (float, '"1.0"'), (float, '.nan'), (float, '.inf'),
                 (int, '1.2'), (int, 'false'), (bool, '1'), (bool, '"false"'),
                 (str, 'null'), (str, '""'), (tuple[float,float], '[1,2,3]'),
                 (float, 'null')]
        with tempfile.TemporaryDirectory() as tmp, patch.object(yaml_loader, 'CONFIG_DIR', Path(tmp)):
            for kind, literal in cases:
                with self.subTest(kind=kind, literal=literal):
                    (Path(tmp)/'bad.yaml').write_text('x: '+literal)
                    with self.assertRaises(yaml_loader.ConfigurationError):
                        yaml_loader.load_values('bad.yaml', {'x': kind})
            (Path(tmp)/'valid.yaml').write_text('x: [1, 2.0]\ny: null\nz: false')
            values = yaml_loader.load_values('valid.yaml', {'x':tuple[float,float], 'y':float|None, 'z':bool})
            self.assertEqual(values, {'x':(1.,2.), 'y':None, 'z':False})
            self.assertIs(type(values['x'][0]), float)

    def test_ranges_and_cross_field_constraints(self):
        cases = [(BASE_COMMAND_LIMITS, {'vx_max':0.}),
                 (ARM_CONTROL_CFG, {'initial_joint_pos':[0.]*5}),
                 (ARM_CONTROL_CFG, {'stiffness':-1.}),
                 (ARM_CONTROL_CFG, {'teleop_ik_joint_step_limit_rad':0.}),
                 (WRIST_CAMERA_CFG, {'width':0}),
                 (WRIST_CAMERA_CFG, {'clipping_range':(2.,1.)}),
                 (WRIST_CAMERA_CFG, {'offset_quaternion_wxyz':(0.,0.,0.,0.)}),
                 (WRIST_CAMERA_CFG, {'intrinsics_override':(0.,)*9}),
                 (WRIST_CAMERA_CFG, {'T_gripper_camera':(0.,)*16}),
                 (GRIPPER_CONTROL_CFG, {'initial_opening':2.}),
                 (GRIPPER_CONTROL_CFG, {'closed_joint_position':0.}),
                 (PARALLEL_GRIPPER_CFG, {'q_max':-.1}),
                 (PARALLEL_GRIPPER_CFG, {'finger_mass':0.}),
                 (PARALLEL_GRIPPER_CFG, {'finger_size':(.1,-.1,.1)}),
                 (RUNTIME_CFG, {'port':65536}),
                 (RUNTIME_CFG, {'port':True}),
                 (RUNTIME_CFG, {'base_command_lease_s':6.}),
                 (RUNTIME_CFG, {'max_message_bytes':0}),
                 (SIMULATION_CFG, {'physics_dt_s':float('nan')}),
                 (SIMULATION_CFG, {'device':'cuda:-1'}),
                 (SIMULATION_CFG, {'rendering_mode':'unknown'})]
        for cfg, changes in cases:
            with self.subTest(cfg=type(cfg).__name__, changes=changes):
                with self.assertRaisesRegex(yaml_loader.ConfigurationError, '.yaml'):
                    dataclasses.replace(cfg, **changes)

    def test_invalid_yaml_fails_at_configuration_import(self):
        # 在隔离临时包测试真正的 import 路径，不改工作区 YAML，也不依赖已加载缓存。
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp)/'mobile_manipulator'
            pkg.mkdir()
            (pkg/'__init__.py').write_text('')
            shutil.copytree(ROOT/'mobile_manipulator/config', pkg/'config',
                            ignore=shutil.ignore_patterns('__pycache__'))
            runtime = pkg/'config/values/runtime.yaml'
            runtime.write_text(runtime.read_text().replace('port: 49321','port: 99999'))
            result = subprocess.run([sys.executable,'-c',
                'import mobile_manipulator.config.runtime_cfg'], cwd=tmp,
                capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('runtime.yaml',result.stderr)
            self.assertIn('port',result.stderr)
            # sim_default 未使用 K，也必须拒绝配置文件内的非法标定值。
            camera = pkg/'config/values/camera.yaml'
            camera.write_text(camera.read_text().replace('[610.180,','[-610.180,'))
            result = subprocess.run([sys.executable,'-c',
                'import mobile_manipulator.config.camera_cfg'], cwd=tmp,
                capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('camera.yaml',result.stderr)
            self.assertIn('intrinsics_override',result.stderr)

    def test_import_from_other_cwd_without_simulator(self):
        code = f'''import sys
sys.path.insert(0, {str(ROOT)!r})
from tests.foundation.test_configuration import snapshot
import json
print(json.dumps(snapshot()))
assert not any(k.split('.')[0] in ('isaaclab','isaacsim','omni','pxr') for k in sys.modules)
'''
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable,'-c',code],cwd=tmp,
                                    capture_output=True,text=True,timeout=10,check=True)
        self.assertEqual(json.loads(result.stdout),snapshot())

    def test_real_gui_cli_defaults_and_override_order_offline(self):
        # 仅执行实际 GUI 的 argparse 区段；AppLauncher 用只注册参数的替身。
        from mobile_manipulator.config.camera_cfg import CAMERA_PROFILE_NAMES, SIM_DEFAULT
        from mobile_manipulator.config.camera_demo_cfg import OBSERVATION_POSE_NAMES
        from mobile_manipulator.scene.scene_cfg import SCENE_NAMES
        class LauncherArguments:
            @staticmethod
            def add_app_launcher_args(parser):
                parser.add_argument('--device',default='cuda:0')
                parser.add_argument('--rendering_mode',default='balanced')
                parser.add_argument('--headless',action='store_true')
        tree=ast.parse((ROOT/'launch/mobile_manipulator_gui.py').read_text())
        start=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='parser' for t in n.targets))
        end=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='args' for t in n.targets))
        env=dict(argparse=argparse,math=math,Path=Path,__doc__='',AppLauncher=LauncherArguments,
                 ARM_CONTROL_CFG=ARM_CONTROL_CFG,SIMULATION_CFG=SIMULATION_CFG,
                 CAMERA_PROFILE_NAMES=CAMERA_PROFILE_NAMES,SIM_DEFAULT=SIM_DEFAULT,
                 OBSERVATION_POSE_NAMES=OBSERVATION_POSE_NAMES,SCENE_NAMES=SCENE_NAMES)
        exec(compile(ast.Module(body=tree.body[start:end],type_ignores=[]),'gui_parser','exec'),env)
        parser=env['parser']; default=parser.parse_args([])
        self.assertEqual(default.device,SIMULATION_CFG.device)
        self.assertEqual(default.rendering_mode,SIMULATION_CFG.rendering_mode)
        self.assertEqual(default.arm_cartesian_speed,ARM_CONTROL_CFG.arm_cartesian_teleop_speed_m_s)
        self.assertEqual(default.arm_cartesian_angular_speed_deg_s,math.degrees(ARM_CONTROL_CFG.arm_cartesian_teleop_angular_speed_rad_s))
        override=parser.parse_args(['--device','cuda:1','--rendering_mode','quality',
                                   '--arm-cartesian-speed','0.02','--camera-profile','real_intrinsics'])
        self.assertEqual((override.device,override.rendering_mode,override.arm_cartesian_speed),('cuda:1','quality',.02))
        self.assertEqual(get_wrist_camera_config(override.camera_profile,True).profile,'real_intrinsics')
        self.assertFalse(WRIST_CAMERA_CFG.enable_camera_preview)

    def test_original_exports_consumers_and_source_paths(self):
        from mobile_manipulator.config import CONFIGURATION_SOURCE, ARM_CONFIGURATION_SOURCE
        from mobile_manipulator.control.arm_target import DEFAULT_ARM_TARGET_SPEED_RAD_S
        from mobile_manipulator.teleop import runtime_command_server
        from mobile_manipulator.config.gripper_cfg import get_gripper_cfg, GRIPPER_TYPE
        self.assertEqual(DEFAULT_ARM_TARGET_SPEED_RAD_S,ARM_CONTROL_CFG.development_motion_speed_rad_s)
        self.assertIs(runtime_command_server.RUNTIME_CFG,RUNTIME_CFG)
        self.assertIs(get_gripper_cfg(),PARALLEL_GRIPPER_CFG)
        self.assertEqual(GRIPPER_TYPE,'parallel')
        for source in (CONFIGURATION_SOURCE,ARM_CONFIGURATION_SOURCE):
            self.assertTrue((ROOT/source).is_file())
            self.assertTrue(source.endswith('.yaml'))

    def test_authored_usda_matches_build_parameters_read_only(self):
        # 文本层参数一致性，不冒称完成 USD composition 或 PhysX 运行检查。
        text=(ROOT/'description/parallel_gripper.usda').read_text()
        cfg=PARALLEL_GRIPPER_CFG
        def numbers(attribute):
            return [float(v) for v in re.findall(r'\b'+re.escape(attribute)+r' = ([-+\d.eE]+)',text)]
        for attribute,value,count in (
            ('physics:mass',cfg.finger_mass,2),
            ('physics:lowerLimit',cfg.q_min,2),('physics:upperLimit',cfg.q_max,2),
            ('physxJoint:maxJointVelocity',cfg.max_velocity,2),
            ('drive:linear:physics:stiffness',cfg.stiffness,1),
            ('drive:linear:physics:damping',cfg.damping,1),
            ('drive:linear:physics:maxForce',cfg.max_force,1),
            ('drive:linear:physics:targetPosition',cfg.q_max,1)):
            self.assertEqual(numbers(attribute),[value]*count,attribute)
        vectors=lambda key: [tuple(map(float,v.split(','))) for v in re.findall(re.escape(key)+r' = \(([^)]+)\)',text)]
        self.assertEqual(vectors('physics:localPos0'),[(0.,s*(cfg.minimum_gap+cfg.finger_size[1])/2,cfg.finger_center_z) for s in (1,-1)])
        x,y,z=cfg.finger_size
        expected=tuple(cfg.finger_mass*v/12 for v in (y*y+z*z,x*x+z*z,x*x+y*y))
        inertias=vectors('physics:diagonalInertia')
        self.assertEqual(len(inertias),2)
        for inertia in inertias:
            for actual,wanted in zip(inertia,expected):
                self.assertTrue(math.isclose(actual,wanted,rel_tol=1e-6,abs_tol=0))
        builder=ast.parse((ROOT/'tools/model/build_parallel_gripper.py').read_text())
        self.assertTrue(any(isinstance(n,ast.ImportFrom) and n.module=='mobile_manipulator.config.gripper_parallel_control_cfg'
                            and any(a.name=='PARALLEL_GRIPPER_CFG' and a.asname=='CFG' for a in n.names) for n in ast.walk(builder)))


if __name__ == '__main__':
    unittest.main()
