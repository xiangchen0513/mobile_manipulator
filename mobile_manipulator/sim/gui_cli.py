"""纯离线 GUI 参数解析与校验层（零 Isaac Sim / AppLauncher 依赖，可供离线单测直接验证）。

说明：
- `--scene` 仅暴露 `PUBLIC_SCENE_NAMES = ('empty', 'open_table_50', 'constrained_shelf_35')`，默认 `'empty'`
  保留安全空场语义；
- 已移除退役的 M0 演示开关（`--ground-truth-grasp-*`、`--occlusion-*`、旧 40 cm 桌面检查开关）；
- 保留仍具价值的相机、机械臂安全、设备与自由空间/正式场景遥控选项。
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any, Sequence

from mobile_manipulator.config import ARM_CONTROL_CFG, BASE_COMMAND_LIMITS
from mobile_manipulator.config.camera_cfg import (
    CAMERA_PROFILE_NAMES,
    SIM_DEFAULT,
    get_wrist_camera_config,
)
from mobile_manipulator.config.camera_demo_cfg import OBSERVATION_POSE_NAMES
from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG, validate_device
from mobile_manipulator.scene.catalog import PUBLIC_SCENE_NAMES

RETIRED_GUI_FLAGS: tuple[str, ...] = (
    '--ground-truth-grasp-mission',
    '--ground-truth-grasp-rgbd-mission',
    '--ground-truth-grasp-check',
    '--occlusion-mission',
    '--occlusion-check',
    '--scene-check',
    '--base-safety-check',
    '--camera-visual-mission',
    '--collision-workspace-check',
    '--collision-workspace-mode',
    '--runtime-collision-check',
    '--training-scene-check',
    '--reuse-manual-contact-evidence',
    '--arm-cartesian-check',
    '--arm-cartesian-contact-check',
    '--arm-cartesian-stability-check',
    '--arm-orientation-check',
    '--arm-orientation-recovery-check',
    '--safety-1-check',
    '--safety-1-suite',
    '--safety-2a-check',
    '--safety-2a-suite',
)


def configure_gui_parser(
    parser: argparse.ArgumentParser,
    *,
    scene_choices: Sequence[str] = PUBLIC_SCENE_NAMES,
) -> argparse.ArgumentParser:
    """向给定 ArgumentParser 注册当前正式 GUI 的全部参数（不含已退役 M0 演示开关）。"""
    parser.add_argument(
        '--render-gpu',
        type=int,
        default=None,
        help='Independent RTX/Vulkan GPU index; conflicts with Kit activeGpu are rejected',
    )
    parser.add_argument(
        '--scene',
        choices=tuple(scene_choices),
        default='empty',
        help='Formal scene preset (empty | open_table_50 | constrained_shelf_35); default preserves empty world',
    )
    parser.add_argument(
        '--base-safety-mode',
        choices=('manual_safe', 'task', 'legacy'),
        default='manual_safe',
        help='manual_safe: near slowdown; task: contact filtering only; legacy: old front-x guard',
    )
    parser.add_argument(
        '--arm-safety-mission',
        action='store_true',
        help='Run a safe arm pose and joint-limit rejection diagnostic',
    )
    parser.add_argument(
        '--camera-check',
        action='store_true',
        help='Run wrist RGB-D diagnostic; requires --enable_cameras',
    )
    parser.add_argument(
        '--camera-profile',
        choices=CAMERA_PROFILE_NAMES,
        default=SIM_DEFAULT,
        help='Wrist Camera profile; default sim_default',
    )
    parser.add_argument(
        '--camera-preview',
        action='store_true',
        help='Open an additional live wrist-camera viewport',
    )
    parser.add_argument(
        '--observation-pose',
        choices=OBSERVATION_POSE_NAMES,
        default=None,
        help='Optional wrist-camera observation pose name',
    )
    parser.add_argument(
        '--arm-speed-deg',
        type=float,
        default=None,
        help='Camera diagnostic command speed override (deg/s); default from ARM_CONTROL_CFG',
    )
    for name, value in [('linear-speed-min', 0.02), ('yaw-speed-min', 0.05)]:
        parser.add_argument('--' + name, type=float, default=value)
    parser.add_argument('--status-hz', type=float, default=2.0)
    parser.add_argument(
        '--arm-cartesian-speed',
        type=float,
        default=ARM_CONTROL_CFG.arm_cartesian_teleop_speed_m_s,
        help='Numpad Cartesian translation speed in m/s; default from arm_control_cfg',
    )
    parser.add_argument(
        '--arm-cartesian-angular-speed-deg-s',
        type=float,
        default=math.degrees(ARM_CONTROL_CFG.arm_cartesian_teleop_angular_speed_rad_s),
        help='Numpad base-frame angular jog speed in deg/s (converted to rad/s)',
    )
    parser.add_argument(
        '--debug-input',
        action='store_true',
        help='Print raw Kit input and resolved demo actions',
    )
    parser.add_argument(
        '--smoke',
        action='store_true',
        help='GUI event-injection smoke, writes separate report and exits',
    )
    parser.add_argument(
        '--config-device-check',
        type=Path,
        default=None,
        help='Developer device smoke evidence directory; run and exit',
    )
    return parser


def _add_offline_stub_launcher_args(parser: argparse.ArgumentParser) -> None:
    """无 Isaac 环境离线测试时注册 AppLauncher 通用参数桩（保持默认值与正式入口一致）。"""
    parser.add_argument('--device', type=str, default=SIMULATION_CFG.device)
    parser.add_argument('--rendering_mode', type=str, default=SIMULATION_CFG.rendering_mode)
    parser.add_argument('--headless', action='store_true', default=False)
    parser.add_argument('--enable_cameras', action='store_true', default=False)
    parser.add_argument('--livestream', type=int, default=0)
    parser.add_argument('--kit_args', type=str, default='')


def build_gui_parser(
    *,
    description: str = 'Mobile Manipulator Simulation Infrastructure GUI / manual teleoperation.',
    app_launcher_cls: Any = None,
    scene_choices: Sequence[str] = PUBLIC_SCENE_NAMES,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    configure_gui_parser(parser, scene_choices=scene_choices)
    if app_launcher_cls is not None:
        app_launcher_cls.add_app_launcher_args(parser)
    else:
        _add_offline_stub_launcher_args(parser)
    parser.set_defaults(
        device=SIMULATION_CFG.device,
        rendering_mode=SIMULATION_CFG.rendering_mode,
        headless=False,
    )
    return parser


def validate_gui_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    *,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """校验已解析的 GUI 参数并返回派生的相机与启动设备配置（纯 CPU，无 Isaac 依赖）。"""
    env = os.environ if environ is None else environ
    try:
        validate_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))

    selected_camera_cfg = get_wrist_camera_config(args.camera_profile)
    camera_preview_enabled = bool(args.camera_preview or selected_camera_cfg.enable_camera_preview)
    camera_cfg = get_wrist_camera_config(args.camera_profile, enable_camera_preview=camera_preview_enabled)
    enable_wrist_camera = bool(getattr(args, 'enable_cameras', False) or camera_preview_enabled)
    args.enable_cameras = enable_wrist_camera

    if args.camera_profile != SIM_DEFAULT and not enable_wrist_camera:
        parser.error('--camera-profile requires --enable_cameras or --camera-preview')
    if args.arm_speed_deg is not None and (
        not args.camera_check or not math.isfinite(args.arm_speed_deg) or args.arm_speed_deg <= 0
    ):
        parser.error('--arm-speed-deg requires --camera-check and a finite positive value')
    if args.camera_check and (not enable_wrist_camera or args.smoke or args.arm_safety_mission):
        parser.error('--camera-check requires --enable_cameras and excludes --smoke/--arm-safety-mission')
    if args.arm_safety_mission and (args.smoke or args.camera_check):
        parser.error('--arm-safety-mission excludes --smoke and --camera-check')
    if getattr(args, 'headless', False):
        parser.error('GUI demo requires interactive mode (no --headless)')
    if not 2 <= args.status_hz <= 5:
        parser.error('--status-hz must be between 2 and 5')
    if not math.isfinite(args.arm_cartesian_speed) or args.arm_cartesian_speed <= 0:
        parser.error('--arm-cartesian-speed must be finite and positive (m/s)')
    if not math.isfinite(args.arm_cartesian_angular_speed_deg_s) or args.arm_cartesian_angular_speed_deg_s <= 0:
        parser.error('--arm-cartesian-angular-speed-deg-s must be finite and positive')
    args.arm_cartesian_angular_speed_rad_s = math.radians(args.arm_cartesian_angular_speed_deg_s)
    if not (
        0 < args.linear_speed_min <= 0.2 <= BASE_COMMAND_LIMITS.linear_speed_setting_max < float('inf')
        and 0 < args.yaw_speed_min <= 0.4 <= BASE_COMMAND_LIMITS.yaw_speed_setting_max < float('inf')
    ):
        parser.error('Finite positive demo speed bounds must contain initial .2/.4 speeds')
    if (
        env.get('HEADLESS', '0') != '0'
        or env.get('LIVESTREAM', '0') != '0'
        or getattr(args, 'livestream', 0) > 0
    ):
        parser.error('GUI demo requires HEADLESS=0 and LIVESTREAM=0')
    try:
        launch_request = prepare_launch(args)
    except ValueError as exc:
        parser.error(str(exc))

    return {
        'camera_cfg': camera_cfg,
        'camera_preview_enabled': camera_preview_enabled,
        'enable_wrist_camera': enable_wrist_camera,
        'launch_request': launch_request,
    }


def parse_gui_args(
    argv: Sequence[str] | None = None,
    *,
    app_launcher_cls: Any = None,
    environ: dict[str, str] | None = None,
) -> tuple[argparse.Namespace, dict[str, Any]]:
    parser = build_gui_parser(app_launcher_cls=app_launcher_cls)
    args = parser.parse_args(argv)
    resolved = validate_gui_args(args, parser, environ=environ)
    return args, resolved


__all__ = [
    'RETIRED_GUI_FLAGS',
    'build_gui_parser',
    'configure_gui_parser',
    'parse_gui_args',
    'validate_gui_args',
]
