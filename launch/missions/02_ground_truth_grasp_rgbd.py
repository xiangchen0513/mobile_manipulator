"""教程 02：使用腕部 RGB-D 和实时 preview 观察共享 C2 真值抓取。"""
from pathlib import Path
import argparse
import runpy
import sys

root = next(p for p in Path(__file__).resolve().parents
            if (p / 'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0, str(root))
from mobile_manipulator.config.camera_cfg import CAMERA_PROFILE_NAMES, REAL_INTRINSICS
from mobile_manipulator.config.camera_demo_cfg import OBSERVATION_POSE_NAMES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--camera-profile', choices=CAMERA_PROFILE_NAMES, default=REAL_INTRINSICS)
parser.add_argument('--camera-preview', action='store_true', help='额外打开腕部 Camera 实时 viewport')
parser.add_argument('--observation-pose', choices=OBSERVATION_POSE_NAMES, default=None,
                    help='观察姿态；默认按 camera profile 选择')
# Standard AppLauncher arguments (including --device) are parsed by the GUI.
mission_args, framework_args = parser.parse_known_args()
sys.argv = [
    str(root / 'launch/mobile_manipulator_gui.py'),
    '--scene', 'tabletop40', '--enable_cameras', '--ground-truth-grasp-rgbd-mission',
    '--camera-profile', mission_args.camera_profile,
]
if mission_args.camera_preview:
    sys.argv.append('--camera-preview')
if mission_args.observation_pose is not None:
    sys.argv.extend(['--observation-pose', mission_args.observation_pose])
sys.argv.extend(framework_args)
runpy.run_path(sys.argv[0], run_name='__main__')
