"""Send to an ALREADY RUNNING GUI. Accepted means queued, not reached."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())))
from mobile_manipulator.control.arm_target import angles_to_rad, validate_speed, DEFAULT_ARM_TARGET_SPEED_RAD_S
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.config.camera_demo_cfg import resolve_camera_observation_pose
from mobile_manipulator.teleop.runtime_command_server import send_command
import math


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--deg',nargs=6,type=float)
    target.add_argument('--rad',nargs=6,type=float)
    target.add_argument('--home',action='store_true')
    target.add_argument('--observation',action='store_true',
                        help='recommended real_intrinsics observation pose')
    parser.add_argument('--max-speed-deg-s',type=float,default=math.degrees(DEFAULT_ARM_TARGET_SPEED_RAD_S),
                        help='linear command cap; --home uses the shared default')
    args = parser.parse_args()
    try:
        speed = validate_speed(math.radians(args.max_speed_deg_s))
        if args.home and speed != DEFAULT_ARM_TARGET_SPEED_RAD_S:
            parser.error('--home uses default speed; do not specify a different speed')
        if args.home:
            command = {'type':'arm_home'}
        else:
            if args.observation:
                _, joint5_deg = resolve_camera_observation_pose('real_intrinsics')
                q = list(ARM_CONTROL_CFG.initial_joint_pos)
                q[4] = math.radians(joint5_deg)
            else:
                q = angles_to_rad(args.deg if args.deg is not None else args.rad,
                                  'deg' if args.deg is not None else 'rad')
            command = dict(type='arm_target', q=q, unit='rad', mode='linear',
                           max_speed_rad_s=speed)
        reply = send_command(command)
        print(json.dumps(reply))
        return 0 if reply['ok'] else 1
    except (ValueError,OSError) as exc:
        print(f'ARM COMMAND FAILED: {exc}; runtime command server unavailable or request invalid',file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
