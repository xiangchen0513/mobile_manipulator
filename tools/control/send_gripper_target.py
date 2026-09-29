"""Send normalized opening to an already running GUI: 0 closed, 1 open."""
import argparse,json,sys
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())))
from mobile_manipulator.teleop.runtime_command_server import send_command
from mobile_manipulator.control.gripper_target import validate_gripper_target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('value',type=float,help='continuous normalized opening [0,1]')
    args=parser.parse_args()
    try:
        reply=send_command(dict(type='gripper_target',value=validate_gripper_target(args.value)))
        print(json.dumps(reply))
        return 0 if reply['ok'] else 1
    except (ValueError,OSError) as exc:
        print(f'GRIPPER COMMAND FAILED: {exc}; GUI runtime server must already be running',file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
