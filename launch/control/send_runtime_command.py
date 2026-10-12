"""Local GUI operator reset / leased body-frame base velocity / stop."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())))
from mobile_manipulator.teleop.runtime_command_server import send_command
from mobile_manipulator.config.runtime_cfg import RUNTIME_CFG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('reset','base','stop','safety-status'))
    parser.add_argument('--vx',type=float,default=0.,help='body forward m/s')
    parser.add_argument('--vy',type=float,default=0.,help='body left m/s')
    parser.add_argument('--wz',type=float,default=0.,help='body CCW rad/s')
    parser.add_argument('--duration',type=float,default=RUNTIME_CFG.base_command_lease_s,
                        help=f'base wall-clock lease seconds, maximum {RUNTIME_CFG.max_base_command_lease_s:g}')
    args = parser.parse_args()
    try:
        command = {'type':args.command if args.command=='reset' else 'base_stop'}
        if args.command=='safety-status':
            command = {'type':'safety_status'}
        if args.command=='base':
            command=dict(type='base_velocity',command=[args.vx,args.vy,args.wz],duration_s=args.duration)
        reply = send_command(command)
        print(json.dumps(reply))
        return 0 if reply['ok'] else 1
    except (ValueError,OSError) as exc:
        print(f'RUNTIME COMMAND FAILED: runtime command server unavailable: {exc}',file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
