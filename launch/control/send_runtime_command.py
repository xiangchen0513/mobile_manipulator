"""Local GUI operator commands. Currently only whole-robot reset."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents
        if (p/'mobile_manipulator/project_paths.py').is_file())))
from mobile_manipulator.teleop.runtime_command_server import send_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('reset',))
    args = parser.parse_args()
    try:
        reply = send_command({'type':args.command})
        print(json.dumps(reply))
        return 0 if reply['ok'] else 1
    except (ValueError,OSError) as exc:
        print(f'RUNTIME COMMAND FAILED: runtime command server unavailable: {exc}',file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
