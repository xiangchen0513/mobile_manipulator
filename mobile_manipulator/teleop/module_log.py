"""TTY-only informational prefixes. Never use this to recolor errors/warnings."""
import os
import sys

COLORS = {'ARM':94, 'GRIPPER':92, 'BASE':93}


def module_log(module, message):
    prefix = f'[{module}]'
    if sys.stdout.isatty() and 'NO_COLOR' not in os.environ and module in COLORS:
        prefix = f'\033[{COLORS[module]}m{prefix}\033[0m'
    print(f'{prefix} {message}',flush=True)
