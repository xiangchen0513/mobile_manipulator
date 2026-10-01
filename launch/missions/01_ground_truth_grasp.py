"""Tutorial 01: grasp the tabletop40 cube using simulator ground truth."""
from pathlib import Path
import runpy
import sys

root = next(p for p in Path(__file__).resolve().parents
            if (p/'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0, str(root))
sys.argv = [str(root/'launch/mobile_manipulator_gui.py'), '--scene', 'tabletop40',
            '--ground-truth-grasp-mission', *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name='__main__')
