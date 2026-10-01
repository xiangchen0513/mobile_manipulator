"""C3 场景几何、部分遮挡、C2 走廊及 reset 诊断；不执行抓取或移动底盘。"""
from pathlib import Path
import runpy
import sys

root = next(p for p in Path(__file__).resolve().parents
            if (p / 'mobile_manipulator/project_paths.py').is_file())
sys.path.insert(0, str(root))
sys.argv = [str(root / 'launch/mobile_manipulator_gui.py'), '--scene', 'occlusion40',
            '--camera-profile', 'real_intrinsics', '--enable_cameras', '--camera-preview', '--occlusion-check', *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name='__main__')
