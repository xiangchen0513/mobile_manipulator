"""Paths inside the mobile_manipulator component; safe before AppLauncher."""
from pathlib import Path

MOBILE_MANIPULATOR_ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION_DIR = MOBILE_MANIPULATOR_ROOT / "description"
ASSETS_DIR = MOBILE_MANIPULATOR_ROOT / "assets"
GENERATED_DIR = MOBILE_MANIPULATOR_ROOT / "generated"
# Checked-in, read-only model/reference data; generated/ contains rebuildable outputs.
RUNTIME_DESCRIPTION_DIR = DESCRIPTION_DIR / "runtime"
KINEMATICS_URDF = RUNTIME_DESCRIPTION_DIR / "kinematics_v02.urdf"
MERGED_FRAMES_PATH = RUNTIME_DESCRIPTION_DIR / "merged_frames_v02.json"
GRASP_CORRIDOR_REFERENCE_PATH = RUNTIME_DESCRIPTION_DIR / "grasp_corridor_reference.json"
