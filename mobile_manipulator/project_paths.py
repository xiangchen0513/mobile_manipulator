"""Paths inside the mobile_manipulator component; safe before AppLauncher."""
from pathlib import Path

MOBILE_MANIPULATOR_ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION_DIR = MOBILE_MANIPULATOR_ROOT / "description"
ASSETS_DIR = MOBILE_MANIPULATOR_ROOT / "assets"
GENERATED_DIR = MOBILE_MANIPULATOR_ROOT / "generated"
