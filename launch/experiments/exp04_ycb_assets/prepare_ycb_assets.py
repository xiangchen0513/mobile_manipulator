"""CLI 工具：下载、校验、转换第一批 YCB 真实扫描物体至可移植 OpenUSD (.usda) 与几何缓存。

用法（建议在 env_isaaclab 下运行以使用 trimesh）：
  /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python \
      launch/experiments/exp04_ycb_assets/prepare_ycb_assets.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mobile_manipulator.assets.ycb_converter import prepare_all_ycb_assets
from mobile_manipulator.assets.ycb_registry import YCB_FIRST_BATCH_SPECS, YCB_MANIFEST_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description='Download, verify, and convert YCB google_16k assets to USD.')
    parser.add_argument(
        '--ids',
        nargs='*',
        default=None,
        help='Optional subset of YCB IDs (default: all 12 first-batch assets).',
    )
    parser.add_argument('--force-redownload', action='store_true')
    parser.add_argument('--no-verify-sha', action='store_true')
    args = parser.parse_args()

    ids = tuple(args.ids) if args.ids else tuple(s.ycb_id for s in YCB_FIRST_BATCH_SPECS)
    manifest = prepare_all_ycb_assets(
        ids,
        verify_existing_sha256=not args.no_verify_sha,
        force_redownload=bool(args.force_redownload),
    )
    print(f'[YCB] Prepared {len(ids)} assets -> manifest: {YCB_MANIFEST_PATH}')
    print(
        f'{"YCB ID":22s} | {"Cat":4s} | {"Cls":6s} | {"Mass(g)":7s} | '
        f'{"Canon XYZ (mm)":22s} | {"MinW":5s} | {"<=80":4s} | {"ColMode":19s} | {"InertiaSrc"}'
    )
    print('-' * 124)
    for yid in ids:
        a = manifest['assets'][yid]
        sx, sy, sz = a['canonical_size_xyz_mm']
        ph = a['physics']
        print(
            f'{yid:22s} | {a["shape_category"][:4]:4s} | {a["semantic_class"]:6s} | '
            f'{ph["mass_kg"]*1000:7.1f} | ({sx:5.1f},{sy:5.1f},{sz:5.1f}) | '
            f'{a["min_horizontal_width_mm"]:5.1f} | {str(a["fits_80mm_plan_limit"]):4s} | '
            f'{a["collision_approximation"]:19s} | {ph["inertia_source"]}'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
