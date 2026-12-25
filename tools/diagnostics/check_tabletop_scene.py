"""[已退役] 早期 M0 C0 40 cm 单方块桌面检查入口（原依赖 --scene tabletop40 与 --scene-check）。

正式场景已收敛为 open_table_50 与 constrained_shelf_35，几何等价与校验回归见：
  python3 -B -m unittest tests/scenes/test_scene_presets_and_equivalence.py
"""
import sys


def main() -> int:
    print(
        '[RETIRED] check_tabletop_scene.py depended on retired M0 flags '
        '(--scene tabletop40 / --scene-check) and no longer launches launch/mobile_manipulator_gui.py. '
        'Use --scene open_table_50 / constrained_shelf_35 or tests/scenes/test_scene_presets_and_equivalence.py.',
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
