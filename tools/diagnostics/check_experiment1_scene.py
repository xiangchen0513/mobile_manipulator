"""[已退役] 早期单方块 experiment1_table50 几何检查入口（原依赖 GUI --scene experiment1_table50）。

正式研究场景已收敛为 open_table_50 与 constrained_shelf_35；
experiment1_table50 的历史几何与不可变回归保留于 tests/legacy/test_experiment1_scene.py，
历史验收证据保留于 docs/archive_legacy_codex/version_log/SAFETY_1_2A_EXPERIMENT1_TABLE50.md。
"""
import sys


def main() -> int:
    print(
        '[RETIRED] check_experiment1_scene.py depended on legacy GUI scene experiment1_table50 '
        'and no longer launches launch/mobile_manipulator_gui.py. '
        'Legacy geometry checks remain in tests/legacy/test_experiment1_scene.py; '
        'formal GUI scenes are open_table_50 and constrained_shelf_35.',
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
