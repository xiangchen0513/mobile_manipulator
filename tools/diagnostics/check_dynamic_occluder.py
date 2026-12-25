"""[已退役] 早期单方块 experiment1_table50 动态遮挡物理检查入口（原依赖 GUI --scene experiment1_table50）。

动态遮挡离线单元测试保留于 tests/foundation/test_dynamic_occluder.py；
历史物理验收证据保留于 docs/archive_legacy_codex/design/SCENE_INFRASTRUCTURE.md 与 generated/evidence/dynamic_occluder/。
"""
import sys


def main() -> int:
    print(
        '[RETIRED] check_dynamic_occluder.py depended on legacy GUI scene experiment1_table50 '
        'and no longer launches launch/mobile_manipulator_gui.py. '
        'Run offline dynamic-occluder tests via tests/foundation/test_dynamic_occluder.py; '
        'formal GUI scenes are open_table_50 and constrained_shelf_35.',
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
