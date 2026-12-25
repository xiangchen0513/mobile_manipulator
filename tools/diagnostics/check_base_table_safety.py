"""[已退役] 早期 M0 40 cm 桌面底盘安全检查入口（原依赖 --scene tabletop40 与 --base-safety-check）。

正式研究场景已收敛为 open_table_50 与 constrained_shelf_35；
历史原始证据保留于 docs/archive_legacy_codex/ 与 generated/evidence/。
当前离线底盘安全与接触策略回归请运行：
  python3 -B -m unittest tests/foundation/test_contact_policy.py tests/foundation/test_contact_safety.py
"""
import sys


def main() -> int:
    print(
        '[RETIRED] check_base_table_safety.py depended on retired M0 flags '
        '(--scene tabletop40 / --base-safety-check) and no longer launches launch/mobile_manipulator_gui.py. '
        'Use tests/foundation/test_contact_policy.py or launch GUI with --scene open_table_50 / constrained_shelf_35.',
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
