"""[已退役] 早期 M0 C2 真值抓取验收入口（原依赖 --scene tabletop40 与 --ground-truth-grasp-check）。

早期真值抓取演示及对应 GUI 开关已于 infra02 退役；历史证据保留于 docs/archive_legacy_codex/。
正式研究场景请使用 --scene open_table_50 或 --scene constrained_shelf_35。
"""
import sys


def main() -> int:
    print(
        '[RETIRED] check_ground_truth_grasp.py depended on retired M0 flags '
        '(--scene tabletop40 / --ground-truth-grasp-check) and no longer launches launch/mobile_manipulator_gui.py. '
        'Historical evidence remains archived under docs/archive_legacy_codex/ and generated/evidence/.',
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
