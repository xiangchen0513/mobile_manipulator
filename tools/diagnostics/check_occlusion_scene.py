"""[已退役] 早期 M0 C3 40 cm 遮挡走廊检查入口（原依赖 --scene occlusion40 与 --occlusion-check）。

纯几何射线-AABB 走廊校验已迁至 mobile_manipulator.scene.occlusion_geometry；
历史证据保留于 docs/archive_legacy_codex/tasks/OCCLUSION_SCENE.md。
"""
import sys


def main() -> int:
    print(
        '[RETIRED] check_occlusion_scene.py depended on retired M0 flags '
        '(--scene occlusion40 / --occlusion-check) and no longer launches launch/mobile_manipulator_gui.py. '
        'Reusable ray-AABB corridor checks live in mobile_manipulator.scene.occlusion_geometry.',
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
