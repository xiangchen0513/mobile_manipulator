"""机器人核心资产与可复现外部扫描物体资产（YCB）导出。

说明：
- ARM_JOINT_NAMES / MOBILE_MANIPULATOR_CFG 依赖 isaaclab，采用 PEP 562 延迟导入，
  使纯 CPU 离线脚本/测试可直接导入 mobile_manipulator.assets.ycb_registry 而不强依赖 Isaac Lab。
- 防信息泄漏硬规范：YCB 真实网格路径、尺寸、质量、碰撞体规格与离线几何缓存仅供建场、物理仿真与离线评测使用。
"""
from .ycb_registry import (
    YCB_DEFAULT_OBJECTS,
    YCB_FIRST_BATCH_SPECS,
    YCB_GRASP_TARGET_IDS,
    YcbAssetSpec,
    build_ycb_asset_slot_catalog,
    build_ycb_shelf_object_specs,
    get_ycb_spec,
    load_ycb_manifest,
)

__all__ = [
    "ARM_JOINT_NAMES",
    "MOBILE_MANIPULATOR_CFG",
    "YcbAssetSpec",
    "YCB_FIRST_BATCH_SPECS",
    "YCB_GRASP_TARGET_IDS",
    "YCB_DEFAULT_OBJECTS",
    "get_ycb_spec",
    "load_ycb_manifest",
    "build_ycb_shelf_object_specs",
    "build_ycb_asset_slot_catalog",
]


def __getattr__(name: str):
    if name in ("ARM_JOINT_NAMES", "MOBILE_MANIPULATOR_CFG"):
        from . import mobile_manipulator_cfg as _cfg
        return getattr(_cfg, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
