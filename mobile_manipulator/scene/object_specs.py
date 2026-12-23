"""场景物体刚体规格公共契约（正式场景与历史场景共享，消除正式场景对 scene/legacy 的依赖）。

说明：
- `SceneObjectSpec` 为通用刚体几何与物理属性基类（SI 单位）；
- `ShelfObjectSpec` 在此基础上扩展语义类别映射、复合 USD 资产与离线几何缓存路径
  （`geom_cache_path` / `asset_source` 仅供建场与离线评测使用，严禁在线策略读取）。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SceneObjectSpec:
    """场景内可抓取或遮挡刚体的几何与物理规格（SI 单位）。"""
    name: str
    shape: str                              # 'cuboid' | 'cylinder'
    size: tuple[float, float, float]        # cuboid: (dx, dy, dz); cylinder: (diameter, diameter, height)
    mass: float
    color: tuple[float, float, float]
    park_pos: tuple[float, float, float]    # 非激活时的停放位置（远离桌面操作区）
    static_friction: float = 0.85
    dynamic_friction: float = 0.80
    restitution: float = 0.0
    is_obstacle: bool = False

    @property
    def prim_path(self) -> str:
        prefix = 'Obs' if self.is_obstacle else 'Obj'
        return f'/World/Scene/{prefix}_{self.name}'

    @property
    def half_height(self) -> float:
        return 0.5 * self.size[2]

    @property
    def radius(self) -> float:
        return 0.5 * self.size[0]


@dataclass(frozen=True)
class ShelfObjectSpec(SceneObjectSpec):
    """扩展刚体规格：支持语义类别映射（同类多实例）、复合 USD 资产与离线几何缓存路径。

    防泄漏约束：geom_cache_path 与 asset_source 仅供建场与离线精细几何评测使用，严禁在线策略读取。
    """
    semantic_class: str = ''                # 'box' | 'can' | 'bottle' | 'barrier' | 'mug' | 'bowl'
    usd_path: str | None = None             # 非 None 时通过 UsdFileCfg 加载复合/扫描刚体资产
    geom_cache_path: str | None = None      # [离线专用] 精确几何缓存 (.npz)，严禁在线读取
    asset_source: str = 'builtin'           # 'builtin' | 'ycb:<id>'（仅离线审计标注）

    @property
    def resolved_semantic_class(self) -> str:
        if self.semantic_class:
            return self.semantic_class
        return 'barrier' if self.is_obstacle else self.name.split('_', 1)[0]


__all__ = ['SceneObjectSpec', 'ShelfObjectSpec']
