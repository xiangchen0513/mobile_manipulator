"""场景/任务显式世界坐标建图工作区描述（将建图区域与后端分辨率/截断参数解耦）。

约定：
- 所有建图工作区均显式声明坐标系（当前仅支持 `world`）、网格中心 `grid_center_w` (m) 与范围 `extent_meters_xyz` (m)；
- 旧 C06 历史基准固定使用 `C06_LEGACY_MAPPING_WORKSPACE`（center=(1.05, 0.0, 0.72), extent=(0.80, 0.80, 0.60)），
  仅用于 C06 历史复算对照，新场景与平移场景必须从场景几何显式推导，禁止静默沿用旧 C06 世界中心；
- 网格外部与未观测区始终由 `UniformESDFGrid` 保留未知语义，禁止将图外或未知区改为自由空间。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mobile_manipulator.scene.shared.workcell import validate_finite, validate_positive_finite


@dataclass(frozen=True)
class MappingWorkspaceSpec:
    """显式世界坐标系下的三维建图工作区（可直接传递给 B1 cuRobo V2 Mapper 与 B2 nvblox_torch）。"""

    grid_center_w: tuple[float, float, float]
    extent_meters_xyz: tuple[float, float, float]
    frame_id: str = 'world'
    source: str = 'explicit'
    scene_id: str | None = None
    notes_zh: str = ''

    def __post_init__(self) -> None:
        if self.frame_id != 'world':
            raise ValueError(f"MappingWorkspaceSpec currently supports only frame_id='world', got {self.frame_id!r}.")
        if not isinstance(self.grid_center_w, (tuple, list)) or len(self.grid_center_w) != 3:
            raise ValueError(f'grid_center_w must be a 3-tuple of finite floats, got {self.grid_center_w!r}.')
        if not isinstance(self.extent_meters_xyz, (tuple, list)) or len(self.extent_meters_xyz) != 3:
            raise ValueError(f'extent_meters_xyz must be a 3-tuple of positive floats, got {self.extent_meters_xyz!r}.')
        for idx, c in enumerate(self.grid_center_w):
            validate_finite(c, f'grid_center_w[{idx}]')
        for idx, e in enumerate(self.extent_meters_xyz):
            validate_positive_finite(e, f'extent_meters_xyz[{idx}]')

    @property
    def world_min_xyz(self) -> tuple[float, float, float]:
        return tuple(round(self.grid_center_w[i] - 0.5 * self.extent_meters_xyz[i], 6) for i in range(3))

    @property
    def world_max_xyz(self) -> tuple[float, float, float]:
        return tuple(round(self.grid_center_w[i] + 0.5 * self.extent_meters_xyz[i], 6) for i in range(3))

    def to_mapper_kwargs(self) -> dict[str, list[float]]:
        """返回可直接传入 nvblox_torch_mapper 与 curobo_v2_mapper 的精确工作区参数。"""
        return {
            'grid_center_w': [float(v) for v in self.grid_center_w],
            'extent_meters_xyz': [float(v) for v in self.extent_meters_xyz],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            'frame_id': self.frame_id,
            'grid_center_w': [float(v) for v in self.grid_center_w],
            'extent_meters_xyz': [float(v) for v in self.extent_meters_xyz],
            'world_min_xyz': list(self.world_min_xyz),
            'world_max_xyz': list(self.world_max_xyz),
            'source': self.source,
            'scene_id': self.scene_id,
            'notes_zh': self.notes_zh,
        }


# 历史 C06 固定世界坐标工作区（保留精确旧数字供历史复算对照；宽度 0.80 m 小于货架内宽 0.96 m）
C06_LEGACY_MAPPING_WORKSPACE = MappingWorkspaceSpec(
    grid_center_w=(1.05, 0.0, 0.72),
    extent_meters_xyz=(0.80, 0.80, 0.60),
    frame_id='world',
    source='legacy_c06_default',
    scene_id='constrained_shelf_35',
    notes_zh='历史 C06 固定世界框（x∈[0.65,1.45], y∈[-0.40,+0.40], z∈[0.42,1.02] m），未覆盖 0.96 m 全货架宽度。',
)


def _round_cm(v: float) -> float:
    return round(float(v), 4)


def derive_mapping_workspace_from_scene(
    scene_cfg: Any,
    *,
    scene_id: str | None = None,
    front_approach_margin_m: float = 0.25,
    rear_margin_m: float = 0.10,
    lateral_margin_each_side_m: float = 0.10,
) -> MappingWorkspaceSpec:
    """从正式场景配置（开放桌面 / 受限货架及其平移变体）显式推导世界坐标建图工作区。"""
    front_x = validate_finite(
        getattr(scene_cfg, 'front_edge_x_m', getattr(scene_cfg, 'table_front_edge_x', None)),
        'scene_cfg.front_edge_x_m',
    )
    depth = validate_positive_finite(
        getattr(scene_cfg, 'depth_m', getattr(scene_cfg, 'table_depth', None)),
        'scene_cfg.depth_m',
    )
    support_h = validate_positive_finite(
        getattr(scene_cfg, 'support_height_m', getattr(scene_cfg, 'table_height', None)),
        'scene_cfg.support_height_m',
    )
    center_y = validate_finite(
        getattr(scene_cfg, 'center_y_m', getattr(scene_cfg, 'table_center_y', 0.0)),
        'scene_cfg.center_y_m',
    )
    outer_w = validate_positive_finite(
        getattr(scene_cfg, 'table_width', getattr(scene_cfg, 'width_m', None)),
        'scene_cfg.table_width',
    )
    front_m = validate_nonneg_finite_local(front_approach_margin_m, 'front_approach_margin_m')
    rear_m = validate_nonneg_finite_local(rear_margin_m, 'rear_margin_m')
    lat_m = validate_nonneg_finite_local(lateral_margin_each_side_m, 'lateral_margin_each_side_m')

    # X 方向覆盖 [front_x - front_m, front_x + depth + rear_m]，随场景平移同步移动
    x_min = front_x - front_m
    x_max = front_x + depth + rear_m
    cx = _round_cm(0.5 * (x_min + x_max))
    ex = _round_cm(x_max - x_min)

    # Y 方向完整覆盖整个操作面外宽 + 两侧裕量
    cy = _round_cm(center_y)
    ey = _round_cm(outer_w + 2.0 * lat_m)

    # Z 方向按场景族显式区分受限货架腔体 vs 开放桌面操作空间
    is_shelf = getattr(scene_cfg, 'rack_style', '') != 'open_table' and getattr(scene_cfg, 'clearance_m', getattr(scene_cfg, 'shelf_clearance_m', None)) is not None
    if is_shelf:
        clr = validate_positive_finite(
            getattr(scene_cfg, 'clearance_m', getattr(scene_cfg, 'shelf_clearance_m', None)),
            'scene_cfg.clearance_m',
        )
        # 覆盖操作层底板下方 0.12 m 至顶板上方 0.13 m（默认 0.35 m 净空 -> extent_z = 0.60 m）
        z_min = support_h - 0.12
        z_max = support_h + clr + 0.13
        cz = _round_cm(0.5 * (z_min + z_max))
        ez = _round_cm(z_max - z_min)
        kind_note = f'受限货架工作区（含全宽 {outer_w:.2f} m + 净空 {clr:.2f} m + 前后安全裕量）'
    else:
        # 开放桌面无顶板：覆盖桌板下方 0.08 m 至桌面上方 0.58 m（默认 0.50 m 桌面 -> z∈[0.42, 1.08], extent_z=0.66 m）
        z_min = support_h - 0.08
        z_max = support_h + 0.58
        cz = _round_cm(0.5 * (z_min + z_max))
        ez = _round_cm(z_max - z_min)
        kind_note = f'开放桌面工作区（含全宽 {outer_w:.2f} m + 支撑面 {support_h:.2f} m 及上方抓取净空）'

    sid = scene_id or getattr(scene_cfg, 'scene_id', None) or getattr(scene_cfg, 'rack_style', 'workcell')
    return MappingWorkspaceSpec(
        grid_center_w=(cx, cy, cz),
        extent_meters_xyz=(ex, ey, ez),
        frame_id='world',
        source=f'derived_from_scene:{sid}',
        scene_id=str(sid),
        notes_zh=kind_note,
    )


def validate_nonneg_finite_local(val: Any, name: str) -> float:
    fval = validate_finite(val, name)
    if fval < 0.0:
        raise ValueError(f'{name} must be >= 0, got {fval}.')
    return fval


__all__ = [
    'C06_LEGACY_MAPPING_WORKSPACE',
    'MappingWorkspaceSpec',
    'derive_mapping_workspace_from_scene',
]
