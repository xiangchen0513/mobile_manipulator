"""正式研究环境 1：50 cm 开放桌面静态结构几何生成器（单一几何源）。"""
from __future__ import annotations

from mobile_manipulator.scene.shared.workcell import StaticPartSpec, WorkcellGeometry, validate_prim_path


def build_open_table_static_parts(
    geom: WorkcellGeometry,
    *,
    root_path: str = '/World/Scene/Shelf',
) -> tuple[StaticPartSpec, ...]:
    """返回开放桌面全部 5 个静态碰撞部件（桌面面板 FloorPanel + 四条桌腿 Leg_FL/FR/BL/BR）。"""
    rp = validate_prim_path(root_path, 'root_path')
    cx = geom.center_x_m
    cy = geom.center_y_m
    pt = geom.panel_thickness_m
    outer_w = geom.outer_width_m
    floor_cz = geom.support_height_m - 0.5 * pt

    parts: list[StaticPartSpec] = [
        StaticPartSpec(
            prim_path=f'{rp}/FloorPanel',
            size_xyz=(geom.depth_m, outer_w, pt),
            center_xyz=(cx, cy, floor_cz),
            mat_role='panel',
        ),
    ]
    pw = geom.post_width_m
    leg_h = geom.support_height_m - pt
    post_x_front = geom.front_edge_x_m + 0.5 * pw
    post_x_back = geom.back_x_m - 0.5 * pw
    post_y_half = 0.5 * outer_w - 0.5 * pw
    for tag, px, py in (
        ('Leg_FL', post_x_front, cy + post_y_half),
        ('Leg_FR', post_x_front, cy - post_y_half),
        ('Leg_BL', post_x_back, cy + post_y_half),
        ('Leg_BR', post_x_back, cy - post_y_half),
    ):
        parts.append(
            StaticPartSpec(
                prim_path=f'{rp}/{tag}',
                size_xyz=(pw, pw, leg_h),
                center_xyz=(px, py, 0.5 * leg_h),
                mat_role='frame',
            )
        )
    return tuple(parts)


__all__ = ['build_open_table_static_parts']
