"""正式研究环境 2：50 cm 操作层三层受限货架静态结构几何生成器（单一几何源）。

结构约束：
- 三层货架的第二层顶板（Ceiling）同时承担第三层底板支撑职责，严禁 `include_ceiling=False`；
  如需无顶板开放环境，必须显式使用 `open_table_50` 场景族；
- `include_side_walls` 与 `include_back_wall` 为受支持的可选结构开关，直接增减对应侧板（6 块）/ 背板（1 块）。
"""
from __future__ import annotations

from mobile_manipulator.scene.shared.workcell import (
    StaticPartSpec,
    WorkcellGeometry,
    validate_nonneg_finite,
    validate_positive_finite,
    validate_prim_path,
    validate_strict_bool,
)


def build_constrained_shelf_static_parts(
    geom: WorkcellGeometry,
    *,
    clearance_m: float = 0.35,
    include_side_walls: bool = True,
    include_back_wall: bool = True,
    include_ceiling: bool = True,
    tier1_floor_height_m: float = 0.10,
    tier1_front_recess_m: float = 0.012,
    tier3_clearance_m: float = 0.38,
    root_path: str = '/World/Scene/Shelf',
) -> tuple[StaticPartSpec, ...]:
    """返回三层受限货架全部静态碰撞部件（默认全围合 37 盒；无侧壁 31 盒；无背板 36 盒；均无 30 盒）。"""
    rp = validate_prim_path(root_path, 'root_path')
    clr = validate_positive_finite(clearance_m, 'clearance_m')
    side_walls = validate_strict_bool(include_side_walls, 'include_side_walls')
    back_wall = validate_strict_bool(include_back_wall, 'include_back_wall')
    ceiling = validate_strict_bool(include_ceiling, 'include_ceiling')
    if not ceiling:
        raise ValueError(
            "Three-tier constrained shelf cannot set include_ceiling=False because the Tier-2 Ceiling "
            "structurally supports Tier 3. Use the 'open_table_50' scene family when no ceiling is desired."
        )
    t1_top = validate_positive_finite(tier1_floor_height_m, 'tier1_floor_height_m')
    t1_recess = validate_nonneg_finite(tier1_front_recess_m, 'tier1_front_recess_m')
    t3_clr = validate_positive_finite(tier3_clearance_m, 'tier3_clearance_m')

    pt = geom.panel_thickness_m
    if t1_top >= geom.support_height_m - pt:
        raise ValueError(
            f'tier1_floor_height_m ({t1_top}) must be < support_height_m - panel_thickness_m ({geom.support_height_m - pt}).'
        )
    if t1_recess >= geom.depth_m:
        raise ValueError(f'tier1_front_recess_m ({t1_recess}) must be < depth_m ({geom.depth_m}).')

    cx = geom.center_x_m
    cy = geom.center_y_m
    outer_w = geom.outer_width_m
    floor_cz = geom.support_height_m - 0.5 * pt
    ceiling_bottom_z = geom.support_height_m + clr
    ceiling_top_z = ceiling_bottom_z + pt
    ceil_cz = ceiling_bottom_z + 0.5 * pt

    pw = max(geom.post_width_m, 0.036)
    if 2.0 * pw >= geom.depth_m:
        raise ValueError(f'2 * effective post width ({2.0 * pw}) must be < depth_m ({geom.depth_m}).')

    t1_depth = geom.depth_m - t1_recess
    t1_cx = geom.front_edge_x_m + t1_recess + 0.5 * t1_depth
    t3_floor_top = ceiling_top_z
    top_cap_bot = t3_floor_top + t3_clr
    top_cap_top = top_cap_bot + pt
    foot_h = 0.010
    post_h = top_cap_top + 0.025 - foot_h
    post_cz = foot_h + 0.5 * post_h
    post_x_front = geom.front_edge_x_m + 0.5 * pw
    post_x_back = geom.back_x_m - 0.5 * pw
    post_y_half = 0.5 * outer_w + 0.5 * pw
    side_beam_len = geom.depth_m - 2.0 * pw
    beam_h = 0.026
    beam_t = 0.022

    parts: list[StaticPartSpec] = []

    # 1) 四根贯通式深炭灰立柱 + 底部承重脚板 + 顶部柱帽（12 盒）
    for tag, px, py in (
        ('Post_FL', post_x_front, cy + post_y_half),
        ('Post_FR', post_x_front, cy - post_y_half),
        ('Post_BL', post_x_back, cy + post_y_half),
        ('Post_BR', post_x_back, cy - post_y_half),
    ):
        parts.append(StaticPartSpec(f'{rp}/{tag}', (pw, pw, post_h), (px, py, post_cz), 'frame'))
        parts.append(StaticPartSpec(f'{rp}/Foot_{tag[-2:]}', (0.064, 0.064, foot_h), (px, py, 0.5 * foot_h), 'frame'))
        parts.append(StaticPartSpec(
            f'{rp}/Cap_{tag[-2:]}',
            (pw + 0.006, pw + 0.006, 0.010),
            (px, py, foot_h + post_h + 0.005),
            'frame',
        ))

    # 2) 第一层（底层储物层，5 盒）
    t1_cz = t1_top - 0.5 * pt
    t1_beam_cz = t1_top - pt - 0.5 * beam_h
    parts.append(StaticPartSpec(f'{rp}/Tier1_Deck', (t1_depth, outer_w, pt), (t1_cx, cy, t1_cz), 'panel'))
    parts.append(StaticPartSpec(
        f'{rp}/Tier1_FrontBeam',
        (beam_t, outer_w, beam_h),
        (geom.front_edge_x_m + t1_recess + 0.5 * beam_t, cy, t1_beam_cz),
        'frame',
    ))
    parts.append(StaticPartSpec(
        f'{rp}/Tier1_RearBeam',
        (beam_t, outer_w, beam_h),
        (geom.back_x_m - 0.5 * beam_t, cy, t1_beam_cz),
        'frame',
    ))
    for tag, sign in (('Tier1_LeftBeam', +1.0), ('Tier1_RightBeam', -1.0)):
        parts.append(StaticPartSpec(
            f'{rp}/{tag}',
            (side_beam_len, beam_t, beam_h),
            (cx, cy + sign * post_y_half, t1_beam_cz),
            'frame',
        ))

    # 3) 第二层（核心抓取操作层，5 盒）
    t2_beam_cz = geom.support_height_m - pt - 0.5 * beam_h
    parts.append(StaticPartSpec(f'{rp}/Floor', (geom.depth_m, outer_w, pt), (cx, cy, floor_cz), 'panel'))
    parts.append(StaticPartSpec(
        f'{rp}/Tier2_FrontBeam',
        (beam_t, outer_w, beam_h),
        (geom.front_edge_x_m + 0.5 * beam_t, cy, t2_beam_cz),
        'frame',
    ))
    parts.append(StaticPartSpec(
        f'{rp}/Tier2_RearBeam',
        (beam_t, outer_w, beam_h),
        (geom.back_x_m - 0.5 * beam_t, cy, t2_beam_cz),
        'frame',
    ))
    for tag, sign in (('Tier2_LeftBeam', +1.0), ('Tier2_RightBeam', -1.0)):
        parts.append(StaticPartSpec(
            f'{rp}/{tag}',
            (side_beam_len, beam_t, beam_h),
            (cx, cy + sign * post_y_half, t2_beam_cz),
            'frame',
        ))

    # 4) 第三层底板（同时作为第二层顶板 Ceiling）+ 顶盖 + 侧向/顶部深灰钢梁（8 盒）
    parts.append(StaticPartSpec(f'{rp}/Ceiling', (geom.depth_m, outer_w, pt), (cx, cy, ceil_cz), 'panel'))
    for tag, sign in (('Tier3_LeftBeam', +1.0), ('Tier3_RightBeam', -1.0)):
        parts.append(StaticPartSpec(
            f'{rp}/{tag}',
            (side_beam_len, beam_t, beam_h),
            (cx, cy + sign * post_y_half, ceil_cz),
            'frame',
        ))
    top_cz = top_cap_bot + 0.5 * pt
    parts.append(StaticPartSpec(f'{rp}/TopCover', (geom.depth_m, outer_w, pt), (cx, cy, top_cz), 'panel'))
    top_beam_cz = top_cap_top + 0.5 * 0.022
    parts.append(StaticPartSpec(
        f'{rp}/Top_FrontBeam',
        (beam_t, outer_w, 0.022),
        (geom.front_edge_x_m + 0.5 * beam_t, cy, top_beam_cz),
        'frame',
    ))
    parts.append(StaticPartSpec(
        f'{rp}/Top_RearBeam',
        (beam_t, outer_w, 0.022),
        (geom.back_x_m - 0.5 * beam_t, cy, top_beam_cz),
        'frame',
    ))
    for tag, sign in (('Top_LeftBeam', +1.0), ('Top_RightBeam', -1.0)):
        parts.append(StaticPartSpec(
            f'{rp}/{tag}',
            (side_beam_len, beam_t, 0.022),
            (cx, cy + sign * post_y_half, top_beam_cz),
            'frame',
        ))

    # 5) 三层贯通式浅灰侧板（6 盒）与背板（1 盒）
    if side_walls:
        wy_half = 0.5 * geom.width_m + 0.5 * pt
        t1_wall_h = (geom.support_height_m - pt) - t1_top
        t1_wall_cz = t1_top + 0.5 * t1_wall_h
        for side_name, sign in (('Tier1_LeftWall', +1.0), ('Tier1_RightWall', -1.0)):
            parts.append(StaticPartSpec(
                f'{rp}/{side_name}',
                (t1_depth, pt, t1_wall_h),
                (t1_cx, cy + sign * wy_half, t1_wall_cz),
                'panel',
            ))
        wall_h = clr
        wall_cz = geom.support_height_m + 0.5 * wall_h
        for side_name, sign in (('LeftWall', +1.0), ('RightWall', -1.0)):
            parts.append(StaticPartSpec(
                f'{rp}/{side_name}',
                (geom.depth_m, pt, wall_h),
                (cx, cy + sign * wy_half, wall_cz),
                'panel',
            ))
        t3_wall_h = t3_clr
        t3_wall_cz = t3_floor_top + 0.5 * t3_wall_h
        for side_name, sign in (('Tier3_LeftWall', +1.0), ('Tier3_RightWall', -1.0)):
            parts.append(StaticPartSpec(
                f'{rp}/{side_name}',
                (geom.depth_m, pt, t3_wall_h),
                (cx, cy + sign * wy_half, t3_wall_cz),
                'panel',
            ))

    if back_wall:
        back_bot = t1_top - pt
        back_h = top_cap_top - back_bot
        back_cz = back_bot + 0.5 * back_h
        back_x = geom.back_x_m + 0.5 * pt
        parts.append(StaticPartSpec(
            f'{rp}/BackWall',
            (pt, outer_w, back_h),
            (back_x, cy, back_cz),
            'panel',
        ))

    return tuple(parts)


__all__ = ['build_constrained_shelf_static_parts']
