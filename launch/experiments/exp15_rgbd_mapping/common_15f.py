"""15F 共享固定相机与固定网格动态障碍更新序列构造器（轻量，零 GPU 依赖）。

场景构造（固定相机、固定网格中心、固定场景名，禁止靠移动网格替代深度变化）：
- 网格中心 `(1.05, 0.0, 0.65)`，范围 `(0.80, 0.80, 0.60)`，体素 10 mm，截断带 30 mm，量程 `[0.05, 2.50]` m；
- 固定相机位于 `(0.45, 0.0, 0.65)` 朝向 `(1.05, 0.0, 0.65)`，`image_hw = (480, 640)`；
- 背景墙：`center=(1.32, 0.0, 0.65), size=(0.04, 0.70, 0.50)`（前表面 `x = 1.30 m`）；
- 前方盒体：`center=(0.95, 0.0, 0.65), size=(0.12, 0.14, 0.14)`（前表面 `x = 0.89 m`，后表面 `x = 1.01 m`）；
- 序列 A（主连续序列，每阶段固定 2 帧）：`S1_bg_only -> S2_box_appears -> S3_box_removed_bg_visible -> S4_no_valid_depth_after_S3`；
- 序列 B（无有效深度对照，每阶段固定 2 帧）：`S1_bg_only -> S2_box_appears -> S4_no_valid_depth_after_S2`（直接区分缺少观测证据 vs 移走后残留）；
- 末帧独立重建对照：每阶段用干净的新 Mapper 仅积分该阶段末帧（1 帧）作为无历史残留的参照。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from common_15b import make_lookat_T_world_optical
from mobile_manipulator.perception.mappers.esdf_grid import render_analytical_boxes_depth

FIXED_GRID_NAME = 'exp15f_fixed_scene'
FIXED_GRID_CENTER_W = (1.05, 0.0, 0.65)
FIXED_EXTENT_XYZ_M = (0.80, 0.80, 0.60)
FIXED_VOXEL_SIZE_M = 0.010
FIXED_TRUNCATION_M = 0.030
FIXED_IMAGE_HW = (480, 640)
FIXED_DEPTH_RANGE_M = (0.05, 2.50)
FIXED_BASE_POSE_W = (0.28, 0.0, 0.0)

BG_WALL = ((1.32, 0.0, 0.65), (0.04, 0.70, 0.50))
FG_BOX = ((0.95, 0.0, 0.65), (0.12, 0.14, 0.14))

FIXED_PROBES_WORLD: tuple[tuple[str, tuple[float, float, float], float], ...] = (
    ('P_in_front_of_box', (0.780, 0.0, 0.650), 0.020),
    ('P_box_front_surface', (0.895, 0.0, 0.650), 0.020),
    ('P_box_center', (0.950, 0.0, 0.650), 0.020),
    ('P_behind_box_before_wall', (1.150, 0.0, 0.650), 0.020),
    ('P_bg_wall_front_surface', (1.300, 0.0, 0.650), 0.020),
)


def build_15f_stage_frames() -> dict[str, Any]:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wo = make_lookat_T_world_optical((0.45, 0.0, 0.65), (1.05, 0.0, 0.65))

    d_bg, v_bg = render_analytical_boxes_depth(
        boxes=[BG_WALL], K=K, T_world_optical=T_wo, image_hw=FIXED_IMAGE_HW,
        z_min_m=FIXED_DEPTH_RANGE_M[0], z_max_m=FIXED_DEPTH_RANGE_M[1],
    )
    d_box, v_box = render_analytical_boxes_depth(
        boxes=[BG_WALL, FG_BOX], K=K, T_world_optical=T_wo, image_hw=FIXED_IMAGE_HW,
        z_min_m=FIXED_DEPTH_RANGE_M[0], z_max_m=FIXED_DEPTH_RANGE_M[1],
    )
    d_nodata = np.zeros(FIXED_IMAGE_HW, dtype=np.float32)
    v_nodata = np.zeros(FIXED_IMAGE_HW, dtype=bool)

    return {
        'K': K,
        'T_world_optical': T_wo,
        'stage_templates': {
            'bg_only': {'depth_m': d_bg, 'valid_depth': v_bg, 'valid_pixels': int(v_bg.sum())},
            'bg_plus_box': {'depth_m': d_box, 'valid_depth': v_box, 'valid_pixels': int(v_box.sum())},
            'no_valid_depth': {'depth_m': d_nodata, 'valid_depth': v_nodata, 'valid_pixels': 0},
        },
        'main_continuous_stages': [
            ('S1_bg_only', 'bg_only', 2),
            ('S2_box_appears', 'bg_plus_box', 2),
            ('S3_box_removed_bg_visible', 'bg_only', 2),
            ('S4_no_valid_depth_after_S3', 'no_valid_depth', 2),
        ],
        'nodata_after_box_stages': [
            ('C1_bg_only', 'bg_only', 2),
            ('C2_box_appears', 'bg_plus_box', 2),
            ('C3_no_valid_depth_after_box', 'no_valid_depth', 2),
        ],
        'fresh_last_frame_refs': [
            ('ref_S1_bg_only', 'bg_only'),
            ('ref_S2_box_appears', 'bg_plus_box'),
            ('ref_S3_box_removed_bg_visible', 'bg_only'),
            ('ref_S4_no_valid_depth', 'no_valid_depth'),
        ],
    }
