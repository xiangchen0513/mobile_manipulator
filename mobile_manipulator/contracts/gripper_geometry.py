"""冻结平行夹爪几何常数、开合换算与基础 OBB 工具（单一物理真源，保留各自标定精度）。

注意区分不同物理标定值：
- `DEFAULT_TCP_OFFSET_Z_M = 0.142`：M2A+ 通用 6-DoF 抓取默认 TCP 偏置（指尖 0.162m 探过抓取中心 20 mm）；
- `FINGER_TARGET_CENTER_OFFSET_M = 0.155`：Stage-1 桌面顶抓与 RM4D 地图标定偏置（不可混淆或强行合并）；
- `FINGERTIP_Z_FROM_EEF_M = 0.162`：标称指尖 Z（用于规划/L1 标称检查）；
- `FINGER_TIP_Z_M = PARALLEL_FINGER_CENTER_Z_M + FINGER_HALF_Z_M = 0.16196467`：来自 USD collider 实测精确指尖 Z。
"""
from __future__ import annotations

import numpy as np

from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

# 1) 冻结平行夹爪标称与开合常数（来自 gripper.yaml & parallel_gripper.usda）
DEFAULT_TCP_OFFSET_Z_M = 0.142
FINGERTIP_Z_FROM_EEF_M = 0.162
FINGER_TARGET_CENTER_OFFSET_M = 0.155  # Stage-1 顶抓 & RM4D 4D 地图标定偏置
PARALLEL_FINGER_CENTER_Z_M = 0.1285
PARALLEL_FINGER_CLOSED_OFFSET_Y_M = 0.01696467  # q=0 时指中心距 (1mm 半缝 + 15.965mm 半指宽)
PARALLEL_FINGER_MIN_GAP_M = 0.002
PARALLEL_FINGER_Q_MAX_M = 0.043
PARALLEL_FINGER_MAX_GAP_M = PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M  # 0.088 m
MIN_PREGRASP_OPENING_CLEARANCE_M = 0.008  # 预开口至少比被抓宽度宽 8 mm（单侧 4 mm 余量）
MAX_SAFE_GRASP_WIDTH_M = 0.080            # 夹爪最大开口 88 mm，留出双侧各 4 mm 物理安全余量
LIFT_SUCCESS_MIN_DZ_M = 0.10              # 统一物理成功判据：抬离支撑面至少 10 cm
HOLD_SUCCESS_DURATION_S = 2.0             # 统一物理成功判据：稳定维持 2.0 s
OFFLINE_USD_COLLIDERS_PATH = MOBILE_MANIPULATOR_ROOT / 'mobile_manipulator/assets/parallel_gripper_usd_colliders.json'

# 2) 冻结 USD 精确碰撞体尺寸（来自 mobile_manipulator/assets/parallel_gripper_usd_colliders.json）
LINK6_COLLIDER_LOCAL_MIN = np.array([-0.03773577, -0.05200000, -0.02700000], dtype=np.float64)
LINK6_COLLIDER_LOCAL_MAX = np.array([ 0.08044605,  0.05106933,  0.10314745], dtype=np.float64)
LINK6_COLLIDER_CENTER = 0.5 * (LINK6_COLLIDER_LOCAL_MIN + LINK6_COLLIDER_LOCAL_MAX)
LINK6_COLLIDER_HALF = 0.5 * (LINK6_COLLIDER_LOCAL_MAX - LINK6_COLLIDER_LOCAL_MIN)

FINGER_BOX_HALF_XYZ_M = np.array([0.01600000, 0.01596467, 0.03346467], dtype=np.float64)
FINGER_HALF_X_M = float(FINGER_BOX_HALF_XYZ_M[0])          # 0.01600000 m (pad width = 32.00 mm)
FINGER_HALF_Y_M = float(FINGER_BOX_HALF_XYZ_M[1])          # 0.01596467 m (thickness = 31.93 mm)
FINGER_HALF_Z_M = float(FINGER_BOX_HALF_XYZ_M[2])          # 0.03346467 m (length = 66.93 mm)
FINGER_THICKNESS_Y_M = 2.0 * FINGER_HALF_Y_M               # 0.03192934 m
FINGER_PAD_HALF_WIDTH_X_M = 0.016
FINGER_PAD_BACK_Z_M = 0.095035                             # 标称指垫后缘 0.1285 - 0.033465
PALM_FRONT_Z_M = float(LINK6_COLLIDER_LOCAL_MAX[2])        # 0.10314745 m
FINGER_BACK_Z_M = float(PARALLEL_FINGER_CENTER_Z_M - FINGER_HALF_Z_M)  # 0.09503533 m
FINGER_TIP_Z_M = float(PARALLEL_FINGER_CENTER_Z_M + FINGER_HALF_Z_M)   # 0.16196467 m
USABLE_FINGER_DEPTH_M = float(FINGER_TIP_Z_M - PALM_FRONT_Z_M)         # 0.05881722 m


def gripper_gap_to_command(gap_m: float) -> float:
    """将期望平行夹爪两指内净空 (m) 映射为 Common Action 归一化指令 g ∈ [0, 1]（与 gripper.yaml 严格一致）。"""
    span = 2.0 * PARALLEL_FINGER_Q_MAX_M
    return float(np.clip((float(gap_m) - PARALLEL_FINGER_MIN_GAP_M) / span, 0.0, 1.0))


def gripper_command_to_gap(g_cmd: float) -> float:
    """将归一化夹爪指令 g ∈ [0, 1] 还原为实际平行夹爪两指内净空 (m)。"""
    g = float(np.clip(float(g_cmd), 0.0, 1.0))
    return float(PARALLEL_FINGER_MIN_GAP_M + 2.0 * PARALLEL_FINGER_Q_MAX_M * g)


def compute_adaptive_pregrasp_opening(
    grasp_width_m: float,
    *,
    margin_m: float = 0.024,
    min_margin_m: float = MIN_PREGRASP_OPENING_CLEARANCE_M,
    max_opening_m: float = PARALLEL_FINGER_MAX_GAP_M,
) -> float:
    """为窄通道抓取计算自适应预开口宽度 (m)：在满足单侧安全余量前提下收缩外包络。"""
    target = float(grasp_width_m) + max(float(margin_m), float(min_margin_m))
    clamped = float(np.clip(target, PARALLEL_FINGER_MIN_GAP_M, min(float(max_opening_m), PARALLEL_FINGER_MAX_GAP_M)))
    return gripper_command_to_gap(gripper_gap_to_command(clamped))


def open_finger_boxes(eef_w: np.ndarray, R_w: np.ndarray, opening_m: float) -> tuple[tuple, tuple]:
    """返回平行夹爪在给定净开口 opening_m 下的左/右夹指精确世界 OBB。"""
    half_y = float(FINGER_BOX_HALF_XYZ_M[1])
    y_off = 0.5 * float(opening_m) + half_y
    z_c = float(PARALLEL_FINGER_CENTER_Z_M)
    c_l = eef_w + R_w @ np.array([0.0, +y_off, z_c], dtype=np.float64)
    c_r = eef_w + R_w @ np.array([0.0, -y_off, z_c], dtype=np.float64)
    return (c_l, R_w, FINGER_BOX_HALF_XYZ_M), (c_r, R_w, FINGER_BOX_HALF_XYZ_M)


_open_finger_boxes = open_finger_boxes
