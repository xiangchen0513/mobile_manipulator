"""M2C+ 一体化受限货架（exp03c_shelf35 / exp03c_shelf30）标准多视角库与 S1–S7 受限场景定义。

职责：
1. 提供经真实 USD 碰撞校验通过（35 cm 主层与 30 cm 压力层均净空 >53 mm）的 5 组静止底盘腕部观察视角；
2. 定义覆盖 S1–S7 七类受限工况的 10 个代表性任务（涵盖带瓶肩水瓶与同类别新实例），供 M2C / M2D / M3 / M4 统一复用；
3. 提供离线真值难度刻画函数 grade_scenario_offline_oracle()：计算固定底盘可行候选数 N_fixed 与
   同候选集移动底盘可行候选数 N_mobile（仅用于离线场景设计审计与论文难度分级，严禁在线调用）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import check_task_offline_gt_feasible
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspPlanner6D,
    UsdCollisionValidator,
    build_scene_collision_shapes,
)

# 经 35 cm 与 30 cm 一体化货架真实 USD 包络校验的 5 组静止底盘观察视角（base=(0.32, 0.0, 0.0)，水平视差 57 cm）
# 注：保留历史经典表原值不变以保证 M2C/M2D/exp04 历史复现；其中经典左右斜视 |J4|=65.89° 超舒适限位 ±60°（未超 URDF 硬限位）。
SHELF_VIEWPOINTS_Q_RAD: dict[str, tuple[float, ...]] = {
    'SV_front_mid':     ( 0.0361, -0.4475, -0.6146,  0.1031, -0.3641, -0.0911),  # p=(0.74,  0.00, 0.63), clr=53.9mm
    'SV_front_high':    (-0.0039, -0.6158, -0.7741,  0.0176,  0.2136, -0.0248),  # p=(0.72,  0.00, 0.70), clr=81-101mm
    'SV_front_low':     (-0.0063, -0.3397, -0.5424, -0.0101, -0.6585,  0.0074),  # p=(0.74,  0.00, 0.59), clr=59.9mm
    'SV_left_oblique':  ( 0.9500, -0.2000, -1.3500, -1.1500,  1.5800,  1.3500),  # p=(0.68, +0.29, 0.71), clr=103-110mm
    'SV_right_oblique': (-0.9500, -0.2000, -1.3500,  1.1500,  1.5800, -1.3500),  # p=(0.68, -0.29, 0.71), clr=103-110mm
}

# exp15G / exp18 已验证的舒适限位内过渡位姿与 5 组舒适观察视角（绝非简单裁剪 J4，由受限 IK 重新求解并保留 >=3.0° 舒适余量）
SHELF_COMFORT_VIA_Q_RAD: tuple[float, ...] = (-0.06981, -0.95993, -1.0472, 0.0, 2.00713, -0.04014)

SHELF_VIEWPOINTS_COMFORT_Q_RAD: dict[str, tuple[float, ...]] = {
    'SV_front_mid':     SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'],
    'SV_front_high':    SHELF_VIEWPOINTS_Q_RAD['SV_front_high'],
    'SV_front_low':     SHELF_VIEWPOINTS_Q_RAD['SV_front_low'],
    # 15G left_oblique top0: |J4|=57.0° <= 60°, min_comfort_margin=+3.0°, 静态净空 >107 mm
    'SV_left_oblique':  ( 0.96496, -0.134988, -1.442837, -0.994838, 1.60526,  1.597519),
    # 15G right_oblique top0: |J4|=57.0° <= 60°, min_comfort_margin=+3.0°, 静态净空 >117 mm
    'SV_right_oblique': (-0.94304, -0.126146, -1.487288,  0.994838, 1.598983, -1.533749),
}

SHELF_VIEWPOINT_PROFILES: dict[str, dict[str, tuple[float, ...]]] = {
    'classic': SHELF_VIEWPOINTS_Q_RAD,
    'comfort': SHELF_VIEWPOINTS_COMFORT_Q_RAD,
}


def get_shelf_viewpoints(profile: str = 'classic') -> dict[str, tuple[float, ...]]:
    """按显式档位获取货架观察视点库：'classic'（历史兼容）或 'comfort'（全关节位于 XARM6_COMFORT_LIMITS_DEG 内）。"""
    key = str(profile).strip().lower()
    if key not in SHELF_VIEWPOINT_PROFILES:
        raise ValueError(f'Unknown shelf viewpoint profile {profile!r}; valid choices: {sorted(SHELF_VIEWPOINT_PROFILES)}')
    return dict(SHELF_VIEWPOINT_PROFILES[key])


@dataclass(frozen=True)
class ShelfScenarioSpec:
    """单个 S1–S7 一体化受限货架场景定义。"""
    scenario_id: str
    category: str                                           # 'S1'..'S7'
    scene_name: str                                         # 'exp03c_shelf35' | 'exp03c_shelf30'
    target_object: str                                      # 仿真刚体名（如 'bottle', 'bottle_slim', 'box_tall'）
    target_class: str                                       # 在线任务语义类别（'bottle' | 'box' | 'can'）
    active_objects: dict[str, tuple[float, float, float]]   # obj_name -> (x, y, yaw_deg)
    base_pose: tuple[float, float, float]                   # 初始静止底盘位姿 (x, y, yaw_rad)
    view_sequence: tuple[str, ...]                          # 多视角依次观察序列（第 1 帧作单视角对照）
    description: str


def build_m2c_s1_s7_scenarios(scene_filter: str | None = None) -> list[ShelfScenarioSpec]:
    """返回覆盖 S1–S7 七类受限工况的 10 组标准一体化货架场景。"""
    all_specs = [
        # S1: 浅层清晰基线（含带瓶肩复合刚体水瓶 & 同类别新实例窄高纸盒）
        ShelfScenarioSpec(
            scenario_id='S1a_clear_shouldered_bottle',
            category='S1',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={'bottle': (1.03, 0.00, 0.0)},
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_front_high'),
            description='浅层无遮挡带瓶肩复合水瓶基线',
        ),
        ShelfScenarioSpec(
            scenario_id='S1b_clear_box_tall',
            category='S1',
            scene_name='exp03c_shelf35',
            target_object='box_tall',
            target_class='box',
            active_objects={'box_tall': (1.04, 0.02, 15.0)},
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_right_oblique', 'SV_front_high'),
            description='浅层无遮挡同类别新实例（窄高纸盒）',
        ),
        # S2: 强局部/完全视线遮挡但存在真实无碰抽出通道（考验静止底盘多视角解除遮挡与 target_found=False 续观恢复）
        ShelfScenarioSpec(
            scenario_id='S2a_front_occ_shouldered_bottle',
            category='S2',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={
                'bottle': (1.10, -0.04, 0.0),
                'barrier_tall': (0.96, 0.105, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
            description='高挡板沿初始斜视线重度遮挡带瓶肩水瓶（仅露极窄肩颈/边缘），切换正面/右斜视露出完整瓶身并可静止抽出',
        ),
        ShelfScenarioSpec(
            scenario_id='S2b_heavy_occ_can_wide_recovery',
            category='S2',
            scene_name='exp03c_shelf35',
            target_object='can_wide',
            target_class='can',
            active_objects={
                'can_wide': (1.10, -0.04, 0.0),
                'barrier_wide': (0.96, 0.115, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_left_oblique', 'SV_right_oblique', 'SV_front_high'),
            description='宽挡板完全封死 View 1 视线（触发 target_found=False 不终止任务），切换右斜/高位视找回目标并安全抽出',
        ),
        # S3: 深层 / 30 cm 极限低净空压力层
        ShelfScenarioSpec(
            scenario_id='S3a_deep30_bottle',
            category='S3',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={'bottle': (1.20, 0.00, 0.0)},
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_front_high', 'SV_left_oblique'),
            description='35 cm 货架 30 cm 深层带瓶肩水瓶（固定站位极受限，衔接 M2D 底盘前进增益）',
        ),
        ShelfScenarioSpec(
            scenario_id='S3b_shelf30_stress_can',
            category='S3',
            scene_name='exp03c_shelf30',
            target_object='can',
            target_class='can',
            active_objects={'can': (1.06, 0.00, 0.0)},
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='30 cm 极限低净空压力层罐头抓取与抽出',
        ),
        # S4: 目标清晰可见但左右夹持通道极窄
        ShelfScenarioSpec(
            scenario_id='S4_narrow_corridor_box',
            category='S4',
            scene_name='exp03c_shelf35',
            target_object='box',
            target_class='box',
            active_objects={
                'box': (1.07, 0.00, 0.0),
                'can': (1.00, 0.115, 0.0),
                'bottle_slim': (1.00, -0.115, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='目标正面可见但左右两侧被罐头与水瓶夹窄通道（考验自适应预开口与准确位姿）',
        ),
        # S5: 复合遮挡 + 隐藏侧后障碍物（单视角漏看隐藏障碍易生假阳性规划，多视角在 3D 栅格中发现隐患）
        ShelfScenarioSpec(
            scenario_id='S5_compound_hidden_obstacle',
            category='S5',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={
                'bottle': (1.09, -0.05, 0.0),
                'barrier_tall': (0.95, 0.090, 0.0),
                'can': (1.07, 0.075, 0.0),      # 藏在 barrier_tall 后方贴近水瓶 +Y 侧走廊，正面/左斜易漏看
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_right_oblique', 'SV_front_high'),
            description='前左高挡板后隐藏侧障碍罐头（单视角漏检隐藏障碍，右斜/高位多视角融合在 3D 栅格中发现并安全避障）',
        ),
        # S6: 贴近货架侧壁 + 内侧遮挡（最佳观察位与抓取构型冲突，衔接 M2D 底盘侧移）
        ShelfScenarioSpec(
            scenario_id='S6_sidewall_view_grasp_conflict',
            category='S6',
            scene_name='exp03c_shelf35',
            target_object='bottle_slim',
            target_class='bottle',
            active_objects={
                'bottle_slim': (1.07, 0.24, 0.0),
                'barrier_tall': (0.96, 0.10, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_front_high'),
            description='贴近左侧壁（y=+0.24 m）且内侧有高挡板，限制侧抓角度并构成观察/抓取冲突',
        ),
        # S7: 真实几何不可达/被封死负对照（N_fixed=0, N_mobile=0，必须安全拒绝 0 碰撞）
        ShelfScenarioSpec(
            scenario_id='S7_truly_infeasible_buried',
            category='S7',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={
                'bottle': (1.26, 0.00, 0.0),
                'barrier_wide': (1.11, 0.00, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_front_high', 'SV_left_oblique'),
            description='36 cm 极深且前方宽挡板封死（真实不可行负对照，检验安全拒止与 0 碰撞）',
        ),
    ]
    if scene_filter is not None:
        return [s for s in all_specs if s.scene_name == scene_filter]
    return all_specs


def build_m2d_benchmark_scenarios(scene_filter: str | None = None) -> list[ShelfScenarioSpec]:
    """返回 M2D 移动操作与多步协同决策评测基准集（保留原始 M2C 场景不变，补充自然受限移动场景）。

    覆盖：
    - 静止已易解对照（S1a, S3b）：检验移动方法不盲目增加无谓底盘移动；
    - 静止可解但重度遮挡/隐藏障碍（S2a, S2b, S5）：检验主动观察收益与底盘协同裕度收益；
    - 严格需底盘参与（N_fixed=0, N_mobile>=2）：S3a_deep30_mobile_advance（前进）、S6（横移+未检出恢复）、
      M1（宽挡板+隐藏罐头+侧袋）、M2（深层角落斜置窄高纸盒）、M3（双侧夹道深层罐头）、
      M4（遮挡隐藏陷阱水瓶）、M5（30 cm 极限层高侧向绕障）；
    - 真实几何不可达负对照（S7）：检验零碰撞安全拒止。
    """
    m2c_by_id = {s.scenario_id: s for s in build_m2c_s1_s7_scenarios()}
    specs = [
        m2c_by_id['S1a_clear_shouldered_bottle'],
        m2c_by_id['S2a_front_occ_shouldered_bottle'],
        m2c_by_id['S2b_heavy_occ_can_wide_recovery'],
        ShelfScenarioSpec(
            scenario_id='S3a_deep30_mobile_advance',
            category='S3',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={'bottle': (1.20, 0.00, 0.0)},
            base_pose=(0.22, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_front_high', 'SV_left_oblique'),
            description='35 cm 货架 30 cm 深层带瓶肩水瓶，初始远站位 x=0.22 m（N_fixed=0），需底盘前移至甜区抓取并抽出',
        ),
        m2c_by_id['S5_compound_hidden_obstacle'],
        m2c_by_id['S6_sidewall_view_grasp_conflict'],
        ShelfScenarioSpec(
            scenario_id='M1_front_barrier_lateral_pocket',
            category='M1',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={
                'bottle': (1.13, -0.20, 0.0),
                'barrier_wide': (0.96, -0.02, 0.0),
                'can': (1.09, -0.04, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_right_oblique', 'SV_front_high'),
            description='宽挡板遮挡侧袋水瓶且后方隐藏罐头（N_fixed=0, N_mobile=2），验证先移动后观察的协同收益',
        ),
        ShelfScenarioSpec(
            scenario_id='M2_deep_lateral_corner_box',
            category='M2',
            scene_name='exp03c_shelf35',
            target_object='box_tall',
            target_class='box',
            active_objects={
                'box_tall': (1.16, 0.24, -15.0),
                'can': (1.02, 0.08, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_front_high'),
            description='深层左角斜置窄高纸盒伴内侧罐头（N_fixed=0, N_mobile=2），检验跨物体横移/旋转协同抓取',
        ),
        ShelfScenarioSpec(
            scenario_id='M3_deep_center_cluttered_can',
            category='M3',
            scene_name='exp03c_shelf35',
            target_object='can',
            target_class='can',
            active_objects={
                'can': (1.18, 0.00, 0.0),
                'box': (1.02, 0.14, 0.0),
                'bottle_slim': (1.02, -0.14, 0.0),
            },
            base_pose=(0.22, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='双侧杂物夹道深层罐头，初始远站位 x=0.22 m（N_fixed=0, N_mobile=2），需前移对准夹道抓取',
        ),
        ShelfScenarioSpec(
            scenario_id='M4_occ_hidden_trap_bottle',
            category='M4',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={
                'bottle': (1.11, 0.18, 0.0),
                'barrier_tall': (0.96, 0.03, 0.0),
                'can_wide': (1.07, 0.03, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_front_high'),
            description='高挡板后隐藏宽罐头+侧向带瓶肩水瓶（N_fixed=0, N_mobile=2），考验移后重观察绕避隐藏隐患',
        ),
        m2c_by_id['S7_truly_infeasible_buried'],
        m2c_by_id['S3b_shelf30_stress_can'],
        ShelfScenarioSpec(
            scenario_id='M5_shelf30_lateral_occ_can',
            category='M5',
            scene_name='exp03c_shelf30',
            target_object='can',
            target_class='can',
            active_objects={
                'can': (1.07, -0.24, 0.0),
                'box': (0.97, -0.06, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_right_oblique', 'SV_front_high'),
            description='30 cm 极限层高货架侧向被挡罐头，需底盘横移后在低净空下水平抓取并抽出',
        ),
    ]
    if scene_filter is not None:
        return [s for s in specs if s.scene_name == scene_filter]
    return specs


def build_m2d_heldout_unseen_scenarios(scene_filter: str | None = None) -> list[ShelfScenarioSpec]:
    """独立预留的未见布局验证集（H1–H4）：M2D 阶段严禁参与调参，专门留作 M3/M4 未见泛化评测。"""
    specs = [
        ShelfScenarioSpec(
            scenario_id='H1_unseen_deep_right_can',
            category='H1',
            scene_name='exp03c_shelf35',
            target_object='can_wide',
            target_class='can',
            active_objects={
                'can_wide': (1.16, -0.22, 0.0),
                'box': (1.01, -0.05, 0.0),
            },
            base_pose=(0.28, 0.04, 0.0),
            view_sequence=('SV_front_mid', 'SV_right_oblique', 'SV_front_high'),
            description='[预留未见布局] 深层右侧宽罐头+偏移初始站位',
        ),
        ShelfScenarioSpec(
            scenario_id='H2_unseen_occ_box_tall',
            category='H2',
            scene_name='exp03c_shelf35',
            target_object='box_tall',
            target_class='box',
            active_objects={
                'box_tall': (1.12, 0.20, 15.0),
                'barrier_wide': (0.96, 0.02, 0.0),
                'can': (1.08, 0.02, 0.0),
            },
            base_pose=(0.32, -0.04, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_front_high'),
            description='[预留未见布局] 宽挡板+隐藏罐头+左侧斜置窄高纸盒',
        ),
        ShelfScenarioSpec(
            scenario_id='H3_unseen_center_corridor_bottle',
            category='H3',
            scene_name='exp03c_shelf35',
            target_object='bottle',
            target_class='bottle',
            active_objects={
                'bottle': (1.17, -0.02, 0.0),
                'barrier_tall': (0.97, -0.17, 0.0),
                'box_tall': (1.01, 0.14, 0.0),
            },
            base_pose=(0.22, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
            description='[预留未见布局] 深层夹道带瓶肩水瓶+远初始站位',
        ),
        ShelfScenarioSpec(
            scenario_id='H4_unseen_shelf30_lateral_bottle_slim',
            category='H4',
            scene_name='exp03c_shelf30',
            target_object='bottle_slim',
            target_class='bottle',
            active_objects={
                'bottle_slim': (1.07, 0.22, 0.0),
                'can': (0.97, 0.05, 0.0),
            },
            base_pose=(0.32, 0.00, 0.0),
            view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_front_high'),
            description='[预留未见布局] 30 cm 压力层左侧细长水瓶+内侧罐头',
        ),
    ]
    if scene_filter is not None:
        return [s for s in specs if s.scene_name == scene_filter]
    return specs


def _yaw_quat_wxyz(yaw_deg: float) -> np.ndarray:
    half = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def grade_scenario_offline_oracle(
    spec: ShelfScenarioSpec,
    *,
    rm4d: ComfortRM4D,
    planner: GraspPlanner6D,
    q_home: np.ndarray,
    mobile_base_grid: tuple[tuple[float, float, float], ...] = (
        (0.20,  0.00, 0.0),
        (0.32,  0.00, 0.0),
        (0.44,  0.00, 0.0),
        (0.56,  0.00, 0.0),
        (0.32,  0.22, 0.0),
        (0.32, -0.22, 0.0),
        (0.44,  0.24, 0.0),
        (0.44, -0.24, 0.0),
    ),
) -> dict:
    """[仅限离线场景难度审计] 用真实场景几何计算 N_fixed 与 N_mobile 客观刻画 S1–S7 难度。"""
    scene_cfg = get_scene_cfg(spec.scene_name)
    gt_validator = UsdCollisionValidator.from_offline_cache(build_scene_collision_shapes(scene_cfg))

    gt_scene_poses: dict[str, np.ndarray] = {}
    for obj_spec in scene_cfg.objects:
        prim_name = obj_spec.prim_path.rsplit('/', 1)[-1]
        if obj_spec.name in spec.active_objects:
            ox, oy, oyaw = spec.active_objects[obj_spec.name]
            oz = float(scene_cfg.shelf_floor_height + obj_spec.half_height + scene_cfg.spawn_clearance_m)
            pos = np.array([ox, oy, oz], dtype=np.float64)
            quat = _yaw_quat_wxyz(oyaw)
        else:
            pos = np.asarray(obj_spec.park_pos, dtype=np.float64)
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        gt_scene_poses[prim_name] = pose_matrix(pos, quat)

    t_spec = scene_cfg.spec(spec.target_object)
    tx, ty, tyaw = spec.active_objects[spec.target_object]
    t_pos = np.array([tx, ty, scene_cfg.shelf_floor_height + t_spec.half_height + scene_cfg.spawn_clearance_m], dtype=np.float64)
    t_quat = _yaw_quat_wxyz(tyaw)

    fix_ok, n_fixed = check_task_offline_gt_feasible(
        gt_target_spec=t_spec,
        gt_target_pos=t_pos,
        gt_target_quat=t_quat,
        gt_validator=gt_validator,
        gt_scene_poses=gt_scene_poses,
        planner=planner,
        rm4d=rm4d,
        q_home=q_home,
        base_pose=spec.base_pose,
        retract_mode='shelf_extract',
        table_height_m=scene_cfg.shelf_floor_height,
        shelf_front_edge_x=scene_cfg.shelf_front_edge_x,
    )

    best_n_mobile = n_fixed
    best_mobile_base = spec.base_pose
    mobile_feasible_bases = 0
    for bp in mobile_base_grid:
        ok_b, cnt_b = check_task_offline_gt_feasible(
            gt_target_spec=t_spec,
            gt_target_pos=t_pos,
            gt_target_quat=t_quat,
            gt_validator=gt_validator,
            gt_scene_poses=gt_scene_poses,
            planner=planner,
            rm4d=rm4d,
            q_home=q_home,
            base_pose=bp,
            retract_mode='shelf_extract',
            table_height_m=scene_cfg.shelf_floor_height,
            shelf_front_edge_x=scene_cfg.shelf_front_edge_x,
        )
        if ok_b:
            mobile_feasible_bases += 1
        if cnt_b > best_n_mobile:
            best_n_mobile = cnt_b
            best_mobile_base = bp

    return dict(
        scenario_id=spec.scenario_id,
        category=spec.category,
        scene_name=spec.scene_name,
        target_object=spec.target_object,
        target_class=spec.target_class,
        fixed_feasible=bool(fix_ok),
        N_fixed=int(n_fixed),
        mobile_feasible=bool(best_n_mobile > 0),
        N_mobile_best=int(best_n_mobile),
        mobile_feasible_base_count=int(mobile_feasible_bases),
        best_mobile_base=[round(v, 3) for v in best_mobile_base],
    )
