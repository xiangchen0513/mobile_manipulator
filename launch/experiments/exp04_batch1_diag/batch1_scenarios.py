"""组会后第一批分级对照场景定义（8 个基础条件 + 2 个控制邻物干预 = 10 条件）与 025_mug 存在性离线探针。

设计原则（严格遵循 20261218_gemini_tasks.md）：
- 固定相对底盘位姿 base_pose=(0.28, 0.00, 0.0)、支撑面高度 floor_z=0.50 m、目标水平位置 (1.05, 0.00)、
  首帧视点 SV_front_mid + 固定补观 SV_left_oblique、虚拟出架线 shelf_front_edge_x=0.90 m、
  抓后轨迹 retract_mode='shelf_extract' 与默认接触速度 0.35 rad/s；
- 4 个物品姿态 × {开放桌面 exp04_table50_mixed, 空三层货架 exp04_rack35_mixed} = 8 个基础对照；
- 在空架成功初态 C04（008_pudding_box 长边沿接近方向）上追加 2 个受控邻物干预：
  * C09_shelf_pudding_sight_neighbor：置于 (0.945, +0.130) 遮挡补观 SV_left_oblique 视线，原空架成功轨迹保持无碰；
  * C10_shelf_pudding_corridor_neighbor：置于 (1.030, -0.072) 处于右指接近通道内，但处于两视角视野侧后不挡视线；
- 025_mug 离线手选探针仅用于验证冻结夹爪下物理抓姿存在性，与在线算法 A/C 严格分栏。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D, compute_adaptive_pregrasp_opening
from mobile_manipulator.tasks.shelf_scenarios import ShelfScenarioSpec


BATCH1_SCENE_VERSION = 'exp04_batch1_graded_v1'
BATCH1_SEED = 20261218
BATCH1_BASE_POSE = (0.28, 0.00, 0.0)
BATCH1_TARGET_XY = (1.05, 0.00)
BATCH1_VIEWS = ('SV_front_mid', 'SV_left_oblique')

# 经 025_mug_geom.npz 精确测算：归一化网格中杯身中心 (-6.39, +0.01) mm，把手朝向 -35.34 deg
MUG_CANONICAL_BODY_CENTER_XY = (-0.00639, 0.00001)
MUG_CANONICAL_HANDLE_ANGLE_DEG = -35.34
MUG_YAW_HANDLE_SIDE_POS_Y_DEG = round(90.0 - MUG_CANONICAL_HANDLE_ANGLE_DEG, 2)   # +125.34 deg -> handle along +Y
MUG_YAW_HANDLE_BACK_POS_X_DEG = round(0.0 - MUG_CANONICAL_HANDLE_ANGLE_DEG, 2)    # +35.34 deg -> handle along +X


@dataclass(frozen=True)
class Batch1Condition:
    case_id: str
    scene_group: str          # 'table' | 'shelf'
    pose_group: str           # 'simple_box' | 'pudding_long_x' | 'mug_handle_side' | 'mug_handle_back' | 'pudding_neighbor'
    intervention: str         # 'none' | 'sight_only' | 'corridor_block'
    scenario: ShelfScenarioSpec
    notes: str = ''


def build_batch1_conditions() -> tuple[Batch1Condition, ...]:
    """返回全部 10 个控制变量实验条件（8 基础 + 2 邻物干预）。"""
    tx, ty = BATCH1_TARGET_XY
    conds: list[Batch1Condition] = []

    base_poses = [
        (
            'simple_box',
            'box',
            'box',
            0.0,
            '已验证的简单轻盒正对照（76×56×95 mm, 120 g），检查普通夹持与完整取出',
        ),
        (
            'pudding_long_x',
            'ycb_008_pudding_box',
            'box',
            0.0,
            '008_pudding_box 长边（114.2 mm）沿接近方向 +X（187 g），复查非居中抓法与后撤距离',
        ),
        (
            'mug_handle_side',
            'ycb_025_mug',
            'mug',
            MUG_YAW_HANDLE_SIDE_POS_Y_DEG,
            '025_mug 把手朝侧面 +Y（118 g），检查局部抓法与杯体净空',
        ),
        (
            'mug_handle_back',
            'ycb_025_mug',
            'mug',
            MUG_YAW_HANDLE_BACK_POS_X_DEG,
            '同一 025_mug 把手转向背面 +X（远离相机与机器人），观察可见性与可接近性变化',
        ),
    ]

    idx = 0
    for pose_group, obj_name, cls_name, yaw_deg, desc in base_poses:
        for sg, scene_name, env_label in (
            ('table', 'exp04_table50_mixed', '开放桌面'),
            ('shelf', 'exp04_rack35_mixed', '空三层货架'),
        ):
            idx += 1
            cid = f'C{idx:02d}_{sg}_{pose_group}'
            conds.append(Batch1Condition(
                case_id=cid,
                scene_group=sg,
                pose_group=pose_group,
                intervention='none',
                scenario=ShelfScenarioSpec(
                    scenario_id=cid,
                    category=f'batch1_{sg}_{pose_group}',
                    scene_name=scene_name,
                    target_object=obj_name,
                    target_class=cls_name,
                    active_objects={obj_name: (tx, ty, yaw_deg)},
                    base_pose=BATCH1_BASE_POSE,
                    view_sequence=BATCH1_VIEWS,
                    description=f'{env_label} · {desc}',
                ),
                notes=desc,
            ))

    # +2 控制变量邻物干预（基于空架成功初态 C04_shelf_pudding_long_x）
    conds.append(Batch1Condition(
        case_id='C09_shelf_pudding_sight_neighbor',
        scene_group='shelf',
        pose_group='pudding_long_x',
        intervention='sight_only',
        scenario=ShelfScenarioSpec(
            scenario_id='C09_shelf_pudding_sight_neighbor',
            category='batch1_shelf_sight_neighbor',
            scene_name='exp04_rack35_mixed',
            target_object='ycb_008_pudding_box',
            target_class='box',
            active_objects={
                'ycb_008_pudding_box': (tx, ty, 0.0),
                'ycb_002_master_chef_can': (0.945, +0.130, 0.0),
            },
            base_pose=BATCH1_BASE_POSE,
            view_sequence=BATCH1_VIEWS,
            description='空架成功初态 C04 + 视线遮挡邻物（002_master_chef_can @ (0.945,+0.130) 挡 SV_left_oblique 视线，原空架轨迹保持无碰）',
        ),
        notes='仅遮挡补观 SV_left_oblique 视线以验证能否隔离视觉遮挡与通道阻挡',
    ))

    conds.append(Batch1Condition(
        case_id='C10_shelf_pudding_corridor_neighbor',
        scene_group='shelf',
        pose_group='pudding_long_x',
        intervention='corridor_block',
        scenario=ShelfScenarioSpec(
            scenario_id='C10_shelf_pudding_corridor_neighbor',
            category='batch1_shelf_corridor_neighbor',
            scene_name='exp04_rack35_mixed',
            target_object='ycb_008_pudding_box',
            target_class='box',
            active_objects={
                'ycb_008_pudding_box': (tx, ty, 0.0),
                'can': (1.030, -0.072, 0.0),
            },
            base_pose=BATCH1_BASE_POSE,
            view_sequence=BATCH1_VIEWS,
            description='空架成功初态 C04 + 通道限制邻物（can @ (1.030,-0.072) 处于右指接近通道，但不挡 SV_front_mid / SV_left_oblique 视线）',
        ),
        notes='位于目标右侧 (-Y) 以隔离接近/退出通道约束与视觉遮挡',
    ))

    return tuple(conds)


def build_mug_manual_existence_probes(
    mug_pos_w: np.ndarray,
    yaw_deg: float,
    *,
    include_hole_counterexample: bool = False,
) -> list[dict]:
    """构造 025_mug 的离线手选存在性探针（严格与在线算法 A/C 分栏，不改夹爪也不放宽 80 mm 阈值）。"""
    rad = math.radians(float(yaw_deg))
    R_obj = np.array([
        [math.cos(rad), -math.sin(rad), 0.0],
        [math.sin(rad),  math.cos(rad), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    body_c_w = np.asarray(mug_pos_w, dtype=np.float64) + R_obj @ np.array(
        [MUG_CANONICAL_BODY_CENTER_XY[0], MUG_CANONICAL_BODY_CENTER_XY[1], 0.0], dtype=np.float64
    )
    h_rad = math.radians(MUG_CANONICAL_HANDLE_ANGLE_DEG)
    h_dir_w = R_obj @ np.array([math.cos(h_rad), math.sin(h_rad), 0.0], dtype=np.float64)
    h_tan_w = np.array([-h_dir_w[1], h_dir_w[0], 0.0], dtype=np.float64)

    probes: list[dict] = []

    def _mk(probe_id: str, family: str, gc: np.ndarray, app: np.ndarray, cls_raw: np.ndarray,
            width_m: float, preopen_m: float, tcp_z: float, extract_x: float, note: str,
            bypass_planner_collision: bool = False):
        app_u = app / np.linalg.norm(app)
        cls_u = cls_raw - float(np.dot(cls_raw, app_u)) * app_u
        cls_u /= np.linalg.norm(cls_u)
        g = GraspPose6D(
            grasp_center_w=tuple(float(v) for v in gc),
            approach_dir_w=tuple(float(v) for v in app_u),
            closing_axis_w=tuple(float(v) for v in cls_u),
            grasp_width_m=float(width_m),
            label=f'manual_probe:{probe_id}',
            pregrasp_opening_m=float(preopen_m),
            pregrasp_backoff_m=0.065,
            tcp_offset_z_m=float(tcp_z),
            retract_mode='shelf_extract',
            micro_lift_m=0.04,
            shelf_front_edge_x=0.90,
            extract_clear_x_m=float(extract_x),
            extract_step_m=0.03,
            post_extract_lift_m=0.12,
        )
        return dict(
            probe_id=probe_id,
            family=family,
            source='offline_manual_existence_probe',
            grasp=g,
            note=note,
            bypass_planner_collision=bypass_planner_collision,
        )

    # 1) 穿孔抓把手反例（仅在把手朝侧面时验证：企图让一指进入 21.3 mm 把手孔，验证 31.9 mm 厚手指物理进不去）
    if include_hole_counterexample and abs(float(h_dir_w[1])) > 0.7:
        # 接近沿 +X 略向下，闭合轴沿把手径向 h_dir_w（使内指试图穿过 21.3 mm 孔隙、外指在把手外侧）
        gc_hole = body_c_w + 0.064 * h_dir_w + np.array([0.0, 0.0, 0.004])
        pr = math.radians(75.0)
        app_hole = np.array([math.sin(pr), 0.0, -math.cos(pr)], dtype=np.float64)
        probes.append(_mk(
            'mug_handle_hole_entry_counterexample',
            'handle_hole_entry',
            gc_hole, app_hole, h_dir_w,
            width_m=0.010, preopen_m=0.036, tcp_z=0.148, extract_x=0.78,
            note='故意尝试一指穿入 21.3 mm 把手孔（冻结手指厚 31.93 mm > 21.3 mm，用于实测失败证据）',
            bypass_planner_collision=True,
        ))

    # 2) 外捏把手（不穿孔，两指沿把手切向厚度 14.2 mm 从外侧夹持；仅当把手朝侧面时存在无碰通道）
    if abs(float(h_dir_w[1])) > 0.7:
        gc_hdl = body_c_w + 0.068 * h_dir_w + np.array([0.0, 0.0, 0.012])
        pr, az = math.radians(40.0), math.radians(-20.0)
        app_hdl = np.array([math.sin(pr) * math.cos(az), math.sin(pr) * math.sin(az), -math.cos(pr)], dtype=np.float64)
        probes.append(_mk(
            'mug_handle_ext_pinch',
            'handle_external_pinch',
            gc_hdl, app_hdl, h_tan_w,
            width_m=0.018, preopen_m=0.044, tcp_z=0.150, extract_x=0.78,
            note='不穿孔外捏把手（pitch=40°, az=-20°，两指从外侧夹持 14.2 mm 把手厚面，避开杯身与 35cm 顶板）',
        ))

    # 3) 斜顶前杯沿/杯壁夹持（一指探入 Ø78 mm 空心杯腔，一指在杯壁外侧；把手朝侧与朝背均几何可达）
    rad_front = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    gc_rim = body_c_w + 0.0395 * rad_front + np.array([0.0, 0.0, 0.030])
    pr, az = math.radians(40.0), math.radians(-20.0)
    app_rim = np.array([math.sin(pr) * math.cos(az), math.sin(pr) * math.sin(az), -math.cos(pr)], dtype=np.float64)
    probes.append(_mk(
        'mug_front_rim_pinch',
        'rim_wall_pinch',
        gc_rim, app_rim, rad_front,
        width_m=0.022, preopen_m=0.046, tcp_z=0.145, extract_x=0.79,
        note='斜顶前杯沿/杯壁局部夹持（一指入中空杯腔、一指在杯外壁，pitch=40°, az=-20°，兼容 35cm 顶板）',
    ))

    return probes
