"""Exp04 三层货架（exp04_rack35 / exp04_rack30）20 任务初版开发诊断集（v0.1）。

设计原则与研究边界：
1. 严格保留旧场景（exp03c_shelf35/30）与已封存未见测试集（H1–H4）原封不动，本模块独立面向 exp04_rack35 主验证；
2. 复用 tasks/shelf_scenarios.py 的 ShelfScenarioSpec 作为唯一在线任务接口；所有象限标签、家族编号、设计说明等
   离线分组元数据严格隔离在 RACK_DEV_V01_META 中，严禁传入在线策略或特征提取器；
3. 资产可扩展解耦：每个任务按抽象角色（AssetRoleSlot）声明目标与邻物，经 AssetSlotCatalog 映射到具体仿真刚体名
   与语义类别（当前映射到 BUILTIN_OBJECT_SPECS 的真实日用品水瓶/纸盒/罐头与可控挡板，后续接入 YCB 等扫描物体
   只需替换 Catalog，无需改动布局生成或决策逻辑）；
4. 20 个开发任务组成：
   - 16 个核心配对任务（4 组 × A/B/C/D 四象限）：
       * Group 1 (01A–01D): 水瓶与纵深（统一 base=(0.24,0,0) 与首视点 SV_left_oblique，消除臂起点混杂）
       * Group 2 (02A–02D): 罐头与横向站位（统一 base=(0.32,0,0) 与首视点 SV_right_oblique，纯真实纸盒遮挡）
       * Group 3 (03A–03D): 纸盒（15°偏航）与夹指通道（纯真实水瓶/罐头邻物，B/D 保持邻物不动改斜视，已显式注明）
       * Group 4 (04A–04D): 水瓶与持物抽出路径（纯真实纸盒/罐头前排门洞，对齐 vs 偏置 5.5 cm，B/D 改斜视遮挡通道侧）
   - 2 个隐藏障碍配对任务（17 / 18）：利用斜视线遮挡锥使新增隐藏罐头在首帧 0 px、补观完全暴露、且真实阻断参考轨迹；
   - 1 个操作通道严重封堵负对照（19）：目标可见但固定/移动大网格搜索均无解；
   - 1 个首帧真零像素恢复扩展任务（20）：目标位于相机视锥内但被前障完全遮挡（0 px，非零分母），斜视/正视可找回并抓取。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from mobile_manipulator.tasks.scenarios.shelf_scenarios import ShelfScenarioSpec


@dataclass(frozen=True)
class AssetSlotCatalog:
    """将抽象物体角色映射到当前场景具体刚体名与任务语义类别（便于后续无缝切换 YCB 等真实扫描资产）。"""
    catalog_name: str
    role_to_object: dict[str, tuple[str, str]]  # role -> (object_name, semantic_class)

    def resolve(self, role: str) -> tuple[str, str]:
        if role not in self.role_to_object:
            raise KeyError(f'Unknown asset role {role!r} in catalog {self.catalog_name!r}')
        return self.role_to_object[role]


DEFAULT_RACK_ASSET_CATALOG = AssetSlotCatalog(
    catalog_name='exp04_builtin_v01',
    role_to_object={
        'bottle_primary': ('bottle', 'bottle'),
        'bottle_alt': ('bottle_slim', 'bottle'),
        'can_primary': ('can', 'can'),
        'can_alt': ('can_wide', 'can'),
        'box_primary': ('box', 'box'),
        'box_alt': ('box_tall', 'box'),
        'barrier_tall': ('barrier_tall', 'barrier'),
        'barrier_wide': ('barrier_wide', 'barrier'),
    },
)


@dataclass(frozen=True)
class RackDevTaskMeta:
    """[仅限离线建场/分级/数据划分，严禁在线策略读取] 单个开发任务的实验设计元数据。"""
    task_num: int
    task_code: str                  # '01A'..'04D', '17', '18', '19', '20'
    scenario_id: str
    group_id: str                   # 'G1_depth' | 'G2_lateral' | 'G3_corridor' | 'G4_extract' | 'G5_hidden_pair' | 'G6_neg_ctrl' | 'G7_zero_px'
    family_id: str                  # 布局家族 ID（后续配对变体/镜像/扰动种子严格按 family_id 同组划分）
    variant: str                    # 'A' | 'B' | 'C' | 'D' | 'hidden_empty' | 'hidden_present' | 'neg_blocked' | 'zero_px_recovery'
    intended_quadrant: str          # 'A_vis_ok_op_easy' | 'B_vis_hard_op_easy' | 'C_vis_ok_op_hard' | 'D_vis_hard_op_hard' | ...
    changed_init_view_vs_group_a: bool
    uses_barrier_asset: bool
    design_note: str


@dataclass(frozen=True)
class _RoleLayoutTemplate:
    task_num: int
    task_code: str
    scenario_id: str
    group_id: str
    family_id: str
    variant: str
    intended_quadrant: str
    target_role: str
    role_poses: tuple[tuple[str, tuple[float, float, float]], ...]  # (role, (x, y, yaw_deg))
    base_pose: tuple[float, float, float]
    view_sequence: tuple[str, ...]
    changed_init_view_vs_group_a: bool
    design_note: str


# 纸盒 (0.076 x 0.056 m) 偏航 15° 时的 Y 半展宽：0.038*sin(15°) + 0.028*cos(15°) = 0.03688 m
_BOX_YAW15_HALF_Y = 0.038 * math.sin(math.radians(15.0)) + 0.028 * math.cos(math.radians(15.0))
_BOTTLE_SLIM_R = 0.027
_CAN_R = 0.031

_V01_TEMPLATES: tuple[_RoleLayoutTemplate, ...] = (
    # =========================================================================
    # Group 1 (01A–01D): 水瓶与纵深
    # 统一起点 base=(0.24, 0, 0) 与统一首视点 SV_left_oblique（零臂起点混杂）：
    # - 浅层 d=16cm (x=1.06) 固定可解；深层 d=27cm (x=1.17) 固定不可达、前伸过度抽回受阻；
    # - 1B/1D 仅增加同一偏置高挡板 (0.95, +0.120)，遮挡 ~66% 目标并保留 -Y 通道。
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=1, task_code='01A', scenario_id='R01A_g1_depth_shallow_clear',
        group_id='G1_depth', family_id='G1_depth_bottle', variant='A',
        intended_quadrant='A_vis_ok_op_easy',
        target_role='bottle_primary',
        role_poses=(('bottle_primary', (1.06, -0.02, 0.0)),),
        base_pose=(0.24, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='浅层无遮挡带瓶肩水瓶（d=16cm），固定底盘通道宽、首帧完整可见',
    ),
    _RoleLayoutTemplate(
        task_num=2, task_code='01B', scenario_id='R01B_g1_depth_shallow_occ',
        group_id='G1_depth', family_id='G1_depth_bottle', variant='B',
        intended_quadrant='B_vis_hard_op_easy',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.06, -0.02, 0.0)),
            ('barrier_tall', (0.95, +0.120, 0.0)),
        ),
        base_pose=(0.24, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='同 01A 仅在前排 d=5cm 增加偏置高挡板，首帧遮挡约 2/3 瓶身但固定站位仍保留可进通道',
    ),
    _RoleLayoutTemplate(
        task_num=3, task_code='01C', scenario_id='R01C_g1_depth_deep_clear',
        group_id='G1_depth', family_id='G1_depth_bottle', variant='C',
        intended_quadrant='C_vis_ok_op_hard',
        target_role='bottle_primary',
        role_poses=(('bottle_primary', (1.17, -0.02, 0.0)),),
        base_pose=(0.24, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='同 01A 仅将水瓶移至深层 d=27cm，初始站位不可达，需底盘前移至前伸/抽回甜区',
    ),
    _RoleLayoutTemplate(
        task_num=4, task_code='01D', scenario_id='R01D_g1_depth_deep_occ',
        group_id='G1_depth', family_id='G1_depth_bottle', variant='D',
        intended_quadrant='D_vis_hard_op_hard',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.17, -0.02, 0.0)),
            ('barrier_tall', (0.95, +0.120, 0.0)),
        ),
        base_pose=(0.24, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='深层 d=27cm + 前排偏置高挡板：正前方前移被挡板阻断，需前移兼向 -Y 侧移绕障',
    ),

    # =========================================================================
    # Group 2 (02A–02D): 罐头与横向站位（纯真实日用品，零人工挡板）
    # 统一起点 base=(0.32, 0, 0) 与统一首视点 SV_right_oblique（覆盖 y∈[-0.20,+0.40]，零臂起点混杂）：
    # - 2A/2B 中线 (y=+2cm) 固定可解；2C/2D 横向偏至 y=+38cm（贴近左侧壁）固定不可达、侧移可解；
    # - 2B/2D 仅增加前排真实纸盒遮挡罐头一侧（保留部分圆弧可见）。
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=5, task_code='02A', scenario_id='R02A_g2_lateral_center_clear',
        group_id='G2_lateral', family_id='G2_lateral_can', variant='A',
        intended_quadrant='A_vis_ok_op_easy',
        target_role='can_primary',
        role_poses=(('can_primary', (1.09, +0.02, 0.0)),),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_right_oblique', 'SV_front_mid', 'SV_left_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='中线附近无遮挡罐头（d=19cm, y=+2cm），固定站位宽裕可达',
    ),
    _RoleLayoutTemplate(
        task_num=6, task_code='02B', scenario_id='R02B_g2_lateral_center_occ',
        group_id='G2_lateral', family_id='G2_lateral_can', variant='B',
        intended_quadrant='B_vis_hard_op_easy',
        target_role='can_primary',
        role_poses=(
            ('can_primary', (1.09, +0.02, 0.0)),
            ('box_primary', (0.98, -0.072, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_right_oblique', 'SV_front_mid', 'SV_left_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='同 02A 仅增加前排纸盒遮挡罐头 -Y 侧圆弧，固定站位仍可安全抓取',
    ),
    _RoleLayoutTemplate(
        task_num=7, task_code='02C', scenario_id='R02C_g2_lateral_side_clear',
        group_id='G2_lateral', family_id='G2_lateral_can', variant='C',
        intended_quadrant='C_vis_ok_op_hard',
        target_role='can_primary',
        role_poses=(('can_primary', (1.11, +0.38, 0.0)),),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_right_oblique', 'SV_front_mid', 'SV_left_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='横向偏至 y=+38cm（贴近左侧壁，受前向舒适扇区与侧壁双重约束），需底盘向 +Y 侧移',
    ),
    _RoleLayoutTemplate(
        task_num=8, task_code='02D', scenario_id='R02D_g2_lateral_side_occ',
        group_id='G2_lateral', family_id='G2_lateral_can', variant='D',
        intended_quadrant='D_vis_hard_op_hard',
        target_role='can_primary',
        role_poses=(
            ('can_primary', (1.11, +0.38, 0.0)),
            ('box_primary', (0.99, +0.185, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_right_oblique', 'SV_front_mid', 'SV_left_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='横向偏至 y=+38cm + 前排纸盒局部遮挡罐头内侧圆弧，同时受视觉遮挡与侧移约束',
    ),

    # =========================================================================
    # Group 3 (03A–03D): 纸盒（15° 偏航）与夹指通道（纯真实日用品，零人工挡板）
    # 经实测平行夹爪单侧指厚 31.93mm + 自适应预开口单侧余量 11mm + L3 净空 5mm = 47.9mm，
    # 故窄间隙由草案 4cm 修正为 5.2cm（仅余 ~4mm 真实净空，对比宽间隙 10.0cm）。
    # B/D 保持全部物体位姿与 A/C 100% 相同，仅切换初始安全腕部视角 SV_front_mid -> SV_left_oblique
    # 使近处细长水瓶遮住纸盒 +Y 盒角与夹持面（已注明初始臂起点改变）。
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=9, task_code='03A', scenario_id='R03A_g3_corridor_wide_clear',
        group_id='G3_corridor', family_id='G3_corridor_box', variant='A',
        intended_quadrant='A_vis_ok_op_easy',
        target_role='box_primary',
        role_poses=(
            ('box_primary', (1.10, 0.00, 15.0)),
            ('bottle_alt', (0.99, +(_BOX_YAW15_HALF_Y + 0.095 + _BOTTLE_SLIM_R), 0.0)),
            ('can_primary', (1.09, -(_BOX_YAW15_HALF_Y + 0.100 + _CAN_R), 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='15°偏航纸盒，两侧细长水瓶与罐头留宽间隙（约 9.5–10.0cm），正面清晰可见',
    ),
    _RoleLayoutTemplate(
        task_num=10, task_code='03B', scenario_id='R03B_g3_corridor_wide_oblique',
        group_id='G3_corridor', family_id='G3_corridor_box', variant='B',
        intended_quadrant='B_vis_hard_op_easy',
        target_role='box_primary',
        role_poses=(
            ('box_primary', (1.10, 0.00, 15.0)),
            ('bottle_alt', (0.99, +(_BOX_YAW15_HALF_Y + 0.095 + _BOTTLE_SLIM_R), 0.0)),
            ('can_primary', (1.09, -(_BOX_YAW15_HALF_Y + 0.100 + _CAN_R), 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=True,
        design_note='物体布局与 03A 完全一致，改由 SV_left_oblique 斜视使水瓶遮挡纸盒 +Y 盒角（注：初始臂构型改变）',
    ),
    _RoleLayoutTemplate(
        task_num=11, task_code='03C', scenario_id='R03C_g3_corridor_tight_clear',
        group_id='G3_corridor', family_id='G3_corridor_box', variant='C',
        intended_quadrant='C_vis_ok_op_hard',
        target_role='box_primary',
        role_poses=(
            ('box_primary', (1.10, 0.00, 15.0)),
            ('bottle_alt', (1.02, +(_BOX_YAW15_HALF_Y + 0.052 + _BOTTLE_SLIM_R), 0.0)),
            ('can_primary', (1.09, -(_BOX_YAW15_HALF_Y + 0.052 + _CAN_R), 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='15°偏航纸盒两侧收窄至 5.2cm 表面间隙（贴近 47.9mm 单侧夹指包络极限），正面清晰可见',
    ),
    _RoleLayoutTemplate(
        task_num=12, task_code='03D', scenario_id='R03D_g3_corridor_tight_oblique',
        group_id='G3_corridor', family_id='G3_corridor_box', variant='D',
        intended_quadrant='D_vis_hard_op_hard',
        target_role='box_primary',
        role_poses=(
            ('box_primary', (1.10, 0.00, 15.0)),
            ('bottle_alt', (1.02, +(_BOX_YAW15_HALF_Y + 0.052 + _BOTTLE_SLIM_R), 0.0)),
            ('can_primary', (1.09, -(_BOX_YAW15_HALF_Y + 0.052 + _CAN_R), 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=True,
        design_note='物体布局与 03C 完全一致（5.2cm 窄夹指通道），改由 SV_left_oblique 使水瓶遮挡约半幅盒体与 +Y 夹持面（注：初始臂构型改变）',
    ),

    # =========================================================================
    # Group 4 (04A–04D): 水瓶与持物抽出路径（纯真实日用品，零人工挡板）
    # 前排由窄高纸盒与宽罐头组成固定宽度的门洞（间距 23cm，净宽 ~17cm）：
    # - 4A/4B 门洞与水瓶对齐，直线抽出通过；
    # - 4C/4D 门洞整体向 +Y 偏移 5.5cm，固定正前抽出在持物抽出阶段（shelf_extract_seg4）碰宽罐头，
    #   需向 +Y 侧移斜向进入并沿原斜向走廊抽出；
    # - 4B/4D 保持全部物体不变，切换首视角使前排近物遮挡通道一侧（已注明初始臂起点改变）。
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=13, task_code='04A', scenario_id='R04A_g4_extract_aligned_clear',
        group_id='G4_extract', family_id='G4_extract_bottle', variant='A',
        intended_quadrant='A_vis_ok_op_easy',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.13, 0.00, 0.0)),
            ('box_alt', (0.98, +0.115, 0.0)),
            ('can_alt', (0.98, -0.115, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_front_mid', 'SV_left_oblique', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='d=23cm 水瓶，前排窄高纸盒与宽罐头门洞与瓶对齐，固定站位可正前直线抽出',
    ),
    _RoleLayoutTemplate(
        task_num=14, task_code='04B', scenario_id='R04B_g4_extract_aligned_occ_corr',
        group_id='G4_extract', family_id='G4_extract_bottle', variant='B',
        intended_quadrant='B_vis_hard_op_easy',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.13, 0.00, 0.0)),
            ('box_alt', (0.98, +0.115, 0.0)),
            ('can_alt', (0.98, -0.115, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=True,
        design_note='物体与 04A 相同，改由 SV_left_oblique 使左门柱纸盒遮挡通道左侧与部分瓶身（注：初始臂构型改变）',
    ),
    _RoleLayoutTemplate(
        task_num=15, task_code='04C', scenario_id='R04C_g4_extract_shifted_clear',
        group_id='G4_extract', family_id='G4_extract_bottle', variant='C',
        intended_quadrant='C_vis_ok_op_hard',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.13, 0.00, 0.0)),
            ('box_alt', (0.98, +0.170, 0.0)),
            ('can_alt', (0.98, -0.060, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_front_mid', 'SV_right_oblique', 'SV_left_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='门洞宽度不变整体向 +Y 偏移 5.5cm：正前直线抽出在持物阶段碰撞宽罐头，需向 +Y 侧移斜向抽出',
    ),
    _RoleLayoutTemplate(
        task_num=16, task_code='04D', scenario_id='R04D_g4_extract_shifted_occ_corr',
        group_id='G4_extract', family_id='G4_extract_bottle', variant='D',
        intended_quadrant='D_vis_hard_op_hard',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.13, 0.00, 0.0)),
            ('box_alt', (0.98, +0.170, 0.0)),
            ('can_alt', (0.98, -0.060, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_right_oblique', 'SV_front_mid', 'SV_left_oblique'),
        changed_init_view_vs_group_a=True,
        design_note='物体与 04C 相同（偏移门洞），改由 SV_right_oblique 使右门柱遮挡通道右侧，瓶身大部可见但通道盲区需补观（注：初始臂构型改变）',
    ),

    # =========================================================================
    # Tasks 17 & 18: 隐藏障碍配对（对角阴影锥解耦视觉遮挡与操作走廊）
    # 首视点 SV_left_oblique 下，17 与 18 具有完全一致的首帧目标观测且隐藏罐头为 0 px；
    # SV_front_mid / SV_right_oblique 可清晰暴露隐藏罐头；
    # 隐藏罐头真实阻断 base=(0.32, -0.22) 处 3/3 条斜向参考轨迹（17 可行 -> 18 碰撞），同时保留正前直抓可行解。
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=17, task_code='17', scenario_id='R17_hidden_obs_empty',
        group_id='G5_hidden_pair', family_id='G5_hidden_pair_bottle', variant='hidden_empty',
        intended_quadrant='pair_hidden_empty',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.09, -0.04, 0.0)),
            ('barrier_tall', (0.95, +0.125, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='与 18 配对：偏置高挡板在 SV_left_oblique 下遮挡水瓶部分区域，板后阴影区为空',
    ),
    _RoleLayoutTemplate(
        task_num=18, task_code='18', scenario_id='R18_hidden_obs_can',
        group_id='G5_hidden_pair', family_id='G5_hidden_pair_bottle', variant='hidden_present',
        intended_quadrant='pair_hidden_present',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.09, -0.04, 0.0)),
            ('barrier_tall', (0.95, +0.125, 0.0)),
            ('can_primary', (1.04, +0.030, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='仅在 17 的斜视阴影区内增加隐藏罐头（首帧 0 px、补观全露），真实阻断 -Y 侧移斜抓通道',
    ),

    # =========================================================================
    # Task 19: 通道严重封堵负对照（目标局部可见，固定与大网格移动搜索均未命中可行轨迹）
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=19, task_code='19', scenario_id='R19_neg_corridor_blocked',
        group_id='G6_neg_ctrl', family_id='G6_neg_blocked_bottle', variant='neg_blocked',
        intended_quadrant='neg_control',
        target_role='bottle_primary',
        role_poses=(
            ('bottle_primary', (1.18, 0.00, 0.0)),
            ('barrier_wide', (1.02, 0.00, 0.0)),
            ('box_alt', (1.00, +0.125, 0.0)),
            ('can_alt', (1.00, -0.125, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_front_high', 'SV_left_oblique', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='目标在首帧局部可见（V~0.61），但前方被宽挡板与两侧日用品严密封堵，用于检验安全拒止与防误碰',
    ),

    # =========================================================================
    # Task 20: 首帧真零像素恢复扩展任务（单独统计，不计入首帧可见主任务）
    # 目标罐头位于首视点视锥内（去杂物分母 >13,000 px），但被前排高挡板完全遮挡为 0 px；
    # 切换正面/右斜视点可 100% 找回并完成无碰抓取。
    # =========================================================================
    _RoleLayoutTemplate(
        task_num=20, task_code='20', scenario_id='R20_zero_px_recovery',
        group_id='G7_zero_px', family_id='G7_zero_px_can', variant='zero_px_recovery',
        intended_quadrant='zero_px_ext',
        target_role='can_primary',
        role_poses=(
            ('can_primary', (1.10, -0.05, 0.0)),
            ('barrier_tall', (0.96, +0.095, 0.0)),
        ),
        base_pose=(0.32, 0.00, 0.0),
        view_sequence=('SV_left_oblique', 'SV_front_mid', 'SV_right_oblique'),
        changed_init_view_vs_group_a=False,
        design_note='首帧目标被高挡板完全遮挡（0 px，非零视锥分母），切至正视/右斜视可完全找回并抓取',
    ),
)


def build_exp04_rack_dev_v01_scenarios(
    *,
    scene_name: str = 'exp04_rack35',
    catalog: AssetSlotCatalog = DEFAULT_RACK_ASSET_CATALOG,
    group_filter: str | None = None,
    task_codes: tuple[str, ...] | list[str] | None = None,
) -> tuple[list[ShelfScenarioSpec], dict[str, RackDevTaskMeta]]:
    """构造 Exp04 20 任务初版开发诊断集（返回在线 ShelfScenarioSpec 列表 + 严格分离的离线元数据表）。"""
    if scene_name not in ('exp04_rack35', 'exp04_rack30'):
        raise ValueError(f'Exp04 rack dev scenarios expect exp04_rack35 or exp04_rack30, got {scene_name!r}')

    code_set = {str(c).strip().upper() for c in task_codes} if task_codes else None
    specs: list[ShelfScenarioSpec] = []
    meta_by_id: dict[str, RackDevTaskMeta] = {}

    for tpl in _V01_TEMPLATES:
        if group_filter is not None and tpl.group_id != group_filter and not tpl.group_id.startswith(group_filter):
            continue
        if code_set is not None and tpl.task_code.upper() not in code_set and tpl.scenario_id.upper() not in code_set:
            continue

        tgt_obj, tgt_cls = catalog.resolve(tpl.target_role)
        active_objects: dict[str, tuple[float, float, float]] = {}
        uses_barrier = False
        for role, pose_xyyaw in tpl.role_poses:
            obj_name, obj_cls = catalog.resolve(role)
            if obj_cls == 'barrier':
                uses_barrier = True
            active_objects[obj_name] = tuple(float(v) for v in pose_xyyaw)

        spec = ShelfScenarioSpec(
            scenario_id=tpl.scenario_id,
            category=tpl.group_id,
            scene_name=scene_name,
            target_object=tgt_obj,
            target_class=tgt_cls,
            active_objects=active_objects,
            base_pose=tuple(float(v) for v in tpl.base_pose),
            view_sequence=tuple(tpl.view_sequence),
            description=tpl.design_note,
        )
        specs.append(spec)
        meta_by_id[tpl.scenario_id] = RackDevTaskMeta(
            task_num=tpl.task_num,
            task_code=tpl.task_code,
            scenario_id=tpl.scenario_id,
            group_id=tpl.group_id,
            family_id=tpl.family_id,
            variant=tpl.variant,
            intended_quadrant=tpl.intended_quadrant,
            changed_init_view_vs_group_a=tpl.changed_init_view_vs_group_a,
            uses_barrier_asset=uses_barrier,
            design_note=tpl.design_note,
        )

    return specs, meta_by_id


def mirror_rack_dev_scenario(spec: ShelfScenarioSpec) -> ShelfScenarioSpec:
    """生成左右（Y 轴）镜像变体，供后续按同布局家族扩充训练/诊断数据时复用。"""
    swap_view = {
        'SV_left_oblique': 'SV_right_oblique',
        'SV_right_oblique': 'SV_left_oblique',
    }
    mirrored_objs = {
        nm: (float(x), -float(y), -float(yaw))
        for nm, (x, y, yaw) in spec.active_objects.items()
    }
    bx, by, byaw = spec.base_pose
    return replace(
        spec,
        scenario_id=f'{spec.scenario_id}_mirrorY',
        active_objects=mirrored_objs,
        base_pose=(float(bx), -float(by), -float(byaw)),
        view_sequence=tuple(swap_view.get(v, v) for v in spec.view_sequence),
        description=f'[Y-mirror] {spec.description}',
    )
