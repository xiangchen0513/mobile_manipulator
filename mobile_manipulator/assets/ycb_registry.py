"""YCB 真实扫描物体第一批资产注册表与 ShelfObjectSpec 桥接（纯 CPU，无 Isaac 强依赖）。

来源与许可：
- 官方数据源：Yale-CMU-Berkeley (YCB) Object and Model Set (`google_16k` 照片扫描网格)
  http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/<ycb_id>_google_16k.tgz
- 许可协议：CC-BY 4.0（Calli et al., RAM 2015 / ICRA 2015）。
- 尺度红线：严格保留 1:1 真实米制扫描尺度，严禁为降低抓取难度人为缩放物体尺寸。
- 物理参数溯源：
  * mass_kg：来自 Calli et al. (2015) 官方数字秤实测值（mass_source='official_ycb_calli2015'）；
  * 尺寸、体积、质心与转动惯量：由归一化真实扫描网格计算（显式区分 mesh vs thin_shell vs convex_hull）；
  * 静/动摩擦系数与弹性恢复系数：标注为仿真统一假设值（contact_source='assumed_sim_default'）。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from mobile_manipulator.scene.unified_shelf_scene import ShelfObjectSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
YCB_MANIFEST_PATH = _REPO_ROOT / 'mobile_manipulator' / 'assets' / 'ycb_manifest.json'
YCB_RAW_DIR = _REPO_ROOT / 'assets' / 'ycb' / 'raw'
YCB_PROCESSED_DIR = _REPO_ROOT / 'assets' / 'ycb' / 'processed'

YCB_GOOGLE_16K_BASE_URL = 'http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google'


@dataclass(frozen=True)
class YcbAssetSpec:
    """单个 YCB 真实扫描资产的规范定义（离线/建场元数据，严禁泄露给在线策略）。"""
    ycb_id: str                         # e.g. '005_tomato_soup_can'
    short_name: str                     # e.g. 'ycb_005_tomato_soup_can' (仿真刚体名)
    display_name: str                   # 英文/中文名称
    semantic_class: str                 # 粗语义类别：'can' | 'box' | 'bottle' | 'mug' | 'bowl'
    shape_category: str                 # 'A_cylindrical_can' | 'B_box' | 'C_shouldered_bottle' | 'D_concave_handled'
    grasp_role: str                     # 'target_candidate' | 'boundary_or_neighbor' | 'concave_hard' | 'occluder_neighbor'
    coarse_shape_proxy: str             # 'cylinder' | 'cuboid'（仅兼容旧代理对比，真实评测使用扫描网格）
    official_mass_kg: float             # Calli et al. 2015 官方秤测质量 (kg)
    collision_approximation: str        # Isaac Sim 4.5 PhysX 动态刚体碰撞模式：'convexHull' | 'convexDecomposition'
    inertia_mode: str                   # 'solid_mesh' | 'thin_shell'（碗/杯中空薄壳按面积加权，避免实心假惯量）
    stand_upright_from_flat: bool       # 原始 google_16k 躺放纸盒需立起 90°（自然货架站立姿态）
    align_thin_to_y: bool               # 非圆对称物体在 canonical yaw=0° 时将水平窄边对齐至局部 Y 轴（与内置 box 一致）
    static_friction: float = 0.80       # 假设接触参数（contact_source='assumed_sim_default'）
    dynamic_friction: float = 0.75
    restitution: float = 0.0
    fallback_size_xyz_m: tuple[float, float, float] = (0.07, 0.07, 0.10)  # 仅在未转换前占位，转换后由 manifest 覆盖
    notes: str = ''

    @property
    def archive_name(self) -> str:
        return f'{self.ycb_id}_google_16k.tgz'

    @property
    def source_url(self) -> str:
        return f'{YCB_GOOGLE_16K_BASE_URL}/{self.archive_name}'

    @property
    def processed_dir(self) -> Path:
        return YCB_PROCESSED_DIR / self.ycb_id

    @property
    def usd_path(self) -> Path:
        return self.processed_dir / f'{self.ycb_id}.usda'

    @property
    def geom_cache_path(self) -> Path:
        return self.processed_dir / f'{self.ycb_id}_geom.npz'


# 第一批 12 个 YCB 物体（覆盖 A/B/C/D 四类几何；8 个主可抓目标 + 1 个非凸把手杯 + 3 个真实邻物/边界/大型遮挡物）
YCB_FIRST_BATCH_SPECS: tuple[YcbAssetSpec, ...] = (
    # --- A 类：圆柱罐头 ---
    YcbAssetSpec(
        ycb_id='005_tomato_soup_can',
        short_name='ycb_005_tomato_soup_can',
        display_name='Tomato Soup Can (番茄汤罐头)',
        semantic_class='can',
        shape_category='A_cylindrical_can',
        grasp_role='target_candidate',
        coarse_shape_proxy='cylinder',
        official_mass_kg=0.349,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=False,
        fallback_size_xyz_m=(0.068, 0.068, 0.102),
        notes='标准圆柱罐头（Ø67.5×102mm），接近内置 can 尺寸，适合作为 YCB 基准可抓目标',
    ),
    YcbAssetSpec(
        ycb_id='007_tuna_fish_can',
        short_name='ycb_007_tuna_fish_can',
        display_name='Tuna Fish Can (金枪鱼矮罐头)',
        semantic_class='can',
        shape_category='A_cylindrical_can',
        grasp_role='boundary_or_neighbor',
        coarse_shape_proxy='cylinder',
        official_mass_kg=0.171,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=False,
        fallback_size_xyz_m=(0.085, 0.085, 0.034),
        notes='宽矮圆柱罐（Ø85.3×33.5mm），超 80mm 规划上限且逼近 88mm 物理开口极限；用于边界拒止验证或低矮邻物',
    ),
    YcbAssetSpec(
        ycb_id='002_master_chef_can',
        short_name='ycb_002_master_chef_can',
        display_name='Master Chef Coffee Can (大号咖啡罐)',
        semantic_class='can',
        shape_category='A_cylindrical_can',
        grasp_role='occluder_neighbor',
        coarse_shape_proxy='cylinder',
        official_mass_kg=0.414,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=False,
        fallback_size_xyz_m=(0.102, 0.102, 0.140),
        notes='大直径圆柱罐（Ø102.3×140.2mm > 88mm 最大开口），用作货架真实大型遮挡邻物（替代人工挡板）',
    ),
    # --- B 类：不同长宽高与厚度的纸盒及圆角方罐 ---
    YcbAssetSpec(
        ycb_id='004_sugar_box',
        short_name='ycb_004_sugar_box',
        display_name='Domino Sugar Box (白糖高纸盒)',
        semantic_class='box',
        shape_category='B_box',
        grasp_role='target_candidate',
        coarse_shape_proxy='cuboid',
        official_mass_kg=0.514,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.093, 0.048, 0.176),
        notes='窄高纸盒（厚 47.9×宽 93.3×高 176.0mm），窄边易抓而宽边超 80mm，强依赖朝向估计',
    ),
    YcbAssetSpec(
        ycb_id='008_pudding_box',
        short_name='ycb_008_pudding_box',
        display_name='Jell-O Pudding Box (布丁纸盒)',
        semantic_class='box',
        shape_category='B_box',
        grasp_role='target_candidate',
        coarse_shape_proxy='cuboid',
        official_mass_kg=0.187,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=True,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.113, 0.039, 0.090),
        notes='中等薄盒（立姿 112.7×38.9×89.7mm），原始扫描躺放，归一化为货架自然立姿',
    ),
    YcbAssetSpec(
        ycb_id='009_gelatin_box',
        short_name='ycb_009_gelatin_box',
        display_name='Jell-O Gelatin Box (果冻小纸盒)',
        semantic_class='box',
        shape_category='B_box',
        grasp_role='target_candidate',
        coarse_shape_proxy='cuboid',
        official_mass_kg=0.097,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=True,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.089, 0.030, 0.073),
        notes='紧凑小薄盒（立姿 89.1×30.1×72.9mm），质轻窄厚，适合检验低矮小目标抓取',
    ),
    YcbAssetSpec(
        ycb_id='010_potted_meat_can',
        short_name='ycb_010_potted_meat_can',
        display_name='Spam Potted Meat Can (圆角方罐头)',
        semantic_class='can',
        shape_category='B_box',
        grasp_role='target_candidate',
        coarse_shape_proxy='cuboid',
        official_mass_kg=0.370,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.102, 0.057, 0.084),
        notes='圆角长方罐（101.5×57.3×83.5mm），归属 can 类但非圆柱，天然检验圆柱类别先验失配现象',
    ),
    YcbAssetSpec(
        ycb_id='003_cracker_box',
        short_name='ycb_003_cracker_box',
        display_name='Cheez-It Cracker Box (高大饼干盒)',
        semantic_class='box',
        shape_category='B_box',
        grasp_role='target_candidate',
        coarse_shape_proxy='cuboid',
        official_mass_kg=0.411,
        collision_approximation='convexHull',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.164, 0.072, 0.213),
        notes='高大纸盒（163.9×71.8×213.4mm），窄边 71.8mm 逼近 80mm 上限且高度 213mm 压迫 350mm 货架顶板净空',
    ),
    # --- C 类：带瓶肩、窄颈、非均匀截面瓶体 ---
    YcbAssetSpec(
        ycb_id='006_mustard_bottle',
        short_name='ycb_006_mustard_bottle',
        display_name='Mustard Bottle (黄芥末扁瓶)',
        semantic_class='bottle',
        shape_category='C_shouldered_bottle',
        grasp_role='target_candidate',
        coarse_shape_proxy='cylinder',
        official_mass_kg=0.603,
        collision_approximation='convexDecomposition',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.096, 0.058, 0.191),
        notes='非对称扁椭圆带尖嘴瓶（95.9×58.2×191.3mm，603g），高度方向截面剧烈收窄，采用 convexDecomposition 保留瓶肩与瓶嘴',
    ),
    YcbAssetSpec(
        ycb_id='021_bleach_cleanser',
        short_name='ycb_021_bleach_cleanser',
        display_name='Bleach Cleanser Bottle (带凹槽高清洁剂瓶)',
        semantic_class='bottle',
        shape_category='C_shouldered_bottle',
        grasp_role='target_candidate',
        coarse_shape_proxy='cylinder',
        official_mass_kg=1.131,
        collision_approximation='convexDecomposition',
        inertia_mode='solid_mesh',
        stand_upright_from_flat=False,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.102, 0.068, 0.251),
        notes='超高较重带内凹握柄瓶（102.4×67.7×250.6mm，1.131kg），货架 350mm 净空压力与大质量防滑极限测试目标',
    ),
    # --- D 类：带把手、中空非凸及显著不规则物体 ---
    YcbAssetSpec(
        ycb_id='025_mug',
        short_name='ycb_025_mug',
        display_name='Mug (带把手马克杯)',
        semantic_class='mug',
        shape_category='D_concave_handled',
        grasp_role='concave_hard',
        coarse_shape_proxy='cylinder',
        official_mass_kg=0.118,
        collision_approximation='convexDecomposition',
        inertia_mode='thin_shell',
        stand_upright_from_flat=False,
        align_thin_to_y=True,
        fallback_size_xyz_m=(0.105, 0.093, 0.081),
        notes='非凸中空杯体+外伸环形把手（本体 Ø~80mm，含把手长 105mm），采用 convexDecomposition 保留杯腔与把手孔隙',
    ),
    YcbAssetSpec(
        ycb_id='024_bowl',
        short_name='ycb_024_bowl',
        display_name='Bowl (大口径中空碗)',
        semantic_class='bowl',
        shape_category='D_concave_handled',
        grasp_role='occluder_neighbor',
        coarse_shape_proxy='cylinder',
        official_mass_kg=0.147,
        collision_approximation='convexDecomposition',
        inertia_mode='thin_shell',
        stand_upright_from_flat=False,
        align_thin_to_y=False,
        fallback_size_xyz_m=(0.161, 0.161, 0.055),
        notes='宽口中空非凸碗（Ø161×55mm），常规居中包夹超宽，作为非凸邻物或边缘抓取难点对照',
    ),
)

_SPEC_BY_ID: dict[str, YcbAssetSpec] = {s.ycb_id: s for s in YCB_FIRST_BATCH_SPECS}
_SPEC_BY_NAME: dict[str, YcbAssetSpec] = {s.short_name: s for s in YCB_FIRST_BATCH_SPECS}

# 具备正常平行夹爪抓取潜力的第一批核心目标（8 个，覆盖圆柱罐、薄/中/高纸盒、圆角方罐、扁瓶、超高瓶）
YCB_GRASP_TARGET_IDS: tuple[str, ...] = (
    '005_tomato_soup_can',
    '004_sugar_box',
    '008_pudding_box',
    '009_gelatin_box',
    '010_potted_meat_can',
    '003_cracker_box',
    '006_mustard_bottle',
    '021_bleach_cleanser',
)


def get_ycb_spec(key: str) -> YcbAssetSpec:
    if key in _SPEC_BY_ID:
        return _SPEC_BY_ID[key]
    if key in _SPEC_BY_NAME:
        return _SPEC_BY_NAME[key]
    raise KeyError(f'Unknown YCB asset {key!r}; available: {sorted(_SPEC_BY_ID)}')


def load_ycb_manifest(path: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else YCB_MANIFEST_PATH
    if not p.exists():
        return {'schema_version': 'ycb_manifest_v1', 'assets': {}}
    return json.loads(p.read_text(encoding='utf-8'))


def build_ycb_shelf_object_specs(
    ycb_ids: tuple[str, ...] | None = None,
    *,
    manifest_path: Path | None = None,
    require_converted_usd: bool = True,
) -> tuple[ShelfObjectSpec, ...]:
    """将已转换的 YCB 资产组装为与 UnifiedShelfScene 兼容的 ShelfObjectSpec 元组。

    闲置物体均匀停放在机器人后方 x=-2.60 m 地面，100% 移出腕部相机视锥。
    """
    manifest = load_ycb_manifest(manifest_path)
    m_assets = manifest.get('assets', {})
    ids = tuple(ycb_ids) if ycb_ids is not None else tuple(s.ycb_id for s in YCB_FIRST_BATCH_SPECS)

    specs: list[ShelfObjectSpec] = []
    n = len(ids)
    for idx, yid in enumerate(ids):
        yspec = get_ycb_spec(yid)
        entry = m_assets.get(yid, {})
        size_xyz = tuple(float(v) for v in entry.get('canonical_size_xyz_m', yspec.fallback_size_xyz_m))
        usd_file = yspec.usd_path
        geom_file = yspec.geom_cache_path
        if require_converted_usd and not usd_file.exists():
            raise FileNotFoundError(
                f'Converted YCB USD missing for {yid}: {usd_file}. '
                f'Run launch/experiments/exp04_ycb_assets/prepare_ycb_assets.py first.'
            )
        park_y = -1.90 + (3.80 * idx / max(1, n - 1)) if n > 1 else 0.0
        park_z = 0.5 * size_xyz[2] + 0.004
        specs.append(
            ShelfObjectSpec(
                name=yspec.short_name,
                shape=yspec.coarse_shape_proxy,
                size=size_xyz,
                mass=float(yspec.official_mass_kg),
                color=(0.75, 0.75, 0.75),
                park_pos=(-3.05, round(park_y, 3), round(park_z, 4)),
                static_friction=float(yspec.static_friction),
                dynamic_friction=float(yspec.dynamic_friction),
                restitution=float(yspec.restitution),
                is_obstacle=(yspec.grasp_role == 'occluder_neighbor'),
                semantic_class=yspec.semantic_class,
                usd_path=str(usd_file) if usd_file.exists() else None,
                geom_cache_path=str(geom_file) if geom_file.exists() else None,
                asset_source=f'ycb:{yspec.ycb_id}',
            )
        )
    return tuple(specs)


def build_ycb_asset_slot_catalog():
    """返回可插拔的 YCB AssetSlotCatalog（与 rack_dev_scenarios.py 无缝兼容）。"""
    from mobile_manipulator.tasks.scenarios.rack_dev_scenarios import AssetSlotCatalog

    return AssetSlotCatalog(
        catalog_name='exp04_ycb_v01',
        role_to_object={
            'bottle_primary': ('ycb_006_mustard_bottle', 'bottle'),
            'bottle_alt': ('ycb_021_bleach_cleanser', 'bottle'),
            'can_primary': ('ycb_005_tomato_soup_can', 'can'),
            'can_alt': ('ycb_010_potted_meat_can', 'can'),
            'can_wide_occ': ('ycb_002_master_chef_can', 'can'),
            'can_low': ('ycb_007_tuna_fish_can', 'can'),
            'box_primary': ('ycb_008_pudding_box', 'box'),
            'box_alt': ('ycb_004_sugar_box', 'box'),
            'box_small': ('ycb_009_gelatin_box', 'box'),
            'box_tall_occ': ('ycb_003_cracker_box', 'box'),
            'mug_hard': ('ycb_025_mug', 'mug'),
            'bowl_occ': ('ycb_024_bowl', 'bowl'),
            # 兼容 v0.1 模板中的 barrier 槽位（用真实大罐头/高饼干盒替代人工挡板）
            'barrier_tall': ('ycb_003_cracker_box', 'box'),
            'barrier_wide': ('ycb_002_master_chef_can', 'can'),
        },
    )


# 便捷别名（惰性或按需构建；当资产尚未下载转换时不强抛错）
def _try_default_ycb_objects() -> tuple[ShelfObjectSpec, ...]:
    try:
        return build_ycb_shelf_object_specs(require_converted_usd=False)
    except Exception:
        return ()


YCB_DEFAULT_OBJECTS: tuple[ShelfObjectSpec, ...] = _try_default_ycb_objects()
