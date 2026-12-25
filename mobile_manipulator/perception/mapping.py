"""局部环境建模、多视角融合与空间表达目录（第 3 类能力：局部建图与空间表达）。"""
from __future__ import annotations

from mobile_manipulator.modules.spec import CategorySpec, ModuleOption
from mobile_manipulator.perception.geometry.geometry_fit import (
    cluster_observed_obstacles,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.fusion.multiview_fusion import (
    LocalOccupancyGrid3D,
    MultiViewSceneFusion,
    WorkspaceBEV25D,
)
from mobile_manipulator.perception.fusion.tsdf import (
    NumpyUniformTSDFVolume,
    build_tsdf_from_saved_views,
)
from mobile_manipulator.perception.mappers.esdf_grid import UniformESDFGrid
from mobile_manipulator.perception.mappers.factory import create_volumetric_mapper
from mobile_manipulator.perception.fusion.unified_local_env import (
    SeparatedLocalOccupancyGrid3D,
    UnifiedLocalEnvironment,
)

MAPPING_CATEGORY = CategorySpec(
    category_id='mapping',
    order=3,
    title_zh='局部建图、多视角融合与空间表达（Local Mapping & Representation）',
    package_path='mobile_manipulator/perception/',
    summary_zh='显式区分“多视角融合器”（单一数据源）与“按需衍生空间表达”（全分辨率点云、四/五态体素栅格、40³ TSDF、2.5D BEV 与 cuRobo Cuboids）。',
    switchable_via_config=True,
    notes_zh='配置切换适用于 curobo_v2_mapper 和 nvblox_torch_mapper。UnifiedLocalEnvironment 坚持单一数据源多表达视图，避免不同下游方法各自重复投影导致坐标漂移。',
    options=(
        ModuleOption(
            option_id='unified_local_env',
            category_id='mapping',
            title_zh='统一局部环境融合器（UnifiedLocalEnvironment，主用）',
            summary_zh='支持动态底盘位姿变化的多视角 RGB-D 融合器，同时保留全分辨率点云与五态体素栅格，可按需导出点云/TSDF/UsdCollisionValidator/cuRobo Cuboids。',
            impl_path='mobile_manipulator/perception/fusion/unified_local_env.py::UnifiedLocalEnvironment',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='多帧 RGB-D + 相机内外参 + 目标/障碍掩膜 + 每帧 base_pose_w + 已知静态结构',
            outputs_zh='UnifiedLocalEnvironment（可导出 GraspObservationInput / 点云 / 五态栅格 / TSDF / cuRobo cuboids）',
            env_deps_zh='基础 Python（NumPy / SciPy）',
        ),
        ModuleOption(
            option_id='multiview_scene_fusion',
            category_id='mapping',
            title_zh='M2C 双轨多视角融合器（MultiViewSceneFusion）',
            summary_zh='维护 50³ 四态局部占据栅格（10 mm）与 32×32 工作区 6 通道 2.5D BEV 地图，服务 M2C/M2D 观测回放与候选融合。',
            impl_path='mobile_manipulator/perception/fusion/multiview_fusion.py::MultiViewSceneFusion',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='单/多帧相机观测 + SegmentationResult + TaskFrame / BasePoseProvider',
            outputs_zh='LocalOccupancyGrid3D + WorkspaceBEV25D + 在线碰撞校验器',
            env_deps_zh='基础 Python（NumPy / SciPy）',
        ),
        ModuleOption(
            option_id='geometry_fit_online',
            category_id='mapping',
            title_zh='在线单/多视角目标几何拟合与障碍聚类',
            summary_zh='对在线目标点云做去噪、支撑面约束与圆柱/长方体拟合，并对非目标前景点云做连通聚类与 OBB 包围盒构造。',
            impl_path='mobile_manipulator/perception/geometry/geometry_fit.py::fit_single_view_geometry',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='在线 target_points_w / obstacle_points_w + camera_pos + floor_z_m + shape_family_hint',
            outputs_zh='SingleViewGeometryEstimate + 障碍物 OBB 列表',
            env_deps_zh='基础 Python（NumPy / SciPy）',
        ),
        ModuleOption(
            option_id='tsdf_uniform_40',
            category_id='mapping',
            title_zh='均匀 40³ TSDF 衍生表达（NumpyUniformTSDFVolume）',
            summary_zh='无 ROS / 可选 Open3D 的纯 NumPy TSDF 融合器（30 cm / 40³），与 VGN 官方体积定义对齐，并已解耦出 vgn 适配器。',
            impl_path='mobile_manipulator/perception/fusion/tsdf.py::NumpyUniformTSDFVolume',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='多视角深度图 + 内参 K + T_world_optical + 局部原点',
            outputs_zh='(1, 40, 40, 40) float32 TSDF 张量',
            env_deps_zh='基础 Python（NumPy；可选 Open3D 加速）',
        ),
        ModuleOption(
            option_id='curobo_v2_mapper',
            category_id='mapping',
            title_zh='cuRobo V2 原生块稀疏 TSDF/ESDF 建图器（15B 方案 B1）',
            summary_zh='直接调用项目内 third_party/curobo 原生 Mapper 融合多帧 RGB-D，输出统一契约 UniformESDFGrid（(nx,ny,nz) 轴序、单位 m、内负外正）并附带视锥未知掩膜。',
            impl_path='mobile_manipulator/perception/mappers/curobo_mapper.py::CuRoboV2VolumetricMapper',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='多帧 depth_m + K + T_world_optical + 可选 exclude_mask/valid_depth',
            outputs_zh='UniformESDFGrid（可直接转换并送入 cuRobo V2 MotionPlanner VoxelGrid 碰撞层）',
            env_deps_zh='env_curobo（PyTorch CUDA + 项目内 third_party/curobo）',
            limitations_zh='原生 ESDF 对未观测区做乐观外推，需配合 observed_mask 显式区分未知空间。',
        ),
        ModuleOption(
            option_id='nvblox_torch_mapper',
            category_id='mapping',
            title_zh='NVIDIA nvblox_torch TSDF/ESDF 建图器（15B 方案 B2）',
            summary_zh='在独立隔离环境调用 NVIDIA nvblox_torch 融合多帧深度与掩膜，按与 B1 完全一致的网格中心与轴序导出 UniformESDFGrid，原生保留未知哨兵掩膜。',
            impl_path='mobile_manipulator/perception/mappers/nvblox_mapper.py::NvbloxTorchVolumetricMapper',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='多帧 depth_m + K + T_world_optical + mask_frame',
            outputs_zh='UniformESDFGrid（跨环境无损 .npz + .meta.json 交换至规划端）',
            env_deps_zh='独立隔离环境 env_nvblox（nvblox_torch + PyTorch CUDA）',
            limitations_zh='需在与 env_curobo 隔离的独立环境中运行，通过标准化网格文件接入规划端。',
        ),
        ModuleOption(
            option_id='stage1_multiview_estimator_legacy',
            category_id='mapping',
            title_zh='早期 M1 简单多视角质心估计器（历史遗留）',
            summary_zh='早期阶段保留的轻量点云多视角融合估计器，已由 MultiViewSceneFusion 与 UnifiedLocalEnvironment 替代。',
            impl_path='mobile_manipulator/perception/fusion/estimator.py',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='历史 M1 观测帧',
            outputs_zh='粗略目标位置与包围盒估计',
            env_deps_zh='基础 Python（NumPy）',
            limitations_zh='仅作历史兼容保留，不推荐新实验使用。',
        ),
    ),
)

__all__ = [
    'LocalOccupancyGrid3D',
    'MAPPING_CATEGORY',
    'MultiViewSceneFusion',
    'NumpyUniformTSDFVolume',
    'SeparatedLocalOccupancyGrid3D',
    'UniformESDFGrid',
    'UnifiedLocalEnvironment',
    'WorkspaceBEV25D',
    'build_tsdf_from_saved_views',
    'cluster_observed_obstacles',
    'create_volumetric_mapper',
    'fit_single_view_geometry',
]
