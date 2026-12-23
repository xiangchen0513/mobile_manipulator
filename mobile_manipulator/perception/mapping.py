"""局部环境建模、多视角融合与空间表达目录（第 3 类能力：局部建图与空间表达）。"""
from __future__ import annotations

from mobile_manipulator.modules.spec import CategorySpec, ModuleOption
from mobile_manipulator.perception.geometry_fit import (
    cluster_observed_obstacles,
    fit_single_view_geometry,
)
from mobile_manipulator.perception.multiview_fusion import (
    LocalOccupancyGrid3D,
    MultiViewSceneFusion,
    WorkspaceBEV25D,
)
from mobile_manipulator.perception.tsdf import (
    NumpyUniformTSDFVolume,
    build_tsdf_from_saved_views,
)
from mobile_manipulator.perception.unified_local_env import (
    SeparatedLocalOccupancyGrid3D,
    UnifiedLocalEnvironment,
)

MAPPING_CATEGORY = CategorySpec(
    category_id='mapping',
    order=3,
    title_zh='局部建图、多视角融合与空间表达（Local Mapping & Representation）',
    package_path='mobile_manipulator/perception/',
    summary_zh='显式区分“多视角融合器”（单一数据源）与“按需衍生空间表达”（全分辨率点云、四/五态体素栅格、40³ TSDF、2.5D BEV 与 cuRobo Cuboids）。',
    switchable_via_config=False,
    notes_zh='UnifiedLocalEnvironment 坚持单一数据源多表达视图，避免不同下游方法各自重复投影导致坐标漂移。',
    options=(
        ModuleOption(
            option_id='unified_local_env',
            category_id='mapping',
            title_zh='统一局部环境融合器（UnifiedLocalEnvironment，主用）',
            summary_zh='支持动态底盘位姿变化的多视角 RGB-D 融合器，同时保留全分辨率点云与五态体素栅格，可按需导出点云/TSDF/UsdCollisionValidator/cuRobo Cuboids。',
            impl_path='mobile_manipulator/perception/unified_local_env.py::UnifiedLocalEnvironment',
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
            impl_path='mobile_manipulator/perception/multiview_fusion.py::MultiViewSceneFusion',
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
            impl_path='mobile_manipulator/perception/geometry_fit.py::fit_single_view_geometry',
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
            impl_path='mobile_manipulator/perception/tsdf.py::NumpyUniformTSDFVolume',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='多视角深度图 + 内参 K + T_world_optical + 局部原点',
            outputs_zh='(1, 40, 40, 40) float32 TSDF 张量',
            env_deps_zh='基础 Python（NumPy；可选 Open3D 加速）',
        ),
        ModuleOption(
            option_id='stage1_multiview_estimator_legacy',
            category_id='mapping',
            title_zh='早期 M1 简单多视角质心估计器（历史遗留）',
            summary_zh='早期阶段保留的轻量点云多视角融合估计器，已由 MultiViewSceneFusion 与 UnifiedLocalEnvironment 替代。',
            impl_path='mobile_manipulator/perception/estimator.py',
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
    'UnifiedLocalEnvironment',
    'WorkspaceBEV25D',
    'build_tsdf_from_saved_views',
    'cluster_observed_obstacles',
    'fit_single_view_geometry',
]
