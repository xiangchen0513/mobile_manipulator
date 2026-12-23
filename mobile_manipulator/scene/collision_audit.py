"""碰撞几何与独立复核能力目录及统一访问入口。

明确区分：
- 后端内部碰撞模型（如 cuRobo 197 球模型，存在棱角欠包络风险）；
- 独立 15 轴 OBB SAT 全臂+厚指+闭合扫掠+持物复核（UsdCollisionValidator，绝不跳过）；
- 在线点云掌/指/闭合审计（check_adapted_grasp_online_collisions）；
- 仿真 120 Hz 分阶段接触审计（evaluation.contact_audit.PhaseContactAuditor）。
"""
from __future__ import annotations

from mobile_manipulator.contracts.grasp_types import HeldObjectSpec, ValidationResult
from mobile_manipulator.modules.spec import CategorySpec, ModuleOption
from mobile_manipulator.scene.collision_geometry import (
    UrdfBodyPoses,
    box_separation,
    collect_collision_geometry,
    pose_matrix,
    world_box,
)
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
    build_observed_box_shape,
    build_scene_collision_shapes,
    build_static_fixture_shapes,
    fast_box_separation,
    make_held_object_spec,
)

COLLISION_AUDIT_CATEGORY = CategorySpec(
    category_id='collision_audit',
    order=8,
    title_zh='碰撞建模与独立复核',
    package_path='mobile_manipulator/scene/',
    summary_zh='真实 USD 15 轴 OBB SAT 独立碰撞校验器、cuRobo 球模型边界、在线点云防碰撞检查与 120 Hz 接触审计。',
    switchable_via_config=False,
    options=(
        ModuleOption(
            option_id='usd_obb_sat_validator',
            category_id='collision_audit',
            title_zh='独立 15 轴 OBB SAT 碰撞校验器',
            summary_zh='基于 parallel_gripper_usd_colliders.json 离线缓存或实时 USD stage，校验全臂连杆、厚指动态开口、闭合扫掠腔与被抓物扫掠净空。',
            impl_path='mobile_manipulator/scene/usd_collision_validator.py::UsdCollisionValidator',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='关节轨迹航点、底盘位姿、静态+观测障碍 OBB、开口与持物代理',
            outputs_zh='ValidationResult（最小外部/自碰净空、最近碰撞对、失败原因）',
            env_deps_zh='基础环境（纯 NumPy + SciPy；离线缓存零 Isaac 依赖）',
            limitations_zh='离散关节步长采样（非连续 CCD），须保留既有放行阈值（预抓 5 mm、进近/抽出 3 mm）',
            example_zh='UsdCollisionValidator.from_observed_scene(static_shapes, obs_shapes)',
        ),
        ModuleOption(
            option_id='curobo_sphere_model',
            category_id='collision_audit',
            title_zh='cuRobo 197 球内部碰撞模型',
            summary_zh='从冻结 URDF 与 USD OBB 自动填充的内接球碰撞模型（含 D435 支架、动态平行指与 27 球 attached_object）。',
            impl_path='mobile_manipulator/planning/curobo/xarm6_model.py::build_curobo_robot_config_dict',
            availability='standalone_only',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='limit_mode、collision_sphere_buffer、动态 finger_gap / HeldObjectSpec',
            outputs_zh='cuRobo robot config dict 与动态球坐标张量',
            env_deps_zh='env_curobo（third_party/curobo + CUDA）',
            limitations_zh='存在棱角球欠包络风险（2A D01 反例已实证），绝不能替代独立 OBB 审计',
            example_zh="build_curobo_robot_config_dict(limit_mode='comfort', collision_sphere_buffer=0.002)",
        ),
        ModuleOption(
            option_id='online_gripper_target_audit',
            category_id='collision_audit',
            title_zh='在线夹爪-目标/闭合邻物点云审计',
            summary_zh='Stage 2 统一检查：掌部 OBB 碰目标、预开口双指提前撞目标、闭合扫掠腔夹邻物，并显式区分预期夹持接触。',
            impl_path='mobile_manipulator/grasping/interface.py::check_adapted_grasp_online_collisions',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='GraspPose6D、GraspObservationInput、allowed_flips',
            outputs_zh='包含 ok、allowed_flips、reject_reason 及各碰撞计数的字典',
            env_deps_zh='基础环境（纯 NumPy）',
            limitations_zh='仅覆盖已观测点云与估计 OBB，不替代完整轨迹级 OBB 校验',
            example_zh='check_adapted_grasp_online_collisions(grasp, obs)',
        ),
    ),
    notes_zh='任何规划器（含 cuRobo）输出轨迹必须经 UsdCollisionValidator 独立 15 轴 OBB 复核，缺失检查一律标为未验证；仿真 120 Hz 分阶段接触审计见 evaluation_viz::phase_contact_auditor。',
)

__all__ = [
    'HeldObjectSpec',
    'ValidationResult',
    'UrdfBodyPoses',
    'box_separation',
    'collect_collision_geometry',
    'pose_matrix',
    'world_box',
    'UsdCollisionValidator',
    'build_static_fixture_shapes',
    'build_observed_box_shape',
    'build_scene_collision_shapes',
    'make_held_object_spec',
    'fast_box_separation',
    '_fast_box_separation',
    'COLLISION_AUDIT_CATEGORY',
]
