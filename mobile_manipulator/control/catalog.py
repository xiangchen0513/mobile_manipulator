"""物理执行与低层控制目录（第 10 类能力：抓取执行与低层控制，冻结物理基线）。"""
from __future__ import annotations

from mobile_manipulator.modules.spec import CategorySpec, ModuleOption

EXECUTION_CONTROL_CATEGORY = CategorySpec(
    category_id='execution_control',
    order=10,
    title_zh='物理执行与低层控制（Execution & Low-Level Control）',
    package_path='mobile_manipulator/control/ & mobile_manipulator/sim/runtime.py',
    summary_zh='冻结的 Common Action 语义、PhysX 仿真运行时、6-DoF 抓取顺序执行器、底盘全向控制、机械臂/夹爪目标跟踪与碰撞安全监测。',
    switchable_via_config=False,
    notes_zh='本轮严禁修改冻结控制参数、sim/runtime.py、物理资产及前馈路线（第七批前馈验证已中止并封存，仅在目录索引报告）。',
    options=(
        ModuleOption(
            option_id='frozen_sim_runtime',
            category_id='execution_control',
            title_zh='冻结仿真运行时（UnifiedRuntime / Common Action）',
            summary_zh='封装 Isaac Sim / PhysX 步进、冻结底盘/机械臂/夹爪 PD 控制与碰撞监听；本轮保持字节级未修改。',
            impl_path='mobile_manipulator/sim/runtime.py::UnifiedRuntime',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='SceneCfg + 冻结机器人 USD + Common Action 指令',
            outputs_zh='传感器观测帧、机器人状态与 PhysX 接触事件',
            env_deps_zh='env_isaaclab（Isaac Sim 5.1 / PhysX）',
            limitations_zh='本轮未启动 Isaac Sim，已通过 SHA256 核验字节未变。',
        ),
        ModuleOption(
            option_id='grasp_executor_6dof_frozen',
            category_id='execution_control',
            title_zh='6-DoF 冻结抓取顺序执行器（execute_grasp_6dof）',
            summary_zh='执行 transit → pregrasp → approach → close → micro_lift → extract → hold 全阶段物理抓取与可选底盘微锁，已通过 AST 指纹锁死未改。',
            impl_path='mobile_manipulator/tasks/grasp_executor_6dof.py::execute_grasp_6dof',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='runtime + GraspPose6D + TrajectoryPlan + base_hold_pose_w',
            outputs_zh='GraspExecutionReport',
            env_deps_zh='env_isaaclab（Isaac Sim 5.1）',
            limitations_zh='本轮拆离了规划/IK/碰撞类后已核验三个执行函数 AST 哈希完全一致，尚未在 Isaac 中重跑真物理执行。',
        ),
        ModuleOption(
            option_id='low_level_controllers',
            category_id='execution_control',
            title_zh='底盘/机械臂/夹爪低层控制器与安全监测',
            summary_zh='包含 planar_base（全向底盘）、mobile_base_nav（底盘导航与避障校验）、arm_target（机械臂跟踪）、gripper_target（平行夹爪开合）与 contact_safety。',
            impl_path='mobile_manipulator/control/{planar_base,mobile_base_nav,arm_target,gripper_target,contact_safety}.py',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='低层目标指令与实时关节/位姿状态',
            outputs_zh='执行器控制量与安全票据/告警',
            env_deps_zh='基础 Python（控制逻辑）+ env_isaaclab（物理步进）',
        ),
        ModuleOption(
            option_id='batch7_feedforward_suspended',
            category_id='execution_control',
            title_zh='第七批前馈控制验证（已中止并封存，仅索引）',
            summary_zh='历史第七批动力学前馈排查与中止归档记录；按当前决议不恢复前馈路线。',
            impl_path='docs/research/experiments/exp10_batch7/',
            availability='historical_experiment',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='历史实验记录',
            outputs_zh='历史中止分析报告',
            env_deps_zh='无（仅研究档案索引）',
            limitations_zh='已明确中止，不作为可选执行控制器开放。',
        ),
    ),
)

__all__ = ['EXECUTION_CONTROL_CATEGORY']
