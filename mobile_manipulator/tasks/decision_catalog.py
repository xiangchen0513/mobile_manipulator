"""主动观测、移动操作基线与高层决策目录（第 11 类能力：主动观测、底盘协调与高层决策）。"""
from __future__ import annotations

from mobile_manipulator.modules.spec import CategorySpec, ModuleOption

DECISION_RL_CATEGORY = CategorySpec(
    category_id='decision_rl',
    order=11,
    title_zh='主动观测、底盘协调与高层决策（Active View & Decision / RL）',
    package_path='mobile_manipulator/tasks/ & mobile_manipulator/envs/',
    summary_zh='涵盖 M2D 移动操作基线（B1–B5）、主动补观与移动动作空间、Active-View Gym 环境，以及待研究的底盘站位/RL 预留位。',
    switchable_via_config=False,
    notes_zh='正式 B5 冻结基线与历史决策逻辑保持不变；底盘站位优化、信息增益驱动主动观测升级与高层 RL 训练不在本轮实施范围内。',
    options=(
        ModuleOption(
            option_id='mobile_baselines_b1_b5',
            category_id='decision_rl',
            title_zh='移动操作基线策略集（B1–B5，含冻结正式 B5）',
            summary_zh='包含固定位单视、随机/启发式补观、多视角+移动联合贪心基线（正式 B5 已冻结）。',
            impl_path='mobile_manipulator/tasks/mobile_baselines.py',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='仿真运行时、观测融合器、RM4D、抓取规划器',
            outputs_zh='回合级执行记录与多基线指标',
            env_deps_zh='env_isaaclab（完整运行）；基础 Python 可静态测试',
            limitations_zh='冻结正式 B5 禁止改动控制流与启发式权重。',
        ),
        ModuleOption(
            option_id='mobile_active_actions',
            category_id='decision_rl',
            title_zh='移动主动观测与抓取高层动作原语',
            summary_zh='定义统一底盘微调站位、腕部主动观测视点与触发抓取的高层动作集合。',
            impl_path='mobile_manipulator/tasks/mobile_active_actions.py',
            availability='standalone_only',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='当前任务帧与机器人状态',
            outputs_zh='标准化高层动作参数',
            env_deps_zh='基础 Python（动作定义）+ env_isaaclab（执行）',
        ),
        ModuleOption(
            option_id='active_view_rl_env',
            category_id='decision_rl',
            title_zh='Active-View 强化学习环境与奖励模块（早期接口）',
            summary_zh='Gymnasium 风格主动视点选择环境及 tasks/active_view/ 配置、观测与奖励定义。',
            impl_path='mobile_manipulator/envs/active_view_env.py & mobile_manipulator/tasks/active_view/',
            availability='standalone_only',
            verification_status='unverified',
            online_safe=True,
            inputs_zh='ActiveViewCfg + 仿真后端',
            outputs_zh='Gym (obs, reward, terminated, truncated, info)',
            env_deps_zh='env_isaaclab + gymnasium',
            limitations_zh='高层 RL 训练暂缓至感知/抓取/站位链路稳定后启动。',
        ),
        ModuleOption(
            option_id='base_stance_optimization_reserved',
            category_id='decision_rl',
            title_zh='受限环境反向构型采样与底盘站位优化（待研究预留）',
            summary_zh='结合双向/逆向可达性图与货架通道约束求解最优底盘站位的后续研究方向。',
            impl_path='docs/research/RESEARCH_QUESTIONS.md',
            availability='reserved_slot',
            verification_status='unverified',
            online_safe=True,
            inputs_zh='待定（目标抓姿集合 + 货架通道可行域 + 逆向可达图）',
            outputs_zh='最优候选底盘位姿 (x, y, yaw)',
            env_deps_zh='尚未实现',
            limitations_zh='本轮仅在目录中显式登记为尚未实现，不提前造空壳实现。',
        ),
    ),
)

__all__ = ['DECISION_RL_CATEGORY']
