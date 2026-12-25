"""可达性先验与前筛统一入口（区分 4D 地图先验、给定站位臂展上界与静态工具 OBB 干涉）。

公共包不反向导入 launch/；第七批前筛以路径与原容差/假设索引，保留在 exp10_batch7 实验入口。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from mobile_manipulator.kinematics.chain import XARM6_COMFORT_LIMITS_DEG
from mobile_manipulator.kinematics.rm4d import ComfortRM4D, RM4DConfig, TableEnvelope50
from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleDependencyError,
    ModuleOption,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

DEFAULT_RM4D_PATH = MOBILE_MANIPULATOR_ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz'


def create_reachability_prior(prior_id: str, **kwargs: Any):
    """按稳定 ID 构造可达性先验（'none' 返回 None；'comfort_rm4d' 加载离线 4D 地图）。"""
    pid = str(prior_id).strip()
    if pid in ('none', 'disabled'):
        if kwargs:
            raise ModuleConfigError(f"Reachability prior 'none' accepts no parameters, got {sorted(kwargs.keys())}")
        return None
    if pid == 'comfort_rm4d':
        map_path = Path(kwargs.pop('map_path', DEFAULT_RM4D_PATH)).expanduser().resolve()
        if kwargs:
            raise ModuleConfigError(f"Unknown parameters for 'comfort_rm4d': {sorted(kwargs.keys())}")
        if not map_path.is_file():
            raise ModuleDependencyError(f"ComfortRM4D map file not found: {map_path}")
        rm4d = ComfortRM4D.load(map_path)
        h = hashlib.sha256()
        with map_path.open('rb') as fh:
            for chunk in iter(lambda: fh.read(65536), b''):
                h.update(chunk)
        rm4d.loaded_map_path = str(map_path)
        rm4d.loaded_map_sha256 = h.hexdigest()
        return rm4d
    raise ModuleConfigError(
        f"Unknown reachability prior {prior_id!r}; configurable options: ('none', 'comfort_rm4d')."
    )


REACHABILITY_CATEGORY = CategorySpec(
    category_id='reachability',
    order=6,
    title_zh='可达性与前筛',
    package_path='mobile_manipulator/kinematics/',
    summary_zh='离线 4D 舒适可操作度地图先验（ComfortRM4D）与第七批固定站位解析前筛索引。',
    switchable_via_config=True,
    options=(
        ModuleOption(
            option_id='comfort_rm4d',
            category_id='reachability',
            title_zh='ComfortRM4D 4D 舒适可达图先验',
            summary_zh='基于 XARM6_COMFORT_LIMITS_DEG 离线构建的 4D 可达与逆可达查询表，支持单站位候选排序/软筛与底盘热图查询。',
            impl_path='mobile_manipulator/kinematics/rm4d.py::ComfortRM4D',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='抓取中心、接近方向、底盘 (x, y, yaw) 网格',
            outputs_zh='舒适可达性评分 [0, 1]',
            env_deps_zh='基础环境（纯 NumPy）',
            weights_zh='generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz',
            limitations_zh='4 cm / 5° 离散网格；第二批实证仅排序召回优于硬阈值过滤；不含环境障碍碰撞',
            example_zh="create_reachability_prior('comfort_rm4d')",
        ),
        ModuleOption(
            option_id='batch7_analytical_reach_filter',
            category_id='reachability',
            title_zh='第七批固定站位解析臂展上界前筛（实验索引）',
            summary_zh='给定固定底盘位姿与完整法兰目标，按肩到腕解析臂展上界排除越界端点（+8 mm 容差）。',
            impl_path='launch/experiments/exp10_batch7/filter7.py::reach（仅索引，不从公共包导入）',
            availability='historical_experiment',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='法兰世界位姿 p、接近轴 z、当前底盘 (x, y, yaw)',
            outputs_zh='超出最大臂展毫米数 excess_mm（阈值 > 8 mm 拒绝）',
            env_deps_zh='基础环境（纯 NumPy + SciPy）',
            limitations_zh='仅适用固定底盘与完整 6D 法兰目标；换站位后须重算，不得据此永久删除抓姿',
            example_zh='python3 launch/experiments/exp10_batch7/filter7.py <out_dir>',
        ),
        ModuleOption(
            option_id='batch7_static_tool_obb_filter',
            category_id='reachability',
            title_zh='第七批静态结构与工具 OBB 干涉前筛（实验索引）',
            summary_zh='世界系掌部+D435 与双指 OBB 对已知轴对齐静态结构做 SAT 检查，拦截 G/P 深度干涉（< -10 mm）。',
            impl_path='launch/experiments/exp10_batch7/filter7.py::local（仅索引，不从公共包导入）',
            availability='historical_experiment',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='法兰位姿、回退距离、预开口/夹宽、轴对齐已知静态结构盒子列表',
            outputs_zh='G/P/straight/close 四阶段 SAT 有向间隙 (mm) 与最近碰撞对',
            env_deps_zh='基础环境（纯 NumPy）',
            limitations_zh='仅约束与本平台相同几何模型的轴对齐静态盒子，边界附近仍须独立审验，样本内保留率不可外推为普适无漏解',
            example_zh='python3 launch/experiments/exp10_batch7/filter7.py <out_dir>',
        ),
    ),
    notes_zh='当前站位不可达只标记当前底盘站位失败，严禁删除候选本体；RM4D 改造与站位优化暂不开展。',
)

__all__ = [
    'DEFAULT_RM4D_PATH',
    'ComfortRM4D',
    'RM4DConfig',
    'TableEnvelope50',
    'XARM6_COMFORT_LIMITS_DEG',
    'create_reachability_prior',
    'REACHABILITY_CATEGORY',
]
