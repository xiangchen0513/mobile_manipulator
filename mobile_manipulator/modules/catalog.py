"""课题 12 大功能模块目录聚合器（轻量按需加载，不触发 Torch/cuRobo/Isaac/Matplotlib 导入）。

每类能力的 `CategorySpec` 由各对应能力包就近维护，本模块仅做统一聚合、一致性校验、查询与 Markdown 导出。
"""
from __future__ import annotations

import importlib
from typing import Iterable

from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleOption,
)

# (category_id, module_path, attr_name) — 严格按课题 12 大能力顺序排列
_CATEGORY_REGISTRY: tuple[tuple[str, str, str], ...] = (
    ('scene_io', 'mobile_manipulator.scene.inputs', 'SCENE_IO_CATEGORY'),
    ('segmentation', 'mobile_manipulator.perception.segmentation', 'SEGMENTATION_CATEGORY'),
    ('mapping', 'mobile_manipulator.perception.mapping', 'MAPPING_CATEGORY'),
    ('grasp_generation', 'mobile_manipulator.grasping.generators', 'GRASP_GENERATION_CATEGORY'),
    ('grasp_selection', 'mobile_manipulator.grasping.selection', 'GRASP_SELECTION_CATEGORY'),
    ('reachability', 'mobile_manipulator.kinematics.reachability', 'REACHABILITY_CATEGORY'),
    ('ik', 'mobile_manipulator.kinematics.ik', 'IK_CATEGORY'),
    ('collision_audit', 'mobile_manipulator.scene.collision_audit', 'COLLISION_AUDIT_CATEGORY'),
    ('grasp_planning', 'mobile_manipulator.planning.grasp_planners', 'GRASP_PLANNING_CATEGORY'),
    ('execution_control', 'mobile_manipulator.control.catalog', 'EXECUTION_CONTROL_CATEGORY'),
    ('decision_rl', 'mobile_manipulator.tasks.decision_catalog', 'DECISION_RL_CATEGORY'),
    ('evaluation_viz', 'mobile_manipulator.evaluation.catalog', 'EVALUATION_VIZ_CATEGORY'),
)

_CACHE: dict[str, CategorySpec] = {}


def _load_category(category_id: str) -> CategorySpec:
    if category_id in _CACHE:
        return _CACHE[category_id]
    for cid, mod_path, attr in _CATEGORY_REGISTRY:
        if cid == category_id:
            mod = importlib.import_module(mod_path)
            spec = getattr(mod, attr)
            if not isinstance(spec, CategorySpec):
                raise TypeError(f'{mod_path}.{attr} is not a CategorySpec')
            _CACHE[cid] = spec
            return spec
    valid = [cid for cid, _, _ in _CATEGORY_REGISTRY]
    raise ModuleConfigError(f'Unknown category_id={category_id!r}. Valid categories: {valid}')


def list_categories() -> list[CategorySpec]:
    """返回全部 12 大功能类别（按 order 升序），并校验 category_id 与 option_id 全局唯一。"""
    cats = [_load_category(cid) for cid, _, _ in _CATEGORY_REGISTRY]
    cats.sort(key=lambda c: c.order)
    seen_cats: set[str] = set()
    seen_opts: set[str] = set()
    for c in cats:
        if c.category_id in seen_cats:
            raise RuntimeError(f'Duplicate category_id detected across catalog: {c.category_id!r}')
        seen_cats.add(c.category_id)
        for opt in c.options:
            if opt.option_id in seen_opts:
                raise RuntimeError(f'Duplicate option_id detected across catalog: {opt.option_id!r}')
            seen_opts.add(opt.option_id)
    return cats


def get_category(category_id: str) -> CategorySpec:
    """按唯一 ID 获取单个功能类别。"""
    return _load_category(str(category_id).strip())


def list_options(
    *,
    category_id: str | None = None,
    availability: str | None = None,
    verification_status: str | None = None,
    online_safe: bool | None = None,
) -> list[ModuleOption]:
    """按类别、可用性、验证状态或在线安全性筛选模块实现清单。"""
    cats: Iterable[CategorySpec] = [get_category(category_id)] if category_id is not None else list_categories()
    out: list[ModuleOption] = []
    for c in cats:
        for opt in c.options:
            if availability is not None and opt.availability != availability:
                continue
            if verification_status is not None and opt.verification_status != verification_status:
                continue
            if online_safe is not None and opt.online_safe is not online_safe:
                continue
            out.append(opt)
    return out


def get_option(option_id: str) -> ModuleOption:
    """按全局唯一 option_id 查询单个模块/算法详情。"""
    oid = str(option_id).strip()
    for c in list_categories():
        for opt in c.options:
            if opt.option_id == oid:
                return opt
    raise ModuleConfigError(f'Unknown option_id={option_id!r}. Run `python3 -m mobile_manipulator.modules list` to inspect valid IDs.')


_AVAIL_ZH = {
    'configurable': '配置可切换',
    'standalone_only': '独立调用',
    'readonly_replay': '只读回放/缓存',
    'historical_experiment': '历史实验索引',
    'reserved_slot': '预留/待研究',
}

_VERIF_ZH = {
    'verified_base_env': '基础环境已实测',
    'verified_dedicated_env': '独立环境已实测',
    'verified_historical': '历史已验证(本轮核对接口)',
    'unverified': '未验证',
}


def render_catalog_markdown() -> str:
    """生成完整中文 Markdown 模块能力目录表（与代码内 CategorySpec 保持单一真实来源）。"""
    cats = list_categories()
    lines: list[str] = []
    lines.append('## 课题 12 大功能模块总览')
    lines.append('')
    lines.append('| 序号 | 类别 ID | 功能类别 | 所在包路径 | 配置统一切换 | 可选项数 |')
    lines.append('|---:|---|---|---|:---:|---:|')
    for c in cats:
        sw = '是' if c.switchable_via_config else '否（目录/独立接口）'
        lines.append(f'| {c.order} | `{c.category_id}` | {c.title_zh} | `{c.package_path}` | {sw} | {len(c.options)} |')
    lines.append('')

    for c in cats:
        lines.append(f'### {c.order}. {c.title_zh} (`{c.category_id}`)')
        lines.append('')
        lines.append(f'- **包路径**：`{c.package_path}`')
        lines.append(f'- **职责摘要**：{c.summary_zh}')
        if c.notes_zh:
            lines.append(f'- **边界说明**：{c.notes_zh}')
        lines.append('')
        lines.append('| 选项 ID | 名称 | 可用方式 | 验证状态 | 在线可用 | 环境/权重依赖 | 实现位置 |')
        lines.append('|---|---|---|---|:---:|---|---|')
        for opt in c.options:
            av = _AVAIL_ZH.get(opt.availability, opt.availability)
            vf = _VERIF_ZH.get(opt.verification_status, opt.verification_status)
            on = '是' if opt.online_safe else '否（对照/离线）'
            dep = opt.env_deps_zh if opt.weights_zh in ('', '无') else f'{opt.env_deps_zh}；权重：`{opt.weights_zh}`'
            lines.append(
                f'| `{opt.option_id}` | {opt.title_zh} | {av} | {vf} | {on} | {dep} | `{opt.impl_path}` |'
            )
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


__all__ = [
    'get_category',
    'get_option',
    'list_categories',
    'list_options',
    'render_catalog_markdown',
]
