"""多后端三维体素 ESDF 建图器统一工厂（显式消费场景/任务世界坐标工作区，缺依赖显式报错）。"""
from __future__ import annotations

import math
from typing import Any, Mapping

from mobile_manipulator.modules.spec import ModuleConfigError
from mobile_manipulator.perception.mappers.curobo_mapper import CuRoboV2VolumetricMapper
from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper
from mobile_manipulator.scene.shared.workspace import MappingWorkspaceSpec


def _coerce_workspace(workspace: MappingWorkspaceSpec | Mapping[str, Any]) -> MappingWorkspaceSpec:
    if isinstance(workspace, MappingWorkspaceSpec):
        return workspace
    if isinstance(workspace, Mapping):
        frame_id = str(workspace.get('frame_id', 'world'))
        center = workspace.get('grid_center_w')
        extent = workspace.get('extent_meters_xyz')
        if center is None or extent is None:
            raise ModuleConfigError(
                "workspace mapping must include 'grid_center_w' and 'extent_meters_xyz'."
            )
        return MappingWorkspaceSpec(
            grid_center_w=tuple(float(v) for v in center),
            extent_meters_xyz=tuple(float(v) for v in extent),
            frame_id=frame_id,
            source=str(workspace.get('source', 'explicit_mapping')),
            scene_id=workspace.get('scene_id'),
        )
    raise ModuleConfigError(
        f'workspace must be MappingWorkspaceSpec or mapping, got {type(workspace).__name__}.'
    )


def resolve_mapper_workspace_kwargs(
    method_id: str,
    *,
    workspace: MappingWorkspaceSpec | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """纯 CPU 解析并校验传递给建图器构造函数的最终参数（支持显式世界坐标工作区）。"""
    mid = str(method_id).strip()
    if mid not in ('curobo_v2_mapper', 'nvblox_torch_mapper'):
        raise ModuleConfigError(
            f'Unknown volumetric mapper method_id={method_id!r}. '
            "Valid options: ['curobo_v2_mapper', 'nvblox_torch_mapper']"
        )
    out = dict(kwargs)
    if workspace is not None:
        ws = _coerce_workspace(workspace)
        ws_kw = ws.to_mapper_kwargs()
        for key in ('grid_center_w', 'extent_meters_xyz'):
            if key in out and out[key] is not None:
                got = [float(v) for v in out[key]]
                if len(got) != 3 or not all(math.isfinite(v) for v in got):
                    raise ModuleConfigError(f'{mid}.{key} must be 3 finite floats, got {out[key]!r}.')
                if any(abs(a - b) > 1e-6 for a, b in zip(got, ws_kw[key])):
                    raise ModuleConfigError(
                        f'Conflicting {key} between explicit kwarg ({got}) and workspace ({ws_kw[key]}). '
                        'Pass either workspace or explicit grid_center_w/extent_meters_xyz, not conflicting values.'
                    )
            out[key] = ws_kw[key]
    return out


def create_volumetric_mapper(
    method_id: str,
    *,
    workspace: MappingWorkspaceSpec | Mapping[str, Any] | None = None,
    **kwargs: Any,
):
    """按唯一方法 ID 构造三维体素 ESDF 建图器（显式接收场景工作区，无静默回退）。"""
    resolved = resolve_mapper_workspace_kwargs(method_id, workspace=workspace, **kwargs)
    mid = str(method_id).strip()
    if mid == 'curobo_v2_mapper':
        return CuRoboV2VolumetricMapper(**resolved)
    return NvbloxTorchVolumetricMapper(**resolved)


__all__ = [
    'create_volumetric_mapper',
    'resolve_mapper_workspace_kwargs',
]
