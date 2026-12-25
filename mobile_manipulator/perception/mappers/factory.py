"""15B 多后端三维体素 ESDF 建图器统一工厂（支持配置切换，缺依赖显式报错）。"""
from __future__ import annotations

from typing import Any

from mobile_manipulator.modules.spec import ModuleConfigError
from mobile_manipulator.perception.mappers.curobo_mapper import CuRoboV2VolumetricMapper
from mobile_manipulator.perception.mappers.nvblox_mapper import NvbloxTorchVolumetricMapper


def create_volumetric_mapper(method_id: str, **kwargs: Any):
    """按唯一方法 ID 构造三维体素 ESDF 建图器（无静默回退）。"""
    mid = str(method_id).strip()
    if mid == 'curobo_v2_mapper':
        return CuRoboV2VolumetricMapper(**kwargs)
    if mid == 'nvblox_torch_mapper':
        return NvbloxTorchVolumetricMapper(**kwargs)
    raise ModuleConfigError(
        f'Unknown volumetric mapper method_id={method_id!r}. '
        "Valid options: ['curobo_v2_mapper', 'nvblox_torch_mapper']"
    )


__all__ = ['create_volumetric_mapper']
