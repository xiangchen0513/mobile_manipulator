"""独立于仿真器的纯 NumPy 运动学与可达性先验模块（RM4D 等）。"""
from .rm4d import (
    RM4DConfig,
    TableEnvelope50,
    ComfortRM4D,
    XARM6_COMFORT_LIMITS_DEG,
)

__all__ = [
    'RM4DConfig',
    'TableEnvelope50',
    'ComfortRM4D',
    'XARM6_COMFORT_LIMITS_DEG',
]
