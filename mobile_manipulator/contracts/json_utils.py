"""通用轻量 JSON 序列化辅助工具（独立职责模块，替代旧任务脚本中的 `_jsonable` 借用）。"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np


def to_jsonable(value: Any) -> Any:
    """递归将 NumPy 标量/数组、Path、dataclass、tuple/set 转为标准 JSON 可序列化对象。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    return value


__all__ = ['to_jsonable']
