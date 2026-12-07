"""Standalone project defaults; PhysX/renderer internals remain framework defaults."""
from .yaml_loader import yaml_defaults
from dataclasses import dataclass
import math
import re


def validate_device(device: str) -> str:
    """Accept Isaac Lab's device syntax without remapping GPU indices."""
    if not isinstance(device, str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) is None:
        raise ValueError('device must be cpu, cuda, or cuda:N (N >= 0)')
    return device


@dataclass(frozen=True)
@yaml_defaults('simulation.yaml')
class ProjectSimulationCfg:
    device: str  # Preserve the historical standalone default.
    physics_dt_s: float
    rendering_mode: str

    def __post_init__(self):
        validate_device(self.device)
        if self.rendering_mode not in ('performance', 'balanced', 'quality', 'xr'):
            raise ValueError('rendering_mode 必须为 performance/balanced/quality/xr')
        if not math.isfinite(self.physics_dt_s) or self.physics_dt_s <= 0:
            raise ValueError('physics_dt_s must be finite and positive')


SIMULATION_CFG = ProjectSimulationCfg()
