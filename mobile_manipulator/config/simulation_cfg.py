"""Standalone project defaults; PhysX/renderer internals remain framework defaults."""
from dataclasses import dataclass
import math
import re


def validate_device(device: str) -> str:
    """Accept Isaac Lab's device syntax without remapping GPU indices."""
    if not isinstance(device, str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) is None:
        raise ValueError('device must be cpu, cuda, or cuda:N (N >= 0)')
    return device


@dataclass(frozen=True)
class ProjectSimulationCfg:
    device: str = 'cpu'  # Preserve the historical standalone default.
    physics_dt_s: float = 1 / 120
    rendering_mode: str = 'performance'

    def __post_init__(self):
        validate_device(self.device)
        if not math.isfinite(self.physics_dt_s) or self.physics_dt_s <= 0:
            raise ValueError('physics_dt_s must be finite and positive')


SIMULATION_CFG = ProjectSimulationCfg()
