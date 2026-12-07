"""Single source for nominal simulation command bounds, NOT real robot limits.

Future normalized policy u in [-1,1]^3 should scale per axis by axis_maxima.
No RL interface or real command-to-speed calibration is implemented here.
"""
from .yaml_loader import yaml_defaults
from dataclasses import dataclass
import math


@dataclass(frozen=True)
@yaml_defaults('base.yaml')
class BaseCommandLimits:
    """Body-frame per-axis bounds: vx/vy in m/s, wz in rad/s."""
    vx_max: float
    vy_max: float
    wz_max: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in self.axis_maxima):
            raise ValueError('Command limits must be finite and strictly positive')

    @property
    def axis_maxima(self):
        return (self.vx_max, self.vy_max, self.wz_max)

    @property
    def linear_speed_setting_max(self):
        return max(self.vx_max, self.vy_max)

    @property
    def yaw_speed_setting_max(self):
        return self.wz_max


BASE_COMMAND_LIMITS = BaseCommandLimits()
CONFIGURATION_SOURCE = 'mobile_manipulator/config/values/base.yaml'
