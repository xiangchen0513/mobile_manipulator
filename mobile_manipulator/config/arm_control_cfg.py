"""xArm6 runtime defaults, without mounting geometry or mechanical limits.

None actuator settings inherit authored USD values through Isaac Lab. Do not
replace them with converted runtime gains: this is configuration, not retuning.
"""
from .yaml_loader import yaml_defaults, positive_fields
from dataclasses import dataclass
import math


@dataclass(frozen=True)
@yaml_defaults('arm.yaml')
class ArmControlCfg:
    joint_names: tuple[str, ...] = (
        'xarm_joint1', 'xarm_joint2', 'xarm_joint3',
        'xarm_joint4', 'xarm_joint5', 'xarm_joint6',
    )
    initial_joint_pos: tuple[float, ...]  # rad
    stiffness: float | None
    damping: float | None
    effort_limit_sim: float | None
    velocity_limit_sim: float | None
    # Development/operator command interpolation only; never Beta1 fixed stages.
    development_motion_speed_rad_s: float

    # Manual Cartesian jog only; not an RL/Common Action limit.
    arm_cartesian_teleop_speed_m_s: float
    arm_cartesian_teleop_angular_speed_rad_s: float
    # Existing teleop rejection thresholds; unchanged, not Common Action limits.
    teleop_position_tracking_limit_m: float
    teleop_orientation_tracking_limit_rad: float
    teleop_ik_joint_step_limit_rad: float

    def __post_init__(self):
        positive_fields(self, 'stiffness', 'damping', 'effort_limit_sim',
                        'velocity_limit_sim', allow_zero=True)
        if (len(self.joint_names) != 6 or len(set(self.joint_names)) != 6
                or len(self.initial_joint_pos) != 6
                or not all(math.isfinite(q) for q in self.initial_joint_pos)):
            raise ValueError('Expected six unique joint names and six finite positions in rad')
        if (not math.isfinite(self.development_motion_speed_rad_s)
                or self.development_motion_speed_rad_s <= 0):
            raise ValueError('Development command speed must be finite and positive')

        if not math.isfinite(self.arm_cartesian_teleop_speed_m_s) or self.arm_cartesian_teleop_speed_m_s <= 0:
            raise ValueError("Cartesian teleop speed must be finite and positive")
        if (not math.isfinite(self.arm_cartesian_teleop_angular_speed_rad_s)
                or self.arm_cartesian_teleop_angular_speed_rad_s <= 0):
            raise ValueError('Cartesian angular teleop speed must be finite and positive')
        if not all(math.isfinite(v) and v > 0 for v in (
                self.teleop_position_tracking_limit_m,
                self.teleop_orientation_tracking_limit_rad, self.teleop_ik_joint_step_limit_rad)):
            raise ValueError('Teleop rejection thresholds must be finite and positive')

    @property
    def initial_joint_pos_dict(self):
        return dict(zip(self.joint_names, self.initial_joint_pos))



ARM_CONTROL_CFG = ArmControlCfg()
ARM_CONFIGURATION_SOURCE = 'mobile_manipulator/config/values/arm.yaml'
