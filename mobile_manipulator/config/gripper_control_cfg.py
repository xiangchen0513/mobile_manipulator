"""G1 functional surrogate: normalized opening and simulation engineering coupling."""
from .yaml_loader import yaml_defaults, positive_fields
from dataclasses import dataclass


@dataclass(frozen=True)
@yaml_defaults('gripper.yaml', section='legacy_g1', sections=('selection', 'legacy_g1', 'parallel'))
class GripperControlCfg:
    driver_joint_name: str = 'xarm_drive_joint'
    follower_joint_names: tuple[str, ...] = (
        'xarm_left_inner_knuckle_joint', 'xarm_right_inner_knuckle_joint',
        'xarm_right_outer_knuckle_joint', 'xarm_left_finger_joint', 'xarm_right_finger_joint',
    )
    q_min: float
    q_max: float
    action_min: float = 0.0
    action_max: float = 1.0
    closed_joint_position: float
    open_joint_position: float
    initial_opening: float
    # PhysX engineering settings; NOT measured real gripper stiffness/damping.
    mimic_natural_frequency: float
    mimic_damping_ratio: float

    def __post_init__(self):
        if not self.q_min < self.q_max:
            raise ValueError('q_min 必须小于 q_max')
        if not all(self.q_min <= q <= self.q_max for q in
                   (self.closed_joint_position, self.open_joint_position)):
            raise ValueError('closed_joint_position/open_joint_position 必须在关节范围内')
        if not self.closed_joint_position > self.open_joint_position:
            raise ValueError('legacy_g1 关闭角度必须大于打开角度')
        if not 0 <= self.initial_opening <= 1:
            raise ValueError('initial_opening 必须在 [0,1]；0 关闭，1 打开')
        positive_fields(self, 'mimic_natural_frequency', 'mimic_damping_ratio', allow_zero=True)


GRIPPER_CONTROL_CFG = GripperControlCfg()
