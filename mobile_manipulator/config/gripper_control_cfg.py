"""G1 functional surrogate: normalized opening and simulation engineering coupling."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GripperControlCfg:
    driver_joint_name: str = 'xarm_drive_joint'
    follower_joint_names: tuple[str, ...] = (
        'xarm_left_inner_knuckle_joint', 'xarm_right_inner_knuckle_joint',
        'xarm_right_outer_knuckle_joint', 'xarm_left_finger_joint', 'xarm_right_finger_joint',
    )
    q_min: float = 0.0
    q_max: float = 0.85
    action_min: float = 0.0
    action_max: float = 1.0
    closed_joint_position: float = 0.85
    open_joint_position: float = 0.0
    initial_opening: float = 1.0
    # PhysX engineering settings; NOT measured real gripper stiffness/damping.
    mimic_natural_frequency: float = 400.0
    mimic_damping_ratio: float = 1.0


GRIPPER_CONTROL_CFG = GripperControlCfg()
