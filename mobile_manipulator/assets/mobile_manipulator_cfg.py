"""Floating v0.2 asset; preserve alpha's imported implicit drives without PD tuning."""
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from mobile_manipulator.config import ARM_CONTROL_CFG

ARM_JOINT_NAMES = list(ARM_CONTROL_CFG.joint_names)
GRIPPER_JOINT_NAMES = [
    "xarm_drive_joint", "xarm_left_finger_joint", "xarm_left_inner_knuckle_joint",
    "xarm_right_outer_knuckle_joint", "xarm_right_finger_joint", "xarm_right_inner_knuckle_joint",
]

MOBILE_MANIPULATOR_CFG = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=UsdFileCfg(
        usd_path=str(MOBILE_MANIPULATOR_ROOT / "assets/mobile_manipulator_v02_collisionfix.usd"),
        # No articulation/rigid-body/drive overrides: retain floating root and acceleration drives.
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.03), rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={**ARM_CONTROL_CFG.initial_joint_pos_dict,
                   **{name: 0.0 for name in GRIPPER_JOINT_NAMES}},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "xarm": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINT_NAMES,
            stiffness=ARM_CONTROL_CFG.stiffness, damping=ARM_CONTROL_CFG.damping,
            effort_limit_sim=ARM_CONTROL_CFG.effort_limit_sim,
            velocity_limit_sim=ARM_CONTROL_CFG.velocity_limit_sim,
        ),
        # Only preserve existing behavior; not a new six-command gripper interface.
        "gripper_preserve": ImplicitActuatorCfg(
            joint_names_expr=GRIPPER_JOINT_NAMES, stiffness=None, damping=None,
            effort_limit_sim=None, velocity_limit_sim=None,
        ),
    },
)
