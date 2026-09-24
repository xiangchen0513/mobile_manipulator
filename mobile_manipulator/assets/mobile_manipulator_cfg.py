"""Floating v0.2 asset; preserve alpha's imported implicit drives without PD tuning."""
from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARM_JOINT_NAMES = [f"xarm_joint{i}" for i in range(1, 7)]
GRIPPER_JOINT_NAMES = [
    "xarm_drive_joint", "xarm_left_finger_joint", "xarm_left_inner_knuckle_joint",
    "xarm_right_outer_knuckle_joint", "xarm_right_finger_joint", "xarm_right_inner_knuckle_joint",
]

MOBILE_MANIPULATOR_CFG = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=UsdFileCfg(
        usd_path=str(PROJECT_ROOT / "assets/mobile_manipulator_v02_collisionfix.usd"),
        # No articulation/rigid-body/drive overrides: retain floating root and acceleration drives.
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.03), rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={name: 0.0 for name in ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "xarm": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINT_NAMES, stiffness=None, damping=None,
            effort_limit_sim=None, velocity_limit_sim=None,
        ),
        # Only preserve existing behavior; not a new six-command gripper interface.
        "gripper_preserve": ImplicitActuatorCfg(
            joint_names_expr=GRIPPER_JOINT_NAMES, stiffness=None, damping=None,
            effort_limit_sim=None, velocity_limit_sim=None,
        ),
    },
)
