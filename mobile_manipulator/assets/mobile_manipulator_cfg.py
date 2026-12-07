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


def get_robot_cfg(gripper_type=None):
    """仅在创建 Articulation 前选择模型；旧常量和旧验收入口保持原值。"""
    from mobile_manipulator.config.gripper_cfg import get_gripper_cfg, resolve_gripper_type
    gripper_type = resolve_gripper_type(gripper_type)
    gripper = get_gripper_cfg(gripper_type)
    cfg = MOBILE_MANIPULATOR_CFG.copy()
    if gripper_type == 'parallel':
        asset = MOBILE_MANIPULATOR_ROOT / 'description/parallel_gripper.usda'
        if not asset.is_file():
            raise FileNotFoundError(f'Parallel gripper asset missing: {asset}')
        cfg.spawn.usd_path = str(asset)
        names = [gripper.driver_joint_name, *gripper.follower_joint_names]
        cfg.init_state.joint_pos = {**ARM_CONTROL_CFG.initial_joint_pos_dict,
                                    **{name: gripper.open_joint_position for name in names}}
        cfg.actuators['gripper_preserve'].joint_names_expr = names
    return cfg
