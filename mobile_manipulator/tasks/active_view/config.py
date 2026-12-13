"""RL-2 单一确定性实验；不改历史 scene preset/Home 配置。"""
from dataclasses import dataclass
import math
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.perception.rgbd import PerceptionConfig


def pose(yaw_deg=-4., wrist_deg=18.):
    q = list(ARM_CONTROL_CFG.initial_joint_pos)
    q[0], q[4] = math.radians(yaw_deg), math.radians(wrist_deg)
    return tuple(q)


@dataclass(frozen=True)
class ActiveViewConfig:
    scene: str = 'experiment1_table50'
    # Actual executed Home -> historical camera waypoint -> V0; no teleport.
    initial_waypoint: tuple = pose(wrist_deg=34.)
    views: tuple = (('V0', pose()), ('V1', pose(-16.)), ('V2', pose(8.)))
    speed_rad_s: float = .35
    tolerance_rad: float = .01
    stable_s: float = .2
    stable_velocity_rad_s: float = .02
    stable_range_rad: float = .002
    segment_timeout_s: float = 12.
    path_sample_rad: float = .01
    # Includes interpolation/tracking margin; finite samples aren't exact CCD.
    clearance_m: float = .03
    self_clearance_m: float = .005
    max_base_drift_m: float = .005
    max_object_drift_m: float = .003
    max_object_rotation_rad: float = .035
    perception: PerceptionConfig = PerceptionConfig(reference_roi=((.88, -.30, .48), (1.30, .30, .75)))


CONFIG = ActiveViewConfig()
