"""Nominal ideal planar velocity controller; no wheel model or real-base calibration."""
from dataclasses import dataclass
import torch
from isaaclab.utils.math import quat_apply_yaw
from mobile_manipulator.config import BASE_COMMAND_LIMITS, BaseCommandLimits


@dataclass(frozen=True, init=False)
class PlanarBaseControllerCfg(BaseCommandLimits):
    """Legacy keyword adapter for historical diagnostics; prefer BaseCommandLimits.

    Omitted old max_v* arguments now use the shared nominal bounds, not unlimited.
    Explicit diagnostic/test overrides remain independent of production defaults.
    """
    def __init__(self, max_vx=None, max_vy=None, max_wz=None):
        super().__init__(*(default if value is None else value for value, default in
                           zip((max_vx, max_vy, max_wz), BASE_COMMAND_LIMITS.axis_maxima)))


class PlanarBaseController:
    """Set root COM vx/vy/wz before each physics step, preserving vz/wx/wy.

    Commands are [vx forward, vy left, wz CCW] in m/s, m/s, rad/s.
    The body frame is projected onto the horizontal plane (yaw only).
    PhysX contact subsequently changes the velocity: this is not feedback tracking
    or a guarantee that post-solver actual velocity equals the requested target.
    Call robot.update(dt) after sim.step() so the next command uses fresh state.
    """

    def __init__(self, robot, cfg: BaseCommandLimits = BASE_COMMAND_LIMITS):
        self.robot = robot
        self.cfg = cfg

    def compute(self, command_body):
        """Return (clamped body command, full world velocity); does not write physics."""
        velocity = self.robot.data.root_vel_w.clone()
        command = torch.as_tensor(command_body, device=velocity.device, dtype=velocity.dtype)
        if command.shape == (3,):
            command = command.expand(velocity.shape[0], 3)
        if command.shape != (velocity.shape[0], 3) or not torch.isfinite(command).all():
            raise ValueError('Command must be finite and have shape (3,) or (num_instances, 3)')
        command = command.clone()
        for i, limit in enumerate(self.cfg.axis_maxima):
            command[:, i].clamp_(-limit, limit)
        planar = torch.zeros_like(command)
        planar[:, :2] = command[:, :2]
        world = quat_apply_yaw(self.robot.data.root_quat_w, planar)
        velocity[:, :2] = world[:, :2]
        velocity[:, 5] = command[:, 2]
        # Entries 2,3,4 remain EXACTLY the current PhysX vz,wx,wy.
        return command, velocity

    def apply(self, command_body):
        """Compute and write using Isaac Lab Articulation; return targets for logging."""
        command, velocity = self.compute(command_body)
        self.robot.write_root_velocity_to_sim(velocity)
        return command, velocity
