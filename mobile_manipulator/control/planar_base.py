"""Nominal ideal planar velocity controller; no wheel model or real-base calibration."""
from dataclasses import dataclass
import math
import torch
from isaaclab.utils.math import quat_apply_yaw


@dataclass(frozen=True)
class PlanarBaseControllerCfg:
    """Optional simulation safety limits, NOT measured real vehicle limits."""
    max_vx: float | None = None
    max_vy: float | None = None
    max_wz: float | None = None

    def __post_init__(self):
        for value in (self.max_vx, self.max_vy, self.max_wz):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError('Safety limits must be finite positive values or None')


class PlanarBaseController:
    """Set root COM vx/vy/wz before each physics step, preserving vz/wx/wy.

    Commands are [vx forward, vy left, wz CCW] in m/s, m/s, rad/s.
    The body frame is projected onto the horizontal plane (yaw only).
    PhysX contact subsequently changes the velocity: this is not feedback tracking
    or a guarantee that post-solver actual velocity equals the requested target.
    Call robot.update(dt) after sim.step() so the next command uses fresh state.
    """

    def __init__(self, robot, cfg: PlanarBaseControllerCfg | None = None):
        self.robot = robot
        self.cfg = cfg or PlanarBaseControllerCfg()

    def compute(self, command_body):
        """Return (clamped body command, full world velocity); does not write physics."""
        velocity = self.robot.data.root_vel_w.clone()
        command = torch.as_tensor(command_body, device=velocity.device, dtype=velocity.dtype)
        if command.shape == (3,):
            command = command.expand(velocity.shape[0], 3)
        if command.shape != (velocity.shape[0], 3) or not torch.isfinite(command).all():
            raise ValueError('Command must be finite and have shape (3,) or (num_instances, 3)')
        command = command.clone()
        for i, limit in enumerate((self.cfg.max_vx, self.cfg.max_vy, self.cfg.max_wz)):
            if limit is not None:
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
