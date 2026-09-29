"""Provisional tabletop40 base approach guard; this is not collision physics."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BaseTableSafetyCfg:
    table_front_edge_x: float = .90
    clearance_m: float = .12
    prediction_horizon_s: float = .15

    @property
    def safe_robot_front_x(self):
        return self.table_front_edge_x - self.clearance_m


class BaseTableSafetyGuard:
    """Clip only world +X approach velocity from a live robot AABB prediction."""
    def __init__(self, cfg=None):
        self.cfg = cfg or BaseTableSafetyCfg()
        self.last_reason = None

    def apply(self, body_command, yaw_rad, robot_front_x, footprint_radius):
        """Return (safe body command, diagnostic); input/output use [vx,vy,wz]."""
        vx, vy, wz = map(float, body_command)
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        world_x = c * vx - s * vy
        world_y = s * vx + c * vy
        h = self.cfg.prediction_horizon_s
        bound = self.cfg.safe_robot_front_x
        rotation_margin = max(0., footprint_radius * abs(wz) * h)
        yaw_blocked = robot_front_x + rotation_margin > bound and abs(wz) > 0
        if yaw_blocked:
            wz = 0.
            rotation_margin = 0.
        projected_front_x = robot_front_x + max(0., world_x) * h + rotation_margin
        forward_blocked = world_x > 0 and projected_front_x >= bound
        applied_world_x = 0. if forward_blocked else world_x
        reason = None
        if forward_blocked or yaw_blocked:
            reason = 'table_front_clearance'
        safe = (c * applied_world_x + s * world_y,
                -s * applied_world_x + c * world_y, wz)
        self.last_reason = reason
        return safe, dict(triggered=reason is not None, reason=reason,
                          robot_front_x=float(robot_front_x), safe_front_x=bound,
                          requested_world_vx=world_x, applied_world_vx=applied_world_x,
                          predicted_front_x=projected_front_x,
                          rotation_margin_m=rotation_margin)
