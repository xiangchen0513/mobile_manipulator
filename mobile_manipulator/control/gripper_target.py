"""Normalized opening commands. Only the selected driver owns an active target.

Followers remain entirely coupled by PhysX mimic. No PID, no vendor units.
"""
import math
from mobile_manipulator.config.gripper_control_cfg import GRIPPER_CONTROL_CFG
from mobile_manipulator.config.simulation_cfg import SIMULATION_CFG


def validate_gripper_target(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('gripper opening must be a number')
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError('gripper opening must be finite and within [0,1]')
    return float(value)


def opening_to_joint(value, cfg=GRIPPER_CONTROL_CFG):
    g = validate_gripper_target(value)
    return cfg.closed_joint_position + g*(cfg.open_joint_position-cfg.closed_joint_position)


class GripperTarget:
    """Main-thread-only position interface; drive enforces authored motion limits."""
    def __init__(self, robot, cfg=GRIPPER_CONTROL_CFG):
        self.robot, self.cfg = robot, cfg
        self.joint_ids, names = robot.find_joints([cfg.driver_joint_name], preserve_order=True)
        if names != [cfg.driver_joint_name]:
            raise ValueError('Gripper driver joint missing')
        limits = robot.root_physx_view.get_dof_limits()[0,self.joint_ids[0]].cpu().tolist()
        # Float32 endpoint representation only, not a clamp or enlarged motion range.
        if cfg.q_min < limits[0]-1e-6 or cfg.q_max > limits[1]+1e-6:
            raise ValueError('Configured gripper mapping exceeds runtime limits')
        self.opening = cfg.initial_opening
        self._applied_target = opening_to_joint(self.opening, cfg)
        self.safety = None

    def set_target(self, opening, *, source='gripper_command'):
        if self.safety is not None:
            self.safety.require(source, kind='gripper', requested=opening)
        self.opening = validate_gripper_target(opening)

    @property
    def joint_target(self):
        requested = opening_to_joint(self.opening, self.cfg)
        return self.safety.gripper_target(requested) if self.safety is not None else requested

    def apply(self, dt=SIMULATION_CFG.physics_dt_s):
        import torch
        target = self.joint_target
        speed = getattr(self.cfg, 'max_target_speed', None)
        if speed is not None and (self.safety is None or self.safety.state == 'NORMAL'):
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError('Gripper command timestep must be finite and positive')
            delta = max(-speed*dt, min(speed*dt, target-self._applied_target))
            target = self._applied_target + delta
        self._applied_target = target
        q = torch.tensor([[target]], device=self.robot.device)
        self.robot.set_joint_position_target(q, joint_ids=self.joint_ids)

    def reset(self):
        import torch
        self.opening = self.cfg.initial_opening
        self._applied_target = self.joint_target
        names = getattr(self.cfg, 'reset_joint_names', (self.cfg.driver_joint_name,))
        ids, resolved = self.robot.find_joints(list(names), preserve_order=True)
        if list(resolved) != list(names):
            raise ValueError('Gripper reset joints missing')
        q = torch.tensor([[self.joint_target]*len(ids)], device=self.robot.device)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
        self.apply()
