"""Pure joint-command validation/generation; no simulator, feedback or acceptance."""
import math
from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG

# Compatibility export; the sole configured value lives in arm_control_cfg.py.
# Operator/debug command speed only; beta1 fixed stages do not use this value.
DEFAULT_ARM_TARGET_SPEED_RAD_S = ARM_CONTROL_CFG.development_motion_speed_rad_s
MIN_DURATION_S = .5


def finite_six(values):
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ValueError('q must contain exactly six angles')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('q must contain six finite numbers')
    return tuple(float(v) for v in values)


def validate_speed(speed, velocity_limits=None):
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('speed must be finite and positive')
    if velocity_limits is not None and speed >= min(velocity_limits):
        raise ValueError('speed must be below all runtime joint velocity limits')
    return float(speed)


def validate_arm_target(q, limits=None):
    q = finite_six(q)
    if limits is not None:
        for i, (value, (low, high)) in enumerate(zip(q, limits)):
            if not low <= value <= high:
                raise ValueError(f'joint_limit: joint{i+1} target={value} rad, limits=[{low}, {high}]')
    return q


def angles_to_rad(values, unit):
    q = finite_six(values)
    if unit not in ('rad', 'deg'):
        raise ValueError('unit must be rad or deg')
    return tuple(math.radians(v) for v in q) if unit == 'deg' else q


def compute_motion_duration(start, target, speed):
    validate_speed(speed)
    # Peak derivative of quintic time scaling is 1.875.
    return max(MIN_DURATION_S, 1.875*max(abs(b-a) for a,b in zip(start,target))/speed)


class ArmTargetState:
    """HOLD/MOVING command state. Caller owns thread and physics timestep.

    New targets start at the last command. Diagnostic-only start_actual preserves
    the standalone tool's measured-start path with a bounded initial offset.
    """
    def __init__(self, home):
        self.safety = None
        self.reset(home)

    def reset(self, home, *, source='arm_command'):
        if self.safety is not None:
            self.safety.require(source, requested=list(home))
        self.cancel(home)

    def cancel(self, hold):
        """执行层停止：丢弃整个旧轨迹；只由 Hold/Reset 使用。"""
        self.command = validate_arm_target(list(hold))
        self.target = self.command
        self.state = 'HOLD'
        self.steps = self.planned_steps = 0

    def move(self, target, dt, speed=DEFAULT_ARM_TARGET_SPEED_RAD_S, mode='linear', start_actual=None,
             *, source='arm_trajectory'):
        if self.safety is not None:
            self.safety.require(source, requested=list(target))
        self.target = validate_arm_target(list(target))
        self.speed = validate_speed(speed)
        if mode not in ('linear','step') or not math.isfinite(dt) or dt <= 0:
            raise ValueError('invalid motion mode or dt')
        self.start = self.command if start_actual is None else finite_six(list(start_actual))
        self.dt, self.mode = dt, mode
        duration = compute_motion_duration(self.start,self.target,speed) if mode=='linear' else dt
        self.planned_steps = math.ceil(duration/dt)
        self.steps = 0
        self.state = 'MOVING'

    def advance(self):
        if self.state == 'HOLD':
            return self.command
        self.steps += 1
        u = min(1.,self.steps/self.planned_steps)
        s = 10*u**3-15*u**4+6*u**5
        desired = self.target if self.mode=='step' else tuple(a+(b-a)*s for a,b in zip(self.start,self.target))
        bound = self.speed*self.dt
        self.command = desired if self.mode=='step' else tuple(
            a+max(-bound,min(bound,b-a)) for a,b in zip(self.command,desired))
        if self.steps >= self.planned_steps and max(abs(a-b) for a,b in zip(self.command,self.target)) <= 1e-12:
            self.command = self.target
            self.state = 'HOLD'
        return self.command
