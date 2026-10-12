"""Demo-only Carb key-state teleop; no robot/physics writes here.

API reference: local Isaac Lab devices/keyboard/se2_keyboard.py and Kit
omni.kit.ui_test/input.py (Isaac Sim 4.5). COMMA/PERIOD are physical key codes;
Shift comes from KeyboardEvent.modifiers, not uppercase text/CHAR events.
"""
import math
import carb.input
from mobile_manipulator.config import BASE_COMMAND_LIMITS, BaseCommandLimits
from mobile_manipulator.teleop.module_log import module_log

NORMAL = {'I': (1,0,0), 'COMMA': (-1,0,0), 'J': (0,0,1), 'L': (0,0,-1),
          'U': (1,0,1), 'O': (1,0,-1), 'M': (-1,0,-1), 'PERIOD': (-1,0,1)}
HOLONOMIC = {'I': (1,0,0), 'COMMA': (-1,0,0), 'J': (0,1,0), 'L': (0,-1,0),
             'U': (1,1,0), 'O': (1,-1,0), 'M': (-1,1,0), 'PERIOD': (-1,-1,0)}
SPEED_KEYS = {'Q': (1.1,1.1), 'Z': (.9,.9), 'W': (1.1,1), 'X': (.9,1),
              'E': (1,1.1), 'C': (1,.9)}
HELP = """
========================================================
Mobile Manipulator GUI Demo
teleop_twist_keyboard compatible controls
Moving around:             Holonomic mode (Shift):
      u    i    o                 U    I    O
      j    k    l                 J    K    L
      m    ,    .                 M    <    >
i / ,     : forward / backward
j / l     : yaw CCW / CW
u/o/m/.   : translation + yaw
J / L     : strafe left / right
U / O     : forward-left / forward-right
M / >     : backward-left / backward-right
I / <     : forward / backward (Shift)
k / K     : stop
q / z     : increase / decrease linear + yaw speed
w / x     : increase / decrease linear speed
e / c     : increase / decrease yaw speed
SPACE     : emergency/demo stop
R (or r)  : WHOLE SCENE RESET; speed settings retained
ESC       : left to Kit
Initial linear speed : 0.20 m/s
Initial yaw speed    : 0.40 rad/s
Planar base: body-frame [vx, vy, wz]
t / b vertical motion is intentionally unsupported.
KEY-STATE MODE: focus the GUI viewport, hold a movement key; release to stop.
Hold Shift BEFORE pressing movement; that mapping lasts until key release.
Latest movement key wins; release it to stop (no resumption of older keys).
Stop/reset/focus change/pause clears motion; release then press again to move.
Do not type in property/text fields while driving. Use mouse to adjust viewport.
========================================================
"""


def _key_name(key_input):
    """Accept physical Kit enums or string inputs (including Kit CHAR events)."""
    if isinstance(key_input, str):
        return key_input
    name = getattr(key_input, 'name', None)
    if isinstance(name, str):
        return name
    raise TypeError(f'Unsupported keyboard input type: {type(key_input).__name__}: {key_input!r}')


class DemoKeyboard:
    def __init__(self, linear_min=.02, yaw_min=.05, *, limits: BaseCommandLimits = BASE_COMMAND_LIMITS, debug_input=False,on_clear=None, arm_teleop=None, headless=False):
        self.arm_teleop = arm_teleop
        self.on_clear = on_clear
        self.limits = limits
        linear_max = limits.linear_speed_setting_max
        yaw_max = limits.yaw_speed_setting_max
        if not all(math.isfinite(v) and v > 0 for v in (linear_min, linear_max, yaw_min, yaw_max)):
            raise ValueError('Demo speed bounds must be finite and positive')
        if not linear_min <= .2 <= linear_max or not yaw_min <= .4 <= yaw_max:
            raise ValueError('Bounds must contain the initial 0.20 m/s and 0.40 rad/s')
        self.linear_min, self.linear_max = linear_min, linear_max
        self.yaw_min, self.yaw_max = yaw_min, yaw_max
        self.linear_speed, self.yaw_speed = .2, .4
        self.active_key = None
        self.direction = (0,0,0)
        self.enabled = False
        self.reset_requested = False
        self.event_count = 0
        self.debug_input = debug_input
        self.window = self.keyboard = self.input = None
        self.subscription = self.debug_subscription = None
        self.focus_subscription = self.close_subscription = None
        if headless:
            return  # 同一命令处理器供隔离测试使用；不伪装实体键盘验收。
        import omni.appwindow
        self.window = omni.appwindow.get_default_app_window()
        self.keyboard = self.window.get_keyboard()
        self.input = carb.input.acquire_input_interface()
        self.subscription = self.input.subscribe_to_keyboard_events(self.keyboard, self.on_event)
        self.debug_subscription = None
        if debug_input:
            self.debug_subscription = self.input.subscribe_to_input_events(
                self.observe_input, device=self.keyboard, order=-100000)
        # Clear on either focus transition; do not rely on platform payload naming.
        self.focus_subscription = self.window.get_window_focus_event_stream().create_subscription_to_pop(
            lambda event: self.clear_all())
        self.close_subscription = self.window.get_window_close_event_stream().create_subscription_to_pop(
            lambda event: self.clear_all())

    def observe_input(self, event, *args):
        if event.deviceType == carb.input.DeviceType.KEYBOARD:
            self.print_input(event.event, 'early-observer')
        return True

    def print_input(self, event, route):
        key = _key_name(event.input)
        action = {'Q':'BOTH_SPEED_UP','Z':'BOTH_SPEED_DOWN','W':'LINEAR_SPEED_UP',
                  'X':'LINEAR_SPEED_DOWN','E':'YAW_SPEED_UP','C':'YAW_SPEED_DOWN'}.get(key, 'OTHER')
        print(f'INPUT {route} {event.type.name} raw={event.input!r} name={key} '
              f'modifiers={event.modifiers} normalized={key} action={action}', flush=True)

    def clear(self):
        self.active_key = None
        self.direction = (0,0,0)
        if self.on_clear is not None:
            self.on_clear()

    def clear_all(self):
        self.clear()
        if self.arm_teleop is not None:
            self.arm_teleop.held.clear()
            self.arm_teleop.recover_down = False
            self.arm_teleop.action_keys_down.clear()

    def command(self):
        if not self.enabled:
            return [0.,0.,0.]
        x,y,w = self.direction
        return [x*self.linear_speed, y*self.linear_speed, w*self.yaw_speed]

    def on_event(self, event, *args):
        if self.debug_input:
            self.print_input(event, "keyboard-subscriber")
        key = _key_name(event.input)
        kind = event.type
        if self.arm_teleop is not None and self.arm_teleop.key_event(key, kind.name, event.modifiers):
            return False
        if key == 'ESCAPE':
            return True  # Never consume Kit's escape handling.
        handled = key in NORMAL or key in SPEED_KEYS or key in ('K','SPACE','R','T','B')
        if not handled:
            return True
        self.event_count += 1
        if kind == carb.input.KeyboardEventType.KEY_RELEASE:
            if key == self.active_key:
                self.clear()
        elif kind == carb.input.KeyboardEventType.KEY_PRESS:
            if key in ('K','SPACE'):
                self.clear_all()
            elif key == 'R':
                self.clear_all()
                self.reset_requested = True
            elif key in SPEED_KEYS:
                a,b = SPEED_KEYS[key]
                self.linear_speed = min(self.linear_max, max(self.linear_min, self.linear_speed*a))
                self.yaw_speed = min(self.yaw_max, max(self.yaw_min, self.yaw_speed*b))
                module_log('BASE',f'Speed updated:\nlinear = {self.linear_speed:.3f} m/s\n'
                           f'yaw    = {self.yaw_speed:.3f} rad/s')
                for name, factor, value, low, high, unit in (
                    ('linear', a, self.linear_speed, self.linear_min, self.linear_max, 'm/s'),
                    ('yaw', b, self.yaw_speed, self.yaw_min, self.yaw_max, 'rad/s')):
                    if factor > 1 and value == high:
                        module_log('BASE',f'{name} speed at maximum: {value:.3f} {unit}')
                    elif factor < 1 and value == low:
                        module_log('BASE',f'{name} speed at minimum: {value:.3f} {unit}')
            elif key in NORMAL and self.enabled:
                blocked = carb.input.KEYBOARD_MODIFIER_FLAG_CONTROL | carb.input.KEYBOARD_MODIFIER_FLAG_ALT
                if not event.modifiers & blocked:
                    shifted = bool(event.modifiers & carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT)
                    self.active_key = key
                    self.direction = (HOLONOMIC if shifted else NORMAL)[key]
            # t/b are intentionally ignored; KEY_REPEAT never re-arms cleared motion.
        return False  # Consume demo keys (especially SPACE); leave other Kit controls alone.

    def close(self):
        self.clear_all()
        self.enabled = False
        if self.input is not None:
            self.input.unsubscribe_to_keyboard_events(self.keyboard, self.subscription)
        if self.debug_subscription is not None:
            self.input.unsubscribe_to_input_events(self.debug_subscription)
        self.focus_subscription = self.close_subscription = None
