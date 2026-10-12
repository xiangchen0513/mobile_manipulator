"""Manual arm-base XYZ/RPY jog -> existing absolute six-joint action path."""
import numpy as np
import torch
import json
from datetime import datetime
from scipy.spatial.transform import Rotation
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.control.arm_target import validate_arm_target, DEFAULT_ARM_TARGET_SPEED_RAD_S
from mobile_manipulator.teleop.module_log import module_log
from mobile_manipulator.project_paths import GENERATED_DIR

ARM_KEYS = {'NUMPAD_8': (1, 0, 0), 'NUMPAD_2': (-1, 0, 0),
            'NUMPAD_4': (0, 1, 0), 'NUMPAD_6': (0, -1, 0),
            'NUMPAD_9': (0, 0, 1), 'NUMPAD_3': (0, 0, -1)}
RPY_KEYS = {'NUMPAD_8': (0, 1, 0), 'NUMPAD_2': (0, -1, 0),
            'NUMPAD_4': (0, 0, 1), 'NUMPAD_6': (0, 0, -1),
            'NUMPAD_9': (1, 0, 0), 'NUMPAD_3': (-1, 0, 0)}
GRIPPER_KEYS = {'NUMPAD_0': 0.0, 'NUMPAD_DEL': 1.0}
ARM_HELP = """ARM TELEOP (initial mode: XYZ)
S           : Switch XYZ / RPY (M retains Base control)
XYZ:
Num8 / Num2 : +X / -X
Num4 / Num6 : +Y / -Y
Num9 / Num3 : +Z / -Z
RPY (position hold):
Num8 / Num2 : +Pitch / -Pitch
Num4 / Num6 : +Yaw / -Yaw
Num9 / Num3 : +Roll / -Roll
Num5        : Arm recover / hold (arm only)
Num0        : Gripper close (g=0)
Num.        : Gripper open (g=1; NUMPAD_DEL)
Frame       : xarm_link_base
Num Lock    : ON recommended
R           : WHOLE SCENE RESET
"""


class ArmCartesianTeleop:
    def __init__(self, robot, joint_ids, command, urdf, *, speed_m_s=None,
                 angular_speed_rad_s=None, on_gripper_target=None, safety=None, on_recover=None):
        self.robot, self.ids, self.command = robot, joint_ids, command
        self.safety, self.on_recover = safety, on_recover
        self.chain = UrdfArmChain(urdf)
        if tuple(robot.joint_names[i] for i in joint_ids) != ARM_CONTROL_CFG.joint_names:
            raise ValueError('Cartesian teleop arm joint order mismatch')
        self.limits = robot.root_physx_view.get_dof_limits()[0, joint_ids].cpu().numpy()
        self.speed = ARM_CONTROL_CFG.arm_cartesian_teleop_speed_m_s if speed_m_s is None else speed_m_s
        if not np.isfinite(self.speed) or self.speed <= 0:
            raise ValueError('Cartesian teleop speed must be finite and positive (m/s)')
        self.angular_speed = (ARM_CONTROL_CFG.arm_cartesian_teleop_angular_speed_rad_s
                              if angular_speed_rad_s is None else angular_speed_rad_s)
        if not np.isfinite(self.angular_speed) or self.angular_speed <= 0:
            raise ValueError('Cartesian angular speed must be finite and positive (rad/s)')
        self.on_gripper_target = on_gripper_target
        self.mode = 'XYZ'
        self.mode_switch_requests = 0
        self.action_keys_down = set()
        self.ik = DifferentialIKController(DifferentialIKControllerCfg(
            command_type='pose', use_relative_mode=False, ik_method='dls'), num_envs=1, device=robot.device)
        self.held = set()
        self.recover_requested = False
        self.recover_down = False
        self.latch = None
        self.active = False
        self.events = []
        self.key_events = []
        self.jog_start = None
        self.contact_starts = {}
        self.out = GENERATED_DIR / 'evidence/arm_orientation_teleop' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.out.mkdir(parents=True)
        self.sync()
        self.initial = dict(q=self.actual_q().tolist(), position=self.position.tolist(),
                            orientation_xyzw=self.orientation.as_quat().tolist())
        self.save()

    def save(self):
        report = dict(status='NOT ACCEPTED; physical and regression evidence required',
                      mapping=dict(XYZ=ARM_KEYS, RPY=RPY_KEYS, gripper=GRIPPER_KEYS),
                      mode_key='S', mode=self.mode, recover_key='NUMPAD_5', frame=self.chain.root_link,
                      speed_m_s=self.speed, angular_speed_rad_s=self.angular_speed,
                      initial=self.initial, events=self.events,
                      key_events=self.key_events, latch=self.latch)
        (self.out / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

    def actual_q(self):
        return self.robot.data.joint_pos[0, self.ids].detach().cpu().numpy().copy()

    def sync(self, *, clear_error=False):
        if self.jog_start is not None:
            p, r, _ = self.chain.fk_jacobian(self.actual_q())
            self.events.append(dict(reason='jog end', keys=self.jog_start['keys'],
                mode=self.jog_start['mode'],
                displacement_m=(p-self.jog_start['position']).tolist(),
                orientation_delta_base_rad=(r*self.jog_start['orientation'].inv()).as_rotvec().tolist(),
                orientation_error_rad=float(np.linalg.norm((r*self.jog_start['orientation'].inv()).as_rotvec()))))
            self.jog_start = None
        self.held.clear()
        self.active = False
        self.position, self.orientation, _ = self.chain.fk_jacobian(self.actual_q())
        if clear_error:
            self.latch = None
            self.contact_starts = {}

    def hold(self, reason, *, error=None):
        if self.safety is not None and self.safety.state != 'NORMAL':
            self.sync()
            return
        q = self.actual_q()
        self.command.reset(q.tolist(), source='teleop_hold')
        self.sync(clear_error=error is None)
        self.latch = error
        self.robot.set_joint_position_target(torch.as_tensor(q, device=self.robot.device)[None, :],
                                             joint_ids=self.ids)
        row = dict(reason=reason, q=q.tolist(), ee_position=self.position.tolist())
        self.events.append(row)
        self.save()
        module_log('COLLISION' if error == 'collision' else 'ARM', reason)

    def key_event(self, key, kind, modifiers=0):
        if key in ARM_KEYS or key in GRIPPER_KEYS or key in ('S', 'NUMPAD_5', 'KEY_8', 'KEY_0', 'PERIOD', 'INSERT', 'DEL', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'PAGE_UP', 'PAGE_DOWN', 'END', 'HOME', 'NUM_LOCK'):
            if kind in ('KEY_PRESS', 'KEY_RELEASE'):
                self.key_events.append(dict(key=key, kind=kind, modifiers=int(modifiers)))
        if key in GRIPPER_KEYS or key in ('S', 'NUMPAD_5'):
            if kind == 'KEY_RELEASE':
                self.action_keys_down.discard(key)
            elif kind == 'KEY_PRESS':
                if key in self.action_keys_down:
                    return True
                self.action_keys_down.add(key)
            else:
                return True  # No CHAR/OS-repeat actions.
        if key in GRIPPER_KEYS:
            if kind == 'KEY_PRESS' and self.on_gripper_target is not None:
                self.on_gripper_target(GRIPPER_KEYS[key])  # Queue; no physics writes here.
            return True
        if key == 'S':
            if kind == 'KEY_PRESS' and not self.recover_down and not self.recover_requested:
                self.held.clear()
                self.mode_switch_requests += 1
            return True
        if key == 'NUMPAD_5':
            if kind == 'KEY_PRESS':
                self.recover_down = True
                self.recover_requested = True
                self.mode_switch_requests = 0
                self.held.clear()
            elif kind == 'KEY_RELEASE':
                self.recover_down = False
            return True
        if key not in ARM_KEYS:
            return False
        if kind == 'KEY_RELEASE':
            self.held.discard(key)
        elif kind == 'KEY_PRESS' and not self.recover_down and not self.recover_requested and not self.latch:
            if self.safety is not None:
                from mobile_manipulator.control.contact_safety import SafetyStopError
                try:
                    self.safety.require('keyboard_'+self.mode, requested=key)
                except SafetyStopError:
                    return True
            self.held.add(key)
        return True

    def step(self, dt, enabled):
        if self.recover_requested:
            self.recover_requested = False
            if self.on_recover is not None:
                self.on_recover()
                self.sync(clear_error=self.safety.state == 'NORMAL')
                self.events.append(dict(reason='ARM RECOVERY REQUEST', safety=self.safety.snapshot()))
                self.save()
            else:
                self.hold('ARM RECOVER / HOLD; current actual q retained')
            return
        if self.mode_switch_requests:
            self.mode_switch_requests -= 1
            self.sync()  # Preserve safety latch and accepted q command; no drive jump.
            self.mode = 'RPY' if self.mode == 'XYZ' else 'XYZ'
            self.events.append(dict(reason='mode switch', mode=self.mode,
                q=self.actual_q().tolist(), q_cmd=list(self.command.command),
                position=self.position.tolist(), orientation_xyzw=self.orientation.as_quat().tolist()))
            self.save()
            module_log('ARM', 'mode = '+self.mode)
            return
        # External/home/mission motion always owns the arm until completed.
        if self.safety is not None and self.safety.state != 'NORMAL':
            self.sync()
            return
        if not enabled or self.command.state == 'MOVING':
            self.sync()
            return
        if self.latch:
            self.sync()
            return
        if not self.held:
            if self.active:
                # Preserve the last accepted target rather than re-seeding the
                # drive with measured tracking/sag error on ordinary release.
                self.sync()
                self.events.append(dict(reason='Cartesian jog released; hold last accepted q',
                                        q=list(self.command.command)))
                self.save()
                module_log('ARM', 'Cartesian jog released; holding last accepted q')
            else:
                self.sync()
            return
        q = self.actual_q()
        p, rotation, _ = self.chain.fk_jacobian(q)
        seed = np.asarray(self.command.command)
        model_p, model_r, jac = self.chain.fk_jacobian(seed)
        if not self.active:
            self.position, self.orientation = p.copy(), rotation
            # Preserve the existing drive's settled command/actual offset.
            # Replacing it with actual pose would inject a gravity-sag jump
            # at jog entry (5.35 mm in the measured extended hold fixture).
            self.command_position_offset = model_p - p
            self.command_orientation_offset = model_r * rotation.inv()
            self.active = True
            self.jog_start = dict(keys=sorted(self.held), mode=self.mode,
                                 position=p.copy(), orientation=rotation)
        direction = np.sum([(ARM_KEYS if self.mode == 'XYZ' else RPY_KEYS)[k]
                            for k in self.held], axis=0, dtype=float)
        direction /= max(1., np.linalg.norm(direction))
        goal = self.position + direction * self.speed * dt if self.mode == 'XYZ' else self.position.copy()
        # SciPy Rotation uses xyzw; left composition rotates about arm-base axes.
        goal_rotation = (Rotation.from_rotvec(direction * self.angular_speed * dt) * self.orientation
                         if self.mode == 'RPY' else self.orientation)
        try:
            # Reject accumulated unreachable/tracking requests before they grow.
            if (np.linalg.norm(goal-p) > ARM_CONTROL_CFG.teleop_position_tracking_limit_m
                    or np.linalg.norm((goal_rotation*rotation.inv()).as_rotvec())
                    > ARM_CONTROL_CFG.teleop_orientation_tracking_limit_rad):
                raise ValueError('pose tracking error / unreachable request')
            command_goal = goal + self.command_position_offset
            # Rotate the captured sag offset along with the base-frame increment;
            # Delta * (offset * R) preserves the same requested rotation axes.
            command_rotation = (goal_rotation * self.orientation.inv()
                                * self.command_orientation_offset * self.orientation)
            quat = command_rotation.as_quat()
            self.ik.set_command(torch.tensor([[*command_goal, quat[3], *quat[:3]]], dtype=torch.float32,
                                             device=self.robot.device))
            # Advance the accepted joint trajectory, as in the existing grasp
            # planner; actual pose remains the independent tracking guard.
            quat = model_r.as_quat()
            out = self.ik.compute(torch.tensor(model_p[None], dtype=torch.float32, device=self.robot.device),
                torch.tensor([[quat[3], *quat[:3]]], dtype=torch.float32, device=self.robot.device),
                torch.tensor(jac[None], dtype=torch.float32, device=self.robot.device),
                torch.tensor(seed[None], dtype=torch.float32, device=self.robot.device))[0].detach().cpu().numpy()
            validate_arm_target(out.tolist(), self.limits)
            if out.shape != (6,) or np.max(np.abs(out-q)) > ARM_CONTROL_CFG.teleop_ik_joint_step_limit_rad:
                raise ValueError('abnormal IK joint step')
            if np.max(np.abs(out-np.asarray(self.command.command))) > ARM_CONTROL_CFG.teleop_ik_joint_step_limit_rad:
                raise ValueError('abnormal command step')
        except (ValueError, RuntimeError) as exc:
            self.hold('ARM TELEOP IK REJECT: '+str(exc), error='ik')
            return
        self.position = goal
        self.command_orientation_offset = command_rotation * goal_rotation.inv()
        self.orientation = goal_rotation
        bound = DEFAULT_ARM_TARGET_SPEED_RAD_S * dt
        out = seed + np.clip(out-seed, -bound, bound)
        validate_arm_target(out.tolist(), self.limits)
        self.command.reset(out.tolist(), source='keyboard_'+self.mode)  # q_cmd[6], absolute rad

    def observe_contact(self, observation):
        if self.safety is not None:
            return  # GUI Shared Safety observes independently of Teleop.active.
        if observation is None:
            return
        snapshot = observation.snapshot()
        previous = self.contact_starts.get('shared_stop', 0)
        starts = snapshot['manipulator_contact_starts']
        self.contact_starts = {'shared_stop': starts}
        if not self.active:
            return
        pairs = [row for row in snapshot['active_pairs'] if observation.policy.evaluate(row['pair']).shared_stop]
        # A FIRST CONTACT followed by LOST in the same step must also stop.
        if not pairs and starts > previous:
            pairs = [dict(category='unsafe_contact_event_without_details', pair=[])]
        if pairs:
            self.hold('ARM TELEOP COLLISION STOP: '+str(pairs), error='collision')
            self.events[-1]['contact_pairs'] = pairs
            self.save()
