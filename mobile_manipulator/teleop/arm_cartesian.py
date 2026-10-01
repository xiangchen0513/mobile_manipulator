"""Manual arm-base XYZ jog -> existing absolute six-joint action path."""
import numpy as np
import torch
import json
from datetime import datetime
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.arm_kinematics import UrdfArmChain
from mobile_manipulator.control.arm_target import validate_arm_target, DEFAULT_ARM_TARGET_SPEED_RAD_S
from mobile_manipulator.teleop.module_log import module_log

ARM_KEYS = {'NUMPAD_8': (1, 0, 0), 'NUMPAD_2': (-1, 0, 0),
            'NUMPAD_4': (0, 1, 0), 'NUMPAD_6': (0, -1, 0),
            'NUMPAD_9': (0, 0, 1), 'NUMPAD_3': (0, 0, -1)}
ARM_HELP = """ARM CARTESIAN TELEOP
Num8 / Num2 : +X / -X
Num4 / Num6 : +Y / -Y
Num9 / Num3 : +Z / -Z
Num5        : Arm recover / hold (arm only)
Frame       : xarm_link_base
Orientation : hold
Num Lock    : ON required
R           : WHOLE SCENE RESET
"""


class ArmCartesianTeleop:
    def __init__(self, robot, joint_ids, command, urdf, *, speed_m_s=None):
        self.robot, self.ids, self.command = robot, joint_ids, command
        self.chain = UrdfArmChain(urdf)
        if tuple(robot.joint_names[i] for i in joint_ids) != ARM_CONTROL_CFG.joint_names:
            raise ValueError('Cartesian teleop arm joint order mismatch')
        self.limits = robot.root_physx_view.get_dof_limits()[0, joint_ids].cpu().numpy()
        self.speed = ARM_CONTROL_CFG.arm_cartesian_teleop_speed_m_s if speed_m_s is None else speed_m_s
        if not np.isfinite(self.speed) or self.speed <= 0:
            raise ValueError('Cartesian teleop speed must be finite and positive (m/s)')
        self.ik = DifferentialIKController(DifferentialIKControllerCfg(
            command_type='pose', use_relative_mode=False, ik_method='dls'), num_envs=1, device='cpu')
        self.held = set()
        self.recover_requested = False
        self.recover_down = False
        self.latch = None
        self.active = False
        self.events = []
        self.key_events = []
        self.jog_start = None
        self.contact_starts = {}
        self.out = urdf.parent / 'evidence/arm_cartesian_teleop' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.out.mkdir(parents=True)
        self.sync()
        self.initial = dict(q=self.actual_q().tolist(), position=self.position.tolist(),
                            orientation_xyzw=self.orientation.as_quat().tolist())
        self.save()

    def save(self):
        report = dict(status='NOT ACCEPTED; physical and regression evidence required',
                      mapping=ARM_KEYS, recover_key='NUMPAD_5', frame=self.chain.root_link,
                      speed_m_s=self.speed, initial=self.initial, events=self.events,
                      key_events=self.key_events, latch=self.latch)
        (self.out / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

    def actual_q(self):
        return self.robot.data.joint_pos[0, self.ids].detach().cpu().numpy().copy()

    def sync(self, *, clear_error=False):
        if self.jog_start is not None:
            p, r, _ = self.chain.fk_jacobian(self.actual_q())
            self.events.append(dict(reason='jog end', keys=self.jog_start['keys'],
                displacement_m=(p-self.jog_start['position']).tolist(),
                orientation_error_rad=float(np.linalg.norm((r*self.jog_start['orientation'].inv()).as_rotvec()))))
            self.jog_start = None
        self.held.clear()
        self.active = False
        self.position, self.orientation, _ = self.chain.fk_jacobian(self.actual_q())
        if clear_error:
            self.latch = None
            self.contact_starts = {}

    def hold(self, reason, *, error=None):
        q = self.actual_q()
        self.command.reset(q.tolist())
        self.sync(clear_error=error is None)
        self.latch = error
        self.robot.set_joint_position_target(torch.as_tensor(q, device=self.robot.device)[None, :],
                                             joint_ids=self.ids)
        row = dict(reason=reason, q=q.tolist(), ee_position=self.position.tolist())
        self.events.append(row)
        self.save()
        module_log('COLLISION' if error == 'collision' else 'ARM', reason)

    def key_event(self, key, kind, modifiers=0):
        if key in ARM_KEYS or key in ('NUMPAD_5', 'KEY_8', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'PAGE_UP', 'PAGE_DOWN', 'END', 'HOME', 'NUM_LOCK'):
            if kind in ('KEY_PRESS', 'KEY_RELEASE'):
                self.key_events.append(dict(key=key, kind=kind, modifiers=int(modifiers)))
        if key == 'NUMPAD_5':
            if kind == 'KEY_PRESS':
                self.recover_down = True
                self.recover_requested = True
                self.held.clear()
            elif kind == 'KEY_RELEASE':
                self.recover_down = False
            return True
        if key not in ARM_KEYS:
            return False
        if kind == 'KEY_RELEASE':
            self.held.discard(key)
        elif kind == 'KEY_PRESS' and not self.recover_down and not self.recover_requested and not self.latch:
            self.held.add(key)
        return True

    def step(self, dt, enabled):
        if self.recover_requested:
            self.recover_requested = False
            self.hold('ARM RECOVER / HOLD; current actual q retained')
            return
        # External/home/mission motion always owns the arm until completed.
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
            self.jog_start = dict(keys=sorted(self.held), position=p.copy(), orientation=rotation)
        velocity = np.sum([ARM_KEYS[k] for k in self.held], axis=0, dtype=float)
        velocity *= self.speed / max(1., np.linalg.norm(velocity))
        goal = self.position + velocity * dt
        try:
            # Reject accumulated unreachable/tracking requests before they grow.
            if np.linalg.norm(goal-p) > .01 or np.linalg.norm((self.orientation*rotation.inv()).as_rotvec()) > .05:
                raise ValueError('pose tracking error / unreachable request')
            command_goal = goal + self.command_position_offset
            command_rotation = self.command_orientation_offset * self.orientation
            quat = command_rotation.as_quat()
            self.ik.set_command(torch.tensor([[*command_goal, quat[3], *quat[:3]]], dtype=torch.float32))
            # Advance the accepted joint trajectory, as in the existing grasp
            # planner; actual pose remains the independent tracking guard.
            quat = model_r.as_quat()
            out = self.ik.compute(torch.tensor(model_p[None], dtype=torch.float32),
                torch.tensor([[quat[3], *quat[:3]]], dtype=torch.float32),
                torch.tensor(jac[None], dtype=torch.float32),
                torch.tensor(seed[None], dtype=torch.float32))[0].detach().cpu().numpy()
            validate_arm_target(out.tolist(), self.limits)
            if out.shape != (6,) or np.max(np.abs(out-q)) > .04:
                raise ValueError('abnormal IK joint step')
            if np.max(np.abs(out-np.asarray(self.command.command))) > .04:
                raise ValueError('abnormal command step')
        except (ValueError, RuntimeError) as exc:
            self.hold('ARM TELEOP IK REJECT: '+str(exc), error='ik')
            return
        self.position = goal
        bound = DEFAULT_ARM_TARGET_SPEED_RAD_S * dt
        out = seed + np.clip(out-seed, -bound, bound)
        validate_arm_target(out.tolist(), self.limits)
        self.command.reset(out.tolist())  # q_cmd[6], absolute rad; same backend.

    def observe_contact(self, observation):
        if observation is None:
            return
        snapshot = observation.snapshot()
        unsafe = ('arm_table', 'gripper_table', 'arm_occluder', 'gripper_occluder')
        new_categories = [c for c in unsafe if snapshot['contact_starts'].get(c, 0)
                          > self.contact_starts.get(c, 0)]
        self.contact_starts = snapshot['contact_starts'].copy()
        if not self.active:
            return
        pairs = [row for row in snapshot['active_pairs'] if row['category'] in unsafe]
        # A FIRST CONTACT followed by LOST in the same step must also stop.
        if not pairs and new_categories:
            pairs = [row for row in snapshot['unsafe_events'] if row['category'] in new_categories][-1:]
            if not pairs:
                pairs = [dict(category=c, pair='event examples exhausted') for c in new_categories]
        if pairs:
            self.hold('ARM TELEOP COLLISION STOP: '+str(pairs), error='collision')
            self.events[-1]['contact_pairs'] = pairs
            self.save()
