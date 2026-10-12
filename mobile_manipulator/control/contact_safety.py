"""主线程共享接触停止；不规划退离，不改变物理或 Common Action。"""
from copy import deepcopy
import math

from .arm_target import validate_arm_target
from mobile_manipulator.scene.contact_policy import ContactPolicy


class SafetyStopError(RuntimeError):
    """任务必须作为碰撞失败传播，不能视为普通运动完成或超时。"""
    failure_reason = 'COLLISION_FAILURE'


class OperationCancelledError(SafetyStopError):
    """人工取消或 Reset；本事件本身不表示实际危险碰撞。"""
    failure_reason = 'OPERATION_CANCELLED'


class ContactSafety:
    CLEAR_DWELL_S = .5
    def __init__(self, *, policy=None):
        self.policy = policy if policy is not None else ContactPolicy()
        self.generation = -1
        self.reset()

    def reset(self):
        self.generation += 1
        self.state = 'NORMAL'
        self.hold_q = None
        self.gripper_hold_q = None
        self.hold_target_updates = 0
        self.active_contacts = []
        self.last_collision_event = None
        self.stop_reason = None
        self.last_command = None
        self.events = []
        self.starts = {}
        self.sequence = 0
        self.manipulator_starts = 0
        self.clear_since = None
        self.observed_time = None
        self.command_epoch = 0

    def dangerous(self, row):
        return self.policy.evaluate(row.get('pair', ())).shared_stop

    def _event(self, event_name, **fields):
        row = dict(event=event_name, state=self.state, generation=self.generation)
        row.update(fields)
        self.events.append(row)
        self.events = self.events[-128:]
        return row

    def observe(self, snapshot, sim_time, actual_q, gripper_q, qd=None):
        """physics/update 后调用；首次停止只采样一次，持续接触不改写 Hold。"""
        previous_time = self.observed_time
        self.observed_time = float(sim_time)
        if previous_time is not None and (sim_time <= previous_time or sim_time - previous_time > .05):
            self.clear_since = None  # 中断或丢采样不能计入连续 contact-clear dwell。
        active = snapshot.get('active_contact_details', snapshot.get('active_pairs', []))
        self.active_contacts = deepcopy([r for r in active if self.dangerous(r)])
        recent = [r for r in snapshot.get('recent_events', [])
                  if r.get('sequence', 0) > self.sequence and self.dangerous(r)]
        counts = snapshot.get('contact_starts', {})
        # 角色策略的累计危险 starts 捕获同一步 FOUND/LOST 与有界 history 耗尽。
        self.starts = counts.copy()
        self.sequence = snapshot.get('event_sequence', self.sequence)
        manipulator_starts = snapshot.get('manipulator_contact_starts', self.manipulator_starts)
        missing_event = manipulator_starts > self.manipulator_starts
        self.manipulator_starts = manipulator_starts
        dangerous = (self.active_contacts or recent
                     or ([dict(category='unsafe_contact_event_without_details', pair=[])] if missing_event else []))
        if dangerous:
            self.clear_since = None
            if self.state == 'NORMAL':
                self.hold_q = validate_arm_target(list(actual_q))
                self.gripper_hold_q = float(gripper_q)
                if not math.isfinite(self.gripper_hold_q):
                    raise ValueError('non-finite gripper stop position')
                self.state = 'CONTACT_HOLD'
                self.command_epoch += 1
                self.hold_target_updates += 1
                self.stop_reason = 'unsafe_manipulator_contact'
                self.last_collision_event = self._event('COLLISION_STOP', sim_time=sim_time,
                    contacts=deepcopy(dangerous), actual_q=list(self.hold_q),
                    qd=list(qd) if qd is not None else None,
                    command_source=(self.last_command or {}).get('source', 'hold'),
                    gripper_hold_q=self.gripper_hold_q)
                return True
        elif self.state != 'NORMAL' and self.clear_since is None:
            self.clear_since = float(sim_time)
        return False

    def request_recovery(self, sim_time):
        if self.state == 'NORMAL':
            return True
        self.state = 'RECOVERY_PENDING'
        # 人工再次确认 + 连续新鲜无危险接触采样；绝不按一次 LOST 自动解锁。
        clear = (not self.active_contacts and self.clear_since is not None
                 and self.observed_time == float(sim_time)
                 and sim_time - self.clear_since >= self.CLEAR_DWELL_S)
        if clear:
            self.state = 'NORMAL'
            self.command_epoch += 1
            self._event('RECOVERY_CONFIRMED', sim_time=sim_time)
            self.hold_q = self.gripper_hold_q = None
        else:
            self._event('RECOVERY_PENDING', sim_time=sim_time, reason='contact_clear_dwell_required')
        return clear

    def require(self, source, kind='arm', requested=None):
        accepted = self.state == 'NORMAL'
        self.last_command = dict(accepted=accepted, source=source, kind=kind,
            requested=deepcopy(requested), generation=self.generation,
            reason=None if accepted else self.stop_reason, state=self.state)
        if not accepted:
            self._event('COMMAND_REJECTED', **self.last_command)
            raise SafetyStopError('COLLISION_FAILURE: '+str(self.stop_reason)+'; '+self.state)

    def check_operation(self, generation=None, command_epoch=None):
        if generation is not None and generation != self.generation:
            raise OperationCancelledError('OPERATION_CANCELLED: whole-scene reset')
        if self.state != 'NORMAL':
            raise SafetyStopError('COLLISION_FAILURE: operation interrupted by contact safety')
        if command_epoch is not None and command_epoch != self.command_epoch:
            raise OperationCancelledError('OPERATION_CANCELLED: command epoch changed')

    def cancel_operation(self, reason):
        self.command_epoch += 1
        self._event('OPERATION_CANCELLED', reason=reason)

    def arm_target(self, requested):
        return self.hold_q if self.state != 'NORMAL' else requested

    def gripper_target(self, requested):
        return self.gripper_hold_q if self.state != 'NORMAL' else requested

    def snapshot(self):
        return deepcopy(dict(state=self.state, active_unsafe_contacts=self.active_contacts,
            last_collision_event=self.last_collision_event, stop_reason=self.stop_reason,
            last_command=self.last_command, generation=self.generation,
            command_epoch=self.command_epoch, hold_q=self.hold_q,
            gripper_hold_q=self.gripper_hold_q, hold_target_updates=self.hold_target_updates,
            clear_since=self.clear_since, events=self.events))
