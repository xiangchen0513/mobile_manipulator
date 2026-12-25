"""进程内命令编排，复用现有控制器；不依赖 Isaac、GUI 或传输层。"""
from copy import deepcopy
import math

from mobile_manipulator.control.arm_target import validate_arm_target, validate_speed
from mobile_manipulator.control.gripper_target import validate_gripper_target

TERMINAL_FAILURE_COMMAND_STATUSES: frozenset[str] = frozenset({
    'stale',
    'superseded',
    'cancelled',
    'timed_out',
    'rejected',
    'safety_stopped',
    'missing_receipt',
})


def is_command_arrived(receipt: dict | None) -> bool:
    """严格到位判据：仅当 status=='succeeded' 且未出现 actual_at_target=False 时为到位。

    `target_generated` 仅表示插值目标生成完毕，绝不等价于实际反馈到位或执行成功。
    """
    if not isinstance(receipt, dict):
        return False
    if receipt.get('status') != 'succeeded':
        return False
    if 'actual_at_target' in receipt and receipt['actual_at_target'] is not True:
        return False
    return True


def is_command_terminal_failure(receipt: dict | None) -> tuple[bool, str]:
    """检查命令回执是否处于终止失败态或缺失态。"""
    if not isinstance(receipt, dict):
        return True, 'missing_receipt'
    status = receipt.get('status')
    if not isinstance(status, str) or not status:
        return True, 'missing_receipt'
    if status in TERMINAL_FAILURE_COMMAND_STATUSES:
        return True, status
    return False, status


class InProcessCommands:
    """由 SimulationRuntime 提供现有控制器、实际反馈和仿真时间。"""

    def _init_commands(self):
        self.base_command = [0., 0., 0.]
        self._command_sequence = 0
        self._commands = {}
        self._active_commands = {}

    def _new_command(self, kind, target, timeout_s=None, tolerance=None):
        if self._closed:
            raise RuntimeError('runtime closed')
        if self.settle_steps:
            raise RuntimeError('runtime settling; step until ready before submitting motion')
        if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError('timeout_s must be finite and positive (simulation seconds)')
        if tolerance is not None and (not math.isfinite(tolerance) or tolerance <= 0):
            raise ValueError('feedback tolerance must be finite and positive')
        self._command_sequence += 1
        row = dict(id=self._command_sequence, kind=kind, target=deepcopy(target),
                   status='accepted', reason=None, safety_ticket=self.safety_ticket(),
                   submitted_sim_s=self.steps*self.dt, timeout_s=timeout_s,
                   tolerance=tolerance, trajectory_complete=False, actual_at_target=None)
        self._commands[row['id']] = row
        # 保留有限历史；活动命令和最新请求不被淘汰。
        for key in list(self._commands)[:-128]:
            if key not in self._active_commands.values():
                del self._commands[key]
        return row

    def _activate(self, row):
        previous = self._active_commands.get(row['kind'])
        if previous is not None:
            self._commands[previous].update(status='superseded', reason='new_target')
        self._active_commands[row['kind']] = row['id']
        row['status'] = 'executing'
        return row['id']

    def submit_base_velocity(self, command):
        values = list(command)
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError('base requires finite body [vx, vy, wz], m/s,m/s,rad/s')
        row = self._new_command('base', values)
        # 正式 PlanarBaseController 仍负责限幅和安全过滤，不改物理控制规则。
        self.base_command = values
        return self._activate(row)

    def submit_arm_target(self, q, *, speed=None, tolerance_rad=None, timeout_s=None, ticket=None):
        from mobile_manipulator.control.arm_target import DEFAULT_ARM_TARGET_SPEED_RAD_S
        self.check_operation_safety(ticket)
        target = validate_arm_target(list(q), self.arm_joint_limits)
        speed = validate_speed(DEFAULT_ARM_TARGET_SPEED_RAD_S if speed is None else speed,
                               self.arm_velocity_limits)
        row = self._new_command('arm', list(target), timeout_s, tolerance_rad)
        try:
            self.arm_command.move(target, self.dt, speed, source='in_process_arm')
        except Exception as exc:
            row.update(status='rejected', reason=str(exc))
            raise
        return self._activate(row)

    def submit_gripper_target(self, g, *, tolerance=None, timeout_s=None, ticket=None):
        self.check_operation_safety(ticket)
        target = validate_gripper_target(g)
        row = self._new_command('gripper', target, timeout_s, tolerance)
        try:
            self.gripper.set_target(target, source='in_process_gripper')
        except Exception as exc:
            row.update(status='rejected', reason=str(exc))
            raise
        return self._activate(row)

    def command_result(self, command_id):
        """返回副本；到位只由实际反馈判定，目标生成完成不等于到位。"""
        return deepcopy(self._commands[command_id])

    def safe_command_result(self, command_id):
        """安全读取命令回执：若回执已被环形缓冲淘汰或不存在，返回显式 missing_receipt 而非静默忽略。"""
        row = self._commands.get(command_id)
        if row is None:
            return dict(
                id=command_id,
                kind='unknown',
                status='missing_receipt',
                reason='command_receipt_missing_or_evicted',
                trajectory_complete=False,
                actual_at_target=False,
            )
        return deepcopy(row)

    def _cancel_records(self, reason, kinds=('arm', 'gripper', 'base'), status='cancelled'):
        for kind in kinds:
            key = self._active_commands.pop(kind, None)
            if key is not None:
                self._commands[key].update(status=status, reason=reason)

    def stop_base(self):
        self.base_command = [0., 0., 0.]
        self._cancel_records('base_stop', kinds=('base',))
        if not self._closed and self.robot.is_initialized and self.sim.is_playing():
            self.controller.apply(self.base_command)

    def cancel_commands(self, reason='in_process_cancel'):
        """取消当前意图并保持已接受目标；不解锁 ContactSafety。"""
        self.contact_safety.cancel_operation(reason)
        self._cancel_records(reason)
        self.base_command = [0., 0., 0.]
        self.arm_command.cancel(self.arm_command.command)
        self._hold_gripper_applied_target()
        self._on_commands_cancelled(reason)

    def _update_command_results(self):
        for kind, key in list(self._active_commands.items()):
            row = self._commands[key]
            if kind == 'base':
                row['applied_body_velocity'] = list(self.last_base_command)
                continue
            if tuple(row['safety_ticket']) != self.safety_ticket():
                self._cancel_records('safety_generation_or_epoch_changed', kinds=(kind,))
                continue
            current_target = list(self.arm_command.target) if kind == 'arm' else self.gripper.opening
            if current_target != row['target']:
                # 原 GUI Teleop / 历史任务也可写同一控制器，不能继续报告旧请求成功。
                self._cancel_records('controller_target_replaced', kinds=(kind,), status='superseded')
                continue
            actual = self.actual_arm_q() if kind == 'arm' else [self.actual_gripper_opening()]
            target = row['target'] if kind == 'arm' else [row['target']]
            row['tracking_error'] = max(abs(a-b) for a,b in zip(actual, target))
            row['trajectory_complete'] = (self.arm_command.state == 'HOLD' if kind == 'arm'
                                          else abs(self.gripper._applied_target-self.gripper.joint_target) < 1e-9)
            row['actual_at_target'] = (row['tracking_error'] <= row['tolerance']
                                       if row['tolerance'] is not None else None)
            if row['trajectory_complete']:
                row['status'] = 'succeeded' if row['actual_at_target'] else 'target_generated'
            if row['status'] == 'succeeded':
                self._active_commands.pop(kind)
            elif row['timeout_s'] is not None and self.steps*self.dt-row['submitted_sim_s'] >= row['timeout_s']:
                # 超时后停止该关节目标推进；时间源为仿真时间。
                if kind == 'arm':
                    self.arm_command.cancel(self.arm_command.command)
                else:
                    self._hold_gripper_applied_target()
                self._cancel_records('simulation_timeout', kinds=(kind,), status='timed_out')
