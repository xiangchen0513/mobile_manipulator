"""Local debug/operator transport only. No Isaac imports or simulator access.

Runtime limits are immutable Python copies supplied by the GUI main thread.
Accepted means queued, NOT executed/reached; commands can be superseded/reset.
One newline-delimited JSON request and response per connection.
"""
from collections import deque
from copy import deepcopy
import json
import socket
import socketserver
import threading
import time

from mobile_manipulator.control.arm_target import angles_to_rad, validate_arm_target, validate_speed, DEFAULT_ARM_TARGET_SPEED_RAD_S
from mobile_manipulator.control.gripper_target import validate_gripper_target
from mobile_manipulator.config import BASE_COMMAND_LIMITS
from mobile_manipulator.config.runtime_cfg import RUNTIME_CFG
import math

ADDRESS = (RUNTIME_CFG.host, RUNTIME_CFG.port)
MAX_MESSAGE_BYTES = RUNTIME_CFG.max_message_bytes
IO_TIMEOUT_S = RUNTIME_CFG.io_timeout_s
MAX_PENDING = RUNTIME_CFG.max_pending_commands


def parse_command(raw):
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ValueError('message_too_large')
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('invalid_json') from exc
    if not isinstance(data, dict):
        raise ValueError('message must be an object')
    kind = data.get('type')
    if kind == 'base_velocity':
        if set(data) != {'type','command','duration_s'}:
            raise ValueError('base_velocity requires command and duration_s')
        command = data['command']; duration = data['duration_s']
        if not isinstance(command,list) or len(command)!=3 or any(
                isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
                or abs(v)>limit for v,limit in zip(command,BASE_COMMAND_LIMITS.axis_maxima)):
            raise ValueError('base command must be three finite values within Common Action limits')
        if isinstance(duration,bool) or not isinstance(duration,(int,float)) or not math.isfinite(duration) or not 0<duration<=RUNTIME_CFG.max_base_command_lease_s:
            raise ValueError(f'duration_s must be in (0,{RUNTIME_CFG.max_base_command_lease_s:g}]; wall-clock lease, renew to continue')
        return dict(type=kind,command=list(map(float,command)),duration_s=float(duration))
    if kind == 'gripper_target':
        if set(data) != {'type','value'}:
            raise ValueError('gripper_target requires only type and value')
        return dict(type=kind,value=validate_gripper_target(data['value']))
    if kind in ('arm_home','reset','base_stop','safety_status'):
        if set(data) != {'type'}:
            raise ValueError('unexpected fields')
        return {'type':kind}
    if kind != 'arm_target':
        raise ValueError('unknown command type')
    if set(data)-{'type','q','unit','mode','max_speed_rad_s'}:
        raise ValueError('unexpected fields')
    if data.get('mode','linear') != 'linear':
        raise ValueError('runtime supports linear only; use standalone tool for step')
    q = angles_to_rad(data.get('q'),data.get('unit'))
    speed = validate_speed(data.get('max_speed_rad_s',DEFAULT_ARM_TARGET_SPEED_RAD_S))
    return dict(type=kind,q=q,unit='rad',mode='linear',max_speed_rad_s=speed)


def read_message(sock):
    data = bytearray()
    deadline = time.monotonic()+IO_TIMEOUT_S
    while True:
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('message_timeout')
        sock.settimeout(remaining)
        chunk = sock.recv(min(1024,MAX_MESSAGE_BYTES+1-len(data)))
        if not chunk:
            raise ValueError('missing newline')
        data.extend(chunk)
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError('message_too_large')
        if b'\n' in data:
            line,extra = bytes(data).split(b'\n',1)
            if extra.strip():
                raise ValueError('one request per connection')
            return line


def send_command(command):
    # Local protocol validation also makes CLI failures quick and explicit.
    payload = json.dumps(command,allow_nan=False).encode()+b'\n'
    parse_command(payload)
    with socket.create_connection(ADDRESS,timeout=IO_TIMEOUT_S) as sock:
        sock.settimeout(IO_TIMEOUT_S)
        sock.sendall(payload)
        return json.loads(read_message(sock))


class RuntimeCommandServer:
    def __init__(self, joint_limits, velocity_limits, home):
        self.limits = tuple(tuple(float(x) for x in pair) for pair in joint_limits)
        self.velocity_limits = tuple(float(x) for x in velocity_limits)
        self.home = validate_arm_target(list(home),self.limits)
        validate_speed(DEFAULT_ARM_TARGET_SPEED_RAD_S,self.velocity_limits)
        self.pending = deque()
        self.lock = threading.Lock()
        self.closed = False
        self.safety_status = dict(state='NORMAL', generation=0, command_epoch=0)
        self.command_results = deque(maxlen=32)
        self.next_id = 0
        owner = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.settimeout(IO_TIMEOUT_S)
                try:
                    command = parse_command(read_message(self.request))
                    if command['type']=='arm_target':
                        validate_arm_target(list(command['q']),owner.limits)
                        validate_speed(command['max_speed_rad_s'],owner.velocity_limits)
                    reply = owner.enqueue(command)
                except (ValueError,TypeError,KeyError,OSError) as exc:
                    reply = dict(ok=False,status='rejected',reason=str(exc))
                try:
                    self.request.sendall(json.dumps(reply).encode()+b'\n')
                except OSError:
                    pass

        class Server(socketserver.TCPServer):
            allow_reuse_address = True
        # Synchronous bounded-I/O handler: no unbounded per-client thread creation.
        # Read timeout prevents a stalled peer from blocking the transport forever.
        try:
            self.server = Server(ADDRESS,Handler)
        except OSError as exc:
            raise OSError(f'Cannot bind localhost runtime server {ADDRESS[0]}:{ADDRESS[1]}: {exc}') from exc
        self.thread = threading.Thread(target=lambda:self.server.serve_forever(poll_interval=RUNTIME_CFG.server_poll_interval_s),
                                       name='local-runtime-command',daemon=True)
        self.thread.start()

    def enqueue(self, command):
        """线程仅访问纯数据；主线程执行前仍需再次 gate。"""
        with self.lock:
            if self.closed:
                raise ValueError('server_closing')
            if command['type'] == 'safety_status':
                reply = dict(ok=True, status='snapshot', safety=deepcopy(self.safety_status),
                             command_results=list(self.command_results), results_truncated=False)
                total = len(reply['command_results'])
                while len(json.dumps(reply).encode()) >= MAX_MESSAGE_BYTES and reply['command_results']:
                    reply['command_results'].pop(0)
                reply['results_truncated'] = len(reply['command_results']) != total
                return reply
            motion = command['type'] in ('arm_target', 'arm_home', 'gripper_target')
            if motion and (self.safety_status['state'] != 'NORMAL'
                           or any(c['type'] == 'reset' for c in self.pending)):
                return dict(ok=False, status='rejected', reason='contact_safety_or_reset_pending',
                            safety=deepcopy(self.safety_status))
            if command['type'] == 'reset':
                self._discard_pending('reset_requested', all_commands=True)
            elif len(self.pending) >= MAX_PENDING:
                raise ValueError('queue_full')
            self.next_id += 1
            row = dict(command, command_id=self.next_id,
                       safety_generation=self.safety_status['generation'],
                       safety_epoch=self.safety_status['command_epoch'])
            self.pending.append(row)
            return dict(ok=True, status='accepted', execution_status='queued',
                        meaning='queued; not executed or reached', command_id=self.next_id,
                        generation=row['safety_generation'])

    def _discard_pending(self, reason, *, all_commands=False):
        retained = deque()
        for c in self.pending:
            if all_commands or c['type'] in ('arm_target', 'arm_home', 'gripper_target'):
                self.command_results.append(dict(command_id=c['command_id'], status='rejected', reason=reason))
            else:
                retained.append(c)
        self.pending = retained

    def publish_safety(self, snapshot):
        with self.lock:
            old = self.safety_status
            if old['generation'] != snapshot['generation']:
                self._discard_pending('reset_generation_changed', all_commands=True)
            elif old['command_epoch'] != snapshot['command_epoch'] or snapshot['state'] != 'NORMAL':
                self._discard_pending('contact_safety')
            def contacts(rows, limit):
                return [dict(category=r['category'], pair=[p[:120] for p in r.get('pair', [])])
                        for r in rows[:limit]]
            event = snapshot.get('last_collision_event')
            self.safety_status = dict(state=snapshot['state'], generation=snapshot['generation'],
                command_epoch=snapshot['command_epoch'], stop_reason=snapshot.get('stop_reason'),
                hold_target_updates=snapshot.get('hold_target_updates', 0),
                active_unsafe_count=len(snapshot.get('active_unsafe_contacts', [])),
                active_unsafe_contacts=contacts(snapshot.get('active_unsafe_contacts', []), 4),
                active_contacts_truncated=len(snapshot.get('active_unsafe_contacts', [])) > 4,
                last_collision_event=(dict(sim_time=event['sim_time'],
                    command_source=event['command_source'][:80],
                    contacts=contacts(event['contacts'], 2), contact_count=len(event['contacts'])) if event else None),
                last_command={k:snapshot['last_command'][k] for k in ('accepted','source','kind','state')}
                    if snapshot.get('last_command') else None)

    def record_result(self, command, status, reason=None):
        with self.lock:
            self.command_results.append(dict(command_id=command['command_id'],
                status=status, reason=reason, generation=self.safety_status['generation']))

    def drain(self):
        with self.lock:
            batch = list(self.pending)
            self.pending.clear()
        return batch

    def clear(self):
        with self.lock:
            self._discard_pending('runtime_cleared', all_commands=True)

    def close(self):
        with self.lock:
            self.closed = True
            self.pending.clear()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=IO_TIMEOUT_S+1.)
        if self.thread.is_alive():
            raise RuntimeError('Runtime server failed to stop')
