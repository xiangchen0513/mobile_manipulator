"""Local debug/operator transport only. No Isaac imports or simulator access.

Runtime limits are immutable Python copies supplied by the GUI main thread.
Accepted means queued, NOT executed/reached; commands can be superseded/reset.
One newline-delimited JSON request and response per connection.
"""
from collections import deque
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
    if kind in ('arm_home','reset','base_stop'):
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
        owner = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.settimeout(IO_TIMEOUT_S)
                try:
                    command = parse_command(read_message(self.request))
                    if command['type']=='arm_target':
                        validate_arm_target(list(command['q']),owner.limits)
                        validate_speed(command['max_speed_rad_s'],owner.velocity_limits)
                    with owner.lock:
                        if owner.closed:
                            raise ValueError('server_closing')
                        if command['type']=='reset':
                            owner.pending.clear()
                        elif len(owner.pending)>=MAX_PENDING:
                            raise ValueError('queue_full')
                        owner.pending.append(command)
                    reply = dict(ok=True,status='accepted',meaning='queued; not a reach result')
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

    def drain(self):
        with self.lock:
            batch = list(self.pending)
            self.pending.clear()
        return batch

    def clear(self):
        self.drain()

    def close(self):
        with self.lock:
            self.closed = True
            self.pending.clear()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=IO_TIMEOUT_S+1.)
        if self.thread.is_alive():
            raise RuntimeError('Runtime server failed to stop')
