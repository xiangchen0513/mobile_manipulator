"""Local operator TCP transport defaults, shared by server and launch clients."""
from .yaml_loader import yaml_defaults, positive_fields
from dataclasses import dataclass


@dataclass(frozen=True)
@yaml_defaults('runtime.yaml')
class RuntimeCfg:
    host: str
    port: int
    max_message_bytes: int
    io_timeout_s: float
    max_pending_commands: int
    base_command_lease_s: float
    max_base_command_lease_s: float
    server_poll_interval_s: float

    def __post_init__(self):
        if not 1 <= self.port <= 65535:
            raise ValueError('port 必须在 1..65535')
        positive_fields(self, 'max_message_bytes', 'io_timeout_s', 'max_pending_commands',
                        'base_command_lease_s', 'max_base_command_lease_s', 'server_poll_interval_s')
        if self.base_command_lease_s > self.max_base_command_lease_s:
            raise ValueError('base_command_lease_s 不得超过 max_base_command_lease_s')


RUNTIME_CFG = RuntimeCfg()
