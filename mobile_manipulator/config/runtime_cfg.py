"""Local operator TCP transport defaults, shared by server and launch clients."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeCfg:
    host: str = '127.0.0.1'
    port: int = 49321
    max_message_bytes: int = 4096
    io_timeout_s: float = 2.
    max_pending_commands: int = 128
    base_command_lease_s: float = .5
    max_base_command_lease_s: float = 5.
    server_poll_interval_s: float = .05


RUNTIME_CFG = RuntimeCfg()
