"""Optional non-blocking agent integrations."""

from src.agents.trap_check import (
    SubprocessExecutor,
    SubprocessProtocol,
    TrapCheckCliOutput,
    TrapCheckResult,
    TrapCheckRunner,
    build_trap_check_prompt,
    format_trap_block,
)

__all__ = [
    "SubprocessExecutor",
    "SubprocessProtocol",
    "TrapCheckCliOutput",
    "TrapCheckResult",
    "TrapCheckRunner",
    "build_trap_check_prompt",
    "format_trap_block",
]
