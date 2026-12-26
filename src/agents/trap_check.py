"""Optional read-only CLI trap-check agent runner with strict schema and timeout guards."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shlex
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.core.models import Signal

logger = logging.getLogger(__name__)

_CLI_UNAVAILABLE_SUMMARY = "Trap check unavailable (CLI not configured)."

_RISK_BADGES: dict[str, str] = {
    "low": "🟢",
    "medium": "🟡",
    "high": "🔴",
    "unknown": "⚪",
}


class TrapCheckCliOutput(BaseModel):
    """Strict JSON contract expected from the external trap-check CLI."""

    model_config = ConfigDict(extra="forbid")

    risk_level: Literal["low", "medium", "high"]
    summary: str = Field(min_length=1, max_length=180)
    sources: list[str] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def _validate_non_blank_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("summary must not be blank")
        return cleaned


class TrapCheckResult(BaseModel):
    """Safe trap-check outcome consumed by signal formatting and alert delivery."""

    model_config = ConfigDict(extra="forbid")

    risk_level: Literal["low", "medium", "high", "unknown"]
    summary: str = Field(max_length=180)
    sources: list[str] = Field(default_factory=list)


class SubprocessProtocol(Protocol):
    """Minimal asyncio subprocess interface required by ``TrapCheckRunner``."""

    @property
    def returncode(self) -> int | None: ...

    async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def wait(self) -> int: ...


SubprocessExecutor = Callable[..., Awaitable[SubprocessProtocol]]


def _normalize_cli_command(cli_command: Sequence[str] | str | None) -> tuple[str, ...]:
    """Parse ``cli_command`` into an immutable argv tuple, or empty if unconfigured."""
    if cli_command is None:
        return ()
    if isinstance(cli_command, str):
        stripped = cli_command.strip()
        if not stripped:
            return ()
        return tuple(shlex.split(stripped))
    parts = tuple(str(part) for part in cli_command if str(part))
    if not parts or not any(part.strip() for part in parts):
        return ()
    return parts


def build_trap_check_prompt(
    signal: Signal,
    *,
    home_team: str | None = None,
    away_team: str | None = None,
    event_name: str | None = None,
) -> str:
    """Build a concise read-only trap-check prompt for an external CLI."""
    match_label = event_name
    if not match_label and (home_team or away_team):
        match_label = f"{home_team or '?'} vs {away_team or '?'}"
    if not match_label:
        match_label = signal.canonical_event_id

    return (
        "Perform a quick pre-bet trap risk check for this betting signal.\n"
        f"Event: {match_label} (canonical_id={signal.canonical_event_id})\n"
        f"Sport/League: {signal.sport} / {signal.league}\n"
        f"Market/Selection: {signal.market} -> {signal.selection}\n"
        f"Rules: {signal.rules_profile.value}\n"
        f"Bookmaker/Odds: {signal.bookmaker} @ {signal.offered_odds:.3f} "
        f"(fair {signal.fair_odds:.3f}, EV {signal.ev_pct * 100:+.2f}%)\n"
        "Check for late injuries, suspensions, lineup rotation, weather, or schedule traps.\n"
        'Respond ONLY with JSON: {"risk_level":"low|medium|high","summary":"<=180 chars",'
        '"sources":["..."]}.'
    )


async def _terminate_process(process: SubprocessProtocol) -> None:
    """Terminate a timed-out subprocess cleanly, escalating to SIGKILL if needed."""
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=0.2)
        return
    except TimeoutError:
        pass
    except ProcessLookupError:
        return

    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        with contextlib.suppress(TimeoutError, ProcessLookupError):
            await asyncio.wait_for(process.wait(), timeout=0.5)


def _unavailable_result() -> TrapCheckResult:
    """Return the canonical fallback result when the trap-check CLI is unavailable."""
    return TrapCheckResult(
        risk_level="unknown",
        summary=_CLI_UNAVAILABLE_SUMMARY,
        sources=[],
    )


def format_trap_block(result: TrapCheckResult) -> str:
    """Format a compact Telegram block with risk badge and optional sources."""
    badge = _RISK_BADGES.get(result.risk_level, "⚪")
    headline = f"{badge} Trap check ({result.risk_level}): {result.summary}"
    sources = [src.strip() for src in result.sources if src.strip()]
    if sources:
        return f"{headline}\nSources: {', '.join(sources)}"
    return headline


class TrapCheckRunner:
    """Async subprocess runner for non-blocking, strictly bounded trap checks."""

    def __init__(
        self,
        *,
        cli_command: Sequence[str] | str | None = None,
        timeout_seconds: float = 15.0,
        executor: SubprocessExecutor | None = None,
    ) -> None:
        if timeout_seconds <= 0.0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self._command = _normalize_cli_command(cli_command)
        self._timeout_seconds = float(timeout_seconds)
        self._executor = executor

    @property
    def cli_command(self) -> tuple[str, ...]:
        """Return the normalized CLI command argv tuple."""
        return self._command

    @property
    def timeout_seconds(self) -> float:
        """Return the strict subprocess timeout in seconds."""
        return self._timeout_seconds

    async def check_signal(
        self,
        signal: Signal,
        *,
        home_team: str | None = None,
        away_team: str | None = None,
        event_name: str | None = None,
    ) -> TrapCheckResult:
        """Run an isolated CLI trap check, returning an ``unknown`` fallback on any failure."""
        if not self._command:
            return _unavailable_result()

        prompt = build_trap_check_prompt(
            signal,
            home_team=home_team,
            away_team=away_team,
            event_name=event_name,
        )
        cmd, stdin_bytes = self._prepare_invocation(prompt)
        process_factory = self._executor or asyncio.create_subprocess_exec
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_seconds

        try:
            process = await asyncio.wait_for(
                process_factory(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                ),
                timeout=self._timeout_seconds,
            )
        except FileNotFoundError:
            logger.warning(
                "Trap check CLI executable not found (%s) for event=%s",
                cmd[0],
                signal.canonical_event_id,
            )
            return _unavailable_result()
        except TimeoutError:
            logger.warning(
                "Trap check CLI spawn timed out after %.1fs for event=%s",
                self._timeout_seconds,
                signal.canonical_event_id,
            )
            return TrapCheckResult(
                risk_level="unknown",
                summary=f"Trap check timed out after {self._timeout_seconds:.1f}s.",
                sources=[],
            )
        except Exception as exc:
            logger.warning(
                "Trap check CLI failed to start (%s) for event=%s",
                type(exc).__name__,
                signal.canonical_event_id,
            )
            return TrapCheckResult(
                risk_level="unknown",
                summary="Trap check failed to start.",
                sources=[],
            )

        remaining_timeout = max(0.001, deadline - loop.time())
        try:
            stdout_bytes, _stderr_bytes = await asyncio.wait_for(
                process.communicate(input=stdin_bytes),
                timeout=remaining_timeout,
            )
        except TimeoutError:
            await _terminate_process(process)
            logger.warning(
                "Trap check timed out after %.1fs for event=%s",
                self._timeout_seconds,
                signal.canonical_event_id,
            )
            return TrapCheckResult(
                risk_level="unknown",
                summary=f"Trap check timed out after {self._timeout_seconds:.1f}s.",
                sources=[],
            )
        except asyncio.CancelledError:
            await _terminate_process(process)
            raise
        except Exception as exc:
            await _terminate_process(process)
            logger.warning(
                "Trap check execution error (%s) for event=%s",
                type(exc).__name__,
                signal.canonical_event_id,
            )
            return TrapCheckResult(
                risk_level="unknown",
                summary="Trap check failed unexpectedly.",
                sources=[],
            )

        if process.returncode != 0:
            logger.warning(
                "Trap check CLI exited with code %s for event=%s",
                process.returncode,
                signal.canonical_event_id,
            )
            return TrapCheckResult(
                risk_level="unknown",
                summary=f"Trap check failed (exit code {process.returncode}).",
                sources=[],
            )

        try:
            stdout_text = stdout_bytes.decode("utf-8", errors="strict").strip()
            parsed = TrapCheckCliOutput.model_validate_json(stdout_text)
        except (UnicodeDecodeError, ValidationError) as exc:
            logger.warning(
                "Trap check CLI returned invalid output (%s) for event=%s",
                type(exc).__name__,
                signal.canonical_event_id,
            )
            return TrapCheckResult(
                risk_level="unknown",
                summary="Trap check returned invalid output.",
                sources=[],
            )

        return TrapCheckResult(
            risk_level=parsed.risk_level,
            summary=parsed.summary,
            sources=parsed.sources,
        )

    def _prepare_invocation(self, prompt: str) -> tuple[list[str], bytes]:
        """Substitute ``{prompt}`` if present in command args, otherwise send prompt on stdin."""
        if any("{prompt}" in arg for arg in self._command):
            cmd = [arg.replace("{prompt}", prompt) for arg in self._command]
            return cmd, b""
        return list(self._command), prompt.encode("utf-8")
