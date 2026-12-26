"""Async unit tests for the read-only CLI trap-check runner and formatter."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents import (
    TrapCheckCliOutput,
    TrapCheckResult,
    TrapCheckRunner,
    format_trap_block,
)
from src.core.models import RulesProfile, Signal, SignalType


def _make_signal(
    *,
    canonical_event_id: str = "epl_arsenal_chelsea_20261227",
    selection: str = "Arsenal",
) -> Signal:
    return Signal(
        dedupe_key=f"{canonical_event_id}:h2h:{selection}:bet365",
        canonical_event_id=canonical_event_id,
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection=selection,
        bookmaker="bet365",
        signal_type=SignalType.EV,
        rules_profile=RulesProfile.SOCCER_90M_3WAY,
        offered_odds=2.15,
        fair_prob=0.505,
        fair_odds=1.98,
        ev_pct=0.08575,
        sharp_vig=0.021,
        recommended_stake_eur=25.0,
    )


def _make_fake_process(
    *,
    returncode: int = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> MagicMock:
    proc = MagicMock()
    proc.returncode = returncode
    proc.communicate = AsyncMock(return_value=(stdout, stderr))
    proc.terminate = MagicMock()
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=returncode)
    return proc


@pytest.mark.parametrize(
    ("risk_level", "expected_badge"),
    [
        ("low", "🟢"),
        ("medium", "🟡"),
        ("high", "🔴"),
    ],
)
async def test_valid_json_responses_and_format_trap_block(
    risk_level: str,
    expected_badge: str,
) -> None:
    payload = {
        "risk_level": risk_level,
        "summary": "Key striker fit; no rotation expected.",
        "sources": ["bbc.com/sport", "premierleague.com"],
    }
    recorded: dict[str, Any] = {}

    async def fake_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        proc = _make_fake_process(
            returncode=0,
            stdout=json.dumps(payload).encode("utf-8"),
        )
        original_communicate = proc.communicate

        async def _capture_communicate(input: bytes | None = None) -> tuple[bytes, bytes]:
            recorded["stdin"] = input
            return await original_communicate(input=input)

        proc.communicate = _capture_communicate
        return proc

    runner = TrapCheckRunner(
        cli_command="mock-cli --json",
        timeout_seconds=5.0,
        executor=fake_executor,
    )
    signal = _make_signal()
    result = await runner.check_signal(
        signal,
        home_team="Arsenal",
        away_team="Chelsea",
        event_name="Arsenal vs Chelsea",
    )

    assert recorded["cmd"] == ("mock-cli", "--json")
    prompt_sent = recorded["stdin"].decode("utf-8")
    assert "Arsenal vs Chelsea" in prompt_sent
    assert signal.canonical_event_id in prompt_sent
    assert result.risk_level == risk_level
    assert result.summary == "Key striker fit; no rotation expected."
    assert result.sources == ["bbc.com/sport", "premierleague.com"]

    formatted = format_trap_block(result)
    assert formatted.startswith(
        f"{expected_badge} Trap check ({risk_level}): Key striker fit; no rotation expected."
    )
    assert "Sources: bbc.com/sport, premierleague.com" in formatted


def test_format_trap_block_unknown_without_sources() -> None:
    result = TrapCheckResult(
        risk_level="unknown",
        summary="Trap check unavailable (CLI not configured).",
        sources=[],
    )
    formatted = format_trap_block(result)
    assert formatted == "⚪ Trap check (unknown): Trap check unavailable (CLI not configured)."


@pytest.mark.parametrize(
    "raw_stdout",
    [
        b"not valid json",
        b"",
        json.dumps(
            {
                "risk_level": "low",
                "summary": "x" * 181,
                "sources": [],
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "risk_level": "critical",
                "summary": "Bad risk level",
                "sources": [],
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "risk_level": "unknown",
                "summary": "CLI must not return unknown directly",
                "sources": [],
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "risk_level": "low",
                "summary": "   ",
                "sources": [],
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "risk_level": "low",
                "summary": "Valid summary",
                "sources": [],
                "unexpected": "field",
            }
        ).encode("utf-8"),
    ],
)
async def test_invalid_json_or_schema_violation_returns_unknown(
    raw_stdout: bytes,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fake_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del cmd, kwargs
        return _make_fake_process(returncode=0, stdout=raw_stdout)

    runner = TrapCheckRunner(cli_command=["mock-cli"], executor=fake_executor)
    with caplog.at_level(logging.WARNING):
        result = await runner.check_signal(_make_signal())

    assert result.risk_level == "unknown"
    assert len(result.summary) <= 180
    assert result.sources == []
    assert any(record.levelno == logging.WARNING for record in caplog.records)


async def test_nonzero_exit_code_returns_unknown_without_leaking_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_marker = "sk-live-super-secret-token-12345"

    async def fake_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del cmd, kwargs
        return _make_fake_process(
            returncode=2,
            stdout=b"",
            stderr=f"auth failed with {secret_marker}".encode(),
        )

    runner = TrapCheckRunner(cli_command=["mock-cli"], executor=fake_executor)
    with caplog.at_level(logging.WARNING):
        result = await runner.check_signal(_make_signal())

    assert result.risk_level == "unknown"
    assert "exit code 2" in result.summary
    assert result.sources == []
    assert secret_marker not in caplog.text
    assert any(record.levelno == logging.WARNING for record in caplog.records)


async def test_timeout_terminates_process_and_returns_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    proc = MagicMock()
    proc.returncode = None

    async def hanging_communicate(input: bytes | None = None) -> tuple[bytes, bytes]:
        del input
        await asyncio.sleep(5.0)
        return b"", b""

    def mark_terminated() -> None:
        proc.returncode = -15

    proc.communicate = hanging_communicate
    proc.terminate = MagicMock(side_effect=mark_terminated)
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-15)

    async def fake_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del cmd, kwargs
        return proc

    runner = TrapCheckRunner(
        cli_command=["slow-cli"],
        timeout_seconds=0.05,
        executor=fake_executor,
    )
    with caplog.at_level(logging.WARNING):
        result = await runner.check_signal(_make_signal())

    assert result.risk_level == "unknown"
    assert "timed out" in result.summary.lower()
    assert result.sources == []
    proc.terminate.assert_called_once()
    proc.wait.assert_awaited()
    assert any(record.levelno == logging.WARNING for record in caplog.records)


async def test_timeout_escalates_to_kill_when_terminate_stalls() -> None:
    proc = MagicMock()
    proc.returncode = None

    async def hanging_communicate(input: bytes | None = None) -> tuple[bytes, bytes]:
        del input
        await asyncio.sleep(5.0)
        return b"", b""

    wait_calls = 0

    async def stalled_then_killed_wait() -> int:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 1:
            await asyncio.sleep(5.0)
        return -9

    proc.communicate = hanging_communicate
    proc.terminate = MagicMock()
    proc.kill = MagicMock(side_effect=lambda: setattr(proc, "returncode", -9))
    proc.wait = stalled_then_killed_wait

    async def fake_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del cmd, kwargs
        return proc

    runner = TrapCheckRunner(
        cli_command=["unkillable-cli"],
        timeout_seconds=0.05,
        executor=fake_executor,
    )
    result = await runner.check_signal(_make_signal())

    assert result.risk_level == "unknown"
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()


@pytest.mark.parametrize("cli_command", [None, "", "   ", []])
async def test_unconfigured_cli_returns_stub_without_invoking_executor(
    cli_command: list[str] | str | None,
) -> None:
    executor = AsyncMock()
    runner = TrapCheckRunner(cli_command=cli_command, executor=executor)
    result = await runner.check_signal(_make_signal())

    assert result == TrapCheckResult(
        risk_level="unknown",
        summary="Trap check unavailable (CLI not configured).",
        sources=[],
    )
    executor.assert_not_called()


async def test_missing_cli_file_not_found_returns_stub_and_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def missing_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del cmd, kwargs
        raise FileNotFoundError("No such file or directory")

    runner = TrapCheckRunner(
        cli_command=["/nonexistent/trap-check-bin"],
        executor=missing_executor,
    )
    with caplog.at_level(logging.WARNING):
        result = await runner.check_signal(_make_signal())

    assert result == TrapCheckResult(
        risk_level="unknown",
        summary="Trap check unavailable (CLI not configured).",
        sources=[],
    )
    assert any(record.levelno == logging.WARNING for record in caplog.records)


async def test_real_subprocess_valid_json_and_timeout_cleanup() -> None:
    valid_script = (
        "import json, sys; "
        "_ = sys.stdin.read(); "
        'print(json.dumps({"risk_level": "medium", "summary": "Doubtful defender.", '
        '"sources": ["club.example"]}))'
    )
    valid_runner = TrapCheckRunner(
        cli_command=[sys.executable, "-c", valid_script],
        timeout_seconds=5.0,
    )
    ok_result = await valid_runner.check_signal(_make_signal())
    assert ok_result == TrapCheckResult(
        risk_level="medium",
        summary="Doubtful defender.",
        sources=["club.example"],
    )

    sleep_runner = TrapCheckRunner(
        cli_command=[sys.executable, "-c", "import time; time.sleep(10)"],
        timeout_seconds=0.1,
    )
    timeout_result = await sleep_runner.check_signal(_make_signal())
    assert timeout_result.risk_level == "unknown"
    assert "timed out" in timeout_result.summary.lower()


def test_trap_check_cli_output_strict_validation() -> None:
    parsed = TrapCheckCliOutput(
        risk_level="high",
        summary="Starting goalkeeper injured in warmups.",
        sources=["team-feed"],
    )
    assert parsed.risk_level == "high"
    assert parsed.sources == ["team-feed"]

    with pytest.raises(ValueError):
        TrapCheckRunner(timeout_seconds=0.0)


async def test_prompt_placeholder_and_unexpected_executor_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_cmds: list[tuple[str, ...]] = []

    async def placeholder_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del kwargs
        captured_cmds.append(cmd)
        return _make_fake_process(
            returncode=0,
            stdout=json.dumps(
                {
                    "risk_level": "low",
                    "summary": "No trap flags.",
                    "sources": ["  ", "official-site"],
                }
            ).encode("utf-8"),
        )

    runner = TrapCheckRunner(
        cli_command=["my-cli", "--prompt", "{prompt}"],
        executor=placeholder_executor,
    )
    ok = await runner.check_signal(_make_signal(), event_name="Arsenal vs Chelsea")
    assert ok.risk_level == "low"
    assert len(captured_cmds) == 1
    assert captured_cmds[0][0:2] == ("my-cli", "--prompt")
    assert "Arsenal vs Chelsea" in captured_cmds[0][2]
    assert format_trap_block(ok) == ("🟢 Trap check (low): No trap flags.\nSources: official-site")

    async def crashing_executor(*cmd: str, **kwargs: Any) -> MagicMock:
        del cmd, kwargs
        raise RuntimeError("boom")

    crashing_runner = TrapCheckRunner(cli_command=["my-cli"], executor=crashing_executor)
    with caplog.at_level(logging.WARNING):
        fallback = await crashing_runner.check_signal(_make_signal())
    assert fallback.risk_level == "unknown"
    assert any(record.levelno == logging.WARNING for record in caplog.records)
