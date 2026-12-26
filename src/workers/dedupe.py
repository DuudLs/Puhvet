"""Deterministic signal deduplication and cooldown checks."""

from datetime import UTC, datetime, timedelta

from src.core.models import Signal
from src.db.repository import BettingRepository
from src.db.schema import SignalRow

DEFAULT_EV_IMPROVEMENT_THRESHOLD = 0.015
_FLOAT_EPSILON = 1e-12


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, assuming naive timestamps are UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def build_dedupe_key(
    event_id: str,
    market: str,
    selection: str,
    soft_source: str,
) -> str:
    """Build deterministic signal deduplication key."""
    return f"{event_id}:{market}:{selection}:{soft_source}"


def should_emit_signal(
    latest_signal: SignalRow | Signal | None,
    new_ev_pct: float,
    cooldown_minutes: int,
    now: datetime | None = None,
    ev_improvement_threshold: float = DEFAULT_EV_IMPROVEMENT_THRESHOLD,
) -> bool:
    """Return True if a signal should be emitted under dedupe/cooldown/EV-improvement rules.

    Allows emission when:
    1. `latest_signal` is None (key has never been seen), OR
    2. `new_ev_pct - latest_signal.ev_pct >= ev_improvement_threshold` (default 1.5%), OR
    3. `cooldown_minutes` have elapsed since `latest_signal.sent_at` (or `created_at`).
    """
    if latest_signal is None:
        return True

    if (new_ev_pct - latest_signal.ev_pct) >= (ev_improvement_threshold - _FLOAT_EPSILON):
        return True

    last_timestamp = (
        latest_signal.sent_at if latest_signal.sent_at is not None else latest_signal.created_at
    )
    if last_timestamp is None:
        return True

    current_time = _ensure_utc(now) if now is not None else datetime.now(UTC)
    elapsed = current_time - _ensure_utc(last_timestamp)
    return elapsed >= timedelta(minutes=cooldown_minutes)


async def should_emit_signal_for_key(
    repository: BettingRepository,
    dedupe_key: str,
    new_ev_pct: float,
    cooldown_minutes: int,
    now: datetime | None = None,
    ev_improvement_threshold: float = DEFAULT_EV_IMPROVEMENT_THRESHOLD,
) -> bool:
    """Fetch the latest signal for `dedupe_key` from DB and evaluate emission rules."""
    latest = await repository.get_latest_signal_by_dedupe_key(dedupe_key)
    return should_emit_signal(
        latest_signal=latest,
        new_ev_pct=new_ev_pct,
        cooldown_minutes=cooldown_minutes,
        now=now,
        ev_improvement_threshold=ev_improvement_threshold,
    )
