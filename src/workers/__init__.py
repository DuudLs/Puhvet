"""Background workers and signal deduplication helpers."""

from src.workers.clv_worker import ClvWorker, DevigFn, default_devig_odds
from src.workers.dedupe import (
    DEFAULT_EV_IMPROVEMENT_THRESHOLD,
    build_dedupe_key,
    should_emit_signal,
    should_emit_signal_for_key,
)

__all__ = [
    "ClvWorker",
    "DEFAULT_EV_IMPROVEMENT_THRESHOLD",
    "DevigFn",
    "build_dedupe_key",
    "default_devig_odds",
    "should_emit_signal",
    "should_emit_signal_for_key",
]
