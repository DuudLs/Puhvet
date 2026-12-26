"""Closing Line Value (CLV) and execution slippage calculations."""

from __future__ import annotations

import math


def calculate_clv(placed_odds: float, closing_fair_prob: float) -> float:
    """Calculate exact Closing Line Value: ``placed_odds * closing_fair_prob - 1.0``."""
    if not math.isfinite(placed_odds) or placed_odds <= 1.0:
        raise ValueError(f"placed_odds must be finite and > 1.0, got {placed_odds}")
    if not math.isfinite(closing_fair_prob) or not (0.0 < closing_fair_prob < 1.0):
        raise ValueError(f"closing_fair_prob must be in (0, 1), got {closing_fair_prob}")
    return placed_odds * closing_fair_prob - 1.0


def calculate_execution_slippage(placed_odds: float, signal_odds: float) -> float:
    """Calculate execution price slippage: ``(placed_odds / signal_odds) - 1.0``."""
    if not math.isfinite(placed_odds) or placed_odds <= 1.0:
        raise ValueError(f"placed_odds must be finite and > 1.0, got {placed_odds}")
    if not math.isfinite(signal_odds) or signal_odds <= 1.0:
        raise ValueError(f"signal_odds must be finite and > 1.0, got {signal_odds}")
    return (placed_odds / signal_odds) - 1.0
