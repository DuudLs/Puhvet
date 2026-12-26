"""Deterministic fractional Kelly staking and event exposure capping."""

from __future__ import annotations

import math


def calculate_full_kelly_fraction(offered_odds: float, fair_prob: float) -> float:
    """Compute the full Kelly bankroll fraction for decimal odds and a fair probability."""
    if not math.isfinite(offered_odds) or offered_odds <= 1.0:
        raise ValueError(f"offered_odds must be finite and > 1.0, got {offered_odds}")
    if not math.isfinite(fair_prob) or not (0.0 < fair_prob < 1.0):
        raise ValueError(f"fair_prob must be in (0, 1), got {fair_prob}")

    ev = offered_odds * fair_prob - 1.0
    if ev <= 0.0:
        return 0.0
    return ev / (offered_odds - 1.0)


def round_stake_down(stake_eur: float, step_eur: float = 5.0) -> float:
    """Round a stake down to the nearest anti-limit ``step_eur`` multiple."""
    if not math.isfinite(step_eur) or step_eur <= 0.0:
        raise ValueError(f"step_eur must be finite and > 0.0, got {step_eur}")
    if not math.isfinite(stake_eur) or stake_eur <= 0.0:
        return 0.0

    steps = math.floor((stake_eur + 1e-9) / step_eur)
    rounded = steps * step_eur
    if rounded > stake_eur + 1e-9:
        rounded = max(0.0, rounded - step_eur)
    return round(rounded, 6)


def calculate_kelly_stake(
    offered_odds: float,
    fair_prob: float,
    bankroll_eur: float,
    kelly_fraction: float = 0.25,
    max_event_exposure_pct: float = 0.03,
    current_event_exposure_eur: float = 0.0,
    stake_rounding_step_eur: float = 5.0,
) -> float:
    """Calculate fractional Kelly stake capped by remaining event exposure and rounded down.

    Ensures ``current_event_exposure_eur + stake <= bankroll_eur * max_event_exposure_pct``.
    """
    if not math.isfinite(bankroll_eur) or bankroll_eur <= 0.0:
        raise ValueError(f"bankroll_eur must be finite and > 0.0, got {bankroll_eur}")
    if not math.isfinite(kelly_fraction) or not (0.0 < kelly_fraction <= 1.0):
        raise ValueError(f"kelly_fraction must be in (0, 1], got {kelly_fraction}")
    if not math.isfinite(max_event_exposure_pct) or not (0.0 < max_event_exposure_pct <= 1.0):
        raise ValueError(f"max_event_exposure_pct must be in (0, 1], got {max_event_exposure_pct}")
    if not math.isfinite(current_event_exposure_eur) or current_event_exposure_eur < 0.0:
        raise ValueError(
            "current_event_exposure_eur must be finite and >= 0.0, "
            f"got {current_event_exposure_eur}"
        )

    full_kelly = calculate_full_kelly_fraction(offered_odds, fair_prob)
    if full_kelly <= 0.0:
        return 0.0

    raw_stake = bankroll_eur * kelly_fraction * full_kelly
    max_event_exposure_eur = bankroll_eur * max_event_exposure_pct
    remaining_exposure_eur = max(0.0, max_event_exposure_eur - current_event_exposure_eur)
    if remaining_exposure_eur <= 0.0:
        return 0.0

    capped_stake = min(raw_stake, remaining_exposure_eur)
    rounded = round_stake_down(capped_stake, step_eur=stake_rounding_step_eur)
    if rounded > remaining_exposure_eur + 1e-9:
        rounded = max(0.0, round(rounded - stake_rounding_step_eur, 6))
    return rounded
