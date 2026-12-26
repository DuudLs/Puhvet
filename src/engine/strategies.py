"""Deterministic +EV signal evaluation, palpable error filtering, and steam detection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.core.models import DevigResult, RulesProfile, Signal, SignalType
from src.engine.sizing import calculate_kelly_stake


class RulesProfileMismatchError(ValueError):
    """Raised when comparing soft and sharp quotes with incompatible settlement rules."""


@dataclass(frozen=True, slots=True)
class ProbObservation:
    """Time-stamped sharp fair probability observation for steam detection."""

    timestamp: datetime
    fair_prob: float


@dataclass(frozen=True, slots=True)
class SteamDetectionResult:
    """Summary of a detected rapid fair-probability shift within a time window."""

    detected: bool
    prob_shift: float
    from_prob: float
    to_prob: float
    window_seconds: float
    direction: str


def calculate_ev_pct(offered_odds: float, fair_prob: float) -> float:
    """Calculate expected value percentage as ``offered_odds * fair_prob - 1.0``."""
    if not math.isfinite(offered_odds) or offered_odds <= 1.0:
        raise ValueError(f"offered_odds must be finite and > 1.0, got {offered_odds}")
    if not math.isfinite(fair_prob) or not (0.0 < fair_prob < 1.0):
        raise ValueError(f"fair_prob must be in (0, 1), got {fair_prob}")
    return offered_odds * fair_prob - 1.0


def is_palpable_error(ev_pct: float, max_ev_palpable_error: float = 0.20) -> bool:
    """Return True when ``ev_pct`` exceeds the palpable-error ceiling."""
    if not math.isfinite(max_ev_palpable_error) or max_ev_palpable_error <= 0.0:
        raise ValueError(
            f"max_ev_palpable_error must be finite and > 0.0, got {max_ev_palpable_error}"
        )
    return ev_pct > max_ev_palpable_error


def _normalize_observation(obs: ProbObservation | tuple[datetime, float]) -> ProbObservation:
    if isinstance(obs, ProbObservation):
        ts, prob = obs.timestamp, obs.fair_prob
    else:
        ts, prob = obs
    if not math.isfinite(prob) or not (0.0 < prob < 1.0):
        raise ValueError(f"fair_prob must be in (0, 1), got {prob}")
    return ProbObservation(timestamp=ts, fair_prob=prob)


def detect_steam(
    observations: Sequence[ProbObservation | tuple[datetime, float]],
    *,
    min_prob_shift: float = 0.03,
    window_minutes: float = 10.0,
    now: datetime | None = None,
    require_shortening: bool = True,
) -> SteamDetectionResult | None:
    """Detect rapid fair probability shift within ``window_minutes`` ending at latest/``now``.

    Returns ``SteamDetectionResult`` if a shift of at least ``min_prob_shift`` occurred within
    the time window, or ``None`` otherwise.
    """
    if not math.isfinite(min_prob_shift) or min_prob_shift <= 0.0:
        raise ValueError(f"min_prob_shift must be finite and > 0.0, got {min_prob_shift}")
    if not math.isfinite(window_minutes) or window_minutes <= 0.0:
        raise ValueError(f"window_minutes must be finite and > 0.0, got {window_minutes}")

    if len(observations) < 2:
        return None

    normalized = [_normalize_observation(item) for item in observations]
    normalized.sort(key=lambda item: item.timestamp)

    anchor_end = now if now is not None else normalized[-1].timestamp
    window_start = anchor_end - timedelta(minutes=window_minutes)
    in_window = [item for item in normalized if window_start <= item.timestamp <= anchor_end]
    if len(in_window) < 2:
        return None

    latest = in_window[-1]
    prior = in_window[:-1]

    if require_shortening:
        best_base = min(prior, key=lambda item: item.fair_prob)
        shift = latest.fair_prob - best_base.fair_prob
        if shift < min_prob_shift:
            return None
        direction = "shortening"
    else:
        best_base = max(prior, key=lambda item: abs(latest.fair_prob - item.fair_prob))
        shift = latest.fair_prob - best_base.fair_prob
        if abs(shift) < min_prob_shift:
            return None
        direction = "shortening" if shift > 0.0 else "drifting"

    elapsed = (latest.timestamp - best_base.timestamp).total_seconds()
    return SteamDetectionResult(
        detected=True,
        prob_shift=shift,
        from_prob=best_base.fair_prob,
        to_prob=latest.fair_prob,
        window_seconds=elapsed,
        direction=direction,
    )


def evaluate_ev_signal(
    *,
    canonical_event_id: str,
    sport: str,
    league: str,
    market: str,
    selection: str,
    bookmaker: str,
    offered_odds: float,
    soft_rules_profile: RulesProfile,
    devig_result: DevigResult,
    bankroll_eur: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_event_exposure_pct: float = 0.03,
    current_event_exposure_eur: float = 0.0,
    stake_rounding_step_eur: float = 5.0,
    min_ev_pct: float = 0.025,
    max_sharp_vig: float = 0.04,
    max_ev_palpable_error: float = 0.20,
    signal_type: SignalType = SignalType.EV,
    dedupe_key: str | None = None,
    raise_on_rules_mismatch: bool = True,
) -> Signal | None:
    """Evaluate a soft bookmaker quote against a devigged sharp market and emit a ``Signal``.

    Blocks (returns ``None``) when:
    - ``devig_result.vig > max_sharp_vig``
    - ``ev_pct < min_ev_pct``
    - ``ev_pct > max_ev_palpable_error`` (palpable error filter)
    - ``soft_rules_profile != devig_result.rules_profile`` (when ``raise_on_rules_mismatch=False``)

    Raises:
        RulesProfileMismatchError: If rules profiles differ and ``raise_on_rules_mismatch=True``.
        ValueError: If ``selection`` is absent from ``devig_result.fair_probs``.
    """
    if soft_rules_profile != devig_result.rules_profile:
        if raise_on_rules_mismatch:
            raise RulesProfileMismatchError(
                f"Soft rules profile {soft_rules_profile.value!r} does not match "
                f"sharp rules profile {devig_result.rules_profile.value!r}"
            )
        return None

    if devig_result.vig > max_sharp_vig:
        return None

    if selection not in devig_result.fair_probs:
        raise ValueError(f"Selection {selection!r} not found in devig_result.fair_probs")

    fair_prob = devig_result.fair_probs[selection]
    fair_odds = devig_result.fair_odds[selection]
    ev_pct = calculate_ev_pct(offered_odds, fair_prob)

    if ev_pct < min_ev_pct:
        return None
    if is_palpable_error(ev_pct, max_ev_palpable_error=max_ev_palpable_error):
        return None

    stake_eur = calculate_kelly_stake(
        offered_odds=offered_odds,
        fair_prob=fair_prob,
        bankroll_eur=bankroll_eur,
        kelly_fraction=kelly_fraction,
        max_event_exposure_pct=max_event_exposure_pct,
        current_event_exposure_eur=current_event_exposure_eur,
        stake_rounding_step_eur=stake_rounding_step_eur,
    )
    if stake_eur <= 0.0:
        return None

    resolved_dedupe_key = (
        dedupe_key
        if dedupe_key is not None
        else f"{canonical_event_id}:{market}:{selection}:{bookmaker}"
    )

    return Signal(
        dedupe_key=resolved_dedupe_key,
        canonical_event_id=canonical_event_id,
        sport=sport,
        league=league,
        market=market,
        selection=selection,
        bookmaker=bookmaker,
        signal_type=signal_type,
        rules_profile=soft_rules_profile,
        offered_odds=offered_odds,
        fair_prob=fair_prob,
        fair_odds=fair_odds,
        ev_pct=ev_pct,
        sharp_vig=devig_result.vig,
        recommended_stake_eur=stake_eur,
    )


def evaluate_steam_signal(
    *,
    observations: Sequence[ProbObservation | tuple[datetime, float]],
    canonical_event_id: str,
    sport: str,
    league: str,
    market: str,
    selection: str,
    bookmaker: str,
    offered_odds: float,
    soft_rules_profile: RulesProfile,
    devig_result: DevigResult,
    min_prob_shift: float = 0.03,
    window_minutes: float = 10.0,
    now: datetime | None = None,
    steam_min_ev_pct: float = 0.015,
    bankroll_eur: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_event_exposure_pct: float = 0.03,
    current_event_exposure_eur: float = 0.0,
    stake_rounding_step_eur: float = 5.0,
    max_sharp_vig: float = 0.04,
    max_ev_palpable_error: float = 0.20,
    dedupe_key: str | None = None,
    raise_on_rules_mismatch: bool = True,
) -> Signal | None:
    """Emit a ``SignalType.STEAM`` signal when sharp steam and minimum EV criteria both hold."""
    steam = detect_steam(
        observations,
        min_prob_shift=min_prob_shift,
        window_minutes=window_minutes,
        now=now,
    )
    if steam is None:
        return None

    return evaluate_ev_signal(
        canonical_event_id=canonical_event_id,
        sport=sport,
        league=league,
        market=market,
        selection=selection,
        bookmaker=bookmaker,
        offered_odds=offered_odds,
        soft_rules_profile=soft_rules_profile,
        devig_result=devig_result,
        bankroll_eur=bankroll_eur,
        kelly_fraction=kelly_fraction,
        max_event_exposure_pct=max_event_exposure_pct,
        current_event_exposure_eur=current_event_exposure_eur,
        stake_rounding_step_eur=stake_rounding_step_eur,
        min_ev_pct=steam_min_ev_pct,
        max_sharp_vig=max_sharp_vig,
        max_ev_palpable_error=max_ev_palpable_error,
        signal_type=SignalType.STEAM,
        dedupe_key=dedupe_key,
        raise_on_rules_mismatch=raise_on_rules_mismatch,
    )
