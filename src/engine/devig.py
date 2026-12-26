"""Deterministic vig-removal algorithms for 2-way and 3-way betting markets."""

from __future__ import annotations

import math

from scipy.optimize import brentq

from src.core.models import DevigMethod, DevigResult, RulesProfile

_ZERO_VIG_TOL = 1e-9
_SOLVER_TOL = 1e-12


class ExcessiveVigError(ValueError):
    """Raised when the sharp bookmaker market vig exceeds the configured maximum."""


def _validate_odds_map(odds_by_selection: dict[str, float]) -> dict[str, float]:
    """Validate decimal odds mapping and return implied probabilities."""
    if len(odds_by_selection) < 2:
        raise ValueError("odds_by_selection must contain at least 2 selections")

    implied: dict[str, float] = {}
    for selection, odds in odds_by_selection.items():
        if not selection:
            raise ValueError("Selection names must be non-empty")
        if not math.isfinite(odds) or odds <= 1.0:
            raise ValueError(f"Odds for {selection!r} must be finite and > 1.0, got {odds}")
        implied[selection] = 1.0 / odds

    overround = sum(implied.values())
    if overround < 1.0 - _ZERO_VIG_TOL:
        raise ValueError(
            f"Market overround must be >= 1.0 (got {overround:.6f}; negative vig market)"
        )
    return implied


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    """Normalize positive probabilities so they sum exactly to 1.0."""
    total = sum(probs.values())
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(f"Cannot normalize probabilities with total={total}")
    return {sel: prob / total for sel, prob in probs.items()}


def calculate_overround(odds_by_selection: dict[str, float]) -> float:
    """Compute market overround (sum of implied probabilities, clamped at 1.0 for float eps)."""
    implied = _validate_odds_map(odds_by_selection)
    overround = sum(implied.values())
    return 1.0 if overround < 1.0 else overround


def calculate_vig(odds_by_selection: dict[str, float]) -> float:
    """Compute sharp market vig as ``sum(1 / odds) - 1.0`` (clamped at 0.0 for zero-vig)."""
    return max(0.0, calculate_overround(odds_by_selection) - 1.0)


def devig_multiplicative(odds_by_selection: dict[str, float]) -> dict[str, float]:
    """Remove vig proportionally by dividing each implied probability by the overround."""
    implied = _validate_odds_map(odds_by_selection)
    return _normalize_probs(implied)


def devig_additive(odds_by_selection: dict[str, float]) -> dict[str, float]:
    """Remove vig equally across all outcomes by subtracting ``vig / n``."""
    implied = _validate_odds_map(odds_by_selection)
    n = len(implied)
    overround = max(1.0, sum(implied.values()))
    shift = (overround - 1.0) / n
    raw = {sel: prob - shift for sel, prob in implied.items()}
    for sel, prob in raw.items():
        if prob <= 0.0:
            raise ValueError(
                f"Additive devig produced non-positive probability ({prob:.6f}) for {sel!r}"
            )
    return _normalize_probs(raw)


def devig_power(odds_by_selection: dict[str, float]) -> dict[str, float]:
    """Remove vig using the Power method: solve ``sum(q_i ** k) == 1`` for ``k >= 1``."""
    implied = _validate_odds_map(odds_by_selection)
    q_values = list(implied.values())
    overround = sum(q_values)

    if overround <= 1.0 + _ZERO_VIG_TOL:
        return _normalize_probs(implied)

    def objective(k: float) -> float:
        return sum(q**k for q in q_values) - 1.0

    upper = 2.0
    while objective(upper) > 0.0:
        upper *= 2.0
        if upper > 1e6:
            raise ValueError("Power devig solver failed to bracket exponent k")

    k_star = float(brentq(objective, 1.0, upper, xtol=_SOLVER_TOL, rtol=_SOLVER_TOL))
    raw = {sel: q**k_star for sel, q in implied.items()}
    return _normalize_probs(raw)


def _shin_probs_for_z(q_values: list[float], overround: float, z: float) -> list[float]:
    """Compute unnormalized Shin probabilities for a given insider fraction ``z`` in [0, 1]."""
    result: list[float] = []
    for q in q_values:
        q_sq_over_s = (q * q) / overround
        radicand = z * z + 4.0 * (1.0 - z) * q_sq_over_s
        denom = math.sqrt(radicand) + z
        result.append((2.0 * q_sq_over_s) / denom)
    return result


def devig_shin(odds_by_selection: dict[str, float]) -> dict[str, float]:
    """Remove vig using Shin's insider-trading model for 2-way or N-way markets."""
    implied = _validate_odds_map(odds_by_selection)
    selections = list(implied.keys())
    q_values = [implied[s] for s in selections]
    overround = sum(q_values)

    if overround <= 1.0 + _ZERO_VIG_TOL:
        return _normalize_probs(implied)

    def objective(z: float) -> float:
        return sum(_shin_probs_for_z(q_values, overround, z)) - 1.0

    # Since every q_i in (0, 1): objective(0) = sqrt(S) - 1 > 0, objective(1) = sum(q^2)/S - 1 < 0.
    z_star = float(brentq(objective, 0.0, 1.0, xtol=_SOLVER_TOL, rtol=_SOLVER_TOL))
    probs = _shin_probs_for_z(q_values, overround, z_star)
    return _normalize_probs(dict(zip(selections, probs, strict=True)))


def worst_case_fair_probs(odds_by_selection: dict[str, float]) -> dict[str, float]:
    """Return conservative per-selection ``min(power_prob, shin_prob)`` probabilities."""
    p_power = devig_power(odds_by_selection)
    p_shin = devig_shin(odds_by_selection)
    return {sel: min(p_power[sel], p_shin[sel]) for sel in odds_by_selection}


def devig_odds(
    odds_by_selection: dict[str, float],
    method: DevigMethod,
    rules_profile: RulesProfile,
    sharp_book: str,
    max_sharp_vig: float = 0.04,
    target_selection: str | None = None,
) -> DevigResult:
    """Devig a sharp market and return a validated ``DevigResult``.

    Raises:
        ExcessiveVigError: If sharp market vig exceeds ``max_sharp_vig``.
        ValueError: If odds are invalid or ``target_selection`` is unknown.
    """
    if max_sharp_vig < 0.0 or not math.isfinite(max_sharp_vig):
        raise ValueError(f"max_sharp_vig must be finite and >= 0, got {max_sharp_vig}")
    if target_selection is not None and target_selection not in odds_by_selection:
        raise ValueError(f"Unknown target_selection: {target_selection!r}")

    overround = calculate_overround(odds_by_selection)
    vig = max(0.0, overround - 1.0)
    if vig > max_sharp_vig:
        raise ExcessiveVigError(
            f"Sharp vig {vig:.4f} exceeds max_sharp_vig {max_sharp_vig:.4f} for {sharp_book!r}"
        )

    if method == DevigMethod.POWER:
        fair_probs = devig_power(odds_by_selection)
    elif method == DevigMethod.SHIN:
        fair_probs = devig_shin(odds_by_selection)
    elif method == DevigMethod.MULTIPLICATIVE:
        fair_probs = devig_multiplicative(odds_by_selection)
    elif method == DevigMethod.ADDITIVE:
        fair_probs = devig_additive(odds_by_selection)
    elif method == DevigMethod.WORST_CASE:
        p_power = devig_power(odds_by_selection)
        p_shin = devig_shin(odds_by_selection)
        if target_selection is not None:
            ref_selection = target_selection
        else:
            ref_selection = min(odds_by_selection, key=lambda s: odds_by_selection[s])
        fair_probs = p_power if p_power[ref_selection] <= p_shin[ref_selection] else p_shin
    else:
        raise ValueError(f"Unsupported devig method: {method!r}")

    fair_odds = {sel: 1.0 / prob for sel, prob in fair_probs.items()}
    return DevigResult(
        method=method,
        rules_profile=rules_profile,
        sharp_book=sharp_book,
        fair_probs=fair_probs,
        fair_odds=fair_odds,
        overround=overround,
        vig=vig,
    )
