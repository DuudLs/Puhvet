"""Deterministic calculation engine for devigging, +EV, sizing, and CLV."""

from src.engine.clv import calculate_clv, calculate_execution_slippage
from src.engine.devig import (
    ExcessiveVigError,
    calculate_overround,
    calculate_vig,
    devig_additive,
    devig_multiplicative,
    devig_odds,
    devig_power,
    devig_shin,
    worst_case_fair_probs,
)
from src.engine.sizing import (
    calculate_full_kelly_fraction,
    calculate_kelly_stake,
    round_stake_down,
)
from src.engine.strategies import (
    ProbObservation,
    RulesProfileMismatchError,
    SteamDetectionResult,
    calculate_ev_pct,
    detect_steam,
    evaluate_ev_signal,
    evaluate_steam_signal,
    is_palpable_error,
)

__all__ = [
    "ExcessiveVigError",
    "ProbObservation",
    "RulesProfileMismatchError",
    "SteamDetectionResult",
    "calculate_clv",
    "calculate_ev_pct",
    "calculate_execution_slippage",
    "calculate_full_kelly_fraction",
    "calculate_kelly_stake",
    "calculate_overround",
    "calculate_vig",
    "detect_steam",
    "devig_additive",
    "devig_multiplicative",
    "devig_odds",
    "devig_power",
    "devig_shin",
    "evaluate_ev_signal",
    "evaluate_steam_signal",
    "is_palpable_error",
    "round_stake_down",
    "worst_case_fair_probs",
]
