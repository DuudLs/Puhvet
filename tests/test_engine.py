"""Unit tests for the deterministic devig, +EV, sizing, steam, and CLV engine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.core.models import DevigMethod, DevigResult, RulesProfile, SignalType
from src.engine import (
    ExcessiveVigError,
    ProbObservation,
    RulesProfileMismatchError,
    calculate_clv,
    calculate_ev_pct,
    calculate_execution_slippage,
    calculate_full_kelly_fraction,
    calculate_kelly_stake,
    calculate_overround,
    calculate_vig,
    detect_steam,
    devig_additive,
    devig_multiplicative,
    devig_odds,
    devig_power,
    devig_shin,
    evaluate_ev_signal,
    evaluate_steam_signal,
    is_palpable_error,
    round_stake_down,
    worst_case_fair_probs,
)

# ---------------------------------------------------------------------------
# Devigging tests
# ---------------------------------------------------------------------------


def test_zero_vig_2way_and_3way_markets() -> None:
    two_way = {"home": 2.0, "away": 2.0}
    assert calculate_overround(two_way) == pytest.approx(1.0)
    assert calculate_vig(two_way) == pytest.approx(0.0)

    p_power_2 = devig_power(two_way)
    p_shin_2 = devig_shin(two_way)
    assert p_power_2["home"] == pytest.approx(0.5, abs=1e-9)
    assert p_power_2["away"] == pytest.approx(0.5, abs=1e-9)
    assert p_shin_2["home"] == pytest.approx(0.5, abs=1e-9)
    assert p_shin_2["away"] == pytest.approx(0.5, abs=1e-9)

    # 1/2 + 1/3 + 1/6 == 1.0 (subject to float rounding)
    three_way = {"home": 2.0, "draw": 3.0, "away": 6.0}
    assert calculate_vig(three_way) == pytest.approx(0.0, abs=1e-9)

    p_power_3 = devig_power(three_way)
    p_shin_3 = devig_shin(three_way)
    for sel, expected in (("home", 0.5), ("draw", 1.0 / 3.0), ("away", 1.0 / 6.0)):
        assert p_power_3[sel] == pytest.approx(expected, abs=1e-9)
        assert p_shin_3[sel] == pytest.approx(expected, abs=1e-9)

    result = devig_odds(
        three_way,
        method=DevigMethod.WORST_CASE,
        rules_profile=RulesProfile.SOCCER_90M_3WAY,
        sharp_book="pinnacle",
    )
    assert result.vig == pytest.approx(0.0, abs=1e-9)
    assert result.overround == pytest.approx(1.0, abs=1e-9)


def test_2way_power_shin_and_worst_case() -> None:
    # Favorite (1.25 -> q=0.80) vs underdog (4.00 -> q=0.25), vig = 5%
    odds = {"fav": 1.25, "dog": 4.00}
    p_power = devig_power(odds)
    p_shin = devig_shin(odds)

    assert sum(p_power.values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(p_shin.values()) == pytest.approx(1.0, abs=1e-9)

    # Power penalizes longshots more; Shin penalizes favorites more (equals additive in 2-way).
    assert p_shin["fav"] == pytest.approx(0.775, abs=1e-6)
    assert p_shin["dog"] == pytest.approx(0.225, abs=1e-6)
    assert p_power["fav"] > p_shin["fav"]
    assert p_power["dog"] < p_shin["dog"]

    wc = worst_case_fair_probs(odds)
    assert wc["fav"] == pytest.approx(p_shin["fav"])
    assert wc["dog"] == pytest.approx(p_power["dog"])
    assert sum(wc.values()) < 1.0

    # Target selection picks the more conservative underlying distribution
    res_fav = devig_odds(
        odds,
        method=DevigMethod.WORST_CASE,
        rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
        sharp_book="pinnacle",
        max_sharp_vig=0.06,
        target_selection="fav",
    )
    assert res_fav.method == DevigMethod.WORST_CASE
    assert res_fav.fair_probs["fav"] == pytest.approx(p_shin["fav"])

    res_dog = devig_odds(
        odds,
        method=DevigMethod.WORST_CASE,
        rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
        sharp_book="pinnacle",
        max_sharp_vig=0.06,
        target_selection="dog",
    )
    assert res_dog.fair_probs["dog"] == pytest.approx(p_power["dog"])

    # Without target_selection, chooses the distribution more conservative on the favorite
    res_market = devig_odds(
        odds,
        method=DevigMethod.WORST_CASE,
        rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
        sharp_book="pinnacle",
        max_sharp_vig=0.06,
    )
    assert res_market.fair_probs["fav"] == pytest.approx(p_shin["fav"])


def test_3way_power_shin_and_heavy_underdogs() -> None:
    # Typical 3-way soccer market (~3.5% vig)
    soccer_odds = {"home": 2.05, "draw": 3.55, "away": 3.80}
    p_power = devig_power(soccer_odds)
    p_shin = devig_shin(soccer_odds)
    p_mult = devig_multiplicative(soccer_odds)
    p_add = devig_additive(soccer_odds)

    for dist in (p_power, p_shin, p_mult, p_add):
        assert sum(dist.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 < prob < 1.0 for prob in dist.values())

    # Heavy underdog 3-way market (~2.9% vig) where additive would distort or fail
    heavy_3way = {"home": 1.05, "draw": 15.0, "away": 100.0}
    p_pow_heavy = devig_power(heavy_3way)
    p_shin_heavy = devig_shin(heavy_3way)

    assert sum(p_pow_heavy.values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(p_shin_heavy.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(0.0 < prob < 1.0 for prob in p_pow_heavy.values())
    assert all(0.0 < prob < 1.0 for prob in p_shin_heavy.values())
    assert p_pow_heavy["away"] < 1.0 / heavy_3way["away"]
    assert p_shin_heavy["away"] < 1.0 / heavy_3way["away"]

    wc_heavy = worst_case_fair_probs(heavy_3way)
    assert wc_heavy["away"] == pytest.approx(min(p_pow_heavy["away"], p_shin_heavy["away"]))

    # Extreme underdog 3-way market (~3.8% vig): vig/3 > 0.01 breaks additive,
    # while Power and Shin both remain strictly positive.
    extreme_3way = {"home": 1.04, "draw": 15.0, "away": 100.0}
    assert all(0.0 < prob < 1.0 for prob in devig_power(extreme_3way).values())
    assert all(0.0 < prob < 1.0 for prob in devig_shin(extreme_3way).values())
    with pytest.raises(ValueError, match="non-positive probability"):
        devig_additive(extreme_3way)

    # Heavy underdog 2-way market
    heavy_2way = {"fav": 1.05, "dog": 15.0}
    res = devig_odds(
        heavy_2way,
        method=DevigMethod.POWER,
        rules_profile=RulesProfile.MMA_2WAY_PUSH_ON_DRAW,
        sharp_book="pinnacle",
    )
    assert sum(res.fair_probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert res.fair_probs["dog"] > 0.0


def test_devig_excessive_vig_blocks_and_invalid_inputs() -> None:
    high_vig_odds = {"home": 1.80, "away": 1.85}  # ~9.6% vig > 4%
    assert calculate_vig(high_vig_odds) > 0.04

    with pytest.raises(ExcessiveVigError):
        devig_odds(
            high_vig_odds,
            method=DevigMethod.WORST_CASE,
            rules_profile=RulesProfile.BASKETBALL_INCL_OT,
            sharp_book="pinnacle",
            max_sharp_vig=0.04,
        )

    # Invalid / arb markets
    with pytest.raises(ValueError):
        devig_power({"home": 2.1, "away": 2.1})
    with pytest.raises(ValueError):
        devig_power({"only_one": 2.0})
    with pytest.raises(ValueError):
        devig_shin({"home": 1.0, "away": 2.0})
    with pytest.raises(ValueError):
        devig_odds(
            {"home": 1.95, "away": 1.95},
            method=DevigMethod.POWER,
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            sharp_book="pinnacle",
            target_selection="draw",
        )


# ---------------------------------------------------------------------------
# Strategy (+EV, rules mismatch, palpable error, vig block, steam) tests
# ---------------------------------------------------------------------------


def _sample_devig_result(
    vig: float = 0.025,
    rules_profile: RulesProfile = RulesProfile.SOCCER_90M_3WAY,
) -> DevigResult:
    # Construct valid DevigResult matching exact probabilities for deterministic assertions
    fair_probs = {"home": 0.50, "draw": 0.30, "away": 0.20}
    fair_odds = {k: 1.0 / v for k, v in fair_probs.items()}
    return DevigResult(
        method=DevigMethod.WORST_CASE,
        rules_profile=rules_profile,
        sharp_book="pinnacle",
        fair_probs=fair_probs,
        fair_odds=fair_odds,
        overround=1.0 + vig,
        vig=vig,
    )


def test_calculate_ev_pct_and_evaluate_ev_signal() -> None:
    assert calculate_ev_pct(2.10, 0.50) == pytest.approx(0.05)
    assert calculate_ev_pct(1.90, 0.50) == pytest.approx(-0.05)

    devig = _sample_devig_result(vig=0.025, rules_profile=RulesProfile.SOCCER_90M_3WAY)
    signal = evaluate_ev_signal(
        canonical_event_id="epl_arsenal_chelsea_2026",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="olybet",
        offered_odds=2.12,  # +6% EV
        soft_rules_profile=RulesProfile.SOCCER_90M_3WAY,
        devig_result=devig,
        bankroll_eur=1000.0,
        kelly_fraction=0.25,
        max_event_exposure_pct=0.03,
        stake_rounding_step_eur=5.0,
    )

    assert signal is not None
    assert signal.signal_type == SignalType.EV
    assert signal.dedupe_key == "epl_arsenal_chelsea_2026:h2h:home:olybet"
    assert signal.ev_pct == pytest.approx(0.06)
    assert signal.fair_prob == pytest.approx(0.50)
    assert signal.fair_odds == pytest.approx(2.0)
    assert signal.sharp_vig == pytest.approx(0.025)
    # Full Kelly = 0.06 / 1.12 = 0.05357; 0.25 * 1000 * 0.05357 = 13.39 -> rounds down to 10.0
    assert signal.recommended_stake_eur == pytest.approx(10.0)


def test_evaluate_ev_signal_blocks_below_threshold_palpable_and_high_vig() -> None:
    devig = _sample_devig_result(vig=0.025)

    # Below min_ev_pct (0.025): offered 2.04 -> +2.0% EV
    low_ev = evaluate_ev_signal(
        canonical_event_id="evt-1",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="olybet",
        offered_odds=2.04,
        soft_rules_profile=RulesProfile.SOCCER_90M_3WAY,
        devig_result=devig,
        min_ev_pct=0.025,
    )
    assert low_ev is None

    # Palpable error: offered 2.50 -> +25% EV > 20%
    assert is_palpable_error(0.25, 0.20) is True
    assert is_palpable_error(0.20, 0.20) is False
    palp = evaluate_ev_signal(
        canonical_event_id="evt-1",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="olybet",
        offered_odds=2.50,
        soft_rules_profile=RulesProfile.SOCCER_90M_3WAY,
        devig_result=devig,
        max_ev_palpable_error=0.20,
    )
    assert palp is None

    # Sharp vig > max_sharp_vig blocked
    high_vig_devig = _sample_devig_result(vig=0.045)
    vig_blocked = evaluate_ev_signal(
        canonical_event_id="evt-1",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="olybet",
        offered_odds=2.12,
        soft_rules_profile=RulesProfile.SOCCER_90M_3WAY,
        devig_result=high_vig_devig,
        max_sharp_vig=0.04,
    )
    assert vig_blocked is None


def test_evaluate_ev_signal_rules_profile_mismatch() -> None:
    devig = _sample_devig_result(rules_profile=RulesProfile.SOCCER_90M_3WAY)

    with pytest.raises(RulesProfileMismatchError):
        evaluate_ev_signal(
            canonical_event_id="evt-1",
            sport="soccer",
            league="soccer_epl",
            market="h2h",
            selection="home",
            bookmaker="olybet",
            offered_odds=2.12,
            soft_rules_profile=RulesProfile.BASKETBALL_INCL_OT,
            devig_result=devig,
        )

    blocked = evaluate_ev_signal(
        canonical_event_id="evt-1",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="olybet",
        offered_odds=2.12,
        soft_rules_profile=RulesProfile.BASKETBALL_INCL_OT,
        devig_result=devig,
        raise_on_rules_mismatch=False,
    )
    assert blocked is None


def test_steam_detection_and_signal() -> None:
    t0 = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)

    # Rapid +5% fair probability jump within 6 minutes
    observations = [
        ProbObservation(timestamp=t0, fair_prob=0.45),
        ProbObservation(timestamp=t0 + timedelta(minutes=3), fair_prob=0.47),
        ProbObservation(timestamp=t0 + timedelta(minutes=6), fair_prob=0.50),
    ]
    steam = detect_steam(observations, min_prob_shift=0.03, window_minutes=10.0)
    assert steam is not None
    assert steam.detected is True
    assert steam.prob_shift == pytest.approx(0.05)
    assert steam.direction == "shortening"
    assert steam.window_seconds == pytest.approx(360.0)

    # Slow move spread over 25 minutes falls outside 10-minute window
    slow_observations = [
        (t0, 0.45),
        (t0 + timedelta(minutes=25), 0.50),
    ]
    assert detect_steam(slow_observations, min_prob_shift=0.03, window_minutes=10.0) is None

    # Drifting ignored when require_shortening=True, detected when False
    drift_observations = [
        (t0, 0.52),
        (t0 + timedelta(minutes=4), 0.47),
    ]
    assert detect_steam(drift_observations, min_prob_shift=0.03, window_minutes=10.0) is None
    drift_res = detect_steam(
        drift_observations,
        min_prob_shift=0.03,
        window_minutes=10.0,
        require_shortening=False,
    )
    assert drift_res is not None
    assert drift_res.direction == "drifting"
    assert drift_res.prob_shift == pytest.approx(-0.05)

    # Evaluate steam signal using lower steam_min_ev_pct (0.015)
    devig = _sample_devig_result(vig=0.02)
    steam_sig = evaluate_steam_signal(
        observations=observations,
        canonical_event_id="evt-steam",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="coolbet",
        offered_odds=2.04,  # +2.0% EV (< 2.5% normal min, >= 1.5% steam min)
        soft_rules_profile=RulesProfile.SOCCER_90M_3WAY,
        devig_result=devig,
        bankroll_eur=2000.0,
        steam_min_ev_pct=0.015,
    )
    assert steam_sig is not None
    assert steam_sig.signal_type == SignalType.STEAM
    assert steam_sig.ev_pct == pytest.approx(0.02)
    assert steam_sig.recommended_stake_eur == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Kelly sizing and event exposure cap tests
# ---------------------------------------------------------------------------


def test_kelly_rounding_and_event_exposure_cap() -> None:
    assert round_stake_down(14.99, 5.0) == 10.0
    assert round_stake_down(15.0, 5.0) == 15.0
    assert round_stake_down(4.99, 5.0) == 0.0
    assert round_stake_down(0.0, 5.0) == 0.0

    # Non-positive EV yields 0.0
    assert calculate_full_kelly_fraction(1.90, 0.50) == 0.0
    assert calculate_kelly_stake(1.90, 0.50, bankroll_eur=1000.0) == 0.0

    # Bankroll 1000, max_event_exposure_pct = 0.03 -> 30.0 EUR cap.
    # Offered 2.20, fair_prob 0.50 -> EV = 0.10, full Kelly = 0.10/1.20 = 0.083333.
    # Quarter Kelly = 20.833 EUR -> rounded down to 20.0 EUR.
    stake_fresh = calculate_kelly_stake(
        offered_odds=2.20,
        fair_prob=0.50,
        bankroll_eur=1000.0,
        kelly_fraction=0.25,
        max_event_exposure_pct=0.03,
        current_event_exposure_eur=0.0,
        stake_rounding_step_eur=5.0,
    )
    assert stake_fresh == 20.0

    # With 18.0 EUR already open on the event, remaining cap = 12.0 EUR -> rounds down to 10.0 EUR
    stake_partial = calculate_kelly_stake(
        offered_odds=2.20,
        fair_prob=0.50,
        bankroll_eur=1000.0,
        kelly_fraction=0.25,
        max_event_exposure_pct=0.03,
        current_event_exposure_eur=18.0,
        stake_rounding_step_eur=5.0,
    )
    assert stake_partial == 10.0
    assert 18.0 + stake_partial <= 1000.0 * 0.03

    # With 27.0 EUR open, remaining = 3.0 EUR (< 5.0 EUR step) -> rounds down to 0.0 EUR
    stake_tight = calculate_kelly_stake(
        offered_odds=2.20,
        fair_prob=0.50,
        bankroll_eur=1000.0,
        kelly_fraction=0.25,
        max_event_exposure_pct=0.03,
        current_event_exposure_eur=27.0,
        stake_rounding_step_eur=5.0,
    )
    assert stake_tight == 0.0

    # When already at or above cap, returns 0.0
    assert (
        calculate_kelly_stake(
            offered_odds=2.20,
            fair_prob=0.50,
            bankroll_eur=1000.0,
            max_event_exposure_pct=0.03,
            current_event_exposure_eur=30.0,
        )
        == 0.0
    )

    # Raw Kelly exceeding cap is capped before rounding:
    # Offered 2.36, fair 0.50 -> EV 0.18, full = 0.18/1.36 = 0.13235,
    # quarter * 2000 = 66.18 > 60.0 cap
    stake_capped = calculate_kelly_stake(
        offered_odds=2.36,
        fair_prob=0.50,
        bankroll_eur=2000.0,
        kelly_fraction=0.25,
        max_event_exposure_pct=0.03,
        current_event_exposure_eur=0.0,
        stake_rounding_step_eur=5.0,
    )
    assert stake_capped == 60.0

    # When 0.25x Kelly raw stake < 5.0 EUR (e.g. 4.20 EUR -> rounds down to 0 EUR),
    # calculate_kelly_stake returns 0.0 and evaluate_ev_signal filters the signal out.
    # Bankroll 1000, offered 2.08, fair_prob 0.50 -> EV = 4%, full Kelly = 0.04/1.08 = 0.037037,
    # 0.25x Kelly = 9.26 -> with bankroll 450, 0.25x Kelly = 4.17 EUR (< 5 EUR step -> 0.0 EUR)
    assert (
        calculate_kelly_stake(
            offered_odds=2.08,
            fair_prob=0.50,
            bankroll_eur=450.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            stake_rounding_step_eur=5.0,
        )
        == 0.0
    )
    devig = _sample_devig_result(vig=0.02)
    filtered_zero_stake = evaluate_ev_signal(
        canonical_event_id="evt-small-stake",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="home",
        bookmaker="olybet",
        offered_odds=2.08,
        soft_rules_profile=RulesProfile.SOCCER_90M_3WAY,
        devig_result=devig,
        bankroll_eur=450.0,
        kelly_fraction=0.25,
        max_event_exposure_pct=0.03,
        stake_rounding_step_eur=5.0,
        min_ev_pct=0.025,
    )
    assert filtered_zero_stake is None


# ---------------------------------------------------------------------------
# CLV and execution slippage tests
# ---------------------------------------------------------------------------


def test_clv_and_execution_slippage() -> None:
    assert calculate_clv(placed_odds=2.10, closing_fair_prob=0.50) == pytest.approx(0.05)
    assert calculate_clv(placed_odds=2.00, closing_fair_prob=0.50) == pytest.approx(0.0)
    assert calculate_clv(placed_odds=1.90, closing_fair_prob=0.50) == pytest.approx(-0.05)

    assert calculate_execution_slippage(placed_odds=2.00, signal_odds=2.00) == pytest.approx(0.0)
    assert calculate_execution_slippage(placed_odds=1.90, signal_odds=2.00) == pytest.approx(-0.05)
    assert calculate_execution_slippage(placed_odds=2.10, signal_odds=2.00) == pytest.approx(0.05)

    with pytest.raises(ValueError):
        calculate_clv(1.0, 0.5)
    with pytest.raises(ValueError):
        calculate_clv(2.0, 1.0)
    with pytest.raises(ValueError):
        calculate_execution_slippage(2.0, 1.0)
