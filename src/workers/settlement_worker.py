"""Deterministic background worker for settling open paper and live bets."""

import asyncio
import logging
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from src.core.models import BetStatus, RulesProfile
from src.db.repository import OPEN_BET_STATUSES, BettingRepository
from src.db.schema import BetRow, CanonicalEventRow
from src.ingestion.base import ensure_utc
from src.ingestion.normalizer import EntityNormalizer, build_canonical_event_id
from src.ingestion.scores import EventScore, OddsApiScoresClient

logger = logging.getLogger(__name__)

SETTLE_ELIGIBLE_MODES: frozenset[str] = frozenset({"paper", "live", "real"})
_FLOAT_EPS = 1e-9

_TOTALS_SELECTION_RE = re.compile(r"^\s*(over|under)\s+([+-]?\d+(?:\.\d+)?)\s*$", re.IGNORECASE)
_SPREADS_SELECTION_RE = re.compile(r"^\s*(.+?)\s+([+-]?\d+(?:\.\d+)?)\s*$")


def _normalize_name(value: str) -> str:
    """Normalize team/selection text for deterministic comparison."""
    return " ".join(value.split()).casefold()


def _is_valid_completed_score(score: EventScore) -> bool:
    """Return True when an event score is completed and has finite numeric scores."""
    return (
        score.completed
        and score.home_score is not None
        and score.away_score is not None
        and math.isfinite(score.home_score)
        and math.isfinite(score.away_score)
    )


def calculate_pnl_eur(status: BetStatus, stake_eur: float, placed_odds: float) -> float:
    """Compute realized PnL in EUR deterministically for a settled bet outcome."""
    if status == BetStatus.WON:
        return round(stake_eur * (placed_odds - 1.0), 4)
    if status == BetStatus.LOST:
        return round(-stake_eur, 4)
    if status in (BetStatus.PUSHED, BetStatus.VOID):
        return 0.0
    raise ValueError(f"Unsupported settlement status for PnL calculation: {status!r}")


def _team_aliases(
    score: EventScore,
    event: CanonicalEventRow | None,
) -> tuple[set[str], set[str]]:
    """Return normalized name sets for home and away teams."""
    home_names = {_normalize_name(score.home_team)}
    away_names = {_normalize_name(score.away_team)}
    if event is not None:
        home_names.add(_normalize_name(event.home_team))
        away_names.add(_normalize_name(event.away_team))
    return home_names, away_names


def _evaluate_h2h(
    bet: BetRow,
    *,
    home_score: float,
    away_score: float,
    home_names: set[str],
    away_names: set[str],
) -> BetStatus:
    """Evaluate 2-way or 3-way moneyline/h2h outcome."""
    selection_key = _normalize_name(bet.selection)
    is_draw = abs(home_score - away_score) <= _FLOAT_EPS

    if selection_key == "draw":
        return BetStatus.WON if is_draw else BetStatus.LOST

    if selection_key in home_names:
        is_selected_home = True
    elif selection_key in away_names:
        is_selected_home = False
    else:
        raise ValueError(
            f"h2h selection {bet.selection!r} does not match home/away teams or 'Draw'"
        )

    if is_draw:
        if bet.rules_profile == RulesProfile.SOCCER_90M_3WAY.value:
            return BetStatus.LOST
        return BetStatus.PUSHED

    home_won = home_score > away_score
    return BetStatus.WON if (home_won if is_selected_home else not home_won) else BetStatus.LOST


def _evaluate_totals(
    bet: BetRow,
    *,
    home_score: float,
    away_score: float,
) -> BetStatus:
    """Evaluate Over/Under totals market outcome."""
    match = _TOTALS_SELECTION_RE.match(bet.selection)
    if match is None:
        raise ValueError(f"Unparseable totals selection: {bet.selection!r}")

    side = match.group(1).lower()
    line = float(match.group(2))
    total_points = home_score + away_score
    diff = total_points - line

    if abs(diff) <= _FLOAT_EPS:
        return BetStatus.PUSHED
    if side == "over":
        return BetStatus.WON if diff > 0.0 else BetStatus.LOST
    return BetStatus.WON if diff < 0.0 else BetStatus.LOST


def _evaluate_spreads(
    bet: BetRow,
    *,
    home_score: float,
    away_score: float,
    home_names: set[str],
    away_names: set[str],
) -> BetStatus:
    """Evaluate point spread / Asian handicap market outcome."""
    match = _SPREADS_SELECTION_RE.match(bet.selection)
    if match is None:
        raise ValueError(f"Unparseable spreads selection: {bet.selection!r}")

    team_name = _normalize_name(match.group(1))
    handicap = float(match.group(2))

    if team_name in home_names:
        adjusted_diff = (home_score + handicap) - away_score
    elif team_name in away_names:
        adjusted_diff = (away_score + handicap) - home_score
    else:
        raise ValueError(f"spreads team {match.group(1)!r} does not match home/away teams")

    if abs(adjusted_diff) <= _FLOAT_EPS:
        return BetStatus.PUSHED
    return BetStatus.WON if adjusted_diff > 0.0 else BetStatus.LOST


def evaluate_bet_outcome(
    bet: BetRow,
    score: EventScore,
    event: CanonicalEventRow | None = None,
) -> BetStatus:
    """Deterministically settle an open bet against a completed EventScore."""
    if not _is_valid_completed_score(score):
        raise ValueError(f"Event {score.canonical_event_id!r} is not completed with valid scores")

    assert score.home_score is not None and score.away_score is not None
    home_score = score.home_score
    away_score = score.away_score
    market = bet.market.strip().lower()
    home_names, away_names = _team_aliases(score, event)

    if market == "h2h":
        return _evaluate_h2h(
            bet,
            home_score=home_score,
            away_score=away_score,
            home_names=home_names,
            away_names=away_names,
        )
    if market == "totals":
        return _evaluate_totals(bet, home_score=home_score, away_score=away_score)
    if market == "spreads":
        return _evaluate_spreads(
            bet,
            home_score=home_score,
            away_score=away_score,
            home_names=home_names,
            away_names=away_names,
        )
    raise ValueError(f"Unsupported market for settlement: {bet.market!r}")


class SettlementWorker:
    """Background worker that settles open paper and live bets from completed scores."""

    def __init__(
        self,
        repository: BettingRepository,
        scores_client: OddsApiScoresClient,
        *,
        normalizer: EntityNormalizer | None = None,
        poll_interval_seconds: float = 300.0,
    ) -> None:
        self._repository = repository
        self._scores_client = scores_client
        self._normalizer = normalizer
        self._poll_interval_seconds = poll_interval_seconds

    async def _collect_finished_scores(
        self,
        sports: Sequence[str],
    ) -> dict[str, EventScore]:
        """Fetch scores for each unique sport and index completed events by canonical ID."""
        scores_by_canonical_id: dict[str, EventScore] = {}
        seen_sports: set[str] = set()

        for sport in sports:
            sport_key = sport.strip()
            if not sport_key or sport_key in seen_sports:
                continue
            seen_sports.add(sport_key)

            fetched = await self._scores_client.fetch_scores(sport_key)
            for score in fetched:
                if not _is_valid_completed_score(score):
                    continue
                scores_by_canonical_id[score.canonical_event_id] = score
                if self._normalizer is not None:
                    sport_family = score.sport_key.split("_", maxsplit=1)[0].lower()
                    resolved = await self._normalizer.resolve_event(
                        sport=sport_family,
                        league=score.sport_key,
                        home_team=score.home_team,
                        away_team=score.away_team,
                        commence_time=score.commence_time,
                        source="odds_api",
                    )
                    scores_by_canonical_id.setdefault(resolved.canonical_event_id, score)

        return scores_by_canonical_id

    async def run_once(
        self,
        sports: Sequence[str],
        *,
        now: datetime | None = None,
    ) -> int:
        """Settle all eligible open bets whose events have completed scores."""
        pending_bets = await self._repository.list_bets(status=BetStatus.PENDING.value)
        placed_bets = await self._repository.list_bets(status=BetStatus.PLACED.value)
        open_bets = [
            bet
            for bet in (*pending_bets, *placed_bets)
            if bet.status in OPEN_BET_STATUSES and bet.mode.strip().lower() in SETTLE_ELIGIBLE_MODES
        ]
        if not open_bets:
            return 0

        scores_by_canonical_id = await self._collect_finished_scores(sports)
        if not scores_by_canonical_id:
            return 0

        settled_at = ensure_utc(now) if now is not None else datetime.now(UTC)
        event_cache: dict[str, CanonicalEventRow | None] = {}
        settled_count = 0

        for bet in sorted(open_bets, key=lambda b: b.id):
            if bet.canonical_event_id not in event_cache:
                event_cache[bet.canonical_event_id] = await self._repository.get_canonical_event(
                    bet.canonical_event_id
                )
            event = event_cache[bet.canonical_event_id]

            score = scores_by_canonical_id.get(bet.canonical_event_id)
            if score is None and event is not None:
                derived_id = build_canonical_event_id(
                    event.league,
                    event.home_team,
                    event.away_team,
                    event.commence_time,
                )
                score = scores_by_canonical_id.get(derived_id)

            if score is None:
                continue

            try:
                outcome = evaluate_bet_outcome(bet, score, event=event)
                pnl_eur = calculate_pnl_eur(outcome, bet.stake_eur, bet.placed_odds)
            except ValueError as exc:
                logger.warning(
                    "Skipping settlement for bet=%s event=%s: %s",
                    bet.id,
                    bet.canonical_event_id,
                    exc,
                )
                continue

            updated = await self._repository.update_bet_status(
                bet.id,
                outcome.value,
                pnl_eur=pnl_eur,
                settled_at=settled_at,
            )
            if updated is not None:
                settled_count += 1

        return settled_count

    async def run_forever(
        self,
        sports: Sequence[str],
        stop_event: asyncio.Event | None = None,
        interval_seconds: float | None = None,
    ) -> None:
        """Run `run_once` periodically until `stop_event` is set or task cancelled."""
        sleep_seconds = (
            self._poll_interval_seconds if interval_seconds is None else interval_seconds
        )
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                await self.run_once(sports)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("SettlementWorker cycle failed")

            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_seconds)
                    return
                except TimeoutError:
                    continue
            else:
                await asyncio.sleep(sleep_seconds)


__all__ = [
    "SETTLE_ELIGIBLE_MODES",
    "SettlementWorker",
    "calculate_pnl_eur",
    "evaluate_bet_outcome",
]
