"""Background closing-line value (CLV) capture worker."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol

from src.core.models import DevigMethod
from src.db.repository import BettingRepository
from src.db.schema import OddsSnapshotRow
from src.engine.clv import calculate_clv
from src.engine.devig import (
    devig_additive,
    devig_multiplicative,
    devig_power,
    devig_shin,
    worst_case_fair_probs,
)

logger = logging.getLogger(__name__)


class DevigFn(Protocol):
    """Protocol for deterministic sharp-odds devigging functions."""

    def __call__(
        self,
        odds_by_selection: dict[str, float],
        method: DevigMethod,
    ) -> dict[str, float]: ...


_DEVIG_DISPATCH: dict[DevigMethod, Callable[[dict[str, float]], dict[str, float]]] = {
    DevigMethod.MULTIPLICATIVE: devig_multiplicative,
    DevigMethod.ADDITIVE: devig_additive,
    DevigMethod.POWER: devig_power,
    DevigMethod.SHIN: devig_shin,
    DevigMethod.WORST_CASE: worst_case_fair_probs,
}


def default_devig_odds(
    odds_by_selection: dict[str, float],
    method: DevigMethod = DevigMethod.WORST_CASE,
) -> dict[str, float]:
    """Deterministically convert decimal sharp odds into vig-free fair probabilities."""
    valid_odds = {sel: odds for sel, odds in odds_by_selection.items() if odds > 1.0}
    if not valid_odds:
        return {}
    if len(valid_odds) == 1:
        sel, odds = next(iter(valid_odds.items()))
        return {sel: 1.0 / odds}

    devig_impl = _DEVIG_DISPATCH[method]
    return devig_impl(valid_odds)


def _select_sharp_book_odds(
    snapshots: Sequence[OddsSnapshotRow],
    sharp_books: Sequence[str],
    target_selection: str,
) -> dict[str, float]:
    """Select the coherent single-book sharp odds map containing `target_selection`."""
    by_book: dict[str, list[OddsSnapshotRow]] = {}
    for snap in snapshots:
        if snap.odds_decimal > 1.0:
            by_book.setdefault(snap.bookmaker, []).append(snap)

    ordered_books = [b for b in sharp_books if b in by_book] + [
        b for b in by_book if b not in sharp_books
    ]
    for book in ordered_books:
        book_snaps = by_book[book]
        odds_map = {snap.selection: snap.odds_decimal for snap in book_snaps}
        if target_selection in odds_map:
            return odds_map
    return {}


class ClvWorker:
    """Periodic worker capturing sharp closing fair probability and CLV before kickoff."""

    def __init__(
        self,
        repository: BettingRepository,
        *,
        devig_method: DevigMethod | str = DevigMethod.WORST_CASE,
        sharp_books: Sequence[str] = ("pinnacle",),
        within_minutes: int = 2,
        poll_interval_seconds: float = 30.0,
        devig_fn: Callable[[dict[str, float], DevigMethod], dict[str, float]] | None = None,
    ) -> None:
        self._repository = repository
        self._devig_method = DevigMethod(devig_method)
        self._sharp_books = tuple(sharp_books)
        self._within_minutes = within_minutes
        self._poll_interval_seconds = poll_interval_seconds
        self._devig_fn = devig_fn or default_devig_odds

    async def run_once(self, now: datetime | None = None) -> int:
        """Compute and persist CLV for open bets within `within_minutes` of kickoff."""
        current_time = (
            datetime.now(UTC)
            if now is None
            else (now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC))
        )
        candidates = await self._repository.list_open_bets_for_clv(
            now=current_time,
            within_minutes=self._within_minutes,
        )
        updated_count = 0

        for bet, event in candidates:
            snapshots = await self._repository.get_latest_sharp_snapshots(
                canonical_event_id=bet.canonical_event_id,
                market=bet.market,
                sharp_books=self._sharp_books,
            )
            odds_map = _select_sharp_book_odds(
                snapshots=snapshots,
                sharp_books=self._sharp_books,
                target_selection=bet.selection,
            )
            if not odds_map:
                logger.debug(
                    "No sharp closing snapshots for bet=%s event=%s (%s %s)",
                    bet.id,
                    event.canonical_event_id,
                    bet.market,
                    bet.selection,
                )
                continue

            try:
                fair_probs = self._devig_fn(odds_map, self._devig_method)
                closing_fair_prob = fair_probs.get(bet.selection)
                if closing_fair_prob is None or not (0.0 < closing_fair_prob < 1.0):
                    continue
                clv_pct = calculate_clv(bet.placed_odds, closing_fair_prob)
            except ValueError as exc:
                logger.warning(
                    "Skipping CLV calculation for bet=%s event=%s: %s",
                    bet.id,
                    event.canonical_event_id,
                    exc,
                )
                continue

            await self._repository.update_bet_clv(
                bet_id=bet.id,
                closing_fair_prob=closing_fair_prob,
                clv_pct=clv_pct,
            )
            updated_count += 1

        return updated_count

    async def run_forever(
        self,
        stop_event: asyncio.Event | None = None,
        interval_seconds: float | None = None,
    ) -> None:
        """Run `run_once` on a fixed polling interval until stopped or cancelled."""
        sleep_seconds = (
            self._poll_interval_seconds if interval_seconds is None else interval_seconds
        )
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("ClvWorker cycle failed")

            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_seconds)
                    return
                except TimeoutError:
                    continue
            else:
                await asyncio.sleep(sleep_seconds)
