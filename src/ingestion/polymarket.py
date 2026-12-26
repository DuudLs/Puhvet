"""Read-only Polymarket CLOB client with multi-level VWAP, spread, and fee pricing."""

import logging
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.models import OddsSnapshot, RulesProfile
from src.ingestion.base import (
    FetchOddsResult,
    NormalizedEvent,
    OddsProvider,
    ProviderHealth,
    ensure_utc,
    map_rules_profile,
)
from src.ingestion.normalizer import EntityNormalizer

logger = logging.getLogger(__name__)

DEFAULT_POLYMARKET_CLOB_URL = "https://clob.polymarket.com"
DEFAULT_STAKE_EUR = 100.0
DEFAULT_TAKER_FEE_RATE = 0.02
DEFAULT_EUR_TO_USD = 1.0


class _PolymarketModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True, allow_inf_nan=False)


class OrderbookLevel(_PolymarketModel):
    """Single price/size level in a Polymarket CLOB orderbook."""

    price: float = Field(gt=0.0, lt=1.0)
    size: float = Field(gt=0.0)


class PolymarketOrderbook(_PolymarketModel):
    """Normalized Polymarket CLOB orderbook for a binary outcome token."""

    market: str = ""
    asset_id: str
    bids: list[OrderbookLevel] = Field(default_factory=list)
    asks: list[OrderbookLevel] = Field(default_factory=list)
    timestamp: datetime | None = None


class PolymarketExecutionQuote(_PolymarketModel):
    """VWAP execution quote for a target stake size in EUR with spread & fee metrics."""

    token_id: str
    side: Literal["buy", "sell"] = "buy"
    stake_eur: float = Field(gt=0.0)
    stake_quote: float = Field(gt=0.0)
    best_bid: float | None = None
    best_ask: float | None = None
    midpoint: float | None = None
    spread: float | None = None
    vwap_price: float | None = None
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE_RATE, ge=0.0, lt=1.0)
    spread_adjustment: float | None = None
    effective_price: float | None = None
    effective_odds_decimal: float | None = None
    shares_filled: float = Field(default=0.0, ge=0.0)
    filled_quote: float = Field(default=0.0, ge=0.0)
    filled_eur: float = Field(default=0.0, ge=0.0)
    unfilled_eur: float = Field(default=0.0, ge=0.0)
    levels_consumed: int = Field(default=0, ge=0)
    sufficient_liquidity: bool = False
    reason: str | None = None


class PolymarketMarketSpec(_PolymarketModel):
    """Metadata describing a Polymarket outcome token to poll and normalize."""

    token_id: str
    sport: str
    league: str
    home_team: str
    away_team: str
    commence_time: datetime
    selection: str
    market: str = "h2h"
    canonical_event_id: str | None = None
    line: float | None = None
    side: Literal["buy", "sell"] = "buy"
    rules_profile: RulesProfile | None = None


def _parse_levels(raw_levels: Sequence[Mapping[str, Any]]) -> list[OrderbookLevel]:
    parsed: list[OrderbookLevel] = []
    for item in raw_levels:
        price = float(item["price"])
        size = float(item["size"])
        if 0.0 < price < 1.0 and size > 0.0:
            parsed.append(OrderbookLevel(price=price, size=size))
    return parsed


def _parse_book_timestamp(raw_ts: Any) -> datetime | None:
    if raw_ts is None or raw_ts == "":
        return None
    if isinstance(raw_ts, (int, float)):
        # Polymarket timestamps may be epoch seconds or milliseconds
        seconds = float(raw_ts) / 1000.0 if float(raw_ts) > 1e12 else float(raw_ts)
        return datetime.fromtimestamp(seconds, tz=UTC)
    if isinstance(raw_ts, str):
        stripped = raw_ts.strip()
        if stripped.isdigit():
            val = float(stripped)
            seconds = val / 1000.0 if val > 1e12 else val
            return datetime.fromtimestamp(seconds, tz=UTC)
        return ensure_utc(datetime.fromisoformat(stripped.replace("Z", "+00:00")))
    return None


def calculate_vwap_execution(
    orderbook: PolymarketOrderbook,
    stake_eur: float = DEFAULT_STAKE_EUR,
    *,
    side: Literal["buy", "sell"] = "buy",
    fee_rate: float = DEFAULT_TAKER_FEE_RATE,
    eur_to_usd: float = DEFAULT_EUR_TO_USD,
    max_spread: float | None = None,
) -> PolymarketExecutionQuote:
    """Compute true VWAP execution price and effective decimal odds across book levels.

    Walks `asks` (for `buy`) or `bids` (for `sell`) until `stake_eur * eur_to_usd`
    notional quote volume is filled, computes `vwap_price`, measures `spread` and
    `spread_adjustment` relative to midpoint (or best quote), and applies `fee_rate`.
    Handles empty or thin books cleanly by returning `sufficient_liquidity=False`.
    """
    if stake_eur <= 0.0:
        raise ValueError("stake_eur must be > 0")
    if eur_to_usd <= 0.0:
        raise ValueError("eur_to_usd must be > 0")
    if not (0.0 <= fee_rate < 1.0):
        raise ValueError("fee_rate must be in [0, 1)")

    bids_sorted = sorted(orderbook.bids, key=lambda lvl: lvl.price, reverse=True)
    asks_sorted = sorted(orderbook.asks, key=lambda lvl: lvl.price)

    best_bid = bids_sorted[0].price if bids_sorted else None
    best_ask = asks_sorted[0].price if asks_sorted else None
    midpoint = (
        (best_ask + best_bid) / 2.0 if (best_ask is not None and best_bid is not None) else None
    )
    spread = (best_ask - best_bid) if (best_ask is not None and best_bid is not None) else None

    stake_quote = stake_eur * eur_to_usd
    book_side = asks_sorted if side == "buy" else bids_sorted

    if not book_side:
        return PolymarketExecutionQuote(
            token_id=orderbook.asset_id,
            side=side,
            stake_eur=stake_eur,
            stake_quote=stake_quote,
            best_bid=best_bid,
            best_ask=best_ask,
            midpoint=midpoint,
            spread=spread,
            fee_rate=fee_rate,
            unfilled_eur=stake_eur,
            sufficient_liquidity=False,
            reason=f"empty_{'asks' if side == 'buy' else 'bids'}",
        )

    remaining_quote = stake_quote
    filled_quote = 0.0
    shares_filled = 0.0
    levels_consumed = 0

    for level in book_side:
        if remaining_quote <= 1e-12:
            break
        level_notional = level.price * level.size
        take_quote = min(remaining_quote, level_notional)
        take_shares = take_quote / level.price
        filled_quote += take_quote
        shares_filled += take_shares
        remaining_quote -= take_quote
        levels_consumed += 1

    vwap_price = filled_quote / shares_filled if shares_filled > 0.0 else None
    filled_eur = filled_quote / eur_to_usd
    unfilled_eur = max(0.0, remaining_quote / eur_to_usd)
    has_full_depth = remaining_quote <= 1e-9

    spread_adjustment: float | None = None
    if vwap_price is not None:
        if midpoint is not None:
            spread_adjustment = (
                (vwap_price - midpoint) if side == "buy" else (midpoint - vwap_price)
            )
        elif side == "buy" and best_ask is not None:
            spread_adjustment = vwap_price - best_ask
        elif side == "sell" and best_bid is not None:
            spread_adjustment = best_bid - vwap_price

    effective_price: float | None = None
    if vwap_price is not None:
        effective_price = (
            vwap_price * (1.0 + fee_rate) if side == "buy" else vwap_price * (1.0 - fee_rate)
        )

    reason: str | None = None
    sufficient = has_full_depth

    if not has_full_depth:
        reason = "insufficient_liquidity"
    elif max_spread is not None and spread is not None and spread > max_spread:
        sufficient = False
        reason = "spread_too_wide"
    elif effective_price is None or not (0.0 < effective_price < 1.0):
        sufficient = False
        reason = "effective_price_out_of_bounds"

    effective_odds_decimal = (
        1.0 / effective_price
        if sufficient and effective_price is not None and 0.0 < effective_price < 1.0
        else None
    )

    return PolymarketExecutionQuote(
        token_id=orderbook.asset_id,
        side=side,
        stake_eur=stake_eur,
        stake_quote=stake_quote,
        best_bid=best_bid,
        best_ask=best_ask,
        midpoint=midpoint,
        spread=spread,
        vwap_price=vwap_price,
        fee_rate=fee_rate,
        spread_adjustment=spread_adjustment,
        effective_price=effective_price,
        effective_odds_decimal=effective_odds_decimal,
        shares_filled=shares_filled,
        filled_quote=filled_quote,
        filled_eur=filled_eur,
        unfilled_eur=unfilled_eur,
        levels_consumed=levels_consumed,
        sufficient_liquidity=sufficient,
        reason=reason,
    )


class PolymarketClient(OddsProvider):
    """Read-only async client for the Polymarket CLOB orderbook API."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_POLYMARKET_CLOB_URL,
        stake_eur: float = DEFAULT_STAKE_EUR,
        fee_rate: float = DEFAULT_TAKER_FEE_RATE,
        eur_to_usd: float = DEFAULT_EUR_TO_USD,
        max_spread: float | None = None,
        normalizer: EntityNormalizer | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._stake_eur = stake_eur
        self._fee_rate = fee_rate
        self._eur_to_usd = eur_to_usd
        self._max_spread = max_spread
        self.normalizer = normalizer or EntityNormalizer()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            transport=transport,
            timeout=timeout,
        )

    @property
    def name(self) -> str:
        """Provider identifier."""
        return "polymarket"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying AsyncClient when owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def fetch_orderbook(self, token_id: str) -> PolymarketOrderbook:
        """Fetch a read-only CLOB orderbook for a given outcome token_id."""
        response = await self._client.get("/book", params={"token_id": token_id})
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping from Polymarket /book, got {type(data).__name__}")

        return PolymarketOrderbook(
            market=str(data.get("market") or ""),
            asset_id=str(data.get("asset_id") or token_id),
            bids=_parse_levels(data.get("bids", [])),
            asks=_parse_levels(data.get("asks", [])),
            timestamp=_parse_book_timestamp(data.get("timestamp")),
        )

    async def quote_execution(
        self,
        token_id: str,
        *,
        stake_eur: float | None = None,
        side: Literal["buy", "sell"] = "buy",
        fee_rate: float | None = None,
        eur_to_usd: float | None = None,
    ) -> PolymarketExecutionQuote:
        """Fetch orderbook and calculate VWAP execution price for a EUR stake."""
        book = await self.fetch_orderbook(token_id)
        return calculate_vwap_execution(
            book,
            stake_eur=self._stake_eur if stake_eur is None else stake_eur,
            side=side,
            fee_rate=self._fee_rate if fee_rate is None else fee_rate,
            eur_to_usd=self._eur_to_usd if eur_to_usd is None else eur_to_usd,
            max_spread=self._max_spread,
        )

    async def fetch_odds(
        self,
        sport: str | None = None,
        *,
        markets: Sequence[PolymarketMarketSpec] = (),
        stake_eur: float | None = None,
        session: AsyncSession | None = None,
        **_kwargs: Any,
    ) -> FetchOddsResult:
        """Fetch Polymarket CLOB orderbooks and emit VWAP-adjusted OddsSnapshots."""
        target_stake = self._stake_eur if stake_eur is None else stake_eur
        started = time.perf_counter()
        events_by_id: dict[str, NormalizedEvent] = {}
        snapshots: list[OddsSnapshot] = []
        skipped_illiquid: list[dict[str, Any]] = []
        quotes: list[PolymarketExecutionQuote] = []
        fetch_ts = datetime.now(UTC)

        for spec in markets:
            if sport is not None and spec.sport.strip().lower() != sport.strip().lower():
                continue

            book = await self.fetch_orderbook(spec.token_id)
            quote = calculate_vwap_execution(
                book,
                stake_eur=target_stake,
                side=spec.side,
                fee_rate=self._fee_rate,
                eur_to_usd=self._eur_to_usd,
                max_spread=self._max_spread,
            )
            quotes.append(quote)

            rules_profile = spec.rules_profile or map_rules_profile(spec.league or spec.sport)
            resolved = await self.normalizer.resolve_event(
                sport=spec.sport,
                league=spec.league,
                home_team=spec.home_team,
                away_team=spec.away_team,
                commence_time=spec.commence_time,
                source=self.name,
                session=session,
            )
            canonical_event_id = spec.canonical_event_id or resolved.canonical_event_id

            if canonical_event_id not in events_by_id:
                events_by_id[canonical_event_id] = NormalizedEvent(
                    canonical_event_id=canonical_event_id,
                    source_event_id=book.market or spec.token_id,
                    sport=spec.sport,
                    league=spec.league,
                    home_team=resolved.home_team,
                    away_team=resolved.away_team,
                    commence_time=ensure_utc(spec.commence_time),
                    rules_profile=rules_profile,
                )

            if not quote.sufficient_liquidity or quote.effective_odds_decimal is None:
                logger.info(
                    "Skipping illiquid Polymarket token %s (%s): filled %.2f/%.2f EUR",
                    spec.token_id,
                    quote.reason,
                    quote.filled_eur,
                    quote.stake_eur,
                )
                skipped_illiquid.append(
                    {
                        "token_id": spec.token_id,
                        "reason": quote.reason,
                        "filled_eur": quote.filled_eur,
                        "stake_eur": quote.stake_eur,
                    }
                )
                continue

            selection_clean = " ".join(spec.selection.split())
            selection_folded = selection_clean.casefold()
            if selection_folded == " ".join(spec.home_team.split()).casefold():
                selection_name = resolved.home_team
            elif selection_folded == " ".join(spec.away_team.split()).casefold():
                selection_name = resolved.away_team
            else:
                selection_name = selection_clean

            snapshots.append(
                OddsSnapshot(
                    canonical_event_id=canonical_event_id,
                    bookmaker=self.name,
                    market=spec.market,
                    selection=selection_name,
                    odds_decimal=quote.effective_odds_decimal,
                    line=spec.line,
                    rules_profile=rules_profile,
                    is_sharp=False,
                    captured_at=book.timestamp or fetch_ts,
                )
            )

        latency_ms = (time.perf_counter() - started) * 1000.0
        return FetchOddsResult(
            provider=self.name,
            events=list(events_by_id.values()),
            snapshots=snapshots,
            quota=None,
            health=ProviderHealth(
                provider=self.name,
                healthy=True,
                last_fetch_at=fetch_ts,
                latency_ms=latency_ms,
            ),
            metadata={
                "quotes": [q.model_dump() for q in quotes],
                "skipped_illiquid": skipped_illiquid,
            },
        )
