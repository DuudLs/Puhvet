"""Async The Odds API client with tiered polling, quota monitoring, and rules mapping."""

import logging
import time
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Self

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.models import OddsSnapshot
from src.ingestion.base import (
    FetchOddsResult,
    NormalizedEvent,
    OddsProvider,
    ProviderHealth,
    QuotaAlert,
    UnsupportedSportError,
    ensure_utc,
    map_rules_profile,
)
from src.ingestion.normalizer import EntityNormalizer

logger = logging.getLogger(__name__)

DEFAULT_ODDS_API_BASE_URL = "https://api.the-odds-api.com"
DEFAULT_SHARP_SOURCES: frozenset[str] = frozenset({"pinnacle", "betfair_ex_eu"})

POLL_INTERVAL_IMMINENT_SECONDS = 15
POLL_INTERVAL_NEAR_SECONDS = 180
POLL_INTERVAL_FAR_SECONDS = 1800
LOW_QUOTA_THRESHOLD_PCT = 15.0


def _parse_iso_datetime(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    return ensure_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))


def _parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(float(value.strip()))
    except ValueError:
        return None
    return max(0, parsed)


def get_poll_interval_seconds(
    commence_time: datetime,
    now: datetime | None = None,
) -> int:
    """Return tiered polling interval in seconds based on time to kickoff.

    - < 2h to kickoff: 15s
    - 2h to 24h: 180s (3 min)
    - > 24h: 1800s (30 min)
    """
    now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)
    commence_utc = ensure_utc(commence_time)
    seconds_to_kickoff = (commence_utc - now_utc).total_seconds()

    if seconds_to_kickoff < 2 * 3600:
        return POLL_INTERVAL_IMMINENT_SECONDS
    if seconds_to_kickoff <= 24 * 3600:
        return POLL_INTERVAL_NEAR_SECONDS
    return POLL_INTERVAL_FAR_SECONDS


def _extract_event_id_and_commence(event: Any) -> tuple[str, datetime]:
    if isinstance(event, Mapping):
        event_id = (
            event.get("source_event_id") or event.get("canonical_event_id") or event.get("id")
        )
        commence_raw = event["commence_time"]
    else:
        event_id = (
            getattr(event, "source_event_id", None)
            or getattr(event, "canonical_event_id", None)
            or getattr(event, "id", None)
        )
        commence_raw = event.commence_time

    if not event_id:
        raise ValueError("Event must expose an id, source_event_id, or canonical_event_id")
    return str(event_id), _parse_iso_datetime(commence_raw)


def filter_due_events[EventT](
    events: Sequence[EventT],
    last_polled_at: Mapping[str, datetime],
    now: datetime | None = None,
) -> list[EventT]:
    """Filter events whose tiered polling interval has elapsed since last poll."""
    now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)
    due: list[EventT] = []
    for event in events:
        event_id, commence_utc = _extract_event_id_and_commence(event)
        previous_poll = last_polled_at.get(event_id)
        if previous_poll is None:
            due.append(event)
            continue

        interval = get_poll_interval_seconds(commence_utc, now=now_utc)
        elapsed = (now_utc - ensure_utc(previous_poll)).total_seconds()
        if elapsed >= interval:
            due.append(event)
    return due


def parse_quota_headers(
    headers: Mapping[str, str] | httpx.Headers,
    *,
    provider: str = "odds_api",
    low_quota_threshold_pct: float = LOW_QUOTA_THRESHOLD_PCT,
) -> QuotaAlert:
    """Parse x-requests-remaining and x-requests-used headers and flag <15% quota."""
    lowered = {k.lower(): v for k, v in headers.items()}
    remaining = _parse_optional_int(lowered.get("x-requests-remaining"))
    used = _parse_optional_int(lowered.get("x-requests-used"))

    remaining_pct: float | None = None
    if remaining is not None and used is not None:
        total = remaining + used
        remaining_pct = (remaining / total) * 100.0 if total > 0 else 0.0
    elif remaining == 0:
        remaining_pct = 0.0

    is_low = remaining_pct is not None and remaining_pct < low_quota_threshold_pct
    message: str | None = None
    if is_low:
        message = (
            f"Low {provider} API quota: {remaining_pct:.2f}% remaining "
            f"(remaining={remaining}, used={used}, threshold={low_quota_threshold_pct:.1f}%)"
        )
        logger.warning(message)

    return QuotaAlert(
        provider=provider,
        requests_remaining=remaining,
        requests_used=used,
        remaining_pct=remaining_pct,
        threshold_pct=low_quota_threshold_pct,
        is_low_quota=is_low,
        message=message,
    )


def _normalize_sport_family(sport_key: str) -> str:
    return sport_key.strip().lower().split("_", maxsplit=1)[0]


def _normalize_selection_name(
    outcome_name: str,
    *,
    raw_home: str,
    raw_away: str,
    canonical_home: str,
    canonical_away: str,
) -> str:
    cleaned = " ".join(outcome_name.split())
    folded = cleaned.casefold()
    if folded == " ".join(raw_home.split()).casefold():
        return canonical_home
    if folded == " ".join(raw_away.split()).casefold():
        return canonical_away
    return cleaned


class OddsApiClient(OddsProvider):
    """Async client for The Odds API v4."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_ODDS_API_BASE_URL,
        sharp_sources: Collection[str] = DEFAULT_SHARP_SOURCES,
        normalizer: EntityNormalizer | None = None,
        regions: str = "eu,uk",
        markets: str = "h2h,totals,spreads",
        low_quota_threshold_pct: float = LOW_QUOTA_THRESHOLD_PCT,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._sharp_sources = frozenset(src.strip().lower() for src in sharp_sources)
        self.normalizer = normalizer or EntityNormalizer()
        self._regions = regions
        self._markets = markets
        self._low_quota_threshold_pct = low_quota_threshold_pct
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            transport=transport,
            timeout=timeout,
        )

    @property
    def name(self) -> str:
        """Provider identifier."""
        return "odds_api"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying AsyncClient when owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    def is_sharp_bookmaker(self, bookmaker_key: str) -> bool:
        """Return True when the bookmaker key represents a configured sharp source."""
        return bookmaker_key.strip().lower() in self._sharp_sources

    async def fetch_odds(
        self,
        sport: str | None = None,
        *,
        regions: str | None = None,
        markets: str | None = None,
        event_ids: Sequence[str] | None = None,
        session: AsyncSession | None = None,
        **_kwargs: Any,
    ) -> FetchOddsResult:
        """Fetch odds for a sport/league key from The Odds API and normalize snapshots."""
        if not sport:
            raise ValueError("sport parameter is required for OddsApiClient.fetch_odds")

        rules_profile = map_rules_profile(sport)
        sport_family = _normalize_sport_family(sport)
        params: dict[str, str] = {
            "apiKey": self._api_key,
            "regions": regions or self._regions,
            "markets": markets or self._markets,
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
        if event_ids:
            params["eventIds"] = ",".join(event_ids)

        started = time.perf_counter()
        response = await self._client.get(f"/v4/sports/{sport}/odds", params=params)
        latency_ms = (time.perf_counter() - started) * 1000.0
        quota = parse_quota_headers(
            response.headers,
            provider=self.name,
            low_quota_threshold_pct=self._low_quota_threshold_pct,
        )
        response.raise_for_status()

        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"Expected list response from Odds API, got {type(payload).__name__}")

        events: list[NormalizedEvent] = []
        snapshots: list[OddsSnapshot] = []
        fetch_ts = datetime.now(UTC)

        for raw_event in payload:
            commence_time = _parse_iso_datetime(raw_event["commence_time"])
            raw_home = str(raw_event["home_team"])
            raw_away = str(raw_event["away_team"])
            league_key = str(raw_event.get("sport_key") or sport)
            event_rules = map_rules_profile(league_key)

            resolved = await self.normalizer.resolve_event(
                sport=sport_family,
                league=league_key,
                home_team=raw_home,
                away_team=raw_away,
                commence_time=commence_time,
                source=self.name,
                session=session,
            )

            events.append(
                NormalizedEvent(
                    canonical_event_id=resolved.canonical_event_id,
                    source_event_id=str(raw_event.get("id")) if raw_event.get("id") else None,
                    sport=sport_family,
                    league=league_key,
                    home_team=resolved.home_team,
                    away_team=resolved.away_team,
                    commence_time=commence_time,
                    rules_profile=event_rules,
                )
            )

            for bookmaker_data in raw_event.get("bookmakers", []):
                bookmaker_key = str(bookmaker_data["key"]).strip().lower()
                is_sharp = self.is_sharp_bookmaker(bookmaker_key)
                bm_updated = bookmaker_data.get("last_update")

                for market_data in bookmaker_data.get("markets", []):
                    market_key = str(market_data["key"]).strip().lower()
                    market_updated = market_data.get("last_update") or bm_updated
                    captured_at = (
                        _parse_iso_datetime(market_updated) if market_updated else fetch_ts
                    )

                    for outcome in market_data.get("outcomes", []):
                        price = float(outcome["price"])
                        if price <= 1.0:
                            logger.warning(
                                "Skipping non-positive/invalid decimal odds %.4f for %s (%s)",
                                price,
                                resolved.canonical_event_id,
                                bookmaker_key,
                            )
                            continue

                        selection = _normalize_selection_name(
                            str(outcome["name"]),
                            raw_home=raw_home,
                            raw_away=raw_away,
                            canonical_home=resolved.home_team,
                            canonical_away=resolved.away_team,
                        )
                        point_raw = outcome.get("point")
                        line = float(point_raw) if point_raw is not None else None

                        snapshots.append(
                            OddsSnapshot(
                                canonical_event_id=resolved.canonical_event_id,
                                bookmaker=bookmaker_key,
                                market=market_key,
                                selection=selection,
                                odds_decimal=price,
                                line=line,
                                rules_profile=event_rules,
                                is_sharp=is_sharp,
                                captured_at=captured_at,
                            )
                        )

        return FetchOddsResult(
            provider=self.name,
            events=events,
            snapshots=snapshots,
            quota=quota,
            health=ProviderHealth(
                provider=self.name,
                healthy=True,
                last_fetch_at=fetch_ts,
                latency_ms=latency_ms,
            ),
            metadata={
                "sport": sport,
                "rules_profile": rules_profile.value,
                "unresolved_queue_size": len(self.normalizer.get_unresolved_queue()),
            },
        )


__all__ = [
    "DEFAULT_ODDS_API_BASE_URL",
    "DEFAULT_SHARP_SOURCES",
    "LOW_QUOTA_THRESHOLD_PCT",
    "OddsApiClient",
    "POLL_INTERVAL_FAR_SECONDS",
    "POLL_INTERVAL_IMMINENT_SECONDS",
    "POLL_INTERVAL_NEAR_SECONDS",
    "UnsupportedSportError",
    "filter_due_events",
    "get_poll_interval_seconds",
    "map_rules_profile",
    "parse_quota_headers",
]
