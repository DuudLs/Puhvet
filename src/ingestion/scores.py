"""Async The Odds API scores client and normalized event score contracts."""

import logging
import math
from datetime import datetime
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, field_validator

from src.ingestion.base import ensure_utc
from src.ingestion.normalizer import build_canonical_event_id
from src.ingestion.odds_api import DEFAULT_ODDS_API_BASE_URL

logger = logging.getLogger(__name__)

DEFAULT_DAYS_FROM = 3
MIN_DAYS_FROM = 1
MAX_DAYS_FROM = 3


def _normalize_text(value: str) -> str:
    """Collapse internal whitespace and casefold for team-name comparison."""
    return " ".join(value.split()).casefold()


def _parse_iso_datetime(value: datetime | str) -> datetime:
    """Parse an ISO-8601 timestamp or datetime and normalize to UTC."""
    if isinstance(value, datetime):
        return ensure_utc(value)
    return ensure_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))


def _parse_numeric_score(raw_score: Any) -> float | None:
    """Parse a numeric score from string/int/float JSON values."""
    if raw_score is None or isinstance(raw_score, bool):
        return None
    if isinstance(raw_score, str):
        stripped = raw_score.strip()
        if not stripped:
            return None
        raw_score = stripped
    try:
        parsed = float(raw_score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _parse_scores(
    raw_scores: Any,
    *,
    home_team: str,
    away_team: str,
) -> tuple[float | None, float | None]:
    """Extract `(home_score, away_score)` from The Odds API `scores` list."""
    if not isinstance(raw_scores, list):
        return None, None

    home_key = _normalize_text(home_team)
    away_key = _normalize_text(away_team)
    home_score: float | None = None
    away_score: float | None = None

    for item in raw_scores:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("name")
        if raw_name is None:
            continue
        name_key = _normalize_text(str(raw_name))
        score_value = _parse_numeric_score(item.get("score"))
        if name_key == home_key:
            home_score = score_value
        elif name_key == away_key:
            away_score = score_value

    return home_score, away_score


def _validate_days_from(days_from: int) -> int:
    """Validate The Odds API `daysFrom` parameter is within [1, 3]."""
    if isinstance(days_from, bool) or not (MIN_DAYS_FROM <= days_from <= MAX_DAYS_FROM):
        raise ValueError(
            f"days_from must be between {MIN_DAYS_FROM} and {MAX_DAYS_FROM}, got {days_from!r}"
        )
    return days_from


def _suppress_secret_http_logging() -> None:
    """Ensure httpx/httpcore do not log full request URLs containing apiKey at INFO/DEBUG."""
    for logger_name in ("httpx", "httpcore"):
        http_logger = logging.getLogger(logger_name)
        if http_logger.level == logging.NOTSET or http_logger.level < logging.WARNING:
            http_logger.setLevel(logging.WARNING)


def _redact_api_key_request(request: httpx.Request) -> httpx.Request:
    """Build a sanitized copy of an httpx.Request with any apiKey query param masked."""
    params = {
        key: ("***" if key.lower() == "apikey" else value)
        for key, value in request.url.params.multi_items()
    }
    sanitized_url = request.url.copy_with(params=params)
    return httpx.Request(method=request.method, url=sanitized_url)


class EventScore(BaseModel):
    """Normalized score snapshot for a scheduled, live, or completed event."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
        allow_inf_nan=False,
    )

    source_event_id: str
    sport_key: str
    commence_time: datetime
    completed: bool
    home_team: str
    away_team: str
    home_score: float | None = None
    away_score: float | None = None

    @field_validator("commence_time")
    @classmethod
    def _normalize_commence_time(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @property
    def canonical_event_id(self) -> str:
        """Compute deterministic canonical_event_id matching ingestion normalization."""
        return build_canonical_event_id(
            self.sport_key,
            self.home_team,
            self.away_team,
            self.commence_time,
        )


class OddsApiScoresClient:
    """Async client for The Odds API v4 `/v4/sports/{sport}/scores` endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_ODDS_API_BASE_URL,
        days_from: int = DEFAULT_DAYS_FROM,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._days_from = _validate_days_from(days_from)
        self._owns_client = client is None
        _suppress_secret_http_logging()
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            transport=transport,
            timeout=timeout,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying AsyncClient if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def fetch_scores(
        self,
        sport: str,
        *,
        days_from: int | None = None,
    ) -> list[EventScore]:
        """Fetch recent/completed event scores for a sport key without logging secrets."""
        sport_key = sport.strip()
        if not sport_key:
            raise ValueError("sport parameter is required for OddsApiScoresClient.fetch_scores")

        effective_days = self._days_from if days_from is None else _validate_days_from(days_from)
        params = {
            "apiKey": self._api_key,
            "daysFrom": str(effective_days),
            "dateFormat": "iso",
        }

        response = await self._client.get(f"/v4/sports/{sport_key}/scores", params=params)
        if response.is_error:
            logger.warning(
                "Scores fetch failed sport=%s status=%d",
                sport_key,
                response.status_code,
            )
            raise httpx.HTTPStatusError(
                f"Scores API error status={response.status_code} for sport={sport_key}",
                request=_redact_api_key_request(response.request),
                response=response,
            )

        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(
                f"Expected list response from Odds API scores, got {type(payload).__name__}"
            )

        scores: list[EventScore] = []
        for raw_event in payload:
            if not isinstance(raw_event, dict):
                continue
            home_team = str(raw_event["home_team"])
            away_team = str(raw_event["away_team"])
            home_score, away_score = _parse_scores(
                raw_event.get("scores"),
                home_team=home_team,
                away_team=away_team,
            )
            scores.append(
                EventScore(
                    source_event_id=str(raw_event["id"]),
                    sport_key=str(raw_event.get("sport_key") or sport_key),
                    commence_time=_parse_iso_datetime(raw_event["commence_time"]),
                    completed=bool(raw_event.get("completed", False)),
                    home_team=home_team,
                    away_team=away_team,
                    home_score=home_score,
                    away_score=away_score,
                )
            )

        logger.info(
            "Fetched scores sport=%s count=%d status=%d",
            sport_key,
            len(scores),
            response.status_code,
        )
        return scores


__all__ = [
    "DEFAULT_DAYS_FROM",
    "EventScore",
    "MAX_DAYS_FROM",
    "MIN_DAYS_FROM",
    "OddsApiScoresClient",
]
