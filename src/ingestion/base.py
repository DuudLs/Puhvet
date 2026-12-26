"""Ingestion interfaces, shared domain metadata, and provider contracts."""

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.core.models import OddsSnapshot, RulesProfile


def _utc_now() -> datetime:
    """Return the current UTC-aware timestamp."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to UTC (assuming UTC if naive)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class UnsupportedSportError(ValueError):
    """Raised when a sport key has no deterministic RulesProfile mapping."""


_SPORT_PREFIX_TO_RULES: tuple[tuple[str, RulesProfile], ...] = (
    ("soccer", RulesProfile.SOCCER_90M_3WAY),
    ("tennis", RulesProfile.TENNIS_FULL_MATCH_VOID),
    ("mma", RulesProfile.MMA_2WAY_PUSH_ON_DRAW),
    ("basketball", RulesProfile.BASKETBALL_INCL_OT),
)


def map_rules_profile(sport_key: str) -> RulesProfile:
    """Map an external sport/league key deterministically to a RulesProfile."""
    normalized = sport_key.strip().lower()
    for prefix, profile in _SPORT_PREFIX_TO_RULES:
        if normalized == prefix or normalized.startswith(f"{prefix}_"):
            return profile
    raise UnsupportedSportError(f"Unsupported sport key for RulesProfile: {sport_key!r}")


class _IngestionModel(BaseModel):
    """Shared strict Pydantic v2 configuration for ingestion contracts."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
        allow_inf_nan=False,
    )


class QuotaAlert(_IngestionModel):
    """Provider API quota snapshot and low-quota ops warning flag."""

    provider: str
    requests_remaining: int | None = Field(default=None, ge=0)
    requests_used: int | None = Field(default=None, ge=0)
    remaining_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    threshold_pct: float = Field(default=15.0, gt=0.0, le=100.0)
    is_low_quota: bool = False
    message: str | None = None
    checked_at: datetime = Field(default_factory=_utc_now)


class ProviderHealth(_IngestionModel):
    """Operational health status from an odds provider fetch cycle."""

    provider: str
    healthy: bool = True
    last_fetch_at: datetime = Field(default_factory=_utc_now)
    latency_ms: float | None = Field(default=None, ge=0.0)
    error: str | None = None


class NormalizedEvent(_IngestionModel):
    """Canonical event metadata produced by an ingestion provider."""

    canonical_event_id: str
    source_event_id: str | None = None
    sport: str
    league: str
    home_team: str
    away_team: str
    commence_time: datetime
    rules_profile: RulesProfile


class FetchOddsResult(_IngestionModel):
    """Normalized events, odds snapshots, quota, and health metadata from a fetch."""

    provider: str
    events: list[NormalizedEvent] = Field(default_factory=list)
    snapshots: list[OddsSnapshot] = Field(default_factory=list)
    quota: QuotaAlert | None = None
    health: ProviderHealth
    metadata: dict[str, Any] = Field(default_factory=dict)


class OddsProvider(ABC):
    """Abstract async interface for external odds and market data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for the odds provider."""

    @abstractmethod
    async def fetch_odds(self, sport: str | None = None, **kwargs: Any) -> FetchOddsResult:
        """Fetch and normalize odds snapshots plus quota/health metadata."""

    async def aclose(self) -> None:
        """Release underlying HTTP or transport resources if owned."""
        return None
