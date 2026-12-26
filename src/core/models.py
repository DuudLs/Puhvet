"""Strict Pydantic v2 domain models and enums for the V1 betting system."""

import math
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _utc_now() -> datetime:
    """Return the current UTC-aware timestamp."""
    return datetime.now(UTC)


class RulesProfile(StrEnum):
    """Sport- and market-specific settlement rule profiles."""

    SOCCER_90M_3WAY = "soccer_90m_3way"
    TENNIS_FULL_MATCH_VOID = "tennis_full_match_void"
    MMA_2WAY_PUSH_ON_DRAW = "mma_2way_push_on_draw"
    BASKETBALL_INCL_OT = "basketball_incl_ot"


class TaxRegime(StrEnum):
    """Bookmaker jurisdiction and tax treatment classification."""

    EMTA_LICENSED = "emta_licensed"
    OFFSHORE = "offshore"
    CRYPTO_EXCHANGE = "crypto_exchange"


class DevigMethod(StrEnum):
    """Supported sharp-book vig-removal algorithms."""

    POWER = "power"
    MULTIPLICATIVE = "multiplicative"
    ADDITIVE = "additive"
    SHIN = "shin"
    WORST_CASE = "worst_case"


class SignalType(StrEnum):
    """Classification of generated betting signals."""

    EV = "ev"
    STEAM = "steam"
    CLV = "clv"


class BetMode(StrEnum):
    """Execution mode for recorded bets."""

    PAPER = "paper"
    LIVE = "live"


class BetStatus(StrEnum):
    """Lifecycle status of a tracked bet."""

    PENDING = "pending"
    PLACED = "placed"
    WON = "won"
    LOST = "lost"
    VOID = "void"
    PUSHED = "pushed"


class AccountStatus(StrEnum):
    """Operational health status of a bookmaker account."""

    ACTIVE = "active"
    LIMITED = "limited"
    COOLDOWN = "cooldown"
    DISABLED = "disabled"


class _ContractModel(BaseModel):
    """Shared strict Pydantic v2 configuration for core domain models."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
        validate_assignment=True,
        allow_inf_nan=False,
    )


class OddsSnapshot(_ContractModel):
    """Point-in-time decimal odds quote for a single outcome."""

    canonical_event_id: str
    bookmaker: str
    market: str
    selection: str
    odds_decimal: float = Field(gt=1.0)
    line: float | None = None
    rules_profile: RulesProfile
    is_sharp: bool = False
    captured_at: datetime = Field(default_factory=_utc_now)


class DevigResult(_ContractModel):
    """Vig-free probabilities and fair decimal odds derived from a sharp book."""

    method: DevigMethod
    rules_profile: RulesProfile
    sharp_book: str
    fair_probs: dict[str, float]
    fair_odds: dict[str, float]
    overround: float = Field(ge=1.0)
    vig: float = Field(ge=0.0)
    computed_at: datetime = Field(default_factory=_utc_now)

    @field_validator("fair_probs")
    @classmethod
    def _validate_fair_probs(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("fair_probs must not be empty")
        for selection, prob in value.items():
            if not math.isfinite(prob) or not (0.0 < prob < 1.0):
                raise ValueError(f"fair_probs[{selection!r}] must be in (0, 1), got {prob}")
        total = sum(value.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-3):
            raise ValueError(f"fair_probs must sum approximately to 1.0, got {total:.6f}")
        return value

    @field_validator("fair_odds")
    @classmethod
    def _validate_fair_odds(cls, value: dict[str, float]) -> dict[str, float]:
        for selection, odds in value.items():
            if not math.isfinite(odds) or odds <= 1.0:
                raise ValueError(f"fair_odds[{selection!r}] must be > 1.0, got {odds}")
        return value


class Signal(_ContractModel):
    """Actionable betting signal produced by deterministic edge detection."""

    dedupe_key: str
    canonical_event_id: str
    sport: str
    league: str
    market: str
    selection: str
    bookmaker: str
    signal_type: SignalType = SignalType.EV
    rules_profile: RulesProfile
    offered_odds: float = Field(gt=1.0)
    fair_prob: float = Field(gt=0.0, lt=1.0)
    fair_odds: float = Field(gt=1.0)
    ev_pct: float
    sharp_vig: float = Field(ge=0.0)
    recommended_stake_eur: float = Field(ge=0.0)
    telegram_message_id: int | None = None
    trap_status: str | None = None
    sent_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utc_now)


class BetRecord(_ContractModel):
    """Recorded paper or live bet with optional closing-line and settlement data."""

    canonical_event_id: str
    dedupe_key: str | None = None
    bookmaker: str
    market: str
    selection: str
    rules_profile: RulesProfile
    signal_odds: float = Field(gt=1.0)
    placed_odds: float = Field(gt=1.0)
    stake_eur: float = Field(gt=0.0)
    closing_fair_prob: float | None = Field(default=None, gt=0.0, lt=1.0)
    clv_pct: float | None = None
    mode: BetMode = BetMode.PAPER
    tax_regime: TaxRegime
    status: BetStatus = BetStatus.PENDING
    pnl_eur: float | None = None
    placed_at: datetime = Field(default_factory=_utc_now)
    settled_at: datetime | None = None


class AccountHealth(_ContractModel):
    """Current operational status, balance, and exposure of a bookmaker account."""

    bookmaker: str
    tax_regime: TaxRegime
    balance_eur: float = Field(ge=0.0)
    exposure_eur: float = Field(ge=0.0)
    status: AccountStatus = AccountStatus.ACTIVE
    limit_factor: float = Field(default=1.0, ge=0.0, le=1.0)
    cooldown_until: datetime | None = None
    notes: str | None = None
    updated_at: datetime = Field(default_factory=_utc_now)
