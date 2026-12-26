"""Application settings and strategy configuration loaders."""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.models import DevigMethod


class Settings(BaseSettings):
    """Environment-backed runtime settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    odds_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_ops_chat_id: str = ""
    db_path: str = "data/betting.db"
    bankroll_eur: float = Field(default=1000.0, gt=0.0)
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    max_event_exposure_pct: float = Field(default=0.03, gt=0.0, le=1.0)
    min_ev_pct: float = Field(default=0.025, ge=0.0)
    strategy_config_path: Path = Path("config/strategy_config.yaml")


class EvThresholdsConfig(BaseModel):
    """Minimum expected-value thresholds by signal category."""

    min_ev_pct: float = Field(default=0.025, ge=0.0)
    steam_min_ev_pct: float = Field(default=0.015, ge=0.0)
    high_conviction_ev_pct: float = Field(default=0.05, ge=0.0)


class CooldownConfig(BaseModel):
    """Cooldown durations in minutes to prevent duplicate or rapid-fire bets."""

    per_event_minutes: int = Field(default=30, ge=0)
    per_market_minutes: int = Field(default=15, ge=0)
    bookmaker_cooldown_minutes: int = Field(default=60, ge=0)


class StrategyConfig(BaseModel):
    """Deterministic betting strategy configuration loaded from YAML."""

    devig_method: DevigMethod = DevigMethod.WORST_CASE
    ev_thresholds: EvThresholdsConfig = Field(default_factory=EvThresholdsConfig)
    max_sharp_vig: float = Field(default=0.04, gt=0.0, le=0.2)
    max_ev_palpable_error: float = Field(default=0.20, gt=0.0)
    stake_rounding_step_eur: float = Field(default=5.0, gt=0.0)
    cooldown: CooldownConfig = Field(default_factory=CooldownConfig)
    allowed_leagues: list[str] = Field(
        default_factory=lambda: [
            "soccer_epl",
            "soccer_uefa_champs_league",
            "mma_mixed_martial_arts",
            "basketball_nba",
            "basketball_euroleague",
        ]
    )
    sharp_books: list[str] = Field(default_factory=lambda: ["pinnacle"])
    allowed_soft_bookmakers: list[str] = Field(default_factory=list)
    exchange_commission_pct: dict[str, float] = Field(
        default_factory=lambda: {
            "matchbook": 0.02,
            "betfair_ex_eu": 0.05,
        }
    )

    @field_validator("allowed_soft_bookmakers")
    @classmethod
    def _normalize_allowed_soft_bookmakers(cls, value: list[str]) -> list[str]:
        return [item.strip().lower() for item in value if item.strip()]

    @field_validator("exchange_commission_pct")
    @classmethod
    def _validate_exchange_commission(cls, value: dict[str, float]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for book, commission in value.items():
            key = book.strip().lower()
            if not key:
                raise ValueError("Exchange bookmaker name must not be empty")
            if not (0.0 <= commission < 1.0):
                raise ValueError(
                    f"exchange_commission_pct[{key!r}] must be in [0.0, 1.0), got {commission}"
                )
            normalized[key] = commission
        return normalized

    @model_validator(mode="after")
    def _validate_ev_bounds(self) -> Self:
        if self.max_ev_palpable_error <= self.ev_thresholds.min_ev_pct:
            raise ValueError("max_ev_palpable_error must be greater than ev_thresholds.min_ev_pct")
        return self


class AppConfig(BaseModel):
    """Combined application settings and deterministic strategy configuration."""

    settings: Settings
    strategy: StrategyConfig


def load_strategy_config(
    path: Path | str = Path("config/strategy_config.yaml"),
) -> StrategyConfig:
    """Load and validate strategy configuration from a YAML file."""
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = {} if raw is None else raw
    if not isinstance(data, dict):
        raise ValueError(f"Strategy config must be a YAML mapping, got {type(data).__name__}")
    return StrategyConfig.model_validate(data)


def load_app_config(
    env_file: Path | str | None = None,
    strategy_path: Path | str | None = None,
) -> AppConfig:
    """Load environment settings and strategy configuration into an AppConfig."""
    settings = Settings() if env_file is None else Settings(_env_file=env_file)
    resolved_strategy_path = (
        Path(strategy_path) if strategy_path is not None else settings.strategy_config_path
    )
    strategy = load_strategy_config(resolved_strategy_path)
    return AppConfig(settings=settings, strategy=strategy)
