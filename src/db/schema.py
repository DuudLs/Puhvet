"""SQLAlchemy 2.0 async ORM schema and SQLite WAL engine helpers."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.ext.asyncio import (
    AsyncAttrs,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(UTC)


class Base(AsyncAttrs, DeclarativeBase):
    """Base class for all SQLAlchemy async ORM models."""


def create_sqlite_async_engine(db_url: str, echo: bool = False) -> AsyncEngine:
    """Create a SQLAlchemy async engine configured for SQLite WAL mode."""
    engine = create_async_engine(db_url, echo=echo)

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA busy_timeout=5000;")
        finally:
            cursor.close()

    return engine


def create_async_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the given engine."""
    return async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


async def init_db(engine: AsyncEngine) -> None:
    """Initialize database tables from ORM metadata."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


class CanonicalEventRow(Base):
    """Canonical sports event record shared across bookmakers."""

    __tablename__ = "canonical_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    canonical_event_id: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    sport: Mapped[str] = mapped_column(String(64), nullable=False)
    league: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    home_team: Mapped[str] = mapped_column(String(255), nullable=False)
    away_team: Mapped[str] = mapped_column(String(255), nullable=False)
    commence_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    rules_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="scheduled")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class EntityAliasRow(Base):
    """Mapping between source-specific entity aliases and canonical names."""

    __tablename__ = "entity_aliases"
    __table_args__ = (
        UniqueConstraint(
            "entity_type",
            "source",
            "alias",
            "sport",
            name="uq_entity_aliases_type_source_alias_sport",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    alias: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    sport: Mapped[str] = mapped_column(String(64), nullable=False)


class OddsSnapshotRow(Base):
    """Point-in-time bookmaker odds observation for a canonical event."""

    __tablename__ = "odds_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    canonical_event_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey("canonical_events.canonical_event_id"),
        index=True,
        nullable=False,
    )
    bookmaker: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    market: Mapped[str] = mapped_column(String(64), nullable=False)
    selection: Mapped[str] = mapped_column(String(255), nullable=False)
    odds_decimal: Mapped[float] = mapped_column(Float, nullable=False)
    line: Mapped[float | None] = mapped_column(Float, nullable=True)
    rules_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    is_sharp: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    captured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=False,
        default=_utc_now,
    )


class SignalRow(Base):
    """Generated betting signal (+EV, steam, or CLV) with composite dedupe/sent index."""

    __tablename__ = "signals"
    __table_args__ = (Index("ix_signals_dedupe_key_sent_at", "dedupe_key", "sent_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dedupe_key: Mapped[str] = mapped_column(String(255), nullable=False)
    canonical_event_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey("canonical_events.canonical_event_id"),
        index=True,
        nullable=False,
    )
    sport: Mapped[str] = mapped_column(String(64), nullable=False)
    league: Mapped[str] = mapped_column(String(128), nullable=False)
    market: Mapped[str] = mapped_column(String(64), nullable=False)
    selection: Mapped[str] = mapped_column(String(255), nullable=False)
    bookmaker: Mapped[str] = mapped_column(String(64), nullable=False)
    signal_type: Mapped[str] = mapped_column(String(32), nullable=False)
    rules_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    offered_odds: Mapped[float] = mapped_column(Float, nullable=False)
    fair_prob: Mapped[float] = mapped_column(Float, nullable=False)
    fair_odds: Mapped[float] = mapped_column(Float, nullable=False)
    ev_pct: Mapped[float] = mapped_column(Float, nullable=False)
    sharp_vig: Mapped[float] = mapped_column(Float, nullable=False)
    recommended_stake_eur: Mapped[float] = mapped_column(Float, nullable=False)
    telegram_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    trap_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=False,
        default=_utc_now,
    )


class BetRow(Base):
    """Placed paper or live bet and its settlement/CLV tracking fields."""

    __tablename__ = "bets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    signal_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("signals.id"),
        nullable=True,
    )
    canonical_event_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey("canonical_events.canonical_event_id"),
        index=True,
        nullable=False,
    )
    bookmaker: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    market: Mapped[str] = mapped_column(String(64), nullable=False)
    selection: Mapped[str] = mapped_column(String(255), nullable=False)
    rules_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    signal_odds: Mapped[float] = mapped_column(Float, nullable=False)
    placed_odds: Mapped[float] = mapped_column(Float, nullable=False)
    stake_eur: Mapped[float] = mapped_column(Float, nullable=False)
    closing_fair_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    clv_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="paper")
    tax_regime: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    pnl_eur: Mapped[float | None] = mapped_column(Float, nullable=True)
    placed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BookmakerAccountRow(Base):
    """Bookmaker account balance, exposure, and limit/health status."""

    __tablename__ = "bookmaker_accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bookmaker: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    tax_regime: Mapped[str] = mapped_column(String(64), nullable=False)
    balance_eur: Mapped[float] = mapped_column(Float, nullable=False)
    exposure_eur: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    limit_factor: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    cooldown_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )
