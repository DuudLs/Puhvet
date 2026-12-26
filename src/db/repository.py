"""Async SQLAlchemy repository for all SQLite WAL persistence and query helpers."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import BetRecord, BetStatus
from src.db.schema import (
    BetRow,
    BookmakerAccountRow,
    CanonicalEventRow,
    EntityAliasRow,
    OddsSnapshotRow,
    SignalRow,
)

OPEN_BET_STATUSES: tuple[str, ...] = (BetStatus.PENDING.value, BetStatus.PLACED.value)
SETTLED_BET_STATUSES: tuple[str, ...] = (
    BetStatus.WON.value,
    BetStatus.LOST.value,
    BetStatus.VOID.value,
    BetStatus.PUSHED.value,
)
CLV_ELIGIBLE_MODES: tuple[str, ...] = ("paper", "live", "real")


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, assuming naive timestamps are UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class BetStats(BaseModel):
    """Aggregated betting performance summary for `/stats` queries."""

    total_bets: int
    open_bets: int
    settled_bets: int
    won_bets: int
    lost_bets: int
    void_bets: int
    pushed_bets: int
    paper_bets: int
    real_bets: int
    total_staked_eur: float
    open_stake_eur: float
    total_pnl_eur: float
    roi_pct: float
    paper_roi_pct: float | None = None
    real_roi_pct: float | None = None
    avg_clv_pct: float | None = None
    top_leagues: list[tuple[str, int]] = Field(default_factory=list)


class BettingRepository:
    """Async repository encapsulating SQLite WAL CRUD and strategy/worker queries."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Return the underlying async session factory."""
        return self._session_factory

    # ------------------------------------------------------------------
    # Canonical events CRUD
    # ------------------------------------------------------------------

    async def upsert_canonical_event(self, event: CanonicalEventRow) -> CanonicalEventRow:
        """Insert or update a canonical event keyed by `canonical_event_id`."""
        async with self._session_factory() as session:
            existing = (
                await session.execute(
                    select(CanonicalEventRow).where(
                        CanonicalEventRow.canonical_event_id == event.canonical_event_id
                    )
                )
            ).scalar_one_or_none()
            if existing is None:
                session.add(event)
                await session.commit()
                await session.refresh(event)
                return event

            existing.sport = event.sport
            existing.league = event.league
            existing.home_team = event.home_team
            existing.away_team = event.away_team
            existing.commence_time = event.commence_time
            existing.rules_profile = event.rules_profile
            if event.status is not None:
                existing.status = event.status
            await session.commit()
            await session.refresh(existing)
            return existing

    async def get_canonical_event(self, canonical_event_id: str) -> CanonicalEventRow | None:
        """Fetch a canonical event by its canonical ID."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(CanonicalEventRow).where(
                    CanonicalEventRow.canonical_event_id == canonical_event_id
                )
            )
            return result.scalar_one_or_none()

    async def list_canonical_events(
        self,
        status: str | None = None,
        league: str | None = None,
    ) -> list[CanonicalEventRow]:
        """List canonical events optionally filtered by status and/or league."""
        async with self._session_factory() as session:
            stmt = select(CanonicalEventRow).order_by(CanonicalEventRow.commence_time.asc())
            if status is not None:
                stmt = stmt.where(CanonicalEventRow.status == status)
            if league is not None:
                stmt = stmt.where(CanonicalEventRow.league == league)
            return list((await session.execute(stmt)).scalars().all())

    async def update_canonical_event_status(
        self,
        canonical_event_id: str,
        status: str,
    ) -> CanonicalEventRow | None:
        """Update the lifecycle status of a canonical event."""
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(CanonicalEventRow).where(
                        CanonicalEventRow.canonical_event_id == canonical_event_id
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            row.status = status
            await session.commit()
            await session.refresh(row)
            return row

    async def delete_canonical_event(self, canonical_event_id: str) -> bool:
        """Delete a canonical event by ID, returning True if a row was deleted."""
        async with self._session_factory() as session:
            result = await session.execute(
                delete(CanonicalEventRow).where(
                    CanonicalEventRow.canonical_event_id == canonical_event_id
                )
            )
            await session.commit()
            return (result.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Entity aliases CRUD
    # ------------------------------------------------------------------

    async def upsert_entity_alias(self, alias: EntityAliasRow) -> EntityAliasRow:
        """Insert or update an entity alias keyed by `(entity_type, source, alias, sport)`."""
        async with self._session_factory() as session:
            existing = (
                await session.execute(
                    select(EntityAliasRow).where(
                        EntityAliasRow.entity_type == alias.entity_type,
                        EntityAliasRow.source == alias.source,
                        EntityAliasRow.alias == alias.alias,
                        EntityAliasRow.sport == alias.sport,
                    )
                )
            ).scalar_one_or_none()
            if existing is None:
                session.add(alias)
                await session.commit()
                await session.refresh(alias)
                return alias

            existing.canonical_name = alias.canonical_name
            await session.commit()
            await session.refresh(existing)
            return existing

    async def get_entity_alias(
        self,
        entity_type: str,
        source: str,
        alias: str,
        sport: str,
    ) -> EntityAliasRow | None:
        """Fetch an entity alias matching its unique natural key."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(EntityAliasRow).where(
                    EntityAliasRow.entity_type == entity_type,
                    EntityAliasRow.source == source,
                    EntityAliasRow.alias == alias,
                    EntityAliasRow.sport == sport,
                )
            )
            return result.scalar_one_or_none()

    async def list_entity_aliases(
        self,
        entity_type: str | None = None,
        sport: str | None = None,
        source: str | None = None,
    ) -> list[EntityAliasRow]:
        """List entity aliases with optional filtering."""
        async with self._session_factory() as session:
            stmt = select(EntityAliasRow).order_by(EntityAliasRow.id.asc())
            if entity_type is not None:
                stmt = stmt.where(EntityAliasRow.entity_type == entity_type)
            if sport is not None:
                stmt = stmt.where(EntityAliasRow.sport == sport)
            if source is not None:
                stmt = stmt.where(EntityAliasRow.source == source)
            return list((await session.execute(stmt)).scalars().all())

    async def delete_entity_alias(self, alias_id: int) -> bool:
        """Delete an entity alias by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(
                delete(EntityAliasRow).where(EntityAliasRow.id == alias_id)
            )
            await session.commit()
            return (result.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Odds snapshots CRUD & sharp queries
    # ------------------------------------------------------------------

    async def add_odds_snapshot(self, snapshot: OddsSnapshotRow) -> OddsSnapshotRow:
        """Persist a single odds snapshot row."""
        async with self._session_factory() as session:
            session.add(snapshot)
            await session.commit()
            await session.refresh(snapshot)
            return snapshot

    async def add_odds_snapshots(
        self,
        snapshots: Sequence[OddsSnapshotRow],
    ) -> list[OddsSnapshotRow]:
        """Persist multiple odds snapshot rows in a single transaction."""
        rows = list(snapshots)
        if not rows:
            return []
        async with self._session_factory() as session:
            session.add_all(rows)
            await session.commit()
            for row in rows:
                await session.refresh(row)
            return rows

    async def get_odds_snapshot(self, snapshot_id: int) -> OddsSnapshotRow | None:
        """Fetch an odds snapshot by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(OddsSnapshotRow).where(OddsSnapshotRow.id == snapshot_id)
            )
            return result.scalar_one_or_none()

    async def list_odds_snapshots(
        self,
        canonical_event_id: str | None = None,
        bookmaker: str | None = None,
        market: str | None = None,
        is_sharp: bool | None = None,
        limit: int | None = None,
    ) -> list[OddsSnapshotRow]:
        """List odds snapshots ordered newest first with optional filters."""
        async with self._session_factory() as session:
            stmt = select(OddsSnapshotRow).order_by(
                OddsSnapshotRow.captured_at.desc(),
                OddsSnapshotRow.id.desc(),
            )
            if canonical_event_id is not None:
                stmt = stmt.where(OddsSnapshotRow.canonical_event_id == canonical_event_id)
            if bookmaker is not None:
                stmt = stmt.where(OddsSnapshotRow.bookmaker == bookmaker)
            if market is not None:
                stmt = stmt.where(OddsSnapshotRow.market == market)
            if is_sharp is not None:
                stmt = stmt.where(OddsSnapshotRow.is_sharp == is_sharp)
            if limit is not None:
                stmt = stmt.limit(limit)
            return list((await session.execute(stmt)).scalars().all())

    async def get_latest_sharp_snapshots(
        self,
        canonical_event_id: str,
        market: str,
        sharp_books: Sequence[str] | None = None,
        before_time: datetime | None = None,
    ) -> list[OddsSnapshotRow]:
        """Return latest sharp snapshots per `(bookmaker, selection, line)` for event+market."""
        async with self._session_factory() as session:
            stmt = (
                select(OddsSnapshotRow)
                .where(
                    OddsSnapshotRow.canonical_event_id == canonical_event_id,
                    OddsSnapshotRow.market == market,
                    OddsSnapshotRow.is_sharp.is_(True),
                )
                .order_by(OddsSnapshotRow.captured_at.desc(), OddsSnapshotRow.id.desc())
            )
            if sharp_books:
                stmt = stmt.where(OddsSnapshotRow.bookmaker.in_(list(sharp_books)))
            if before_time is not None:
                stmt = stmt.where(OddsSnapshotRow.captured_at <= _ensure_utc(before_time))

            rows = (await session.execute(stmt)).scalars().all()
            latest_by_outcome: dict[tuple[str, str, float | None], OddsSnapshotRow] = {}
            for row in rows:
                key = (row.bookmaker, row.selection, row.line)
                if key not in latest_by_outcome:
                    latest_by_outcome[key] = row
            return list(latest_by_outcome.values())

    async def delete_odds_snapshot(self, snapshot_id: int) -> bool:
        """Delete an odds snapshot by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(
                delete(OddsSnapshotRow).where(OddsSnapshotRow.id == snapshot_id)
            )
            await session.commit()
            return (result.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Signals CRUD & dedupe queries
    # ------------------------------------------------------------------

    async def add_signal(self, signal: SignalRow) -> SignalRow:
        """Persist a generated signal row."""
        async with self._session_factory() as session:
            session.add(signal)
            await session.commit()
            await session.refresh(signal)
            return signal

    async def get_signal(self, signal_id: int) -> SignalRow | None:
        """Fetch a signal by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(select(SignalRow).where(SignalRow.id == signal_id))
            return result.scalar_one_or_none()

    async def list_signals(
        self,
        dedupe_key: str | None = None,
        canonical_event_id: str | None = None,
        limit: int | None = None,
    ) -> list[SignalRow]:
        """List signals ordered latest first with optional filters."""
        async with self._session_factory() as session:
            effective_ts = func.coalesce(SignalRow.sent_at, SignalRow.created_at)
            stmt = select(SignalRow).order_by(
                effective_ts.desc(),
                SignalRow.created_at.desc(),
                SignalRow.id.desc(),
            )
            if dedupe_key is not None:
                stmt = stmt.where(SignalRow.dedupe_key == dedupe_key)
            if canonical_event_id is not None:
                stmt = stmt.where(SignalRow.canonical_event_id == canonical_event_id)
            if limit is not None:
                stmt = stmt.limit(limit)
            return list((await session.execute(stmt)).scalars().all())

    async def get_latest_signal_by_dedupe_key(self, dedupe_key: str) -> SignalRow | None:
        """Fetch the most recent signal for `dedupe_key` ordered by `sent_at`/`created_at`/`id`."""
        async with self._session_factory() as session:
            effective_ts = func.coalesce(SignalRow.sent_at, SignalRow.created_at)
            stmt = (
                select(SignalRow)
                .where(SignalRow.dedupe_key == dedupe_key)
                .order_by(
                    effective_ts.desc(),
                    SignalRow.created_at.desc(),
                    SignalRow.id.desc(),
                )
                .limit(1)
            )
            return (await session.execute(stmt)).scalar_one_or_none()

    async def update_signal_telegram_message_id(
        self,
        signal_id: int,
        message_id: int,
    ) -> None:
        """Store the Telegram message ID returned after sending a signal alert."""
        async with self._session_factory() as session:
            await session.execute(
                update(SignalRow)
                .where(SignalRow.id == signal_id)
                .values(telegram_message_id=message_id)
            )
            await session.commit()

    async def update_signal_trap_status(
        self,
        signal_id: int,
        trap_status: str,
    ) -> None:
        """Store the asynchronous trap-check risk status on a signal row."""
        async with self._session_factory() as session:
            await session.execute(
                update(SignalRow).where(SignalRow.id == signal_id).values(trap_status=trap_status)
            )
            await session.commit()

    async def delete_signal(self, signal_id: int) -> bool:
        """Delete a signal by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(delete(SignalRow).where(SignalRow.id == signal_id))
            await session.commit()
            return (result.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Bets CRUD, exposure & CLV queries
    # ------------------------------------------------------------------

    async def add_bet(self, bet: BetRow) -> BetRow:
        """Persist a new bet row."""
        async with self._session_factory() as session:
            session.add(bet)
            await session.commit()
            await session.refresh(bet)
            return bet

    async def save_bet(
        self,
        bet: BetRecord | BetRow,
        *,
        signal_id: int | None = None,
    ) -> BetRow:
        """Persist a `BetRecord` domain model or `BetRow` ORM object."""
        if isinstance(bet, BetRow):
            if signal_id is not None and bet.signal_id is None:
                bet.signal_id = signal_id
            return await self.add_bet(bet)

        row = BetRow(
            signal_id=signal_id,
            canonical_event_id=bet.canonical_event_id,
            bookmaker=bet.bookmaker,
            market=bet.market,
            selection=bet.selection,
            rules_profile=bet.rules_profile.value,
            signal_odds=bet.signal_odds,
            placed_odds=bet.placed_odds,
            stake_eur=bet.stake_eur,
            closing_fair_prob=bet.closing_fair_prob,
            clv_pct=bet.clv_pct,
            mode=bet.mode.value,
            tax_regime=bet.tax_regime.value,
            status=bet.status.value,
            pnl_eur=bet.pnl_eur,
            placed_at=_ensure_utc(bet.placed_at),
            settled_at=_ensure_utc(bet.settled_at) if bet.settled_at is not None else None,
        )
        return await self.add_bet(row)

    async def get_bet(self, bet_id: int) -> BetRow | None:
        """Fetch a bet by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(select(BetRow).where(BetRow.id == bet_id))
            return result.scalar_one_or_none()

    async def list_bets(
        self,
        canonical_event_id: str | None = None,
        status: str | None = None,
        mode: str | None = None,
        bookmaker: str | None = None,
    ) -> list[BetRow]:
        """List bets ordered by `placed_at` descending with optional filters."""
        async with self._session_factory() as session:
            stmt = select(BetRow).order_by(BetRow.placed_at.desc(), BetRow.id.desc())
            if canonical_event_id is not None:
                stmt = stmt.where(BetRow.canonical_event_id == canonical_event_id)
            if status is not None:
                stmt = stmt.where(BetRow.status == status)
            if mode is not None:
                stmt = stmt.where(BetRow.mode == mode)
            if bookmaker is not None:
                stmt = stmt.where(BetRow.bookmaker == bookmaker)
            return list((await session.execute(stmt)).scalars().all())

    async def update_bet_status(
        self,
        bet_id: int,
        status: str,
        pnl_eur: float | None = None,
        settled_at: datetime | None = None,
    ) -> BetRow | None:
        """Update a bet's status and optional settlement PnL/timestamp."""
        async with self._session_factory() as session:
            row = (
                await session.execute(select(BetRow).where(BetRow.id == bet_id))
            ).scalar_one_or_none()
            if row is None:
                return None
            row.status = status
            if pnl_eur is not None:
                row.pnl_eur = pnl_eur
            if settled_at is not None:
                row.settled_at = _ensure_utc(settled_at)
            await session.commit()
            await session.refresh(row)
            return row

    async def get_event_current_exposure(self, canonical_event_id: str) -> float:
        """Return total open stake (`pending`/`placed`) in EUR for a canonical event."""
        async with self._session_factory() as session:
            total = (
                await session.execute(
                    select(func.coalesce(func.sum(BetRow.stake_eur), 0.0)).where(
                        BetRow.canonical_event_id == canonical_event_id,
                        BetRow.status.in_(OPEN_BET_STATUSES),
                    )
                )
            ).scalar_one()
            return float(total)

    async def list_open_bets_for_clv(
        self,
        now: datetime,
        within_minutes: int = 2,
    ) -> list[tuple[BetRow, CanonicalEventRow]]:
        """List open `paper`/`live`/`real` bets missing CLV whose kickoff is within window."""
        now_utc = _ensure_utc(now)
        window_delta = timedelta(minutes=within_minutes)
        lower_bound = now_utc - window_delta
        upper_bound = now_utc + window_delta

        async with self._session_factory() as session:
            stmt = (
                select(BetRow, CanonicalEventRow)
                .join(
                    CanonicalEventRow,
                    BetRow.canonical_event_id == CanonicalEventRow.canonical_event_id,
                )
                .where(
                    BetRow.status.in_(OPEN_BET_STATUSES),
                    BetRow.mode.in_(CLV_ELIGIBLE_MODES),
                    BetRow.closing_fair_prob.is_(None),
                    CanonicalEventRow.commence_time >= lower_bound,
                    CanonicalEventRow.commence_time <= upper_bound,
                )
                .order_by(CanonicalEventRow.commence_time.asc(), BetRow.id.asc())
            )
            rows = (await session.execute(stmt)).all()
            return [(bet, event) for bet, event in rows]

    async def update_bet_clv(
        self,
        bet_id: int,
        closing_fair_prob: float,
        clv_pct: float,
    ) -> None:
        """Update closing fair probability and CLV percentage for a bet."""
        async with self._session_factory() as session:
            await session.execute(
                update(BetRow)
                .where(BetRow.id == bet_id)
                .values(closing_fair_prob=closing_fair_prob, clv_pct=clv_pct)
            )
            await session.commit()

    async def delete_bet(self, bet_id: int) -> bool:
        """Delete a bet by primary key."""
        async with self._session_factory() as session:
            result = await session.execute(delete(BetRow).where(BetRow.id == bet_id))
            await session.commit()
            return (result.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Bookmaker accounts CRUD
    # ------------------------------------------------------------------

    async def upsert_bookmaker_account(
        self,
        account: BookmakerAccountRow,
    ) -> BookmakerAccountRow:
        """Insert or update a bookmaker account keyed by `bookmaker`."""
        async with self._session_factory() as session:
            existing = (
                await session.execute(
                    select(BookmakerAccountRow).where(
                        BookmakerAccountRow.bookmaker == account.bookmaker
                    )
                )
            ).scalar_one_or_none()
            if existing is None:
                session.add(account)
                await session.commit()
                await session.refresh(account)
                return account

            existing.tax_regime = account.tax_regime
            existing.balance_eur = account.balance_eur
            if account.exposure_eur is not None:
                existing.exposure_eur = account.exposure_eur
            if account.status is not None:
                existing.status = account.status
            if account.limit_factor is not None:
                existing.limit_factor = account.limit_factor
            existing.cooldown_until = account.cooldown_until
            existing.notes = account.notes
            await session.commit()
            await session.refresh(existing)
            return existing

    async def get_bookmaker_account(self, bookmaker: str) -> BookmakerAccountRow | None:
        """Fetch a bookmaker account by bookmaker name."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(BookmakerAccountRow).where(BookmakerAccountRow.bookmaker == bookmaker)
            )
            return result.scalar_one_or_none()

    async def list_bookmaker_accounts(
        self,
        status: str | None = None,
    ) -> list[BookmakerAccountRow]:
        """List bookmaker accounts optionally filtered by operational status."""
        async with self._session_factory() as session:
            stmt = select(BookmakerAccountRow).order_by(BookmakerAccountRow.bookmaker.asc())
            if status is not None:
                stmt = stmt.where(BookmakerAccountRow.status == status)
            return list((await session.execute(stmt)).scalars().all())

    async def delete_bookmaker_account(self, bookmaker: str) -> bool:
        """Delete a bookmaker account by bookmaker name."""
        async with self._session_factory() as session:
            result = await session.execute(
                delete(BookmakerAccountRow).where(BookmakerAccountRow.bookmaker == bookmaker)
            )
            await session.commit()
            return (result.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Reporting / Bot command helpers (/stats, /exposure, /health)
    # ------------------------------------------------------------------

    async def get_bet_stats(self, mode: str | None = None) -> BetStats:
        """Compute aggregate bet counts, stakes, PnL, ROI, average CLV, and top leagues."""
        async with self._session_factory() as session:
            stmt = select(BetRow)
            if mode is not None:
                stmt = stmt.where(BetRow.mode == mode)
            bets = (await session.execute(stmt)).scalars().all()

            league_stmt = (
                select(CanonicalEventRow.league, func.count(BetRow.id))
                .join(
                    CanonicalEventRow,
                    BetRow.canonical_event_id == CanonicalEventRow.canonical_event_id,
                )
                .group_by(CanonicalEventRow.league)
                .order_by(func.count(BetRow.id).desc(), CanonicalEventRow.league.asc())
                .limit(5)
            )
            if mode is not None:
                league_stmt = league_stmt.where(BetRow.mode == mode)
            top_leagues = [
                (str(league), int(cnt))
                for league, cnt in (await session.execute(league_stmt)).all()
            ]

        total_bets = len(bets)
        open_bets = sum(1 for b in bets if b.status in OPEN_BET_STATUSES)
        won_bets = sum(1 for b in bets if b.status == BetStatus.WON.value)
        lost_bets = sum(1 for b in bets if b.status == BetStatus.LOST.value)
        void_bets = sum(1 for b in bets if b.status == BetStatus.VOID.value)
        pushed_bets = sum(1 for b in bets if b.status == BetStatus.PUSHED.value)
        settled_bets = won_bets + lost_bets + void_bets + pushed_bets
        paper_bets = sum(1 for b in bets if b.mode == "paper")
        real_bets = sum(1 for b in bets if b.mode in ("live", "real"))

        total_staked_eur = float(sum(b.stake_eur for b in bets))
        open_stake_eur = float(sum(b.stake_eur for b in bets if b.status in OPEN_BET_STATUSES))
        settled_stake_eur = float(
            sum(b.stake_eur for b in bets if b.status in SETTLED_BET_STATUSES)
        )
        total_pnl_eur = float(sum(b.pnl_eur for b in bets if b.pnl_eur is not None))
        roi_pct = total_pnl_eur / settled_stake_eur if settled_stake_eur > 0.0 else 0.0

        def _mode_roi(modes: tuple[str, ...]) -> float | None:
            mode_settled = [b for b in bets if b.mode in modes and b.status in SETTLED_BET_STATUSES]
            stake = float(sum(b.stake_eur for b in mode_settled))
            if stake <= 0.0:
                return None
            pnl = float(sum(b.pnl_eur for b in mode_settled if b.pnl_eur is not None))
            return pnl / stake

        clv_values = [b.clv_pct for b in bets if b.clv_pct is not None]
        avg_clv_pct = float(sum(clv_values) / len(clv_values)) if clv_values else None

        return BetStats(
            total_bets=total_bets,
            open_bets=open_bets,
            settled_bets=settled_bets,
            won_bets=won_bets,
            lost_bets=lost_bets,
            void_bets=void_bets,
            pushed_bets=pushed_bets,
            paper_bets=paper_bets,
            real_bets=real_bets,
            total_staked_eur=total_staked_eur,
            open_stake_eur=open_stake_eur,
            total_pnl_eur=total_pnl_eur,
            roi_pct=roi_pct,
            paper_roi_pct=_mode_roi(("paper",)),
            real_roi_pct=_mode_roi(("live", "real")),
            avg_clv_pct=avg_clv_pct,
            top_leagues=top_leagues,
        )

    async def get_open_exposures(self) -> dict[str, float]:
        """Return `{canonical_event_id: open_stake_eur}` across all events with open bets."""
        async with self._session_factory() as session:
            stmt = (
                select(
                    BetRow.canonical_event_id,
                    func.coalesce(func.sum(BetRow.stake_eur), 0.0),
                )
                .where(BetRow.status.in_(OPEN_BET_STATUSES))
                .group_by(BetRow.canonical_event_id)
                .order_by(BetRow.canonical_event_id.asc())
            )
            rows = (await session.execute(stmt)).all()
            return {event_id: float(stake) for event_id, stake in rows}

    async def get_latest_snapshot_time(self) -> datetime | None:
        """Return the timestamp of the most recent odds snapshot, or None if empty."""
        async with self._session_factory() as session:
            latest = (
                await session.execute(select(func.max(OddsSnapshotRow.captured_at)))
            ).scalar_one_or_none()
            return _ensure_utc(latest) if latest is not None else None

    async def get_latest_signal_time(self) -> datetime | None:
        """Return the timestamp of the most recent signal (`sent_at` or `created_at`)."""
        async with self._session_factory() as session:
            latest = (
                await session.execute(
                    select(func.max(func.coalesce(SignalRow.sent_at, SignalRow.created_at)))
                )
            ).scalar_one_or_none()
            return _ensure_utc(latest) if latest is not None else None
