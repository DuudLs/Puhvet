"""Async tests for BettingRepository, signal deduplication, and ClvWorker."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.bot.telegram_bot import BotRepositoryProtocol
from src.core.models import (
    AccountStatus,
    BetMode,
    BetRecord,
    BetStatus,
    DevigMethod,
    RulesProfile,
    SignalType,
    TaxRegime,
)
from src.db.repository import BettingRepository
from src.db.schema import (
    BetRow,
    BookmakerAccountRow,
    CanonicalEventRow,
    EntityAliasRow,
    OddsSnapshotRow,
    SignalRow,
    create_async_session_factory,
    create_sqlite_async_engine,
    init_db,
)
from src.engine.devig import devig_multiplicative, worst_case_fair_probs
from src.workers import (
    ClvWorker,
    build_dedupe_key,
    should_emit_signal,
    should_emit_signal_for_key,
)


@pytest.fixture
async def repo(tmp_path: Path) -> BettingRepository:
    """Create a file-backed SQLite WAL database and return a BettingRepository."""
    db_path = tmp_path / "workers_test.db"
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{db_path}")
    await init_db(engine)
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    try:
        yield repository
    finally:
        await engine.dispose()


def _make_event(
    event_id: str = "ev_epl_ars_che",
    commence_time: datetime | None = None,
    league: str = "soccer_epl",
) -> CanonicalEventRow:
    return CanonicalEventRow(
        canonical_event_id=event_id,
        sport="soccer",
        league=league,
        home_team="Arsenal",
        away_team="Chelsea",
        commence_time=commence_time or datetime(2026, 12, 27, 19, 0, tzinfo=UTC),
        rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
        status="scheduled",
    )


def _make_signal(
    *,
    dedupe_key: str,
    event_id: str = "ev_epl_ars_che",
    ev_pct: float = 0.04,
    sent_at: datetime | None = None,
    created_at: datetime | None = None,
    offered_odds: float = 2.40,
) -> SignalRow:
    return SignalRow(
        dedupe_key=dedupe_key,
        canonical_event_id=event_id,
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="Arsenal",
        bookmaker="olybet",
        signal_type=SignalType.EV.value,
        rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
        offered_odds=offered_odds,
        fair_prob=0.44,
        fair_odds=1.0 / 0.44,
        ev_pct=ev_pct,
        sharp_vig=0.025,
        recommended_stake_eur=25.0,
        sent_at=sent_at,
        created_at=created_at or datetime(2026, 12, 26, 18, 0, tzinfo=UTC),
    )


# ---------------------------------------------------------------------------
# Repository CRUD tests across all 6 tables
# ---------------------------------------------------------------------------


async def test_repository_crud_all_six_tables(repo: BettingRepository) -> None:
    assert isinstance(repo, BotRepositoryProtocol)

    # 1. Canonical events: create, read, upsert update, list, status update, delete
    ev = await repo.upsert_canonical_event(_make_event("ev_1"))
    assert ev.canonical_event_id == "ev_1"
    fetched_ev = await repo.get_canonical_event("ev_1")
    assert fetched_ev is not None
    assert fetched_ev.home_team == "Arsenal"

    updated_ev = await repo.upsert_canonical_event(
        CanonicalEventRow(
            canonical_event_id="ev_1",
            sport="soccer",
            league="soccer_epl",
            home_team="Arsenal FC",
            away_team="Chelsea FC",
            commence_time=ev.commence_time,
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            status="scheduled",
        )
    )
    assert updated_ev.home_team == "Arsenal FC"
    await repo.update_canonical_event_status("ev_1", "live")
    assert len(await repo.list_canonical_events(status="live", league="soccer_epl")) == 1

    # 2. Entity aliases: upsert, read, list, delete
    alias = await repo.upsert_entity_alias(
        EntityAliasRow(
            entity_type="team",
            canonical_name="Arsenal",
            alias="Arsenal FC",
            source="odds_api",
            sport="soccer",
        )
    )
    assert alias.id is not None
    updated_alias = await repo.upsert_entity_alias(
        EntityAliasRow(
            entity_type="team",
            canonical_name="Arsenal London",
            alias="Arsenal FC",
            source="odds_api",
            sport="soccer",
        )
    )
    assert updated_alias.id == alias.id
    fetched_alias = await repo.get_entity_alias("team", "odds_api", "Arsenal FC", "soccer")
    assert fetched_alias is not None
    assert fetched_alias.canonical_name == "Arsenal London"
    assert len(await repo.list_entity_aliases(sport="soccer")) == 1
    assert await repo.delete_entity_alias(alias.id) is True
    assert await repo.get_entity_alias("team", "odds_api", "Arsenal FC", "soccer") is None

    # 3. Odds snapshots: batch add, get, list, delete
    t0 = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)
    snaps = await repo.add_odds_snapshots(
        [
            OddsSnapshotRow(
                canonical_event_id="ev_1",
                bookmaker="pinnacle",
                market="h2h",
                selection="Arsenal",
                odds_decimal=2.15,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=t0,
            ),
            OddsSnapshotRow(
                canonical_event_id="ev_1",
                bookmaker="olybet",
                market="h2h",
                selection="Arsenal",
                odds_decimal=2.40,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=False,
                captured_at=t0 + timedelta(minutes=1),
            ),
        ]
    )
    assert len(snaps) == 2
    assert await repo.get_odds_snapshot(snaps[0].id) is not None
    assert len(await repo.list_odds_snapshots(canonical_event_id="ev_1", is_sharp=True)) == 1
    assert await repo.delete_odds_snapshot(snaps[1].id) is True

    # 4. Signals: add, get, update telegram_message_id, list, delete
    sig = await repo.add_signal(
        _make_signal(
            dedupe_key="ev_1:h2h:Arsenal:olybet",
            event_id="ev_1",
            sent_at=t0,
        )
    )
    assert sig.telegram_message_id is None
    await repo.update_signal_telegram_message_id(sig.id, 987654)
    refreshed_sig = await repo.get_signal(sig.id)
    assert refreshed_sig is not None
    assert refreshed_sig.telegram_message_id == 987654
    assert len(await repo.list_signals(canonical_event_id="ev_1")) == 1

    # 5. Bets: save_bet(BetRecord), get, list, update status, delete
    bet = await repo.save_bet(
        BetRecord(
            canonical_event_id="ev_1",
            dedupe_key=sig.dedupe_key,
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY,
            signal_odds=2.40,
            placed_odds=2.40,
            stake_eur=25.0,
            mode=BetMode.PAPER,
            tax_regime=TaxRegime.EMTA_LICENSED,
            status=BetStatus.PLACED,
        ),
        signal_id=sig.id,
    )
    assert bet.signal_id == sig.id
    assert await repo.get_bet(bet.id) is not None
    settled_bet = await repo.update_bet_status(
        bet.id,
        BetStatus.WON.value,
        pnl_eur=35.0,
        settled_at=t0 + timedelta(hours=3),
    )
    assert settled_bet is not None
    assert settled_bet.status == "won"
    assert settled_bet.pnl_eur == 35.0
    assert len(await repo.list_bets(status="won")) == 1
    assert await repo.delete_bet(bet.id) is True
    assert await repo.delete_signal(sig.id) is True

    # 6. Bookmaker accounts: upsert, get, list, delete
    acc = await repo.upsert_bookmaker_account(
        BookmakerAccountRow(
            bookmaker="olybet",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            balance_eur=500.0,
            exposure_eur=25.0,
            status=AccountStatus.ACTIVE.value,
        )
    )
    assert acc.balance_eur == 500.0
    updated_acc = await repo.upsert_bookmaker_account(
        BookmakerAccountRow(
            bookmaker="olybet",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            balance_eur=535.0,
            exposure_eur=0.0,
            status=AccountStatus.COOLDOWN.value,
        )
    )
    assert updated_acc.id == acc.id
    assert updated_acc.balance_eur == 535.0
    assert len(await repo.list_bookmaker_accounts(status="cooldown")) == 1
    assert await repo.delete_bookmaker_account("olybet") is True
    assert await repo.get_bookmaker_account("olybet") is None

    # Clean up remaining event & snapshot
    assert await repo.delete_odds_snapshot(snaps[0].id) is True
    assert await repo.delete_canonical_event("ev_1") is True


# ---------------------------------------------------------------------------
# Exposure, Stats, Health query tests
# ---------------------------------------------------------------------------


async def test_exposure_stats_and_health_queries(repo: BettingRepository) -> None:
    now = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)
    await repo.upsert_canonical_event(_make_event("ev_a", league="soccer_epl"))
    await repo.upsert_canonical_event(_make_event("ev_b", league="basketball_nba"))

    # Open bets: pending + placed count towards exposure; settled bets do not.
    await repo.add_bet(
        BetRow(
            canonical_event_id="ev_a",
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.3,
            placed_odds=2.3,
            stake_eur=15.0,
            clv_pct=0.05,
            mode="paper",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PENDING.value,
            placed_at=now,
        )
    )
    await repo.add_bet(
        BetRow(
            canonical_event_id="ev_a",
            bookmaker="coolbet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.35,
            placed_odds=2.35,
            stake_eur=10.0,
            clv_pct=0.03,
            mode="live",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PLACED.value,
            placed_at=now,
        )
    )
    await repo.add_bet(
        BetRow(
            canonical_event_id="ev_a",
            bookmaker="unibet",
            market="h2h",
            selection="Chelsea",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=3.1,
            placed_odds=3.1,
            stake_eur=50.0,
            clv_pct=-0.02,
            mode="paper",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.WON.value,
            pnl_eur=105.0,
            placed_at=now,
        )
    )
    await repo.add_bet(
        BetRow(
            canonical_event_id="ev_b",
            bookmaker="pinnacle",
            market="h2h",
            selection="Lakers",
            rules_profile=RulesProfile.BASKETBALL_INCL_OT.value,
            signal_odds=2.0,
            placed_odds=2.0,
            stake_eur=20.0,
            mode="real",
            tax_regime=TaxRegime.OFFSHORE.value,
            status=BetStatus.LOST.value,
            pnl_eur=-20.0,
            placed_at=now,
        )
    )

    assert await repo.get_event_current_exposure("ev_a") == pytest.approx(25.0)
    assert await repo.get_event_current_exposure("ev_b") == pytest.approx(0.0)
    assert await repo.get_event_current_exposure("nonexistent") == pytest.approx(0.0)
    assert await repo.get_open_exposures() == {"ev_a": pytest.approx(25.0)}

    stats = await repo.get_bet_stats()
    assert stats.total_bets == 4
    assert stats.open_bets == 2
    assert stats.settled_bets == 2
    assert stats.won_bets == 1
    assert stats.lost_bets == 1
    assert stats.paper_bets == 2
    assert stats.real_bets == 2
    assert stats.total_staked_eur == pytest.approx(95.0)
    assert stats.open_stake_eur == pytest.approx(25.0)
    assert stats.total_pnl_eur == pytest.approx(85.0)
    assert stats.roi_pct == pytest.approx(85.0 / 70.0)
    assert stats.paper_roi_pct == pytest.approx(105.0 / 50.0)
    assert stats.real_roi_pct == pytest.approx(-20.0 / 20.0)
    assert stats.avg_clv_pct == pytest.approx((0.05 + 0.03 - 0.02) / 3.0)
    assert stats.top_leagues == [("soccer_epl", 3), ("basketball_nba", 1)]

    assert await repo.get_latest_snapshot_time() is None
    await repo.add_odds_snapshot(
        OddsSnapshotRow(
            canonical_event_id="ev_a",
            bookmaker="pinnacle",
            market="h2h",
            selection="Arsenal",
            odds_decimal=2.10,
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            is_sharp=True,
            captured_at=now + timedelta(minutes=5),
        )
    )
    assert await repo.get_latest_snapshot_time() == now + timedelta(minutes=5)


# ---------------------------------------------------------------------------
# Deduplication & cooldown tests
# ---------------------------------------------------------------------------


async def test_dedupe_key_and_multiple_signals_cooldown_vs_ev_bypass(
    repo: BettingRepository,
) -> None:
    await repo.upsert_canonical_event(_make_event("ev_1"))

    key = build_dedupe_key("ev_1", "h2h", "Arsenal", "olybet")
    assert key == "ev_1:h2h:Arsenal:olybet"

    t0 = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)

    # 1. Never seen -> allowed
    assert (
        await should_emit_signal_for_key(
            repo,
            key,
            new_ev_pct=0.040,
            cooldown_minutes=15,
            now=t0,
        )
        is True
    )

    sig1 = await repo.add_signal(
        _make_signal(
            dedupe_key=key,
            event_id="ev_1",
            ev_pct=0.040,
            sent_at=t0,
            created_at=t0,
        )
    )

    # 2. Within cooldown (5 min later) and EV improved by only +1.0% (< 1.5%) -> blocked
    assert (
        await should_emit_signal_for_key(
            repo,
            key,
            new_ev_pct=0.050,
            cooldown_minutes=15,
            now=t0 + timedelta(minutes=5),
        )
        is False
    )

    # 3. Within cooldown (5 min later) and EV improved by exactly +1.5% -> allowed (bypass)
    assert (
        await should_emit_signal_for_key(
            repo,
            key,
            new_ev_pct=0.055,
            cooldown_minutes=15,
            now=t0 + timedelta(minutes=5),
        )
        is True
    )

    # Persist second signal with same dedupe_key and newer sent_at
    sig2 = await repo.add_signal(
        _make_signal(
            dedupe_key=key,
            event_id="ev_1",
            ev_pct=0.055,
            sent_at=t0 + timedelta(minutes=5),
            created_at=t0 + timedelta(minutes=5),
            offered_odds=2.55,
        )
    )
    latest = await repo.get_latest_signal_by_dedupe_key(key)
    assert latest is not None
    assert latest.id == sig2.id
    assert sig1.id != sig2.id

    # 4. 10 min after sig2 (still < 15 min cooldown), small EV drop/gain -> blocked
    assert (
        await should_emit_signal_for_key(
            repo,
            key,
            new_ev_pct=0.060,
            cooldown_minutes=15,
            now=t0 + timedelta(minutes=15),
        )
        is False
    )

    # 5. 15 min after sig2 (cooldown elapsed) -> allowed even with lower EV
    assert (
        await should_emit_signal_for_key(
            repo,
            key,
            new_ev_pct=0.030,
            cooldown_minutes=15,
            now=t0 + timedelta(minutes=20),
        )
        is True
    )


def test_should_emit_signal_created_at_fallback_when_sent_at_missing() -> None:
    created = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)
    unsent = _make_signal(
        dedupe_key="ev_1:h2h:Arsenal:olybet",
        ev_pct=0.03,
        sent_at=None,
        created_at=created,
    )

    assert (
        should_emit_signal(
            unsent,
            new_ev_pct=0.035,
            cooldown_minutes=15,
            now=created + timedelta(minutes=14),
        )
        is False
    )
    assert (
        should_emit_signal(
            unsent,
            new_ev_pct=0.035,
            cooldown_minutes=15,
            now=created + timedelta(minutes=15),
        )
        is True
    )


# ---------------------------------------------------------------------------
# ClvWorker tests
# ---------------------------------------------------------------------------


async def test_clv_worker_updates_only_within_two_minute_window(
    repo: BettingRepository,
) -> None:
    now = datetime(2026, 12, 27, 18, 58, 30, tzinfo=UTC)

    # Event 1: kickoff in 1.5 min (<= 2 min window) -> MUST be updated
    await repo.upsert_canonical_event(
        _make_event("ev_closing", commence_time=now + timedelta(minutes=1, seconds=30))
    )
    # Event 2: kickoff in 5 min (> 2 min window) -> MUST remain untouched
    await repo.upsert_canonical_event(
        _make_event("ev_future", commence_time=now + timedelta(minutes=5))
    )
    # Event 3: kickoff was 1 hour ago -> MUST remain untouched
    await repo.upsert_canonical_event(
        _make_event("ev_past", commence_time=now - timedelta(hours=1))
    )

    # Add earlier sharp snapshots and latest sharp snapshots for ev_closing (3-way market)
    await repo.add_odds_snapshots(
        [
            # Earlier Pinnacle snapshot (should be superseded by latest)
            OddsSnapshotRow(
                canonical_event_id="ev_closing",
                bookmaker="pinnacle",
                market="h2h",
                selection="Arsenal",
                odds_decimal=2.30,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now - timedelta(minutes=30),
            ),
            # Latest Pinnacle closing market
            OddsSnapshotRow(
                canonical_event_id="ev_closing",
                bookmaker="pinnacle",
                market="h2h",
                selection="Arsenal",
                odds_decimal=2.10,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now - timedelta(seconds=10),
            ),
            OddsSnapshotRow(
                canonical_event_id="ev_closing",
                bookmaker="pinnacle",
                market="h2h",
                selection="Draw",
                odds_decimal=3.40,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now - timedelta(seconds=10),
            ),
            OddsSnapshotRow(
                canonical_event_id="ev_closing",
                bookmaker="pinnacle",
                market="h2h",
                selection="Chelsea",
                odds_decimal=3.60,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now - timedelta(seconds=10),
            ),
            # Soft book snapshot (should be ignored by sharp filter)
            OddsSnapshotRow(
                canonical_event_id="ev_closing",
                bookmaker="olybet",
                market="h2h",
                selection="Arsenal",
                odds_decimal=2.60,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=False,
                captured_at=now - timedelta(seconds=5),
            ),
            # Sharp snapshot for future event (more than 2 min away)
            OddsSnapshotRow(
                canonical_event_id="ev_future",
                bookmaker="pinnacle",
                market="h2h",
                selection="Arsenal",
                odds_decimal=2.05,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now - timedelta(seconds=10),
            ),
            OddsSnapshotRow(
                canonical_event_id="ev_future",
                bookmaker="pinnacle",
                market="h2h",
                selection="Chelsea",
                odds_decimal=1.85,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now - timedelta(seconds=10),
            ),
        ]
    )

    # Eligible paper bet within <= 2 min
    bet_paper = await repo.add_bet(
        BetRow(
            canonical_event_id="ev_closing",
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.40,
            placed_odds=2.40,
            stake_eur=20.0,
            mode="paper",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PLACED.value,
        )
    )
    # Eligible real/live bet within <= 2 min
    bet_real = await repo.add_bet(
        BetRow(
            canonical_event_id="ev_closing",
            bookmaker="coolbet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.35,
            placed_odds=2.35,
            stake_eur=30.0,
            mode="real",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PENDING.value,
        )
    )
    # Already-settled bet within <= 2 min -> untouched
    bet_settled = await repo.add_bet(
        BetRow(
            canonical_event_id="ev_closing",
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.40,
            placed_odds=2.40,
            stake_eur=10.0,
            mode="live",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.VOID.value,
        )
    )
    # Future bet (> 2 min away) -> untouched
    bet_future = await repo.add_bet(
        BetRow(
            canonical_event_id="ev_future",
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.40,
            placed_odds=2.40,
            stake_eur=20.0,
            mode="paper",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PLACED.value,
        )
    )
    # Past bet (1h ago) -> untouched
    bet_past = await repo.add_bet(
        BetRow(
            canonical_event_id="ev_past",
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.40,
            placed_odds=2.40,
            stake_eur=20.0,
            mode="paper",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PLACED.value,
        )
    )

    worker = ClvWorker(repo, devig_method=DevigMethod.WORST_CASE, sharp_books=("pinnacle",))
    updated_count = await worker.run_once(now=now)
    assert updated_count == 2

    expected_fair_probs = worst_case_fair_probs({"Arsenal": 2.10, "Draw": 3.40, "Chelsea": 3.60})
    expected_closing_prob = expected_fair_probs["Arsenal"]

    refreshed_paper = await repo.get_bet(bet_paper.id)
    refreshed_real = await repo.get_bet(bet_real.id)
    refreshed_settled = await repo.get_bet(bet_settled.id)
    refreshed_future = await repo.get_bet(bet_future.id)
    refreshed_past = await repo.get_bet(bet_past.id)

    assert refreshed_paper is not None
    assert refreshed_paper.closing_fair_prob == pytest.approx(expected_closing_prob)
    assert refreshed_paper.clv_pct == pytest.approx(2.40 * expected_closing_prob - 1.0)

    assert refreshed_real is not None
    assert refreshed_real.closing_fair_prob == pytest.approx(expected_closing_prob)
    assert refreshed_real.clv_pct == pytest.approx(2.35 * expected_closing_prob - 1.0)

    assert refreshed_settled is not None
    assert refreshed_settled.closing_fair_prob is None
    assert refreshed_settled.clv_pct is None

    assert refreshed_future is not None
    assert refreshed_future.closing_fair_prob is None
    assert refreshed_future.clv_pct is None

    assert refreshed_past is not None
    assert refreshed_past.closing_fair_prob is None
    assert refreshed_past.clv_pct is None

    # Running a second time must not re-update bets that already have closing_fair_prob.
    assert await worker.run_once(now=now) == 0


async def test_clv_worker_multiplicative_and_run_forever_stop(
    repo: BettingRepository,
) -> None:
    now = datetime.now(UTC)
    await repo.upsert_canonical_event(
        _make_event("ev_now", commence_time=now + timedelta(minutes=1))
    )
    await repo.add_odds_snapshots(
        [
            OddsSnapshotRow(
                canonical_event_id="ev_now",
                bookmaker="pinnacle",
                market="h2h",
                selection="Arsenal",
                odds_decimal=1.90,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now,
            ),
            OddsSnapshotRow(
                canonical_event_id="ev_now",
                bookmaker="pinnacle",
                market="h2h",
                selection="Chelsea",
                odds_decimal=1.95,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
                captured_at=now,
            ),
        ]
    )
    bet = await repo.add_bet(
        BetRow(
            canonical_event_id="ev_now",
            bookmaker="olybet",
            market="h2h",
            selection="Arsenal",
            rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            signal_odds=2.10,
            placed_odds=2.10,
            stake_eur=25.0,
            mode="paper",
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=BetStatus.PLACED.value,
        )
    )

    worker = ClvWorker(repo, devig_method=DevigMethod.MULTIPLICATIVE, poll_interval_seconds=0.01)
    stop_event = asyncio.Event()

    async def _stop_after_poll() -> None:
        await asyncio.sleep(0.05)
        stop_event.set()

    await asyncio.gather(
        worker.run_forever(stop_event=stop_event, interval_seconds=0.01),
        _stop_after_poll(),
    )

    expected_prob = devig_multiplicative({"Arsenal": 1.90, "Chelsea": 1.95})["Arsenal"]
    refreshed = await repo.get_bet(bet.id)
    assert refreshed is not None
    assert refreshed.closing_fair_prob == pytest.approx(expected_prob)
    assert refreshed.clv_pct == pytest.approx(2.10 * expected_prob - 1.0)
