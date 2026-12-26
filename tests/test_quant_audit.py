"""Comprehensive async tests for deterministic quantitative weekly audit analytics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import BetMode, BetStatus, RulesProfile, SignalType, TaxRegime
from src.db.repository import BettingRepository
from src.db.schema import (
    BetRow,
    CanonicalEventRow,
    SignalRow,
    create_async_session_factory,
    create_sqlite_async_engine,
    init_db,
)
from src.workers.quant_audit import (
    WeeklyAuditReport,
    format_weekly_audit_report,
    generate_weekly_audit,
)


@pytest.fixture
async def session_factory(tmp_path: Path) -> async_sessionmaker[AsyncSession]:
    """Create a temporary file-backed SQLite WAL database and return its session factory."""
    db_path = tmp_path / "quant_audit_test.db"
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{db_path}")
    await init_db(engine)
    factory = create_async_session_factory(engine)
    try:
        yield factory
    finally:
        await engine.dispose()


def _make_event(
    event_id: str,
    *,
    sport: str,
    league: str,
    commence_time: datetime,
    rules_profile: RulesProfile = RulesProfile.SOCCER_90M_3WAY,
) -> CanonicalEventRow:
    return CanonicalEventRow(
        canonical_event_id=event_id,
        sport=sport,
        league=league,
        home_team=f"{event_id}_home",
        away_team=f"{event_id}_away",
        commence_time=commence_time,
        rules_profile=rules_profile.value,
        status="finished",
    )


def _make_signal(
    *,
    dedupe_key: str,
    event_id: str,
    sport: str,
    league: str,
    bookmaker: str,
    ev_pct: float,
    created_at: datetime,
    sent_at: datetime | None = None,
    market: str = "h2h",
    selection: str = "Home",
    offered_odds: float = 2.20,
    fair_prob: float = 0.50,
    rules_profile: RulesProfile = RulesProfile.SOCCER_90M_3WAY,
) -> SignalRow:
    return SignalRow(
        dedupe_key=dedupe_key,
        canonical_event_id=event_id,
        sport=sport,
        league=league,
        market=market,
        selection=selection,
        bookmaker=bookmaker,
        signal_type=SignalType.EV.value,
        rules_profile=rules_profile.value,
        offered_odds=offered_odds,
        fair_prob=fair_prob,
        fair_odds=1.0 / fair_prob,
        ev_pct=ev_pct,
        sharp_vig=0.02,
        recommended_stake_eur=25.0,
        sent_at=sent_at,
        created_at=created_at,
    )


def _make_bet(
    *,
    event_id: str,
    bookmaker: str,
    stake_eur: float,
    status: BetStatus,
    placed_at: datetime,
    signal_id: int | None = None,
    market: str = "h2h",
    selection: str = "Home",
    placed_odds: float = 2.20,
    clv_pct: float | None = None,
    pnl_eur: float | None = None,
    settled_at: datetime | None = None,
    rules_profile: RulesProfile = RulesProfile.SOCCER_90M_3WAY,
) -> BetRow:
    return BetRow(
        signal_id=signal_id,
        canonical_event_id=event_id,
        bookmaker=bookmaker,
        market=market,
        selection=selection,
        rules_profile=rules_profile.value,
        signal_odds=placed_odds,
        placed_odds=placed_odds,
        stake_eur=stake_eur,
        closing_fair_prob=0.50 if clv_pct is not None else None,
        clv_pct=clv_pct,
        mode=BetMode.PAPER.value,
        tax_regime=TaxRegime.EMTA_LICENSED.value,
        status=status.value,
        pnl_eur=pnl_eur,
        placed_at=placed_at,
        settled_at=settled_at,
    )


async def test_generate_weekly_audit_empty_db(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Empty database returns zeroed counts, None ratios, empty breakdowns, and clean format."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    report = await generate_weekly_audit(session_factory, now=now, window_days=7)

    assert isinstance(report, WeeklyAuditReport)
    assert report.generated_at == now
    assert report.window_days == 7
    assert report.window_start == now - timedelta(days=7)

    for window in (report.last_7_days, report.all_time):
        assert window.total_bets == 0
        assert window.settled_bets == 0
        assert window.won_bets == 0
        assert window.lost_bets == 0
        assert window.pushed_bets == 0
        assert window.avg_clv_pct is None
        assert window.realized_roi_pct is None
        assert window.win_rate is None
        assert window.total_staked_eur == 0.0
        assert window.total_pnl_eur == 0.0

    assert report.breakdowns.by_sport == {}
    assert report.breakdowns.by_league == {}
    assert report.breakdowns.by_soft_source == {}
    assert report.breakdowns.by_ev_bucket == {}
    assert report.recommendations == []

    formatted = format_weekly_audit_report(report)
    assert "Quant Audit (Last 7d vs All-Time)" in formatted
    assert "Last 7d: 0 bets" in formatted
    assert "All-Time: 0 bets" in formatted
    assert "ROI: N/A" in formatted
    assert "Win Rate: N/A" in formatted
    assert "Avg CLV: N/A" in formatted
    assert "No actionable flags yet" in formatted


async def test_generate_weekly_audit_open_bets_only(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Open bets alone yield None realized_roi_pct and None win_rate while tracking stake."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    async with session_factory() as session:
        session.add(
            _make_event(
                "ev_open_1",
                sport="soccer",
                league="soccer_epl",
                commence_time=now + timedelta(hours=3),
            )
        )
        await session.flush()
        sig = _make_signal(
            dedupe_key="k_open",
            event_id="ev_open_1",
            sport="soccer",
            league="soccer_epl",
            bookmaker="olybet",
            ev_pct=0.05,
            created_at=now - timedelta(hours=2),
        )
        session.add(sig)
        await session.flush()
        session.add(
            _make_bet(
                event_id="ev_open_1",
                bookmaker="olybet",
                stake_eur=40.0,
                status=BetStatus.PLACED,
                placed_at=now - timedelta(hours=1),
                signal_id=sig.id,
                clv_pct=0.03,
            )
        )
        await session.commit()

    report = await generate_weekly_audit(session_factory, now=now)
    assert report.last_7_days.total_bets == 1
    assert report.last_7_days.settled_bets == 0
    assert report.last_7_days.total_staked_eur == pytest.approx(40.0)
    assert report.last_7_days.total_pnl_eur == pytest.approx(0.0)
    assert report.last_7_days.realized_roi_pct is None
    assert report.last_7_days.win_rate is None
    assert report.last_7_days.avg_clv_pct == pytest.approx(0.03)
    assert "5-10%" in report.breakdowns.by_ev_bucket


async def test_generate_weekly_audit_comprehensive_breakdowns_and_recommendations(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Verify 7d vs all-time metrics, multi-dimension breakdowns, EV lookup, and recommendations."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)

    async with session_factory() as session:
        events = [
            _make_event(
                "ev_epl_1",
                sport="soccer",
                league="soccer_epl",
                commence_time=now - timedelta(days=2),
            ),
            _make_event(
                "ev_nba_1",
                sport="basketball",
                league="basketball_nba",
                commence_time=now - timedelta(days=1),
                rules_profile=RulesProfile.BASKETBALL_INCL_OT,
            ),
            _make_event(
                "ev_atp_1",
                sport="tennis",
                league="tennis_atp",
                commence_time=now + timedelta(hours=5),
                rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            ),
            _make_event(
                "ev_serie_a_old",
                sport="soccer",
                league="soccer_serie_a",
                commence_time=now - timedelta(days=10),
            ),
            _make_event(
                "ev_epl_old",
                sport="soccer",
                league="soccer_epl",
                commence_time=now - timedelta(days=12),
            ),
        ]
        session.add_all(events)
        await session.flush()

        # Signals:
        # 1) Linked 2.5-5% boundary (ev_pct=0.025) on EPL / olybet
        sig_epl_1 = _make_signal(
            dedupe_key="k1",
            event_id="ev_epl_1",
            sport="soccer",
            league="soccer_epl",
            bookmaker="olybet",
            ev_pct=0.025,
            created_at=now - timedelta(days=2, hours=2),
            sent_at=now - timedelta(days=2, hours=2),
        )
        # 2) Unlinked fallback lookup with two historical signals on same key:
        #    should pick 0.08 (sent 1h before bet), NOT 0.12 (sent 1h after bet).
        sig_nba_prior = _make_signal(
            dedupe_key="k2_old",
            event_id="ev_nba_1",
            sport="basketball",
            league="basketball_nba",
            bookmaker="coolbet",
            ev_pct=0.08,
            created_at=now - timedelta(days=1, hours=3),
            sent_at=now - timedelta(days=1, hours=2),
            rules_profile=RulesProfile.BASKETBALL_INCL_OT,
        )
        sig_nba_later = _make_signal(
            dedupe_key="k2_new",
            event_id="ev_nba_1",
            sport="basketball",
            league="basketball_nba",
            bookmaker="coolbet",
            ev_pct=0.12,
            created_at=now - timedelta(days=1),
            sent_at=now - timedelta(days=1),
            rules_profile=RulesProfile.BASKETBALL_INCL_OT,
        )
        # 3) Linked 10%+ (ev_pct=0.105) on ATP / bet365 (open bet)
        sig_atp_1 = _make_signal(
            dedupe_key="k3",
            event_id="ev_atp_1",
            sport="tennis",
            league="tennis_atp",
            bookmaker="bet365",
            ev_pct=0.105,
            created_at=now - timedelta(hours=3),
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
        )
        # 4) Linked <2.5% (ev_pct=0.018) on Serie A / unibet (>7d old, negative CLV & loss)
        sig_serie_1 = _make_signal(
            dedupe_key="k4",
            event_id="ev_serie_a_old",
            sport="soccer",
            league="soccer_serie_a",
            bookmaker="unibet",
            ev_pct=0.018,
            created_at=now - timedelta(days=10, hours=2),
        )
        # 5) Linked 5-10% (ev_pct=0.05) on Serie A / unibet (>7d old, negative CLV & loss)
        sig_serie_2 = _make_signal(
            dedupe_key="k5",
            event_id="ev_serie_a_old",
            sport="soccer",
            league="soccer_serie_a",
            bookmaker="unibet",
            ev_pct=0.05,
            selection="Away",
            created_at=now - timedelta(days=10, hours=1),
        )
        # 6) Linked 10%+ (ev_pct=0.10 boundary) on EPL / olybet (>7d old, won)
        sig_epl_old = _make_signal(
            dedupe_key="k6",
            event_id="ev_epl_old",
            sport="soccer",
            league="soccer_epl",
            bookmaker="olybet",
            ev_pct=0.10,
            created_at=now - timedelta(days=12, hours=2),
        )

        session.add_all(
            [
                sig_epl_1,
                sig_nba_prior,
                sig_nba_later,
                sig_atp_1,
                sig_serie_1,
                sig_serie_2,
                sig_epl_old,
            ]
        )
        await session.flush()

        bets = [
            # Last 7 days:
            # B1: EPL, olybet, 2.5-5%, WON, stake 100, pnl +120, clv +0.04
            _make_bet(
                event_id="ev_epl_1",
                bookmaker="olybet",
                stake_eur=100.0,
                status=BetStatus.WON,
                placed_at=now - timedelta(days=2),
                settled_at=now - timedelta(days=1, hours=20),
                signal_id=sig_epl_1.id,
                clv_pct=0.04,
                pnl_eur=120.0,
            ),
            # B2: NBA, coolbet, 5-10% (via fallback!), PUSHED, stake 50, pnl 0, clv +0.02
            _make_bet(
                event_id="ev_nba_1",
                bookmaker="coolbet",
                stake_eur=50.0,
                status=BetStatus.PUSHED,
                placed_at=now - timedelta(days=1, hours=1),
                settled_at=now - timedelta(days=1),
                signal_id=None,
                clv_pct=0.02,
                pnl_eur=0.0,
                rules_profile=RulesProfile.BASKETBALL_INCL_OT,
            ),
            # B3: ATP, bet365, 10%+, PENDING (open!), stake 30, pnl None, clv None
            _make_bet(
                event_id="ev_atp_1",
                bookmaker="bet365",
                stake_eur=30.0,
                status=BetStatus.PENDING,
                placed_at=now - timedelta(hours=2),
                signal_id=sig_atp_1.id,
                clv_pct=None,
                pnl_eur=None,
                rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            ),
            # >7 days old:
            # B4: Serie A, unibet, <2.5%, LOST, stake 40, pnl -40, clv -0.03
            _make_bet(
                event_id="ev_serie_a_old",
                bookmaker="unibet",
                stake_eur=40.0,
                status=BetStatus.LOST,
                placed_at=now - timedelta(days=10),
                settled_at=now - timedelta(days=9, hours=20),
                signal_id=sig_serie_1.id,
                clv_pct=-0.03,
                pnl_eur=-40.0,
            ),
            # B5: Serie A, unibet, 5-10%, LOST, stake 60, pnl -60, clv -0.05
            _make_bet(
                event_id="ev_serie_a_old",
                bookmaker="unibet",
                stake_eur=60.0,
                status=BetStatus.LOST,
                placed_at=now - timedelta(days=10),
                settled_at=now - timedelta(days=9, hours=20),
                signal_id=sig_serie_2.id,
                selection="Away",
                clv_pct=-0.05,
                pnl_eur=-60.0,
            ),
            # B6: EPL, olybet, 10%+, WON, stake 50, pnl +65, clv +0.06
            _make_bet(
                event_id="ev_epl_old",
                bookmaker="olybet",
                stake_eur=50.0,
                status=BetStatus.WON,
                placed_at=now - timedelta(days=12),
                settled_at=now - timedelta(days=11, hours=20),
                signal_id=sig_epl_old.id,
                clv_pct=0.06,
                pnl_eur=65.0,
            ),
        ]
        session.add_all(bets)
        await session.commit()

    report = await generate_weekly_audit(session_factory, now=now, window_days=7)

    # Last 7 days: B1, B2, B3
    w7 = report.last_7_days
    assert w7.total_bets == 3
    assert w7.settled_bets == 2
    assert w7.won_bets == 1
    assert w7.lost_bets == 0
    assert w7.pushed_bets == 1
    assert w7.total_staked_eur == pytest.approx(180.0)
    assert w7.total_pnl_eur == pytest.approx(120.0)
    assert w7.realized_roi_pct == pytest.approx(120.0 / 150.0)  # settled stake = 100 + 50
    assert w7.win_rate == pytest.approx(1.0)  # 1 / (1 + 0)
    assert w7.avg_clv_pct == pytest.approx((0.04 + 0.02) / 2.0)

    # All-time: B1..B6
    at = report.all_time
    assert at.total_bets == 6
    assert at.settled_bets == 5
    assert at.won_bets == 2
    assert at.lost_bets == 2
    assert at.pushed_bets == 1
    assert at.total_staked_eur == pytest.approx(330.0)
    assert at.total_pnl_eur == pytest.approx(85.0)
    assert at.realized_roi_pct == pytest.approx(85.0 / 300.0)  # settled stake = 330 - 30 open
    assert at.win_rate == pytest.approx(2.0 / 4.0)  # 2W / (2W + 2L)
    assert at.avg_clv_pct == pytest.approx((0.04 + 0.02 - 0.03 - 0.05 + 0.06) / 5.0)

    # By sport
    assert set(report.breakdowns.by_sport) == {"soccer", "basketball", "tennis"}
    soccer = report.breakdowns.by_sport["soccer"]
    assert soccer.total_bets == 4
    assert soccer.settled_bets == 4
    assert soccer.won_bets == 2
    assert soccer.lost_bets == 2
    assert soccer.total_staked_eur == pytest.approx(250.0)
    assert soccer.total_pnl_eur == pytest.approx(85.0)
    assert soccer.realized_roi_pct == pytest.approx(85.0 / 250.0)
    assert soccer.win_rate == pytest.approx(0.5)
    assert soccer.avg_clv_pct == pytest.approx((0.04 - 0.03 - 0.05 + 0.06) / 4.0)

    # By league
    assert set(report.breakdowns.by_league) == {
        "soccer_epl",
        "soccer_serie_a",
        "basketball_nba",
        "tennis_atp",
    }
    epl = report.breakdowns.by_league["soccer_epl"]
    assert epl.total_bets == 2
    assert epl.won_bets == 2
    assert epl.realized_roi_pct == pytest.approx(185.0 / 150.0)
    assert epl.avg_clv_pct == pytest.approx(0.05)

    serie_a = report.breakdowns.by_league["soccer_serie_a"]
    assert serie_a.total_bets == 2
    assert serie_a.lost_bets == 2
    assert serie_a.realized_roi_pct == pytest.approx(-1.0)
    assert serie_a.win_rate == pytest.approx(0.0)
    assert serie_a.avg_clv_pct == pytest.approx(-0.04)

    # By soft source (bookmaker)
    assert set(report.breakdowns.by_soft_source) == {"olybet", "coolbet", "bet365", "unibet"}
    unibet = report.breakdowns.by_soft_source["unibet"]
    assert unibet.total_bets == 2
    assert unibet.avg_clv_pct == pytest.approx(-0.04)
    assert unibet.realized_roi_pct == pytest.approx(-1.0)

    # By EV bucket (including fallback lookup on B2 -> 5-10% and <2.5% on B4)
    assert list(report.breakdowns.by_ev_bucket.keys()) == ["<2.5%", "2.5-5%", "5-10%", "10%+"]
    assert report.breakdowns.by_ev_bucket["<2.5%"].total_bets == 1
    assert report.breakdowns.by_ev_bucket["2.5-5%"].total_bets == 1
    assert report.breakdowns.by_ev_bucket["5-10%"].total_bets == 2  # B2 (fallback 0.08) + B5 (0.05)
    assert report.breakdowns.by_ev_bucket["10%+"].total_bets == 2  # B3 (0.105) + B6 (0.10)
    assert report.breakdowns.by_ev_bucket["10%+"].settled_bets == 1
    assert report.breakdowns.by_ev_bucket["10%+"].realized_roi_pct == pytest.approx(65.0 / 50.0)

    # Window breakdowns only contain last 7 days
    assert set(report.window_breakdowns.by_league) == {
        "soccer_epl",
        "basketball_nba",
        "tennis_atp",
    }
    assert "soccer_serie_a" not in report.window_breakdowns.by_league

    # Recommendations must identify negative CLV league/bookmaker, low-EV leakage, and positive CLV
    joined_recs = "\n".join(report.recommendations)
    assert "soccer_serie_a" in joined_recs
    assert "unibet" in joined_recs
    assert "Negative CLV" in joined_recs
    assert "<2.5%" in joined_recs
    assert "Strong positive CLV" in joined_recs
    assert "soccer_epl" in joined_recs
    assert "olybet" in joined_recs

    # Telegram formatter check
    text = format_weekly_audit_report(report)
    assert len(text) < 4096
    for expected_snippet in (
        "Quant Audit (Last 7d vs All-Time)",
        "Last 7d: 3 bets (2 settled: 1W-0L-1P)",
        "All-Time: 6 bets (5 settled: 2W-2L-1P)",
        "By Sport:",
        "By League:",
        "By Bookmaker:",
        "By EV Bucket:",
        "Recommendations:",
        "soccer_serie_a",
        "olybet",
        "2.5-5%",
        "5-10%",
        "10%+",
    ):
        assert expected_snippet in text


async def test_generate_weekly_audit_accepts_repository_and_validates_window(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Verify repository input, custom `window_days`, and invalid window validation."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    repo = BettingRepository(session_factory)

    await repo.upsert_canonical_event(
        _make_event(
            "ev_repo_1",
            sport="soccer",
            league="soccer_laliga",
            commence_time=now - timedelta(days=3),
        )
    )
    await repo.add_bet(
        _make_bet(
            event_id="ev_repo_1",
            bookmaker="olybet",
            stake_eur=25.0,
            status=BetStatus.LOST,
            placed_at=now - timedelta(days=4),
            pnl_eur=-25.0,
            clv_pct=0.015,
        )
    )
    await repo.add_bet(
        _make_bet(
            event_id="ev_repo_1",
            bookmaker="olybet",
            stake_eur=25.0,
            status=BetStatus.LOST,
            placed_at=now - timedelta(days=1),
            pnl_eur=-25.0,
            clv_pct=0.015,
        )
    )

    report_3d = await generate_weekly_audit(repo, now=now, window_days=3)
    assert report_3d.window_days == 3
    assert report_3d.last_7_days.total_bets == 1
    assert report_3d.all_time.total_bets == 2
    assert "unknown" in report_3d.breakdowns.by_ev_bucket
    assert any(
        "Negative ROI" in rec and "soccer_laliga" in rec for rec in report_3d.recommendations
    )

    with pytest.raises(ValueError, match="window_days must be positive"):
        await generate_weekly_audit(session_factory, now=now, window_days=0)
