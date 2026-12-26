"""Async tests for OddsApiScoresClient and deterministic SettlementWorker."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from src.core.models import BetStatus, RulesProfile, TaxRegime
from src.db.repository import BettingRepository
from src.db.schema import (
    BetRow,
    CanonicalEventRow,
    create_async_session_factory,
    create_sqlite_async_engine,
    init_db,
)
from src.ingestion.normalizer import build_canonical_event_id
from src.ingestion.scores import EventScore, OddsApiScoresClient
from src.workers.settlement_worker import SettlementWorker


def _json_response(payload: object, *, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        content=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
    )


@pytest.fixture
async def repo(tmp_path: Path) -> BettingRepository:
    """Create a file-backed SQLite WAL database and return a BettingRepository."""
    db_path = tmp_path / "settlement_test.db"
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{db_path}")
    await init_db(engine)
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    try:
        yield repository
    finally:
        await engine.dispose()


async def _seed_event(
    repo: BettingRepository,
    *,
    canonical_event_id: str,
    sport: str = "soccer",
    league: str = "soccer_epl",
    home_team: str = "Arsenal",
    away_team: str = "Chelsea",
    commence_time: datetime | None = None,
    rules_profile: str = RulesProfile.SOCCER_90M_3WAY.value,
) -> CanonicalEventRow:
    return await repo.upsert_canonical_event(
        CanonicalEventRow(
            canonical_event_id=canonical_event_id,
            sport=sport,
            league=league,
            home_team=home_team,
            away_team=away_team,
            commence_time=commence_time or datetime(2026, 12, 26, 15, 0, tzinfo=UTC),
            rules_profile=rules_profile,
            status="scheduled",
        )
    )


async def _seed_bet(
    repo: BettingRepository,
    *,
    canonical_event_id: str,
    market: str,
    selection: str,
    placed_odds: float,
    stake_eur: float,
    mode: str = "paper",
    status: str = BetStatus.PENDING.value,
    rules_profile: str = RulesProfile.SOCCER_90M_3WAY.value,
    pnl_eur: float | None = None,
    settled_at: datetime | None = None,
) -> BetRow:
    return await repo.add_bet(
        BetRow(
            canonical_event_id=canonical_event_id,
            bookmaker="olybet",
            market=market,
            selection=selection,
            rules_profile=rules_profile,
            signal_odds=placed_odds,
            placed_odds=placed_odds,
            stake_eur=stake_eur,
            mode=mode,
            tax_regime=TaxRegime.EMTA_LICENSED.value,
            status=status,
            pnl_eur=pnl_eur,
            placed_at=datetime(2026, 12, 26, 14, 0, tzinfo=UTC),
            settled_at=settled_at,
        )
    )


# ---------------------------------------------------------------------------
# OddsApiScoresClient tests
# ---------------------------------------------------------------------------


async def test_scores_client_parses_events_and_sanitizes_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "super-secret-scores-apikey-999"
    captured_requests: list[httpx.Request] = []
    payload = [
        {
            "id": "src_epl_1",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T15:00:00Z",
            "completed": True,
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "scores": [
                {"name": "Arsenal", "score": "2"},
                {"name": "Chelsea", "score": "1"},
            ],
        },
        {
            "id": "src_epl_2",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T17:30:00Z",
            "completed": False,
            "home_team": "Liverpool",
            "away_team": "Everton",
            "scores": None,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return _json_response(payload)

    transport = httpx.MockTransport(handler)
    with caplog.at_level(logging.INFO):
        async with OddsApiScoresClient(
            api_key=secret_key,
            days_from=2,
            transport=transport,
        ) as client:
            scores = await client.fetch_scores("soccer_epl")

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.url.path == "/v4/sports/soccer_epl/scores"
    assert req.url.params["apiKey"] == secret_key
    assert req.url.params["daysFrom"] == "2"
    assert req.url.params["dateFormat"] == "iso"

    assert len(scores) == 2
    first, second = scores
    assert isinstance(first, EventScore)
    assert first.completed is True
    assert first.home_score == 2.0
    assert first.away_score == 1.0
    assert first.canonical_event_id == build_canonical_event_id(
        "soccer_epl",
        "Arsenal",
        "Chelsea",
        datetime(2026, 12, 26, 15, 0, tzinfo=UTC),
    )

    assert second.completed is False
    assert second.home_score is None
    assert second.away_score is None

    assert secret_key not in caplog.text
    assert "apiKey" not in caplog.text
    assert "soccer_epl" in caplog.text
    assert "count=2" in caplog.text
    assert "status=200" in caplog.text


async def test_scores_client_validates_days_from_and_redacts_error_urls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "secret-error-key-456"
    with pytest.raises(ValueError, match="days_from"):
        OddsApiScoresClient(api_key=secret_key, days_from=4)

    transport = httpx.MockTransport(
        lambda _req: _json_response({"message": "Unauthorized"}, status_code=401)
    )
    with caplog.at_level(logging.INFO):
        async with OddsApiScoresClient(api_key=secret_key, transport=transport) as client:
            with pytest.raises(ValueError, match="days_from"):
                await client.fetch_scores("soccer_epl", days_from=0)

            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await client.fetch_scores("soccer_epl")

    assert secret_key not in str(exc_info.value)
    assert secret_key not in str(exc_info.value.request.url)
    assert secret_key not in caplog.text
    assert "apiKey" not in caplog.text
    assert "status=401" in caplog.text


# ---------------------------------------------------------------------------
# SettlementWorker tests
# ---------------------------------------------------------------------------


async def test_settlement_h2h_win_loss_draw_and_mma_push(repo: BettingRepository) -> None:
    kickoff = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)
    ev_ars_che = build_canonical_event_id("soccer_epl", "Arsenal", "Chelsea", kickoff)
    ev_liv_mci = build_canonical_event_id("soccer_epl", "Liverpool", "Man City", kickoff)
    ev_mma = build_canonical_event_id("mma_mixed_martial_arts", "Alpha", "Beta", kickoff)

    await _seed_event(
        repo,
        canonical_event_id=ev_ars_che,
        league="soccer_epl",
        home_team="Arsenal",
        away_team="Chelsea",
        commence_time=kickoff,
    )
    await _seed_event(
        repo,
        canonical_event_id=ev_liv_mci,
        league="soccer_epl",
        home_team="Liverpool",
        away_team="Man City",
        commence_time=kickoff,
    )
    await _seed_event(
        repo,
        canonical_event_id=ev_mma,
        sport="mma",
        league="mma_mixed_martial_arts",
        home_team="Alpha",
        away_team="Beta",
        commence_time=kickoff,
        rules_profile=RulesProfile.MMA_2WAY_PUSH_ON_DRAW.value,
    )

    bet_home_win = await _seed_bet(
        repo,
        canonical_event_id=ev_ars_che,
        market="h2h",
        selection="Arsenal",
        placed_odds=2.15,
        stake_eur=50.0,
        mode="paper",
        status=BetStatus.PENDING.value,
    )
    bet_away_loss = await _seed_bet(
        repo,
        canonical_event_id=ev_ars_che,
        market="h2h",
        selection="Chelsea",
        placed_odds=3.40,
        stake_eur=25.0,
        mode="live",
        status=BetStatus.PLACED.value,
    )
    bet_draw_win = await _seed_bet(
        repo,
        canonical_event_id=ev_liv_mci,
        market="h2h",
        selection="Draw",
        placed_odds=3.50,
        stake_eur=20.0,
        mode="paper",
        status=BetStatus.PLACED.value,
    )
    bet_draw_home_loss = await _seed_bet(
        repo,
        canonical_event_id=ev_liv_mci,
        market="h2h",
        selection="Liverpool",
        placed_odds=1.95,
        stake_eur=30.0,
        mode="live",
        status=BetStatus.PENDING.value,
    )
    bet_mma_draw_push = await _seed_bet(
        repo,
        canonical_event_id=ev_mma,
        market="h2h",
        selection="Alpha",
        placed_odds=1.80,
        stake_eur=40.0,
        mode="real",
        status=BetStatus.PLACED.value,
        rules_profile=RulesProfile.MMA_2WAY_PUSH_ON_DRAW.value,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "soccer_epl" in request.url.path:
            return _json_response(
                [
                    {
                        "id": "s1",
                        "sport_key": "soccer_epl",
                        "commence_time": "2026-12-26T15:00:00Z",
                        "completed": True,
                        "home_team": "Arsenal",
                        "away_team": "Chelsea",
                        "scores": [
                            {"name": "Arsenal", "score": "2"},
                            {"name": "Chelsea", "score": "1"},
                        ],
                    },
                    {
                        "id": "s2",
                        "sport_key": "soccer_epl",
                        "commence_time": "2026-12-26T15:00:00Z",
                        "completed": True,
                        "home_team": "Liverpool",
                        "away_team": "Man City",
                        "scores": [
                            {"name": "Liverpool", "score": "1"},
                            {"name": "Man City", "score": "1"},
                        ],
                    },
                ]
            )
        return _json_response(
            [
                {
                    "id": "m1",
                    "sport_key": "mma_mixed_martial_arts",
                    "commence_time": "2026-12-26T15:00:00Z",
                    "completed": True,
                    "home_team": "Alpha",
                    "away_team": "Beta",
                    "scores": [
                        {"name": "Alpha", "score": "28"},
                        {"name": "Beta", "score": "28"},
                    ],
                }
            ]
        )

    settled_at = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)
    async with OddsApiScoresClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    ) as client:
        worker = SettlementWorker(repo, client)
        settled_count = await worker.run_once(
            ["soccer_epl", "mma_mixed_martial_arts"],
            now=settled_at,
        )

    assert settled_count == 5

    row_home_win = await repo.get_bet(bet_home_win.id)
    row_away_loss = await repo.get_bet(bet_away_loss.id)
    row_draw_win = await repo.get_bet(bet_draw_win.id)
    row_draw_home_loss = await repo.get_bet(bet_draw_home_loss.id)
    row_mma_push = await repo.get_bet(bet_mma_draw_push.id)

    assert row_home_win is not None
    assert row_home_win.status == BetStatus.WON.value
    assert row_home_win.pnl_eur == pytest.approx(57.5)
    assert row_home_win.settled_at is not None
    assert row_home_win.settled_at.replace(tzinfo=UTC) == settled_at

    assert row_away_loss is not None
    assert row_away_loss.status == BetStatus.LOST.value
    assert row_away_loss.pnl_eur == pytest.approx(-25.0)

    assert row_draw_win is not None
    assert row_draw_win.status == BetStatus.WON.value
    assert row_draw_win.pnl_eur == pytest.approx(50.0)

    assert row_draw_home_loss is not None
    assert row_draw_home_loss.status == BetStatus.LOST.value
    assert row_draw_home_loss.pnl_eur == pytest.approx(-30.0)

    assert row_mma_push is not None
    assert row_mma_push.status == BetStatus.PUSHED.value
    assert row_mma_push.pnl_eur == pytest.approx(0.0)


async def test_settlement_totals_over_under_win_loss_and_push(repo: BettingRepository) -> None:
    kickoff = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)
    ev_high = build_canonical_event_id("soccer_epl", "Arsenal", "Chelsea", kickoff)
    ev_two = build_canonical_event_id("soccer_epl", "Spurs", "Villa", kickoff)

    await _seed_event(repo, canonical_event_id=ev_high, home_team="Arsenal", away_team="Chelsea")
    await _seed_event(repo, canonical_event_id=ev_two, home_team="Spurs", away_team="Villa")

    # Match 1: 2-1 => total 3.0
    over_25_win = await _seed_bet(
        repo,
        canonical_event_id=ev_high,
        market="totals",
        selection="Over 2.5",
        placed_odds=1.90,
        stake_eur=100.0,
    )
    under_25_loss = await _seed_bet(
        repo,
        canonical_event_id=ev_high,
        market="totals",
        selection="Under 2.5",
        placed_odds=2.00,
        stake_eur=40.0,
    )

    # Match 2: 1-1 => total 2.0 (push on 2.0, under 2.5 win, over 2.5 loss)
    over_20_push = await _seed_bet(
        repo,
        canonical_event_id=ev_two,
        market="totals",
        selection="Over 2.0",
        placed_odds=1.75,
        stake_eur=60.0,
        mode="live",
        status=BetStatus.PLACED.value,
    )
    under_20_push = await _seed_bet(
        repo,
        canonical_event_id=ev_two,
        market="totals",
        selection="Under 2.0",
        placed_odds=2.10,
        stake_eur=35.0,
    )
    under_25_win = await _seed_bet(
        repo,
        canonical_event_id=ev_two,
        market="totals",
        selection="Under 2.5",
        placed_odds=1.85,
        stake_eur=50.0,
    )
    over_25_loss = await _seed_bet(
        repo,
        canonical_event_id=ev_two,
        market="totals",
        selection="Over 2.5",
        placed_odds=2.05,
        stake_eur=20.0,
    )

    payload = [
        {
            "id": "t1",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T15:00:00Z",
            "completed": True,
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "scores": [{"name": "Arsenal", "score": "2"}, {"name": "Chelsea", "score": "1"}],
        },
        {
            "id": "t2",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T15:00:00Z",
            "completed": True,
            "home_team": "Spurs",
            "away_team": "Villa",
            "scores": [{"name": "Spurs", "score": "1"}, {"name": "Villa", "score": "1"}],
        },
    ]

    async with OddsApiScoresClient(
        api_key="test-key",
        transport=httpx.MockTransport(lambda _req: _json_response(payload)),
    ) as client:
        worker = SettlementWorker(repo, client)
        settled = await worker.run_once(["soccer_epl"])

    assert settled == 6
    assert (await repo.get_bet(over_25_win.id)).status == BetStatus.WON.value  # type: ignore[union-attr]
    assert (await repo.get_bet(over_25_win.id)).pnl_eur == pytest.approx(90.0)  # type: ignore[union-attr]
    assert (await repo.get_bet(under_25_loss.id)).status == BetStatus.LOST.value  # type: ignore[union-attr]
    assert (await repo.get_bet(under_25_loss.id)).pnl_eur == pytest.approx(-40.0)  # type: ignore[union-attr]
    assert (await repo.get_bet(over_20_push.id)).status == BetStatus.PUSHED.value  # type: ignore[union-attr]
    assert (await repo.get_bet(over_20_push.id)).pnl_eur == pytest.approx(0.0)  # type: ignore[union-attr]
    assert (await repo.get_bet(under_20_push.id)).status == BetStatus.PUSHED.value  # type: ignore[union-attr]
    assert (await repo.get_bet(under_20_push.id)).pnl_eur == pytest.approx(0.0)  # type: ignore[union-attr]
    assert (await repo.get_bet(under_25_win.id)).status == BetStatus.WON.value  # type: ignore[union-attr]
    assert (await repo.get_bet(under_25_win.id)).pnl_eur == pytest.approx(42.5)  # type: ignore[union-attr]
    assert (await repo.get_bet(over_25_loss.id)).status == BetStatus.LOST.value  # type: ignore[union-attr]
    assert (await repo.get_bet(over_25_loss.id)).pnl_eur == pytest.approx(-20.0)  # type: ignore[union-attr]


async def test_settlement_spreads_handicap_win_loss_and_push(repo: BettingRepository) -> None:
    kickoff = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)
    # Also verify CanonicalEventRow matching when canonical_event_id is a custom key.
    custom_event_id = "ev_custom_ars_che_20261226"
    await _seed_event(
        repo,
        canonical_event_id=custom_event_id,
        league="soccer_epl",
        home_team="Arsenal",
        away_team="Chelsea",
        commence_time=kickoff,
    )

    # Final score: Arsenal 2 - 1 Chelsea
    home_minus_10_push = await _seed_bet(
        repo,
        canonical_event_id=custom_event_id,
        market="spreads",
        selection="Arsenal -1.0",
        placed_odds=2.05,
        stake_eur=50.0,
        mode="paper",
        status=BetStatus.PLACED.value,
    )
    home_minus_15_loss = await _seed_bet(
        repo,
        canonical_event_id=custom_event_id,
        market="spreads",
        selection="Arsenal -1.5",
        placed_odds=2.45,
        stake_eur=30.0,
        mode="live",
        status=BetStatus.PLACED.value,
    )
    away_plus_15_win = await _seed_bet(
        repo,
        canonical_event_id=custom_event_id,
        market="spreads",
        selection="Chelsea +1.5",
        placed_odds=1.80,
        stake_eur=40.0,
        mode="live",
        status=BetStatus.PENDING.value,
    )
    away_plus_10_push = await _seed_bet(
        repo,
        canonical_event_id=custom_event_id,
        market="spreads",
        selection="Chelsea +1.0",
        placed_odds=1.95,
        stake_eur=25.0,
        mode="paper",
        status=BetStatus.PENDING.value,
    )

    payload = [
        {
            "id": "sp1",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T15:00:00Z",
            "completed": True,
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "scores": [{"name": "Arsenal", "score": "2"}, {"name": "Chelsea", "score": "1"}],
        }
    ]

    async with OddsApiScoresClient(
        api_key="test-key",
        transport=httpx.MockTransport(lambda _req: _json_response(payload)),
    ) as client:
        worker = SettlementWorker(repo, client)
        settled = await worker.run_once(["soccer_epl"])

    assert settled == 4
    r1 = await repo.get_bet(home_minus_10_push.id)
    r2 = await repo.get_bet(home_minus_15_loss.id)
    r3 = await repo.get_bet(away_plus_15_win.id)
    r4 = await repo.get_bet(away_plus_10_push.id)

    assert r1 is not None and r1.status == BetStatus.PUSHED.value and r1.pnl_eur == 0.0
    assert r2 is not None and r2.status == BetStatus.LOST.value and r2.pnl_eur == -30.0
    assert r3 is not None and r3.status == BetStatus.WON.value and r3.pnl_eur == pytest.approx(32.0)
    assert r4 is not None and r4.status == BetStatus.PUSHED.value and r4.pnl_eur == 0.0


async def test_settlement_skips_incomplete_preserves_settled_and_updates_stats(
    repo: BettingRepository,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "settlement-secret-key-xyz"
    kickoff = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)
    ev_done = build_canonical_event_id("soccer_epl", "Arsenal", "Chelsea", kickoff)
    ev_live = build_canonical_event_id("soccer_epl", "Liverpool", "Everton", kickoff)

    await _seed_event(repo, canonical_event_id=ev_done, home_team="Arsenal", away_team="Chelsea")
    await _seed_event(repo, canonical_event_id=ev_live, home_team="Liverpool", away_team="Everton")

    # Already settled bets that MUST remain untouched
    prior_settled_at = datetime(2026, 12, 26, 16, 30, tzinfo=UTC)
    already_won = await _seed_bet(
        repo,
        canonical_event_id=ev_done,
        market="h2h",
        selection="Arsenal",
        placed_odds=2.00,
        stake_eur=50.0,
        mode="paper",
        status=BetStatus.WON.value,
        pnl_eur=50.0,
        settled_at=prior_settled_at,
    )
    already_void = await _seed_bet(
        repo,
        canonical_event_id=ev_done,
        market="h2h",
        selection="Chelsea",
        placed_odds=3.00,
        stake_eur=10.0,
        mode="live",
        status=BetStatus.VOID.value,
        pnl_eur=0.0,
        settled_at=prior_settled_at,
    )

    # Open bet on completed match -> should settle
    open_done = await _seed_bet(
        repo,
        canonical_event_id=ev_done,
        market="spreads",
        selection="Arsenal -1.5",
        placed_odds=2.50,
        stake_eur=20.0,
        mode="live",
        status=BetStatus.PLACED.value,
    )
    # Open bet on incomplete match -> should be skipped
    open_incomplete = await _seed_bet(
        repo,
        canonical_event_id=ev_live,
        market="h2h",
        selection="Liverpool",
        placed_odds=1.70,
        stake_eur=25.0,
        mode="paper",
        status=BetStatus.PENDING.value,
    )

    payload = [
        {
            "id": "g_done",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T15:00:00Z",
            "completed": True,
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "scores": [{"name": "Arsenal", "score": "3"}, {"name": "Chelsea", "score": "1"}],
        },
        {
            "id": "g_live",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-26T15:00:00Z",
            "completed": False,
            "home_team": "Liverpool",
            "away_team": "Everton",
            "scores": [{"name": "Liverpool", "score": "1"}, {"name": "Everton", "score": "0"}],
        },
    ]

    with caplog.at_level(logging.INFO):
        async with OddsApiScoresClient(
            api_key=secret_key,
            transport=httpx.MockTransport(lambda _req: _json_response(payload)),
        ) as client:
            worker = SettlementWorker(repo, client)
            settled_count = await worker.run_once(["soccer_epl"])

    assert settled_count == 1
    assert secret_key not in caplog.text
    assert "apiKey" not in caplog.text

    untouched_won = await repo.get_bet(already_won.id)
    untouched_void = await repo.get_bet(already_void.id)
    settled_live = await repo.get_bet(open_done.id)
    still_open = await repo.get_bet(open_incomplete.id)

    assert untouched_won is not None
    assert untouched_won.status == BetStatus.WON.value
    assert untouched_won.pnl_eur == pytest.approx(50.0)
    assert untouched_won.settled_at is not None
    assert untouched_won.settled_at.replace(tzinfo=UTC) == prior_settled_at

    assert untouched_void is not None
    assert untouched_void.status == BetStatus.VOID.value
    assert untouched_void.pnl_eur == pytest.approx(0.0)

    assert settled_live is not None
    assert settled_live.status == BetStatus.WON.value
    assert settled_live.pnl_eur == pytest.approx(30.0)

    assert still_open is not None
    assert still_open.status == BetStatus.PENDING.value
    assert still_open.pnl_eur is None

    stats = await repo.get_bet_stats()
    assert stats.total_bets == 4
    assert stats.open_bets == 1
    assert stats.settled_bets == 3
    assert stats.won_bets == 2
    assert stats.void_bets == 1
    assert stats.total_pnl_eur == pytest.approx(80.0)
    assert stats.paper_roi_pct == pytest.approx(50.0 / 50.0)
    assert stats.real_roi_pct == pytest.approx(30.0 / 30.0)
