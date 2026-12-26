"""End-to-end integration tests for ingestion -> devig -> +EV -> dedupe -> bet -> CLV."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select

from src.agents.trap_check import TrapCheckResult, TrapCheckRunner
from src.bot.telegram_bot import TelegramSignalBot
from src.core.config import AppConfig, Settings, StrategyConfig, load_strategy_config
from src.core.models import BetMode, BetRecord, DevigMethod, RulesProfile, TaxRegime
from src.db.repository import BettingRepository
from src.db.schema import (
    BetRow,
    SignalRow,
    create_async_session_factory,
    create_sqlite_async_engine,
    init_db,
)
from src.engine.clv import calculate_clv
from src.ingestion.odds_api import OddsApiClient
from src.main import (
    apply_exchange_commission,
    configure_logging,
    process_fetch_result,
    run_dry_run,
    run_live,
)
from src.workers.clv_worker import ClvWorker


def _build_mock_odds_api_transport(now: datetime) -> httpx.MockTransport:
    kickoff = (now + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")
    updated = now.isoformat().replace("+00:00", "Z")

    def _handler(_request: httpx.Request) -> httpx.Response:
        payload = [
            {
                "id": "epl_int_1",
                "sport_key": "soccer_epl",
                "commence_time": kickoff,
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [
                                    {"name": "Arsenal", "price": 2.04},
                                    {"name": "Draw", "price": 3.55},
                                    {"name": "Chelsea", "price": 3.85},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "olybet",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [
                                    {"name": "Arsenal", "price": 2.28},
                                    {"name": "Draw", "price": 3.30},
                                    {"name": "Chelsea", "price": 3.40},
                                ],
                            }
                        ],
                    },
                ],
            }
        ]
        return httpx.Response(
            status_code=200,
            json=payload,
            headers={"x-requests-remaining": "500", "x-requests-used": "10"},
        )

    return httpx.MockTransport(_handler)


async def test_end_to_end_pipeline_snapshot_to_clv(tmp_path: Path) -> None:
    """Verify snapshot -> worst_case devig -> +EV signal -> dedupe -> paper bet -> CLV."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    db_file = tmp_path / "integration.db"
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{db_file}")
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    strategy: StrategyConfig = load_strategy_config("config/strategy_config.yaml")

    assert strategy.devig_method == DevigMethod.WORST_CASE

    try:
        await init_db(engine)

        transport = _build_mock_odds_api_transport(now)
        async with OddsApiClient(
            api_key="test-key",
            sharp_sources=strategy.sharp_books,
            transport=transport,
        ) as client:
            fetch_result = await client.fetch_odds(sport="soccer_epl")

        # 1) First pass: worst_case devig -> +EV signal emitted & persisted
        emitted_first = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=1000.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            now=now,
        )
        assert len(emitted_first) == 1
        saved_signal_row, signal = emitted_first[0]
        assert signal.selection == "Arsenal"
        assert signal.bookmaker == "olybet"
        assert signal.rules_profile == RulesProfile.SOCCER_90M_3WAY
        assert signal.ev_pct >= strategy.ev_thresholds.min_ev_pct
        assert signal.recommended_stake_eur > 0.0
        assert signal.recommended_stake_eur % strategy.stake_rounding_step_eur == 0.0

        # 2) Second pass immediately after with unchanged EV: blocked by dedupe cooldown
        emitted_second = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=1000.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            now=now + timedelta(minutes=1),
        )
        assert emitted_second == []

        # 3) Log a paper bet from the emitted signal
        bet_row = await repository.save_bet(
            BetRecord(
                canonical_event_id=signal.canonical_event_id,
                dedupe_key=signal.dedupe_key,
                bookmaker=signal.bookmaker,
                market=signal.market,
                selection=signal.selection,
                rules_profile=signal.rules_profile,
                signal_odds=signal.offered_odds,
                placed_odds=signal.offered_odds,
                stake_eur=signal.recommended_stake_eur,
                mode=BetMode.PAPER,
                tax_regime=TaxRegime.EMTA_LICENSED,
                placed_at=now,
            ),
            signal_id=saved_signal_row.id,
        )
        assert bet_row.id is not None

        # 4) Run CLV worker within <= 2 minutes of kickoff
        clv_worker = ClvWorker(
            repository,
            devig_method=strategy.devig_method,
            sharp_books=strategy.sharp_books,
        )
        updated_count = await clv_worker.run_once(now=now)
        assert updated_count == 1

        async with session_factory() as session:
            refreshed_bet = (
                await session.execute(select(BetRow).where(BetRow.id == bet_row.id))
            ).scalar_one()
            all_signals = (await session.execute(select(SignalRow))).scalars().all()

        assert len(all_signals) == 1
        assert refreshed_bet.closing_fair_prob is not None
        assert 0.45 < refreshed_bet.closing_fair_prob < 0.50
        expected_clv = calculate_clv(
            refreshed_bet.placed_odds,
            refreshed_bet.closing_fair_prob,
        )
        assert refreshed_bet.clv_pct == expected_clv
        assert refreshed_bet.clv_pct > 0.0
    finally:
        await engine.dispose()


async def test_dry_run_mode_executes_cleanly(capsys) -> None:
    """Verify `--dry-run` runner executes end-to-end without real API keys."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    app_cfg = AppConfig(
        settings=Settings(_env_file=None, bankroll_eur=1000.0, kelly_fraction=0.25),
        strategy=load_strategy_config("config/strategy_config.yaml"),
    )
    summary = await run_dry_run(app_config=app_cfg, now=now)

    captured = capsys.readouterr().out
    assert summary["snapshots"] == 6
    assert summary["signals"] == 1
    assert summary["clv_updated"] == 1
    assert "[DRY-RUN SIGNAL #" in captured
    assert "[DRY-RUN SUMMARY]" in captured


async def test_zero_stake_signal_is_not_sent_to_telegram(tmp_path: Path) -> None:
    """Signals whose 0.25x Kelly stake rounds down below 5 EUR must not go to Telegram."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'zero_stake.db'}")
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    strategy = load_strategy_config("config/strategy_config.yaml")

    mock_tg = MagicMock(spec=TelegramSignalBot)
    mock_tg.send_signal = AsyncMock()

    try:
        await init_db(engine)
        transport = _build_mock_odds_api_transport(now)
        async with OddsApiClient(
            api_key="test-key",
            sharp_sources=strategy.sharp_books,
            transport=transport,
        ) as client:
            fetch_result = await client.fetch_odds(sport="soccer_epl")

        # Bankroll 150 EUR -> 0.25x Kelly on ~9% EV at 2.28 is ~2.6 EUR -> rounds to 0 EUR.
        emitted = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=150.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            telegram_bot=mock_tg,
            now=now,
        )
        assert emitted == []
        mock_tg.send_signal.assert_not_awaited()
        assert await repository.list_signals() == []
    finally:
        await engine.dispose()


async def test_run_live_once_executes_single_cycle_with_eu_region(tmp_path: Path) -> None:
    """Verify `--once` runs exactly one ingestion cycle with regions=eu and exits."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    seen_regions: list[str] = []
    seen_paths: list[str] = []

    base_transport = _build_mock_odds_api_transport(now)

    def _recording_handler(request: httpx.Request) -> httpx.Response:
        seen_regions.append(request.url.params.get("regions", ""))
        seen_paths.append(request.url.path)
        return base_transport.handle_request(request)

    app_cfg = AppConfig(
        settings=Settings(
            _env_file=None,
            odds_api_key="live-smoke-key",
            db_path=str(tmp_path / "once_smoke.db"),
            bankroll_eur=1000.0,
            kelly_fraction=0.25,
        ),
        strategy=load_strategy_config("config/strategy_config.yaml"),
    )
    app_cfg.strategy.allowed_leagues = ["soccer_epl"]

    summary = await run_live(
        app_config=app_cfg,
        run_once=True,
        transport=httpx.MockTransport(_recording_handler),
    )

    assert seen_paths == ["/v4/sports/soccer_epl/odds"]
    assert seen_regions == ["eu"]
    assert summary["snapshots"] == 6
    assert summary["signals"] == 1


def test_configure_logging_suppresses_httpx_and_httpcore_info_logs() -> None:
    """Verify httpx and httpcore loggers are clamped to WARNING to avoid URL secret leaks."""
    configure_logging()
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING


async def test_grouped_alerts_soft_bookmaker_allowlist_and_exchange_commission(
    tmp_path: Path,
) -> None:
    """Verify allowlist filtering, exchange commission net odds, and consolidated alerts."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    kickoff = (now + timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
    updated = now.isoformat().replace("+00:00", "Z")

    assert apply_exchange_commission(2.50, "matchbook", {"matchbook": 0.02}) == pytest.approx(2.47)
    assert apply_exchange_commission(2.50, "coolbet", {"matchbook": 0.02}) == pytest.approx(2.50)

    def _handler(_request: httpx.Request) -> httpx.Response:
        payload = [
            {
                "id": "epl_group_1",
                "sport_key": "soccer_epl",
                "commence_time": kickoff,
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [
                                    {"name": "Arsenal", "price": 2.80},
                                    {"name": "Draw", "price": 3.30},
                                    {"name": "Chelsea", "price": 2.70},
                                ],
                            }
                        ],
                    },
                    {
                        # Region-locked bookie with highest raw odds; must be filtered out
                        "key": "winamax_de",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [{"name": "Arsenal", "price": 3.60}],
                            }
                        ],
                    },
                    {
                        # Matchbook raw 3.35 -> net 1 + (3.35 - 1) * 0.98 = 3.303 (winner)
                        "key": "matchbook",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [{"name": "Arsenal", "price": 3.35}],
                            }
                        ],
                    },
                    {
                        "key": "coolbet",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [{"name": "Arsenal", "price": 3.25}],
                            }
                        ],
                    },
                    {
                        "key": "nordicbet",
                        "last_update": updated,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": updated,
                                "outcomes": [{"name": "Arsenal", "price": 3.15}],
                            }
                        ],
                    },
                ],
            }
        ]
        return httpx.Response(
            status_code=200,
            json=payload,
            headers={"x-requests-remaining": "400", "x-requests-used": "100"},
        )

    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'grouped.db'}")
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    strategy = load_strategy_config("config/strategy_config.yaml").model_copy(
        update={
            "allowed_soft_bookmakers": ["coolbet", "nordicbet", "matchbook"],
        }
    )

    mock_tg = MagicMock(spec=TelegramSignalBot)
    mock_tg.send_signal = AsyncMock(return_value=777)

    try:
        await init_db(engine)
        async with OddsApiClient(
            api_key="test-key",
            sharp_sources=strategy.sharp_books,
            transport=httpx.MockTransport(_handler),
        ) as client:
            fetch_result = await client.fetch_odds(sport="soccer_epl")

        emitted = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=1000.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            telegram_bot=mock_tg,
            now=now,
        )

        # Consolidated into 1 Telegram alert (winamax_de filtered out)
        assert len(emitted) == 1
        _, best_signal = emitted[0]
        assert best_signal.bookmaker == "matchbook"
        assert best_signal.offered_odds == pytest.approx(3.303)

        mock_tg.send_signal.assert_awaited_once()
        kwargs = mock_tg.send_signal.await_args.kwargs
        assert kwargs["sharp_source"] == "pinnacle"
        alt_books = [alt.bookmaker for alt in kwargs["also_at"]]
        assert alt_books == ["coolbet", "nordicbet"]

        # Immediate second cycle must not emit coolbet or nordicbet separately
        emitted_next = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=1000.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            telegram_bot=mock_tg,
            now=now + timedelta(seconds=15),
        )
        assert emitted_next == []
        assert mock_tg.send_signal.await_count == 1
    finally:
        await engine.dispose()


async def test_async_trap_check_updates_db_and_edits_telegram_message(tmp_path: Path) -> None:
    """Verify trap check runs asynchronously after initial Telegram signal dispatch."""
    now = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'trap.db'}")
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    strategy = load_strategy_config("config/strategy_config.yaml")

    mock_tg = MagicMock(spec=TelegramSignalBot)
    mock_tg.send_signal = AsyncMock(return_value=555)
    mock_tg.update_signal_trap_block = AsyncMock()

    mock_trap_runner = MagicMock(spec=TrapCheckRunner)
    mock_trap_runner.check_signal = AsyncMock(
        return_value=TrapCheckResult(
            risk_level="low",
            summary="No late injuries or lineup rotations reported.",
            sources=["bbc.com"],
        )
    )
    bg_tasks: set[asyncio.Task[object]] = set()

    try:
        await init_db(engine)
        async with OddsApiClient(
            api_key="test-key",
            sharp_sources=strategy.sharp_books,
            transport=_build_mock_odds_api_transport(now),
        ) as client:
            fetch_result = await client.fetch_odds(sport="soccer_epl")

        emitted = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=1000.0,
            kelly_fraction=0.25,
            max_event_exposure_pct=0.03,
            telegram_bot=mock_tg,
            trap_runner=mock_trap_runner,
            background_tasks=bg_tasks,
            now=now,
        )
        assert len(emitted) == 1
        saved_row, _ = emitted[0]
        mock_tg.send_signal.assert_awaited_once()

        # Wait for background trap-check task to complete
        if bg_tasks:
            await asyncio.gather(*list(bg_tasks))

        mock_trap_runner.check_signal.assert_awaited_once()
        mock_tg.update_signal_trap_block.assert_awaited_once()
        trap_args = mock_tg.update_signal_trap_block.await_args
        assert trap_args.args[1] == saved_row.id
        assert trap_args.args[2] == 555
        assert "🟢 Trap check (low): No late injuries" in trap_args.args[3]

        refreshed = await repository.get_signal(saved_row.id)
        assert refreshed is not None
        assert refreshed.trap_status == "low"
    finally:
        await engine.dispose()
