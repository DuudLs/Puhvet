"""Application entrypoint and async orchestration runner for Puhvet V1."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from telegram import Bot

from src.agents.trap_check import TrapCheckRunner, format_trap_block
from src.bot.ops import OpsAlerter
from src.bot.telegram_bot import TelegramSignalBot
from src.core.config import AppConfig, StrategyConfig, load_app_config
from src.core.models import (
    BetMode,
    BetRecord,
    DevigMethod,
    OddsSnapshot,
    RulesProfile,
    Signal,
    TaxRegime,
)
from src.db.repository import BettingRepository
from src.db.schema import (
    CanonicalEventRow,
    OddsSnapshotRow,
    SignalRow,
    create_async_session_factory,
    create_sqlite_async_engine,
    init_db,
)
from src.engine.devig import ExcessiveVigError, devig_odds
from src.engine.strategies import RulesProfileMismatchError, evaluate_ev_signal
from src.ingestion.base import FetchOddsResult, OddsProvider
from src.ingestion.normalizer import EntityNormalizer
from src.ingestion.odds_api import OddsApiClient
from src.ingestion.scores import OddsApiScoresClient
from src.workers.clv_worker import ClvWorker
from src.workers.dedupe import build_dedupe_key, should_emit_signal_for_key
from src.workers.settlement_worker import SettlementWorker

logger = logging.getLogger(__name__)


def _snapshot_to_row(snapshot: OddsSnapshot) -> OddsSnapshotRow:
    """Convert a domain `OddsSnapshot` into an ORM `OddsSnapshotRow`."""
    return OddsSnapshotRow(
        canonical_event_id=snapshot.canonical_event_id,
        bookmaker=snapshot.bookmaker,
        market=snapshot.market,
        selection=snapshot.selection,
        odds_decimal=snapshot.odds_decimal,
        line=snapshot.line,
        rules_profile=snapshot.rules_profile.value,
        is_sharp=snapshot.is_sharp,
        captured_at=snapshot.captured_at,
    )


def _signal_to_row(signal: Signal, *, sent_at: datetime | None = None) -> SignalRow:
    """Convert a domain `Signal` into an ORM `SignalRow`."""
    return SignalRow(
        dedupe_key=signal.dedupe_key,
        canonical_event_id=signal.canonical_event_id,
        sport=signal.sport,
        league=signal.league,
        market=signal.market,
        selection=signal.selection,
        bookmaker=signal.bookmaker,
        signal_type=signal.signal_type.value,
        rules_profile=signal.rules_profile.value,
        offered_odds=signal.offered_odds,
        fair_prob=signal.fair_prob,
        fair_odds=signal.fair_odds,
        ev_pct=signal.ev_pct,
        sharp_vig=signal.sharp_vig,
        recommended_stake_eur=signal.recommended_stake_eur,
        telegram_message_id=signal.telegram_message_id,
        trap_status=signal.trap_status,
        sent_at=sent_at if sent_at is not None else signal.sent_at,
        created_at=signal.created_at,
    )


def apply_exchange_commission(
    odds_decimal: float,
    bookmaker: str,
    exchange_commission_pct: Mapping[str, float],
) -> float:
    """Compute net decimal odds after exchange commission: ``1 + (odds - 1) * (1 - c)``."""
    commission = exchange_commission_pct.get(bookmaker.strip().lower(), 0.0)
    if commission <= 0.0:
        return odds_decimal
    return 1.0 + (odds_decimal - 1.0) * (1.0 - commission)


def _select_sharp_market_odds(
    snapshots: Sequence[OddsSnapshot],
    sharp_books: Sequence[str],
    target_selection: str,
) -> tuple[str, dict[str, float]] | None:
    """Pick the highest-priority sharp book offering >=2 outcomes including `target_selection`."""
    by_book: dict[str, dict[str, float]] = {}
    for snap in snapshots:
        if snap.is_sharp:
            by_book.setdefault(snap.bookmaker, {})[snap.selection] = snap.odds_decimal

    ordered_books = [b for b in sharp_books if b in by_book] + [
        b for b in by_book if b not in sharp_books
    ]
    for book in ordered_books:
        odds_map = by_book[book]
        if len(odds_map) >= 2 and target_selection in odds_map:
            return book, odds_map
    return None


async def _run_trap_check_and_update(
    *,
    trap_runner: TrapCheckRunner,
    repository: BettingRepository,
    telegram_bot: TelegramSignalBot | None,
    signal: Signal,
    signal_id: int,
    telegram_msg_id: int | None,
    sharp_source: str,
    alternatives: Sequence[Signal],
    home_team: str | None = None,
    away_team: str | None = None,
) -> None:
    """Run async trap check in background, store trap_status, and edit Telegram message."""
    result = await trap_runner.check_signal(
        signal,
        home_team=home_team,
        away_team=away_team,
    )
    try:
        await repository.update_signal_trap_status(signal_id, result.risk_level)
    except Exception as exc:
        logger.warning(
            "Failed to persist trap_status for signal_id=%s: %s",
            signal_id,
            type(exc).__name__,
        )

    if telegram_bot is not None and telegram_msg_id is not None:
        try:
            await telegram_bot.update_signal_trap_block(
                signal,
                signal_id,
                telegram_msg_id,
                format_trap_block(result),
                sharp_source=sharp_source,
                also_at=alternatives,
            )
        except Exception as exc:
            logger.warning(
                "Failed to edit Telegram message %s with trap block: %s",
                telegram_msg_id,
                type(exc).__name__,
            )


async def process_fetch_result(
    fetch_result: FetchOddsResult,
    *,
    repository: BettingRepository,
    strategy: StrategyConfig,
    bankroll_eur: float,
    kelly_fraction: float,
    max_event_exposure_pct: float,
    telegram_bot: TelegramSignalBot | None = None,
    ops_alerter: OpsAlerter | None = None,
    trap_runner: TrapCheckRunner | None = None,
    background_tasks: set[asyncio.Task[Any]] | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
) -> list[tuple[SignalRow, Signal]]:
    """Persist fetched events/snapshots, run deterministic strategy, dedupe, and dispatch."""
    current_time = now if now is not None else datetime.now(UTC)
    allowed_leagues = set(strategy.allowed_leagues)

    if ops_alerter is not None and fetch_result.quota is not None:
        if fetch_result.quota.is_low_quota and fetch_result.quota.remaining_pct is not None:
            await ops_alerter.check_api_credits(
                remaining=fetch_result.quota.remaining_pct,
                now=current_time,
                provider=fetch_result.provider,
            )

    event_meta: dict[str, tuple[str, str]] = {}
    event_teams: dict[str, tuple[str, str]] = {}
    for event in fetch_result.events:
        event_meta[event.canonical_event_id] = (event.sport, event.league)
        event_teams[event.canonical_event_id] = (event.home_team, event.away_team)
        await repository.upsert_canonical_event(
            CanonicalEventRow(
                canonical_event_id=event.canonical_event_id,
                sport=event.sport,
                league=event.league,
                home_team=event.home_team,
                away_team=event.away_team,
                commence_time=event.commence_time,
                rules_profile=event.rules_profile.value,
            )
        )

    if fetch_result.snapshots:
        await repository.add_odds_snapshots(
            [_snapshot_to_row(snap) for snap in fetch_result.snapshots]
        )

    grouped: dict[tuple[str, str, float | None, RulesProfile], list[OddsSnapshot]] = {}
    for snap in fetch_result.snapshots:
        key = (snap.canonical_event_id, snap.market, snap.line, snap.rules_profile)
        grouped.setdefault(key, []).append(snap)

    emitted: list[tuple[SignalRow, Signal]] = []
    devig_method = DevigMethod(strategy.devig_method)
    allowed_soft = {b.strip().lower() for b in strategy.allowed_soft_bookmakers if b.strip()}
    candidates_by_outcome: dict[tuple[str, str, str], list[tuple[Signal, str]]] = {}

    for (event_id, market, _line, rules_profile), group_snaps in grouped.items():
        sport, league = event_meta.get(event_id, ("unknown", "unknown"))
        if allowed_leagues and league not in allowed_leagues:
            continue

        soft_snaps = [
            snap
            for snap in group_snaps
            if not snap.is_sharp
            and (not allowed_soft or snap.bookmaker.strip().lower() in allowed_soft)
        ]
        if not soft_snaps:
            continue

        current_exposure = await repository.get_event_current_exposure(event_id)

        for soft in soft_snaps:
            sharp_pick = _select_sharp_market_odds(
                group_snaps,
                sharp_books=strategy.sharp_books,
                target_selection=soft.selection,
            )
            if sharp_pick is None:
                continue

            sharp_book, sharp_odds_map = sharp_pick
            net_offered_odds = apply_exchange_commission(
                soft.odds_decimal,
                soft.bookmaker,
                strategy.exchange_commission_pct,
            )
            try:
                devig_result = devig_odds(
                    sharp_odds_map,
                    method=devig_method,
                    rules_profile=rules_profile,
                    sharp_book=sharp_book,
                    max_sharp_vig=strategy.max_sharp_vig,
                    target_selection=soft.selection,
                )
                dedupe_key = build_dedupe_key(
                    event_id=event_id,
                    market=market,
                    selection=soft.selection,
                    soft_source=soft.bookmaker,
                )
                signal = evaluate_ev_signal(
                    canonical_event_id=event_id,
                    sport=sport,
                    league=league,
                    market=market,
                    selection=soft.selection,
                    bookmaker=soft.bookmaker,
                    offered_odds=net_offered_odds,
                    soft_rules_profile=soft.rules_profile,
                    devig_result=devig_result,
                    bankroll_eur=bankroll_eur,
                    kelly_fraction=kelly_fraction,
                    max_event_exposure_pct=max_event_exposure_pct,
                    current_event_exposure_eur=current_exposure,
                    stake_rounding_step_eur=strategy.stake_rounding_step_eur,
                    min_ev_pct=strategy.ev_thresholds.min_ev_pct,
                    max_sharp_vig=strategy.max_sharp_vig,
                    max_ev_palpable_error=strategy.max_ev_palpable_error,
                    dedupe_key=dedupe_key,
                )
            except (ExcessiveVigError, RulesProfileMismatchError, ValueError) as exc:
                logger.debug(
                    "Skipped %s/%s (%s): %s", event_id, soft.selection, soft.bookmaker, exc
                )
                continue

            if signal is None or signal.recommended_stake_eur <= 0.0:
                continue

            allowed = await should_emit_signal_for_key(
                repository,
                dedupe_key=signal.dedupe_key,
                new_ev_pct=signal.ev_pct,
                cooldown_minutes=strategy.cooldown.per_market_minutes,
                now=current_time,
            )
            if not allowed:
                continue

            outcome_key = (event_id, market, soft.selection)
            candidates_by_outcome.setdefault(outcome_key, []).append((signal, sharp_book))

    for candidates in candidates_by_outcome.values():
        candidates.sort(key=lambda item: (item[0].offered_odds, item[0].ev_pct), reverse=True)
        best_signal, best_sharp_book = candidates[0]
        alternatives = [alt_sig for alt_sig, _ in candidates[1:]]

        saved_row = await repository.add_signal(
            _signal_to_row(best_signal, sent_at=current_time),
        )
        telegram_msg_id: int | None = None
        if dry_run:
            also_suffix = ""
            if alternatives:
                also_parts = ", ".join(
                    f"{alt.bookmaker} {alt.offered_odds:.2f} ({alt.ev_pct * 100:+.1f}%)"
                    for alt in alternatives
                )
                also_suffix = f" | Also @: {also_parts}"
            print(
                f"[DRY-RUN SIGNAL #{saved_row.id}] {best_signal.canonical_event_id} | "
                f"{best_signal.market} | {best_signal.selection} @ {best_signal.bookmaker} "
                f"{best_signal.offered_odds:.2f} (Sharp: {best_sharp_book} vig "
                f"{best_signal.sharp_vig * 100:.2f}%, fair {best_signal.fair_odds:.3f}, "
                f"EV {best_signal.ev_pct * 100:+.2f}%, "
                f"stake {best_signal.recommended_stake_eur:.2f} EUR){also_suffix}"
            )
        elif telegram_bot is not None:
            telegram_msg_id = await telegram_bot.send_signal(
                best_signal,
                saved_row.id,
                sharp_source=best_sharp_book,
                also_at=alternatives,
            )
            if trap_runner is not None:
                home_team, away_team = event_teams.get(
                    best_signal.canonical_event_id,
                    (None, None),
                )
                task = asyncio.create_task(
                    _run_trap_check_and_update(
                        trap_runner=trap_runner,
                        repository=repository,
                        telegram_bot=telegram_bot,
                        signal=best_signal,
                        signal_id=saved_row.id,
                        telegram_msg_id=telegram_msg_id,
                        sharp_source=best_sharp_book,
                        alternatives=alternatives,
                        home_team=home_team,
                        away_team=away_team,
                    )
                )
                if background_tasks is not None:
                    background_tasks.add(task)
                    task.add_done_callback(background_tasks.discard)

        # Persist covered alternatives with sent_at so subsequent cycles honor their cooldown.
        for alt_signal in alternatives:
            alt_row = _signal_to_row(alt_signal, sent_at=current_time)
            alt_row.telegram_message_id = telegram_msg_id
            await repository.add_signal(alt_row)

        emitted.append((saved_row, best_signal))

    return emitted


def build_dry_run_transport(now: datetime | None = None) -> httpx.MockTransport:
    """Create a deterministic `httpx.MockTransport` with sample Odds API payloads."""
    current_time = now if now is not None else datetime.now(UTC)
    kickoff = (current_time + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")
    updated = current_time.isoformat().replace("+00:00", "Z")

    def _handler(request: httpx.Request) -> httpx.Response:
        league = request.url.path.split("/sports/")[1].split("/odds")[0]
        if league == "soccer_epl":
            payload = [
                {
                    "id": "dry_run_epl_1",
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
        else:
            payload = []

        return httpx.Response(
            status_code=200,
            json=payload,
            headers={
                "x-requests-remaining": "450",
                "x-requests-used": "50",
            },
        )

    return httpx.MockTransport(_handler)


async def run_ingestion_cycle(
    *,
    provider: OddsProvider,
    leagues: Sequence[str],
    repository: BettingRepository,
    strategy: StrategyConfig,
    bankroll_eur: float,
    kelly_fraction: float,
    max_event_exposure_pct: float,
    clv_worker: ClvWorker | None = None,
    telegram_bot: TelegramSignalBot | None = None,
    ops_alerter: OpsAlerter | None = None,
    trap_runner: TrapCheckRunner | None = None,
    background_tasks: set[asyncio.Task[Any]] | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
    quota_state: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Run one complete ingestion, strategy evaluation, and CLV capture pass."""
    current_time = now if now is not None else datetime.now(UTC)
    total_snapshots = 0
    total_signals = 0

    for league in leagues:
        try:
            fetch_result = await provider.fetch_odds(sport=league)
        except Exception as exc:
            logger.exception("Odds fetch failed for league=%s: %s", league, exc)
            if ops_alerter is not None:
                await ops_alerter.record_exception(
                    exc,
                    context=f"ingestion:{league}",
                    now=current_time,
                )
            continue

        if quota_state is not None and fetch_result.quota is not None:
            remaining = fetch_result.quota.requests_remaining
            used = fetch_result.quota.requests_used
            total = remaining + used if remaining is not None and used is not None else None
            quota_state.update(
                {
                    "remaining": remaining,
                    "used": used,
                    "total": total,
                    "remaining_pct": fetch_result.quota.remaining_pct,
                }
            )

        total_snapshots += len(fetch_result.snapshots)
        emitted = await process_fetch_result(
            fetch_result,
            repository=repository,
            strategy=strategy,
            bankroll_eur=bankroll_eur,
            kelly_fraction=kelly_fraction,
            max_event_exposure_pct=max_event_exposure_pct,
            telegram_bot=telegram_bot,
            ops_alerter=ops_alerter,
            trap_runner=trap_runner,
            background_tasks=background_tasks,
            dry_run=dry_run,
            now=current_time,
        )
        total_signals += len(emitted)

    if dry_run and total_signals > 0 and clv_worker is not None:
        # In dry-run, log paper bets for emitted signals so CLV calculation is exercised too.
        signals = await repository.list_signals(limit=total_signals)
        for sig in signals:
            await repository.save_bet(
                BetRecord(
                    canonical_event_id=sig.canonical_event_id,
                    dedupe_key=sig.dedupe_key,
                    bookmaker=sig.bookmaker,
                    market=sig.market,
                    selection=sig.selection,
                    rules_profile=RulesProfile(sig.rules_profile),
                    signal_odds=sig.offered_odds,
                    placed_odds=sig.offered_odds,
                    stake_eur=sig.recommended_stake_eur,
                    mode=BetMode.PAPER,
                    tax_regime=TaxRegime.EMTA_LICENSED,
                    placed_at=current_time,
                ),
                signal_id=sig.id,
            )

    clv_updated = 0
    if clv_worker is not None:
        clv_updated = await clv_worker.run_once(now=current_time)

    if ops_alerter is not None:
        latest_hb = await repository.get_latest_snapshot_time()
        await ops_alerter.check_feed_health(latest_hb, now=current_time)

    return {
        "snapshots": total_snapshots,
        "signals": total_signals,
        "clv_updated": clv_updated,
    }


async def run_dry_run(
    app_config: AppConfig | None = None,
    *,
    db_url: str = "sqlite+aiosqlite:///:memory:",
    now: datetime | None = None,
) -> dict[str, int]:
    """Execute one deterministic dry-run cycle with mocked odds and console logging."""
    config = app_config or load_app_config()
    engine = create_sqlite_async_engine(db_url)
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)
    normalizer = EntityNormalizer()
    clv_worker = ClvWorker(
        repository,
        devig_method=config.strategy.devig_method,
        sharp_books=config.strategy.sharp_books,
    )

    transport = build_dry_run_transport(now=now)
    async with OddsApiClient(
        api_key="dry-run-key",
        sharp_sources=config.strategy.sharp_books,
        normalizer=normalizer,
        transport=transport,
    ) as client:
        try:
            await init_db(engine)
            summary = await run_ingestion_cycle(
                provider=client,
                leagues=config.strategy.allowed_leagues,
                repository=repository,
                strategy=config.strategy,
                bankroll_eur=config.settings.bankroll_eur,
                kelly_fraction=config.settings.kelly_fraction,
                max_event_exposure_pct=config.settings.max_event_exposure_pct,
                clv_worker=clv_worker,
                dry_run=True,
                now=now,
            )
            print(f"[DRY-RUN SUMMARY] {json.dumps(summary)}")
            return summary
        finally:
            await engine.dispose()


async def run_live(
    app_config: AppConfig | None = None,
    *,
    poll_sleep_seconds: float = 15.0,
    settlement_interval_seconds: float = 1800.0,
    run_once: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    trap_runner: TrapCheckRunner | None = None,
) -> dict[str, int]:
    """Run the production async ingestion, signal, Telegram bot, settlement, and CLV loop."""
    config = app_config or load_app_config()
    if not config.settings.odds_api_key:
        raise ValueError("ODDS_API_KEY must be set when running outside --dry-run mode")

    db_path = Path(config.settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{db_path}")
    session_factory = create_async_session_factory(engine)
    repository = BettingRepository(session_factory)

    latest_quota: dict[str, Any] = {}

    async def _api_status() -> Mapping[str, Any]:
        return dict(latest_quota)

    telegram_bot: TelegramSignalBot | None = None
    ops_alerter: OpsAlerter | None = None
    tg_application: Any = None
    tg_standalone_bot: Bot | None = None

    if config.settings.telegram_bot_token:
        if config.settings.telegram_chat_id:
            if run_once:
                tg_standalone_bot = Bot(token=config.settings.telegram_bot_token)
                await tg_standalone_bot.initialize()
                telegram_bot = TelegramSignalBot(
                    bot=tg_standalone_bot,
                    chat_id=config.settings.telegram_chat_id,
                    repository=repository,
                    api_status_provider=_api_status,
                )
            else:
                temp_bot = TelegramSignalBot(
                    bot=Bot(token=config.settings.telegram_bot_token),
                    chat_id=config.settings.telegram_chat_id,
                    repository=repository,
                    api_status_provider=_api_status,
                )
                tg_application = temp_bot.build_application(config.settings.telegram_bot_token)
                telegram_bot = TelegramSignalBot(
                    bot=tg_application.bot,
                    chat_id=config.settings.telegram_chat_id,
                    repository=repository,
                    api_status_provider=_api_status,
                )
                tg_application.handlers[0].clear()
                telegram_bot.register_handlers(tg_application)
                await telegram_bot.start_polling(tg_application, drop_pending_updates=False)

        if config.settings.telegram_ops_chat_id:
            ops_bot = (
                tg_application.bot
                if tg_application is not None
                else tg_standalone_bot or Bot(token=config.settings.telegram_bot_token)
            )
            if tg_application is None and tg_standalone_bot is None:
                tg_standalone_bot = ops_bot
                await tg_standalone_bot.initialize()
            ops_alerter = OpsAlerter(
                bot=ops_bot,
                ops_chat_id=config.settings.telegram_ops_chat_id,
            )

    clv_worker = ClvWorker(
        repository,
        devig_method=config.strategy.devig_method,
        sharp_books=config.strategy.sharp_books,
    )
    active_trap_runner = trap_runner or TrapCheckRunner(
        cli_command=os.getenv("TRAP_CHECK_CLI"),
    )
    background_tasks: set[asyncio.Task[Any]] = set()
    last_settlement_at: datetime | None = datetime.now(UTC)

    last_summary = {"snapshots": 0, "signals": 0, "clv_updated": 0}
    try:
        await init_db(engine)
        async with (
            OddsApiClient(
                api_key=config.settings.odds_api_key,
                sharp_sources=config.strategy.sharp_books,
                normalizer=EntityNormalizer(),
                transport=transport,
            ) as provider,
            OddsApiScoresClient(
                api_key=config.settings.odds_api_key,
                transport=transport,
            ) as scores_client,
        ):
            settlement_worker = SettlementWorker(repository, scores_client)
            while True:
                cycle_now = datetime.now(UTC)
                last_summary = await run_ingestion_cycle(
                    provider=provider,
                    leagues=config.strategy.allowed_leagues,
                    repository=repository,
                    strategy=config.strategy,
                    bankroll_eur=config.settings.bankroll_eur,
                    kelly_fraction=config.settings.kelly_fraction,
                    max_event_exposure_pct=config.settings.max_event_exposure_pct,
                    clv_worker=clv_worker,
                    telegram_bot=telegram_bot,
                    ops_alerter=ops_alerter,
                    trap_runner=active_trap_runner,
                    background_tasks=background_tasks,
                    dry_run=False,
                    now=cycle_now,
                    quota_state=latest_quota,
                )
                if run_once:
                    if background_tasks:
                        await asyncio.gather(*list(background_tasks), return_exceptions=True)
                    break

                if (
                    last_settlement_at is None
                    or (cycle_now - last_settlement_at).total_seconds()
                    >= settlement_interval_seconds
                ):
                    try:
                        await settlement_worker.run_once(
                            config.strategy.allowed_leagues,
                            now=cycle_now,
                        )
                        last_settlement_at = cycle_now
                    except Exception as exc:
                        logger.exception("Settlement cycle failed: %s", exc)
                        if ops_alerter is not None:
                            await ops_alerter.record_exception(
                                exc,
                                context="settlement",
                                now=cycle_now,
                            )

                await asyncio.sleep(poll_sleep_seconds)
        return last_summary
    finally:
        for task in list(background_tasks):
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if tg_application is not None and telegram_bot is not None:
            await telegram_bot.stop_polling(tg_application)
        elif tg_standalone_bot is not None:
            await tg_standalone_bot.shutdown()
        await engine.dispose()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Puhvet V1 deterministic +EV & CLV runner")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run one deterministic cycle with mocked odds and console signal output.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single polling cycle and exit.",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    """Configure application logging while suppressing secret-bearing HTTP request logs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    configure_logging()
    args = _parse_args(argv)
    if args.dry_run:
        asyncio.run(run_dry_run())
    else:
        asyncio.run(run_live(run_once=args.once))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
