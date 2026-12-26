"""Async unit tests for Telegram signal bot, command handlers, and OpsAlerter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes

from src.bot import (
    BotRepositoryProtocol,
    OpsAlerter,
    TelegramSignalBot,
    build_signal_keyboard,
    format_signal_message,
    parse_callback_data,
)
from src.core.models import (
    BetMode,
    BetRecord,
    BetStatus,
    RulesProfile,
    Signal,
    SignalType,
    TaxRegime,
)
from src.db.schema import SignalRow


def _make_signal(
    *,
    canonical_event_id: str = "epl_arsenal_chelsea_20261227",
    league: str = "soccer_epl",
    market: str = "h2h",
    selection: str = "Arsenal",
    bookmaker: str = "bet365",
    rules_profile: RulesProfile = RulesProfile.SOCCER_90M_3WAY,
    offered_odds: float = 2.15,
    fair_prob: float = 0.505,
    fair_odds: float = 1.98,
    ev_pct: float = 0.08575,
    recommended_stake_eur: float = 25.0,
) -> Signal:
    return Signal(
        dedupe_key=f"{canonical_event_id}:{market}:{selection}:{bookmaker}",
        canonical_event_id=canonical_event_id,
        sport="soccer",
        league=league,
        market=market,
        selection=selection,
        bookmaker=bookmaker,
        signal_type=SignalType.EV,
        rules_profile=rules_profile,
        offered_odds=offered_odds,
        fair_prob=fair_prob,
        fair_odds=fair_odds,
        ev_pct=ev_pct,
        sharp_vig=0.021,
        recommended_stake_eur=recommended_stake_eur,
    )


def _make_repository_mock(signal: Signal | SignalRow | None = None) -> MagicMock:
    repo = MagicMock()
    repo.get_signal = AsyncMock(return_value=signal)
    repo.update_signal_telegram_message_id = AsyncMock(return_value=None)
    repo.save_bet = AsyncMock(return_value=101)
    repo.get_bet_stats = AsyncMock(
        return_value={
            "total_bets": 18,
            "paper_bets": 12,
            "real_bets": 6,
            "avg_clv_pct": 0.0235,
            "paper_roi_pct": 0.048,
            "real_roi_pct": 0.031,
            "top_leagues": [("soccer_epl", 10), ("tennis_atp", 5)],
        }
    )
    repo.get_open_exposures = AsyncMock(
        return_value=[
            {
                "canonical_event_id": "epl_arsenal_chelsea_20261227",
                "bookmaker": "bet365",
                "exposure_eur": 25.0,
                "bet_count": 1,
            },
            {
                "canonical_event_id": "nba_lakers_celtics_20261227",
                "bookmaker": "unibet",
                "exposure_eur": 15.0,
                "bet_count": 1,
            },
        ]
    )
    repo.get_latest_snapshot_time = AsyncMock(return_value=datetime.now(UTC))
    return repo


def _make_callback_update(
    *,
    data: str | None,
    message_id: int = 777,
    chat_id: int = -100123456,
) -> MagicMock:
    query = MagicMock()
    query.data = data
    query.answer = AsyncMock(return_value=True)
    query.edit_message_text = AsyncMock(return_value=MagicMock())
    query.message = SimpleNamespace(message_id=message_id, chat_id=chat_id)

    update = MagicMock(spec=Update)
    update.callback_query = query
    return update


def _make_command_update() -> MagicMock:
    message = MagicMock()
    message.reply_text = AsyncMock(return_value=MagicMock())

    update = MagicMock(spec=Update)
    update.effective_message = message
    update.message = message
    return update


def _make_context() -> MagicMock:
    return MagicMock(spec=ContextTypes.DEFAULT_TYPE)


# ---------------------------------------------------------------------------
# Formatting & inline keyboard tests
# ---------------------------------------------------------------------------


def test_format_signal_message_contains_required_fields() -> None:
    signal = _make_signal()
    text = format_signal_message(
        signal,
        sharp_source="pinnacle",
        also_at=[("bookie1", 3.25, 0.097), ("bookie2", 3.15, 0.064)],
    )

    assert "epl_arsenal_chelsea_20261227" in text
    assert "soccer_epl" in text
    assert "h2h" in text
    assert "Arsenal" in text
    assert "soccer_90m_3way" in text
    assert "bet365 @ 2.15" in text
    assert "Sharp: pinnacle (vig: 2.10%)" in text
    assert "1.98" in text
    assert "+8.57%" in text or "+8.58%" in text
    assert "25.00 EUR" in text
    assert "Also @: bookie1 3.25 (+9.7%), bookie2 3.15 (+6.4%)" in text


def test_format_signal_message_supports_signal_row_and_status_note() -> None:
    row = SignalRow(
        id=9,
        dedupe_key="atp_sinner_alcaraz:h2h:Sinner:coolbet",
        canonical_event_id="atp_sinner_alcaraz",
        sport="tennis",
        league="tennis_atp",
        market="h2h",
        selection="Sinner",
        bookmaker="coolbet",
        signal_type="steam",
        rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID.value,
        offered_odds=2.055,
        fair_prob=0.52,
        fair_odds=1.923,
        ev_pct=0.0686,
        sharp_vig=0.019,
        recommended_stake_eur=20.0,
    )
    text = format_signal_message(row, status_note="Logged PAPER bet")

    assert "[STEAM] Signal" in text
    assert "atp_sinner_alcaraz" in text
    assert "tennis_full_match_void" in text
    assert "coolbet @ 2.055" in text
    assert "1.923" in text
    assert "+6.86%" in text
    assert "20.00 EUR" in text
    assert "Status: Logged PAPER bet" in text


def test_build_signal_keyboard_and_parse_callback_data() -> None:
    markup = build_signal_keyboard(42)
    assert isinstance(markup, InlineKeyboardMarkup)

    buttons = [btn for row in markup.inline_keyboard for btn in row]
    assert [(b.text, b.callback_data) for b in buttons] == [
        ("Log Paper Bet", "p:42"),
        ("Log Real Bet", "r:42"),
        ("Skip", "s:42"),
    ]
    for btn in buttons:
        assert btn.callback_data is not None
        assert len(btn.callback_data.encode("utf-8")) <= 64

    assert parse_callback_data("p:42") == ("p", 42)
    assert parse_callback_data("r:42") == ("r", 42)
    assert parse_callback_data("s:42") == ("s", 42)

    for invalid in ("bad", "x:42", "p:abc", "p:0", "sig:paper:1"):
        with pytest.raises(ValueError):
            parse_callback_data(invalid)


def test_callback_data_always_within_64_bytes() -> None:
    huge_id = 10**18 - 1
    markup = build_signal_keyboard(huge_id)
    buttons = [btn for row in markup.inline_keyboard for btn in row]
    for btn in buttons:
        assert btn.callback_data is not None
        assert len(btn.callback_data.encode("utf-8")) <= 64
        action, parsed_id = parse_callback_data(btn.callback_data)
        assert action in {"p", "r", "s"}
        assert parsed_id == huge_id

    oversized = "p:" + ("9" * 63)
    assert len(oversized.encode("utf-8")) > 64
    with pytest.raises(ValueError, match="64 bytes"):
        parse_callback_data(oversized)

    with pytest.raises(ValueError, match="64-byte"):
        build_signal_keyboard(int("9" * 63))


# ---------------------------------------------------------------------------
# TelegramSignalBot signal delivery & callback tests
# ---------------------------------------------------------------------------


async def test_send_signal_sends_keyboard_and_persists_message_id() -> None:
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=9001))
    repo = _make_repository_mock()
    assert isinstance(repo, BotRepositoryProtocol)

    signal_bot = TelegramSignalBot(bot=bot, chat_id="-100111222", repository=repo)
    signal = _make_signal()

    message_id = await signal_bot.send_signal(
        signal,
        signal_id=17,
        sharp_source="pinnacle",
        also_at=[("coolbet", 2.12, 0.071)],
    )

    assert message_id == 9001
    bot.send_message.assert_awaited_once()
    call_kwargs = bot.send_message.await_args.kwargs
    assert call_kwargs["chat_id"] == "-100111222"
    assert "bet365 @ 2.15" in call_kwargs["text"]
    assert "Sharp: pinnacle (vig: 2.10%)" in call_kwargs["text"]
    assert "Also @: coolbet 2.12 (+7.1%)" in call_kwargs["text"]
    markup = call_kwargs["reply_markup"]
    buttons = [btn for row in markup.inline_keyboard for btn in row]
    assert [b.callback_data for b in buttons] == ["p:17", "r:17", "s:17"]
    repo.update_signal_telegram_message_id.assert_awaited_once_with(17, 9001)


async def test_send_signal_rejects_zero_stake() -> None:
    bot = MagicMock()
    bot.send_message = AsyncMock()
    repo = _make_repository_mock()
    signal_bot = TelegramSignalBot(bot=bot, chat_id="-100111222", repository=repo)
    zero_stake_signal = _make_signal(recommended_stake_eur=0.0)

    with pytest.raises(ValueError, match="non-positive recommended_stake_eur"):
        await signal_bot.send_signal(zero_stake_signal, signal_id=18)

    bot.send_message.assert_not_awaited()
    repo.update_signal_telegram_message_id.assert_not_awaited()


async def test_handle_callback_log_paper_bet() -> None:
    signal = _make_signal()
    repo = _make_repository_mock(signal=signal)
    bot = MagicMock()
    signal_bot = TelegramSignalBot(bot=bot, chat_id="-100111222", repository=repo)

    update = _make_callback_update(data="p:17", message_id=888)
    await signal_bot.handle_callback(update, _make_context())

    update.callback_query.answer.assert_awaited_once()
    repo.get_signal.assert_awaited_once_with(17)
    repo.save_bet.assert_awaited_once()

    saved_bet: BetRecord = repo.save_bet.await_args.args[0]
    assert isinstance(saved_bet, BetRecord)
    assert saved_bet.canonical_event_id == signal.canonical_event_id
    assert saved_bet.bookmaker == "bet365"
    assert saved_bet.signal_odds == 2.15
    assert saved_bet.placed_odds == 2.15
    assert saved_bet.stake_eur == 25.0
    assert saved_bet.mode == BetMode.PAPER
    assert saved_bet.tax_regime == TaxRegime.EMTA_LICENSED
    assert saved_bet.status == BetStatus.PLACED
    assert repo.save_bet.await_args.kwargs["signal_id"] == 17

    repo.update_signal_telegram_message_id.assert_awaited_once_with(17, 888)
    update.callback_query.edit_message_text.assert_awaited_once()
    edit_kwargs = update.callback_query.edit_message_text.await_args.kwargs
    assert "Logged PAPER bet (25.00 EUR @ 2.15)" in edit_kwargs["text"]
    assert edit_kwargs["reply_markup"] is None


async def test_handle_callback_log_real_bet_and_custom_tax_regime() -> None:
    signal = _make_signal(bookmaker="pinnacle_alt", offered_odds=2.3, recommended_stake_eur=40.0)
    repo = _make_repository_mock(signal=signal)
    bot = MagicMock()
    signal_bot = TelegramSignalBot(
        bot=bot,
        chat_id="-100111222",
        repository=repo,
        bookmaker_tax_regimes={"pinnacle_alt": TaxRegime.OFFSHORE},
    )

    update = _make_callback_update(data="r:23", message_id=999)
    await signal_bot.handle_callback(update, _make_context())

    saved_bet: BetRecord = repo.save_bet.await_args.args[0]
    assert saved_bet.mode == BetMode.LIVE
    assert saved_bet.tax_regime == TaxRegime.OFFSHORE
    assert saved_bet.stake_eur == 40.0
    repo.update_signal_telegram_message_id.assert_awaited_once_with(23, 999)
    edit_kwargs = update.callback_query.edit_message_text.await_args.kwargs
    assert "Logged REAL bet (40.00 EUR @ 2.30)" in edit_kwargs["text"]
    assert edit_kwargs["reply_markup"] is None


async def test_handle_callback_save_bet_without_signal_id_kwarg() -> None:
    class SimpleRepo:
        def __init__(self, sig: Signal) -> None:
            self._sig = sig
            self.saved_bets: list[BetRecord] = []
            self.updated_msg_ids: list[tuple[int, int]] = []

        async def get_signal(self, signal_id: int) -> Signal | None:
            return self._sig if signal_id == 5 else None

        async def update_signal_telegram_message_id(self, signal_id: int, message_id: int) -> None:
            self.updated_msg_ids.append((signal_id, message_id))

        async def save_bet(self, bet: BetRecord) -> int:
            self.saved_bets.append(bet)
            return 1

        async def get_bet_stats(self) -> dict[str, object]:
            return {}

        async def get_open_exposures(self) -> list[dict[str, object]]:
            return []

        async def get_latest_snapshot_time(self) -> datetime | None:
            return None

    signal = _make_signal()
    repo = SimpleRepo(signal)
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100", repository=repo)

    update = _make_callback_update(data="p:5", message_id=555)
    await signal_bot.handle_callback(update, _make_context())

    assert len(repo.saved_bets) == 1
    assert repo.saved_bets[0].mode == BetMode.PAPER
    assert repo.updated_msg_ids == [(5, 555)]


async def test_handle_callback_skip_does_not_persist_bet() -> None:
    signal = _make_signal()
    repo = _make_repository_mock(signal=signal)
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100111222", repository=repo)

    update = _make_callback_update(data="s:17", message_id=888)
    await signal_bot.handle_callback(update, _make_context())

    update.callback_query.answer.assert_awaited_once()
    repo.save_bet.assert_not_awaited()
    repo.update_signal_telegram_message_id.assert_not_awaited()
    update.callback_query.edit_message_text.assert_awaited_once()
    edit_kwargs = update.callback_query.edit_message_text.await_args.kwargs
    assert "Status: Skipped" in edit_kwargs["text"]
    assert edit_kwargs["reply_markup"] is None


async def test_handle_callback_missing_signal_and_invalid_payload() -> None:
    repo = _make_repository_mock(signal=None)
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100", repository=repo)

    missing_update = _make_callback_update(data="p:999")
    await signal_bot.handle_callback(missing_update, _make_context())
    missing_update.callback_query.edit_message_text.assert_awaited_once_with(
        "Signal #999 not found."
    )

    bad_update = _make_callback_update(data="bad:payload")
    await signal_bot.handle_callback(bad_update, _make_context())
    bad_update.callback_query.edit_message_text.assert_awaited_once_with("Invalid signal action.")


# ---------------------------------------------------------------------------
# Command handler tests (/stats, /exposure, /health)
# ---------------------------------------------------------------------------


async def test_stats_command_formats_metrics() -> None:
    repo = _make_repository_mock()
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100", repository=repo)
    update = _make_command_update()

    await signal_bot.stats_command(update, _make_context())

    repo.get_bet_stats.assert_awaited_once()
    update.effective_message.reply_text.assert_awaited_once()
    reply = update.effective_message.reply_text.await_args.args[0]
    assert "Total Bets: 18 (Paper: 12 | Real: 6)" in reply
    assert "Average CLV: +2.35%" in reply
    assert "Paper ROI: +4.80%" in reply
    assert "Real ROI: +3.10%" in reply
    assert "soccer_epl (10), tennis_atp (5)" in reply


async def test_exposure_command_formats_open_and_empty_exposures() -> None:
    repo = _make_repository_mock()
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100", repository=repo)

    update = _make_command_update()
    await signal_bot.exposure_command(update, _make_context())
    reply = update.effective_message.reply_text.await_args.args[0]
    assert "Total Open Risk: 40.00 EUR" in reply
    assert "epl_arsenal_chelsea_20261227: 25.00 EUR, bet365, 1 bet(s)" in reply
    assert "nba_lakers_celtics_20261227: 15.00 EUR, unibet, 1 bet(s)" in reply

    repo.get_open_exposures.return_value = []
    empty_update = _make_command_update()
    await signal_bot.exposure_command(empty_update, _make_context())
    empty_reply = empty_update.effective_message.reply_text.await_args.args[0]
    assert "No open bets or active exposure" in empty_reply


async def test_health_command_reports_heartbeat_and_api_quota() -> None:
    now = datetime.now(UTC)
    repo = _make_repository_mock()
    repo.get_latest_snapshot_time.return_value = now - timedelta(seconds=45)

    async def api_status() -> dict[str, int]:
        return {"remaining": 420, "total": 500}

    signal_bot = TelegramSignalBot(
        bot=MagicMock(),
        chat_id="-100",
        repository=repo,
        api_status_provider=api_status,
    )
    update = _make_command_update()
    await signal_bot.health_command(update, _make_context())

    reply = update.effective_message.reply_text.await_args.args[0]
    assert "Feed Status: OK" in reply
    assert "Latest Heartbeat:" in reply
    assert "API Credits: 420/500 (84.0%)" in reply

    repo.get_latest_snapshot_time.return_value = now - timedelta(minutes=8)
    stale_update = _make_command_update()
    await signal_bot.health_command(stale_update, _make_context())
    stale_reply = stale_update.effective_message.reply_text.await_args.args[0]
    assert "Feed Status: STALE" in stale_reply


async def test_update_signal_trap_block_and_audit_command() -> None:
    bot = MagicMock()
    bot.edit_message_text = AsyncMock(return_value=MagicMock())
    repo = _make_repository_mock()

    async def custom_audit() -> str:
        return "Weekly Quant Audit\n7d Bets: 4 | CLV: +2.10%"

    signal_bot = TelegramSignalBot(
        bot=bot,
        chat_id="-100111222",
        repository=repo,
        audit_provider=custom_audit,
    )
    signal = _make_signal()

    await signal_bot.update_signal_trap_block(
        signal,
        signal_id=17,
        message_id=9001,
        trap_block="🟢 Trap check (low): Full squad available",
        sharp_source="pinnacle",
        also_at=[("coolbet", 2.12, 0.071)],
    )
    bot.edit_message_text.assert_awaited_once()
    edit_kwargs = bot.edit_message_text.await_args.kwargs
    assert edit_kwargs["chat_id"] == "-100111222"
    assert edit_kwargs["message_id"] == 9001
    assert "🟢 Trap check (low): Full squad available" in edit_kwargs["text"]
    assert "Sharp: pinnacle (vig: 2.10%)" in edit_kwargs["text"]
    assert "Also @: coolbet 2.12 (+7.1%)" in edit_kwargs["text"]
    assert isinstance(edit_kwargs["reply_markup"], InlineKeyboardMarkup)

    audit_update = _make_command_update()
    await signal_bot.audit_command(audit_update, _make_context())
    audit_update.effective_message.reply_text.assert_awaited_once_with(
        "Weekly Quant Audit\n7d Bets: 4 | CLV: +2.10%"
    )


def test_register_handlers_on_application() -> None:
    repo = _make_repository_mock()
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100", repository=repo)
    app = Application.builder().token("123456:TEST_TOKEN").build()

    signal_bot.register_handlers(app)
    handlers = app.handlers[0]

    command_names = {
        cmd
        for handler in handlers
        if isinstance(handler, CommandHandler)
        for cmd in handler.commands
    }
    assert command_names == {"stats", "exposure", "health", "audit"}
    assert any(isinstance(handler, CallbackQueryHandler) for handler in handlers)


async def test_telegram_async_polling_lifecycle_never_calls_run_polling() -> None:
    repo = _make_repository_mock()
    signal_bot = TelegramSignalBot(bot=MagicMock(), chat_id="-100", repository=repo)

    call_order: list[str] = []
    app = MagicMock()
    app.run_polling = MagicMock(side_effect=AssertionError("run_polling must never be called"))
    app.initialize = AsyncMock(side_effect=lambda: call_order.append("initialize"))
    app.start = AsyncMock(side_effect=lambda: call_order.append("start"))
    app.stop = AsyncMock(side_effect=lambda: call_order.append("stop"))
    app.shutdown = AsyncMock(side_effect=lambda: call_order.append("shutdown"))

    updater = MagicMock()
    updater.running = True
    updater.start_polling = AsyncMock(
        side_effect=lambda **_kw: call_order.append("updater.start_polling")
    )
    updater.stop = AsyncMock(side_effect=lambda: call_order.append("updater.stop"))
    app.updater = updater

    await signal_bot.start_polling(app)
    await signal_bot.stop_polling(app)

    app.run_polling.assert_not_called()
    assert call_order == [
        "initialize",
        "start",
        "updater.start_polling",
        "updater.stop",
        "stop",
        "shutdown",
    ]


# ---------------------------------------------------------------------------
# OpsAlerter tests
# ---------------------------------------------------------------------------


async def test_ops_alerter_feed_down_over_five_minutes() -> None:
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock())
    alerter = OpsAlerter(bot=bot, ops_chat_id="-100999")
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)

    # Exactly 5 minutes (300s) should not alert.
    assert await alerter.check_feed_health(now - timedelta(minutes=5), now=now) is False
    bot.send_message.assert_not_awaited()

    # > 5 minutes (301s) must alert.
    assert await alerter.check_feed_health(now - timedelta(seconds=301), now=now) is True
    bot.send_message.assert_awaited_once()
    kwargs = bot.send_message.await_args.kwargs
    assert kwargs["chat_id"] == "-100999"
    assert "Feed Down" in kwargs["text"]
    assert "301s" in kwargs["text"]

    # Cooldown suppresses duplicate alert immediately after.
    assert (
        await alerter.check_feed_health(
            now - timedelta(seconds=330),
            now=now + timedelta(seconds=30),
        )
        is False
    )
    assert bot.send_message.await_count == 1

    # Recovery clears cooldown so a future outage alerts again.
    recovery_time = now + timedelta(seconds=60)
    assert await alerter.check_feed_health(recovery_time, now=recovery_time) is False
    later_outage = recovery_time + timedelta(minutes=6)
    assert await alerter.check_feed_health(recovery_time, now=later_outage) is True
    assert bot.send_message.await_count == 2


async def test_ops_alerter_api_credits_below_15_percent() -> None:
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock())
    alerter = OpsAlerter(bot=bot, ops_chat_id="-100999")
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)

    # Exactly 15% does not trigger.
    assert await alerter.check_api_credits(150, 1000, now=now) is False
    bot.send_message.assert_not_awaited()

    # Below 15% triggers.
    assert await alerter.check_api_credits(140, 1000, now=now) is True
    bot.send_message.assert_awaited_once()
    kwargs = bot.send_message.await_args.kwargs
    assert kwargs["chat_id"] == "-100999"
    assert "Low API Credits" in kwargs["text"]
    assert "140/1000 (14.0%)" in kwargs["text"]


async def test_ops_alerter_repeated_exceptions_threshold_and_window() -> None:
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock())
    alerter = OpsAlerter(
        bot=bot,
        ops_chat_id="-100999",
        exception_threshold=3,
        exception_window_seconds=120.0,
        alert_cooldown_seconds=0.0,
    )
    t0 = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)

    assert await alerter.record_exception(RuntimeError("boom 1"), context="poller", now=t0) is False
    assert (
        await alerter.record_exception(
            RuntimeError("boom 2"),
            context="poller",
            now=t0 + timedelta(seconds=30),
        )
        is False
    )
    assert alerter.exception_count("poller", now=t0 + timedelta(seconds=30)) == 2
    bot.send_message.assert_not_awaited()

    # Jump past the 120s window: old exceptions prune, so count becomes 1 instead of 3.
    t_later = t0 + timedelta(seconds=200)
    assert (
        await alerter.record_exception(
            ValueError("fresh 1"),
            context="poller",
            now=t_later,
        )
        is False
    )
    assert alerter.exception_count("poller", now=t_later) == 1

    assert (
        await alerter.record_exception(
            ValueError("fresh 2"),
            context="poller",
            now=t_later + timedelta(seconds=10),
        )
        is False
    )
    assert (
        await alerter.record_exception(
            ValueError("fresh 3"),
            context="poller",
            now=t_later + timedelta(seconds=20),
        )
        is True
    )

    bot.send_message.assert_awaited_once()
    kwargs = bot.send_message.await_args.kwargs
    assert kwargs["chat_id"] == "-100999"
    assert "Repeated Exceptions" in kwargs["text"]
    assert "Context: poller" in kwargs["text"]
    assert "Count: 3" in kwargs["text"]
    assert "ValueError: fresh 3" in kwargs["text"]
    assert alerter.exception_count("poller", now=t_later + timedelta(seconds=20)) == 0


async def test_ops_alerter_unconfigured_chat_id_noop() -> None:
    bot = MagicMock()
    bot.send_message = AsyncMock()
    alerter = OpsAlerter(bot=bot, ops_chat_id="")

    assert await alerter.check_feed_health(None) is False
    assert await alerter.check_api_credits(0.05) is False
    bot.send_message.assert_not_awaited()
