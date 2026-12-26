"""Async Telegram signal delivery, bet logging callbacks, and operational commands."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes

from src.core.models import BetMode, BetRecord, BetStatus, RulesProfile, Signal, TaxRegime
from src.workers.quant_audit import (
    WeeklyAuditReport,
    format_weekly_audit_report,
    generate_weekly_audit,
)

ACTION_PAPER = "p"
ACTION_REAL = "r"
ACTION_SKIP = "s"
MAX_CALLBACK_DATA_BYTES = 64
_VALID_ACTIONS = frozenset({ACTION_PAPER, ACTION_REAL, ACTION_SKIP})


@runtime_checkable
class BotRepositoryProtocol(Protocol):
    """Persistence contract decoupled from concrete SQLAlchemy repository implementations."""

    async def get_signal(self, signal_id: int) -> Any | None: ...

    async def update_signal_telegram_message_id(self, signal_id: int, message_id: int) -> None: ...

    async def save_bet(self, bet: BetRecord, *, signal_id: int | None = None) -> Any: ...

    async def get_bet_stats(self) -> Any: ...

    async def get_open_exposures(self) -> Any: ...

    async def get_latest_snapshot_time(self) -> datetime | None: ...


ApiStatusProvider = Callable[[], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]
AuditProvider = Callable[
    [],
    WeeklyAuditReport | str | Awaitable[WeeklyAuditReport | str],
]


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _format_odds(odds: float) -> str:
    """Format decimal odds cleanly with 2 or 3 decimal places."""
    if round(odds, 2) != round(odds, 3):
        return f"{odds:.3f}"
    return f"{odds:.2f}"


def _format_pct(ratio: float | None, *, signed: bool = True) -> str:
    """Format a decimal ratio (e.g. 0.025) as a percentage string."""
    if ratio is None:
        return "N/A"
    pct = ratio * 100.0
    return f"{pct:+.2f}%" if signed else f"{pct:.2f}%"


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first available key or attribute from a mapping or object."""
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        elif hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _format_also_at_line(
    also_at: Sequence[Signal | tuple[str, float, float]] | None,
) -> str | None:
    """Format compact secondary-bookmaker line for grouped `(event, market, selection)` alerts."""
    if not also_at:
        return None
    parts: list[str] = []
    for item in also_at:
        if isinstance(item, tuple):
            bookie, odds, ev_pct = item
        else:
            bookie = str(_get_field(item, "bookmaker"))
            odds = float(_get_field(item, "offered_odds"))
            ev_pct = float(_get_field(item, "ev_pct"))
        parts.append(f"{bookie} {_format_odds(odds)} ({ev_pct * 100:+.1f}%)")
    return f"Also @: {', '.join(parts)}"


def format_signal_message(
    signal: Signal | Any,
    *,
    status_note: str | None = None,
    sharp_source: str | None = None,
    also_at: Sequence[Signal | tuple[str, float, float]] | None = None,
    trap_block: str | None = None,
) -> str:
    """Format an actionable betting signal for fast Telegram reading."""
    signal_type = _get_field(signal, "signal_type", default="ev")
    signal_type_str = str(getattr(signal_type, "value", signal_type)).upper()
    rules_profile = _get_field(signal, "rules_profile")
    rules_str = str(getattr(rules_profile, "value", rules_profile))

    offered_odds = float(_get_field(signal, "offered_odds"))
    fair_odds = float(_get_field(signal, "fair_odds"))
    fair_prob = float(_get_field(signal, "fair_prob"))
    ev_pct = float(_get_field(signal, "ev_pct"))
    sharp_vig = float(_get_field(signal, "sharp_vig", default=0.0))
    stake_eur = float(_get_field(signal, "recommended_stake_eur"))
    resolved_sharp = sharp_source or _get_field(signal, "sharp_source", "sharp_book")
    sharp_label = str(resolved_sharp) if resolved_sharp else "sharp"

    lines = [
        f"[{signal_type_str}] Signal",
        f"Event: {_get_field(signal, 'canonical_event_id')}",
        f"League: {_get_field(signal, 'league')}",
        f"Market: {_get_field(signal, 'market')}",
        f"Selection: {_get_field(signal, 'selection')}",
        f"Rules: {rules_str}",
        f"Bookmaker: {_get_field(signal, 'bookmaker')} @ {_format_odds(offered_odds)}",
        f"Sharp: {sharp_label} (vig: {sharp_vig * 100:.2f}%)",
        f"Fair Odds: {_format_odds(fair_odds)} ({fair_prob * 100:.1f}%)",
        f"EV: {_format_pct(ev_pct)}",
        f"Recommended Stake: {stake_eur:.2f} EUR",
    ]
    also_line = _format_also_at_line(also_at)
    if also_line:
        lines.append(also_line)
    if trap_block:
        lines.extend(["", trap_block.strip()])
    if status_note:
        lines.extend(["", f"Status: {status_note}"])
    return "\n".join(lines)


def _encode_callback_data(action: str, signal_id: int) -> str:
    """Build and validate compact Telegram callback_data within the 64-byte limit."""
    if action not in _VALID_ACTIONS:
        raise ValueError(f"Unsupported callback action: {action!r}")
    if signal_id <= 0:
        raise ValueError(f"signal_id must be positive, got {signal_id}")
    data = f"{action}:{signal_id}"
    if len(data.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES:
        raise ValueError(
            f"callback_data exceeds Telegram's {MAX_CALLBACK_DATA_BYTES}-byte limit: {data!r}"
        )
    return data


def build_signal_keyboard(signal_id: int) -> InlineKeyboardMarkup:
    """Build inline action buttons for a signal message."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Log Paper Bet",
                    callback_data=_encode_callback_data(ACTION_PAPER, signal_id),
                ),
                InlineKeyboardButton(
                    "Log Real Bet",
                    callback_data=_encode_callback_data(ACTION_REAL, signal_id),
                ),
            ],
            [
                InlineKeyboardButton(
                    "Skip",
                    callback_data=_encode_callback_data(ACTION_SKIP, signal_id),
                ),
            ],
        ]
    )


def parse_callback_data(data: str) -> tuple[str, int]:
    """Parse ``<p|r|s>:<signal_id>`` callback data into ``(action, signal_id)``."""
    if len(data.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES:
        raise ValueError(f"callback_data exceeds {MAX_CALLBACK_DATA_BYTES} bytes")

    parts = data.split(":")
    if len(parts) != 2:
        raise ValueError(f"Unsupported callback_data format: {data!r}")

    action, raw_id = parts[0], parts[1]
    if action not in _VALID_ACTIONS:
        raise ValueError(f"Unsupported callback action: {action!r}")

    try:
        signal_id = int(raw_id)
    except ValueError as exc:
        raise ValueError(f"Invalid signal_id in callback_data: {data!r}") from exc

    if signal_id <= 0:
        raise ValueError(f"signal_id must be positive, got {signal_id}")

    return action, signal_id


def _format_stats_message(stats: Any) -> str:
    """Render `/stats` summary text from repository stats output."""
    total_bets = int(_get_field(stats, "total_bets", "bet_count", "count", default=0))
    paper_bets = _get_field(stats, "paper_bets", "paper_count")
    real_bets = _get_field(stats, "real_bets", "live_bets", "real_count", "live_count")
    avg_clv = _get_field(stats, "avg_clv_pct", "average_clv_pct", "avg_clv")
    paper_roi = _get_field(stats, "paper_roi_pct", "paper_roi")
    real_roi = _get_field(stats, "real_roi_pct", "real_roi", "live_roi_pct", "live_roi")
    raw_leagues = _get_field(stats, "top_leagues", default=())

    league_parts: list[str] = []
    if isinstance(raw_leagues, Mapping):
        for league, count in raw_leagues.items():
            league_parts.append(f"{league} ({count})")
    elif isinstance(raw_leagues, Sequence) and not isinstance(raw_leagues, (str, bytes)):
        for item in raw_leagues:
            if isinstance(item, tuple) and len(item) >= 2:
                league_parts.append(f"{item[0]} ({item[1]})")
            else:
                league = _get_field(item, "league", "name")
                count = _get_field(item, "count", "bets", default=0)
                if league is not None:
                    league_parts.append(f"{league} ({count})")

    count_line = f"Total Bets: {total_bets}"
    if paper_bets is not None or real_bets is not None:
        count_line += f" (Paper: {paper_bets or 0} | Real: {real_bets or 0})"

    leagues_line = ", ".join(league_parts) if league_parts else "None"
    return "\n".join(
        [
            "Betting Stats",
            count_line,
            f"Average CLV: {_format_pct(float(avg_clv) if avg_clv is not None else None)}",
            (
                f"Paper ROI: {_format_pct(float(paper_roi) if paper_roi is not None else None)} | "
                f"Real ROI: {_format_pct(float(real_roi) if real_roi is not None else None)}"
            ),
            f"Top Leagues: {leagues_line}",
        ]
    )


def _format_exposure_message(exposures: Any) -> str:
    """Render `/exposure` summary text from open exposure entries."""
    entries: list[tuple[str, str | None, float, int | None]] = []

    if isinstance(exposures, Mapping):
        for event_id, amount in exposures.items():
            entries.append((str(event_id), None, float(amount), None))
    elif isinstance(exposures, Sequence) and not isinstance(exposures, (str, bytes)):
        for item in exposures:
            if isinstance(item, tuple) and len(item) >= 2:
                entries.append((str(item[0]), None, float(item[1]), None))
            else:
                event_id = str(
                    _get_field(item, "canonical_event_id", "event_id", default="unknown")
                )
                bookmaker = _get_field(item, "bookmaker")
                amount = float(
                    _get_field(
                        item,
                        "exposure_eur",
                        "total_stake_eur",
                        "stake_eur",
                        "exposure",
                        default=0.0,
                    )
                )
                count = _get_field(item, "bet_count", "count")
                entries.append(
                    (
                        event_id,
                        str(bookmaker) if bookmaker is not None else None,
                        amount,
                        int(count) if count is not None else None,
                    )
                )

    if not entries:
        return "Active Exposure\nNo open bets or active exposure."

    total_eur = sum(amount for _, _, amount, _ in entries)
    lines = ["Active Exposure", f"Total Open Risk: {total_eur:.2f} EUR"]
    for event_id, bookmaker, amount, count in entries:
        details = [f"{amount:.2f} EUR"]
        if bookmaker:
            details.append(bookmaker)
        if count is not None:
            details.append(f"{count} bet(s)")
        lines.append(f"- {event_id}: {', '.join(details)}")
    return "\n".join(lines)


def _format_health_message(
    latest_heartbeat: datetime | None,
    api_status: Mapping[str, Any] | None,
    *,
    now: datetime | None = None,
    feed_down_threshold_seconds: float = 300.0,
) -> str:
    """Render `/health` summary text for feed heartbeat and API credit quota."""
    current_time = _ensure_utc(now or datetime.now(UTC))

    if latest_heartbeat is None:
        feed_line = "Feed Status: UNKNOWN (no heartbeat recorded)"
        heartbeat_line = "Latest Heartbeat: None"
    else:
        hb_utc = _ensure_utc(latest_heartbeat)
        age_seconds = max(0.0, (current_time - hb_utc).total_seconds())
        status = "STALE" if age_seconds > feed_down_threshold_seconds else "OK"
        feed_line = f"Feed Status: {status} (age {age_seconds:.0f}s)"
        heartbeat_line = f"Latest Heartbeat: {hb_utc.isoformat()}"

    if not api_status:
        credits_line = "API Credits: Unknown"
    else:
        remaining = _get_field(api_status, "remaining", "credits_remaining", "requests_remaining")
        total = _get_field(api_status, "total", "credits_total", "requests_limit", "limit")
        used = _get_field(api_status, "used", "credits_used", "requests_used")
        if remaining is not None and total is not None and float(total) > 0:
            pct = (float(remaining) / float(total)) * 100.0
            credits_line = f"API Credits: {float(remaining):.0f}/{float(total):.0f} ({pct:.1f}%)"
        elif remaining is not None:
            credits_line = f"API Credits Remaining: {remaining}"
        elif used is not None:
            credits_line = f"API Credits Used: {used}"
        else:
            credits_line = "API Credits: Unknown"

    return "\n".join(["System Health", feed_line, heartbeat_line, credits_line])


class TelegramSignalBot:
    """Async Telegram bot for signal alerts, inline bet logging, and status commands."""

    def __init__(
        self,
        bot: Bot | Any,
        chat_id: str | int,
        repository: BotRepositoryProtocol,
        *,
        bookmaker_tax_regimes: Mapping[str, TaxRegime] | None = None,
        default_tax_regime: TaxRegime = TaxRegime.EMTA_LICENSED,
        api_status_provider: ApiStatusProvider | None = None,
        audit_provider: AuditProvider | None = None,
        feed_down_threshold_seconds: float = 300.0,
    ) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._repository = repository
        self._bookmaker_tax_regimes = {
            k.lower(): v for k, v in (bookmaker_tax_regimes or {}).items()
        }
        self._default_tax_regime = default_tax_regime
        self._api_status_provider = api_status_provider
        self._audit_provider = audit_provider
        self._feed_down_threshold_seconds = feed_down_threshold_seconds

    async def send_signal(
        self,
        signal: Signal,
        signal_id: int,
        *,
        sharp_source: str | None = None,
        also_at: Sequence[Signal | tuple[str, float, float]] | None = None,
    ) -> int:
        """Send a signal alert with inline buttons and persist ``telegram_message_id``."""
        if signal.recommended_stake_eur <= 0.0:
            raise ValueError(
                "Refusing to send Telegram signal with non-positive recommended_stake_eur"
            )
        text = format_signal_message(signal, sharp_source=sharp_source, also_at=also_at)
        keyboard = build_signal_keyboard(signal_id)
        message = await self._bot.send_message(
            chat_id=self._chat_id,
            text=text,
            reply_markup=keyboard,
        )
        message_id = int(message.message_id)
        await self._repository.update_signal_telegram_message_id(signal_id, message_id)
        return message_id

    async def update_signal_trap_block(
        self,
        signal: Signal,
        signal_id: int,
        message_id: int,
        trap_block: str,
        *,
        sharp_source: str | None = None,
        also_at: Sequence[Signal | tuple[str, float, float]] | None = None,
    ) -> None:
        """Edit an existing signal message to append the async trap-check risk block."""
        updated_text = format_signal_message(
            signal,
            sharp_source=sharp_source,
            also_at=also_at,
            trap_block=trap_block,
        )
        await self._bot.edit_message_text(
            chat_id=self._chat_id,
            message_id=message_id,
            text=updated_text,
            reply_markup=build_signal_keyboard(signal_id),
        )

    async def handle_callback(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle `[Log Paper Bet]`, `[Log Real Bet]`, and `[Skip]` inline button clicks."""
        del context
        query = update.callback_query
        if query is None:
            return

        await query.answer()

        if not query.data:
            await query.edit_message_text("Invalid callback payload.")
            return

        try:
            action, signal_id = parse_callback_data(query.data)
        except ValueError:
            await query.edit_message_text("Invalid signal action.")
            return

        raw_signal = await self._repository.get_signal(signal_id)
        if raw_signal is None:
            await query.edit_message_text(f"Signal #{signal_id} not found.")
            return

        if action == ACTION_SKIP:
            updated_text = format_signal_message(raw_signal, status_note="Skipped")
            await query.edit_message_text(text=updated_text, reply_markup=None)
            return

        mode = BetMode.PAPER if action == ACTION_PAPER else BetMode.LIVE
        stake_eur = float(_get_field(raw_signal, "recommended_stake_eur"))
        if stake_eur <= 0.0:
            await query.edit_message_text(
                text=format_signal_message(
                    raw_signal,
                    status_note="Cannot log bet: recommended stake must be > 0 EUR",
                ),
                reply_markup=None,
            )
            return

        bookmaker = str(_get_field(raw_signal, "bookmaker"))
        rules_raw = _get_field(raw_signal, "rules_profile")
        rules_profile = (
            rules_raw if isinstance(rules_raw, RulesProfile) else RulesProfile(str(rules_raw))
        )
        offered_odds = float(_get_field(raw_signal, "offered_odds"))

        bet = BetRecord(
            canonical_event_id=str(_get_field(raw_signal, "canonical_event_id")),
            dedupe_key=_get_field(raw_signal, "dedupe_key"),
            bookmaker=bookmaker,
            market=str(_get_field(raw_signal, "market")),
            selection=str(_get_field(raw_signal, "selection")),
            rules_profile=rules_profile,
            signal_odds=offered_odds,
            placed_odds=offered_odds,
            stake_eur=stake_eur,
            mode=mode,
            tax_regime=self._resolve_tax_regime(bookmaker),
            status=BetStatus.PLACED,
        )
        await self._persist_bet(bet, signal_id=signal_id)

        message_id = getattr(query.message, "message_id", None)
        if isinstance(message_id, int):
            await self._repository.update_signal_telegram_message_id(signal_id, message_id)

        mode_label = "PAPER" if mode == BetMode.PAPER else "REAL"
        status_note = (
            f"Logged {mode_label} bet ({stake_eur:.2f} EUR @ {_format_odds(offered_odds)})"
        )
        updated_text = format_signal_message(raw_signal, status_note=status_note)
        await query.edit_message_text(text=updated_text, reply_markup=None)

    async def stats_command(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle `/stats` by replying with bet count, CLV%, paper vs real ROI, and leagues."""
        del context
        stats = await self._repository.get_bet_stats()
        await self._reply(update, _format_stats_message(stats))

    async def exposure_command(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle `/exposure` by replying with active open bet exposures."""
        del context
        exposures = await self._repository.get_open_exposures()
        await self._reply(update, _format_exposure_message(exposures))

    async def health_command(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle `/health` by replying with feed heartbeat timestamp and API quota status."""
        del context
        latest_heartbeat = await self._repository.get_latest_snapshot_time()
        api_status = await self._get_api_status()
        text = _format_health_message(
            latest_heartbeat,
            api_status,
            feed_down_threshold_seconds=self._feed_down_threshold_seconds,
        )
        await self._reply(update, text)

    async def audit_command(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle `/audit` by running the weekly quant audit and replying with the report."""
        del context
        report_text = await self._get_audit_report_text()
        await self._reply(update, report_text)

    def register_handlers(self, application: Application[Any, Any, Any, Any, Any, Any]) -> None:
        """Register command and inline callback handlers on a PTB ``Application``."""
        application.add_handler(CommandHandler("stats", self.stats_command))
        application.add_handler(CommandHandler("exposure", self.exposure_command))
        application.add_handler(CommandHandler("health", self.health_command))
        application.add_handler(CommandHandler("audit", self.audit_command))
        application.add_handler(CallbackQueryHandler(self.handle_callback, pattern=r"^[prs]:\d+$"))

    def build_application(self, token: str) -> Application[Any, Any, Any, Any, Any, Any]:
        """Create a configured ``telegram.ext.Application`` with all handlers registered."""
        application = Application.builder().token(token).build()
        self.register_handlers(application)
        return application

    async def start_polling(
        self,
        application: Application[Any, Any, Any, Any, Any, Any],
        *,
        drop_pending_updates: bool = False,
    ) -> None:
        """Start PTB ``Application`` safely inside an already-running asyncio event loop."""
        await application.initialize()
        await application.start()
        if application.updater is not None:
            await application.updater.start_polling(drop_pending_updates=drop_pending_updates)

    async def stop_polling(
        self,
        application: Application[Any, Any, Any, Any, Any, Any],
    ) -> None:
        """Gracefully stop polling and shut down a running PTB ``Application``."""
        if application.updater is not None and application.updater.running:
            await application.updater.stop()
        await application.stop()
        await application.shutdown()

    def _resolve_tax_regime(self, bookmaker: str) -> TaxRegime:
        return self._bookmaker_tax_regimes.get(bookmaker.lower(), self._default_tax_regime)

    async def _persist_bet(self, bet: BetRecord, *, signal_id: int) -> Any:
        sig = inspect.signature(self._repository.save_bet)
        params = sig.parameters
        accepts_signal_id = "signal_id" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if accepts_signal_id:
            return await self._repository.save_bet(bet, signal_id=signal_id)
        return await self._repository.save_bet(bet)

    async def _get_api_status(self) -> Mapping[str, Any] | None:
        if self._api_status_provider is None:
            return None
        result = self._api_status_provider()
        if inspect.isawaitable(result):
            return await result
        return result

    async def _get_audit_report_text(self) -> str:
        if self._audit_provider is not None:
            result = self._audit_provider()
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, str):
                return result
            return format_weekly_audit_report(result)

        session_factory = getattr(self._repository, "session_factory", None)
        if session_factory is None:
            return "Weekly quant audit unavailable: repository does not expose session_factory."

        report = await generate_weekly_audit(session_factory)
        return format_weekly_audit_report(report)

    async def _reply(self, update: Update, text: str) -> None:
        message = update.effective_message or update.message
        if message is not None:
            await message.reply_text(text)
