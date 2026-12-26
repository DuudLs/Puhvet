"""Operational alerting for feed downtime, API credits, and repeated exceptions."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import UTC, datetime
from typing import Any, Protocol


class TelegramSenderProtocol(Protocol):
    """Minimal async interface compatible with ``telegram.Bot``."""

    async def send_message(self, chat_id: int | str, text: str, **kwargs: Any) -> Any: ...


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class OpsAlerter:
    """Sends operational health alerts to ``TELEGRAM_OPS_CHAT_ID``."""

    def __init__(
        self,
        bot: TelegramSenderProtocol,
        ops_chat_id: str | int,
        *,
        feed_down_threshold_seconds: float = 300.0,
        min_credit_ratio: float = 0.15,
        exception_threshold: int = 3,
        exception_window_seconds: float = 300.0,
        alert_cooldown_seconds: float = 300.0,
    ) -> None:
        if feed_down_threshold_seconds < 0:
            raise ValueError("feed_down_threshold_seconds must be non-negative")
        if not 0.0 < min_credit_ratio <= 1.0:
            raise ValueError("min_credit_ratio must be in (0.0, 1.0]")
        if exception_threshold < 1:
            raise ValueError("exception_threshold must be >= 1")
        if exception_window_seconds <= 0:
            raise ValueError("exception_window_seconds must be > 0")
        if alert_cooldown_seconds < 0:
            raise ValueError("alert_cooldown_seconds must be non-negative")

        self._bot = bot
        self._ops_chat_id = str(ops_chat_id).strip()
        self.feed_down_threshold_seconds = feed_down_threshold_seconds
        self.min_credit_ratio = min_credit_ratio
        self.exception_threshold = exception_threshold
        self.exception_window_seconds = exception_window_seconds
        self.alert_cooldown_seconds = alert_cooldown_seconds

        self._last_alert_at: dict[str, datetime] = {}
        self._exception_timestamps: dict[str, deque[datetime]] = defaultdict(deque)

    async def send_alert(
        self,
        title: str,
        body: str,
        *,
        severity: str = "ALERT",
        alert_key: str | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Send an ops alert message unless unconfigured or suppressed by cooldown."""
        if not self._ops_chat_id:
            return False

        current_time = _ensure_utc(now or datetime.now(UTC))
        if alert_key is not None and self.alert_cooldown_seconds > 0:
            last_sent = self._last_alert_at.get(alert_key)
            if last_sent is not None:
                elapsed = (current_time - last_sent).total_seconds()
                if elapsed < self.alert_cooldown_seconds:
                    return False

        text = f"[{severity}] {title}\n{body}"
        await self._bot.send_message(chat_id=self._ops_chat_id, text=text)
        if alert_key is not None:
            self._last_alert_at[alert_key] = current_time
        return True

    async def check_feed_health(
        self,
        last_heartbeat: datetime | None,
        *,
        now: datetime | None = None,
        source: str = "odds_feed",
    ) -> bool:
        """Alert if the latest feed heartbeat is older than ``feed_down_threshold_seconds``."""
        current_time = _ensure_utc(now or datetime.now(UTC))
        alert_key = f"feed_down:{source}"

        if last_heartbeat is None:
            return await self.send_alert(
                "Feed Heartbeat Missing",
                f"Source: {source}\nNo feed heartbeat recorded yet.",
                severity="CRITICAL",
                alert_key=alert_key,
                now=current_time,
            )

        heartbeat_utc = _ensure_utc(last_heartbeat)
        downtime_seconds = (current_time - heartbeat_utc).total_seconds()
        if downtime_seconds > self.feed_down_threshold_seconds:
            downtime_minutes = downtime_seconds / 60.0
            return await self.send_alert(
                "Feed Down",
                (
                    f"Source: {source}\n"
                    f"Downtime: {downtime_minutes:.1f} min ({downtime_seconds:.0f}s)\n"
                    f"Last heartbeat: {heartbeat_utc.isoformat()}"
                ),
                severity="CRITICAL",
                alert_key=alert_key,
                now=current_time,
            )

        self._last_alert_at.pop(alert_key, None)
        return False

    async def check_api_credits(
        self,
        remaining: float,
        total: float | None = None,
        *,
        now: datetime | None = None,
        provider: str = "odds_api",
    ) -> bool:
        """Alert if remaining API credits drop below ``min_credit_ratio`` (default 15%)."""
        current_time = _ensure_utc(now or datetime.now(UTC))
        alert_key = f"api_credits:{provider}"

        if total is not None:
            if total <= 0:
                raise ValueError("total API credits must be > 0")
            ratio = remaining / total
            detail = f"Remaining: {remaining:.0f}/{total:.0f} ({ratio * 100:.1f}%)"
        else:
            ratio = remaining / 100.0 if remaining > 1.0 else remaining
            detail = f"Remaining: {ratio * 100:.1f}%"

        if ratio < self.min_credit_ratio:
            return await self.send_alert(
                "Low API Credits",
                (
                    f"Provider: {provider}\n"
                    f"{detail}\n"
                    f"Threshold: < {self.min_credit_ratio * 100:.0f}%"
                ),
                severity="WARNING",
                alert_key=alert_key,
                now=current_time,
            )

        self._last_alert_at.pop(alert_key, None)
        return False

    async def record_exception(
        self,
        exc: BaseException | str,
        *,
        context: str = "worker",
        now: datetime | None = None,
    ) -> bool:
        """Track exceptions in a sliding window and alert once ``exception_threshold`` is met."""
        current_time = _ensure_utc(now or datetime.now(UTC))
        timestamps = self._exception_timestamps[context]
        timestamps.append(current_time)
        self._prune_window(timestamps, current_time)

        if len(timestamps) < self.exception_threshold:
            return False

        count = len(timestamps)
        exc_label = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
        sent = await self.send_alert(
            "Repeated Exceptions",
            (
                f"Context: {context}\n"
                f"Count: {count} within {self.exception_window_seconds:.0f}s\n"
                f"Latest error: {exc_label}"
            ),
            severity="CRITICAL",
            alert_key=f"exceptions:{context}",
            now=current_time,
        )
        if sent:
            timestamps.clear()
        return sent

    def exception_count(self, context: str = "worker", *, now: datetime | None = None) -> int:
        """Return the number of tracked exceptions in the active window for ``context``."""
        current_time = _ensure_utc(now or datetime.now(UTC))
        timestamps = self._exception_timestamps.get(context)
        if not timestamps:
            return 0
        self._prune_window(timestamps, current_time)
        return len(timestamps)

    def reset_exceptions(self, context: str | None = None) -> None:
        """Clear tracked exception timestamps for one context or all contexts."""
        if context is None:
            self._exception_timestamps.clear()
        else:
            self._exception_timestamps.pop(context, None)

    def _prune_window(self, timestamps: deque[datetime], current_time: datetime) -> None:
        while (
            timestamps
            and (current_time - timestamps[0]).total_seconds() > self.exception_window_seconds
        ):
            timestamps.popleft()
