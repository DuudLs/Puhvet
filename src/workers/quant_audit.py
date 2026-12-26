"""Deterministic weekly and all-time quantitative betting audit analytics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import BetStatus
from src.db.repository import BettingRepository
from src.db.schema import BetRow, CanonicalEventRow, SignalRow

SETTLED_STATUSES: frozenset[str] = frozenset(
    {
        BetStatus.WON.value,
        BetStatus.LOST.value,
        BetStatus.PUSHED.value,
        BetStatus.VOID.value,
    }
)

EV_BUCKET_LOW = "<2.5%"
EV_BUCKET_2_5_TO_5 = "2.5-5%"
EV_BUCKET_5_TO_10 = "5-10%"
EV_BUCKET_10_PLUS = "10%+"
EV_BUCKET_UNKNOWN = "unknown"
EV_BUCKET_ORDER: tuple[str, ...] = (
    EV_BUCKET_LOW,
    EV_BUCKET_2_5_TO_5,
    EV_BUCKET_5_TO_10,
    EV_BUCKET_10_PLUS,
    EV_BUCKET_UNKNOWN,
)

_FLOAT_EPSILON = 1e-9
_STRONG_CLV_THRESHOLD = 0.02


class _AuditBase(BaseModel):
    """Shared strict Pydantic v2 base configuration for audit report contracts."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
        allow_inf_nan=False,
    )


class AuditMetrics(_AuditBase):
    """Aggregated deterministic betting performance and CLV metrics."""

    total_bets: int
    settled_bets: int
    won_bets: int
    lost_bets: int
    pushed_bets: int
    void_bets: int = 0
    avg_clv_pct: float | None = None
    realized_roi_pct: float | None = None
    win_rate: float | None = None
    total_staked_eur: float
    total_pnl_eur: float


class SegmentBreakdown(_AuditBase):
    """Segmented audit metrics across sport, league, bookmaker, and EV bucket."""

    by_sport: dict[str, AuditMetrics] = Field(default_factory=dict)
    by_league: dict[str, AuditMetrics] = Field(default_factory=dict)
    by_soft_source: dict[str, AuditMetrics] = Field(default_factory=dict)
    by_ev_bucket: dict[str, AuditMetrics] = Field(default_factory=dict)


class WeeklyAuditReport(_AuditBase):
    """Complete weekly vs all-time quantitative audit report."""

    generated_at: datetime
    window_days: int
    window_start: datetime
    last_7_days: AuditMetrics
    all_time: AuditMetrics
    breakdowns: SegmentBreakdown
    window_breakdowns: SegmentBreakdown
    recommendations: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _EnrichedBet:
    """Internal normalized projection of a bet joined with event and signal context."""

    stake_eur: float
    status: str
    pnl_eur: float | None
    clv_pct: float | None
    placed_at: datetime
    sport: str
    league: str
    bookmaker: str
    ev_bucket: str


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, assuming naive values are UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _classify_ev_bucket(ev_pct: float | None) -> str:
    """Map decimal `ev_pct` (e.g. 0.05 for 5%) into its reporting EV bucket."""
    if ev_pct is None:
        return EV_BUCKET_UNKNOWN
    if ev_pct < 0.025 - _FLOAT_EPSILON:
        return EV_BUCKET_LOW
    if ev_pct < 0.05 - _FLOAT_EPSILON:
        return EV_BUCKET_2_5_TO_5
    if ev_pct < 0.10 - _FLOAT_EPSILON:
        return EV_BUCKET_5_TO_10
    return EV_BUCKET_10_PLUS


def _signal_timestamp(signal: SignalRow) -> datetime:
    """Return effective signal timestamp (`sent_at` falling back to `created_at`) in UTC."""
    return _ensure_utc(signal.sent_at or signal.created_at)


def _resolve_fallback_signal(
    bet: BetRow,
    candidates: Sequence[SignalRow],
) -> SignalRow | None:
    """Find the closest matching signal for an unlinked bet (`bet.signal_id is None`)."""
    if not candidates:
        return None
    placed_at = _ensure_utc(bet.placed_at)
    prior = [sig for sig in candidates if _signal_timestamp(sig) <= placed_at]
    pool = prior if prior else list(candidates)
    return max(pool, key=lambda sig: (_signal_timestamp(sig), sig.id))


def _compute_metrics(rows: Sequence[_EnrichedBet]) -> AuditMetrics:
    """Compute exact `AuditMetrics` for a sequence of enriched bets."""
    total_bets = len(rows)
    won_bets = sum(1 for row in rows if row.status == BetStatus.WON.value)
    lost_bets = sum(1 for row in rows if row.status == BetStatus.LOST.value)
    pushed_bets = sum(1 for row in rows if row.status == BetStatus.PUSHED.value)
    void_bets = sum(1 for row in rows if row.status == BetStatus.VOID.value)
    settled_bets = won_bets + lost_bets + pushed_bets + void_bets

    total_staked_eur = float(sum(row.stake_eur for row in rows))
    settled_rows = [row for row in rows if row.status in SETTLED_STATUSES]
    settled_stake_eur = float(sum(row.stake_eur for row in settled_rows))
    settled_pnl_eur = float(sum(row.pnl_eur for row in settled_rows if row.pnl_eur is not None))
    total_pnl_eur = float(sum(row.pnl_eur for row in rows if row.pnl_eur is not None))

    realized_roi_pct = settled_pnl_eur / settled_stake_eur if settled_stake_eur > 0.0 else None
    decided_bets = won_bets + lost_bets
    win_rate = won_bets / decided_bets if decided_bets > 0 else None

    clv_values = [row.clv_pct for row in rows if row.clv_pct is not None]
    avg_clv_pct = float(sum(clv_values) / len(clv_values)) if clv_values else None

    return AuditMetrics(
        total_bets=total_bets,
        settled_bets=settled_bets,
        won_bets=won_bets,
        lost_bets=lost_bets,
        pushed_bets=pushed_bets,
        void_bets=void_bets,
        avg_clv_pct=avg_clv_pct,
        realized_roi_pct=realized_roi_pct,
        win_rate=win_rate,
        total_staked_eur=total_staked_eur,
        total_pnl_eur=total_pnl_eur,
    )


def _group_metrics(
    rows: Sequence[_EnrichedBet],
    key_fn: Callable[[_EnrichedBet], str],
    *,
    ordered_keys: Sequence[str] | None = None,
) -> dict[str, AuditMetrics]:
    """Group bets by `key_fn` and compute `AuditMetrics` per segment."""
    buckets: dict[str, list[_EnrichedBet]] = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row)

    if ordered_keys is not None:
        result: dict[str, AuditMetrics] = {}
        for key in ordered_keys:
            if key in buckets:
                result[key] = _compute_metrics(buckets[key])
        for key in sorted(buckets):
            if key not in result:
                result[key] = _compute_metrics(buckets[key])
        return result

    computed = {key: _compute_metrics(group) for key, group in buckets.items()}
    return dict(
        sorted(
            computed.items(),
            key=lambda item: (-item[1].total_bets, item[0]),
        )
    )


def _compute_breakdowns(rows: Sequence[_EnrichedBet]) -> SegmentBreakdown:
    """Compute all four segment breakdowns for a sequence of enriched bets."""
    return SegmentBreakdown(
        by_sport=_group_metrics(rows, lambda row: row.sport),
        by_league=_group_metrics(rows, lambda row: row.league),
        by_soft_source=_group_metrics(rows, lambda row: row.bookmaker),
        by_ev_bucket=_group_metrics(
            rows,
            lambda row: row.ev_bucket,
            ordered_keys=EV_BUCKET_ORDER,
        ),
    )


def _count_clv_samples(rows: Sequence[_EnrichedBet], attr: str) -> dict[str, int]:
    """Count non-null CLV observations per segment key."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.clv_pct is not None:
            counts[getattr(row, attr)] += 1
    return counts


def _fmt_pct(value: float | None, *, signed: bool = True) -> str:
    """Format decimal ratio as percentage string or N/A."""
    if value is None:
        return "N/A"
    pct = value * 100.0
    return f"{pct:+.2f}%" if signed else f"{pct:.1f}%"


def _build_recommendations(
    rows: Sequence[_EnrichedBet],
    *,
    last_7_days: AuditMetrics,
    all_time: AuditMetrics,
    breakdowns: SegmentBreakdown,
    window_days: int,
) -> list[str]:
    """Generate deterministic, sample-aware audit recommendations."""
    if all_time.total_bets == 0:
        return []

    recommendations: list[str] = []
    league_clv_counts = _count_clv_samples(rows, "league")
    book_clv_counts = _count_clv_samples(rows, "bookmaker")
    ev_clv_counts = _count_clv_samples(rows, "ev_bucket")

    neg_clv_leagues = sorted(
        (
            (league, metrics)
            for league, metrics in breakdowns.by_league.items()
            if metrics.avg_clv_pct is not None and metrics.avg_clv_pct < 0.0
        ),
        key=lambda item: (item[1].avg_clv_pct or 0.0, item[0]),
    )
    for league, metrics in neg_clv_leagues:
        n_clv = league_clv_counts.get(league, 0)
        sample_note = "small sample, " if n_clv < 3 else ""
        recommendations.append(
            f"Negative CLV in league '{league}' ({sample_note}avg CLV "
            f"{_fmt_pct(metrics.avg_clv_pct)}, n={n_clv} CLV / {metrics.total_bets} bets, "
            f"ROI {_fmt_pct(metrics.realized_roi_pct)}): audit sharp-book pricing or trim sizing."
        )

    neg_clv_books = sorted(
        (
            (book, metrics)
            for book, metrics in breakdowns.by_soft_source.items()
            if metrics.avg_clv_pct is not None and metrics.avg_clv_pct < 0.0
        ),
        key=lambda item: (item[1].avg_clv_pct or 0.0, item[0]),
    )
    for book, metrics in neg_clv_books:
        n_clv = book_clv_counts.get(book, 0)
        sample_note = "small sample, " if n_clv < 3 else ""
        recommendations.append(
            f"Negative CLV on soft bookmaker '{book}' ({sample_note}avg CLV "
            f"{_fmt_pct(metrics.avg_clv_pct)}, n={n_clv} CLV / {metrics.total_bets} bets, "
            f"ROI {_fmt_pct(metrics.realized_roi_pct)}): review price latency or raise min EV."
        )

    neg_roi_leagues = sorted(
        (
            (league, metrics)
            for league, metrics in breakdowns.by_league.items()
            if (metrics.avg_clv_pct is None or metrics.avg_clv_pct >= 0.0)
            and metrics.settled_bets >= 2
            and metrics.realized_roi_pct is not None
            and metrics.realized_roi_pct < 0.0
        ),
        key=lambda item: (item[1].realized_roi_pct or 0.0, item[0]),
    )
    for league, metrics in neg_roi_leagues:
        recommendations.append(
            f"Negative ROI in league '{league}' ({_fmt_pct(metrics.realized_roi_pct)} across "
            f"{metrics.settled_bets} settled bets, avg CLV {_fmt_pct(metrics.avg_clv_pct)}): "
            "monitor variance vs settlement rule alignment."
        )

    neg_roi_books = sorted(
        (
            (book, metrics)
            for book, metrics in breakdowns.by_soft_source.items()
            if (metrics.avg_clv_pct is None or metrics.avg_clv_pct >= 0.0)
            and metrics.settled_bets >= 2
            and metrics.realized_roi_pct is not None
            and metrics.realized_roi_pct < 0.0
        ),
        key=lambda item: (item[1].realized_roi_pct or 0.0, item[0]),
    )
    for book, metrics in neg_roi_books:
        recommendations.append(
            f"Negative ROI on bookmaker '{book}' ({_fmt_pct(metrics.realized_roi_pct)} across "
            f"{metrics.settled_bets} settled bets, avg CLV {_fmt_pct(metrics.avg_clv_pct)}): "
            "verify execution odds and market limits."
        )

    low_ev = breakdowns.by_ev_bucket.get(EV_BUCKET_LOW)
    if low_ev is not None and (
        (low_ev.avg_clv_pct is not None and low_ev.avg_clv_pct < 0.0)
        or (
            low_ev.settled_bets >= 2
            and low_ev.realized_roi_pct is not None
            and low_ev.realized_roi_pct < 0.0
        )
    ):
        n_clv = ev_clv_counts.get(EV_BUCKET_LOW, 0)
        recommendations.append(
            f"EV bucket '{EV_BUCKET_LOW}' underperforming (n={low_ev.total_bets} bets, "
            f"n={n_clv} CLV, avg CLV {_fmt_pct(low_ev.avg_clv_pct)}, "
            f"ROI {_fmt_pct(low_ev.realized_roi_pct)}): consider tightening min EV threshold."
        )

    pos_clv_leagues = sorted(
        (
            (league, metrics)
            for league, metrics in breakdowns.by_league.items()
            if metrics.avg_clv_pct is not None and metrics.avg_clv_pct > 0.0
        ),
        key=lambda item: (
            -(item[1].avg_clv_pct or 0.0),
            -league_clv_counts.get(item[0], 0),
            item[0],
        ),
    )
    strong_leagues = [
        item for item in pos_clv_leagues if (item[1].avg_clv_pct or 0.0) >= _STRONG_CLV_THRESHOLD
    ]
    selected_leagues = strong_leagues if strong_leagues else pos_clv_leagues[:1]
    for league, metrics in selected_leagues[:2]:
        n_clv = league_clv_counts.get(league, 0)
        recommendations.append(
            f"Strong positive CLV in league '{league}' (avg CLV "
            f"{_fmt_pct(metrics.avg_clv_pct)}, n={n_clv} CLV / {metrics.total_bets} bets, "
            f"ROI {_fmt_pct(metrics.realized_roi_pct)}): maintain or prioritize coverage."
        )

    pos_clv_books = sorted(
        (
            (book, metrics)
            for book, metrics in breakdowns.by_soft_source.items()
            if metrics.avg_clv_pct is not None and metrics.avg_clv_pct > 0.0
        ),
        key=lambda item: (-(item[1].avg_clv_pct or 0.0), -book_clv_counts.get(item[0], 0), item[0]),
    )
    strong_books = [
        item for item in pos_clv_books if (item[1].avg_clv_pct or 0.0) >= _STRONG_CLV_THRESHOLD
    ]
    selected_books = strong_books if strong_books else pos_clv_books[:1]
    for book, metrics in selected_books[:1]:
        n_clv = book_clv_counts.get(book, 0)
        recommendations.append(
            f"Strong positive CLV on bookmaker '{book}' (avg CLV "
            f"{_fmt_pct(metrics.avg_clv_pct)}, n={n_clv} CLV / {metrics.total_bets} bets, "
            f"ROI {_fmt_pct(metrics.realized_roi_pct)}): healthy edge retention."
        )

    if (
        last_7_days.avg_clv_pct is not None
        and all_time.avg_clv_pct is not None
        and last_7_days.avg_clv_pct < 0.0
        and all_time.avg_clv_pct >= 0.0
    ):
        recommendations.append(
            f"Last {window_days}d avg CLV dipped to {_fmt_pct(last_7_days.avg_clv_pct)} "
            f"(vs all-time {_fmt_pct(all_time.avg_clv_pct)}): check recent execution slippage."
        )

    return recommendations


async def generate_weekly_audit(
    session_factory: async_sessionmaker[AsyncSession] | BettingRepository,
    *,
    now: datetime | None = None,
    window_days: int = 7,
) -> WeeklyAuditReport:
    """Compute deterministic weekly (`window_days`) and all-time quantitative audit metrics."""
    if window_days <= 0:
        raise ValueError(f"window_days must be positive, got {window_days}")

    generated_at = _ensure_utc(now) if now is not None else datetime.now(UTC)
    window_start = generated_at - timedelta(days=window_days)
    factory = (
        session_factory.session_factory
        if isinstance(session_factory, BettingRepository)
        else session_factory
    )

    async with factory() as session:
        joined_stmt = (
            select(BetRow, CanonicalEventRow, SignalRow)
            .outerjoin(
                CanonicalEventRow,
                BetRow.canonical_event_id == CanonicalEventRow.canonical_event_id,
            )
            .outerjoin(SignalRow, BetRow.signal_id == SignalRow.id)
            .order_by(BetRow.placed_at.asc(), BetRow.id.asc())
        )
        joined_rows = (await session.execute(joined_stmt)).all()

        unlinked_event_ids = {
            bet.canonical_event_id for bet, _event, sig in joined_rows if sig is None
        }
        fallback_by_key: dict[tuple[str, str, str, str], list[SignalRow]] = defaultdict(list)
        if unlinked_event_ids:
            sig_stmt = select(SignalRow).where(SignalRow.canonical_event_id.in_(unlinked_event_ids))
            for sig in (await session.execute(sig_stmt)).scalars().all():
                key = (sig.canonical_event_id, sig.bookmaker, sig.market, sig.selection)
                fallback_by_key[key].append(sig)

    enriched_bets: list[_EnrichedBet] = []
    for bet, event, linked_signal in joined_rows:
        signal = linked_signal
        if signal is None:
            fallback_key = (bet.canonical_event_id, bet.bookmaker, bet.market, bet.selection)
            signal = _resolve_fallback_signal(bet, fallback_by_key.get(fallback_key, ()))

        sport = (
            event.sport
            if event is not None
            else (signal.sport if signal is not None else "unknown")
        )
        league = (
            event.league
            if event is not None
            else (signal.league if signal is not None else "unknown")
        )
        ev_bucket = _classify_ev_bucket(signal.ev_pct if signal is not None else None)

        enriched_bets.append(
            _EnrichedBet(
                stake_eur=float(bet.stake_eur),
                status=bet.status,
                pnl_eur=float(bet.pnl_eur) if bet.pnl_eur is not None else None,
                clv_pct=float(bet.clv_pct) if bet.clv_pct is not None else None,
                placed_at=_ensure_utc(bet.placed_at),
                sport=sport,
                league=league,
                bookmaker=bet.bookmaker,
                ev_bucket=ev_bucket,
            )
        )

    recent_bets = [bet for bet in enriched_bets if bet.placed_at >= window_start]
    last_7_days = _compute_metrics(recent_bets)
    all_time = _compute_metrics(enriched_bets)
    breakdowns = _compute_breakdowns(enriched_bets)
    window_breakdowns = _compute_breakdowns(recent_bets)
    recommendations = _build_recommendations(
        enriched_bets,
        last_7_days=last_7_days,
        all_time=all_time,
        breakdowns=breakdowns,
        window_days=window_days,
    )

    return WeeklyAuditReport(
        generated_at=generated_at,
        window_days=window_days,
        window_start=window_start,
        last_7_days=last_7_days,
        all_time=all_time,
        breakdowns=breakdowns,
        window_breakdowns=window_breakdowns,
        recommendations=recommendations,
    )


def _format_headline_block(label: str, metrics: AuditMetrics) -> list[str]:
    """Render compact headline lines for a single time window."""
    return [
        (
            f"{label}: {metrics.total_bets} bets ({metrics.settled_bets} settled: "
            f"{metrics.won_bets}W-{metrics.lost_bets}L-{metrics.pushed_bets}P)"
        ),
        (
            f"  Stake: {metrics.total_staked_eur:.2f} EUR | "
            f"PnL: {metrics.total_pnl_eur:+.2f} EUR | "
            f"ROI: {_fmt_pct(metrics.realized_roi_pct)}"
        ),
        (
            f"  Win Rate: {_fmt_pct(metrics.win_rate, signed=False)} | "
            f"Avg CLV: {_fmt_pct(metrics.avg_clv_pct)}"
        ),
    ]


def _format_segment_section(title: str, segments: dict[str, AuditMetrics]) -> list[str]:
    """Render a compact bullet list for one breakdown dimension."""
    lines = [title]
    if not segments:
        lines.append("- None")
        return lines
    for name, metrics in segments.items():
        lines.append(
            f"- {name}: {metrics.total_bets} bets "
            f"({metrics.won_bets}W-{metrics.lost_bets}L-{metrics.pushed_bets}P) | "
            f"Stake {metrics.total_staked_eur:.2f} | PnL {metrics.total_pnl_eur:+.2f} | "
            f"ROI {_fmt_pct(metrics.realized_roi_pct)} | "
            f"WR {_fmt_pct(metrics.win_rate, signed=False)} | "
            f"CLV {_fmt_pct(metrics.avg_clv_pct)}"
        )
    return lines


def format_weekly_audit_report(report: WeeklyAuditReport) -> str:
    """Format a `WeeklyAuditReport` into a concise Telegram-friendly summary."""
    lines: list[str] = [
        f"Quant Audit (Last {report.window_days}d vs All-Time)",
        f"Generated: {_ensure_utc(report.generated_at).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        *_format_headline_block(f"Last {report.window_days}d", report.last_7_days),
        *_format_headline_block("All-Time", report.all_time),
        "",
        *_format_segment_section("By Sport:", report.breakdowns.by_sport),
        "",
        *_format_segment_section("By League:", report.breakdowns.by_league),
        "",
        *_format_segment_section("By Bookmaker:", report.breakdowns.by_soft_source),
        "",
        *_format_segment_section("By EV Bucket:", report.breakdowns.by_ev_bucket),
        "",
        "Recommendations:",
    ]
    if report.recommendations:
        for rec in report.recommendations:
            lines.append(f"- {rec}")
    else:
        lines.append("- No actionable flags yet (insufficient sample).")
    return "\n".join(lines)
