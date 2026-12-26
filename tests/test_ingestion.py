"""Mocked async tests for ingestion providers, VWAP pricing, and entity normalization."""

import json
import logging
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.models import RulesProfile
from src.db.schema import (
    EntityAliasRow,
    create_async_session_factory,
    create_sqlite_async_engine,
    init_db,
)
from src.ingestion import (
    EntityNormalizer,
    OddsApiClient,
    OddsProvider,
    PolymarketClient,
    PolymarketMarketSpec,
    UnsupportedSportError,
    build_canonical_event_id,
    filter_due_events,
    get_poll_interval_seconds,
)


def _json_response(
    payload: object,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        content=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", **(headers or {})},
    )


def test_providers_implement_abstract_odds_provider() -> None:
    with pytest.raises(TypeError):
        OddsProvider()  # type: ignore[abstract]

    assert issubclass(OddsApiClient, OddsProvider)
    assert issubclass(PolymarketClient, OddsProvider)


# ---------------------------------------------------------------------------
# Tiered polling scheduler tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("delta", "expected_seconds"),
    [
        (timedelta(minutes=-5), 15),
        (timedelta(minutes=30), 15),
        (timedelta(hours=1, minutes=59, seconds=59), 15),
        (timedelta(hours=2), 180),
        (timedelta(hours=12), 180),
        (timedelta(hours=24), 180),
        (timedelta(hours=24, seconds=1), 1800),
        (timedelta(days=3), 1800),
    ],
)
def test_tiered_poll_intervals(delta: timedelta, expected_seconds: int) -> None:
    now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
    commence_time = now + delta
    assert get_poll_interval_seconds(commence_time, now=now) == expected_seconds


def test_filter_due_events_respects_tiered_intervals() -> None:
    now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
    events = [
        {"id": "ev_new", "commence_time": now + timedelta(hours=30)},
        {"id": "ev_imminent_due", "commence_time": now + timedelta(minutes=45)},
        {"id": "ev_imminent_fresh", "commence_time": now + timedelta(minutes=45)},
        {"id": "ev_near_not_due", "commence_time": now + timedelta(hours=6)},
        {"id": "ev_near_due", "commence_time": now + timedelta(hours=6)},
        {"id": "ev_far_not_due", "commence_time": now + timedelta(hours=48)},
        {"id": "ev_far_due", "commence_time": now + timedelta(hours=48)},
    ]
    last_polled_at = {
        "ev_imminent_due": now - timedelta(seconds=15),
        "ev_imminent_fresh": now - timedelta(seconds=14),
        "ev_near_not_due": now - timedelta(seconds=179),
        "ev_near_due": now - timedelta(seconds=180),
        "ev_far_not_due": now - timedelta(seconds=1799),
        "ev_far_due": now - timedelta(seconds=1800),
    }

    due_ids = [ev["id"] for ev in filter_due_events(events, last_polled_at, now=now)]
    assert due_ids == ["ev_new", "ev_imminent_due", "ev_near_due", "ev_far_due"]


# ---------------------------------------------------------------------------
# The Odds API client tests (MockTransport)
# ---------------------------------------------------------------------------


async def test_odds_api_quota_alert_below_15_percent(caplog: pytest.LogCaptureFixture) -> None:
    sample_payload = [
        {
            "id": "evt_1",
            "sport_key": "soccer_epl",
            "commence_time": "2026-12-27T15:00:00Z",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "bookmakers": [],
        }
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v4/sports/soccer_epl/odds"
        assert request.url.params["apiKey"] == "secret-key"
        assert request.url.params["regions"] == "eu"
        assert request.url.params["oddsFormat"] == "decimal"
        return _json_response(
            sample_payload,
            headers={"x-requests-remaining": "70", "x-requests-used": "430"},
        )

    transport = httpx.MockTransport(handler)
    async with OddsApiClient(api_key="secret-key", transport=transport) as client:
        with caplog.at_level(logging.WARNING):
            result = await client.fetch_odds("soccer_epl")

    assert result.quota is not None
    assert result.quota.requests_remaining == 70
    assert result.quota.requests_used == 430
    assert result.quota.remaining_pct == pytest.approx(14.0)
    assert result.quota.is_low_quota is True
    assert result.quota.message is not None
    assert "14.00%" in result.quota.message
    assert any("Low odds_api API quota" in rec.message for rec in caplog.records)


async def test_odds_api_quota_ok_at_exact_15_percent() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _json_response(
            [],
            headers={"X-Requests-Remaining": "75", "X-Requests-Used": "425"},
        )

    async with OddsApiClient(
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = await client.fetch_odds("soccer_epl")

    assert result.quota is not None
    assert result.quota.remaining_pct == pytest.approx(15.0)
    assert result.quota.is_low_quota is False
    assert result.quota.message is None


@pytest.mark.parametrize(
    ("sport_key", "expected_profile"),
    [
        ("soccer_epl", RulesProfile.SOCCER_90M_3WAY),
        ("soccer_uefa_champs_league", RulesProfile.SOCCER_90M_3WAY),
        ("tennis_atp", RulesProfile.TENNIS_FULL_MATCH_VOID),
        ("mma_ufc", RulesProfile.MMA_2WAY_PUSH_ON_DRAW),
        ("basketball_nba", RulesProfile.BASKETBALL_INCL_OT),
        ("basketball_euroleague", RulesProfile.BASKETBALL_INCL_OT),
    ],
)
async def test_odds_api_sharp_soft_and_rules_profile_mapping(
    sport_key: str,
    expected_profile: RulesProfile,
) -> None:
    payload = [
        {
            "id": "match_100",
            "sport_key": sport_key,
            "commence_time": "2026-12-28T19:30:00Z",
            "home_team": "Home Side",
            "away_team": "Away Side",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "last_update": "2026-12-26T20:00:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Home Side", "price": 1.95},
                                {"name": "Away Side", "price": 1.95},
                            ],
                        }
                    ],
                },
                {
                    "key": "betfair_ex_eu",
                    "last_update": "2026-12-26T20:00:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Home Side", "price": 1.98},
                                {"name": "Away Side", "price": 1.94},
                            ],
                        }
                    ],
                },
                {
                    "key": "bet365",
                    "last_update": "2026-12-26T20:00:00Z",
                    "markets": [
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "price": 1.90, "point": 2.5},
                                {"name": "Under", "price": 1.00, "point": 2.5},  # invalid <= 1.0
                            ],
                        }
                    ],
                },
            ],
        }
    ]

    normalizer = EntityNormalizer(
        [
            {
                "entity_type": "team",
                "source": "odds_api",
                "alias": "Home Side",
                "sport": sport_key.split("_")[0],
                "canonical_name": "Canonical Home",
            },
            {
                "entity_type": "player",
                "source": "odds_api",
                "alias": "Home Side",
                "sport": sport_key.split("_")[0],
                "canonical_name": "Canonical Home",
            },
            {
                "entity_type": "team",
                "source": "odds_api",
                "alias": "Away Side",
                "sport": sport_key.split("_")[0],
                "canonical_name": "Canonical Away",
            },
            {
                "entity_type": "player",
                "source": "odds_api",
                "alias": "Away Side",
                "sport": sport_key.split("_")[0],
                "canonical_name": "Canonical Away",
            },
        ]
    )

    transport = httpx.MockTransport(
        lambda _req: _json_response(
            payload,
            headers={"x-requests-remaining": "450", "x-requests-used": "50"},
        )
    )
    async with OddsApiClient(
        api_key="test-key",
        normalizer=normalizer,
        transport=transport,
    ) as client:
        result = await client.fetch_odds(sport_key)

    assert result.health.healthy is True
    assert len(result.events) == 1
    event = result.events[0]
    assert event.rules_profile == expected_profile
    assert event.home_team == "Canonical Home"
    assert event.away_team == "Canonical Away"
    assert event.canonical_event_id == f"{sport_key}:2026-12-28:canonical_home_vs_canonical_away"

    # 2 pinnacle + 2 betfair_ex_eu + 1 valid bet365 (1.00 skipped)
    assert len(result.snapshots) == 5
    by_book = {s.bookmaker: [] for s in result.snapshots}
    for snap in result.snapshots:
        assert snap.rules_profile == expected_profile
        by_book[snap.bookmaker].append(snap)

    assert all(s.is_sharp is True for s in by_book["pinnacle"])
    assert all(s.is_sharp is True for s in by_book["betfair_ex_eu"])
    assert all(s.is_sharp is False for s in by_book["bet365"])
    assert by_book["bet365"][0].line == 2.5
    assert by_book["pinnacle"][0].selection == "Canonical Home"


async def test_odds_api_rejects_unsupported_sport() -> None:
    transport = httpx.MockTransport(lambda _req: _json_response([]))
    async with OddsApiClient(api_key="k", transport=transport) as client:
        with pytest.raises(UnsupportedSportError):
            await client.fetch_odds("curling_olympics")


# ---------------------------------------------------------------------------
# Polymarket CLOB client tests (MockTransport)
# ---------------------------------------------------------------------------


async def test_polymarket_vwap_multi_level_with_spread_and_fee() -> None:
    # Level 1 ask: 0.50 * 100 shares = 50.00 EUR notional
    # Level 2 ask: 0.60 * 100 shares = 60.00 EUR notional (takes 50.00 EUR -> 83.3333 shares)
    # Level 3 ask: 0.70 * 100 shares (unused)
    # Total for 100 EUR: 183.3333 shares => VWAP = 100 / 183.3333 = 6/11 (~0.5454545)
    book_payload = {
        "market": "0xmarket1",
        "asset_id": "tok_arsenal",
        "timestamp": "2026-12-26T20:00:00Z",
        "bids": [
            {"price": "0.46", "size": "200"},
            {"price": "0.48", "size": "150"},
        ],
        "asks": [
            {"price": "0.70", "size": "100"},
            {"price": "0.50", "size": "100"},
            {"price": "0.60", "size": "100"},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/book"
        assert request.url.params["token_id"] == "tok_arsenal"
        return _json_response(book_payload)

    async with PolymarketClient(
        stake_eur=100.0,
        fee_rate=0.02,
        eur_to_usd=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        quote = await client.quote_execution("tok_arsenal", stake_eur=100.0)

    expected_shares = 100.0 + (50.0 / 0.60)
    expected_vwap = 100.0 / expected_shares
    expected_effective_price = expected_vwap * 1.02

    assert quote.sufficient_liquidity is True
    assert quote.levels_consumed == 2
    assert quote.best_bid == pytest.approx(0.48)
    assert quote.best_ask == pytest.approx(0.50)
    assert quote.midpoint == pytest.approx(0.49)
    assert quote.spread == pytest.approx(0.02)
    assert quote.vwap_price == pytest.approx(expected_vwap)
    assert quote.vwap_price is not None and quote.vwap_price > quote.best_ask
    assert quote.spread_adjustment == pytest.approx(expected_vwap - 0.49)
    assert quote.effective_price == pytest.approx(expected_effective_price)
    assert quote.effective_odds_decimal == pytest.approx(1.0 / expected_effective_price)
    assert quote.effective_odds_decimal < (1.0 / quote.best_ask)
    assert quote.filled_eur == pytest.approx(100.0)
    assert quote.unfilled_eur == pytest.approx(0.0)


async def test_polymarket_thin_and_empty_liquidity_handling() -> None:
    books = {
        "tok_thin": {
            "market": "0xm1",
            "asset_id": "tok_thin",
            "bids": [{"price": "0.40", "size": "50"}],
            "asks": [{"price": "0.50", "size": "60"}],  # only 30 EUR depth vs 100 EUR stake
        },
        "tok_empty": {
            "market": "0xm2",
            "asset_id": "tok_empty",
            "bids": [{"price": "0.40", "size": "50"}],
            "asks": [],
        },
        "tok_liquid": {
            "market": "0xm3",
            "asset_id": "tok_liquid",
            "bids": [{"price": "0.49", "size": "500"}],
            "asks": [{"price": "0.50", "size": "400"}],  # 200 EUR depth
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        token_id = request.url.params["token_id"]
        return _json_response(books[token_id])

    specs = [
        PolymarketMarketSpec(
            token_id="tok_thin",
            sport="soccer",
            league="soccer_epl",
            home_team="Arsenal",
            away_team="Chelsea",
            commence_time=datetime(2026, 12, 27, 15, 0, tzinfo=UTC),
            selection="Arsenal",
        ),
        PolymarketMarketSpec(
            token_id="tok_empty",
            sport="soccer",
            league="soccer_epl",
            home_team="Arsenal",
            away_team="Chelsea",
            commence_time=datetime(2026, 12, 27, 15, 0, tzinfo=UTC),
            selection="Chelsea",
        ),
        PolymarketMarketSpec(
            token_id="tok_liquid",
            sport="soccer",
            league="soccer_epl",
            home_team="Arsenal",
            away_team="Chelsea",
            commence_time=datetime(2026, 12, 27, 15, 0, tzinfo=UTC),
            selection="Draw",
        ),
    ]

    async with PolymarketClient(
        stake_eur=100.0,
        fee_rate=0.02,
        transport=httpx.MockTransport(handler),
    ) as client:
        thin_quote = await client.quote_execution("tok_thin")
        empty_quote = await client.quote_execution("tok_empty")
        result = await client.fetch_odds(markets=specs)

    assert thin_quote.sufficient_liquidity is False
    assert thin_quote.reason == "insufficient_liquidity"
    assert thin_quote.filled_eur == pytest.approx(30.0)
    assert thin_quote.unfilled_eur == pytest.approx(70.0)
    assert thin_quote.vwap_price == pytest.approx(0.50)
    assert thin_quote.effective_odds_decimal is None

    assert empty_quote.sufficient_liquidity is False
    assert empty_quote.reason == "empty_asks"
    assert empty_quote.vwap_price is None
    assert empty_quote.effective_odds_decimal is None

    # Only the liquid market emits an OddsSnapshot; thin/empty are cleanly skipped
    assert len(result.snapshots) == 1
    assert result.snapshots[0].bookmaker == "polymarket"
    assert result.snapshots[0].is_sharp is False
    assert result.snapshots[0].selection == "Draw"
    assert result.snapshots[0].rules_profile == RulesProfile.SOCCER_90M_3WAY
    assert result.snapshots[0].odds_decimal == pytest.approx(1.0 / (0.50 * 1.02))
    assert len(result.metadata["skipped_illiquid"]) == 2


# ---------------------------------------------------------------------------
# Entity normalizer tests (mappings, async callback, SQLAlchemy session, queue)
# ---------------------------------------------------------------------------


async def test_normalizer_resolves_aliases_and_queues_unknowns() -> None:
    async def async_lookup(
        entity_type: str,
        source: str,
        alias: str,
        sport: str,
    ) -> str | None:
        if (entity_type, source, alias.lower(), sport) == (
            "team",
            "polymarket",
            "gunners",
            "soccer",
        ):
            return "Arsenal"
        return None

    normalizer = EntityNormalizer(
        aliases=[
            {
                "entity_type": "team",
                "source": "odds_api",
                "alias": "Man Utd",
                "sport": "soccer",
                "canonical_name": "Manchester United",
            }
        ],
        lookup_fn=async_lookup,
    )

    known_event = await normalizer.resolve_event(
        sport="soccer",
        league="soccer_epl",
        home_team="Man Utd",
        away_team="Arsenal",
        commence_time=datetime(2026, 12, 28, 20, 0, tzinfo=UTC),
        source="odds_api",
    )
    # Arsenal was not registered as an alias yet; Man Utd resolved, Arsenal queued
    assert known_event.home_resolved is True
    assert known_event.away_resolved is False
    assert known_event.home_team == "Manchester United"
    assert known_event.canonical_event_id == build_canonical_event_id(
        "soccer_epl",
        "Manchester United",
        "Arsenal",
        datetime(2026, 12, 28, 20, 0, tzinfo=UTC),
    )

    # Resolving via async callback succeeds for polymarket "Gunners" -> "Arsenal"
    poly_res = await normalizer.resolve_entity(
        "Gunners",
        entity_type="team",
        source="polymarket",
        sport="soccer",
    )
    assert poly_res.resolved is True
    assert poly_res.canonical_name == "Arsenal"

    # Unknown name queued once (deduplicated on repeat)
    for _ in range(2):
        unknown_res = await normalizer.resolve_entity(
            "FC Mystery",
            entity_type="team",
            source="odds_api",
            sport="soccer",
            league="soccer_epl",
        )
        assert unknown_res.resolved is False

    queued = normalizer.get_unresolved_queue()
    assert [(item.raw_name, item.source) for item in queued] == [
        ("Arsenal", "odds_api"),
        ("FC Mystery", "odds_api"),
    ]
    drained = normalizer.pop_unresolved()
    assert len(drained) == 2
    assert normalizer.get_unresolved_queue() == []


async def test_normalizer_queries_entity_aliases_table() -> None:
    engine = create_sqlite_async_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    session_factory = create_async_session_factory(engine)

    try:
        async with session_factory() as session:
            assert isinstance(session, AsyncSession)
            session.add_all(
                [
                    EntityAliasRow(
                        entity_type="player",
                        canonical_name="Carlos Alcaraz",
                        alias="C. Alcaraz",
                        source="odds_api",
                        sport="tennis",
                    ),
                    EntityAliasRow(
                        entity_type="player",
                        canonical_name="Jannik Sinner",
                        alias="J. Sinner",
                        source="odds_api",
                        sport="tennis",
                    ),
                ]
            )
            await session.commit()

        normalizer = EntityNormalizer()
        async with session_factory() as session:
            resolved = await normalizer.resolve_event(
                sport="tennis",
                league="tennis_atp",
                home_team="C. Alcaraz",
                away_team="J. Sinner",
                commence_time=datetime(2026, 12, 29, 14, 0, tzinfo=UTC),
                source="odds_api",
                session=session,
            )

        assert resolved.is_fully_resolved is True
        assert resolved.home_team == "Carlos Alcaraz"
        assert resolved.away_team == "Jannik Sinner"
        expected_event_id = "tennis_atp:2026-12-29:carlos_alcaraz_vs_jannik_sinner"
        assert resolved.canonical_event_id == expected_event_id
        assert normalizer.get_unresolved_queue() == []
    finally:
        await engine.dispose()
