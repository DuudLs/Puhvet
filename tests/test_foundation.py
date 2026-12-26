"""Tests for core configuration, domain models, and SQLite async WAL schema."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, select, text

from src.core.config import (
    AppConfig,
    Settings,
    StrategyConfig,
    load_app_config,
    load_strategy_config,
)
from src.core.models import (
    AccountHealth,
    AccountStatus,
    BetMode,
    BetRecord,
    BetStatus,
    DevigMethod,
    DevigResult,
    OddsSnapshot,
    RulesProfile,
    Signal,
    SignalType,
    TaxRegime,
)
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

EXPECTED_TABLES = {
    "canonical_events",
    "entity_aliases",
    "odds_snapshots",
    "signals",
    "bets",
    "bookmaker_accounts",
}

ENV_KEYS = (
    "ODDS_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "TELEGRAM_OPS_CHAT_ID",
    "DB_PATH",
    "BANKROLL_EUR",
    "KELLY_FRACTION",
    "MAX_EVENT_EXPOSURE_PCT",
    "MIN_EV_PCT",
    "STRATEGY_CONFIG_PATH",
)


def _clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# Configuration loading tests
# ---------------------------------------------------------------------------


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_settings_env(monkeypatch)
    settings = Settings(_env_file=None)

    assert settings.odds_api_key == ""
    assert settings.telegram_bot_token == ""
    assert settings.telegram_chat_id == ""
    assert settings.telegram_ops_chat_id == ""
    assert settings.db_path == "data/betting.db"
    assert settings.bankroll_eur == 1000.0
    assert settings.kelly_fraction == 0.25
    assert settings.max_event_exposure_pct == 0.03
    assert settings.min_ev_pct == 0.025
    assert settings.strategy_config_path == Path("config/strategy_config.yaml")


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("ODDS_API_KEY", "test-api-key")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setenv("TELEGRAM_OPS_CHAT_ID", "-999888")
    monkeypatch.setenv("DB_PATH", "tmp/custom.db")
    monkeypatch.setenv("BANKROLL_EUR", "2500.5")
    monkeypatch.setenv("KELLY_FRACTION", "0.15")
    monkeypatch.setenv("MAX_EVENT_EXPOSURE_PCT", "0.05")
    monkeypatch.setenv("MIN_EV_PCT", "0.03")

    settings = Settings(_env_file=None)

    assert settings.odds_api_key == "test-api-key"
    assert settings.telegram_bot_token == "bot-token"
    assert settings.telegram_chat_id == "123456"
    assert settings.telegram_ops_chat_id == "-999888"
    assert settings.db_path == "tmp/custom.db"
    assert settings.bankroll_eur == 2500.5
    assert settings.kelly_fraction == 0.15
    assert settings.max_event_exposure_pct == 0.05
    assert settings.min_ev_pct == 0.03


def test_load_strategy_config_defaults() -> None:
    cfg = load_strategy_config("config/strategy_config.yaml")

    assert isinstance(cfg, StrategyConfig)
    assert cfg.devig_method == DevigMethod.WORST_CASE
    assert cfg.devig_method == "worst_case"
    assert cfg.ev_thresholds.min_ev_pct == 0.025
    assert cfg.ev_thresholds.steam_min_ev_pct == 0.015
    assert cfg.ev_thresholds.high_conviction_ev_pct == 0.05
    assert cfg.max_sharp_vig == 0.04
    assert cfg.max_ev_palpable_error == 0.20
    assert cfg.stake_rounding_step_eur == 5.0
    assert cfg.cooldown.per_event_minutes == 30
    assert cfg.cooldown.per_market_minutes == 15
    assert cfg.cooldown.bookmaker_cooldown_minutes == 60
    assert cfg.allowed_leagues == [
        "soccer_epl",
        "soccer_uefa_champs_league",
        "mma_mixed_martial_arts",
        "basketball_nba",
        "basketball_euroleague",
    ]
    assert cfg.sharp_books == ["pinnacle"]
    assert cfg.allowed_soft_bookmakers == []
    assert cfg.exchange_commission_pct == {"matchbook": 0.02, "betfair_ex_eu": 0.05}


def test_load_app_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_settings_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("BANKROLL_EUR=3000\nKELLY_FRACTION=0.2\n", encoding="utf-8")

    app_cfg = load_app_config(
        env_file=env_file,
        strategy_path=Path("config/strategy_config.yaml"),
    )

    assert isinstance(app_cfg, AppConfig)
    assert app_cfg.settings.bankroll_eur == 3000.0
    assert app_cfg.settings.kelly_fraction == 0.2
    assert app_cfg.strategy.devig_method == "worst_case"
    assert app_cfg.strategy.max_sharp_vig == 0.04


@pytest.mark.parametrize(
    ("yaml_body", "expected_exc"),
    [
        ("- not-a-mapping\n- item\n", ValueError),
        ("ev_thresholds:\n  min_ev_pct: 0.25\nmax_ev_palpable_error: 0.20\n", ValidationError),
        ("max_sharp_vig: 0.25\n", ValidationError),
        ("max_sharp_vig: 0.0\n", ValidationError),
        ("stake_rounding_step_eur: -5.0\n", ValidationError),
        ("cooldown:\n  per_event_minutes: -1\n", ValidationError),
        ("exchange_commission_pct:\n  matchbook: 1.0\n", ValidationError),
        ("exchange_commission_pct:\n  matchbook: -0.01\n", ValidationError),
    ],
)
def test_load_strategy_config_rejects_invalid(
    tmp_path: Path,
    yaml_body: str,
    expected_exc: type[Exception],
) -> None:
    bad_yaml = tmp_path / "invalid_strategy.yaml"
    bad_yaml.write_text(yaml_body, encoding="utf-8")

    with pytest.raises(expected_exc):
        load_strategy_config(bad_yaml)


def test_settings_rejects_invalid_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_settings_env(monkeypatch)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, bankroll_eur=0.0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, kelly_fraction=1.5)


# ---------------------------------------------------------------------------
# Model & Enum validation tests
# ---------------------------------------------------------------------------


def test_enums_have_expected_values() -> None:
    assert {e.value for e in RulesProfile} == {
        "soccer_90m_3way",
        "tennis_full_match_void",
        "mma_2way_push_on_draw",
        "basketball_incl_ot",
    }
    assert {e.value for e in TaxRegime} == {
        "emta_licensed",
        "offshore",
        "crypto_exchange",
    }
    assert {e.value for e in DevigMethod} == {
        "power",
        "multiplicative",
        "additive",
        "shin",
        "worst_case",
    }
    assert {e.value for e in SignalType} == {"ev", "steam", "clv"}
    assert {e.value for e in BetMode} == {"paper", "live"}
    assert {e.value for e in BetStatus} == {"pending", "placed", "won", "lost", "void", "pushed"}
    assert {e.value for e in AccountStatus} == {"active", "limited", "cooldown", "disabled"}


def test_valid_domain_models() -> None:
    snapshot = OddsSnapshot(
        canonical_event_id="soccer_epl_2026_ars_che",
        bookmaker="pinnacle",
        market="h2h",
        selection="Arsenal",
        odds_decimal=2.10,
        rules_profile=RulesProfile.SOCCER_90M_3WAY,
        is_sharp=True,
    )
    assert snapshot.captured_at.tzinfo == UTC
    assert snapshot.line is None

    devig = DevigResult(
        method=DevigMethod.POWER,
        rules_profile=RulesProfile.SOCCER_90M_3WAY,
        sharp_book="pinnacle",
        fair_probs={"home": 0.45, "draw": 0.27, "away": 0.28},
        fair_odds={"home": 2.222, "draw": 3.704, "away": 3.571},
        overround=1.025,
        vig=0.025,
    )
    assert devig.computed_at.tzinfo == UTC

    signal = Signal(
        dedupe_key="ev:soccer_epl_2026_ars_che:olybet:h2h:Arsenal",
        canonical_event_id="soccer_epl_2026_ars_che",
        sport="soccer",
        league="soccer_epl",
        market="h2h",
        selection="Arsenal",
        bookmaker="olybet",
        signal_type=SignalType.EV,
        rules_profile=RulesProfile.SOCCER_90M_3WAY,
        offered_odds=2.40,
        fair_prob=0.45,
        fair_odds=2.222,
        ev_pct=0.08,
        sharp_vig=0.025,
        recommended_stake_eur=25.0,
        telegram_message_id=4242,
        trap_status="clean",
        sent_at=datetime(2026, 12, 26, 20, 0, tzinfo=UTC),
    )
    assert signal.created_at.tzinfo == UTC
    assert signal.telegram_message_id == 4242
    assert signal.trap_status == "clean"
    assert signal.sent_at is not None

    bet = BetRecord(
        canonical_event_id="soccer_epl_2026_ars_che",
        dedupe_key=signal.dedupe_key,
        bookmaker="olybet",
        market="h2h",
        selection="Arsenal",
        rules_profile=RulesProfile.SOCCER_90M_3WAY,
        signal_odds=2.40,
        placed_odds=2.35,
        stake_eur=25.0,
        closing_fair_prob=0.46,
        clv_pct=0.081,
        mode=BetMode.PAPER,
        tax_regime=TaxRegime.EMTA_LICENSED,
    )
    assert bet.status == BetStatus.PENDING
    assert bet.placed_at.tzinfo == UTC

    account = AccountHealth(
        bookmaker="olybet",
        tax_regime=TaxRegime.EMTA_LICENSED,
        balance_eur=500.0,
        exposure_eur=25.0,
    )
    assert account.status == AccountStatus.ACTIVE
    assert account.limit_factor == 1.0
    assert account.updated_at.tzinfo == UTC


def test_domain_models_validation_errors() -> None:
    # Invalid odds <= 1.0 on OddsSnapshot
    with pytest.raises(ValidationError):
        OddsSnapshot(
            canonical_event_id="ev1",
            bookmaker="coolbet",
            market="h2h",
            selection="Home",
            odds_decimal=1.0,
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
        )

    # Extra fields forbidden
    with pytest.raises(ValidationError):
        OddsSnapshot(
            canonical_event_id="ev1",
            bookmaker="coolbet",
            market="h2h",
            selection="Home",
            odds_decimal=1.9,
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            unexpected="nope",
        )

    # fair_probs not summing to ~1.0
    with pytest.raises(ValidationError):
        DevigResult(
            method=DevigMethod.MULTIPLICATIVE,
            rules_profile=RulesProfile.MMA_2WAY_PUSH_ON_DRAW,
            sharp_book="pinnacle",
            fair_probs={"a": 0.60, "b": 0.50},
            fair_odds={"a": 1.67, "b": 2.00},
            overround=1.04,
            vig=0.04,
        )

    # Empty fair_probs or fair_odds <= 1.0 or negative vig
    with pytest.raises(ValidationError):
        DevigResult(
            method=DevigMethod.SHIN,
            rules_profile=RulesProfile.BASKETBALL_INCL_OT,
            sharp_book="pinnacle",
            fair_probs={},
            fair_odds={"a": 2.0},
            overround=1.0,
            vig=0.0,
        )
    with pytest.raises(ValidationError):
        DevigResult(
            method=DevigMethod.ADDITIVE,
            rules_profile=RulesProfile.BASKETBALL_INCL_OT,
            sharp_book="pinnacle",
            fair_probs={"a": 0.5, "b": 0.5},
            fair_odds={"a": 1.0, "b": 2.0},
            overround=1.02,
            vig=-0.01,
        )

    # Negative stake and vig on Signal
    with pytest.raises(ValidationError):
        Signal(
            dedupe_key="k1",
            canonical_event_id="ev1",
            sport="tennis",
            league="tennis_atp",
            market="h2h",
            selection="Player A",
            bookmaker="unibet",
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            offered_odds=2.1,
            fair_prob=0.5,
            fair_odds=2.0,
            ev_pct=0.05,
            sharp_vig=-0.01,
            recommended_stake_eur=10.0,
        )
    with pytest.raises(ValidationError):
        Signal(
            dedupe_key="k2",
            canonical_event_id="ev1",
            sport="tennis",
            league="tennis_atp",
            market="h2h",
            selection="Player A",
            bookmaker="unibet",
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            offered_odds=2.1,
            fair_prob=0.5,
            fair_odds=2.0,
            ev_pct=0.05,
            sharp_vig=0.02,
            recommended_stake_eur=-5.0,
        )

    # BetRecord non-positive stake / invalid odds
    with pytest.raises(ValidationError):
        BetRecord(
            canonical_event_id="ev1",
            bookmaker="unibet",
            market="h2h",
            selection="Player A",
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            signal_odds=2.1,
            placed_odds=0.95,
            stake_eur=10.0,
            tax_regime=TaxRegime.EMTA_LICENSED,
        )
    with pytest.raises(ValidationError):
        BetRecord(
            canonical_event_id="ev1",
            bookmaker="unibet",
            market="h2h",
            selection="Player A",
            rules_profile=RulesProfile.TENNIS_FULL_MATCH_VOID,
            signal_odds=2.1,
            placed_odds=2.1,
            stake_eur=0.0,
            tax_regime=TaxRegime.OFFSHORE,
        )

    # AccountHealth negative balance/exposure
    with pytest.raises(ValidationError):
        AccountHealth(
            bookmaker="crypto_book",
            tax_regime=TaxRegime.CRYPTO_EXCHANGE,
            balance_eur=-1.0,
            exposure_eur=0.0,
        )


# ---------------------------------------------------------------------------
# Async SQLite WAL schema & CRUD tests
# ---------------------------------------------------------------------------


async def _inspect_schema(
    engine,
) -> tuple[set[str], list[dict], set[str], list[dict], dict[str, dict]]:
    async with engine.connect() as conn:
        tables = set(await conn.run_sync(lambda sc: inspect(sc).get_table_names()))
        signal_indexes = await conn.run_sync(lambda sc: inspect(sc).get_indexes("signals"))
        signal_uniques = await conn.run_sync(
            lambda sc: inspect(sc).get_unique_constraints("signals")
        )
        signal_columns = {
            col["name"]: col
            for col in await conn.run_sync(lambda sc: inspect(sc).get_columns("signals"))
        }
        bet_columns = {
            col["name"] for col in await conn.run_sync(lambda sc: inspect(sc).get_columns("bets"))
        }
    return tables, signal_indexes, bet_columns, signal_uniques, signal_columns


async def test_sqlite_schema_in_memory() -> None:
    engine = create_sqlite_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        await init_db(engine)
        tables, signal_indexes, bet_columns, signal_uniques, signal_columns = await _inspect_schema(
            engine
        )

        assert tables == EXPECTED_TABLES
        assert any(
            idx["name"] == "ix_signals_dedupe_key_sent_at"
            and idx["column_names"] == ["dedupe_key", "sent_at"]
            and not idx.get("unique")
            for idx in signal_indexes
        )
        has_unique_dedupe = any(
            uq["column_names"] == ["dedupe_key"] for uq in signal_uniques
        ) or any(
            idx.get("unique") and idx.get("column_names") == ["dedupe_key"]
            for idx in signal_indexes
        )
        assert not has_unique_dedupe
        assert {"telegram_message_id", "trap_status", "sent_at"}.issubset(signal_columns)
        assert signal_columns["telegram_message_id"]["nullable"] is True
        assert signal_columns["trap_status"]["nullable"] is True
        assert signal_columns["sent_at"]["nullable"] is True
        assert {
            "signal_odds",
            "placed_odds",
            "closing_fair_prob",
            "clv_pct",
            "mode",
            "tax_regime",
        }.issubset(bet_columns)
    finally:
        await engine.dispose()


async def test_sqlite_file_wal_pragmas_and_crud(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    engine = create_sqlite_async_engine(f"sqlite+aiosqlite:///{db_file}")
    session_factory = create_async_session_factory(engine)

    try:
        await init_db(engine)

        tables, signal_indexes, bet_columns, _, signal_columns = await _inspect_schema(engine)
        assert tables == EXPECTED_TABLES
        assert any(
            idx["name"] == "ix_signals_dedupe_key_sent_at"
            and idx["column_names"] == ["dedupe_key", "sent_at"]
            and not idx.get("unique")
            for idx in signal_indexes
        )
        assert {"telegram_message_id", "trap_status", "sent_at"}.issubset(signal_columns)
        assert {
            "signal_odds",
            "placed_odds",
            "closing_fair_prob",
            "clv_pct",
            "mode",
            "tax_regime",
        }.issubset(bet_columns)

        async with engine.connect() as conn:
            journal_mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
            foreign_keys = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
        assert str(journal_mode).lower() == "wal"
        assert foreign_keys == 1

        commence = datetime(2026, 12, 27, 19, 0, tzinfo=UTC)
        async with session_factory() as session:
            event_row = CanonicalEventRow(
                canonical_event_id="soccer_epl_2026_liv_mci",
                sport="soccer",
                league="soccer_epl",
                home_team="Liverpool",
                away_team="Manchester City",
                commence_time=commence,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
            )
            alias_row = EntityAliasRow(
                entity_type="team",
                canonical_name="Liverpool",
                alias="Liverpool FC",
                source="odds_api",
                sport="soccer",
            )
            snapshot_row = OddsSnapshotRow(
                canonical_event_id="soccer_epl_2026_liv_mci",
                bookmaker="pinnacle",
                market="h2h",
                selection="Liverpool",
                odds_decimal=2.25,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                is_sharp=True,
            )
            signal_row = SignalRow(
                dedupe_key="ev:soccer_epl_2026_liv_mci:olybet:h2h:Liverpool",
                canonical_event_id="soccer_epl_2026_liv_mci",
                sport="soccer",
                league="soccer_epl",
                market="h2h",
                selection="Liverpool",
                bookmaker="olybet",
                signal_type=SignalType.EV.value,
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                offered_odds=2.45,
                fair_prob=0.44,
                fair_odds=2.273,
                ev_pct=0.078,
                sharp_vig=0.024,
                recommended_stake_eur=20.0,
                telegram_message_id=101,
                trap_status="clean",
                sent_at=datetime(2026, 12, 26, 18, 0, tzinfo=UTC),
            )
            account_row = BookmakerAccountRow(
                bookmaker="olybet",
                tax_regime=TaxRegime.EMTA_LICENSED.value,
                balance_eur=1000.0,
                exposure_eur=20.0,
            )
            session.add_all([event_row, alias_row, snapshot_row, signal_row, account_row])
            await session.flush()

            bet_row = BetRow(
                signal_id=signal_row.id,
                canonical_event_id="soccer_epl_2026_liv_mci",
                bookmaker="olybet",
                market="h2h",
                selection="Liverpool",
                rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                signal_odds=2.45,
                placed_odds=2.45,
                stake_eur=20.0,
                closing_fair_prob=0.45,
                clv_pct=0.1025,
                mode=BetMode.PAPER.value,
                tax_regime=TaxRegime.EMTA_LICENSED.value,
            )
            session.add(bet_row)
            await session.commit()

        async with session_factory() as session:
            fetched_signal = (
                await session.execute(
                    select(SignalRow).where(
                        SignalRow.dedupe_key == "ev:soccer_epl_2026_liv_mci:olybet:h2h:Liverpool"
                    )
                )
            ).scalar_one()
            fetched_bet = (
                await session.execute(select(BetRow).where(BetRow.signal_id == fetched_signal.id))
            ).scalar_one()
            fetched_account = (
                await session.execute(
                    select(BookmakerAccountRow).where(BookmakerAccountRow.bookmaker == "olybet")
                )
            ).scalar_one()

            assert fetched_signal.offered_odds == 2.45
            assert fetched_bet.signal_odds == 2.45
            assert fetched_bet.placed_odds == 2.45
            assert fetched_bet.closing_fair_prob == 0.45
            assert fetched_bet.clv_pct == 0.1025
            assert fetched_bet.mode == "paper"
            assert fetched_bet.tax_regime == "emta_licensed"
            assert fetched_account.balance_eur == 1000.0

        # Verify multiple signals with the same dedupe_key and different sent_at succeed
        async with session_factory() as session:
            session.add(
                SignalRow(
                    dedupe_key="ev:soccer_epl_2026_liv_mci:olybet:h2h:Liverpool",
                    canonical_event_id="soccer_epl_2026_liv_mci",
                    sport="soccer",
                    league="soccer_epl",
                    market="h2h",
                    selection="Liverpool",
                    bookmaker="olybet",
                    signal_type=SignalType.EV.value,
                    rules_profile=RulesProfile.SOCCER_90M_3WAY.value,
                    offered_odds=2.60,
                    fair_prob=0.44,
                    fair_odds=2.273,
                    ev_pct=0.144,
                    sharp_vig=0.024,
                    recommended_stake_eur=30.0,
                    telegram_message_id=102,
                    trap_status="clean",
                    sent_at=datetime(2026, 12, 26, 18, 30, tzinfo=UTC),
                )
            )
            await session.commit()

        async with session_factory() as session:
            repeated_signals = (
                (
                    await session.execute(
                        select(SignalRow)
                        .where(
                            SignalRow.dedupe_key
                            == "ev:soccer_epl_2026_liv_mci:olybet:h2h:Liverpool"
                        )
                        .order_by(SignalRow.sent_at.asc())
                    )
                )
                .scalars()
                .all()
            )
            assert len(repeated_signals) == 2
            assert [s.telegram_message_id for s in repeated_signals] == [101, 102]
            assert repeated_signals[0].sent_at != repeated_signals[1].sent_at
    finally:
        await engine.dispose()
