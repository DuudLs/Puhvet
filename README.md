<img src="assets/icon.svg" width="64" height="64" alt="Puhvet logo">

# Puhvet

**Deterministic Sports Betting +EV, Steam, CLV & Automated Settlement System (Python 3.12+)**

Puhvet compares soft bookmaker and exchange prices against vig-free sharp closing benchmarks (`pinnacle`, `betfair_ex_eu`), applies fractional Kelly staking with anti-limit rounding and exposure caps, dispatches consolidated alerts to Telegram, tracks Closing Line Value (CLV), settles finished bets automatically, and audits performance quantitatively.

> **Core Architecture Rule:** All devigging, +EV math, Kelly sizing, exposure/cooldown checks, signal deduplication, CLV calculation, bet settlement, and weekly quant audits are **100% deterministic Python code** — zero LLMs are used in the pricing or signal-generation layer. An optional read-only CLI trap-check agent (`TrapCheckRunner`) runs strictly asynchronously *after* alert dispatch to annotate risk context without ever blocking signals.

---

## Architecture

```mermaid
flowchart LR
    API["The Odds API v4 (regions=eu)"] --> ING["Ingestion & EntityNormalizer"]
    POLY["Polymarket CLOB (VWAP Orderbook)"] --> ING
    ING --> DB[("SQLite WAL (SQLAlchemy Async)")]
    ING --> DEVIG["Worst-Case Devig (Power + Shin)"]
    DEVIG --> STRAT["+EV / Steam / Palpable / RulesProfile Gate"]
    STRAT --> SIZING["0.25x Kelly + 5 EUR Step + Exposure Cap"]
    SIZING --> DEDUPE["Dedupe & Cooldown + Outcome Grouping"]
    DEDUPE --> TG["Telegram Signal Bot (Inline Paper/Real/Skip)"]
    TG -. "async create_task (15s timeout)" .-> TRAP["TrapCheckRunner (Optional CLI)"]
    TRAP -. "edit_message_text + trap_status" .-> TG
    DB --> CLV["CLV Worker (<= 2m Pre-Kickoff)"]
    SCORES["Odds API Scores (daysFrom=3)"] --> SETTLE["Settlement Worker (30m Loop)"]
    DB --> SETTLE
    DB --> AUDIT["Weekly Quant Audit (/audit)"]
```

---

## Key Capabilities

### Deterministic Pricing & Risk Engine (`src/engine/`)
- **Vig Removal (`devig.py`)**: Numerical `brentq` solvers for **Power**, **Shin**, **Multiplicative**, **Additive**, and **`worst_case`** (takes the more conservative lower fair probability between Power and Shin per selection). Blocks markets whose sharp vig exceeds `max_sharp_vig` (default `4%`).
- **Rule-Safe Edge Detection (`strategies.py`)**: Enforces identical `RulesProfile` matching between sharp and soft quotes (`soccer_90m_3way`, `tennis_full_match_void`, `mma_2way_push_on_draw`, `basketball_incl_ot`), filters palpable errors above `max_ev_palpable_error` (`20%`), and detects rapid sharp probability shifts (`detect_steam`).
- **Anti-Limit Sizing & Exposure Caps (`sizing.py`)**: Computes fractional Kelly (`KELLY_FRACTION=0.25`), caps total open risk per canonical event (`MAX_EVENT_EXPOSURE_PCT=0.03`), rounds stakes **down** to `stake_rounding_step_eur` (`5.0 EUR`), and automatically filters out signals whose rounded stake is `0.0 EUR`.
- **CLV & Execution Slippage (`clv.py`)**: Computes exact `placed_odds * closing_fair_prob - 1.0` and `(placed_odds / signal_odds) - 1.0`.

### Market Ingestion & Normalization (`src/ingestion/`)
- **The Odds API v4 (`odds_api.py`)**: Async `httpx` client querying `regions=eu` with tiered kickoff polling (`<2h` -> `15s`, `2–24h` -> `180s`, `>24h` -> `1800s`) and `x-requests-remaining` / `x-requests-used` header monitoring (alerts ops below `15%`).
- **Polymarket CLOB (`polymarket.py`)**: Read-only orderbook client calculating actual **VWAP execution price** for a target EUR stake across multiple book levels, including spread and fee adjustments.
- **Entity Normalization (`normalizer.py`)**: Maps provider team/player names via `entity_aliases` into deterministic `canonical_event_id`s and queues unknown entities for resolution.
- **Scores Ingestion (`scores.py`)**: Fetches completed game scores from `/v4/sports/{sport}/scores?daysFrom=3` with `apiKey` redaction and `httpx`/`httpcore` `INFO` log suppression.

### Persistence, Dedupe & Background Workers (`src/db/`, `src/workers/`)
- **SQLite WAL Persistence (`schema.py`, `repository.py`)**: Async SQLAlchemy 2.0 ORM across `canonical_events`, `entity_aliases`, `odds_snapshots`, `signals` (indexed on `(dedupe_key, sent_at)`), `bets`, and `bookmaker_accounts`.
- **Signal Dedupe & Grouping (`dedupe.py`, `main.py`)**: Suppresses repeat alerts during cooldown unless EV improves by `>= 1.5%`, and consolidates multiple soft bookmakers for the same `(event_id, market, selection)` into a single best-odds Telegram message (`Also @: ...`).
- **CLV Worker (`clv_worker.py`)**: Captures closing sharp snapshots within `<= 2` minutes of kickoff and updates `closing_fair_prob` and `clv_pct` on open `paper`/`live` bets.
- **Settlement Worker (`settlement_worker.py`)**: Runs every 30 minutes in live mode to settle completed `h2h`, `totals`, and `spreads` bets (`won`, `lost`, `pushed`) and compute `pnl_eur`.
- **Weekly Quant Audit (`quant_audit.py`)**: Aggregates 7-day and all-time bet counts, CLV%, realized ROI%, and win rate segmented by sport, league, bookmaker, and EV bucket (`<2.5%`, `2.5-5%`, `5-10%`, `10%+`) with actionable review recommendations.

### Telegram Signal Bot, Ops Alerts & Trap Check (`src/bot/`, `src/agents/`)
- **Non-Blocking Async Lifecycle (`telegram_bot.py`)**: Runs `Application` via `initialize` -> `start` -> `updater.start_polling` alongside background workers (never calls `run_polling()` inside an active event loop).
- **Compact Inline Callbacks**: `[Log Paper Bet]` (`p:<id>`), `[Log Real Bet]` (`r:<id>`), `[Skip]` (`s:<id>`), strictly enforced `<= 64` UTF-8 bytes.
- **Bot Commands**: `/stats`, `/exposure`, `/health`, `/audit`.
- **Ops Alerter (`ops.py`)**: Alerts `TELEGRAM_OPS_CHAT_ID` on feed downtime `> 5 min`, API credits `< 15%`, and repeated exceptions.
- **Async Trap-Check (`trap_check.py`)**: Optional subprocess CLI runner (`TRAP_CHECK_CLI`) with a strict `15s` timeout and Pydantic JSON validation (`risk_level`, `summary <= 180 chars`, `sources`). Falls back cleanly to `unknown` on timeout/failure and updates already-sent Telegram messages in place via `edit_message_text`.

---

## Project Layout

```text
config/
  strategy_config.yaml        # Deterministic strategy thresholds, leagues, bookmakers & commissions
src/
  main.py                     # Async orchestration runner (--dry-run, --once, live loop)
  core/
    config.py                 # Pydantic Settings (.env) + StrategyConfig (YAML) loaders
    models.py                 # Strict Pydantic v2 domain models & StrEnums
  db/
    schema.py                 # SQLAlchemy 2.0 async tables & SQLite WAL setup
    repository.py             # Async CRUD, exposure, signal, CLV, and stats queries
  engine/
    devig.py                  # Power, Shin, Multiplicative, Additive, worst_case devigging
    strategies.py             # +EV calculator, RulesProfile guard, palpable error & steam detector
    sizing.py                 # Fractional Kelly, 5 EUR floor rounding & event exposure cap
    clv.py                    # Closing Line Value & execution slippage math
  ingestion/
    base.py                   # Abstract OddsProvider interface & RulesProfile mapping
    odds_api.py               # Async The Odds API v4 odds client + tiered polling + quota alerts
    scores.py                 # Async The Odds API v4 scores client
    polymarket.py             # Read-only Polymarket CLOB orderbook VWAP client
    normalizer.py             # Entity alias resolution & unresolved entity queue
  workers/
    dedupe.py                 # Signal deduplication key & cooldown/EV-improvement rules
    clv_worker.py             # Pre-kickoff closing-line capture worker
    settlement_worker.py      # Automated h2h/totals/spreads bet settlement worker
    quant_audit.py            # Weekly & all-time segmented quant audit report generator
  bot/
    telegram_bot.py           # Async Telegram signal bot, inline bet logging & commands
    ops.py                    # Operational alerts to TELEGRAM_OPS_CHAT_ID
  agents/
    trap_check.py             # Optional non-blocking CLI trap-check runner & Telegram formatter
tests/
  test_foundation.py          # Config, models & SQLite WAL schema tests
  test_engine.py              # Devig, +EV, steam, sizing & CLV unit tests
  test_ingestion.py           # MockTransport Odds API, Polymarket VWAP & normalizer tests
  test_workers.py             # Repository CRUD, dedupe & CLV worker tests
  test_bot.py                 # Telegram bot, callback limits, commands & OpsAlerter tests
  test_agents.py              # TrapCheckRunner JSON, timeout & fallback tests
  test_settlement.py          # Scores client & h2h/totals/spreads settlement tests
  test_quant_audit.py         # Weekly quant audit segmentation & recommendation tests
  test_integration.py         # End-to-end pipeline, grouping, commission, trap-check & CLI tests
```

---

## Quickstart

### 1. Prerequisites & Installation
Requires Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your API credentials:

```sh
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `ODDS_API_KEY` | `""` | The Odds API v4 key (required outside `--dry-run`) |
| `TELEGRAM_BOT_TOKEN` | `""` | Telegram BotFather token for signal delivery & commands |
| `TELEGRAM_CHAT_ID` | `""` | Target Telegram chat/channel ID for betting signals |
| `TELEGRAM_OPS_CHAT_ID` | `""` | Separate Telegram chat ID for ops alerts (`<15%` quota, feed down, errors) |
| `DB_PATH` | `data/betting.db` | SQLite WAL database path |
| `BANKROLL_EUR` | `1000` | Total bankroll in EUR used for Kelly sizing |
| `KELLY_FRACTION` | `0.25` | Fractional Kelly multiplier (`(0, 1]`) |
| `MAX_EVENT_EXPOSURE_PCT` | `0.03` | Maximum open bankroll fraction per canonical event (`3%`) |
| `MIN_EV_PCT` | `0.025` | Minimum EV threshold (`2.5%`) |
| `TRAP_CHECK_CLI` | *(optional)* | Optional CLI command (e.g. `my-agent --json`) for async pre-bet trap checks |

### 3. Strategy Configuration (`config/strategy_config.yaml`)
Key deterministic strategy settings:
- `devig_method`: `"worst_case"` (`power`, `shin`, `worst_case`, `multiplicative`, `additive`)
- `max_sharp_vig`: `0.04` (blocks sharp markets above `4%` vig)
- `max_ev_palpable_error`: `0.20` (filters unrealistic edges above `20%`)
- `stake_rounding_step_eur`: `5.0` (rounds Kelly stakes down to `5 EUR` increments)
- `allowed_leagues`: `soccer_epl`, `soccer_uefa_champs_league`, `mma_mixed_martial_arts`, `basketball_nba`, `basketball_euroleague`
- `sharp_books`: `["pinnacle"]`
- `allowed_soft_bookmakers`: `[]` (empty = allow all soft bookmakers; set e.g. `[coolbet, nordicbet, unibet_eu, betsson, matchbook, marathonbet]` to exclude region-locked books)
- `exchange_commission_pct`: `{matchbook: 0.02, betfair_ex_eu: 0.05}` (applies `1 + (odds - 1) * (1 - commission)` before +EV evaluation)

### 4. Run Modes

**Dry-run (no API keys or network required; uses deterministic mock odds + in-memory SQLite):**
```sh
uv run python -m src.main --dry-run
```

**Single live smoke-test cycle (uses `.env` keys, fetches odds once, sends signals, and exits):**
```sh
uv run python -m src.main --once
```

**Continuous live runner (ingestion + Telegram polling + CLV capture + 30m settlement):**
```sh
uv run python -m src.main
```

---

## Telegram Commands & Signal Format

Every +EV alert consolidates matching bookmakers for the same `(event, market, selection)` into one message:

```text
[EV] Signal
Event: soccer_epl:2026-12-26:arsenal_vs_chelsea
League: soccer_epl
Market: h2h
Selection: Arsenal
Rules: soccer_90m_3way
Bookmaker: matchbook @ 3.303
Sharp: pinnacle (vig: 3.05%)
Fair Odds: 2.900 (34.5%)
EV: +13.90%
Recommended Stake: 20.00 EUR
Also @: coolbet 3.25 (+12.1%), nordicbet 3.15 (+8.6%)

🟢 Trap check (low): Full squad fit; no late rotation expected.
```

Available commands in Telegram:
- `/stats` — Total bets, average CLV%, Paper vs Real ROI, top leagues
- `/exposure` — Active open stake per event
- `/health` — Latest feed heartbeat age and remaining Odds API quota
- `/audit` — 7-day & all-time quant audit segmented by sport, league, bookmaker, and EV bucket

---

## Development & Verification

All code follows strict Python 3.12+ typing, Pydantic v2 contracts, and `ruff` rules (`E`, `F`, `I`, `UP`, `B`, `line-length = 100`). Run before every commit:

```sh
uv run ruff format .
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Current test suite status: **117 passed** across unit and end-to-end integration tests.
