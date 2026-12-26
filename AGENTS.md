# AGENTS.md — Puhvet Project Guide

Authoritative engineering guide for AI agents and `/swarm` workers operating in this repository.

## 1. Architecture Rules

- **100% Deterministic Core**: All math, devigging, +EV calculations, Kelly sizing, exposure/cooldown checks, and signal generation MUST be 100% deterministic Python code. **Zero LLMs** are permitted anywhere in the calculation or signal-generation layer.
- **Data & Config Contracts**: Use Pydantic v2 (`BaseModel`, `pydantic-settings`) for all data contracts and configuration. Keep pure data models (`src/core/models.py`) separate from configuration loading (`src/core/config.py`) and persistence (`src/db/`).
- **Package Layout**: Code lives under `src/` (imported as `src.<module>`), configuration under `config/`, and tests under `tests/`.
- **Environment**: Python `>=3.12` via `.venv` (`uv`). Never hardcode secrets or environment-specific paths.

## 2. Code Quality Standards

- **Strict Typing**: Use strict Python 3.12+ type hints on all functions, methods, and attributes (`str | None`, `StrEnum`, `datetime.UTC`, etc.).
- **Clean Module Boundaries**: Respect file ownership and keep modules focused with clear responsibilities.
- **Zero Code Duplication**: Extract shared helpers instead of duplicating logic across modules or tests.
- **Linting & Formatting**: Follow `ruff` configuration in `pyproject.toml` (`target-version = "py312"`, `line-length = 100`, rules `E`, `F`, `I`, `UP`, `B` — sorted imports, modern Python syntax).

## 3. Git & Push Rules

- **Conventional Commits**: Strictly use Conventional Commits for all commit messages:
  - `feat(scope): ...`
  - `fix(scope): ...`
  - `test(scope): ...`
  - `chore(scope): ...`
- **`/swarm` Worker Restriction**: In `/swarm` mode, sub-agents/workers **MUST NOT** run `git add`, `git commit`, or `git push`. Only the coordinator stages, commits, and pushes after integration and verification.
- **Mandatory Pre-Commit Checks**: Before EVERY commit, both `.venv/bin/ruff check .` and `.venv/bin/pytest -q` must pass with **0 errors**.
- **Strictly Forbidden**:
  - `git push --force`
  - `--no-verify`
  - Committing any secret keys, API tokens, `.env`, `.env.*` (other than `.env.example`), or `*.db` / `*.sqlite*` database files.
