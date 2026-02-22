# AGENTS.md

Repository guide for future coding agents and contributors.

## 1) Project Purpose

This repo builds a Lichess chess bot in phases:

1. Phase 1: random legal moves (current playable baseline)
2. Phase 2: classical search/eval improvements
3. Phase 3: neural value network + search

Design intent and ML direction live in:

- `docs/model-architecture.md`
- `docs/plans/2026-02-21-chess-bot-design.md`
- `docs/plans/2026-02-21-chess-bot-phase1.md`
- `CLAUDE.md`

## 2) Core Architecture Boundaries

These boundaries are intentional and should be preserved:

- `chess_engine/board.py`
  - Owns board state and legal-move mechanics.
  - Wraps `python-chess` details.
- `chess_engine/move_selector.py`
  - Owns move choice policy.
  - This is the primary place to evolve engine strength.
- `lichess/client.py`
  - Thin API adapter over Lichess calls.
- `lichess/stream.py`
  - Pure parsing/translation of Lichess stream events.
- `bot.py`
  - Integration loop wiring everything together.

Rule: keep move notation in UCI across code paths.

## 3) Current Data and EDA Setup

Current EDA pipelines are game-level only (no tensor generation yet):

- PGN local files -> `data/eda/games.csv`
  - Script: `scripts/extract_eda_games.py`
- Hugging Face dataset (`angeluriot/chess_games`) -> `data/eda/games_hf.csv`
  - Script: `scripts/extract_eda_games_hf.py`

Notebooks:

- `notebooks/eda_games.ipynb` for local PGN EDA
- `notebooks/eda_games_hf.ipynb` for HF EDA

### 3.1 PGN extractor behavior

`scripts/extract_eda_games.py` defaults:

- `--mode append` (safe default)
- skips already ingested files by `source_file`
- supports `--resume-existing-files` for partial-file continuation
- logs each file checked and when switching files

Use `--mode replace` only when a full rebuild is intentional.

### 3.2 HF extractor behavior

`scripts/extract_eda_games_hf.py` defaults:

- streams dataset (`streaming=True`)
- writes output in overwrite mode (`games_hf.csv` rebuilt each run)
- supports filters:
  - `--sources`
  - `--min-elo`
  - `--min-year`, `--max-year`
  - `--max-games`

## 4) Environment and Dependencies

Primary Python deps are in `requirements.txt`.

For notebook work:

- activate env (`venv/` or `.yukienv/`)
- install kernel (`ipykernel`) if needed
- choose the right kernel in notebook UI

If using HF datasets at scale, authenticated access is recommended:

- export `HF_TOKEN` in shell environment
- optional: `hf auth login --token "$HF_TOKEN"`

Important `.env` format for `source .env`:

- correct: `KEY="value"`
- incorrect: `KEY = "value"` (spaces break shell export)

## 5) Security and Secrets

Never commit real tokens or credentials.

- `.env` is local-only and should stay ignored.
- `config.py` should contain placeholders, not production secrets.

If a token is accidentally exposed in logs or commits, rotate it.

## 6) Testing Expectations

Run unit tests before finalizing logic changes:

```bash
pytest tests/ -v
```

Testing convention:

- mock all external Lichess API calls in unit tests
- keep parser/transform functions pure and unit-testable
- `bot.py` is integration-heavy and typically verified manually

## 7) Coding Standards

- Keep modules focused; avoid cross-layer leakage.
- Prefer small pure functions for parsing/transforms.
- Preserve UCI as canonical move format.
- Do not silently change CSV schema unless notebook/script users are updated.
- For large data workflows, use streaming/chunked processing, not full-memory loads.

When changing extractor schema:

1. update script field list
2. update notebook cells that consume those fields
3. mention migration impact in commit/PR notes

## 8) ML Data Policy (Current vs Future)

Current work is EDA-first and game-level.

When moving to training data:

- target value-network labels from game outcomes (`1.0/0.5/0.0`)
- positions derived from replaying UCI moves
- sample positions per game (for example every 5th ply) to reduce correlation
- keep separation between:
  - game-level metadata tables for EDA
  - position-level arrays/tensors for model training

Planned architecture details are in `docs/model-architecture.md`.

## 9) Operational Guidelines for Large Runs

For long extraction jobs:

- keep progress logging on
- avoid notebook-first extraction for multi-GB inputs
- prefer scripts for reproducibility
- checkpoint outputs in `data/eda/`

Recommended habit:

1. run extractor script
2. sanity-check row counts and date ranges
3. run notebook EDA
4. decide filtering policy changes based on observed distributions

## 10) Definition of Done (Typical Change)

A task is generally complete when:

1. code is implemented in the correct layer
2. tests or static validation pass
3. docs/notebooks/scripts affected by schema changes are updated
4. no secrets are introduced
5. commands to reproduce were provided

## 11) Quick Command Reference

Run bot:

```bash
python bot.py
```

Run tests:

```bash
pytest tests/ -v
```

Build/append PGN EDA table:

```bash
python scripts/extract_eda_games.py
```

Force PGN rebuild:

```bash
python scripts/extract_eda_games.py --mode replace
```

Build HF EDA table:

```bash
python scripts/extract_eda_games_hf.py
```

Filtered HF extraction example:

```bash
python scripts/extract_eda_games_hf.py \
  --sources "Lichess Elite Database,Masters Database" \
  --min-elo 2000 \
  --min-year 2020 \
  --max-year 2025
```

## 12) Preferred Next Work Items

1. EDA quality report notebook sections (data quality checks + conclusions).
2. Unified schema adapter between local PGN and HF datasets.
3. Position-level dataset builder script aligned with `docs/model-architecture.md`.
4. Initial value-network training baseline with reproducible config and metrics logging.
