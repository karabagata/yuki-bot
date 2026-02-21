# botChess — Claude Context

## What This Project Is

A Lichess chess bot built in Python. It evolves in three phases:
- **Phase 1 (current):** Random legal moves, fully integrated with Lichess
- **Phase 2:** Minimax + alpha-beta pruning with hand-crafted evaluation
- **Phase 3:** Neural network position evaluation

Each phase is a fully deployable bot. No phase is left half-done.

---

## Project Structure

```
botChess/
├── bot.py                    # Entry point — main game loop, wires all layers
├── chess_engine/
│   ├── board.py              # ChessBoard: wraps python-chess Board
│   └── move_selector.py      # Move selection — THE file that changes per phase
├── lichess/
│   ├── client.py             # LichessClient: submit moves, accept/decline challenges
│   └── stream.py             # parse_game_state(): parse Lichess event stream dicts
├── config.py                 # LICHESS_TOKEN, BOT_USERNAME, ACCEPTED_TIME_CONTROLS
├── requirements.txt
└── docs/plans/               # Design docs and implementation plans
```

### Layer Responsibilities

- `chess_engine/board.py` — board state, legal move generation, UCI move application
- `chess_engine/move_selector.py` — given a board, return a UCI move string. **This is the only file that changes when upgrading engine strength.**
- `lichess/client.py` — thin wrapper around `berserk` API calls
- `lichess/stream.py` — pure functions that parse raw Lichess event dicts
- `bot.py` — event loop: streams challenges + game events, calls all layers

---

## Tech Stack

- **Python 3.11+** with a `venv` at `venv/`
- **`python-chess`** — board representation, legal move generation, UCI/FEN parsing
- **`berserk`** — Lichess API client (auth, REST calls, streaming)
- **`pytest`** — test runner

---

## Running the Project

```bash
source venv/bin/activate
python bot.py          # Run the bot (requires config.py filled in)
pytest tests/ -v       # Run all tests
```

---

## Testing Conventions

- **All modules except `bot.py` are unit tested.** `bot.py` is the integration layer and is tested manually against Lichess.
- **Lichess API calls are always mocked** using `unittest.mock.MagicMock` — never make real API calls in tests.
- Tests live in `tests/` and mirror the source structure: `tests/test_board.py`, `tests/test_client.py`, etc.
- **TDD discipline:** write the failing test first, then implement.

---

## Key Conventions

- All moves are in **UCI notation** (e.g. `e2e4`, `g1f3`) throughout the codebase — never SAN.
- `ChessBoard` is the only place `python-chess` internals are used. All other modules talk to `ChessBoard`, not `chess.Board` directly.
- `move_selector.py` classes expose a single method: `select(board: ChessBoard) -> str`.
- `config.py` contains secrets — **never commit real tokens**. Keep the file with empty string defaults.

---

## Lichess Integration Notes

- The bot account must be **upgraded to bot status** before `bot.py` will work:
  ```bash
  curl -X POST https://lichess.org/api/bot/account/upgrade \
    -H "Authorization: Bearer YOUR_TOKEN"
  ```
- Lichess game events carry a `"moves"` field: a space-separated string of all UCI moves played so far (e.g. `"e2e4 e7e5 g1f3"`). The bot replays these on a fresh board each turn to reconstruct state.
- Whose turn it is: `len(moves) % 2 == 0` → white to move.

---

## Design Docs

- `docs/plans/2026-02-21-chess-bot-design.md` — overall architecture and phase roadmap
- `docs/plans/2026-02-21-chess-bot-phase1.md` — step-by-step Phase 1 implementation plan
