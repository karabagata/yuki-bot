# Chess Bot Design

**Date:** 2026-02-21
**Language:** Python
**Platform:** Lichess

---

## Overview

A Lichess chess bot built in Python using a layered architecture. The bot starts by making random legal moves and evolves through classical evaluation toward a neural network engine. Each phase produces a fully functional, deployable bot.

---

## Project Structure

```
botChess/
├── bot.py                  # Entry point — main game loop
├── chess_engine/
│   ├── __init__.py
│   ├── board.py            # Board state wrapper around python-chess
│   └── move_selector.py    # Move selection logic (random now, NN later)
├── lichess/
│   ├── __init__.py
│   ├── client.py           # Lichess API calls (accept challenges, submit moves)
│   └── stream.py           # Game event stream handler (reads opponent moves)
├── config.py               # API token, bot username, time controls
├── requirements.txt
└── docs/
    └── plans/
```

### Layer Responsibilities

- `stream.py` — receives game events from Lichess (game started, opponent moved, game ended)
- `bot.py` — main loop wiring all layers together
- `move_selector.py` — selects a move given a board state (the only file that changes across phases)
- `client.py` — submits moves and handles API calls to Lichess

---

## Implementation Phases

### Phase 1 — Random Bot + Lichess Integration
- Use `python-chess` to represent the board and generate all legal moves
- Pick a move at random from the legal move list
- Connect to Lichess via `berserk` API client using a bot account token
- Stream game events and respond to opponent moves in real time
- Accept incoming challenges automatically
- **Goal:** A fully functional bot that plays on Lichess

### Phase 2 — Classical Evaluation
- Add piece-value material evaluation (pawn=1, knight=3, bishop=3, rook=5, queen=9)
- Implement minimax search with alpha-beta pruning (depth 3-4)
- Expected strength: ~800-1000 Elo
- **Goal:** A bot that plays recognizably reasonable chess

### Phase 3 — Neural Network Engine
- Replace hand-crafted evaluation in `move_selector.py` with NN inference
- Explore policy network (move selection) and/or value network (position evaluation)
- Train or fine-tune on game data
- **Goal:** A bot that learns from data rather than rules

---

## Lichess Integration

- **Account type:** Dedicated bot account (regular account upgraded to bot status via API)
- **Auth:** Personal API token with bot-level permissions
- **Event stream:** `GET /api/stream/event` — receives challenges and game starts
- **Game stream:** `GET /api/bot/game/stream/{gameId}` — delivers opponent moves in real time
- **Move submission:** `POST /api/bot/game/{gameId}/move/{move}` — UCI notation (e.g. `e2e4`)

---

## Dependencies

```
python-chess    # Board representation, legal move generation, UCI/SAN parsing
berserk         # Python client for the Lichess API (auth + streaming)
```

---

## Configuration (`config.py`)

```python
LICHESS_TOKEN = "your_token_here"   # From lichess.org/account/oauth/token
BOT_USERNAME  = "your_bot_name"
TIME_CONTROLS = ["bullet", "blitz", "rapid"]  # Which challenges to accept
```

---

## Notes

- Lichess account setup (bot account creation, token generation) to be covered before Phase 1 deployment
- Each phase is independently deployable — no phase is left half-done
