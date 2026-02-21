# Chess Bot Phase 1 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Python chess bot that makes random legal moves and plays live games on Lichess.

**Architecture:** Layered modules — `chess_engine/` wraps python-chess for board logic and move selection, `lichess/` handles API auth and game event streaming, and `bot.py` wires them together in a main loop. Move selection is isolated in `move_selector.py` so it can be swapped out in later phases.

**Tech Stack:** Python 3.11+, `python-chess` (board/move generation), `berserk` (Lichess API client)

---

### Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Create: `chess_engine/__init__.py`
- Create: `chess_engine/board.py`
- Create: `chess_engine/move_selector.py`
- Create: `lichess/__init__.py`
- Create: `lichess/client.py`
- Create: `lichess/stream.py`
- Create: `bot.py`
- Create: `tests/__init__.py`

**Step 1: Create the virtual environment and install dependencies**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Step 2: Create `requirements.txt`**

```
python-chess==1.999
berserk==0.13.1
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: both packages install without error.

**Step 4: Create `config.py`**

```python
LICHESS_TOKEN = ""          # Fill in before running the bot
BOT_USERNAME = ""           # Fill in before running the bot
ACCEPTED_TIME_CONTROLS = ["bullet", "blitz", "rapid"]
```

**Step 5: Create empty `__init__.py` files**

```bash
mkdir -p chess_engine lichess tests
touch chess_engine/__init__.py lichess/__init__.py tests/__init__.py
```

**Step 6: Commit scaffold**

```bash
git add .
git commit -m "chore: scaffold project structure and install dependencies"
```

---

### Task 2: Board Wrapper

**Files:**
- Create: `chess_engine/board.py`
- Create: `tests/test_board.py`

**Step 1: Write the failing test**

```python
# tests/test_board.py
import chess
from chess_engine.board import ChessBoard

def test_new_board_is_not_game_over():
    board = ChessBoard()
    assert not board.is_game_over()

def test_new_board_has_legal_moves():
    board = ChessBoard()
    assert len(board.legal_moves()) > 0

def test_push_move_updates_board():
    board = ChessBoard()
    board.push_uci("e2e4")
    assert board.fen() != chess.STARTING_FEN

def test_push_move_returns_new_turn():
    board = ChessBoard()
    board.push_uci("e2e4")
    # After white moves, it's black's turn
    assert board.turn() == "black"
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_board.py -v
```

Expected: `ModuleNotFoundError: No module named 'chess_engine.board'`

**Step 3: Implement `chess_engine/board.py`**

```python
import chess

class ChessBoard:
    def __init__(self, fen: str = chess.STARTING_FEN):
        self._board = chess.Board(fen)

    def is_game_over(self) -> bool:
        return self._board.is_game_over()

    def legal_moves(self) -> list[str]:
        return [move.uci() for move in self._board.legal_moves]

    def push_uci(self, uci: str) -> None:
        self._board.push_uci(uci)

    def fen(self) -> str:
        return self._board.fen()

    def turn(self) -> str:
        return "white" if self._board.turn == chess.WHITE else "black"
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_board.py -v
```

Expected: 4 tests PASS.

**Step 5: Commit**

```bash
git add chess_engine/board.py tests/test_board.py
git commit -m "feat: add ChessBoard wrapper around python-chess"
```

---

### Task 3: Random Move Selector

**Files:**
- Create: `chess_engine/move_selector.py`
- Create: `tests/test_move_selector.py`

**Step 1: Write the failing test**

```python
# tests/test_move_selector.py
from chess_engine.board import ChessBoard
from chess_engine.move_selector import RandomMoveSelector

def test_returns_a_legal_move():
    board = ChessBoard()
    selector = RandomMoveSelector()
    move = selector.select(board)
    assert move in board.legal_moves()

def test_returns_different_moves_over_time():
    board = ChessBoard()
    selector = RandomMoveSelector()
    moves = {selector.select(board) for _ in range(30)}
    # With 20 legal moves at start, 30 samples should yield > 1 unique move
    assert len(moves) > 1
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_move_selector.py -v
```

Expected: `ModuleNotFoundError: No module named 'chess_engine.move_selector'`

**Step 3: Implement `chess_engine/move_selector.py`**

```python
import random
from chess_engine.board import ChessBoard

class RandomMoveSelector:
    def select(self, board: ChessBoard) -> str:
        return random.choice(board.legal_moves())
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_move_selector.py -v
```

Expected: 2 tests PASS.

**Step 5: Commit**

```bash
git add chess_engine/move_selector.py tests/test_move_selector.py
git commit -m "feat: add RandomMoveSelector"
```

---

### Task 4: Lichess API Client

> **Note:** This task requires a real Lichess bot token in `config.py`. If you don't have one yet, fill in the token before running the integration. Unit tests here mock the API so no token is needed to run tests.

**Files:**
- Create: `lichess/client.py`
- Create: `tests/test_client.py`

**Step 1: Write the failing test**

```python
# tests/test_client.py
from unittest.mock import MagicMock, patch
from lichess.client import LichessClient

def test_submit_move_calls_correct_endpoint():
    mock_session = MagicMock()
    client = LichessClient(session=mock_session)
    client.submit_move("gameId123", "e2e4")
    mock_session.bots.make_move.assert_called_once_with("gameId123", "e2e4")

def test_accept_challenge_calls_correct_endpoint():
    mock_session = MagicMock()
    client = LichessClient(session=mock_session)
    client.accept_challenge("challengeId456")
    mock_session.challenges.accept.assert_called_once_with("challengeId456")
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_client.py -v
```

Expected: `ModuleNotFoundError: No module named 'lichess.client'`

**Step 3: Implement `lichess/client.py`**

```python
import berserk

class LichessClient:
    def __init__(self, session=None, token: str = None):
        if session:
            self._session = session
        else:
            self._session = berserk.Client(berserk.TokenSession(token))

    def submit_move(self, game_id: str, move: str) -> None:
        self._session.bots.make_move(game_id, move)

    def accept_challenge(self, challenge_id: str) -> None:
        self._session.challenges.accept(challenge_id)

    def decline_challenge(self, challenge_id: str) -> None:
        self._session.challenges.decline(challenge_id)
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_client.py -v
```

Expected: 2 tests PASS.

**Step 5: Commit**

```bash
git add lichess/client.py tests/test_client.py
git commit -m "feat: add LichessClient for API interactions"
```

---

### Task 5: Game Event Stream Handler

**Files:**
- Create: `lichess/stream.py`
- Create: `tests/test_stream.py`

**Step 1: Write the failing test**

```python
# tests/test_stream.py
from lichess.stream import parse_game_state

def test_parse_opponent_move_from_game_state():
    # Lichess sends game state events with a "moves" string of space-separated UCI moves
    event = {"type": "gameState", "moves": "e2e4 e7e5"}
    last_move = parse_game_state(event)
    assert last_move == "e7e5"

def test_parse_first_move_state():
    event = {"type": "gameState", "moves": "e2e4"}
    last_move = parse_game_state(event)
    assert last_move == "e2e4"

def test_parse_empty_moves_returns_none():
    event = {"type": "gameState", "moves": ""}
    last_move = parse_game_state(event)
    assert last_move is None
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_stream.py -v
```

Expected: `ModuleNotFoundError: No module named 'lichess.stream'`

**Step 3: Implement `lichess/stream.py`**

```python
def parse_game_state(event: dict) -> str | None:
    moves = event.get("moves", "").strip()
    if not moves:
        return None
    return moves.split()[-1]
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_stream.py -v
```

Expected: 3 tests PASS.

**Step 5: Commit**

```bash
git add lichess/stream.py tests/test_stream.py
git commit -m "feat: add game state stream parser"
```

---

### Task 6: Main Bot Loop

> **Note:** `bot.py` orchestrates all layers and talks to the live Lichess API. It is not unit tested — run it manually against Lichess once the token and bot account are configured.

**Files:**
- Create: `bot.py`

**Step 1: Implement `bot.py`**

```python
import berserk
import config
from chess_engine.board import ChessBoard
from chess_engine.move_selector import RandomMoveSelector
from lichess.client import LichessClient
from lichess.stream import parse_game_state

ACCEPTED_SPEEDS = set(config.ACCEPTED_TIME_CONTROLS)

def handle_game(client: LichessClient, game_id: str, bot_color: str, session):
    board = ChessBoard()
    selector = RandomMoveSelector()

    print(f"[Game {game_id}] Starting as {bot_color}")

    for event in session.bots.stream_game_state(game_id):
        event_type = event.get("type")

        if event_type == "gameFull":
            # Initial event contains full game info + current state
            state = event.get("state", {})
        elif event_type == "gameState":
            state = event
        elif event_type == "gameFinish":
            print(f"[Game {game_id}] Game over.")
            break
        else:
            continue

        if state.get("status") not in ("started", "created"):
            print(f"[Game {game_id}] Game ended with status: {state.get('status')}")
            break

        moves = state.get("moves", "").split()
        # Determine whose turn it is based on move count parity
        is_white_turn = len(moves) % 2 == 0
        is_bot_turn = (bot_color == "white" and is_white_turn) or \
                      (bot_color == "black" and not is_white_turn)

        if not is_bot_turn:
            continue

        # Replay all moves to get current board state
        board = ChessBoard()
        for move in moves:
            board.push_uci(move)

        if board.is_game_over():
            break

        chosen = selector.select(board)
        print(f"[Game {game_id}] Playing move: {chosen}")
        client.submit_move(game_id, chosen)


def main():
    token_session = berserk.TokenSession(config.LICHESS_TOKEN)
    raw_session = berserk.Client(token_session)
    client = LichessClient(session=raw_session)

    print(f"Bot started. Listening for events as {config.BOT_USERNAME}...")

    for event in raw_session.bots.stream_incoming_events():
        event_type = event.get("type")

        if event_type == "challenge":
            challenge = event["challenge"]
            challenge_id = challenge["id"]
            speed = challenge.get("speed", "")

            if speed in ACCEPTED_SPEEDS:
                print(f"Accepting challenge {challenge_id} ({speed})")
                client.accept_challenge(challenge_id)
            else:
                print(f"Declining challenge {challenge_id} ({speed} not accepted)")
                client.decline_challenge(challenge_id)

        elif event_type == "gameStart":
            game = event["game"]
            game_id = game["id"]
            bot_color = "white" if game.get("color") == "white" else "black"
            # Handle each game in the same thread (sufficient for low challenge volume)
            handle_game(client, game_id, bot_color, raw_session)


if __name__ == "__main__":
    main()
```

**Step 2: Run all tests to confirm nothing is broken**

```bash
pytest tests/ -v
```

Expected: all tests PASS.

**Step 3: Commit**

```bash
git add bot.py
git commit -m "feat: add main bot loop with challenge acceptance and game handling"
```

---

### Task 7: Manual Integration Test Against Lichess

> **Prerequisites:** You must complete Lichess account setup before this task:
> 1. Create a new Lichess account for the bot
> 2. Go to `lichess.org/account/oauth/token` → create token with `bot:play` scope
> 3. Upgrade the account to bot status: `curl -X POST https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer YOUR_TOKEN"`
> 4. Fill in `config.py` with your token and username

**Step 1: Run the bot**

```bash
source venv/bin/activate
python bot.py
```

Expected output:
```
Bot started. Listening for events as <your_bot_username>...
```

**Step 2: Send a challenge from another Lichess account**

Go to `lichess.org/@/<your_bot_username>` and challenge it to a game (blitz or rapid).

Expected output in terminal:
```
Accepting challenge <id> (blitz)
[Game <id>] Starting as white
[Game <id>] Playing move: e2e4
...
```

**Step 3: Verify the bot plays the full game without crashing**

The bot should respond to every move until the game ends.

**Step 4: Final commit**

```bash
git add .
git commit -m "feat: Phase 1 complete — random bot playing on Lichess"
```

---

## Running All Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

Expected: 9 tests, all PASS.
