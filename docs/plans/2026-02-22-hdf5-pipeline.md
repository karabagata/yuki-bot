# HDF5 Data Pipeline Implementation Plan

> **For Claude:** Use `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** Build the data pipeline that converts the HuggingFace chess game dataset into an HDF5 training file ready for model training on Colab.

**Architecture:** Three layered components — `chess_engine/encoder.py` encodes board positions to tensors, `nn_engine/hdf5_writer.py` handles incremental HDF5 writes, and `scripts/build_training_data.py` streams the HF dataset and wires them together.

**Tech Stack:** Python 3.11+, `python-chess` (board replay), `numpy` (tensor encoding), `h5py` (HDF5 writes), `datasets` (HF streaming)

---

### Task 1: Board Encoder

**Files:**
- Create: `chess_engine/encoder.py`
- Create: `tests/test_encoder.py`

**Step 1: Write the failing tests**

```python
# tests/test_encoder.py
import numpy as np
import chess
from chess_engine.board import ChessBoard
from chess_engine.encoder import encode

def test_encode_returns_correct_shape():
    board = ChessBoard()
    result = encode(board)
    assert result.shape == (18, 8, 8)

def test_encode_returns_uint8():
    board = ChessBoard()
    result = encode(board)
    assert result.dtype == np.uint8

def test_encode_values_are_binary():
    board = ChessBoard()
    result = encode(board)
    assert set(result.flatten().tolist()).issubset({0, 1})

def test_white_pieces_on_starting_position():
    board = ChessBoard()
    result = encode(board)
    # Plane 0 = white pawns: rank 2 (index 1) should be all 1s
    assert result[0, 1, :].sum() == 8   # 8 white pawns on rank 2
    assert result[0, 6, :].sum() == 0   # no white pawns on rank 7

def test_black_pieces_on_starting_position():
    board = ChessBoard()
    result = encode(board)
    # Plane 6 = black pawns: rank 7 (index 6) should be all 1s
    assert result[6, 6, :].sum() == 8   # 8 black pawns on rank 7
    assert result[6, 1, :].sum() == 0   # no black pawns on rank 2

def test_side_to_move_plane_white():
    board = ChessBoard()
    result = encode(board)
    # Plane 12: all 1s when white to move
    assert result[12].sum() == 64

def test_side_to_move_plane_black():
    board = ChessBoard()
    board.push_uci("e2e4")
    result = encode(board)
    # Plane 12: all 0s when black to move
    assert result[12].sum() == 0

def test_castling_rights_starting_position():
    board = ChessBoard()
    result = encode(board)
    # All four castling rights available at start
    assert result[13].sum() == 64  # white kingside
    assert result[14].sum() == 64  # white queenside
    assert result[15].sum() == 64  # black kingside
    assert result[16].sum() == 64  # black queenside

def test_en_passant_plane_empty_at_start():
    board = ChessBoard()
    result = encode(board)
    assert result[17].sum() == 0

def test_en_passant_plane_set_after_double_push():
    board = ChessBoard()
    board.push_uci("e2e4")   # white double pawn push — sets ep square e3
    result = encode(board)
    assert result[17].sum() == 1  # exactly one square marked
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_encoder.py -v
```

Expected: `ModuleNotFoundError: No module named 'chess_engine.encoder'`

**Step 3: Implement `chess_engine/encoder.py`**

```python
import numpy as np
import chess
from chess_engine.board import ChessBoard

# Piece type order: pawn, knight, bishop, rook, queen, king
_PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                chess.ROOK, chess.QUEEN, chess.KING]

def encode(board: ChessBoard) -> np.ndarray:
    """Encode a board position as an (18, 8, 8) uint8 tensor.

    Planes 0–5:   White pieces (pawn, knight, bishop, rook, queen, king)
    Planes 6–11:  Black pieces (pawn, knight, bishop, rook, queen, king)
    Plane 12:     Side to move — all 1 if white to move, all 0 if black
    Planes 13–16: Castling rights (WK, WQ, BK, BQ)
    Plane 17:     En passant target square
    """
    b = board._board
    result = np.zeros((18, 8, 8), dtype=np.uint8)

    for i, piece_type in enumerate(_PIECE_TYPES):
        for sq in b.pieces(piece_type, chess.WHITE):
            rank, file = divmod(sq, 8)
            result[i, rank, file] = 1
        for sq in b.pieces(piece_type, chess.BLACK):
            rank, file = divmod(sq, 8)
            result[i + 6, rank, file] = 1

    if b.turn == chess.WHITE:
        result[12] = 1

    if b.has_kingside_castling_rights(chess.WHITE):
        result[13] = 1
    if b.has_queenside_castling_rights(chess.WHITE):
        result[14] = 1
    if b.has_kingside_castling_rights(chess.BLACK):
        result[15] = 1
    if b.has_queenside_castling_rights(chess.BLACK):
        result[16] = 1

    if b.ep_square is not None:
        rank, file = divmod(b.ep_square, 8)
        result[17, rank, file] = 1

    return result
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_encoder.py -v
```

Expected: 10 tests PASS.

**Step 5: Commit**

```bash
git add chess_engine/encoder.py tests/test_encoder.py
git commit -m "feat: add board position encoder — (18, 8, 8) uint8 tensor"
```

---

### Task 2: HDF5 Writer Utility

**Files:**
- Create: `nn_engine/__init__.py`
- Create: `nn_engine/hdf5_writer.py`
- Create: `tests/test_hdf5_writer.py`

**Step 1: Write the failing tests**

```python
# tests/test_hdf5_writer.py
import numpy as np
import h5py
import pytest
from pathlib import Path
from nn_engine.hdf5_writer import HDF5Writer

@pytest.fixture
def tmp_h5(tmp_path):
    return tmp_path / "test.h5"

def test_creates_file(tmp_h5):
    with HDF5Writer(tmp_h5):
        pass
    assert tmp_h5.exists()

def test_append_single_batch(tmp_h5):
    X = np.zeros((10, 18, 8, 8), dtype=np.uint8)
    y = np.ones(10, dtype=np.float32) * 0.5
    with HDF5Writer(tmp_h5) as writer:
        writer.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        assert f["X"].shape == (10, 18, 8, 8)
        assert f["y"].shape == (10,)

def test_append_multiple_batches(tmp_h5):
    X = np.zeros((10, 18, 8, 8), dtype=np.uint8)
    y = np.zeros(10, dtype=np.float32)
    with HDF5Writer(tmp_h5) as writer:
        writer.append(X, y)
        writer.append(X, y)
        writer.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        assert f["X"].shape == (30, 18, 8, 8)
        assert f["y"].shape == (30,)

def test_correct_dtypes(tmp_h5):
    X = np.zeros((5, 18, 8, 8), dtype=np.uint8)
    y = np.array([1.0, 0.0, 0.5, 1.0, 0.0], dtype=np.float32)
    with HDF5Writer(tmp_h5) as writer:
        writer.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        assert f["X"].dtype == np.uint8
        assert f["y"].dtype == np.float32

def test_values_preserved(tmp_h5):
    X = np.random.randint(0, 2, (5, 18, 8, 8), dtype=np.uint8)
    y = np.array([1.0, 0.0, 0.5, 1.0, 0.0], dtype=np.float32)
    with HDF5Writer(tmp_h5) as writer:
        writer.append(X, y)
    with h5py.File(tmp_h5, "r") as f:
        np.testing.assert_array_equal(f["X"][:], X)
        np.testing.assert_array_equal(f["y"][:], y)
```

**Step 2: Run tests to verify they fail**

```bash
pytest tests/test_hdf5_writer.py -v
```

Expected: `ModuleNotFoundError: No module named 'nn_engine'`

**Step 3: Implement `nn_engine/hdf5_writer.py`**

```python
from __future__ import annotations
from pathlib import Path
import numpy as np
import h5py

class HDF5Writer:
    """Incrementally writes (X, y) batches to an HDF5 file.

    Uses extensible datasets so the file grows on disk without
    knowing the final size upfront. Compression keeps the file
    small despite the large number of positions.

    Usage:
        with HDF5Writer("positions.h5") as writer:
            writer.append(X_batch, y_batch)
    """

    def __init__(self, path: str | Path, compression_level: int = 4):
        self._path = Path(path)
        self._compression_level = compression_level
        self._file: h5py.File | None = None
        self._X: h5py.Dataset | None = None
        self._y: h5py.Dataset | None = None

    def __enter__(self) -> HDF5Writer:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self._path, "w")
        return self

    def append(self, X: np.ndarray, y: np.ndarray) -> None:
        """Append a batch of positions and labels."""
        batch_size = len(X)
        if self._X is None:
            self._X = self._file.create_dataset(
                "X",
                shape=(0, 18, 8, 8),
                maxshape=(None, 18, 8, 8),
                dtype=np.uint8,
                compression="gzip",
                compression_opts=self._compression_level,
                chunks=(512, 18, 8, 8),
            )
            self._y = self._file.create_dataset(
                "y",
                shape=(0,),
                maxshape=(None,),
                dtype=np.float32,
                compression="gzip",
                compression_opts=self._compression_level,
                chunks=(512,),
            )
        current = self._X.shape[0]
        self._X.resize(current + batch_size, axis=0)
        self._y.resize(current + batch_size, axis=0)
        self._X[current:] = X
        self._y[current:] = y

    def __exit__(self, *_) -> None:
        if self._file:
            self._file.close()
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_hdf5_writer.py -v
```

Expected: 5 tests PASS.

**Step 5: Commit**

```bash
git add nn_engine/__init__.py nn_engine/hdf5_writer.py tests/test_hdf5_writer.py
git commit -m "feat: add HDF5Writer for incremental position dataset writes"
```

---

### Task 3: Build Training Data Script

**Files:**
- Create: `scripts/build_training_data.py`

> **Note:** This script streams the full HuggingFace dataset. Use `--max-games 1000` for a fast test run before the full overnight build.

**Step 1: Implement `scripts/build_training_data.py`**

```python
#!/usr/bin/env python3
"""Build HDF5 training dataset from HuggingFace angeluriot/chess_games.

Streams the dataset, filters by Elo and game length, replays each game
move-by-move, samples every 5th position, encodes to (18, 8, 8) uint8
tensors, and writes to HDF5.
"""
from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("Install: pip install datasets")

try:
    import chess
except ImportError:
    raise SystemExit("Install: pip install chess")

from chess_engine.board import ChessBoard
from chess_engine.encoder import encode
from nn_engine.hdf5_writer import HDF5Writer

SAMPLE_EVERY = 5   # include every Nth half-move
WRITE_BATCH  = 512 # flush to HDF5 every N positions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build HDF5 training dataset.")
    p.add_argument("--output",        type=Path,  default=Path("data/training/positions_2700.h5"))
    p.add_argument("--min-mean-elo",  type=int,   default=2700)
    p.add_argument("--min-plies",     type=int,   default=40)
    p.add_argument("--max-games",     type=int,   default=None, help="Cap for test runs")
    p.add_argument("--print-every",   type=int,   default=10_000)
    return p.parse_args()


def parse_outcome(winner: str | None) -> float:
    if winner == "white": return 1.0
    if winner == "black": return 0.0
    return 0.5


def main() -> None:
    args = parse_args()
    stream = load_dataset("angeluriot/chess_games", split="train", streaming=True)

    scanned = written_games = written_positions = 0
    X_buf: list[np.ndarray] = []
    y_buf: list[float] = []

    print(f"Building dataset → {args.output}")
    print(f"Filters: mean Elo ≥ {args.min_mean_elo}, plies ≥ {args.min_plies}")

    with HDF5Writer(args.output) as writer:
        for item in stream:
            scanned += 1

            white_elo = item.get("white_elo")
            black_elo = item.get("black_elo")
            moves_uci = item.get("moves_uci") or []

            if white_elo is None or black_elo is None:
                continue
            if (white_elo + black_elo) / 2 < args.min_mean_elo:
                continue
            if len(moves_uci) < args.min_plies:
                continue

            label = parse_outcome(item.get("winner"))
            board = ChessBoard()

            for ply, move in enumerate(moves_uci):
                try:
                    board.push_uci(move)
                except Exception:
                    break
                if ply % SAMPLE_EVERY == 0:
                    X_buf.append(encode(board))
                    y_buf.append(label)

            written_games += 1

            if len(X_buf) >= WRITE_BATCH:
                writer.append(np.array(X_buf, dtype=np.uint8),
                               np.array(y_buf,  dtype=np.float32))
                written_positions += len(X_buf)
                X_buf.clear()
                y_buf.clear()

            if args.print_every and written_games % args.print_every == 0:
                print(f"Scanned {scanned:,} | Games written {written_games:,} "
                      f"| Positions {written_positions:,}")

            if args.max_games and written_games >= args.max_games:
                break

        # flush remainder
        if X_buf:
            writer.append(np.array(X_buf, dtype=np.uint8),
                           np.array(y_buf,  dtype=np.float32))
            written_positions += len(X_buf)

    print(f"Done. {written_games:,} games → {written_positions:,} positions → {args.output}")


if __name__ == "__main__":
    main()
```

**Step 2: Test run with 1000 games**

```bash
python scripts/build_training_data.py --max-games 1000 --output data/training/test_run.h5
```

Expected: completes in <60 seconds, prints progress, exits cleanly.

**Step 3: Verify the output**

```bash
python -c "
import h5py, numpy as np
f = h5py.File('data/training/test_run.h5', 'r')
print('X shape:', f['X'].shape)
print('y shape:', f['y'].shape)
print('X dtype:', f['X'].dtype)
print('y dtype:', f['y'].dtype)
print('y sample:', f['y'][:10])
print('unique labels:', np.unique(f['y'][:]))
"
```

Expected:
```
X shape: (N, 18, 8, 8)    # N ≈ 1000 * ~8 sampled positions
y shape: (N,)
X dtype: uint8
y dtype: float32
unique labels: [0.  0.5 1. ]
```

**Step 4: Commit**

```bash
git add scripts/build_training_data.py
git commit -m "feat: add build_training_data script — HF stream to HDF5"
```

---

### Task 4: Full Build (Run Overnight)

**Step 1: Run the full build**

```bash
python scripts/build_training_data.py \
  --output data/training/positions_2700.h5 \
  --min-mean-elo 2700 \
  --min-plies 40 \
  --print-every 10000
```

Expected: runs 1–2 hours, exits with ~19M positions written.

**Step 2: Sanity-check the output**

```bash
python -c "
import h5py, numpy as np
f = h5py.File('data/training/positions_2700.h5', 'r')
print('X shape:', f['X'].shape)   # expect (~19M, 18, 8, 8)
print('y shape:', f['y'].shape)
counts = {v: (f['y'][:] == v).sum() for v in [0.0, 0.5, 1.0]}
total = f['y'].shape[0]
for v, c in counts.items():
    print(f'  label {v}: {c:,} ({100*c/total:.1f}%)')
"
```

Expected label distribution (approximate at GM level):
```
label 0.0: ~25%   (black wins)
label 0.5: ~30%   (draws — high at GM level)
label 1.0: ~45%   (white wins — slight first-move advantage)
```

---

## Running All Tests

```bash
pytest tests/test_encoder.py tests/test_hdf5_writer.py -v
```

Expected: 15 tests, all PASS.
