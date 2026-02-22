#!/usr/bin/env python3
"""Build HDF5 training dataset from HuggingFace angeluriot/chess_games.

Streams the dataset, filters by mean Elo and game length, replays each
game move-by-move, samples every 5th half-move, encodes to (18, 8, 8)
uint8 tensors, and writes incrementally to an HDF5 file.
"""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
from pathlib import Path

# Ensure repo root is on sys.path when running as a script from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Load HF_TOKEN (and any other env vars) from .env in the repo root
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("Missing dependency: pip install datasets")

from chess_engine.board import ChessBoard
from chess_engine.encoder import encode
from nn_engine.hdf5_writer import HDF5Writer

SAMPLE_EVERY = 5    # include every Nth half-move per game
WRITE_BATCH  = 512  # flush to HDF5 after accumulating this many positions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build HDF5 training dataset.")
    p.add_argument("--output",       type=Path, default=Path("data/training/positions_2750.h5"))
    p.add_argument("--min-mean-elo", type=int,  default=2750)
    p.add_argument("--min-plies",    type=int,  default=40)
    p.add_argument("--max-games",     type=int,  default=None,
                   help="Cap number of written games (useful for test runs)")
    p.add_argument("--skip-scanned",  type=int,  default=0,
                   help="Skip first N rows in the stream (resume from a previous run)")
    p.add_argument("--append",        action="store_true",
                   help="Append to existing HDF5 file instead of overwriting")
    p.add_argument("--print-every",   type=int,  default=10_000)
    return p.parse_args()


def parse_outcome(winner: str | None) -> float:
    if winner == "white": return 1.0
    if winner == "black": return 0.0
    return 0.5


def main() -> None:
    args = parse_args()

    print(f"Output        : {args.output}")
    print(f"Append mode   : {args.append}")
    print(f"Skip scanned  : {args.skip_scanned:,}")
    print(f"Min mean Elo  : {args.min_mean_elo}")
    print(f"Min plies     : {args.min_plies}")
    print(f"Max games     : {args.max_games or 'unlimited'}")
    print()

    stream = load_dataset("angeluriot/chess_games", split="train", streaming=True)

    scanned = written_games = written_positions = 0

    if args.skip_scanned > 0:
        print(f"Fast-forwarding {args.skip_scanned:,} rows...")
        for _ in stream.take(args.skip_scanned):
            scanned += 1
        print(f"Resuming from row {scanned:,}\n")
    X_buf: list[np.ndarray] = []
    y_buf: list[float] = []

    with HDF5Writer(args.output, append=args.append) as writer:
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
            valid = True

            for ply, move in enumerate(moves_uci):
                try:
                    board.push_uci(move)
                except ValueError:
                    valid = False
                    break
                if ply % SAMPLE_EVERY == 0:
                    X_buf.append(encode(board))
                    y_buf.append(label)

            if not valid:
                # discard positions already buffered for this game
                X_buf = X_buf[:-(ply // SAMPLE_EVERY + 1)]
                y_buf = y_buf[:-(ply // SAMPLE_EVERY + 1)]
                continue

            written_games += 1

            if len(X_buf) >= WRITE_BATCH:
                writer.append(
                    np.array(X_buf, dtype=np.uint8),
                    np.array(y_buf,  dtype=np.float32),
                )
                written_positions += len(X_buf)
                X_buf.clear()
                y_buf.clear()

            if args.print_every and written_games % args.print_every == 0:
                print(
                    f"Scanned {scanned:>10,}  |  "
                    f"Games written {written_games:>8,}  |  "
                    f"Positions {written_positions:>12,}"
                )

            if args.max_games and written_games >= args.max_games:
                break

        # flush remainder
        if X_buf:
            writer.append(
                np.array(X_buf, dtype=np.uint8),
                np.array(y_buf,  dtype=np.float32),
            )
            written_positions += len(X_buf)

    print()
    print(f"Done.")
    print(f"  Games written     : {written_games:,}")
    print(f"  Positions written : {written_positions:,}")
    print(f"  Output            : {args.output}")
    os._exit(0)  # hard-kill HF streaming background threads (non-daemon, won't exit otherwise)


if __name__ == "__main__":
    main()
