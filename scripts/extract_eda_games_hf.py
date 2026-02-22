#!/usr/bin/env python3
"""Extract game-level EDA rows from Hugging Face `angeluriot/chess_games`.

This script streams the dataset and writes a CSV aligned with the local
`games.csv` schema where possible.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime
from pathlib import Path
from typing import Optional


try:
    from datasets import load_dataset
except ImportError as exc:  # pragma: no cover - import guard only
    raise SystemExit(
        "Missing dependency `datasets`. Install it with: pip install datasets"
    ) from exc


def parse_int(value: object) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def normalize_date(value: object) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    return text or None


def extract_year(value: object) -> Optional[int]:
    normalized = normalize_date(value)
    if not normalized:
        return None
    if len(normalized) < 4:
        return None
    try:
        return int(normalized[:4])
    except ValueError:
        return None


def parse_result(winner: object) -> tuple[str, float]:
    value = "" if winner is None else str(winner).strip().lower()
    if value == "white":
        return ("1-0", 1.0)
    if value == "black":
        return ("0-1", 0.0)
    return ("1/2-1/2", 0.5)


def parse_sources(raw: Optional[str]) -> Optional[set[str]]:
    if raw is None:
        return None
    values = {item.strip() for item in raw.split(",") if item.strip()}
    return values or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract game-level EDA CSV from HF dataset angeluriot/chess_games."
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/eda/games_hf.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional cap on number of written games.",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=50000,
        help="Print progress every N written games.",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help=(
            "Optional comma-separated source filter, e.g. "
            "'Lichess Elite Database,Masters Database'."
        ),
    )
    parser.add_argument(
        "--min-elo",
        type=int,
        default=None,
        help="Optional minimum Elo for both players.",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=None,
        help="Optional minimum year filter (inclusive).",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=None,
        help="Optional maximum year filter (inclusive).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_filter = parse_sources(args.sources)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "game_id",
        "source_file",
        "source_game_index",
        "event",
        "utc_date",
        "utc_time",
        "white",
        "black",
        "white_elo",
        "black_elo",
        "elo_diff",
        "white_title",
        "black_title",
        "eco",
        "opening",
        "time_control_raw",
        "base_seconds",
        "increment_seconds",
        "termination",
        "result",
        "result_num",
        "num_plies",
        "num_fullmoves",
        "source",
        "winner",
    ]

    print("Opening HF dataset stream: angeluriot/chess_games")
    stream = load_dataset("angeluriot/chess_games", split="train", streaming=True)
    if source_filter:
        print(f"Applying source filter: {sorted(source_filter)}")
    if args.min_elo is not None:
        print(f"Applying Elo filter: both players >= {args.min_elo}")
    if args.min_year is not None or args.max_year is not None:
        print(
            "Applying year filter: "
            f"min_year={args.min_year}, max_year={args.max_year}"
        )

    scanned = 0
    written = 0
    with args.output_csv.open("w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()

        for idx, item in enumerate(stream, start=1):
            scanned += 1

            source = item.get("source")
            if source_filter and source not in source_filter:
                continue

            white_elo = parse_int(item.get("white_elo"))
            black_elo = parse_int(item.get("black_elo"))
            if args.min_elo is not None:
                if white_elo is None or black_elo is None:
                    continue
                if white_elo < args.min_elo or black_elo < args.min_elo:
                    continue

            year = extract_year(item.get("date"))
            if args.min_year is not None and (year is None or year < args.min_year):
                continue
            if args.max_year is not None and (year is None or year > args.max_year):
                continue

            result, result_num = parse_result(item.get("winner"))

            moves_uci = item.get("moves_uci") or []
            num_plies = len(moves_uci)
            num_fullmoves = (num_plies + 1) // 2

            elo_diff = None
            if white_elo is not None and black_elo is not None:
                elo_diff = white_elo - black_elo

            writer.writerow(
                {
                    "game_id": f"hf:{idx}",
                    "source_file": "hf:angeluriot/chess_games",
                    "source_game_index": idx,
                    "event": None,
                    "utc_date": normalize_date(item.get("date")),
                    "utc_time": None,
                    "white": None,
                    "black": None,
                    "white_elo": white_elo,
                    "black_elo": black_elo,
                    "elo_diff": elo_diff,
                    "white_title": None,
                    "black_title": None,
                    "eco": None,
                    "opening": None,
                    "time_control_raw": None,
                    "base_seconds": None,
                    "increment_seconds": None,
                    "termination": item.get("end_type"),
                    "result": result,
                    "result_num": result_num,
                    "num_plies": num_plies,
                    "num_fullmoves": num_fullmoves,
                    "source": source,
                    "winner": item.get("winner"),
                }
            )
            written += 1

            if args.print_every > 0 and written % args.print_every == 0:
                print(f"Scanned {scanned:,} rows, wrote {written:,} rows")

            if args.max_games is not None and written >= args.max_games:
                break

    print(
        f"Done. Wrote {written:,} games to {args.output_csv} "
        f"(scanned {scanned:,} streamed rows)."
    )


if __name__ == "__main__":
    main()
