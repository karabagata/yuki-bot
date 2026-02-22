#!/usr/bin/env python3
"""Extract a game-level EDA table from PGN files.

This script reads all matching PGN files under an input directory and writes a
single CSV table suitable for exploratory data analysis.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import chess.pgn


def parse_int(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    text = raw.strip()
    if not text or text in {"?", "-"}:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def parse_result(raw: Optional[str]) -> Optional[float]:
    mapping = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
    if raw is None:
        return None
    return mapping.get(raw.strip())


def parse_time_control(raw: Optional[str]) -> tuple[Optional[int], Optional[int]]:
    """Parse common Lichess time control format: base+increment (in seconds)."""
    if raw is None:
        return (None, None)

    text = raw.strip()
    if not text or text in {"?", "-", "*"}:
        return (None, None)

    # Typical values in this dataset are like "180+0", "600+5".
    parts = text.split("+", maxsplit=1)
    if len(parts) != 2:
        return (None, None)

    try:
        base_seconds = int(parts[0])
        increment_seconds = int(parts[1])
    except ValueError:
        return (None, None)

    return (base_seconds, increment_seconds)


def count_plies(game: chess.pgn.Game) -> int:
    return sum(1 for _ in game.mainline_moves())


def build_row(
    game: chess.pgn.Game,
    source_file: Path,
    source_game_index: int,
) -> dict[str, object]:
    headers = game.headers

    white_elo = parse_int(headers.get("WhiteElo"))
    black_elo = parse_int(headers.get("BlackElo"))
    elo_diff = None
    if white_elo is not None and black_elo is not None:
        elo_diff = white_elo - black_elo

    time_control_raw = headers.get("TimeControl")
    base_seconds, increment_seconds = parse_time_control(time_control_raw)

    num_plies = count_plies(game)
    num_fullmoves = (num_plies + 1) // 2

    result = headers.get("Result")
    result_num = parse_result(result)

    return {
        "game_id": f"{source_file.stem}:{source_game_index}",
        "source_file": source_file.name,
        "source_game_index": source_game_index,
        "event": headers.get("Event"),
        "utc_date": headers.get("UTCDate") or headers.get("Date"),
        "utc_time": headers.get("UTCTime"),
        "white": headers.get("White"),
        "black": headers.get("Black"),
        "white_elo": white_elo,
        "black_elo": black_elo,
        "elo_diff": elo_diff,
        "white_title": headers.get("WhiteTitle"),
        "black_title": headers.get("BlackTitle"),
        "eco": headers.get("ECO"),
        "opening": headers.get("Opening"),
        "time_control_raw": time_control_raw,
        "base_seconds": base_seconds,
        "increment_seconds": increment_seconds,
        "termination": headers.get("Termination"),
        "result": result,
        "result_num": result_num,
        "num_plies": num_plies,
        "num_fullmoves": num_fullmoves,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract game-level EDA table from PGN files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing PGN files.",
    )
    parser.add_argument(
        "--glob",
        dest="glob_pattern",
        default="*.pgn",
        help="Glob pattern for PGN files inside --input-dir.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/eda/games.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--mode",
        choices=("append", "replace"),
        default="append",
        help=(
            "Write mode: 'append' keeps existing CSV and adds new data; "
            "'replace' rewrites the file from scratch."
        ),
    )
    parser.add_argument(
        "--resume-existing-files",
        action="store_true",
        help=(
            "In append mode, re-read files that already exist in the CSV and "
            "resume from the last stored source_game_index. By default, "
            "existing files are skipped entirely for faster appends."
        ),
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=10000,
        help="Print progress every N parsed games.",
    )
    return parser.parse_args()


def load_existing_progress(
    output_csv: Path,
) -> tuple[set[str], dict[str, int], int]:
    """Read existing CSV and return file-level progress metadata."""
    existing_files: set[str] = set()
    max_index_by_file: dict[str, int] = {}
    existing_rows = 0

    with output_csv.open("r", newline="", encoding="utf-8") as in_file:
        reader = csv.DictReader(in_file)
        for row in reader:
            existing_rows += 1
            source_file = row.get("source_file")
            source_game_index = row.get("source_game_index")
            if not source_file:
                continue

            existing_files.add(source_file)
            try:
                idx = int(source_game_index) if source_game_index is not None else 0
            except ValueError:
                idx = 0

            previous = max_index_by_file.get(source_file, 0)
            if idx > previous:
                max_index_by_file[source_file] = idx

    return existing_files, max_index_by_file, existing_rows


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    output_csv: Path = args.output_csv
    glob_pattern: str = args.glob_pattern

    pgn_files = sorted(input_dir.glob(glob_pattern))
    if not pgn_files:
        raise FileNotFoundError(
            f"No PGN files found in '{input_dir}' matching '{glob_pattern}'."
        )
    print(f"Found {len(pgn_files)} PGN files matching '{glob_pattern}':")
    for idx, pgn_path in enumerate(pgn_files, start=1):
        print(f"  [{idx}/{len(pgn_files)}] {pgn_path.name}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    existing_files: set[str] = set()
    max_index_by_file: dict[str, int] = {}
    existing_rows = 0
    if args.mode == "append" and output_csv.exists():
        existing_files, max_index_by_file, existing_rows = load_existing_progress(
            output_csv
        )
        print(
            "Append mode: existing CSV found with "
            f"{existing_rows:,} rows across {len(existing_files)} files."
        )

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
    ]

    open_mode = "w"
    if args.mode == "append" and output_csv.exists():
        open_mode = "a"

    total_written = 0
    with output_csv.open(open_mode, newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        if open_mode == "w":
            writer.writeheader()

        for pgn_path in pgn_files:
            pgn_name = pgn_path.name
            print(f"Checking file: {pgn_name}")

            if (
                args.mode == "append"
                and pgn_name in existing_files
                and not args.resume_existing_files
            ):
                print(f"Skipping already ingested file: {pgn_name}")
                continue

            print(f"Switching to file: {pgn_name}")
            resume_index = 0
            if args.mode == "append" and args.resume_existing_files:
                resume_index = max_index_by_file.get(pgn_name, 0)
                if resume_index > 0:
                    print(
                        "Resuming file "
                        f"{pgn_name} from source_game_index {resume_index + 1}"
                    )

            with pgn_path.open("r", encoding="utf-8", errors="replace") as pgn_file:
                source_game_index = 0
                while True:
                    game = chess.pgn.read_game(pgn_file)
                    if game is None:
                        break

                    source_game_index += 1
                    if source_game_index <= resume_index:
                        continue

                    row = build_row(
                        game=game,
                        source_file=pgn_path,
                        source_game_index=source_game_index,
                    )
                    writer.writerow(row)
                    total_written += 1

                    if (
                        args.print_every > 0
                        and total_written > 0
                        and total_written % args.print_every == 0
                    ):
                        print(
                            f"Processed {total_written:,} new games "
                            f"(latest file: {pgn_path.name})"
                        )

    if args.mode == "append" and existing_rows > 0:
        print(
            f"Done. Appended {total_written:,} games to {output_csv} "
            f"(estimated total rows now ~{existing_rows + total_written:,})."
        )
    else:
        print(f"Done. Wrote {total_written:,} games to {output_csv}")


if __name__ == "__main__":
    main()
