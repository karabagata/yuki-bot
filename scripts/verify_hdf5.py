#!/usr/bin/env python3
"""Sanity-check an HDF5 training file produced by build_training_data.py.

Checks shape, dtype, value ranges, label distribution, and that positions
are non-trivial (not all-zero planes). Prints a pass/fail summary.

Usage:
    python scripts/verify_hdf5.py --path data/training/positions_2700.h5
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

EXPECTED_X_SHAPE = (None, 18, 8, 8)   # None = any number of rows
EXPECTED_X_DTYPE = np.uint8
EXPECTED_Y_DTYPE = np.float32
VALID_LABELS     = {0.0, 0.5, 1.0}
SAMPLE_SIZE      = 10_000              # rows to sample for value checks


def check(label: str, passed: bool, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    line = f"  [{status}] {label}"
    if detail:
        line += f"  — {detail}"
    print(line)
    return passed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=Path("data/training/positions_2700.h5"))
    args = p.parse_args()

    print(f"Verifying: {args.path}\n")
    failures = 0

    if not args.path.exists():
        print(f"  [FAIL] File not found: {args.path}")
        sys.exit(1)

    size_gb = args.path.stat().st_size / 1e9
    print(f"  File size: {size_gb:.2f} GB\n")

    with h5py.File(args.path, "r") as f:

        # ── Datasets exist ────────────────────────────────────────────────
        has_X = "X" in f
        has_y = "y" in f
        if not check("Dataset 'X' exists", has_X): failures += 1
        if not check("Dataset 'y' exists", has_y): failures += 1
        if not (has_X and has_y):
            print("\nCannot continue — required datasets missing.")
            sys.exit(1)

        X = f["X"]
        y = f["y"]
        n = X.shape[0]

        print()

        # ── Shape ─────────────────────────────────────────────────────────
        shape_ok = len(X.shape) == 4 and X.shape[1:] == (18, 8, 8)
        if not check("X shape is (N, 18, 8, 8)", shape_ok, str(X.shape)): failures += 1

        y_shape_ok = len(y.shape) == 1 and y.shape[0] == n
        if not check("y shape is (N,) matching X", y_shape_ok, str(y.shape)): failures += 1

        if not check("Row counts match", X.shape[0] == y.shape[0],
                     f"X={X.shape[0]:,}  y={y.shape[0]:,}"): failures += 1

        print(f"\n  Total positions: {n:,}\n")

        # ── Dtype ─────────────────────────────────────────────────────────
        if not check("X dtype is uint8",   X.dtype == EXPECTED_X_DTYPE, str(X.dtype)): failures += 1
        if not check("y dtype is float32", y.dtype == EXPECTED_Y_DTYPE, str(y.dtype)): failures += 1

        print()

        # ── Value ranges (sampled) ─────────────────────────────────────────
        sample = min(SAMPLE_SIZE, n)
        idx = np.linspace(0, n - 1, sample, dtype=int)

        X_sample = X[idx]
        y_sample = y[idx]

        x_vals = set(np.unique(X_sample).tolist())
        x_binary = x_vals.issubset({0, 1})
        if not check("X values are binary (0 or 1)", x_binary, f"found: {x_vals}"): failures += 1

        y_vals = set(np.round(y_sample, 1).tolist())
        y_valid = y_vals.issubset(VALID_LABELS)
        if not check("y values are in {0.0, 0.5, 1.0}", y_valid, f"found: {y_vals}"): failures += 1

        print()

        # ── Non-trivial positions ──────────────────────────────────────────
        all_zero_rows = (X_sample.reshape(sample, -1).sum(axis=1) == 0).sum()
        if not check("No all-zero position tensors", all_zero_rows == 0,
                     f"{all_zero_rows} all-zero rows found"): failures += 1

        # Plane 0 (white pawns) should be non-zero in most positions
        pawn_plane_nonzero = (X_sample[:, 0].sum(axis=(1, 2)) > 0).mean()
        if not check("White pawn plane non-empty in >80% of positions",
                     pawn_plane_nonzero > 0.8,
                     f"{pawn_plane_nonzero:.1%}"): failures += 1

        print()

        # ── Label distribution ─────────────────────────────────────────────
        print("  Label distribution:")
        y_all = y[:]
        for label_val, name in [(1.0, "white wins"), (0.5, "draw"), (0.0, "black wins")]:
            count = (y_all == label_val).sum()
            pct = 100 * count / n
            print(f"    {label_val:.1f}  {name:<12} : {count:>10,}  ({pct:.1f}%)")

        # Distribution sanity: no label should be >70% or <10%
        for label_val in [0.0, 0.5, 1.0]:
            pct = 100 * (y_all == label_val).sum() / n
            if not check(f"Label {label_val:.1f} is between 10% and 70%",
                         10 <= pct <= 70, f"{pct:.1f}%"): failures += 1

    # ── Summary ───────────────────────────────────────────────────────────
    print()
    if failures == 0:
        print("All checks passed. HDF5 file looks good.")
    else:
        print(f"{failures} check(s) FAILED. Investigate before training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
