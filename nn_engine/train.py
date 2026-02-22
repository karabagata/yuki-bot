#!/usr/bin/env python3
"""Train the CNN value network on the HDF5 position dataset.

Designed to run on Google Colab with an A100 GPU.
Saves the best checkpoint (by validation loss) to --output.

Usage on Colab:
    !python train.py \
        --data /content/drive/MyDrive/yuki-bot/positions_2750.h5 \
        --output /content/drive/MyDrive/yuki-bot/checkpoints/best_model.pt \
        --epochs 10
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from nn_engine.model import ValueNetwork
from nn_engine.dataset import ChessPositionDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data",       type=Path, required=True,
                   help="Path to HDF5 training file")
    p.add_argument("--output",     type=Path, default=Path("nn_engine/best_model.pt"),
                   help="Where to save the best model checkpoint")
    p.add_argument("--epochs",     type=int,  default=10)
    p.add_argument("--batch-size", type=int,  default=512)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--val-split",  type=float, default=0.1,
                   help="Fraction of data held out for validation")
    p.add_argument("--workers",    type=int,  default=4,
                   help="DataLoader worker processes")
    p.add_argument("--patience",   type=int,  default=5,
                   help="ReduceLROnPlateau patience (epochs before halving LR)")
    p.add_argument("--resume",     type=Path, default=None,
                   help="Path to a checkpoint to resume weights from before training")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = (
        "cuda"  if torch.cuda.is_available()  else
        "mps"   if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device        : {device}")
    print(f"Data          : {args.data}")
    print(f"Output        : {args.output}")
    print(f"Epochs        : {args.epochs}")
    print(f"Batch size    : {args.batch_size}")
    print(f"Learning rate : {args.lr}")
    print()

    # ── Dataset & splits ──────────────────────────────────────────────────
    full_ds = ChessPositionDataset(args.data)
    n_val   = int(len(full_ds) * args.val_split)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )

    print(f"Train samples : {n_train:,}")
    print(f"Val samples   : {n_val:,}")
    print()

    # ── Model, loss, optimiser ────────────────────────────────────────────
    model = ValueNetwork().to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed from  : {args.resume}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters    : {total_params:,}")
    print()

    criterion = nn.BCELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=args.patience, verbose=True
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} train", leave=False)
        for X, y in bar:
            X, y = X.to(device), y.to(device)
            optimiser.zero_grad()
            pred = model(X).squeeze(1)
            loss = criterion(pred, y)
            loss.backward()
            optimiser.step()
            train_loss += loss.item() * len(X)
            bar.set_postfix(loss=f"{loss.item():.4f}")
        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X, y in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} val  ", leave=False):
                X, y = X.to(device), y.to(device)
                pred = model(X).squeeze(1)
                val_loss += criterion(pred, y).item() * len(X)
        val_loss /= n_val

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.output)

        current_lr = optimiser.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:>2}/{args.epochs}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  lr={current_lr:.2e}"
            + ("  ✓ saved" if improved else "")
        )
        scheduler.step(val_loss)

    print(f"\nBest val loss : {best_val_loss:.4f}")
    print(f"Model saved   : {args.output}")


if __name__ == "__main__":
    main()
