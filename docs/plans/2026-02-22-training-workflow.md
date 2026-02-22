# Training Workflow

**Date:** 2026-02-22

---

## 1. Overview

This document captures the end-to-end workflow for training the yuki-bot neural network — from raw game data on HuggingFace to a deployed model weight running inside the bot. It covers platform decisions, data filtering decisions, and the artifacts produced at each stage.

---

## 2. Platform Split

| Step | Where | Why |
|---|---|---|
| Board encoder development | Local Mac | Fast iteration, unit-testable, no dependencies on data |
| HDF5 build | Local Mac | HF dataset already cached locally; persistent across retrains; streaming uses negligible RAM |
| Upload HDF5 to Google Drive | Local Mac | One-time ~10 min transfer |
| Model training | Google Colab (A100) | 10–50× faster than M3 Pro MPS for GPU training loops |
| Checkpoint saves | Google Drive | Survives Colab session timeouts |
| Download weights to Mac | Local Mac | ~6MB file; bot runs locally |
| MCTS inference at game time | Local Mac | CPU inference at <1ms/position is sufficient for 150 simulations |

---

## 3. Why Local for HDF5 Build

**HF dataset is already cached.** The `angeluriot/chess_games` dataset was downloaded during EDA. Re-streaming from Colab would mean re-downloading 14M games from the internet.

**Persistence.** Colab VMs are ephemeral — the disk is wiped when a session ends. The HDF5 file takes 1–2 hours to build. Losing it means rebuilding from scratch. On the local Mac it lives permanently at `data/training/positions_2700.h5` and can be reused for every future retrain.

**RAM is not a constraint.** The build script uses `streaming=True` from the HuggingFace `datasets` library. Games are fetched one at a time, encoded, and written to HDF5 incrementally. At any moment, only a small write buffer (a few MB) is held in RAM — the 4–6GB HDF5 grows on disk, never in memory.

---

## 4. Why Colab for Training

The value network has ~1.5M parameters. On an A100 GPU (Colab Pro), a full forward+backward pass on a batch of 512 positions takes ~1–2ms. At 19M positions with batch size 512 (~37k steps/epoch), **one epoch trains in roughly 1–3 minutes**.

On the M3 Pro with MPS, the same epoch would take ~15–20 minutes. For 10 epochs of training, Colab saves 2–3 hours of compute.

**GPU selection:** Use the A100. The H100 burns Colab compute units 2–3× faster with no meaningful benefit for a 1.5M parameter model. The T4 is significantly slower. The L4 is acceptable if A100 is unavailable.

---

## 5. Google Drive as Persistence Layer

Colab sessions have a maximum runtime and reset without warning. All outputs that need to survive must be written to Google Drive, mounted at `/content/drive/MyDrive/` in the notebook.

**What lives in Drive:**

```
MyDrive/yuki-bot/
├── positions_2700.h5        # uploaded once from Mac before training
└── checkpoints/
    ├── checkpoint_epoch_1.pt
    ├── checkpoint_epoch_2.pt
    └── best_model.pt        # saved whenever val loss improves
```

**What does not need Drive:** the training script itself — it can be uploaded as a `.py` file or pasted into a Colab cell each session.

After training, download `best_model.pt` (~6MB) to `nn_engine/best_model.pt` in the local repo.

---

## 6. Data Decisions

### Elo threshold: mean Elo ≥ 2700

2700 is the super-GM threshold. At this level, blunders are near-zero and game outcomes reliably reflect position quality rather than time-pressure accidents. The label noise problem (a winning position that gets a losing label because of a later blunder) is effectively eliminated.

**Why not lower:** below 2500, blunder rates increase meaningfully enough to corrupt outcome labels on a statistically significant fraction of positions.

**Why not higher:** above 2700, position diversity drops sharply. ~200 active super-GMs worldwide produce a narrow repertoire of positions. The value network needs to generalise across the positions it will encounter in real games, not just super-GM opening preparation.

### Filters applied

| Filter | Value | Reason |
|---|---|---|
| Mean Elo | ≥ 2700 | Label quality |
| Num plies | ≥ 40 | Exclude short accidents; require ≥ 20 full moves of real chess |
| Termination | all types | resignation, draw_agreement, checkmate, stalemate are all valid chess outcomes |

### No time-control filter

The architecture document (`docs/model-architecture.md`) specified rapid-only games. This filter cannot be applied: the HuggingFace dataset does not include time control data for any game (the `base_seconds` field is null across all 14M rows). At 2700+ Elo this is acceptable — time-pressure blunders are rare regardless of format.

### Sampling: every 5th half-move

Consecutive positions in a game are nearly identical (one move apart) and highly correlated. Including every position would bloat the dataset 5× while adding little new signal. Sampling every 5th half-move reduces dataset size while maintaining positional diversity.

---

## 7. Estimated Timelines

| Step | Time |
|---|---|
| HDF5 build (14M games scanned, 1.2M encoded) | ~1–2 hours local |
| Upload `positions_2700.h5` to Google Drive | ~10 minutes |
| Training 10 epochs on A100 | ~15–30 minutes |
| Download `best_model.pt` | < 1 minute |

---

## 8. Artifacts Produced

| Artifact | Location | Size | Reusable |
|---|---|---|---|
| `positions_2700.h5` | `data/training/positions_2700.h5` | ~4–6GB | Yes — reuse for every retrain |
| `best_model.pt` | `nn_engine/best_model.pt` | ~6MB | Yes — load at bot inference time |
| Upgraded move selector | `chess_engine/move_selector.py` | — | Deployed in `bot.py` |

---

## 9. What We Deliberately Did Not Do

- **No float32 storage in HDF5** — the 18 board planes are binary (0 or 1). Storing as float32 wastes 31 bits per value and inflates the file to ~88GB. We store uint8 and cast to float32 inside the DataLoader.
- **No Colab for HDF5 build** — ephemeral disk means losing 1–2 hours of compute on session reset.
- **No time-control filter** — unavailable in the dataset; not needed at 2700+ Elo.
- **No Stockfish labels** — would reduce the model to a Stockfish approximator. Labels are raw game outcomes only.
- **No policy network yet** — adds complexity before the value network is validated. Add when MCTS efficiency becomes the bottleneck.
