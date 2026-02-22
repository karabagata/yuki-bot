# Future Training Roadmap

**Date:** 2026-02-22

This document covers everything needed to continue improving the yuki-bot value network beyond the initial 10-epoch run. It is structured in three phases: immediate next steps (more epochs, better convergence), medium-term improvements (cleaner labels), and long-term architecture upgrades (policy head, self-play).

---

## Current State

| Item | Value |
|---|---|
| Training run | 10 epochs, fixed lr=1e-3 |
| Best val loss | 0.6536 |
| Random-prediction baseline | 0.6931 (BCE of always predicting 0.5) |
| Improvement over baseline | ~0.040 |
| Checkpoint | `nn_engine/best_model.pt` |
| Dataset | `data/training/positions_2750.h5` — 14.5M positions, 2700+ Elo GM games |

### What 0.6536 means in practice

BCE loss of 0.693 is what you get by predicting 0.5 (complete uncertainty) for every position. At 0.6536, the model is only marginally better than a coin flip for most positions. It plays better-than-random but cannot reliably identify tactical advantages or winning positions. **The model needs more training — the loss curve was still declining at epoch 10, showing no plateau.**

---

## Phase 1 — Immediate: Continue Training from Checkpoint

### Goal
Push val loss below 0.62. Below this threshold the model reliably distinguishes winning and losing positions, and MCTS becomes meaningfully stronger than random.

### Why resume instead of restart

The first 10 epochs moved the weights from random initialisation (loss ~0.69) to a partially-converged state (0.6536). Resuming from this checkpoint skips that work and lets the optimizer continue from where it left off. Starting fresh wastes ~10 epochs re-learning the same ground.

### Command

Run this in Colab, using the A100 runtime:

```python
# Step 1 — mount Drive and copy data to local SSD (fast I/O)
from google.colab import drive
drive.mount('/content/drive')

import shutil
shutil.copy(
    '/content/drive/MyDrive/yukibot/positions_2750.h5',
    '/content/positions_fast.h5'
)

# Step 2 — create uncompressed copy for maximum read speed
import h5py
with h5py.File('/content/positions_fast.h5', 'r') as src, \
     h5py.File('/content/positions_uncompressed.h5', 'w') as dst:
    dst.create_dataset('X', data=src['X'][:], chunks=(512, 18, 8, 8))
    dst.create_dataset('y', data=src['y'][:])

# Step 3 — train, resuming from existing checkpoint
!python /content/drive/MyDrive/yukibot/nn_engine/train.py \
    --data /content/positions_uncompressed.h5 \
    --output /content/drive/MyDrive/yukibot/checkpoints/best_model.pt \
    --resume /content/drive/MyDrive/yukibot/checkpoints/best_model.pt \
    --epochs 40 \
    --workers 4 \
    --patience 4
```

### Expected loss curve with --resume and scheduler

```
Epoch  1: ~0.650   (picks up from where epoch 10 left off)
Epoch  5: ~0.638
Epoch 10: ~0.625
Epoch 20: ~0.610   (LR may have halved once by here)
Epoch 30: ~0.600   (LR may have halved again)
Epoch 40: ~0.595   (diminishing returns, plateau approaching)
```

These are estimates. The scheduler will halve the LR whenever val loss stagnates for 4 consecutive epochs, automatically adapting to the actual curve shape.

### When to stop

Stop when the val loss stops improving for 8+ consecutive epochs even after LR reductions, or when it falls below 0.58 (whichever comes first). The scheduler handles this automatically — just set `--epochs` high (40–50) and let it run.

### After training

Download `best_model.pt` from Drive and drop it into `nn_engine/best_model.pt` in the local repo. The bot uses this file automatically on startup.

```bash
# From local Mac
cp ~/Downloads/best_model.pt nn_engine/best_model.pt
python bot.py
```

---

## Phase 2 — Medium Term: Cleaner Training Labels

### The label noise problem

Currently, labels are raw game outcomes: 1.0 if white eventually won, 0.0 if black won, 0.5 for draws. This creates noise: a clearly-winning position mid-game gets label 0.0 if the player blundered later. The model receives a contradictory training signal for these positions.

At 2700+ Elo, blunder rates are low but non-zero. Over 14M positions, even a 2% blunder-contamination rate means ~280,000 positions with wrong labels.

### Option A: Stockfish centipawn evaluations (recommended)

Replace game outcome labels with Stockfish's static evaluation of each position, converted to a win probability via a sigmoid:

```
label = sigmoid(centipawns / 400)
```

This gives precise, position-specific labels regardless of what happened later in the game. A position evaluated at +200 centipawns gets label ~0.62, not 0 or 1 depending on a later blunder.

**Tradeoff:** This makes the model approximate Stockfish, not learn from pure game outcomes. The bot becomes a Stockfish-distillation, which is a legitimate and effective approach (this is how Stockfish NNUE was trained) but philosophically different from learning pure chess from games.

**Cost:** Running Stockfish on 14M positions takes 10–20 hours on a fast CPU with depth 12–15. The HDF5 pipeline already exists — you only need to re-run the label column, not re-encode positions.

**Expected val loss improvement:** ~0.55–0.58 range (significantly lower than game-outcome labels).

### Option B: Increase Elo threshold

Raising the filter from 2700 to 2800+ Elo reduces the dataset but also reduces blunder noise. The top 50 players in the world produce extremely clean outcome labels. Dataset shrinks to ~3–4M positions, but quality improves.

This does not require re-encoding positions — just re-run `build_training_data.py` with `--min-mean-elo 2800`.

---

## Phase 3 — Long Term: Architecture and Self-Play

### 3a. Add a Policy Head

The current model is a pure value network — given a position, it outputs one number (white win probability). MCTS uses this to evaluate leaf nodes but still expands all legal moves uniformly.

A policy head outputs a probability distribution over legal moves, telling MCTS which branches are worth exploring. This makes 200 simulations as effective as 2000 simulations without a policy head, because the search concentrates on the 3–5 most promising moves instead of spreading across all 20–30 legal options.

**Architecture change:** Add a second output head to `nn_engine/model.py` after the last conv layer, outputting 4096 logits (64 squares × 64 squares, masked to legal moves only). Train jointly with the value head using a combined loss:

```python
loss = value_loss + 0.5 * policy_loss
# value_loss: BCELoss against game outcome
# policy_loss: CrossEntropyLoss against the actual move played in the GM game
```

The move played in the GM game is a reasonable (though imperfect) proxy for the optimal move — this is exactly how AlphaZero initialises its policy head from supervised learning before self-play.

### 3b. Self-Play Loop

The strongest improvement. Instead of training on human game outcomes, the model plays games against itself, using MCTS to generate moves, and trains on the outcomes of those games. Each self-play game produces perfect labels (no blunders — the model played both sides) and positions that reflect the current model's actual weaknesses.

This is computationally expensive and requires infrastructure (parallel self-play workers, game storage, training loop coordination) but is the reason AlphaZero surpassed all human-designed systems.

**Practical path:** Implement self-play after the policy head is working. With only a value network, self-play MCTS is too slow to generate enough games.

---

## Reference: Loss Values and What They Mean

| Val Loss | Interpretation | MCTS Effect |
|---|---|---|
| 0.693 | Predicts 0.5 for everything — no learning | Identical to random move selection |
| 0.65–0.67 | Weak signal, slight preference for better positions | Marginally better than random |
| 0.62–0.65 | Noticeably distinguishes winning/losing positions | MCTS finds tactical threats sometimes |
| 0.58–0.62 | Reliable position evaluation | MCTS plays coherent chess, avoids obvious blunders |
| 0.53–0.58 | Strong positional understanding | Competitive against club players |
| < 0.50 | Requires Stockfish labels or self-play to reach | Strong amateur level |

Current position: **0.6536** — in the "weak signal" band. Phase 1 training should push into the 0.60–0.62 range.

---

## Key Files

| File | Purpose |
|---|---|
| `nn_engine/train.py` | Training script — `--resume`, `--epochs`, `--patience` flags |
| `nn_engine/model.py` | ValueNetwork architecture |
| `nn_engine/dataset.py` | HDF5 DataLoader with lazy file opening per worker |
| `nn_engine/best_model.pt` | Active checkpoint loaded by `bot.py` at startup |
| `chess_engine/move_selector.py` | `MCTSMoveSelector` — swap `_evaluate()` when architecture changes |
| `data/training/positions_2750.h5` | Training dataset (reusable, never delete) |

---

## What NOT to Do

- **Do not delete `positions_2750.h5`.** Building it took ~2 hours and requires the full HF dataset cached locally. It is the training data for all future runs.
- **Do not use Colab disk for the HDF5 file without copying first.** Always copy to `/content/` at the start of each Colab session — Drive I/O is 10–50× slower than local SSD and will bottleneck training.
- **Do not increase simulations above 500 until loss is below 0.62.** With a weak model, more simulations just amplify noise rather than finding better moves. Fix the model first.
- **Do not add the policy head before the value network is validated.** The value network needs to converge first. Adding a second head before the first is working well creates a harder optimisation problem with ambiguous debugging.
