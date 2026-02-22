# Model Architecture & Design Decisions

This document captures every major architectural decision made for the yuki-bot neural network engine, along with the reasoning behind each choice.

---

## 1. Problem Framing: Why Not Classification?

The most obvious approach to training a chess bot is **supervised move prediction**: given a position, predict which move the player played. This is a classification problem over all possible moves.

We rejected this approach for a fundamental reason: **chess positions often have multiple equally good moves**. If a strong player played `e2e4` and our model predicts `d2d4` — which is equally strong — the model gets penalized for giving the correct answer. The label noise from this is significant: different games in the training set will show different moves played from identical or near-identical positions, sending contradictory signals to the model.

---

## 2. Chosen Approach: Value Network

Instead of predicting *which move was played*, we train the model to predict **who wins from a given position**.

- **Input:** board position encoded as a tensor
- **Output:** a single float in `[0.0, 1.0]` — win probability for white
  - `1.0` = white wins
  - `0.5` = draw
  - `0.0` = black wins

This sidesteps the label noise problem entirely. The label (game outcome) is unambiguous — there is exactly one winner per game. If two moves are equally strong, both lead to positions the model scores equally high. The model is never penalized for finding a different correct answer.

### How it plays moves

At inference time, the value network is not called on the current position directly. Instead:

1. For each legal move, apply it to get a new position
2. Call the value network on that new position
3. Pick the move that leads to the highest-scoring position

The model scores **resulting positions**, not the current one. This means it's always asking "is the position I'm about to create winning?" rather than "what did humans play here?"

---

## 3. Why Not Use Stockfish to Label or Filter Data?

We considered two uses of Stockfish in the pipeline:

**Option A — Stockfish evaluates positions** (centipawn scores as labels): Rejected. This would mean the model learns to approximate Stockfish's evaluation function rather than discovering chess knowledge from outcomes. The model's ceiling would be Stockfish's ceiling — we'd be distilling Stockfish, not building something independent.

**Option B — Stockfish filters post-blunder positions**: Rejected for now. While technically valid, it borrows Stockfish's judgment about which positions are "honest" representations of the game state. Starting clean lets us understand what the model learns on its own.

The distinction we care about:
- **Stockfish plays games, we train on outcomes** → we observe what happened, not why. The model must figure out why on its own. This is philosophically clean.
- **Stockfish evaluates positions, we use those as labels** → we inject Stockfish's reasoning directly. The model just approximates Stockfish.

Training on Stockfish self-play games (outcome labels only) would be acceptable and produce very clean data — near-zero blunder rate, no time pressure noise. This is an option for future data augmentation.

---

## 4. Training Data

**Source:** Lichess Open Database (`database.lichess.org`)

**Filters applied:**
- Both players rated **2000+ Elo** — below this, blunders are frequent enough that game outcomes often don't reflect position quality
- **Rapid time controls only** (10–30 minutes) — blitz and bullet introduce too much label noise from time-pressure blunders; a player winning in a position at move 35 but losing on time at move 36 corrupts all 35 previous labels
- **Minimum 20 full moves** — shorter games usually end in early accidents, not genuine positional decisions
- **Termination = "Normal"** — timeouts are excluded; the game outcome must reflect chess quality, not clock management

**Label:** raw game outcome — `1.0` (white wins), `0.5` (draw), `0.0` (black wins). No intermediate position evaluations. No engine assistance.

**Sampling:** every 5th half-move per game is included in the dataset. Consecutive positions in a game are nearly identical (one move apart) and highly correlated — sampling reduces dataset size 5× while maintaining diversity.

---

## 5. Board Encoding

Each position is encoded as a `(18, 8, 8)` float32 tensor — 18 stacked binary 8×8 planes.

```
Planes 0–5:   White pieces  — pawn, knight, bishop, rook, queen, king
Planes 6–11:  Black pieces  — pawn, knight, bishop, rook, queen, king
Plane 12:     Side to move  — all 1.0 if white to move, all 0.0 if black
Plane 13:     White kingside castling rights
Plane 14:     White queenside castling rights
Plane 15:     Black kingside castling rights
Plane 16:     Black queenside castling rights
Plane 17:     En passant target square
```

Each piece plane is 1.0 where a piece of that type and color exists, 0.0 elsewhere. Castling planes are uniformly 1.0 or 0.0 (either the right exists or it doesn't). En passant marks the single target square if available.

**Why this shape:** The 8×8 grid maps naturally to convolutional filters. 12 piece planes fully describe material without ambiguity. The 5 state planes (turn + castling + en passant) capture the full game state that affects move legality — without them, the model couldn't distinguish positions that look identical on the board but have different legal moves.

This encoding is similar to the one used in AlphaZero's original paper, simplified by omitting history planes (which capture repetition for draw detection — unnecessary for a value-only network trained on outcomes).

---

## 6. Model Architecture (CNN Value Network)

```
Input:  (batch, 18, 8, 8)

Conv2d(18 → 64,   kernel=3, padding=1)  → BatchNorm2d → ReLU   # (batch, 64,  8, 8)
Conv2d(64 → 128,  kernel=3, padding=1)  → BatchNorm2d → ReLU   # (batch, 128, 8, 8)
Conv2d(128 → 128, kernel=3, padding=1)  → BatchNorm2d → ReLU   # (batch, 128, 8, 8)
Conv2d(128 → 64,  kernel=1)             → BatchNorm2d → ReLU   # (batch, 64,  8, 8)  ← 1×1 bottleneck

Flatten                                                          # (batch, 4096)
Linear(4096 → 256) → ReLU
Dropout(0.3)
Linear(256 → 1)
Sigmoid

Output: (batch, 1)  — white win probability in [0, 1]
```

**Architectural choices:**

- **3×3 convolutions:** standard for spatial pattern recognition. By the third layer the receptive field covers the entire board (3+2+2 = 7 squares of radius), sufficient to detect common tactical patterns (forks, pins, discovered attacks).
- **BatchNorm on every conv layer:** essential for training stability on binary input planes. Without normalization, the all-zeros or all-ones planes cause unstable gradients in early layers.
- **1×1 bottleneck conv:** recombines 128 feature maps into 64 before the expensive flatten+linear layers, reducing parameters by ~8× at that transition without losing expressive power.
- **Dropout(0.3):** primary regularization mechanism. With millions of training positions, overfitting to specific openings or player styles is a real risk.
- **Sigmoid output:** bounds output to (0, 1), directly interpretable as a probability. Consistent with BCELoss during training.
- **~1.5M parameters:** large enough to learn real positional patterns; small enough that inference takes <1ms on CPU per position, which is critical for MCTS (see below).

---

## 7. Training Setup

- **Framework:** PyTorch
- **Loss:** `BCELoss` (binary cross-entropy). The output is a sigmoid scalar; labels are in `{0.0, 0.5, 1.0}`. BCELoss handles soft targets (draws as 0.5) correctly — the network is encouraged toward "roughly equal" for drawn positions.
- **Optimizer:** Adam, `lr=1e-3`. No weight decay (dropout handles regularization).
- **Batch size:** 512
- **Data format:** HDF5 — supports chunked random access for DataLoader shuffling, files larger than RAM, and float32 arrays natively.
- **Best model selection:** save checkpoint whenever validation loss improves (not the final epoch — avoids overfitting the last epoch).

---

## 8. Inference: MCTS

The trained value network is not used greedily at game time. Instead, **Monte Carlo Tree Search (MCTS)** uses it to explore move trees.

### Why MCTS adds strength beyond greedy evaluation

A greedy value network looks **one move ahead**: score all legal moves, pick the highest. This fails when a move looks good immediately but leads to disaster two moves later.

MCTS explores **multiple moves deep**. At each node it builds a tree of future positions, using the value network to score only the **leaf positions** (not the current one). By exploring promising lines 3–5 moves ahead and averaging the value network's estimates, MCTS:

1. **Averages out evaluation errors** — the value network might misjudge one position, but across 5 positions in a line, random errors cancel. Consistently strong lines score consistently high.
2. **Models the opponent** — at opponent nodes, MCTS assumes the opponent picks their best response. You're not finding moves that look good in isolation — you're finding moves that look good even against optimal opposition.

This is why adding MCTS to a mediocre neural network produces a dramatic Elo gain with zero additional training.

### MCTS algorithm (UCT variant)

Each simulation:
1. **Selection** — from root, descend by UCB1 score until a leaf is reached
2. **Expansion** — add all legal moves from the leaf as child nodes
3. **Evaluation** — call the value network on the leaf position
4. **Backpropagation** — propagate the value back up to the root, updating visit counts

**UCB1 formula:** `value + C × sqrt(parent_visits) / (1 + visits)`

where `C = √2 ≈ 1.41` (theoretical optimum from the UCT paper). This balances exploiting known good moves vs. exploring less-visited ones.

**Final move selection:** the move with the most visits (not highest value). Visit count is more robust — a high-value but high-variance move accumulates fewer visits than a consistently strong move.

**Simulations per move:** 150 (configurable). At ~1ms per value network inference on CPU, 150 simulations ≈ 150–200ms per move. Well within rapid time controls. For bullet, reduce to 50.

### Why no policy network (yet)

A policy network would predict which moves are worth exploring, letting MCTS skip bad moves entirely and spend its simulation budget on promising lines. This is what AlphaZero does and it dramatically improves MCTS efficiency.

We don't have one yet. Without a policy network, MCTS expands all legal moves equally and relies on UCB1 to focus exploration over time. This is slower to converge per simulation but still produces much stronger play than greedy evaluation. A policy network is a natural next step once the value network is trained and working.

---

## 9. Connection to AlphaZero

Our approach deliberately mirrors AlphaZero's structure in a scaled-down form:

| AlphaZero | yuki-bot |
|---|---|
| Self-play games, outcome labels | Human games (2000+ Elo rapid), outcome labels |
| Combined policy + value network | Value network only (policy = future work) |
| MCTS with 800 simulations, policy-guided | MCTS with 150 simulations, value-guided |
| 5,000 TPUs, 44M self-play games | Consumer hardware, Lichess database |
| No human knowledge injected | Human game patterns as starting point |

The key shared principle: **labels come from game outcomes, not engine evaluations**. The model is forced to discover chess knowledge independently rather than approximating an existing engine.

AlphaZero's result — surpassing Stockfish with zero prior chess knowledge — was possible because self-play with MCTS generates clean, high-quality training signal at scale. We start with human games as a substitute for that scale, trading compute for existing human knowledge. If we wanted to go further, a self-play loop (model plays itself, retrains on the games) would be the natural next step.

---

## 10. What We Deliberately Did Not Do

- **No Stockfish position evaluations as labels** — would reduce the model to a Stockfish approximator
- **No blitz/bullet data** — time-pressure blunders corrupt outcome labels
- **No supervised move prediction** — penalizes equally good moves, creates label noise
- **No minimax/alpha-beta (Phase 2 skipped)** — we went directly to neural network evaluation; classical search is an intermediate step we don't need
- **No policy network yet** — adds complexity before we know the value network works; add it when MCTS efficiency becomes the bottleneck
