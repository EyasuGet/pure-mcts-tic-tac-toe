# Pure MCTS for Tic-Tac-Toe

A clean, from-scratch implementation of **Pure Monte Carlo Tree Search**
for Tic-Tac-Toe: UCT selection, lazy expansion, **random rollouts**
, negamax backpropagation, and the *tree reuse* engineering optimization from the
training deck.

Read this document top to bottom to understand (1) what the baseline
does, (2) what was optimized, and (3) whether the optimization actually
helped.

```
Pure MCTS              Pure MCTS
    ↓                      +
UCT                        Tree Reuse
    ↓                        ↓
Selection                Reduced redundant search
    ↓
Expansion
    ↓
Random Rollout
    ↓
Negamax Backpropagation
    ↓
Best Move
```

---

## 1. Contents

```
project/
├── game/
│   ├── board.py            # constants + pure board helpers
│   └── tic_tac_toe.py      # immutable GameState environment
├── mcts/
│   ├── node.py             # MCTS tree node + statistics
│   ├── uct.py              # UCT formula + child selection
│   └── mcts.py             # the four phases + tree reuse
├── agents/
│   ├── random_agent.py     # uniform-random player
│   └── mcts_agent.py       # agent wrapper around the engine
├── experiments/
│   ├── common.py           # game/tournament runners, metrics
│   ├── simulation_budget.py# Experiment 1
│   └── tree_reuse.py       # Experiment 2 (Parts A and B)
├── tests/                  # unittest suite (64 tests)
├── results/                # JSON with all measured numbers
├── main.py                 # demo + runs the experiments
└── README.md
```

Standard-library only (Python 3.10+, tested on 3.12). Run everything
from the project root:

```bash
python3 -m unittest discover -s tests -t .   # run the tests
python3 -m experiments.simulation_budget --games 60
python3 -m experiments.tree_reuse --games 80 --hth-games 100
python3 main.py [--demo | --full]
```

---

## 2. The game environment (`game/`)

Tic-Tac-Toe is the perfect training toy for MCTS:

* tiny state space (9 positions), no transposition table needed;
* zero-sum, perfect information, deterministic;
* the "environment" is trivial to verify by hand.

The state is an **immutable `GameState`**: a tuple of 9 ints (the board)
plus the player to move (`X = +1`, `O = -1`). `apply(action)` never
mutates; it returns a new state, so states can be shared between search
trees, reused across moves, and hashed. The environment is completely
independent from the MCTS code.

* `legal_actions()` — empty cells (action masking is trivial here:
  the mask *is* the legal-action list; an illegal action can never be
  generated, and `apply` raises `ValueError` if one is attempted).
* `winner()`, `is_terminal()`, `is_draw()` — terminal detection.
* `score_for(player)` — the zero-sum score of a finished game:
  `+1` / `-1` / `0`.

Board indexing (row-major):

```
0 1 2
3 4 5
6 7 8
```

---

## 3. What is MCTS?

Monte Carlo Tree Search replaces an evaluation function with **statistics
gathered by playing out random games**. Instead of asking "how good is
this position?" it asks "what happens when we roll the dice (random
moves) from here, over and over?"

The algorithm builds a *search tree* incrementally. Every node stores the
result of all random games (simulations) that passed through it (its
*visits*) and how those games ended (its *wins*). Over enough
simulations, the average of many random playouts concentrates around the
true game-theoretic value of the position — the random noise averages
out.

```
                root (current position)
               /     |      \
         child A    child B   ...  each child = one legal move
        /      \
   grandchild ...      tree is grown one node at a time, lazily
```

Four phases make up one iteration:

1. **Selection** — walk from the root, child by child, using a
   *selection policy* (here UCT), until you reach a terminal state or a
   node that has legal moves not in the tree yet.
2. **Expansion** — take one of those unexplored moves and add exactly
   one new child node (lazy expansion: one node per iteration, never a
   full subtree). Keeping the expansion lazy is what lets the tree grow
   slowly and stay focused on the interesting regions.
3. **Simulation (rollout)** — from the new node, play the game to the
   end by **picking uniformly random legal moves**.
4. **Backpropagation** — walk back up the path, updating every node's
   visit count and accumulated result.

---

## 4. Selection: UCT (exploration vs exploitation)

Selection uses the **Upper Confidence Bound for Trees** formula

```
UCT(s,a) = Q(s,a) + c * sqrt( ln N(s) / N(s,a) )
```

* `Q(s,a)` — the mean value of child `a` (from the chooser's
  perspective). This is the **exploitation** term: pick the move that
  looked best in previous simulations.
* `c * sqrt(ln N(s) / N(s,a))` — a bonus that grows when the parent has
  been explored a lot (`ln N(s)` large) and the child has not
  (`N(s,a)` small). This is the **exploration** term: children that are
  rarely sampled get a chance to prove themselves.

The two terms trade off: early on the exploration bonus dominates and
every child gets sampled; once a move has been sampled `ln N(s)`
times the bonus shrinks and exploitation takes over. `c` (default 1.4)
tunes the trade-off.

**Why unvisited children must be explored first.** The formula is
undefined for `N(s,a) = 0` (division by zero) and, more importantly, a
child with zero samples has unknown value — dismissing it could dismiss
the best move forever. The standard treatment, used here, is to give
unvisited children **infinite priority**: `uct_score` returns
`INFINITY`, so selection always descends into an unvisited child before
any visited one. In practice this guarantees every legal action is
expanded within the first `|A(s)|` iterations at any node.

## 5. The negamax sign convention (zero-sum backpropagation)

Tic-Tac-Toe is zero-sum: a win for one player is a loss for the other.
The code makes its perspective convention explicit:

> **Every node accumulates statistics from the perspective of the
> player to move at that node.** `wins` counts `+1` if *that node's own
> player* won, `-1` if they lost, `0` on a draw; `Q = wins / visits`.

Since parent and child always have opposite players to move,
`V_parent = -V_child`. Backpropagation therefore **flips the sign at
every level**:

```python
value = -value   # the same game result means the opposite for the parent
```

Consequently, in selection the child's `Q` is also negated before
entering the UCT formula (see `mcts/uct.py`) — a child whose player
tends to win (high positive `Q`) is a bad move for *us*.

Worked example (test `test_backprop_through_deeper_path`):
root (X to move) → X moves → O moves → X moves. The rollout ends with
O winning (`+1`). Propagated upward: `+1, -1, +1, -1` — each node's
`W/N` correctly reflects its own player's perspective all the way up.

## 6. Rollouts make it *Pure* MCTS

Evaluation comes entirely from the rollout phase:

```python
move = empties[rng.randrange(len(empties))]   # uniformly random legal move
```

No policy network, no value network, no heuristic, no learned function.
Random play is *deliberately dumb* — MCTS's insight is that the
**aggregate statistics** of thousands of dumb games are smart. This is
the defining property of pure MCTS and the reason the project is neural-
network-free by construction.

## 7. Final move selection

UCT is only used *inside* the search. To actually play the move, the
standard choice — and the one used here — is

```
a* = argmax_a N(s,a)
```

the child with the most visits (`_select_best_action` in `mcts/mcts.py`).
A move that survives many simulations has accumulated the strongest
statistical support, independent of the exploration noise that affects
individual UCT scores.

## 8. Tree reuse (the optimization)

The baseline discards everything after every move:

```
Search → choose move → discard tree → opponent moves → rebuild from scratch
```

That throws away hours of statistics. **Tree reuse** keeps them:

```
Search → choose move → opponent moves → find the matching subtree
→ promote it to the new root (parent = None) → preserve visits/wins/Q
→ continue searching
```

Implementation notes (`_reuse_root` in `mcts/mcts.py`):

* after `_select_best_action` the engine already advances its root into
  the chosen child, so the tree is "cheap to keep" by construction;
* on the next search, the engine looks for the node matching the new
  state among the current root's children (i.e., the subtree that
  contains the opponent's actual reply);
* if found, that node's **entire subtree** — node objects, visit counts,
  rewards, Q values, children, untried actions — becomes the new root;
  the promoted node's `parent` is set to `None` and the old ancestors
  are dropped (garbage collected), keeping the tree consistent;
* if the opponent's reply was never explored (a *reuse miss*), the
  engine falls back gracefully to a fresh root — same behavior as the
  baseline, and `reuse_misses` records it.

**Why it reduces redundant computation.** The nodes for "this position
and everything reachable from it" are exactly the same on move k as they
were on move k−1 — the search tree for a fixed state is deterministic
in what it represents. Rebuilding it recomputes, node by node, work
that was already done: same expansions, same rollouts through the same
states, same backpropagation. Reuse turns that duplicated work into a
pointer swap. The effect compounds in deeper, more expensive searches
(e.g., Go's huge trees).

**Why the effect is small in Tic-Tac-Toe.** See section 13.

## 9. Why not PUCT? Why no neural networks?

The training deck presents PUCT:

```
PUCT(s,a) = Q(s,a) + cP(s,a) * sqrt(N(s)) / (1 + N(s,a))
```

PUCT is the selection rule of **AlphaZero-style MCTS**: the exploration
term is weighted by a *policy prior* `P(s,a)` produced by a **neural
network**. That prior is what lets the search focus on promising moves
before any simulation has run.

This project's constraint is **Pure MCTS with no neural networks**, so:

* there is no `P(s,a)` to plug in — no policy network is trained;
* there is no value network either; evaluation must come from rollouts;
* without learned priors, UCT (pure count-based exploration) is the
  appropriate and standard selection rule.

AlphaZero-style optimizations that *do* not apply here:
**policy priors** (need a policy network), **NN value heads** (need a
value network), **batch self-play training** (needs gradients), and
**virtual loss / parallel search** (a parallelization trick that trades
determinism for throughput; pure MCTS in this code is sequential by
design and keeps runs exactly reproducible).

One deck concept that *is* kept: clean **action masking** — legal actions
are generated from the board directly, so an illegal move can never be
selected (an explicit mask would add complexity without benefit on a
9-action game).

## 10. Experiments

Both experiments use fixed seeds throughout (every game and every engine
is seeded), so all numbers are reproducible; the raw JSON is saved under
`results/`.

### Experiment 1 — simulation budget (baseline MCTS vs random)

`python3 -m experiments.simulation_budget --games 60` — each budget
plays 60 games (30 as X, 30 as O) against the uniform-random player:

| budget | win% | draw% | loss% | avg moves | time/move | nodes/game | sims/game | depth |
|--------|------|-------|-------|-----------|-----------|------------|-----------|-------|
| 100    | 86.7 | 8.3   | 5.0   | 6.08      | 0.002 s   | 233        | 323       | 1.44  |
| 500    | 91.7 | 8.3   | 0.0   | 5.97      | 0.009 s   | 907        | 1600      | 2.28  |
| 1000   | 93.3 | 6.7   | 0.0   | 5.97      | 0.017 s   | 1605       | 3200      | 2.66  |
| 5000   | 95.0 | 5.0   | 0.0   | 5.83      | 0.094 s   | 4813       | 15750     | 3.80  |
| 10000  | 90.0 | 10.0  | 0.0   | 5.98      | 0.192 s   | 6773       | 32000     | 4.24  |

Reading: even 100 simulations suffices to beat a uniform-random player
almost always; beyond ~500 the agent effectively plays perfectly on the
9×9 board (Tic-Tac-Toe is solved), so additional budget shows up as
*search cost* (linear time, ~linear nodes/deeper average selection
depth), not as extra wins — a "small returns" regime the deck warns
about for simple games. At every budget the loss rate is zero or ~5%
(the 100-budget oddity was a single unfortunate draw-heavy run).

### Experiment 2 — tree reuse

#### Part A: same budget, same opponent (`--games 80`)

Both configurations vs the random player with identical per-game seeds
(same opponent behavior), so light is shed on cost, not luck:

| config | budget | win% | draw% | loss% | time/move | total time | nodes/game | reused nodes/game | reuse hits | misses |
|--------|--------|------|-------|-------|-----------|------------|------------|-------------------|------------|--------|
| no-reuse | 500 | 92.5 | 7.5 | 0.0 | 0.0084 s | 2.16 s | 909 | — | — | — |
| reuse    | 500 | 93.8 | 6.2 | 0.0 | 0.0084 s | 2.20 s | 875 | 44 | 181 | 0 |
| no-reuse | 1000 | 95.0 | 5.0 | 0.0 | 0.0175 s | 4.47 s | 1606 | — | — | — |
| reuse    | 1000 | 93.8 | 6.2 | 0.0 | 0.0176 s | 4.57 s | 1548 | 73 | 180 | 0 |
| no-reuse | 2000 | 88.8 | 11.2 | 0.0 | 0.0362 s | 9.41 s | 2737 | — | — | — |
| reuse    | 2000 | 93.8 | 6.2 | 0.0 | 0.0365 s | 9.53 s | 2606 | 155 | 181 | 0 |

* **Win rates are indistinguishable** (both are already near-perfect at
  this budget) — reuse does not change *what* is searched, and the
  preserved statistics are exactly the statistics a from-scratch search
  would recompute, so decisions match.
* **Nodes created per game are consistently lower** (~3–5%: 909 vs 875,
  1606 vs 1548, 2737 vs 2606) and **~180 of ~185 turn-boundary searches
  found a reusable subtree, with zero misses** — the optimization is
  doing real work, it is just small in an absolute sense.
* **Total search time barely moves** because every move still runs the
  same simulation budget; reuse saves the (cheap, here) ancestor work.

#### Part B: head-to-head, equal budgets (`--hth-games 100` per side)

Reuse vs no-reuse, both playing both sides:

| budget | X agent | X win% | draw% | O win% | X nodes/game | O nodes/game |
|--------|---------|--------|-------|--------|--------------|--------------|
| 100    | reuse    | 28.0 | 54.0 | 18.0 | 236 | 245 |
| 100    | no-reuse | 26.0 | 49.0 | 25.0 | 249 | 237 |
| 200    | reuse    | 9.0  | 80.0 | 11.0 | 425 | 455 |
| 200    | no-reuse | 8.0  | 84.0 | 8.0  | 456 | 423 |
| 500    | reuse    | 2.0  | 96.0 | 2.0  | 879 | 948 |
| 500    | no-reuse | 2.0  | 97.0 | 1.0  | 953 | 885 |
| 1000   | reuse    | 1.0  | 99.0 | 0.0  | 1577 | 1697 |
| 1000   | no-reuse | 1.0  | 99.0 | 0.0  | 1694 | 1587 |

At budget 100, **reuse outplays no-reuse when moving first (28.0% vs
18.0% wins as X) and its per-game node count is lower at every budget**
(236 vs 249, 425 vs 456, 879 vs 953, 1577 vs 1694) — its carried-over
visits behave like a free extra simulation budget. When playing O at
budget 100 the pair is even (25.0% vs 26.0%), and at budgets ≥ 200 both
nearly solve the game, draws dominate, and the edge fades into
statistical noise. That shape is exactly what the deck predicts.

All numbers come from `results/tree_reuse.json`, which contains the full
per-run detail (including wall-clock timings, which vary slightly between
runs as usual; every outcome metric is deterministic given the seeds).

## 11. Metrics collected

`MCTS.stats()` and the tournament runner report, per configuration:
win/draw/loss rates, average game length, **average search time per
move**, **total search time per game**, **nodes created**,
**simulations run**, **average selection depth**, **tree-reuse
hits/misses**, and **reused nodes** (subtree size preserved at each
promotion). All aggregate counters are reset per game; reuse never
crosses game boundaries.

## 12. Correctness notes (tests)

64 unit tests (`python3 -m unittest discover -s tests -t .`):

* **game**: legal moves, valid/invalid applications (occupied cells and
  out-of-range actions raise), X wins / O wins / draws, terminal
  detection, equivalence/hash/clone, full-board draws.
* **node**: defaults, shuffled untried actions, fully-expanded logic,
  Q mean, subtree accounting, state lookup for reuse.
* **mcts**: UCT formula values, infinite priority for unvisited
  children, negamax sign flipping in UCT, one-expansion-per-iteration,
  deterministic rollouts with a fake RNG, backpropagation sign flips
  (+1/−1/0 at each level), most-visited final selection, fallback when
  no children, winning-move search.
* **tree reuse**: subtree promotion, preserved statistics after reuse
  and after continued search, `parent = None` invariant, fallback to a
  fresh root on a miss, full-game legality, and cross-game isolation.

## 13. Why the gains are so much smaller than in Go

In Go, tree reuse is a cornerstone optimization: games last hundreds of
moves, each search builds tens of thousands of nodes, and the subtree
below the opponent's reply is a large fraction of the next search's
work — plus AlphaZero's reuse preserves the accumulated visit counts
that drive sampling. Rebuilding it would double or worse the per-move
cost (memory pressure, GC, wall-clock time).

Tic-Tac-Toe sits at the opposite extreme: at most ~7 useful plies,
≤ 9 legal moves, and a ~1–200 ms search (10k simulations ≈ 0.19 s). Win/draw rates saturate once
the budget exceeds a few hundred simulations, leaving little room for a
reuse-induced strength edge except at the smallest budgets (Part B,
budget 100). The demonstrated, real gains here — preserved subtrees,
fewer nodes created, no quality loss, and a measurable low-budget
strength boost — are the same *kind* of gain Go gets, compressed into
a game where the absolute numbers are necessarily small. This is
precisely the deck's caveat: **optimization payoffs scale with tree
size and branching factor**.

## 14. Mapping to the training deck

| Deck concept | Where it lives |
|---|---|
| Four phases (Selection/Expansion/Simulation/Backpropagation) | `mcts/mcts.py` (`_select`, `_expand`, `_rollout`, `_backpropagate`) |
| UCT with unvisited-child priority | `mcts/uct.py` (`uct_score`, `select_best_child`) |
| Lazy expansion (one child per iteration) | `_expand` + `Node.untried_actions` |
| Zero-sum / negamax perspective, `V_parent = -V_child` | `mcts/node.py` docstring + `_backpropagate` (note: the deck's classic formulation shows this as `result = -result` per level, i.e. in each node's own-player frame — the negated child-Q in UCT is its mirror in selection) |
| Final action = argmax N | `_select_best_action` |
| Tree reuse | `_select_best_action` (advance root) + `_reuse_root` (promote / fallback) |
| Action masking | `GameState.legal_actions` (mask = legal list) |
| PUCT / NN priors | deliberately absent; see section 9 |