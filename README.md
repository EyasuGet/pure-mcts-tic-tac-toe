# Pure MCTS for Tic-Tac-Toe

A clean, standard-library Python implementation of **Pure Monte Carlo Tree Search** for Tic-Tac-Toe. This codebase details the design of core components including immutable state management, search-tree data structures, Upper Confidence Bound for Trees (UCT) selection, lazy expansion, random rollouts, zero-sum negamax backpropagation, and tree reuse optimization.

---

## 1. System Architecture & Project Structure

```
project/
├── game/
│   ├── board.py            # Board constants, win lines, and state helpers
│   └── tic_tac_toe.py      # Immutable GameState environment
├── mcts/
│   ├── node.py             # Tree Node data structure & statistics
│   ├── uct.py              # UCT calculation & selection policy
│   └── mcts.py             # 4-phase search engine & tree reuse manager
├── agents/
│   ├── random_agent.py     # Uniform-random baseline agent
│   └── mcts_agent.py       # Wrapper connecting MCTS engine to agent API
├── experiments/
│   ├── common.py           # Game loop runner, tournament suite & metrics aggregation
│   ├── simulation_budget.py# Experiment 1: Budget scaling benchmark
│   └── tree_reuse.py       # Experiment 2: Tree reuse ablation benchmark
├── tests/                  # 64 unit tests (game, node, mcts, tree reuse)
├── results/                # Measured JSON benchmark results
├── main.py                 # CLI entry point (demo & experiment launcher)
└── README.md
```

Run tests and experiments from project root:

```bash
python3 -m unittest discover -s tests -t .   # Run unit tests (64 tests)
python3 -m experiments.simulation_budget --games 60
python3 -m experiments.tree_reuse --games 80 --hth-games 100
python3 main.py [--demo | --full]
```

---

## 2. Game Environment Component (`game/`)

The `game/` module provides a decoupled, immutable Tic-Tac-Toe environment.

### `game/board.py`
- **Constants**: `EMPTY = 0`, `X = 1`, `O = -1`. Player negation (`-p`) swaps turn between `X` and `O`.
- **`WIN_LINES`**: Tuple of 8 winning index trios (3 rows, 3 columns, 2 diagonals).
- **`LINES_THROUGH_CELL`**: Pre-computed lookup table mapping cell index $0..8$ to the subset of winning lines passing through it. Used by rollouts to optimize terminal state checks.
- **Pure Helpers**: `winner_of(board)`, `is_full(board)`, `is_terminal(board)`, and `player_name(player)`.

### `game/tic_tac_toe.py` — `GameState`
- **Immutability & Memory**: Uses `__slots__ = ("board", "player")` where `board` is a 9-element tuple of ints (`0`, `1`, `-1`) in row-major order (`0..8`), and `player` is the current player (`+1` or `-1`).
- **`new_game(first_player=X)`**: Class method instantiating empty state `((0,)*9, first_player)`.
- **`legal_actions()`**: Returns a tuple of empty cell indices in ascending order.
- **`apply(action)`**: Validates bounds and cell occupancy, returning a **new** `GameState` with the updated board and toggled player (`OTHER_PLAYER[self.player]`). Never mutates the original object.
- **`winner()`, `is_terminal()`, `is_draw()`**: Terminal evaluation wrappers.
- **`score_for(player)`**: Returns zero-sum reward from `player`'s perspective (`+1` win, `-1` loss, `0` draw).
- **Hashing & Equivalence**: Defines `__eq__` and `__hash__` on `(self.board, self.player)` so states can be hashed and compared across search iterations.

---

## 3. Tree Node Component (`mcts/node.py`)

The `Node` class represents a position within the MCTS search tree.

- **Attributes**:
  - `state`: The `GameState` at this node.
  - `parent`: Reference to parent `Node` (`None` for root).
  - `action`: Move integer ($0..8$) taken from parent to reach this node.
  - `children`: List of expanded child `Node` instances.
  - `untried_actions`: List of legal actions not yet expanded. Shuffled upon creation if `rng` is supplied.
  - `visits` ($N$): Number of simulations passing through this node.
  - `wins` ($W$): Accumulated reward from **this node's player perspective**.
- **Derived Properties**:
  - `player`: `self.state.player` (the player to move at this node).
  - `q`: Mean value $W / N$ (returns `0.0` if `visits == 0`).
  - `is_fully_expanded()`: Returns `True` when `untried_actions` is empty.
- **Tree Utilities**:
  - `subtree_size()`: Computes total node count rooted at this node (1 + sum of children subtree sizes).
  - `find_child_with_state(state)`: Searches `self.children` for a child matching `state`, supporting subtree lookup during tree reuse.

---

## 4. UCT Policy Component (`mcts/uct.py`)

Selection uses the Upper Confidence Bound for Trees (UCT) formula to balance exploration and exploitation.

### `uct_score(parent_visits, child_visits, child_q, c_param)`
- **Formula**:
  $$UCT(s,a) = -Q_{child} + c \cdot \sqrt{\frac{\ln N(s)}{N(s,a)}}$$
- **Negamax Inversion**: Because parent and child represent opposing players, `mean_value = -child_q`. A high positive $Q$ for the child (opponent winning) translates to a low score for the parent chooser.
- **Unvisited Priority**: Returns `float("inf")` if `parent_visits == 0` or `child_visits == 0`, guaranteeing unvisited children are prioritized.

### `select_best_child(node, c_param)`
- Iterates over `node.children`, evaluating `uct_score()` for each child with parent visits `node.visits`.
- Selects the child with the highest score. Deterministic tie-breaking preserves expansion order.

---

## 5. MCTS Search Engine Component (`mcts/mcts.py`)

The `MCTS` class orchestrates search iterations and tree operations.

### Public Methods
- `__init__(simulations=1000, exploration=1.4, use_tree_reuse=False, seed=None, rng=None)`
- `search(state, simulations=None)`: Main entry point. Prepares root, runs `simulations` iterations, and selects best action.
- `reset()` / `reset_stats()`: Resets tree and search metric counters (`simulations_run`, `nodes_created`, `depth_total`, `reuse_hits`, `reuse_misses`, `reused_nodes`).

### The Four MCTS Phases (`_run_simulations`)
1. **Selection (`_select(node)`)**: Descends from `node` using `select_best_child` until encountering a node that is terminal or not fully expanded. Tracks selection depth.
2. **Expansion (`_expand(node)`)**: Pops the first action from `node.untried_actions`, creates a new child `Node` for `node.state.apply(action)`, attaches it to `node.children`, and increments `nodes_created`.
3. **Simulation / Rollout (`_rollout(state)`)**: Plays a uniform-random game from `state` to terminal using optimized `LINES_THROUGH_CELL` inline checks. Returns outcome (`+1`, `-1`, or `0`) from `state.player`'s view.
4. **Backpropagation (`_backpropagate(node, value)`)**: Traverses up from `node` to root. Increments `node.visits`, adds `value` to `node.wins`, and flips sign (`value = -value`) at each step up to parent.

---

## 6. Final Action Selection Component

After simulations complete, move selection is performed by `_select_best_action()`:

- **Policy**: Selects the child with maximum visit count:
  $$a^* = \arg\max_{a} N(s, a)$$
- **Root Advancement**: Sets `best.parent = None` and updates `self.root = best` to prepare the subtree for tree reuse on subsequent turns.
- **Fallback**: If `self.root.children` is empty (e.g. 0 simulations), returns the first available action in `untried_actions` or `legal_actions()`.

---

## 7. Tree Reuse Component (`_reuse_root`)

When enabled (`use_tree_reuse=True`), the engine preserves statistics across consecutive moves within a game:

1. **Subtree Promotion**: When `search(state)` is called for a new turn, `_reuse_root(state)` inspects `self.root` (which holds the position after our move).
2. **Lookup**: Searches `self.root.find_child_with_state(state)` for the opponent's reply.
3. **Hit**: If matching child exists, sets `child.parent = None`, promotes `child` to `self.root`, preserves its entire subtree (visit counts, rewards, children), and increments `reuse_hits` and `reused_nodes`.
4. **Miss**: If missing (unsearched reply), increments `reuse_misses` and initializes a new root (`new_tree(state)`).

---

## 8. Agent Interfaces Component (`agents/`)

Wraps the core game and engine modules into uniform player interfaces.

- **`agents/random_agent.py` — `RandomAgent`**:
  - `choose_move(state)`: Selects action via `rng.choice(state.legal_actions())`.
  - `new_game(seed=None)`: Re-seeds RNG for test reproducibility.
- **`agents/mcts_agent.py` — `MCTSAgent`**:
  - `choose_move(state)`: Delegates to `self.engine.search(state)`.
  - `new_game(seed=None)`: Instantiates a fresh `MCTS` engine instance per game (ensuring tree reuse never leaks across games).

---

## 9. Experiments & Runner Component (`experiments/` & `main.py`)

### `experiments/common.py`
- **`play_game(agent_x, agent_o, seed)`**: Plays one game between two agents, measures move execution time with `time.perf_counter()`, and gathers final engine statistics.
- **`run_tournament(...)`**: Plays `games` tournament matches, alternating starting players ($X$/$O$) when `swap=True`, aggregating win/draw/loss counts, timings, and search statistics via `_merge_stats()`.

### Experiment Benchmarks
- **`experiments/simulation_budget.py`**: Runs `MCTSAgent` against `RandomAgent` across budget sizes (100, 500, 1000, 5000, 10000) and saves JSON results under `results/simulation_budget.json`.
- **`experiments/tree_reuse.py`**: Evaluates reuse vs. non-reuse MCTS engines across budget configurations and head-to-head setups, saving output to `results/tree_reuse.json`.

### `main.py`
- Command-line runner for interactive demos (`--demo`) or full experiment suites (`--full`).

---

## 10. Experiments & Findings

Both experiments use fixed seeds throughout (every game and every engine is seeded), so all numbers are reproducible; raw JSON is saved under `results/`.

### Experiment 1 — Simulation Budget (Baseline MCTS vs Random)

`python3 -m experiments.simulation_budget --games 60` — each budget plays 60 games (30 as X, 30 as O) against the uniform-random player:

| budget | win% | draw% | loss% | avg moves | time/move | nodes/game | sims/game | depth |
|--------|------|-------|-------|-----------|-----------|------------|-----------|-------|
| 100    | 86.7 | 8.3   | 5.0   | 6.08      | 0.002 s   | 233        | 323       | 1.44  |
| 500    | 91.7 | 8.3   | 0.0   | 5.97      | 0.009 s   | 907        | 1600      | 2.28  |
| 1000   | 93.3 | 6.7   | 0.0   | 5.97      | 0.017 s   | 1605       | 3200      | 2.66  |
| 5000   | 95.0 | 5.0   | 0.0   | 5.83      | 0.094 s   | 4813       | 15750     | 3.80  |
| 10000  | 90.0 | 10.0  | 0.0   | 5.98      | 0.192 s   | 6773       | 32000     | 4.24  |

**Analysis**: 100 simulations suffices to beat random play consistently. Beyond ~500 simulations, performance saturates as Tic-Tac-Toe is effectively solved; additional budget increases search cost (nodes created and selection depth) without adding win rate.

### Experiment 2 — Tree Reuse

#### Part A: Same Budget, Same Opponent (`--games 80`)

Both configurations vs. random player with identical per-game seeds:

| config | budget | win% | draw% | loss% | time/move | total time | nodes/game | reused nodes/game | reuse hits | misses |
|--------|--------|------|-------|-------|-----------|------------|------------|-------------------|------------|--------|
| no-reuse | 500 | 92.5 | 7.5 | 0.0 | 0.0084 s | 2.16 s | 909 | — | — | — |
| reuse    | 500 | 93.8 | 6.2 | 0.0 | 0.0084 s | 2.20 s | 875 | 44 | 181 | 0 |
| no-reuse | 1000 | 95.0 | 5.0 | 0.0 | 0.0175 s | 4.47 s | 1606 | — | — | — |
| reuse    | 1000 | 93.8 | 6.2 | 0.0 | 0.0176 s | 4.57 s | 1548 | 73 | 180 | 0 |
| no-reuse | 2000 | 88.8 | 11.2 | 0.0 | 0.0362 s | 9.41 s | 2737 | — | — | — |
| reuse    | 2000 | 93.8 | 6.2 | 0.0 | 0.0365 s | 9.53 s | 2606 | 155 | 181 | 0 |

- **Node Savings**: Tree reuse consistently reduces node creation by 3.8%–5.1% per game (909 vs 875, 1606 vs 1548, 2737 vs 2606).
- **Hit Rate**: ~180 of ~185 turn-boundary searches hit reusable subtrees with 0 misses.

#### Part B: Head-to-Head Equal Budgets (`--hth-games 100` per side)

Reuse vs. no-reuse engines playing both sides:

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

At budget 100, **reuse outplays no-reuse when moving first (28.0% vs 18.0% wins as X)** because preserved subtree visits act as effective extra budget.

---

## 11. Metrics Collected

`MCTS.stats()` reports per configuration:
- `simulations`: Total simulation iterations performed.
- `nodes_created`: Total search tree nodes instantiated.
- `tree_size`: Node count of active search tree.
- `avg_selection_depth`: Average depth reached during Selection phase.
- `reuse_hits`, `reuse_misses`: Subtree reuse hit/miss counters.
- `reused_nodes`: Subtree node count preserved across promotions.

---

## 12. Test Suite Overview

64 unit tests (`python3 -m unittest discover -s tests -t .`):
- **`tests/test_game.py`**: Legal action generation, valid/invalid state applications, terminal checks (win, loss, draw), and state hashing/equality.
- **`tests/test_node.py`**: Default initialization, action shuffling, expansion state checking, $W/N$ ratio calculation, subtree accounting, and state lookup.
- **`tests/test_mcts.py`**: UCT score calculations, infinite priority for unvisited nodes, negamax sign flipping, rollout evaluation, backpropagation, and tree reuse invariants.

---

## 13. Scalability Context: Tic-Tac-Toe vs. Go

In Go, tree reuse is a critical optimization: games last hundreds of moves, searches build tens of thousands of nodes, and subtrees represent significant compute time. 

In Tic-Tac-Toe, state space is small (at most 9 moves, 765 unique positions). Searches complete in milliseconds, so win rates saturate at small simulation budgets ($\approx 500$). The node savings ($\approx 5\%$) and low-budget edge (at 100 simulations) demonstrate the mechanics of tree reuse, scaling in magnitude as state spaces grow.

---

## 14. Concept-to-Code Mapping Table

| Concept | Implementation Location |
|---|---|
| Four Phases (Select, Expand, Rollout, Backprop) | `mcts/mcts.py` (`_select`, `_expand`, `_rollout`, `_backpropagate`) |
| UCT Formula & Unvisited Priority | `mcts/uct.py` (`uct_score`, `select_best_child`) |
| Lazy Expansion (1 child / iteration) | `mcts/mcts.py` (`_expand`) & `mcts/node.py` (`untried_actions`) |
| Negamax Perspective ($V_{parent} = -V_{child}$) | `mcts/node.py` ($W/N$ definition) & `mcts/mcts.py` (`_backpropagate`) |
| Action Selection ($\arg\max_a N(s,a)$) | `mcts/mcts.py` (`_select_best_action`) |
| Tree Reuse & Subtree Promotion | `mcts/mcts.py` (`_select_best_action`, `_reuse_root`) |
| Action Masking | `game/tic_tac_toe.py` (`GameState.legal_actions`) |