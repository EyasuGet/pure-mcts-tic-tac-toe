"""Experiment 1 -- simulation budget.

How does search strength change with the per-move simulation budget?

Run from the project root
    python -m experiments.simulation_budget --games 60
"""

import argparse

from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from .common import run_tournament, print_tournament_table, save_results

DEFAULT_BUDGETS = (100, 500, 1000, 5000, 10000)
RESULTS_PATH = "results/simulation_budget.json"


def row_for(budget, summary):
    games = summary["games"]
    mcts = summary["stats"]["MCTS"]
    return {
        "budget": budget,
        "win%": round(100 * summary["wins"]["MCTS"] / games, 1),
        "draw%": round(100 * summary["draws"] / games, 1),
        "loss%": round(100 * summary["wins"]["Random"] / games, 1),
        "avg_moves": round(summary["avg_game_moves"], 2),
        "time/move(s)": f"{summary['avg_move_time_s']['MCTS']:.3f}",
        "nodes/game": round(mcts["nodes_created_per_game"]),
        "sims/game": round(mcts["simulations_per_game"]),
        "depth": round(mcts.get("avg_selection_depth", 0.0), 2),
    }


def main(games=60, budgets=DEFAULT_BUDGETS, base_seed=0,
         results_path=RESULTS_PATH):
    print(f"Experiment 1: simulation budget (MCTS vs Random, "
          f"{games} games/budget)")
    rows = []
    raw = {}
    for budget in budgets:
        mcts = MCTSAgent(simulations=budget, exploration=1.4,
                         use_tree_reuse=False, seed=base_seed)
        rnd = RandomAgent(seed=base_seed)
        summary = run_tournament(mcts, rnd, games=games, base_seed=base_seed,
                                 labels=("MCTS", "Random"))
        rows.append(row_for(budget, summary))
        raw[budget] = summary
    print_tournament_table(
        rows, "win/draw/loss vs random per simulation budget")
    save_results({"games_per_budget": games, "base_seed": base_seed,
                  "budgets": [int(b) for b in budgets], "results": raw},
                 results_path)
    return raw


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--budgets", type=int, nargs="+",
                        default=list(DEFAULT_BUDGETS))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(games=args.games, budgets=args.budgets, base_seed=args.seed)