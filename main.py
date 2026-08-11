"""Entry point: demo game + the two experiments.

Usage::

    python main.py            # demo game + quick experiments
    python main.py --full     # full-size experiments (takes a while)
    python main.py --demo     # demo game only
"""

import argparse

from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from experiments import simulation_budget, tree_reuse
from experiments.common import play_game


def run_demo():
    print("=== Demo: Pure MCTS (1000 sims, tree reuse) vs random ===")
    mcts = MCTSAgent(simulations=1000, use_tree_reuse=True, seed=0)
    rnd = RandomAgent(seed=1)
    result = play_game(mcts, rnd, seed=42)
    winner = result["winner"]
    who = {1: "X (Pure MCTS)", -1: "O (random)"}.get(winner, "draw")
    print(f"result: {who}, {len(result['moves'])} moves")
    print("move sequence:", result["moves"])
    print("MCTS stats:", result["stats"]["x"])
    print()


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--full", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_demo()
    if not args.demo:
        if args.full:
            simulation_budget.main(games=200)
            tree_reuse.main(games=200)
        else:
            simulation_budget.main(games=40, budgets=(100, 1000, 10000))
            tree_reuse.main(games=50, budgets=(500, 1000),
                            head_to_head_games=60)
            print("\nQuick run done; --full runs the complete experiment set.")
        print("JSON results under results/.")