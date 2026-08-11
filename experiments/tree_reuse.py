"""Experiment 2 -- tree reuse.

Compares

    Baseline:  Pure MCTS + UCT + random rollouts + NO reuse
    Optimized: Pure MCTS + UCT + random rollouts + tree reuse

Part A -- both configurations vs the random player, same budgets and the
same per-game seeds, so the opponent behaves identically.

Part B -- head-to-head: the optimized engine vs the baseline engine with
equal budgets, each playing both sides.

Run from the project root::

    python -m experiments.tree_reuse --games 80
"""

import argparse

from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from .common import run_tournament, print_tournament_table, save_results

RESULTS_PATH = "results/tree_reuse.json"


def _vs_random_rows(configs, games, base_seed):
    rows = []
    raw = {}
    for name, use_reuse, budget in configs:
        mcts = MCTSAgent(simulations=budget, exploration=1.4,
                         use_tree_reuse=use_reuse, seed=base_seed)
        rnd = RandomAgent(seed=base_seed)
        summary = run_tournament(mcts, rnd, games=games, base_seed=base_seed,
                                 labels=("MCTS", "Random"))
        m_s = summary["stats"]["MCTS"]
        rows.append({
            "config": name,
            "budget": budget,
            "win%": round(100 * summary["wins"]["MCTS"] / games, 1),
            "draw%": round(100 * summary["draws"] / games, 1),
            "loss%": round(100 * summary["wins"]["Random"] / games, 1),
            "time/move(s)": f"{summary['avg_move_time_s']['MCTS']:.4f}",
            "total_time(s)": f"{summary['total_time_s']['MCTS']:.2f}",
            "nodes/game": round(m_s["nodes_created_per_game"]),
            "reused/game": round(m_s.get("reused_nodes", 0) / games),
            "reuse_hits": int(m_s.get("reuse_hits", 0)),
            "reuse_misses": int(m_s.get("reuse_misses", 0)),
        })
        raw[name] = summary
    return rows, raw


def part_a(games=80, budgets=(500, 1000, 2000), base_seed=0):
    print(f"Part A: vs random player -- {games} games per config")
    configs = []
    for budget in budgets:
        configs.append((f"no-reuse {budget}", False, budget))
        configs.append((f"reuse {budget}", True, budget))
    rows, raw = _vs_random_rows(configs, games, base_seed)
    print_tournament_table(rows, "tree reuse vs no reuse against random")
    return {"part": "A (vs random)", "games": games, "base_seed": base_seed,
            "rows": rows, "raw": raw}


def _head_to_head(budgets=(100, 200, 500, 1000), games=100, base_seed=0):
    rows = []
    raw = {}
    for budget in budgets:
        print(f"Part B: head-to-head reuse vs no-reuse, budget={budget}, "
              f"{games} games per side")
        reuse = MCTSAgent(simulations=budget, exploration=1.4,
                          use_tree_reuse=True, seed=base_seed)
        plain = MCTSAgent(simulations=budget, exploration=1.4,
                          use_tree_reuse=False, seed=base_seed)
        for x_label, x_agent, o_agent in [
                ("reuse", reuse, plain),
                ("no-reuse", plain, reuse),
        ]:
            o_label = "no-reuse" if x_label == "reuse" else "reuse"
            summary = run_tournament(x_agent, o_agent, games=games,
                                     base_seed=base_seed,
                                     labels=(x_label, o_label))
            x_s = summary["stats"][x_label]
            o_s = summary["stats"][o_label]
            rows.append({
                "budget": budget,
                "X agent": x_label,
                "X win%": round(100 * summary["wins"][x_label] / games, 1),
                "draw%": round(100 * summary["draws"] / games, 1),
                "O win%": round(100 * summary["wins"][o_label] / games, 1),
                "X time/move(s)": f"{summary['avg_move_time_s'][x_label]:.4f}",
                "O time/move(s)": f"{summary['avg_move_time_s'][o_label]:.4f}",
                "X nodes/game": round(x_s["nodes_created_per_game"]),
                "O nodes/game": round(o_s["nodes_created_per_game"]),
            })
            raw[f"{budget}/{x_label}"] = summary
    print_tournament_table(rows, "reuse vs no-reuse (equal budgets)")
    return {"part": "B (head-to-head)", "budgets": list(budgets),
            "games": games, "base_seed": base_seed, "rows": rows, "raw": raw}


def main(games=80, budgets=(500, 1000, 2000), head_to_head_games=100,
         head_to_head_budgets=(100, 200, 500, 1000),
         base_seed=0, results_path=RESULTS_PATH):
    part_a_data = part_a(games=games, budgets=budgets, base_seed=base_seed)
    part_b_data = _head_to_head(budgets=head_to_head_budgets,
                                games=head_to_head_games,
                                base_seed=base_seed)
    save_results({"part_a": part_a_data, "part_b": part_b_data},
                 results_path)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--budgets", type=int, nargs="+",
                        default=[500, 1000, 2000])
    parser.add_argument("--hth-games", type=int, default=100)
    parser.add_argument("--hth-budgets", type=int, nargs="+",
                        default=[100, 200, 500, 1000])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(games=args.games, budgets=args.budgets,
         head_to_head_games=args.hth_games,
         head_to_head_budgets=args.hth_budgets, base_seed=args.seed)