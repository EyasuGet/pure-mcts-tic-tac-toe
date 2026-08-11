import json
import os
import time

from game.tic_tac_toe import GameState


def play_game(agent_x, agent_o, seed=0):
    """Play one full game X vs O and return a structured result dict."""
    agent_x.new_game(seed=seed)
    agent_o.new_game(seed=seed + 100_000)
    state = GameState.new_game()
    move_times = {"x": [], "o": []}
    moves = []
    while not state.is_terminal():
        is_x = state.player == 1
        agent = agent_x if is_x else agent_o
        t0 = time.perf_counter()
        action = agent.choose_move(state)
        dt = time.perf_counter() - t0
        key = "x" if is_x else "o"
        move_times[key].append(dt)
        moves.append(action)
        state = state.apply(action)
    winner = state.winner()
    return {
        "winner": winner,            # 1 / -1 / None
        "moves": moves,
        "move_times": move_times,
        "stats": {"x": agent_x.stats(), "o": agent_o.stats()},
    }


def _avg(values):
    return sum(values) / len(values) if values else 0.0


def _merge_stats(stats_list, games):
    """Aggregate per-game engine stats into one summary dict"""
    sums = {}
    depths = []
    for stats in stats_list:
        for key, value in stats.items():
            if key == "avg_selection_depth":
                depths.append(value)
            else:
                sums[key] = sums.get(key, 0.0) + value
    merged = {"games": games}
    for key in ("reuse_hits", "reuse_misses", "reused_nodes", "moves_played"):
        if key in sums:
            merged[key] = sums[key]
    for key in ("simulations", "nodes_created", "tree_size"):
        if key in sums:
            merged[key + "_per_game"] = sums[key] / games
    if depths:
        merged["avg_selection_depth"] = sum(depths) / len(depths)
    return merged


def run_tournament(agent_x, agent_o, games=100, base_seed=0, swap=True,
                   labels=("agent X", "agent O")):
    """Play games alternating sides"""
    wins = {label: 0 for label in labels}
    losses = {label: 0 for label in labels}
    draws = 0
    times = {label: [] for label in labels}
    stats = {label: [] for label in labels}
    move_counts = []

    for i in range(games):
        as_x = (i % 2 == 0) if swap else True
        a_x, a_o = (agent_x, agent_o) if as_x else (agent_o, agent_x)
        result = play_game(a_x, a_o, seed=base_seed + i)
        side_won = result["winner"]  # 1 -> X side won, -1 -> O side, None draw
        if side_won is None:
            draws += 1

        def outcome_for(played_as_x):
            """+1/-1/0 for the agent that played the given side."""
            if side_won is None:
                return 0
            won = (side_won == 1) == played_as_x
            return 1 if won else -1

        for agent, label, played_as_x in (
                (agent_x, labels[0], as_x),
                (agent_o, labels[1], not as_x)):
            outcome = outcome_for(played_as_x)
            side_key = "x" if played_as_x else "o"
            if outcome == 1:
                wins[label] += 1
            elif outcome == -1:
                losses[label] += 1
            times[label].extend(result["move_times"][side_key])
            stats[label].append(result["stats"][side_key])
        move_counts.append(len(result["moves"]))

    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "avg_game_moves": _avg(move_counts),
        "avg_move_time_s": {label: _avg(times[label]) for label in labels},
        "total_time_s": {label: sum(times[label]) for label in labels},
        "stats": {label: _merge_stats(stats[label], games)
                  for label in labels},
    }


def print_tournament_table(rows, title):
    """Print a fixed-width table; ``rows`` is a list of dicts with a
    ``"config"`` key plus metric keys."""
    print(f"\n=== {title} ===")
    headers = list(rows[0].keys())
    widths = {h: max(len(h), max(len(str(r[h])) for r in rows))
              for h in headers}
    print(" | ".join(h.ljust(widths[h]) for h in headers))
    print("-+-".join("-" * widths[h] for h in headers))
    for row in rows:
        print(" | ".join(str(row[h]).ljust(widths[h]) for h in headers))


def save_results(data, path):
    """Write experiment results to ``path`` (created if needed)."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, default=str)
    print(f"results written to {path}")