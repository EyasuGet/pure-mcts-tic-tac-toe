from mcts.mcts import MCTS


class MCTSAgent:
    """Plays Tic-Tac-Toe with a Pure MCTS (UCT + random rollouts) engine."""

    def __init__(self, simulations=1000, exploration=1.4,
                 use_tree_reuse=False, seed=None):
        self._config = dict(
            simulations=simulations,
            exploration=exploration,
            use_tree_reuse=use_tree_reuse,
            seed=seed,
        )
        self.engine = MCTS(**self._config)

    def new_game(self, seed=None):
        """Start a new game: fresh engine (tree reuse only spans one game)"""
        seed_to_use = self._config["seed"] if seed is None else seed
        self.engine = MCTS(seed=seed_to_use, **{
            k: v for k, v in self._config.items() if k != "seed"
        })

    def choose_move(self, state):
        return self.engine.search(state)

    def stats(self):
        return self.engine.stats()