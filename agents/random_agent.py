import random

class RandomAgent:
    """Selects uniformly at random among the legal actions."""

    def __init__(self, seed=None):
        self._default_seed = seed
        self.rng = random.Random(seed)
        self._moves_played = 0

    def new_game(self, seed=None):
        """Reset for a new game (fresh RNG improves reproducibility)."""
        self.rng = random.Random(self._default_seed if seed is None else seed)
        self._moves_played = 0

    def choose_move(self, state):
        action = self.rng.choice(state.legal_actions())
        self._moves_played += 1
        return action

    def stats(self):
        return {"moves_played": self._moves_played}