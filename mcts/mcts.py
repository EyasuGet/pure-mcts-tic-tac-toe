import random

from game.board import EMPTY, LINES_THROUGH_CELL
from game.tic_tac_toe import GameState
from .node import Node
from .uct import select_best_child


class MCTS:
    """Pure MCTS engine with optional tree reuse.

    simulations : int
        Number of simulations (UCT iterations) per search call.
    exploration : float
        UCT exploration constant ``c``.
    use_tree_reuse : bool
        Keep the tree between moves and promote the opponent's reply
        subtree to the new root, instead of rebuilding from scratch.
    seed : int or None
        Seed for the internal random number generator.
    rng : random.Random, optional
        Explicit RNG; mainly for tests. Takes precedence over ``seed``.
    """

    def __init__(self, simulations=1000, exploration=1.4,
                 use_tree_reuse=False, seed=None, rng=None):
        self.simulations = simulations
        self.exploration = exploration
        self.use_tree_reuse = use_tree_reuse
        self.rng = rng if rng is not None else random.Random(seed)
        self.root = None
        self.reset_stats()

    def reset_stats(self):
        """Zero all measurement counters (used once per game)."""
        self.simulations_run = 0
        self.nodes_created = 0
        self.depth_total = 0
        self.reuse_hits = 0
        self.reuse_misses = 0
        self.reused_nodes = 0

    def reset(self):
        """Discard the whole tree and all counters (start of a game)."""
        self.root = None
        self.reset_stats()

    def new_tree(self, state):
        """Discard the tree and build a fresh root for ``state``."""
        self.root = Node(state, rng=self.rng)
        return self.root

    # Public entry point
    def search(self, state, simulations=None):
        """Search ``state`` and return the best action (int) or None.

        If tree reuse is enabled and this engine has been searching the
        surrounding game, the existing subtree is promoted to the new
        root when possible, otherwise a fresh tree is started.
        """
        if state.is_terminal():
            return None
        if self.root is None:
            self.new_tree(state)
        elif self.root.state != state:
            if self.use_tree_reuse:
                self._reuse_root(state)
            else:
                self.new_tree(state)
        budget = self.simulations if simulations is None else simulations
        self._run_simulations(budget)
        return self._select_best_action()

    # Tree reuse
    def _reuse_root(self, state):
        """Promote the subtree matching ``state`` and make it the root.

        ``self.root`` currently holds the state after our own last move
        (opponent to move). The new state is one of that node's children
        (the opponent's reply). If it was searched before, its whole
        subtree -- visits, wins, Q values, children -- is preserved.
        """
        child = self.root.find_child_with_state(state)
        if child is not None:
            self.reused_nodes += child.subtree_size()
            self.reuse_hits += 1
            child.parent = None
            self.root = child
        else:
            # Opponent's reply was never explored: nothing to reuse.
            self.reuse_misses += 1
            self.new_tree(state)

    # The four MCTS phases
    def _run_simulations(self, budget):
        """Run ``budget`` MCTS iterations from the current root."""
        for _ in range(budget):
            node, depth = self._select(self.root)
            if node.state.is_terminal():
                value = node.state.score_for(node.player)
            else:
                node = self._expand(node)
                value = self._rollout(node.state)
            self._backpropagate(node, value)
            self.simulations_run += 1
            self.depth_total += depth

    def _select(self, node):
        """Selection: descend with UCT until terminal or an untried action.

        Returns ``(node, depth)``; the returned node has either a terminal
        state or at least one untried action (never a visited-only middle).
        """
        depth = 0
        while True:
            if node.state.is_terminal():
                return node, depth
            if not node.is_fully_expanded():
                return node, depth
            node = select_best_child(node, self.exploration)
            depth += 1

    def _expand(self, node):
        """Expansion: pop one untried action, create exactly one child.

        Lazy expansion: at most one new child per iteration. Actions are
        popped front-first from the (shuffled) untried list.
        """
        action = node.untried_actions.pop(0)
        child = Node(node.state.apply(action), parent=node, action=action,
                     rng=self.rng)
        node.add_child(child)
        self.nodes_created += 1
        return child

    def _rollout(self, state):
        """Random rollout from ``state`` to a terminal state.

        Returns the outcome from ``state.player``'s perspective:
        +1 win, -1 loss, 0 draw. Moves are chosen uniformly at random --
        this is what makes the search *pure* MCTS.
        """
        board = list(state.board)
        player = state.player
        rng = self.rng
        while True:
            empties = [i for i in range(9) if board[i] == EMPTY]
            if not empties:
                return 0
            move = empties[rng.randrange(len(empties))]
            board[move] = player
            for a, b, c in LINES_THROUGH_CELL[move]:
                if board[a] == board[b] == board[c]:
                    # All three equal and one of them is `player`,
                    # so player just won.
                    return 1 if player == state.player else -1
            player = -player

    def _backpropagate(self, node, value):
        """Negamax backpropagation.

        ``value`` is the outcome from the perspective of ``node``'s own
        player. Each visited node adds it to its own statistics and then
        flips the sign (`V_parent = -V_child`), because the parent is the
        opponent and the same game result means the opposite for them.
        """
        while node is not None:
            node.visits += 1
            node.wins += value
            value = -value
            node = node.parent

    # Final move selection
    def _select_best_action(self):
        """Choose the actual move: the child with the most visits.

        UCT is only used *inside* the search. For playing the move the
        most-sampled child is the standard choice. The engine then moves
        its root into that child so the subtree survives for tree reuse.

        Fallback: pick the first legal action if nothing was expanded
        (e.g. zero simulations).
        """
        if not self.root.children:
            if self.root.untried_actions:
                return self.root.untried_actions[0]
            actions = self.root.state.legal_actions()
            return actions[0] if actions else None
        best = max(self.root.children, key=lambda child: child.visits)
        best.parent = None
        self.root = best
        return best.action

    # Measurements
    def stats(self):
        """Dictionary of search counters (aggregate over the current game)."""
        return {
            "simulations": self.simulations_run,
            "nodes_created": self.nodes_created,
            "tree_size": self.root.subtree_size() if self.root else 0,
            "avg_selection_depth": (
                self.depth_total / self.simulations_run
                if self.simulations_run else 0.0
            ),
            "reuse_hits": self.reuse_hits,
            "reuse_misses": self.reuse_misses,
            "reused_nodes": self.reused_nodes,
        }