"""MCTS search-tree node.

A node represents one game state inside the search tree. It stores the
statistics gathered by simulations plus the bookkeeping needed to grow
and re-use the tree.

Statistics convention (negamax / zero-sum)
------------------------------------------
Every node accumulates values **from the perspective of the player to
move at that node**:

* ``visits`` (N) -- how many simulations passed through this node
* ``wins`` (W)   -- sum of outcomes: +1 win, -1 loss, 0 draw **for this
  node's own player**
* ``q``          -- mean payoff ``W / N`` for this node's own player

"""


class Node:
    """One node of the MCTS tree.

    Attributes
    ----------
    state : GameState
        The position this node represents.
    parent : Node or None
        The node this one was expanded from (None for the root).
    action : int or None
        The move that led from the parent to this node (None for the root).
    children : list[Node]
        Already expanded children, in expansion order.
    untried_actions : list[int]
        Legal moves that have not been expanded yet (lazy expansion).
    visits : int
        Number of simulations that visited this node (N).
    wins : float
        Accumulated outcome for this node's player (W); see module docstring.
    """

    __slots__ = ("state", "parent", "action", "children", "untried_actions",
                 "visits", "wins")

    def __init__(self, state, parent=None, action=None, rng=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = []
        untried = list(state.legal_actions())
        if rng is not None:
            rng.shuffle(untried)
        self.untried_actions = untried
        self.visits = 0
        self.wins = 0

    # Derived quantities
    @property
    def player(self):
        """The player to move at this node's state."""
        return self.state.player

    @property
    def q(self):
        """Mean payoff W/N for this node's player; 0.0 if never visited."""
        return self.wins / self.visits if self.visits else 0.0

    def is_fully_expanded(self):
        """True when every legal action has an expanded child."""
        return not self.untried_actions

    # Tree bookkeeping
    def add_child(self, child):
        self.children.append(child)

    def subtree_size(self):
        """Number of nodes in the subtree rooted here (inclusive)."""
        return 1 + sum(child.subtree_size() for child in self.children)

    def find_child_with_state(self, state):
        """First child whose state equals ``state``, or None.

        Used by tree reuse: the opponent's reply must correspond to an
        already-searched child subtree.
        """
        for child in self.children:
            if child.state == state:
                return child
        return None

    def __repr__(self):
        return (
            f"Node(action={self.action!r}, player={self.player!r}, "
            f"N={self.visits}, W={self.wins}, Q={self.q:.3f}, "
            f"children={len(self.children)}, untried={len(self.untried_actions)})"
        )