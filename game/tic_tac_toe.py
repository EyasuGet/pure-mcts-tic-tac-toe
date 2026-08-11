"""Immutable Tic-Tac-Toe game state.

A ``GameState`` bundles the board (a tuple of 9 ints) with the player to
move. States are immutable: ``apply`` returns a brand new state and never
mutates the receiver, which makes them safe to share between search trees,
reuse them across moves, and use them as dictionary keys / set members.
"""

from .board import (
    EMPTY,
    X,
    O,
    OTHER_PLAYER,
    WIN_LINES,
    is_full,
    player_name,
    winner_of,
)


class GameState:
    """A position in a Tic-Tac-Toe game.

    Attributes
    ----------
    board : tuple of 9 ints (EMPTY / X / O), row-major
    player : int (+1 = X to move, -1 = O to move)
    """

    __slots__ = ("board", "player")

    def __init__(self, board, player):
        self.board = board
        self.player = player


    @classmethod
    def new_game(cls, first_player=X):
        """A fresh, empty game with ``first_player`` to move."""
        return cls((EMPTY,) * 9, first_player)

    def clone(self):
        """Return an equivalent state.

        States are immutable so this simply returns a copy; it exists so the
        environment offers an explicit clone/copy capability.
        """
        return GameState(self.board, self.player)

    # Action generation and application
    def legal_actions(self):
        """All empty cells, in ascending order (at most 9)."""
        board = self.board
        return tuple(i for i in range(9) if board[i] == EMPTY)

    def has_legal_actions(self):
        return not is_full(self.board)

    def apply(self, action):
        """Return the state reached by playing ``action``.

        Raises
        ------
        ValueError
            If ``action`` is outside 0..8 or the cell is already occupied.
        """
        if not isinstance(action, int) or not 0 <= action < 9:
            raise ValueError(f"illegal action: {action!r} (must be an int in 0..8)")
        if self.board[action] != EMPTY:
            raise ValueError(
                f"illegal action: cell {action} is already occupied "
                f"({player_name(self.board[action])})"
            )
        board = self.board[:action] + (self.player,) + self.board[action + 1:]
        return GameState(board, OTHER_PLAYER[self.player])

    # Terminal detection
    def winner(self):
        """The winning player (X / O), or None if nobody has won yet."""
        return winner_of(self.board)

    def is_terminal(self):
        """True if the game is over (a win or a draw)."""
        return winner_of(self.board) is not None or is_full(self.board)

    def is_draw(self):
        """True if the game is over and nobody won."""
        return is_full(self.board) and winner_of(self.board) is None

    def score_for(self, player):
        """Zero-sum outcome of a *terminal* state from ``player``'s view.

        +1 if ``player`` won, -1 if ``player`` lost, 0 if it was a draw.
        """
        winner = winner_of(self.board)
        if winner is None:
            return 0
        return 1 if winner == player else -1

    # Identity helpers
    def __eq__(self, other):
        return (
            isinstance(other, GameState)
            and self.board == other.board
            and self.player == other.player
        )

    def __hash__(self):
        return hash((self.board, self.player))

    def __str__(self):
        rows = []
        for r in range(3):
            cells = " ".join(
                "." if self.board[r * 3 + c] == EMPTY
                else player_name(self.board[r * 3 + c])
                for c in range(3)
            )
            rows.append(f"  {cells}")
        return f"player to move: {player_name(self.player)}\n" + "\n".join(rows)

    def __repr__(self):
        return f"GameState(board={self.board!r}, player={self.player!r})"