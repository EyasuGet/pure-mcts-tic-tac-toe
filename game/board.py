"""Constants and pure helpers for the 3x3 Tic-Tac-Toe board.

Cells are indexed 0..8 in row-major order::

    0 1 2
    3 4 5
    6 7 8

Representation
--------------
* ``EMPTY == 0`` -- empty cell
* ``X == +1``     -- player X
* ``O == -1``     -- player O

Using +1/-1 for the two players makes zero-sum bookkeeping trivial:
the opponent of ``p`` is ``-p`` and the score of a finished game for a
player ``p`` is ``winner * p``.
"""

EMPTY = 0
X = 1
O = -1

ALL_PLAYERS = (X, O)
OTHER_PLAYER = {X: O, O: X}

WIN_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)

# Win lines passing through each cell (speeds up win detection: when a
# move is placed at cell `i` only the lines in LINES_THROUGH_CELL[i]
# can have become winning lines).
LINES_THROUGH_CELL = tuple(
    tuple(line for line in WIN_LINES if i in line) for i in range(9)
)


def winner_of(board):
    """Return the winner (X or O) of ``board``, or None if there is none."""
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_full(board):
    """True if every cell of ``board`` is occupied."""
    return all(cell != EMPTY for cell in board)


def is_terminal(board):
    """True if ``board`` is a finished game (someone won or it is full)."""
    return winner_of(board) is not None or is_full(board)


def player_name(player):
    """Human-readable name of a player constant."""
    return {X: "X", O: "O"}.get(player, "?")