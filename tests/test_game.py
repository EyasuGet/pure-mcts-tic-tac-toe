"""Tests for the Tic-Tac-Toe environment."""

import unittest

from game.board import EMPTY, X, O, LINES_THROUGH_CELL, winner_of, player_name
from game.tic_tac_toe import GameState


def state_from_moves(moves, first_player=X):
    state = GameState.new_game(first_player=first_player)
    for action in moves:
        state = state.apply(action)
    return state


class TestLegalActions(unittest.TestCase):
    def test_empty_board_has_all_nine(self):
        self.assertEqual(GameState.new_game().legal_actions(),
                         (0, 1, 2, 3, 4, 5, 6, 7, 8))

    def test_partial_board(self):
        state = state_from_moves([0, 1, 2])
        self.assertEqual(state.legal_actions(), (3, 4, 5, 6, 7, 8))

    def test_only_empty_cells(self):
        state = state_from_moves(list(range(8)))
        self.assertEqual(state.legal_actions(), (8,))


class TestApplyAction(unittest.TestCase):
    def test_valid_move_places_mark_and_flips_player(self):
        state = GameState.new_game()
        nxt = state.apply(4)
        self.assertEqual(nxt.board[4], X)
        self.assertEqual(nxt.player, O)
        self.assertEqual(state.board[4], EMPTY)  # original untouched

    def test_player_alternates(self):
        s1 = GameState.new_game().apply(0)
        s2 = s1.apply(1)
        s3 = s2.apply(2)
        self.assertEqual((s1.player, s2.player, s3.player), (O, X, O))

    def test_invalid_move_occupied_cell_rejected(self):
        state = state_from_moves([0])
        with self.assertRaises(ValueError):
            state.apply(0)

    def test_invalid_move_out_of_range_rejected(self):
        state = GameState.new_game()
        for bad in (-1, 9, "4", 3.5, None):
            with self.assertRaises(ValueError):
                state.apply(bad)


class TestTerminalDetection(unittest.TestCase):
    def test_x_wins_row(self):
        state = state_from_moves([0, 3, 1, 4, 2])  # X: 0,1,2
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), X)
        self.assertFalse(state.is_draw())
        self.assertEqual(state.score_for(X), 1)
        self.assertEqual(state.score_for(O), -1)

    def test_o_wins_column(self):
        # O: 3,4,5 ; X scattered so nobody else wins first
        state = state_from_moves(
            [0, 3, 2, 4, 8, 5], first_player=X)
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), O)

    def test_x_wins_diagonal(self):
        state = state_from_moves([0, 1, 4, 2, 8])
        self.assertEqual(state.winner(), X)

    def test_draw(self):
        moves = [0, 2, 1, 3, 4, 8, 5, 7, 6]
        state = state_from_moves(moves)
        self.assertTrue(state.is_terminal())
        self.assertIsNone(state.winner())
        self.assertTrue(state.is_draw())
        self.assertEqual(state.score_for(X), 0)
        self.assertEqual(state.score_for(O), 0)

    def test_running_game_not_terminal(self):
        state = state_from_moves([0, 1, 2])
        self.assertFalse(state.is_terminal())
        self.assertFalse(state.is_draw())
        self.assertIsNone(state.winner())

    def test_terminal_state_no_legal_moves_has_none_when_full(self):
        state = state_from_moves([0, 2, 1, 3, 4, 8, 5, 7, 6])
        self.assertEqual(state.legal_actions(), ())


class TestStateIdentity(unittest.TestCase):
    def test_equality_and_hash(self):
        a = state_from_moves([0, 1])
        b = state_from_moves([0, 1])
        c = state_from_moves([1, 0])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b, c}), 2)

    def test_clone_is_equivalent_and_independent(self):
        state = state_from_moves([0, 1, 2])
        clone = state.clone()
        self.assertEqual(clone, state)
        self.assertIsNot(clone, state)

    def test_new_game_reset(self):
        self.assertEqual(GameState.new_game(),
                         GameState.new_game(first_player=X))
        self.assertEqual(GameState.new_game(first_player=O).player, O)


class TestBoardHelpers(unittest.TestCase):
    def test_winner_of(self):
        board = (X, O, X, O, X, O, O, X, O)  # no winner
        self.assertIsNone(winner_of(board))

    def test_player_names(self):
        self.assertEqual(player_name(X), "X")
        self.assertEqual(player_name(O), "O")

    def test_lines_through_cell(self):
        self.assertEqual(len(LINES_THROUGH_CELL), 9)
        self.assertEqual(len(LINES_THROUGH_CELL[4]), 4)  # center
        self.assertEqual(len(LINES_THROUGH_CELL[0]), 3)  # corner
        for cell in range(9):
            for line in LINES_THROUGH_CELL[cell]:
                self.assertIn(cell, line)

    def test_str_shows_board(self):
        text = str(GameState.new_game())
        self.assertIn("X", text)  # player to move
        self.assertIn(".", text)  # empty cells


if __name__ == "__main__":
    unittest.main()