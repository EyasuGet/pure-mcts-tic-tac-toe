"""Tests for the MCTS node."""

import random
import unittest

from game.tic_tac_toe import GameState
from mcts.node import Node


class TestNodeCreation(unittest.TestCase):
    def test_defaults(self):
        node = Node(GameState.new_game())
        self.assertEqual(node.visits, 0)
        self.assertEqual(node.wins, 0)
        self.assertEqual(node.q, 0.0)
        self.assertEqual(node.children, [])
        self.assertEqual(node.untried_actions, [0, 1, 2, 3, 4, 5, 6, 7, 8])
        self.assertIsNone(node.parent)
        self.assertIsNone(node.action)

    def test_parent_and_action(self):
        root = Node(GameState.new_game())
        child = Node(root.state.apply(0), parent=root, action=0)
        self.assertIs(child.parent, root)
        self.assertEqual(child.action, 0)
        self.assertEqual(child.player, -1)  # opponent to move

    def test_untried_only_legal(self):
        state = GameState.new_game().apply(0).apply(1)
        node = Node(state)
        self.assertEqual(node.untried_actions, [2, 3, 4, 5, 6, 7, 8])

    def test_rng_shuffles_unttried_keeps_set(self):
        state = GameState.new_game()
        node = Node(state, rng=random.Random(42))
        self.assertEqual(sorted(node.untried_actions),
                         sorted(state.legal_actions()))
        self.assertEqual(len(node.untried_actions), 9)

    def test_state_with_no_actions(self):
        board = (1, -1, 1, -1, 1, -1, -1, 1, -1)  # full board
        node = Node(GameState(board, 1))
        self.assertEqual(node.untried_actions, [])


class TestNodeStatistics(unittest.TestCase):
    def test_q_is_mean(self):
        node = Node(GameState.new_game())
        node.visits = 4
        node.wins = 2
        self.assertEqual(node.q, 0.5)

    def test_q_zero_when_unvisited(self):
        node = Node(GameState.new_game())
        self.assertEqual(node.q, 0.0)

    def test_fully_expanded(self):
        node = Node(GameState.new_game())
        self.assertFalse(node.is_fully_expanded())
        for _ in range(2):
            node.untried_actions.pop()
        self.assertFalse(node.is_fully_expanded())
        while node.untried_actions:
            node.untried_actions.pop()
        self.assertTrue(node.is_fully_expanded())


class TestTreeBookkeeping(unittest.TestCase):
    def test_add_child_and_subtree_size(self):
        root = Node(GameState.new_game())
        child = Node(root.state.apply(0), parent=root, action=0)
        grandchild = Node(child.state.apply(1), parent=child, action=1)
        root.add_child(child)
        child.add_child(grandchild)
        self.assertEqual(root.subtree_size(), 3)
        self.assertEqual(child.subtree_size(), 2)
        self.assertEqual(grandchild.subtree_size(), 1)

    def test_find_child_with_state(self):
        root = Node(GameState.new_game())
        child = Node(root.state.apply(0), parent=root, action=0)
        root.add_child(child)
        self.assertIs(root.find_child_with_state(child.state), child)
        self.assertIsNone(root.find_child_with_state(root.state))
        self.assertIsNone(root.find_child_with_state(GameState.new_game()))


if __name__ == "__main__":
    unittest.main()