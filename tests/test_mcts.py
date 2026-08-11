"""Tests for MCTS: UCT, the four phases, final selection, and tree reuse.

Most tests use a deterministic fake RNG so every decision is fully
predictable:

* ``randrange(n) -> 0`` -- rollouts always pick the first empty cell
* ``shuffle(seq)``      -- no-op, so untried actions are expanded in
  ascending order
"""

import math
import random
import unittest

from game.tic_tac_toe import GameState
from mcts.mcts import MCTS
from mcts.node import Node
from mcts.uct import INFINITY, select_best_child, uct_score


class DeterministicRng:
    """Fake RNG: first option only, no shuffling."""

    def randrange(self, n):
        return 0

    def shuffle(self, seq):
        return None

    def choice(self, seq):
        return seq[0]


def engine(budget, **kwargs):
    kwargs.setdefault("rng", DeterministicRng())
    kwargs["simulations"] = budget
    return MCTS(**kwargs)


# ----------------------------------------------------------------------
# UCT
# ----------------------------------------------------------------------
class TestUct(unittest.TestCase):
    def test_formula_value(self):
        # -child_q + c * sqrt(ln(parent)/child)
        expected = -0.5 + 1.0 * math.sqrt(math.log(10) / 5)
        self.assertAlmostEqual(uct_score(10, 5, 0.5, 1.0), expected)

    def test_unvisited_child_has_infinite_priority(self):
        self.assertEqual(uct_score(10, 0, 0.5, 1.0), INFINITY)

    def test_unvisited_parent_has_infinite_priority(self):
        self.assertEqual(uct_score(0, 5, 0.5, 1.0), INFINITY)

    def test_negamax_sign_flip_in_selection(self):
        # child Q is from the child's (opponent's) perspective: negative
        # means the chooser tends to win, so it must score higher.
        self.assertGreater(
            uct_score(10, 5, -0.5, 1.0),
            uct_score(10, 5, 0.5, 1.0),
        )

    def test_exploration_favors_rarely_visited(self):
        self.assertGreater(
            uct_score(100, 1, 0.0, 1.0),
            uct_score(100, 99, 0.0, 1.0),
        )

    def test_exploration_grows_with_c(self):
        self.assertGreater(
            uct_score(100, 10, 0.0, 2.0),
            uct_score(100, 10, 0.0, 1.0),
        )

    def test_select_best_child_prefers_unvisited(self):
        root = Node(GameState.new_game())
        root.visits = 5
        state = root.state
        c1 = Node(state.apply(0), parent=root, action=0)
        c2 = Node(state.apply(1), parent=root, action=1)
        c3 = Node(state.apply(2), parent=root, action=2)
        c1.visits, c1.wins = 3, 3
        c2.visits, c2.wins = 1, 1
        root.add_child(c1)
        root.add_child(c2)
        root.add_child(c3)  # never visited
        self.assertIs(select_best_child(root, 1.4), c3)

    def test_select_best_child_exploits_good_child(self):
        root = Node(GameState.new_game())
        root.visits = 30
        state = root.state
        c1 = Node(state.apply(0), parent=root, action=0)  # bad for X (q=1 for O)
        c2 = Node(state.apply(1), parent=root, action=1)  # good for X (q=-1 for O)
        c1.visits, c1.wins = 15, 15
        c2.visits, c2.wins = 15, -15
        root.add_child(c1)
        root.add_child(c2)
        # q=+1 for the opponent scores -1; q=-1 scores +1 for the chooser.
        self.assertIs(select_best_child(root, 0.0), c2)


# ----------------------------------------------------------------------
# The four phases
# ----------------------------------------------------------------------
class TestExpansion(unittest.TestCase):
    def test_one_child_per_iteration(self):
        mcts = engine(3)
        root = mcts.new_tree(GameState.new_game())
        mcts._run_simulations(3)
        self.assertEqual(len(root.children), 3)
        self.assertEqual([c.visits for c in root.children], [1, 1, 1])
        self.assertEqual(root.visits, 3)

    def test_all_children_expanded_in_order(self):
        mcts = engine(9)
        root = mcts.new_tree(GameState.new_game())
        mcts._run_simulations(9)
        self.assertEqual([c.action for c in root.children], list(range(9)))
        self.assertTrue(root.is_fully_expanded())
        self.assertEqual(root.visits, 9)

    def test_untried_action_chain(self):
        mcts = engine(10)
        root = mcts.new_tree(GameState.new_game())
        mcts._run_simulations(10)
        self.assertTrue(root.is_fully_expanded())
        # an extra simulation must descend below the root
        for strip in range(9):
            for child in root.children:
                child.visits = 0
        # select_next returns a node with untried actions at depth >= 1
        node, depth = mcts._select(root)
        self.assertEqual(depth, 1)
        self.assertTrue(node.untried_actions)
        self.assertIn(node, root.children)


class TestSelection(unittest.TestCase):
    def test_selection_stops_at_terminal(self):
        board = (1, -1, 1, -1, 1, -1, -1, 1, 1)  # X won via 0,4,8
        mcts = engine(1)
        root = mcts.new_tree(GameState(board, -1))
        node, depth = mcts._select(root)
        self.assertTrue(node.state.is_terminal())
        self.assertIs(node, root)

    def test_selection_descends_through_expanded_nodes(self):
        mcts = engine(10)
        root = mcts.new_tree(GameState.new_game())
        mcts._run_simulations(10)
        node, depth = mcts._select(root)
        self.assertGreaterEqual(depth, 1)
        self.assertTrue(node.untried_actions or node.state.is_terminal())


class TestRollout(unittest.TestCase):
    def test_rollout_wins_for_side_to_move(self):
        mcts = engine(1)
        self.assertEqual(mcts._rollout(GameState.new_game()), 1)
        self.assertEqual(
            mcts._rollout(GameState.new_game(first_player=-1)), 1)

    def test_rollout_loses_for_side_to_move(self):
        # X already moved at 0; O to move. Deterministic play lets X win,
        # so the rollout reports -1 from O's perspective.
        mcts = engine(1)
        state = GameState.new_game().apply(0)
        self.assertEqual(mcts._rollout(state), -1)

    def test_rollout_draw(self):
        # One empty cell left; filling it cannot create a line.
        board = (1, -1, 1, 1, -1, -1, -1, 1, 0)
        mcts = engine(1)
        self.assertEqual(mcts._rollout(GameState(board, 1)), 0)

    def test_rollout_returns_only_terminal_values(self):
        mcts = engine(1)
        for state in (GameState.new_game(),
                      GameState.new_game(first_player=-1),
                      GameState.new_game().apply(0),
                      GameState.new_game().apply(0).apply(1)):
            value = mcts._rollout(state)
            self.assertIn(value, (-1, 0, 1))


class TestBackpropagation(unittest.TestCase):
    def test_negamax_sign_flip(self):
        mcts = engine(1)
        root = mcts.new_tree(GameState.new_game())
        child = mcts._expand(root)  # action 0, O to move
        mcts._backpropagate(child, 1)  # O won the rollout
        self.assertEqual(child.player, -1)
        self.assertEqual(child.visits, 1)
        self.assertEqual(child.wins, 1)   # good for O
        self.assertEqual(root.wins, -1)   # bad for X, perspective flipped
        self.assertEqual(root.q, -1.0)
        self.assertEqual(child.q, 1.0)

    def test_draw_backpropagates_zero(self):
        mcts = engine(1)
        root = mcts.new_tree(GameState.new_game())
        child = mcts._expand(root)
        mcts._backpropagate(child, 0)
        self.assertEqual(root.wins, 0)
        self.assertEqual(root.visits, 1)
        self.assertEqual(child.wins, 0)

    def test_backprop_through_deeper_path(self):
        mcts = engine(1)
        root = mcts.new_tree(GameState.new_game())  # X to move
        a = mcts._expand(root)          # X moved           -> O to move
        b = mcts._expand(a)             # O moved           -> X to move
        c = mcts._expand(b)             # X moved           -> O to move
        mcts._backpropagate(c, 1)       # O won (c.player is O)
        self.assertEqual(c.wins, 1)     # +1 from O's perspective
        self.assertEqual(b.wins, -1)    # O's win is X's loss
        self.assertEqual(a.wins, 1)     # back to O's perspective
        self.assertEqual(root.wins, -1)  # X's perspective: X lost


class TestSimulationIntegration(unittest.TestCase):
    def test_visit_counts_are_consistent(self):
        mcts = engine(25)
        root = mcts.new_tree(GameState.new_game())
        mcts._run_simulations(25)
        self.assertEqual(root.visits, 25)
        self.assertEqual(sum(c.visits for c in root.children), 25)
        self.assertTrue(all(abs(c.q) <= 1.0 for c in root.children))

    def test_search_returns_winning_move_when_forced(self):
        # X to move, wins at 6.
        state = GameState((1, -1, 1, 1, -1, 0, 0, 0, 0), 1)
        mcts = engine(30)
        self.assertEqual(mcts.search(state), 6)

    def test_search_on_terminal_returns_none(self):
        state = GameState.new_game().apply(0).apply(3).apply(1).apply(4).apply(2)
        self.assertTrue(state.is_terminal())
        mcts = engine(10)
        self.assertIsNone(mcts.search(state))

    def test_reproducible_with_real_rng(self):
        state = GameState.new_game()
        a = MCTS(simulations=500, seed=7).search(state)
        b = MCTS(simulations=500, seed=7).search(state)
        self.assertEqual(a, b)


# ----------------------------------------------------------------------
# Final action selection
# ----------------------------------------------------------------------
class TestBestAction(unittest.TestCase):
    def test_most_visited_child_wins(self):
        mcts = engine(1)
        root = mcts.new_tree(GameState.new_game())
        state = root.state
        children = []
        for action, visits in ((0, 5), (1, 9), (2, 2), (3, 7)):
            child = Node(state.apply(action), parent=root, action=action)
            child.visits = visits
            child.wins = visits if action == 1 else -visits
            root.add_child(child)
            children.append(child)
        root.visits = sum(c.visits for c in children)
        action = mcts.search(state, simulations=0)
        self.assertEqual(action, 1)  # most visited, despite losing Q

    def test_fallback_when_no_children(self):
        mcts = engine(0)
        root = mcts.new_tree(GameState.new_game())
        self.assertEqual(mcts.search(root.state, simulations=0), 0)
        # nothing expanded, so the root and its untried list are intact
        self.assertIs(mcts.root, root)
        self.assertEqual(mcts.search(root.state, simulations=0), 0)

    def test_starts_fresh_without_reuse(self):
        mcts = engine(0, use_tree_reuse=False)
        s0 = GameState.new_game()
        a0 = mcts.search(s0, simulations=0)
        s1 = s0.apply(a0).apply(1)  # our move, then opponent
        mcts.new_tree(s0)  # simulate a previous move's tree
        mcts._run_simulations(5)
        mcts.search(s1, simulations=0)
        self.assertEqual(mcts.root.state, s1)
        self.assertIsNone(mcts.root.parent)
        self.assertEqual(mcts.root.visits, 0)  # rebuilt, not reused
        self.assertEqual(mcts.root.untried_actions,
                         list(s1.legal_actions()))


# ----------------------------------------------------------------------
# Tree reuse
# ----------------------------------------------------------------------
class TestTreeReuse(unittest.TestCase):
    def _game_with_reuse_tree(self):
        """Search a game from s0, let opponent reply, return engine + s2."""
        mcts = engine(10, use_tree_reuse=True)
        s0 = GameState.new_game()
        a0 = mcts.search(s0)
        s1 = s0.apply(a0)
        return mcts, s1, a0

    def test_reuse_promotes_matching_subtree(self):
        mcts, s1, a0 = self._game_with_reuse_tree()
        self.assertEqual(mcts.root.state, s1)
        self.assertIsNone(mcts.root.parent)
        s2 = s1.apply(1)  # opponent (scripted) replies at cell 1
        before = mcts.root.find_child_with_state(s2)
        self.assertIsNotNone(before)
        mcts.search(s2, simulations=0)
        self.assertEqual(mcts.root.state, s2)
        self.assertIsNone(mcts.root.parent)
        self.assertIs(mcts.root, before)  # same object, statistics kept
        self.assertEqual(mcts.reuse_hits, 1)

    def test_reuse_preserves_statistics(self):
        mcts, s1, a0 = self._game_with_reuse_tree()
        s2 = s1.apply(1)
        node = mcts.root.find_child_with_state(s2)
        visits_before, wins_before, children_before = (
            node.visits, node.wins, list(node.children))
        mcts.search(s2, simulations=3)
        # statistics of the reused node were preserved and extended
        self.assertEqual(node.visits, visits_before + 3)
        for child in children_before:
            self.assertIn(child, node.children)
        self.assertLessEqual(abs(node.wins - wins_before), 3)
        # the engine then advanced its root to the chosen child
        self.assertIn(mcts.root, node.children)
        self.assertIsNone(mcts.root.parent)

    def test_reuse_falls_back_to_fresh_root_on_miss(self):
        mcts = engine(10, use_tree_reuse=True)
        s0 = GameState.new_game()
        a0 = mcts.search(s0, simulations=1)  # only action 0 expanded
        self.assertEqual(a0, 0)
        s1 = s0.apply(a0)
        s2 = s1.apply(5)  # opponent's reply was never explored
        self.assertIsNone(mcts.root.find_child_with_state(s2))
        mcts.search(s2, simulations=0)
        self.assertEqual(mcts.root.state, s2)
        self.assertIsNone(mcts.root.parent)
        self.assertEqual(mcts.reuse_misses, 1)
        self.assertEqual(mcts.root.visits, 0)  # a brand-new tree

    def test_search_continues_from_reused_root(self):
        mcts, s1, a0 = self._game_with_reuse_tree()
        s2 = s1.apply(1)
        root_before = mcts.root.find_child_with_state(s2)
        visits_before = root_before.visits
        a1 = mcts.search(s2)  # full budget from the reused root
        # the reused node received all 10 new visits
        self.assertEqual(root_before.visits, visits_before + 10)
        self.assertIn(a1, s2.legal_actions())
        self.assertIsNone(mcts.root.parent)

    def test_reuse_counters(self):
        mcts, s1, a0 = self._game_with_reuse_tree()
        s2 = s1.apply(1)
        preserved = mcts.root.find_child_with_state(s2).subtree_size()
        mcts.search(s2, simulations=0)
        self.assertEqual(mcts.reuse_hits, 1)
        self.assertEqual(mcts.reuse_misses, 0)
        self.assertEqual(mcts.reused_nodes, preserved)
        self.assertEqual(mcts.nodes_created, 10)  # 10 sims ran at s0

    def test_full_game_with_reuse_is_legal_and_reuses(self):
        mcts = engine(200, use_tree_reuse=True)
        state = GameState.new_game()
        searches = 0
        while not state.is_terminal():
            action = state.legal_actions()[0]  # scripted opponent (X)
            state = state.apply(action)
            if state.is_terminal():
                break
            searches += 1
            action = mcts.search(state)
            self.assertIn(action, state.legal_actions())
            state = state.apply(action)
        self.assertTrue(state.is_terminal())
        # Every search after the first one tried to reuse its subtree.
        self.assertEqual(mcts.reuse_hits + mcts.reuse_misses, searches - 1)

    def test_reuse_never_crosses_games(self):
        mcts = engine(5, use_tree_reuse=True)
        s0 = GameState.new_game()
        a0 = mcts.search(s0)
        mcts.reset()
        self.assertIsNone(mcts.root)
        self.assertEqual(mcts.reuse_hits, 0)
        self.assertEqual(mcts.search(s0), mcts.search(s0))


if __name__ == "__main__":
    unittest.main()