"""UCT selection for two-player zero-sum MCTS.

Upper Confidence Bound for Trees combines *exploitation* (the observed
mean payoff of a child) with *exploration* (how rarely the child has been
sampled)::

    UCT(s,a) = Q(s,a) + c * sqrt(ln N(s) / N(s,a))

where Q(s,a) is the mean value of child ``a`` **from the perspective of
the player choosing at ``s``**, N(s) is the parent's visit count,
N(s,a) the child's visit count, and ``c`` the exploration constant.

Unvisited children (N(s,a) == 0) must never be discarded: the statistical
formula is undefined for them, so they receive infinite score and are
always chosen before any visited child.
"""

import math

INFINITY = float("inf")


def uct_score(parent_visits, child_visits, child_q, c_param):
    """UCT score of a child from the parent's (chooser's) perspective.

    Returns
    -------
    float or INFINITY
        INFINITY when either count is 0 (unvisited child -> explore first),
        otherwise the UCT score.
    """
    if parent_visits == 0 or child_visits == 0:
        return INFINITY
    mean_value = -child_q  # negamax: child's player is our opponent
    return mean_value + c_param * math.sqrt(math.log(parent_visits) / child_visits)


def select_best_child(node, c_param):
    """Return the child of ``node`` with the highest UCT score.

    Ties are resolved toward the first child in expansion order, which
    keeps the search deterministic for a fixed seed.
    """
    best = None
    best_score = -INFINITY
    for child in node.children:
        score = uct_score(node.visits, child.visits, child.q, c_param)
        if score > best_score:
            best_score = score
            best = child
    return best