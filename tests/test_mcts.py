import math
import pytest
from chess_engine.move_selector import MCTSNode


def test_ucb1_unvisited_child_returns_infinity():
    parent = MCTSNode(move=None, parent=None)
    parent.N = 10
    child = MCTSNode(move="e2e4", parent=parent)
    assert child.ucb1() == float("inf")


def test_ucb1_formula():
    parent = MCTSNode(move=None, parent=None)
    parent.N = 10
    child = MCTSNode(move="e2e4", parent=parent)
    child.N = 4
    child.W = 3.0
    expected = 3.0 / 4 + math.sqrt(2) * math.sqrt(math.log(10) / 4)
    assert child.ucb1() == pytest.approx(expected, rel=1e-6)


def test_best_child_picks_highest_ucb1():
    root = MCTSNode(move=None, parent=None)
    root.N = 5
    c1 = MCTSNode(move="e2e4", parent=root)
    c1.N = 2
    c1.W = 2.0
    c2 = MCTSNode(move="d2d4", parent=root)
    c2.N = 3
    c2.W = 1.0
    root.children = [c1, c2]
    assert root.best_child().move == "e2e4"


def test_is_fully_expanded_false_when_unexplored_remain():
    node = MCTSNode(move=None, parent=None)
    node.unexplored_moves = ["e2e4", "d2d4"]
    assert not node.is_fully_expanded()


def test_is_fully_expanded_true_when_no_unexplored():
    node = MCTSNode(move=None, parent=None)
    node.unexplored_moves = []
    assert node.is_fully_expanded()
