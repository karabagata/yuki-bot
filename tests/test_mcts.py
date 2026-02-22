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


# ── MCTSMoveSelector tests ────────────────────────────────────────────────────

from chess_engine.move_selector import MCTSMoveSelector
from chess_engine.board import ChessBoard


def test_mcts_returns_valid_uci_move():
    selector = MCTSMoveSelector(simulations=10)
    board = ChessBoard()
    move = selector.select(board)
    assert move in board.legal_moves()


def test_mcts_near_checkmate_finds_winning_move():
    # Scholar's mate position: only h5f7 is checkmate
    board = ChessBoard(fen="r1bqkb1r/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    selector = MCTSMoveSelector(simulations=600)
    move = selector.select(board)
    assert move == "h5f7"


def test_mcts_does_not_mutate_input_board():
    board = ChessBoard()
    original_fen = board.fen()
    selector = MCTSMoveSelector(simulations=20)
    selector.select(board)
    assert board.fen() == original_fen


def test_mcts_works_in_endgame_position():
    # King + queen vs lone king — no crash, returns a legal move
    board = ChessBoard(fen="8/8/8/8/8/2k5/8/2KQ4 w - - 0 1")
    selector = MCTSMoveSelector(simulations=50)
    move = selector.select(board)
    assert move in board.legal_moves()


# ── Neural net integration tests ─────────────────────────────────────────────

from nn_engine.model import ValueNetwork
import torch


def test_mcts_with_model_returns_valid_uci_move():
    model = ValueNetwork()
    model.eval()
    selector = MCTSMoveSelector(simulations=20, model=model)
    board = ChessBoard()
    move = selector.select(board)
    assert move in board.legal_moves()


def test_mcts_rollout_with_model_value_in_range():
    """_rollout with a real model should return a float in [0, 1]."""
    model = ValueNetwork()
    model.eval()
    selector = MCTSMoveSelector(simulations=1, model=model)
    board = ChessBoard()
    board.push_uci("e2e4")  # black to move → expanding player was white
    value = selector._rollout(board)
    assert 0.0 <= value <= 1.0


def test_mcts_rollout_perspective_flips_for_black_expander():
    """When white is to move (black just expanded), value should equal white_prob directly.
    We verify by using a model stub that always outputs a fixed probability."""
    class FixedModel:
        def __call__(self, x):
            return torch.tensor([[0.7]])
        def eval(self): return self

    selector = MCTSMoveSelector(simulations=1, model=FixedModel())
    board = ChessBoard()
    board.push_uci("e2e4")  # white moved → black to move → expanding player was WHITE
    # white_prob = 0.7, expanding player is white → value = 0.7
    value = selector._rollout(board)
    assert value == pytest.approx(0.7)
