from chess_engine.board import ChessBoard
from chess_engine.move_selector import RandomMoveSelector

def test_returns_a_legal_move():
    board = ChessBoard()
    selector = RandomMoveSelector()
    move = selector.select(board)
    assert move in board.legal_moves()

def test_returns_different_moves_over_time():
    board = ChessBoard()
    selector = RandomMoveSelector()
    moves = {selector.select(board) for _ in range(30)}
    # Starting position has 20 legal moves; 30 samples must yield more than 1 unique
    assert len(moves) > 1

def test_raises_on_terminal_board():
    # Fool's mate — shortest possible checkmate
    board = ChessBoard()
    for move in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        board.push_uci(move)
    # Board is now checkmate — no legal moves
    assert board.is_game_over()
    selector = RandomMoveSelector()
    try:
        selector.select(board)
        assert False, "Expected ValueError"
    except ValueError:
        pass
