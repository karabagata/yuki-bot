import numpy as np
from chess_engine.board import ChessBoard
from chess_engine.encoder import encode


def test_encode_returns_correct_shape():
    board = ChessBoard()
    assert encode(board).shape == (18, 8, 8)


def test_encode_returns_uint8():
    board = ChessBoard()
    assert encode(board).dtype == np.uint8


def test_encode_values_are_binary():
    board = ChessBoard()
    result = encode(board)
    assert set(result.flatten().tolist()).issubset({0, 1})


def test_white_pawns_on_rank_2():
    board = ChessBoard()
    result = encode(board)
    # Plane 0 = white pawns; rank 2 is array index 1
    assert result[0, 1, :].sum() == 8
    assert result[0, 6, :].sum() == 0


def test_black_pawns_on_rank_7():
    board = ChessBoard()
    result = encode(board)
    # Plane 6 = black pawns; rank 7 is array index 6
    assert result[6, 6, :].sum() == 8
    assert result[6, 1, :].sum() == 0


def test_side_to_move_plane_all_ones_for_white():
    board = ChessBoard()
    result = encode(board)
    assert result[12].sum() == 64


def test_side_to_move_plane_all_zeros_for_black():
    board = ChessBoard()
    board.push_uci("e2e4")
    result = encode(board)
    assert result[12].sum() == 0


def test_all_castling_rights_set_at_start():
    board = ChessBoard()
    result = encode(board)
    assert result[13].sum() == 64  # white kingside
    assert result[14].sum() == 64  # white queenside
    assert result[15].sum() == 64  # black kingside
    assert result[16].sum() == 64  # black queenside


def test_en_passant_plane_empty_at_start():
    board = ChessBoard()
    assert encode(board)[17].sum() == 0


def test_en_passant_plane_marks_one_square_after_double_push():
    board = ChessBoard()
    board.push_uci("e2e4")   # white double pawn push — ep square is e3
    result = encode(board)
    assert result[17].sum() == 1


def test_encode_is_deterministic():
    board = ChessBoard()
    assert np.array_equal(encode(board), encode(board))
