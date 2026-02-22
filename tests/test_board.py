from chess_engine.board import ChessBoard

def test_new_board_is_not_game_over():
    board = ChessBoard()
    assert not board.is_game_over()

def test_new_board_has_legal_moves():
    board = ChessBoard()
    assert len(board.legal_moves()) > 0

def test_push_move_updates_board():
    board = ChessBoard()
    board.push_uci("e2e4")
    assert board.fen() != ChessBoard.STARTING_FEN

def test_push_move_changes_turn():
    board = ChessBoard()
    board.push_uci("e2e4")
    assert board.turn() == "black"

def test_push_uci_raises_on_illegal_move():
    board = ChessBoard()
    try:
        board.push_uci("e2e5")  # illegal move
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_copy_is_independent():
    board = ChessBoard()
    copy = board.copy()
    copy.push_uci("e2e4")
    assert board.fen() != copy.fen()  # original unchanged


def test_copy_preserves_fen():
    board = ChessBoard()
    board.push_uci("e2e4")
    copy = board.copy()
    assert copy.fen() == board.fen()


def test_outcome_value_returns_none_when_game_ongoing():
    board = ChessBoard()
    assert board.outcome_value() is None


def test_outcome_value_white_wins_on_checkmate():
    # Scholar's mate: 1.e4 e5 2.Qh5 Nc6 3.Bc4 a6 4.Qxf7#
    board = ChessBoard()
    for move in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "a7a6", "h5f7"]:
        board.push_uci(move)
    assert board.outcome_value() == 1.0


def test_outcome_value_draw_on_stalemate():
    # f6/f7/f8 stalemate: white pawn on f7, white king on f6, black king on f8
    board = ChessBoard(fen="5k2/5P2/5K2/8/8/8/8/8 b - - 0 1")
    assert board.outcome_value() == 0.5
