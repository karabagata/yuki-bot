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
