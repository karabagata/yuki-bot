import chess

class ChessBoard:
    STARTING_FEN = chess.STARTING_FEN

    def __init__(self, fen: str = chess.STARTING_FEN):
        self._board = chess.Board(fen)

    def is_game_over(self) -> bool:
        return self._board.is_game_over()

    def legal_moves(self) -> list[str]:
        return [move.uci() for move in self._board.legal_moves]

    def push_uci(self, uci: str) -> None:
        try:
            self._board.push_uci(uci)
        except (chess.IllegalMoveError, chess.InvalidMoveError) as exc:
            raise ValueError(f"Invalid or illegal move: {uci!r}") from exc

    def fen(self) -> str:
        return self._board.fen()

    def turn(self) -> str:
        return "white" if self._board.turn == chess.WHITE else "black"
