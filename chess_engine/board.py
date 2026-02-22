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

    def copy(self) -> "ChessBoard":
        """Return an independent copy of this board."""
        new = ChessBoard.__new__(ChessBoard)
        new._board = self._board.copy()
        return new

    def outcome_value(self) -> float | None:
        """Return the result from the perspective of the player who JUST moved.

        Returns:
            1.0  — the player who just moved won
            0.5  — draw
            0.0  — the player who just moved lost
            None — game is still in progress
        """
        if not self._board.is_game_over():
            return None
        outcome = self._board.outcome()
        if outcome.winner is None:
            return 0.5
        # _board.turn is the NEXT player to move; the one who just moved is the opposite
        just_moved_is_white = self._board.turn == chess.BLACK
        if outcome.winner == just_moved_is_white:
            return 1.0
        return 0.0
