import random
from chess_engine.board import ChessBoard

class RandomMoveSelector:
    def select(self, board: ChessBoard) -> str:
        moves = board.legal_moves()
        if not moves:
            raise ValueError("select() called on a terminal board with no legal moves")
        return random.choice(moves)
