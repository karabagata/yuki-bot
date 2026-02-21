import random
from chess_engine.board import ChessBoard

class RandomMoveSelector:
    def select(self, board: ChessBoard) -> str:
        return random.choice(board.legal_moves())
