import numpy as np
import chess
from chess_engine.board import ChessBoard

# Piece order matches planes 0–5 (white) and 6–11 (black)
_PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                chess.ROOK, chess.QUEEN, chess.KING]


def encode(board: ChessBoard) -> np.ndarray:
    """Encode a board position as an (18, 8, 8) uint8 tensor.

    Planes  0– 5: White pieces — pawn, knight, bishop, rook, queen, king
    Planes  6–11: Black pieces — pawn, knight, bishop, rook, queen, king
    Plane  12:    Side to move — all 1 if white to move, all 0 if black
    Planes 13–16: Castling rights — WK, WQ, BK, BQ
    Plane  17:    En passant target square
    """
    b = board._board
    result = np.zeros((18, 8, 8), dtype=np.uint8)

    for i, piece_type in enumerate(_PIECE_TYPES):
        for sq in b.pieces(piece_type, chess.WHITE):
            result[i,     sq >> 3, sq & 7] = 1
        for sq in b.pieces(piece_type, chess.BLACK):
            result[i + 6, sq >> 3, sq & 7] = 1

    if b.turn == chess.WHITE:
        result[12] = 1

    if b.has_kingside_castling_rights(chess.WHITE):
        result[13] = 1
    if b.has_queenside_castling_rights(chess.WHITE):
        result[14] = 1
    if b.has_kingside_castling_rights(chess.BLACK):
        result[15] = 1
    if b.has_queenside_castling_rights(chess.BLACK):
        result[16] = 1

    if b.ep_square is not None:
        result[17, b.ep_square >> 3, b.ep_square & 7] = 1

    return result
