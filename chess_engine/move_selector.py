import math
import random
from chess_engine.board import ChessBoard


class MCTSNode:
    """A node in the UCT search tree.

    Stores visit count (N) and cumulative value (W) from the perspective
    of the player who just moved to reach this node.
    """

    def __init__(self, move: "str | None", parent: "MCTSNode | None"):
        self.move = move                    # UCI move that led here (None for root)
        self.parent = parent
        self.children: "list[MCTSNode]" = []
        self.unexplored_moves: list = []    # populated on first expand
        self.N: int = 0                     # visit count
        self.W: float = 0.0                 # total value for the player who moved here

    def is_fully_expanded(self) -> bool:
        return len(self.unexplored_moves) == 0

    def best_child(self, c: float = math.sqrt(2)) -> "MCTSNode":
        return max(self.children, key=lambda child: child.ucb1(c))

    def ucb1(self, c: float = math.sqrt(2)) -> float:
        if self.N == 0:
            return float("inf")
        exploit = self.W / self.N
        explore = c * math.sqrt(math.log(self.parent.N) / self.N)
        return exploit + explore


class RandomMoveSelector:
    def select(self, board: ChessBoard) -> str:
        moves = board.legal_moves()
        if not moves:
            raise ValueError("select() called on a terminal board with no legal moves")
        return random.choice(moves)
