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


class MCTSMoveSelector:
    """UCT Monte Carlo Tree Search move selector with random rollouts.

    Runs `simulations` iterations of Select → Expand → Rollout → Backpropagate,
    then returns the move of the most-visited child of the root.
    """

    def __init__(
        self,
        simulations: int = 200,
        c: float = math.sqrt(2),
        max_depth: int = 50,
    ):
        self.simulations = simulations
        self.c = c
        self.max_depth = max_depth

    def select(self, board: ChessBoard) -> str:
        root = MCTSNode(move=None, parent=None)
        root.unexplored_moves = board.legal_moves()[:]

        for _ in range(self.simulations):
            node, sim_board = self._select(root, board.copy())
            node, sim_board = self._expand(node, sim_board)
            value = self._rollout(sim_board)
            self._backpropagate(node, value)

        return max(root.children, key=lambda child: child.N).move

    def _select(self, node: MCTSNode, board: ChessBoard) -> "tuple[MCTSNode, ChessBoard]":
        while node.is_fully_expanded() and not board.is_game_over():
            node = node.best_child(self.c)
            board.push_uci(node.move)
        return node, board

    def _expand(self, node: MCTSNode, board: ChessBoard) -> "tuple[MCTSNode, ChessBoard]":
        if board.is_game_over() or not node.unexplored_moves:
            return node, board
        move = node.unexplored_moves.pop()
        board.push_uci(move)
        child = MCTSNode(move=move, parent=node)
        child.unexplored_moves = board.legal_moves()[:]
        node.children.append(child)
        return child, board

    def _rollout(self, board: ChessBoard) -> float:
        """Random playout returning value for the expanding player (who moved to reach this node)."""
        depth = 0
        perspective_flips = 0
        while not board.is_game_over() and depth < self.max_depth:
            board.push_uci(random.choice(board.legal_moves()))
            depth += 1
            perspective_flips += 1

        if board.is_game_over():
            raw = board.outcome_value()
            if perspective_flips % 2 == 0:
                return raw
            return 1.0 - raw if raw != 0.5 else 0.5
        return 0.5  # depth limit — assume draw

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        current = node
        while current is not None:
            current.N += 1
            current.W += value
            value = 1.0 - value if value != 0.5 else 0.5
            current = current.parent


class RandomMoveSelector:
    def select(self, board: ChessBoard) -> str:
        moves = board.legal_moves()
        if not moves:
            raise ValueError("select() called on a terminal board with no legal moves")
        return random.choice(moves)
