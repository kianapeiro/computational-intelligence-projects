"""Core Tetris game logic."""
from typing import List, Tuple, Set, Optional

try:
    from tetris_evolution.tetris.constants import SHAPES, COLS, ROWS, SHAPE_SEQUENCE
except ImportError:
    from .constants import SHAPES, COLS, ROWS, SHAPE_SEQUENCE


def legal_x(shape: str, rot: int, x_off: int, cols: int = COLS) -> bool:
    """
    True if every square of (shape, rot) lies in 0 … cols-1 after x_off.
    """
    for dx, _ in SHAPES[shape][rot]:
        if not (0 <= x_off + dx < cols):
            return False
    return True


class Board:
    """Represents a Tetris game board."""

    def __init__(self, cols: int = COLS, rows: int = ROWS):
        """Initialize a new game board with given dimensions."""
        self.cols: int = cols
        self.rows: int = rows
        self.filled: Set[Tuple[int, int]] = set()
        self.game_over: bool = False

    def _fits(self, shape: str, rot: int, ox: int, oy: int) -> bool:
        """True if piece is within walls/floor and not colliding."""
        for dx, dy in SHAPES[shape][rot]:
            x, y = dx + ox, dy + oy
            if x < 0 or x >= self.cols:
                return False
            if y >= self.rows:
                return False
            if (x, y) in self.filled:
                return False
        return True

    def drop(self, shape: str, rot: int, ox: int) -> None:
        """Drop the piece straight down until blocked, then lock it."""
        if not legal_x(shape, rot, ox, self.cols) or self.game_over:
            return
        y = -5
        while self._fits(shape, rot, ox, y + 1):
            y += 1
        for dx, dy in SHAPES[shape][rot]:
            pos = (ox + dx, y + dy)
            self.filled.add(pos)
            if y + dy <= 0:
                self.game_over = True

    def score(self) -> int:
        """
        Calculate score with higher weights for filled squares at the bottom.
        Squares at the bottom of the board are worth more than those at the top.
        Additional points may be awarded for each full row.
        """
        score = 0

        """ TODO: Student implementation """

        return score

    def play_sequence(self,
                      placements: List[Tuple[int, int]],
                      seq: List[str] = SHAPE_SEQUENCE) -> int:
        """Return score after dropping every (rot,x) on the shape list."""
        b = Board(self.cols, self.rows)
        for (rot, x), shp in zip(placements, seq):
            if b.game_over:
                break
            b.drop(shp, rot % len(SHAPES[shp]), x)
        return b.score()
