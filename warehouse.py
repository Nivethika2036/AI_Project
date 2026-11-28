from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

Cell = Tuple[int, int]

FREE = 0      # normal aisle
WALL = 1      # shelf / wall (blocked)
SLOW = 2      # slow zone (passable but expensive)

SLOW_COST = 4
FREE_COST = 1

# Action name -> (dx, dy).  The order is the tie-breaking order used by the
# search algorithms (so results are reproducible).
ACTIONS: Dict[str, Cell] = {
    "UP": (0, -1),
    "RIGHT": (1, 0),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
}


@dataclass
class Warehouse:
    """A grid world.  grid[y][x] holds FREE / WALL / SLOW."""

    grid: List[List[int]]
    dock: Cell
    items: List[Cell] = field(default_factory=list)
    name: str = "warehouse"

    # ------------------------------------------------------------------ basic
    @property
    def width(self) -> int:
        return len(self.grid[0])

    @property
    def height(self) -> int:
        return len(self.grid)

    def in_bounds(self, c: Cell) -> bool:
        return 0 <= c[0] < self.width and 0 <= c[1] < self.height

    def is_blocked(self, c: Cell) -> bool:
        return self.grid[c[1]][c[0]] == WALL

    def is_free(self, c: Cell) -> bool:
        return self.in_bounds(c) and not self.is_blocked(c)

    def step_cost(self, c: Cell) -> int:
        """Cost of ENTERING cell c."""
        return SLOW_COST if self.grid[c[1]][c[0]] == SLOW else FREE_COST

    # ---------------------------------------------------- successor function
    def successors(self, c: Cell) -> Iterator[Tuple[str, Cell, int]]:
        """Yield (action, next_cell, step_cost) for every legal move."""
        for name, (dx, dy) in ACTIONS.items():
            n = (c[0] + dx, c[1] + dy)
            if self.is_free(n):
                yield name, n, self.step_cost(n)

    # --------------------------------------------------------------- helpers
    def free_cells(self) -> List[Cell]:
        return [(x, y) for y in range(self.height) for x in range(self.width)
                if self.grid[y][x] != WALL]

    def pickup_candidates(self) -> List[Cell]:
        """Aisle cells that touch a shelf: realistic places to pick an item."""
        out = []
        for (x, y) in self.free_cells():
            if self.grid[y][x] != FREE or (x, y) == self.dock:
                continue
            for dx, dy in ACTIONS.values():
                n = (x + dx, y + dy)
                if self.in_bounds(n) and self.grid[n[1]][n[0]] == WALL:
                    out.append((x, y))
                    break
        return out

    def place_random_items(self, k: int, seed: int = 0) -> None:
        rng = random.Random(seed)
        cands = self.pickup_candidates()
        self.items = rng.sample(cands, k)

    def render_text(self, path: Optional[Sequence[Cell]] = None) -> str:
        """ASCII rendering (used by the CLI)."""
        on_path = set(path or [])
        rows = []
        for y in range(self.height):
            row = ""
            for x in range(self.width):
                c = (x, y)
                if c == self.dock:
                    row += "D"
                elif c in self.items:
                    row += str(self.items.index(c) + 1)[-1]
                elif c in on_path:
                    row += "*"
                elif self.grid[y][x] == WALL:
                    row += "#"
                elif self.grid[y][x] == SLOW:
                    row += "~"
                else:
                    row += "."
            rows.append(row)
        return "\n".join(rows)


# ---------------------------------------------------------------------------
#  Map generators
# ---------------------------------------------------------------------------
def build_warehouse(n_items: int = 8, seed: int = 1) -> Warehouse:
    """
    The default 32 x 19 warehouse: three bands of shelf blocks, cross aisles,
    a loading dock in the bottom-left corner and a few slow (congested) zones
    that make the cheapest route different from the shortest route.
    """
    W, H = 32, 19
    grid = [[FREE] * W for _ in range(H)]

    # shelf blocks
    for y0 in (3, 8, 13):
        for x0, length in ((2, 6), (10, 6), (18, 6), (26, 4)):
            for x in range(x0, x0 + length):
                for y in (y0, y0 + 1):
                    grid[y][x] = WALL

    # slow zones (congested cross-aisle crossings / wet floor)
    for (x0, y0, x1, y1) in ((8, 2, 9, 10), (16, 6, 17, 15), (24, 0, 25, 7),
                             (2, 6, 7, 7), (18, 11, 23, 12)):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if grid[y][x] == FREE:
                    grid[y][x] = SLOW

    wh = Warehouse(grid=grid, dock=(1, 17), name="default warehouse")
    wh.place_random_items(n_items, seed)
    return wh


def build_random_grid(width: int, height: int, density: float,
                      seed: int = 0) -> Warehouse:
    """Random obstacle grid, used to study how the algorithms scale."""
    rng = random.Random(seed)
    grid = [[WALL if rng.random() < density else FREE for _ in range(width)]
            for _ in range(height)]
    # random slow cells (10 %)
    for y in range(height):
        for x in range(width):
            if grid[y][x] == FREE and rng.random() < 0.10:
                grid[y][x] = SLOW
    dock = (0, height - 1)
    grid[dock[1]][dock[0]] = FREE
    return Warehouse(grid=grid, dock=dock, name=f"random {width}x{height} d={density}")


def reachable_from(wh: Warehouse, start: Cell) -> set:
    """Flood fill: all cells reachable from start (used to pick valid goals)."""
    seen = {start}
    stack = [start]
    while stack:
        c = stack.pop()
        for _, n, _ in wh.successors(c):
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return seen


def path_cost(wh: Warehouse, path: Sequence[Cell]) -> int:
    """Total cost of a path (sum of the cost of every entered cell)."""
    return sum(wh.step_cost(c) for c in path[1:])
