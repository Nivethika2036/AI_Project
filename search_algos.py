from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from warehouse import Cell, Warehouse, path_cost


# ---------------------------------------------------------------------------
#  Heuristic
# ---------------------------------------------------------------------------
def manhattan(a: Cell, b: Cell) -> int:
    """
    Admissible and consistent: each move changes |dx|+|dy| by exactly 1 and
    costs at least 1, so h never over-estimates the true remaining cost.
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---------------------------------------------------------------------------
#  Result container
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    algorithm: str
    found: bool
    path: List[Cell] = field(default_factory=list)
    cost: float = float("inf")
    steps: int = 0                      # number of moves in the path
    expanded: int = 0                   # states removed from the frontier & expanded
    generated: int = 0                  # states put on the frontier
    max_frontier: int = 0
    time_ms: float = 0.0
    expanded_order: List[Cell] = field(default_factory=list)


def _reconstruct(parent: Dict[Cell, Optional[Cell]], goal: Cell) -> List[Cell]:
    path = []
    cur: Optional[Cell] = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def _finish(res: SearchResult, wh: Warehouse, parent, goal: Cell, t0: float):
    res.time_ms = (time.perf_counter() - t0) * 1000.0
    if res.found:
        res.path = _reconstruct(parent, goal)
        res.steps = len(res.path) - 1
        res.cost = path_cost(wh, res.path)
    return res


# ---------------------------------------------------------------------------
#  1. Breadth-First Search
# ---------------------------------------------------------------------------
def bfs(wh: Warehouse, start: Cell, goal: Cell) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("BFS", False)
    if start == goal:
        res.found = True
        return _finish(res, wh, {start: None}, goal, t0)

    frontier = deque([start])
    parent: Dict[Cell, Optional[Cell]] = {start: None}   # doubles as 'reached' set
    res.generated = 1
    while frontier:
        res.max_frontier = max(res.max_frontier, len(frontier))
        node = frontier.popleft()
        res.expanded += 1
        res.expanded_order.append(node)
        for _, nxt, _ in wh.successors(node):
            if nxt not in parent:
                parent[nxt] = node
                res.generated += 1
                if nxt == goal:                      # goal test on generation
                    res.found = True
                    return _finish(res, wh, parent, goal, t0)
                frontier.append(nxt)
    return _finish(res, wh, parent, goal, t0)


# ---------------------------------------------------------------------------
#  2. Depth-First Search (graph search with an explored set)
# ---------------------------------------------------------------------------
def dfs(wh: Warehouse, start: Cell, goal: Cell) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("DFS", False)
    stack: List[Tuple[Cell, Optional[Cell]]] = [(start, None)]
    parent: Dict[Cell, Optional[Cell]] = {}
    res.generated = 1
    while stack:
        res.max_frontier = max(res.max_frontier, len(stack))
        node, par = stack.pop()
        if node in parent:                          # already expanded
            continue
        parent[node] = par
        res.expanded += 1
        res.expanded_order.append(node)
        if node == goal:
            res.found = True
            return _finish(res, wh, parent, goal, t0)
        # push in reverse so the first action in ACTIONS is explored first
        for _, nxt, _ in reversed(list(wh.successors(node))):
            if nxt not in parent:
                stack.append((nxt, node))
                res.generated += 1
    return _finish(res, wh, parent, goal, t0)


# ---------------------------------------------------------------------------
#  3. Uniform-Cost Search (Dijkstra)
# ---------------------------------------------------------------------------
def ucs(wh: Warehouse, start: Cell, goal: Cell) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("UCS", False)
    tie = itertools.count()
    frontier = [(0, next(tie), start)]
    best_g: Dict[Cell, int] = {start: 0}
    parent: Dict[Cell, Optional[Cell]] = {start: None}
    closed = set()
    res.generated = 1
    while frontier:
        res.max_frontier = max(res.max_frontier, len(frontier))
        g, _, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        res.expanded += 1
        res.expanded_order.append(node)
        if node == goal:                              # goal test on expansion
            res.found = True
            return _finish(res, wh, parent, goal, t0)
        for _, nxt, c in wh.successors(node):
            ng = g + c
            if nxt not in best_g or ng < best_g[nxt]:
                best_g[nxt] = ng
                parent[nxt] = node
                heapq.heappush(frontier, (ng, next(tie), nxt))
                res.generated += 1
    return _finish(res, wh, parent, goal, t0)


# ---------------------------------------------------------------------------
#  4. Greedy Best-First Search   f(n) = h(n)
# ---------------------------------------------------------------------------
def greedy(wh: Warehouse, start: Cell, goal: Cell,
           h: Callable[[Cell, Cell], int] = manhattan) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("Greedy", False)
    tie = itertools.count()
    frontier = [(h(start, goal), next(tie), start)]
    parent: Dict[Cell, Optional[Cell]] = {start: None}
    closed = set()
    res.generated = 1
    while frontier:
        res.max_frontier = max(res.max_frontier, len(frontier))
        _, _, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        res.expanded += 1
        res.expanded_order.append(node)
        if node == goal:
            res.found = True
            return _finish(res, wh, parent, goal, t0)
        for _, nxt, _ in wh.successors(node):
            if nxt not in parent:
                parent[nxt] = node
                heapq.heappush(frontier, (h(nxt, goal), next(tie), nxt))
                res.generated += 1
    return _finish(res, wh, parent, goal, t0)


# ---------------------------------------------------------------------------
#  5. A* Search   f(n) = g(n) + h(n)
# ---------------------------------------------------------------------------
def astar(wh: Warehouse, start: Cell, goal: Cell,
          h: Callable[[Cell, Cell], int] = manhattan) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("A*", False)
    tie = itertools.count()
    frontier = [(h(start, goal), next(tie), 0, start)]
    best_g: Dict[Cell, int] = {start: 0}
    parent: Dict[Cell, Optional[Cell]] = {start: None}
    closed = set()
    res.generated = 1
    while frontier:
        res.max_frontier = max(res.max_frontier, len(frontier))
        _, _, g, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        res.expanded += 1
        res.expanded_order.append(node)
        if node == goal:
            res.found = True
            return _finish(res, wh, parent, goal, t0)
        for _, nxt, c in wh.successors(node):
            ng = g + c
            if nxt not in best_g or ng < best_g[nxt]:
                best_g[nxt] = ng
                parent[nxt] = node
                heapq.heappush(frontier, (ng + h(nxt, goal), next(tie), ng, nxt))
                res.generated += 1
    return _finish(res, wh, parent, goal, t0)


# ---------------------------------------------------------------------------
#  Registry used by the benchmark, the CLI and the GUI
# ---------------------------------------------------------------------------
ALGORITHMS: Dict[str, Callable[..., SearchResult]] = {
    "BFS": bfs,
    "DFS": dfs,
    "UCS": ucs,
    "Greedy": greedy,
    "A*": astar,
}
