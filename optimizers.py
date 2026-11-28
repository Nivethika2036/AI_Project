from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

from search_algos import astar
from warehouse import Cell, Warehouse

Order = Tuple[int, ...]


# ---------------------------------------------------------------------------
#  Cost matrix computed with A*
# ---------------------------------------------------------------------------
@dataclass
class CostMatrix:
    """D[i][j] = cheapest cost from node i to node j.  Node 0 = dock, 1..k = items."""
    D: List[List[float]]
    paths: Dict[Tuple[int, int], List[Cell]]
    nodes: List[Cell]
    astar_expanded: int = 0
    build_ms: float = 0.0


def build_cost_matrix(wh: Warehouse) -> CostMatrix:
    nodes = [wh.dock] + list(wh.items)
    n = len(nodes)
    D = [[0.0] * n for _ in range(n)]
    paths: Dict[Tuple[int, int], List[Cell]] = {}
    expanded = 0
    t0 = time.perf_counter()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r = astar(wh, nodes[i], nodes[j])
            if not r.found:
                raise ValueError(f"item {j} is unreachable from node {i}")
            D[i][j] = r.cost
            paths[(i, j)] = r.path
            expanded += r.expanded
    return CostMatrix(D, paths, nodes, expanded, (time.perf_counter() - t0) * 1000)


def tour_cost(D: Sequence[Sequence[float]], order: Sequence[int]) -> float:
    """Dock -> items in `order` (items numbered 0..k-1) -> dock."""
    cost = D[0][order[0] + 1]
    for a, b in zip(order, order[1:]):
        cost += D[a + 1][b + 1]
    return cost + D[order[-1] + 1][0]


# ---------------------------------------------------------------------------
#  Result container
# ---------------------------------------------------------------------------
@dataclass
class TourResult:
    algorithm: str
    order: Order
    cost: float
    evaluations: int = 0
    time_ms: float = 0.0
    history: List[float] = field(default_factory=list)   # best cost over time
    trace: List[float] = field(default_factory=list)     # SA only: current cost over time


# ---------------------------------------------------------------------------
#  Neighbourhood moves
# ---------------------------------------------------------------------------
def _swap(order: Order, i: int, j: int) -> Order:
    o = list(order)
    o[i], o[j] = o[j], o[i]
    return tuple(o)


def _reverse(order: Order, i: int, j: int) -> Order:
    return order[:i] + order[i:j + 1][::-1] + order[j + 1:]


def neighbours(order: Order):
    """All swap and 2-opt (segment reversal) neighbours of a tour."""
    k = len(order)
    for i, j in combinations(range(k), 2):
        yield _swap(order, i, j)
        if j - i > 1:                         # reversal of 2 items == swap
            yield _reverse(order, i, j)


# ---------------------------------------------------------------------------
#  Baseline: nearest neighbour (greedy construction)
# ---------------------------------------------------------------------------
def nearest_neighbour(D, k: int) -> TourResult:
    t0 = time.perf_counter()
    left = set(range(k))
    cur, order, evals = 0, [], 0
    while left:
        nxt = min(left, key=lambda j: D[cur][j + 1])
        evals += len(left)
        order.append(nxt)
        left.remove(nxt)
        cur = nxt + 1
    o = tuple(order)
    c = tour_cost(D, o)
    return TourResult("Nearest-Neighbour", o, c, evals,
                      (time.perf_counter() - t0) * 1000, [c])


# ---------------------------------------------------------------------------
#  Hill climbing (steepest ascent, random restarts)
# ---------------------------------------------------------------------------
def hill_climbing(D, k: int, restarts: int = 1, seed: int = 0,
                  start: Optional[Order] = None) -> TourResult:
    """
    Steepest-ascent hill climbing: look at ALL neighbours, move to the best one
    if it improves the current tour, stop at a local optimum.  Random restarts
    help to escape poor local optima.
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()
    best_o: Optional[Order] = None
    best_c = math.inf
    evals = 0
    history: List[float] = []
    for r in range(restarts):
        if start is not None and r == 0:
            cur = tuple(start)
        else:
            lst = list(range(k))
            rng.shuffle(lst)
            cur = tuple(lst)
        cur_c = tour_cost(D, cur)
        evals += 1
        while True:
            nb_best, nb_c = None, cur_c
            for nb in neighbours(cur):
                c = tour_cost(D, nb)
                evals += 1
                if c < nb_c - 1e-9:
                    nb_best, nb_c = nb, c
            if nb_best is None:                  # local optimum reached
                break
            cur, cur_c = nb_best, nb_c
            history.append(min(best_c, cur_c))
        if cur_c < best_c:
            best_o, best_c = cur, cur_c
        history.append(best_c)
    name = "Hill Climbing" if restarts == 1 else f"Hill Climbing x{restarts}"
    return TourResult(name, best_o, best_c, evals,
                      (time.perf_counter() - t0) * 1000, history)


# ---------------------------------------------------------------------------
#  Simulated annealing
# ---------------------------------------------------------------------------
def simulated_annealing(D, k: int, iterations: int = 6000, seed: int = 0,
                        t_start: Optional[float] = None, t_end: float = 0.05,
                        start: Optional[Order] = None) -> TourResult:
    """
    Simulated annealing with geometric cooling  T_i = T0 * alpha^i.
    A random neighbour (swap or segment reversal) is always accepted if it is
    better, and accepted with probability exp(-delta / T) if it is worse.
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if start is None:
        lst = list(range(k))
        rng.shuffle(lst)
        cur = tuple(lst)
    else:
        cur = tuple(start)
    cur_c = tour_cost(D, cur)
    best, best_c = cur, cur_c
    evals = 1

    if t_start is None:                       # scale T0 to the typical leg length
        legs = [D[i][j] for i in range(k + 1) for j in range(k + 1) if i != j]
        t_start = 0.5 * sum(legs) / len(legs)
    alpha = (t_end / t_start) ** (1.0 / iterations)
    T = t_start
    history: List[float] = [best_c]
    trace: List[float] = [cur_c]

    for it in range(iterations):
        i, j = sorted(rng.sample(range(k), 2))
        cand = _swap(cur, i, j) if rng.random() < 0.5 else _reverse(cur, i, j)
        c = tour_cost(D, cand)
        evals += 1
        delta = c - cur_c
        if delta < 0 or rng.random() < math.exp(-delta / T):
            cur, cur_c = cand, c
            if cur_c < best_c:
                best, best_c = cur, cur_c
        T *= alpha
        if it % 25 == 0:
            history.append(best_c)
            trace.append(cur_c)
    history.append(best_c)
    trace.append(cur_c)
    return TourResult("Simulated Annealing", best, best_c, evals,
                      (time.perf_counter() - t0) * 1000, history, trace)


# ---------------------------------------------------------------------------
#  Exact reference solution (Held-Karp dynamic programming)
# ---------------------------------------------------------------------------
def held_karp(D, k: int) -> TourResult:
    """Exact optimum in O(2^k * k^2).  Used only as a yard-stick (k <= 13)."""
    t0 = time.perf_counter()
    INF = math.inf
    size = 1 << k
    dp = [[INF] * k for _ in range(size)]
    prev = [[-1] * k for _ in range(size)]
    for j in range(k):
        dp[1 << j][j] = D[0][j + 1]
    evals = 0
    for mask in range(1, size):
        for j in range(k):
            cur = dp[mask][j]
            if cur == INF:
                continue
            for n in range(k):
                if mask & (1 << n):
                    continue
                nm = mask | (1 << n)
                c = cur + D[j + 1][n + 1]
                evals += 1
                if c < dp[nm][n]:
                    dp[nm][n] = c
                    prev[nm][n] = j
    full = size - 1
    best_c, last = min((dp[full][j] + D[j + 1][0], j) for j in range(k))
    order, mask = [], full
    while last != -1:
        order.append(last)
        pl = prev[mask][last]
        mask ^= 1 << last
        last = pl
    order.reverse()
    return TourResult("Optimal (Held-Karp)", tuple(order), best_c, evals,
                      (time.perf_counter() - t0) * 1000, [best_c])


# ---------------------------------------------------------------------------
#  Turn an item order into a full cell-by-cell route
# ---------------------------------------------------------------------------
def build_route(cm: CostMatrix, order: Sequence[int]) -> List[List[Cell]]:
    """Return the legs [dock->i1, i1->i2, ..., ik->dock] as lists of cells."""
    nodes = [0] + [o + 1 for o in order] + [0]
    return [cm.paths[(a, b)] for a, b in zip(nodes, nodes[1:])]
