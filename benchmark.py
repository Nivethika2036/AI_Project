from __future__ import annotations

import csv
import os
import random
import statistics as st
from typing import Dict, List

from optimizers import (build_cost_matrix, held_karp, hill_climbing,
                        nearest_neighbour, simulated_annealing)
from search_algos import ALGORITHMS
from warehouse import (build_random_grid, build_warehouse, reachable_from)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------------------
#  Experiment A - path planning on the default warehouse
# ---------------------------------------------------------------------------
def experiment_paths(n_queries: int = 150, seed: int = 7) -> List[Dict]:
    wh = build_warehouse(8, seed=1)
    rng = random.Random(seed)
    cells = wh.free_cells()
    queries = []
    while len(queries) < n_queries:
        a, b = rng.sample(cells, 2)
        queries.append((a, b))

    raw = {name: [] for name in ALGORITHMS}
    for a, b in queries:
        opt = ALGORITHMS["UCS"](wh, a, b).cost
        for name, fn in ALGORITHMS.items():
            r = fn(wh, a, b)
            raw[name].append((r, opt))

    rows = []
    for name, lst in raw.items():
        costs = [r.cost for r, _ in lst]
        rows.append({
            "algorithm": name,
            "queries": n_queries,
            "found_%": 100 * _mean([1.0 if r.found else 0.0 for r, _ in lst]),
            "avg_cost": _mean(costs),
            "avg_steps": _mean([r.steps for r, _ in lst]),
            "avg_expanded": _mean([r.expanded for r, _ in lst]),
            "avg_generated": _mean([r.generated for r, _ in lst]),
            "avg_max_frontier": _mean([r.max_frontier for r, _ in lst]),
            "avg_time_ms": _mean([r.time_ms for r, _ in lst]),
            "optimal_%": 100 * _mean([1.0 if abs(r.cost - o) < 1e-9 else 0.0
                                      for r, o in lst]),
            "avg_cost_gap_%": 100 * _mean([(r.cost - o) / o for r, o in lst if o > 0]),
        })
    return rows


# ---------------------------------------------------------------------------
#  Experiment B - scalability on random grids
# ---------------------------------------------------------------------------
def experiment_scaling(sizes=(20, 40, 60, 80), density: float = 0.25,
                       seeds=(0, 1, 2, 3, 4)) -> List[Dict]:
    rows = []
    for n in sizes:
        acc = {name: {"exp": [], "time": [], "cost": []} for name in ALGORITHMS}
        used = 0
        for s in seeds:
            wh = build_random_grid(n, n, density, seed=s)
            reach = reachable_from(wh, wh.dock)
            if len(reach) < 0.3 * n * n:
                continue                                  # skip degenerate maps
            goal = max(reach, key=lambda c: abs(c[0] - wh.dock[0]) + abs(c[1] - wh.dock[1]))
            used += 1
            for name, fn in ALGORITHMS.items():
                r = fn(wh, wh.dock, goal)
                acc[name]["exp"].append(r.expanded)
                acc[name]["time"].append(r.time_ms)
                acc[name]["cost"].append(r.cost)
        for name, d in acc.items():
            rows.append({"grid": f"{n}x{n}", "cells": n * n, "algorithm": name,
                         "maps": used,
                         "avg_expanded": _mean(d["exp"]),
                         "avg_time_ms": _mean(d["time"]),
                         "avg_cost": _mean(d["cost"])})
    return rows


# ---------------------------------------------------------------------------
#  Experiment C - delivery-order optimisation
# ---------------------------------------------------------------------------
def experiment_tours(ks=(6, 8, 10, 12, 20), seeds=range(10), sa_iters: int = 6000) -> List[Dict]:
    rows = []
    for k in ks:
        agg: Dict[str, Dict[str, List[float]]] = {}
        for s in seeds:
            wh = build_warehouse(k, seed=100 + s)
            cm = build_cost_matrix(wh)
            D = cm.D
            sa_long = simulated_annealing(D, k, iterations=5 * sa_iters, seed=s)
            sa_long.algorithm = f"Simulated Annealing ({5 * sa_iters // 1000}k)"
            runs = [
                nearest_neighbour(D, k),
                hill_climbing(D, k, restarts=1, seed=s),
                hill_climbing(D, k, restarts=10, seed=s),
                simulated_annealing(D, k, iterations=sa_iters, seed=s),
                sa_long,
            ]
            if k <= 12:
                runs.append(held_karp(D, k))
                ref = runs[-1].cost
            else:
                ref = min(r.cost for r in runs)           # best found
            for r in runs:
                a = agg.setdefault(r.algorithm, {"cost": [], "gap": [], "evals": [],
                                                 "time": [], "hit": []})
                a["cost"].append(r.cost)
                a["gap"].append(100 * (r.cost - ref) / ref)
                a["evals"].append(r.evaluations)
                a["time"].append(r.time_ms)
                a["hit"].append(1.0 if abs(r.cost - ref) < 1e-9 else 0.0)
        for name, a in agg.items():
            rows.append({"items": k, "algorithm": name, "instances": len(list(seeds)),
                         "reference": "optimal" if k <= 12 else "best found",
                         "avg_cost": _mean(a["cost"]),
                         "avg_gap_%": _mean(a["gap"]),
                         "reaches_reference_%": 100 * _mean(a["hit"]),
                         "avg_evaluations": _mean(a["evals"]),
                         "avg_time_ms": _mean(a["time"])})
    return rows


# ---------------------------------------------------------------------------
#  Utilities
# ---------------------------------------------------------------------------
def save_csv(rows: List[Dict], name: str) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def print_table(rows: List[Dict], title: str) -> None:
    print(f"\n=== {title} ===")
    cols = list(rows[0].keys())
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    widths = [max(len(c), max(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))


def run_all(verbose: bool = True):
    a = experiment_paths()
    b = experiment_scaling()
    c = experiment_tours()
    save_csv(a, "exp_A_path_planning.csv")
    save_csv(b, "exp_B_scaling.csv")
    save_csv(c, "exp_C_tour_optimisation.csv")
    if verbose:
        print_table(a, "A. Path planning (default warehouse, 150 random queries)")
        print_table(b, "B. Scaling on random grids (25% obstacles)")
        print_table(c, "C. Delivery-order optimisation (10 instances per size)")
    return a, b, c


if __name__ == "__main__":
    run_all()
