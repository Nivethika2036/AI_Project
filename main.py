import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def _cell(text: str):
    x, y = text.split(",")
    return int(x), int(y)


def use_headless_backend():
    import matplotlib
    matplotlib.use("Agg")


# ---------------------------------------------------------------------------
def cmd_path(args):
    from search_algos import ALGORITHMS
    from warehouse import build_warehouse
    wh = build_warehouse(args.items, args.seed)
    start = _cell(args.start) if args.start else wh.dock
    goal = _cell(args.goal) if args.goal else wh.items[0]
    for c in (start, goal):
        if not wh.is_free(c):
            sys.exit(f"cell {c} is not a free cell")
    names = list(ALGORITHMS) if args.algo == "all" else [args.algo]
    for n in names:
        r = ALGORITHMS[n](wh, start, goal)
        print(f"{n:7s} found={r.found}  cost={r.cost:.0f}  steps={r.steps}  "
              f"expanded={r.expanded}  generated={r.generated}  "
              f"max_frontier={r.max_frontier}  time={r.time_ms:.2f} ms")
    if len(names) == 1:
        print()
        print(wh.render_text(r.path))
        print("\nD = dock, digits = items, * = path, # = shelf, ~ = slow zone")


def cmd_tour(args):
    from optimizers import (build_cost_matrix, held_karp, hill_climbing,
                            nearest_neighbour, simulated_annealing)
    from warehouse import build_warehouse
    wh = build_warehouse(args.items, args.seed)
    cm = build_cost_matrix(wh)
    k = args.items
    runs = [nearest_neighbour(cm.D, k), hill_climbing(cm.D, k, 1, args.seed),
            hill_climbing(cm.D, k, 10, args.seed),
            simulated_annealing(cm.D, k, 6000, args.seed)]
    if k <= 12:
        runs.append(held_karp(cm.D, k))
    print(f"{k} items at {wh.items}")
    print(f"cost matrix built with A*: {cm.astar_expanded} states expanded, "
          f"{cm.build_ms:.0f} ms\n")
    for r in runs:
        order = " > ".join(str(i + 1) for i in r.order)
        print(f"{r.algorithm:22s} cost={r.cost:6.0f}  evals={r.evaluations:7d}  "
              f"time={r.time_ms:8.1f} ms   D > {order} > D")


def cmd_benchmark(args):
    use_headless_backend()
    import benchmark
    import visualize as V
    a, b, c = benchmark.run_all(verbose=True)
    os.makedirs(RESULTS, exist_ok=True)
    V.plot_exp_A(a, os.path.join(RESULTS, "fig_exp_A_paths.png"))
    V.plot_exp_B(b, os.path.join(RESULTS, "fig_exp_B_scaling.png"))
    V.plot_exp_C(c, os.path.join(RESULTS, "fig_exp_C_tours.png"))
    print(f"\nCSV tables and charts saved in {RESULTS}")


def cmd_demo(args):
    use_headless_backend()
    import benchmark
    import visualize as V
    from optimizers import (build_cost_matrix, held_karp, hill_climbing,
                            nearest_neighbour, simulated_annealing)
    from warehouse import build_warehouse

    os.makedirs(RESULTS, exist_ok=True)
    out = lambda n: os.path.join(RESULTS, n)
    wh = build_warehouse(8, seed=1)

    # 1. search algorithms on a query where they visibly disagree
    start, goal = V.showcase_query(wh)
    res = V.run_all_searches(wh, start, goal)
    V.plot_search_comparison(wh, start, goal, res, out("fig_search_comparison.png"))
    print(f"search comparison  : {start} -> {goal}")
    for n, r in res.items():
        print(f"   {n:7s} cost={r.cost:4.0f} expanded={r.expanded}")
    V.animate_search(wh, start, goal, res, out("search_animation.gif"))
    print("animation          : search_animation.gif")

    # 2. delivery order
    cm = build_cost_matrix(wh)
    k = len(wh.items)
    def best_of(fn, n=3):          # same seed -> same tour; keep the least-noisy timing
        rs = [fn() for _ in range(n)]
        return min(rs, key=lambda r: r.time_ms)
    runs = [best_of(lambda: nearest_neighbour(cm.D, k)),
            best_of(lambda: hill_climbing(cm.D, k, 1, 0)),
            best_of(lambda: hill_climbing(cm.D, k, 10, 0)),
            best_of(lambda: simulated_annealing(cm.D, k, 6000, 0)),
            best_of(lambda: held_karp(cm.D, k))]
    V.plot_tour_comparison(wh, cm, runs, out("fig_tour_comparison.png"))
    print("tour comparison    : fig_tour_comparison.png")
    for r in runs:
        print(f"   {r.algorithm:22s} cost={r.cost:.0f}")

    # 3. convergence on a harder instance (14 items)
    wh2 = build_warehouse(14, seed=5)
    cm2 = build_cost_matrix(wh2)
    sa = simulated_annealing(cm2.D, 14, 8000, seed=2)
    hc = hill_climbing(cm2.D, 14, 10, seed=2)
    best = min(sa.cost, hc.cost)
    V.plot_convergence(sa, hc, best, 8000, out("fig_convergence.png"))
    print("convergence plot   : fig_convergence.png")

    # 4. benchmarks
    cmd_benchmark(args)


def cmd_gui(args):
    import matplotlib
    # try to get an interactive backend; fall back with a clear message
    if matplotlib.get_backend().lower() == "agg":
        print("No interactive display backend is available here.\n"
              "Run this on a machine with a screen (pip install matplotlib; "
              "TkAgg / QtAgg / MacOSX backend), or use:  python main.py demo")
        return
    import visualize as V
    app = V.WarehouseApp(args.items, args.seed)
    app.show()


def main():
    p = argparse.ArgumentParser(description="Smart Warehouse Delivery Robot (AI project)")
    sub = p.add_subparsers(dest="cmd")
    for name in ("gui", "demo", "benchmark", "path", "tour"):
        sp = sub.add_parser(name)
        sp.add_argument("--items", type=int, default=8)
        sp.add_argument("--seed", type=int, default=1)
        if name == "path":
            sp.add_argument("--algo", default="all",
                            choices=["all", "BFS", "DFS", "UCS", "Greedy", "A*"])
            sp.add_argument("--start")
            sp.add_argument("--goal")
    args = p.parse_args()
    cmd = args.cmd or "gui"
    if args.cmd is None:
        args.items, args.seed = 8, 1
    {"gui": cmd_gui, "demo": cmd_demo, "benchmark": cmd_benchmark,
     "path": cmd_path, "tour": cmd_tour}[cmd](args)


if __name__ == "__main__":
    main()
