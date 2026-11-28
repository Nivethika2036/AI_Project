from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import matplotlib  # pyright: ignore[reportMissingModuleSource]
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from optimizers import (CostMatrix, build_cost_matrix, build_route, held_karp,
                        hill_climbing, nearest_neighbour, simulated_annealing)
from search_algos import ALGORITHMS, SearchResult
from warehouse import (FREE, SLOW, WALL, Cell, Warehouse, build_warehouse,
                       reachable_from)

# ---------------------------------------------------------------------------
#  Palette (categorical slots 1-8, in fixed order) and chrome colours
# ---------------------------------------------------------------------------
S1, S2, S3, S4, S5, S6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

SEARCH_COL = {"BFS": S1, "DFS": S2, "UCS": S3, "Greedy": S4, "A*": S5}
TOUR_COL = {"Nearest-Neighbour": S1, "Hill Climbing": S2, "Hill Climbing x10": S3,
            "Simulated Annealing": S4, "Simulated Annealing (30k)": S5,
            "Optimal (Held-Karp)": INK}

# map colours
FREE_COL, WALL_COL, SLOW_COL = "#f4f4f2", "#3b3f46", "#fbd9a8"
PATH_COL = "#f47230"
DOCK_COL = "#008a17"
BASE_CMAP = ListedColormap([FREE_COL, WALL_COL, SLOW_COL])
EXPL_CMAP = LinearSegmentedColormap.from_list(
    "expl", ["#cce3fd", "#519ced", "#0e3d7e"]).with_extremes(bad=(0, 0, 0, 0))

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": "#c2c2c2", "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False,
})


def _interactive_backend() -> bool:
    return matplotlib.get_backend().lower() not in (
        "agg", "pdf", "svg", "ps", "cairo", "template", "module://matplotlib_inline.backend_inline")


# ---------------------------------------------------------------------------
#  Low-level drawing helpers
# ---------------------------------------------------------------------------
def draw_base(ax, wh: Warehouse) -> None:
    ax.imshow(np.array(wh.grid), cmap=BASE_CMAP, vmin=0, vmax=2,
              interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, wh.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, wh.height, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.35)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)


def explored_array(wh: Warehouse, order: Sequence[Cell]) -> np.ndarray:
    """Normalised expansion rank per cell (nan = never expanded)."""
    data = np.full((wh.height, wh.width), np.nan)
    n = max(len(order) - 1, 1)
    for i, (x, y) in enumerate(order):
        data[y, x] = i / n
    return data


def draw_explored(ax, wh: Warehouse, order: Sequence[Cell], upto: Optional[int] = None):
    data = explored_array(wh, order)
    if upto is not None:
        for i, (x, y) in enumerate(order):
            if i >= upto:
                data[y, x] = np.nan
    return ax.imshow(np.ma.masked_invalid(data), cmap=EXPL_CMAP, vmin=0, vmax=1,
                     alpha=0.92, interpolation="nearest")


def draw_path(ax, path: Sequence[Cell], lw: float = 2.6):
    if not path:
        return None
    xs, ys = zip(*path)
    return ax.plot(xs, ys, color=PATH_COL, lw=lw, zorder=4, solid_capstyle="round",
                   solid_joinstyle="round")[0]


def mark_start_goal(ax, start: Cell, goal: Cell) -> None:
    ax.scatter([start[0]], [start[1]], s=85, color=DOCK_COL, edgecolor="white",
               linewidth=1.2, zorder=6)
    ax.scatter([goal[0]], [goal[1]], s=200, marker="*", color=INK, edgecolor="white",
               linewidth=0.8, zorder=6)


def draw_items(ax, wh: Warehouse, labels: Optional[Dict[int, str]] = None) -> None:
    """Shelf pick-up points (numbered) and the dock."""
    ax.scatter([wh.dock[0]], [wh.dock[1]], s=150, marker="s", color=DOCK_COL,
               edgecolor="white", linewidth=1.2, zorder=6)
    ax.text(wh.dock[0], wh.dock[1], "D", color="white", fontsize=7, fontweight="bold",
            ha="center", va="center", zorder=7)
    for i, (x, y) in enumerate(wh.items):
        ax.scatter([x], [y], s=150, color="white", edgecolor=INK, linewidth=1.3, zorder=6)
        txt = labels[i] if labels and i in labels else str(i + 1)
        ax.text(x, y, txt, fontsize=7, fontweight="bold", ha="center", va="center",
                color=INK, zorder=7)


def map_legend(fig, y: float = 0.01, with_tour: bool = False) -> None:
    handles = [Patch(fc=FREE_COL, ec="#bbbbbb", label="aisle (cost 1)"),
               Patch(fc=WALL_COL, label="shelf (blocked)"),
               Patch(fc=SLOW_COL, label="slow zone (cost 4)"),
               Line2D([], [], color=PATH_COL, lw=2.6, label="route / path")]
    if not with_tour:
        handles.insert(3, Patch(fc="#519ced", label="explored (light = early, dark = late)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9,
               bbox_to_anchor=(0.5, y))


# ---------------------------------------------------------------------------
#  Search comparison
# ---------------------------------------------------------------------------
def run_all_searches(wh: Warehouse, start: Cell, goal: Cell) -> Dict[str, SearchResult]:
    return {name: fn(wh, start, goal) for name, fn in ALGORITHMS.items()}


def showcase_query(wh: Warehouse):
    """Pick a start/goal pair where the algorithms visibly disagree."""
    nodes = [wh.dock] + list(wh.items)
    best, best_score = None, -1.0
    for a in nodes:
        for b in nodes:
            if a == b:
                continue
            res = run_all_searches(wh, a, b)
            opt = res["UCS"].cost
            score = ((res["BFS"].cost - opt) + (res["Greedy"].cost - opt)
                     + 0.1 * (res["UCS"].expanded - res["A*"].expanded))
            if score > best_score:
                best, best_score = (a, b), score
    return best


def plot_search_comparison(wh: Warehouse, start: Cell, goal: Cell,
                           results: Dict[str, SearchResult], outfile: Optional[str] = None):
    names = list(results)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    axes = axes.ravel()
    for ax, name in zip(axes, names):
        r = results[name]
        draw_base(ax, wh)
        draw_explored(ax, wh, r.expanded_order)
        draw_path(ax, r.path)
        mark_start_goal(ax, start, goal)
        ax.set_title(name, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"cost {r.cost:.0f}  ·  steps {r.steps}  ·  expanded {r.expanded}",
                      fontsize=9.5, color=INK2)
    ax = axes[len(names)]
    ax.axis("off")
    rows = [[n, f"{r.cost:.0f}", r.steps, r.expanded, r.generated, f"{r.time_ms:.2f}"]
            for n, r in results.items()]
    tb = ax.table(cellText=rows, colLabels=["Algorithm", "Cost", "Steps", "Expanded",
                                            "Generated", "ms"],
                  loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.9)
    for (r_, c_), cell in tb.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r_ == 0:
            cell.set_facecolor("#f0f0f0")
            cell.set_text_props(fontweight="bold")
    ax.set_title("Same query, same warehouse", loc="left", fontsize=12, fontweight="bold")
    fig.suptitle(f"Path planning from {start} (●) to {goal} (★)", fontsize=14,
                 fontweight="bold", x=0.01, ha="left")
    map_legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96), h_pad=3.0)
    if outfile:
        fig.savefig(outfile, dpi=130)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
#  Tours
# ---------------------------------------------------------------------------
def draw_tour(ax, wh: Warehouse, cm: CostMatrix, order: Sequence[int]) -> None:
    draw_base(ax, wh)
    for leg in build_route(cm, order):
        xs, ys = zip(*leg)
        ax.plot(xs, ys, color=PATH_COL, lw=2.0, alpha=0.85, zorder=4,
                solid_capstyle="round")
    draw_items(ax, wh, {item: str(pos) for pos, item in enumerate(order, 1)})


def plot_tour_comparison(wh: Warehouse, cm: CostMatrix, results: Sequence, outfile=None):
    n = len(results)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.7 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, results):
        draw_tour(ax, wh, cm, r.order)
        ax.set_title(r.algorithm, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"tour cost {r.cost:.0f}  ·  evaluations {r.evaluations}  ·  "
                      f"{r.time_ms:.1f} ms", fontsize=9.5, color=INK2)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"Delivery order for {len(wh.items)} items "
                 "(numbers = visiting order, D = dock)", fontsize=14,
                 fontweight="bold", x=0.01, ha="left")
    map_legend(fig, with_tour=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    if outfile:
        fig.savefig(outfile, dpi=130)
        plt.close(fig)
    return fig


def plot_convergence(sa, hc, optimum: float, iterations: int, outfile=None):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    xs = np.linspace(0, iterations, len(sa.history))
    xt = np.linspace(0, iterations, len(sa.trace))
    a1.plot(xt, sa.trace, color=S4, lw=1.0, alpha=0.55, label="current tour")
    a1.plot(xs, sa.history, color=S4, lw=2.4, label="best so far")
    a1.axhline(optimum, color=INK, lw=1.2, ls="--", label=f"optimum ({optimum:.0f})")
    a1.set_title("Simulated annealing: explores early, settles late", loc="left",
                 fontsize=12, fontweight="bold")
    a1.set_xlabel("iteration")
    a1.set_ylabel("tour cost")
    a1.legend(fontsize=9)
    a1.grid(axis="y", color=GRID)

    a2.step(range(len(hc.history)), hc.history, where="post", color=S3, lw=2.4,
            label="best so far")
    a2.axhline(optimum, color=INK, lw=1.2, ls="--", label=f"optimum ({optimum:.0f})")
    a2.set_title(f"{hc.algorithm}: climbs, then restarts", loc="left", fontsize=12,
                 fontweight="bold")
    a2.set_xlabel("improvement step (all restarts)")
    a2.set_ylabel("tour cost")
    a2.legend(fontsize=9)
    a2.grid(axis="y", color=GRID)
    fig.tight_layout()
    if outfile:
        fig.savefig(outfile, dpi=130)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
#  Benchmark charts
# ---------------------------------------------------------------------------
def _bar_panel(ax, names, vals, colors, title, fmt="{:.1f}"):
    bars = ax.bar(names, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.margins(y=0.15)


def plot_exp_A(rows, outfile=None):
    names = [r["algorithm"] for r in rows]
    cols = [SEARCH_COL[n] for n in names]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    _bar_panel(axes[0], names, [r["avg_expanded"] for r in rows], cols,
               "States expanded (avg)", "{:.0f}")
    _bar_panel(axes[1], names, [r["avg_time_ms"] for r in rows], cols,
               "Run time, ms (avg)", "{:.2f}")
    _bar_panel(axes[2], names, [r["avg_cost"] for r in rows], cols,
               "Path cost (avg)", "{:.1f}")
    _bar_panel(axes[3], names, [r["optimal_%"] for r in rows], cols,
               "Queries solved optimally, %", "{:.0f}%")
    fig.suptitle(f"Experiment A - path planning, {rows[0]['queries']} random queries "
                 "in the default warehouse", fontsize=13, fontweight="bold",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if outfile:
        fig.savefig(outfile, dpi=130)
        plt.close(fig)
    return fig


def plot_exp_B(rows, outfile=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key, ttl in ((axes[0], "avg_expanded", "States expanded (avg)"),
                         (axes[1], "avg_time_ms", "Run time, ms (avg)")):
        for name in ["BFS", "DFS", "UCS", "Greedy", "A*"]:
            pts = [(r["cells"], r[key]) for r in rows if r["algorithm"] == name]
            xs, ys = zip(*pts)
            thick = name in ("BFS", "DFS")             # drawn underneath so overlaps stay visible
            ax.plot(xs, ys, marker="o", ms=7 if thick else 4.5, lw=4.5 if thick else 1.8,
                    color=SEARCH_COL[name], label=name, zorder=2 if thick else 3)
        ax.set_title(ttl, loc="left", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("grid cells (25% obstacles)")
        ax.grid(axis="y", color=GRID)
        ax.margins(x=0.12)
    axes[0].legend(fontsize=9, loc="upper left")
    axes[1].legend(fontsize=9, loc="upper left")
    axes[0].text(0.02, 0.5, "BFS and UCS expand (almost) the same\nstates here, as do DFS and Greedy,\nso those lines overlap.",
                 transform=axes[0].transAxes, fontsize=8.5, color=INK2, va="top")
    fig.suptitle("Experiment B - scalability on random grids", fontsize=13,
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if outfile:
        fig.savefig(outfile, dpi=130)
        plt.close(fig)
    return fig


def plot_exp_C(rows, outfile=None):
    algs = [a for a in TOUR_COL if a != "Optimal (Held-Karp)"
            and any(r["algorithm"] == a for r in rows)]
    ks = sorted({r["items"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    w = 0.8 / len(algs)
    for i, a in enumerate(algs):
        vals = [next(r["avg_gap_%"] for r in rows if r["items"] == k and r["algorithm"] == a)
                for k in ks]
        xs = np.arange(len(ks)) + (i - (len(algs) - 1) / 2) * w
        bars = ax.bar(xs, vals, width=w * 0.92, color=TOUR_COL[a], label=a)
        b, v = bars[-1], vals[-1]                       # label only the hardest case
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"{k} items" for k in ks])
    ax.set_ylabel("average gap to reference, %")
    ax.set_title("Solution quality (lower is better)", loc="left", fontsize=11.5,
                 fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_xlabel("reference = proven optimum up to 12 items, best tour found by any method for 20 items",
                  fontsize=8.5)
    ax.margins(y=0.12)

    ax = axes[1]
    for a in list(TOUR_COL):
        pts = [(r["items"], r["avg_time_ms"]) for r in rows if r["algorithm"] == a]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", ms=5, lw=2.2, color=TOUR_COL[a],
                ls="--" if a.startswith("Optimal") else "-", label=a)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel("number of items to deliver")
    ax.set_ylabel("run time, ms (log scale)")
    ax.set_title("Cost of computing the plan", loc="left", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.suptitle("Experiment C - delivery-order optimisation (10 random instances per size)",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if outfile:
        fig.savefig(outfile, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
#  Animation: every search algorithm on the same clock
# ---------------------------------------------------------------------------
def animate_search(wh: Warehouse, start: Cell, goal: Cell, results: Dict[str, SearchResult],
                   outfile: str, frames: int = 45, fps: int = 8) -> str:
    from matplotlib.animation import FuncAnimation, PillowWriter

    names = list(results)
    longest = max(len(r.expanded_order) for r in results.values())
    step = max(1, math.ceil(longest / frames))
    n_frames = math.ceil(longest / step) + 8                # hold the last frame

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4))
    axes = axes.ravel()
    ranks, images, lines, notes = {}, {}, {}, {}
    for ax, name in zip(axes, names):
        r = results[name]
        draw_base(ax, wh)
        ranks[name] = explored_array(wh, r.expanded_order)
        order_idx = {c: i for i, c in enumerate(r.expanded_order)}
        ranks[name] = (ranks[name], order_idx)
        images[name] = ax.imshow(np.ma.masked_all((wh.height, wh.width)), cmap=EXPL_CMAP,
                                 vmin=0, vmax=1, alpha=0.92, interpolation="nearest")
        ln = draw_path(ax, r.path)
        ln.set_visible(False)
        lines[name] = ln
        mark_start_goal(ax, start, goal)
        ax.set_title(name, loc="left", fontsize=12, fontweight="bold")
        notes[name] = ax.set_xlabel("", fontsize=9.5, color=INK2)
    axes[len(names)].axis("off")
    axes[len(names)].text(0.0, 0.9, "All algorithms share one clock:\n"
                          "each frame = the same number of\nexpansions for everyone.\n\n"
                          "Faster finish = fewer states explored.\n\n"
                          "● start     ★ goal\norange line = path found", va="top",
                          fontsize=11, color=INK)
    fig.suptitle(f"Search in action: {start} → {goal}", fontsize=14, fontweight="bold",
                 x=0.01, ha="left")
    map_legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    def update(f):
        lim = f * step
        for name in names:
            data, order_idx = ranks[name]
            r = results[name]
            shown = np.where(np.isfinite(data), data, np.nan)
            mask = np.ones_like(shown, dtype=bool)
            for c, i in order_idx.items():
                if i < lim:
                    mask[c[1], c[0]] = False
            images[name].set_data(np.ma.masked_where(mask | ~np.isfinite(shown), shown))
            done = lim >= len(r.expanded_order)
            lines[name].set_visible(done)
            n_exp = min(lim, len(r.expanded_order))
            notes[name].set_text(f"expanded {n_exp}" + (f"  ·  DONE, cost {r.cost:.0f}"
                                                         if done else ""))
        return []

    ani = FuncAnimation(fig, update, frames=n_frames, interval=1000 // fps, blit=False)
    ani.save(outfile, writer=PillowWriter(fps=fps), dpi=60)
    plt.close(fig)
    return outfile


# ---------------------------------------------------------------------------
#  Interactive GUI
# ---------------------------------------------------------------------------
class WarehouseApp:
    """
    Interactive demonstrator.

      * left-click on the map  -> set the GOAL cell
      * right-click on the map -> set the START cell
      * radio buttons          -> choose the search algorithm / the tour optimiser
      * buttons                -> run, animate, compare, plan deliveries, new items
    """

    SEARCHES = list(ALGORITHMS)
    TOURS = ["Nearest-Neighbour", "Hill Climbing", "Hill Climbing x10",
             "Simulated Annealing", "Optimal (Held-Karp)"]

    def __init__(self, n_items: int = 8, seed: int = 1):
        from matplotlib.widgets import Button, RadioButtons

        self.n_items, self.seed = n_items, seed
        self.wh = build_warehouse(n_items, seed)
        self.start: Cell = self.wh.dock
        self.goal: Cell = self.wh.items[0]
        self.algo, self.tour_algo = "A*", "Simulated Annealing"
        self.result: Optional[SearchResult] = None
        self.tour = None
        self.cm: Optional[CostMatrix] = None
        self.shown: Optional[int] = None
        self.rng = random.Random(seed)

        self.fig = plt.figure(figsize=(14, 7.8))
        self.fig.canvas.manager.set_window_title("Smart Warehouse Robot - AI demo") \
            if getattr(self.fig.canvas, "manager", None) else None
        self.ax = self.fig.add_axes([0.02, 0.08, 0.62, 0.84])
        self.fig.text(0.02, 0.95, "Smart Warehouse Delivery Robot", fontsize=16,
                      fontweight="bold")
        self.fig.text(0.02, 0.92, "left-click: set goal   ·   right-click: set start",
                      fontsize=10, color=INK2)

        self.fig.text(0.67, 0.935, "Search algorithm", fontsize=11, fontweight="bold")
        rax = self.fig.add_axes([0.665, 0.755, 0.30, 0.17], facecolor="#f7f7f7")
        self.radio = RadioButtons(rax, self.SEARCHES, active=self.SEARCHES.index(self.algo),
                                  radio_props={"color": INK, "s": 40})
        self.radio.on_clicked(self._on_algo)

        self._btn = {}
        for label, rect, cb in (
                ("Find path", [0.665, 0.685, 0.145, 0.048], self.run_search),
                ("Animate", [0.82, 0.685, 0.145, 0.048], self.animate),
                ("Random query", [0.665, 0.628, 0.145, 0.048], self.random_query),
                ("Compare all", [0.82, 0.628, 0.145, 0.048], self.compare_all)):
            b = Button(self.fig.add_axes(rect), label, color="#ececec", hovercolor="#dcdcdc")
            b.on_clicked(lambda _e, f=cb: f())
            self._btn[label] = b

        self.fig.text(0.67, 0.585, "Delivery-order optimiser", fontsize=11, fontweight="bold")
        tax = self.fig.add_axes([0.665, 0.41, 0.30, 0.165], facecolor="#f7f7f7")
        self.tradio = RadioButtons(tax, self.TOURS, active=self.TOURS.index(self.tour_algo),
                                   radio_props={"color": INK, "s": 40})
        self.tradio.on_clicked(self._on_tour_algo)
        for label, rect, cb in (
                ("Plan deliveries", [0.665, 0.345, 0.145, 0.048], self.plan_tour),
                ("New items", [0.82, 0.345, 0.145, 0.048], self.new_items)):
            b = Button(self.fig.add_axes(rect), label, color="#ececec", hovercolor="#dcdcdc")
            b.on_clicked(lambda _e, f=cb: f())
            self._btn[label] = b

        self.info = self.fig.text(0.667, 0.315, "", fontsize=9.5, family="monospace",
                                  va="top", color=INK)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.run_search()

    # ------------------------------------------------------------------ events
    def _on_algo(self, label):
        self.algo = label
        self.run_search()

    def _on_tour_algo(self, label):
        self.tour_algo = label
        self.plan_tour()

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        c = (int(round(event.xdata)), int(round(event.ydata)))
        if not self.wh.is_free(c):
            self._say("That cell is a shelf - choose an aisle cell.")
            return
        if event.button == 1:
            self.goal = c
        elif event.button == 3:
            self.start = c
        else:
            return
        self.run_search()

    # ----------------------------------------------------------------- actions
    def run_search(self, redraw: bool = True) -> SearchResult:
        self.tour = None
        self.result = ALGORITHMS[self.algo](self.wh, self.start, self.goal)
        self.shown = None
        if redraw:
            self._redraw()
        return self.result

    def animate(self, frames: int = 50):
        self.run_search(redraw=False)
        n = len(self.result.expanded_order)
        step = max(1, n // frames)
        for k in range(0, n + step, step):
            self.shown = min(k, n)
            self._redraw(show_path=False)
            if _interactive_backend():
                self.fig.canvas.flush_events()
                plt.pause(0.03)
        self.shown = None
        self._redraw()

    def random_query(self):
        cells = sorted(reachable_from(self.wh, self.wh.dock))
        self.start, self.goal = self.rng.sample(cells, 2)
        self.run_search()

    def compare_all(self):
        res = run_all_searches(self.wh, self.start, self.goal)
        fig = plot_search_comparison(self.wh, self.start, self.goal, res)
        if _interactive_backend():
            plt.show(block=False)
        return fig

    def new_items(self):
        self.seed += 1
        self.wh.place_random_items(self.n_items, self.seed)
        self.cm = None
        self.goal = self.wh.items[0]
        self.start = self.wh.dock
        self.run_search()

    def plan_tour(self):
        if self.cm is None:
            self.cm = build_cost_matrix(self.wh)
        D, k = self.cm.D, len(self.wh.items)
        a = self.tour_algo
        if a == "Nearest-Neighbour":
            r = nearest_neighbour(D, k)
        elif a == "Hill Climbing":
            r = hill_climbing(D, k, 1, seed=self.rng.randint(0, 10**6))
        elif a == "Hill Climbing x10":
            r = hill_climbing(D, k, 10, seed=self.rng.randint(0, 10**6))
        elif a == "Simulated Annealing":
            r = simulated_annealing(D, k, 6000, seed=self.rng.randint(0, 10**6))
        else:
            if k > 12:
                self._say("Exact solver is limited to 12 items.")
                return None
            r = held_karp(D, k)
        self.result, self.tour = None, r
        self._redraw()
        return r

    # ---------------------------------------------------------------- drawing
    def _say(self, text: str):
        self.info.set_text(text)
        self.fig.canvas.draw_idle()

    def _redraw(self, show_path: bool = True):
        ax = self.ax
        ax.clear()
        draw_base(ax, self.wh)
        if self.tour is not None:
            draw_tour(ax, self.wh, self.cm, self.tour.order)
            ax.set_title(f"{self.tour.algorithm}: tour cost {self.tour.cost:.0f}",
                         loc="left", fontsize=12, fontweight="bold")
            self._tour_info()
        else:
            r = self.result
            draw_explored(ax, self.wh, r.expanded_order, upto=self.shown)
            if show_path and r.found:
                draw_path(ax, r.path)
            draw_items(ax, self.wh)
            mark_start_goal(ax, self.start, self.goal)
            ax.set_title(f"{self.algo}: {self.start} → {self.goal}", loc="left",
                         fontsize=12, fontweight="bold")
            self._search_info()
        self.fig.canvas.draw_idle()

    def _search_info(self):
        r = self.result
        self.info.set_text(
            f"Algorithm    : {self.algo}\n"
            f"Start / Goal : {self.start} / {self.goal}\n"
            f"Path found   : {'yes' if r.found else 'NO'}\n"
            f"Path cost    : {r.cost:.0f}   (steps {r.steps})\n"
            f"Expanded     : {r.expanded}\n"
            f"Generated    : {r.generated}\n"
            f"Max frontier : {r.max_frontier}\n"
            f"Time         : {r.time_ms:.2f} ms")

    def _tour_info(self):
        t = self.tour
        k = len(self.wh.items)
        gap = ""
        if k <= 12:
            opt = held_karp(self.cm.D, k).cost
            gap = f"   (optimum {opt:.0f}, gap {100 * (t.cost - opt) / opt:.1f}%)"
        order = " > ".join(str(i + 1) for i in t.order)
        self.info.set_text(
            f"Optimiser    : {t.algorithm}\n"
            f"Tour cost    : {t.cost:.0f}{gap}\n"
            f"Evaluations  : {t.evaluations}\n"
            f"Time         : {t.time_ms:.1f} ms\n"
            f"Order        : D > {order} > D")

    def save(self, path: str):
        self.fig.savefig(path, dpi=120)

    def show(self):
        plt.show()
