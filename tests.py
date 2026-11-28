import itertools
import random
import unittest

from optimizers import (build_cost_matrix, held_karp, hill_climbing,
                        nearest_neighbour, simulated_annealing, tour_cost)
from search_algos import ALGORITHMS, astar, bfs, dfs, greedy, manhattan, ucs
from warehouse import (WALL, build_random_grid, build_warehouse, path_cost,
                       reachable_from)


def valid_path(wh, path, start, goal):
    assert path[0] == start and path[-1] == goal
    for a, b in zip(path, path[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1, "non-adjacent move"
        assert wh.is_free(b), "path crosses a shelf"
    return True


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.wh = build_warehouse(8, 1)
        rng = random.Random(3)
        cells = self.wh.free_cells()
        self.queries = [tuple(rng.sample(cells, 2)) for _ in range(60)]

    def test_all_paths_are_valid(self):
        for a, b in self.queries:
            for name, fn in ALGORITHMS.items():
                r = fn(self.wh, a, b)
                self.assertTrue(r.found, name)
                self.assertTrue(valid_path(self.wh, r.path, a, b), name)
                self.assertEqual(r.cost, path_cost(self.wh, r.path))

    def test_ucs_and_astar_are_optimal_and_agree(self):
        for a, b in self.queries:
            self.assertEqual(ucs(self.wh, a, b).cost, astar(self.wh, a, b).cost)

    def test_astar_never_expands_more_than_ucs(self):
        for a, b in self.queries:
            self.assertLessEqual(astar(self.wh, a, b).expanded,
                                 ucs(self.wh, a, b).expanded + 1)

    def test_bfs_minimises_steps(self):
        for a, b in self.queries:
            self.assertLessEqual(bfs(self.wh, a, b).steps, ucs(self.wh, a, b).steps)

    def test_nobody_beats_optimal(self):
        for a, b in self.queries:
            opt = ucs(self.wh, a, b).cost
            for fn in (bfs, dfs, greedy):
                self.assertGreaterEqual(fn(self.wh, a, b).cost, opt)

    def test_heuristic_is_admissible(self):
        for a, b in self.queries:
            self.assertLessEqual(manhattan(a, b), ucs(self.wh, a, b).cost)

    def test_unreachable_goal(self):
        wh = build_random_grid(10, 10, 0.0, seed=0)
        for x in range(10):                       # wall off the right half
            wh.grid[x][5] = WALL
        for name, fn in ALGORITHMS.items():
            self.assertFalse(fn(wh, (0, 9), (9, 0)).found, name)

    def test_start_equals_goal(self):
        for name, fn in ALGORITHMS.items():
            r = fn(self.wh, self.wh.dock, self.wh.dock)
            self.assertTrue(r.found)
            self.assertEqual(r.cost, 0)


class TestOptimisers(unittest.TestCase):
    def setUp(self):
        self.wh = build_warehouse(8, 11)
        self.cm = build_cost_matrix(self.wh)
        self.k = 8

    def test_held_karp_matches_brute_force(self):
        wh = build_warehouse(6, 2)
        cm = build_cost_matrix(wh)
        brute = min(tour_cost(cm.D, p) for p in itertools.permutations(range(6)))
        self.assertAlmostEqual(held_karp(cm.D, 6).cost, brute)

    def test_tours_are_valid_permutations(self):
        D, k = self.cm.D, self.k
        for r in (nearest_neighbour(D, k), hill_climbing(D, k, 3, 0),
                  simulated_annealing(D, k, 3000, 0), held_karp(D, k)):
            self.assertEqual(sorted(r.order), list(range(k)), r.algorithm)
            self.assertAlmostEqual(r.cost, tour_cost(D, r.order))

    def test_nothing_beats_the_optimum(self):
        D, k = self.cm.D, self.k
        opt = held_karp(D, k).cost
        for r in (nearest_neighbour(D, k), hill_climbing(D, k, 1, 0),
                  simulated_annealing(D, k, 3000, 0)):
            self.assertGreaterEqual(r.cost, opt - 1e-9, r.algorithm)

    def test_local_search_improves_on_its_start(self):
        D, k = self.cm.D, self.k
        start = tuple(range(k))
        c0 = tour_cost(D, start)
        self.assertLessEqual(hill_climbing(D, k, 1, 0, start=start).cost, c0)
        self.assertLessEqual(simulated_annealing(D, k, 2000, 0, start=start).cost, c0)

    def test_reproducible_with_seed(self):
        D, k = self.cm.D, self.k
        a = simulated_annealing(D, k, 2000, seed=5)
        b = simulated_annealing(D, k, 2000, seed=5)
        self.assertEqual((a.order, a.cost), (b.order, b.cost))


class TestGUI(unittest.TestCase):
    def test_gui_headless(self):
        import matplotlib
        matplotlib.use("Agg")
        from types import SimpleNamespace
        import visualize as V
        app = V.WarehouseApp(8, 1)
        app.fig.canvas.draw()
        self.assertTrue(app.result.found)
        # click on a free cell = new goal, right click = new start
        app._on_click(SimpleNamespace(inaxes=app.ax, xdata=27.2, ydata=7.1, button=1))
        self.assertEqual(app.goal, (27, 7))
        app._on_click(SimpleNamespace(inaxes=app.ax, xdata=10.0, ydata=17.0, button=3))
        self.assertEqual(app.start, (10, 17))
        # click on a shelf is rejected
        app._on_click(SimpleNamespace(inaxes=app.ax, xdata=3.0, ydata=3.0, button=1))
        self.assertEqual(app.goal, (27, 7))
        for algo in app.SEARCHES:
            app._on_algo(algo)
            self.assertTrue(app.result.found, algo)
        app.animate(frames=5)
        app.random_query()
        for t in app.TOURS:
            app._on_tour_algo(t)
            self.assertIsNotNone(app.tour, t)
        app.new_items()
        self.assertIsNotNone(app.compare_all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
