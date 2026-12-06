"""Tests that the visualization is driven by the real algorithm output."""
import matplotlib
matplotlib.use("Agg")
import unittest

from dispatch.city import generate_city
from dispatch.csp import solve
from dispatch.dispatch_csp import build_csp, make_problem
from dispatch.games import minimax
from viz.app import App
from viz.views import SOLVERS, CSPView, EpisodeView, GameView, SearchView


def run_out(view, limit=10_000):
    n = 0
    while view.step() and n < limit:
        n += 1
    return n


class TestViews(unittest.TestCase):
    def test_search_view_matches_search(self):
        v = SearchView()
        v.reset(difficulty="hard", seed=1, heuristic="Landmark", weight=1.0)
        run_out(v)
        for i, (_, r) in enumerate(v.runs):
            exp, _, _, _, _, done = v._state(i)
            self.assertTrue(done)
            self.assertEqual(len(exp), r.expanded)
        self.assertAlmostEqual(v.runs[0][1].cost, v.runs[1][1].cost)

    def test_inflated_heuristic_shown_honestly(self):
        """Challenge-round setting: weight 2.0 may make A* suboptimal; the
        view must report A*'s real cost, never UCS's."""
        v = SearchView()
        for seed in range(6):
            v.reset(difficulty="hard", seed=seed, heuristic="Landmark", weight=2.0)
            self.assertGreaterEqual(v.runs[1][1].cost, v.runs[0][1].cost - 1e-9)

    def test_csp_view_replays_solver(self):
        for name in SOLVERS:
            v = CSPView()
            v.reset(seed=0, solver=name, incidents=6)
            run_out(v)
            self.assertEqual(v.counts["assign"], v.result.assignments)
            self.assertEqual(v.counts["backtrack"], v.result.backtracks)
            if v.result.solution:
                self.assertEqual(v.assignment, v.result.solution)
                ref = solve(build_csp(make_problem(generate_city("medium"), 6, 6000)), SOLVERS[name])
                self.assertEqual(ref.assignments, v.result.assignments)

    def test_game_view_value_equals_minimax(self):
        for ordered in ("on", "off"):
            v = GameView()
            v.reset(seed=3, ordered=ordered, ambulances=3)
            run_out(v)
            self.assertAlmostEqual(v.tree["value"], v.minimax_value)
            self.assertEqual(v.t, v.last_t)

    def test_episode_view_matches_episode(self):
        from dispatch.partner_b_adapter import make_agent
        from dispatch.sim import run_episode
        for label, kind, staging in (("Full agent", "full", "vi"), ("Baseline", "baseline", "base")):
            v = EpisodeView()
            v.reset(difficulty="medium", seed=202, agent=label)
            self.assertEqual(run_out(v), 60)
            self.assertEqual(v.ep.summary(), run_episode("medium", 202, **make_agent(kind, staging)))


class TestApp(unittest.TestCase):
    def test_every_view_draws_and_controls_work(self):
        app = App("Search")
        self.assertEqual(len(app.views), 7)
        for k, name in enumerate(app.views):
            app.radio_view.set_active(k)
            self.assertEqual(app.view_name, name)
            for _ in range(3):
                app.step()
            app.reset()
            app.fig.canvas.draw()
        app.t_seed.set_val("5")
        self.assertEqual(app.params["seed"], "5")
        app.toggle_play()
        self.assertTrue(app.playing)
        app.toggle_play()
        self.assertFalse(app.playing)


if __name__ == "__main__":
    unittest.main()
