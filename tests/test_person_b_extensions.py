"""Tests for the handout requirements added to Partner B's side."""
import json
import os
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")

from person_b.algorithms import (build_dispatch_network, policy_iteration, train_q_learning,
                                 value_iteration)
from person_b.extensions import (DemandStagingMDP, export_mdp_json, q_vs_offline, sensitivity,
                                 vpi_cost_sweep)


class TestDemandMDP(unittest.TestCase):
    def test_state_space_matches_handout(self):
        m = DemandStagingMDP(fleet=5)
        self.assertEqual(len(m.states), 42)          # 21 placements x 2 demand levels, <= 150
        self.assertTrue(all(s[-1] in ("low", "high") for s in m.states))

    def test_transitions_are_distributions(self):
        m = DemandStagingMDP(fleet=4)
        for s in m.states:
            for a in m.actions(s):
                ps = m.transitions(s, a)
                self.assertAlmostEqual(sum(p for _, p in ps), 1.0)
                self.assertTrue(all(n in m.valid for n, _ in ps))
                self.assertTrue(all(sum(n[:-1]) == 4 for n, _ in ps))

    def test_vi_equals_pi(self):
        m = DemandStagingMDP(fleet=5)
        self.assertEqual(value_iteration(m)[1], policy_iteration(m)[1])

    def test_q_learning_runs_on_it(self):
        _, pi, curve = train_q_learning(DemandStagingMDP(fleet=3), episodes=50)
        self.assertEqual(len(curve), 50)


class TestExtras(unittest.TestCase):
    def test_export_is_complete_json(self):
        m = DemandStagingMDP(fleet=3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mdp.json")
            export_mdp_json(m, path)
            with open(path) as f:
                data = json.load(f)
        self.assertEqual(len(data["states"]), len(m.states))
        self.assertTrue(data["solution"]["policies_agree"])
        for s, acts in data["transitions"].items():
            for a, outs in acts.items():
                self.assertAlmostEqual(sum(o["prob"] for o in outs), 1.0, places=6)
                self.assertIn(a, data["rewards"][s])

    def test_q_vs_offline_reports_required_numbers(self):
        r = q_vs_offline(DemandStagingMDP(fleet=3), seeds=(1, 2), episodes=60)
        for strat in ("epsilon_greedy", "optimistic"):
            for run in r[strat]:
                self.assertTrue(0 <= run["agreement"] <= 1)
                self.assertIn("value_gap", run)
                self.assertEqual(len(run["curve"]), 60)

    def test_sensitivity_flips_with_gamma(self):
        rows = sensitivity(dict(move_cost=10.0), gammas=(0.3, 0.95), move_costs=(), high_probs=())
        self.assertLess(rows[0]["share_moving"], rows[1]["share_moving"])

    def test_vpi_sweep(self):
        cases, curve = vpi_cost_sweep(build_dispatch_network(), [0.0, 0.25, 1.0, 2.0])
        self.assertAlmostEqual(sum(c["probability"] for c in cases), 1.0)
        shares = [c["p_observe_first"] for c in curve]
        self.assertEqual(shares, sorted(shares, reverse=True))   # never rises with cost
        self.assertEqual(shares[-1], 0.0)                        # default cost 2.0: never observe


class TestPartnerBViews(unittest.TestCase):
    def test_views_run_and_match_solvers(self):
        from viz.views_b import BNView, MDPView, RLView
        m = MDPView(); m.reset()
        while m.step():
            pass
        self.assertEqual(m._greedy(m.snaps[-1]), m.pi_final)
        r = RLView(); r.reset(strategy="optimistic", seed=2)
        while r.step():
            pass
        self.assertEqual(r.k, r.EPISODES)
        _, _, curve = train_q_learning(r.mdp, episodes=r.EPISODES, seed=2, strategy="optimistic")
        self.assertEqual(curve, r.curve)
        b = BNView(); b.reset(seed=3, drone_cost=0.0)
        while b.step():
            pass
        self.assertGreaterEqual(len(b.stages), 4)


if __name__ == "__main__":
    unittest.main()
