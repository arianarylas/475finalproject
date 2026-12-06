"""Tests for the adapter that plugs Partner B's modules into the main loop."""
import unittest

from dispatch.partner_b_adapter import (
    BayesNetBeliefs, MDPStaging, VPIGate, make_agent, to_bn_evidence,
)
from dispatch.schemas import SEEDS, ZONES
from dispatch.sim import Episode, run_episode
from person_b.algorithms import build_dispatch_network, variable_elimination


class TestAdapter(unittest.TestCase):
    def test_evidence_translation(self):
        e = to_bn_evidence(dict(caller_panic=True, traffic_spike=False, weather="bad",
                                reported_severity=2, drone_critical_trauma=True))
        self.assertEqual(e, {"CallerPanic": "high", "TrafficSensorSpike": "no",
                             "Weather": "bad", "CriticalTrauma": "yes"})

    def test_beliefs_are_partner_b_posteriors(self):
        b = BayesNetBeliefs()
        ev = dict(caller_panic=True, traffic_spike=True, weather="clear", reported_severity=1)
        out = b.update(None, {"I1": ev})["I1"]
        exact = variable_elimination(build_dispatch_network(), "Severity",
                                     {"CallerPanic": "high", "TrafficSensorSpike": "yes", "Weather": "clear"})
        self.assertAlmostEqual(out[1], exact["low"])
        self.assertAlmostEqual(out[3], exact["high"])
        self.assertAlmostEqual(sum(out.values()), 1.0)

    def test_vpi_gate_waits_only_when_worth_it(self):
        """With a delay cost of 0 the drone is worth it whenever EVPI > 0;
        with the default cost 2.0 it never is (Partner B's utilities)."""
        b = BayesNetBeliefs()
        ev = dict(caller_panic=False, traffic_spike=False, weather="clear", reported_severity=1)
        b.update(None, {"I1": ev})
        from dispatch.schemas import Incident
        inc = Incident("I1", 0, 1, 1, 0)
        self.assertEqual(VPIGate(b, delay_cost=0.0).decide(None, inc, None).choice, "wait_for_drone")
        self.assertNotEqual(VPIGate(b, delay_cost=2.0).decide(None, inc, None).choice, "wait_for_drone")

    def test_staging_moves_are_legal(self):
        for method in ("vi", "q"):
            e = Episode("medium", **make_agent("full", method))
            for t in range(30):
                rec = e.step(t)
                for mv in rec["staging"]:
                    self.assertIn(mv["from_zone"], ZONES)
                    self.assertIn(mv["to_zone"], ZONES)
                    self.assertNotEqual(mv["from_zone"], mv["to_zone"])
                self.assertLessEqual(len(rec["staging"]), 1)

    def test_full_agent_runs_everywhere_and_is_reproducible(self):
        for d in SEEDS:
            a = run_episode(d, **make_agent("full", "vi"))
            b = run_episode(d, **make_agent("full", "vi"))
            self.assertEqual(a, b)
            self.assertEqual(a["beliefs"], "Bayes net (VE)")


if __name__ == "__main__":
    unittest.main()
