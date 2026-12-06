"""Handout-required checks for Partner B's modules that their own tests do not
cover yet (added during integration; Partner B should review).

  * Variable Elimination agrees with brute-force enumeration on >= 3 queries
  * VI and PI agree on the MDP sizes the simulator actually uses (3 zones)
  * VPI is never negative
"""
import itertools
import unittest

from person_b.algorithms import (
    AmbulanceMDP, build_dispatch_network, policy_iteration, value_iteration,
    value_of_perfect_information, variable_elimination,
)


def enumerate_query(bn, query, evidence):
    """P(query | evidence) by summing the full joint over every assignment."""
    names = list(bn.domains)
    raw = {v: 0.0 for v in bn.domains[query]}
    for vals in itertools.product(*(bn.domains[n] for n in names)):
        a = dict(zip(names, vals))
        if all(a[k] == v for k, v in evidence.items()):
            raw[a[query]] += bn.joint(a)
    z = sum(raw.values())
    return {k: v / z for k, v in raw.items()}


QUERIES = [
    ("Severity", {"CallerPanic": "high", "TrafficSensorSpike": "yes"}),
    ("Severity", {"CallerPanic": "low"}),
    ("CriticalTrauma", {"TrafficSensorSpike": "yes", "Weather": "bad"}),
    ("HighwayPileup", {"CallerPanic": "high"}),
    ("NeedAdvanced", {"CallerPanic": "high", "TrafficSensorSpike": "no", "Weather": "clear"}),
    ("Severity", {}),
]


class TestRequired(unittest.TestCase):
    def test_variable_elimination_matches_enumeration(self):
        bn = build_dispatch_network()
        for q, ev in QUERIES:
            ve = variable_elimination(bn, q, ev)
            en = enumerate_query(bn, q, ev)
            for k in en:
                self.assertAlmostEqual(ve[k], en[k], places=12, msg=f"{q} | {ev}")

    def test_vi_pi_agree_on_simulator_sizes(self):
        for fleet in range(1, 6):
            m = AmbulanceMDP(fleet=fleet, rates=(0.4, 0.35, 0.25))
            _, a, _ = value_iteration(m)
            _, b, _ = policy_iteration(m)
            self.assertEqual(a, b, f"fleet {fleet}")

    def test_vpi_never_negative(self):
        bn = build_dispatch_network()
        for panic, spike, weather in itertools.product(("low", "high"), ("no", "yes"), ("clear", "bad")):
            r = value_of_perfect_information(bn, {"CallerPanic": panic, "TrafficSensorSpike": spike,
                                                  "Weather": weather})
            self.assertGreaterEqual(r["evpi"], 0.0)


if __name__ == "__main__":
    unittest.main()
