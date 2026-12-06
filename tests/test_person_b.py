"""Partner B's tests (retyped from the PDF), unchanged."""
import unittest

from person_b.algorithms import (AmbulanceMDP, value_iteration, policy_iteration,
                                 build_dispatch_network, variable_elimination,
                                 value_of_perfect_information)


class TestPersonB(unittest.TestCase):
    def test_transition_probabilities(self):
        m = AmbulanceMDP()
        for a in m.actions((2, 2, 1, 1)):
            self.assertAlmostEqual(sum(p for _, p in m.transitions((2, 2, 1, 1), a)), 1)

    def test_vi_pi_agree(self):
        m = AmbulanceMDP(); _, a, _ = value_iteration(m); _, b, _ = policy_iteration(m)
        self.assertEqual(a, b)

    def test_ve_normalized(self):
        b = build_dispatch_network()
        p = variable_elimination(b, "Severity", {"CallerPanic": "high", "TrafficSensorSpike": "yes"})
        self.assertAlmostEqual(sum(p.values()), 1)

    def test_vpi(self):
        b = build_dispatch_network()
        r = value_of_perfect_information(b, {"CallerPanic": "high", "TrafficSensorSpike": "yes"})
        self.assertIn(r["delay_for_recon"], (True, False))


if __name__ == "__main__":
    unittest.main()
