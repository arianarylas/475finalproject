"""Integration tests for the main loop (Partner A, Days 5-6)."""
import json
import os
import tempfile
import unittest
from collections import Counter

from dispatch.schemas import InfoAction, SEEDS, cert_ok
from dispatch.sim import Episode, run_episode


class Watchdog(Episode):
    """Episode that checks the world's invariants after every turn."""

    def step(self, t):
        rec = super().step(t)
        st = self.state
        # no ambulance or paramedic serves two calls at once
        active = [c for c in self.calls.values() if c.inc.status in ("assigned", "en_route")]
        assert len({c.ambulance for c in active}) == len(active), f"vehicle double-booked at t={t}"
        assert len({c.medic for c in active}) == len(active), f"paramedic double-booked at t={t}"
        for c in active:
            assert not self.med(c.medic).available, f"busy paramedic marked free at t={t}"
        # beds never negative or above capacity
        cap = {h.id: h.beds for h in self.city.hospitals}
        for h, n in st.hospital_beds.items():
            assert 0 <= n <= cap[h], f"bed count {h}={n} at t={t}"
        # every dispatch respects certification for the PLANNED severity
        for a in rec.get("assignments", []):
            assert cert_ok(a["certification"], a["plan_severity"])
        # shift hours never exceeded by a free paramedic
        for m in st.paramedics:
            assert not (m.available and m.hours_worked > m.max_hours)
        # only one road blocked at a time
        assert len(self.city.blocked) <= 1
        return rec


class TestIntegration(unittest.TestCase):
    def test_all_difficulties_run_and_keep_invariants(self):
        for d in SEEDS:
            s = Watchdog(d).run()
            self.assertGreater(s["calls"], 0)
            self.assertGreater(s["astar_searches"], 0)
            self.assertGreater(s["csp_solves"], 0)
            self.assertGreater(s["game_nodes"], 0)

    def test_same_seed_same_result(self):
        self.assertEqual(run_episode("medium", 202), run_episode("medium", 202))

    def test_different_seeds_differ(self):
        self.assertNotEqual(run_episode("medium", 202), run_episode("medium", 203))

    def test_all_five_components_exercised_in_one_run(self):
        e = Episode("hard")
        e.run()
        used = Counter()
        for r in e.log:
            used["beliefs"] += bool(r.get("beliefs"))
            used["info"] += bool(r.get("info_decisions"))
            used["game"] += "game" in r
            used["csp"] += "csp" in r
            used["search"] += bool(r.get("search"))
            used["staging"] += bool(r.get("staging"))
        for k in ("beliefs", "info", "game", "csp", "search", "staging"):
            self.assertGreater(used[k], 0, f"{k} never ran")

    def test_log_file_is_valid_json_lines(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ep.jsonl")
            run_episode("easy", log_path=path)
            with open(path) as f:
                lines = [json.loads(l) for l in f]
            self.assertIn("header", lines[0])
            self.assertIn("summary", lines[-1])
            self.assertEqual(len(lines), 60 + 2)

    def test_drone_recon_reveals_true_severity(self):
        """A plug-in that always asks for the drone first: every call waits
        one turn, then is planned at its TRUE severity."""
        class DroneFirst:
            name = "drone first"

            def decide(self, state, incident, belief):
                return InfoAction(incident.id, "wait_for_drone")
        e = Episode("easy", info=DroneFirst())
        s = e.run()
        self.assertEqual(s["drone_recons"], s["calls"])
        for c in e.calls.values():
            if c.plan_severity is not None:
                self.assertEqual(c.plan_severity, c.inc.true_severity)
        self.assertEqual(s["undertreated"], 0)

    def test_partner_b_plugins_are_called(self):
        calls = Counter()

        class SpyBeliefs:
            name = "spy"

            def update(self, state, evidence):
                calls["beliefs"] += 1
                for ev in evidence.values():
                    for key in ("reported_severity", "caller_panic", "traffic_spike", "weather"):
                        assert key in ev
                return {i: {1: 0.2, 2: 0.3, 3: 0.5} for i in evidence}

        class SpyStaging:
            name = "spy"

            def act(self, state):
                calls["staging"] += 1
                counts, demand = state.staging_state()
                assert demand in ("low", "high") and len(counts) == 3
                return []
        Episode("medium", beliefs=SpyBeliefs(), staging=SpyStaging()).run()
        self.assertGreater(calls["beliefs"], 0)
        self.assertEqual(calls["staging"], 60)


if __name__ == "__main__":
    unittest.main()
