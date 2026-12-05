"""Unit tests for the city map and search (Partner A, Days 1-2).

Run from the project folder:  python -m unittest discover -s tests -v
"""
import math
import random
import unittest

from dispatch.city import generate_city
from dispatch.schemas import SEEDS, cert_ok
from dispatch.search import (
    EuclideanHeuristic, LandmarkHeuristic, admissibility_violations, astar,
    consistency_violations, dijkstra_all, plan_dispatch_route, ucs,
)

N_INSTANCES = 20
TOL = 1e-9


def random_pairs(city, seed, n=N_INSTANCES):
    rng = random.Random(seed)
    ids = list(city.nodes)
    pairs = []
    while len(pairs) < n:
        a, b = rng.sample(ids, 2)
        pairs.append((a, b))
    return pairs


class TestCity(unittest.TestCase):
    def test_same_seed_same_map(self):
        a, b = generate_city("medium"), generate_city("medium")
        self.assertEqual([(e.key, e.base_time, e.congestion) for e in a.edges.values()],
                         [(e.key, e.base_time, e.congestion) for e in b.edges.values()])

    def test_sizes_and_connectivity(self):
        for diff in SEEDS:
            city = generate_city(diff)
            self.assertTrue(30 <= len(city.nodes) <= 60)
            self.assertEqual(len(city.hospitals), 3)
            self.assertEqual(len(city.stations), 2)
            reach = dijkstra_all(city, 0)
            self.assertEqual(len(reach), len(city.nodes), f"{diff} map not connected")

    def test_congestion_never_speeds_up(self):
        for diff in SEEDS:
            for e in generate_city(diff).edges.values():
                self.assertGreaterEqual(e.travel_time, e.base_time)

    def test_certification_rule(self):
        self.assertTrue(cert_ok("trauma", 3))
        self.assertTrue(cert_ok("advanced", 1))
        self.assertFalse(cert_ok("advanced", 3))
        self.assertFalse(cert_ok("basic", 2))


class TestOptimality(unittest.TestCase):
    """A* must return the same optimal cost as UCS on 20 random
    instances per difficulty level, for both heuristics."""

    def check(self, city, seed):
        heuristics = [EuclideanHeuristic(city), LandmarkHeuristic(city, k=3)]
        for start, goal in random_pairs(city, seed):
            base = ucs(city, start, goal)
            self.assertTrue(base.found)
            self.assertAlmostEqual(city.path_cost(base.path), base.cost, places=9)
            for hf in heuristics:
                res = astar(city, start, goal, hf)
                self.assertAlmostEqual(res.cost, base.cost, delta=TOL,
                                       msg=f"{hf.name} {start}->{goal}")
                self.assertAlmostEqual(city.path_cost(res.path), res.cost, places=9)
                self.assertEqual(res.path[0], start)
                self.assertEqual(res.path[-1], goal)
                self.assertLessEqual(res.expanded, base.expanded)

    def test_easy(self):
        self.check(generate_city("easy"), 1)

    def test_medium(self):
        self.check(generate_city("medium"), 2)

    def test_hard(self):
        self.check(generate_city("hard"), 3)

    def test_with_blocked_road(self):
        """Adversary blocks one road; heuristics were built before the
        block and must still give optimal answers."""
        for diff in SEEDS:
            city = generate_city(diff)
            hfs = [EuclideanHeuristic(city), LandmarkHeuristic(city, k=3)]
            rng = random.Random(7)
            for start, goal in random_pairs(city, 11):
                city.unblock_all()
                path = ucs(city, start, goal).path
                if len(path) > 1:
                    i = rng.randrange(len(path) - 1)
                    city.block(path[i], path[i + 1])  # block a road on the best route
                base = ucs(city, start, goal)
                for hf in hfs:
                    res = astar(city, start, goal, hf)
                    if math.isinf(base.cost):
                        self.assertFalse(res.found)
                    else:
                        self.assertAlmostEqual(res.cost, base.cost, delta=TOL)
            city.unblock_all()


class TestHeuristics(unittest.TestCase):
    def test_admissible_and_consistent(self):
        for diff in SEEDS:
            city = generate_city(diff)
            for hf in (EuclideanHeuristic(city), LandmarkHeuristic(city, k=3)):
                _, bad_c, worst = consistency_violations(city, hf)
                _, bad_a, _ = admissibility_violations(city, hf)
                self.assertEqual(bad_c, 0, f"{diff} {hf.name} inconsistent by {worst}")
                self.assertEqual(bad_a, 0, f"{diff} {hf.name} not admissible")

    def test_inflated_heuristic_is_caught(self):
        """Sanity check that the checker can fail: h x 1.5 should break."""
        city = generate_city("hard")
        _, bad, _ = admissibility_violations(city, LandmarkHeuristic(city, k=3, scale=1.5))
        self.assertGreater(bad, 0)


class TestDispatchRoute(unittest.TestCase):
    def test_route_goes_scene_then_hospital(self):
        city = generate_city("medium")
        start = city.stations[0].node
        incident = max(city.nodes, key=lambda n: city.straight_line_km(start, n))
        r_ucs = plan_dispatch_route(city, start, incident)
        r_a = plan_dispatch_route(city, start, incident, LandmarkHeuristic(city))
        self.assertIsNotNone(r_a.hospital)
        self.assertEqual(r_a.path[0], start)
        self.assertIn(incident, r_a.path)
        hosp_node = {h.id: h.node for h in city.hospitals}[r_a.hospital]
        self.assertEqual(r_a.path[-1], hosp_node)
        self.assertAlmostEqual(r_a.minutes, r_ucs.minutes, delta=TOL)

    def test_full_hospital_is_skipped(self):
        city = generate_city("easy")
        start = city.stations[0].node
        incident = city.hospitals[0].node  # incident right next to H1
        city.hospitals[0].beds = 0
        r = plan_dispatch_route(city, start, incident, EuclideanHeuristic(city))
        self.assertNotEqual(r.hospital, "H1")


if __name__ == "__main__":
    unittest.main()
