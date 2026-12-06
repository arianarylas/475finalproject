"""Unit tests for minimax, alpha-beta and Expectimax (Partner A, Days 3-4)."""
import math
import unittest

from dispatch.city import generate_city
from dispatch.games import (
    DispatchGame, Stats, alphabeta, compare_utilities, expectimax, find_risk_example,
    minimax, random_state, risk_averse, risk_neutral,
)
from dispatch.schemas import SEEDS


class TestAlphaBeta(unittest.TestCase):
    def test_alphabeta_equals_minimax(self):
        """Same value as plain minimax, with and without move ordering,
        on every map, several depths, both utilities."""
        for diff in SEEDS:
            g = DispatchGame(generate_city(diff), seed=7)
            for depth in (2, 4, 6):
                for seed in range(4):
                    s = random_state(g, 4, 3, seed)
                    for u in (risk_neutral, risk_averse):
                        a, b, c = Stats(), Stats(), Stats()
                        vm, _ = minimax(g, s, depth, u, a)
                        vu, _ = alphabeta(g, s, depth, u, ordered=False, stats=b)
                        vo, _ = alphabeta(g, s, depth, u, ordered=True, stats=c)
                        self.assertAlmostEqual(vm, vu, places=9)
                        self.assertAlmostEqual(vm, vo, places=9)
                        self.assertLessEqual(b.nodes, a.nodes)
                        self.assertLessEqual(c.nodes, a.nodes)

    def test_best_move_achieves_the_value(self):
        g = DispatchGame(generate_city("medium"), seed=7)
        s = random_state(g, 4, 3, 2)
        v, m = alphabeta(g, s, 4)
        child = g.dispatch(s, m, False)
        v_child, _ = minimax(g, child, 3)
        self.assertAlmostEqual(v, v_child, places=9)


class TestExpectimax(unittest.TestCase):
    def setUp(self):
        self.g = DispatchGame(generate_city("medium"), seed=7)

    def test_chance_probabilities_sum_to_one(self):
        self.assertAlmostEqual(sum(p for p, _ in self.g.arrivals), 1.0)
        s = random_state(self.g, 3, 1, 3)
        _, _, dist = expectimax(self.g, s, 5)
        self.assertAlmostEqual(sum(p for p, _, _ in dist), 1.0)

    def test_no_accidents_reduces_to_plain_max(self):
        """With 'no new accident' at probability 1, Expectimax must pick the
        dispatch with the lowest immediate cost."""
        self.g.arrivals = [(1.0, None)]
        s = random_state(self.g, 3, 1, 4)
        v, m, _ = expectimax(self.g, s, 3)
        best = min(self.g.dispatch_moves(s),
                   key=lambda mv: self.g.dispatch(s, mv, True).cost)
        self.assertAlmostEqual(v, -self.g.dispatch(s, best, True).cost, places=9)

    def test_risk_example_exists_and_is_consistent(self):
        ex = find_risk_example(self.g)
        self.assertIsNotNone(ex)
        seed, s, mn, ma, n = ex
        self.assertNotEqual(mn, ma)
        rows = {r.move: r for r in compare_utilities(self.g, s)}
        # each utility's choice really is best under that utility
        self.assertEqual(max(rows, key=lambda m: rows[m].eu_neutral), mn)
        self.assertEqual(max(rows, key=lambda m: rows[m].eu_averse), ma)
        # and the risk-averse choice carries less risk of a lost patient
        self.assertLess(rows[ma].p_lost, rows[mn].p_lost)

    def test_utilities(self):
        self.assertEqual(risk_neutral(10, 0), -10)
        self.assertLess(risk_averse(10, 1), risk_averse(10, 0))
        # concave: the average of two outcomes beats a 50/50 gamble on them
        mid = risk_averse(50, 0)
        self.assertGreater(mid, 0.5 * risk_averse(0, 0) + 0.5 * risk_averse(100, 0))


if __name__ == "__main__":
    unittest.main()
