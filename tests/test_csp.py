"""Unit tests for the CSP solver and dispatch assignment (Partner A, Days 3-4)."""
import dataclasses
import itertools
import unittest

from dispatch.city import generate_city
from dispatch.csp import (
    CSP, EXTENDED_CONFIGS, MRV_AC3, MRV_AC3_MATCH, PLAIN, GlobalConstraint, solve,
)
from dispatch.dispatch_csp import assign, build_csp, check_solution, make_problem, to_actions

FAST = [dataclasses.replace(c, max_assignments=60_000) for c in EXTENDED_CONFIGS]


def brute_force(csp):
    """Try every combination (tiny problems only)."""
    for vals in itertools.product(*(csp.domains[v] for v in csp.variables)):
        a = dict(zip(csp.variables, vals))
        if csp.satisfied(a):
            return a
    return None


class TestSolverOnToyProblems(unittest.TestCase):
    def coloring(self, colors):
        # Triangle plus a tail: needs 3 colors
        vs = ["A", "B", "C", "D"]
        csp = CSP(vs, {v: list(colors) for v in vs})
        for x, y in [("A", "B"), ("B", "C"), ("A", "C"), ("C", "D")]:
            csp.add_binary(x, y, lambda a, b: a != b)
        return csp

    def test_all_configs_solve_and_agree_with_brute_force(self):
        for colors in (["r", "g"], ["r", "g", "b"]):
            csp = self.coloring(colors)
            truth = brute_force(csp)
            for cfg in FAST:
                res = solve(csp, cfg)
                if truth is None:
                    self.assertEqual(res.status, "unsat", cfg.name)
                else:
                    self.assertEqual(res.status, "solved", cfg.name)
                    self.assertTrue(csp.satisfied(res.solution), cfg.name)

    def test_global_capacity(self):
        vs = ["x1", "x2", "x3"]
        csp = CSP(vs, {v: ["H1", "H2"] for v in vs})
        csp.globals.append(GlobalConstraint(
            "cap", vs, lambda a: sum(1 for v in a.values() if v == "H1") <= 1
            and sum(1 for v in a.values() if v == "H2") <= 1))
        csp.__post_init__()
        for cfg in FAST:
            self.assertEqual(solve(csp, cfg).status, "unsat", cfg.name)

    def test_matching_detects_pigeonhole_without_search(self):
        vs = [f"x{i}" for i in range(6)]
        csp = CSP(vs, {v: list(range(5)) for v in vs})  # 6 pigeons, 5 holes
        for a, b in itertools.combinations(vs, 2):
            csp.add_binary(a, b, lambda x, y: x != y)
        csp.alldiff_groups = [vs]
        res = solve(csp, MRV_AC3_MATCH)
        self.assertEqual(res.status, "unsat")
        self.assertEqual(res.assignments, 0)


class TestDispatchCSP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.city = generate_city("medium")

    def test_solutions_pass_independent_checker(self):
        """Every solution from every solver satisfies every constraint,
        and solvers that finish agree on solvable vs unsolvable."""
        for n in (4, 6, 8):
            for s in range(6):
                p = make_problem(self.city, n, 1000 * n + s)
                csp = build_csp(p)
                statuses = set()
                for cfg in FAST:
                    res = solve(csp, cfg)
                    if res.status != "limit":
                        statuses.add(res.status)
                    if res.solution:
                        self.assertTrue(csp.satisfied(res.solution))
                        self.assertEqual(check_solution(p, to_actions(p, res.solution)), [])
                self.assertLessEqual(len(statuses), 1, f"solvers disagree n={n} seed={s}")

    def test_ac3_keeps_every_solution_value(self):
        """AC-3 may only remove values that cannot be in any solution."""
        p = make_problem(self.city, 6, 6001)
        csp = build_csp(p)
        sol = solve(csp, MRV_AC3).solution
        self.assertIsNotNone(sol)
        from dispatch.csp import Solver
        from collections import deque
        s = Solver(csp, MRV_AC3)
        d = {v: list(vals) for v, vals in csp.domains.items()}
        self.assertTrue(s._ac3(d, deque(s._all_arcs())))
        for v, val in sol.items():
            self.assertIn(val, d[v])

    def test_inference_never_does_more_work_than_plain(self):
        for s in range(5):
            csp = build_csp(make_problem(self.city, 6, 6000 + s))
            plain = solve(csp, dataclasses.replace(PLAIN, max_assignments=60_000))
            smart = solve(csp, MRV_AC3_MATCH)
            self.assertLessEqual(smart.assignments, plain.assignments)

    def test_assign_entry_point(self):
        p = make_problem(self.city, 4, 4001)
        actions = assign(p)
        if actions is not None:
            self.assertEqual(check_solution(p, actions), [])


if __name__ == "__main__":
    unittest.main()
