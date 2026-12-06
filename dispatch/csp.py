"""Generic CSP solver (Partner A, Days 3-4).

Backtracking search with optional MRV (plus degree tie-break), forward
checking, and AC-3 (as preprocessing and/or maintained during search,
"MAC"). Supports unary constraints (as domains), binary constraints, and
global constraints checked over a set of variables (e.g. a capacity limit).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

Var = Hashable
BinaryPred = Callable[[Any, Any], bool]


@dataclass
class GlobalConstraint:
    """A constraint over many variables, checked on a PARTIAL assignment:
    check(assignment) must return False only if no completion can work."""
    name: str
    scope: Sequence[Var]
    check: Callable[[Dict[Var, Any]], bool]


@dataclass
class CSP:
    variables: List[Var]
    domains: Dict[Var, List[Any]]
    binary: Dict[Tuple[Var, Var], List[BinaryPred]] = field(default_factory=dict)
    globals: List[GlobalConstraint] = field(default_factory=list)
    # Groups of variables that must all take different values. They are ALSO
    # posted as pairwise != constraints; the group form lets the solver run a
    # matching check that sees what pairwise checks cannot (pigeonhole).
    alldiff_groups: List[List[Var]] = field(default_factory=list)

    def __post_init__(self):
        self.neighbors: Dict[Var, set] = {v: set() for v in self.variables}
        for (x, y) in list(self.binary):
            self.neighbors[x].add(y)
            self.neighbors[y].add(x)
        self.globals_of: Dict[Var, List[GlobalConstraint]] = {v: [] for v in self.variables}
        for g in self.globals:
            for v in g.scope:
                self.globals_of[v].append(g)

    def add_binary(self, x: Var, y: Var, pred: BinaryPred) -> None:
        """Add constraint pred(value_of_x, value_of_y). Stored both ways."""
        self.binary.setdefault((x, y), []).append(pred)
        self.binary.setdefault((y, x), []).append(lambda b, a, p=pred: p(a, b))
        self.neighbors[x].add(y)
        self.neighbors[y].add(x)

    def ok_pair(self, x: Var, a: Any, y: Var, b: Any) -> bool:
        return all(p(a, b) for p in self.binary.get((x, y), ()))

    def consistent(self, var: Var, val: Any, assignment: Dict[Var, Any]) -> bool:
        """Is var=val consistent with every assigned neighbor and global?"""
        for y in self.neighbors[var]:
            if y in assignment and not self.ok_pair(var, val, y, assignment[y]):
                return False
        if self.globals_of[var]:
            trial = dict(assignment)
            trial[var] = val
            if not all(g.check(trial) for g in self.globals_of[var]):
                return False
        return True

    def satisfied(self, assignment: Dict[Var, Any]) -> bool:
        """Independent full check used by the tests."""
        if set(assignment) != set(self.variables):
            return False
        if any(assignment[v] not in self.domains[v] for v in self.variables):
            return False
        for (x, y), preds in self.binary.items():
            if not all(p(assignment[x], assignment[y]) for p in preds):
                return False
        return all(g.check(assignment) for g in self.globals)


@dataclass
class SolverConfig:
    name: str
    mrv: bool = False
    inference: Optional[str] = None  # None | "fc" | "mac"
    ac3_preprocess: bool = False
    matching: bool = False  # global all-different check (bipartite matching)
    max_assignments: int = 200_000


PLAIN = SolverConfig("Plain backtracking")
MRV_ONLY = SolverConfig("MRV", mrv=True)
MRV_FC = SolverConfig("MRV + forward checking", mrv=True, inference="fc")
MRV_AC3 = SolverConfig("MRV + AC-3", mrv=True, inference="mac", ac3_preprocess=True)
MRV_AC3_MATCH = SolverConfig("MRV + AC-3 + all-different", mrv=True, inference="mac",
                             ac3_preprocess=True, matching=True)
ALL_CONFIGS = [PLAIN, MRV_ONLY, MRV_FC, MRV_AC3]
EXTENDED_CONFIGS = ALL_CONFIGS + [MRV_AC3_MATCH]


@dataclass
class SolveResult:
    config: str
    status: str  # solved | unsat | limit
    solution: Optional[Dict[Var, Any]]
    assignments: int
    backtracks: int
    pruned: int  # values removed by inference
    runtime_ms: float
    # Optional log for the visualization: (event, var, value, domain sizes)
    # events: assign (sizes before inference), infer / wipeout (sizes after), backtrack
    trace: List[Tuple[str, Any, Any, Dict[Var, int]]] = field(default_factory=list, repr=False)


class _Limit(Exception):
    pass


class Solver:
    def __init__(self, csp: CSP, config: SolverConfig, record_trace: bool = False):
        self.csp = csp
        self.cfg = config
        self.assignments = 0
        self.backtracks = 0
        self.pruned = 0
        self.record = record_trace
        self.trace: List[Tuple[str, Any, Any, Dict[Var, int]]] = []

    # ------------------------------------------------------------ public
    def solve(self) -> SolveResult:
        t0 = time.perf_counter()
        domains = {v: list(d) for v, d in self.csp.domains.items()}
        status, sol = "unsat", None
        try:
            ok = True
            if self.cfg.ac3_preprocess:
                ok = self._ac3(domains, deque(self._all_arcs()))
                if ok:
                    ok = self._prune_globals({}, domains)
            if ok and self.cfg.matching:
                ok = self._alldiff_feasible(domains)
            if ok:
                sol = self._backtrack({}, domains)
            status = "solved" if sol is not None else "unsat"
        except _Limit:
            status, sol = "limit", None
        return SolveResult(self.cfg.name, status, sol, self.assignments, self.backtracks,
                           self.pruned, (time.perf_counter() - t0) * 1000, self.trace)

    # ------------------------------------------------------------ search
    def _backtrack(self, assignment, domains):
        if len(assignment) == len(self.csp.variables):
            return dict(assignment)
        var = self._select_var(assignment, domains)
        for val in list(domains[var]):
            if not self.csp.consistent(var, val, assignment):
                continue
            self.assignments += 1
            if self.assignments > self.cfg.max_assignments:
                raise _Limit
            assignment[var] = val
            if self.record:
                self.trace.append(("assign", var, val, {v: len(d) for v, d in domains.items()}))
            new_domains = self._infer(var, val, assignment, domains)
            if self.record:
                self.trace.append(("infer" if new_domains is not None else "wipeout", var, val,
                                   {v: len(d) for v, d in (new_domains or domains).items()}))
            if new_domains is not None:
                result = self._backtrack(assignment, new_domains)
                if result is not None:
                    return result
            del assignment[var]
            self.backtracks += 1
            if self.record:
                self.trace.append(("backtrack", var, val, {v: len(d) for v, d in domains.items()}))
        return None

    def _select_var(self, assignment, domains):
        unassigned = [v for v in self.csp.variables if v not in assignment]
        if not self.cfg.mrv:
            return unassigned[0]  # fixed order
        # MRV, ties broken by degree (most constraints on other unassigned vars)
        return min(unassigned, key=lambda v: (
            len(domains[v]),
            -sum(1 for n in self.csp.neighbors[v] if n not in assignment)
            - len(self.csp.globals_of[v])))

    # ------------------------------------------------------------ inference
    def _infer(self, var, val, assignment, domains):
        if self.cfg.inference is None:
            return domains
        d = {v: list(vals) for v, vals in domains.items()}
        d[var] = [val]
        if self.cfg.inference == "fc":
            for y in self.csp.neighbors[var]:
                if y in assignment:
                    continue
                keep = [b for b in d[y] if self.csp.ok_pair(var, val, y, b)]
                self.pruned += len(d[y]) - len(keep)
                if not keep:
                    return None
                d[y] = keep
            if not self._prune_globals(assignment, d):
                return None
            return d if not self.cfg.matching or self._alldiff_feasible(d) else None
        # MAC: AC-3 from the neighbors of var, plus global pruning, to a fixpoint
        queue = deque((y, var) for y in self.csp.neighbors[var] if y not in assignment)
        while True:
            if not self._ac3(d, queue, assignment):
                return None
            before = {v: len(vals) for v, vals in d.items()}
            if not self._prune_globals(assignment, d):
                return None
            changed = [v for v in d if len(d[v]) < before[v]]
            if not changed:
                if self.cfg.matching and not self._alldiff_feasible(d):
                    return None
                return d
            queue = deque((y, x) for x in changed for y in self.csp.neighbors[x]
                          if y not in assignment)

    def _alldiff_feasible(self, d) -> bool:
        """Each all-different group needs a matching that gives every
        variable its own value from its current domain (Hall's theorem)."""
        for group in self.csp.alldiff_groups:
            owner: Dict[Any, Var] = {}

            def augment(v, seen) -> bool:
                for val in d[v]:
                    if val in seen:
                        continue
                    seen.add(val)
                    if val not in owner or augment(owner[val], seen):
                        owner[val] = v
                        return True
                return False
            for v in group:
                if not augment(v, set()):
                    return False
        return True

    def _all_arcs(self):
        return [(x, y) for (x, y) in self.csp.binary]

    def _ac3(self, d, queue, assignment=None) -> bool:
        assignment = assignment or {}
        while queue:
            x, y = queue.popleft()
            if x in assignment:
                continue
            if self._revise(d, x, y):
                if not d[x]:
                    return False
                for z in self.csp.neighbors[x]:
                    if z != y and z not in assignment:
                        queue.append((z, x))
        return True

    def _revise(self, d, x, y) -> bool:
        keep = [a for a in d[x] if any(self.csp.ok_pair(x, a, y, b) for b in d[y])]
        removed = len(d[x]) - len(keep)
        if removed:
            self.pruned += removed
            d[x] = keep
        return removed > 0

    def _prune_globals(self, assignment, d) -> bool:
        """Forward check every global constraint touching an unassigned var."""
        for g in self.csp.globals:
            for v in g.scope:
                if v in assignment:
                    continue
                keep = []
                for val in d[v]:
                    trial = dict(assignment)
                    trial[v] = val
                    if g.check(trial):
                        keep.append(val)
                if not keep:
                    return False
                self.pruned += len(d[v]) - len(keep)
                d[v] = keep
        return True


def solve(csp: CSP, config: SolverConfig = MRV_AC3, record_trace: bool = False) -> SolveResult:
    return Solver(csp, config, record_trace).solve()
