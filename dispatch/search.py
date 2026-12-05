"""Uniform-Cost Search and A* with two heuristics (Partner A, Days 1-2).

UCS is A* with h(n) = 0, so both share one implementation and are measured
the same way: nodes expanded, nodes generated, max frontier size, runtime.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .city import SPEED_MAX, CityMap

Heuristic = Callable[[int], float]


@dataclass
class SearchResult:
    algorithm: str
    start: int
    goal: int
    path: List[int]
    cost: float
    expanded: int
    generated: int
    max_frontier: int
    runtime_ms: float
    # Optional event log for the visualization: (event, node, g, h)
    trace: List[Tuple[str, int, float, float]] = field(default_factory=list, repr=False)

    @property
    def found(self) -> bool:
        return bool(self.path)


def best_first_search(city: CityMap, start: int, goal: int,
                      h: Optional[Heuristic] = None, name: str = "UCS",
                      record_trace: bool = False) -> SearchResult:
    """A* (or UCS when h is None). Re-opens a closed node if a cheaper path
    to it turns up, so the result stays optimal even for a heuristic that is
    admissible but not consistent."""
    h = h or (lambda n: 0.0)
    t0 = time.perf_counter()
    tie = itertools.count()
    g: Dict[int, float] = {start: 0.0}
    parent: Dict[int, Optional[int]] = {start: None}
    frontier = [(h(start), next(tie), 0.0, start)]
    closed = set()
    expanded, generated, max_frontier = 0, 1, 1
    trace: List[Tuple[str, int, float, float]] = []

    while frontier:
        f, _, g_n, n = heapq.heappop(frontier)
        if g_n > g[n]:  # stale entry: a cheaper copy was already found
            continue
        if n == goal:
            path = []
            while n is not None:
                path.append(n)
                n = parent[n]
            path.reverse()
            if record_trace:
                trace.append(("goal", goal, g_n, 0.0))
            return SearchResult(name, start, goal, path, g_n, expanded, generated,
                                max_frontier, (time.perf_counter() - t0) * 1000, trace)
        closed.add(n)
        expanded += 1
        if record_trace:
            trace.append(("expand", n, g_n, h(n)))
        for m, c in city.neighbors(n):
            new_g = g_n + c
            if new_g < g.get(m, math.inf):
                g[m] = new_g
                parent[m] = n
                closed.discard(m)
                hm = h(m)
                heapq.heappush(frontier, (new_g + hm, next(tie), new_g, m))
                generated += 1
                if record_trace:
                    trace.append(("generate", m, new_g, hm))
        max_frontier = max(max_frontier, len(frontier))

    return SearchResult(name, start, goal, [], math.inf, expanded, generated,
                        max_frontier, (time.perf_counter() - t0) * 1000, trace)


def ucs(city: CityMap, start: int, goal: int, **kw) -> SearchResult:
    return best_first_search(city, start, goal, None, "UCS", **kw)


def astar(city: CityMap, start: int, goal: int, heuristic: "HeuristicFactory",
          **kw) -> SearchResult:
    return best_first_search(city, start, goal, heuristic.for_goal(goal),
                             f"A*-{heuristic.name}", **kw)


def dijkstra_all(city: CityMap, source: int, ignore_blocks: bool = False) -> Dict[int, float]:
    """Exact travel time from `source` to every intersection."""
    dist = {source: 0.0}
    pq = [(0.0, source)]
    while pq:
        d, n = heapq.heappop(pq)
        if d > dist[n]:
            continue
        for m, c in city.neighbors(n, ignore_blocks=ignore_blocks):
            nd = d + c
            if nd < dist.get(m, math.inf):
                dist[m] = nd
                heapq.heappush(pq, (nd, m))
    return dist


# ======================================================== heuristics
class HeuristicFactory:
    name = "base"

    def for_goal(self, goal: int) -> Heuristic:
        raise NotImplementedError


class EuclideanHeuristic(HeuristicFactory):
    """Simple heuristic: straight-line km / fastest road speed.

    No road is faster than SPEED_MAX and congestion only slows travel
    (multiplier >= 1), so this never overestimates the real travel time.
    """
    name = "Euclidean"

    def __init__(self, city: CityMap, scale: float = 1.0):
        self.city = city
        self.scale = scale  # 1.0 = admissible; challenge round may try 1.5

    def for_goal(self, goal: int) -> Heuristic:
        city, s = self.city, self.scale
        return lambda n: s * city.straight_line_km(n, goal) / SPEED_MAX


class LandmarkHeuristic(HeuristicFactory):
    """Tighter heuristic (ALT): exact travel times to a few landmarks.

    h(n) = max over landmarks L of |d(L, goal) - d(L, n)|, a lower bound by
    the triangle inequality. Distances are computed with current congestion
    but ignoring blocked roads; a block only makes real trips longer, so
    the bound still holds after the adversary blocks a road.
    """

    def __init__(self, city: CityMap, k: int = 3, scale: float = 1.0):
        self.city = city
        self.k = k
        self.scale = scale
        self.name = f"Landmark{k}"
        self.landmarks = self._pick_landmarks(k)
        self.dist = [dijkstra_all(city, L, ignore_blocks=True) for L in self.landmarks]

    def _pick_landmarks(self, k: int) -> List[int]:
        """Farthest-point selection: start from the intersection farthest
        from the city's first station, then keep adding the intersection
        whose nearest chosen landmark is farthest away (by travel time)."""
        start = self.city.stations[0].node
        d0 = dijkstra_all(self.city, start, ignore_blocks=True)
        chosen = [max(d0, key=d0.get)]
        dists = [dijkstra_all(self.city, chosen[0], ignore_blocks=True)]
        while len(chosen) < k:
            nxt = max(self.city.nodes,
                      key=lambda n: min(dd[n] for dd in dists) if n not in chosen else -1)
            chosen.append(nxt)
            dists.append(dijkstra_all(self.city, nxt, ignore_blocks=True))
        return chosen

    def for_goal(self, goal: int) -> Heuristic:
        tables, s = self.dist, self.scale
        targets = [t[goal] for t in tables]

        def h(n: int) -> float:
            return s * max(abs(tg - t[n]) for tg, t in zip(targets, tables))
        return h


# ======================================================== dispatch routing
@dataclass
class DispatchRoute:
    to_scene: SearchResult
    hospital: Optional[str]
    to_hospital: Optional[SearchResult]

    @property
    def path(self) -> List[int]:
        if not self.to_hospital:
            return self.to_scene.path
        return self.to_scene.path + self.to_hospital.path[1:]

    @property
    def minutes(self) -> float:
        return self.to_scene.cost + (self.to_hospital.cost if self.to_hospital else 0.0)


def plan_dispatch_route(city: CityMap, start: int, incident_node: int,
                        heuristic: Optional[HeuristicFactory] = None) -> DispatchRoute:
    """Route a vehicle to the incident, then to the nearest hospital that
    still has a free bed. Uses A* if a heuristic is given, otherwise UCS."""
    run = (lambda a, b: astar(city, a, b, heuristic)) if heuristic else \
          (lambda a, b: ucs(city, a, b))
    leg1 = run(start, incident_node)
    best = None
    for hosp in city.hospitals:
        if hosp.beds <= 0:
            continue
        leg2 = run(incident_node, hosp.node)
        if leg2.found and (best is None or leg2.cost < best[1].cost):
            best = (hosp.id, leg2)
    if best is None:
        return DispatchRoute(leg1, None, None)
    return DispatchRoute(leg1, best[0], best[1])


# ======================================================== heuristic checks
def consistency_violations(city: CityMap, heuristic: HeuristicFactory,
                           goals: Optional[List[int]] = None, tol: float = 1e-9):
    """Check h(n) <= cost(n, m) + h(m) on every road, both directions, for
    every goal. Returns (checks_made, violations, worst_gap)."""
    goals = list(city.nodes) if goals is None else goals
    checks = bad = 0
    worst = 0.0
    for goal in goals:
        h = heuristic.for_goal(goal)
        if h(goal) > tol:
            bad += 1
        for e in city.edges.values():
            if e.key in city.blocked:
                continue
            for a, b in ((e.u, e.v), (e.v, e.u)):
                gap = h(a) - (e.travel_time + h(b))
                checks += 1
                if gap > tol:
                    bad += 1
                    worst = max(worst, gap)
    return checks, bad, worst


def admissibility_violations(city: CityMap, heuristic: HeuristicFactory,
                             goals: Optional[List[int]] = None, tol: float = 1e-9):
    """Check h(n) <= true travel time to the goal for every n.
    Returns (checks_made, violations, mean_tightness) where tightness is
    h(n) / true cost, averaged over n != goal (1.0 = perfect)."""
    goals = list(city.nodes) if goals is None else goals
    checks = bad = 0
    ratios = []
    for goal in goals:
        h = heuristic.for_goal(goal)
        true = dijkstra_all(city, goal)  # roads are two-way
        for n, t in true.items():
            checks += 1
            if h(n) > t + tol:
                bad += 1
            if t > 0:
                ratios.append(h(n) / t)
    return checks, bad, (sum(ratios) / len(ratios) if ratios else 1.0)
