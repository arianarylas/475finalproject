"""Seeded city map generator and graph API (Partner A, Days 1-2)."""
from __future__ import annotations

import math
import random
from typing import Dict, Iterator, List, Optional, Set, Tuple

from .schemas import (
    CONGESTION, SEEDS, ZONES, Edge, Hospital, Node, Station, edge_key,
)

CITY_SIZE_KM = 10.0
SPEED_MIN = 0.5  # km per minute (30 km/h)
SPEED_MAX = 1.0  # km per minute (60 km/h) -- fastest any road allows

DIFFICULTY = {
    #          nodes  congestion mix (low, medium, high)
    "easy":   (30, (0.70, 0.25, 0.05)),
    "medium": (45, (0.50, 0.35, 0.15)),
    "hard":   (60, (0.30, 0.40, 0.30)),
}
N_HOSPITALS = 3
N_STATIONS = 2
EXTRA_NEIGHBORS = 2  # roads added beyond the spanning tree, per intersection


class CityMap:
    """Weighted, undirected road graph. Edge weight = travel minutes."""

    def __init__(self, nodes: List[Node], edges: List[Edge],
                 hospitals: List[Hospital], stations: List[Station],
                 difficulty: str, seed: int):
        self.nodes = {n.id: n for n in nodes}
        self.edges: Dict[Tuple[int, int], Edge] = {e.key: e for e in edges}
        self.hospitals = hospitals
        self.stations = stations
        self.difficulty = difficulty
        self.seed = seed
        self.blocked: Set[Tuple[int, int]] = set()
        self.adj: Dict[int, List[int]] = {n.id: [] for n in nodes}
        for e in edges:
            self.adj[e.u].append(e.v)
            self.adj[e.v].append(e.u)

    # -------------------------------------------------- costs and neighbors
    def cost(self, u: int, v: int) -> float:
        k = edge_key(u, v)
        if k in self.blocked:
            return math.inf
        return self.edges[k].travel_time

    def neighbors(self, n: int, ignore_blocks: bool = False) -> Iterator[Tuple[int, float]]:
        for m in self.adj[n]:
            k = edge_key(n, m)
            if k in self.blocked and not ignore_blocks:
                continue
            yield m, self.edges[k].travel_time

    def straight_line_km(self, a: int, b: int) -> float:
        na, nb = self.nodes[a], self.nodes[b]
        return math.hypot(na.x - nb.x, na.y - nb.y)

    def block(self, u: int, v: int) -> None:
        self.blocked.add(edge_key(u, v))

    def unblock_all(self) -> None:
        self.blocked.clear()

    def path_cost(self, path: List[int]) -> float:
        return sum(self.cost(a, b) for a, b in zip(path, path[1:]))

    def __repr__(self) -> str:
        return (f"CityMap({self.difficulty}, seed={self.seed}, "
                f"{len(self.nodes)} intersections, {len(self.edges)} roads)")


# ------------------------------------------------------------------ helpers
def _zone_of(x: float) -> str:
    return ZONES[min(int(x / (CITY_SIZE_KM / len(ZONES))), len(ZONES) - 1)]


def _farthest_points(ids: List[int], dist, k: int, rng: random.Random,
                     first: Optional[int] = None) -> List[int]:
    """Pick k ids spread far apart (farthest-point sampling)."""
    chosen = [first if first is not None else rng.choice(ids)]
    while len(chosen) < k:
        best = max((i for i in ids if i not in chosen),
                   key=lambda i: min(dist(i, c) for c in chosen))
        chosen.append(best)
    return chosen


def generate_city(difficulty: str = "medium", seed: Optional[int] = None) -> CityMap:
    """Build a connected, seeded city. Same (difficulty, seed) -> same map."""
    if seed is None:
        seed = SEEDS[difficulty]
    n_nodes, cong_mix = DIFFICULTY[difficulty]
    rng = random.Random(seed)

    # 1. Intersections spread over a 10 x 10 km square (min spacing 0.6 km).
    pts: List[Tuple[float, float]] = []
    while len(pts) < n_nodes:
        p = (rng.uniform(0.3, CITY_SIZE_KM - 0.3), rng.uniform(0.3, CITY_SIZE_KM - 0.3))
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 0.6 for q in pts):
            pts.append(p)
    pts = [(round(x, 3), round(y, 3)) for x, y in pts]
    nodes = [Node(i, x, y, _zone_of(x)) for i, (x, y) in enumerate(pts)]

    # Distances use the SAME rounded coordinates the heuristic sees, and road
    # times are never rounded down: an earlier version rounded both and made
    # a few roads slightly "faster than light", breaking consistency.
    def d(a: int, b: int) -> float:
        return math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])

    # 2. Roads: a minimum spanning tree (keeps the city connected) plus
    #    links to each intersection's nearest neighbors.
    keys: Set[Tuple[int, int]] = set()
    in_tree = {0}
    while len(in_tree) < n_nodes:
        a, b = min(((a, b) for a in in_tree for b in range(n_nodes) if b not in in_tree),
                   key=lambda ab: d(*ab))
        keys.add(edge_key(a, b))
        in_tree.add(b)
    for a in range(n_nodes):
        near = sorted((b for b in range(n_nodes) if b != a), key=lambda b: d(a, b))
        for b in near[:EXTRA_NEIGHBORS]:
            keys.add(edge_key(a, b))

    edges = []
    for (a, b) in sorted(keys):
        speed = rng.uniform(SPEED_MIN, SPEED_MAX)
        base = d(a, b) / speed
        cong = rng.choices(list(CONGESTION), weights=cong_mix)[0]
        edges.append(Edge(a, b, base, cong))

    # 3. Hospitals and stations spread across the city.
    ids = list(range(n_nodes))
    hosp_nodes = _farthest_points(ids, d, N_HOSPITALS, rng)
    hospitals = [Hospital(f"H{i + 1}", n, rng.randint(2, 6)) for i, n in enumerate(hosp_nodes)]
    free = [i for i in ids if i not in hosp_nodes]
    st_nodes = _farthest_points(free, d, N_STATIONS, rng)
    stations = [Station(f"S{i + 1}", n, nodes[n].zone) for i, n in enumerate(st_nodes)]

    return CityMap(nodes, edges, hospitals, stations, difficulty, seed)
