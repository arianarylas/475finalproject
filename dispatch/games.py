"""Game-tree search for dispatch decisions (Partner A, Days 3-4).

Two models share one game:

* Alpha-beta (worst case): the dispatcher (MAX) sends one idle ambulance to
  one waiting incident. An adversary (MIN) then blocks one corridor road,
  which hits the trip just dispatched. One road is blocked at a time: a new
  block replaces the last one (the handout's "one corridor edge per turn").
* Expectimax (chance): after each dispatch, a new accident may appear at a
  known hotspot with known probabilities (an "accident wave").

The game measures COST = sum over incidents of severity weight x response
minutes. A severity-3 patient reached after LOST_LIMIT minutes is "lost".
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from .city import CityMap
from .schemas import edge_key

WEIGHT = {1: 1.0, 2: 2.0, 3: 4.0}   # severity weights
LOST_LIMIT = 12.0                    # minutes; later than this a severity-3 patient is lost
UNSERVED_MIN = 60.0                  # cost (minutes) charged for an incident nobody can reach


# ======================================================== utilities
def risk_neutral(cost: float, lost: int) -> float:
    """Expected value of the outcome: just minus the weighted response time."""
    return -cost


def risk_averse(cost: float, lost: int) -> float:
    """Concave utility: each lost severity-3 patient adds 60 to the loss, and
    the loss is SQUARED, so one disaster outweighs several small delays."""
    return -((cost + 60.0 * lost) ** 2) / 100.0


Utility = Callable[[float, int], float]


# ======================================================== state
@dataclass(frozen=True)
class GameState:
    idle: Tuple[Tuple[str, int], ...]                 # (ambulance id, node)
    waiting: Tuple[Tuple[str, int, int], ...]         # (incident id, node, severity)
    blocked: FrozenSet[Tuple[int, int]] = frozenset()
    cost: float = 0.0
    lost: int = 0
    pending: Optional[Tuple[str, int, str, int, int]] = None  # trip awaiting MIN's block
    n_new: int = 0                                     # accidents added by chance

    @property
    def max_to_move(self) -> bool:
        return self.pending is None


@dataclass
class Stats:
    nodes: int = 0
    leaves: int = 0
    pruned: int = 0


class DispatchGame:
    def __init__(self, city: CityMap, corridor_k: int = 6,
                 hotspots: Optional[Sequence[int]] = None, seed: int = 0):
        self.city = city
        self._cache: Dict[Tuple[int, FrozenSet], Dict[int, float]] = {}
        self.corridors = self._busiest_roads(corridor_k)
        rng = random.Random(seed)
        self.hotspots = list(hotspots) if hotspots else rng.sample(list(city.nodes), 2)
        h1, h2 = self.hotspots
        # Accident wave model: (probability, (node, severity) or None)
        self.arrivals = [(0.55, None), (0.15, (h1, 3)), (0.10, (h1, 1)),
                         (0.10, (h2, 2)), (0.10, (h2, 3))]

    # ---------------------------------------------------- travel times
    def dist(self, src: int, blocked: FrozenSet) -> Dict[int, float]:
        key = (src, blocked)
        if key not in self._cache:
            d = {src: 0.0}
            pq = [(0.0, src)]
            while pq:
                du, u = heapq.heappop(pq)
                if du > d[u]:
                    continue
                for v in self.city.adj[u]:
                    k = edge_key(u, v)
                    if k in blocked:
                        continue
                    nd = du + self.city.edges[k].travel_time
                    if nd < d.get(v, math.inf):
                        d[v] = nd
                        heapq.heappush(pq, (nd, v))
            self._cache[key] = d
        return self._cache[key]

    def travel(self, a: int, b: int, blocked: FrozenSet) -> float:
        return self.dist(a, blocked).get(b, math.inf)

    def _busiest_roads(self, k: int) -> List[Tuple[int, int]]:
        """Corridors = the k roads used by the most shortest paths."""
        use = Counter()
        for s in self.city.nodes:
            d = {s: 0.0}
            parent = {s: None}
            pq = [(0.0, s)]
            while pq:
                du, u = heapq.heappop(pq)
                if du > d[u]:
                    continue
                for v in self.city.adj[u]:
                    nd = du + self.city.cost(u, v)
                    if nd < d.get(v, math.inf):
                        d[v], parent[v] = nd, u
                        heapq.heappush(pq, (nd, v))
            for t in d:
                while parent[t] is not None:
                    use[edge_key(t, parent[t])] += 1
                    t = parent[t]
        return sorted(e for e, _ in use.most_common(k))

    # ---------------------------------------------------- moves
    def _trip(self, amb_node: int, inc_node: int, sev: int, blocked) -> Tuple[float, int]:
        t = min(self.travel(amb_node, inc_node, blocked), UNSERVED_MIN)
        return WEIGHT[sev] * t, int(sev == 3 and t > LOST_LIMIT)

    def dispatch_moves(self, s: GameState) -> List[Tuple[str, str]]:
        return [(a, i) for a, _ in s.idle for i, _, _ in s.waiting]

    def dispatch(self, s: GameState, move: Tuple[str, str], resolve_now: bool) -> GameState:
        a_id, i_id = move
        a_node = dict(s.idle)[a_id]
        _, i_node, sev = next(w for w in s.waiting if w[0] == i_id)
        idle = tuple(x for x in s.idle if x[0] != a_id)
        waiting = tuple(w for w in s.waiting if w[0] != i_id)
        if resolve_now:
            c, l = self._trip(a_node, i_node, sev, s.blocked)
            return replace(s, idle=idle, waiting=waiting, cost=s.cost + c, lost=s.lost + l)
        return replace(s, idle=idle, waiting=waiting, pending=(a_id, a_node, i_id, i_node, sev))

    def block_moves(self, s: GameState) -> List[Optional[Tuple[int, int]]]:
        return list(self.corridors)

    def block(self, s: GameState, road: Optional[Tuple[int, int]]) -> GameState:
        blocked = frozenset({road}) if road else frozenset()
        _, a_node, _, i_node, sev = s.pending
        c, l = self._trip(a_node, i_node, sev, blocked)
        return replace(s, blocked=blocked, pending=None, cost=s.cost + c, lost=s.lost + l)

    def arrive(self, s: GameState, event) -> GameState:
        if event is None:
            return s
        node, sev = event
        return replace(s, waiting=s.waiting + ((f"N{s.n_new + 1}", node, sev),),
                       n_new=s.n_new + 1)

    # ---------------------------------------------------- end of search
    def is_terminal(self, s: GameState) -> bool:
        return s.pending is None and (not s.waiting or not s.idle)

    def estimate(self, s: GameState) -> Tuple[float, int]:
        """Evaluation function at the depth limit (exact at terminal states).
        Finish the pending trip with current blocks, then serve the remaining
        incidents greedily, most severe first, each by its nearest idle
        ambulance, assuming no further blocks or accidents. This is what a
        sensible dispatcher would do next, so it is a realistic (slightly
        optimistic) estimate of the final cost."""
        cost, lost = s.cost, s.lost
        if s.pending:
            _, a_node, _, i_node, sev = s.pending
            c, l = self._trip(a_node, i_node, sev, s.blocked)
            cost, lost = cost + c, lost + l
        idle = list(s.idle)
        for _, i_node, sev in sorted(s.waiting, key=lambda w: (-w[2], w[0])):
            if not idle:
                cost += WEIGHT[sev] * UNSERVED_MIN
                lost += int(sev == 3)
                continue
            best = min(idle, key=lambda a: (self.travel(a[1], i_node, s.blocked), a[0]))
            idle.remove(best)
            c, l = self._trip(best[1], i_node, sev, s.blocked)
            cost, lost = cost + c, lost + l
        return cost, lost

    # ---------------------------------------------------- move ordering
    def ordered_dispatch(self, s: GameState):
        """Most severe incident first, then the closest ambulance."""
        def key(m):
            a_node = dict(s.idle)[m[0]]
            _, i_node, sev = next(w for w in s.waiting if w[0] == m[1])
            return (-sev, self.travel(a_node, i_node, s.blocked), m)
        return sorted(self.dispatch_moves(s), key=key)

    def ordered_blocks(self, s: GameState):
        """Roads that hurt the pending trip the most first."""
        _, a_node, _, i_node, _ = s.pending
        def key(e):
            b = frozenset({e}) if e else frozenset()
            return (-self.travel(a_node, i_node, b), e or (0, 0))
        return sorted(self.block_moves(s), key=key)


# ======================================================== minimax / alpha-beta
def minimax(g: DispatchGame, s: GameState, depth: int, utility: Utility = risk_neutral,
            stats: Optional[Stats] = None):
    """Plain depth-limited minimax. Returns (value, best move)."""
    stats = stats or Stats()
    stats.nodes += 1
    if depth == 0 or g.is_terminal(s):
        stats.leaves += 1
        return utility(*g.estimate(s)), None
    if s.max_to_move:
        best = (-math.inf, None)
        for m in g.dispatch_moves(s):
            v, _ = minimax(g, g.dispatch(s, m, False), depth - 1, utility, stats)
            if v > best[0]:
                best = (v, m)
        return best
    best = (math.inf, None)
    for e in g.block_moves(s):
        v, _ = minimax(g, g.block(s, e), depth - 1, utility, stats)
        if v < best[0]:
            best = (v, e)
    return best


def alphabeta(g: DispatchGame, s: GameState, depth: int, utility: Utility = risk_neutral,
              ordered: bool = True, stats: Optional[Stats] = None,
              alpha: float = -math.inf, beta: float = math.inf, trace: Optional[list] = None):
    """Minimax with alpha-beta pruning. Same value as minimax, fewer nodes."""
    stats = stats or Stats()
    stats.nodes += 1
    if depth == 0 or g.is_terminal(s):
        stats.leaves += 1
        return utility(*g.estimate(s)), None
    if s.max_to_move:
        moves = g.ordered_dispatch(s) if ordered else g.dispatch_moves(s)
        best = (-math.inf, None)
        for k, m in enumerate(moves):
            v, _ = alphabeta(g, g.dispatch(s, m, False), depth - 1, utility, ordered,
                             stats, alpha, beta, trace)
            if v > best[0]:
                best = (v, m)
            alpha = max(alpha, v)
            if alpha >= beta:
                stats.pruned += len(moves) - k - 1
                if trace is not None:
                    trace.append(("prune", depth, m, alpha, beta))
                break
        return best
    moves = g.ordered_blocks(s) if ordered else g.block_moves(s)
    best = (math.inf, None)
    for k, e in enumerate(moves):
        v, _ = alphabeta(g, g.block(s, e), depth - 1, utility, ordered,
                         stats, alpha, beta, trace)
        if v < best[0]:
            best = (v, e)
        beta = min(beta, v)
        if alpha >= beta:
            stats.pruned += len(moves) - k - 1
            if trace is not None:
                trace.append(("prune", depth, e, alpha, beta))
            break
    return best


def alphabeta_tree(g: DispatchGame, s: GameState, depth: int, utility: Utility = risk_neutral,
                   ordered: bool = True):
    """Alpha-beta that also returns the explored tree, for drawing.
    Each node: max, move, value, alpha, beta, children, pruned, order (the
    step at which it was visited; pruned stubs get the step of the cutoff)."""
    counter = itertools.count()

    def rec(s, depth, alpha, beta, move):
        node = dict(max=s.max_to_move, move=move, children=[], pruned=False,
                    order=next(counter), alpha_in=alpha, beta_in=beta)
        if depth == 0 or g.is_terminal(s):
            node.update(value=utility(*g.estimate(s)), alpha=alpha, beta=beta, leaf=True)
            return node
        node["leaf"] = False
        if s.max_to_move:
            moves = g.ordered_dispatch(s) if ordered else g.dispatch_moves(s)
            best = -math.inf
            for k, m in enumerate(moves):
                child = rec(g.dispatch(s, m, False), depth - 1, alpha, beta, f"{m[0]}->{m[1]}")
                node["children"].append(child)
                best = max(best, child["value"])
                alpha = max(alpha, best)
                if alpha >= beta:
                    cut = next(counter)
                    node["children"] += [dict(move=f"{x[0]}->{x[1]}", pruned=True, children=[],
                                              order=cut, leaf=True) for x in moves[k + 1:]]
                    break
        else:
            moves = g.ordered_blocks(s) if ordered else g.block_moves(s)
            best = math.inf
            for k, e in enumerate(moves):
                child = rec(g.block(s, e), depth - 1, alpha, beta, f"block {e[0]}-{e[1]}")
                node["children"].append(child)
                best = min(best, child["value"])
                beta = min(beta, best)
                if alpha >= beta:
                    cut = next(counter)
                    node["children"] += [dict(move=f"block {x[0]}-{x[1]}", pruned=True, children=[],
                                              order=cut, leaf=True) for x in moves[k + 1:]]
                    break
        node.update(value=best, alpha=alpha, beta=beta, done=next(counter))
        return node
    return rec(s, depth, -math.inf, math.inf, "root")


# ======================================================== expectimax
Dist = List[Tuple[float, float, int]]  # (probability, cost, lost)


def expectimax(g: DispatchGame, s: GameState, depth: int, utility: Utility = risk_neutral,
               node: str = "max", stats: Optional[Stats] = None):
    """Returns (expected utility, best move, outcome distribution under the
    chosen policy). MAX nodes dispatch (trip resolved at once); CHANCE nodes
    add an accident from the wave model."""
    stats = stats or Stats()
    stats.nodes += 1
    if depth == 0 or (node == "max" and s.waiting and not s.idle):
        stats.leaves += 1
        c, l = g.estimate(s)
        return utility(c, l), None, [(1.0, c, l)]
    if node == "max":
        moves = g.dispatch_moves(s) or [None]
        best = (-math.inf, None, [])
        for m in moves:
            child = g.dispatch(s, m, True) if m else s
            v, _, dist = expectimax(g, child, depth - 1, utility, "chance", stats)
            if v > best[0]:
                best = (v, m, dist)
        return best
    total, dist = 0.0, []
    for p, event in g.arrivals:
        v, _, d = expectimax(g, g.arrive(s, event), depth - 1, utility, "max", stats)
        total += p * v
        dist += [(p * q, c, l) for q, c, l in d]
    return total, None, dist


@dataclass
class RootChoice:
    move: Tuple[str, str]
    eu_neutral: float
    eu_averse: float
    exp_cost: float      # expected weighted response cost (neutral continuation)
    p_lost: float        # probability at least one severity-3 patient is lost (averse continuation)
    worst_cost: float


def compare_utilities(g: DispatchGame, s: GameState, depth: int = 5) -> List[RootChoice]:
    """Evaluate every first dispatch under both utilities."""
    out = []
    for m in g.dispatch_moves(s):
        child = g.dispatch(s, m, True)
        vn, _, dn = expectimax(g, child, depth - 1, risk_neutral, "chance")
        va, _, da = expectimax(g, child, depth - 1, risk_averse, "chance")
        out.append(RootChoice(
            m, vn, va,
            exp_cost=sum(p * c for p, c, _ in dn),
            p_lost=sum(p for p, _, l in da if l > 0),
            worst_cost=max(c for _, c, _ in dn)))
    return out


# ======================================================== scenarios
def random_state(g: DispatchGame, n_amb: int, n_inc: int, seed: int) -> GameState:
    rng = random.Random(seed)
    nodes = list(g.city.nodes)
    idle = tuple((f"A{k + 1}", n) for k, n in enumerate(rng.sample(nodes, n_amb)))
    sev = [rng.choice((1, 2, 3)) for _ in range(n_inc)]
    waiting = tuple((f"I{k + 1}", n, sv) for k, (n, sv)
                    in enumerate(zip(rng.sample(nodes, n_inc), sev)))
    return GameState(idle, waiting)


def find_risk_example(g: DispatchGame, seeds=range(200), depth: int = 5):
    """Among seeded states where the two utilities pick different first
    dispatches, return the clearest one: where the risk-neutral choice
    carries the most extra risk of losing a severity-3 patient.
    Returns (seed, state, neutral_move, averse_move, n_differ) or None."""
    best, n_differ = None, 0
    for seed in seeds:
        s = random_state(g, 3, 1, seed)
        _, mn, _ = expectimax(g, s, depth, risk_neutral)
        _, ma, _ = expectimax(g, s, depth, risk_averse)
        if mn == ma:
            continue
        n_differ += 1
        rows = {r.move: r for r in compare_utilities(g, s, depth)}
        gap = rows[mn].p_lost - rows[ma].p_lost
        if best is None or gap > best[0] + 1e-12:
            best = (gap, seed, s, mn, ma)
    if best is None:
        return None
    _, seed, s, mn, ma = best
    return seed, s, mn, ma, n_differ
