"""Main simulation loop: one episode, all five components in one run.

Each turn (5 minutes):
  0. World: new calls arrive; a DroneRecon ordered last turn reports back.
  1. Beliefs      -- BeliefModel.update            (Partner B: Bayes net)
  2. Information  -- InfoPolicy.decide per call     (Partner B: VPI)
  3. Game tree    -- ranks ambulance-to-call pairs  (Partner A: alpha-beta when
                     an adversary blocks roads, Expectimax for accident waves)
  4. CSP          -- vehicle + paramedic + hospital (Partner A), using the game
                     tree's ranking as its value order
  5. A*           -- routes for every dispatched and repositioned vehicle (Partner A)
  6. Staging      -- StagingPolicy.act for idle ambulances (Partner B: MDP / Q-learning)
  7. World: the adversary blocks one corridor road; vehicles drive 5 minutes;
     patients are reached, treated, delivered; beds free up.

Every turn is logged as one JSON line (for the visualization and the report).
"""
from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .city import generate_city
from .csp import MRV_AC3_MATCH, solve
from .dispatch_csp import NO_LIMIT, DispatchProblem, build_csp, to_actions
from .games import (
    DispatchGame, GameState, Stats, alphabeta, expectimax, risk_averse, risk_neutral,
)
from .interfaces import AlwaysDispatchNow, ReportedSeverityBeliefs, ReturnToBase
from .schemas import (
    CERTIFICATIONS, MINUTES_PER_TURN, SEEDS, Ambulance, Incident, Paramedic, State,
    cert_ok, edge_key,
)
from .search import LandmarkHeuristic, astar
from person_b.algorithms import build_dispatch_network

# ----------------------------------------------------------- episode settings
DIFFICULTY_SETTINGS = {
    #          calls per turn     adversary blocks  fleet          game tree
    #          (low, high demand)  a road (chance)   (amb, medics)
    "easy":   dict(arrivals=(0.10, 0.25), adversary=0.0, fleet=(5, 10), game="expectimax"),
    "medium": dict(arrivals=(0.15, 0.35), adversary=0.5, fleet=(5, 8), game="alphabeta"),
    "hard":   dict(arrivals=(0.20, 0.45), adversary=1.0, fleet=(4, 7), game="alphabeta"),
}
STEPS = 60                 # 60 turns x 5 min = 5 hours
ON_SCENE_MIN = 20.0
BED_STAY_MIN = 120.0
LOST_LIMIT_MIN = 15.0      # a true severity-3 patient reached later than this (from the call) is lost
DRONE_DELAY_TURNS = 1
WEIGHT = {1: 1.0, 2: 2.0, 3: 4.0}

# Ground truth used to generate calls and evidence. It is Partner B's Bayes
# net itself (person_b.build_dispatch_network), so their model describes the
# simulated world exactly. The agent never sees CriticalTrauma or the true
# severity; it sees Weather, CallerPanic, TrafficSensorSpike and the caller's
# own (noisy) severity estimate. Location is not in the network: pileups
# happen at the accident hotspots, other calls anywhere in the city.
WORLD_NET = build_dispatch_network()
SEVERITY_LEVEL = {"low": 1, "medium": 2, "high": 3}
P_REPORT_CORRECT = 0.6     # the caller's own severity estimate is right 60% of the time


def sample(net, node, assignment, rng):
    """Draw node's value from its CPT given its parents' values."""
    dist = net.cpts[node][tuple(assignment[p] for p in net.parents[node])]
    r, acc = rng.random(), 0.0
    for value, p in dist.items():
        acc += p
        if r <= acc:
            return value
    return value


@dataclass
class CallRecord:
    inc: Incident
    report_min: float
    evidence: Dict[str, object]
    pileup: bool
    plan_severity: Optional[int] = None
    drone_pending: bool = False
    drone_ordered: int = -1
    drone_done: bool = False
    ambulance: Optional[str] = None
    medic: Optional[str] = None
    hospital: Optional[str] = None
    response_min: Optional[float] = None
    lost: bool = False
    undertreated: bool = False


@dataclass
class Trip:
    path: List[int]
    goal: str                      # scene | hospital | base
    pos: int = 0
    edge_left: Optional[float] = None


class Episode:
    def __init__(self, difficulty: str = "medium", seed: Optional[int] = None,
                 steps: int = STEPS, beliefs=None, info=None, staging=None,
                 game_depth: int = 4, log_path: Optional[str] = None):
        self.difficulty = difficulty
        self.seed = SEEDS[difficulty] if seed is None else seed
        self.cfg = DIFFICULTY_SETTINGS[difficulty]
        self.steps = steps
        self.rng = random.Random(self.seed)
        self.city = generate_city(difficulty)         # map fixed per difficulty
        self.heuristic = LandmarkHeuristic(self.city, k=3)
        self.game = DispatchGame(self.city, seed=self.seed)
        self.game_depth = game_depth
        self.beliefs = beliefs or ReportedSeverityBeliefs()
        self.info = info or AlwaysDispatchNow()
        self.staging = staging or ReturnToBase()
        self.log_path = log_path
        self.weather = sample(WORLD_NET, "Weather", {}, self.rng)   # clear | bad, once per episode

        n_amb, n_med = self.cfg["fleet"]
        st = self.city.stations
        self.home = {}
        ambs = []
        for k in range(n_amb):
            s = st[k % len(st)]
            ambs.append(Ambulance(f"A{k + 1}", s.node, s.zone))
            self.home[f"A{k + 1}"] = s
        certs = (["trauma", "advanced", "basic"] * n_med)[:n_med]
        meds = [Paramedic(f"M{k + 1}", c, round(self.rng.uniform(0, 4), 1), 8.0)
                for k, c in enumerate(certs)]
        self.state = State(0, difficulty, self.seed, self.city, [], ambs, meds,
                           {h.id: h.beds for h in self.city.hospitals})
        self.calls: Dict[str, CallRecord] = {}
        self.hidden: Dict[str, dict] = {}        # full sampled world per call (never shown to the agent)
        self.trips: Dict[str, Trip] = {}
        self.timers: Dict[str, float] = {}       # ambulance id -> minute its scene work ends
        self.job_start: Dict[str, float] = {}
        self.bed_release: List[Tuple[float, str]] = []
        self.n_calls = 0
        self.totals = Counter()
        self.log: List[dict] = []

    # ======================================================= helpers
    def amb(self, a_id) -> Ambulance:
        return next(a for a in self.state.ambulances if a.id == a_id)

    def med(self, m_id) -> Paramedic:
        return next(m for m in self.state.paramedics if m.id == m_id)

    def route(self, start: int, goal: int, why: str, a_id: str, rec: dict) -> List[int]:
        res = astar(self.city, start, goal, self.heuristic)
        rec.setdefault("search", []).append(dict(
            ambulance=a_id, purpose=why, start=start, goal=goal, minutes=round(res.cost, 2),
            expanded=res.expanded, generated=res.generated, max_frontier=res.max_frontier))
        self.totals["astar_searches"] += 1
        self.totals["astar_expanded"] += res.expanded
        return res.path if res.found else [start]

    # ======================================================= world: calls
    def _poisson(self, lam):
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= L:
                return k
            k += 1

    def new_calls(self, t: int) -> List[str]:
        if self.rng.random() < 0.1:
            self.state.demand_level = "high" if self.state.demand_level == "low" else "low"
        lam = self.cfg["arrivals"][self.state.demand_level == "high"]
        ids = []
        for _ in range(self._poisson(lam)):
            r = self.rng
            world = {"Weather": self.weather}
            for node in ("HighwayPileup", "CriticalTrauma", "CallerPanic",
                         "TrafficSensorSpike", "Severity"):
                world[node] = sample(WORLD_NET, node, world, r)
            pileup = world["HighwayPileup"] == "yes"
            node = r.choice(self.game.hotspots) if pileup else r.choice(list(self.city.nodes))
            true_sev = SEVERITY_LEVEL[world["Severity"]]
            reported = true_sev if r.random() < P_REPORT_CORRECT else \
                max(1, min(3, true_sev + r.choice((-1, 1))))
            self.n_calls += 1
            inc = Incident(f"I{self.n_calls}", node, reported, true_sev, t)
            ev = dict(reported_severity=reported, weather=self.weather,
                      caller_panic=world["CallerPanic"] == "high",
                      traffic_spike=world["TrafficSensorSpike"] == "yes")
            self.hidden[inc.id] = world
            self.calls[inc.id] = CallRecord(inc, t * MINUTES_PER_TURN, ev, pileup)
            self.state.incidents.append(inc)
            ids.append(inc.id)
        return ids

    # ======================================================= step 3: game tree
    def game_preferences(self, calls: List[CallRecord], ambs: List[Ambulance], rec: dict):
        """Score every (ambulance, call) first move with the game tree. Higher
        is better; the CSP tries vehicles in this order."""
        idle = tuple((a.id, a.location) for a in ambs)
        waiting = tuple((c.inc.id, c.inc.location, c.plan_severity) for c in calls)
        s = GameState(idle, waiting)
        mode = self.cfg["game"]
        n_moves = len(idle) * len(waiting)
        depth = self.game_depth if n_moves <= 16 else 2
        stats = Stats()
        prefs = {}
        for m in self.game.dispatch_moves(s):
            if mode == "alphabeta":
                v, _ = alphabeta(self.game, self.game.dispatch(s, m, False), depth - 1,
                                 risk_neutral, ordered=True, stats=stats)
            else:
                v, _, _ = expectimax(self.game, self.game.dispatch(s, m, True), depth - 1,
                                     risk_averse, "chance", stats)
            prefs[m] = v
        best = max(prefs, key=prefs.get) if prefs else None
        rec["game"] = dict(mode=mode, depth=depth, root_moves=n_moves, nodes=stats.nodes,
                           pruned_branches=stats.pruned, best_first_move=best)
        self.totals["game_nodes"] += stats.nodes
        self.totals["game_pruned"] += stats.pruned
        return prefs

    # ======================================================= step 4: CSP
    def solve_assignment(self, calls: List[CallRecord], ambs, rec):
        """Assign as many calls as possible. If no full assignment exists,
        drop the least urgent call and try again (it waits for next turn)."""
        meds = [m for m in self.state.paramedics if m.available]
        prefs = self.game_preferences(calls, ambs, rec)
        todo = sorted(calls, key=lambda c: (-c.plan_severity, c.report_min, c.inc.id))
        dropped, tries = [], []
        while todo:
            p = DispatchProblem(self.city, [c.inc for c in todo], ambs, meds, dict(self.state.hospital_beds))
            sev = {c.inc.id: c.plan_severity for c in todo}
            res = solve(build_csp(p, sev, prefs, NO_LIMIT, NO_LIMIT), MRV_AC3_MATCH)
            tries.append(dict(calls=len(todo), status=res.status, assignments=res.assignments,
                              backtracks=res.backtracks, values_pruned=res.pruned,
                              ms=round(res.runtime_ms, 2)))
            self.totals["csp_solves"] += 1
            self.totals["csp_backtracks"] += res.backtracks
            if res.solution:
                rec["csp"] = dict(tries=tries, dropped=dropped)
                return to_actions(p, res.solution)
            dropped.append(todo.pop().inc.id)
        rec["csp"] = dict(tries=tries, dropped=dropped)
        return []

    # ======================================================= one turn
    def step(self, t: int) -> dict:
        now = t * MINUTES_PER_TURN
        self.state.time_step = t
        self.city.unblock_all()            # last turn's block is lifted
        rec = dict(t=t, minute=now, demand=self.state.demand_level)

        # 0. world: calls arrive, drones report
        rec["new_calls"] = self.new_calls(t)
        for c in self.calls.values():
            if c.drone_pending and t >= c.drone_ordered + DRONE_DELAY_TURNS:
                c.drone_pending, c.drone_done = False, True
                # DroneRecon reveals CriticalTrauma (Partner B's VPI model)
                c.evidence["drone_critical_trauma"] = self.hidden[c.inc.id]["CriticalTrauma"] == "yes"

        waiting = [c for c in self.calls.values()
                   if c.inc.status == "waiting" and not c.drone_pending]

        # 1. beliefs
        evidence = {c.inc.id: dict(c.evidence) for c in waiting}
        beliefs = self.beliefs.update(self.state, evidence) if waiting else {}
        self.state.beliefs.update(beliefs)
        rec["beliefs"] = {k: {s: round(p, 3) for s, p in v.items()} for k, v in beliefs.items()}

        # 2. information gathering (VPI)
        ready, decisions = [], {}
        for c in waiting:
            act = self.info.decide(self.state, c.inc, beliefs[c.inc.id])
            if act.choice == "wait_for_drone" and not c.drone_done:
                c.drone_pending, c.drone_ordered = True, t
                self.totals["drone_recons"] += 1
            else:
                b = beliefs[c.inc.id]
                c.plan_severity = max(b, key=lambda s: (b[s], s))
                if act.choice == "dispatch_advanced":
                    c.plan_severity = max(c.plan_severity, 2)
                ready.append(c)
            decisions[c.inc.id] = act.choice
        rec["info_decisions"] = decisions

        # 3 + 4. game tree ranks, CSP assigns
        ambs = [a for a in self.state.ambulances if a.status in ("idle", "repositioning")]
        actions = self.solve_assignment(ready, ambs, rec) if ready and ambs else []

        # 5. A* routes for the dispatched vehicles
        rec["assignments"] = []
        for act in actions:
            c, a, m = self.calls[act.incident], self.amb(act.ambulance), self.med(act.crew[0])
            path = self.route(a.location, c.inc.location, "to_scene", a.id, rec)
            self.trips[a.id] = Trip(path, "scene")
            a.status, a.incident = "to_scene", c.inc.id
            m.available = False
            self.state.hospital_beds[act.hospital] -= 1
            c.inc.status = "assigned"
            c.ambulance, c.medic, c.hospital = a.id, m.id, act.hospital
            self.job_start[a.id] = now
            rec["assignments"].append(dict(call=c.inc.id, ambulance=a.id, paramedic=m.id,
                                           certification=m.certification, hospital=act.hospital,
                                           plan_severity=c.plan_severity))

        # 6. staging for idle ambulances
        moves = self.staging.act(self.state)
        rec["staging"] = []
        for mv in moves:
            a = self.amb(mv.ambulance)
            if a.status != "idle":
                continue
            dest = self.zone_target(mv.to_zone, a)
            if dest == a.location:
                continue
            self.trips[a.id] = Trip(self.route(a.location, dest, "reposition", a.id, rec), "base")
            a.status = "repositioning"
            rec["staging"].append(dict(ambulance=a.id, from_zone=mv.from_zone, to_zone=mv.to_zone))
        rec["staging_state"] = list(self.state.staging_state()[0]) + [self.state.staging_state()[1]]

        # 7. world: adversary, driving, scene work, hospitals
        rec["blocked"] = self.adversary_block()
        rec["events"] = self.advance(now)
        self.log.append(rec)
        return rec

    def zone_target(self, zone: str, a: Ambulance) -> int:
        st = [s for s in self.city.stations if s.zone == zone]
        if st:
            return min(st, key=lambda s: self.city.straight_line_km(a.location, s.node)).node
        nodes = [n for n in self.city.nodes.values() if n.zone == zone]
        cx = sum(n.x for n in nodes) / len(nodes)
        cy = sum(n.y for n in nodes) / len(nodes)
        return min(nodes, key=lambda n: (n.x - cx) ** 2 + (n.y - cy) ** 2).id

    def adversary_block(self):
        """Worst-case disruption: block the corridor that slows the trips now
        heading to patients the most."""
        if self.rng.random() >= self.cfg["adversary"]:
            return None
        en_route = [(self.trips[a.id], a) for a in self.state.ambulances
                    if a.status == "to_scene" and a.id in self.trips]

        def damage(e):
            total = 0.0
            for trip, a in en_route:
                start, goal = trip.path[trip.pos], trip.path[-1]
                total += (self.game.travel(start, goal, frozenset({e}))
                          - self.game.travel(start, goal, frozenset()))
            return total
        road = max(self.game.corridors, key=lambda e: (damage(e), e))
        self.city.block(*road)
        self.totals["roads_blocked"] += 1
        return list(road)

    # ------------------------------------------------------------ movement
    def drive(self, a: Ambulance, minutes: float, rec_events: list) -> Optional[float]:
        """Drive up to `minutes`. Returns minutes used if the trip finished."""
        trip = self.trips[a.id]
        used = 0.0
        while trip.pos < len(trip.path) - 1:
            u, v = trip.path[trip.pos], trip.path[trip.pos + 1]
            if trip.edge_left is None:
                c = self.city.cost(u, v)
                if math.isinf(c):  # road blocked ahead: re-plan with A*
                    rec = {}
                    trip.path = self.route(u, trip.path[-1], "reroute", a.id, rec)
                    trip.pos = 0
                    rec_events.append(dict(event="reroute", **rec["search"][0]))
                    self.totals["reroutes"] += 1
                    if len(trip.path) < 2:
                        return None  # cut off this turn; try again next turn
                    continue
                trip.edge_left = c
            if used >= minutes - 1e-9:
                return None
            step = min(minutes - used, trip.edge_left)
            trip.edge_left -= step
            used += step
            if trip.edge_left <= 1e-9:
                trip.pos += 1
                trip.edge_left = None
                a.location = trip.path[trip.pos]
                a.zone = self.city.nodes[a.location].zone
        return used

    def advance(self, now: float) -> List[dict]:
        ev = []
        end = now + MINUTES_PER_TURN
        for a in self.state.ambulances:
            if a.status in ("to_scene", "to_hospital", "repositioning") and a.id in self.trips:
                used = self.drive(a, MINUTES_PER_TURN, ev)
                if used is None:
                    continue
                arrive = now + used
                if a.status == "to_scene":
                    self.reach_patient(a, arrive, ev)
                elif a.status == "to_hospital":
                    self.deliver(a, arrive, ev)
                else:
                    a.status = "idle"
                    del self.trips[a.id]
            elif a.status == "on_scene" and self.timers[a.id] <= end:
                c = self.calls[a.incident]
                hosp = next(h for h in self.city.hospitals if h.id == c.hospital)
                rec = {}
                self.trips[a.id] = Trip(self.route(a.location, hosp.node, "to_hospital", a.id, rec),
                                        "hospital")
                ev.extend(dict(event="search", **s) for s in rec["search"])
                a.status = "to_hospital"
                c.inc.status = "en_route"
        # beds free up
        for when, h in list(self.bed_release):
            if when <= end:
                self.state.hospital_beds[h] += 1
                self.bed_release.remove((when, h))
        return ev

    def reach_patient(self, a: Ambulance, minute: float, ev: list):
        c = self.calls[a.incident]
        c.response_min = minute - c.report_min
        cert = self.med(c.medic).certification
        true = c.inc.true_severity
        c.undertreated = not cert_ok(cert, true)
        c.lost = true == 3 and (c.response_min > LOST_LIMIT_MIN or c.undertreated)
        a.status = "on_scene"
        self.timers[a.id] = minute + ON_SCENE_MIN
        del self.trips[a.id]
        ev.append(dict(event="reached", call=c.inc.id, ambulance=a.id,
                       response_min=round(c.response_min, 1), true_severity=true,
                       planned_severity=c.plan_severity, certification=cert, lost=c.lost))

    def deliver(self, a: Ambulance, minute: float, ev: list):
        c = self.calls[a.incident]
        c.inc.status = "done"
        m = self.med(c.medic)
        m.hours_worked = round(m.hours_worked + (minute - self.job_start[a.id]) / 60, 3)
        m.available = m.hours_worked < m.max_hours
        self.bed_release.append((minute + BED_STAY_MIN, c.hospital))
        a.status, a.incident = "idle", None
        del self.trips[a.id]
        ev.append(dict(event="delivered", call=c.inc.id, ambulance=a.id, hospital=c.hospital))

    # ======================================================= run + score
    def run(self) -> dict:
        for t in range(self.steps):
            self.step(t)
        summary = self.summary()
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "w") as f:
                f.write(json.dumps(dict(header=dict(
                    difficulty=self.difficulty, seed=self.seed, steps=self.steps,
                    weather=self.weather, hotspots=self.game.hotspots,
                    corridors=self.game.corridors,
                    beliefs=getattr(self.beliefs, "name", type(self.beliefs).__name__),
                    info=getattr(self.info, "name", type(self.info).__name__),
                    staging=getattr(self.staging, "name", type(self.staging).__name__)))) + "\n")
                for rec in self.log:
                    f.write(json.dumps(rec, default=str) + "\n")
                f.write(json.dumps(dict(summary=summary)) + "\n")
        return summary

    def summary(self) -> dict:
        end = self.steps * MINUTES_PER_TURN
        calls = list(self.calls.values())
        reached = [c for c in calls if c.response_min is not None]
        unreached = [c for c in calls if c.response_min is None]
        # weighted cost: reached calls by response time; unreached by time waited so far
        cost = sum(WEIGHT[c.inc.true_severity] * c.response_min for c in reached)
        cost += sum(WEIGHT[c.inc.true_severity] * (end - c.report_min) for c in unreached)
        lost = sum(c.lost for c in calls)
        lost += sum(1 for c in unreached if c.inc.true_severity == 3 and end - c.report_min > LOST_LIMIT_MIN)
        by_sev = {s: [c.response_min for c in reached if c.inc.true_severity == s] for s in (1, 2, 3)}
        return dict(
            difficulty=self.difficulty, seed=self.seed, weather=self.weather,
            beliefs=getattr(self.beliefs, "name", "?"), info=getattr(self.info, "name", "?"),
            staging=getattr(self.staging, "name", "?"),
            calls=len(calls), reached=len(reached), unreached=len(unreached),
            mean_response_min=round(sum(c.response_min for c in reached) / max(1, len(reached)), 2),
            mean_response_sev3=round(sum(by_sev[3]) / max(1, len(by_sev[3])), 2),
            severity3_calls=sum(c.inc.true_severity == 3 for c in calls),
            severity3_lost=lost,
            undertreated=sum(c.undertreated for c in calls),
            weighted_cost=round(cost, 1),
            score=round(-(cost + 60 * lost), 1),
            drone_recons=self.totals["drone_recons"],
            roads_blocked=self.totals["roads_blocked"], reroutes=self.totals["reroutes"],
            astar_searches=self.totals["astar_searches"], astar_expanded=self.totals["astar_expanded"],
            csp_solves=self.totals["csp_solves"], csp_backtracks=self.totals["csp_backtracks"],
            game_nodes=self.totals["game_nodes"], game_pruned_branches=self.totals["game_pruned"],
        )


def run_episode(difficulty="medium", seed=None, **kw) -> dict:
    return Episode(difficulty, seed, **kw).run()
