"""Vehicle, crew and hospital assignment as a CSP (Partner A, Days 3-4).

For each active incident i there are three variables:
  ("veh", i)   which ambulance goes          domain: ambulances that can reach
                                                      i within its severity's limit
  ("med", i)   which paramedic leads the crew domain: paramedics certified for i's severity
  ("hosp", i)  which hospital receives them   domain: hospitals with a bed, within
                                                      the transport limit
Constraints:
  * certification matches severity                     (unary -> domain)
  * response and transport time limits                 (unary -> domain)
  * a vehicle serves one incident at a time            (binary, all-different)
  * a paramedic serves one incident at a time          (binary, all-different)
  * no paramedic exceeds shift hours with this job     (binary veh-med: the job
                                                       length depends on the vehicle)
  * hospital bed capacity                              (GLOBAL over all hosp vars)
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from .city import CityMap
from .csp import CSP, MRV_AC3_MATCH, GlobalConstraint, SolverConfig, solve
from .schemas import (
    CERTIFICATIONS, AssignAction, Ambulance, Incident, Paramedic, cert_ok,
)
from .search import dijkstra_all

RESPONSE_LIMIT = {1: 35.0, 2: 25.0, 3: 20.0}   # minutes, vehicle -> scene
TRANSPORT_LIMIT = {1: 40.0, 2: 30.0, 3: 25.0}  # minutes, scene -> hospital
ON_SCENE_MIN = 20.0


@dataclass
class DispatchProblem:
    city: CityMap
    incidents: List[Incident]
    ambulances: List[Ambulance]
    paramedics: List[Paramedic]
    beds: Dict[str, int]


DISPATCHABLE = ("idle", "repositioning")


NO_LIMIT = {1: math.inf, 2: math.inf, 3: math.inf}


def build_csp(p: DispatchProblem, severity: Optional[Dict[str, int]] = None,
              preference: Optional[Dict[tuple, float]] = None,
              response_limit: Optional[Dict[int, float]] = None,
              transport_limit: Optional[Dict[int, float]] = None) -> CSP:
    """severity: incident id -> severity to plan for (default: reported).
    preference: (ambulance id, incident id) -> score, higher = try first
    (supplied by the game tree in the main loop; default: nearest first).
    response_limit / transport_limit: minutes by severity (default: the
    strict limits above; the live loop passes NO_LIMIT so a far call still
    gets the nearest unit instead of none)."""
    response_limit = response_limit or RESPONSE_LIMIT
    transport_limit = transport_limit or TRANSPORT_LIMIT
    city = p.city
    hosp_node = {h.id: h.node for h in city.hospitals}
    times = {inc.id: dijkstra_all(city, inc.location) for inc in p.incidents}
    med_by_id = {m.id: m for m in p.paramedics}
    loc = {a.id: a.location for a in p.ambulances}
    severity = severity or {}
    preference = preference or {}

    variables, domains = [], {}
    for inc in p.incidents:
        t = times[inc.id]
        sev = severity.get(inc.id, inc.reported_severity)
        veh = sorted((a.id for a in p.ambulances
                      if a.status in DISPATCHABLE
                      and t.get(a.location, math.inf) <= response_limit[sev]),
                     key=lambda a_id, i=inc.id, t=t: (-preference.get((a_id, i), 0.0),
                                                      t.get(loc[a_id], math.inf), a_id))
        med = [m.id for m in p.paramedics if m.available and cert_ok(m.certification, sev)]
        hosp = sorted((h for h in p.beds if p.beds[h] > 0
                       and t.get(hosp_node[h], math.inf) <= transport_limit[sev]),
                      key=lambda h: t.get(hosp_node[h], math.inf))
        for kind, dom in (("veh", veh), ("med", med), ("hosp", hosp)):
            variables.append((kind, inc.id))
            domains[(kind, inc.id)] = dom

    csp = CSP(variables, domains)
    ids = [inc.id for inc in p.incidents]
    csp.alldiff_groups = [[("veh", i) for i in ids], [("med", i) for i in ids]]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            csp.add_binary(("veh", a), ("veh", b), lambda x, y: x != y)
            csp.add_binary(("med", a), ("med", b), lambda x, y: x != y)

    # Shift hours: job = drive to scene + time on scene + drive to nearest hospital
    amb_loc = {a.id: a.location for a in p.ambulances}
    for inc in p.incidents:
        t = times[inc.id]
        nearest_h = min(t.get(hosp_node[h], math.inf) for h in p.beds)

        def fits(veh_id, med_id, t=t, nearest_h=nearest_h):
            m = med_by_id[med_id]
            job_hours = (t.get(amb_loc[veh_id], math.inf) + ON_SCENE_MIN + nearest_h) / 60.0
            return m.hours_worked + job_hours <= m.max_hours
        csp.add_binary(("veh", inc.id), ("med", inc.id), fits)

    beds = dict(p.beds)
    hosp_vars = [("hosp", i) for i in ids]

    def capacity(assignment, hosp_vars=hosp_vars, beds=beds):
        used = Counter(assignment[v] for v in hosp_vars if v in assignment)
        return all(n <= beds[h] for h, n in used.items())
    csp.globals.append(GlobalConstraint("hospital bed capacity", hosp_vars, capacity))
    csp.__post_init__()  # refresh global index
    return csp


def to_actions(p: DispatchProblem, solution: Dict) -> List[AssignAction]:
    return [AssignAction(inc.id, solution[("veh", inc.id)], [solution[("med", inc.id)]],
                         solution[("hosp", inc.id)]) for inc in p.incidents]


def assign(p: DispatchProblem, config: SolverConfig = MRV_AC3_MATCH,
           severity: Optional[Dict[str, int]] = None,
           preference: Optional[Dict[tuple, float]] = None) -> Optional[List[AssignAction]]:
    """Entry point: returns AssignActions, or None if no full assignment exists."""
    res = solve(build_csp(p, severity, preference), config)
    return to_actions(p, res.solution) if res.solution else None


# ------------------------------------------------------------ scenarios
def make_problem(city: CityMap, n_incidents: int, seed: int, spare: int = 0) -> DispatchProblem:
    """Tight scenario: exactly as many ambulances, paramedics and beds as
    incidents (plus `spare` of each), and just enough high certifications."""
    rng = random.Random(seed)
    nodes = list(city.nodes)
    locs = rng.sample(nodes, n_incidents)
    sevs = [rng.choices((1, 2, 3), weights=(0.35, 0.35, 0.30))[0] for _ in locs]
    if 3 not in sevs:
        sevs[0] = 3
    incidents = [Incident(f"I{k + 1}", loc, s, s, 0) for k, (loc, s) in enumerate(zip(locs, sevs))]

    ambulances = []
    for k in range(n_incidents + spare):
        loc = rng.choice(nodes)
        ambulances.append(Ambulance(f"A{k + 1}", loc, city.nodes[loc].zone))

    n3, n2 = sevs.count(3), sevs.count(2)
    n_med = n_incidents + spare
    certs = ["trauma"] * (n3 + rng.randint(0, 1))
    certs += ["advanced"] * max(0, n2 + rng.randint(-1, 1))
    certs += ["basic"] * max(0, n_med - len(certs))
    certs = certs[:n_med]
    rng.shuffle(certs)
    paramedics = [Paramedic(f"M{k + 1}", c, round(rng.uniform(0, 7.4), 1), 8.0)
                  for k, c in enumerate(certs)]

    beds = {h.id: 0 for h in city.hospitals}
    for _ in range(n_incidents + spare):
        beds[rng.choice(list(beds))] += 1
    return DispatchProblem(city, incidents, ambulances, paramedics, beds)


def check_solution(p: DispatchProblem, actions: List[AssignAction],
                   severity: Optional[Dict[str, int]] = None) -> List[str]:
    """Independent checker (does not use the CSP model). Returns problems."""
    severity = severity or {}
    errs = []
    inc = {i.id: i for i in p.incidents}
    amb = {a.id: a for a in p.ambulances}
    med = {m.id: m for m in p.paramedics}
    hosp_node = {h.id: h.node for h in p.city.hospitals}
    if sorted(a.incident for a in actions) != sorted(inc):
        errs.append("not every incident assigned exactly once")
    vehs = [a.ambulance for a in actions]
    meds = [m for a in actions for m in a.crew]
    if len(set(vehs)) != len(vehs):
        errs.append("vehicle used twice")
    if len(set(meds)) != len(meds):
        errs.append("paramedic used twice")
    for h, n in Counter(a.hospital for a in actions).items():
        if n > p.beds[h]:
            errs.append(f"{h} over capacity")
    for a in actions:
        i = inc[a.incident]
        t = dijkstra_all(p.city, i.location)
        sev = severity.get(i.id, i.reported_severity)
        m = med[a.crew[0]]
        if not cert_ok(m.certification, sev):
            errs.append(f"{m.id} not certified for severity {sev}")
        if t[amb[a.ambulance].location] > RESPONSE_LIMIT[sev] + 1e-9:
            errs.append(f"{a.ambulance} too far from {i.id}")
        if t[hosp_node[a.hospital]] > TRANSPORT_LIMIT[sev] + 1e-9:
            errs.append(f"{a.hospital} too far from {i.id}")
        nearest_h = min(t[hosp_node[h]] for h in p.beds)
        job = (t[amb[a.ambulance].location] + ON_SCENE_MIN + nearest_h) / 60
        if m.hours_worked + job > m.max_hours + 1e-9:
            errs.append(f"{m.id} over shift hours")
    return errs
