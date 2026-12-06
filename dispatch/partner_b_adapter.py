"""Adapter: plugs Partner B's code (person_b/) into the main loop.

Partner B's modules were written on their own, so their formats differ from
the simulator's. This file translates between the two WITHOUT changing their
code:

  simulator evidence             ->  Bayes-net evidence
    caller_panic True/False      ->  CallerPanic high/low
    traffic_spike True/False     ->  TrafficSensorSpike yes/no
    weather clear/bad            ->  Weather clear/bad
    drone_critical_trauma        ->  CriticalTrauma yes/no (after DroneRecon)
  Bayes-net Severity low/medium/high  ->  severity 1/2/3
  staging state (idle per zone A,B,C, demand) ->  MDP state (counts per zone index..., demand)
  their MDP action (i, j)             ->  RepositionAction(ambulance, zone i, zone j)

Three plug-in classes:
  BayesNetBeliefs   step 1  Variable Elimination on Partner B's network
  VPIGate           step 2  EVPI vs delay cost; standard/advanced by expected utility
  MDPStaging        step 6  policy from Value Iteration (method="vi") or Q-learning ("q")
"""
from __future__ import annotations

from typing import Dict, Tuple

from person_b.algorithms import (
    DEFAULT_UTILITIES, build_dispatch_network, dispatch_decision,
    train_q_learning, value_iteration, value_of_perfect_information, variable_elimination,
)
from person_b.extensions import DemandStagingMDP

from .interfaces import AlwaysDispatchNow, ReportedSeverityBeliefs, ReturnToBase
from .schemas import ZONES, InfoAction, RepositionAction

SEVERITY_LEVEL = {"low": 1, "medium": 2, "high": 3}


def to_bn_evidence(ev: dict) -> Dict[str, str]:
    e = {"CallerPanic": "high" if ev["caller_panic"] else "low",
         "TrafficSensorSpike": "yes" if ev["traffic_spike"] else "no",
         "Weather": ev["weather"]}
    if "drone_critical_trauma" in ev:
        e["CriticalTrauma"] = "yes" if ev["drone_critical_trauma"] else "no"
    return e


# ================================================================ step 1
class BayesNetBeliefs:
    """P(Severity | evidence) by Partner B's exact Variable Elimination."""
    name = "Bayes net (VE)"

    def __init__(self, bn=None):
        self.bn = bn or build_dispatch_network()
        self.evidence: Dict[str, Dict[str, str]] = {}
        self._cache: Dict[Tuple, Dict[int, float]] = {}

    def posterior(self, e: Dict[str, str]) -> Dict[int, float]:
        key = tuple(sorted(e.items()))
        if key not in self._cache:
            post = variable_elimination(self.bn, "Severity", e)
            self._cache[key] = {SEVERITY_LEVEL[k]: p for k, p in post.items()}
        return self._cache[key]

    def update(self, state, evidence):
        out = {}
        for inc_id, ev in evidence.items():
            e = to_bn_evidence(ev)
            self.evidence[inc_id] = e
            out[inc_id] = self.posterior(e)
        return out


# ================================================================ step 2
class VPIGate:
    """Pay one turn for DroneRecon only when EVPI exceeds the delay cost;
    otherwise send the crew type with the higher expected utility.
    allow_drone=False gives the myopic Bayes-net version (same crew choice,
    never waits) for the myopic-vs-VPI comparison."""

    def __init__(self, beliefs: BayesNetBeliefs, delay_cost: float = 2.0,
                 utilities=None, allow_drone: bool = True):
        self.beliefs = beliefs
        self.delay_cost = delay_cost
        self.utilities = utilities or DEFAULT_UTILITIES
        self.allow_drone = allow_drone
        self.name = (f"VPI (delay cost {delay_cost:g})" if allow_drone else "myopic (Bayes net)")
        self._cache: Dict[Tuple, Tuple[bool, str]] = {}

    def _choice(self, e):
        key = tuple(sorted(e.items()))
        if key not in self._cache:
            wait = False
            if self.allow_drone and "CriticalTrauma" not in e:
                r = value_of_perfect_information(self.beliefs.bn, e, self.delay_cost, self.utilities)
                wait = r["delay_for_recon"]
            crew = dispatch_decision(self.beliefs.bn, e, self.utilities)["decision"]
            self._cache[key] = (wait, crew)
        return self._cache[key]

    def decide(self, state, incident, belief):
        wait, crew = self._choice(self.beliefs.evidence[incident.id])
        if wait:
            return InfoAction(incident.id, "wait_for_drone")
        return InfoAction(incident.id, "dispatch_advanced" if crew == "advanced" else "dispatch_standard")


# ================================================================ step 6
def zone_rates(city) -> Tuple[float, ...]:
    """Planner's model of where calls come from: share of intersections per
    zone (calls are spread over the city; pileups at hotspots are rare)."""
    counts = [sum(1 for n in city.nodes.values() if n.zone == z) for z in ZONES]
    total = sum(counts)
    return tuple(c / total for c in counts)


class MDPStaging:
    """Move idle ambulances with Partner B's staging policy, solved on the
    handout's state: idle ambulances per zone + demand level
    (person_b.extensions.DemandStagingMDP).

    The MDP assumes a fixed number of ambulances, but the number idle changes
    every turn, so one policy is solved (or learned) per idle count, on first
    use, and cached. One ambulance moves per turn at most (their action model).
    """

    def __init__(self, method: str = "vi", q_episodes: int = 800, seed: int = 7):
        if method not in ("vi", "q"):
            raise ValueError("method must be 'vi' or 'q'")
        self.method = method
        self.q_episodes = q_episodes
        self.seed = seed
        self.name = "MDP (value iteration)" if method == "vi" else "Q-learning"
        self._policies: Dict[Tuple, dict] = {}

    def policy(self, city, fleet: int) -> dict:
        rates = zone_rates(city)
        key = (rates, fleet)
        if key not in self._policies:
            mdp = DemandStagingMDP(fleet=fleet, rates=rates)
            if self.method == "vi":
                _, pi, _ = value_iteration(mdp)
            else:
                _, pi, _ = train_q_learning(mdp, episodes=self.q_episodes, seed=self.seed)
            self._policies[key] = pi
        return self._policies[key]

    def act(self, state):
        counts, demand = state.staging_state()
        fleet = sum(counts)
        if fleet == 0:
            return []
        a = self.policy(state.city, fleet)[tuple(counts) + (demand,)]
        if a == (-1, -1):
            return []
        i, j = a
        amb = next(x for x in state.ambulances if x.status == "idle" and x.zone == ZONES[i])
        return [RepositionAction(amb.id, ZONES[i], ZONES[j])]


# ================================================================ presets
def make_agent(kind: str = "full", staging: str = "vi", delay_cost: float = 2.0) -> dict:
    """Plug-ins for Episode(..., **make_agent(...)).

    kind:    full     = Bayes net + VPI + chosen staging
             myopic   = Bayes net + never wait for the drone + chosen staging
             baseline = trust caller + always dispatch + return to base
    staging: vi | q | base
    """
    if kind == "baseline":
        return dict(beliefs=ReportedSeverityBeliefs(), info=AlwaysDispatchNow(), staging=ReturnToBase())
    beliefs = BayesNetBeliefs()
    info = VPIGate(beliefs, delay_cost, allow_drone=(kind == "full"))
    stage = ReturnToBase() if staging == "base" else MDPStaging(staging)
    return dict(beliefs=beliefs, info=info, staging=stage)
