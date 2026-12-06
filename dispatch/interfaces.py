"""Plug-in points for Partner B's modules, with simple placeholders.

The main loop (dispatch/sim.py) only talks to these three interfaces.
Partner B replaces each placeholder with the real module by writing a class
with the same method and passing it to run_episode(...). Nothing else in the
loop needs to change.

  BeliefModel   step 1: update severity beliefs from evidence   (Bayes net)
  InfoPolicy    step 2: dispatch now, or pay a turn for DroneRecon (VPI)
  StagingPolicy step 5: reposition idle ambulances               (MDP / Q-learning)

The placeholders are deliberately simple; they double as the "myopic" and
"return to base" baselines the handout asks us to compare against.
"""
from __future__ import annotations

from typing import Dict, List, Protocol

from .schemas import Incident, InfoAction, RepositionAction, State


class BeliefModel(Protocol):
    def update(self, state: State, evidence: Dict[str, Dict[str, object]]) -> Dict[str, Dict[int, float]]:
        """evidence: incident id -> {"caller_panic": bool, "traffic_spike": bool,
        "weather": "clear"|"bad", "reported_severity": 1-3,
        "drone_critical_trauma": bool (only after DroneRecon)}.
        Returns incident id -> {1: p, 2: p, 3: p}."""
        ...


class InfoPolicy(Protocol):
    def decide(self, state: State, incident: Incident, belief: Dict[int, float]) -> InfoAction:
        """Choose dispatch_standard, dispatch_advanced or wait_for_drone."""
        ...


class StagingPolicy(Protocol):
    def act(self, state: State) -> List[RepositionAction]:
        """Moves for idle ambulances. Use state.staging_state() for the MDP view."""
        ...


# ------------------------------------------------------------- placeholders
class ReportedSeverityBeliefs:
    """Placeholder: trust the caller's own severity estimate. If a drone has
    confirmed critical trauma, plan for severity 3."""
    name = "trust caller"

    def update(self, state, evidence):
        out = {}
        for inc_id, ev in evidence.items():
            sev = 3 if ev.get("drone_critical_trauma") else ev["reported_severity"]
            out[inc_id] = {s: (1.0 if s == sev else 0.0) for s in (1, 2, 3)}
        return out


class AlwaysDispatchNow:
    """Placeholder (myopic baseline): never pay for DroneRecon. Sends an
    advanced crew when the most likely severity is 2 or 3."""
    name = "myopic"

    def decide(self, state, incident, belief):
        likely = max(belief, key=belief.get)
        return InfoAction(incident.id, "dispatch_advanced" if likely >= 2 else "dispatch_standard")


class ReturnToBase:
    """Placeholder (naive baseline): every idle ambulance drives back to the
    nearest station's zone; one already there stays."""
    name = "return to base"

    def act(self, state):
        moves = []
        stations = state.city.stations
        for a in state.ambulances:
            if a.status != "idle":
                continue
            home = min(stations, key=lambda s: state.city.straight_line_km(a.location, s.node))
            if a.location != home.node:
                moves.append(RepositionAction(a.id, a.zone, home.zone))
        return moves
