"""Shared State and Action schemas (agreed by Partner A and Partner B).

Mirrors the document "CIS475 Shared State and Action Schemas".
Partner A owns the map, search, CSP and game-tree parts; Partner B owns
the staging MDP, Q-learning and Bayes net parts. Change these only after
telling the other partner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------- constants
MINUTES_PER_TURN = 5
SEEDS = {"easy": 101, "medium": 202, "hard": 303}
ZONES = ("A", "B", "C")

# Congestion multiplies a road's base travel time. Never below 1.0, so
# heuristics built from base (uncongested) costs stay admissible.
CONGESTION = {"low": 1.0, "medium": 1.5, "high": 2.0}

SEVERITIES = (1, 2, 3)
CERTIFICATIONS = ("basic", "advanced", "trauma")
# Minimum certification needed for each severity.
REQUIRED_CERT = {1: "basic", 2: "advanced", 3: "trauma"}


def cert_ok(cert: str, severity: int) -> bool:
    """True if a paramedic with `cert` may treat an incident of `severity`."""
    return CERTIFICATIONS.index(cert) >= CERTIFICATIONS.index(REQUIRED_CERT[severity])


# ---------------------------------------------------------------- the map
@dataclass(frozen=True)
class Node:
    id: int
    x: float  # km
    y: float  # km
    zone: str


@dataclass
class Edge:
    u: int
    v: int
    base_time: float  # minutes with no congestion
    congestion: str = "low"

    @property
    def key(self) -> Tuple[int, int]:
        return edge_key(self.u, self.v)

    @property
    def travel_time(self) -> float:
        return self.base_time * CONGESTION[self.congestion]


def edge_key(u: int, v: int) -> Tuple[int, int]:
    return (u, v) if u < v else (v, u)


@dataclass
class Hospital:
    id: str
    node: int
    beds: int


@dataclass
class Station:
    id: str
    node: int
    zone: str


# ---------------------------------------------------------------- actors
@dataclass
class Incident:
    id: str
    location: int
    reported_severity: int
    true_severity: int  # hidden from the agent; used only for scoring
    time_reported: int
    status: str = "waiting"  # waiting | assigned | en_route | at_hospital | done


@dataclass
class Ambulance:
    id: str
    location: int
    zone: str
    status: str = "idle"  # idle | to_scene | on_scene | to_hospital | repositioning
    incident: Optional[str] = None


@dataclass
class Paramedic:
    id: str
    certification: str
    hours_worked: float
    max_hours: float
    available: bool = True


# ---------------------------------------------------------------- state
@dataclass
class State:
    time_step: int
    difficulty: str
    seed: int
    city: "object"  # dispatch.city.CityMap
    incidents: List[Incident] = field(default_factory=list)
    ambulances: List[Ambulance] = field(default_factory=list)
    paramedics: List[Paramedic] = field(default_factory=list)
    hospital_beds: Dict[str, int] = field(default_factory=dict)
    blocked_road: Optional[Tuple[int, int]] = None
    demand_level: str = "low"  # low | high
    # incident id -> {severity: probability}; filled in by the Bayes net
    beliefs: Dict[str, Dict[int, float]] = field(default_factory=dict)

    def staging_state(self) -> Tuple[Tuple[int, int, int], str]:
        """Partner B's small MDP view: idle ambulances per zone + demand."""
        counts = {z: 0 for z in ZONES}
        for a in self.ambulances:
            if a.status == "idle":
                counts[a.zone] += 1
        return (counts["A"], counts["B"], counts["C"]), self.demand_level


# ---------------------------------------------------------------- actions
@dataclass
class InfoAction:  # Partner B (VPI)
    incident: str
    choice: str  # dispatch_standard | dispatch_advanced | wait_for_drone


@dataclass
class AssignAction:  # Partner A (CSP)
    incident: str
    ambulance: str
    crew: List[str]
    hospital: str


@dataclass
class RouteAction:  # Partner A (A*)
    ambulance: str
    path: List[int]  # scene leg + hospital leg, as intersections
    minutes: float


@dataclass
class RepositionAction:  # Partner B (MDP / Q-learning)
    ambulance: str
    from_zone: str
    to_zone: str  # same as from_zone means "stay"


@dataclass
class BlockRoadAction:  # adversary / environment
    road: Tuple[int, int]
