"""Additions to Partner B's code for handout requirements (added during
integration; Partner B should review and own these). Partner B's original
algorithms.py is unchanged: everything here REUSES its solvers.

  DemandStagingMDP      the handout's Option 1 state: idle ambulances per zone
                        PLUS a coarse demand level (low/high)
  export_mdp_json       MDP + solved policy as JSON for MDP Explorer
  q_vs_offline          Q-learning (both strategies, 5 seeds) against the
                        Value-Iteration optimum: curves, agreement %, value gap,
                        episodes to approach the optimum
  sensitivity           how the optimal policy changes with gamma, move cost
                        and the high-demand incident probability
  vpi_cost_sweep        where "observe first" flips to "act now" as the drone
                        delay cost rises
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from statistics import mean
from typing import Dict, List, Sequence, Tuple

from .algorithms import (
    AmbulanceMDP, DEFAULT_UTILITIES, evaluate_policy, policy_iteration, train_q_learning,
    value_iteration, value_of_perfect_information, variable_elimination,
)

DEMAND = ("low", "high")


# =========================================================== demand-level MDP
class DemandStagingMDP(AmbulanceMDP):
    """State = (idle ambulances in zone 0, 1, ..., demand level).

    Same action and ambulance dynamics as Partner B's AmbulanceMDP, plus:
      * the chance of a call this step depends on demand (low / high)
      * demand switches level with probability `switch` each step
      * coverage matters more in high demand (reward weight `high_weight`)
    Works unchanged with value_iteration, policy_iteration, train_q_learning
    and evaluate_policy from algorithms.py.
    """

    def __init__(self, fleet=5, rates=(0.4, 0.35, 0.25), gamma=.92,
                 incident_probability=(.25, .55), move_cost=.35, switch=.10,
                 high_weight=1.5):
        super().__init__(fleet=fleet, rates=rates, gamma=gamma,
                         incident_probability=incident_probability[0], move_cost=move_cost)
        self.p_incident = dict(zip(DEMAND, incident_probability))
        self.switch = switch
        self.high_weight = high_weight
        counts = self._states(len(rates), fleet)
        self.states = tuple(c + (d,) for c in counts for d in DEMAND)
        self.valid = set(self.states)

    def actions(self, s):
        if s not in self.valid:
            raise ValueError(f"Invalid state {s}")
        c = s[:-1]
        return [(-1, -1)] + [(i, j) for i, n in enumerate(c) if n
                             for j in range(len(c)) if i != j]

    def move(self, s, a):
        if a == (-1, -1):
            return s
        i, j = a
        c = list(s[:-1])
        if i == j or c[i] == 0:
            raise ValueError(f"Invalid move {a} from {s}")
        c[i] -= 1; c[j] += 1
        return tuple(c) + (s[-1],)

    def transitions(self, s, a):
        moved = self.move(s, a)
        c, d = moved[:-1], moved[-1]
        p_inc = self.p_incident[d]
        counts = defaultdict(float)
        counts[c] += 1 - p_inc
        for z, pz in enumerate(self.rates):           # Partner B's one-step model
            if c[z] == 0 or z == 0:
                counts[c] += p_inc * pz
            else:
                back = list(c); back[z] -= 1; back[0] += 1
                counts[c] += p_inc * pz * .65
                counts[tuple(back)] += p_inc * pz * .35
        out = defaultdict(float)
        other = "high" if d == "low" else "low"
        for c2, p in counts.items():
            out[c2 + (d,)] += p * (1 - self.switch)
            out[c2 + (other,)] += p * self.switch
        total = sum(out.values())
        return [(s2, p / total) for s2, p in out.items()]

    def reward(self, s, a):
        moved = self.move(s, a)
        c, d = moved[:-1], moved[-1]
        coverage = sum(p * (4.0 if c[z] else -5.0) for z, p in enumerate(self.rates))
        weight = self.high_weight if d == "high" else 1.0
        return weight * coverage - (0 if a == (-1, -1) else self.move_cost)


def state_name(s) -> str:
    return "-".join(str(x) for x in s)


def action_name(a) -> str:
    return "stay" if a == (-1, -1) else f"{a[0]}->{a[1]}"


# =========================================================== MDP Explorer export
def export_mdp_json(mdp, path: str, zone_names: Sequence[str] = ("A", "B", "C")) -> dict:
    """Write the full MDP (states, actions, transition probabilities,
    rewards, gamma) and both solvers' answers to JSON.

    The handout does not show MDP Explorer's import format, so this is a
    plain, complete description; adjust the key names if the tool expects
    different ones. State "2-1-2-high" = 2 idle in zone A, 1 in B, 2 in C,
    high demand. Action "0->2" = move one ambulance from zone A to zone C.
    """
    V, pi_vi, it_vi = value_iteration(mdp)
    _, pi_pi, it_pi = policy_iteration(mdp)
    data = dict(
        name="Ambulance staging (CIS475 Option 1)",
        description="State: idle ambulances per zone + demand level. Action: move one "
                    "ambulance between zones or stay. Reward: coverage of call-weighted zones "
                    "(x1.5 in high demand) minus a move cost.",
        zones=list(zone_names), gamma=mdp.gamma, n_states=len(mdp.states),
        states=[state_name(s) for s in mdp.states],
        actions={state_name(s): [action_name(a) for a in mdp.actions(s)] for s in mdp.states},
        transitions={state_name(s): {action_name(a): [dict(next=state_name(n), prob=round(p, 10))
                                                      for n, p in mdp.transitions(s, a)]
                                     for a in mdp.actions(s)} for s in mdp.states},
        rewards={state_name(s): {action_name(a): round(mdp.reward(s, a), 10) for a in mdp.actions(s)}
                 for s in mdp.states},
        solution=dict(
            value_iteration=dict(iterations=it_vi, tolerance=1e-8,
                                 policy={state_name(s): action_name(a) for s, a in pi_vi.items()},
                                 values={state_name(s): round(v, 6) for s, v in V.items()}),
            policy_iteration=dict(iterations=it_pi,
                                  policy={state_name(s): action_name(a) for s, a in pi_pi.items()}),
            policies_agree=pi_vi == pi_pi),
    )
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    return data


# =========================================================== Q-learning vs optimum
def q_vs_offline(mdp, seeds=(1, 2, 3, 4, 5), episodes=800, steps=40, window=50, near=0.95):
    """Both exploration strategies, several seeds, against the VI optimum.

    Returns per strategy: curves (return per episode, one list per seed),
    agreement (% of states where the learned action = optimal action),
    score (average reward per step of the learned policy), value_gap
    (optimal score - learned score), and episodes_to_near (first episode where
    the moving-average return reaches `near` x the optimal policy's return,
    or None). 'optimum' holds the offline policy's score and return.
    """
    _, pi_opt, _ = value_iteration(mdp)
    opt_score = mean(evaluate_policy(mdp, pi_opt, seed=s + 1000) for s in seeds)
    opt_return = opt_score * steps
    out = {"optimum": dict(score=opt_score, episode_return=opt_return)}
    for strategy in ("epsilon_greedy", "optimistic"):
        runs = []
        for seed in seeds:
            _, pi, curve = train_q_learning(mdp, episodes=episodes, steps=steps, seed=seed,
                                            strategy=strategy)
            score = evaluate_policy(mdp, pi, seed=seed + 1000)
            agree = sum(pi[s] == pi_opt[s] for s in mdp.states) / len(mdp.states)
            reach = None
            for k in range(window, len(curve) + 1):
                if mean(curve[k - window:k]) >= near * opt_return:
                    reach = k
                    break
            runs.append(dict(seed=seed, curve=curve, score=score, agreement=agree,
                             value_gap=opt_score - score, episodes_to_near=reach))
        out[strategy] = runs
    return out


# =========================================================== sensitivity
def sensitivity(base_kwargs=None, gammas=(0.5, 0.7, 0.8, 0.9, 0.92, 0.95, 0.99),
                move_costs=(0.0, 0.35, 1.0, 2.0, 4.0), high_probs=(0.35, 0.55, 0.75, 0.95)):
    """How many states' optimal action changes, and how often the optimum
    moves an ambulance, as one parameter varies (others at their defaults)."""
    base_kwargs = dict(base_kwargs or {})
    _, base_pi, _ = value_iteration(DemandStagingMDP(**base_kwargs))
    rows = []

    def run(param, value, kwargs):
        m = DemandStagingMDP(**kwargs)
        _, pi, it = value_iteration(m)
        rows.append(dict(parameter=param, value=value, vi_iterations=it,
                         states_changed=sum(pi[s] != base_pi[s] for s in m.states),
                         share_moving=round(sum(pi[s] != (-1, -1) for s in m.states) / len(m.states), 3),
                         n_states=len(m.states)))
    for g in gammas:
        run("gamma", g, {**base_kwargs, "gamma": g})
    for c in move_costs:
        run("move_cost", c, {**base_kwargs, "move_cost": c})
    for p in high_probs:
        lo = base_kwargs.get("incident_probability", (.25, .55))[0]
        run("p_call_high_demand", p, {**base_kwargs, "incident_probability": (lo, p)})
    return rows


# =========================================================== VPI sweep
def evidence_cases():
    """Every combination of the observable evidence, with its probability."""
    return [dict(CallerPanic=c, TrafficSensorSpike=t, Weather=w)
            for c, t, w in itertools.product(("low", "high"), ("no", "yes"), ("clear", "bad"))]


def vpi_cost_sweep(bn, costs: Sequence[float], utilities=None):
    """For each evidence case: EVPI (the delay cost at which the decision
    flips) and its probability; for each cost: probability that a random
    call is worth the drone."""
    utilities = utilities or DEFAULT_UTILITIES
    cases = []
    for ev in evidence_cases():
        r = value_of_perfect_information(bn, ev, 0.0, utilities)
        p_ev = 1.0
        # P(evidence) by chaining the network's own inference
        seen = {}
        for name in ("Weather", "CallerPanic", "TrafficSensorSpike"):
            p_ev *= variable_elimination(bn, name, dict(seen))[ev[name]]
            seen[name] = ev[name]
        cases.append(dict(evidence=ev, probability=p_ev, evpi=r["evpi"],
                          decision_now=r["current_decision"]))
    curve = [dict(cost=c, p_observe_first=sum(x["probability"] for x in cases if x["evpi"] > c))
             for c in costs]
    return cases, curve
