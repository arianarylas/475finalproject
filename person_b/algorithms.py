"""Person B starter: ambulance-staging MDP, Q-learning, Bayesian inference and VPI.
Run from this folder with: python main_person_b.py

NOTE: retyped from Partner B's PDF printout (person_b_code_files.pdf) because
the original .py files were not available. Logic is unchanged; compare with
the originals when they arrive.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product
import random

# ------------------------------ MDP -----------------------------------------
State = tuple[int, ...]
Action = tuple[int, int]  # (source, destination); (-1,-1) = stay


class AmbulanceMDP:
    def __init__(self, fleet=6, rates=(.30, .25, .25, .20), gamma=.92,
                 incident_probability=.35, move_cost=.35):
        if abs(sum(rates) - 1) > 1e-9:
            raise ValueError("Zone arrival rates must sum to 1")
        self.fleet, self.rates, self.gamma = fleet, tuple(rates), gamma
        self.incident_probability, self.move_cost = incident_probability, move_cost
        self.states = self._states(len(rates), fleet)
        self.valid = set(self.states)

    @staticmethod
    def _states(zones, fleet):
        out = []

        def rec(prefix, remaining, slots):
            if slots == 1:
                out.append(tuple(prefix + [remaining]))
            else:
                for n in range(remaining + 1):
                    rec(prefix + [n], remaining - n, slots - 1)
        rec([], fleet, zones)
        return tuple(out)

    def actions(self, s):
        if s not in self.valid:
            raise ValueError(f"Invalid state {s}")
        return [(-1, -1)] + [(i, j) for i, n in enumerate(s) if n
                             for j in range(len(s)) if i != j]

    def move(self, s, a):
        if a == (-1, -1):
            return s
        i, j = a
        if i == j or s[i] == 0:
            raise ValueError(f"Invalid move {a} from {s}")
        t = list(s); t[i] -= 1; t[j] += 1
        return tuple(t)

    def transitions(self, s, a):
        moved = self.move(s, a)
        out = defaultdict(float)
        out[moved] += 1 - self.incident_probability
        # Incident occurs in a zone according to arrival-rate weights.
        # A dispatched ambulance may be temporarily unavailable for the next state.
        for z, pz in enumerate(self.rates):
            if moved[z] == 0 or z == 0:
                out[moved] += self.incident_probability * pz
            else:
                # Coarse one-step model: a dispatched unit returns to the
                # central depot (zone 0) by the end of the time step.
                returned = list(moved)
                returned[z] -= 1
                returned[0] += 1
                out[moved] += self.incident_probability * pz * .65
                out[tuple(returned)] += self.incident_probability * pz * .35
        total = sum(out.values())
        return [(s2, p / total) for s2, p in out.items()]

    def reward(self, s, a):
        moved = self.move(s, a)
        coverage = sum(p * (4.0 if moved[z] else -5.0)
                       for z, p in enumerate(self.rates))
        return coverage - (0 if a == (-1, -1) else self.move_cost)

    def step(self, s, a, rng):
        r = rng.random(); cumulative = 0
        ts = self.transitions(s, a)
        for nxt, p in ts:
            cumulative += p
            if r <= cumulative:
                return nxt, self.reward(s, a)
        return ts[-1][0], self.reward(s, a)


def value_iteration(mdp, tol=1e-8, max_iter=10000):
    V = {s: 0.0 for s in mdp.states}
    for it in range(1, max_iter + 1):
        new = {}
        for s in mdp.states:
            new[s] = max(mdp.reward(s, a) + mdp.gamma * sum(
                p * V[n] for n, p in mdp.transitions(s, a)) for a in mdp.actions(s))
        delta = max(abs(new[s] - V[s]) for s in mdp.states); V = new
        if delta < tol:
            break
    pi = {s: max(mdp.actions(s), key=lambda a: mdp.reward(s, a) + mdp.gamma * sum(
        p * V[n] for n, p in mdp.transitions(s, a))) for s in mdp.states}
    return V, pi, it


def policy_iteration(mdp, tol=1e-9, max_iter=1000):
    pi = {s: (-1, -1) for s in mdp.states}; V = {s: 0.0 for s in mdp.states}
    for it in range(1, max_iter + 1):
        for _ in range(10000):
            new = {s: mdp.reward(s, pi[s]) + mdp.gamma * sum(
                p * V[n] for n, p in mdp.transitions(s, pi[s])) for s in mdp.states}
            delta = max(abs(new[s] - V[s]) for s in mdp.states); V = new
            if delta < tol:
                break
        stable = True
        for s in mdp.states:
            best = max(mdp.actions(s), key=lambda a: mdp.reward(s, a) + mdp.gamma * sum(
                p * V[n] for n, p in mdp.transitions(s, a)))
            if best != pi[s]:
                pi[s] = best; stable = False
        if stable:
            break
    return V, pi, it


# -------------------------- Q-Learning --------------------------------------
def train_q_learning(mdp, episodes=800, steps=40, alpha=.15, epsilon=1.0,
                     epsilon_min=.05, epsilon_decay=.995, seed=7,
                     strategy="epsilon_greedy"):
    """Agent learns from sampled transitions; arrival-rate table is not passed to it."""
    rng = random.Random(seed); Q = defaultdict(float); curve = []
    if strategy == "optimistic":
        for s in mdp.states:
            for a in mdp.actions(s):
                Q[(s, a)] = 3.0
    elif strategy != "epsilon_greedy":
        raise ValueError("strategy must be epsilon_greedy or optimistic")
    eps = epsilon
    for _ in range(episodes):
        s = rng.choice(mdp.states); total = 0.0
        for _ in range(steps):
            acts = mdp.actions(s)
            explore = eps if strategy == "epsilon_greedy" else max(.02, .15 * eps)
            if rng.random() < explore:
                a = rng.choice(acts)
            else:
                best = max(Q[(s, x)] for x in acts)
                a = rng.choice([x for x in acts if Q[(s, x)] == best])
            nxt, r = mdp.step(s, a, rng)
            target = r + mdp.gamma * max(Q[(nxt, x)] for x in mdp.actions(nxt))
            Q[(s, a)] += alpha * (target - Q[(s, a)])
            s = nxt; total += r
        curve.append(total); eps = max(epsilon_min, eps * epsilon_decay)
    policy = {s: max(mdp.actions(s), key=lambda a: Q[(s, a)]) for s in mdp.states}
    return Q, policy, curve


def evaluate_policy(mdp, policy, episodes=100, steps=40, seed=101):
    rng = random.Random(seed); scores = []
    for _ in range(episodes):
        s = rng.choice(mdp.states); total = 0
        for _ in range(steps):
            s, r = mdp.step(s, policy[s], rng); total += r
        scores.append(total / steps)
    return sum(scores) / len(scores)


def q_learning_multi_seed(mdp, seeds=(1, 2, 3, 4, 5), episodes=800):
    result = {}
    for strategy in ("epsilon_greedy", "optimistic"):
        result[strategy] = []
        for seed in seeds:
            _, pi, curve = train_q_learning(mdp, episodes=episodes, seed=seed, strategy=strategy)
            result[strategy].append({"seed": seed, "returns": curve,
                                     "score": evaluate_policy(mdp, pi, seed=seed + 1000)})
    return result


# ----------------------- Bayesian Network -----------------------------------
class BayesianNetwork:
    def __init__(self):
        self.domains = {}; self.parents = {}; self.cpts = {}

    def add(self, name, domain, parents, cpt):
        self.domains[name] = tuple(domain); self.parents[name] = tuple(parents); self.cpts[name] = cpt

    def joint(self, assignment):
        p = 1.0
        for node in self.parents:
            key = tuple(assignment[x] for x in self.parents[node])
            p *= self.cpts[node][key][assignment[node]]
        return p


def build_dispatch_network():
    """Seven-node synthetic model; CPT numbers are assumptions to document/justify."""
    b = BayesianNetwork()
    b.add("Weather", ("clear", "bad"), (), {(): {"clear": .75, "bad": .25}})
    b.add("HighwayPileup", ("no", "yes"), ("Weather",), {
        ("clear",): {"no": .94, "yes": .06}, ("bad",): {"no": .78, "yes": .22}})
    b.add("CriticalTrauma", ("no", "yes"), ("HighwayPileup",), {
        ("no",): {"no": .90, "yes": .10}, ("yes",): {"no": .48, "yes": .52}})
    b.add("CallerPanic", ("low", "high"), ("CriticalTrauma",), {
        ("no",): {"low": .78, "high": .22}, ("yes",): {"low": .20, "high": .80}})
    b.add("TrafficSensorSpike", ("no", "yes"), ("HighwayPileup",), {
        ("no",): {"no": .90, "yes": .10}, ("yes",): {"no": .15, "yes": .85}})
    b.add("Severity", ("low", "medium", "high"), ("CriticalTrauma", "HighwayPileup"), {
        ("no", "no"): {"low": .68, "medium": .27, "high": .05},
        ("no", "yes"): {"low": .18, "medium": .62, "high": .20},
        ("yes", "no"): {"low": .08, "medium": .32, "high": .60},
        ("yes", "yes"): {"low": .02, "medium": .18, "high": .80}})
    b.add("NeedAdvanced", ("no", "yes"), ("Severity",), {
        ("low",): {"no": .95, "yes": .05}, ("medium",): {"no": .60, "yes": .40},
        ("high",): {"no": .12, "yes": .88}})
    return b


def variable_elimination(bn, query, evidence=None, order=None):
    """Exact sum-product VE. Returns P(query | evidence)."""
    evidence = evidence or {}
    factors = []
    for node in bn.parents:
        scope = bn.parents[node] + (node,); table = {}
        parent_domains = [bn.domains[p] for p in bn.parents[node]]
        for pv in product(*parent_domains):
            dist = bn.cpts[node][tuple(pv)]
            for value, p in dist.items():
                table[tuple(pv) + (value,)] = p
        # Restrict factor by evidence
        ns = tuple(v for v in scope if v not in evidence); nt = {}
        for key, p in table.items():
            ass = dict(zip(scope, key))
            if all(ass[k] == v for k, v in evidence.items() if k in ass):
                nt[tuple(ass[k] for k in ns)] = p
        factors.append((ns, nt))
    hidden = [v for v in bn.domains if v != query and v not in evidence]
    for var in (order or hidden):
        selected = [f for f in factors if var in f[0]]
        factors = [f for f in factors if var not in f[0]]
        if not selected:
            continue
        scope, table = selected[0]
        for s2, t2 in selected[1:]:
            new_scope = tuple(dict.fromkeys(scope + s2)); new_table = {}
            for vals in product(*(bn.domains[x] for x in new_scope)):
                ass = dict(zip(new_scope, vals))
                new_table[vals] = table.get(tuple(ass[x] for x in scope), 0) * t2.get(
                    tuple(ass[x] for x in s2), 0)
            scope, table = new_scope, new_table
        idx = scope.index(var); new_scope = tuple(x for x in scope if x != var); new_table = {}
        for vals in product(*(bn.domains[x] for x in new_scope)):
            ass = dict(zip(new_scope, vals)); total = 0
            for value in bn.domains[var]:
                full = dict(ass); full[var] = value
                total += table.get(tuple(full[x] for x in scope), 0)
            new_table[vals] = total
        factors.append((new_scope, new_table))
    scope, table = factors[0]
    for s2, t2 in factors[1:]:
        new_scope = tuple(dict.fromkeys(scope + s2)); new_table = {}
        for vals in product(*(bn.domains[x] for x in new_scope)):
            ass = dict(zip(new_scope, vals))
            new_table[vals] = table.get(tuple(ass[x] for x in scope), 0) * t2.get(
                tuple(ass[x] for x in s2), 0)
        scope, table = new_scope, new_table
    for var in list(scope):
        if var != query:
            idx = scope.index(var); ns = tuple(x for x in scope if x != var); nt = {}
            for vals in product(*(bn.domains[x] for x in ns)):
                ass = dict(zip(ns, vals)); total = 0
                for value in bn.domains[var]:
                    full = dict(ass); full[var] = value
                    total += table.get(tuple(full[x] for x in scope), 0)
                nt[vals] = total
            scope, table = ns, nt
    raw = {v: table.get((v,), 0.0) for v in bn.domains[query]}
    z = sum(raw.values())
    if z <= 0:
        raise ValueError("Evidence has zero probability")
    return {v: p / z for v, p in raw.items()}


# -------------------- Dispatch utility and VPI ------------------------------
DEFAULT_UTILITIES = {
    "standard": {"low": 8, "medium": 2, "high": -18},
    "advanced": {"low": 3, "medium": 7, "high": 12},
}


def dispatch_decision(bn, evidence, utilities=None):
    utilities = utilities or DEFAULT_UTILITIES
    posterior = variable_elimination(bn, "Severity", evidence)
    values = {a: sum(posterior[s] * u[s] for s in posterior)
              for a, u in utilities.items()}
    return {"posterior": posterior, "utilities": values, "decision": max(values, key=values.get)}


def value_of_perfect_information(bn, evidence, delay_cost=2.0, utilities=None,
                                 hidden_variable="CriticalTrauma"):
    """EVPI upper bound: assume DroneRecon reveals hidden_variable perfectly."""
    utilities = utilities or DEFAULT_UTILITIES
    now = dispatch_decision(bn, evidence, utilities)
    current = max(now["utilities"].values())
    hidden_p = variable_elimination(bn, hidden_variable, evidence)
    with_info = 0.0
    for value, pv in hidden_p.items():
        post = variable_elimination(bn, "Severity", {**evidence, hidden_variable: value})
        with_info += pv * max(sum(post[s] * u[s] for s in post) for u in utilities.values())
    evpi = max(0.0, with_info - current); net = evpi - delay_cost
    return {"current_decision": now["decision"], "current_utility": current,
            "perfect_info_utility": with_info, "evpi": evpi, "delay_cost": delay_cost,
            "net_value_of_delay": net, "delay_for_recon": net > 0}


# ------------------------------ Demo -----------------------------------------
def main():
    mdp = AmbulanceMDP()
    _, vi, vi_n = value_iteration(mdp); _, pi, pi_n = policy_iteration(mdp)
    print("MDP states:", len(mdp.states), "VI iterations:", vi_n, "PI iterations:", pi_n)
    print("VI and PI policies agree:", all(vi[s] == pi[s] for s in mdp.states))
    print("Example state (2,2,1,1), action:", vi[(2, 2, 1, 1)])
    for strategy in ("epsilon_greedy", "optimistic"):
        _, policy, curve = train_q_learning(mdp, episodes=500, seed=11, strategy=strategy)
        print(strategy, "evaluation score:", round(evaluate_policy(mdp, policy), 3),
              "last-50 return:", round(sum(curve[-50:]) / 50, 2))
    bn = build_dispatch_network()
    evidence = {"CallerPanic": "high", "TrafficSensorSpike": "yes"}
    print("P(Severity | evidence):", variable_elimination(bn, "Severity", evidence))
    print("Dispatch:", dispatch_decision(bn, evidence))
    print("VPI:", value_of_perfect_information(bn, evidence, delay_cost=2.0))


if __name__ == "__main__":
    main()
