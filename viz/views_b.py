"""Visualization views for Partner B's components (added during integration;
Partner B should review). Same interface as viz/views.py:
reset(**params), step() -> bool, draw(fig, box), status().

  MDPView   Value Iteration sweep by sweep: values and policy converge,
            compared with Policy Iteration's answer
  RLView    Q-learning training revealed 20 episodes at a time, against the
            offline optimum, with policy agreement at checkpoints
  BNView    one call's evidence arrives piece by piece; Variable Elimination
            updates P(Severity); VPI decides drone vs dispatch
"""
from __future__ import annotations

import math
import random
from statistics import mean

from matplotlib.patches import FancyBboxPatch

from dispatch.city import generate_city
from dispatch.partner_b_adapter import zone_rates
from person_b.algorithms import (
    build_dispatch_network, dispatch_decision, evaluate_policy, policy_iteration,
    train_q_learning, value_iteration, value_of_perfect_information, variable_elimination,
)
from person_b.extensions import DemandStagingMDP, action_name

from .views import side_text

BLUE, ORANGE, GREEN, GRAY, RED = "#5b8def", "#e0703a", "#3c9a5f", "#9e9e9e", "#c94040"
ZONE = "ABC"


def pretty_action(a):
    return "stay" if a == (-1, -1) else f"{ZONE[a[0]]}→{ZONE[a[1]]}"


# ============================================================ MDP
class MDPView:
    name = "MDP"

    def reset(self, gamma=0.92, move_cost=0.35, **_):
        self.gamma, self.move_cost = float(gamma), float(move_cost)
        self.mdp = DemandStagingMDP(fleet=5, rates=zone_rates(generate_city("medium")),
                                    gamma=self.gamma, move_cost=self.move_cost)
        _, self.pi_final, self.pi_iters = policy_iteration(self.mdp)
        # Value Iteration, keeping a snapshot of V after every sweep
        m = self.mdp
        V = {s: 0.0 for s in m.states}
        self.snaps = [dict(V)]
        for _ in range(5000):
            new = {s: max(m.reward(s, a) + m.gamma * sum(p * V[n] for n, p in m.transitions(s, a))
                          for a in m.actions(s)) for s in m.states}
            delta = max(abs(new[s] - V[s]) for s in m.states)
            V = new
            self.snaps.append(dict(V))
            if delta < 1e-8:
                break
        # show sweeps 0,1,2,3,5,8,... then the last one
        ks, k = [0, 1, 2, 3], 3
        while k < len(self.snaps) - 1:
            k = max(k + 1, int(k * 1.5))
            ks.append(min(k, len(self.snaps) - 1))
        self.frames = sorted(set(ks))
        self.i = 0

    def _greedy(self, V):
        m = self.mdp
        return {s: max(m.actions(s), key=lambda a: m.reward(s, a) + m.gamma * sum(
            p * V[n] for n, p in m.transitions(s, a))) for s in m.states}

    def step(self):
        if self.i >= len(self.frames) - 1:
            return False
        self.i += 1
        return True

    def draw(self, fig, box):
        x0, y0, w, h = box
        ax = fig.add_axes([x0, y0, w * 0.62, h])
        info = fig.add_axes([x0 + w * 0.65, y0, w * 0.35, h])
        k = self.frames[self.i]
        V = self.snaps[k]
        pi = self._greedy(V)
        counts = sorted({s[:-1] for s in self.mdp.states})
        vals = [V[s] for s in self.mdp.states]
        lo, hi = min(V.values()), max(V.values())      # colours scaled to this sweep
        import matplotlib
        cmap = matplotlib.colormaps["Blues"]
        for r, c in enumerate(counts):
            for col, d in enumerate(("low", "high")):
                s = c + (d,)
                frac = 0 if hi == lo else (V[s] - lo) / (hi - lo)
                frac = min(max(frac, 0), 1)
                ax.add_patch(FancyBboxPatch((col * 1.05, -r - 0.9), 1.0, 0.8, boxstyle="round,pad=0.01",
                                            fc=cmap(0.15 + 0.7 * frac), ec="#ccc"))
                agree = pi[s] == self.pi_final[s]
                ax.text(col * 1.05 + 0.5, -r - 0.5, f"{V[s]:.1f}  {pretty_action(pi[s])}",
                        ha="center", va="center", fontsize=6.6,
                        color="black" if agree else RED, weight="normal" if agree else "bold")
            ax.text(-0.08, -r - 0.5, f"A{c[0]} B{c[1]} C{c[2]}", ha="right", va="center", fontsize=6.6)
        ax.text(0.5, 0.25, "low demand", ha="center", fontsize=8.5)
        ax.text(1.55, 0.25, "high demand", ha="center", fontsize=8.5)
        ax.set_xlim(-0.75, 2.15)
        ax.set_ylim(-len(counts) - 0.2, 0.6)
        ax.axis("off")
        agree = sum(pi[s] == self.pi_final[s] for s in self.mdp.states)
        delta = (max(abs(V[s] - self.snaps[k - 1][s]) for s in self.mdp.states) if k else float("nan"))
        lines = [f"Value Iteration, sweep {k} of {len(self.snaps) - 1}",
                 f"largest value change this sweep: {delta:.2e}" if k else "start: all values 0",
                 f"greedy policy matches Policy Iteration: {agree}/{len(self.mdp.states)} states",
                 f"Policy Iteration converged in {self.pi_iters} iterations",
                 "",
                 f"gamma = {self.gamma:.2f}   move cost = {self.move_cost:g}",
                 f"{len(self.mdp.states)} states = 21 ways to place 5 idle units",
                 "  in zones A, B, C  x  demand low / high",
                 "zone call shares: " + ", ".join(f"{ZONE[i]} {p:.0%}" for i, p in enumerate(self.mdp.rates)),
                 "",
                 "Each cell: value V(s) and best action.",
                 "Red = differs from the final optimal policy.",
                 "Darker blue = higher value."]
        side_text(info, lines, "Staging MDP")

    def status(self):
        return f"MDP: frame {self.i + 1}/{len(self.frames)}"


# ============================================================ RL
class RLView:
    name = "Q-learning"
    CHUNK, EPISODES = 20, 800

    def reset(self, strategy="epsilon_greedy", seed=1, **_):
        self.strategy = strategy
        self.seed = int(seed)
        self.mdp = DemandStagingMDP(fleet=5, rates=zone_rates(generate_city("medium")))
        _, self.pi_opt, _ = value_iteration(self.mdp)
        self.opt = evaluate_policy(self.mdp, self.pi_opt, seed=self.seed + 1000) * 40
        _, _, self.curve = train_q_learning(self.mdp, episodes=self.EPISODES, seed=self.seed,
                                            strategy=strategy)
        # training is deterministic per seed, so training to k episodes gives
        # exactly the policy the full run had after k episodes
        self.checkpoints = {}
        for k in range(100, self.EPISODES + 1, 100):
            _, pi, _ = train_q_learning(self.mdp, episodes=k, seed=self.seed, strategy=strategy)
            self.checkpoints[k] = sum(pi[s] == self.pi_opt[s] for s in self.mdp.states) / len(self.mdp.states)
        self.k = 0

    def step(self):
        if self.k >= self.EPISODES:
            return False
        self.k = min(self.EPISODES, self.k + self.CHUNK)
        return True

    def draw(self, fig, box):
        x0, y0, w, h = box
        ax = fig.add_axes([x0 + 0.03, y0 + 0.08 * h, w * 0.55, 0.88 * h])
        ax2 = fig.add_axes([x0 + w * 0.66, y0 + 0.45 * h, w * 0.32, 0.5 * h])
        info = fig.add_axes([x0 + w * 0.66, y0, w * 0.32, 0.36 * h])
        shown = self.curve[:self.k]
        sm = [mean(shown[max(0, i - 19):i + 1]) for i in range(len(shown))]
        ax.plot(range(1, len(shown) + 1), shown, color=BLUE if self.strategy == "epsilon_greedy" else ORANGE,
                alpha=0.25, lw=0.8)
        ax.plot(range(1, len(sm) + 1), sm, color=BLUE if self.strategy == "epsilon_greedy" else ORANGE, lw=1.8)
        ax.axhline(self.opt, color="black", ls="--", lw=1)
        ax.text(5, self.opt + 3, f"offline optimum {self.opt:.0f}", fontsize=8)
        ax.set_xlim(0, self.EPISODES)
        ax.set_ylim(min(self.curve) - 10, max(max(self.curve), self.opt) + 15)
        ax.set_xlabel("training episode")
        ax.set_ylabel("return per episode (line = 20-episode average)")
        ax.set_title(f"Q-learning ({self.strategy.replace('_', '-')}, seed {self.seed}): "
                     f"{self.k} episodes", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ks = [k for k in self.checkpoints if k <= self.k]
        ax2.bar(ks, [self.checkpoints[k] for k in ks], width=60, color=GREEN)
        ax2.set_xlim(0, self.EPISODES + 50)
        ax2.set_ylim(0, 1)
        ax2.set_title("policy agreement with the optimum", fontsize=9)
        ax2.set_xlabel("episodes trained", fontsize=8)
        ax2.spines[["top", "right"]].set_visible(False)
        last = mean(shown[-20:]) if shown else float("nan")
        side_text(info, [f"last 20 episodes: {last:.0f} ({last / self.opt:.0%} of optimum)" if shown
                         else "press Step or Play to start training",
                         "The agent never reads the zone call",
                         "shares or transition probabilities:",
                         "it learns only from sampled steps."])

    def status(self):
        return f"Q-learning: episode {self.k}/{self.EPISODES}"


# ============================================================ Bayes net + VPI
NODES = {  # name: (x, y)
    "Weather": (0.15, 0.85), "HighwayPileup": (0.45, 0.85), "CriticalTrauma": (0.30, 0.5),
    "TrafficSensorSpike": (0.80, 0.70), "CallerPanic": (0.10, 0.15), "Severity": (0.55, 0.25),
    "NeedAdvanced": (0.85, 0.15)}


class BNView:
    name = "Bayes net"

    def reset(self, seed=1, drone_cost=2.0, query="Severity", **_):
        self.bn = build_dispatch_network()
        self.cost = float(drone_cost)
        self.query = query
        rng = random.Random(int(seed))
        world = {}
        for node in ("Weather", "HighwayPileup", "CriticalTrauma", "CallerPanic",
                     "TrafficSensorSpike", "Severity", "NeedAdvanced"):
            dist = self.bn.cpts[node][tuple(world[p] for p in self.bn.parents[node])]
            r, acc = rng.random(), 0.0
            for v, p in dist.items():
                acc += p
                if r <= acc:
                    world[node] = v
                    break
            else:
                world[node] = v
        self.world = world
        order = ["Weather", "CallerPanic", "TrafficSensorSpike"]
        self.stages = [{}]
        ev = {}
        for n in order:
            ev = {**ev, n: world[n]}
            self.stages.append(dict(ev))
        vpi = value_of_perfect_information(self.bn, ev, self.cost)
        self.vpi = vpi
        if vpi["delay_for_recon"]:
            self.stages.append({**ev, "CriticalTrauma": world["CriticalTrauma"]})
        self.i = 0

    def step(self):
        if self.i >= len(self.stages) - 1:
            return False
        self.i += 1
        return True

    def draw(self, fig, box):
        x0, y0, w, h = box
        net = fig.add_axes([x0, y0, w * 0.42, h])
        bars = fig.add_axes([x0 + w * 0.48, y0 + 0.55 * h, w * 0.22, 0.4 * h])
        info = fig.add_axes([x0 + w * 0.74, y0, w * 0.26, h])
        ev = self.stages[self.i]
        for child, parents in self.bn.parents.items():
            for p in parents:
                (x1, y1), (x2, y2) = NODES[p], NODES[child]
                net.annotate("", xy=(x2, y2), xytext=(x1, y1),
                             arrowprops=dict(arrowstyle="->", color="#999", lw=1, shrinkA=22, shrinkB=22))
        for n, (x, y) in NODES.items():
            observed = n in ev
            fc = "#dbe6fb" if observed else ("#eeeeee" if n == "CriticalTrauma" else "white")
            ec = BLUE if observed else (RED if n == self.query else "#999")
            net.add_patch(FancyBboxPatch((x - 0.11, y - 0.05), 0.22, 0.1, boxstyle="round,pad=0.01",
                                         fc=fc, ec=ec, lw=1.5))
            net.text(x, y + 0.012, n, ha="center", va="center", fontsize=7, weight="bold")
            sub = f"= {ev[n]}" if observed else ("hidden" if n == "CriticalTrauma" else "")
            net.text(x, y - 0.025, sub, ha="center", va="center", fontsize=6.5, color=BLUE if observed else "#888")
        net.set_xlim(-0.05, 1.0); net.set_ylim(0, 1); net.axis("off")
        net.set_title("Blue = observed evidence, red outline = query", fontsize=8.5)

        post = variable_elimination(self.bn, self.query, ev)
        keys = list(post)
        bars.bar(range(len(keys)), [post[k] for k in keys], color=[GREEN, ORANGE, RED][:len(keys)])
        bars.set_xticks(range(len(keys)), keys, fontsize=8)
        bars.set_ylim(0, 1)
        bars.set_title(f"P({self.query} | evidence)", fontsize=9)
        bars.spines[["top", "right"]].set_visible(False)

        d = dispatch_decision(self.bn, ev)
        lines = [f"Stage {self.i + 1}/{len(self.stages)}: "
                 + ("prior (no evidence)" if not ev else "observed " + list(ev)[-1]),
                 "",
                 "Expected utility now:",
                 f"  standard crew {d['utilities']['standard']:7.2f}",
                 f"  advanced crew {d['utilities']['advanced']:7.2f}",
                 f"  -> {d['decision']}",
                 ""]
        if self.i >= 3:
            v = self.vpi
            lines += [f"VPI(DroneRecon) = {v['evpi']:.3f}",
                      f"delay cost      = {self.cost:.2f}",
                      "-> " + ("OBSERVE FIRST (drone)" if v["delay_for_recon"] else "ACT NOW, no drone")]
            if self.i == 4:
                lines += ["", f"drone reports CriticalTrauma = {ev['CriticalTrauma']}"]
        lines += ["", f"(truth for this call: severity {self.world['Severity']},",
                  f" critical trauma {self.world['CriticalTrauma']})"]
        side_text(info, lines, "Decision")

    def status(self):
        return f"Bayes net: stage {self.i + 1}/{len(self.stages)}"
