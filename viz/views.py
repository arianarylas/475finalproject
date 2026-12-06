"""The four views of the live visualization (Partner A's components + the
integrated episode). Each view is driven by the real algorithms' traces:
nothing here is scripted separately from the code being demonstrated.

Every view has the same small interface:
    reset(**params)   rebuild from a seed and settings
    step() -> bool    advance one step; False when finished
    draw(fig, box)    draw the current state into the given figure region
    status() -> str   one line for the status bar
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional

from matplotlib.patches import Rectangle

from dispatch.city import generate_city
from dispatch.csp import EXTENDED_CONFIGS, Solver
from dispatch.dispatch_csp import build_csp, make_problem
from dispatch.games import DispatchGame, GameState, alphabeta_tree, minimax
from dispatch.search import EuclideanHeuristic, LandmarkHeuristic, astar, ucs
from dispatch.sim import Episode

BLUE, LIGHT, ORANGE, GREEN, RED, GRAY = "#5b8def", "#c9d8fa", "#e0703a", "#3c9a5f", "#c94040", "#9e9e9e"
SEV_COLOR = {1: "#f2c14e", 2: "#e0703a", 3: "#c94040"}


def draw_roads(ax, city, blocked=(), lw=1.0):
    for e in city.edges.values():
        a, b = city.nodes[e.u], city.nodes[e.v]
        bad = e.key in blocked
        ax.plot([a.x, b.x], [a.y, b.y], color=RED if bad else "#d9d9d9",
                lw=3 if bad else lw, zorder=1, ls="--" if bad else "-")


def frame(ax):
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def side_text(ax, lines: List[str], title: str = ""):
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace",
            fontsize=8.2, transform=ax.transAxes)


# ============================================================ 1. search
class SearchView:
    """UCS and A* side by side on the same trip, one expansion per step."""
    name = "Search"

    def reset(self, difficulty="hard", seed=1, heuristic="Landmark", weight=1.0, **_):
        self.city = generate_city(difficulty)
        rng = random.Random(seed)
        pairs = [tuple(rng.sample(list(self.city.nodes), 2)) for _ in range(12)]
        self.start, self.goal = max(pairs, key=lambda p: self.city.straight_line_km(*p))
        hf = (LandmarkHeuristic(self.city, 3, scale=weight) if heuristic == "Landmark"
              else EuclideanHeuristic(self.city, scale=weight))
        self.hname = f"A* {heuristic}" + (f" x{weight:.2f}" if abs(weight - 1) > 1e-9 else "")
        self.h = hf.for_goal(self.goal)
        self.runs = [("UCS", ucs(self.city, self.start, self.goal, record_trace=True)),
                     (self.hname, astar(self.city, self.start, self.goal, hf, record_trace=True))]
        # cut each trace into per-expansion chunks
        self.chunks = []
        for _, r in self.runs:
            ch, cur = [], []
            for ev in r.trace:
                if ev[0] == "expand" and cur:
                    ch.append(cur); cur = []
                cur.append(ev)
            ch.append(cur)
            self.chunks.append(ch)
        self.k = 0
        self.selected: Optional[int] = None
        self.axes = []

    def n_steps(self):
        return max(len(c) for c in self.chunks)

    def step(self):
        if self.k >= self.n_steps():
            return False
        self.k += 1
        return True

    def _state(self, i):
        expanded, g, h, current = [], {}, {}, None
        for chunk in self.chunks[i][:self.k]:
            for ev, n, gv, hv in chunk:
                if ev == "expand":
                    expanded.append(n); current = n
                g.setdefault(n, gv); h.setdefault(n, hv)
                if ev == "generate":
                    g[n], h[n] = gv, hv
        exp = set(expanded)
        frontier = set(g) - exp
        done = self.k >= len(self.chunks[i])
        return exp, frontier, current, g, h, done

    def draw(self, fig, box):
        x0, y0, w, hgt = box
        self.axes = [fig.add_axes([x0, y0 + 0.30 * hgt, w * 0.49, 0.70 * hgt]),
                     fig.add_axes([x0 + w * 0.51, y0 + 0.30 * hgt, w * 0.49, 0.70 * hgt])]
        info = fig.add_axes([x0, y0, w, 0.27 * hgt])
        lines = []
        for i, (ax, (name, r)) in enumerate(zip(self.axes, self.runs)):
            exp, front, cur, g, h, done = self._state(i)
            draw_roads(ax, self.city)
            for n in self.city.nodes.values():
                c = BLUE if n.id in exp else LIGHT if n.id in front else "white"
                ax.scatter(n.x, n.y, s=36, color=c, edgecolor="#777", lw=0.6, zorder=3)
            if done and r.path:
                for u, v in zip(r.path, r.path[1:]):
                    a, b = self.city.nodes[u], self.city.nodes[v]
                    ax.plot([a.x, b.x], [a.y, b.y], color=ORANGE, lw=3, zorder=2)
            if cur is not None:
                n = self.city.nodes[cur]
                ax.scatter(n.x, n.y, s=150, facecolor="none", edgecolor=ORANGE, lw=2, zorder=4)
            for nid, lab in ((self.start, "S"), (self.goal, "G")):
                n = self.city.nodes[nid]
                ax.scatter(n.x, n.y, s=160, marker="*", color="black", zorder=5)
                ax.annotate(lab, (n.x, n.y), xytext=(5, 5), textcoords="offset points", fontsize=9)
            if self.selected is not None:
                n = self.city.nodes[self.selected]
                ax.scatter(n.x, n.y, s=260, facecolor="none", edgecolor=GREEN, lw=2, zorder=4)
            status = f"cost {r.cost:.2f} min" if done else "searching"
            ax.set_title(f"{name}: {len(exp)} expanded, {len(front)} on frontier, {status}", fontsize=9.5)
            frame(ax)
            sel = self.selected if self.selected is not None else cur
            if sel is not None and sel in g:
                gv = g[sel]
                hv = 0.0 if name == "UCS" else self.h(sel)
                lines.append(f"{name:<22} node {sel:>2}: g = {gv:6.2f}   h = {hv:6.2f}   f = g + h = {gv + hv:6.2f}")
            else:
                lines.append(f"{name:<22} node {sel}: not reached yet")
        u, a = self.runs[0][1], self.runs[1][1]
        lines.append("")
        lines.append(f"Final: UCS {u.expanded} expanded, {self.hname} {a.expanded} expanded "
                     f"({1 - a.expanded / max(1, u.expanded):.0%} fewer).  "
                     f"Costs {u.cost:.2f} vs {a.cost:.2f} -> "
                     + ("same optimal cost" if abs(u.cost - a.cost) < 1e-9 else "A* NOT optimal (inflated h)"))
        lines.append("Blue = expanded   light = frontier   orange ring = node just expanded   "
                     "green ring = selected (click a node)")
        side_text(info, lines)

    def click(self, ax, x, y):
        if ax in self.axes:
            self.selected = min(self.city.nodes.values(), key=lambda n: (n.x - x) ** 2 + (n.y - y) ** 2).id

    def status(self):
        return f"Search: step {self.k}/{self.n_steps()}  start {self.start} -> goal {self.goal}"


# ============================================================ 2. CSP
SOLVERS = {c.name: c for c in EXTENDED_CONFIGS}


class CSPView:
    """Assignment of ambulance, paramedic and hospital, one solver event per step."""
    name = "CSP"

    def reset(self, seed=0, solver="MRV + AC-3", incidents=6, **_):
        import dataclasses
        self.city = generate_city("medium")
        self.n = int(incidents)
        self.problem = make_problem(self.city, self.n, 1000 * self.n + int(seed))
        self.csp = build_csp(self.problem)
        cfg = dataclasses.replace(SOLVERS[solver], max_assignments=3000)
        self.solver_name = solver
        self.result = Solver(self.csp, cfg, record_trace=True).solve()
        # a solver with no inference records "infer" steps that change nothing: hide them
        self.trace = [e for e in self.result.trace if cfg.inference or e[0] != "infer"]
        self.k = 0
        self.assignment: Dict = {}
        self.sizes = {v: len(d) for v, d in self.csp.domains.items()}
        self.last = None
        self.counts = dict(assign=0, backtrack=0)

    def step(self):
        if self.k >= len(self.trace):
            return False
        ev, var, val, sizes = self.trace[self.k]
        self.k += 1
        self.last = (ev, var, val)
        if ev == "assign":
            self.assignment[var] = val
            self.counts["assign"] += 1
            self.sizes = dict(sizes)
        elif ev in ("infer", "wipeout"):
            self.sizes = dict(sizes)
        elif ev == "backtrack":
            self.assignment.pop(var, None)
            self.counts["backtrack"] += 1
            self.sizes = dict(sizes)
        return True

    def draw(self, fig, box):
        x0, y0, w, h = box
        axm = fig.add_axes([x0, y0 + 0.08 * h, w * 0.42, 0.9 * h])
        axb = fig.add_axes([x0 + w * 0.52, y0 + 0.08 * h, w * 0.47, 0.88 * h])
        p, city = self.problem, self.city
        draw_roads(axm, city)
        hosp = {hh.id: hh.node for hh in city.hospitals}
        for hid, node in hosp.items():
            n = city.nodes[node]
            axm.scatter(n.x, n.y, marker="s", s=90, color=GREEN, zorder=3)
            axm.annotate(f"{hid} ({p.beds[hid]} beds)", (n.x, n.y), xytext=(5, -10),
                         textcoords="offset points", fontsize=7, color=GREEN)
        amb = {a.id: a for a in p.ambulances}
        for a in p.ambulances:
            n = city.nodes[a.location]
            axm.scatter(n.x, n.y, marker="^", s=60, color=BLUE, zorder=3)
            axm.annotate(a.id, (n.x, n.y), xytext=(4, 3), textcoords="offset points", fontsize=7, color=BLUE)
        for inc in p.incidents:
            n = city.nodes[inc.location]
            axm.scatter(n.x, n.y, marker="X", s=90, color=SEV_COLOR[inc.reported_severity], zorder=4)
            axm.annotate(f"{inc.id} s{inc.reported_severity}", (n.x, n.y), xytext=(4, 3),
                         textcoords="offset points", fontsize=7)
            v = self.assignment.get(("veh", inc.id))
            if v:
                a = city.nodes[amb[v].location]
                axm.plot([a.x, n.x], [a.y, n.y], color=BLUE, lw=1.6, zorder=2)
            hv = self.assignment.get(("hosp", inc.id))
            if hv:
                hn = city.nodes[hosp[hv]]
                axm.plot([n.x, hn.x], [n.y, hn.y], color=GREEN, lw=1.2, ls=":", zorder=2)
        frame(axm)
        axm.set_title("Calls (X, colour = severity), ambulances (▲), hospitals (■)", fontsize=9)

        vars_ = self.csp.variables
        maxd = max(len(d) for d in self.csp.domains.values()) or 1
        for i, v in enumerate(vars_):
            y = len(vars_) - 1 - i
            size = self.sizes.get(v, 0)
            assigned = v in self.assignment
            hit = self.last and self.last[1] == v
            col = GREEN if assigned else (RED if size == 0 else BLUE)
            if hit and self.last[0] == "backtrack":
                col = RED
            axb.add_patch(Rectangle((0, y - 0.35), size, 0.7, color=col, alpha=0.85))
            axb.add_patch(Rectangle((0, y - 0.35), len(self.csp.domains[v]), 0.7,
                                    fill=False, ec="#bbb", lw=0.8))
            lab = f"= {self.assignment[v]}" if assigned else f"{size} left"
            axb.text(maxd + 0.3, y, lab, va="center", fontsize=7.5,
                     color=RED if hit and self.last[0] == "backtrack" else "black")
        axb.set_yticks(range(len(vars_)), [f"{k} {i}" for k, i in reversed(vars_)], fontsize=7.5)
        axb.set_xlim(0, maxd + 3)
        axb.set_ylim(-0.8, len(vars_) - 0.2)
        axb.spines[["top", "right"]].set_visible(False)
        axb.set_xlabel("values left in domain (outline = starting size)", fontsize=8)
        ev = self.last[0] if self.last else "start"
        desc = {"assign": "assign", "infer": "inference", "wipeout": "inference emptied a domain",
                "backtrack": "BACKTRACK", "start": "ready"}[ev]
        what = f"{desc}: {self.last[1][0]} {self.last[1][1]} = {self.last[2]}" if self.last else desc
        axb.set_title(f"{self.solver_name} | {what}\nassignments {self.counts['assign']}  "
                      f"backtracks {self.counts['backtrack']}  (final: {self.result.status}, "
                      f"{self.result.assignments} assignments, {self.result.backtracks} backtracks)",
                      fontsize=8.5, loc="left")

    def status(self):
        return f"CSP: event {self.k}/{len(self.trace)}  {self.n} incidents"


# ============================================================ 3. game tree
class GameView:
    """Alpha-beta over one dispatch decision against a road blocker, nodes
    revealed in the order the algorithm visits them."""
    name = "Game tree"

    def reset(self, seed=1, ordered="on", ambulances=2, difficulty="medium", **_):
        self.city = generate_city(difficulty)
        self.g = DispatchGame(self.city, corridor_k=3, seed=7)
        rng = random.Random(seed)
        nodes = list(self.city.nodes)
        idle = tuple((f"A{k + 1}", n) for k, n in enumerate(rng.sample(nodes, int(ambulances))))
        waiting = tuple((f"I{k + 1}", n, s) for k, (n, s) in
                        enumerate(zip(rng.sample(nodes, 2), (3, rng.choice((1, 2))))))
        self.s = GameState(idle, waiting)
        self.ordered = ordered == "on"
        self.tree = alphabeta_tree(self.g, self.s, 2, ordered=self.ordered)
        self.minimax_value, _ = minimax(self.g, self.s, 2)
        self.t = -1
        self.last_t = max(self._all_orders())

    def _all_orders(self):
        out = []

        def walk(n):
            out.append(n["order"])
            if "done" in n:
                out.append(n["done"])
            for c in n["children"]:
                walk(c)
        walk(self.tree)
        return out

    def step(self):
        if self.t >= self.last_t:
            return False
        self.t += 1
        return True

    def draw(self, fig, box):
        x0, y0, w, h = box
        ax = fig.add_axes([x0, y0 + 0.16 * h, w, 0.84 * h])
        info = fig.add_axes([x0, y0, w, 0.14 * h])
        leaves = sum(max(1, len(c["children"])) for c in self.tree["children"])
        x = 0.0
        mins = []
        visited = 1 if self.t >= 0 else 0
        for mn in self.tree["children"]:
            kids, xs = mn["children"], []
            for c in kids:
                seen = c["order"] <= self.t
                xs.append(x)
                if c["pruned"]:
                    if seen:
                        ax.plot([x], [0], "o", ms=10, color="white", mec="#ccc", zorder=3)
                        ax.text(x, -0.2, "pruned", ha="center", fontsize=7, color="#aaa")
                elif seen:
                    visited += 1
                    ax.plot([x], [0], "o", ms=10, color="#e8eefc", mec=BLUE, mew=1.3, zorder=3)
                    ax.text(x, -0.2, f"{c['value']:.0f}", ha="center", fontsize=8)
                ax.text(x, -0.38, c["move"].replace("block ", "x"), ha="center", va="top",
                        rotation=90, fontsize=6.5, color="#555" if seen else "#ddd")
                x += 1
            mx = sum(xs) / len(xs) if xs else x
            mins.append((mx, mn, xs))
            x += 0.7
        rx = sum(m for m, _, _ in mins) / len(mins)
        for mx, mn, xs in mins:
            seen = mn["order"] <= self.t
            if mn["pruned"]:
                col, ls = "#ccc", "--"
            else:
                col, ls = ("#888", "-") if seen else ("#eee", "-")
            ax.plot([rx, mx], [2, 1], color=col, ls=ls, lw=1)
            for xx, c in zip(xs, mn["children"]):
                cs = c["order"] <= self.t
                ax.plot([mx, xx], [1, 0], color=("#ccc" if c["pruned"] else "#888") if cs else "#eee",
                        ls="--" if c["pruned"] else "-", lw=1, zorder=1)
            if seen and not mn["pruned"]:
                visited += 1
                finished = mn.get("done", 1e9) <= self.t
                ax.plot([mx], [1], "v", ms=16, color="#fde2d4", mec=ORANGE, mew=1.4, zorder=3)
                txt = (f"{mn['value']:.0f}\nα={mn['alpha']:.0f} β={mn['beta']:.0f}" if finished
                       else f"...\nα={mn['alpha_in']:.0f} β={mn['beta_in']:.0f}").replace("inf", "∞")
                ax.text(mx + 0.25, 1.1, txt, fontsize=7.5)
            ax.text(mx - 0.2, 1.1, mn["move"], fontsize=7.5, ha="right",
                    color=ORANGE if seen else "#ddd")
        root_done = self.tree["done"] <= self.t
        ax.plot([rx], [2], "^", ms=18, color="#dff0e3", mec=GREEN, mew=1.5, zorder=3)
        ax.text(rx + 0.4, 2.05, f"MAX (dispatcher) = {self.tree['value']:.0f}" if root_done
                else "MAX (dispatcher) = ...", fontsize=9)
        ax.set_xlim(-0.8, max(x, 4))
        ax.set_ylim(-1.4, 2.4)
        ax.axis("off")
        total = 1 + len(self.tree["children"]) + leaves
        lines = [f"Move ordering {'ON' if self.ordered else 'OFF'}   visited {visited} of {total} nodes   "
                 f"alpha-beta value {self.tree['value']:.0f}   plain minimax value {self.minimax_value:.0f}"
                 + ("   (identical)" if abs(self.tree['value'] - self.minimax_value) < 1e-9 else ""),
                 f"State: ambulances {[a for a, _ in self.s.idle]}, calls "
                 f"{[(i, 'sev ' + str(sv)) for i, _, sv in self.s.waiting]};  MIN blocks one of the corridors "
                 f"{self.g.corridors}.  Leaf = −(severity-weighted response minutes)."]
        side_text(info, lines)

    def status(self):
        return f"Game tree: step {self.t + 1}/{self.last_t + 1}"


# ============================================================ 4. episode
class EpisodeView:
    """The integrated agent, one 5-minute turn per step."""
    name = "Episode"

    def reset(self, difficulty="medium", seed=None, agent="Full agent", **_):
        from dispatch.partner_b_adapter import make_agent
        plug = make_agent("full", "vi") if agent == "Full agent" else make_agent("baseline")
        self.ep = Episode(difficulty, None if seed in (None, "") else int(seed), **plug)
        self.t = 0
        self.rec = None

    def step(self):
        if self.t >= self.ep.steps:
            return False
        self.rec = self.ep.step(self.t)
        self.t += 1
        return True

    def draw(self, fig, box):
        x0, y0, w, h = box
        ax = fig.add_axes([x0, y0, w * 0.50, h])
        side = fig.add_axes([x0 + w * 0.53, y0, w * 0.47, h])
        ep, city = self.ep, self.ep.city
        draw_roads(ax, city, blocked=city.blocked)
        for hs in ep.game.hotspots:
            n = city.nodes[hs]
            ax.scatter(n.x, n.y, s=420, color="#fde2d4", zorder=1.5)
        for hh in city.hospitals:
            n = city.nodes[hh.node]
            ax.scatter(n.x, n.y, marker="s", s=90, color=GREEN, zorder=3)
            ax.annotate(f"{hh.id}: {ep.state.hospital_beds[hh.id]} beds", (n.x, n.y), xytext=(5, -10),
                        textcoords="offset points", fontsize=7, color=GREEN)
        for st in city.stations:
            n = city.nodes[st.node]
            ax.scatter(n.x, n.y, marker="P", s=80, color="#555", zorder=3)
        for c in ep.calls.values():
            if c.inc.status in ("waiting", "assigned"):
                n = city.nodes[c.inc.location]
                sev = c.plan_severity or c.inc.reported_severity
                ax.scatter(n.x, n.y, marker="X", s=100, color=SEV_COLOR[sev], zorder=4,
                           edgecolor="black" if c.drone_pending else "none")
                ax.annotate(c.inc.id, (n.x, n.y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        col = {"idle": BLUE, "repositioning": "#8fb0f2", "to_scene": RED, "on_scene": ORANGE,
               "to_hospital": GREEN}
        for a in ep.state.ambulances:
            n = city.nodes[a.location]
            if a.id in ep.trips:
                tr = ep.trips[a.id]
                pts = [city.nodes[p] for p in tr.path[tr.pos:]]
                ax.plot([p.x for p in pts], [p.y for p in pts], color=col[a.status], lw=1.3,
                        alpha=0.7, zorder=2)
            ax.scatter(n.x, n.y, marker="^", s=80, color=col[a.status], edgecolor="black", lw=0.5, zorder=5)
            ax.annotate(a.id, (n.x, n.y), xytext=(4, -9), textcoords="offset points", fontsize=7)
        frame(ax)
        ax.set_title(f"{ep.difficulty} seed {ep.seed} | turn {self.t}/{ep.steps} "
                     f"(minute {self.t * 5}) | demand {ep.state.demand_level} | {ep.weather}", fontsize=9)
        side_text(side, self.narrate(), "What each module did this turn")

    def narrate(self) -> List[str]:
        r = self.rec
        if r is None:
            return ["Press Step or Play to run the first turn.",
                    "",
                    "Ambulance colours: blue idle, light blue repositioning,",
                    "red to scene, orange on scene, green to hospital.",
                    "X = call (colour = planned severity; black edge = waiting for drone).",
                    "Pink circle = accident hotspot. Red dashed road = blocked."]
        L = [f"0 World    new calls: {', '.join(r['new_calls']) or 'none'}"]
        if r["beliefs"]:
            b = "; ".join(f"{k} P(s3)={v.get(3, v.get('3', 0)):.2f}" for k, v in list(r["beliefs"].items())[:3])
            L.append(f"1 Beliefs  [{getattr(self.ep.beliefs, 'name', '?')}] {b}")
        else:
            L.append("1 Beliefs  no waiting calls")
        if r["info_decisions"]:
            L.append(f"2 VPI      [{getattr(self.ep.info, 'name', '?')}] "
                     + ", ".join(f"{k}: {v}" for k, v in list(r["info_decisions"].items())[:3]))
        gm = r.get("game")
        if gm:
            L.append(f"3 Game     {gm['mode']} depth {gm['depth']}: {gm['root_moves']} first moves, "
                     f"{gm['nodes']} nodes, {gm['pruned_branches']} branches pruned")
            L.append(f"           best first move: {gm['best_first_move']}")
        csp = r.get("csp")
        if csp:
            for tr in csp["tries"]:
                L.append(f"4 CSP      {tr['calls']} calls: {tr['status']}, {tr['assignments']} assignments, "
                         f"{tr['backtracks']} backtracks")
            if csp["dropped"]:
                L.append(f"           waits until next turn: {', '.join(csp['dropped'])}")
        for a in r.get("assignments", []):
            L.append(f"           {a['call']} <- {a['ambulance']} + {a['paramedic']} ({a['certification']}) "
                     f"-> {a['hospital']}")
        for s in r.get("search", []):
            L.append(f"5 A*       {s['ambulance']} {s['purpose']}: {s['minutes']} min, "
                     f"{s['expanded']} expanded")
        if r.get("staging"):
            L.append(f"6 Staging  [{getattr(self.ep.staging, 'name', '?')}] "
                     + ", ".join(f"{m['ambulance']} {m['from_zone']}->{m['to_zone']}" for m in r["staging"]))
        L.append(f"           staging state (idle A,B,C | demand): {r['staging_state']}")
        L.append(f"7 World    road blocked: {r['blocked'] or 'none'}")
        for e in r["events"]:
            if e["event"] == "reached":
                L.append(f"           {e['call']} reached in {e['response_min']} min "
                         f"(true sev {e['true_severity']}){'  LOST' if e['lost'] else ''}")
            elif e["event"] == "delivered":
                L.append(f"           {e['call']} delivered to {e['hospital']}")
            elif e["event"] == "reroute":
                L.append(f"           {e['ambulance']} rerouted around the block")
        s = self.ep.summary()
        L += ["", f"So far: {s['calls']} calls, {s['reached']} reached, mean response "
                  f"{s['mean_response_min']} min, severity-3 lost {s['severity3_lost']}"]
        return L[:34]

    def status(self):
        return f"Episode: turn {self.t}/{self.ep.steps}"
