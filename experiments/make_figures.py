"""Day 7 figures for Partner A's components and the integrated runs.

Run from the project folder:  python -m experiments.make_figures

Every figure is drawn from the real algorithms' output (search traces, CSP
traces, a traced alpha-beta run, simulated episodes), not drawn by hand.

  results/fig_search_frontier.png   UCS vs A* (two heuristics) on one trip
  results/fig_csp_backtracks.png    search depth over time + domains shrinking
  results/fig_game_tree.png         alpha-beta tree with pruned branches grayed out
  results/fig_integrated.png        integrated runs on easy / medium / hard

(The node-expansion, CSP scaling and pruning-rate charts come from
experiments/run_search.py and experiments/run_csp_games.py.)
"""
from __future__ import annotations

import math
import os
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dispatch.city import generate_city
from dispatch.csp import MRV_AC3, PLAIN, Solver
from dispatch.dispatch_csp import build_csp, make_problem
from dispatch.games import DispatchGame, GameState, minimax, risk_neutral
from dispatch.schemas import SEEDS
from dispatch.search import EuclideanHeuristic, LandmarkHeuristic, astar, ucs
from dispatch.partner_b_adapter import make_agent
from dispatch.sim import Episode

OUT = "results"
GRAY, BLUE, ORANGE, GREEN, RED = "#9e9e9e", "#5b8def", "#e0703a", "#3c9a5f", "#c94040"

# Example cases (chosen as the clearest among seeded candidates; see README)
SEARCH_CASE = ("hard", 39, 16)        # map, start, goal
CSP_CASE = ("medium", 6, 6000)        # map, incidents, scenario seed
GAME_CASE_SEED = 7


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ======================================================== 1. search frontier
def fig_search_frontier():
    diff, start, goal = SEARCH_CASE
    city = generate_city(diff)
    runs = [("UCS", ucs(city, start, goal, record_trace=True)),
            ("A* Euclidean", astar(city, start, goal, EuclideanHeuristic(city), record_trace=True)),
            ("A* Landmark (3)", astar(city, start, goal, LandmarkHeuristic(city, 3), record_trace=True))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (name, r) in zip(axes, runs):
        expanded = {n for e, n, _, _ in r.trace if e == "expand"}
        generated = {n for e, n, _, _ in r.trace if e == "generate"}
        frontier = generated - expanded - {goal}
        for e in city.edges.values():
            a, b = city.nodes[e.u], city.nodes[e.v]
            ax.plot([a.x, b.x], [a.y, b.y], color="#dddddd", lw=1, zorder=1)
        for u, v in zip(r.path, r.path[1:]):
            a, b = city.nodes[u], city.nodes[v]
            ax.plot([a.x, b.x], [a.y, b.y], color=ORANGE, lw=3, zorder=2)
        for n in city.nodes.values():
            if n.id in expanded:
                c, s = BLUE, 46
            elif n.id in frontier:
                c, s = "#b9cdf7", 46
            else:
                c, s = "white", 26
            ax.scatter(n.x, n.y, s=s, color=c, edgecolor="#777", lw=0.6, zorder=3)
        for nid, lab in ((start, "start"), (goal, "goal")):
            n = city.nodes[nid]
            ax.scatter(n.x, n.y, s=140, marker="*", color="black", zorder=4)
            ax.annotate(lab, (n.x, n.y), xytext=(6, 6), textcoords="offset points", fontsize=8)
        ax.set_title(f"{name}: {r.expanded} expanded, cost {r.cost:.1f} min", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, mec="#777", label="expanded"),
               Line2D([], [], marker="o", ls="", color="#b9cdf7", mec="#777", label="frontier at the end"),
               Line2D([], [], color=ORANGE, lw=3, label="optimal route (same for all three)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Same optimal route; the landmark heuristic explores "
                 f"{1 - runs[2][1].expanded / runs[0][1].expanded:.0%} fewer intersections than UCS",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(f"{OUT}/fig_search_frontier.png", dpi=160)
    plt.close(fig)
    return {n: (r.expanded, round(r.cost, 2)) for n, r in runs}


# ======================================================== 2. CSP backtracking
def fig_csp():
    diff, n, seed = CSP_CASE
    city = generate_city(diff)
    csp = build_csp(make_problem(city, n, seed))
    out = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for cfg, color in ((PLAIN, GRAY), (MRV_AC3, ORANGE)):
        s = Solver(csp, cfg, record_trace=True)
        res = s.solve()
        depth, xs, ys, bt_x, bt_y = 0, [0], [0], [], []
        steps = [e for e in res.trace if e[0] in ("assign", "backtrack")]
        for k, (event, *_rest) in enumerate(steps, 1):
            depth += 1 if event == "assign" else -1
            xs.append(k); ys.append(depth)
            if event == "backtrack":
                bt_x.append(k); bt_y.append(depth)
        ax1.step(xs, ys, where="post", color=color, lw=1.4,
                 label=f"{cfg.name}: {res.assignments} assignments, {res.backtracks} backtracks")
        ax1.scatter(bt_x, bt_y, s=10, color=RED, zorder=3)
        out[cfg.name] = (res.status, res.assignments, res.backtracks)
        if cfg is MRV_AC3:
            trace = [e for e in res.trace if e[0] == "assign"]
    ax1.axhline(len(csp.variables), color="#bbb", ls="--", lw=1)
    ax1.text(1, len(csp.variables) + 0.3, "all variables assigned", fontsize=8, color="#888")
    ax1.scatter([], [], s=10, color=RED, label="backtrack")
    ax1.set_xlabel("Search step (assign or undo)")
    ax1.set_ylabel("Variables assigned")
    ax1.set_title("Plain backtracking keeps undoing; MRV + AC-3 never backtracks", fontsize=10)
    ax1.yaxis.get_major_locator().set_params(integer=True)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    clean(ax1)

    # Domains shrinking under MRV + AC-3: one row per variable, one column per step
    vars_ = csp.variables
    grid = []
    for _, var, val, sizes in trace:
        grid.append([sizes[v] for v in vars_])
    data = list(map(list, zip(*grid)))
    im = ax2.imshow(data, aspect="auto", cmap="Blues", vmin=0,
                    vmax=max(len(csp.domains[v]) for v in vars_))
    order = [v for _, v, _, _ in trace]
    for step, v in enumerate(order):
        ax2.scatter(step, vars_.index(v), s=14, color=ORANGE, zorder=3)
    ax2.set_yticks(range(len(vars_)), [f"{k} {i}" for k, i in vars_], fontsize=7)
    ax2.set_xticks(range(len(order)), range(1, len(order) + 1), fontsize=7)
    ax2.set_xlabel("Assignment number (orange dot = variable MRV picked)")
    ax2.set_title("MRV + AC-3: domain sizes shrink as values are assigned", fontsize=10)
    fig.colorbar(im, ax=ax2, label="values left in domain", fraction=0.04)
    fig.suptitle(f"One {n}-incident assignment problem (medium map, scenario {seed})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{OUT}/fig_csp_backtracks.png", dpi=160)
    plt.close(fig)
    return out


# ======================================================== 3. game tree
def traced_alphabeta(g, s, depth, alpha=-math.inf, beta=math.inf, ordered=True):
    """Alpha-beta that also returns the explored tree (for drawing)."""
    node = dict(max=s.max_to_move, children=[], pruned=False, alpha=alpha, beta=beta)
    if depth == 0 or g.is_terminal(s):
        node["value"] = risk_neutral(*g.estimate(s))
        return node
    if s.max_to_move:
        moves = g.ordered_dispatch(s) if ordered else g.dispatch_moves(s)
        best = -math.inf
        for k, m in enumerate(moves):
            child = traced_alphabeta(g, g.dispatch(s, m, False), depth - 1, alpha, beta, ordered)
            child["move"] = f"{m[0]}→{m[1]}"
            node["children"].append(child)
            best = max(best, child["value"])
            alpha = max(alpha, best)
            if alpha >= beta:
                node["children"] += [dict(move=f"{x[0]}→{x[1]}", pruned=True, children=[])
                                     for x in moves[k + 1:]]
                break
    else:
        moves = g.ordered_blocks(s) if ordered else g.block_moves(s)
        best = math.inf
        for k, e in enumerate(moves):
            child = traced_alphabeta(g, g.block(s, e), depth - 1, alpha, beta, ordered)
            child["move"] = f"block {e[0]}-{e[1]}"
            node["children"].append(child)
            best = min(best, child["value"])
            beta = min(beta, best)
            if alpha >= beta:
                node["children"] += [dict(move=f"block {x[0]}-{x[1]}", pruned=True, children=[])
                                     for x in moves[k + 1:]]
                break
    node["value"], node["alpha"], node["beta"] = best, alpha, beta
    return node


def fig_game_tree():
    city = generate_city("medium")
    g = DispatchGame(city, corridor_k=3, seed=GAME_CASE_SEED)
    hub = g.corridors[0][0]
    # two ambulances, two calls; the calls sit beyond the busiest corridors
    far = sorted(city.nodes, key=lambda n: -city.straight_line_km(hub, n))
    s = GameState(idle=(("A1", city.stations[0].node), ("A2", city.stations[1].node)),
                  waiting=(("I1", far[0], 3), ("I2", far[len(far) // 3], 2)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    info = {}
    for ax, ordered in zip(axes, (False, True)):
        tree = traced_alphabeta(g, s, 2, ordered=ordered)
        v_mm, _ = minimax(g, s, 2)
        assert abs(tree["value"] - v_mm) < 1e-9
        leaves = [c for mn in tree["children"] for c in (mn["children"] or [None])]
        n_leaf = sum(max(1, len(mn["children"])) for mn in tree["children"])
        visited = 1 + sum(1 + sum(not c["pruned"] for c in mn["children"])
                          for mn in tree["children"] if not mn["pruned"])
        info["ordered" if ordered else "unordered"] = visited
        x = 0
        mins = []
        for mn in tree["children"]:
            kids = mn["children"] or [None]
            xs = []
            for c in kids:
                if c is not None:
                    pr = c["pruned"] or mn["pruned"]
                    col = "#cccccc" if pr else (BLUE if not pr else GRAY)
                    ax.plot([x], [0], marker="o", ms=9, color="white" if pr else "#e8eefc",
                            mec=col, mew=1.2, zorder=3)
                    ax.text(x, -0.22, "pruned" if pr else f"{c['value']:.0f}", ha="center",
                            fontsize=7, color="#aaa" if pr else "black")
                    ax.text(x, -0.42, c["move"].replace("block ", "✕"), ha="center",
                            fontsize=6, color="#aaa" if pr else "#555", rotation=90, va="top")
                xs.append(x)
                x += 1
            mx = mean(xs)
            mins.append((mx, mn))
            for xx, c in zip(xs, kids):
                pr = c is None or c["pruned"] or mn["pruned"]
                ax.plot([mx, xx], [1, 0], color="#cccccc" if pr else "#888",
                        ls="--" if pr else "-", lw=1, zorder=1)
            x += 0.6
        rx = mean(m for m, _ in mins)
        for mx, mn in mins:
            pr = mn["pruned"]
            ax.plot([rx, mx], [2, 1], color="#cccccc" if pr else "#888", ls="--" if pr else "-", lw=1)
            ax.plot([mx], [1], marker="v", ms=15, color="white" if pr else "#fde2d4",
                    mec="#ccc" if pr else ORANGE, mew=1.4, zorder=3)
            lab = "pruned" if pr else f"{mn['value']:.0f}\nα={mn['alpha']:.0f} β={mn['beta']:.0f}".replace("inf", "∞")
            ax.text(mx + 0.25, 1.12, lab, fontsize=7, color="#aaa" if pr else "black")
            ax.text(mx - 0.25, 1.12, mn["move"], fontsize=7, ha="right", color="#aaa" if pr else ORANGE)
        ax.plot([rx], [2], marker="^", ms=17, color="#dff0e3", mec=GREEN, mew=1.5, zorder=3)
        ax.text(rx + 0.35, 2.05, f"MAX value {tree['value']:.0f}", fontsize=8)
        ax.set_ylim(-1.3, 2.4)
        ax.set_xlim(-0.8, x)
        ax.axis("off")
        ax.set_title(f"{'With' if ordered else 'Without'} move ordering: "
                     f"{visited} of {1 + len(tree['children']) + n_leaf} nodes visited", fontsize=10)
    fig.suptitle("Alpha-beta on one decision (MAX = dispatcher, MIN = road blocker): "
                 "same answer, gray branches never searched", fontsize=12)
    fig.legend(handles=[Line2D([], [], marker="^", ls="", color="#dff0e3", mec=GREEN, ms=11, label="MAX: send ambulance → call"),
                        Line2D([], [], marker="v", ls="", color="#fde2d4", mec=ORANGE, ms=11, label="MIN: block a corridor (✕ road)"),
                        Line2D([], [], marker="o", ls="", color="#e8eefc", mec=BLUE, label="leaf: −weighted response minutes"),
                        Line2D([], [], color="#cccccc", ls="--", label="pruned")],
               loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(f"{OUT}/fig_game_tree.png", dpi=160)
    plt.close(fig)
    return info


# ======================================================== 4. integrated runs
def fig_integrated(episodes=10):
    rows = {d: [Episode(d, SEEDS[d] + k, **make_agent('full', 'vi')).run() for k in range(episodes)]
            for d in SEEDS}
    diffs = list(SEEDS)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.2))
    w = 0.38
    xs = range(len(diffs))
    resp = [mean(r["mean_response_min"] for r in rows[d]) for d in diffs]
    resp3 = [mean(r["mean_response_sev3"] for r in rows[d]) for d in diffs]
    ax1.bar([x - w / 2 for x in xs], resp, w, color=BLUE, label="all calls")
    ax1.bar([x + w / 2 for x in xs], resp3, w, color=ORANGE, label="severity 3")
    ax1.set_ylabel("Mean response (min)")
    ax1.set_title("Response time rises with difficulty", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    lost = [mean(r["severity3_lost"] for r in rows[d]) for d in diffs]
    calls3 = [mean(r["severity3_calls"] for r in rows[d]) for d in diffs]
    unreached = [mean(r["unreached"] for r in rows[d]) for d in diffs]
    ax2.bar([x - w / 2 for x in xs], calls3, w, color="#f3c6ad", label="severity-3 calls")
    ax2.bar([x - w / 2 for x in xs], lost, w, color=RED, label="severity-3 lost")
    ax2.bar([x + w / 2 for x in xs], unreached, w, color=GRAY, label="calls never reached")
    ax2.set_ylabel("Per episode (mean)")
    ax2.set_title("Severity-3 losses rise with difficulty", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    work = {"A* searches": "astar_searches", "CSP solves": "csp_solves",
            "Game-tree nodes / 100": "game_nodes", "Roads blocked": "roads_blocked"}
    cols = [BLUE, GREEN, ORANGE, GRAY]
    ww = 0.2
    for j, (lab, key) in enumerate(work.items()):
        vals = [mean(r[key] for r in rows[d]) / (100 if "Game" in lab else 1) for d in diffs]
        ax3.bar([x + (j - 1.5) * ww for x in xs], vals, ww, color=cols[j], label=lab)
    ax3.set_ylabel("Per episode (mean)")
    ax3.set_title("Every component runs in every episode", fontsize=10)
    ax3.legend(frameon=False, fontsize=7.5)
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(list(xs), [d.capitalize() for d in diffs])
        clean(ax)
    fig.suptitle(f"Full integrated agent (Bayes net + VPI + MDP staging + game tree + CSP + A*), "
                 f"{episodes} episodes per difficulty", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{OUT}/fig_integrated.png", dpi=160)
    plt.close(fig)
    return {d: dict(response=round(resp[i], 1), lost=round(lost[i], 1)) for i, d in enumerate(diffs)}


def main():
    os.makedirs(OUT, exist_ok=True)
    print("search frontier:", fig_search_frontier())
    print("csp:", fig_csp())
    print("game tree nodes visited:", fig_game_tree())
    print("integrated:", fig_integrated())
    print(f"Saved figures to {OUT}/fig_*.png")


if __name__ == "__main__":
    main()
