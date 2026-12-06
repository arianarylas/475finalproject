"""CSP and game-tree experiments (Partner A, Days 3-4).

Run from the project folder:  python -m experiments.run_csp_games

Writes to results/:
  csp_runs.csv, csp_summary.csv, csp_scaling.png
  pruning_runs.csv, pruning_summary.csv, pruning.png
  risk_example.csv, risk_example.txt
"""
from __future__ import annotations

import csv
import dataclasses
import os
from collections import defaultdict
from statistics import mean, median

from dispatch.city import generate_city
from dispatch.csp import EXTENDED_CONFIGS, solve
from dispatch.dispatch_csp import build_csp, make_problem
from dispatch.games import (
    DispatchGame, Stats, alphabeta, compare_utilities, find_risk_example, minimax,
    random_state,
)
from dispatch.schemas import SEEDS

OUT = "results"
SIZES = (4, 6, 8, 10)
CSP_SEEDS = 10
LIMIT = 50_000
DEPTHS = (2, 4, 6)
GAME_STATES = 10


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def show(title, rows):
    print(f"\n{title}")
    cols = list(rows[0])
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


# ======================================================== CSP
def csp_experiment():
    city = generate_city("medium")
    cfgs = [dataclasses.replace(c, max_assignments=LIMIT) for c in EXTENDED_CONFIGS]
    runs = []
    for n in SIZES:
        for s in range(CSP_SEEDS):
            seed = 1000 * n + s
            csp = build_csp(make_problem(city, n, seed))
            for cfg in cfgs:
                r = solve(csp, cfg)
                runs.append(dict(incidents=n, seed=seed, solver=cfg.name, status=r.status,
                                 assignments=r.assignments, backtracks=r.backtracks,
                                 values_pruned=r.pruned, runtime_ms=round(r.runtime_ms, 2)))
    write(f"{OUT}/csp_runs.csv", runs)
    g = defaultdict(list)
    for r in runs:
        g[(r["incidents"], r["solver"])].append(r)
    summary = []
    for n in SIZES:
        for cfg in cfgs:
            rs = g[(n, cfg.name)]
            summary.append(dict(
                incidents=n, solver=cfg.name,
                solved=sum(r["status"] == "solved" for r in rs),
                proved_unsolvable=sum(r["status"] == "unsat" for r in rs),
                hit_limit=sum(r["status"] == "limit" for r in rs),
                mean_assignments=round(mean(r["assignments"] for r in rs), 1),
                mean_backtracks=round(mean(r["backtracks"] for r in rs), 1),
                median_backtracks=median(r["backtracks"] for r in rs),
                mean_ms=round(mean(r["runtime_ms"] for r in rs), 1)))
    write(f"{OUT}/csp_summary.csv", summary)
    show(f"CSP: {CSP_SEEDS} scenarios per size, limit {LIMIT:,} assignments", summary)
    return summary


# ======================================================== alpha-beta
def pruning_experiment():
    runs = []
    for diff in SEEDS:
        g = DispatchGame(generate_city(diff), seed=7)
        for depth in DEPTHS:
            for s in range(GAME_STATES):
                st = random_state(g, 4, 3, s)
                a, b, c = Stats(), Stats(), Stats()
                vm, _ = minimax(g, st, depth, stats=a)
                vu, _ = alphabeta(g, st, depth, ordered=False, stats=b)
                vo, _ = alphabeta(g, st, depth, ordered=True, stats=c)
                runs.append(dict(difficulty=diff, depth=depth, state=s,
                                 same_value=abs(vm - vu) < 1e-9 and abs(vm - vo) < 1e-9,
                                 minimax_nodes=a.nodes, alphabeta_nodes=b.nodes,
                                 alphabeta_ordered_nodes=c.nodes))
    write(f"{OUT}/pruning_runs.csv", runs)
    summary = []
    for diff in SEEDS:
        for depth in DEPTHS:
            rs = [r for r in runs if r["difficulty"] == diff and r["depth"] == depth]
            m = sum(r["minimax_nodes"] for r in rs)
            u = sum(r["alphabeta_nodes"] for r in rs)
            o = sum(r["alphabeta_ordered_nodes"] for r in rs)
            summary.append(dict(difficulty=diff, depth=depth, states=len(rs),
                                all_same_value=all(r["same_value"] for r in rs),
                                mean_minimax_nodes=round(m / len(rs), 1),
                                mean_alphabeta_nodes=round(u / len(rs), 1),
                                mean_ordered_nodes=round(o / len(rs), 1),
                                pruning_rate=f"{1 - u / m:.0%}",
                                pruning_rate_ordered=f"{1 - o / m:.0%}"))
    write(f"{OUT}/pruning_summary.csv", summary)
    show(f"Alpha-beta: {GAME_STATES} states per map and depth (4 ambulances, 3 incidents, 6 corridors)",
         summary)
    return summary


# ======================================================== expectimax
def risk_experiment():
    city = generate_city("medium")
    g = DispatchGame(city, seed=7)
    seed, s, mn, ma, n_differ = find_risk_example(g)
    rows = compare_utilities(g, s)
    inc_id, inc_node, sev = s.waiting[0]
    out = []
    for r in rows:
        a_node = dict(s.idle)[r.move[0]]
        out.append(dict(
            ambulance=r.move[0], minutes_to_incident=round(g.travel(a_node, inc_node, frozenset()), 1),
            minutes_to_nearest_hotspot=round(min(g.travel(a_node, h, frozenset()) for h in g.hotspots), 1),
            expected_cost=round(r.exp_cost, 1), p_lost_sev3=round(r.p_lost, 3),
            worst_case_cost=round(r.worst_cost, 1),
            neutral_choice=r.move == mn, averse_choice=r.move == ma))
    write(f"{OUT}/risk_example.csv", out)
    text = (f"Map: medium (seed {SEEDS['medium']}); state seed {seed}; hotspots at nodes {g.hotspots}\n"
            f"Waiting: {inc_id} at node {inc_node}, severity {sev}\n"
            f"Risk-neutral dispatch: {mn}   Risk-averse dispatch: {ma}\n"
            f"The two utilities disagreed in {n_differ} of 200 random states.\n")
    with open(f"{OUT}/risk_example.txt", "w") as f:
        f.write(text)
    print("\nExpectimax risk example\n" + text)
    show("Each first dispatch (depth 5: dispatch, accident, dispatch, accident, dispatch)", out)
    return out


# ======================================================== figures
def plots(csp_summary, prune_summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return
    colors = ["#9e9e9e", "#5b8def", "#3c9a5f", "#e0703a", "#7b4fc9"]
    names = [c.name for c in EXTENDED_CONFIGS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, c in zip(names, colors):
        rows = [r for r in csp_summary if r["solver"] == name]
        ax1.plot(SIZES, [max(r["mean_assignments"], 1) for r in rows], marker="o",
                 color=c, label=name)
        ax2.plot(SIZES, [max(r["mean_ms"], 0.1) for r in rows], marker="o", color=c, label=name)
    ax1.axhline(LIMIT, color="#bbb", ls="--", lw=1)
    ax1.text(SIZES[0], LIMIT * 1.25, "search limit", fontsize=8, color="#888")
    for ax, ylab, title in ((ax1, "Mean assignments tried (log)", "Plain backtracking explodes; MRV does not"),
                            (ax2, "Mean solve time, ms (log)", "Solve time per scenario")):
        ax.set_yscale("log")
        ax.set_xticks(SIZES)
        ax.set_xlabel("Simultaneous incidents")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{OUT}/csp_scaling.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8.5, 4))
    diffs = list(SEEDS)
    labels, m, u, o = [], [], [], []
    for d in diffs:
        for depth in DEPTHS:
            r = next(x for x in prune_summary if x["difficulty"] == d and x["depth"] == depth)
            labels.append(f"{d[0].upper()}{d[1:]}\nd={depth}")
            m.append(r["mean_minimax_nodes"]); u.append(r["mean_alphabeta_nodes"])
            o.append(r["mean_ordered_nodes"])
    xs = range(len(labels))
    w = 0.27
    ax.bar([x - w for x in xs], m, w, label="Minimax", color="#9e9e9e")
    ax.bar(list(xs), u, w, label="Alpha-beta", color="#5b8def")
    ax.bar([x + w for x in xs], o, w, label="Alpha-beta + move ordering", color="#e0703a")
    ax.set_yscale("log")
    ax.set_xticks(list(xs), labels, fontsize=8)
    ax.set_ylabel("Mean nodes visited (log)")
    ax.set_title("Alpha-beta with move ordering visits about 2% of minimax's nodes at depth 6")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/pruning.png", dpi=160)
    print(f"\nSaved {OUT}/csp_scaling.png and {OUT}/pruning.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    c = csp_experiment()
    p = pruning_experiment()
    risk_experiment()
    plots(c, p)


if __name__ == "__main__":
    main()
