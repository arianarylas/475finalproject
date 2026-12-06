"""Search experiments (Partner A, Days 1-2).

Run from the project folder:  python -m experiments.run_search

Writes:
  results/search_runs.csv        one row per (difficulty, instance, algorithm)
  results/search_summary.csv     averages per difficulty and algorithm
  results/landmark_sweep.csv     A* expansions vs number of landmarks (1-4)
  results/heuristic_checks.csv   admissibility / consistency / tightness
  results/search_expansions.png  figure for the slides and report
"""
from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from statistics import mean

from dispatch.city import generate_city
from dispatch.schemas import SEEDS
from dispatch.search import (
    EuclideanHeuristic, LandmarkHeuristic, admissibility_violations, astar,
    consistency_violations, ucs,
)

N_INSTANCES = 20
OUT = "results"
DIFFS = ["easy", "medium", "hard"]


def instances(city, seed):
    rng = random.Random(seed)
    ids = list(city.nodes)
    return [tuple(rng.sample(ids, 2)) for _ in range(N_INSTANCES)]


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = []
    sweep = []
    checks = []

    for diff in DIFFS:
        city = generate_city(diff)
        algos = [("UCS", None), ("A*-Euclidean", EuclideanHeuristic(city)),
                 ("A*-Landmark3", LandmarkHeuristic(city, k=3))]
        for i, (s, g) in enumerate(instances(city, SEEDS[diff] + 1)):
            base = ucs(city, s, g)
            for name, hf in algos:
                r = base if hf is None else astar(city, s, g, hf)
                assert abs(r.cost - base.cost) < 1e-9, (diff, name, s, g)
                runs.append(dict(difficulty=diff, seed=SEEDS[diff], instance=i, start=s, goal=g,
                                 algorithm=name, cost_min=round(r.cost, 4),
                                 optimal=abs(r.cost - base.cost) < 1e-9,
                                 expanded=r.expanded, generated=r.generated,
                                 max_frontier=r.max_frontier, runtime_ms=round(r.runtime_ms, 4)))
        # landmark count sweep
        for k in (1, 2, 3, 4):
            hf = LandmarkHeuristic(city, k=k)
            exp = [astar(city, s, g, hf).expanded for s, g in instances(city, SEEDS[diff] + 1)]
            sweep.append(dict(difficulty=diff, landmarks=k, mean_expanded=round(mean(exp), 2)))
        # heuristic quality checks
        for hf in (EuclideanHeuristic(city), LandmarkHeuristic(city, k=3)):
            n_c, bad_c, worst = consistency_violations(city, hf)
            n_a, bad_a, tight = admissibility_violations(city, hf)
            checks.append(dict(difficulty=diff, heuristic=hf.name, intersections=len(city.nodes),
                               roads=len(city.edges), consistency_checks=n_c,
                               consistency_violations=bad_c, admissibility_checks=n_a,
                               admissibility_violations=bad_a,
                               mean_tightness=round(tight, 3)))

    write(f"{OUT}/search_runs.csv", runs)
    write(f"{OUT}/landmark_sweep.csv", sweep)
    write(f"{OUT}/heuristic_checks.csv", checks)

    # summary
    groups = defaultdict(list)
    for r in runs:
        groups[(r["difficulty"], r["algorithm"])].append(r)
    summary = []
    for diff in DIFFS:
        ucs_exp = mean(r["expanded"] for r in groups[(diff, "UCS")])
        for name in ("UCS", "A*-Euclidean", "A*-Landmark3"):
            rs = groups[(diff, name)]
            e = mean(r["expanded"] for r in rs)
            summary.append(dict(
                difficulty=diff, algorithm=name, instances=len(rs),
                all_optimal=all(r["optimal"] for r in rs),
                mean_expanded=round(e, 1),
                mean_generated=round(mean(r["generated"] for r in rs), 1),
                mean_max_frontier=round(mean(r["max_frontier"] for r in rs), 1),
                mean_runtime_ms=round(mean(r["runtime_ms"] for r in rs), 4),
                fewer_expansions_vs_ucs=f"{(1 - e / ucs_exp) * 100:.0f}%"))
    write(f"{OUT}/search_summary.csv", summary)

    print_table("Search summary (20 instances per difficulty)", summary)
    print_table("Heuristic checks", checks)
    print_table("Landmark sweep", sweep)
    plot(summary, sweep)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(title, rows):
    print(f"\n{title}")
    cols = list(rows[0])
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


def plot(summary, sweep):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    algos = ["UCS", "A*-Euclidean", "A*-Landmark3"]
    colors = ["#9e9e9e", "#5b8def", "#e0703a"]
    w = 0.26
    for j, a in enumerate(algos):
        vals = [next(r["mean_expanded"] for r in summary
                     if r["difficulty"] == d and r["algorithm"] == a) for d in DIFFS]
        xs = [i + (j - 1) * w for i in range(len(DIFFS))]
        ax1.bar(xs, vals, w, label=a, color=colors[j])
        for x, v in zip(xs, vals):
            ax1.text(x, v + 0.5, f"{v:.0f}", ha="center", fontsize=8)
    ax1.set_xticks(range(len(DIFFS)), [d.capitalize() for d in DIFFS])
    ax1.set_ylabel("Mean nodes expanded")
    ax1.set_title("Both heuristics cut expansions; landmarks cut the most")
    ax1.legend(frameon=False, fontsize=8)
    for d, c in zip(DIFFS, ["#a6d4a0", "#3c9a5f", "#1b5e3a"]):
        pts = [r for r in sweep if r["difficulty"] == d]
        ax2.plot([r["landmarks"] for r in pts], [r["mean_expanded"] for r in pts],
                 marker="o", label=d.capitalize(), color=c)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlabel("Number of landmarks")
    ax2.set_ylabel("Mean nodes expanded (A*)")
    ax2.set_title("More landmarks give a tighter heuristic")
    ax2.legend(frameon=False, fontsize=8)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/search_expansions.png", dpi=160)
    print(f"\nSaved {OUT}/search_expansions.png")


if __name__ == "__main__":
    main()
