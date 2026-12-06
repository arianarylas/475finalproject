"""Integrated-agent comparison and ablations (both partners).

Run from the project folder:  python -m experiments.run_integrated

Each configuration runs 10 seeds on each difficulty (same seeds for all, so
every configuration faces the same calls). Writes:
  results/integrated_runs.csv       one row per episode
  results/integrated_compare.csv    averages per configuration and difficulty
  results/fig_ablation.png          figure for the slides / report
"""
from __future__ import annotations

import csv
import os
from statistics import mean

from dispatch.partner_b_adapter import make_agent
from dispatch.schemas import SEEDS
from dispatch.sim import Episode

OUT = "results"
EPISODES = 10
CONFIGS = [
    # label                               kind        staging  drone cost
    ("Baseline (placeholders)",           "baseline", "base",  2.0),
    ("Full: Bayes net + VPI + MDP (VI)",   "full",     "vi",    2.0),
    ("Full with Q-learning staging",       "full",     "q",     2.0),
    ("No staging (return to base)",        "full",     "base",  2.0),
    ("Myopic (never wait for drone)",      "myopic",   "vi",    2.0),
    ("Cheap drone (delay cost 0.25)",      "full",     "vi",    0.25),
]
METRICS = ["mean_response_min", "mean_response_sev3", "severity3_lost", "undertreated",
           "unreached", "drone_recons", "score"]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for label, kind, staging, cost in CONFIGS:
        for d in SEEDS:
            for k in range(EPISODES):
                s = Episode(d, SEEDS[d] + k, **make_agent(kind, staging, cost)).run()
                rows.append(dict(config=label, **s))
    with open(f"{OUT}/integrated_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for label, *_ in CONFIGS:
        for d in SEEDS:
            rs = [r for r in rows if r["config"] == label and r["difficulty"] == d]
            summary.append(dict(config=label, difficulty=d, episodes=len(rs),
                                **{m: round(mean(r[m] for r in rs), 2) for m in METRICS}))
    with open(f"{OUT}/integrated_compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    cols = ["config", "difficulty"] + METRICS
    widths = [max(len(c), *(len(str(r[c])) for r in summary)) for c in cols]
    print(f"Averages over {EPISODES} seeds per difficulty")
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in summary:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))
    plot(summary)


def plot(summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure")
        return
    labels = [c[0] for c in CONFIGS]
    colors = ["#9e9e9e", "#e0703a", "#f2a77e", "#5b8def", "#3c9a5f", "#7b4fc9"]
    diffs = list(SEEDS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.6))
    w = 0.13
    for j, (lab, c) in enumerate(zip(labels, colors)):
        resp = [next(r["mean_response_min"] for r in summary if r["config"] == lab and r["difficulty"] == d)
                for d in diffs]
        score = [next(r["score"] for r in summary if r["config"] == lab and r["difficulty"] == d)
                 for d in diffs]
        xs = [i + (j - 2.5) * w for i in range(len(diffs))]
        ax1.bar(xs, resp, w, color=c, label=lab)
        ax2.bar(xs, score, w, color=c, label=lab)
    for ax, yl, t in ((ax1, "Mean response (min)", "Staging policy cuts response time"),
                      (ax2, "Episode score (higher is better)", "Score = −(weighted response + 60 × lost)")):
        ax.set_xticks(range(len(diffs)), [d.capitalize() for d in diffs])
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"Integrated agent vs ablations, {EPISODES} seeds per difficulty", fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(f"{OUT}/fig_ablation.png", dpi=160)
    print(f"Saved {OUT}/fig_ablation.png")


if __name__ == "__main__":
    main()
