"""Single command that reproduces the integrated results.

  python -m dispatch.run                    # full agent: easy, medium, hard on fixed seeds
  python -m dispatch.run --episodes 10      # 10 seeds per difficulty (seed, seed+1, ...)
  python -m dispatch.run --agent baseline   # placeholders: trust caller, always dispatch, return to base
  python -m dispatch.run --staging q        # Q-learning staging instead of value iteration
  python -m dispatch.run --difficulty hard --steps 80

Writes results/episodes/<difficulty>_seed<seed>.jsonl (one line per turn) and
results/integrated_summary.csv, and prints a summary table.
"""
from __future__ import annotations

import argparse
import csv
import os
from statistics import mean

from .schemas import SEEDS
from .partner_b_adapter import make_agent
from .sim import STEPS, Episode

OUT = "results"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the integrated dispatch agent.")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard", "all"], default="all")
    ap.add_argument("--episodes", type=int, default=1, help="seeds per difficulty")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=None, help="first seed (default: fixed seed of each difficulty)")
    ap.add_argument("--agent", choices=["full", "myopic", "baseline"], default="full",
                    help="full = Bayes net + VPI + staging policy; myopic = no drone; baseline = placeholders")
    ap.add_argument("--staging", choices=["vi", "q", "base"], default="vi",
                    help="vi = MDP value iteration, q = Q-learning, base = return to base")
    ap.add_argument("--drone-cost", type=float, default=2.0, help="VPI delay cost (utility units)")
    args = ap.parse_args(argv)

    diffs = list(SEEDS) if args.difficulty == "all" else [args.difficulty]
    rows = []
    for d in diffs:
        first = SEEDS[d] if args.seed is None else args.seed
        for k in range(args.episodes):
            seed = first + k
            log = os.path.join(OUT, "episodes", f"{d}_seed{seed}.jsonl")
            agent = make_agent(args.agent, args.staging, args.drone_cost)
            rows.append(Episode(d, seed, steps=args.steps, log_path=log, **agent).run())

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "integrated_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = ["difficulty", "seed", "calls", "reached", "mean_response_min", "mean_response_sev3",
            "severity3_calls", "severity3_lost", "roads_blocked", "reroutes",
            "astar_searches", "csp_solves", "csp_backtracks", "game_nodes", "score"]
    show = rows
    if args.episodes > 1:
        show = []
        for d in diffs:
            rs = [r for r in rows if r["difficulty"] == d]
            show.append({c: (d if c == "difficulty" else f"{len(rs)} seeds" if c == "seed"
                             else round(mean(r[c] for r in rs), 1)) for c in cols})
        print(f"Averages over {args.episodes} episodes per difficulty "
              f"({args.steps} turns x 5 min each):")
    print(f"Agent: {rows[0]['beliefs']} | {rows[0]['info']} | {rows[0]['staging']}")
    widths = [max(len(c), *(len(str(r[c])) for r in show)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in show:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))
    print(f"\nLogs: {OUT}/episodes/   Summary: {OUT}/integrated_summary.csv")


if __name__ == "__main__":
    main()
