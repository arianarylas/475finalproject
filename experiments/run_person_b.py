"""Partner B's required experiments and figures (MDP, Q-learning, Bayes net, VPI).

Run from the project folder:  python -m experiments.run_person_b   (~40 s)

Writes to results/:
  mdp_explorer_export.json   the staging MDP + both solvers' policies (for MDP Explorer)
  fig_q_learning.png         5-seed learning curves with min/max bands vs the offline optimum
  q_learning_summary.csv     agreement %, value gap, episodes to near-optimal, per seed
  fig_mdp_sensitivity.png    policy vs move cost and vs gamma
  mdp_sensitivity.csv
  fig_vpi_sweep.png          EVPI per evidence case + where "observe first" flips to "act now"
  vpi_sweep.csv
  fig_bn_inference.png       P(Severity) as evidence is added (worked inference)
"""
from __future__ import annotations

import csv
import os
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dispatch.city import generate_city
from dispatch.partner_b_adapter import zone_rates
from person_b.algorithms import build_dispatch_network, variable_elimination
from person_b.extensions import (
    DemandStagingMDP, export_mdp_json, q_vs_offline, sensitivity, vpi_cost_sweep,
)

OUT = "results"
SEEDS = (1, 2, 3, 4, 5)
EPISODES = 800
ORANGE, BLUE, GREEN, GRAY, RED = "#e0703a", "#5b8def", "#3c9a5f", "#9e9e9e", "#c94040"


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def smooth(xs, k=20):
    return [mean(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


def main():
    os.makedirs(OUT, exist_ok=True)
    rates = zone_rates(generate_city("medium"))
    mdp = DemandStagingMDP(fleet=5, rates=rates)

    # ---------------------------------------------------------------- MDP export
    data = export_mdp_json(mdp, f"{OUT}/mdp_explorer_export.json")
    print(f"MDP: {data['n_states']} states, VI {data['solution']['value_iteration']['iterations']} "
          f"iterations, PI {data['solution']['policy_iteration']['iterations']} iterations, "
          f"policies agree: {data['solution']['policies_agree']}")

    # ---------------------------------------------------------------- Q-learning
    q = q_vs_offline(mdp, seeds=SEEDS, episodes=EPISODES)
    rows = []
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for strategy, color, label in (("epsilon_greedy", BLUE, "epsilon-greedy with decay"),
                                   ("optimistic", ORANGE, "optimistic initialization")):
        curves = [smooth(r["curve"]) for r in q[strategy]]
        xs = range(1, EPISODES + 1)
        avg = [mean(c[i] for c in curves) for i in range(EPISODES)]
        lo = [min(c[i] for c in curves) for i in range(EPISODES)]
        hi = [max(c[i] for c in curves) for i in range(EPISODES)]
        runs = q[strategy]
        agree = mean(r["agreement"] for r in runs)
        gap = mean(r["value_gap"] for r in runs)
        reached = [r["episodes_to_near"] for r in runs if r["episodes_to_near"]]
        ax.plot(xs, avg, color=color, lw=1.6,
                label=f"{label}: agreement {agree:.0%}, value gap {gap:.2f}/step, "
                      f"near-optimal in {len(reached)}/5 seeds")
        ax.fill_between(xs, lo, hi, color=color, alpha=0.18)
        for r in runs:
            rows.append(dict(strategy=strategy, seed=r["seed"], agreement=round(r["agreement"], 3),
                             learned_score=round(r["score"], 3), value_gap=round(r["value_gap"], 3),
                             episodes_to_near_optimal=r["episodes_to_near"]))
        print(f"Q-learning {strategy}: agreement {agree:.0%}, value gap {gap:.3f}, "
              f"episodes to 95% of optimum {reached}")
    opt = q["optimum"]["episode_return"]
    ax.axhline(opt, color="black", ls="--", lw=1)
    ax.text(EPISODES * 0.01, opt + 3, f"offline optimum (value iteration): {opt:.0f} per episode", fontsize=8)
    ax.set_xlabel("Training episode (40 steps each)")
    ax.set_ylabel("Return per episode (20-episode moving average)")
    ax.set_title("Q-learning on the staging MDP, 5 seeds (line = mean, band = min to max)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_q_learning.png", dpi=160)
    plt.close(fig)
    write(f"{OUT}/q_learning_summary.csv", rows)

    # ---------------------------------------------------------------- sensitivity
    costs = (0.35, 5, 10, 20, 25, 30, 40, 50)
    gammas = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    by_cost = sensitivity(dict(rates=rates), gammas=(), move_costs=costs, high_probs=())
    by_gamma = sensitivity(dict(rates=rates, move_cost=10.0), gammas=gammas, move_costs=(), high_probs=())
    by_prob = sensitivity(dict(rates=rates), gammas=(), move_costs=(), high_probs=(0.35, 0.55, 0.75, 0.95))
    write(f"{OUT}/mdp_sensitivity.csv",
          [dict(r, fixed=("gamma 0.92" if r["parameter"] != "gamma" else "move cost 10")) for r in
           by_cost + by_gamma + by_prob])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot([r["value"] for r in by_cost], [r["share_moving"] for r in by_cost], "o-", color=ORANGE)
    a1.set_xlabel("Move cost (reward units; default 0.35)")
    a1.set_ylabel("Share of states where the optimum moves a unit")
    a1.set_title("Repositioning stays optimal until a move costs ~20-30", fontsize=10)
    a2.plot([r["value"] for r in by_gamma], [r["share_moving"] for r in by_gamma], "o-", color=BLUE)
    a2.set_xlabel("Discount factor gamma (move cost fixed at 10)")
    a2.set_title("Far-sighted planners pay now for coverage later", fontsize=10)
    for a in (a1, a2):
        a.set_ylim(-0.03, 0.8)
        clean(a)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_mdp_sensitivity.png", dpi=160)
    plt.close(fig)
    print("Sensitivity: policy changed in",
          [(r["value"], r["states_changed"]) for r in by_prob], "states as P(call | high demand) varies")

    # ---------------------------------------------------------------- VPI sweep
    bn = build_dispatch_network()
    sweep_costs = [round(0.02 * k, 2) for k in range(0, 31)]
    cases, curve = vpi_cost_sweep(bn, sweep_costs)
    write(f"{OUT}/vpi_sweep.csv",
          [dict(**c["evidence"], probability=round(c["probability"], 4), evpi=round(c["evpi"], 4),
                decision_without_drone=c["decision_now"]) for c in cases])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    cases_sorted = sorted(cases, key=lambda c: -c["evpi"])
    labels = [f"panic {c['evidence']['CallerPanic']}\nspike {c['evidence']['TrafficSensorSpike']}\n"
              f"{c['evidence']['Weather']}" for c in cases_sorted]
    a1.bar(range(len(cases_sorted)), [c["evpi"] for c in cases_sorted], color=GREEN)
    a1.set_xticks(range(len(cases_sorted)), labels, fontsize=7)
    a1.set_ylabel("EVPI of DroneRecon (utility units)")
    a1.set_title("Each bar is the delay cost where 'observe first' flips to 'act now'", fontsize=9.5)
    a1.text(len(cases_sorted) - 1, max(c["evpi"] for c in cases) * 0.95,
            "default delay cost 2.0 is far above every bar:\nthe drone is never bought",
            ha="right", va="top", fontsize=8, color=RED)
    a2.step([c["cost"] for c in curve], [c["p_observe_first"] for c in curve], where="post", color=GREEN, lw=2)
    a2.set_xlabel("Drone delay cost (utility units)")
    a2.set_ylabel("Share of calls where observing first is worth it")
    a2.set_title("Observe first only when the drone costs less than ~0.5", fontsize=9.5)
    for a in (a1, a2):
        clean(a)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_vpi_sweep.png", dpi=160)
    plt.close(fig)
    print("VPI: max EVPI", round(max(c["evpi"] for c in cases), 3),
          "; share of calls worth the drone at cost 0 / 0.3 / 0.5:",
          [round(next(c["p_observe_first"] for c in curve if c["cost"] == x), 3) for x in (0.0, 0.3, 0.5)])

    # ---------------------------------------------------------------- worked inference
    steps = [("no evidence", {}),
             ("+ caller panic high", {"CallerPanic": "high"}),
             ("+ traffic spike yes", {"CallerPanic": "high", "TrafficSensorSpike": "yes"}),
             ("+ weather bad", {"CallerPanic": "high", "TrafficSensorSpike": "yes", "Weather": "bad"}),
             ("+ drone: trauma yes", {"CallerPanic": "high", "TrafficSensorSpike": "yes", "Weather": "bad",
                                      "CriticalTrauma": "yes"}),
             ("drone: trauma no", {"CallerPanic": "high", "TrafficSensorSpike": "yes", "Weather": "bad",
                                   "CriticalTrauma": "no"})]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.26
    for k, (sev, color) in enumerate((("low", "#f2c14e"), ("medium", ORANGE), ("high", RED))):
        vals = [variable_elimination(bn, "Severity", ev)[sev] for _, ev in steps]
        ax.bar([i + (k - 1) * w for i in range(len(steps))], vals, w, color=color, label=f"Severity {sev}")
    ax.set_xticks(range(len(steps)), [s for s, _ in steps], fontsize=8)
    ax.set_ylabel("P(Severity | evidence)")
    ax.set_title("Worked inference (Variable Elimination): evidence shifts belief toward high severity",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    clean(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_bn_inference.png", dpi=160)
    plt.close(fig)
    print(f"Saved Partner B figures and files to {OUT}/")


if __name__ == "__main__":
    main()
