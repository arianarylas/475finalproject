# CIS475 Capstone — Option 1: Emergency Dispatch and Triage Coordinator

## Setup
Python 3.10+. Only the standard library is needed for the algorithms;
`matplotlib` is used for figures.

```
pip install matplotlib
```

## Run
From this folder. **Main command (integrated agent, all five components):**

```
python -m dispatch.run                    # full agent: easy / medium / hard on fixed seeds 101 / 202 / 303
python -m dispatch.run --episodes 10      # 10 seeds per difficulty, averaged
python -m dispatch.run --agent baseline   # placeholders: trust caller, always dispatch, return to base
python -m dispatch.run --staging q        # Q-learning staging (default: vi = value iteration)
python -m dispatch.run --drone-cost 0.25  # VPI delay cost (default 2.0)
```
The full agent uses Partner B's Bayes net (beliefs), VPI (drone or dispatch)
and MDP staging policy, plus Partner A's game tree, CSP and A*.

**Live visualization (demo):**

```
python -m viz.app                         # window with Search / CSP / Game tree / MDP / Q-learning / Bayes net / Episode views
python -m viz.app --view Episode          # open on the integrated episode
python -m viz.record                      # backup recordings -> results/demo_*.gif
```
Controls: Step / Play / Reset (keys: right arrow, space, r), seed box (type and
press Enter), speed slider, map (easy/medium/hard), and two settings per view:
Search = heuristic + heuristic weight (x1.0-x2.0, for the challenge round);
CSP = solver + number of incidents; Game tree = move ordering + ambulances;
MDP = gamma + move cost; Q-learning = exploration strategy + seed;
Bayes net = query node + drone delay cost; Episode = agent (Full agent / Baseline). In the Search view, click a node to see g, h, f.
Needs a matplotlib window backend (standard Python on Windows/macOS includes it;
on Linux install python3-tk).

Other commands:

```
python -m unittest discover -s tests -t . -v     # all unit tests (~10 s)
python -m experiments.run_search                  # Days 1-2: search -> results/
python -m experiments.run_csp_games               # Days 3-4: CSP + game trees -> results/ (~35 s)
python -m experiments.make_figures                # Day 7: frontier map, CSP backtracks, game tree, integrated runs
python -m experiments.run_integrated              # full agent vs baseline and ablations, 10 seeds (~50 s)
python main_person_b.py                           # Partner B's own demo (MDP, Q-learning, Bayes net, VPI)
python -m experiments.run_person_b                # Partner B's required results: MDP Explorer export, Q-learning
                                                  #   vs optimum (5 seeds), sensitivity, VPI sweep, worked inference
```

Fixed seeds: easy = 101, medium = 202, hard = 303 (`dispatch/schemas.py`).

## Layout
| File | Owner | What it does |
|---|---|---|
| `dispatch/schemas.py` | both | Shared State and Action schemas (matches the schema doc) |
| `dispatch/city.py` | A | Seeded city map: intersections, roads, congestion, hospitals, stations |
| `dispatch/search.py` | A | UCS, A*, Euclidean and Landmark heuristics, dispatch routing, heuristic checks |
| `tests/test_search.py` | A | Optimality (A* = UCS on 20 instances per difficulty), admissibility, consistency |
| `experiments/run_search.py` | A | Node-expansion experiments, landmark sweep, figure |
| `dispatch/csp.py` | A | Generic CSP solver: backtracking, MRV, forward checking, AC-3 (MAC), all-different matching |
| `dispatch/dispatch_csp.py` | A | Vehicle + paramedic + hospital assignment model, scenario generator, independent checker |
| `dispatch/games.py` | A | Minimax, alpha-beta (road-blocking adversary), Expectimax (accident waves), two utilities |
| `tests/test_csp.py`, `tests/test_games.py` | A | Solver correctness, alpha-beta = minimax, Expectimax checks |
| `experiments/run_csp_games.py` | A | CSP scaling 4/6/8/10, pruning rate, risk-neutral vs risk-averse example |
| `dispatch/sim.py` | A | Main loop: calls, beliefs, VPI, game tree, CSP, A*, staging, adversary, driving, scoring, JSON-lines logs |
| `dispatch/interfaces.py` | B plugs in | BeliefModel, InfoPolicy, StagingPolicy + placeholder versions (trust caller, always dispatch, return to base) |
| `dispatch/run.py` | both | The single command above |
| `experiments/make_figures.py` | A | Day 7 figures, all drawn from real algorithm output |
| `viz/app.py`, `viz/views.py` | A (B adds MDP / RL / Bayes net views) | Live visualization, driven by the real traces |
| `viz/record.py` | A | Backup GIF recordings of each view |
| `tests/test_viz.py` | A | Viewer replays exactly what the algorithms did |
| `tests/test_sim.py` | A | Integration: invariants every turn, reproducibility, all components exercised, plug-ins called |
| `person_b/algorithms.py` | B | MDP (Value + Policy Iteration), Q-learning (epsilon-greedy, optimistic), Bayes net + Variable Elimination, VPI |
| `main_person_b.py`, `tests/test_person_b.py` | B | Partner B's demo and tests |
| `tests/test_person_b_required.py` | added at integration (B to review) | VE = enumeration on 6 queries, VI = PI on simulator sizes, VPI never negative |
| `person_b/extensions.py` | added at integration (B to review) | Demand-level staging MDP, MDP Explorer export, Q-learning vs optimum, sensitivity, VPI cost sweep |
| `experiments/run_person_b.py` | added at integration (B to review) | Partner B's required figures and files |
| `viz/views_b.py` | added at integration (B to review) | MDP, Q-learning and Bayes net views |
| `tests/test_person_b_extensions.py` | added at integration (B to review) | Demand MDP, export, Q-learning report, sensitivity, VPI sweep, B's views |
| `dispatch/partner_b_adapter.py` | integration | Translates between Partner B's formats and the main loop; `make_agent(...)` presets |
| `tests/test_partner_b_adapter.py` | integration | Evidence translation, beliefs = Partner B's posteriors, VPI gate, legal staging moves |
| `experiments/run_integrated.py` | both | Full agent vs baseline and ablations, figure |

## Using the search from other modules
```python
from dispatch.city import generate_city
from dispatch.search import LandmarkHeuristic, plan_dispatch_route, astar, ucs

city = generate_city("hard")                 # or generate_city("easy", seed=5)
lm = LandmarkHeuristic(city, k=3)            # build once per episode
route = plan_dispatch_route(city, start=city.stations[0].node,
                            incident_node=17, heuristic=lm)
route.path, route.minutes, route.hospital

city.block(4, 9)                             # adversary blocks a road
res = astar(city, 3, 40, lm, record_trace=True)   # trace feeds the visualization
```

## Partner B's modules in the loop
```python
from dispatch.partner_b_adapter import make_agent
from dispatch.sim import run_episode
run_episode("hard", **make_agent("full", staging="vi"),
            log_path="results/episodes/hard_full.jsonl")
```
`make_agent(kind, staging, delay_cost)`: kind = full | myopic | baseline,
staging = vi | q | base. Partner B's code in `person_b/` is unchanged; the
adapter translates formats:

| Simulator | Partner B |
|---|---|
| `caller_panic` True/False | `CallerPanic` high/low |
| `traffic_spike` True/False | `TrafficSensorSpike` yes/no |
| `weather` clear/bad | `Weather` clear/bad |
| `drone_critical_trauma` (after DroneRecon) | `CriticalTrauma` yes/no |
| severity 1 / 2 / 3 | `Severity` low / medium / high |
| idle ambulances per zone A, B, C + demand | MDP state (count per zone index 0, 1, 2, demand) |
| `RepositionAction(ambulance, from, to)` | MDP action (i, j) |

Staging uses `DemandStagingMDP` (in `person_b/extensions.py`), which adds the
handout's demand level (low/high) to Partner B's state and reuses their
solvers unchanged. The MDP assumes a fixed fleet but the number of idle
ambulances changes each turn, so one policy is solved (or learned) per idle
count and cached.

**The simulated world is Partner B's Bayes net.** Every call is sampled from
`build_dispatch_network()` (Weather once per episode; HighwayPileup,
CriticalTrauma, CallerPanic, TrafficSensorSpike, Severity per call), so the
network describes the simulator exactly. Pileup calls happen at the two
accident hotspots, other calls anywhere. DroneRecon reveals CriticalTrauma
after one turn, matching Partner B's VPI model.

`person_b/` was retyped from Partner B's PDF printout because the original
`.py` files were not available. VE matches enumeration exactly, which
confirms the retyping; compare with the originals when they arrive.

## Assigning crews and planning against disruption
```python
from dispatch.dispatch_csp import DispatchProblem, assign
actions = assign(DispatchProblem(city, incidents, ambulances, paramedics, beds))
# -> list of AssignAction, or None if no assignment satisfies every constraint

from dispatch.games import DispatchGame, GameState, alphabeta, expectimax, risk_averse
game = DispatchGame(city)
state = GameState(idle=(("A1", 4), ("A2", 30)), waiting=(("I1", 17, 3),))
value, move = alphabeta(game, state, depth=4)                 # worst-case road block
value, move, dist = expectimax(game, state, 5, risk_averse)   # random accident waves
```

## Partner B's required results (`experiments/run_person_b.py`)
Added during integration from the handout's requirements; Partner B should
review them and be ready to explain them.

| Requirement | Result | File |
|---|---|---|
| MDP <= 150 states, VI = PI, iterations | 42 states (21 placements x low/high demand); VI 242 sweeps (tolerance 1e-8), PI 3 iterations, same policy | `mdp_explorer_export.json` |
| MDP Explorer export | full states, actions, transitions, rewards, gamma + both solvers' policies | `mdp_explorer_export.json` |
| Sensitivity (gamma, one reward or probability) | moves stay optimal until a move costs ~20-30; at move cost 10, gamma 0.3 never moves, 0.7 moves in 50% of states, >= 0.8 in 71%; P(call in high demand) changes nothing | `fig_mdp_sensitivity.png`, `mdp_sensitivity.csv` |
| Q-learning, 2 strategies x 5 seeds, bands, vs optimum | epsilon-greedy: 52% policy agreement, value gap 0.11/step, 95% of optimum by episode ~490-570 in 5/5 seeds; optimistic: 42%, gap 0.46, 1/5 seeds | `fig_q_learning.png`, `q_learning_summary.csv` |
| VE vs enumeration (>= 3 queries) | identical on 6 queries | `tests/test_person_b_required.py` |
| VPI and cost sweep | EVPI is at most 0.49; observing first is worth it for 90% of calls at cost 0, 77% at 0.3, none above 0.5 (default cost 2.0: never) | `fig_vpi_sweep.png`, `vpi_sweep.csv` |
| Worked inference | P(high severity) 0.15 -> 0.29 (panic) -> 0.51 (+ spike) -> 0.59 (+ bad weather) -> 0.79 (drone: trauma) | `fig_bn_inference.png` |

**MDP Explorer:** the handout does not show the tool's import format. The
export is complete and self-describing; if the tool expects different key
names, adjust `export_mdp_json` in `person_b/extensions.py`, load the file,
and screenshot the tool's policy next to ours for the report.

## Integrated results (10 seeds per difficulty, `experiments/run_integrated.py`)
| Configuration | Easy score | Medium score | Hard score |
|---|---|---|---|
| Baseline (placeholders) | -234.5 | -362.4 | -362.7 |
| Full: Bayes net + VPI + MDP (VI) | -219.2 | -244.4 | -351.5 |
| Full with Q-learning staging | -204.4 | -228.7 | -352.3 |
| No staging (return to base) | -279.5 | -375.2 | -377.0 |
| Myopic (never wait for drone) | -219.2 | -244.4 | -351.5 |
| Cheap drone (delay cost 0.25) | -288.7 | -314.5 | -421.4 |

Score = -(severity-weighted response minutes + 60 x lost severity-3 patients); higher is better.
- The full agent beats the baseline on every difficulty; the staging policy is
  what makes the difference (removing it falls back to baseline or worse).
- Q-learning staging performs about the same as Value Iteration (slightly
  better on easy and medium, even though it agrees with the optimal policy in
  only about half the states: many states are rarely visited in practice).
- VPI = myopic: with Partner B's utilities, EVPI is at most 0.49, below the
  delay cost of 2.0, so the drone is never used. With a cheap drone (0.25) it
  is used 7-13 times per episode and scores get worse: VPI values information
  with Partner B's utility table, not the simulator's scoring. Partner B should
  decide whether to retune the utilities.

## Notes
- Congestion multipliers are 1.0 / 1.5 / 2.0 and never below 1, so both
  heuristics stay admissible.
- Landmark distances ignore blocked roads; a block only makes real trips
  longer, so the heuristic stays valid after the adversary moves.
- A road-time rounding bug briefly broke Euclidean consistency (found by the
  consistency test, fixed in `city.py`).
