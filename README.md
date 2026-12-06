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
python -m dispatch.run                    # easy / medium / hard on fixed seeds 101 / 202 / 303
python -m dispatch.run --episodes 10      # 10 seeds per difficulty, averaged
```

**Live visualization (demo):**

```
python -m viz.app                         # window with Search / CSP / Game tree / Episode views
python -m viz.app --view Episode          # open on the integrated episode
python -m viz.record                      # backup recordings -> results/demo_*.gif
```
Controls: Step / Play / Reset (keys: right arrow, space, r), seed box (type and
press Enter), speed slider, map (easy/medium/hard), and two settings per view:
Search = heuristic + heuristic weight (x1.0-x2.0, for the challenge round);
CSP = solver + number of incidents; Game tree = move ordering + ambulances;
Episode = game-tree depth. In the Search view, click a node to see g, h, f.
Needs a matplotlib window backend (standard Python on Windows/macOS includes it;
on Linux install python3-tk).

Other commands:

```
python -m unittest discover -s tests -t . -v     # all unit tests (~10 s)
python -m experiments.run_search                  # Days 1-2: search -> results/
python -m experiments.run_csp_games               # Days 3-4: CSP + game trees -> results/ (~35 s)
python -m experiments.make_figures                # Day 7: frontier map, CSP backtracks, game tree, integrated runs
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

## Plugging in Partner B's modules
```python
from dispatch.sim import run_episode
run_episode("hard", beliefs=MyBayesNet(), info=MyVPIGate(), staging=MyQPolicy(),
            log_path="results/episodes/hard_full.jsonl")
```
Each class needs one method; see `dispatch/interfaces.py`. To make them the
default for `python -m dispatch.run`, change the three defaults at the top of
`Episode.__init__` in `dispatch/sim.py`.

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

## Notes
- Congestion multipliers are 1.0 / 1.5 / 2.0 and never below 1, so both
  heuristics stay admissible.
- Landmark distances ignore blocked roads; a block only makes real trips
  longer, so the heuristic stays valid after the adversary moves.
- A road-time rounding bug briefly broke Euclidean consistency (found by the
  consistency test, fixed in `city.py`).
