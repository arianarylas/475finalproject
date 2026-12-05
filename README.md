# CIS475 Capstone — Option 1: Emergency Dispatch and Triage Coordinator

## Setup
Python 3.10+. Only the standard library is needed for the algorithms;
`matplotlib` is used for figures.

```
pip install matplotlib
```

## Run (Days 1-2: map + search)
From this folder:

```
python -m unittest discover -s tests -t . -v     # all unit tests
python -m experiments.run_search                  # search experiments -> results/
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

## Notes
- Congestion multipliers are 1.0 / 1.5 / 2.0 and never below 1, so both
  heuristics stay admissible.
- Landmark distances ignore blocked roads; a block only makes real trips
  longer, so the heuristic stays valid after the adversary moves.
- A road-time rounding bug briefly broke Euclidean consistency (found by the
  consistency test, fixed in `city.py`).
