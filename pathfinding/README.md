# Pathfinding: from floor plan to A\*

This folder covers the indoor map pipeline and route planner from Sections 3.9 and 3.10 of the
thesis, plus the routing features described in Sections 5.8 and 6.5.

| File | What it is |
|---|---|
| `map_to_pathfinding.ipynb` | The original prototype notebook: DXF to GeoJSON, cleaning, 0.2 m occupancy grid, single-floor and multi-floor A\*. Kept as it was, apart from small fixes listed in `../docs/REVIEW_NOTES.md`. |
| `navimind_routing/` | The same A\* as an importable package, extended to match the final thesis (see below). |
| `thesis_routing_demo.ipynb` | Runs the package on the real floor 3 and floor 4 grids, with plots. |
| `tests/` | 75 tests: the original results as regression tests, 50 recreated test routes, modes, cost surfaces and map cleaning. |

Grid codes (thesis Table 3.8): `0` walkable, `1` wall, `2` stair, `3` lift.

## What the package adds

- **Separate floor grids.** Floors 3 and 4 have different shapes (89 x 477 and 99 x 476 cells), so
  the package does not need floors to be stacked cell-for-cell. Staircases and lifts are labelled
  per floor and matched between adjacent floors by aligned position in metres, as described in
  3.10.3. The real grids are loaded from `../crowd-analytics/maps/` together with their
  calibration in `../crowd-analytics/server/floors.json`.
- **Modes.** `normal` uses stairs and lifts. `accessible` uses lifts only and never enters stair
  areas. `emergency` uses stairs only and forbids lifts. `stairs_only` reproduces the original
  notebook's rules.
- **Cost surface.** Blocked areas are impassable, crowded cells add an extra cost, and specific
  staircases or lifts can be closed, like the blocked POIs of an emergency alert. `costs.py` can
  build crowd penalties straight from the crowd-analytics heatmap API.
- **Nearest of several goals**, used by `Building.evacuate()` to route to the nearest exit or
  gathering point.
- **Map cleaning as the thesis describes it** (`mapping.py`): doors, windows and columns are kept
  as reference features instead of turning into walls, so door openings stay walkable.

```python
from navimind_routing import load_navimind_building

building = load_navimind_building("../crowd-analytics")
route = building.find_path((3, 70, 80), (4, 75, 90), mode="accessible")
print(route.cost, route.length_m, route.transitions)
```

## Running

```bash
pip install -r requirements.txt
python -m pytest tests -q              # about 4 seconds
jupyter notebook thesis_routing_demo.ipynb
```

The original notebook was written for Google Colab, so it uploads files with
`google.colab.files` and reads from `/content/`. Outside Colab, skip the upload and Drive cells
and change the `/content/...` paths. The original DXF drawings are not in this repository. The A\*
cells run on `../crowd-analytics/maps/floor_3_grid.npy` and give the saved results: 423 cells
(84.4 m) on one floor, and 432 cells (cost 445) across two floors.

## Assumptions and limits

- **Lifts.** The committed grids contain code-3 cells at the same place on both floors. They are
  treated as the lift, following the thesis's code table. This has not been confirmed with the
  team.
- **Lift cost.** The thesis gives no lift transition cost, so the stair value of 15 is used. It
  can be changed with `Building(..., lift_cost=...)`.
- **Exits.** The grids have no marked exits or gathering points. The demo and tests use assumed
  exits at both ends of the floor-3 corridor.
- **Test routes.** The 50 routes in `tests/data/recreated_routes.json` are a recreation, not the
  thesis's original hand-curated set, which is not available. Their expected costs come from a
  separate Dijkstra implementation, not from the A\* being tested.
- **Map cleaning** (`mapping.py`) was tested on synthetic plans only, because the DXF drawings are
  not included.
- **Heuristic.** When floors are not stacked cell-for-cell, raw grid coordinates cannot be
  compared across floors. Off-goal floors therefore use "distance to the nearest usable staircase
  or lift, plus 10 per floor" in place of the thesis's Manhattan term. It is still admissible, so
  routes stay optimal. On stacked floors the thesis heuristic is used unchanged.
