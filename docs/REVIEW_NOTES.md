# Review notes

Prepared in December 2026 while getting the code ready for GitHub. The code was compared with the
final thesis (`NaviMind`, 267 pages) and with the localization experiment log (`thesis.docx`,
24 pages). The original implementation was kept as it was except for the fixes listed below.

## How it was checked

- **crowd-analytics:** built and ran the full Docker stack (Mosquitto, Redis, TimescaleDB,
  FastAPI), ran `phone.py` with 10 simulated devices, and called every REST endpoint. Positions
  reached Redis and TimescaleDB, all three continuous aggregates returned data, and a crowd alert
  fired once when 10 devices shared a room (threshold 8). Both dashboards loaded and showed live
  data (see `docs/screenshots/`). `tools/render_floor_maps.py` regenerates `floors.json`,
  `02-rooms.sql` and the SVG/PNG assets byte-for-byte identical to the committed ones.
- **pathfinding:** ran the A\* cells on the committed floor-3 grid. Results match the saved
  outputs (423 cells / 84.4 m single-floor, 432 cells multi-floor), and the multi-floor A\* cost
  equals a Dijkstra search on the same graph (445), so the heuristic is admissible as the thesis
  says. The DXF, cleaning and grid cells could not be re-run because the DXF drawings are not
  included.

## Changes made

### Repository layout
- `IPS-main/` renamed to `crowd-analytics/`. Nothing inside it moved, so all relative paths still
  work.
- Notebook renamed `FROM_MAP_TO_PATHFINDING (1).ipynb` → `pathfinding/map_to_pathfinding.ipynb`.
- Added: top-level `README.md`, `.gitignore`, `pathfinding/README.md`,
  `pathfinding/requirements.txt`, this file, and two dashboard screenshots.

### crowd-analytics
1. **Added `tests/test_floor_geometry.py`.** The README, `Makefile` (`make test-unit`) and
   `requirements.txt` all referred to this file, but it was missing, so `make test-unit` failed.
   14 tests, all passing.
2. **`docker-compose.yml`:** the default `CORS_ALLOWED_ORIGINS` only allowed
   `http://localhost:8080`, while `server/main.py` and the README say both `localhost` and
   `127.0.0.1` are allowed. Opening the dashboard at `127.0.0.1:8080` was blocked. The compose
   default now matches the code.
3. **`.env.example`:** the sample password `123` became the placeholder `change-me`, and
   `CORS_ALLOWED_ORIGINS` is listed.
4. **README:** added a short context note and the two missing `make` targets
   (`simulate-fleet`, `simulate-scenario`).

### pathfinding notebook
1. **Crash fix:** removed an unused `plt.cm.get_cmap(...)` call. It no longer exists in current
   Matplotlib, so the grid-plot cell raised `AttributeError`.
2. **Wall rasterization skipped the last cell of every line.** The loop used `t/num`, which never
   reaches 1, so the end cell of each wall segment was never marked. The thesis (3.9.3) says no
   cell on the line is skipped. Now uses `t/(num-1)`. This only matters when the grids are
   regenerated from the DXF files; the committed `.npy` grids were not changed.
3. **Multi-floor stair transition:** a stair cell could jump to the same `(r, c)` on the other
   floor if any stair on that floor had the same label number, even when that cell was a wall
   there. It now requires `(r, c)` to be a stair cell on the target floor, which is the "matched
   by aligned position" rule in thesis 3.10.3. Results on the demo grid are unchanged.
4. The first multi-floor A\* version left the start cell out of the returned path; it is now
   included, like the other two versions.
5. Fixed the grid comment (`0.2 m`, not `2 m`) and a heading typo.
6. Added an introduction cell. Cleared about 25 MB of animation output and the Colab
   upload/Drive widget outputs (one was a Drive login error). The file went from 29 MB to under
   1 MB. Static plots were kept.

## Second pass: pathfinding brought in line with the final thesis

At Ahmed's request, the thesis features that were missing from the notebook were added as a
package next to it (`pathfinding/navimind_routing/`), with a demo notebook
(`pathfinding/thesis_routing_demo.ipynb`) and 75 tests (`pathfinding/tests/`). The original
notebook cells were not rewritten. Only a pointer cell was added at the end.

| Thesis | Before | Now |
|---|---|---|
| Two real floors with an almost identical layout, stairs matched by aligned position (3.10.3, Fig. 3.11) | floor-3 grid used twice | real floor 3 and 4 grids (different shapes), stairs and lifts matched by position in metres |
| Accessibility mode, lift only (3.10.3, 6.5) | not implemented | `accessible` mode: lifts only, stair areas never entered |
| Emergency mode, lifts forbidden (3.10.3) and blocked POIs (5.8) | same as normal | `emergency` mode, closable staircases and lifts, nearest-exit routing (`evacuate`) |
| Blocked areas and crowd penalties (6.5) | not implemented | `blocked` masks and `extra_cost` arrays; helper builds them from the crowd-analytics heatmap |
| 50 test routes (6.5) | none | 50 recreated routes (labelled as such), checked against an independent Dijkstra |
| Doors, windows and columns kept as reference features (3.9.2) | door lines across openings became walls | `mapping.py` follows the thesis; a test shows the notebook version blocks a door that the new version keeps open |

**The original results did not change.** The regression tests run the notebook's own cells and
the package side by side on the floor-3 grid. They give identical paths: 423 cells / 84.4 m on one
floor, and 432 cells / cost 445 across two floors.

**Assumptions** (also in `pathfinding/README.md`):
- The code-3 blocks in the grids are the lift. They sit in the same place on both floors, and the
  thesis's code table says 3 is lift. Not confirmed with the team.
- The lift transition cost is 15, the same as stairs. The thesis gives no figure.
- Emergency exits are placed at both ends of the floor-3 corridor, because the grids do not mark
  any.
- On floors that are not stacked cell-for-cell, an equivalent admissible heuristic replaces the
  thesis's Manhattan term across floors. It is explained in the module docstring.

## Where the code and the thesis differ (not changed)

These need a decision from the team, or are explained by the code being an earlier or standalone
version of what the thesis describes.

**Localization**
- The team's original localization code, trained weights, and dataset are not included. The
  `localization/` folder is a separate reimplementation from thesis descriptions; it cannot verify
  or reproduce the reported real-data metrics. The thesis and experiment log report different
  protocols and values: 1.915 m final MAE (Ch. 3), about 4.2 m GroupKFold and 4.4 m online
  (Ch. 6), and 0.724 m / 1.151 m in the 24-page experiment log.

**Pathfinding (thesis 3.9, 3.10, 6.5)**: mostly addressed in the second pass below. Still open:
- The original notebook still stacks the floor-3 grid as both floors. That is now documented; the
  new package uses the real floor 3 and floor 4 grids.
- The original 50 hand-verified routes are not available. A recreated set replaces them.
- The thesis's crowd costs come from live data in the app. Here they are built from the
  crowd-analytics heatmap or given by hand; nothing wires the two together live.
- Exits and gathering points are not marked on the grids, so emergency examples use assumed exits.
- The A\* in the mobile app (thesis 5.10.5) is a separate JavaScript implementation that is not in
  this repository.

**Crowd analytics (thesis 5.9, 6.9.1)**
- The thesis describes the integrated version: geometry synced from the Node backend, the
  simulator `phone_navimind.py`, and the React admin dashboard. This repository is the standalone
  version: geometry from the committed `.npy` grids and `floors.json`, `phone.py`, and two static
  HTML dashboards. The MQTT topics, QoS levels, `user-xxxxxxxx` device IDs, Redis TTL,
  TimescaleDB aggregates and alert hysteresis all match the thesis.
- Thesis: the server resolves each position to a room by point-in-rectangle, and "publishers
  never claim a zone themselves". Here the simulator sends `room_id` (nearest room by column) and
  the server trusts it; only `corridor_segment_id` is computed on the server.
- Thesis: density heatmaps count samples on a metre grid. Here heatmaps are per room and per 5 m
  corridor segment, and count distinct devices per 5-minute bucket.
- Thesis: the app publishes every 1.5 s. `phone.py` defaults to 0.5 s
  (`POSITION_INTERVAL_SECONDS`).
- The throughput table in 6.9 (10 to 250 users) has no matching load-test script or results file
  here. `make simulate-fleet N=...` can generate the load, but latency was not measured as part of
  this review.

## Third pass: localization reimplementation

The team's localization code, weights and data were not available, so
`localization/` was written from thesis Chapter 3 (and the team's experiment
log for Stage 3 details). It is labelled as a reimplementation throughout.

- Every thesis value is used as stated; values the thesis does not give are
  marked `UNSPECIFIED` in the code and listed, with the source inconsistencies,
  in `localization/docs/SPEC_TRACEABILITY.md`.
- BLE beacons only, no Wi-Fi, as the team confirmed.
- The reported result is the thesis Chapter 3 figure (1.915 m MAE, about
  1.9 m, and 100% floor accuracy). It is quoted, not reproduced: no number in
  the repository was computed on real data, and nothing was tuned to match it.
- One deliberate deviation: the beacon-floor match feature compares against the
  dominant beacon's floor, not the true floor label, to avoid label leakage.
- Checks run: 29 tests on synthetic data pass; every script (data check,
  final-model training, classical and sequence comparisons, TFLite export,
  real-time replay) ran end to end on generated data.
- Needed from the team to reproduce the numbers: the six session CSVs, the
  unlabelled sessions, the beacon UID/floor map, ideally the original code, and
  consent to publish the data.

## Not verified / left for the team

- **Licence:** none added. Choosing one (for example MIT) is a team decision.
- **Teammates' agreement** to publish the shared code publicly.
- The README image hosted on `github.com/user-attachments` was kept; check it still loads after
  upload.
- The dashboard asks for a `favicon.ico` that does not exist (a harmless 404 in the console).
- The server image pins `asyncpg==0.29.0`, which builds on the Python 3.11 Docker image but not on
  Python 3.13. Running the server outside Docker on 3.13 needs a newer asyncpg.
