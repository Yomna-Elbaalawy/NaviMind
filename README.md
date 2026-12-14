# NaviMind

**AI-based indoor positioning and navigation system.** Graduation project, Department of
Computer and Communications Engineering, Faculty of Engineering, Benha University (2026).

NaviMind locates a visitor inside a building from Bluetooth Low Energy (BLE) beacons and the
phone's motion sensors, routes them across floors with A\*, and gives building operators a live
view of occupancy and crowding. The prototype was deployed on the third and fourth floors of the
faculty's main building.

This repository holds three parts of that system:

| Folder | What it is | Thesis sections |
|---|---|---|
| [`pathfinding/`](pathfinding/) | The original notebook (DXF drawings to a 0.2 m occupancy grid, single- and multi-floor A\*), plus the `navimind_routing` package: real floor 3 and 4 grids, accessible (lift-only) and emergency modes, crowd and blocked-area costs, 75 tests | 3.9, 3.10, 5.8, 6.5 |
| [`localization/`](localization/) | **Reimplementation from the thesis** (not the team's original code) of the BLE + IMU localization pipeline: cleaning, features, the final Transformer + beacon-graph model with pretraining, post-processing, real-time engine, and the earlier classical and sequence-model stages. The dataset is not included, so thesis results are quoted, not reproduced | 3.4, 3.6 - 3.8 |
| [`crowd-analytics/`](crowd-analytics/) | Dockerized telemetry and analytics stack: MQTT (Mosquitto), FastAPI, Redis, TimescaleDB, a phone simulator, and live and historical dashboards | 5.9, 6.9.1 |

![Live floor plan](docs/screenshots/live-floor-plan.png)

## Quick start

**Crowd analytics** (needs Docker and Python 3.11+):

```bash
cd crowd-analytics
cp .env.example .env                 # then set your own POSTGRES_PASSWORD
docker compose up --build -d         # mosquitto, redis, timescaledb, fastapi
python -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python phone.py           # simulated phone walking floors 3 and 4
cd dashboard && python3 -m http.server 8080
```

Open <http://localhost:8080/index.html> for the live map and
<http://localhost:8080/analytics.html> for history. API docs are at
<http://localhost:8000/docs>. Unit tests: `make test-unit`. The full guide is in
[`crowd-analytics/README.md`](crowd-analytics/README.md).

**Localization** (the dataset is not included; this runs on generated data):

```bash
cd localization
pip install -r requirements.txt
python -m pytest tests -q
python scripts/make_synthetic_data.py --out data/synthetic
```

The thesis reports about 1.9 m mean error along the corridor (1.915 m) and 100% floor accuracy
for the team's final model. See [`localization/README.md`](localization/README.md) for what is
needed to reproduce it.

**Pathfinding:**

```bash
cd pathfinding
pip install -r requirements.txt
jupyter notebook thesis_routing_demo.ipynb
```

Then run `python -m pytest tests -q` and open `thesis_routing_demo.ipynb` to see routes on the
real floors. The original notebook was written for Google Colab, and the source DXF drawings are
not included. See [`pathfinding/README.md`](pathfinding/README.md).

## How the pieces fit

```
BLE beacons + IMU ──► on-device localization model ──► position (floor, x, y)
                                                          │
                     occupancy grid (pathfinding/) ──► A* route to destination
                                                          │
                                         MQTT telemetry ──► crowd-analytics/
                                                          (Redis live state, TimescaleDB history,
                                                           crowd alerts, dashboards)
```

## Not in this repository

The thesis describes a larger system. These parts are not included here: the team's original
localization training code and trained models (the `localization/` folder is a reimplementation),
the beacon dataset, the React Native mobile app, the Node.js backend and
admin dashboard, the chatbot, and the recommendation engine. Results reported for those parts in
the thesis cannot be reproduced from this repository.

## Team

- Adham Ashraf Salah
- Basel Ahmed Dawoud
- Remon Ehab Tadros
- Yousef Magdy Elsayed
- Yomna Tarek Elbaalawy

Supervised by Assoc. Prof. Hatem Mohamed Mohamed Zakaria.

## Notes

[`docs/REVIEW_NOTES.md`](docs/REVIEW_NOTES.md) lists the fixes made while preparing this
repository and the places where the code and the thesis differ.
